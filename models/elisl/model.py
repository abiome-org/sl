"""ELISL (Tepeli, Seale & Goncalves, Bioinformatics 2024): Early-Late Integrated SL Ensemble.

Multi-view early-late LightGBM ensemble combining context-free biological modalities
(`seq`, `func`, `net`, `expr`) with human cancer cell-line multi-omics and conditional
dependency (`ctx_omics`) alongside an early-concatenated joint expert (`early`), fused
via full-coverage orthogroup-grouped OOF stacking over paired binary SL classification
and continuous signed epistasis regression.
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
from _common import prepare_signed_training_data
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit as sp_expit
from scipy.special import logit as sp_logit
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge

from sl.data import ALL_SPECIES, DATA_DIR
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_human_cell_context,
    load_pair_edges,
)

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

SPECIES_EXPR_VIEW: dict[str, str] = {
    "human": "expr_gtex",
    "scer": "expr_scer_ymc",
    "spom": "expr_spom_cc",
    "bsub": "expr_bsub_growth",
    "cele": "expr_cele_modencode",
    "dmel": "expr_dmel_fca",
    "mmus": "expr_mmus_tissue",
}

CHUNK_SIZE = 65_536
ESMC_SVD_FIT_DIM = 64
ESMC_PAIR_DIM = 20
FUNC_SVD_FIT_DIM = 32
FUNC_PAIR_DIM = 14
EXPR_PAIR_DIM = 16
CTX_EX_STATE_DIM = 8
CTX_CN_STATE_DIM = 4
CTX_SOM_STATE_DIM = 4
CTX_STATE_DIM = CTX_EX_STATE_DIM + CTX_CN_STATE_DIM + CTX_SOM_STATE_DIM
COND_SHRINK_TAU = 5.0


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, np.maximum(norms, 1e-8)).astype(np.float32)


def _pad_cols(mat: np.ndarray, target_cols: int) -> np.ndarray:
    if mat.shape[1] >= target_cols:
        return np.ascontiguousarray(mat[:, :target_cols], dtype=np.float32)
    out = np.zeros((mat.shape[0], target_cols), dtype=np.float32)
    if mat.shape[1] > 0:
        out[:, : mat.shape[1]] = mat
    return out


def _build_set_ic(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
    n = len(genes)
    t2i: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for gi, g in enumerate(genes):
        for term in gsets.get(g, ()):
            ti = t2i.get(term)
            if ti is None:
                ti = len(t2i)
                t2i[term] = ti
            rows.append(gi)
            cols.append(ti)
    if not rows:
        return sp_mat.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
    mat = sp_mat.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(t2i)))
    cnt = np.asarray(mat.sum(axis=0)).ravel()
    ic = (-np.log((cnt + 1.0) / (n + 1.0))).astype(np.float32)
    weighted = mat.multiply(ic).tocsr()
    row_sum = np.asarray(weighted.sum(axis=1)).ravel().astype(np.float32)
    return weighted, row_sum


def _ic_jaccard_overlap(
    w: sp_mat.csr_matrix,
    rsum: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    *,
    need_overlap: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    n = len(ia)
    if w.nnz == 0 or n == 0:
        z = np.zeros(n, dtype=np.float32)
        return z, (np.zeros(n, dtype=np.float32) if need_overlap else None)
    jacc = np.empty(n, dtype=np.float32)
    ovlp = np.empty(n, dtype=np.float32) if need_overlap else None
    for s in range(0, n, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, n)
        ia_c, ib_c = ia[s:e], ib[s:e]
        inter = np.asarray(w[ia_c].minimum(w[ib_c]).sum(axis=1)).ravel().astype(np.float32)
        ra, rb = rsum[ia_c], rsum[ib_c]
        union = np.maximum(ra + rb - inter, 1e-6)
        jacc[s:e] = inter / union
        if ovlp is not None:
            denom = np.maximum(np.minimum(ra, rb), 1e-6)
            ovlp[s:e] = np.where((ra > 0.0) & (rb > 0.0), inter / denom, 0.0)
    return jacc, ovlp


def _build_edge_csr(genes: list[str], edges: dict[tuple[str, str], float]) -> sp_mat.csr_matrix:
    n = len(genes)
    g2i = {g: i for i, g in enumerate(genes)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            fw = float(w)
            rows.extend((ia, ib))
            cols.extend((ib, ia))
            vals.extend((fw, fw))
    if not rows:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    return sp_mat.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)


def _build_graph_stats(
    genes: list[str],
    edges: dict[tuple[str, str], float],
) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray]:
    adj = _build_edge_csr(genes, edges)
    n = len(genes)
    if adj.nnz == 0:
        z = sp_mat.csr_matrix((n, n), dtype=np.float32)
        return z, z, z, z, np.zeros(n, dtype=np.float32)
    adj_bin = (adj > 0).astype(np.float32).tocsr()
    deg = np.asarray(adj_bin.sum(axis=1)).ravel().astype(np.float32)
    row_l2 = np.sqrt(np.asarray(adj.power(2).sum(axis=1)).ravel())
    inv_l2 = (1.0 / np.maximum(row_l2, 1e-6)).astype(np.float32)
    u_cos = (sp_mat.diags(inv_l2) @ adj).tocsr()
    # u_aa @ u_aa.T yields exact Adamic-Adar sum_{k in N(i) cap N(j)} 1 / log(1 + deg(k)).
    inv_sqrt_log = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(np.log1p(deg), 1e-6)), 0.0).astype(np.float32)
    u_aa = (adj_bin @ sp_mat.diags(inv_sqrt_log)).tocsr()
    return adj, u_cos, u_aa, adj_bin, deg


def _csr_pair_lookup(mat: sp_mat.csr_matrix, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    n = len(ia)
    if mat.nnz == 0 or n == 0:
        return np.zeros(n, dtype=np.float32)
    return np.asarray(mat[ia, ib]).ravel().astype(np.float32)


def _csr_pair_dot(mat: sp_mat.csr_matrix, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    n = len(ia)
    if mat.nnz == 0 or n == 0:
        return np.zeros(n, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, n)
        out[s:e] = np.asarray(mat[ia[s:e]].multiply(mat[ib[s:e]]).sum(axis=1)).ravel()
    return out


def _pair_dense_metrics(
    mat: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    *,
    with_l1: bool = False,
    with_has: bool = False,
    with_max_diff: bool = False,
) -> dict[str, np.ndarray]:
    """Chunked exact full-dim pairwise embedding metrics without materializing (N, D) buffers."""
    n = len(ia)
    d = mat.shape[1]
    cos = np.zeros(n, dtype=np.float32)
    l2 = np.zeros(n, dtype=np.float32)
    l1 = np.zeros(n, dtype=np.float32) if with_l1 else None
    has = np.zeros(n, dtype=np.float32) if with_has else None
    mdiff = np.zeros(n, dtype=np.float32) if with_max_diff else None
    if d <= 1 or n == 0:
        out = {"cos": cos, "l2": l2}
        if l1 is not None:
            out["l1"] = l1
        if has is not None:
            out["has"] = has
        if mdiff is not None:
            out["max_diff"] = mdiff
        return out

    norms = np.linalg.norm(mat, axis=1) if with_has else None
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(d)))
    # Bound chunk buffer memory (~650 MB even for 2560-d ESM-C).
    bs = max(4096, min(CHUNK_SIZE, int(64_000_000 // max(d, 1))))
    for s in range(0, n, bs):
        e = min(s + bs, n)
        va = mat[ia[s:e]]
        vb = mat[ib[s:e]]
        cos[s:e] = np.einsum("ij,ij->i", va, vb)
        diff = va - vb
        l2[s:e] = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", diff, diff)))
        if l1 is not None or mdiff is not None:
            adiff = np.abs(diff)
            if l1 is not None:
                l1[s:e] = adiff.sum(axis=1) * inv_sqrt_d
            if mdiff is not None:
                mdiff[s:e] = adiff.max(axis=1)
        if has is not None and norms is not None:
            has[s:e] = ((norms[ia[s:e]] > 1e-4) & (norms[ib[s:e]] > 1e-4)).astype(np.float32)

    out = {"cos": cos, "l2": l2}
    if l1 is not None:
        out["l1"] = l1
    if has is not None:
        out["has"] = has
    if mdiff is not None:
        out["max_diff"] = mdiff
    return out


def _sparse_dense_row_dot(
    dense_mat: np.ndarray,
    sparse_mat: sp_mat.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
) -> np.ndarray:
    """Compute row-wise dot product `dense_mat[ia[r]] . sparse_mat[ib[r]]` in chunks."""
    n = len(ia)
    if sparse_mat.nnz == 0 or n == 0:
        return np.zeros(n, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    for s in range(0, n, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, n)
        sub = sparse_mat[ib[s:e]]
        if sub.nnz == 0:
            continue
        rids = np.repeat(np.arange(e - s, dtype=np.int32), np.diff(sub.indptr))
        vals = dense_mat[ia[s:e][rids], sub.indices] * sub.data
        out[s:e] = np.bincount(rids, weights=vals, minlength=e - s)
    return out


def _cond_shrink_scale(alt_csr: sp_mat.csr_matrix, n_cells: int) -> np.ndarray:
    """Empirical-Bayes shrinkage factor for two-group mean difference on zero-mean dependencies."""
    cnt = np.asarray(alt_csr.sum(axis=1)).ravel().astype(np.float64)
    denom = (cnt + COND_SHRINK_TAU) * (float(n_cells) - cnt + COND_SHRINK_TAU)
    return np.where(cnt > 0.0, float(n_cells) / np.maximum(denom, 1.0), 0.0).astype(np.float32)


@dataclass
class HumanDepMapData:
    """Human DepMap 26Q1 co-essentiality and CCLE-aligned conditional dependency structures."""

    cofit_unit: np.ndarray  # (n_genes, n_dm_cells) unit-normalized zero-mean dependency
    has_dep: np.ndarray  # (n_genes,) float32 indicator
    dep_cen_common: np.ndarray  # (n_genes, M) gene-centered Chronos across common x0/DepMap cells
    common_x0_idx: np.ndarray  # (M,) indices into x0_human rows
    x0_row_to_common: np.ndarray  # (n_x0 + 1,) maps HumanCellContext row -> [0..M-1] or -1
    alt_inact: sp_mat.csr_matrix  # (n_genes, M) binary somatic inactivation
    scale_inact: np.ndarray  # (n_genes,)
    alt_mut: sp_mat.csr_matrix  # (n_genes, M) binary somatic damaging mutation
    scale_mut: np.ndarray  # (n_genes,)


def _load_human_depmap(genes: list[str], g2i: dict[str, int]) -> HumanDepMapData | None:
    dp = DATA_DIR / "outcomes" / "depmap_26q1"
    x0_path = DATA_DIR / "x0_human.npz"
    if not (dp / "X.npy").exists() or not (dp / "var.parquet").exists() or not (dp / "obs.parquet").exists():
        return None
    n_genes = len(genes)
    var_genes = pl.read_parquet(dp / "var.parquet")["gene"].to_list()
    obs_ids = [str(m) for m in pl.read_parquet(dp / "obs.parquet")["ModelID"].to_list()]
    X_raw = np.asarray(np.load(dp / "X.npy", mmap_mode="r"), dtype=np.float32)  # (n_cells, n_var)
    mat = X_raw.T  # (n_var, n_cells)
    # Subtract each gene's own mean across observed cell lines (removes marginal essentiality).
    finite = np.isfinite(mat)
    cnt = finite.sum(axis=1, keepdims=True)
    sums = np.where(finite, mat, 0.0).sum(axis=1, keepdims=True)
    gene_mu = np.divide(sums, np.maximum(cnt, 1))
    mat_cen = np.where(finite, mat - gene_mu, 0.0).astype(np.float32)
    mat_unit = _unit_rows(mat_cen)

    v2i: dict[str, int] = {}
    for j, g in enumerate(var_genes):
        if g not in v2i:
            v2i[g] = j

    cofit_unit = np.zeros((n_genes, mat.shape[1]), dtype=np.float32)
    has_dep = np.zeros(n_genes, dtype=np.float32)
    matched_g: list[int] = []
    matched_v: list[int] = []
    for gi, g in enumerate(genes):
        vj = v2i.get(g)
        if vj is not None:
            matched_g.append(gi)
            matched_v.append(vj)
    mg = np.asarray(matched_g, dtype=np.int32)
    mv = np.asarray(matched_v, dtype=np.int32)
    if len(mg):
        cofit_unit[mg] = mat_unit[mv]
        has_dep[mg] = (np.linalg.norm(cofit_unit[mg], axis=1) > 1e-4).astype(np.float32)

    if not x0_path.exists():
        empty = sp_mat.csr_matrix((n_genes, 1), dtype=np.float32)
        z = np.zeros(n_genes, dtype=np.float32)
        return HumanDepMapData(
            cofit_unit=cofit_unit,
            has_dep=has_dep,
            dep_cen_common=np.zeros((n_genes, 1), dtype=np.float32),
            common_x0_idx=np.empty(0, dtype=np.int32),
            x0_row_to_common=np.full(1, -1, dtype=np.int32),
            alt_inact=empty,
            scale_inact=z,
            alt_mut=empty,
            scale_mut=z,
        )

    z_x0 = np.load(x0_path, allow_pickle=True)
    x0_ids = [str(x) for x in z_x0["ids"]]
    dm_id2r = {mid: i for i, mid in enumerate(obs_ids)}
    common_x0: list[int] = []
    common_dm: list[int] = []
    common_ids: list[str] = []
    x0_row_to_common = np.full(len(x0_ids) + 1, -1, dtype=np.int32)
    for xi, mid in enumerate(x0_ids):
        di = dm_id2r.get(mid)
        if di is not None:
            x0_row_to_common[xi + 1] = len(common_x0)
            common_x0.append(xi)
            common_dm.append(di)
            common_ids.append(mid)

    m_cells = len(common_dm)
    dep_cen_common = np.zeros((n_genes, max(m_cells, 1)), dtype=np.float32)
    if len(mg) and m_cells > 0:
        dep_cen_common[mg] = mat_cen[mv][:, common_dm]

    alt_inact = sp_mat.csr_matrix((n_genes, max(m_cells, 1)), dtype=np.float32)
    alt_mut = sp_mat.csr_matrix((n_genes, max(m_cells, 1)), dtype=np.float32)
    ccle_dir = DATA_DIR / "evo" / "ccle_depmap"
    if m_cells > 0 and (ccle_dir / "units.parquet").exists() and (ccle_dir / "inact.npz").exists():
        cu = [str(u) for u in pl.read_parquet(ccle_dir / "units.parquet")["unit"].to_list()]
        cg = [str(g) for g in pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()]
        u2r = {u: i for i, u in enumerate(cu)}
        c_src, c_dst = [], []
        for ci, mid in enumerate(common_ids):
            ri = u2r.get(mid)
            if ri is not None:
                c_src.append(ri)
                c_dst.append(ci)
        g_src, g_dst = [], []
        for gi_c, g in enumerate(cg):
            gi = g2i.get(g)
            if gi is not None:
                g_src.append(gi_c)
                g_dst.append(gi)
        if c_src and g_src:
            c_sel = sp_mat.csr_matrix(
                (np.ones(len(c_src), dtype=np.float32), (c_src, c_dst)),
                shape=(len(cu), m_cells),
            )
            g_sel = sp_mat.csr_matrix(
                (np.ones(len(g_src), dtype=np.float32), (g_dst, g_src)),
                shape=(n_genes, len(cg)),
            )
            inact_raw = sp_mat.load_npz(ccle_dir / "inact.npz").tocsr()
            alt_inact = ((g_sel @ inact_raw.T @ c_sel) > 0).astype(np.float32).tocsr()
            if (ccle_dir / "mut_dam.npz").exists():
                mut_raw = sp_mat.load_npz(ccle_dir / "mut_dam.npz").tocsr()
                alt_mut = ((g_sel @ mut_raw.T @ c_sel) > 0).astype(np.float32).tocsr()

    return HumanDepMapData(
        cofit_unit=cofit_unit,
        has_dep=has_dep,
        dep_cen_common=dep_cen_common,
        common_x0_idx=np.asarray(common_x0, dtype=np.int32),
        x0_row_to_common=x0_row_to_common,
        alt_inact=alt_inact,
        scale_inact=_cond_shrink_scale(alt_inact, max(m_cells, 1)),
        alt_mut=alt_mut,
        scale_mut=_cond_shrink_scale(alt_mut, max(m_cells, 1)),
    )


def _build_hctx_low_alterations(
    h_ctx: HumanCellContext,
    depmap: HumanDepMapData,
    genes: list[str],
) -> tuple[sp_mat.csr_matrix, np.ndarray, sp_mat.csr_matrix, np.ndarray]:
    """Build leak-free low-expression and low-CN alteration CSR matrices from train-fit `h_ctx`."""
    n_genes = len(genes)
    m_cells = len(depmap.common_x0_idx)
    if m_cells == 0:
        empty = sp_mat.csr_matrix((n_genes, 1), dtype=np.float32)
        z = np.zeros(n_genes, dtype=np.float32)
        return empty, z, empty, z

    def _threshold_csr(z_mat: np.ndarray, z_g2i: dict[str, int], cutoff: float = -1.5) -> sp_mat.csr_matrix:
        sub = z_mat[depmap.common_x0_idx]  # (M, n_z_genes)
        g_dst, z_src = [], []
        for gi, g in enumerate(genes):
            zi = z_g2i.get(g)
            if zi is not None:
                g_dst.append(gi)
                z_src.append(zi)
        if not g_dst:
            return sp_mat.csr_matrix((n_genes, m_cells), dtype=np.float32)
        aligned = sub[:, z_src].T  # (len(g_dst), M)
        low_r, low_c = np.nonzero(np.isfinite(aligned) & (aligned <= cutoff))
        if len(low_r) == 0:
            return sp_mat.csr_matrix((n_genes, m_cells), dtype=np.float32)
        g_dst_arr = np.asarray(g_dst, dtype=np.int32)
        return sp_mat.csr_matrix(
            (np.ones(len(low_r), dtype=np.float32), (g_dst_arr[low_r], low_c.astype(np.int32))),
            shape=(n_genes, m_cells),
        )

    alt_ex = _threshold_csr(h_ctx.ex_z, h_ctx.ex_g2i)
    alt_cn = _threshold_csr(h_ctx.cn_z, h_ctx.cn_g2i)
    return (
        alt_ex,
        _cond_shrink_scale(alt_ex, m_cells),
        alt_cn,
        _cond_shrink_scale(alt_cn, m_cells),
    )


class ELISLStore:
    """In-memory multi-species biological feature store shared across tracks and seeds."""

    def __init__(self) -> None:
        self.sp_data: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            views = ["esmc_6b", "go_svd", "domain_svd", "ppi_emb", "ppi_spec", "string_emb", "string_spec"]
            if sp in SPECIES_EXPR_VIEW:
                views.append(SPECIES_EXPR_VIEW[sp])
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            g2i = {g: i for i, g in enumerate(genes)}
            adj_ppi, u_ppi, aa_ppi, bin_ppi, deg_ppi = _build_graph_stats(genes, load_pair_edges(sp, "ppi"))
            adj_str, u_str, aa_str, bin_str, deg_str = _build_graph_stats(genes, load_pair_edges(sp, "string"))
            adj_para = _build_edge_csr(genes, load_pair_edges(sp, "paralog"))
            adj_dia = _build_edge_csr(genes, load_pair_edges(sp, "diamond"))

            w_go, rs_go = _build_set_ic(genes, load_gene_sets(sp, "go_prop"))
            w_cpx, rs_cpx = _build_set_ic(genes, load_gene_sets(sp, "complexes"))
            w_rea, rs_rea = _build_set_ic(genes, load_gene_sets(sp, "reactome"))
            w_kegg, rs_kegg = _build_set_ic(genes, load_gene_sets(sp, "kegg"))
            w_ipr, rs_ipr = _build_set_ic(genes, load_gene_sets(sp, "interpro"))
            w_pfam, rs_pfam = _build_set_ic(genes, load_gene_sets(sp, "pfam"))
            w_loc, rs_loc = _build_set_ic(genes, load_gene_sets(sp, "loc"))

            self.sp_data[sp] = {
                "genes": genes,
                "g2i": g2i,
                "esmc": embs.get("esmc_6b", np.zeros((len(genes), 1), dtype=np.float32)),
                "go_svd": embs.get("go_svd", np.zeros((len(genes), 1), dtype=np.float32)),
                "dom_svd": embs.get("domain_svd", np.zeros((len(genes), 1), dtype=np.float32)),
                "ppi_emb": embs.get("ppi_emb", np.zeros((len(genes), 1), dtype=np.float32)),
                "ppi_spec": embs.get("ppi_spec", np.zeros((len(genes), 1), dtype=np.float32)),
                "str_emb": embs.get("string_emb", np.zeros((len(genes), 1), dtype=np.float32)),
                "str_spec": embs.get("string_spec", np.zeros((len(genes), 1), dtype=np.float32)),
                "expr": embs.get(SPECIES_EXPR_VIEW.get(sp, ""), np.zeros((len(genes), 1), dtype=np.float32)),
                "adj_ppi": adj_ppi,
                "u_ppi": u_ppi,
                "aa_ppi": aa_ppi,
                "bin_ppi": bin_ppi,
                "deg_ppi": deg_ppi,
                "adj_str": adj_str,
                "u_str": u_str,
                "aa_str": aa_str,
                "bin_str": bin_str,
                "deg_str": deg_str,
                "adj_para": adj_para,
                "adj_dia": adj_dia,
                "w_go": w_go,
                "rs_go": rs_go,
                "w_cpx": w_cpx,
                "rs_cpx": rs_cpx,
                "w_rea": w_rea,
                "rs_rea": rs_rea,
                "w_kegg": w_kegg,
                "rs_kegg": rs_kegg,
                "w_ipr": w_ipr,
                "rs_ipr": rs_ipr,
                "w_pfam": w_pfam,
                "rs_pfam": rs_pfam,
                "w_loc": w_loc,
                "rs_loc": rs_loc,
                "depmap": _load_human_depmap(genes, g2i) if sp == "human" else None,
            }


def fit_shared_esmc_svd(
    store: ELISLStore,
    tr_df: pl.DataFrame,
    *,
    n_components: int = ESMC_SVD_FIT_DIM,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit leak-free cross-species ESM-C TruncatedSVD strictly on training orthogroup genes."""
    fit_rows: list[np.ndarray] = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp_data:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        sd = store.sp_data[sp]
        idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
        if idx:
            fit_rows.append(sd["esmc"][idx])
    X_fit = np.vstack(fit_rows)
    k = min(n_components, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
    if k < 1:
        return {sp: np.zeros((len(sd["genes"]), ESMC_PAIR_DIM), dtype=np.float32) for sp, sd in store.sp_data.items()}
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(X_fit)
    out: dict[str, np.ndarray] = {}
    for sp, sd in store.sp_data.items():
        if sd["esmc"].shape[1] == X_fit.shape[1]:
            proj = _unit_rows(svd.transform(sd["esmc"]).astype(np.float32))
            out[sp] = _pad_cols(proj, max(k, ESMC_PAIR_DIM))
        else:
            out[sp] = np.zeros((len(sd["genes"]), max(k, ESMC_PAIR_DIM)), dtype=np.float32)
    return out


def fit_joint_func_svd(
    store: ELISLStore,
    tr_df: pl.DataFrame,
    *,
    n_components: int = FUNC_SVD_FIT_DIM,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit leak-free joint `[go_svd, domain_svd]` TruncatedSVD strictly on training genes."""
    fit_rows: list[np.ndarray] = []
    expected_dim: int | None = None
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp_data:
            continue
        sd = store.sp_data[sp]
        joint = np.hstack([sd["go_svd"], sd["dom_svd"]])
        if expected_dim is None:
            expected_dim = joint.shape[1]
        if joint.shape[1] != expected_dim:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
        if idx:
            fit_rows.append(joint[idx])
    if not fit_rows or expected_dim is None:
        return {sp: np.zeros((len(sd["genes"]), FUNC_PAIR_DIM), dtype=np.float32) for sp, sd in store.sp_data.items()}
    X_fit = np.vstack(fit_rows)
    k = min(n_components, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
    if k < 1:
        return {sp: np.zeros((len(sd["genes"]), FUNC_PAIR_DIM), dtype=np.float32) for sp, sd in store.sp_data.items()}
    svd = TruncatedSVD(n_components=k, random_state=seed + 17).fit(X_fit)
    out: dict[str, np.ndarray] = {}
    for sp, sd in store.sp_data.items():
        joint = np.hstack([sd["go_svd"], sd["dom_svd"]])
        if joint.shape[1] == expected_dim:
            proj = _unit_rows(svd.transform(joint).astype(np.float32))
            out[sp] = _pad_cols(proj, max(k, FUNC_PAIR_DIM))
        else:
            out[sp] = np.zeros((len(sd["genes"]), max(k, FUNC_PAIR_DIM)), dtype=np.float32)
    return out


def _conditional_dep_pair(
    dep_cen: np.ndarray,
    alt_csr: sp_mat.csr_matrix,
    scale: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric ELISL conditional dependency shift `(min, mean)` under partner alteration."""
    s_ab = _sparse_dense_row_dot(dep_cen, alt_csr, ia, ib) * scale[ib]
    s_ba = _sparse_dense_row_dot(dep_cen, alt_csr, ib, ia) * scale[ia]
    return np.minimum(s_ab, s_ba).astype(np.float32), (0.5 * (s_ab + s_ba)).astype(np.float32)


def extract_feature_blocks(
    df: pl.DataFrame,
    store: ELISLStore,
    esmc_svd: dict[str, np.ndarray],
    func_svd: dict[str, np.ndarray] | None,
    h_ctx: HumanCellContext | None,
    hctx_low_alts: tuple[sp_mat.csr_matrix, np.ndarray, sp_mat.csr_matrix, np.ndarray] | None,
    universal_only: bool,
) -> dict[str, np.ndarray]:
    """Extract strictly symmetric float32 modality blocks for all rows in `df`."""
    n = len(df)
    seq_dim = 4 + 4 + 2 + 2 * ESMC_PAIR_DIM  # 50
    func_dim = 18 + (0 if universal_only else (2 + 2 * FUNC_PAIR_DIM))  # 18 or 48
    net_dim = 22
    expr_dim = 5 + (0 if universal_only else 2 * EXPR_PAIR_DIM)  # 5 or 37
    ctx_dim = 0 if universal_only else (HumanCellContext.PAIR_DIM + CTX_STATE_DIM + 3 + 8 + 3)  # 44

    blocks: dict[str, np.ndarray] = {
        "seq": np.zeros((n, seq_dim), dtype=np.float32),
        "func": np.zeros((n, func_dim), dtype=np.float32),
        "net": np.zeros((n, net_dim), dtype=np.float32),
        "expr": np.zeros((n, expr_dim), dtype=np.float32),
    }
    if not universal_only:
        blocks["ctx_omics"] = np.zeros((n, ctx_dim), dtype=np.float32)

    if n == 0:
        return blocks

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp_data:
            continue
        sd = store.sp_data[sp]
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list()
        g2i = sd["g2i"]
        ia = np.fromiter((g2i.get(g, -1) for g in ga), dtype=np.int32, count=len(ga))
        ib = np.fromiter((g2i.get(g, -1) for g in gb), dtype=np.int32, count=len(gb))
        ok = (ia >= 0) & (ib >= 0)

        if ok.any():
            vi = np.flatnonzero(ok)
            r_ok = rows[vi]
            ia_v, ib_v = ia[vi], ib[vi]

            # 1. Sequence & evolutionary homology (universal across species/kingdoms)
            m_esm = _pair_dense_metrics(sd["esmc"], ia_v, ib_v, with_l1=True, with_has=True)
            sv = esmc_svd[sp]
            m_sv = _pair_dense_metrics(sv, ia_v, ib_v)
            para_v = _csr_pair_lookup(sd["adj_para"], ia_v, ib_v)
            dia_v = _csr_pair_lookup(sd["adj_dia"], ia_v, ib_v)
            max_hom = np.maximum(para_v, dia_v)
            has_hom = (max_hom > 0.0).astype(np.float32)
            u_a, u_b = sv[ia_v, :ESMC_PAIR_DIM], sv[ib_v, :ESMC_PAIR_DIM]
            blocks["seq"][r_ok] = np.column_stack([
                m_esm["cos"],
                m_esm["l2"],
                m_esm["l1"],
                m_esm["has"],
                para_v,
                dia_v,
                max_hom,
                has_hom,
                m_sv["cos"],
                m_sv["l2"],
                u_a * u_b,
                np.abs(u_a - u_b),
            ])

            # 2. Functional ontologies, pathways, complexes & domains
            go_j, go_o = _ic_jaccard_overlap(sd["w_go"], sd["rs_go"], ia_v, ib_v, need_overlap=True)
            cpx_j, cpx_o = _ic_jaccard_overlap(sd["w_cpx"], sd["rs_cpx"], ia_v, ib_v, need_overlap=True)
            rea_j, rea_o = _ic_jaccard_overlap(sd["w_rea"], sd["rs_rea"], ia_v, ib_v, need_overlap=True)
            kegg_j, _ = _ic_jaccard_overlap(sd["w_kegg"], sd["rs_kegg"], ia_v, ib_v, need_overlap=False)
            ipr_j, ipr_o = _ic_jaccard_overlap(sd["w_ipr"], sd["rs_ipr"], ia_v, ib_v, need_overlap=True)
            pfam_j, _ = _ic_jaccard_overlap(sd["w_pfam"], sd["rs_pfam"], ia_v, ib_v, need_overlap=False)
            loc_j, loc_o = _ic_jaccard_overlap(sd["w_loc"], sd["rs_loc"], ia_v, ib_v, need_overlap=True)
            m_go = _pair_dense_metrics(sd["go_svd"], ia_v, ib_v, with_l1=True)
            m_dm = _pair_dense_metrics(sd["dom_svd"], ia_v, ib_v, with_l1=True)
            func_parts = [
                go_j, cpx_j, rea_j, kegg_j, ipr_j, pfam_j, loc_j,
                go_o, cpx_o, rea_o, ipr_o, loc_o,
                m_go["cos"], m_go["l2"], m_go["l1"],
                m_dm["cos"], m_dm["l2"], m_dm["l1"],
            ]
            if not universal_only and func_svd is not None:
                fv = func_svd[sp]
                m_fv = _pair_dense_metrics(fv, ia_v, ib_v)
                fa_p, fb_p = fv[ia_v, :FUNC_PAIR_DIM], fv[ib_v, :FUNC_PAIR_DIM]
                func_parts.extend([m_fv["cos"], m_fv["l2"], fa_p * fb_p, np.abs(fa_p - fb_p)])
            blocks["func"][r_ok] = np.column_stack(func_parts)

            # 3. Physical PPI + safe STRING network topology & full-dim graph embeddings (universal)
            ppi_1 = _csr_pair_lookup(sd["adj_ppi"], ia_v, ib_v)
            str_1 = _csr_pair_lookup(sd["adj_str"], ia_v, ib_v)
            ppi_2 = _csr_pair_dot(sd["u_ppi"], ia_v, ib_v)
            str_2 = _csr_pair_dot(sd["u_str"], ia_v, ib_v)
            ppi_aa = _csr_pair_dot(sd["aa_ppi"], ia_v, ib_v)
            str_aa = _csr_pair_dot(sd["aa_str"], ia_v, ib_v)
            ppi_cn = _csr_pair_dot(sd["bin_ppi"], ia_v, ib_v)
            str_cn = _csr_pair_dot(sd["bin_str"], ia_v, ib_v)
            dp_a, dp_b = sd["deg_ppi"][ia_v], sd["deg_ppi"][ib_v]
            ds_a, ds_b = sd["deg_str"][ia_v], sd["deg_str"][ib_v]
            ppi_nj = ppi_cn / np.maximum(dp_a + dp_b - ppi_cn, 1.0)
            str_nj = str_cn / np.maximum(ds_a + ds_b - str_cn, 1.0)
            m_pe = _pair_dense_metrics(sd["ppi_emb"], ia_v, ib_v)
            m_ps = _pair_dense_metrics(sd["ppi_spec"], ia_v, ib_v)
            m_se = _pair_dense_metrics(sd["str_emb"], ia_v, ib_v)
            m_ss = _pair_dense_metrics(sd["str_spec"], ia_v, ib_v)
            lp_a, lp_b = np.log1p(dp_a), np.log1p(dp_b)
            ls_a, ls_b = np.log1p(ds_a), np.log1p(ds_b)
            blocks["net"][r_ok] = np.column_stack([
                ppi_1, str_1,
                ppi_2, str_2,
                ppi_aa, str_aa,
                np.log1p(ppi_cn), np.log1p(str_cn),
                ppi_nj, str_nj,
                m_pe["cos"], m_pe["l2"],
                m_ps["cos"], m_ps["l2"],
                m_se["cos"], m_se["l2"],
                m_ss["cos"], m_ss["l2"],
                lp_a + lp_b, np.abs(lp_a - lp_b),
                ls_a + ls_b, np.abs(ls_a - ls_b),
            ])

            # 4. Pan-species expression profiles (full-dim universal metrics + species-local SVD)
            m_ex = _pair_dense_metrics(sd["expr"], ia_v, ib_v, with_l1=True, with_has=True, with_max_diff=True)
            expr_parts = [m_ex["cos"], m_ex["l2"], m_ex["l1"], m_ex["max_diff"], m_ex["has"]]
            if not universal_only:
                ex_p = _pad_cols(sd["expr"], EXPR_PAIR_DIM)
                ea_p, eb_p = ex_p[ia_v], ex_p[ib_v]
                expr_parts.extend([ea_p * eb_p, np.abs(ea_p - eb_p)])
            blocks["expr"][r_ok] = np.column_stack(expr_parts)

        # 5. Human cancer cell-line multi-omics & ELISL conditional dependency
        if not universal_only and sp == "human" and h_ctx is not None:
            pf_c, st_c = h_ctx.extract_pair_features(ctxs, ga, gb)
            # Combine expression (0..31), copy-number (32..47), and somatic (48..63) cell-state axes.
            st_sel = np.column_stack([
                st_c[:, :CTX_EX_STATE_DIM],
                st_c[:, 32 : 32 + CTX_CN_STATE_DIM],
                st_c[:, 48 : 48 + CTX_SOM_STATE_DIM],
            ])
            dep_part = np.zeros((len(rows), 3 + 8 + 3), dtype=np.float32)
            dm: HumanDepMapData | None = sd.get("depmap")
            if dm is not None and ok.any():
                vi = np.flatnonzero(ok)
                ia_v, ib_v = ia[vi], ib[vi]
                m_dep = _pair_dense_metrics(dm.cofit_unit, ia_v, ib_v)
                has_d = dm.has_dep[ia_v] * dm.has_dep[ib_v]

                in_min, in_mean = _conditional_dep_pair(dm.dep_cen_common, dm.alt_inact, dm.scale_inact, ia_v, ib_v)
                mu_min, mu_mean = _conditional_dep_pair(dm.dep_cen_common, dm.alt_mut, dm.scale_mut, ia_v, ib_v)
                if hctx_low_alts is not None:
                    alt_ex, sc_ex, alt_cn, sc_cn = hctx_low_alts
                    ex_min, ex_mean = _conditional_dep_pair(dm.dep_cen_common, alt_ex, sc_ex, ia_v, ib_v)
                    cn_min, cn_mean = _conditional_dep_pair(dm.dep_cen_common, alt_cn, sc_cn, ia_v, ib_v)
                else:
                    z_v = np.zeros(len(vi), dtype=np.float32)
                    ex_min = ex_mean = cn_min = cn_mean = z_v

                # Cell-line-specific gene-centered DepMap deviation in query cell line.
                c_rows = h_ctx.resolve_rows([ctxs[i] for i in vi])
                cm_idx = dm.x0_row_to_common[c_rows]
                cell_d_min = np.zeros(len(vi), dtype=np.float32)
                cell_d_mean = np.zeros(len(vi), dtype=np.float32)
                cell_d_diff = np.zeros(len(vi), dtype=np.float32)
                hc = cm_idx >= 0
                if hc.any():
                    hi = np.flatnonzero(hc)
                    da = dm.dep_cen_common[ia_v[hi], cm_idx[hi]]
                    db = dm.dep_cen_common[ib_v[hi], cm_idx[hi]]
                    cell_d_min[hi] = np.minimum(da, db)
                    cell_d_mean[hi] = 0.5 * (da + db)
                    cell_d_diff[hi] = np.abs(da - db)

                dep_part[vi] = np.column_stack([
                    m_dep["cos"], m_dep["l2"], has_d,
                    in_min, in_mean, mu_min, mu_mean, ex_min, ex_mean, cn_min, cn_mean,
                    cell_d_min, cell_d_mean, cell_d_diff,
                ])

            blocks["ctx_omics"][rows] = np.column_stack([pf_c, st_sel, dep_part])

    for name, mat in blocks.items():
        blocks[name] = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    return blocks


def assign_orthogroup_folds(
    og_a: list[str],
    og_b: list[str],
    *,
    n_folds: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically pack orthogroups into `n_folds` load-balanced buckets (unsupervised)."""
    counts: dict[str, int] = {}
    for o in og_a:
        counts[o] = counts.get(o, 0) + 1
    for o in og_b:
        counts[o] = counts.get(o, 0) + 1

    ordered = sorted(
        counts.items(),
        key=lambda kv: (-kv[1], hashlib.blake2b(f"{seed}|{kv[0]}".encode(), digest_size=8).digest()),
    )
    loads = [0] * n_folds
    og_to_fold: dict[str, int] = {}
    for og, cnt in ordered:
        f = int(np.argmin(loads))
        og_to_fold[og] = f
        loads[f] += cnt

    fa = np.fromiter((og_to_fold[o] for o in og_a), dtype=np.int8, count=len(og_a))
    fb = np.fromiter((og_to_fold[o] for o in og_b), dtype=np.int8, count=len(og_b))
    return fa, fb


@dataclass
class _FittedExpert:
    keep_cols: np.ndarray
    clf: LGBMClassifier | None
    reg: LGBMRegressor | None
    const_cls: float = 0.0
    const_reg: float = 0.0

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(X)
        if n == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        Xs = X[:, self.keep_cols]
        if self.clf is not None:
            p = np.clip(self.clf.predict_proba(Xs)[:, 1], 1e-5, 1.0 - 1e-5)
            c_out = sp_logit(p).astype(np.float64)
        else:
            c_out = np.full(n, self.const_cls, dtype=np.float64)
        if self.reg is not None:
            r_out = self.reg.predict(Xs).astype(np.float64)
        else:
            r_out = np.full(n, self.const_reg, dtype=np.float64)
        return c_out, r_out


@dataclass
class _MetaStacker:
    col_indices: np.ndarray
    mu: np.ndarray | None
    sd: np.ndarray | None
    cls_w: np.ndarray | None
    cls_b: float
    meta_r: Ridge | None
    sc_c: float
    sc_r: float
    epi_blend: float
    fallback_cls_idx: int
    fallback_reg_idx: int

    def predict(self, Z: np.ndarray) -> np.ndarray:
        if len(Z) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.cls_w is not None and self.meta_r is not None and self.mu is not None and self.sd is not None:
            zt = (Z[:, self.col_indices] - self.mu) / self.sd
            p_c = zt @ self.cls_w + self.cls_b
            p_r = self.meta_r.predict(zt)
            pred = p_c / self.sc_c + self.epi_blend * (p_r / self.sc_r)
        else:
            pred = Z[:, self.fallback_cls_idx] / self.sc_c + self.epi_blend * (Z[:, self.fallback_reg_idx] / self.sc_r)
        return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _fit_nonneg_logistic(
    Zs: np.ndarray,
    y: np.ndarray,
    w_meta: np.ndarray,
    l2_reg: float = 20.0,
) -> tuple[np.ndarray, float]:
    """Fit convex L2-regularized non-negative logistic regression via L-BFGS-B."""
    d = Zs.shape[1]
    yf = y.astype(np.float64, copy=False)
    p0 = float(np.clip(np.average(yf, weights=w_meta), 1e-5, 1.0 - 1e-5))
    init = np.zeros(d + 1, dtype=np.float64)
    init[0] = float(sp_logit(p0))
    init[1:] = 1.0 / max(d, 1)

    def _obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b, w = theta[0], theta[1:]
        logits = Zs @ w + b
        loss = float(np.dot(w_meta, np.logaddexp(0.0, logits) - yf * logits) + 0.5 * l2_reg * np.dot(w, w))
        err = w_meta * (sp_expit(logits) - yf)
        grad = np.empty_like(theta)
        grad[0] = float(err.sum())
        grad[1:] = Zs.T @ err + l2_reg * w
        return loss, grad

    bounds = [(None, None)] + [(0.0, None)] * d
    res = minimize(_obj_grad, init, method="L-BFGS-B", jac=True, bounds=bounds)
    return res.x[1:].copy(), float(res.x[0])


def _fit_meta_stacker(
    Z_oof: np.ndarray,
    y: np.ndarray,
    epi: np.ndarray,
    w: np.ndarray,
    col_indices: np.ndarray,
    epi_blend: float,
    fallback_cls_idx: int,
    fallback_reg_idx: int,
) -> _MetaStacker:
    n = len(Z_oof)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n >= 40 and n_pos >= 5 and n_neg >= 5:
        Zm = Z_oof[:, col_indices]
        mu = Zm.mean(axis=0)
        sd = Zm.std(axis=0) + 1e-6
        Zs = (Zm - mu) / sd
        # Scale sample weights to a fixed total mass so L2 regularization stays size-invariant.
        w_sum = max(float(w.sum()), 1e-8)
        w_meta = (w * (10_000.0 / w_sum)).astype(np.float64)
        cls_w, cls_b = _fit_nonneg_logistic(Zs, y, w_meta, l2_reg=20.0)
        meta_r = Ridge(alpha=200.0, positive=True).fit(Zs, epi, sample_weight=w_meta)
        sc_c = max(float((Zs @ cls_w + cls_b).std()), 1e-6)
        sc_r = max(float(meta_r.predict(Zs).std()), 1e-6)
        return _MetaStacker(
            col_indices=col_indices,
            mu=mu,
            sd=sd,
            cls_w=cls_w,
            cls_b=cls_b,
            meta_r=meta_r,
            sc_c=sc_c,
            sc_r=sc_r,
            epi_blend=epi_blend,
            fallback_cls_idx=fallback_cls_idx,
            fallback_reg_idx=fallback_reg_idx,
        )

    sc_c = max(float(Z_oof[:, fallback_cls_idx].std()), 1e-6) if n > 1 else 1.0
    sc_r = max(float(Z_oof[:, fallback_reg_idx].std()), 1e-6) if n > 1 else 1.0
    return _MetaStacker(
        col_indices=col_indices,
        mu=None,
        sd=None,
        cls_w=None,
        cls_b=0.0,
        meta_r=None,
        sc_c=sc_c,
        sc_r=sc_r,
        epi_blend=epi_blend,
        fallback_cls_idx=fallback_cls_idx,
        fallback_reg_idx=fallback_reg_idx,
    )


@dataclass
class ELISLModel:
    """ELISL Early-Late Integrated LightGBM ensemble with full-coverage orthogroup OOF stacking."""

    universal_only: bool = False
    seed: int = 42
    n_folds: int = 4
    n_estimators_cls: int = 300
    n_estimators_reg: int = 260
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 100
    colsample_bytree: float = 0.75
    subsample: float = 0.8
    reg_alpha: float = 0.5
    reg_lambda: float = 5.0
    huber_alpha: float = 1.5
    subsample_for_bin: int = 300_000
    epi_blend: float = 0.50
    n_jobs: int = 16

    h_ctx_: HumanCellContext | None = field(default=None, init=False, repr=False)
    esmc_svd_: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    func_svd_: dict[str, np.ndarray] | None = field(default=None, init=False, repr=False)
    hctx_low_alts_: tuple[sp_mat.csr_matrix, np.ndarray, sp_mat.csr_matrix, np.ndarray] | None = field(
        default=None, init=False, repr=False
    )
    mod_names_: list[str] = field(default_factory=list, init=False)
    expert_names_: list[str] = field(default_factory=list, init=False)
    block_dims_: dict[str, int] = field(default_factory=dict, init=False)
    experts_: dict[str, _FittedExpert] = field(default_factory=dict, init=False, repr=False)
    meta_global_: _MetaStacker | None = field(default=None, init=False, repr=False)
    meta_human_: _MetaStacker | None = field(default=None, init=False, repr=False)
    meta_nonhuman_: _MetaStacker | None = field(default=None, init=False, repr=False)
    fit_rows_: int = field(default=0, init=False)
    oof_covered_rows_: int = field(default=0, init=False)

    def _active_columns(self, X: np.ndarray) -> np.ndarray:
        span = X.max(axis=0) - X.min(axis=0)
        keep = np.flatnonzero(span > 1e-7)
        if len(keep) == 0:
            return np.array([0], dtype=np.int32)
        return keep.astype(np.int32)

    def _fit_lgbm_pair(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epi: np.ndarray,
        w: np.ndarray,
        rs: int,
    ) -> _FittedExpert:
        keep = self._active_columns(X)
        Xs = X[:, keep]
        n = len(Xs)
        min_child = min(self.min_child_samples, max(5, n // 40))
        pos = int(y.sum())
        neg = n - pos

        clf: LGBMClassifier | None = None
        const_cls = 0.0
        if pos >= 2 and neg >= 2:
            clf = LGBMClassifier(
                n_estimators=self.n_estimators_cls,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_child_samples=min_child,
                colsample_bytree=self.colsample_bytree,
                subsample=self.subsample,
                subsample_freq=1,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                subsample_for_bin=self.subsample_for_bin,
                n_jobs=self.n_jobs,
                random_state=rs,
                verbose=-1,
            ).fit(Xs, y, sample_weight=w)
        else:
            p0 = float(np.clip((pos + 1e-3) / (n + 2e-3), 1e-5, 1.0 - 1e-5))
            const_cls = float(sp_logit(p0))

        reg: LGBMRegressor | None = None
        const_reg = float(np.average(epi, weights=w)) if n > 0 and float(w.sum()) > 0 else 0.0
        if n >= 10 and float(epi.max() - epi.min()) > 1e-7:
            reg = LGBMRegressor(
                n_estimators=self.n_estimators_reg,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_child_samples=min_child,
                colsample_bytree=self.colsample_bytree,
                subsample=self.subsample,
                subsample_freq=1,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                subsample_for_bin=self.subsample_for_bin,
                objective="huber",
                alpha=self.huber_alpha,
                n_jobs=self.n_jobs,
                random_state=rs + 13,
                verbose=-1,
            ).fit(Xs, epi, sample_weight=w)

        return _FittedExpert(keep_cols=keep, clf=clf, reg=reg, const_cls=const_cls, const_reg=const_reg)

    def _fit_expert_with_oof(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epi: np.ndarray,
        w: np.ndarray,
        fa: np.ndarray,
        fb: np.ndarray,
        row_mask: np.ndarray | None,
        ei: int,
    ) -> tuple[_FittedExpert, np.ndarray, np.ndarray, np.ndarray]:
        """Train full-coverage orthogroup-grouped OOF folds plus a 100%-data full expert."""
        n = len(X)
        oof_cls_sum = np.zeros(n, dtype=np.float64)
        oof_reg_sum = np.zeros(n, dtype=np.float64)
        oof_cnt = np.zeros(n, dtype=np.int32)

        eligible = np.ones(n, dtype=bool) if row_mask is None else row_mask
        for fold in range(self.n_folds):
            # Hold out all orthogroups in `fold`; every pair is scored when >=1 endpoint is held out
            # (strict CV3 for diagonal pairs, symmetric 2-fold average for off-diagonal pairs).
            m_trn = eligible & (fa != fold) & (fb != fold)
            m_val = eligible & ((fa == fold) | (fb == fold))
            if int(m_trn.sum()) < 20 or int(m_val.sum()) < 1:
                continue
            exp_fold = self._fit_lgbm_pair(
                X[m_trn], y[m_trn], epi[m_trn], w[m_trn], rs=self.seed + 97 * ei + 19 * fold
            )
            c_v, r_v = exp_fold.predict(X[m_val])
            oof_cls_sum[m_val] += c_v
            oof_reg_sum[m_val] += r_v
            oof_cnt[m_val] += 1

        # Fit final expert on 100% of eligible training rows.
        if row_mask is None:
            full_exp = self._fit_lgbm_pair(X, y, epi, w, rs=self.seed + 97 * ei + 7919)
        elif int(eligible.sum()) >= 20:
            full_exp = self._fit_lgbm_pair(
                X[eligible], y[eligible], epi[eligible], w[eligible], rs=self.seed + 97 * ei + 7919
            )
        else:
            full_exp = _FittedExpert(keep_cols=np.array([0], dtype=np.int32), clf=None, reg=None)

        covered = oof_cnt > 0
        oof_cls = np.zeros(n, dtype=np.float64)
        oof_reg = np.zeros(n, dtype=np.float64)
        oof_cls[covered] = oof_cls_sum[covered] / oof_cnt[covered]
        oof_reg[covered] = oof_reg_sum[covered] / oof_cnt[covered]
        return full_exp, oof_cls, oof_reg, covered

    def fit(self, store: ELISLStore, tr_df: pl.DataFrame) -> ELISLModel:
        """Fit ELISL on 100% of `tr_df` rows with zero data discarding."""
        tr_full, w_tr, epi_tr = prepare_signed_training_data(tr_df)
        n = len(tr_full)
        self.fit_rows_ = n
        y_tr = tr_full["label"].to_numpy().astype(np.int32)
        sp_arr = tr_full["species"].to_numpy()
        is_human = sp_arr == "human"

        tr_h_sub = tr_full.filter(pl.col("species") == "human")
        tr_h_genes = set(tr_h_sub["gene_a"].to_list()) | set(tr_h_sub["gene_b"].to_list())
        self.h_ctx_ = None if self.universal_only else load_human_cell_context(tr_h_genes if len(tr_h_genes) >= 32 else None)
        self.esmc_svd_ = fit_shared_esmc_svd(store, tr_full, seed=self.seed)
        self.func_svd_ = None if self.universal_only else fit_joint_func_svd(store, tr_full, seed=self.seed)

        self.hctx_low_alts_ = None
        if not self.universal_only and self.h_ctx_ is not None and "human" in store.sp_data:
            dm = store.sp_data["human"].get("depmap")
            if dm is not None:
                self.hctx_low_alts_ = _build_hctx_low_alterations(self.h_ctx_, dm, store.sp_data["human"]["genes"])

        b_tr = extract_feature_blocks(
            tr_full, store, self.esmc_svd_, self.func_svd_, self.h_ctx_, self.hctx_low_alts_, self.universal_only
        )
        self.mod_names_ = list(b_tr.keys())
        self.expert_names_ = [*self.mod_names_, "early"]
        self.block_dims_ = {m: int(b_tr[m].shape[1]) for m in self.mod_names_}
        self.block_dims_["early"] = sum(self.block_dims_.values())

        og_a = tr_full["og_a"].to_list() if "og_a" in tr_full.columns else tr_full["gene_a"].to_list()
        og_b = tr_full["og_b"].to_list() if "og_b" in tr_full.columns else tr_full["gene_b"].to_list()
        fa, fb = assign_orthogroup_folds(og_a, og_b, n_folds=self.n_folds, seed=self.seed)

        n_exp = len(self.expert_names_)
        oof_cls = np.zeros((n, n_exp), dtype=np.float64)
        oof_reg = np.zeros((n, n_exp), dtype=np.float64)
        any_cov = np.zeros(n, dtype=bool)
        self.experts_ = {}

        for ei, mname in enumerate(self.mod_names_):
            # Train human-only `ctx_omics` strictly on human rows so non-human zeros never dilute splits.
            rmask = is_human if mname == "ctx_omics" else None
            exp_m, oc, or_, cov = self._fit_expert_with_oof(b_tr[mname], y_tr, epi_tr, w_tr, fa, fb, rmask, ei)
            self.experts_[mname] = exp_m
            oof_cls[:, ei] = oc
            oof_reg[:, ei] = or_
            if rmask is None:
                any_cov |= cov

        X_early_tr = np.hstack([b_tr[m] for m in self.mod_names_])
        del b_tr
        early_idx = n_exp - 1
        exp_e, oc_e, or_e, cov_e = self._fit_expert_with_oof(
            X_early_tr, y_tr, epi_tr, w_tr, fa, fb, None, early_idx
        )
        del X_early_tr
        self.experts_["early"] = exp_e
        oof_cls[:, early_idx] = oc_e
        oof_reg[:, early_idx] = or_e
        any_cov |= cov_e
        self.oof_covered_rows_ = int(any_cov.sum())

        Z_oof = np.hstack([oof_cls, oof_reg])
        all_cols = np.arange(2 * n_exp, dtype=np.int32)
        fb_cls, fb_reg = early_idx, n_exp + early_idx

        self.meta_global_ = None
        self.meta_human_ = None
        self.meta_nonhuman_ = None

        has_ctx = "ctx_omics" in self.mod_names_
        has_both_groups = has_ctx and int((is_human & any_cov).sum()) >= 40 and int(((~is_human) & any_cov).sum()) >= 40
        if has_both_groups:
            ctx_i = self.expert_names_.index("ctx_omics")
            nh_exp_idx = [i for i in range(n_exp) if i != ctx_i]
            nh_cols = np.asarray(nh_exp_idx + [n_exp + i for i in nh_exp_idx], dtype=np.int32)
            mh = is_human & any_cov
            mnh = (~is_human) & any_cov
            self.meta_human_ = _fit_meta_stacker(
                Z_oof[mh], y_tr[mh], epi_tr[mh], w_tr[mh], all_cols, self.epi_blend, fb_cls, fb_reg
            )
            self.meta_nonhuman_ = _fit_meta_stacker(
                Z_oof[mnh], y_tr[mnh], epi_tr[mnh], w_tr[mnh], nh_cols, self.epi_blend, fb_cls, fb_reg
            )
        else:
            use_cols = all_cols
            if has_ctx and not is_human.any():
                ctx_i = self.expert_names_.index("ctx_omics")
                nh_exp_idx = [i for i in range(n_exp) if i != ctx_i]
                use_cols = np.asarray(nh_exp_idx + [n_exp + i for i in nh_exp_idx], dtype=np.int32)
            self.meta_global_ = _fit_meta_stacker(
                Z_oof[any_cov], y_tr[any_cov], epi_tr[any_cov], w_tr[any_cov], use_cols, self.epi_blend, fb_cls, fb_reg
            )
        return self

    def predict(self, store: ELISLStore, te_df: pl.DataFrame) -> np.ndarray:
        """Predict SL scores for all rows in `te_df`."""
        n = len(te_df)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        b_te = extract_feature_blocks(
            te_df, store, self.esmc_svd_, self.func_svd_, self.h_ctx_, self.hctx_low_alts_, self.universal_only
        )
        n_exp = len(self.expert_names_)
        te_cls = np.zeros((n, n_exp), dtype=np.float64)
        te_reg = np.zeros((n, n_exp), dtype=np.float64)

        for ei, mname in enumerate(self.mod_names_):
            c_t, r_t = self.experts_[mname].predict(b_te[mname])
            te_cls[:, ei] = c_t
            te_reg[:, ei] = r_t

        X_early_te = np.hstack([b_te[m] for m in self.mod_names_])
        del b_te
        early_idx = n_exp - 1
        c_e, r_e = self.experts_["early"].predict(X_early_te)
        del X_early_te
        te_cls[:, early_idx] = c_e
        te_reg[:, early_idx] = r_e

        Z_te = np.hstack([te_cls, te_reg])
        if self.meta_human_ is not None and self.meta_nonhuman_ is not None:
            is_h = te_df["species"].to_numpy() == "human"
            pred = np.empty(n, dtype=np.float64)
            if is_h.any():
                pred[is_h] = self.meta_human_.predict(Z_te[is_h])
            if (~is_h).any():
                pred[~is_h] = self.meta_nonhuman_.predict(Z_te[~is_h])
            return pred

        assert self.meta_global_ is not None
        return self.meta_global_.predict(Z_te)
