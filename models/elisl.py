#!/usr/bin/env python3
"""ELISL (Bioinformatics 2024/2025) implementation for the SLB 1 strict-CV3 benchmark.

Reference:
  ELISL: Early-Late Integrated Synthetic Lethality prediction with forest ensembles
  across multi-omics biological modalities (Bioinformatics 2024/2025).

SLB 1 Strict-CV3 & Zero-Leakage Architecture:
  - Four strictly symmetric biological modality blocks (zero gene IDs, zero single-gene
    fitness inputs, zero test/val leakage):
      1. Sequence / Evolution (`seq`): exact full-dimensional `esmc_6b` (2560d) cosine
         & L2 distance, shared cross-species 32d TruncatedSVD cosine, L2, and top-16
         Hadamard (`u * v`) & L1 difference (`|u - v|`), plus Ensembl `paralog` and
         `diamond` sequence identities.
      2. Functional (`func`): `go_svd` cosine, L2 & top-12 `u * v` / `|u - v|` (CV3),
         `domain_svd` cosine & L2, GO Jaccard, shared GO count & information-content
         Adamic-Adar overlap, shared protein complex, shared Reactome pathway, and
         shared InterPro Jaccard & count.
      3. Network (`net`): direct physical PPI edge, STRING weight, `ppi_emb` cosine & L2,
         `string_emb` cosine & L2, and exact sparse-CSR 2-hop common PPI neighbor count,
         Jaccard, topological overlap, and Adamic-Adar index (plus 2-hop STRING overlap).
      4. Expression (`expr`): species expression (`expr_gtex` human, `expr_scer_ymc` scer,
         `expr_spom_cc` spom) coverage, cosine, L2, and top-12 `u * v` / `|u - v|` (CV3),
         zero-filled gracefully when a species lacks an expression table.
  - Early + Late Stacking:
      Trains 4 modality-specific LightGBM classifiers (`seq`, `func`, `net`, `expr`) +
      1 early-concatenated LightGBM classifier (`early`) (`n_estimators=400`,
      `learning_rate=0.05`, `num_leaves=31`, `colsample_bytree=0.8`, `subsample=0.8`,
      `n_jobs=6`), combined via a 3-fold family-grouped OOF regularized
      `LogisticRegression` late-fusion meta-stacker.
  - Cross-Species Zero-Shot (`xspecies`):
      Trains strictly on non-human `xspecies_train` pairs using species-aligned universal
      features (omitting per-species SVD coordinate axes) with the shared `esmc_6b` 32d
      SVD fit exclusively on non-human genes, then evaluates zero-shot on human
      `xspecies_test`.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any
import warnings

# Enforce CPU-only execution and 6-core thread cap before numerical library imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightgbm import LGBMClassifier
import numpy as np
import polars as pl
import scipy.sparse as sp_mat
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sl.data import ALL_SPECIES, HEADLINE_SPECIES, load_families, load_split
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

MODALITY_NAMES: tuple[str, ...] = ("seq", "func", "net", "expr")
EXPERT_NAMES: tuple[str, ...] = ("seq", "func", "net", "expr", "early")

SPECIES_EXPR_VIEW: dict[str, str] = {
    "human": "expr_gtex",
    "scer": "expr_scer_ymc",
    "spom": "expr_spom_cc",
}

ESMC_SVD_DIM = 32
ESMC_PAIR_K = 16
FUNC_PAIR_K = 12
EXPR_PAIR_K = 12
PAIR_CHUNK = 65_536
MAX_TRAIN_PAIRS = 250_000


# ---------------------------------------------------------------------------
# 1. Multi-Species Label-Free Biological Feature & Graph Universe
# ---------------------------------------------------------------------------


@dataclass
class SpeciesBioData:
    species: str
    genes: list[str]
    g2i: dict[str, int]
    esmc_raw: np.ndarray | None
    esmc_cov: np.ndarray
    go_svd: np.ndarray | None
    go_svd_cov: np.ndarray
    dom_svd: np.ndarray | None
    dom_svd_cov: np.ndarray
    ppi_emb: np.ndarray | None
    ppi_emb_cov: np.ndarray
    str_emb: np.ndarray | None
    str_emb_cov: np.ndarray
    expr_emb: np.ndarray | None
    expr_cov: np.ndarray
    # Sparse symmetric networks (sorted CSR)
    a_ppi_bin: sp_mat.csr_matrix
    a_ppi_aa: sp_mat.csr_matrix
    u_ppi: sp_mat.csr_matrix
    ppi_deg: np.ndarray
    w_string: sp_mat.csr_matrix
    a_str_aa: sp_mat.csr_matrix
    u_string: sp_mat.csr_matrix
    w_paralog: sp_mat.csr_matrix
    w_diamond: sp_mat.csr_matrix
    # Sparse gene-set incidence matrices (sorted CSR)
    m_go: sp_mat.csr_matrix
    m_go_aa: sp_mat.csr_matrix
    go_sizes: np.ndarray
    m_comp: sp_mat.csr_matrix
    comp_sizes: np.ndarray
    m_react: sp_mat.csr_matrix
    react_sizes: np.ndarray
    m_ipr: sp_mat.csr_matrix
    ipr_sizes: np.ndarray


def _cov_mask(mat: np.ndarray | None, n: int) -> np.ndarray:
    if mat is None or mat.shape[1] == 0:
        return np.zeros(n, dtype=np.float32)
    return (np.linalg.norm(mat, axis=1) > 0.5).astype(np.float32)


def _build_sym_csr(
    edges: dict[tuple[str, str], float],
    g2i: dict[str, int],
    n: int,
    binary: bool = False,
) -> sp_mat.csr_matrix:
    if not edges or n == 0:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    u_list: list[int] = []
    v_list: list[int] = []
    w_list: list[float] = []
    for (a, b), w in edges.items():
        ia = g2i.get(a)
        ib = g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            u_list.append(ia)
            v_list.append(ib)
            w_list.append(1.0 if binary else float(w))
    if not u_list:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    u = np.asarray(u_list, dtype=np.int32)
    v = np.asarray(v_list, dtype=np.int32)
    w_arr = np.asarray(w_list, dtype=np.float32)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    vals = np.concatenate([w_arr, w_arr])
    mat = sp_mat.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates()
    if binary and mat.nnz > 0:
        mat.data[:] = 1.0
    mat.sort_indices()
    return mat


def _row_unit_csr(mat: sp_mat.csr_matrix) -> sp_mat.csr_matrix:
    if mat.nnz == 0:
        return mat
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    inv = np.where(norms > 0.0, 1.0 / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    out = (sp_mat.diags(inv) @ mat).tocsr()
    out.sort_indices()
    return out


def _adamic_adar_right_scaled_csr(mat: sp_mat.csr_matrix) -> sp_mat.csr_matrix:
    """Scale column `z` by `1 / sqrt(log(1 + deg(z)))` so `(A[a] . A[b])` equals Adamic-Adar."""
    if mat.nnz == 0:
        return mat
    deg = np.asarray(mat.sum(axis=0)).ravel().astype(np.float32)
    inv_sqrt_log = np.where(
        deg > 0.0,
        1.0 / np.sqrt(np.log1p(np.maximum(deg, 1.0))),
        0.0,
    ).astype(np.float32)
    out = (mat @ sp_mat.diags(inv_sqrt_log)).tocsr()
    out.sort_indices()
    return out


def _build_set_csr(
    gene_sets: dict[str, set[str]],
    g2i: dict[str, int],
    n: int,
    with_aa: bool = False,
) -> tuple[sp_mat.csr_matrix, np.ndarray, sp_mat.csr_matrix | None]:
    if not gene_sets or n == 0:
        empty = sp_mat.csr_matrix((n, 0), dtype=np.float32)
        return empty, np.zeros(n, dtype=np.float32), (empty if with_aa else None)
    term_map: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for g, terms in sorted(gene_sets.items()):
        ig = g2i.get(g)
        if ig is None or not terms:
            continue
        for t in sorted(terms):
            it = term_map.get(t)
            if it is None:
                it = len(term_map)
                term_map[t] = it
            rows.append(ig)
            cols.append(it)
    if not rows:
        empty = sp_mat.csr_matrix((n, 0), dtype=np.float32)
        return empty, np.zeros(n, dtype=np.float32), (empty if with_aa else None)
    vals = np.ones(len(rows), dtype=np.float32)
    mat = sp_mat.coo_matrix(
        (vals, (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n, len(term_map)),
        dtype=np.float32,
    ).tocsr()
    mat.sum_duplicates()
    if mat.nnz > 0:
        mat.data[:] = 1.0
    mat.sort_indices()
    sizes = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    mat_aa = _adamic_adar_right_scaled_csr(mat) if with_aa else None
    return mat, sizes, mat_aa


def load_bio_universe(splits: dict[str, pl.DataFrame]) -> dict[str, SpeciesBioData]:
    """Load label-free multi-species embeddings, gene sets, and interaction graphs once."""
    t0 = time.perf_counter()
    assayed_by_sp: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    for df in splits.values():
        for sp_key, grp in df.group_by("species"):
            sp = sp_key[0] if isinstance(sp_key, tuple) else sp_key
            if sp in assayed_by_sp:
                assayed_by_sp[sp].update(grp["gene_a"].to_list())
                assayed_by_sp[sp].update(grp["gene_b"].to_list())

    universe: dict[str, SpeciesBioData] = {}
    for sp in ALL_SPECIES:
        ppi = load_pair_edges(sp, "ppi")
        string = load_pair_edges(sp, "string")
        paralog = load_pair_edges(sp, "paralog")
        diamond = load_pair_edges(sp, "diamond")

        # Include all assayed genes plus full 1-hop PPI/STRING interactome nodes
        # so 2-hop common neighbors, Jaccard, and Adamic-Adar degrees are exact.
        seed = assayed_by_sp[sp]
        graph_genes = set(seed)
        for a, b in ppi:
            graph_genes.add(a)
            graph_genes.add(b)
        for a, b in string:
            if a in seed or b in seed:
                graph_genes.add(a)
                graph_genes.add(b)

        genes = sorted(graph_genes)
        g2i = {g: i for i, g in enumerate(genes)}
        n = len(genes)

        views = ["esmc_6b", "go_svd", "domain_svd", "ppi_emb", "string_emb"]
        expr_view = SPECIES_EXPR_VIEW.get(sp)
        if expr_view is not None:
            views.append(expr_view)

        _, embs = load_gene_embeddings(sp, views, genes=genes, pca_dim=None)
        esmc_raw = embs.get("esmc_6b")
        go_svd = embs.get("go_svd")
        dom_svd = embs.get("domain_svd")
        ppi_emb = embs.get("ppi_emb")
        str_emb = embs.get("string_emb")
        expr_emb = embs.get(expr_view) if expr_view is not None else None

        a_ppi_bin = _build_sym_csr(ppi, g2i, n, binary=True)
        a_ppi_aa = _adamic_adar_right_scaled_csr(a_ppi_bin)
        u_ppi = _row_unit_csr(a_ppi_bin)
        ppi_deg = np.asarray(a_ppi_bin.sum(axis=1)).ravel().astype(np.float32)

        w_string = _build_sym_csr(string, g2i, n, binary=False)
        a_str_aa = _adamic_adar_right_scaled_csr(w_string)
        u_string = _row_unit_csr(w_string)

        w_paralog = _build_sym_csr(paralog, g2i, n, binary=False)
        w_diamond = _build_sym_csr(diamond, g2i, n, binary=False)

        m_go, go_sizes, m_go_aa = _build_set_csr(load_gene_sets(sp, "go"), g2i, n, with_aa=True)
        m_comp, comp_sizes, _ = _build_set_csr(load_gene_sets(sp, "complexes"), g2i, n)
        m_react, react_sizes, _ = _build_set_csr(load_gene_sets(sp, "reactome"), g2i, n)
        m_ipr, ipr_sizes, _ = _build_set_csr(load_gene_sets(sp, "interpro"), g2i, n)

        assert m_go_aa is not None
        universe[sp] = SpeciesBioData(
            species=sp,
            genes=genes,
            g2i=g2i,
            esmc_raw=esmc_raw,
            esmc_cov=_cov_mask(esmc_raw, n),
            go_svd=go_svd,
            go_svd_cov=_cov_mask(go_svd, n),
            dom_svd=dom_svd,
            dom_svd_cov=_cov_mask(dom_svd, n),
            ppi_emb=ppi_emb,
            ppi_emb_cov=_cov_mask(ppi_emb, n),
            str_emb=str_emb,
            str_emb_cov=_cov_mask(str_emb, n),
            expr_emb=expr_emb,
            expr_cov=_cov_mask(expr_emb, n),
            a_ppi_bin=a_ppi_bin,
            a_ppi_aa=a_ppi_aa,
            u_ppi=u_ppi,
            ppi_deg=ppi_deg,
            w_string=w_string,
            a_str_aa=a_str_aa,
            u_string=u_string,
            w_paralog=w_paralog,
            w_diamond=w_diamond,
            m_go=m_go,
            m_go_aa=m_go_aa,
            go_sizes=go_sizes,
            m_comp=m_comp,
            comp_sizes=comp_sizes,
            m_react=m_react,
            react_sizes=react_sizes,
            m_ipr=m_ipr,
            ipr_sizes=ipr_sizes,
        )

    tot_genes = sum(len(b.genes) for b in universe.values())
    print(f"[ELISL] Loaded multi-species universe ({len(universe)} species, {tot_genes:,d} nodes) in {time.perf_counter() - t0:.1f}s")
    return universe


# ---------------------------------------------------------------------------
# 2. Leak-Free Shared Cross-Species 32d TruncatedSVD on `esmc_6b`
# ---------------------------------------------------------------------------


@dataclass
class SharedESMCProjector:
    by_species_scaled: dict[str, np.ndarray]  # (N_sp, 32) standardized SVD coords (0 if uncovered)
    by_species_unit: dict[str, np.ndarray]    # (N_sp, 32) unit-norm SVD coords (0 if uncovered)


def fit_shared_esmc_svd(
    universe: dict[str, SpeciesBioData],
    train_df: pl.DataFrame,
    holdout_dfs: list[pl.DataFrame],
    fit_species: tuple[str, ...],
    exclude_cv3_holdout_fams: bool = True,
    n_components: int = ESMC_SVD_DIM,
    seed: int = 42,
) -> SharedESMCProjector:
    """Fit ONE shared 32d `esmc_6b` TruncatedSVD strictly on non-holdout training genes."""
    rng = np.random.default_rng(seed)

    holdout_by_sp: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    if exclude_cv3_holdout_fams:
        fam_df = load_families()
        for sp_key, grp in fam_df.filter(pl.col("split").is_in(["val", "test"])).group_by("species"):
            sp = sp_key[0] if isinstance(sp_key, tuple) else sp_key
            if sp in holdout_by_sp:
                holdout_by_sp[sp].update(grp["gene"].to_list())
    for hdf in holdout_dfs:
        for sp_key, grp in hdf.group_by("species"):
            sp = sp_key[0] if isinstance(sp_key, tuple) else sp_key
            if sp in holdout_by_sp:
                holdout_by_sp[sp].update(grp["gene_a"].to_list())
                holdout_by_sp[sp].update(grp["gene_b"].to_list())

    train_by_sp: dict[str, set[str]] = {sp: set() for sp in fit_species}
    for sp_key, grp in train_df.group_by("species"):
        sp = sp_key[0] if isinstance(sp_key, tuple) else sp_key
        if sp in train_by_sp:
            train_by_sp[sp].update(grp["gene_a"].to_list())
            train_by_sp[sp].update(grp["gene_b"].to_list())

    fit_blocks: list[np.ndarray] = []
    for sp in fit_species:
        bio = universe[sp]
        if bio.esmc_raw is None or bio.esmc_raw.shape[1] == 0:
            continue
        clean_genes = sorted(train_by_sp[sp] - holdout_by_sp[sp])
        # Programmatic zero-leakage check
        assert not (set(clean_genes) & holdout_by_sp[sp]), f"Holdout gene leak in {sp}!"
        idx = [bio.g2i[g] for g in clean_genes if g in bio.g2i and bio.esmc_cov[bio.g2i[g]] > 0.5]
        if not idx:
            continue
        mat = bio.esmc_raw[np.asarray(idx, dtype=np.int32)]
        if len(mat) > 3000:
            pick = rng.choice(len(mat), size=3000, replace=False)
            fit_blocks.append(mat[pick])
        else:
            fit_blocks.append(mat)

    if not fit_blocks:
        raise RuntimeError("No valid training genes found to fit shared esmc_6b SVD.")

    x_fit = np.vstack(fit_blocks).astype(np.float32)
    mu = x_fit.mean(axis=0, keepdims=True).astype(np.float32)
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=seed)
    z_fit = svd.fit_transform(x_fit - mu).astype(np.float32)
    comp_t = svd.components_.T.astype(np.float32)
    sd = np.maximum(z_fit.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    by_scaled: dict[str, np.ndarray] = {}
    by_unit: dict[str, np.ndarray] = {}
    for sp in ALL_SPECIES:
        bio = universe[sp]
        n = len(bio.genes)
        if bio.esmc_raw is None or bio.esmc_raw.shape[1] == 0:
            by_scaled[sp] = np.zeros((n, n_components), dtype=np.float32)
            by_unit[sp] = np.zeros((n, n_components), dtype=np.float32)
            continue
        cov = bio.esmc_cov[:, None]
        # Transform only covered rows to save compute on graph-only nodes
        z_sp = np.zeros((n, n_components), dtype=np.float32)
        valid = np.flatnonzero(bio.esmc_cov > 0.5)
        if len(valid) > 0:
            proj = ((bio.esmc_raw[valid] - mu) @ comp_t) / sd
            z_sp[valid] = proj.astype(np.float32)
        z_sp *= cov
        norms = np.maximum(np.linalg.norm(z_sp, axis=1, keepdims=True), 1e-8)
        z_unit = np.where(cov > 0.5, z_sp / norms, 0.0).astype(np.float32)
        by_scaled[sp] = z_sp
        by_unit[sp] = z_unit

    return SharedESMCProjector(by_species_scaled=by_scaled, by_species_unit=by_unit)


# ---------------------------------------------------------------------------
# 3. Vectorized Symmetric 4-Modality Feature Block Extractor
# ---------------------------------------------------------------------------


def _sym_cos_l2(
    mat: np.ndarray | None,
    cov: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = len(ca)
    if mat is None or mat.shape[1] == 0:
        z = np.zeros(m, dtype=np.float32)
        return z, z, z
    both = cov[ca] * cov[cb]
    # Float32 elementwise product is IEEE-754 commutative -> bit-for-bit symmetric
    cos = both * (mat[ca] * mat[cb]).sum(axis=1)
    cos_clip = np.clip(cos, -1.0, 1.0)
    l2 = both * np.sqrt(np.maximum(2.0 - 2.0 * cos_clip, 0.0))
    return both, cos, l2


def _csr_dot_rows(
    mat_a: sp_mat.csr_matrix,
    mat_b: sp_mat.csr_matrix,
    ca: np.ndarray,
    cb: np.ndarray,
) -> np.ndarray:
    if mat_a.shape[1] == 0 or mat_a.nnz == 0 or mat_b.nnz == 0:
        return np.zeros(len(ca), dtype=np.float32)
    return np.asarray(mat_a[ca].multiply(mat_b[cb]).sum(axis=1)).ravel().astype(np.float32)


def extract_modality_blocks(
    df: pl.DataFrame,
    universe: dict[str, SpeciesBioData],
    esmc_proj: SharedESMCProjector,
    universal_only: bool = False,
    swap_ab: bool = False,
) -> dict[str, np.ndarray]:
    """Extract the 4 strictly symmetric ELISL modality feature blocks (`seq`, `func`, `net`, `expr`)."""
    n_rows = len(df)
    d_seq = 5 + 2 * ESMC_PAIR_K + 4  # 41
    d_func = 20 if universal_only else (20 + 2 * FUNC_PAIR_K)  # 44 (cv3) or 20 (xspecies)
    d_net = 17
    d_expr = 7 if universal_only else (7 + 2 * EXPR_PAIR_K)  # 31 (cv3) or 7 (xspecies)

    x_seq = np.zeros((n_rows, d_seq), dtype=np.float32)
    x_func = np.zeros((n_rows, d_func), dtype=np.float32)
    x_net = np.zeros((n_rows, d_net), dtype=np.float32)
    x_expr = np.zeros((n_rows, d_expr), dtype=np.float32)

    col_a = "gene_b" if swap_ab else "gene_a"
    col_b = "gene_a" if swap_ab else "gene_b"

    df_idx = df.select(["species", col_a, col_b]).with_row_index("_ri")
    for sp_key, grp in df_idx.group_by("species", maintain_order=False):
        sp = sp_key[0] if isinstance(sp_key, tuple) else sp_key
        if sp not in universe:
            continue
        bio = universe[sp]
        g2i = bio.g2i
        ri = grp["_ri"].to_numpy()
        ga_list = grp[col_a].to_list()
        gb_list = grp[col_b].to_list()

        ia = np.fromiter((g2i[g] for g in ga_list), dtype=np.int32, count=len(ri))
        ib = np.fromiter((g2i[g] for g in gb_list), dtype=np.int32, count=len(ri))

        z_esm = esmc_proj.by_species_scaled[sp]
        zu_esm = esmc_proj.by_species_unit[sp]

        b_seq = np.zeros((len(ri), d_seq), dtype=np.float32)
        b_func = np.zeros((len(ri), d_func), dtype=np.float32)
        b_net = np.zeros((len(ri), d_net), dtype=np.float32)
        b_expr = np.zeros((len(ri), d_expr), dtype=np.float32)

        for s in range(0, len(ri), PAIR_CHUNK):
            e = min(s + PAIR_CHUNK, len(ri))
            ca = ia[s:e]
            cb = ib[s:e]

            # ---------------- Block 1: Sequence / Evolution ----------------
            both_esm, esm_cos, esm_l2 = _sym_cos_l2(bio.esmc_raw, bio.esmc_cov, ca, cb)
            _, esm_svd_cos, esm_svd_l2 = _sym_cos_l2(zu_esm, bio.esmc_cov, ca, cb)

            ua_esm = z_esm[ca, :ESMC_PAIR_K]
            ub_esm = z_esm[cb, :ESMC_PAIR_K]
            esm_prod = both_esm[:, None] * (ua_esm * ub_esm)
            esm_diff = both_esm[:, None] * np.abs(ua_esm - ub_esm)

            w_para = np.asarray(bio.w_paralog[ca, cb]).ravel().astype(np.float32)
            w_diam = np.asarray(bio.w_diamond[ca, cb]).ravel().astype(np.float32)
            hom_max = np.maximum(w_para, w_diam)
            hom_min = np.minimum(w_para, w_diam)

            b_seq[s:e, 0] = both_esm
            b_seq[s:e, 1] = esm_cos
            b_seq[s:e, 2] = esm_l2
            b_seq[s:e, 3] = esm_svd_cos
            b_seq[s:e, 4] = esm_svd_l2
            c0 = 5
            b_seq[s:e, c0 : c0 + ESMC_PAIR_K] = esm_prod
            c0 += ESMC_PAIR_K
            b_seq[s:e, c0 : c0 + ESMC_PAIR_K] = esm_diff
            c0 += ESMC_PAIR_K
            b_seq[s:e, c0] = w_para
            b_seq[s:e, c0 + 1] = w_diam
            b_seq[s:e, c0 + 2] = hom_max
            b_seq[s:e, c0 + 3] = hom_min

            # ---------------- Block 2: Functional ----------------
            both_go_svd, go_svd_cos, go_svd_l2 = _sym_cos_l2(bio.go_svd, bio.go_svd_cov, ca, cb)
            both_dom_svd, dom_svd_cos, dom_svd_l2 = _sym_cos_l2(bio.dom_svd, bio.dom_svd_cov, ca, cb)

            go_cnt = _csr_dot_rows(bio.m_go, bio.m_go, ca, cb)
            go_aa = _csr_dot_rows(bio.m_go_aa, bio.m_go_aa, ca, cb)
            gsa, gsb = bio.go_sizes[ca], bio.go_sizes[cb]
            go_jac = go_cnt / np.maximum(gsa + gsb - go_cnt, 1.0)
            go_ovl = go_cnt / np.maximum(np.minimum(gsa, gsb), 1.0)

            comp_cnt = _csr_dot_rows(bio.m_comp, bio.m_comp, ca, cb)
            csa, csb = bio.comp_sizes[ca], bio.comp_sizes[cb]
            comp_shared = (comp_cnt > 0.0).astype(np.float32)
            comp_jac = comp_cnt / np.maximum(csa + csb - comp_cnt, 1.0)

            react_cnt = _csr_dot_rows(bio.m_react, bio.m_react, ca, cb)
            rsa, rsb = bio.react_sizes[ca], bio.react_sizes[cb]
            react_shared = (react_cnt > 0.0).astype(np.float32)
            react_jac = react_cnt / np.maximum(rsa + rsb - react_cnt, 1.0)

            ipr_cnt = _csr_dot_rows(bio.m_ipr, bio.m_ipr, ca, cb)
            isa, isb = bio.ipr_sizes[ca], bio.ipr_sizes[cb]
            ipr_jac = ipr_cnt / np.maximum(isa + isb - ipr_cnt, 1.0)
            ipr_ovl = ipr_cnt / np.maximum(np.minimum(isa, isb), 1.0)

            b_func[s:e, 0] = both_go_svd
            b_func[s:e, 1] = go_svd_cos
            b_func[s:e, 2] = go_svd_l2
            b_func[s:e, 3] = both_dom_svd
            b_func[s:e, 4] = dom_svd_cos
            b_func[s:e, 5] = dom_svd_l2
            b_func[s:e, 6] = go_jac
            b_func[s:e, 7] = go_cnt
            b_func[s:e, 8] = np.log1p(np.maximum(go_cnt, 0.0))
            b_func[s:e, 9] = go_ovl
            b_func[s:e, 10] = go_aa
            b_func[s:e, 11] = comp_shared
            b_func[s:e, 12] = comp_cnt
            b_func[s:e, 13] = comp_jac
            b_func[s:e, 14] = react_shared
            b_func[s:e, 15] = react_cnt
            b_func[s:e, 16] = react_jac
            b_func[s:e, 17] = ipr_jac
            b_func[s:e, 18] = ipr_cnt
            b_func[s:e, 19] = ipr_ovl

            if not universal_only and bio.go_svd is not None and bio.go_svd.shape[1] > 0:
                k_go = min(FUNC_PAIR_K, bio.go_svd.shape[1])
                ug_a = bio.go_svd[ca, :k_go]
                ug_b = bio.go_svd[cb, :k_go]
                b_func[s:e, 20 : 20 + k_go] = both_go_svd[:, None] * (ug_a * ug_b)
                b_func[s:e, 20 + FUNC_PAIR_K : 20 + FUNC_PAIR_K + k_go] = both_go_svd[:, None] * np.abs(ug_a - ug_b)

            # ---------------- Block 3: Network ----------------
            w_ppi = np.asarray(bio.a_ppi_bin[ca, cb]).ravel().astype(np.float32)
            w_str = np.asarray(bio.w_string[ca, cb]).ravel().astype(np.float32)
            both_ppi_e, ppi_e_cos, ppi_e_l2 = _sym_cos_l2(bio.ppi_emb, bio.ppi_emb_cov, ca, cb)
            both_str_e, str_e_cos, str_e_l2 = _sym_cos_l2(bio.str_emb, bio.str_emb_cov, ca, cb)

            ppi_cn = _csr_dot_rows(bio.a_ppi_bin, bio.a_ppi_bin, ca, cb)
            da, db = bio.ppi_deg[ca], bio.ppi_deg[cb]
            ppi_jac = ppi_cn / np.maximum(da + db - ppi_cn, 1.0)
            ppi_ovl = ppi_cn / np.maximum(np.minimum(da, db), 1.0)
            ppi_aa = _csr_dot_rows(bio.a_ppi_aa, bio.a_ppi_aa, ca, cb)
            ppi_cos2 = _csr_dot_rows(bio.u_ppi, bio.u_ppi, ca, cb)

            str_cos2 = _csr_dot_rows(bio.u_string, bio.u_string, ca, cb)
            str_aa = _csr_dot_rows(bio.a_str_aa, bio.a_str_aa, ca, cb)
            cross_ab = _csr_dot_rows(bio.u_ppi, bio.u_string, ca, cb)
            cross_ba = _csr_dot_rows(bio.u_string, bio.u_ppi, ca, cb)
            cross_2hop = 0.5 * (cross_ab + cross_ba)

            b_net[s:e, 0] = w_ppi
            b_net[s:e, 1] = w_str
            b_net[s:e, 2] = both_ppi_e
            b_net[s:e, 3] = ppi_e_cos
            b_net[s:e, 4] = ppi_e_l2
            b_net[s:e, 5] = both_str_e
            b_net[s:e, 6] = str_e_cos
            b_net[s:e, 7] = str_e_l2
            b_net[s:e, 8] = ppi_cn
            b_net[s:e, 9] = np.log1p(np.maximum(ppi_cn, 0.0))
            b_net[s:e, 10] = ppi_jac
            b_net[s:e, 11] = ppi_ovl
            b_net[s:e, 12] = ppi_aa
            b_net[s:e, 13] = ppi_cos2
            b_net[s:e, 14] = str_cos2
            b_net[s:e, 15] = str_aa
            b_net[s:e, 16] = cross_2hop

            # ---------------- Block 4: Expression ----------------
            if bio.expr_emb is not None and bio.expr_emb.shape[1] > 0:
                both_ex, ex_cos, ex_l2 = _sym_cos_l2(bio.expr_emb, bio.expr_cov, ca, cb)
                mean_cov_ex = 0.5 * (bio.expr_cov[ca] + bio.expr_cov[cb])
                b_expr[s:e, 0] = both_ex
                b_expr[s:e, 1] = mean_cov_ex
                b_expr[s:e, 2] = ex_cos
                b_expr[s:e, 3] = ex_l2
                b_expr[s:e, 4] = np.abs(ex_cos)
                b_expr[s:e, 5] = np.maximum(ex_cos, 0.0)
                b_expr[s:e, 6] = np.maximum(-ex_cos, 0.0)
                if not universal_only:
                    k_ex = min(EXPR_PAIR_K, bio.expr_emb.shape[1])
                    ue_a = bio.expr_emb[ca, :k_ex]
                    ue_b = bio.expr_emb[cb, :k_ex]
                    b_expr[s:e, 7 : 7 + k_ex] = both_ex[:, None] * (ue_a * ue_b)
                    b_expr[s:e, 7 + EXPR_PAIR_K : 7 + EXPR_PAIR_K + k_ex] = both_ex[:, None] * np.abs(ue_a - ue_b)

        x_seq[ri] = np.nan_to_num(b_seq, nan=0.0, posinf=0.0, neginf=0.0)
        x_func[ri] = np.nan_to_num(b_func, nan=0.0, posinf=0.0, neginf=0.0)
        x_net[ri] = np.nan_to_num(b_net, nan=0.0, posinf=0.0, neginf=0.0)
        x_expr[ri] = np.nan_to_num(b_expr, nan=0.0, posinf=0.0, neginf=0.0)

    return {"seq": x_seq, "func": x_func, "net": x_net, "expr": x_expr}


# ---------------------------------------------------------------------------
# 4. Balanced + Fitness-Matched + Hard-Negative Training Pair Subsampler
# ---------------------------------------------------------------------------


def _fast_prior_hardness(df: pl.DataFrame, universe: dict[str, SpeciesBioData]) -> np.ndarray:
    """Compute label-free biological prior strength per training pair for hard-negative mining."""
    hard = np.zeros(len(df), dtype=np.float32)
    df_idx = df.select(["species", "gene_a", "gene_b", "is_paralog"]).with_row_index("_ri")
    for sp_key, grp in df_idx.group_by("species", maintain_order=False):
        sp = sp_key[0] if isinstance(sp_key, tuple) else sp_key
        if sp not in universe:
            continue
        bio = universe[sp]
        g2i = bio.g2i
        ri = grp["_ri"].to_numpy()
        ia = np.fromiter((g2i[g] for g in grp["gene_a"].to_list()), dtype=np.int32, count=len(ri))
        ib = np.fromiter((g2i[g] for g in grp["gene_b"].to_list()), dtype=np.int32, count=len(ri))
        para_flag = grp["is_paralog"].to_numpy().astype(np.float32)

        h_sp = np.zeros(len(ri), dtype=np.float32)
        chunk = 250_000
        for s in range(0, len(ri), chunk):
            e = min(s + chunk, len(ri))
            ca, cb = ia[s:e], ib[s:e]
            wp = np.asarray(bio.w_paralog[ca, cb]).ravel().astype(np.float32)
            wd = np.asarray(bio.w_diamond[ca, cb]).ravel().astype(np.float32)
            w_ppi = np.asarray(bio.a_ppi_bin[ca, cb]).ravel().astype(np.float32)
            w_str = np.asarray(bio.w_string[ca, cb]).ravel().astype(np.float32)
            go_int = _csr_dot_rows(bio.m_go, bio.m_go, ca, cb)
            gsa, gsb = bio.go_sizes[ca], bio.go_sizes[cb]
            go_jac = go_int / np.maximum(gsa + gsb - go_int, 1.0)
            h_sp[s:e] = (
                2.0 * np.maximum(wp, wd)
                + 1.5 * w_ppi
                + 1.0 * w_str
                + 1.2 * go_jac
                + 1.0 * para_flag[s:e]
            )
        hard[ri] = h_sp
    return hard


def subsample_training_pairs(
    df: pl.DataFrame,
    universe: dict[str, SpeciesBioData],
    max_pairs: int = MAX_TRAIN_PAIRS,
    is_xspecies: bool = False,
    seed: int = 42,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Subsample up to `max_pairs` keeping all positives + fitness-matched & hard negatives."""
    rng = np.random.default_rng(seed)
    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = -df["score"].to_numpy().astype(np.float32)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    hard_all = _fast_prior_hardness(df, universe)

    pos_total = int((y_all == 1).sum())
    neg_budget = max(max_pairs - pos_total, pos_total)

    # Species negative multipliers prevent scer (60-75% of raw rows) from starving human/spom
    sp_neg_mult = (
        {"scer": 3.8, "spom": 6.5, "bsub": 7.0, "cele": 8.0, "dmel": 8.0, "mmus": 8.0}
        if is_xspecies
        else {"human": 10.5, "scer": 4.2, "spom": 6.8, "bsub": 5.0, "cele": 6.0, "dmel": 6.0, "mmus": 6.0}
    )

    df_idx = df.select(["species", "source", "context"]).with_row_index("_idx")
    screen_records: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    raw_neg_req = 0.0
    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["_idx"].to_numpy().astype(np.int32)
        p_idx = idx[y_all[idx] == 1]
        n_idx = idx[y_all[idx] == 0]
        if len(p_idx) == 0 and len(n_idx) == 0:
            continue
        desire = max(float(len(p_idx)), 4.0) * sp_neg_mult.get(sp, 5.0)
        desire = min(desire, float(len(n_idx)))
        screen_records.append((sp, p_idx, n_idx, desire))
        raw_neg_req += desire

    scale = min(1.0, neg_budget / max(raw_neg_req, 1.0))

    chosen_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    sp_of_parts: list[str] = []

    for sp, p_idx, n_idx, desire in screen_records:
        k_neg = min(len(n_idx), int(round(desire * scale)))
        if len(p_idx) > 0 and k_neg == 0 and len(n_idx) > 0:
            k_neg = min(len(n_idx), len(p_idx) * 2)

        picked_neg: np.ndarray
        if k_neg >= len(n_idx):
            picked_neg = n_idx
        elif k_neg == 0:
            picked_neg = np.empty(0, dtype=np.int32)
        else:
            k_fit = int(round(0.55 * k_neg))
            k_hard = int(round(0.25 * k_neg))
            neg_picks: list[np.ndarray] = []

            # 1) Within-screen fitness-matched negatives (protects MF-AUROC)
            s_idx = np.concatenate([p_idx, n_idx])
            fa_s, fb_s = fa_all[s_idx], fb_all[s_idx]
            valid_f = np.isfinite(fa_s) & np.isfinite(fb_s)
            if k_fit > 0 and len(p_idx) >= 4 and int(valid_f.sum()) >= 20:
                f_lo = np.minimum(fa_s[valid_f], fb_s[valid_f])
                f_hi = np.maximum(fa_s[valid_f], fb_s[valid_f])
                q_lo = np.unique(np.quantile(f_lo, np.linspace(0, 1, 7)[1:-1]))
                q_hi = np.unique(np.quantile(f_hi, np.linspace(0, 1, 7)[1:-1]))

                n_valid = np.isfinite(fa_all[n_idx]) & np.isfinite(fb_all[n_idx])
                p_valid = np.isfinite(fa_all[p_idx]) & np.isfinite(fb_all[p_idx])
                if int(n_valid.sum()) > 0 and int(p_valid.sum()) > 0:
                    nb_lo = np.searchsorted(q_lo, np.minimum(fa_all[n_idx[n_valid]], fb_all[n_idx[n_valid]]), side="right")
                    nb_hi = np.searchsorted(q_hi, np.maximum(fa_all[n_idx[n_valid]], fb_all[n_idx[n_valid]]), side="right")
                    pb_lo = np.searchsorted(q_lo, np.minimum(fa_all[p_idx[p_valid]], fb_all[p_idx[p_valid]]), side="right")
                    pb_hi = np.searchsorted(q_hi, np.maximum(fa_all[p_idx[p_valid]], fb_all[p_idx[p_valid]]), side="right")
                    stride = len(q_hi) + 1
                    n_bins = nb_lo * stride + nb_hi
                    p_bins = pb_lo * stride + pb_hi
                    n_cells = (len(q_lo) + 1) * stride
                    p_cnt = np.bincount(p_bins, minlength=n_cells).astype(np.float64)
                    n_cnt = np.bincount(n_bins, minlength=n_cells).astype(np.float64)
                    cell_w = np.where(n_cnt > 0, (p_cnt + 0.15) / np.maximum(n_cnt, 1.0), 0.0)
                    probs = cell_w[n_bins]
                    if probs.sum() > 0:
                        probs /= probs.sum()
                        take_f = min(k_fit, int((probs > 0).sum()))
                        neg_picks.append(rng.choice(n_idx[n_valid], size=take_f, replace=False, p=probs))

            # 2) Biological-prior hard negatives (teaches paralog/PPI specificity)
            if k_hard > 0:
                h_vals = hard_all[n_idx]
                cand_h = np.flatnonzero(h_vals > 0.05)
                if len(cand_h) > 0:
                    hw = h_vals[cand_h].astype(np.float64)
                    hw /= hw.sum()
                    take_h = min(k_hard, len(cand_h))
                    neg_picks.append(rng.choice(n_idx[cand_h], size=take_h, replace=False, p=hw))

            # 3) Top up to exact `k_neg` with uniform within-screen negatives
            cur = np.unique(np.concatenate(neg_picks)) if neg_picks else np.empty(0, dtype=np.int32)
            rem = k_neg - len(cur)
            if rem > 0:
                pool = np.setdiff1d(n_idx, cur, assume_unique=False)
                if len(pool) > 0:
                    extra = rng.choice(pool, size=min(rem, len(pool)), replace=False)
                    cur = np.concatenate([cur, extra])
            picked_neg = cur[:k_neg]

        scr_idx = np.concatenate([p_idx, picked_neg])
        if len(scr_idx) == 0:
            continue

        # Within-screen standardized `-epistasis` bonus on positives + screen-balanced weights
        scr_epi = epi_all[scr_idx]
        med = float(np.median(scr_epi))
        iqr = float(np.percentile(scr_epi, 75) - np.percentile(scr_epi, 25))
        sc = max(iqr / 1.349, float(np.std(scr_epi)), 1e-3)
        z_epi = np.clip((scr_epi - med) / sc, 0.0, 2.5)

        scr_w = np.ones(len(scr_idx), dtype=np.float64)
        n_p = len(p_idx)
        n_n = len(picked_neg)
        if n_p > 0 and n_n > 0:
            pos_boost = 1.0 + 0.25 * z_epi[:n_p]
            pos_boost /= pos_boost.mean()
            scr_base = np.sqrt(float(n_p))
            scr_w[:n_p] = pos_boost * (scr_base / n_p)
            scr_w[n_p:] = (2.2 * scr_base) / n_n
        else:
            scr_w[:] = 0.2 / max(len(scr_idx), 1)

        chosen_parts.append(scr_idx)
        weight_parts.append(scr_w)
        sp_of_parts.extend([sp] * len(scr_idx))

    all_idx = np.concatenate(chosen_parts)
    all_w = np.concatenate(weight_parts)
    sp_arr = np.asarray(sp_of_parts)

    # Equalize species total weight toward SLB 1 headline balance (zero species ID feature!)
    target_sp_share = (
        {"scer": 0.42, "spom": 0.40, "bsub": 0.06, "cele": 0.05, "dmel": 0.03, "mmus": 0.04}
        if is_xspecies
        else {"human": 0.32, "scer": 0.31, "spom": 0.30, "bsub": 0.03, "cele": 0.015, "dmel": 0.01, "mmus": 0.015}
    )
    for sp, share in target_sp_share.items():
        m = sp_arr == sp
        tot = float(all_w[m].sum())
        if tot > 0:
            all_w[m] *= share / tot

    order = np.argsort(all_idx)
    all_idx = all_idx[order]
    all_w = (all_w[order] / max(float(all_w.mean()), 1e-8)).astype(np.float32)
    return df[all_idx], all_w


# ---------------------------------------------------------------------------
# 5. Strict 3-Fold Family-Grouped CV3 OOF & Early-Late ELISL Meta-Ensemble
# ---------------------------------------------------------------------------


def build_family_cv3_oof_folds(
    df: pl.DataFrame,
    n_folds: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct 3-fold strict double-family-disjoint CV3 splits on `df`.

    Each homology family `(species, fam)` is assigned deterministically (greedy
    positive-balanced) to a bucket `b in {0, 1, 2}`. Fold `k`:
      - trains strictly on `(b_a != k) & (b_b != k)` (neither family seen!),
      - predicts OOF strictly on `(b_a == k) & (b_b == k)` (both families unseen,
        disjoint by `fam_a`, `fam_b`, and `(fam_a, fam_b)`).
    """
    sp_list = df["species"].to_list()
    fa_list = df["fam_a"].to_list()
    fb_list = df["fam_b"].to_list()
    y = df["label"].to_numpy().astype(np.int32)

    fam_pos: dict[tuple[str, str], int] = {}
    fam_tot: dict[tuple[str, str], int] = {}
    for sp, fa, fb, lbl in zip(sp_list, fa_list, fb_list, y):
        ka = (sp, fa)
        kb = (sp, fb)
        fam_tot[ka] = fam_tot.get(ka, 0) + 1
        fam_tot[kb] = fam_tot.get(kb, 0) + 1
        if lbl == 1:
            fam_pos[ka] = fam_pos.get(ka, 0) + 1
            fam_pos[kb] = fam_pos.get(kb, 0) + 1

    # Greedy load-balancing per species keeps positive counts even across all 3 buckets
    fam_bucket: dict[tuple[str, str], int] = {}
    by_sp_fams: dict[str, list[tuple[str, str]]] = {}
    for k_fam in fam_tot:
        by_sp_fams.setdefault(k_fam[0], []).append(k_fam)

    for sp, fams in sorted(by_sp_fams.items()):
        fams.sort(key=lambda kf: (fam_pos.get(kf, 0), fam_tot[kf], kf[1]), reverse=True)
        loads = [0.0] * n_folds
        for kf in fams:
            b = int(np.argmin(loads))
            fam_bucket[kf] = b
            loads[b] += fam_pos.get(kf, 0) + 0.02 * fam_tot[kf]

    ba = np.asarray([fam_bucket[(sp, fa)] for sp, fa in zip(sp_list, fa_list)], dtype=np.int8)
    bb = np.asarray([fam_bucket[(sp, fb)] for sp, fb in zip(sp_list, fb_list)], dtype=np.int8)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        tr_idx = np.flatnonzero((ba != k) & (bb != k))
        va_idx = np.flatnonzero((ba == k) & (bb == k))
        # Verify zero single-family or pair-family overlap between fold train and OOF val
        tr_fams = {(sp_list[i], fa_list[i]) for i in tr_idx} | {(sp_list[i], fb_list[i]) for i in tr_idx}
        va_fams = {(sp_list[i], fa_list[i]) for i in va_idx} | {(sp_list[i], fb_list[i]) for i in va_idx}
        assert not (tr_fams & va_fams), f"Family leak detected in OOF fold {k}!"
        folds.append((tr_idx, va_idx))
    return folds


def _make_lgbm(seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=40,
        reg_alpha=0.5,
        reg_lambda=2.0,
        n_jobs=6,
        random_state=seed,
        verbose=-1,
    )


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


@dataclass
class ELISLEnsemble:
    fold_models: dict[str, list[LGBMClassifier]]
    full_models: dict[str, LGBMClassifier]
    meta_scaler: StandardScaler
    meta_clf: LogisticRegression
    oof_mask: np.ndarray
    oof_expert_logits: np.ndarray  # (N_oof, 5)
    oof_meta_preds: np.ndarray     # (N_oof,)


def _concat_early(blocks: dict[str, np.ndarray], idx: np.ndarray | None = None) -> np.ndarray:
    if idx is None:
        return np.hstack([blocks[m] for m in MODALITY_NAMES])
    return np.hstack([blocks[m][idx] for m in MODALITY_NAMES])


def fit_elisl_ensemble(
    df_train: pl.DataFrame,
    blocks_train: dict[str, np.ndarray],
    sample_weight: np.ndarray,
    seed: int = 42,
) -> ELISLEnsemble:
    """Train 4 modality LightGBMs + 1 early-concat LightGBM + 3-fold CV3 OOF LogisticRegression."""
    y = df_train["label"].to_numpy().astype(np.int32)
    is_para = df_train["is_paralog"].to_numpy().astype(bool)
    x_early = _concat_early(blocks_train)

    folds = build_family_cv3_oof_folds(df_train, n_folds=3)
    n_rows = len(df_train)
    oof_logits = np.zeros((n_rows, len(EXPERT_NAMES)), dtype=np.float64)
    oof_valid = np.zeros(n_rows, dtype=bool)
    fold_models: dict[str, list[LGBMClassifier]] = {name: [] for name in EXPERT_NAMES}

    for k, (tr_i, va_i) in enumerate(folds):
        oof_valid[va_i] = True
        for e_idx, name in enumerate(EXPERT_NAMES):
            x_mat = x_early if name == "early" else blocks_train[name]
            clf = _make_lgbm(seed + 31 * k + e_idx)
            clf.fit(x_mat[tr_i], y[tr_i], sample_weight=sample_weight[tr_i])
            p_va = clf.predict_proba(x_mat[va_i])[:, 1]
            oof_logits[va_i, e_idx] = _prob_to_logit(p_va)
            fold_models[name].append(clf)

    # Fit regularized late-fusion LogisticRegression strictly on double-family-disjoint OOF rows.
    # Inverse inclusion-probability factor (3.0 on non-paralogs vs 1.0 on intra-family paralogs)
    # corrects for 1/3 vs 1.0 bucket-diagonal retention so paralog/pathway SL balance is exact.
    oof_idx = np.flatnonzero(oof_valid)
    z_oof = oof_logits[oof_idx]
    y_oof = y[oof_idx]
    ipw = np.where(is_para[oof_idx], 1.0, 3.0)
    w_oof = sample_weight[oof_idx].astype(np.float64) * ipw
    w_oof /= max(float(w_oof.mean()), 1e-8)

    meta_scaler = StandardScaler()
    z_oof_s = meta_scaler.fit_transform(z_oof)
    meta_clf = LogisticRegression(C=0.25, solver="lbfgs", max_iter=500, random_state=seed)
    meta_clf.fit(z_oof_s, y_oof, sample_weight=w_oof)
    oof_meta = expit(np.clip(meta_clf.decision_function(z_oof_s), -30.0, 30.0))

    # Refit all 5 base experts on 100% of sampled training pairs
    full_models: dict[str, LGBMClassifier] = {}
    for e_idx, name in enumerate(EXPERT_NAMES):
        x_mat = x_early if name == "early" else blocks_train[name]
        clf = _make_lgbm(seed + 500 + e_idx)
        clf.fit(x_mat, y, sample_weight=sample_weight)
        full_models[name] = clf

    return ELISLEnsemble(
        fold_models=fold_models,
        full_models=full_models,
        meta_scaler=meta_scaler,
        meta_clf=meta_clf,
        oof_mask=oof_valid,
        oof_expert_logits=z_oof,
        oof_meta_preds=oof_meta,
    )


def predict_elisl_ensemble(
    ens: ELISLEnsemble,
    blocks: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Predict final ELISL probabilities and per-expert probabilities in chunks."""
    n = len(blocks["seq"])
    expert_logits = np.zeros((n, len(EXPERT_NAMES)), dtype=np.float64)

    chunk = 160_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x_early_c = np.hstack([blocks[m][s:e] for m in MODALITY_NAMES])
        for e_idx, name in enumerate(EXPERT_NAMES):
            x_c = x_early_c if name == "early" else blocks[name][s:e]
            z_full = _prob_to_logit(ens.full_models[name].predict_proba(x_c)[:, 1])
            z_folds = sum(
                _prob_to_logit(m.predict_proba(x_c)[:, 1]) for m in ens.fold_models[name]
            ) / len(ens.fold_models[name])
            expert_logits[s:e, e_idx] = 0.5 * z_full + 0.5 * z_folds

    z_scaled = ens.meta_scaler.transform(expert_logits)
    dec = ens.meta_clf.decision_function(z_scaled)
    preds = expit(np.clip(dec, -30.0, 30.0)).astype(np.float64)
    per_expert = {
        name: expit(np.clip(expert_logits[:, i], -30.0, 30.0))
        for i, name in enumerate(EXPERT_NAMES)
    }
    return preds, per_expert


def verify_strict_symmetry(
    ens: ELISLEnsemble,
    df_sample: pl.DataFrame,
    universe: dict[str, SpeciesBioData],
    esmc_proj: SharedESMCProjector,
    universal_only: bool,
) -> float:
    b_ab = extract_modality_blocks(df_sample, universe, esmc_proj, universal_only=universal_only, swap_ab=False)
    b_ba = extract_modality_blocks(df_sample, universe, esmc_proj, universal_only=universal_only, swap_ab=True)
    p_ab, _ = predict_elisl_ensemble(ens, b_ab)
    p_ba, _ = predict_elisl_ensemble(ens, b_ba)
    max_diff = float(np.max(np.abs(p_ab - p_ba)))
    assert max_diff < 1e-6, f"Pair symmetry violated: max |score(A,B) - score(B,A)| = {max_diff:.3e}"
    return max_diff


# ---------------------------------------------------------------------------
# 6. End-to-End SLB 1 Execution (`cv3` + `xspecies`)
# ---------------------------------------------------------------------------


def _fmt_hl(res: dict[str, Any]) -> str:
    hl = res["headline"]
    return (
        f"AUROC={hl['auroc']:.4f} | MF={hl['mf_auroc']:.4f} | "
        f"NonPara={hl['nonpara_auroc']:.4f} | Lift@1%={hl['lift_1pct']:.2f}x | "
        f"Spearman={hl['spearman']:.4f}"
    )


def run_elisl() -> tuple[dict[str, Any], dict[str, Any]]:
    t_start = time.perf_counter()
    print("=== ELISL (Early-Late Integrated Forest Ensemble) on SLB 1 ===")

    splits = {
        "train": load_split("train"),
        "val": load_split("val"),
        "test": load_split("test"),
        "xspecies_train": load_split("xspecies_train"),
        "xspecies_test": load_split("xspecies_test"),
    }
    universe = load_bio_universe(splits)

    # =========================================================================
    # Track 1: SLB 1 Strict CV3 (Within- & Multi-Species Unseen Family Pairs)
    # =========================================================================
    print("\n--- Track 1: SLB 1 Strict CV3 ---")
    t0 = time.perf_counter()
    cv3_esmc = fit_shared_esmc_svd(
        universe,
        train_df=splits["train"],
        holdout_dfs=[splits["val"], splits["test"]],
        fit_species=ALL_SPECIES,
        seed=42,
    )
    tr_sub, tr_w = subsample_training_pairs(
        splits["train"], universe, max_pairs=MAX_TRAIN_PAIRS, is_xspecies=False, seed=42
    )
    print(
        f"[CV3] Subsampled {len(tr_sub):,d} train pairs "
        f"({int(tr_sub['label'].sum()):,d} pos) in {time.perf_counter() - t0:.1f}s"
    )

    t_feat = time.perf_counter()
    b_tr = extract_modality_blocks(tr_sub, universe, cv3_esmc, universal_only=False)
    b_va = extract_modality_blocks(splits["val"], universe, cv3_esmc, universal_only=False)
    b_te = extract_modality_blocks(splits["test"], universe, cv3_esmc, universal_only=False)
    print(
        f"[CV3] Extracted 4 modality blocks "
        f"(dims={[b_tr[m].shape[1] for m in MODALITY_NAMES]}) across "
        f"{len(tr_sub) + len(splits['val']) + len(splits['test']):,d} pairs in {time.perf_counter() - t_feat:.1f}s"
    )

    t_fit = time.perf_counter()
    cv3_ens = fit_elisl_ensemble(tr_sub, b_tr, tr_w, seed=42)
    coefs = dict(zip(EXPERT_NAMES, np.round(cv3_ens.meta_clf.coef_[0], 3).tolist()))
    print(
        f"[CV3] Trained 5 LightGBM experts + 3-fold family-OOF meta-stacker "
        f"({int(cv3_ens.oof_mask.sum()):,d} strict-CV3 OOF rows) in {time.perf_counter() - t_fit:.1f}s | "
        f"meta_w={coefs}"
    )

    sym_cv3 = verify_strict_symmetry(
        cv3_ens, splits["test"].head(4096), universe, cv3_esmc, universal_only=False
    )
    print(f"[CV3] Verified strict symmetry on 4,096 test pairs: max |s(A,B)-s(B,A)| = {sym_cv3:.3e}")

    va_preds, va_experts = predict_elisl_ensemble(cv3_ens, b_va)
    assert np.isfinite(va_preds).all() and va_preds.std() > 1e-6
    va_res = evaluate(va_preds, split="val", boot=0)
    print(f"[CV3] VAL  ELISL (Early+Late) : {_fmt_hl(va_res)}")
    for name in EXPERT_NAMES:
        er = evaluate(va_experts[name], split="val", boot=0)
        print(f"[CV3] VAL  expert `{name:5s}`     : {_fmt_hl(er)}")

    te_preds, te_experts = predict_elisl_ensemble(cv3_ens, b_te)
    assert len(te_preds) == len(splits["test"])
    assert np.isfinite(te_preds).all() and te_preds.std() > 1e-6
    te_res = evaluate(te_preds, split="test", boot=50)
    print(f"[CV3] TEST ELISL (Early+Late) : {_fmt_hl(te_res)}")
    for sp in HEADLINE_SPECIES:
        if sp in te_res["species"]:
            sd = te_res["species"][sp]
            print(
                f"      {sp:6s} -> AUROC={sd['auroc']:.4f} | MF={sd['mf_auroc']:.4f} | "
                f"NonPara={sd['nonpara_auroc']:.4f} | Lift@1%={sd['lift_1pct']:.2f}x | "
                f"Spearman={sd['spearman']:.4f}"
            )

    te_exp_auroc = {
        name: evaluate(te_experts[name], split="test", boot=0)["headline"]["auroc"]
        for name in EXPERT_NAMES
    }
    cv3_notes = (
        "ELISL early-late integrated tree ensemble on SLB 1 strict CV3: 4 modality-specific "
        "LightGBM experts (seq: full-dim + shared-32d SVD esmc_6b + paralog/diamond; "
        "func: go_svd + domain_svd + GO/complex/Reactome/InterPro Jaccard & counts; "
        "net: PPI/STRING 1-hop + sparse-CSR 2-hop common neighbors, Jaccard & Adamic-Adar + "
        "ppi_emb/string_emb; expr: species expression cosine, L2 & top-12 interactions) + "
        "1 early-concatenated LightGBM expert, combined via 3-fold double-family-disjoint OOF "
        f"LogisticRegression meta-stacker. CV3 Val AUROC={va_res['headline']['auroc']:.4f}; "
        f"Test base experts: seq={te_exp_auroc['seq']:.4f}, func={te_exp_auroc['func']:.4f}, "
        f"net={te_exp_auroc['net']:.4f}, expr={te_exp_auroc['expr']:.4f}, "
        f"early={te_exp_auroc['early']:.4f}."
    )
    cv3_out = save_result(
        "elisl",
        te_res,
        family="Early-Late Tree Ensemble",
        year="2025",
        paper="ELISL (Bioinformatics 2024/2025)",
        notes=cv3_notes,
        track="cv3",
    )
    print(f"[CV3] Saved -> {cv3_out}")

    # =========================================================================
    # Track 2: SLB 1 Cross-Species Zero-Shot (`xspecies`: Non-Human -> Human)
    # =========================================================================
    print("\n--- Track 2: SLB 1 Cross-Species Zero-Shot (`xspecies`) ---")
    t_xs = time.perf_counter()
    non_human_species = tuple(sp for sp in ALL_SPECIES if sp != "human")
    assert "human" not in non_human_species
    assert int((splits["xspecies_train"]["species"] == "human").sum()) == 0

    xs_esmc = fit_shared_esmc_svd(
        universe,
        train_df=splits["xspecies_train"],
        holdout_dfs=[splits["xspecies_test"]],
        fit_species=non_human_species,
        exclude_cv3_holdout_fams=False,
        seed=101,
    )
    xtr_sub, xtr_w = subsample_training_pairs(
        splits["xspecies_train"], universe, max_pairs=MAX_TRAIN_PAIRS, is_xspecies=True, seed=101
    )
    print(
        f"[XSpecies] Subsampled {len(xtr_sub):,d} non-human train pairs "
        f"({int(xtr_sub['label'].sum()):,d} pos) in {time.perf_counter() - t_xs:.1f}s"
    )

    b_xtr = extract_modality_blocks(xtr_sub, universe, xs_esmc, universal_only=True)
    b_xte = extract_modality_blocks(splits["xspecies_test"], universe, xs_esmc, universal_only=True)
    print(
        f"[XSpecies] Extracted universal coordinate-free modality blocks "
        f"(dims={[b_xtr[m].shape[1] for m in MODALITY_NAMES]})"
    )

    xs_ens = fit_elisl_ensemble(xtr_sub, b_xtr, xtr_w, seed=101)
    xs_coefs = dict(zip(EXPERT_NAMES, np.round(xs_ens.meta_clf.coef_[0], 3).tolist()))
    print(f"[XSpecies] Trained non-human ELISL ensemble | meta_w={xs_coefs}")

    sym_xs = verify_strict_symmetry(
        xs_ens, splits["xspecies_test"].head(4096), universe, xs_esmc, universal_only=True
    )
    print(f"[XSpecies] Verified strict symmetry on 4,096 human test pairs: max |s(A,B)-s(B,A)| = {sym_xs:.3e}")

    xte_preds, xte_experts = predict_elisl_ensemble(xs_ens, b_xte)
    assert len(xte_preds) == len(splits["xspecies_test"])
    assert np.isfinite(xte_preds).all() and xte_preds.std() > 1e-6
    xte_res = evaluate(xte_preds, split="xspecies_test", boot=50)
    print(f"[XSpecies] ZERO-SHOT HUMAN TEST ELISL : {_fmt_hl(xte_res)}")
    xs_exp_auroc: dict[str, float] = {}
    for name in EXPERT_NAMES:
        xr = evaluate(xte_experts[name], split="xspecies_test", boot=0)
        xs_exp_auroc[name] = xr["headline"]["auroc"]
        print(f"[XSpecies] ZERO-SHOT expert `{name:5s}`   : {_fmt_hl(xr)}")
    xs_notes = (
        "Zero-shot cross-species ELISL on SLB 1 (`xspecies_train` non-human -> `xspecies_test` human): "
        "universal coordinate-free features only (full-dim & non-human-fitted 32d shared-SVD esmc_6b, "
        "paralog/diamond identity, GO/complex/Reactome/InterPro Jaccard & counts, PPI/STRING 1-hop & "
        "2-hop sparse-CSR Adamic-Adar/Jaccard, and expression cosine & L2; zero per-species SVD "
        "coordinate axes), stacked via 3-fold non-human family-disjoint OOF LogisticRegression. "
        f"Zero-shot human base experts: seq={xs_exp_auroc['seq']:.4f}, func={xs_exp_auroc['func']:.4f}, "
        f"net={xs_exp_auroc['net']:.4f}, expr={xs_exp_auroc['expr']:.4f}, early={xs_exp_auroc['early']:.4f}."
    )
    xs_out = save_result(
        "elisl",
        xte_res,
        family="Early-Late Tree Ensemble",
        year="2025",
        paper="ELISL (Bioinformatics 2024/2025)",
        notes=xs_notes,
        track="xspecies",
    )
    print(f"[XSpecies] Saved -> {xs_out}")
    print(f"\nTotal ELISL runtime: {time.perf_counter() - t_start:.1f}s")
    return te_res, xte_res


def main() -> None:
    run_elisl()


if __name__ == "__main__":
    main()
