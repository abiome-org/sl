"""Pure-PyTorch multi-species MiT4SL architecture and leak-free multi-omics data store.

Implements the MiT4SL multi-omics triplet representation framework:
  - BiomedicalKGEncoder: learned per-modality encoders (full raw PLM, GO/Domain SVD,
    PPI/STRING embeddings, species expression, and structural degree statistics) fused
    into a 3-layer pure-PyTorch Multi-Relational Heterogeneous Graph Transformer (HGT)
    over clean non-SL biological relations (PPI, STRING, homology, complexes, pathways).
  - SequenceEncoder: dual full-dimensional PLM (ESM2-3B + ESMC-6B) encoder producing
    gene sequence embeddings and cell-line expressed-protein mean+max pooled embeddings.
  - CellLineGraphEncoder: 4-layer pure-PyTorch residual DeepGCN/GENConv (learnable-temperature
    softmax edge aggregation) over cell-line-specific contextualized PPI subgraphs induced
    strictly on training genes, with global mean+max readout.
  - Cell-line-adapted symmetric triplet heads trained jointly with weighted SL BCE, signed
    continuous epistasis Huber loss, cross-modal triplet InfoNCE contrastive loss,
    differentiable single-view auxiliary supervision, and signed triplet margin loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import ALL_SPECIES, load_families
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_pair_edges,
)

SPECIES_EXPR_VIEW: dict[str, str] = {
    "human": "expr_gtex",
    "scer": "expr_scer_isolates",
    "spom": "expr_spom_segregants",
    "bsub": "expr_bsub_growth",
    "cele": "expr_cele_modencode",
    "dmel": "expr_dmel_fca",
    "mmus": "expr_mmus_tissue",
}

DIM_PLM = 2560
DIM_GO = 64
DIM_DOM = 64
DIM_PPI = 128
DIM_STR = 128
DIM_EXPR = 128
NUM_KG_RELATIONS = 5
DIM_NODE_STATS = NUM_KG_RELATIONS + 6
DIM_PAIR_FEATS = 20
DIM_GENE_CTX = 6
DIM_PAIR_CTX = HumanCellContext.PAIR_DIM
DIM_CELL_STATE = HumanCellContext.STATE_DIM


def _pad_or_trim(mat: np.ndarray, dim: int) -> np.ndarray:
    n = mat.shape[0]
    out = np.zeros((n, dim), dtype=np.float32)
    if mat.ndim == 2 and mat.shape[1] > 0:
        c = min(dim, mat.shape[1])
        out[:, :c] = np.nan_to_num(mat[:, :c], nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _nonzero_mask(mat: np.ndarray) -> np.ndarray:
    if mat.ndim != 2 or mat.shape[1] == 0:
        return np.zeros(mat.shape[0], dtype=bool)
    return (np.einsum("ij,ij->i", mat, mat) > 1e-10)


def _raw_sym_adj(
    n: int,
    g2i: dict[str, int],
    edges: dict[tuple[str, str], float],
) -> sp_mat.csr_matrix:
    r: list[int] = []
    c: list[int] = []
    v: list[float] = []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            fw = float(w)
            r.extend((ia, ib))
            c.extend((ib, ia))
            v.extend((fw, fw))
    if not r:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    return sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)


def _normalize_sym(a: sp_mat.csr_matrix) -> sp_mat.csr_matrix:
    if a.nnz == 0:
        return a.astype(np.float32)
    deg = np.asarray(a.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv_sqrt) @ a @ sp_mat.diags(inv_sqrt)).tocsr().astype(np.float32)


def _row_l2_normalize(a: sp_mat.csr_matrix) -> sp_mat.csr_matrix:
    if a.nnz == 0:
        return a.astype(np.float32)
    sq = a.multiply(a)
    norms = np.sqrt(np.asarray(sq.sum(axis=1)).ravel()).astype(np.float32)
    inv = np.where(norms > 1e-8, 1.0 / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    return (sp_mat.diags(inv) @ a).tocsr().astype(np.float32)


def _topk_csr(mat: sp_mat.csr_matrix, k: int = 32) -> sp_mat.csr_matrix:
    if mat.nnz == 0:
        return mat.astype(np.float32)
    mat = mat.tocsr()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data
    for i in range(mat.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e <= s:
            continue
        rc = indices[s:e]
        rv = data[s:e]
        if len(rv) > k:
            top = np.argpartition(rv, -k)[-k:]
            rc = rc[top]
            rv = rv[top]
        rows.append(np.full(len(rc), i, dtype=np.int32))
        cols.append(rc.astype(np.int32, copy=False))
        vals.append(rv.astype(np.float32, copy=False))
    if not rows:
        return sp_mat.csr_matrix(mat.shape, dtype=np.float32)
    out = sp_mat.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=mat.shape,
        dtype=np.float32,
    )
    return out.maximum(out.T).tocsr()


def _set_ic(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
    n = len(genes)
    t2i: dict[str, int] = {}
    r: list[int] = []
    c: list[int] = []
    for gi, g in enumerate(genes):
        for t in gsets.get(g, ()):
            ti = t2i.get(t)
            if ti is None:
                ti = len(t2i)
                t2i[t] = ti
            r.append(gi)
            c.append(ti)
    if not r:
        return sp_mat.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
    m = sp_mat.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, len(t2i)))
    ic = -np.log((np.asarray(m.sum(axis=0)).ravel() + 1.0) / (n + 1.0)).astype(np.float32)
    w = m.multiply(ic).tocsr()
    return w, np.asarray(w.sum(axis=1)).ravel().astype(np.float32)


def _set_cooccurrence_adj(
    w: sp_mat.csr_matrix,
    max_term_size: int = 150,
    topk: int = 32,
) -> sp_mat.csr_matrix:
    n = w.shape[0]
    if w.nnz == 0:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    nnz_per_col = np.diff(w.tocsc().indptr)
    keep = np.flatnonzero((nnz_per_col >= 2) & (nnz_per_col <= max_term_size))
    if len(keep) == 0:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    wk = w[:, keep].tocsr()
    # Downweight larger terms so small specific complexes/pathways dominate co-membership.
    inv_sz = (1.0 / np.sqrt(nnz_per_col[keep].astype(np.float32))).astype(np.float32)
    wk = wk.multiply(inv_sz).tocsr()
    sim = (wk @ wk.T).tocsr()
    sim.setdiag(0.0)
    sim.eliminate_zeros()
    return _normalize_sym(_topk_csr(sim, k=topk))


def _ic_jaccard_chunked(
    w: sp_mat.csr_matrix,
    rsum: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk_size: int = 65536,
) -> np.ndarray:
    n = len(ia)
    out = np.zeros(n, dtype=np.float32)
    if w.nnz == 0 or n == 0:
        return out
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        a_sl, b_sl = ia[s0:s1], ib[s0:s1]
        inter = np.asarray(w[a_sl].minimum(w[b_sl]).sum(axis=1)).ravel().astype(np.float32)
        out[s0:s1] = inter / np.maximum(rsum[a_sl] + rsum[b_sl] - inter, 1e-6)
    return out


def _sparse_dot_chunked(
    mat: sp_mat.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk_size: int = 65536,
) -> np.ndarray:
    n = len(ia)
    out = np.zeros(n, dtype=np.float32)
    if mat.nnz == 0 or n == 0:
        return out
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        a_sl, b_sl = ia[s0:s1], ib[s0:s1]
        out[s0:s1] = np.asarray(mat[a_sl].multiply(mat[b_sl]).sum(axis=1)).ravel().astype(np.float32)
    return out


def _pair_cos_l2(
    mat: np.ndarray,
    has_mask: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(ia)
    cos = np.zeros(n, dtype=np.float32)
    l2 = np.zeros(n, dtype=np.float32)
    if n == 0 or mat.shape[1] == 0:
        return cos, l2
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        a_sl, b_sl = ia[s0:s1], ib[s0:s1]
        valid = has_mask[a_sl] & has_mask[b_sl]
        if not valid.any():
            continue
        vi = np.flatnonzero(valid)
        va = mat[a_sl[vi]]
        vb = mat[b_sl[vi]]
        c_val = np.einsum("ij,ij->i", va, vb, optimize=True).astype(np.float32)
        d_val = np.sqrt(np.maximum(2.0 - 2.0 * np.clip(c_val, -1.0, 1.0), 0.0)).astype(np.float32)
        cos[s0 + vi] = c_val
        l2[s0 + vi] = d_val
    return cos, l2


def _scipy_to_torch_coo(mat: sp_mat.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    if coo.nnz == 0:
        idx = torch.zeros((2, 0), dtype=torch.long, device=device)
        val = torch.zeros((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(idx, val, size=coo.shape, device=device).coalesce()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64)).to(device)
    val = torch.from_numpy(coo.data.astype(np.float32)).to(device)
    return torch.sparse_coo_tensor(idx, val, size=coo.shape, device=device).coalesce()


class MiT4SLStore:
    """Multi-species multi-omics and clean biological KG store (strictly SL-free)."""

    def __init__(self, species: tuple[str, ...] = ALL_SPECIES) -> None:
        self.sp: dict[str, dict] = {}
        fam_genes_by_sp: dict[str, set[str]] = {}
        try:
            fam_df = load_families().select(["species", "gene"])
            for sp_name, g in fam_df.iter_rows():
                fam_genes_by_sp.setdefault(str(sp_name), set()).add(str(g))
        except FileNotFoundError:
            fam_genes_by_sp = {}

        for sp_name in species:
            expr_view = SPECIES_EXPR_VIEW[sp_name]
            views = ["esm2_3b", "esmc_6b", "go_svd", "domain_svd", "ppi_emb", "string_emb", expr_view]

            # Build each species' compact proteome from PLM genes union benchmark schema genes.
            plm_genes, _ = load_gene_embeddings(sp_name, ["esm2_3b"])
            base_genes = set(plm_genes) | fam_genes_by_sp.get(sp_name, set())
            target_genes = sorted(base_genes) if base_genes else None

            genes, embs = load_gene_embeddings(sp_name, views, genes=target_genes)
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}

            esm2 = _pad_or_trim(embs.get("esm2_3b", np.zeros((n, 0), dtype=np.float32)), DIM_PLM)
            esmc = _pad_or_trim(embs.get("esmc_6b", np.zeros((n, 0), dtype=np.float32)), DIM_PLM)
            go_svd = _pad_or_trim(embs.get("go_svd", np.zeros((n, 0), dtype=np.float32)), DIM_GO)
            dom_svd = _pad_or_trim(embs.get("domain_svd", np.zeros((n, 0), dtype=np.float32)), DIM_DOM)
            ppi_emb = _pad_or_trim(embs.get("ppi_emb", np.zeros((n, 0), dtype=np.float32)), DIM_PPI)
            str_emb = _pad_or_trim(embs.get("string_emb", np.zeros((n, 0), dtype=np.float32)), DIM_STR)
            expr = _pad_or_trim(embs.get(expr_view, np.zeros((n, 0), dtype=np.float32)), DIM_EXPR)

            has_esm2 = _nonzero_mask(esm2)
            has_esmc = _nonzero_mask(esmc)
            has_go = _nonzero_mask(go_svd)
            has_dom = _nonzero_mask(dom_svd)
            has_ppi_emb = _nonzero_mask(ppi_emb)
            has_str_emb = _nonzero_mask(str_emb)
            has_expr = _nonzero_mask(expr)

            ppi = load_pair_edges(sp_name, "ppi")
            str_e = load_pair_edges(sp_name, "string")
            para = load_pair_edges(sp_name, "paralog")
            diam = load_pair_edges(sp_name, "diamond")

            hom_edges: dict[tuple[str, str], float] = dict(para)
            for k_edge, v_edge in diam.items():
                if v_edge > hom_edges.get(k_edge, 0.0):
                    hom_edges[k_edge] = v_edge

            raw_ppi = _raw_sym_adj(n, g2i, ppi)
            raw_str = _raw_sym_adj(n, g2i, str_e)
            raw_hom = _topk_csr(_raw_sym_adj(n, g2i, hom_edges), k=32)

            a_ppi = _normalize_sym(raw_ppi)
            a_str = _normalize_sym(raw_str)
            a_hom = _normalize_sym(raw_hom)
            u_ppi = _row_l2_normalize(raw_ppi)
            u_str = _row_l2_normalize(raw_str)

            w_go = _set_ic(genes, load_gene_sets(sp_name, "go_prop"))
            w_cpx = _set_ic(genes, load_gene_sets(sp_name, "complexes"))
            w_rea = _set_ic(genes, load_gene_sets(sp_name, "reactome"))
            w_keg = _set_ic(genes, load_gene_sets(sp_name, "kegg"))
            w_loc = _set_ic(genes, load_gene_sets(sp_name, "loc"))

            a_cpx = _set_cooccurrence_adj(w_cpx[0], max_term_size=150, topk=32)
            w_path_mat = sp_mat.hstack([w_rea[0], w_keg[0]], format="csr")
            a_path = _set_cooccurrence_adj(w_path_mat, max_term_size=150, topk=32)

            rels = (a_ppi, a_str, a_hom, a_cpx, a_path)
            degs = np.column_stack([
                np.log1p(np.asarray((adj > 0).sum(axis=1)).ravel().astype(np.float32))
                for adj in rels
            ]).astype(np.float32)
            mod_flags = np.column_stack([
                has_esm2.astype(np.float32),
                has_esmc.astype(np.float32),
                has_go.astype(np.float32),
                has_dom.astype(np.float32),
                (has_ppi_emb | has_str_emb).astype(np.float32),
                has_expr.astype(np.float32),
            ]).astype(np.float32)

            self.sp[sp_name] = {
                "genes": genes,
                "g2i": g2i,
                "esm2": esm2,
                "esmc": esmc,
                "go_svd": go_svd,
                "dom_svd": dom_svd,
                "ppi_emb": ppi_emb,
                "str_emb": str_emb,
                "expr": expr,
                "has_esm2": has_esm2,
                "has_esmc": has_esmc,
                "has_go": has_go,
                "has_dom": has_dom,
                "has_ppi_emb": has_ppi_emb,
                "has_str_emb": has_str_emb,
                "has_expr": has_expr,
                "ppi": ppi,
                "str_e": str_e,
                "para": para,
                "diam": diam,
                "raw_ppi": raw_ppi,
                "raw_str": raw_str,
                "rels": rels,
                "u_ppi": u_ppi,
                "u_str": u_str,
                "degs": degs,
                "mod_flags": mod_flags,
                "w_go": w_go,
                "w_cpx": w_cpx,
                "w_rea": w_rea,
                "w_keg": w_keg,
                "w_loc": w_loc,
            }


@dataclass
class FoldScalers:
    global_stats: dict[str, tuple[np.ndarray, np.ndarray]]
    sp_stats: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    deg_mean: np.ndarray
    deg_std: np.ndarray


def _fit_mean_std(blocks: list[np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray]:
    if not blocks:
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    mat = np.vstack(blocks).astype(np.float64, copy=False)
    if mat.shape[0] < 2:
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    mu = mat.mean(axis=0).astype(np.float32)
    sd = mat.std(axis=0).astype(np.float32)
    sd = np.where(sd > 1e-4, sd, 1.0).astype(np.float32)
    return mu, sd


def _apply_masked_standardize(
    mat: np.ndarray,
    has_mask: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float32)
    if has_mask.any():
        z = (mat[has_mask] - mu) / sd
        out[has_mask] = np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -6.0, 6.0)
    return out


def fit_fold_scalers(
    store: MiT4SLStore,
    tr_df: pl.DataFrame,
    universal_only: bool,
) -> FoldScalers:
    """Fit all gene-modality and degree scalers strictly on training genes."""
    tr_genes_by_sp: dict[str, np.ndarray] = {}
    for (sp_name,), grp in tr_df.select(["species", "gene_a", "gene_b"]).group_by(["species"]):
        if sp_name not in store.sp:
            continue
        g2i = store.sp[sp_name]["g2i"]
        gs = set(grp["gene_a"].to_list()) | set(grp["gene_b"].to_list())
        idx = np.array(sorted({g2i[g] for g in gs if g in g2i}), dtype=np.int32)
        if len(idx) > 0:
            tr_genes_by_sp[sp_name] = idx

    global_specs = [("esm2", "has_esm2", DIM_PLM), ("esmc", "has_esmc", DIM_PLM)]
    if not universal_only:
        global_specs.extend([
            ("go_svd", "has_go", DIM_GO),
            ("dom_svd", "has_dom", DIM_DOM),
            ("ppi_emb", "has_ppi_emb", DIM_PPI),
            ("str_emb", "has_str_emb", DIM_STR),
            ("expr", "has_expr", DIM_EXPR),
        ])

    global_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, mkey, dim in global_specs:
        blocks = []
        for sp_name, idx in tr_genes_by_sp.items():
            sd = store.sp[sp_name]
            valid = idx[sd[mkey][idx]]
            if len(valid) > 0:
                blocks.append(sd[key][valid])
        global_stats[key] = _fit_mean_std(blocks, dim)

    sp_stats: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if not universal_only:
        for key, mkey, dim in (
            ("ppi_emb", "has_ppi_emb", DIM_PPI),
            ("str_emb", "has_str_emb", DIM_STR),
            ("expr", "has_expr", DIM_EXPR),
        ):
            for sp_name, idx in tr_genes_by_sp.items():
                sd = store.sp[sp_name]
                valid = idx[sd[mkey][idx]]
                if len(valid) >= 16:
                    sp_stats[(sp_name, key)] = _fit_mean_std([sd[key][valid]], dim)

    deg_blocks = [store.sp[sp_name]["degs"][idx] for sp_name, idx in tr_genes_by_sp.items()]
    deg_mean, deg_std = _fit_mean_std(deg_blocks, NUM_KG_RELATIONS)

    return FoldScalers(
        global_stats=global_stats,
        sp_stats=sp_stats,
        deg_mean=deg_mean,
        deg_std=deg_std,
    )


def fit_pair_scaler(raw_tr_pair_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and std strictly on training pairwise scalar features."""
    if len(raw_tr_pair_feats) < 2:
        return np.zeros(DIM_PAIR_FEATS, dtype=np.float32), np.ones(DIM_PAIR_FEATS, dtype=np.float32)
    pf64 = np.nan_to_num(raw_tr_pair_feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mean = pf64.mean(axis=0).astype(np.float32)
    std = pf64.std(axis=0).astype(np.float32)
    std = np.where(std > 1e-4, std, 1.0).astype(np.float32)
    return mean, std


@dataclass
class GraphBank:
    num_nodes: int
    esm2: torch.Tensor
    esmc: torch.Tensor
    go_svd: torch.Tensor
    dom_svd: torch.Tensor
    ppi_emb: torch.Tensor
    str_emb: torch.Tensor
    expr: torch.Tensor
    node_stats: torch.Tensor
    rel_adjs: list[torch.Tensor]
    gid_map: dict[tuple[str, str], int]


def build_graph_bank(
    store: MiT4SLStore,
    species_list: list[str],
    scalers: FoldScalers,
    universal_only: bool,
    device: torch.device,
) -> GraphBank:
    """Build GPU-ready standardized multi-omics node bank and sparse biological KG relations."""
    active_sps = [sp_name for sp_name in sorted(set(species_list)) if sp_name in store.sp]

    # Reserve row 0 as an all-zero OOV padding node.
    gid_map: dict[tuple[str, str], int] = {}
    esm2_parts = [np.zeros((1, DIM_PLM), dtype=np.float32)]
    esmc_parts = [np.zeros((1, DIM_PLM), dtype=np.float32)]
    go_parts = [np.zeros((1, DIM_GO), dtype=np.float32)]
    dom_parts = [np.zeros((1, DIM_DOM), dtype=np.float32)]
    ppi_parts = [np.zeros((1, DIM_PPI), dtype=np.float32)]
    str_parts = [np.zeros((1, DIM_STR), dtype=np.float32)]
    expr_parts = [np.zeros((1, DIM_EXPR), dtype=np.float32)]
    stats_parts = [np.zeros((1, DIM_NODE_STATS), dtype=np.float32)]
    rel_blocks: list[list[sp_mat.csr_matrix]] = [[sp_mat.csr_matrix((1, 1), dtype=np.float32)] for _ in range(NUM_KG_RELATIONS)]

    offset = 1
    for sp_name in active_sps:
        sd = store.sp[sp_name]
        n = len(sd["genes"])
        for local_i, g in enumerate(sd["genes"]):
            gid_map[(sp_name, g)] = offset + local_i
        offset += n

        esm2_parts.append(_apply_masked_standardize(sd["esm2"], sd["has_esm2"], *scalers.global_stats["esm2"]))
        esmc_parts.append(_apply_masked_standardize(sd["esmc"], sd["has_esmc"], *scalers.global_stats["esmc"]))

        degs_z = np.clip((sd["degs"] - scalers.deg_mean) / scalers.deg_std, -6.0, 6.0).astype(np.float32)
        mod_flags = sd["mod_flags"].copy()

        if universal_only:
            go_parts.append(np.zeros((n, DIM_GO), dtype=np.float32))
            dom_parts.append(np.zeros((n, DIM_DOM), dtype=np.float32))
            ppi_parts.append(np.zeros((n, DIM_PPI), dtype=np.float32))
            str_parts.append(np.zeros((n, DIM_STR), dtype=np.float32))
            expr_parts.append(np.zeros((n, DIM_EXPR), dtype=np.float32))
            mod_flags[:, 2:] = 0.0
        else:
            go_parts.append(_apply_masked_standardize(sd["go_svd"], sd["has_go"], *scalers.global_stats["go_svd"]))
            dom_parts.append(_apply_masked_standardize(sd["dom_svd"], sd["has_dom"], *scalers.global_stats["dom_svd"]))
            p_mu, p_sd = scalers.sp_stats.get((sp_name, "ppi_emb"), scalers.global_stats["ppi_emb"])
            s_mu, s_sd = scalers.sp_stats.get((sp_name, "str_emb"), scalers.global_stats["str_emb"])
            e_mu, e_sd = scalers.sp_stats.get((sp_name, "expr"), scalers.global_stats["expr"])
            ppi_parts.append(_apply_masked_standardize(sd["ppi_emb"], sd["has_ppi_emb"], p_mu, p_sd))
            str_parts.append(_apply_masked_standardize(sd["str_emb"], sd["has_str_emb"], s_mu, s_sd))
            expr_parts.append(_apply_masked_standardize(sd["expr"], sd["has_expr"], e_mu, e_sd))

        stats_parts.append(np.hstack([degs_z, mod_flags]).astype(np.float32))
        for r_idx in range(NUM_KG_RELATIONS):
            rel_blocks[r_idx].append(sd["rels"][r_idx])

    rel_adjs = [
        _scipy_to_torch_coo(sp_mat.block_diag(blocks, format="csr"), device)
        for blocks in rel_blocks
    ]

    return GraphBank(
        num_nodes=offset,
        esm2=torch.from_numpy(np.vstack(esm2_parts)).to(device),
        esmc=torch.from_numpy(np.vstack(esmc_parts)).to(device),
        go_svd=torch.from_numpy(np.vstack(go_parts)).to(device),
        dom_svd=torch.from_numpy(np.vstack(dom_parts)).to(device),
        ppi_emb=torch.from_numpy(np.vstack(ppi_parts)).to(device),
        str_emb=torch.from_numpy(np.vstack(str_parts)).to(device),
        expr=torch.from_numpy(np.vstack(expr_parts)).to(device),
        node_stats=torch.from_numpy(np.vstack(stats_parts)).to(device),
        rel_adjs=rel_adjs,
        gid_map=gid_map,
    )


@dataclass
class CellGraphBank:
    num_cells: int  # Excludes row 0 (non-human / unmapped pan-cancer row)
    cell_row_to_bank: dict[int, int]
    cell_state: torch.Tensor  # (num_cells + 1, DIM_CELL_STATE)
    gene_idx: torch.Tensor  # (M_nodes,) global gene indices in GraphBank
    node_omics: torch.Tensor  # (M_nodes, 5)
    node_cell: torch.Tensor  # (M_nodes,) values in 0..num_cells-1
    node_weight: torch.Tensor  # (M_nodes,) expression weights summing to 1 per cell
    edge_src: torch.Tensor  # (M_edges,)
    edge_dst: torch.Tensor  # (M_edges,)
    edge_attr: torch.Tensor  # (M_edges, 3)


def build_cell_graph_bank(
    store: MiT4SLStore,
    h_ctx: HumanCellContext | None,
    contexts: list[str],
    tr_human_genes: set[str],
    gid_map: dict[tuple[str, str], int],
    device: torch.device,
    max_nodes_per_cell: int = 160,
) -> CellGraphBank:
    """Construct batched cell-line contextualized PPI subgraphs strictly on training genes."""
    empty = CellGraphBank(
        num_cells=0,
        cell_row_to_bank={},
        cell_state=torch.zeros((1, DIM_CELL_STATE), dtype=torch.float32, device=device),
        gene_idx=torch.zeros((0,), dtype=torch.long, device=device),
        node_omics=torch.zeros((0, 5), dtype=torch.float32, device=device),
        node_cell=torch.zeros((0,), dtype=torch.long, device=device),
        node_weight=torch.zeros((0,), dtype=torch.float32, device=device),
        edge_src=torch.zeros((0,), dtype=torch.long, device=device),
        edge_dst=torch.zeros((0,), dtype=torch.long, device=device),
        edge_attr=torch.zeros((0, 3), dtype=torch.float32, device=device),
    )
    if h_ctx is None or "human" not in store.sp or not contexts:
        return empty

    sd = store.sp["human"]
    raw_ppi = sd["raw_ppi"]
    raw_str = sd["raw_str"]
    g2i = sd["g2i"]

    # Restrict contextualized cell-line subgraph nodes strictly to training genes (CV3-safe).
    cand_genes = sorted(
        g for g in tr_human_genes
        if g in h_ctx.ex_g2i and ("human", g) in gid_map and g in g2i
    )
    if not cand_genes:
        return empty

    cand_ex_idx = np.array([h_ctx.ex_g2i[g] for g in cand_genes], dtype=np.int32)
    cand_cn_idx = np.array([h_ctx.cn_g2i.get(g, -1) for g in cand_genes], dtype=np.int32)
    cand_som_idx = np.array([h_ctx.som_g2i.get(g, -1) for g in cand_genes], dtype=np.int32)
    cand_local_idx = np.array([g2i[g] for g in cand_genes], dtype=np.int32)
    cand_global_idx = np.array([gid_map[("human", g)] for g in cand_genes], dtype=np.int64)

    resolved = h_ctx.resolve_rows(list(dict.fromkeys(contexts)))
    active_c_rows = sorted({int(r) for r in resolved if r > 0})
    if not active_c_rows:
        return empty

    cell_row_to_bank: dict[int, int] = {}
    state_rows = [np.zeros(DIM_CELL_STATE, dtype=np.float32)]
    gene_idx_parts: list[np.ndarray] = []
    node_omics_parts: list[np.ndarray] = []
    node_cell_parts: list[np.ndarray] = []
    node_weight_parts: list[np.ndarray] = []
    edge_src_parts: list[np.ndarray] = []
    edge_dst_parts: list[np.ndarray] = []
    edge_attr_parts: list[np.ndarray] = []

    node_offset = 0
    bank_idx = 0

    for c_row in active_c_rows:
        x0_row = c_row - 1
        ex_vals = h_ctx.ex_z[x0_row, cand_ex_idx]
        ex_pan = h_ctx.ex_pan[cand_ex_idx]
        finite = np.isfinite(ex_vals)
        if not finite.any():
            continue

        fin_pos = np.flatnonzero(finite)
        fin_ex = ex_vals[fin_pos]
        k = min(max_nodes_per_cell, len(fin_pos))
        if len(fin_pos) > k:
            top_rel = np.argpartition(fin_ex, -k)[-k:]
            top_rel = top_rel[np.argsort(-fin_ex[top_rel])]
            sel = fin_pos[top_rel]
        else:
            sel = fin_pos[np.argsort(-fin_ex)]

        m = len(sel)
        if m == 0:
            continue

        ex_sel = ex_vals[sel].astype(np.float32)
        ex_delta = (ex_sel - ex_pan[sel]).astype(np.float32)

        cn_sel = np.zeros(m, dtype=np.float32)
        cn_i = cand_cn_idx[sel]
        ok_cn = cn_i >= 0
        if ok_cn.any():
            cv = h_ctx.cn_z[x0_row, cn_i[ok_cn]]
            pv = h_ctx.cn_pan[cn_i[ok_cn]]
            cn_sel[ok_cn] = np.where(np.isfinite(cv), cv, pv).astype(np.float32)

        inact_sel = np.zeros(m, dtype=np.float32)
        mut_sel = np.zeros(m, dtype=np.float32)
        som_i = cand_som_idx[sel]
        ok_som = som_i >= 0
        if ok_som.any() and h_ctx.inact is not None:
            inact_sel[ok_som] = (h_ctx.inact[x0_row, som_i[ok_som]].toarray().ravel() > 0).astype(np.float32)
            if h_ctx.mut is not None:
                mut_sel[ok_som] = (h_ctx.mut[x0_row, som_i[ok_som]].toarray().ravel() > 0).astype(np.float32)

        omics = np.column_stack([ex_sel, ex_delta, cn_sel, inact_sel, mut_sel]).astype(np.float32)
        omics = np.nan_to_num(omics, nan=0.0, posinf=0.0, neginf=0.0)

        w_logits = ex_sel - float(ex_sel.max())
        w_exp = np.exp(np.clip(w_logits, -12.0, 0.0))
        w_norm = (w_exp / max(float(w_exp.sum()), 1e-8)).astype(np.float32)

        # Induce the cell-line contextualized PPI+STRING subgraph on the selected training genes.
        loc_sel = cand_local_idx[sel]
        sub_ppi = raw_ppi[loc_sel][:, loc_sel].tocoo()
        sub_str = raw_str[loc_sel][:, loc_sel].tocoo()

        edge_map: dict[tuple[int, int], tuple[float, float]] = {}
        for u, v, wv in zip(sub_ppi.row.tolist(), sub_ppi.col.tolist(), sub_ppi.data.tolist()):
            if u != v:
                edge_map[(u, v)] = (float(wv), 0.0)
        for u, v, wv in zip(sub_str.row.tolist(), sub_str.col.tolist(), sub_str.data.tolist()):
            if u != v:
                prev_p, prev_s = edge_map.get((u, v), (0.0, 0.0))
                edge_map[(u, v)] = (prev_p, max(prev_s, float(wv)))

        # Self-loops guarantee every node has >= 1 incoming edge for GENConv softmax stability.
        e_src = np.empty(len(edge_map) + m, dtype=np.int64)
        e_dst = np.empty(len(edge_map) + m, dtype=np.int64)
        e_attr = np.zeros((len(edge_map) + m, 3), dtype=np.float32)

        idx_e = 0
        for (u, v), (pw, sw) in edge_map.items():
            e_src[idx_e] = node_offset + u
            e_dst[idx_e] = node_offset + v
            co_act = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (ex_sel[u] + ex_sel[v]), -8.0, 8.0)))
            e_attr[idx_e, 0] = pw
            e_attr[idx_e, 1] = sw
            e_attr[idx_e, 2] = co_act
            idx_e += 1

        self_ids = node_offset + np.arange(m, dtype=np.int64)
        e_src[idx_e:] = self_ids
        e_dst[idx_e:] = self_ids
        e_attr[idx_e:, 2] = 1.0

        cell_row_to_bank[c_row] = bank_idx + 1
        state_rows.append(h_ctx.cell_state[c_row].astype(np.float32))
        gene_idx_parts.append(cand_global_idx[sel])
        node_omics_parts.append(omics)
        node_cell_parts.append(np.full(m, bank_idx, dtype=np.int64))
        node_weight_parts.append(w_norm)
        edge_src_parts.append(e_src)
        edge_dst_parts.append(e_dst)
        edge_attr_parts.append(e_attr)

        node_offset += m
        bank_idx += 1

    if bank_idx == 0:
        return empty

    return CellGraphBank(
        num_cells=bank_idx,
        cell_row_to_bank=cell_row_to_bank,
        cell_state=torch.from_numpy(np.vstack(state_rows)).to(device),
        gene_idx=torch.from_numpy(np.concatenate(gene_idx_parts)).to(device),
        node_omics=torch.from_numpy(np.vstack(node_omics_parts)).to(device),
        node_cell=torch.from_numpy(np.concatenate(node_cell_parts)).to(device),
        node_weight=torch.from_numpy(np.concatenate(node_weight_parts)).to(device),
        edge_src=torch.from_numpy(np.concatenate(edge_src_parts)).to(device),
        edge_dst=torch.from_numpy(np.concatenate(edge_dst_parts)).to(device),
        edge_attr=torch.from_numpy(np.vstack(edge_attr_parts)).to(device),
    )


def _extract_human_gene_ctx(
    h_ctx: HumanCellContext,
    c_rows: np.ndarray,
    genes: list[str],
) -> np.ndarray:
    """Vectorized per-gene cell-line omics [expr_z, expr_delta, cn_z, inact, mut, has_cell]."""
    n = len(genes)
    out = np.zeros((n, DIM_GENE_CTX), dtype=np.float32)
    has_c = c_rows > 0
    out[:, 5] = has_c.astype(np.float32)
    x0_rows = c_rows - 1

    ei = np.array([h_ctx.ex_g2i.get(g, -1) for g in genes], dtype=np.int32)
    ve = ei >= 0
    if ve.any():
        vi = np.flatnonzero(ve)
        pan = h_ctx.ex_pan[ei[vi]]
        val = pan.copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cv = h_ctx.ex_z[x0_rows[vi[hi]], ei[vi[hi]]]
            ok = np.isfinite(cv)
            val[hi[ok]] = cv[ok]
        out[vi, 0] = val
        out[vi, 1] = val - pan

    ci = np.array([h_ctx.cn_g2i.get(g, -1) for g in genes], dtype=np.int32)
    vc = ci >= 0
    if vc.any():
        vi = np.flatnonzero(vc)
        val = h_ctx.cn_pan[ci[vi]].copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cv = h_ctx.cn_z[x0_rows[vi[hi]], ci[vi[hi]]]
            ok = np.isfinite(cv)
            val[hi[ok]] = cv[ok]
        out[vi, 2] = val

    if h_ctx.inact is not None and has_c.any():
        hi = np.flatnonzero(has_c)
        cr = x0_rows[hi]
        si = np.array([h_ctx.som_g2i.get(genes[i], -1) for i in hi], dtype=np.int32)
        ms = si >= 0
        if ms.any():
            out[hi[ms], 3] = (np.asarray(h_ctx.inact[cr[ms], si[ms]]).ravel() > 0).astype(np.float32)
            if h_ctx.mut is not None:
                out[hi[ms], 4] = (np.asarray(h_ctx.mut[cr[ms], si[ms]]).ravel() > 0).astype(np.float32)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class PairFeatureArrays:
    ia: np.ndarray  # (N,) int64 global node indices
    ib: np.ndarray  # (N,) int64 global node indices
    cid: np.ndarray  # (N,) int64 cell-bank indices
    pair_feats: np.ndarray  # (N, DIM_PAIR_FEATS) float32
    pair_ctx: np.ndarray  # (N, DIM_PAIR_CTX) float32
    ga_ctx: np.ndarray  # (N, DIM_GENE_CTX) float32
    gb_ctx: np.ndarray  # (N, DIM_GENE_CTX) float32


def extract_raw_pair_arrays(
    df: pl.DataFrame,
    store: MiT4SLStore,
    gid_map: dict[tuple[str, str], int],
    h_ctx: HumanCellContext | None,
    cell_row_to_bank: dict[int, int],
    universal_only: bool,
) -> PairFeatureArrays:
    """Extract strictly symmetric pair indices, biological relational scalars, and cell-line omics.

    Reads only (`species`, `gene_a`, `gene_b`, `context`) so target/eval columns are never touched.
    """
    n = len(df)
    ia_glob = np.zeros(n, dtype=np.int64)
    ib_glob = np.zeros(n, dtype=np.int64)
    cid = np.zeros(n, dtype=np.int64)
    pf = np.zeros((n, DIM_PAIR_FEATS), dtype=np.float32)
    pair_ctx = np.zeros((n, DIM_PAIR_CTX), dtype=np.float32)
    ga_ctx = np.zeros((n, DIM_GENE_CTX), dtype=np.float32)
    gb_ctx = np.zeros((n, DIM_GENE_CTX), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp_name,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp_name not in store.sp:
            continue
        sd = store.sp[sp_name]
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list()
        g2i = sd["g2i"]

        ia_glob[rows] = np.array([gid_map.get((sp_name, g), 0) for g in ga], dtype=np.int64)
        ib_glob[rows] = np.array([gid_map.get((sp_name, g), 0) for g in gb], dtype=np.int64)

        ia_loc = np.array([g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib_loc = np.array([g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia_loc >= 0) & (ib_loc >= 0)
        if ok.any():
            vi = np.flatnonzero(ok)
            r_ok = rows[vi]
            ia_v = ia_loc[vi]
            ib_v = ib_loc[vi]

            esm2_c, esm2_d = _pair_cos_l2(sd["esm2"], sd["has_esm2"], ia_v, ib_v)
            esmc_c, esmc_d = _pair_cos_l2(sd["esmc"], sd["has_esmc"], ia_v, ib_v)
            go_c, _ = _pair_cos_l2(sd["go_svd"], sd["has_go"], ia_v, ib_v)
            dom_c, _ = _pair_cos_l2(sd["dom_svd"], sd["has_dom"], ia_v, ib_v)
            ppi_c, _ = _pair_cos_l2(sd["ppi_emb"], sd["has_ppi_emb"], ia_v, ib_v)
            str_c, _ = _pair_cos_l2(sd["str_emb"], sd["has_str_emb"], ia_v, ib_v)
            exp_c, _ = _pair_cos_l2(sd["expr"], sd["has_expr"], ia_v, ib_v)

            ppi_d = sd["ppi"]
            str_d = sd["str_e"]
            par_d = sd["para"]
            dia_d = sd["diam"]

            ppi1 = np.array([ppi_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
            str1 = np.array([str_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
            par1 = np.array([par_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
            dia1 = np.array([dia_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)

            ppi2 = _sparse_dot_chunked(sd["u_ppi"], ia_v, ib_v)
            str2 = _sparse_dot_chunked(sd["u_str"], ia_v, ib_v)

            goj = _ic_jaccard_chunked(*sd["w_go"], ia_v, ib_v)
            cpxj = _ic_jaccard_chunked(*sd["w_cpx"], ia_v, ib_v)
            reaj = _ic_jaccard_chunked(*sd["w_rea"], ia_v, ib_v)
            kegj = _ic_jaccard_chunked(*sd["w_keg"], ia_v, ib_v)
            locj = _ic_jaccard_chunked(*sd["w_loc"], ia_v, ib_v)

            pf[r_ok] = np.column_stack([
                esm2_c, esmc_c, esm2_d, esmc_d,
                ppi1, str1, par1, dia1,
                ppi2, str2,
                goj, cpxj, reaj, kegj, locj,
                go_c, dom_c, ppi_c, str_c, exp_c,
            ])

        if not universal_only and sp_name == "human" and h_ctx is not None:
            c_rows = h_ctx.resolve_rows(ctxs)
            cid[rows] = np.array([cell_row_to_bank.get(int(r), 0) for r in c_rows], dtype=np.int64)
            pfc, _ = h_ctx.extract_pair_features(ctxs, ga, gb)
            pair_ctx[rows] = pfc
            ga_ctx[rows] = _extract_human_gene_ctx(h_ctx, c_rows, ga)
            gb_ctx[rows] = _extract_human_gene_ctx(h_ctx, c_rows, gb)

    pf = np.nan_to_num(pf, nan=0.0, posinf=0.0, neginf=0.0)
    return PairFeatureArrays(
        ia=ia_glob,
        ib=ib_glob,
        cid=cid,
        pair_feats=pf,
        pair_ctx=pair_ctx,
        ga_ctx=ga_ctx,
        gb_ctx=gb_ctx,
    )


def standardize_pair_feats(pf: np.ndarray, pair_mean: np.ndarray, pair_std: np.ndarray) -> np.ndarray:
    z = (pf - pair_mean) / pair_std
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -6.0, 6.0).astype(np.float32)


class MultiRelationalHGTLayer(nn.Module):
    """Pure-PyTorch Heterogeneous Graph Transformer layer over multiple biological KG relations."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_relations: int = NUM_KG_RELATIONS,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_relations = num_relations
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        # Relation slot 0 is self-context; slots 1..R are biological KG relations.
        self.msg_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_relations)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_relations + 1)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_relations + 1)])
        self.rel_priors = nn.Parameter(torch.ones(num_relations + 1, num_heads))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, rel_adjs: list[torch.Tensor]) -> torch.Tensor:
        x = self.norm1(h)
        n = x.shape[0]
        q = self.q_proj(x).view(n, self.num_heads, self.head_dim)

        rel_inputs: list[torch.Tensor] = [x]
        for r_idx, adj in enumerate(rel_adjs):
            m = self.msg_projs[r_idx](x)
            if adj._nnz() > 0:
                rel_inputs.append(torch.sparse.mm(adj, m))
            else:
                rel_inputs.append(torch.zeros_like(m))

        ks = torch.stack(
            [self.k_projs[i](rel_inputs[i]).view(n, self.num_heads, self.head_dim) for i in range(self.num_relations + 1)],
            dim=1,
        )  # (N, R+1, H, Dh)
        vs = torch.stack(
            [self.v_projs[i](rel_inputs[i]).view(n, self.num_heads, self.head_dim) for i in range(self.num_relations + 1)],
            dim=1,
        )  # (N, R+1, H, Dh)

        att_logits = (q.unsqueeze(1) * ks).sum(dim=-1) * self.scale  # (N, R+1, H)
        att_logits = att_logits * self.rel_priors.unsqueeze(0)
        att = torch.softmax(att_logits, dim=1)
        agg = (att.unsqueeze(-1) * vs).sum(dim=1).reshape(n, self.d_model)

        h = h + self.drop(self.out_proj(agg))
        h = h + self.ffn(self.norm2(h))
        return h


class BiomedicalKGEncoder(nn.Module):
    """Multi-omics node encoder + 3-layer pure-PyTorch Multi-Relational HGT KG encoder."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Learned per-modality projections (no lossy SVD bottleneck).
        self.esm2_proj = nn.Sequential(nn.Linear(DIM_PLM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.esmc_proj = nn.Sequential(nn.Linear(DIM_PLM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.go_proj = nn.Sequential(nn.Linear(DIM_GO, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.dom_proj = nn.Sequential(nn.Linear(DIM_DOM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ppi_proj = nn.Sequential(nn.Linear(DIM_PPI, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.str_proj = nn.Sequential(nn.Linear(DIM_STR, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.expr_proj = nn.Sequential(nn.Linear(DIM_EXPR, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.stats_proj = nn.Sequential(nn.Linear(DIM_NODE_STATS, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.mod_gate = nn.Linear(d_model, 1)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            MultiRelationalHGTLayer(
                d_model=d_model,
                num_heads=num_heads,
                num_relations=NUM_KG_RELATIONS,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, bank: GraphBank, universal_only: bool) -> torch.Tensor:
        # Modality tokens: universal sequence & graph-degree tokens are always active;
        # species-local functional/network/expression modalities activate when not universal_only.
        toks = [
            self.esm2_proj(bank.esm2),
            self.esmc_proj(bank.esmc),
            self.stats_proj(bank.node_stats),
        ]
        if not universal_only:
            toks.extend([
                self.go_proj(bank.go_svd),
                self.dom_proj(bank.dom_svd),
                self.ppi_proj(bank.ppi_emb),
                self.str_proj(bank.str_emb),
                self.expr_proj(bank.expr),
            ])

        stacked = torch.stack(toks, dim=1)  # (N, M, D)
        weights = torch.softmax(self.mod_gate(stacked), dim=1)  # (N, M, 1)
        h = self.in_drop(self.in_norm((weights * stacked).sum(dim=1)))

        for layer in self.layers:
            h = layer(h, bank.rel_adjs)
        return self.out_proj(self.out_norm(h))


class SequenceEncoder(nn.Module):
    """Dual-PLM sequence encoder (ESM2-3B + ESMC-6B) with cell-line mean+max pooling."""

    def __init__(self, d_plm: int = DIM_PLM, d_hid: int = 256, d_out: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.esm2_mlp = nn.Sequential(
            nn.Linear(d_plm, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_out),
        )
        self.esmc_mlp = nn.Sequential(
            nn.Linear(d_plm, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_out),
        )
        self.gate = nn.Linear(2 * d_out, d_out)
        self.out_norm = nn.LayerNorm(d_out)

        # Cell-line sequence readout (concatenated avg-pool + max-pool -> d_out).
        self.linear_seqcell = nn.Sequential(
            nn.Linear(2 * d_out, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
        )

    def encode_genes(self, esm2: torch.Tensor, esmc: torch.Tensor) -> torch.Tensor:
        h1 = self.esm2_mlp(esm2)
        h2 = self.esmc_mlp(esmc)
        alpha = torch.sigmoid(self.gate(torch.cat([h1, h2], dim=-1)))
        return self.out_norm(alpha * h1 + (1.0 - alpha) * h2)

    def encode_cells(self, seq_nodes: torch.Tensor, cell_bank: CellGraphBank) -> torch.Tensor:
        d = seq_nodes.shape[1]
        out = torch.zeros((cell_bank.num_cells + 1, d), dtype=seq_nodes.dtype, device=seq_nodes.device)
        if cell_bank.num_cells == 0 or cell_bank.gene_idx.numel() == 0:
            return out
        x = seq_nodes[cell_bank.gene_idx]  # (M, d)
        c_idx = cell_bank.node_cell  # (M,) in 0..C-1
        c_exp = c_idx.unsqueeze(1).expand(-1, d)

        mean_pool = torch.zeros((cell_bank.num_cells, d), dtype=x.dtype, device=x.device)
        mean_pool.index_add_(0, c_idx, x * cell_bank.node_weight.unsqueeze(1))

        max_pool = torch.zeros((cell_bank.num_cells, d), dtype=x.dtype, device=x.device)
        max_pool = max_pool.scatter_reduce(0, c_exp, x, reduce="amax", include_self=False)

        out[1:] = self.linear_seqcell(torch.cat([mean_pool, max_pool], dim=-1))
        return out


class GENConvLayer(nn.Module):
    """Pure-PyTorch GENConv (DeeperGCN) with learnable-temperature softmax edge aggregation."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.t = nn.Parameter(torch.tensor(1.0))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_emb: torch.Tensor,
    ) -> torch.Tensor:
        n, d = x.shape
        msg = F.relu(x[edge_src] + edge_emb) + 1e-6  # (E, d)
        beta = self.t.clamp(0.05, 10.0)
        scaled = (beta * msg).clamp(-20.0, 20.0)

        dst_exp = edge_dst.unsqueeze(1).expand(-1, d)
        max_per_dst = torch.zeros((n, d), dtype=x.dtype, device=x.device)
        max_per_dst = max_per_dst.scatter_reduce(0, dst_exp, scaled, reduce="amax", include_self=False)

        exp_w = torch.exp(scaled - max_per_dst[edge_dst])
        denom = torch.zeros((n, d), dtype=x.dtype, device=x.device)
        denom.index_add_(0, edge_dst, exp_w)

        num = torch.zeros((n, d), dtype=x.dtype, device=x.device)
        num.index_add_(0, edge_dst, exp_w * msg)

        agg = num / denom.clamp_min(1e-6)
        return self.mlp(x + agg)


class CellLineGraphEncoder(nn.Module):
    """Pure-PyTorch residual DeepGCN/GENConv encoder over contextualized cell-line PPI subgraphs."""

    def __init__(self, d_model: int = 128, num_layers: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(d_model + 5, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.edge_encoder = nn.Linear(3, d_model)
        self.convs = nn.ModuleList([GENConvLayer(d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.dropout = dropout
        self.readout = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, kg_nodes: torch.Tensor, cell_bank: CellGraphBank) -> torch.Tensor:
        d = kg_nodes.shape[1]
        out = torch.zeros((cell_bank.num_cells + 1, d), dtype=kg_nodes.dtype, device=kg_nodes.device)
        if cell_bank.num_cells == 0 or cell_bank.gene_idx.numel() == 0:
            return out

        x = self.node_encoder(torch.cat([kg_nodes[cell_bank.gene_idx], cell_bank.node_omics], dim=-1))
        e = self.edge_encoder(cell_bank.edge_attr)

        # First layer followed by pre-activation residual DeepGCNLayer (res+) blocks.
        x = self.convs[0](x, cell_bank.edge_src, cell_bank.edge_dst, e)
        for conv, norm in zip(self.convs[1:], self.norms[1:]):
            h = F.dropout(F.relu(norm(x)), p=self.dropout, training=self.training)
            x = x + conv(h, cell_bank.edge_src, cell_bank.edge_dst, e)

        x = F.dropout(F.relu(self.norms[0](x)), p=self.dropout, training=self.training)

        c_idx = cell_bank.node_cell
        c_exp = c_idx.unsqueeze(1).expand(-1, d)
        avg_pool = torch.zeros((cell_bank.num_cells, d), dtype=x.dtype, device=x.device)
        avg_pool = avg_pool.scatter_reduce(0, c_exp, x, reduce="mean", include_self=False)
        max_pool = torch.zeros((cell_bank.num_cells, d), dtype=x.dtype, device=x.device)
        max_pool = max_pool.scatter_reduce(0, c_exp, x, reduce="amax", include_self=False)

        out[1:] = self.readout(torch.cat([avg_pool, max_pool], dim=-1))
        return out


class MiT4SLNet(nn.Module):
    """Multi-omics Triplet Representation Network for cell-line-adapted SL prediction."""

    def __init__(
        self,
        d_emb: int = 128,
        kg_heads: int = 4,
        kg_layers: int = 3,
        cell_layers: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_emb = d_emb
        self.d_cell = 2 * d_emb

        self.kg_encoder = BiomedicalKGEncoder(
            d_model=d_emb,
            num_heads=kg_heads,
            num_layers=kg_layers,
            dropout=0.15,
        )
        self.seq_encoder = SequenceEncoder(
            d_plm=DIM_PLM,
            d_hid=256,
            d_out=d_emb,
            dropout=0.15,
        )
        self.cell_graph_encoder = CellLineGraphEncoder(
            d_model=d_emb,
            num_layers=cell_layers,
            dropout=0.10,
        )
        self.cell_state_proj = nn.Sequential(
            nn.LayerNorm(DIM_CELL_STATE),
            nn.Linear(DIM_CELL_STATE, d_emb),
            nn.GELU(),
            nn.Linear(d_emb, d_emb),
        )
        self.cell_fuse = nn.Sequential(
            nn.LayerNorm(3 * d_emb),
            nn.Linear(3 * d_emb, self.d_cell),
            nn.GELU(),
            nn.LayerNorm(self.d_cell),
        )

        # Per-gene cell-line FiLM adaptation conditioning both KG and Seq embeddings.
        self.gene_film = nn.Sequential(
            nn.LayerNorm(self.d_cell + DIM_GENE_CTX),
            nn.Linear(self.d_cell + DIM_GENE_CTX, 2 * d_emb),
            nn.GELU(),
            nn.Linear(2 * d_emb, 4 * d_emb),
        )
        self.kg_ad_norm = nn.LayerNorm(d_emb)
        self.seq_ad_norm = nn.LayerNorm(d_emb)

        # Joint cell-adapted gene representation for signed triplet metric learning.
        self.gene_metric_proj = nn.Sequential(
            nn.LayerNorm(2 * d_emb),
            nn.Linear(2 * d_emb, d_emb),
        )

        # Strictly symmetric pair-view projections (3*d_emb -> 2*d_emb).
        self.kg_pair_proj = nn.Sequential(
            nn.LayerNorm(3 * d_emb),
            nn.Linear(3 * d_emb, 2 * d_emb),
            nn.GELU(),
        )
        self.seq_pair_proj = nn.Sequential(
            nn.LayerNorm(3 * d_emb),
            nn.Linear(3 * d_emb, 2 * d_emb),
            nn.GELU(),
        )

        # Cross-modal triplet contrastive projection head (for InfoNCE).
        self.cl_proj = nn.Sequential(
            nn.LayerNorm(3 * d_emb + self.d_cell),
            nn.Linear(3 * d_emb + self.d_cell, 2 * d_emb),
            nn.GELU(),
            nn.Linear(2 * d_emb, d_emb),
        )

        # Joint multi-omics triplet classifier: [sl_logit, neg_epistasis].
        d_joint = 2 * d_emb + 2 * d_emb + self.d_cell + 2 + DIM_PAIR_FEATS + DIM_PAIR_CTX
        self.head_both = nn.Sequential(
            nn.LayerNorm(d_joint),
            nn.Linear(d_joint, 4 * d_emb),
            nn.GELU(),
            nn.Dropout(dropout + 0.1),
            nn.Linear(4 * d_emb, 2 * d_emb),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_emb, 2),
        )

        # Single-view auxiliary classifiers (KG-only and Seq-only triplet heads).
        d_single = 2 * d_emb + self.d_cell + DIM_PAIR_FEATS + DIM_PAIR_CTX
        self.head_kg = nn.Sequential(
            nn.LayerNorm(d_single),
            nn.Linear(d_single, 2 * d_emb),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_emb, 2),
        )
        self.head_seq = nn.Sequential(
            nn.LayerNorm(d_single),
            nn.Linear(d_single, 2 * d_emb),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_emb, 2),
        )

    @staticmethod
    def _sym_pair(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.cat([0.5 * (u + v), torch.abs(u - v), u * v], dim=-1)

    def encode_banks(
        self,
        graph_bank: GraphBank,
        cell_bank: CellGraphBank,
        universal_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kg_nodes = self.kg_encoder(graph_bank, universal_only=universal_only)
        seq_nodes = self.seq_encoder.encode_genes(graph_bank.esm2, graph_bank.esmc)

        cell_emb = torch.zeros(
            (cell_bank.num_cells + 1, self.d_cell),
            dtype=kg_nodes.dtype,
            device=kg_nodes.device,
        )
        if not universal_only and cell_bank.num_cells > 0:
            c_nx = self.cell_graph_encoder(kg_nodes, cell_bank)
            c_seq = self.seq_encoder.encode_cells(seq_nodes, cell_bank)
            c_st = torch.zeros_like(c_nx)
            c_st[1:] = self.cell_state_proj(cell_bank.cell_state[1:])
            cell_emb[1:] = self.cell_fuse(torch.cat([c_nx[1:], c_seq[1:], c_st[1:]], dim=-1))

        return kg_nodes, seq_nodes, cell_emb

    def _adapt_gene(
        self,
        kg: torch.Tensor,
        seq: torch.Tensor,
        c_emb: torch.Tensor,
        g_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_cell = g_ctx[:, 5:6]
        film = self.gene_film(torch.cat([c_emb, g_ctx], dim=-1))
        g_kg, b_kg, g_seq, b_seq = film.chunk(4, dim=-1)
        kg_ad = self.kg_ad_norm(kg * (1.0 + 0.5 * has_cell * torch.tanh(g_kg)) + 0.5 * has_cell * b_kg)
        seq_ad = self.seq_ad_norm(seq * (1.0 + 0.5 * has_cell * torch.tanh(g_seq)) + 0.5 * has_cell * b_seq)
        return kg_ad, seq_ad

    def score_pairs(
        self,
        kg_nodes: torch.Tensor,
        seq_nodes: torch.Tensor,
        cell_emb_bank: torch.Tensor,
        ia: torch.Tensor,
        ib: torch.Tensor,
        cid: torch.Tensor,
        ga_ctx: torch.Tensor,
        gb_ctx: torch.Tensor,
        pair_feats: torch.Tensor,
        pair_ctx: torch.Tensor,
        *,
        compute_contrastive: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        kg_a, kg_b = kg_nodes[ia], kg_nodes[ib]
        seq_a, seq_b = seq_nodes[ia], seq_nodes[ib]
        c_emb = cell_emb_bank[cid]

        kg_a, seq_a = self._adapt_gene(kg_a, seq_a, c_emb, ga_ctx)
        kg_b, seq_b = self._adapt_gene(kg_b, seq_b, c_emb, gb_ctx)

        za = F.normalize(self.gene_metric_proj(torch.cat([kg_a, seq_a], dim=-1)), dim=-1)
        zb = F.normalize(self.gene_metric_proj(torch.cat([kg_b, seq_b], dim=-1)), dim=-1)
        dot = (za * zb).sum(dim=-1, keepdim=True)
        dist = ((za - zb).pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()

        pair_kg = self.kg_pair_proj(self._sym_pair(kg_a, kg_b))
        pair_seq = self.seq_pair_proj(self._sym_pair(seq_a, seq_b))

        tri_both = torch.cat([pair_kg, pair_seq, c_emb, dot, dist, pair_feats, pair_ctx], dim=-1)
        tri_kg = torch.cat([pair_kg, c_emb, pair_feats, pair_ctx], dim=-1)
        tri_seq = torch.cat([pair_seq, c_emb, pair_feats, pair_ctx], dim=-1)

        out_both = self.head_both(tri_both)
        out_kg = self.head_kg(tri_kg)
        out_seq = self.head_seq(tri_seq)

        cl_v1: torch.Tensor | None = None
        cl_v2: torch.Tensor | None = None
        if compute_contrastive:
            bsz = ia.shape[0]
            ma = torch.randint(0, 2, (bsz, 1), device=ia.device, dtype=kg_a.dtype)
            mb = torch.randint(0, 2, (bsz, 1), device=ia.device, dtype=kg_a.dtype)
            # Complementary cross-modal sampling ensures the two triplet views are always distinct.
            ea1 = ma * seq_a + (1.0 - ma) * kg_a
            eb1 = mb * seq_b + (1.0 - mb) * kg_b
            ea2 = (1.0 - ma) * seq_a + ma * kg_a
            eb2 = (1.0 - mb) * seq_b + mb * kg_b
            cl_v1 = F.normalize(self.cl_proj(torch.cat([self._sym_pair(ea1, eb1), c_emb], dim=-1)), dim=-1)
            cl_v2 = F.normalize(self.cl_proj(torch.cat([self._sym_pair(ea2, eb2), c_emb], dim=-1)), dim=-1)

        return {
            "out_both": out_both,
            "out_kg": out_kg,
            "out_seq": out_seq,
            "za": za,
            "zb": zb,
            "cl_v1": cl_v1,
            "cl_v2": cl_v2,
        }


def compute_mit4sl_loss(
    outputs: dict[str, torch.Tensor | None],
    y: torch.Tensor,
    w: torch.Tensor,
    epi: torch.Tensor,
    gi_class: torch.Tensor,
    *,
    lambda_epi: float = 0.45,
    lambda_cl: float = 0.20,
    lambda_aux: float = 0.20,
    lambda_trip: float = 0.25,
    cl_temp: float = 0.10,
    trip_margin: float = 0.30,
    max_cl_samples: int = 512,
    max_trip_anchors: int = 512,
    max_trip_negs: int = 1024,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint MiT4SL multi-task loss (SL BCE + signed epistasis + InfoNCE + aux + triplet)."""
    out_both = outputs["out_both"]
    out_kg = outputs["out_kg"]
    out_seq = outputs["out_seq"]
    za = outputs["za"]
    zb = outputs["zb"]
    cl_v1 = outputs["cl_v1"]
    cl_v2 = outputs["cl_v2"]
    assert out_both is not None and out_kg is not None and out_seq is not None
    assert za is not None and zb is not None

    loss_cls = (F.binary_cross_entropy_with_logits(out_both[:, 0], y, reduction="none") * w).mean()
    loss_epi = (F.smooth_l1_loss(out_both[:, 1], epi, reduction="none") * w).mean()

    # Differentiable single-view auxiliary supervision (KG + Seq + average prediction consistency).
    avg_sl = 0.5 * (out_kg[:, 0] + out_seq[:, 0])
    aux_bce = (
        0.25 * (F.binary_cross_entropy_with_logits(out_kg[:, 0], y, reduction="none") * w).mean()
        + 0.25 * (F.binary_cross_entropy_with_logits(out_seq[:, 0], y, reduction="none") * w).mean()
        + 0.50 * (F.binary_cross_entropy_with_logits(avg_sl, y, reduction="none") * w).mean()
    )
    aux_epi = 0.5 * (
        (F.smooth_l1_loss(out_kg[:, 1], epi, reduction="none") * w).mean()
        + (F.smooth_l1_loss(out_seq[:, 1], epi, reduction="none") * w).mean()
    )
    aux_brier = ((torch.sigmoid(avg_sl) - y).pow(2) * w).mean()
    loss_aux = aux_bce + lambda_epi * aux_epi + 0.50 * aux_brier

    # Symmetric cross-modal triplet InfoNCE contrastive loss.
    if cl_v1 is not None and cl_v2 is not None and cl_v1.shape[0] >= 8:
        n_cl = cl_v1.shape[0]
        if n_cl > max_cl_samples:
            sel = torch.randperm(n_cl, device=cl_v1.device)[:max_cl_samples]
            v1, v2 = cl_v1[sel], cl_v2[sel]
        else:
            v1, v2 = cl_v1, cl_v2
        logits = (v1 @ v2.T) / cl_temp
        targets = torch.arange(v1.shape[0], device=v1.device)
        loss_cl = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
    else:
        loss_cl = torch.zeros((), device=y.device, dtype=y.dtype)

    # Signed semi-hard/hard triplet margin loss in cell-adapted gene embedding space.
    pos_idx = torch.nonzero(y > 0.5, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(y <= 0.5, as_tuple=False).squeeze(-1)
    if pos_idx.numel() >= 4 and neg_idx.numel() >= 8:
        if pos_idx.numel() > max_trip_anchors:
            pos_idx = pos_idx[torch.randperm(pos_idx.numel(), device=y.device)[:max_trip_anchors]]
        # Prioritize opposite-sign buffering pairs inside the negative pool to sharpen polarity.
        buf_idx = torch.nonzero(gi_class == -1, as_tuple=False).squeeze(-1)
        if neg_idx.numel() > max_trip_negs:
            if buf_idx.numel() > 0:
                buf_perm = buf_idx[torch.randperm(buf_idx.numel(), device=y.device)[: max_trip_negs // 2]]
                rem = max_trip_negs - buf_perm.numel()
                neu_sample = neg_idx[torch.randperm(neg_idx.numel(), device=y.device)[:rem]]
                neg_sel = torch.cat([buf_perm, neu_sample], dim=0)
            else:
                neg_sel = neg_idx[torch.randperm(neg_idx.numel(), device=y.device)[:max_trip_negs]]
        else:
            neg_sel = neg_idx

        a_pos = za[pos_idx]
        b_pos = zb[pos_idx]
        d_pos = ((a_pos - b_pos).pow(2).sum(dim=-1) + 1e-6).sqrt()
        # Use smooth normalized-dot distance to avoid zero-distance NaN gradients in backward.
        neg_pool_b = zb[neg_sel]
        neg_pool_a = za[neg_sel]
        dist_ab = ((2.0 - 2.0 * (a_pos @ neg_pool_b.T)).clamp_min(0.0) + 1e-6).sqrt()
        dist_ba = ((2.0 - 2.0 * (b_pos @ neg_pool_a.T)).clamp_min(0.0) + 1e-6).sqrt()
        # Ignore self-collisions (exact same gene vector) when mining hard negatives.
        dist_ab = dist_ab.masked_fill(dist_ab < 1e-2, 4.0)
        dist_ba = dist_ba.masked_fill(dist_ba < 1e-2, 4.0)
        k_hard = min(3, neg_sel.numel())
        d_neg_ab = dist_ab.topk(k_hard, dim=1, largest=False).values.mean(dim=1)
        d_neg_ba = dist_ba.topk(k_hard, dim=1, largest=False).values.mean(dim=1)
        loss_trip = 0.5 * (
            F.relu(d_pos - d_neg_ab + trip_margin).mean()
            + F.relu(d_pos - d_neg_ba + trip_margin).mean()
        )
    else:
        loss_trip = torch.zeros((), device=y.device, dtype=y.dtype)

    total = (
        loss_cls
        + lambda_epi * loss_epi
        + lambda_cl * loss_cl
        + lambda_aux * loss_aux
        + lambda_trip * loss_trip
    )
    stats = {
        "loss": float(total.detach().item()),
        "cls": float(loss_cls.detach().item()),
        "epi": float(loss_epi.detach().item()),
        "cl": float(loss_cl.detach().item()),
        "aux": float(loss_aux.detach().item()),
        "trip": float(loss_trip.detach().item()),
    }
    return total, stats


def predict_score_from_outputs(outputs: dict[str, torch.Tensor | None]) -> torch.Tensor:
    """Combine joint triplet SL/epistasis prediction with single-view ensemble consistency."""
    out_both = outputs["out_both"]
    out_kg = outputs["out_kg"]
    out_seq = outputs["out_seq"]
    assert out_both is not None and out_kg is not None and out_seq is not None

    joint_score = out_both[:, 0] + 0.45 * out_both[:, 1]
    single_score = 0.5 * (out_kg[:, 0] + out_seq[:, 0]) + 0.45 * 0.5 * (out_kg[:, 1] + out_seq[:, 1])
    return 0.80 * joint_score + 0.20 * single_score
