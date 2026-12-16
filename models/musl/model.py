"""Faithful tri-branch MuSL architecture and multimodal feature store in pure PyTorch.

Implements MuSL (JieZheng-ShanghaiTech/MuSL) across all SLB species:
  - Branch 1 (CNNModule): 4-block 2D-CNN on exact-symmetric 3-channel 32x32 2D joint
    expression density histograms (rank-copula, per-gene min-max, per-gene z-score)
    computed on the fly on GPU from multi-sample transcriptomic atlases.
  - Branch 2 (StatModule): Residual MLP over the 35 MuSL handcrafted pairwise expression
    statistics (basic quantiles, CV similarity, Pearson/Spearman, 2D-histogram mutual
    information & conditional entropies, 1D KL/JS divergences, normalized distances,
    IQR ratio, relative median shift), plus universal biological scalars, full 128d
    GO/Domain embeddings, and full 78d human cancer cell-line multi-omics context
    (masked on `universal_only=True`).
  - Branch 3 (GNNModule): Pure-PyTorch 2-layer inductive GraphSAGE over combined
    PPI + STRING graphs initialized directly from full 2560d ESM-2 3B embeddings
    (standardized strictly on training genes, without SVD truncation).
  - Fusion & Loss: Cross-Modal Multi-Head Attention + bounded Adaptive Modality Gating
    ([0.1, 0.8] rescaled) + 4 specialized prediction heads (CNN, GNN, Stat, Final) +
    cross-modal InfoNCE & signed class-aware supervised contrastive alignment.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch import nn

from sl.data import ALL_SPECIES, DATA_DIR
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_human_cell_context,
    load_pair_edges,
)

HIST_BINS = 32
STAT_DIM = 35
BIO_DIM = 13
STATIC_BIO_DIM = 9
TAB_DIM = 128
CTX_DIM = HumanCellContext.PAIR_DIM + HumanCellContext.STATE_DIM
ESM_DIM = 2560

# Raw-level unit-dependent expression stats masked under `universal_only=True`
# so cross-species/cross-kingdom tracks rely strictly on shift- & scale-invariant stats.
RAW_LEVEL_STAT_INDICES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16)

# Multi-sample raw transcriptomic atlases per species (first entry is the primary atlas).
SPECIES_EXPR_ATLASES: dict[str, tuple[tuple[str, str], ...]] = {
    "human": (
        ("expr_ts.parquet", "log1p_cpm"),
        ("expr_gtex.parquet", "log1p_tpm"),
    ),
    "scer": (
        ("expr_scer_ymc.parquet", "log2"),
        ("expr_scer_chemostat.parquet", "log2_ratio"),
        ("expr_scer_cellcycle.parquet", "log2_ratio"),
        ("expr_scer_meiosis.parquet", "log2_mrna"),
        ("expr_scer_diauxic.parquet", "log2_ratio"),
    ),
    "spom": (
        ("expr_spom_cellcycle.parquet", "log2_ratio"),
    ),
    "bsub": (
        ("expr_bsub_growth.parquet", "signal"),
    ),
    "cele": (
        ("expr_cele_packer2019.parquet", "log1p_cpm"),
        ("expr_cele_cengen.parquet", "log1p_cpm"),
        ("expr_cele_modencode.parquet", "log1p_tpm"),
    ),
    "dmel": (
        ("expr_dmel_fca_full.parquet", "log1p_mean_all"),
        ("expr_dmel_modencode.parquet", "log1p_tpm"),
        ("expr_dmel_flyatlas2.parquet", "log1p_tpm"),
    ),
    "mmus": (
        ("expr_tms.parquet", "log1p_cpm"),
        ("expr_fantom_mouse.parquet", "log1p_tpm"),
        ("expr_mmus_dev.parquet", "log1p_tpm"),
    ),
}


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if m.ndim != 2 or m.shape[1] == 0:
        n = m.shape[0] if m.ndim >= 1 else 0
        return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool)
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _pad_or_trunc(m: np.ndarray, dim: int) -> np.ndarray:
    n, d = m.shape
    if d >= dim:
        return m[:, :dim].astype(np.float32, copy=True)
    out = np.zeros((n, dim), dtype=np.float32)
    out[:, :d] = m
    return out


def _set_csr(n_total: int, genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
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
        return sp_mat.csr_matrix((n_total, 1), dtype=np.float32), np.zeros(n_total, dtype=np.float32)
    m = sp_mat.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n_total, len(t2i)))
    return m, np.asarray(m.sum(axis=1)).ravel().astype(np.float32)


def _combined_rw_adj(
    n_total: int,
    g2i: dict[str, int],
    ppi: dict[tuple[str, str], float],
    str_e: dict[tuple[str, str], float],
) -> sp_mat.csr_matrix:
    """Row-normalized weighted PPI + STRING adjacency (D^-1 A) for GraphSAGE mean aggregation."""
    comb: dict[tuple[int, int], float] = {}
    for ed in (ppi, str_e):
        for (a, b), w in ed.items():
            ia, ib = g2i.get(a), g2i.get(b)
            if ia is not None and ib is not None and ia != ib and w > 0:
                lo, hi = (ia, ib) if ia < ib else (ib, ia)
                comb[(lo, hi)] = comb.get((lo, hi), 0.0) + float(w)
    if not comb:
        return sp_mat.csr_matrix((n_total, n_total), dtype=np.float32)
    r: list[int] = []
    c: list[int] = []
    v: list[float] = []
    for (lo, hi), w in comb.items():
        r.extend([lo, hi])
        c.extend([hi, lo])
        v.extend([w, w])
    adj = sp_mat.csr_matrix((v, (r, c)), shape=(n_total, n_total), dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_d = np.where(deg > 1e-12, 1.0 / np.maximum(deg, 1e-12), 0.0).astype(np.float32)
    return (sp_mat.diags(inv_d) @ adj).tocsr()


def _l2_adj(n_total: int, g2i: dict[str, int], ed: dict[tuple[str, str], float]) -> sp_mat.csr_matrix:
    r: list[int] = []
    c: list[int] = []
    v: list[float] = []
    for (a, b), w in ed.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([float(w), float(w)])
    if not r:
        return sp_mat.csr_matrix((n_total, n_total), dtype=np.float32)
    adj = sp_mat.csr_matrix((v, (r, c)), shape=(n_total, n_total), dtype=np.float32)
    rs = np.asarray(adj.multiply(adj).sum(axis=1)).ravel()
    inv = np.where(rs > 1e-12, 1.0 / np.sqrt(np.maximum(rs, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv) @ adj).tocsr()


def _load_species_expression(
    species: str,
    genes: list[str],
    g2i: dict[str, int],
) -> dict[str, np.ndarray]:
    """Load per-gene self-normalized multi-atlas expression tensors (zero cross-gene stats).

    Row `len(genes)` is a zero sentinel for unmapped genes.
    """
    n = len(genes)
    n_tot = n + 1
    feat_dir = DATA_DIR / "features"
    atlases: list[tuple[np.ndarray, np.ndarray]] = []

    for fname, col in SPECIES_EXPR_ATLASES.get(species, ()):
        path = feat_dir / fname
        if not path.exists():
            continue
        df = pl.read_parquet(path, columns=["gene_id", col])
        if df.height == 0:
            continue
        raw_vecs = df[col].to_list()
        m_dim = len(raw_vecs[0]) if raw_vecs and raw_vecs[0] is not None else 0
        if m_dim < 4:
            continue
        mat = np.zeros((n_tot, m_dim), dtype=np.float32)
        present = np.zeros(n_tot, dtype=bool)
        for gid, vec in zip(df["gene_id"].to_list(), raw_vecs):
            idx = g2i.get(gid)
            if idx is None or vec is None or len(vec) != m_dim:
                continue
            arr = np.asarray(vec, dtype=np.float32)
            fin = np.isfinite(arr)
            if int(fin.sum()) < 4:
                continue
            if not fin.all():
                med = float(np.median(arr[fin]))
                arr = np.where(fin, arr, med)
            mat[idx] = arr
            present[idx] = True
        if present.any():
            atlases.append((mat, present))

    if not atlases:
        return {
            "expr_bins": np.zeros((n_tot, 3, 1), dtype=np.uint8),
            "expr_mask": np.zeros((n_tot, 1), dtype=bool),
            "expr_z": np.zeros((n_tot, 1), dtype=np.float32),
            "expr_rank_z": np.zeros((n_tot, 1), dtype=np.float32),
            "expr_prim_z": np.zeros((n_tot, 1), dtype=np.float32),
            "expr_prim_rank_z": np.zeros((n_tot, 1), dtype=np.float32),
            "expr_prim_unit": np.zeros((n_tot, 1), dtype=np.float32),
            "expr_prim_sorted": np.zeros((n_tot, 1), dtype=np.float32),
            "expr_prim_has": np.zeros(n_tot, dtype=bool),
            "expr_hist1d": np.full((n_tot, HIST_BINS), 1.0 / HIST_BINS, dtype=np.float32),
            "expr_gstats": np.zeros((n_tot, 10), dtype=np.float32),
            "expr_has": np.zeros(n_tot, dtype=bool),
        }

    m_total = sum(a[0].shape[1] for a in atlases)
    m_prim = atlases[0][0].shape[1]

    expr_bins = np.zeros((n_tot, 3, m_total), dtype=np.uint8)
    expr_mask = np.zeros((n_tot, m_total), dtype=bool)
    expr_z = np.zeros((n_tot, m_total), dtype=np.float32)
    expr_rank_z = np.zeros((n_tot, m_total), dtype=np.float32)

    expr_prim_z = np.zeros((n_tot, m_prim), dtype=np.float32)
    expr_prim_rank_z = np.zeros((n_tot, m_prim), dtype=np.float32)
    expr_prim_unit = np.zeros((n_tot, m_prim), dtype=np.float32)
    expr_prim_sorted = np.zeros((n_tot, m_prim), dtype=np.float32)
    expr_prim_has = atlases[0][1].copy()

    expr_gstats = np.zeros((n_tot, 10), dtype=np.float32)
    has_gstats = np.zeros(n_tot, dtype=bool)
    hist1d_counts = np.zeros((n_tot, HIST_BINS), dtype=np.float32)

    col_off = 0
    for ai, (mat, present) in enumerate(atlases):
        m_k = mat.shape[1]
        p_idx = np.flatnonzero(present)
        sub = mat[p_idx]  # (P, m_k)

        # Channel 0: per-gene rank copula in [0, 1) -> 0..31
        ranks = np.apply_along_axis(rankdata, 1, sub).astype(np.float32)
        u_rank = (ranks - 0.5) / float(m_k)
        b0 = np.clip((u_rank * HIST_BINS).astype(np.int32), 0, HIST_BINS - 1).astype(np.uint8)

        # Channel 1: per-gene min-max (exact upstream histogram2d binning)
        lo = sub.min(axis=1, keepdims=True)
        hi = sub.max(axis=1, keepdims=True)
        span = hi - lo
        u_mm = np.where(span > 1e-8, (sub - lo) / np.maximum(span, 1e-8), 0.0)
        b1 = np.clip((u_mm * HIST_BINS).astype(np.int32), 0, HIST_BINS - 1).astype(np.uint8)

        # Channel 2: per-gene z-score on [-3, 3]
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, keepdims=True)
        z_raw = np.where(sd > 1e-8, (sub - mu) / np.maximum(sd, 1e-8), 0.0).astype(np.float32)
        z_clip = np.clip(z_raw, -4.0, 4.0)
        z_bin_u = (np.clip(z_raw, -3.0, 3.0) + 3.0) / 6.0
        b2 = np.clip((z_bin_u * HIST_BINS).astype(np.int32), 0, HIST_BINS - 1).astype(np.uint8)

        # Z-scored exact ranks for O(M) Spearman correlation
        r_mu = ranks.mean(axis=1, keepdims=True)
        r_sd = ranks.std(axis=1, keepdims=True)
        rz = np.where(r_sd > 1e-8, (ranks - r_mu) / np.maximum(r_sd, 1e-8), 0.0).astype(np.float32)

        expr_bins[p_idx, 0, col_off : col_off + m_k] = b0
        expr_bins[p_idx, 1, col_off : col_off + m_k] = b1
        expr_bins[p_idx, 2, col_off : col_off + m_k] = b2
        expr_mask[p_idx, col_off : col_off + m_k] = True
        expr_z[p_idx, col_off : col_off + m_k] = z_clip
        expr_rank_z[p_idx, col_off : col_off + m_k] = rz

        # Accumulate 1D marginal z-score histogram across present atlases
        for j in range(m_k):
            np.add.at(hist1d_counts, (p_idx, b2[:, j]), 1.0)

        if ai == 0:
            expr_prim_z[p_idx] = z_clip
            expr_prim_rank_z[p_idx] = rz
            expr_prim_sorted[p_idx] = np.sort(z_clip, axis=1)
            u_raw, _ = _unit_rows(sub)
            expr_prim_unit[p_idx] = u_raw

        # Single-gene summary stats from the first available atlas per gene
        need = p_idx[~has_gstats[p_idx]]
        if len(need) > 0:
            sub_n = mat[need]
            g_mu = sub_n.mean(axis=1)
            g_sd = sub_n.std(axis=1)
            g_min = sub_n.min(axis=1)
            g_max = sub_n.max(axis=1)
            g_rng = g_max - g_min
            q25, g_med, q75 = np.quantile(sub_n, [0.25, 0.50, 0.75], axis=1)
            g_iqr = q75 - q25
            g_cv = np.clip(g_sd / (np.abs(g_mu) + 1e-4), 0.0, 50.0)
            expr_gstats[need] = np.column_stack([
                g_mu, g_sd, g_rng, g_med, q25, q75, g_min, g_max, g_iqr, g_cv,
            ]).astype(np.float32)
            has_gstats[need] = True

        col_off += m_k

    # Smooth 1D marginal histograms with Laplace eps=1e-6 for NaN-free KL/JS
    eps = 1e-6
    h_sum = hist1d_counts.sum(axis=1, keepdims=True)
    expr_hist1d = ((hist1d_counts + eps) / (h_sum + HIST_BINS * eps)).astype(np.float32)
    expr_has = expr_mask.sum(axis=1) >= 4

    return {
        "expr_bins": expr_bins,
        "expr_mask": expr_mask,
        "expr_z": expr_z,
        "expr_rank_z": expr_rank_z,
        "expr_prim_z": expr_prim_z,
        "expr_prim_rank_z": expr_prim_rank_z,
        "expr_prim_unit": expr_prim_unit,
        "expr_prim_sorted": expr_prim_sorted,
        "expr_prim_has": expr_prim_has,
        "expr_hist1d": expr_hist1d,
        "expr_gstats": expr_gstats,
        "expr_has": expr_has,
    }


class MuSLStore:
    """In-memory multi-species store for raw ESM-2, expression atlases, PPI/STRING, and GO/Domain."""

    def __init__(self, species_list: tuple[str, ...] = ALL_SPECIES) -> None:
        self.sp: dict[str, dict[str, Any]] = {}
        for sp in species_list:
            genes, embs = load_gene_embeddings(sp, ["esm2_3b", "go_svd", "domain_svd"])
            if not genes:
                continue
            n = len(genes)
            n_tot = n + 1  # Last row is a zero sentinel for unmapped genes
            g2i = {g: i for i, g in enumerate(genes)}

            esm_in = embs.get("esm2_3b", np.zeros((n, ESM_DIM), dtype=np.float32))
            esm_u, has_esm_core = _unit_rows(_pad_or_trunc(esm_in, ESM_DIM))
            esm_pad = np.zeros((n_tot, ESM_DIM), dtype=np.float32)
            esm_pad[:n] = esm_u
            has_esm = np.zeros(n_tot, dtype=bool)
            has_esm[:n] = has_esm_core

            go64, _ = _unit_rows(_pad_or_trunc(embs.get("go_svd", np.zeros((n, 64), dtype=np.float32)), 64))
            dom64, _ = _unit_rows(_pad_or_trunc(embs.get("domain_svd", np.zeros((n, 64), dtype=np.float32)), 64))
            f_tab = np.zeros((n_tot, TAB_DIM), dtype=np.float32)
            f_tab[:n] = np.hstack([go64, dom64]).astype(np.float32)
            f_tab_u, _ = _unit_rows(f_tab)

            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            dia = load_pair_edges(sp, "diamond")

            expr_pack = _load_species_expression(sp, genes, g2i)

            self.sp[sp] = {
                "genes": genes,
                "g2i": g2i,
                "n": n,
                "n_tot": n_tot,
                "sentinel": n,
                "esm_u": esm_pad,
                "has_esm": has_esm,
                "f_tab": f_tab,
                "f_tab_u": f_tab_u,
                "ppi": ppi,
                "str_e": str_e,
                "para": para,
                "dia": dia,
                "adj_rw": _combined_rw_adj(n_tot, g2i, ppi, str_e),
                "ppi_l2": _l2_adj(n_tot, g2i, ppi),
                "str_l2": _l2_adj(n_tot, g2i, str_e),
                "go_csr": _set_csr(n_tot, genes, load_gene_sets(sp, "go")),
                "cx_csr": _set_csr(n_tot, genes, load_gene_sets(sp, "complexes")),
                **expr_pack,
            }


def fit_esm_standardizer(
    store: MuSLStore,
    tr_df: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-dimension ESM-2 mean and std strictly on training genes (zero SVD crush)."""
    blocks: list[np.ndarray] = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        idx = np.array([sd["g2i"][g] for g in gs if g in sd["g2i"]], dtype=np.int32)
        if len(idx) == 0:
            continue
        ie = idx[sd["has_esm"][idx]]
        if len(ie) > 0:
            blocks.append(sd["esm_u"][ie])
    if not blocks:
        return np.zeros(ESM_DIM, dtype=np.float32), np.ones(ESM_DIM, dtype=np.float32)
    x = np.vstack(blocks).astype(np.float64, copy=False)
    mu = x.mean(axis=0).astype(np.float32)
    sd = np.maximum(x.std(axis=0), 1e-4).astype(np.float32)
    return mu, sd


def _scipy_csr_to_torch(mat: sp_mat.csr_matrix, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert scipy CSR to `(adj_csr, adj_t_csr)` on `device` for fast zero-transpose autograd."""
    csr = mat.tocsr().astype(np.float32)
    csr.sort_indices()
    csr_t = csr.T.tocsr().astype(np.float32)
    csr_t.sort_indices()

    def _pack(m: sp_mat.csr_matrix) -> torch.Tensor:
        crow = torch.from_numpy(m.indptr.astype(np.int64, copy=False)).to(device)
        col = torch.from_numpy(m.indices.astype(np.int64, copy=False)).to(device)
        val = torch.from_numpy(m.data.astype(np.float32, copy=False)).to(device)
        return torch.sparse_csr_tensor(crow, col, val, size=m.shape, device=device)

    return _pack(csr), _pack(csr_t)


def build_two_hop_subgraph(
    adj_rw: sp_mat.csr_matrix,
    seed_nodes: np.ndarray,
    n_tot: int,
) -> tuple[np.ndarray, np.ndarray, sp_mat.csr_matrix]:
    """Extract the exact 2-hop ego-subgraph preserving full-graph row normalization.

    Returns `(keep_nodes, global_to_local, sub_adj_rw)`. A 2-layer GNN evaluated on
    `sub_adj_rw` produces identical outputs on every node in `seed_nodes` as the full graph.
    """
    n_s0 = np.unique(seed_nodes[seed_nodes >= 0])
    if len(n_s0) == 0:
        keep = np.array([n_tot - 1], dtype=np.int64)
    else:
        indptr, indices = adj_rw.indptr, adj_rw.indices
        s0_set = {int(i) for i in n_s0}
        s0_set.add(n_tot - 1)  # Always keep the sentinel row
        s1_set = set(s0_set)
        for u in s0_set:
            s1_set.update(indices[indptr[u] : indptr[u + 1]].tolist())
        s2_set = set(s1_set)
        for u in s1_set:
            s2_set.update(indices[indptr[u] : indptr[u + 1]].tolist())
        keep = np.array(sorted(s2_set), dtype=np.int64)

    g2l = np.full(n_tot, len(keep) - 1, dtype=np.int64)
    g2l[keep] = np.arange(len(keep), dtype=np.int64)
    sub_adj = adj_rw[keep][:, keep].tocsr()
    return keep, g2l, sub_adj


def _make_gaussian_kernel_2d(kernel_size: int = 5, sigma: float = 0.85) -> torch.Tensor:
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    k = k / k.sum()
    return k.view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)


class SpeciesDeviceContext:
    """Per-species GPU/CPU tensors for batched 2D histograms, 35 expression stats, and GNN."""

    def __init__(
        self,
        sd: dict[str, Any],
        esm_mean: np.ndarray,
        esm_std: np.ndarray,
        universal_only: bool,
        device: torch.device,
        active_nodes: np.ndarray | None = None,
    ) -> None:
        self.device = device
        self.universal_only = universal_only
        n_tot = sd["n_tot"]

        # Full standardized ESM-2 3B + presence indicator (2561d, no SVD truncation)
        esm_z = np.clip((sd["esm_u"] - esm_mean) / esm_std, -8.0, 8.0) * sd["has_esm"][:, None]
        esm_in = np.concatenate([esm_z, sd["has_esm"][:, None].astype(np.float32)], axis=1)

        if active_nodes is not None:
            keep, g2l, adj_sub = build_two_hop_subgraph(sd["adj_rw"], active_nodes, n_tot)
            self.g2l = g2l
            self.esm_gnn = torch.from_numpy(esm_in[keep]).to(device)
            self.adj_csr, self.adj_t_csr = _scipy_csr_to_torch(adj_sub, device)
        else:
            self.g2l = np.arange(n_tot, dtype=np.int64)
            self.esm_gnn = torch.from_numpy(esm_in).to(device)
            self.adj_csr, self.adj_t_csr = _scipy_csr_to_torch(sd["adj_rw"], device)

        self.g2l_t = torch.from_numpy(self.g2l).to(device)
        self.esm_u = torch.from_numpy(sd["esm_u"]).to(device)
        self.has_esm = torch.from_numpy(sd["has_esm"]).to(device)

        if universal_only:
            self.f_tab = torch.zeros((n_tot, TAB_DIM), dtype=torch.float32, device=device)
            self.f_tab_u = torch.zeros((n_tot, TAB_DIM), dtype=torch.float32, device=device)
        else:
            self.f_tab = torch.from_numpy(sd["f_tab"]).to(device)
            self.f_tab_u = torch.from_numpy(sd["f_tab_u"]).to(device)

        # Expression tensors for batched 3-channel 32x32 2D histograms and 35 exact stats
        self.expr_bins = torch.from_numpy(sd["expr_bins"]).to(device)  # (N_tot, 3, M) uint8
        self.expr_mask = torch.from_numpy(sd["expr_mask"]).to(device)  # (N_tot, M) bool
        self.expr_z = torch.from_numpy(sd["expr_z"]).to(device)
        self.expr_rank_z = torch.from_numpy(sd["expr_rank_z"]).to(device)
        self.expr_prim_z = torch.from_numpy(sd["expr_prim_z"]).to(device)
        self.expr_prim_rank_z = torch.from_numpy(sd["expr_prim_rank_z"]).to(device)
        self.expr_prim_unit = torch.from_numpy(sd["expr_prim_unit"]).to(device)
        self.expr_prim_sorted = torch.from_numpy(sd["expr_prim_sorted"]).to(device)
        self.expr_prim_has = torch.from_numpy(sd["expr_prim_has"]).to(device)
        self.expr_hist1d = torch.from_numpy(sd["expr_hist1d"]).to(device)
        self.expr_gstats = torch.from_numpy(sd["expr_gstats"]).to(device)
        self.gauss_kernel = _make_gaussian_kernel_2d(5, 0.85).to(device)

    @torch.no_grad()
    def compute_pair_expression(
        self,
        ia: torch.Tensor,
        ib: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute symmetric 3-channel 32x32 2D expression density maps and 35 exact stats.

        Returns `(images: (B, 3, 32, 32), stats_raw: (B, 35), expr_cos: (B,), has_expr: (B,))`.
        """
        bsz = ia.shape[0]
        device = self.device

        valid_b = self.expr_mask[ia] & self.expr_mask[ib]  # (B, M) bool
        valid = valid_b.float()
        denom = valid.sum(dim=1)  # (B,)
        has_expr = (denom >= 4.0).float()
        denom_safe = denom.clamp(min=1.0)

        # 3-channel 32x32 2D joint density histograms via GPU scatter_add_
        bins_a = self.expr_bins[ia].long()  # (B, 3, M)
        bins_b = self.expr_bins[ib].long()  # (B, 3, M)
        hists = torch.zeros((bsz, 3, HIST_BINS * HIST_BINS), dtype=torch.float32, device=device)
        for ch in range(3):
            flat = bins_a[:, ch, :] * HIST_BINS + bins_b[:, ch, :]
            hists[:, ch, :].scatter_add_(1, flat, valid)
        hists = hists.view(bsz, 3, HIST_BINS, HIST_BINS)
        hists = hists / denom_safe.view(bsz, 1, 1, 1)
        # Exact permutation symmetry: H(a, b) == H(b, a)
        hists = 0.5 * (hists + hists.transpose(2, 3))

        # Exact mutual information and conditional entropies from pooled 16x16 rank-copula PMF
        p_joint = F.avg_pool2d(hists[:, 0:1, :, :], kernel_size=2, stride=2).squeeze(1) * 4.0
        p_joint = p_joint / p_joint.sum(dim=(1, 2), keepdim=True).clamp(min=1e-10)
        p_a = p_joint.sum(dim=2)
        p_b = p_joint.sum(dim=1)
        h_ab = -(p_joint * torch.log(p_joint.clamp(min=1e-10))).sum(dim=(1, 2))
        h_a = -(p_a * torch.log(p_a.clamp(min=1e-10))).sum(dim=1)
        h_b = -(p_b * torch.log(p_b.clamp(min=1e-10))).sum(dim=1)
        mi = (h_a + h_b - h_ab).clamp(min=0.0)
        cond_ab = (h_ab - h_b).clamp(min=0.0)
        cond_ba = (h_ab - h_a).clamp(min=0.0)

        # Gaussian density smoothing + log1p normalization invariant to sample count M
        smooth = F.conv2d(hists, self.gauss_kernel, padding=2, groups=3)
        images = torch.log1p(smooth.clamp(min=0.0) * float(HIST_BINS * HIST_BINS))
        images = images * has_expr.view(bsz, 1, 1, 1)

        # 35 symmetric MuSL statistical expression features
        stats = torch.zeros((bsz, STAT_DIM), dtype=torch.float32, device=device)
        sa = self.expr_gstats[ia]  # [mean, std, rng, med, q25, q75, min, max, iqr, cv]
        sb = self.expr_gstats[ib]

        stats[:, 0:6] = torch.minimum(sa[:, 0:6], sb[:, 0:6])
        stats[:, 6:12] = torch.maximum(sa[:, 0:6], sb[:, 0:6])
        stats[:, 12] = (sa[:, 0] - sb[:, 0]).abs()
        stats[:, 13] = (torch.maximum(sa[:, 1], sb[:, 1]) / (torch.minimum(sa[:, 1], sb[:, 1]) + 1e-4)).clamp(0.0, 50.0)
        stats[:, 14] = torch.minimum(sa[:, 9], sb[:, 9])
        stats[:, 15] = torch.maximum(sa[:, 9], sb[:, 9])
        stats[:, 16] = 1.0 - (sa[:, 9] - sb[:, 9]).abs() / (sa[:, 9] + sb[:, 9] + 1e-4)

        # Multi-atlas Pearson & Spearman
        za = self.expr_z[ia] * valid
        zb = self.expr_z[ib] * valid
        za_n = (za * za).sum(dim=1)
        zb_n = (zb * zb).sum(dim=1)
        ok_z = (za_n > 1e-6) & (zb_n > 1e-6)
        pearson_multi = torch.where(ok_z, (za * zb).sum(dim=1) / torch.sqrt((za_n * zb_n).clamp(min=1e-12)), torch.zeros_like(za_n))

        ra = self.expr_rank_z[ia] * valid
        rb = self.expr_rank_z[ib] * valid
        ra_n = (ra * ra).sum(dim=1)
        rb_n = (rb * rb).sum(dim=1)
        ok_r = (ra_n > 1e-6) & (rb_n > 1e-6)
        spearman_multi = torch.where(ok_r, (ra * rb).sum(dim=1) / torch.sqrt((ra_n * rb_n).clamp(min=1e-12)), torch.zeros_like(ra_n))

        # Primary-atlas Pearson, Spearman, Cosine, and exact 1D Wasserstein-1
        both_prim = self.expr_prim_has[ia] & self.expr_prim_has[ib]
        pza, pzb = self.expr_prim_z[ia], self.expr_prim_z[ib]
        pza_n, pzb_n = (pza * pza).sum(dim=1), (pzb * pzb).sum(dim=1)
        ok_pz = both_prim & (pza_n > 1e-6) & (pzb_n > 1e-6)
        pearson_prim = torch.where(
            ok_pz,
            (pza * pzb).sum(dim=1) / torch.sqrt((pza_n * pzb_n).clamp(min=1e-12)),
            pearson_multi,
        )

        pra, prb = self.expr_prim_rank_z[ia], self.expr_prim_rank_z[ib]
        pra_n, prb_n = (pra * pra).sum(dim=1), (prb * prb).sum(dim=1)
        ok_pr = both_prim & (pra_n > 1e-6) & (prb_n > 1e-6)
        spearman_prim = torch.where(
            ok_pr,
            (pra * prb).sum(dim=1) / torch.sqrt((pra_n * prb_n).clamp(min=1e-12)),
            spearman_multi,
        )

        cos_prim = (self.expr_prim_unit[ia] * self.expr_prim_unit[ib]).sum(dim=1)
        expr_cos = torch.where(both_prim, cos_prim, pearson_multi)

        # 1D KL and JS divergences from marginal histograms
        pa_1d = self.expr_hist1d[ia]
        pb_1d = self.expr_hist1d[ib]
        log_ratio = torch.log(pa_1d) - torch.log(pb_1d)
        kl_ab = (pa_1d * log_ratio).sum(dim=1).clamp(min=0.0)
        kl_ba = (pb_1d * (-log_ratio)).sum(dim=1).clamp(min=0.0)
        m_1d = 0.5 * (pa_1d + pb_1d)
        js_div = (
            0.5 * (pa_1d * (torch.log(pa_1d) - torch.log(m_1d))).sum(dim=1)
            + 0.5 * (pb_1d * (torch.log(pb_1d) - torch.log(m_1d))).sum(dim=1)
        ).clamp(min=0.0)

        # Distances (scale-normalized by M_valid for cross-species invariance)
        diff_z = (za - zb).abs()
        l2_dist = torch.sqrt(((diff_z * diff_z).sum(dim=1) / denom_safe).clamp(min=0.0))
        l1_dist = diff_z.sum(dim=1) / denom_safe
        cheb_dist = diff_z.amax(dim=1)
        wass_prim = (self.expr_prim_sorted[ia] - self.expr_prim_sorted[ib]).abs().mean(dim=1)
        cdf_a = torch.cumsum(pa_1d, dim=1)
        cdf_b = torch.cumsum(pb_1d, dim=1)
        wass_cdf = (cdf_a - cdf_b).abs().sum(dim=1) * (6.0 / float(HIST_BINS))
        wass_dist = torch.where(both_prim, wass_prim, wass_cdf)

        # IQR ratio and relative median shift
        iqr_max = torch.maximum(sa[:, 8], sb[:, 8])
        iqr_min = torch.minimum(sa[:, 8], sb[:, 8])
        iqr_ratio = (iqr_max / (iqr_min + 1e-4)).clamp(0.0, 50.0)
        tot_range = (torch.maximum(sa[:, 7], sb[:, 7]) - torch.minimum(sa[:, 6], sb[:, 6])).clamp(min=1e-4)
        rel_med = ((sa[:, 3] - sb[:, 3]).abs() / tot_range).clamp(0.0, 5.0)

        stats[:, 17] = pearson_prim.clamp(-1.0, 1.0)
        stats[:, 18] = pearson_multi.clamp(-1.0, 1.0)
        stats[:, 19] = spearman_prim.clamp(-1.0, 1.0)
        stats[:, 20] = spearman_multi.clamp(-1.0, 1.0)
        stats[:, 21] = mi
        stats[:, 22] = 0.5 * (kl_ab + kl_ba)
        stats[:, 23] = torch.minimum(kl_ab, kl_ba)
        stats[:, 24] = torch.maximum(kl_ab, kl_ba)
        stats[:, 25] = js_div
        stats[:, 26] = torch.minimum(cond_ab, cond_ba)
        stats[:, 27] = torch.maximum(cond_ab, cond_ba)
        stats[:, 28] = l2_dist
        stats[:, 29] = expr_cos.clamp(-1.0, 1.0)
        stats[:, 30] = l1_dist
        stats[:, 31] = cheb_dist
        stats[:, 32] = wass_dist
        stats[:, 33] = iqr_ratio
        stats[:, 34] = rel_med

        stats = torch.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0) * has_expr.unsqueeze(1)
        expr_cos = torch.nan_to_num(expr_cos, nan=0.0, posinf=0.0, neginf=0.0) * has_expr
        return images, stats, expr_cos, has_expr


class SparseMMFn(torch.autograd.Function):
    """Differentiable sparse CSR x dense matmul using precomputed transpose (AMP-safe FP32)."""

    @staticmethod
    def forward(
        ctx: Any,
        adj_csr: torch.Tensor,
        adj_t_csr: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        ctx.adj_t_csr = adj_t_csr
        if adj_csr._nnz() == 0:
            return torch.zeros_like(x)
        out = torch.sparse.mm(adj_csr, x.float())
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[None, None, torch.Tensor]:
        adj_t_csr = ctx.adj_t_csr
        if adj_t_csr._nnz() == 0:
            return None, None, torch.zeros_like(grad_out)
        gx = torch.sparse.mm(adj_t_csr, grad_out.float())
        return None, None, gx.to(grad_out.dtype)


class PureSAGEConv(nn.Module):
    """Pure-PyTorch GraphSAGE mean-aggregation layer (no torch_geometric required)."""

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim, bias=bias)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        adj_csr: torch.Tensor,
        adj_t_csr: torch.Tensor,
    ) -> torch.Tensor:
        neigh = SparseMMFn.apply(adj_csr, adj_t_csr, x)
        return self.lin_self(x) + self.lin_neigh(neigh)


class CNNModule(nn.Module):
    """Branch 1: 4-block 2D-CNN on 3-channel 32x32 joint expression density landscapes."""

    def __init__(self, input_channels: int = 3, output_dim: int = 256, ctx_dim: int = CTX_DIM) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(256 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        # Context FiLM modulation (exact identity when cell-line context is zero/masked)
        self.ctx_film = nn.Linear(ctx_dim, 2 * output_dim)
        nn.init.zeros_(self.ctx_film.weight)
        nn.init.zeros_(self.ctx_film.bias)

    def forward(self, images: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.conv_layers(images)
        h = self.fc_layers(h.flatten(1))
        has_ctx = (ctx.abs().sum(dim=1, keepdim=True) > 1e-6).to(h.dtype)
        gamma, beta = self.ctx_film(ctx).chunk(2, dim=-1)
        scale = 1.0 + 0.25 * torch.tanh(gamma) * has_ctx
        shift = 0.25 * beta * has_ctx
        return h * scale + shift


class StatModule(nn.Module):
    """Branch 2: Residual MLP on 35 expression stats + bio scalars + GO/Domain + cell context."""

    def __init__(
        self,
        stat_dim: int = STAT_DIM,
        bio_dim: int = BIO_DIM,
        tab_dim: int = TAB_DIM,
        ctx_dim: int = CTX_DIM,
        output_dim: int = 256,
    ) -> None:
        super().__init__()
        # Dedicated residual encoder for the 35 MuSL expression statistics (+ presence bit)
        s_in = stat_dim + 1
        self.stat_norm = nn.LayerNorm(s_in)
        self.stat_mlp = nn.Sequential(
            nn.Linear(s_in, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
        )
        self.stat_res = nn.Linear(s_in, 128)

        self.bio_enc = nn.Sequential(
            nn.LayerNorm(bio_dim),
            nn.Linear(bio_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.func_enc = nn.Sequential(
            nn.LayerNorm(3 * tab_dim),
            nn.Linear(3 * tab_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
        )
        self.ctx_enc = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(128 + 64 + 64 + 64),
            nn.Linear(128 + 64 + 64 + 64, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        stats: torch.Tensor,
        has_expr: torch.Tensor,
        bio: torch.Tensor,
        fa: torch.Tensor,
        fb: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        s_in = self.stat_norm(torch.cat([stats, has_expr.unsqueeze(1)], dim=-1))
        h_stat = self.stat_mlp(s_in) + self.stat_res(s_in)
        h_bio = self.bio_enc(bio)
        f_pair = torch.cat([0.5 * (fa + fb), (fa - fb).abs(), fa * fb], dim=-1)
        h_func = self.func_enc(f_pair)
        h_ctx = self.ctx_enc(ctx)
        return self.out_proj(torch.cat([h_stat, h_bio, h_func, h_ctx], dim=-1))


class GNNModule(nn.Module):
    """Branch 3: Inductive 2-layer pure-PyTorch GraphSAGE initialized from full 2560d ESM-2 3B."""

    def __init__(
        self,
        in_dim: int = ESM_DIM + 1,
        node_dim: int = 256,
        hidden_dim: int = 256,
        output_dim: int = 256,
    ) -> None:
        super().__init__()
        self.node_projector = nn.Sequential(
            nn.Linear(in_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.conv1 = PureSAGEConv(node_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop1 = nn.Dropout(0.3)
        self.skip1 = nn.Linear(node_dim, hidden_dim, bias=False) if node_dim != hidden_dim else nn.Identity()

        self.conv2 = PureSAGEConv(hidden_dim, output_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.drop2 = nn.Dropout(0.25)
        self.skip2 = nn.Linear(hidden_dim, output_dim, bias=False) if hidden_dim != output_dim else nn.Identity()

        self.pair_processor = nn.Sequential(
            nn.LayerNorm(3 * output_dim),
            nn.Linear(3 * output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

    def encode_nodes(
        self,
        x_esm: torch.Tensor,
        adj_csr: torch.Tensor,
        adj_t_csr: torch.Tensor,
    ) -> torch.Tensor:
        h0 = self.node_projector(x_esm)
        h1 = self.drop1(F.relu(self.norm1(self.conv1(h0, adj_csr, adj_t_csr) + self.skip1(h0))))
        h2 = self.drop2(F.relu(self.norm2(self.conv2(h1, adj_csr, adj_t_csr) + self.skip2(h1))))
        return h2

    def encode_pairs(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        pair_sym = torch.cat([0.5 * (ha + hb), (ha - hb).abs(), ha * hb], dim=-1)
        return self.pair_processor(pair_sym)


class CrossModalAttention(nn.Module):
    """Cross-modal MultiheadAttention across the three MuSL branches (CNN, GNN, Stat)."""

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8, num_modalities: int = 3) -> None:
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_modalities)])
        self.mod_embed = nn.Parameter(torch.randn(1, num_modalities, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, features: list[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        proj = [p(f) for f, p in zip(features, self.projections)]
        stacked = torch.stack(proj, dim=1) + self.mod_embed
        attended, attn_w = self.attention(stacked, stacked, stacked, need_weights=True)
        enhanced = self.norm(attended + stacked)
        return [enhanced[:, i, :] for i in range(len(features))], attn_w


class AdaptiveFusion(nn.Module):
    """MuSL bounded adaptive modality gating ([0.1, 0.8] rescaled) + fusion MLP."""

    def __init__(self, hidden_dim: int = 256, num_modalities: int = 3, ctx_dim: int = CTX_DIM) -> None:
        super().__init__()
        total_dim = hidden_dim * num_modalities
        self.gate_network = nn.Sequential(
            nn.Linear(total_dim, num_modalities),
            nn.Softmax(dim=1),
        )
        self.fusion_network = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, hidden_dim),
        )
        self.ctx_skip = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, hidden_dim),
        )

    def forward(
        self,
        features: list[torch.Tensor],
        has_expr: torch.Tensor,
        ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        concat = torch.cat(features, dim=1)
        gate_raw = self.gate_network(concat)
        # Upstream MuSL [0.1, 0.8] bounded rescaling to prevent modality collapse
        gate_w = 0.1 + 0.7 * gate_raw
        # Suppress CNN gate weight on pairs that lack expression data
        cnn_avail = has_expr.clamp(min=0.05).unsqueeze(1)
        avail = torch.cat([cnn_avail, torch.ones_like(gate_w[:, 1:])], dim=1)
        gate_w = gate_w * avail
        gate_w = gate_w / gate_w.sum(dim=1, keepdim=True).clamp(min=1e-6)

        weighted = [feat * gate_w[:, i : i + 1] for i, feat in enumerate(features)]
        fused = self.fusion_network(torch.cat(weighted, dim=1))
        has_ctx = (ctx.abs().sum(dim=1, keepdim=True) > 1e-6).to(fused.dtype)
        fused = fused + 0.25 * self.ctx_skip(ctx) * has_ctx
        return fused, gate_w


class CrossModalContrastiveLoss(nn.Module):
    """Cross-modal InfoNCE + row-normalized signed class-aware SupCon alignment."""

    def __init__(self, temperature: float = 0.1, max_samples: int = 512) -> None:
        super().__init__()
        self.temperature = temperature
        self.max_samples = max_samples

    def _pair_loss(
        self,
        fa: torch.Tensor,
        fb: torch.Tensor,
        gi_class: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        if idx.numel() < 4:
            return fa.new_tensor(0.0)
        if idx.numel() > self.max_samples:
            idx = idx[: self.max_samples]

        za = F.normalize(fa[idx].float(), dim=1)
        zb = F.normalize(fb[idx].float(), dim=1)
        cls = gi_class[idx]
        n = za.shape[0]

        logits_ab = torch.matmul(za, zb.T) / self.temperature
        logits_ba = logits_ab.T

        # Instance-level cross-modal InfoNCE (same gene pair across branches)
        diag = torch.arange(n, device=za.device)
        loss_nce = 0.5 * (F.cross_entropy(logits_ab, diag) + F.cross_entropy(logits_ba, diag))

        # Properly row-normalized signed SupCon over gi_class in {-1, 0, +1}
        same_cls = (cls.unsqueeze(1) == cls.unsqueeze(0)).float()
        row_probs = same_cls / same_cls.sum(dim=1, keepdim=True).clamp(min=1.0)
        sup_ab = -(row_probs * F.log_softmax(logits_ab, dim=1)).sum(dim=1).mean()
        sup_ba = -(row_probs * F.log_softmax(logits_ba, dim=1)).sum(dim=1).mean()
        loss_sup = 0.5 * (sup_ab + sup_ba)
        return 0.5 * loss_nce + 0.5 * loss_sup

    def forward(
        self,
        features: dict[str, torch.Tensor],
        gi_class: torch.Tensor,
        has_expr: torch.Tensor,
    ) -> torch.Tensor:
        all_valid = torch.ones_like(has_expr, dtype=torch.bool)
        expr_valid = has_expr > 0.5
        losses = [
            self._pair_loss(features["cnn"], features["gnn"], gi_class, expr_valid),
            self._pair_loss(features["cnn"], features["stat"], gi_class, expr_valid),
            self._pair_loss(features["gnn"], features["stat"], gi_class, all_valid),
        ]
        return torch.stack(losses).mean()


def _make_head(unified_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(unified_dim, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, 2),
    )


class MuSLNet(nn.Module):
    """Full tri-branch MuSL network with cross-attention, adaptive gating, and 4 heads."""

    def __init__(
        self,
        esm_in_dim: int = ESM_DIM + 1,
        unified_dim: int = 256,
        gnn_hidden_dim: int = 256,
        contrastive_temp: float = 0.1,
    ) -> None:
        super().__init__()
        self.unified_dim = unified_dim
        self.cnn_module = CNNModule(input_channels=3, output_dim=unified_dim, ctx_dim=CTX_DIM)
        self.gnn_module = GNNModule(
            in_dim=esm_in_dim,
            node_dim=unified_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=unified_dim,
        )
        self.stat_module = StatModule(
            stat_dim=STAT_DIM,
            bio_dim=BIO_DIM,
            tab_dim=TAB_DIM,
            ctx_dim=CTX_DIM,
            output_dim=unified_dim,
        )
        self.cross_attention = CrossModalAttention(hidden_dim=unified_dim, num_heads=8, num_modalities=3)
        self.adaptive_fusion = AdaptiveFusion(hidden_dim=unified_dim, num_modalities=3, ctx_dim=CTX_DIM)

        self.cnn_classifier = _make_head(unified_dim)
        self.gnn_classifier = _make_head(unified_dim)
        self.stat_classifier = _make_head(unified_dim)
        self.final_classifier = _make_head(unified_dim)
        self.contrastive_loss = CrossModalContrastiveLoss(temperature=contrastive_temp)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if "ctx_film" in name:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def encode_graph_nodes(
        self,
        x_esm: torch.Tensor,
        adj_csr: torch.Tensor,
        adj_t_csr: torch.Tensor,
    ) -> torch.Tensor:
        return self.gnn_module.encode_nodes(x_esm, adj_csr, adj_t_csr)

    def forward_from_nodes(
        self,
        images: torch.Tensor,
        stats: torch.Tensor,
        has_expr: torch.Tensor,
        bio: torch.Tensor,
        fa: torch.Tensor,
        fb: torch.Tensor,
        ctx: torch.Tensor,
        ha_gnn: torch.Tensor,
        hb_gnn: torch.Tensor,
    ) -> dict[str, Any]:
        x_cnn = self.cnn_module(images, ctx)
        x_gnn = self.gnn_module.encode_pairs(ha_gnn, hb_gnn)
        x_stat = self.stat_module(stats, has_expr, bio, fa, fb, ctx)

        enhanced, attn_weights = self.cross_attention([x_cnn, x_gnn, x_stat])
        x_cnn_e, x_gnn_e, x_stat_e = enhanced

        cnn_pred = self.cnn_classifier(x_cnn_e)
        gnn_pred = self.gnn_classifier(x_gnn_e)
        stat_pred = self.stat_classifier(x_stat_e)

        fused, gate_weights = self.adaptive_fusion([x_cnn_e, x_gnn_e, x_stat_e], has_expr, ctx)
        final_pred = self.final_classifier(fused)

        return {
            "cnn_pred": cnn_pred,
            "gnn_pred": gnn_pred,
            "stat_pred": stat_pred,
            "final_pred": final_pred,
            "gate_weights": gate_weights,
            "attention_weights": attn_weights,
            "features": {
                "cnn": x_cnn_e,
                "gnn": x_gnn_e,
                "stat": x_stat_e,
                "fused": fused,
            },
        }


def extract_static_pair_table(
    df: pl.DataFrame,
    store: MuSLStore,
    sp_to_id: dict[str, int],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
    chunk_size: int = 32_768,
) -> dict[str, np.ndarray]:
    """Extract pair gene indices, 9 static biological scalars, and human cell-line context.

    Strictly reads ONLY `("species", "gene_a", "gene_b", "context")` — never labels or scores.
    """
    n = len(df)
    sp_id = np.full(n, -1, dtype=np.int16)
    ia_all = np.zeros(n, dtype=np.int32)
    ib_all = np.zeros(n, dtype=np.int32)
    # 9 static bio scalars: [go_jac, go_ovl, sh_cx, para, dia, ppi1, str1, ppi2, str2]
    bio_static = np.zeros((n, STATIC_BIO_DIM), dtype=np.float32)
    ctx_pair = np.zeros((n, HumanCellContext.PAIR_DIM), dtype=np.float32)
    ctx_row = np.zeros(n, dtype=np.int32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        sid = sp_to_id.get(sp, -1)
        if sid < 0 or sp not in store.sp:
            continue
        sd = store.sp[sp]
        g2i = sd["g2i"]
        sentinel = sd["sentinel"]
        go_csr, go_cnt = sd["go_csr"]
        cx_csr, _ = sd["cx_csr"]
        ppi_d, str_d, para_d, dia_d = sd["ppi"], sd["str_e"], sd["para"], sd["dia"]
        ppi_l2, str_l2 = sd["ppi_l2"], sd["str_l2"]

        m_sp = grp.height
        rows_sp = grp["idx"].to_numpy()
        ga_sp = grp["gene_a"].to_list()
        gb_sp = grp["gene_b"].to_list()
        ctxs_sp = grp["context"].to_list()

        for s0 in range(0, m_sp, chunk_size):
            s1 = min(m_sp, s0 + chunk_size)
            rows = rows_sp[s0:s1]
            ga = ga_sp[s0:s1]
            gb = gb_sp[s0:s1]

            ia = np.array([g2i.get(g, sentinel) for g in ga], dtype=np.int32)
            ib = np.array([g2i.get(g, sentinel) for g in gb], dtype=np.int32)
            sp_id[rows] = sid
            ia_all[rows] = ia
            ib_all[rows] = ib

            valid = (ia < sentinel) & (ib < sentinel)
            if not valid.any():
                continue
            vi = np.flatnonzero(valid)
            r_ok = rows[vi]
            ia_v, ib_v = ia[vi], ib[vi]

            gi = np.asarray(go_csr[ia_v].multiply(go_csr[ib_v]).sum(axis=1)).ravel().astype(np.float32)
            go_jac = gi / np.maximum(go_cnt[ia_v] + go_cnt[ib_v] - gi, 1.0)
            go_ovl = gi / np.maximum(np.minimum(go_cnt[ia_v], go_cnt[ib_v]), 1.0)
            ci = np.asarray(cx_csr[ia_v].multiply(cx_csr[ib_v]).sum(axis=1)).ravel().astype(np.float32)
            sh_cx = (ci > 0).astype(np.float32)

            par1 = np.array(
                [para_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi],
                dtype=np.float32,
            )
            dia1 = np.array(
                [dia_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi],
                dtype=np.float32,
            )
            ppi1 = np.array(
                [ppi_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi],
                dtype=np.float32,
            )
            str1 = np.array(
                [str_d.get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi],
                dtype=np.float32,
            )
            ppi2 = np.asarray(ppi_l2[ia_v].multiply(ppi_l2[ib_v]).sum(axis=1)).ravel().astype(np.float32)
            str2 = np.asarray(str_l2[ia_v].multiply(str_l2[ib_v]).sum(axis=1)).ravel().astype(np.float32)

            bio_static[r_ok] = np.column_stack([
                go_jac, go_ovl, sh_cx, par1, dia1, ppi1, str1, ppi2, str2,
            ])

            if not universal_only and sp == "human" and h_ctx is not None:
                c_sub = [ctxs_sp[s0 + i] for i in vi]
                pfc, _ = h_ctx.extract_pair_features(c_sub, [ga[i] for i in vi], [gb[i] for i in vi])
                ctx_pair[r_ok] = pfc
                ctx_row[r_ok] = h_ctx.resolve_rows(c_sub)

    return {
        "sp_id": sp_id,
        "ia": ia_all,
        "ib": ib_all,
        "bio_static": bio_static,
        "ctx_pair": ctx_pair,
        "ctx_row": ctx_row,
    }


def prepare_human_context(
    tr_df: pl.DataFrame,
    universal_only: bool,
) -> HumanCellContext | None:
    if universal_only:
        return None
    h_sub = tr_df.filter(pl.col("species") == "human")
    tr_h = set(h_sub["gene_a"].to_list()) | set(h_sub["gene_b"].to_list())
    return load_human_cell_context(tr_h if len(tr_h) >= 32 else None)


def fit_stat_standardizer(
    pair_table: dict[str, np.ndarray],
    sp_contexts: dict[int, SpeciesDeviceContext],
    device: torch.device,
    seed: int,
    max_samples: int = 80_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit 35-dim statistical feature mean/std strictly on training pairs."""
    n = len(pair_table["sp_id"])
    rng = np.random.default_rng(seed)
    sel = np.arange(n) if n <= max_samples else rng.choice(n, size=max_samples, replace=False)

    sp_sel = pair_table["sp_id"][sel]
    ia_sel = pair_table["ia"][sel]
    ib_sel = pair_table["ib"][sel]

    s_sum = np.zeros(STAT_DIM, dtype=np.float64)
    s_sq = np.zeros(STAT_DIM, dtype=np.float64)
    count = 0.0

    with torch.no_grad():
        for sid, sctx in sp_contexts.items():
            pos = np.flatnonzero(sp_sel == sid)
            if len(pos) == 0:
                continue
            for s0 in range(0, len(pos), 4096):
                p = pos[s0 : s0 + 4096]
                ia_t = torch.from_numpy(ia_sel[p]).long().to(device)
                ib_t = torch.from_numpy(ib_sel[p]).long().to(device)
                _, st_raw, _, h_ex = sctx.compute_pair_expression(ia_t, ib_t)
                valid = h_ex > 0.5
                if valid.any():
                    v = st_raw[valid].double().cpu().numpy()
                    s_sum += v.sum(axis=0)
                    s_sq += (v * v).sum(axis=0)
                    count += float(v.shape[0])

    if count < 10.0:
        mean = torch.zeros(STAT_DIM, dtype=torch.float32, device=device)
        std = torch.ones(STAT_DIM, dtype=torch.float32, device=device)
        return mean, std

    mu = s_sum / count
    var = np.maximum(s_sq / count - mu * mu, 1e-6)
    mean = torch.from_numpy(mu.astype(np.float32)).to(device)
    std = torch.from_numpy(np.sqrt(var).astype(np.float32)).clamp(min=1e-3).to(device)
    return mean, std


def assemble_batch_inputs(
    sp_b: np.ndarray,
    ia_b: np.ndarray,
    ib_b: np.ndarray,
    bio_static_b: np.ndarray,
    ctx_pair_b: np.ndarray,
    ctx_row_b: np.ndarray,
    sp_contexts: dict[int, SpeciesDeviceContext],
    stat_mean: torch.Tensor,
    stat_std: torch.Tensor,
    cell_state_t: torch.Tensor | None,
    universal_only: bool,
    device: torch.device,
    gnn_node_cache: dict[int, torch.Tensor] | None = None,
    model: MuSLNet | None = None,
) -> dict[str, torch.Tensor]:
    """Build GPU inputs and GNN pair embeddings for a multi-species mini-batch."""
    bsz = len(sp_b)
    images = torch.zeros((bsz, 3, HIST_BINS, HIST_BINS), dtype=torch.float32, device=device)
    stats = torch.zeros((bsz, STAT_DIM), dtype=torch.float32, device=device)
    has_expr = torch.zeros(bsz, dtype=torch.float32, device=device)
    fa = torch.zeros((bsz, TAB_DIM), dtype=torch.float32, device=device)
    fb = torch.zeros((bsz, TAB_DIM), dtype=torch.float32, device=device)

    esm_cos = torch.zeros(bsz, dtype=torch.float32, device=device)
    expr_cos = torch.zeros(bsz, dtype=torch.float32, device=device)
    tab_cos = torch.zeros(bsz, dtype=torch.float32, device=device)

    node_dim = model.unified_dim if model is not None else 256
    ha_gnn = torch.zeros((bsz, node_dim), dtype=torch.float32, device=device)
    hb_gnn = torch.zeros((bsz, node_dim), dtype=torch.float32, device=device)

    for sid in np.unique(sp_b):
        sid_i = int(sid)
        sctx = sp_contexts.get(sid_i)
        if sctx is None:
            continue
        loc = np.flatnonzero(sp_b == sid_i)
        loc_t = torch.from_numpy(loc).long().to(device)
        ia_t = torch.from_numpy(ia_b[loc]).long().to(device)
        ib_t = torch.from_numpy(ib_b[loc]).long().to(device)

        img_s, st_s, ec_s, he_s = sctx.compute_pair_expression(ia_t, ib_t)
        st_norm = ((st_s - stat_mean) / stat_std).clamp(-6.0, 6.0) * he_s.unsqueeze(1)
        if universal_only:
            st_norm[:, RAW_LEVEL_STAT_INDICES] = 0.0

        images[loc_t] = img_s
        stats[loc_t] = st_norm
        has_expr[loc_t] = he_s
        expr_cos[loc_t] = ec_s

        fa[loc_t] = sctx.f_tab[ia_t]
        fb[loc_t] = sctx.f_tab[ib_t]
        both_esm = (sctx.has_esm[ia_t] & sctx.has_esm[ib_t]).float()
        esm_cos[loc_t] = (sctx.esm_u[ia_t] * sctx.esm_u[ib_t]).sum(dim=1) * both_esm
        if not universal_only:
            tab_cos[loc_t] = (sctx.f_tab_u[ia_t] * sctx.f_tab_u[ib_t]).sum(dim=1)

        if gnn_node_cache is not None and sid_i in gnn_node_cache:
            h_nodes = gnn_node_cache[sid_i]
        elif model is not None:
            h_nodes = model.encode_graph_nodes(sctx.esm_gnn, sctx.adj_csr, sctx.adj_t_csr)
        else:
            continue

        la = sctx.g2l_t[ia_t]
        lb = sctx.g2l_t[ib_t]
        ha_s = h_nodes[la].float()
        hb_s = h_nodes[lb].float()
        if len(loc) == bsz:
            ha_gnn = ha_s
            hb_gnn = hb_s
        else:
            ha_gnn = ha_gnn.index_copy(0, loc_t, ha_s)
            hb_gnn = hb_gnn.index_copy(0, loc_t, hb_s)

    bio_st = torch.from_numpy(bio_static_b).to(device)
    # 13 universal biological scalars: [go_jac, go_ovl, sh_cx, esm_cos, expr_cos,
    # has_expr, tab_cos, para, dia, ppi1, str1, ppi2, str2]
    bio = torch.cat([
        bio_st[:, 0:3],
        esm_cos.unsqueeze(1),
        expr_cos.unsqueeze(1),
        has_expr.unsqueeze(1),
        tab_cos.unsqueeze(1),
        bio_st[:, 3:9],
    ], dim=1)

    if not universal_only and cell_state_t is not None:
        pfc_t = torch.from_numpy(ctx_pair_b).to(device)
        cr_t = torch.from_numpy(ctx_row_b).long().to(device)
        stc_t = cell_state_t[cr_t]
        ctx = torch.cat([pfc_t, stc_t], dim=1)
    else:
        ctx = torch.zeros((bsz, CTX_DIM), dtype=torch.float32, device=device)

    return {
        "images": images,
        "stats": stats,
        "has_expr": has_expr,
        "bio": bio,
        "fa": fa,
        "fb": fb,
        "ctx": ctx,
        "ha_gnn": ha_gnn,
        "hb_gnn": hb_gnn,
    }


def make_epoch_batches(n: int, batch_size: int) -> list[tuple[int, int]]:
    """Slice indices `[0, n)` into batches, merging any trailing singleton so BatchNorm2d never fails."""
    if n <= 0:
        return []
    if n <= batch_size:
        return [(0, n)]
    ranges = [(s0, min(n, s0 + batch_size)) for s0 in range(0, n, batch_size)]
    if len(ranges) >= 2 and (ranges[-1][1] - ranges[-1][0]) < 2:
        prev_start, _ = ranges[-2]
        ranges[-2] = (prev_start, n)
        ranges.pop()
    return ranges


def lr_warmup_cosine(epoch: int, total_epochs: int, warmup_epochs: int = 2, min_ratio: float = 0.025) -> float:
    if total_epochs <= 1:
        return 1.0
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(warmup_epochs, 1))
    progress = float(epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, progress)))
