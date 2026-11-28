"""MuSL (2025/2026): Multi-Branch Synthetic Lethality Predictor for SLB 1.

Faithful tri-branch architecture evaluated on SLB 1 strict-CV3 and cross-species tracks:
  1. Branch 1 (2D-CNN on Symmetric Joint Expression Interaction Maps):
     Projects species expression profiles (`expr_gtex` + `expr_ts` for human,
     `expr_scer_ymc` for scer, `expr_spom_cc` for spom) to E=16 canonical axes
     and builds an exact-symmetric 2-channel 16x16 outer interaction map:
       - Channel 0: 0.5 * (e_a[:, None] * e_b[None, :] + e_b[:, None] * e_a[None, :])
       - Channel 1: -0.5 * (|e_a[:, None] - e_b[None, :]| + |e_b[:, None] - e_a[None, :]|)
     Encoded by Conv2d(2,16,3,p=1) -> ReLU -> MaxPool2d(2) -> Conv2d(16,32,3,p=1)
     -> ReLU -> AdaptiveAvgPool2d(1) -> Linear(32, 64).
  2. Branch 2 (Tabular Functional / GO / Domain MLP):
     Encodes symmetric [f_a + f_b, |f_a - f_b|, f_a * f_b] over go_svd (32d) +
     domain_svd (32d) concatenated with symmetric scalar biological summaries
     (GO Jaccard/overlap, shared protein complex, expression cosine, sequence/paralog
     identity, direct & 2-hop PPI/STRING topology) into a 64d token.
  3. Branch 3 (ESM-2 3B Inductive GNN over PPI + STRING):
     Initializes node features with shared 64d SVD of universal `esm2_3b` embeddings
     (fitted strictly on training genes) and applies 2-layer inductive GraphSAGE/GCN
     message passing over the combined symmetric-normalized PPI + STRING graph,
     followed by symmetric [g_a + g_b, |g_a - g_b|, g_a * g_b] -> 64d token.
  4. Gated Cross-Branch Attention Fusion:
     Stacks [b_cnn, b_tab, b_gnn] in R^{B x 3 x 64}, applies MultiheadAttention +
     learned branch gating + residual MLP head predicting SL probability (BCE) and
     auxiliary continuous -epistasis (Huber).
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Any

# Enforce CPU-only 8-thread execution prior to numerical / torch operations
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import polars as pl
import scipy.sparse as sp_sparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

from sl.data import HEADLINE_SPECIES, load_split
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

torch.set_num_threads(8)
DEVICE = torch.device("cpu")

EXPR_DIM = 16
GO_DIM = 32
DOM_DIM = 32
ESM_DIM = 64
BRANCH_DIM = 64
SCALAR_DIM = 15


def _unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize non-zero rows and return (normalized_mat, has_row_mask)."""
    mat = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    has = (norms[:, 0] > 1e-6)
    out = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _build_set_csr(genes: list[str], gene_sets: dict[str, set[str]]) -> tuple[sp_sparse.csr_matrix, np.ndarray]:
    """Convert gene->set[term] dictionary into a fast binary CSR matrix (N_genes, N_terms)."""
    n_genes = len(genes)
    term_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for gi, g in enumerate(genes):
        terms = gene_sets.get(g)
        if not terms:
            continue
        for t in terms:
            ti = term_to_idx.get(t)
            if ti is None:
                ti = len(term_to_idx)
                term_to_idx[t] = ti
            rows.append(gi)
            cols.append(ti)
    if not rows:
        empty = sp_sparse.csr_matrix((n_genes, 1), dtype=np.float32)
        return empty, np.zeros(n_genes, dtype=np.float32)
    data = np.ones(len(rows), dtype=np.float32)
    mat = sp_sparse.csr_matrix((data, (rows, cols)), shape=(n_genes, len(term_to_idx)), dtype=np.float32)
    counts = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    return mat, counts


def _build_edge_structures(
    n_genes: int,
    g2i: dict[str, int],
    edges: dict[tuple[str, str], float],
) -> tuple[np.ndarray, np.ndarray, sp_sparse.csr_matrix]:
    """Build sorted canonical edge arrays for O(log E) lookup + row-L2-normalized CSR matrix."""
    if not edges:
        empty_k = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float32)
        empty_csr = sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32)
        return empty_k, empty_v, empty_csr

    keys: list[int] = []
    vals: list[float] = []
    rows: list[int] = []
    cols: list[int] = []
    sym_vals: list[float] = []

    for (ga, gb), w in edges.items():
        ia = g2i.get(ga)
        ib = g2i.get(gb)
        if ia is None or ib is None or ia == ib or w <= 0.0:
            continue
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        keys.append(lo * n_genes + hi)
        vals.append(float(w))
        rows.extend((lo, hi))
        cols.extend((hi, lo))
        sym_vals.extend((float(w), float(w)))

    if not keys:
        empty_k = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float32)
        empty_csr = sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32)
        return empty_k, empty_v, empty_csr

    k_arr = np.asarray(keys, dtype=np.int64)
    v_arr = np.asarray(vals, dtype=np.float32)
    order = np.argsort(k_arr)
    k_arr = k_arr[order]
    v_arr = v_arr[order]

    adj = sp_sparse.csr_matrix(
        (np.asarray(sym_vals, dtype=np.float32), (rows, cols)),
        shape=(n_genes, n_genes),
        dtype=np.float32,
    )
    row_sq = np.asarray(adj.multiply(adj).sum(axis=1)).ravel()
    inv_norm = np.where(row_sq > 1e-12, 1.0 / np.sqrt(np.maximum(row_sq, 1e-12)), 0.0).astype(np.float32)
    adj_l2 = sp_sparse.diags(inv_norm) @ adj
    return k_arr, v_arr, adj_l2.tocsr()


def _build_combined_gnn_adj(
    n_genes: int,
    g2i: dict[str, int],
    ppi_edges: dict[tuple[str, str], float],
    str_edges: dict[tuple[str, str], float],
) -> torch.Tensor:
    """Build symmetric normalized combined PPI + STRING sparse adjacency D^{-1/2} A D^{-1/2}."""
    combined: dict[tuple[int, int], float] = {}
    for src_edges in (ppi_edges, str_edges):
        for (ga, gb), w in src_edges.items():
            ia = g2i.get(ga)
            ib = g2i.get(gb)
            if ia is None or ib is None or ia == ib or w <= 0.0:
                continue
            lo, hi = (ia, ib) if ia < ib else (ib, ia)
            combined[(lo, hi)] = combined.get((lo, hi), 0.0) + float(w)

    if not combined:
        idx = torch.empty((2, 0), dtype=torch.long)
        val = torch.empty((0,), dtype=torch.float32)
        return torch.sparse_coo_tensor(idx, val, size=(n_genes, n_genes)).coalesce()

    m = len(combined)
    rows = np.empty(2 * m, dtype=np.int64)
    cols = np.empty(2 * m, dtype=np.int64)
    ws = np.empty(2 * m, dtype=np.float32)
    deg = np.zeros(n_genes, dtype=np.float64)

    for idx_e, ((lo, hi), w) in enumerate(combined.items()):
        j = 2 * idx_e
        rows[j] = lo
        cols[j] = hi
        ws[j] = w
        rows[j + 1] = hi
        cols[j + 1] = lo
        ws[j + 1] = w
        deg[lo] += w
        deg[hi] += w

    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    norm_w = ws * inv_sqrt[rows] * inv_sqrt[cols]
    indices = torch.from_numpy(np.vstack([rows, cols]))
    values = torch.from_numpy(norm_w)
    return torch.sparse_coo_tensor(indices, values, size=(n_genes, n_genes)).coalesce()


def _lookup_sorted_edges(keys_sorted: np.ndarray, vals_sorted: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    """Vectorized exact lookup of undirected canonical pair keys in O(B log E)."""
    out = np.zeros(len(query_keys), dtype=np.float32)
    if len(keys_sorted) == 0 or len(query_keys) == 0:
        return out
    pos = np.searchsorted(keys_sorted, query_keys)
    valid = pos < len(keys_sorted)
    if np.any(valid):
        vp = pos[valid]
        hit = keys_sorted[vp] == query_keys[valid]
        valid_idx = np.flatnonzero(valid)[hit]
        out[valid_idx] = vals_sorted[vp[hit]]
    return out


def load_all_species_raw(splits: list[pl.DataFrame]) -> dict[str, dict[str, Any]]:
    """Load strictly unlabeled gene features, sets, and biological networks per species."""
    t0 = time.perf_counter()
    species_genes: dict[str, set[str]] = {}
    for df in splits:
        for sp in df["species"].unique().to_list():
            sub = df.filter(pl.col("species") == sp)
            s = species_genes.setdefault(sp, set())
            s.update(sub["gene_a"].to_list())
            s.update(sub["gene_b"].to_list())

    raw_bundles: dict[str, dict[str, Any]] = {}
    for sp in sorted(species_genes.keys()):
        views = ["esm2_3b", "go_svd", "domain_svd"]
        if sp == "human":
            views.extend(["expr_gtex", "expr_ts"])
        elif sp == "scer":
            views.append("expr_scer_ymc")
        elif sp == "spom":
            views.append("expr_spom_cc")

        # Include full feature proteome so 2-layer GNN and 2-hop neighborhoods include scaffold proteins
        feat_genes, _ = load_gene_embeddings(sp, ["esm2_3b", "go_svd"])
        genes = sorted(species_genes[sp] | set(feat_genes))
        g2i = {g: i for i, g in enumerate(genes)}
        n_genes = len(genes)

        _, embs = load_gene_embeddings(sp, views, genes=genes)
        esm_raw = embs.get("esm2_3b", np.zeros((n_genes, 2560), dtype=np.float32))
        esm_raw, has_esm = _unit_rows(esm_raw)

        go64 = embs.get("go_svd", np.zeros((n_genes, 64), dtype=np.float32))
        go64, _ = _unit_rows(go64)
        go32, _ = _unit_rows(go64[:, :GO_DIM] if go64.shape[1] >= GO_DIM else np.pad(go64, ((0, 0), (0, GO_DIM - go64.shape[1]))))

        dom64 = embs.get("domain_svd", np.zeros((n_genes, 64), dtype=np.float32))
        dom64, _ = _unit_rows(dom64)
        dom32, _ = _unit_rows(dom64[:, :DOM_DIM] if dom64.shape[1] >= DOM_DIM else np.pad(dom64, ((0, 0), (0, DOM_DIM - dom64.shape[1]))))

        # Expression full vectors (for exact cosine) and raw matrices (for 16d canonical axes)
        expr_primary = None
        expr_secondary = None
        if sp == "human":
            expr_primary = embs.get("expr_gtex")
            expr_secondary = embs.get("expr_ts")
        elif sp == "scer":
            expr_primary = embs.get("expr_scer_ymc")
        elif sp == "spom":
            expr_primary = embs.get("expr_spom_cc")

        if expr_primary is not None:
            expr_p_unit, has_expr_p = _unit_rows(expr_primary)
        else:
            expr_p_unit = np.zeros((n_genes, 1), dtype=np.float32)
            has_expr_p = np.zeros(n_genes, dtype=bool)

        if expr_secondary is not None:
            expr_s_unit, has_expr_s = _unit_rows(expr_secondary)
        else:
            expr_s_unit = None
            has_expr_s = np.zeros(n_genes, dtype=bool)

        # Canonical 16d per-gene expression profile (strictly single-gene row-normalized, zero split stats!)
        expr16 = np.zeros((n_genes, EXPR_DIM), dtype=np.float32)
        if expr_primary is not None and expr_primary.shape[1] > 0:
            if sp == "human" and expr_secondary is not None and expr_secondary.shape[1] >= 8:
                # Combine top-10 GTEx tissue axes + top-6 Tabula Sapiens cell-type axes -> 16 canonical axes
                p10, _ = _unit_rows(expr_primary[:, :10])
                s6, _ = _unit_rows(expr_secondary[:, :6])
                raw16 = np.concatenate([p10 * math.sqrt(10.0), s6 * math.sqrt(6.0)], axis=1)
            else:
                d_take = min(EXPR_DIM, expr_primary.shape[1])
                raw16 = np.zeros((n_genes, EXPR_DIM), dtype=np.float32)
                raw16[:, :d_take] = expr_primary[:, :d_take]
            u16, has16 = _unit_rows(raw16)
            # Scale each active gene to L2 norm sqrt(16) so per-axis variance is O(1) across all species
            expr16 = (u16 * math.sqrt(float(EXPR_DIM))).astype(np.float32)
            has_expr = has16
        else:
            has_expr = np.zeros(n_genes, dtype=bool)

        go_sets = load_gene_sets(sp, "go")
        cx_sets = load_gene_sets(sp, "complexes")
        go_csr, go_cnt = _build_set_csr(genes, go_sets)
        cx_csr, cx_cnt = _build_set_csr(genes, cx_sets)

        ppi_edges = load_pair_edges(sp, "ppi")
        str_edges = load_pair_edges(sp, "string")
        para_edges = load_pair_edges(sp, "paralog")

        ppi_k, ppi_v, ppi_l2 = _build_edge_structures(n_genes, g2i, ppi_edges)
        str_k, str_v, str_l2 = _build_edge_structures(n_genes, g2i, str_edges)
        para_k, para_v, _ = _build_edge_structures(n_genes, g2i, para_edges)
        adj_gnn = _build_combined_gnn_adj(n_genes, g2i, ppi_edges, str_edges)

        f_tab = np.concatenate([go32, dom32], axis=1).astype(np.float32)  # (N, 64)

        raw_bundles[sp] = {
            "species": sp,
            "genes": genes,
            "g2i": g2i,
            "n_genes": n_genes,
            "esm_raw": esm_raw,
            "has_esm": has_esm,
            "go64": go64,
            "dom64": dom64,
            "f_tab": f_tab,
            "expr16": expr16,
            "has_expr": has_expr,
            "expr_p_unit": expr_p_unit,
            "has_expr_p": has_expr_p,
            "expr_s_unit": expr_s_unit,
            "has_expr_s": has_expr_s,
            "go_csr": go_csr,
            "go_cnt": go_cnt,
            "cx_csr": cx_csr,
            "cx_cnt": cx_cnt,
            "ppi_k": ppi_k,
            "ppi_v": ppi_v,
            "ppi_l2": ppi_l2,
            "str_k": str_k,
            "str_v": str_v,
            "str_l2": str_l2,
            "para_k": para_k,
            "para_v": para_v,
            "adj_gnn": adj_gnn,
        }

    print(f"[MuSL] Loaded raw features & graphs across {len(raw_bundles)} species in {time.perf_counter() - t0:.1f}s")
    return raw_bundles


def compute_pair_scalars(b: dict[str, Any], ia: np.ndarray, ib: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
    """Compute 15 strictly symmetric, ID-free biological pair summary features."""
    n = len(ia)
    out = np.zeros((n, SCALAR_DIM), dtype=np.float32)
    if n == 0:
        return out

    n_genes = b["n_genes"]
    go_csr = b["go_csr"]
    go_cnt = b["go_cnt"]
    cx_csr = b["cx_csr"]
    cx_cnt = b["cx_cnt"]
    go64 = b["go64"]
    dom64 = b["dom64"]
    esm_raw = b["esm_raw"]
    ep = b["expr_p_unit"]
    has_ep = b["has_expr_p"]
    es = b["expr_s_unit"]
    has_es = b["has_expr_s"]
    has_expr = b["has_expr"]
    ppi_l2 = b["ppi_l2"]
    str_l2 = b["str_l2"]

    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        ca = ia[lo:hi]
        cb = ib[lo:hi]

        # Canonical undirected pair key: symmetric by min/max construction
        p_lo = np.minimum(ca, cb).astype(np.int64)
        p_hi = np.maximum(ca, cb).astype(np.int64)
        q_keys = p_lo * n_genes + p_hi

        # 1. Sparse GO set overlap
        go_inter = np.asarray(go_csr[ca].multiply(go_csr[cb]).sum(axis=1)).ravel().astype(np.float32)
        ga_c = go_cnt[ca]
        gb_c = go_cnt[cb]
        go_union = ga_c + gb_c - go_inter
        go_min = np.minimum(ga_c, gb_c)
        go_jac = np.where(go_union > 0, go_inter / np.maximum(go_union, 1.0), 0.0)
        go_ovl = np.where(go_min > 0, go_inter / np.maximum(go_min, 1.0), 0.0)
        go_log = np.log1p(go_inter) * 0.25  # bounded ~[0, 1]

        # 2. Continuous SVD cosines (symmetric inner products)
        go_cos = (go64[ca] * go64[cb]).sum(axis=1)
        dom_cos = (dom64[ca] * dom64[cb]).sum(axis=1)
        esm_cos = (esm_raw[ca] * esm_raw[cb]).sum(axis=1)

        # 3. Protein complex co-membership
        cx_inter = np.asarray(cx_csr[ca].multiply(cx_csr[cb]).sum(axis=1)).ravel().astype(np.float32)
        cx_union = cx_cnt[ca] + cx_cnt[cb] - cx_inter
        shared_cx = (cx_inter > 0).astype(np.float32)
        cx_jac = np.where(cx_union > 0, cx_inter / np.maximum(cx_union, 1.0), 0.0)

        # 4. Expression cosine similarity
        both_ep = has_ep[ca] & has_ep[cb]
        ep_cos = np.where(both_ep, (ep[ca] * ep[cb]).sum(axis=1), 0.0)
        if es is not None:
            both_es = has_es[ca] & has_es[cb]
            es_cos = np.where(both_es, (es[ca] * es[cb]).sum(axis=1), 0.0)
            denom = both_ep.astype(np.float32) + both_es.astype(np.float32)
            expr_cos = np.where(denom > 0, (ep_cos + es_cos) / np.maximum(denom, 1.0), 0.0)
        else:
            expr_cos = ep_cos
        both_expr = (has_expr[ca] & has_expr[cb]).astype(np.float32)

        # 5. Direct & 2-hop interactome + paralog identity
        para_id = _lookup_sorted_edges(b["para_k"], b["para_v"], q_keys)
        ppi_w = _lookup_sorted_edges(b["ppi_k"], b["ppi_v"], q_keys)
        str_w = _lookup_sorted_edges(b["str_k"], b["str_v"], q_keys)
        ppi_2hop = np.asarray(ppi_l2[ca].multiply(ppi_l2[cb]).sum(axis=1)).ravel().astype(np.float32)
        str_2hop = np.asarray(str_l2[ca].multiply(str_l2[cb]).sum(axis=1)).ravel().astype(np.float32)

        chunk_mat = np.column_stack(
            [
                go_jac,
                go_ovl,
                go_log,
                go_cos,
                dom_cos,
                esm_cos,
                shared_cx,
                cx_jac,
                expr_cos,
                both_expr,
                para_id,
                ppi_w,
                str_w,
                ppi_2hop,
                str_2hop,
            ]
        )
        out[lo:hi] = np.nan_to_num(chunk_mat, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    return out


def build_track_views(
    raw_bundles: dict[str, dict[str, Any]],
    train_df: pl.DataFrame,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Fit shared ESM-2 3B 64d SVD and Procrustes expression alignment strictly on `train_df` genes."""
    rng = np.random.default_rng(seed)
    train_esm_blocks: list[np.ndarray] = []
    train_gene_idx_by_sp: dict[str, np.ndarray] = {}

    for sp in sorted(train_df["species"].unique().to_list()):
        if sp not in raw_bundles:
            continue
        sub = train_df.filter(pl.col("species") == sp)
        tr_genes = sorted(set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list()))
        g2i = raw_bundles[sp]["g2i"]
        idx = np.array([g2i[g] for g in tr_genes if g in g2i], dtype=np.int64)
        idx = idx[raw_bundles[sp]["has_esm"][idx]]
        if len(idx) == 0:
            continue
        train_gene_idx_by_sp[sp] = idx
        # Balanced per-species subsample so human/scer/spom share universal protein basis equally
        take = idx if len(idx) <= 5000 else rng.choice(idx, size=5000, replace=False)
        train_esm_blocks.append(raw_bundles[sp]["esm_raw"][take])

    esm_train_stack = np.vstack(train_esm_blocks)
    svd_esm = TruncatedSVD(n_components=ESM_DIM, random_state=seed).fit(esm_train_stack)

    track_bundles: dict[str, dict[str, Any]] = {}
    esm64_by_sp: dict[str, np.ndarray] = {}
    for sp, b in raw_bundles.items():
        z_esm = svd_esm.transform(b["esm_raw"]).astype(np.float32)
        z_esm, _ = _unit_rows(z_esm)
        z_esm[~b["has_esm"]] = 0.0
        esm64_by_sp[sp] = z_esm

    # Align expression 16d axes across species that appear in train_df via orthogonal Procrustes on train genes
    ref_sp = "scer" if "scer" in train_gene_idx_by_sp else next(iter(train_gene_idx_by_sp))
    ref_idx = train_gene_idx_by_sp[ref_sp]
    ref_idx = ref_idx[raw_bundles[ref_sp]["has_expr"][ref_idx]]
    c_ref = (esm64_by_sp[ref_sp][ref_idx].T @ raw_bundles[ref_sp]["expr16"][ref_idx]) / max(len(ref_idx), 1)

    for sp, b in raw_bundles.items():
        e16 = b["expr16"].copy()
        if sp != ref_sp and sp in train_gene_idx_by_sp and len(ref_idx) >= 32:
            sp_idx = train_gene_idx_by_sp[sp]
            sp_idx = sp_idx[b["has_expr"][sp_idx]]
            if len(sp_idx) >= 32:
                c_sp = (esm64_by_sp[sp][sp_idx].T @ e16[sp_idx]) / len(sp_idx)
                u_mat, _, wt_mat = np.linalg.svd(c_sp.T @ c_ref, full_matrices=False)
                q_orth = (u_mat @ wt_mat).astype(np.float32)
                e16 = e16 @ q_orth

        x0_t = torch.from_numpy(esm64_by_sp[sp])
        ax0_t = torch.sparse.mm(b["adj_gnn"], x0_t)
        track_bundles[sp] = {
            **b,
            "x_esm_t": x0_t,
            "ax_esm_t": ax0_t,
            "f_tab_t": torch.from_numpy(b["f_tab"]),
            "expr16_t": torch.from_numpy(e16),
        }

    return track_bundles


class ExpressionMapCNN(nn.Module):
    """Branch 1: Compact 2D-CNN on exact-symmetric 2-channel 16x16 joint expression maps."""

    def __init__(self, out_dim: int = BRANCH_DIM) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(4, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(4, 32)
        self.pool2 = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(32, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        # Channel 0: symmetric outer product 0.5 * (e_a e_b^T + e_b e_a^T)
        outer_ab = ea.unsqueeze(2) * eb.unsqueeze(1)
        ch0 = 0.5 * (outer_ab + outer_ab.transpose(1, 2))
        # Channel 1: symmetrized outer difference -0.5 * (|e_a - e_b^T| + |e_b - e_a^T|)
        diff_ab = torch.abs(ea.unsqueeze(2) - eb.unsqueeze(1))
        ch1 = -0.5 * (diff_ab + diff_ab.transpose(1, 2))

        img = torch.stack([ch0, ch1], dim=1)  # (B, 2, 16, 16)
        h = self.pool1(F.relu(self.norm1(self.conv1(img)), inplace=True))
        h = self.pool2(F.relu(self.norm2(self.conv2(h)), inplace=True)).flatten(1)
        return self.out_norm(self.proj(h))


class TabularBioMLP(nn.Module):
    """Branch 2: Symmetric [f_a + f_b, |f_a - f_b|, f_a * f_b] + biological scalars -> 64d."""

    def __init__(self, gene_dim: int = GO_DIM + DOM_DIM, scalar_dim: int = SCALAR_DIM, out_dim: int = BRANCH_DIM, dropout: float = 0.15) -> None:
        super().__init__()
        in_dim = gene_dim * 3 + scalar_dim * 2  # raw bounded scalars + train-standardized scalars
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, scalars_raw: torch.Tensor, scalars_z: torch.Tensor) -> torch.Tensor:
        sym_f = torch.cat([fa + fb, torch.abs(fa - fb), fa * fb, scalars_raw, scalars_z], dim=-1)
        return self.net(sym_f)


class InductiveGraphSAGE(nn.Module):
    """Branch 3: 2-layer ESM-2 3B Inductive GraphSAGE over combined PPI + STRING graph."""

    def __init__(self, in_dim: int = ESM_DIM, hid_dim: int = 64, out_dim: int = BRANCH_DIM, dropout: float = 0.15) -> None:
        super().__init__()
        self.lin1_self = nn.Linear(in_dim, hid_dim)
        self.lin1_nei = nn.Linear(in_dim, hid_dim)
        self.norm1 = nn.LayerNorm(hid_dim)

        self.lin2_self = nn.Linear(hid_dim, out_dim)
        self.lin2_nei = nn.Linear(hid_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

        self.pair_mlp = nn.Sequential(
            nn.Linear(out_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
        )

    def encode_nodes(self, x0: torch.Tensor, ax0: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h1 = F.gelu(self.norm1(x0 + self.lin1_self(x0) + self.lin1_nei(ax0)))
        h1_d = self.drop(h1)
        ah1 = torch.sparse.mm(adj_norm, h1_d)
        g = self.norm2(h1 + self.lin2_self(h1_d) + self.lin2_nei(ah1))
        return g

    def encode_pairs(self, ga: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
        sym_g = torch.cat([ga + gb, torch.abs(ga - gb), ga * gb], dim=-1)
        return self.pair_mlp(sym_g)


class MuSL(nn.Module):
    """Tri-Branch CNN + Tabular MLP + Inductive GNN with Gated Cross-Branch Attention Fusion."""

    def __init__(self, dim: int = BRANCH_DIM, dropout: float = 0.15) -> None:
        super().__init__()
        self.cnn_branch = ExpressionMapCNN(out_dim=dim)
        self.tab_branch = TabularBioMLP(out_dim=dim, dropout=dropout)
        self.gnn_branch = InductiveGraphSAGE(out_dim=dim, dropout=dropout)

        # Gated Cross-Branch Attention Fusion over (B, 3, 64)
        self.branch_type_emb = nn.Parameter(torch.randn(1, 3, dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=4, dropout=dropout, batch_first=True)
        self.attn_norm1 = nn.LayerNorm(dim)
        self.attn_ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.attn_norm2 = nn.LayerNorm(dim)

        self.branch_gate = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Linear(dim, 3),
        )

        # Residual MLP head -> SL probability logit + continuous -epistasis
        self.head_in = nn.Sequential(
            nn.Linear(dim * 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_res = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
        )
        self.head_norm = nn.LayerNorm(128)
        self.sl_head = nn.Linear(128, 1)
        self.epi_head = nn.Linear(128, 1)

    def forward_from_nodes(
        self,
        ea: torch.Tensor,
        eb: torch.Tensor,
        fa: torch.Tensor,
        fb: torch.Tensor,
        ga: torch.Tensor,
        gb: torch.Tensor,
        scalars_raw: torch.Tensor,
        scalars_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_cnn = self.cnn_branch(ea, eb)
        b_tab = self.tab_branch(fa, fb, scalars_raw, scalars_z)
        b_gnn = self.gnn_branch.encode_pairs(ga, gb)

        tokens = torch.stack([b_cnn, b_tab, b_gnn], dim=1) + self.branch_type_emb  # (B, 3, 64)
        attn_out, _ = self.cross_attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.attn_norm1(tokens + attn_out)
        tokens = self.attn_norm2(tokens + self.attn_ffn(tokens))

        flat_tok = tokens.flatten(1)  # (B, 192)
        gates = F.softmax(self.branch_gate(flat_tok), dim=-1)  # (B, 3)
        gated_pool = (tokens * gates.unsqueeze(-1)).sum(dim=1)  # (B, 64)

        fused = torch.cat([gated_pool, flat_tok], dim=-1)  # (B, 256)
        h = self.head_in(fused)
        h = self.head_norm(h + self.head_res(h))
        sl_logit = self.sl_head(h).squeeze(-1)
        epi_pred = self.epi_head(h).squeeze(-1)
        return sl_logit, epi_pred


def _fitness_matched_weights(
    y: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    n_bins: int = 8,
) -> np.ndarray:
    """Compute sampling probabilities over negative pairs matching the (min_fit, max_fit) distribution of positives."""
    neg_mask = y == 0
    n_neg = int(neg_mask.sum())
    if n_neg == 0:
        return np.empty(0, dtype=np.float64)

    valid = np.isfinite(fit_a) & np.isfinite(fit_b)
    pos_valid = (y == 1) & valid
    neg_valid = neg_mask & valid
    if int(pos_valid.sum()) < 20 or int(neg_valid.sum()) < 50:
        return np.full(n_neg, 1.0 / n_neg, dtype=np.float64)

    f_lo = np.minimum(fit_a[valid], fit_b[valid])
    f_hi = np.maximum(fit_a[valid], fit_b[valid])
    q_lo = np.unique(np.quantile(f_lo, np.linspace(0, 1, n_bins + 1)[1:-1]))
    q_hi = np.unique(np.quantile(f_hi, np.linspace(0, 1, n_bins + 1)[1:-1]))

    b_lo = np.searchsorted(q_lo, f_lo, side="right")
    b_hi = np.searchsorted(q_hi, f_hi, side="right")
    bins = b_lo * (n_bins + 1) + b_hi

    yv = y[valid]
    max_b = int(bins.max()) + 1
    pos_counts = np.bincount(bins[yv == 1], minlength=max_b).astype(np.float64)
    neg_counts = np.bincount(bins[yv == 0], minlength=max_b).astype(np.float64)
    bin_ratio = np.where(neg_counts > 0, (pos_counts + 0.5) / neg_counts, 0.0)

    weights_all = np.zeros(len(y), dtype=np.float64)
    weights_all[valid] = bin_ratio[bins]
    # Unmeasured-fitness negatives receive median weight
    med_w = float(np.median(weights_all[neg_valid])) if np.any(neg_valid) else 1.0
    weights_all[neg_mask & (~valid)] = max(med_w, 1e-6)

    w_neg = np.maximum(weights_all[neg_mask], 1e-8)
    w_neg /= w_neg.sum()
    return w_neg


def prepare_training_pools(
    train_df: pl.DataFrame,
    track_bundles: dict[str, dict[str, Any]],
    max_neg_per_species: int = 160_000,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray]:
    """Build per-species training pools with fitness-matched & bio-hard negatives + fit scalar StandardScaler."""
    rng = np.random.default_rng(seed)
    pools: dict[str, dict[str, Any]] = {}
    scaler_blocks: list[np.ndarray] = []

    for sp in sorted(train_df["species"].unique().to_list()):
        if sp not in track_bundles:
            continue
        sub = train_df.filter(pl.col("species") == sp)
        y_full = sub["label"].to_numpy().astype(np.float32)
        pos_idx_full = np.flatnonzero(y_full == 1)
        neg_idx_full = np.flatnonzero(y_full == 0)
        if len(pos_idx_full) < 10 or len(neg_idx_full) < 40:
            continue

        fa_full = sub["fit_a"].to_numpy().astype(np.float64)
        fb_full = sub["fit_b"].to_numpy().astype(np.float64)
        is_para_full = sub["is_paralog"].fill_null(False).to_numpy().astype(bool)

        # Subsample huge yeast negative pools cleanly while retaining 100% of positives,
        # 100% of paralog negatives, 60% fitness-matched negatives, and 40% uniform negatives.
        if len(neg_idx_full) > max_neg_per_species:
            para_neg = neg_idx_full[is_para_full[neg_idx_full]]
            rem_mask = ~is_para_full[neg_idx_full]
            rem_neg = neg_idx_full[rem_mask]
            budget = max(1000, max_neg_per_species - len(para_neg))
            if len(rem_neg) > budget:
                w_neg_full = _fitness_matched_weights(y_full, fa_full, fb_full)
                w_rem = w_neg_full[rem_mask]
                w_rem = w_rem / w_rem.sum()
                n_fm = int(0.6 * budget)
                sel_fm = rng.choice(rem_neg, size=n_fm, replace=False, p=w_rem)
                leftover = np.setdiff1d(rem_neg, sel_fm, assume_unique=True)
                sel_unif = rng.choice(leftover, size=budget - n_fm, replace=False)
                chosen_neg = np.concatenate([para_neg, sel_fm, sel_unif])
            else:
                chosen_neg = neg_idx_full
            keep = np.sort(np.concatenate([pos_idx_full, chosen_neg]))
            sub = sub[keep]

        b = track_bundles[sp]
        g2i = b["g2i"]
        ga = sub["gene_a"].to_list()
        gb = sub["gene_b"].to_list()
        ia = np.array([g2i[g] for g in ga], dtype=np.int64)
        ib = np.array([g2i[g] for g in gb], dtype=np.int64)
        y = sub["label"].to_numpy().astype(np.float32)
        fa = sub["fit_a"].to_numpy().astype(np.float64)
        fb = sub["fit_b"].to_numpy().astype(np.float64)
        is_para = sub["is_paralog"].fill_null(False).to_numpy().astype(bool)

        # Standardize continuous -epistasis per (species, source) strictly on training rows!
        raw_neg_score = -sub["score"].to_numpy().astype(np.float32)
        sources = sub["source"].to_numpy()
        y_epi = np.zeros_like(raw_neg_score)
        for src_name in np.unique(sources):
            m = sources == src_name
            vals = raw_neg_score[m]
            med = float(np.median(vals))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            scale = max(float((q75 - q25) / 1.349), float(np.std(vals)), 1e-4)
            y_epi[m] = np.clip((vals - med) / scale, -4.0, 8.0)

        scalars = compute_pair_scalars(b, ia, ib)

        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        para_pos_idx = pos_idx[is_para[pos_idx]]
        nonpara_pos_idx = pos_idx[~is_para[pos_idx]]

        # Fitness-matched sampling distribution over pool negatives
        fm_probs = _fitness_matched_weights(y, fa, fb)

        # Bio-similarity hard negatives: negatives with top-18% functional/PPI/homolog similarity
        bio_sim = (
            1.5 * scalars[neg_idx, 0]   # GO Jaccard
            + 1.0 * scalars[neg_idx, 3] # GO SVD cos
            + 1.0 * scalars[neg_idx, 4] # Domain SVD cos
            + 1.5 * np.maximum(0.0, scalars[neg_idx, 5])  # ESM-2 cos
            + 2.0 * scalars[neg_idx, 10]  # Paralog identity
            + 1.5 * scalars[neg_idx, 11]  # Direct PPI
            + 1.2 * scalars[neg_idx, 12]  # Direct STRING
            + 1.2 * scalars[neg_idx, 13]  # 2-hop PPI
        )
        thresh = float(np.quantile(bio_sim, 0.82))
        hard_neg_idx = neg_idx[bio_sim >= thresh]
        if len(hard_neg_idx) < 32:
            hard_neg_idx = neg_idx

        # Take balanced sample of positives + negatives per species to fit StandardScaler strictly on train
        s_pos = pos_idx if len(pos_idx) <= 4000 else rng.choice(pos_idx, size=4000, replace=False)
        s_neg = neg_idx if len(neg_idx) <= 12000 else rng.choice(neg_idx, size=12000, replace=False)
        scaler_blocks.append(scalars[np.concatenate([s_pos, s_neg])])

        pools[sp] = {
            "ia": ia,
            "ib": ib,
            "y": y,
            "y_epi": y_epi,
            "scalars_raw": scalars,
            "pos_idx": pos_idx,
            "para_pos_idx": para_pos_idx,
            "nonpara_pos_idx": nonpara_pos_idx,
            "neg_idx": neg_idx,
            "fm_probs": fm_probs,
            "hard_neg_idx": hard_neg_idx,
        }

    scaler_stack = np.vstack(scaler_blocks)
    sc_mean = scaler_stack.mean(axis=0).astype(np.float32)
    # Floor std at 0.15 so rare features in yeast never cause extreme z-score inflation zero-shot on human
    sc_std = np.maximum(scaler_stack.std(axis=0), 0.15).astype(np.float32)

    for sp, d in pools.items():
        d["scalars_z"] = np.clip((d["scalars_raw"] - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)

    return pools, sc_mean, sc_std


def precompute_eval_pack(
    df: pl.DataFrame,
    track_bundles: dict[str, dict[str, Any]],
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Precompute pair index and biological scalar arrays for fast val/test scoring."""
    df_idx = df.with_row_index("_idx")
    pack: dict[str, dict[str, Any]] = {}
    for sp in sorted(df["species"].unique().to_list()):
        if sp not in track_bundles:
            continue
        sub = df_idx.filter(pl.col("species") == sp)
        b = track_bundles[sp]
        g2i = b["g2i"]
        ia = np.array([g2i[g] for g in sub["gene_a"].to_list()], dtype=np.int64)
        ib = np.array([g2i[g] for g in sub["gene_b"].to_list()], dtype=np.int64)
        s_raw = compute_pair_scalars(b, ia, ib)
        s_z = np.clip((s_raw - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)
        pack[sp] = {
            "row_pos": sub["_idx"].to_numpy(),
            "ia": ia,
            "ib": ib,
            "scalars_raw": s_raw,
            "scalars_z": s_z,
        }
    return pack


@torch.no_grad()
def predict_pack(
    model: MuSL,
    track_bundles: dict[str, dict[str, Any]],
    eval_pack: dict[str, dict[str, Any]],
    n_total: int,
    epi_weight: float = 0.25,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict SL score, raw SL logit, and continuous -epistasis across all rows in an eval split."""
    model.eval()
    logits_all = np.zeros(n_total, dtype=np.float32)
    epis_all = np.zeros(n_total, dtype=np.float32)

    for sp, p in eval_pack.items():
        b = track_bundles[sp]
        # Run 2-layer inductive GraphSAGE ONCE for the entire species proteome!
        g_nodes = model.gnn_branch.encode_nodes(b["x_esm_t"], b["ax_esm_t"], b["adj_gnn"])
        f_nodes = b["f_tab_t"]
        e_nodes = b["expr16_t"]

        ia = p["ia"]
        ib = p["ib"]
        s_raw = p["scalars_raw"]
        s_z = p["scalars_z"]
        m = len(ia)
        sp_logit = np.empty(m, dtype=np.float32)
        sp_epi = np.empty(m, dtype=np.float32)

        for lo in range(0, m, batch_size):
            hi = min(lo + batch_size, m)
            ta = torch.from_numpy(ia[lo:hi])
            tb = torch.from_numpy(ib[lo:hi])
            traw = torch.from_numpy(s_raw[lo:hi])
            tz = torch.from_numpy(s_z[lo:hi])
            sl_l, epi_p = model.forward_from_nodes(
                e_nodes[ta], e_nodes[tb], f_nodes[ta], f_nodes[tb], g_nodes[ta], g_nodes[tb], traw, tz
            )
            sp_logit[lo:hi] = sl_l.numpy()
            sp_epi[lo:hi] = epi_p.numpy()

        logits_all[p["row_pos"]] = sp_logit
        epis_all[p["row_pos"]] = sp_epi

    combined = logits_all + epi_weight * epis_all
    return combined, logits_all, epis_all


def _sample_species_batch(
    d: dict[str, Any],
    batch_size: int,
    rng: np.random.Generator,
    min_para_pos_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 1:3 pos:neg batch with fitness-matched negatives, bio-hard negatives, and uniform negatives."""
    pos_idx = d["pos_idx"]
    neg_idx = d["neg_idx"]
    n_pos = batch_size // 4
    n_neg = batch_size - n_pos

    para_p = d["para_pos_idx"]
    nonpara_p = d["nonpara_pos_idx"]
    if min_para_pos_frac > 0.0 and len(para_p) >= 4 and len(nonpara_p) >= 8:
        n_pp = min(int(round(n_pos * min_para_pos_frac)), n_pos // 2)
        n_np = n_pos - n_pp
        sel_p = np.concatenate(
            [
                rng.choice(para_p, size=n_pp, replace=len(para_p) < n_pp),
                rng.choice(nonpara_p, size=n_np, replace=len(nonpara_p) < n_np),
            ]
        )
    else:
        sel_p = rng.choice(pos_idx, size=n_pos, replace=len(pos_idx) < n_pos)

    n_fm = int(0.50 * n_neg)
    n_hard = int(0.30 * n_neg)
    n_unif = n_neg - n_fm - n_hard

    sel_fm = rng.choice(neg_idx, size=n_fm, replace=len(neg_idx) < n_fm, p=d["fm_probs"])
    hard_pool = d["hard_neg_idx"]
    sel_hard = rng.choice(hard_pool, size=n_hard, replace=len(hard_pool) < n_hard)
    sel_unif = rng.choice(neg_idx, size=n_unif, replace=len(neg_idx) < n_unif)

    sel = np.concatenate([sel_p, sel_fm, sel_hard, sel_unif])
    return (
        d["ia"][sel],
        d["ib"][sel],
        d["scalars_raw"][sel],
        d["scalars_z"][sel],
        d["y"][sel],
        d["y_epi"][sel],
    )


def train_musl(
    track_bundles: dict[str, dict[str, Any]],
    pools: dict[str, dict[str, Any]],
    val_df: pl.DataFrame,
    val_pack: dict[str, dict[str, Any]],
    *,
    epochs: int = 18,
    steps_per_epoch: int = 120,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    min_para_pos_frac: float = 0.0,
    seed: int = 42,
    tag: str = "CV3",
) -> tuple[MuSL, float]:
    """Train MuSL with BCE + Huber (-epistasis) + pairwise ranking and early stopping on validation."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MuSL(dim=BRANCH_DIM, dropout=0.15).to(DEVICE)

    # Build balanced species schedule so headline species receive equal gradient weight
    sp_schedule: list[str] = []
    for sp in sorted(pools.keys()):
        weight = 4 if sp in HEADLINE_SPECIES else 1
        sp_schedule.extend([sp] * weight)

    total_steps = epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)
    pos_weight = torch.tensor(2.5, device=DEVICE)

    best_score = -1.0
    best_epi_w = 0.25
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stale_evals = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            sp = sp_schedule[int(rng.integers(0, len(sp_schedule)))]
            b = track_bundles[sp]
            ia_np, ib_np, sraw_np, sz_np, y_np, yepi_np = _sample_species_batch(
                pools[sp], batch_size=batch_size, rng=rng, min_para_pos_frac=min_para_pos_frac
            )
            ta = torch.from_numpy(ia_np)
            tb = torch.from_numpy(ib_np)
            traw = torch.from_numpy(sraw_np)
            tz = torch.from_numpy(sz_np)
            ty = torch.from_numpy(y_np)
            tepi = torch.from_numpy(yepi_np)

            g_nodes = model.gnn_branch.encode_nodes(b["x_esm_t"], b["ax_esm_t"], b["adj_gnn"])
            f_nodes = b["f_tab_t"]
            e_nodes = b["expr16_t"]

            sl_logit, epi_pred = model.forward_from_nodes(
                e_nodes[ta], e_nodes[tb], f_nodes[ta], f_nodes[tb], g_nodes[ta], g_nodes[tb], traw, tz
            )

            loss_bce = F.binary_cross_entropy_with_logits(sl_logit, ty, pos_weight=pos_weight)
            loss_huber = F.huber_loss(epi_pred, tepi, delta=1.0)

            pos_s = sl_logit[ty == 1]
            neg_s = sl_logit[ty == 0]
            if len(pos_s) > 0 and len(neg_s) > 0:
                loss_rank = F.softplus(-(pos_s.unsqueeze(1) - neg_s.unsqueeze(0))).mean()
            else:
                loss_rank = torch.tensor(0.0)

            loss = loss_bce + 0.30 * loss_huber + 0.25 * loss_rank
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if epoch % 2 == 0 or epoch == epochs:
            _, val_logits, val_epis = predict_pack(model, track_bundles, val_pack, len(val_df), epi_weight=0.25)
            # Tune scalar blend weight of auxiliary -epistasis head strictly on validation
            best_ep_alpha = 0.20
            best_ep_res = None
            best_ep_comp = -1.0
            for alpha in (0.0, 0.15, 0.25, 0.40):
                cand = val_logits + alpha * val_epis
                res = _evaluate_arbitrary_df(val_df, cand)
                hl = res["headline"]
                np_term = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
                comp = 0.45 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.20 * np_term
                if comp > best_ep_comp:
                    best_ep_comp = comp
                    best_ep_alpha = alpha
                    best_ep_res = res

            assert best_ep_res is not None
            hl = best_ep_res["headline"]
            print(
                f"  [{tag} Epoch {epoch:2d}/{epochs}] loss={ep_loss / steps_per_epoch:.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
                f"NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x "
                f"rho={hl['spearman']:.4f} (alpha={best_ep_alpha:.2f})"
            )
            if best_ep_comp > best_score:
                best_score = best_ep_comp
                best_epi_w = best_ep_alpha
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale_evals = 0
            else:
                stale_evals += 1
                if stale_evals >= 4 and epoch >= 12:
                    print(f"  [{tag}] Early stopping triggered at epoch {epoch}.")
                    break

    model.load_state_dict(best_state)
    print(f"[{tag}] Training finished in {time.perf_counter() - t0:.1f}s (best val composite={best_score:.4f}, alpha={best_epi_w:.2f})")
    return model, best_epi_w


def _evaluate_arbitrary_df(df: pl.DataFrame, pred_arr: np.ndarray) -> dict[str, Any]:
    """Evaluate predictions on either a standard SLB 1 split or a custom family-disjoint validation subset."""
    from sl.eval import _eval_screen, _weighted_avg

    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    by_species: dict[str, list[dict[str, float]]] = {}
    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(y_all[idx], pred_arr[idx], epi_all[idx], fa_all[idx], fb_all[idx], para_all[idx])
        if res is not None:
            by_species.setdefault(sp, []).append(res)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    species_summary: dict[str, dict[str, float]] = {}
    for sp, s_list in sorted(by_species.items()):
        species_summary[sp] = {m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics}

    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    if not present_hl:
        present_hl = list(species_summary.keys())
    headline = {m: float(np.nanmean([species_summary[sp][m] for sp in present_hl])) for m in metrics}
    return {"headline": headline, "species": species_summary}


def split_xspecies_cv3_val(xtr_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create a strict homology-family-disjoint CV3 validation split inside `xspecies_train` (zero human pairs!)."""
    fams = pl.concat(
        [
            xtr_df.select(["species", pl.col("fam_a").alias("fam")]),
            xtr_df.select(["species", pl.col("fam_b").alias("fam")]),
        ]
    ).unique()

    is_val_fam: dict[tuple[str, str], bool] = {}
    for sp, fam in zip(fams["species"].to_list(), fams["fam"].to_list()):
        h = int(hashlib.blake2b(f"musl_xs_val|{sp}|{fam}".encode(), digest_size=8).hexdigest(), 16) % 100
        is_val_fam[(sp, fam)] = h < 18

    sp_list = xtr_df["species"].to_list()
    fa_list = xtr_df["fam_a"].to_list()
    fb_list = xtr_df["fam_b"].to_list()
    va_mask = np.array([is_val_fam[(s, a)] and is_val_fam[(s, b)] for s, a, b in zip(sp_list, fa_list, fb_list)], dtype=bool)
    tr_mask = np.array([(not is_val_fam[(s, a)]) and (not is_val_fam[(s, b)]) for s, a, b in zip(sp_list, fa_list, fb_list)], dtype=bool)

    return xtr_df.filter(pl.Series(tr_mask)), xtr_df.filter(pl.Series(va_mask))


@torch.no_grad()
def verify_exact_symmetry(
    model: MuSL,
    track_bundles: dict[str, dict[str, Any]],
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    epi_weight: float,
) -> float:
    """Verify end-to-end pair symmetry `score(A, B) == score(B, A)` including feature extraction."""
    model.eval()
    rng = np.random.default_rng(123)
    max_diff = 0.0
    for sp in HEADLINE_SPECIES:
        if sp not in track_bundles:
            continue
        b = track_bundles[sp]
        n_g = b["n_genes"]
        ia = rng.integers(0, n_g, size=512)
        ib = rng.integers(0, n_g, size=512)
        valid = ia != ib
        ia, ib = ia[valid], ib[valid]

        s_ab = compute_pair_scalars(b, ia, ib)
        s_ba = compute_pair_scalars(b, ib, ia)
        z_ab = np.clip((s_ab - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)
        z_ba = np.clip((s_ba - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)

        g_nodes = model.gnn_branch.encode_nodes(b["x_esm_t"], b["ax_esm_t"], b["adj_gnn"])
        f_nodes = b["f_tab_t"]
        e_nodes = b["expr16_t"]

        ta, tb = torch.from_numpy(ia), torch.from_numpy(ib)
        lab, eab = model.forward_from_nodes(
            e_nodes[ta], e_nodes[tb], f_nodes[ta], f_nodes[tb], g_nodes[ta], g_nodes[tb], torch.from_numpy(s_ab), torch.from_numpy(z_ab)
        )
        lba, eba = model.forward_from_nodes(
            e_nodes[tb], e_nodes[ta], f_nodes[tb], f_nodes[ta], g_nodes[tb], g_nodes[ta], torch.from_numpy(s_ba), torch.from_numpy(z_ba)
        )
        p_ab = (lab + epi_weight * eab).numpy()
        p_ba = (lba + epi_weight * eba).numpy()
        diff = float(np.max(np.abs(p_ab - p_ba)))
        max_diff = max(max_diff, diff)

    assert max_diff < 1e-5, f"Symmetry check failed: max |score(A,B) - score(B,A)| = {max_diff}"
    return max_diff


def _print_summary(title: str, res: dict[str, Any]) -> None:
    hl = res["headline"]
    print(
        f"\n=== {title} ===\n"
        f"  HEADLINE  AUROC={hl['auroc']:.4f}  MF-AUROC={hl['mf_auroc']:.4f}  "
        f"NonPara={hl['nonpara_auroc']:.4f}  Lift@1%={hl['lift_1pct']:.2f}x  Spearman={hl['spearman']:.4f}"
    )
    for sp, d in res["species"].items():
        print(
            f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF-AUROC={d['mf_auroc']:.4f}  "
            f"NonPara={d['nonpara_auroc']:.4f}  Lift@1%={d['lift_1pct']:.2f}x  "
            f"Spearman={d['spearman']:.4f}  (pos={d['pos']:,d}, screens={d['n_screens']})"
        )


def run_musl() -> None:
    t_start = time.perf_counter()
    print("=== MuSL (2025/2026) on SLB 1 (CPU-Only, 8 Threads) ===")

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")

    raw_bundles = load_all_species_raw([tr_df, va_df, te_df, xtr_df, xte_df])

    # =========================================================================
    # TRACK 1: SLB 1 Strict CV3
    # =========================================================================
    print("\n--- [Track 1] SLB 1 Strict CV3 ---")
    cv3_bundles = build_track_views(raw_bundles, tr_df, seed=42)
    cv3_pools, cv3_mean, cv3_std = prepare_training_pools(tr_df, cv3_bundles, max_neg_per_species=160_000, seed=42)
    va_pack = precompute_eval_pack(va_df, cv3_bundles, cv3_mean, cv3_std)
    te_pack = precompute_eval_pack(te_df, cv3_bundles, cv3_mean, cv3_std)

    # 2-seed ensemble for crisp variance reduction within the CPU runtime budget
    cv3_val_preds: list[np.ndarray] = []
    cv3_test_preds: list[np.ndarray] = []
    sym_diffs: list[float] = []
    for seed in (42, 43):
        m_cv3, epi_w = train_musl(
            cv3_bundles,
            cv3_pools,
            va_df,
            va_pack,
            epochs=16,
            steps_per_epoch=120,
            batch_size=1024,
            lr=1.5e-3,
            min_para_pos_frac=0.20,
            seed=seed,
            tag=f"CV3-s{seed}",
        )
        sym_diffs.append(verify_exact_symmetry(m_cv3, cv3_bundles, cv3_mean, cv3_std, epi_w))
        vp, _, _ = predict_pack(m_cv3, cv3_bundles, va_pack, len(va_df), epi_weight=epi_w)
        tp, _, _ = predict_pack(m_cv3, cv3_bundles, te_pack, len(te_df), epi_weight=epi_w)
        # Standardize per seed before averaging
        vp_z = (vp - vp.mean()) / max(float(vp.std()), 1e-6)
        tp_z = (tp - tp.mean()) / max(float(tp.std()), 1e-6)
        cv3_val_preds.append(vp_z)
        cv3_test_preds.append(tp_z)

    cv3_val_pred = np.mean(cv3_val_preds, axis=0)
    cv3_test_pred = np.mean(cv3_test_preds, axis=0)
    assert len(cv3_test_pred) == len(te_df) and np.isfinite(cv3_test_pred).all(), "NaN/Inf in CV3 test predictions!"

    cv3_val_res = evaluate(cv3_val_pred, split="val")
    cv3_test_res = evaluate(cv3_test_pred, split="test", boot=100, seed=0)
    _print_summary("MuSL SLB 1 Strict-CV3 VAL", cv3_val_res)
    _print_summary("MuSL SLB 1 Strict-CV3 TEST", cv3_test_res)
    print(f"  Max symmetry |score(A,B) - score(B,A)| = {max(sym_diffs):.2e}")

    cv3_path = save_result(
        "musl",
        cv3_test_res,
        family="Tri-Branch CNN+GNN+MLP",
        year="2026",
        paper="MuSL (2025/2026)",
        notes=(
            "Tri-branch architecture on SLB 1 strict CV3: (1) 2D-CNN on symmetric 16x16 joint expression maps, "
            "(2) Tabular GO/domain/complex/interactome MLP, (3) 2-layer ESM-2 3B inductive GraphSAGE over "
            "combined PPI+STRING, fused via gated multi-head cross-branch attention (2 seeds, CPU)."
        ),
        track="cv3",
    )
    print(f"Saved -> {cv3_path}")

    # =========================================================================
    # TRACK 2: SLB 1 Cross-Species Zero-Shot Human (`xspecies`)
    # =========================================================================
    print("\n--- [Track 2] SLB 1 Cross-Species Zero-Shot Human ---")
    assert "human" not in xtr_df["species"].unique().to_list(), "Unexpected human rows in xspecies_train!"
    xtr_fit, xtr_val = split_xspecies_cv3_val(xtr_df)
    print(
        f"  xspecies family-disjoint split: fit={len(xtr_fit):,d} (pos={int(xtr_fit['label'].sum()):,d}), "
        f"val={len(xtr_val):,d} (pos={int(xtr_val['label'].sum()):,d})"
    )

    # Fit ESM-2 3B SVD and scalers strictly on non-human `xtr_fit`!
    xs_bundles = build_track_views(raw_bundles, xtr_fit, seed=101)
    xs_pools, xs_mean, xs_std = prepare_training_pools(xtr_fit, xs_bundles, max_neg_per_species=160_000, seed=101)
    xs_val_pack = precompute_eval_pack(xtr_val, xs_bundles, xs_mean, xs_std)
    xs_test_pack = precompute_eval_pack(xte_df, xs_bundles, xs_mean, xs_std)

    xs_test_preds: list[np.ndarray] = []
    xs_sym_diffs: list[float] = []
    for seed in (101, 102):
        m_xs, xs_epi_w = train_musl(
            xs_bundles,
            xs_pools,
            xtr_val,
            xs_val_pack,
            epochs=16,
            steps_per_epoch=120,
            batch_size=1024,
            lr=1.5e-3,
            min_para_pos_frac=0.20,
            seed=seed,
            tag=f"XSpecies-s{seed}",
        )
        xs_sym_diffs.append(verify_exact_symmetry(m_xs, xs_bundles, xs_mean, xs_std, xs_epi_w))
        xtp, _, _ = predict_pack(m_xs, xs_bundles, xs_test_pack, len(xte_df), epi_weight=xs_epi_w)
        xtp_z = (xtp - xtp.mean()) / max(float(xtp.std()), 1e-6)
        xs_test_preds.append(xtp_z)

    xs_test_pred = np.mean(xs_test_preds, axis=0)
    assert len(xs_test_pred) == len(xte_df) and np.isfinite(xs_test_pred).all(), "NaN/Inf in xspecies_test predictions!"

    xs_test_res = evaluate(xs_test_pred, split="xspecies_test", boot=100, seed=0)
    _print_summary("MuSL SLB 1 Cross-Species Zero-Shot Human TEST", xs_test_res)
    print(f"  Max symmetry |score(A,B) - score(B,A)| = {max(xs_sym_diffs):.2e}")

    xs_path = save_result(
        "musl",
        xs_test_res,
        family="Tri-Branch CNN+GNN+MLP",
        year="2026",
        paper="MuSL (2025/2026)",
        notes=(
            "Zero-shot human prediction on SLB 1: trained strictly on non-human SL pairs using species-aligned "
            "ESM-2 3B 64d inductive GraphSAGE + GO/domain SVD + normalized 16x16 expression CNN + gated cross-attention (2 seeds, CPU)."
        ),
        track="xspecies",
    )
    print(f"Saved -> {xs_path}")
    print(f"\nTotal MuSL wall time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    run_musl()
