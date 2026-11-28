"""KR4SL (Bioinformatics / ISMB): Heterogeneous Knowledge Graph Reasoning for SLB 1.

Inductive adaptation of KR4SL evaluated on SLB 1 strict-CV3 and cross-species zero-shot tracks:
  1. Heterogeneous 5-Relation Biological KG per species (strictly SL-free external priors):
       - R1: Physical protein-protein interactions (PPI)
       - R2: Functional associations (STRING)
       - R3: Sequence paralogy / homology (Ensembl paralogs + DIAMOND)
       - R4: Inverse-size weighted Co-Complex / Co-Pathway graph (Complexes + Reactome + KEGG)
       - R5: Inverse-frequency Information-Content (IC) weighted GO co-annotation neighborhood
  2. 2-Hop Inductive Attentive Relational Message Passing:
       - Initializes gene nodes from shared-basis ESM-C 6B (64d) + GO SVD (32d, zero-masked on
         cross-species zero-shot) + Domain SVD (32d, zero-masked on cross-species zero-shot) +
         species-calibrated KG degree & GO-IC structural profile (16d).
       - Propagates 1-hop (R1..R5) and 2-hop (R1..R5 + explicit Paralog-PPI & Complex-PPI)
         sparse normalized KG neighborhoods and applies 2 layers of learned relation-specific
         linear transforms, node-conditional sigmoid relation gating, 4-head relational attention,
         and Pre-LN residual GELU updates yielding (h^(0), h^(1), h^(2)).
  3. Explicit 1-Hop & 2-Hop Meta-Path Reasoning Features:
       - 1-hop: direct PPI, STRING, Ensembl paralog, DIAMOND identity, shared complex & IC Jaccard,
         shared Reactome/KEGG pathway & IC Jaccard, InterPro/Pfam domain Jaccard, exact GO IC
         Jaccard, GO IC mean specificity, GO overlap, and R5 GO-KNN weight.
       - 2-hop KG compositions (sparse CSR products `(A_r1 @ A_r2).tocsr()`, strictly symmetrized):
         PPI-PPI, PPI-STRING, STRING-STRING, Paralog-PPI (paralog of physical partner),
         Paralog-STRING, Complex-PPI, and GO-2hop, plus orthogonal-invariant cosines.
  4. Relational Pair Scorer:
       - Combines symmetric [u_a + u_b, |u_a - u_b|, u_a * u_b] across hops (0, 1, 2), symmetric
         cross-hop Hadamard interactions, and gated explicit meta-path representations into a
         Residual MLP predicting SL logit (BCE + fitness-matched & non-paralog ranking) and
         auxiliary continuous -epistasis (Huber).
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any

# Enforce CPU-only execution and 6-thread cap before numerical / torch imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

import numpy as np
import polars as pl
import scipy.sparse as sp_sparse
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.data import HEADLINE_SPECIES, load_families, load_split
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

torch.set_num_threads(6)
DEVICE = torch.device("cpu")

ESM_DIM = 64
GO_DIM = 32
DOM_DIM = 32
STRUCT_DIM = 16
NODE_IN_DIM = ESM_DIM + GO_DIM + DOM_DIM + STRUCT_DIM  # 144
HID_DIM = 64
HOP_PROJ_DIM = 48
NUM_RELATIONS = 5
NUM_HOP2_CHANNELS = 7  # R1..R5 over aggregated 1-hop + Paralog->PPI + Complex->PPI
METAPATH_DIM = 36


# ---------------------------------------------------------------------------
# 1. Sparse Matrix, Lookup, and Leak-Free Feature Utilities
# ---------------------------------------------------------------------------


def _unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize non-zero rows and return (normalized_mat, has_row_mask)."""
    mat = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if mat.ndim != 2 or mat.shape[1] == 0:
        n = mat.shape[0] if mat.ndim >= 1 else 0
        return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    has = norms[:, 0] > 1e-6
    out = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _pad_or_trunc_unit(mat: np.ndarray, target_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Consistently slice or zero-pad per-species SVD embeddings to `target_dim` and L2-normalize."""
    n = mat.shape[0]
    if mat.ndim != 2 or mat.shape[1] == 0:
        return np.zeros((n, target_dim), dtype=np.float32), np.zeros(n, dtype=bool)
    if mat.shape[1] >= target_dim:
        sliced = mat[:, :target_dim]
    else:
        sliced = np.pad(mat, ((0, 0), (0, target_dim - mat.shape[1])), mode="constant")
    return _unit_rows(sliced)


def _cap_csr_symmetric(w_csr: sp_sparse.csr_matrix, max_deg: int) -> sp_sparse.csr_matrix:
    """Prune high-degree hub hairballs to top-`max_deg` neighbors per node and symmetrize."""
    w_csr = w_csr.tocsr()
    indptr = w_csr.indptr
    deg = indptr[1:] - indptr[:-1]
    heavy = np.flatnonzero(deg > max_deg)
    if len(heavy) == 0:
        return w_csr
    keep = np.ones(len(w_csr.data), dtype=bool)
    data = w_csr.data
    for u in heavy:
        s, e = int(indptr[u]), int(indptr[u + 1])
        keep[s:e] = False
        top_local = np.argpartition(-data[s:e], max_deg)[:max_deg]
        keep[s + top_local] = True
    row_idx = np.repeat(np.arange(w_csr.shape[0], dtype=np.int32), deg)[keep]
    col_idx = w_csr.indices[keep]
    val_keep = data[keep]
    directed = sp_sparse.csr_matrix((val_keep, (row_idx, col_idx)), shape=w_csr.shape, dtype=np.float32)
    return directed.maximum(directed.T).tocsr()


def _normalize_sym_and_rowl2(
    w_csr: sp_sparse.csr_matrix,
) -> tuple[sp_sparse.csr_matrix, sp_sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Return (D^{-1/2} W D^{-1/2} CSR, row-L2-normalized CSR, binary_deg, weighted_deg)."""
    w_csr = w_csr.tocsr()
    n = w_csr.shape[0]
    if w_csr.nnz == 0:
        empty = sp_sparse.csr_matrix((n, n), dtype=np.float32)
        z = np.zeros(n, dtype=np.float32)
        return empty, empty, z, z

    bin_deg = np.diff(w_csr.indptr).astype(np.float32)
    w_deg = np.asarray(w_csr.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(w_deg > 1e-12, 1.0 / np.sqrt(np.maximum(w_deg, 1e-12)), 0.0).astype(np.float32)
    d_inv_sqrt = sp_sparse.diags(inv_sqrt).tocsr()
    a_sym = (d_inv_sqrt @ w_csr @ d_inv_sqrt).tocsr()

    row_sq = np.asarray(w_csr.multiply(w_csr).sum(axis=1)).ravel()
    inv_l2 = np.where(row_sq > 1e-12, 1.0 / np.sqrt(np.maximum(row_sq, 1e-12)), 0.0).astype(np.float32)
    l2_csr = (sp_sparse.diags(inv_l2).tocsr() @ w_csr).tocsr()
    return a_sym, l2_csr, bin_deg, w_deg


def _edges_to_lookup_and_csr(
    n_genes: int,
    g2i: dict[str, int],
    edges: dict[tuple[str, str], float],
) -> tuple[np.ndarray, np.ndarray, sp_sparse.csr_matrix]:
    """Convert undirected canonical edge dict into sorted int64 lookup arrays + symmetric CSR."""
    if not edges:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32),
        )

    m_est = len(edges)
    keys = np.empty(m_est, dtype=np.int64)
    vals = np.empty(m_est, dtype=np.float32)
    rows = np.empty(2 * m_est, dtype=np.int32)
    cols = np.empty(2 * m_est, dtype=np.int32)
    sym_w = np.empty(2 * m_est, dtype=np.float32)

    cnt = 0
    for (ga, gb), w in edges.items():
        if w <= 0.0:
            continue
        ia = g2i.get(ga)
        if ia is None:
            continue
        ib = g2i.get(gb)
        if ib is None or ia == ib:
            continue
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        fw = float(min(max(w, 0.0), 1.0))
        keys[cnt] = np.int64(lo) * np.int64(n_genes) + np.int64(hi)
        vals[cnt] = fw
        j = 2 * cnt
        rows[j] = lo
        cols[j] = hi
        sym_w[j] = fw
        rows[j + 1] = hi
        cols[j + 1] = lo
        sym_w[j + 1] = fw
        cnt += 1

    if cnt == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32),
        )

    keys = keys[:cnt]
    vals = vals[:cnt]
    order = np.argsort(keys)
    keys = keys[order]
    vals = vals[order]

    w_csr = sp_sparse.csr_matrix(
        (sym_w[: 2 * cnt], (rows[: 2 * cnt], cols[: 2 * cnt])),
        shape=(n_genes, n_genes),
        dtype=np.float32,
    )
    return keys, vals, w_csr


def _lookup_sorted_edges(keys_sorted: np.ndarray, vals_sorted: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    """Vectorized exact O(B log E) lookup of canonical undirected pair keys."""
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


def _build_weighted_set_csr(
    genes: list[str],
    gene_sets: dict[str, set[str]],
    weight_mode: str = "ic",
) -> tuple[sp_sparse.csr_matrix, sp_sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build (binary CSR, term-weighted CSR, gene_cnt, gene_weight_sum, term_df) for gene sets."""
    n_genes = len(genes)
    term_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    n_annotated = 0

    for gi, g in enumerate(genes):
        terms = gene_sets.get(g)
        if not terms:
            continue
        n_annotated += 1
        for t in terms:
            ti = term_to_idx.get(t)
            if ti is None:
                ti = len(term_to_idx)
                term_to_idx[t] = ti
            rows.append(gi)
            cols.append(ti)

    if not rows:
        empty = sp_sparse.csr_matrix((n_genes, 1), dtype=np.float32)
        z = np.zeros(n_genes, dtype=np.float32)
        return empty, empty, z, z, np.zeros(1, dtype=np.float32)

    n_terms = len(term_to_idx)
    ones = np.ones(len(rows), dtype=np.float32)
    b_csr = sp_sparse.csr_matrix((ones, (rows, cols)), shape=(n_genes, n_terms), dtype=np.float32)
    df = np.asarray(b_csr.sum(axis=0)).ravel().astype(np.float32)

    if weight_mode == "ic":
        w_term = np.log((float(max(n_annotated, 1)) + 1.0) / (df + 1.0)).astype(np.float32)
        w_term = np.maximum(w_term, 0.05)
    else:
        w_term = (1.0 / np.log2(df + 1.5)).astype(np.float32)

    w_csr = (b_csr @ sp_sparse.diags(w_term).tocsr()).tocsr()
    g_cnt = np.asarray(b_csr.sum(axis=1)).ravel().astype(np.float32)
    g_wsum = np.asarray(w_csr.sum(axis=1)).ravel().astype(np.float32)
    return b_csr, w_csr, g_cnt, g_wsum, df


def _build_bipartite_projected_kg(
    b_csr: sp_sparse.csr_matrix,
    df: np.ndarray,
    max_term_size: int = 120,
    scale_factor: float = 1.0,
    max_deg: int = 64,
) -> sp_sparse.csr_matrix:
    """Project gene-term incidence CSR onto a symmetric gene-gene KG over informative terms."""
    n_genes = b_csr.shape[0]
    if b_csr.nnz == 0:
        return sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32)

    keep_t = np.flatnonzero((df >= 2.0) & (df <= float(max_term_size)))
    if len(keep_t) == 0:
        return sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32)

    sub_b = b_csr[:, keep_t].tocsr()
    sub_df = df[keep_t]
    w_proj = (scale_factor / np.maximum(sub_df - 1.0, 1.0)).astype(np.float32)
    m_half = (sub_b @ sp_sparse.diags(np.sqrt(w_proj)).tocsr()).tocsr()
    w_raw = (m_half @ m_half.T).tocsr()
    w_raw.setdiag(0.0)
    w_raw.eliminate_zeros()
    if w_raw.nnz == 0:
        return w_raw
    w_raw.data = (1.0 - np.exp(-2.0 * w_raw.data)).astype(np.float32)
    return _cap_csr_symmetric(w_raw, max_deg=max_deg)


def _scale_proteome_log_stat(vals: np.ndarray) -> np.ndarray:
    """Dimensionless species-calibrated log1p scaling (100% unsupervised proteome-only)."""
    lv = np.log1p(np.maximum(vals, 0.0)).astype(np.float32)
    pos = lv[lv > 0]
    denom = float(np.percentile(pos, 95.0)) if len(pos) >= 10 else 1.0
    denom = max(denom, 0.25)
    return np.clip(lv / denom, 0.0, 2.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Heterogeneous 5-Relation Biological KG & Feature Builder
# ---------------------------------------------------------------------------


def _collect_strict_holdout_genes(splits_holdout: list[pl.DataFrame]) -> dict[str, set[str]]:
    """Collect all CV3 `val` and `test` genes per species so zero holdout genes enter SVD fitting."""
    fam_df = load_families()
    holdout: dict[str, set[str]] = {}
    val_test_fams = fam_df.filter(pl.col("split").is_in(["val", "test"]))
    for sp in val_test_fams["species"].unique().to_list():
        sub = val_test_fams.filter(pl.col("species") == sp)
        holdout.setdefault(sp, set()).update(sub["gene"].to_list())
    for df in splits_holdout:
        for sp in df["species"].unique().to_list():
            sub = df.filter(pl.col("species") == sp)
            s = holdout.setdefault(sp, set())
            s.update(sub["gene_a"].to_list())
            s.update(sub["gene_b"].to_list())
    return holdout


def load_species_kg_bundles(
    all_splits: list[pl.DataFrame],
    holdout_splits: list[pl.DataFrame],
) -> dict[str, dict[str, Any]]:
    """Build 5-relation biological KGs, explicit 2-hop CSR products, and shared-SVD ESM-C 6B."""
    t0 = time.perf_counter()
    species_genes: dict[str, set[str]] = {}
    for df in all_splits:
        for sp in df["species"].unique().to_list():
            sub = df.filter(pl.col("species") == sp)
            s = species_genes.setdefault(sp, set())
            s.update(sub["gene_a"].to_list())
            s.update(sub["gene_b"].to_list())

    for sp in HEADLINE_SPECIES:
        species_genes.setdefault(sp, set())

    holdout_by_sp = _collect_strict_holdout_genes(holdout_splits)

    # Step 1: Single-pass embedding load per species (`esmc_6b` for headline + xspecies species)
    raw_per_sp: dict[str, dict[str, Any]] = {}
    for sp in sorted(species_genes.keys()):
        sp_views = ["esmc_6b", "go_svd", "domain_svd"] if sp in HEADLINE_SPECIES else ["go_svd", "domain_svd"]
        feat_genes, raw_embs = load_gene_embeddings(
            sp,
            sp_views,
            genes=None,
            pca_dim=None,
        )
        genes = sorted(species_genes[sp] | set(feat_genes))
        g2i = {g: i for i, g in enumerate(genes)}
        n_genes = len(genes)
        src_idx = np.array([g2i[g] for g in feat_genes], dtype=np.int64)

        def _align_view(name: str, fallback_dim: int) -> np.ndarray:
            m = raw_embs.get(name)
            if m is None or m.ndim != 2 or m.shape[1] == 0:
                return np.zeros((n_genes, fallback_dim), dtype=np.float32)
            out = np.zeros((n_genes, m.shape[1]), dtype=np.float32)
            if len(src_idx) > 0:
                out[src_idx] = m
            return out

        esm_raw, has_esm = _unit_rows(_align_view("esmc_6b", 1))
        go_full, has_go_svd = _unit_rows(_align_view("go_svd", GO_DIM))
        go32, _ = _pad_or_trunc_unit(go_full, GO_DIM)
        dom_full, has_dom_svd = _unit_rows(_align_view("domain_svd", DOM_DIM))
        dom32, _ = _pad_or_trunc_unit(dom_full, DOM_DIM)

        raw_per_sp[sp] = {
            "genes": genes,
            "g2i": g2i,
            "n_genes": n_genes,
            "esm_raw": esm_raw,
            "has_esm": has_esm,
            "go_full": go_full,
            "go32": go32,
            "has_go_svd": has_go_svd,
            "dom_full": dom_full,
            "dom32": dom32,
            "has_dom_svd": has_dom_svd,
        }

    # Step 2: Fit ONE shared TruncatedSVD(n_components=64, random_state=0) on stacked non-holdout
    # ("human", "scer", "spom") raw `esmc_6b` embeddings, then project every species!
    rng_svd = np.random.default_rng(0)
    esm_dim_raw = max(raw_per_sp[sp]["esm_raw"].shape[1] for sp in HEADLINE_SPECIES)
    svd_blocks: list[np.ndarray] = []
    for sp in HEADLINE_SPECIES:
        d = raw_per_sp[sp]
        if d["esm_raw"].shape[1] != esm_dim_raw:
            continue
        ho = holdout_by_sp.get(sp, set())
        non_ho_mask = np.array([g not in ho for g in d["genes"]], dtype=bool) & d["has_esm"]
        assert not any(d["genes"][idx] in ho for idx in np.flatnonzero(non_ho_mask))
        valid_idx = np.flatnonzero(non_ho_mask)
        take = valid_idx if len(valid_idx) <= 6000 else rng_svd.choice(valid_idx, size=6000, replace=False)
        svd_blocks.append(d["esm_raw"][take])

    shared_esm_svd = TruncatedSVD(n_components=ESM_DIM, random_state=0)
    shared_esm_svd.fit(np.vstack(svd_blocks))

    # Step 3: Build 5-relation biological KGs and explicit sparse CSR 2-hop products per species
    bundles: dict[str, dict[str, Any]] = {}
    for sp, d in raw_per_sp.items():
        genes = d["genes"]
        g2i = d["g2i"]
        n_genes = d["n_genes"]

        if d["esm_raw"].shape[1] == esm_dim_raw and np.any(d["has_esm"]):
            esm64 = shared_esm_svd.transform(d["esm_raw"]).astype(np.float32)
            esm64, _ = _unit_rows(esm64)
            esm64[~d["has_esm"]] = 0.0
        else:
            esm64 = np.zeros((n_genes, ESM_DIM), dtype=np.float32)

        ppi_edges = load_pair_edges(sp, "ppi")
        str_edges = load_pair_edges(sp, "string")
        para_edges = load_pair_edges(sp, "paralog")
        diam_edges = load_pair_edges(sp, "diamond")

        hom_edges: dict[tuple[str, str], float] = dict(para_edges)
        for k, v in diam_edges.items():
            if v > hom_edges.get(k, 0.0):
                hom_edges[k] = v

        ppi_k, ppi_v, w_r1_full = _edges_to_lookup_and_csr(n_genes, g2i, ppi_edges)
        str_k, str_v, w_r2_full = _edges_to_lookup_and_csr(n_genes, g2i, str_edges)
        para_k, para_v, _ = _edges_to_lookup_and_csr(n_genes, g2i, para_edges)
        diam_k, diam_v, _ = _edges_to_lookup_and_csr(n_genes, g2i, diam_edges)
        hom_k, hom_v, w_r3_full = _edges_to_lookup_and_csr(n_genes, g2i, hom_edges)

        go_sets = load_gene_sets(sp, "go")
        cx_sets = load_gene_sets(sp, "complexes")
        re_sets = load_gene_sets(sp, "reactome")
        ke_sets = load_gene_sets(sp, "kegg")
        ip_sets = load_gene_sets(sp, "interpro")
        pf_sets = load_gene_sets(sp, "pfam")

        pw_sets: dict[str, set[str]] = {}
        for g, ts in re_sets.items():
            pw_sets.setdefault(g, set()).update(f"re:{t}" for t in ts)
        for g, ts in ke_sets.items():
            pw_sets.setdefault(g, set()).update(f"ke:{t}" for t in ts)

        dom_sets: dict[str, set[str]] = {}
        for g, ts in ip_sets.items():
            dom_sets.setdefault(g, set()).update(f"ip:{t}" for t in ts)
        for g, ts in pf_sets.items():
            dom_sets.setdefault(g, set()).update(f"pf:{t}" for t in ts)

        go_bin, go_ic, go_cnt, go_ic_sum, go_df = _build_weighted_set_csr(genes, go_sets, weight_mode="ic")
        cx_bin, cx_w, cx_cnt, cx_wsum, cx_df = _build_weighted_set_csr(genes, cx_sets, weight_mode="inv_log")
        pw_bin, pw_w, pw_cnt, pw_wsum, pw_df = _build_weighted_set_csr(genes, pw_sets, weight_mode="inv_log")
        dm_bin, dm_w, _, dm_wsum, _ = _build_weighted_set_csr(genes, dom_sets, weight_mode="inv_log")

        # R4: Co-Complex + Co-Pathway KG
        w_cx_kg = _build_bipartite_projected_kg(cx_bin, cx_df, max_term_size=100, scale_factor=2.5, max_deg=64)
        w_pw_kg = _build_bipartite_projected_kg(pw_bin, pw_df, max_term_size=120, scale_factor=1.2, max_deg=48)
        w_r4_full = _cap_csr_symmetric(w_cx_kg.maximum(w_pw_kg).tocsr(), max_deg=64)

        # R5: Inverse-frequency Information-Content GO co-annotation neighborhood KG
        w_r5_full = _build_bipartite_projected_kg(go_bin, go_df, max_term_size=100, scale_factor=2.0, max_deg=48)
        if w_r5_full.nnz > 0:
            r5_coo = sp_sparse.triu(w_r5_full, k=1).tocoo()
            r5_keys = r5_coo.row.astype(np.int64) * np.int64(n_genes) + r5_coo.col.astype(np.int64)
            r5_ord = np.argsort(r5_keys)
            r5_k_arr = r5_keys[r5_ord]
            r5_v_arr = r5_coo.data.astype(np.float32)[r5_ord]
        else:
            r5_k_arr = np.empty(0, dtype=np.int64)
            r5_v_arr = np.empty(0, dtype=np.float32)

        # Capped 5-relation operators (top-64 symmetric neighbors -> clean hub suppression & fast CSR products)
        w_r1 = _cap_csr_symmetric(w_r1_full, max_deg=64)
        w_r2 = _cap_csr_symmetric(w_r2_full, max_deg=64)
        w_r3 = _cap_csr_symmetric(w_r3_full, max_deg=64)
        w_r4 = w_r4_full
        w_r5 = w_r5_full

        r1_sym, r1_l2, r1_bdeg, r1_wdeg = _normalize_sym_and_rowl2(w_r1)
        r2_sym, r2_l2, r2_bdeg, r2_wdeg = _normalize_sym_and_rowl2(w_r2)
        r3_sym, r3_l2, r3_bdeg, r3_wdeg = _normalize_sym_and_rowl2(w_r3)
        r4_sym, r4_l2, r4_bdeg, r4_wdeg = _normalize_sym_and_rowl2(w_r4)
        r5_sym, r5_l2, r5_bdeg, r5_wdeg = _normalize_sym_and_rowl2(w_r5)

        # Precompute explicit 2-hop sparse CSR products `(A_r1 @ A_r2).tocsr()` ONCE per species!
        mp_csrs = {
            "ppi_ppi_sym": (r1_sym @ r1_sym).tocsr(),
            "ppi_ppi_cos": (r1_l2 @ r1_l2.T).tocsr(),
            "ppi_str_sym": (r1_sym @ r2_sym).tocsr(),
            "ppi_str_cos": (r1_l2 @ r2_l2.T).tocsr(),
            "str_str_sym": (r2_sym @ r2_sym).tocsr(),
            "str_str_cos": (r2_l2 @ r2_l2.T).tocsr(),
            "para_ppi_l2": (r3_l2 @ r1_l2.T).tocsr(),
            "para_ppi_sym": (r3_sym @ r1_sym).tocsr(),
            "para_str_l2": (r3_l2 @ r2_l2.T).tocsr(),
            "cx_ppi_l2": (r4_l2 @ r1_l2.T).tocsr(),
            "cx_ppi_sym": (r4_sym @ r1_sym).tocsr(),
            "go_2hop_cos": (r5_l2 @ r5_l2.T).tocsr(),
        }

        rel_syms = [r1_sym, r2_sym, r3_sym, r4_sym, r5_sym]

        go_mean_ic = np.where(go_cnt > 0, go_ic_sum / np.maximum(go_cnt, 1.0), 0.0).astype(np.float32)
        struct16 = np.column_stack(
            [
                _scale_proteome_log_stat(r1_bdeg),
                _scale_proteome_log_stat(r1_wdeg),
                _scale_proteome_log_stat(r2_bdeg),
                _scale_proteome_log_stat(r2_wdeg),
                _scale_proteome_log_stat(r3_bdeg),
                _scale_proteome_log_stat(r3_wdeg),
                _scale_proteome_log_stat(r4_bdeg),
                _scale_proteome_log_stat(r4_wdeg),
                _scale_proteome_log_stat(r5_bdeg),
                _scale_proteome_log_stat(r5_wdeg),
                d["has_esm"].astype(np.float32),
                (go_cnt > 0).astype(np.float32),
                (cx_cnt > 0).astype(np.float32),
                (pw_cnt > 0).astype(np.float32),
                _scale_proteome_log_stat(go_ic_sum),
                np.clip(go_mean_ic / 6.0, 0.0, 2.0).astype(np.float32),
            ]
        ).astype(np.float32)

        bundles[sp] = {
            "species": sp,
            "genes": genes,
            "g2i": g2i,
            "n_genes": n_genes,
            "esm_raw": d["esm_raw"],
            "has_esm": d["has_esm"],
            "esm64": esm64,
            "go_full": d["go_full"],
            "go32": d["go32"],
            "has_go_svd": d["has_go_svd"],
            "dom_full": d["dom_full"],
            "dom32": d["dom32"],
            "has_dom_svd": d["has_dom_svd"],
            "struct16": struct16,
            "ppi_k": ppi_k,
            "ppi_v": ppi_v,
            "str_k": str_k,
            "str_v": str_v,
            "para_k": para_k,
            "para_v": para_v,
            "diam_k": diam_k,
            "diam_v": diam_v,
            "hom_k": hom_k,
            "hom_v": hom_v,
            "r5_k": r5_k_arr,
            "r5_v": r5_v_arr,
            "go_bin": go_bin,
            "go_ic": go_ic,
            "go_cnt": go_cnt,
            "go_ic_sum": go_ic_sum,
            "cx_bin": cx_bin,
            "cx_w": cx_w,
            "cx_wsum": cx_wsum,
            "pw_bin": pw_bin,
            "pw_w": pw_w,
            "pw_wsum": pw_wsum,
            "dm_bin": dm_bin,
            "dm_w": dm_w,
            "dm_wsum": dm_wsum,
            "mp_csrs": mp_csrs,
            "rel_syms": rel_syms,
            "ppi_deg_norm": struct16[:, 0],
            "str_deg_norm": struct16[:, 2],
        }

    print(
        f"[KR4SL] Built 5-relation biological KGs & 2-hop CSRs across {len(bundles)} species "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return bundles


def build_track_node_inputs(
    base_bundles: dict[str, dict[str, Any]],
    train_df: pl.DataFrame,
    *,
    mask_per_species_svd: bool,
) -> dict[str, dict[str, Any]]:
    """Build 0-hop, 1-hop (R1..R5), and 2-hop (7 relational channels) node feature tensors per species."""
    train_idx_by_sp: dict[str, np.ndarray] = {}
    for sp in sorted(train_df["species"].unique().to_list()):
        if sp not in base_bundles:
            continue
        sub = train_df.filter(pl.col("species") == sp)
        tr_genes = sorted(set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list()))
        g2i = base_bundles[sp]["g2i"]
        idx = np.array([g2i[g] for g in tr_genes if g in g2i], dtype=np.int64)
        if len(idx) > 0:
            train_idx_by_sp[sp] = idx

    ref_sp = (
        "human"
        if "human" in train_idx_by_sp
        else ("scer" if "scer" in train_idx_by_sp else next(iter(train_idx_by_sp)))
    )

    def _fit_procrustes(feat_key: str, mask_key: str) -> dict[str, np.ndarray]:
        aligned: dict[str, np.ndarray] = {}
        ref_b = base_bundles[ref_sp]
        r_idx = train_idx_by_sp[ref_sp]
        r_idx = r_idx[ref_b["has_esm"][r_idx] & ref_b[mask_key][r_idx]]
        c_ref = (ref_b["esm64"][r_idx].T @ ref_b[feat_key][r_idx]) / max(len(r_idx), 1)

        for sp, b in base_bundles.items():
            mat = b[feat_key].copy()
            if sp != ref_sp and sp in train_idx_by_sp and len(r_idx) >= 32:
                s_idx = train_idx_by_sp[sp]
                s_idx = s_idx[b["has_esm"][s_idx] & b[mask_key][s_idx]]
                if len(s_idx) >= 32:
                    c_sp = (b["esm64"][s_idx].T @ mat[s_idx]) / len(s_idx)
                    u_m, _, wt_m = np.linalg.svd(c_sp.T @ c_ref, full_matrices=False)
                    q_orth = (u_m @ wt_m).astype(np.float32)
                    mat = (mat @ q_orth).astype(np.float32)
            elif sp not in train_idx_by_sp:
                mat = np.zeros_like(mat)
            aligned[sp] = mat
        return aligned

    if mask_per_species_svd:
        go_by_sp = {sp: np.zeros((b["n_genes"], GO_DIM), dtype=np.float32) for sp, b in base_bundles.items()}
        dom_by_sp = {sp: np.zeros((b["n_genes"], DOM_DIM), dtype=np.float32) for sp, b in base_bundles.items()}
    else:
        go_by_sp = _fit_procrustes("go32", "has_go_svd")
        dom_by_sp = _fit_procrustes("dom32", "has_dom_svd")

    track_bundles: dict[str, dict[str, Any]] = {}
    for sp, b in base_bundles.items():
        n_g = b["n_genes"]
        x0 = np.concatenate(
            [b["esm64"], go_by_sp[sp], dom_by_sp[sp], b["struct16"]],
            axis=1,
        ).astype(np.float32)

        rel_syms: list[sp_sparse.csr_matrix] = b["rel_syms"]
        # 1-hop relation-specific sparse propagations: (A_tilde_r @ X^(0)) for r in R1..R5
        x1_list: list[np.ndarray] = []
        mask1_cols: list[np.ndarray] = []
        for r_csr in rel_syms:
            has_r = np.diff(r_csr.indptr) > 0
            mask1_cols.append(has_r)
            x1_list.append((r_csr @ x0).astype(np.float32) if r_csr.nnz > 0 else np.zeros_like(x0))

        x1 = np.stack(x1_list, axis=1)  # (N, 5, 144)
        mask1 = np.column_stack(mask1_cols)  # (N, 5) bool

        # Mean active 1-hop context across active relations
        active_cnt = np.maximum(mask1.sum(axis=1, keepdims=True), 1).astype(np.float32)
        x1_mean = x1.sum(axis=1) / active_cnt  # (N, 144)

        # 2-hop heterogeneous KG channels: R1..R5 over x1_mean + Paralog->PPI + Complex->PPI
        x2_list: list[np.ndarray] = []
        mask2_cols: list[np.ndarray] = []
        for r_csr in rel_syms:
            if r_csr.nnz > 0:
                p2 = (r_csr @ x1_mean).astype(np.float32)
                m2 = np.linalg.norm(p2, axis=1) > 1e-7
            else:
                p2 = np.zeros_like(x0)
                m2 = np.zeros(n_g, dtype=bool)
            x2_list.append(p2)
            mask2_cols.append(m2)

        # Channel 5: Paralog -> PPI (A_r3 @ A_r1 @ X^(0))
        x2_para_ppi = (rel_syms[2] @ x1_list[0]).astype(np.float32) if rel_syms[2].nnz > 0 else np.zeros_like(x0)
        x2_list.append(x2_para_ppi)
        mask2_cols.append(np.linalg.norm(x2_para_ppi, axis=1) > 1e-7)

        # Channel 6: Complex/Pathway -> PPI (A_r4 @ A_r1 @ X^(0))
        x2_cx_ppi = (rel_syms[3] @ x1_list[0]).astype(np.float32) if rel_syms[3].nnz > 0 else np.zeros_like(x0)
        x2_list.append(x2_cx_ppi)
        mask2_cols.append(np.linalg.norm(x2_cx_ppi, axis=1) > 1e-7)

        x2 = np.stack(x2_list, axis=1)  # (N, 7, 144)
        mask2 = np.column_stack(mask2_cols)  # (N, 7) bool

        track_bundles[sp] = {
            **b,
            "x0_t": torch.from_numpy(x0),
            "x1_t": torch.from_numpy(x1),
            "x2_t": torch.from_numpy(x2),
            "mask1_t": torch.from_numpy(mask1),
            "mask2_t": torch.from_numpy(mask2),
        }
    return track_bundles


# ---------------------------------------------------------------------------
# 3. Fast Strictly Symmetric 1-Hop & 2-Hop Meta-Path Feature Extraction
# ---------------------------------------------------------------------------


def _read_csr_sym_pairs(
    csr_mat: sp_sparse.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
    is_sym_op: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Read `(A_r1 @ A_r2)[ia, ib]` & `[ib, ia]` symmetrically with dense fast-path for compact yeast KGs."""
    m = len(ia)
    if csr_mat.nnz == 0 or m == 0:
        z = np.zeros(m, dtype=np.float32)
        return z, z

    n_g = csr_mat.shape[0]
    # For compact proteomes (e.g. scer ~6.5k, spom ~5.1k) with large screens (>80k pairs),
    # temporary dense lookup is O(1) per pair (<5ms for 1M pairs) vs repeated sparse binary searches.
    if n_g <= 8500 and m >= 60_000:
        arr = csr_mat.toarray()
        ab = arr[ia, ib].astype(np.float32, copy=False)
        if is_sym_op:
            # Symmetrize explicitly in float32 to eliminate any tiny numerical transpose rounding
            ba = arr[ib, ia].astype(np.float32, copy=False)
            sym = 0.5 * (ab + ba)
            return sym, sym
        ba = arr[ib, ia].astype(np.float32, copy=False)
        return 0.5 * (ab + ba), np.maximum(ab, ba)

    ab = np.asarray(csr_mat[ia, ib]).ravel().astype(np.float32)
    ba = np.asarray(csr_mat[ib, ia]).ravel().astype(np.float32)
    if is_sym_op:
        sym = 0.5 * (ab + ba)
        return sym, sym
    return 0.5 * (ab + ba), np.maximum(ab, ba)


def _set_inter_fast(
    w_csr: sp_sparse.csr_matrix,
    b_csr: sp_sparse.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk_size: int = 65536,
) -> np.ndarray:
    """Compute symmetric weighted set intersection `(w_csr[ia] * b_csr[ib]).sum(axis=1)` cleanly and fast."""
    m = len(ia)
    if m == 0 or w_csr.nnz == 0 or b_csr.nnz == 0:
        return np.zeros(m, dtype=np.float32)

    n_g = w_csr.shape[0]
    if n_g <= 8500 and m >= 80_000:
        prod_dense = (w_csr @ b_csr.T).toarray()
        # Symmetrize 0.5 * (P[a,b] + P[b,a]) for bit-for-bit commutativity
        return (0.5 * (prod_dense[ia, ib] + prod_dense[ib, ia])).astype(np.float32)

    out = np.empty(m, dtype=np.float32)
    for lo in range(0, m, chunk_size):
        hi = min(lo + chunk_size, m)
        ca, cb = ia[lo:hi], ib[lo:hi]
        ab = np.asarray(w_csr[ca].multiply(b_csr[cb]).sum(axis=1)).ravel().astype(np.float32)
        ba = np.asarray(w_csr[cb].multiply(b_csr[ca]).sum(axis=1)).ravel().astype(np.float32)
        out[lo:hi] = 0.5 * (ab + ba)
    return out


def compute_metapath_features(
    b: dict[str, Any],
    ia: np.ndarray,
    ib: np.ndarray,
    *,
    include_per_species_svd_cos: bool = True,
    chunk_size: int = 65536,
) -> np.ndarray:
    """Compute 36 strictly symmetric 1-hop & 2-hop KG meta-path and invariant features."""
    n = len(ia)
    out = np.zeros((n, METAPATH_DIM), dtype=np.float32)
    if n == 0:
        return out

    n_genes = np.int64(b["n_genes"])
    p_lo = np.minimum(ia, ib).astype(np.int64)
    p_hi = np.maximum(ia, ib).astype(np.int64)
    q_keys = p_lo * n_genes + p_hi

    # 1. Direct 1-hop KG edge weights (cols 0..5)
    out[:, 0] = _lookup_sorted_edges(b["ppi_k"], b["ppi_v"], q_keys)
    out[:, 1] = _lookup_sorted_edges(b["str_k"], b["str_v"], q_keys)
    out[:, 2] = _lookup_sorted_edges(b["para_k"], b["para_v"], q_keys)
    out[:, 3] = _lookup_sorted_edges(b["diam_k"], b["diam_v"], q_keys)
    out[:, 4] = _lookup_sorted_edges(b["hom_k"], b["hom_v"], q_keys)
    out[:, 5] = _lookup_sorted_edges(b["r5_k"], b["r5_v"], q_keys)

    # 2. Shared complexes, Reactome/KEGG pathways, InterPro/Pfam domains, & GO IC (cols 6..14)
    cx_wsum = b["cx_wsum"]
    cx_inter = _set_inter_fast(b["cx_w"], b["cx_bin"], ia, ib, chunk_size)
    cx_union = cx_wsum[ia] + cx_wsum[ib] - cx_inter
    out[:, 6] = (cx_inter > 0.0).astype(np.float32)
    out[:, 7] = np.where(cx_union > 1e-8, cx_inter / np.maximum(cx_union, 1e-8), 0.0)

    pw_wsum = b["pw_wsum"]
    pw_inter = _set_inter_fast(b["pw_w"], b["pw_bin"], ia, ib, chunk_size)
    pw_union = pw_wsum[ia] + pw_wsum[ib] - pw_inter
    out[:, 8] = (pw_inter > 0.0).astype(np.float32)
    out[:, 9] = np.where(pw_union > 1e-8, pw_inter / np.maximum(pw_union, 1e-8), 0.0)

    dm_wsum = b["dm_wsum"]
    dm_inter = _set_inter_fast(b["dm_w"], b["dm_bin"], ia, ib, chunk_size)
    dm_union = dm_wsum[ia] + dm_wsum[ib] - dm_inter
    out[:, 10] = np.where(dm_union > 1e-8, dm_inter / np.maximum(dm_union, 1e-8), 0.0)

    go_cnt = b["go_cnt"]
    go_ic_sum = b["go_ic_sum"]
    go_inter_cnt = _set_inter_fast(b["go_bin"], b["go_bin"], ia, ib, chunk_size)
    go_ic_inter = _set_inter_fast(b["go_ic"], b["go_bin"], ia, ib, chunk_size)
    go_ic_union = go_ic_sum[ia] + go_ic_sum[ib] - go_ic_inter
    go_min_cnt = np.minimum(go_cnt[ia], go_cnt[ib])
    out[:, 11] = np.where(go_ic_union > 1e-8, go_ic_inter / np.maximum(go_ic_union, 1e-8), 0.0)
    out[:, 12] = np.where(
        go_inter_cnt > 0.0,
        np.clip(go_ic_inter / np.maximum(go_inter_cnt, 1.0) / 6.0, 0.0, 1.5),
        0.0,
    )
    out[:, 13] = np.where(go_min_cnt > 0.0, go_inter_cnt / np.maximum(go_min_cnt, 1.0), 0.0)
    out[:, 14] = np.clip(np.log1p(np.maximum(go_ic_inter, 0.0)) * 0.25, 0.0, 1.5)

    # 3. Precomputed 2-hop KG CSR products `(A_r1 @ A_r2).tocsr()` (cols 15..29), log-calibrated
    mp = b["mp_csrs"]
    out[:, 15], _ = _read_csr_sym_pairs(mp["ppi_ppi_sym"], ia, ib, is_sym_op=True)
    out[:, 16], _ = _read_csr_sym_pairs(mp["ppi_ppi_cos"], ia, ib, is_sym_op=True)
    out[:, 17], _ = _read_csr_sym_pairs(mp["ppi_str_sym"], ia, ib, is_sym_op=False)
    out[:, 18], out[:, 19] = _read_csr_sym_pairs(mp["ppi_str_cos"], ia, ib, is_sym_op=False)
    out[:, 20], _ = _read_csr_sym_pairs(mp["str_str_sym"], ia, ib, is_sym_op=True)
    out[:, 21], _ = _read_csr_sym_pairs(mp["str_str_cos"], ia, ib, is_sym_op=True)
    out[:, 22], out[:, 23] = _read_csr_sym_pairs(mp["para_ppi_l2"], ia, ib, is_sym_op=False)
    out[:, 24], _ = _read_csr_sym_pairs(mp["para_ppi_sym"], ia, ib, is_sym_op=False)
    _, out[:, 25] = _read_csr_sym_pairs(mp["para_str_l2"], ia, ib, is_sym_op=False)
    out[:, 26], out[:, 27] = _read_csr_sym_pairs(mp["cx_ppi_l2"], ia, ib, is_sym_op=False)
    out[:, 28], _ = _read_csr_sym_pairs(mp["cx_ppi_sym"], ia, ib, is_sym_op=False)
    out[:, 29], _ = _read_csr_sym_pairs(mp["go_2hop_cos"], ia, ib, is_sym_op=True)
    # Concave log-calibration maps sparse 2-hop weights smoothly onto [0, 1] without hub saturation
    out[:, 15:30] = (np.log1p(20.0 * np.maximum(out[:, 15:30], 0.0)) / np.log1p(20.0)).astype(np.float32)

    # 4. Orthogonal-invariant cosines & symmetric KG hubness context (cols 30..35)
    esm_raw, has_esm, esm64 = b["esm_raw"], b["has_esm"], b["esm64"]
    go_full, has_go_svd = b["go_full"], b["has_go_svd"]
    dom_full, has_dom_svd = b["dom_full"], b["has_dom_svd"]
    ppi_deg, str_deg = b["ppi_deg_norm"], b["str_deg_norm"]

    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        ca, cb = ia[lo:hi], ib[lo:hi]
        both_esm = (has_esm[ca] & has_esm[cb]).astype(np.float32)
        out[lo:hi, 30] = both_esm * (esm_raw[ca] * esm_raw[cb]).sum(axis=1)
        out[lo:hi, 31] = both_esm * (esm64[ca] * esm64[cb]).sum(axis=1)
        if include_per_species_svd_cos:
            both_go = (has_go_svd[ca] & has_go_svd[cb]).astype(np.float32)
            both_dom = (has_dom_svd[ca] & has_dom_svd[cb]).astype(np.float32)
            out[lo:hi, 32] = both_go * (go_full[ca] * go_full[cb]).sum(axis=1)
            out[lo:hi, 33] = both_dom * (dom_full[ca] * dom_full[cb]).sum(axis=1)
        out[lo:hi, 34] = 0.25 * (ppi_deg[ca] + ppi_deg[cb] + str_deg[ca] + str_deg[cb])
        out[lo:hi, 35] = 0.5 * (np.abs(ppi_deg[ca] - ppi_deg[cb]) + np.abs(str_deg[ca] - str_deg[cb]))

    return np.nan_to_num(out, nan=0.0, posinf=2.0, neginf=-1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. KR4SL Neural Architecture: 2-Hop Attentive Relational GNN + Pair Scorer
# ---------------------------------------------------------------------------


class AttentiveRelationalHop(nn.Module):
    """KR4SL hop layer: relation-specific transforms + sigmoid gating + multi-head relational attention."""

    def __init__(
        self,
        in_feat_dim: int = NODE_IN_DIM,
        dim: int = HID_DIM,
        num_channels: int = NUM_RELATIONS,
        num_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_channels = num_channels
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleList([nn.Linear(in_feat_dim, dim, bias=False) for _ in range(num_channels)])
        self.rel_gates = nn.ModuleList([nn.Linear(dim * 2, dim) for _ in range(num_channels)])

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(1, num_heads, num_channels + 1))

        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        h_prev: torch.Tensor,
        x_rel: torch.Tensor,
        rel_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        h_prev: (U, dim)
        x_rel:  (U, C, in_feat_dim) pre-aggregated relational neighbor features
        rel_mask: (U, C) bool active-channel mask
        """
        u_nodes = h_prev.shape[0]
        tokens: list[torch.Tensor] = [self.self_lin(h_prev)]
        for c in range(self.num_channels):
            m_c = self.rel_lins[c](x_rel[:, c, :])
            has_c = rel_mask[:, c : c + 1].to(h_prev.dtype)
            gate_c = torch.sigmoid(self.rel_gates[c](torch.cat([h_prev, m_c], dim=-1))) * has_c
            tokens.append(gate_c * m_c)

        stacked = torch.stack(tokens, dim=1)  # (U, C+1, D)
        q = self.q_proj(h_prev).view(u_nodes, self.num_heads, 1, self.head_dim)
        k = self.k_proj(stacked).view(u_nodes, self.num_channels + 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(stacked).view(u_nodes, self.num_channels + 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        logits = (q * k).sum(dim=-1) * self.scale + self.rel_bias
        valid_tokens = torch.cat(
            [torch.ones((u_nodes, 1), dtype=torch.bool, device=h_prev.device), rel_mask],
            dim=1,
        ).unsqueeze(1)
        logits = logits.masked_fill(~valid_tokens, -1e4)
        attn = torch.softmax(logits, dim=-1)

        agg = (attn.unsqueeze(-1) * v).sum(dim=2).reshape(u_nodes, self.dim)
        return self.norm(h_prev + self.out_proj(agg))


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm Residual MLP block."""

    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class KR4SLModel(nn.Module):
    """Inductive 2-Hop Heterogeneous KG Reasoning Network + Symmetric Meta-Path Pair Scorer."""

    def __init__(
        self,
        node_in_dim: int = NODE_IN_DIM,
        hid_dim: int = HID_DIM,
        hop_proj_dim: int = HOP_PROJ_DIM,
        metapath_dim: int = METAPATH_DIM,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.node_drop = nn.Dropout(dropout * 0.8)
        self.in_proj = nn.Sequential(
            nn.Linear(node_in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.hop1 = AttentiveRelationalHop(
            in_feat_dim=node_in_dim,
            dim=hid_dim,
            num_channels=NUM_RELATIONS,
            num_heads=4,
            dropout=dropout,
        )
        self.hop2 = AttentiveRelationalHop(
            in_feat_dim=node_in_dim,
            dim=hid_dim,
            num_channels=NUM_HOP2_CHANNELS,
            num_heads=4,
            dropout=dropout,
        )

        # Hop projections applied ONCE per active node (not repeated per pair!)
        self.hop_projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hid_dim, hop_proj_dim), nn.LayerNorm(hop_proj_dim))
                for _ in range(3)
            ]
        )

        pair_hop_in = 12 * hop_proj_dim
        self.hop_pair_enc = nn.Sequential(
            nn.Linear(pair_hop_in, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.mp_enc = nn.Sequential(
            nn.Linear(metapath_dim * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            ResidualMLPBlock(128, dropout=dropout),
        )

        fuse_in = 192 + 128 + metapath_dim
        self.scorer_in = nn.Sequential(
            nn.Linear(fuse_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.res1 = ResidualMLPBlock(256, dropout=dropout)
        self.res2 = ResidualMLPBlock(256, dropout=dropout)
        self.final_norm = nn.LayerNorm(256)

        self.sl_head = nn.Linear(256, 1)
        self.epi_head = nn.Linear(256, 1)
        self.mp_skip = nn.Linear(metapath_dim, 1)

    def encode_node_projections(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        mask1: torch.Tensor,
        mask2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute multi-hop projected embeddings `(u^(0), u^(1), u^(2))` for the given nodes."""
        h0 = self.in_proj(self.node_drop(x0))
        h1 = self.hop1(h0, self.node_drop(x1), mask1)
        h2 = self.hop2(h1, self.node_drop(x2), mask2)
        return self.hop_projs[0](h0), self.hop_projs[1](h1), self.hop_projs[2](h2)

    def score_pairs_from_u(
        self,
        u0: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        ia: torch.Tensor,
        ib: torch.Tensor,
        mp_raw: torch.Tensor,
        mp_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u0a, u0b = u0[ia], u0[ib]
        u1a, u1b = u1[ia], u1[ib]
        u2a, u2b = u2[ia], u2[ib]

        sym_parts = [
            u0a + u0b,
            torch.abs(u0a - u0b),
            u0a * u0b,
            u1a + u1b,
            torch.abs(u1a - u1b),
            u1a * u1b,
            u2a + u2b,
            torch.abs(u2a - u2b),
            u2a * u2b,
            0.5 * (u0a * u1b + u0b * u1a),
            0.5 * (u0a * u2b + u0b * u2a),
            0.5 * (u1a * u2b + u1b * u2a),
        ]
        hop_vec = self.hop_pair_enc(torch.cat(sym_parts, dim=-1))
        mp_vec = self.mp_enc(torch.cat([mp_raw, mp_z], dim=-1))

        joint = self.scorer_in(torch.cat([hop_vec, mp_vec, mp_raw], dim=-1))
        joint = self.final_norm(self.res2(self.res1(joint)))

        sl_logit = (self.sl_head(joint) + self.mp_skip(mp_raw)).squeeze(-1)
        epi_pred = self.epi_head(joint).squeeze(-1)
        return sl_logit, epi_pred


# ---------------------------------------------------------------------------
# 5. Fitness-Matched & KG-Hard Negative Sampling, Training, and Verification
# ---------------------------------------------------------------------------


def _fitness_matched_weights(
    y: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """Sampling distribution over negative pairs matching the (min_fit, max_fit) bins of positives."""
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

    bins = np.searchsorted(q_lo, f_lo, side="right") * (n_bins + 1) + np.searchsorted(q_hi, f_hi, side="right")
    yv = y[valid]
    max_b = int(bins.max()) + 1
    pos_counts = np.bincount(bins[yv == 1], minlength=max_b).astype(np.float64)
    neg_counts = np.bincount(bins[yv == 0], minlength=max_b).astype(np.float64)
    bin_ratio = np.zeros_like(pos_counts)
    np.divide(pos_counts + 0.5, neg_counts, out=bin_ratio, where=neg_counts > 0)

    weights_all = np.zeros(len(y), dtype=np.float64)
    weights_all[valid] = bin_ratio[bins]
    med_w = float(np.median(weights_all[neg_valid])) if np.any(neg_valid) else 1.0
    weights_all[neg_mask & (~valid)] = max(med_w, 1e-6)

    w_neg = np.maximum(weights_all[neg_mask], 1e-8)
    w_neg /= w_neg.sum()
    return w_neg


def _slice_monitor_from_pack(
    val_df: pl.DataFrame,
    val_pack: dict[str, dict[str, Any]],
    max_neg_per_species: int = 40_000,
    seed: int = 99,
) -> tuple[pl.DataFrame, dict[str, dict[str, Any]]]:
    """Slice precomputed `val_pack` in O(1) memory without recomputing meta-path features!"""
    rng = np.random.default_rng(seed)
    mon_dfs: list[pl.DataFrame] = []
    mon_pack: dict[str, dict[str, Any]] = {}
    offset = 0
    for sp in sorted(val_pack.keys()):
        sub = val_df.filter(pl.col("species") == sp)
        p = val_pack[sp]
        y = sub["label"].to_numpy()
        neg = np.flatnonzero(y == 0)
        if len(neg) > max_neg_per_species:
            pos = np.flatnonzero(y == 1)
            chosen_neg = rng.choice(neg, size=max_neg_per_species, replace=False)
            keep = np.sort(np.concatenate([pos, chosen_neg]))
        else:
            keep = np.arange(len(sub), dtype=np.int64)
        sub_k = sub[keep]
        m_k = len(sub_k)
        mon_dfs.append(sub_k)
        mon_pack[sp] = {
            "row_pos": np.arange(offset, offset + m_k, dtype=np.int64),
            "ia": p["ia"][keep],
            "ib": p["ib"][keep],
            "mp_raw": p["mp_raw"][keep],
            "mp_z": p["mp_z"][keep],
        }
        offset += m_k
    return pl.concat(mon_dfs), mon_pack


def prepare_training_pools(
    train_df: pl.DataFrame,
    track_bundles: dict[str, dict[str, Any]],
    *,
    include_per_species_svd_cos: bool,
    max_neg_per_species: int = 160_000,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray]:
    """Build per-species training pools with fitness-matched & KG-hard negatives and fit meta-path scaler."""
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

        if len(neg_idx_full) > max_neg_per_species:
            para_neg = neg_idx_full[is_para_full[neg_idx_full]]
            rem_mask = ~is_para_full[neg_idx_full]
            rem_neg = neg_idx_full[rem_mask]
            budget = max(2000, max_neg_per_species - len(para_neg))
            if len(rem_neg) > budget:
                w_neg_full = _fitness_matched_weights(y_full, fa_full, fb_full)
                w_rem = w_neg_full[rem_mask]
                w_rem = w_rem / w_rem.sum()
                n_fm = int(0.60 * budget)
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
        ia = np.array([g2i[g] for g in sub["gene_a"].to_list()], dtype=np.int64)
        ib = np.array([g2i[g] for g in sub["gene_b"].to_list()], dtype=np.int64)
        y = sub["label"].to_numpy().astype(np.float32)
        fa = sub["fit_a"].to_numpy().astype(np.float64)
        fb = sub["fit_b"].to_numpy().astype(np.float64)
        is_para = sub["is_paralog"].fill_null(False).to_numpy().astype(bool)

        raw_neg_score = -sub["score"].to_numpy().astype(np.float32)
        y_epi = np.zeros_like(raw_neg_score)
        sub_idx = sub.select(["source", "context"]).with_row_index("_ri")
        for _, grp in sub_idx.group_by(["source", "context"], maintain_order=False):
            ri = grp["_ri"].to_numpy()
            vals = raw_neg_score[ri]
            med = float(np.median(vals))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            scale = max(float((q75 - q25) / 1.349), float(np.std(vals)), 1e-4)
            y_epi[ri] = np.clip((vals - med) / scale, -4.0, 8.0)

        mp_raw = compute_metapath_features(
            b,
            ia,
            ib,
            include_per_species_svd_cos=include_per_species_svd_cos,
        )

        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        is_hom_pair = is_para | (mp_raw[:, 4] > 0.0)
        para_pos_idx = pos_idx[is_hom_pair[pos_idx]]
        nonpara_pos_idx = pos_idx[~is_hom_pair[pos_idx]]
        para_neg_idx = neg_idx[is_hom_pair[neg_idx]]

        fm_probs = _fitness_matched_weights(y, fa, fb)

        kg_activity = (
            1.8 * mp_raw[neg_idx, 0]
            + 1.3 * mp_raw[neg_idx, 1]
            + 2.0 * mp_raw[neg_idx, 4]
            + 1.5 * mp_raw[neg_idx, 7]
            + 1.2 * mp_raw[neg_idx, 9]
            + 1.5 * mp_raw[neg_idx, 11]
            + 1.4 * mp_raw[neg_idx, 16]
            + 1.6 * mp_raw[neg_idx, 23]
        )
        thresh = float(np.quantile(kg_activity, 0.82))
        hard_neg_idx = neg_idx[kg_activity >= thresh]
        if len(hard_neg_idx) < 32:
            hard_neg_idx = neg_idx

        s_pos = pos_idx if len(pos_idx) <= 4000 else rng.choice(pos_idx, size=4000, replace=False)
        s_neg = neg_idx if len(neg_idx) <= 12000 else rng.choice(neg_idx, size=12000, replace=False)
        scaler_blocks.append(mp_raw[np.concatenate([s_pos, s_neg])])

        pools[sp] = {
            "ia": ia,
            "ib": ib,
            "y": y,
            "y_epi": y_epi,
            "is_hom": is_hom_pair.astype(np.float32),
            "mp_raw": mp_raw,
            "pos_idx": pos_idx,
            "para_pos_idx": para_pos_idx,
            "nonpara_pos_idx": nonpara_pos_idx,
            "para_neg_idx": para_neg_idx,
            "neg_idx": neg_idx,
            "fm_probs": fm_probs,
            "hard_neg_idx": hard_neg_idx,
        }

    scaler_stack = np.vstack(scaler_blocks)
    mp_mean = scaler_stack.mean(axis=0).astype(np.float32)
    mp_std = np.maximum(scaler_stack.std(axis=0), 0.15).astype(np.float32)

    for d in pools.values():
        d["mp_z"] = np.clip((d["mp_raw"] - mp_mean) / mp_std, -5.0, 5.0).astype(np.float32)

    return pools, mp_mean, mp_std


def precompute_eval_pack(
    df: pl.DataFrame,
    track_bundles: dict[str, dict[str, Any]],
    mp_mean: np.ndarray,
    mp_std: np.ndarray,
    *,
    include_per_species_svd_cos: bool,
) -> dict[str, dict[str, Any]]:
    """Precompute pair index and explicit meta-path matrices for fast validation/test evaluation."""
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
        mp_raw = compute_metapath_features(
            b,
            ia,
            ib,
            include_per_species_svd_cos=include_per_species_svd_cos,
        )
        mp_z = np.clip((mp_raw - mp_mean) / mp_std, -5.0, 5.0).astype(np.float32)
        pack[sp] = {
            "row_pos": sub["_idx"].to_numpy(),
            "ia": ia,
            "ib": ib,
            "mp_raw": mp_raw,
            "mp_z": mp_z,
        }
    return pack


@torch.no_grad()
def predict_pack(
    model: KR4SLModel,
    track_bundles: dict[str, dict[str, Any]],
    eval_pack: dict[str, dict[str, Any]],
    n_total: int,
    epi_weight: float = 0.25,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode species KG node projections ONCE per species, then score all pairs in fast chunks."""
    model.eval()
    logits_all = np.zeros(n_total, dtype=np.float32)
    epis_all = np.zeros(n_total, dtype=np.float32)

    for sp, p in eval_pack.items():
        b = track_bundles[sp]
        u0, u1, u2 = model.encode_node_projections(
            b["x0_t"],
            b["x1_t"],
            b["x2_t"],
            b["mask1_t"],
            b["mask2_t"],
        )

        ia = p["ia"]
        ib = p["ib"]
        mp_raw = p["mp_raw"]
        mp_z = p["mp_z"]
        m = len(ia)
        sp_logit = np.empty(m, dtype=np.float32)
        sp_epi = np.empty(m, dtype=np.float32)

        for lo in range(0, m, batch_size):
            hi = min(lo + batch_size, m)
            sl_l, epi_p = model.score_pairs_from_u(
                u0,
                u1,
                u2,
                torch.from_numpy(ia[lo:hi]),
                torch.from_numpy(ib[lo:hi]),
                torch.from_numpy(mp_raw[lo:hi]),
                torch.from_numpy(mp_z[lo:hi]),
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
    para_pos_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 1:3 pos:neg batch with stratified paralog/pathway positives & fitness-matched/KG-hard negatives."""
    pos_idx = d["pos_idx"]
    neg_idx = d["neg_idx"]
    n_pos = batch_size // 4
    n_neg = batch_size - n_pos

    para_p = d["para_pos_idx"]
    nonpara_p = d["nonpara_pos_idx"]
    if para_pos_frac > 0.0 and len(para_p) >= 4 and len(nonpara_p) >= 8:
        n_pp = min(int(round(n_pos * para_pos_frac)), n_pos // 2)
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
    n_para_n = int(0.10 * n_neg) if len(d["para_neg_idx"]) >= 8 else 0
    n_unif = n_neg - n_fm - n_hard - n_para_n

    parts = [
        sel_p,
        rng.choice(neg_idx, size=n_fm, replace=len(neg_idx) < n_fm, p=d["fm_probs"]),
        rng.choice(d["hard_neg_idx"], size=n_hard, replace=len(d["hard_neg_idx"]) < n_hard),
    ]
    if n_para_n > 0:
        parts.append(rng.choice(d["para_neg_idx"], size=n_para_n, replace=len(d["para_neg_idx"]) < n_para_n))
    parts.append(rng.choice(neg_idx, size=n_unif, replace=len(neg_idx) < n_unif))

    sel = np.concatenate(parts)
    return (
        d["ia"][sel],
        d["ib"][sel],
        d["mp_raw"][sel],
        d["mp_z"][sel],
        d["y"][sel],
        d["y_epi"][sel],
        d["is_hom"][sel],
    )


def _evaluate_arbitrary_df(df: pl.DataFrame, pred_arr: np.ndarray) -> dict[str, Any]:
    """Evaluate predictions on either standard `val` or family-disjoint `xspecies` validation split."""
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
        species_summary[sp]["n_screens"] = len(s_list)
        species_summary[sp]["pos"] = int(sum(r["pos"] for r in s_list))

    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    if not present_hl:
        present_hl = list(species_summary.keys())
    headline = {m: float(np.nanmean([species_summary[sp][m] for sp in present_hl])) for m in metrics}
    return {"headline": headline, "species": species_summary}


def train_kr4sl(
    track_bundles: dict[str, dict[str, Any]],
    pools: dict[str, dict[str, Any]],
    monitor_df: pl.DataFrame,
    monitor_pack: dict[str, dict[str, Any]],
    *,
    epochs: int = 10,
    steps_per_epoch: int = 44,
    batch_size: int = 1536,
    lr: float = 1.3e-3,
    seed: int = 42,
    tag: str = "CV3",
) -> tuple[KR4SLModel, float]:
    """Train KR4SL on active batch node subgraphs with BCE + Huber + stratified ranking."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = KR4SLModel(dropout=0.25).to(DEVICE)

    sp_schedule: list[str] = []
    for sp in sorted(pools.keys()):
        weight = 4 if sp in HEADLINE_SPECIES else 1
        sp_schedule.extend([sp] * weight)

    total_steps = epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)
    pos_weight = torch.tensor(2.5, device=DEVICE)

    best_score = -1.0
    best_epi_w = 0.22
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stale_evals = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            sp = sp_schedule[int(rng.integers(0, len(sp_schedule)))]
            b = track_bundles[sp]
            ia_np, ib_np, mp_raw_np, mp_z_np, y_np, yepi_np, is_hom_np = _sample_species_batch(
                pools[sp],
                batch_size=batch_size,
                rng=rng,
                para_pos_frac=0.25,
            )

            # Encode only the unique active genes in this batch (exact equivalence, ~8x faster!)
            uniq_nodes, inv = np.unique(np.concatenate([ia_np, ib_np]), return_inverse=True)
            m_b = len(ia_np)
            t_u = torch.from_numpy(uniq_nodes)
            la = torch.from_numpy(inv[:m_b])
            lb = torch.from_numpy(inv[m_b:])

            u0, u1, u2 = model.encode_node_projections(
                b["x0_t"][t_u],
                b["x1_t"][t_u],
                b["x2_t"][t_u],
                b["mask1_t"][t_u],
                b["mask2_t"][t_u],
            )
            sl_logit, epi_pred = model.score_pairs_from_u(
                u0,
                u1,
                u2,
                la,
                lb,
                torch.from_numpy(mp_raw_np),
                torch.from_numpy(mp_z_np),
            )

            ty = torch.from_numpy(y_np)
            tepi = torch.from_numpy(yepi_np)
            thom = torch.from_numpy(is_hom_np)

            loss_bce = F.binary_cross_entropy_with_logits(sl_logit, ty, pos_weight=pos_weight)
            loss_huber = F.huber_loss(epi_pred, tepi, delta=1.0)

            pos_s = sl_logit[ty == 1]
            neg_s = sl_logit[ty == 0]
            loss_rank = torch.tensor(0.0)
            if len(pos_s) > 0 and len(neg_s) > 0:
                loss_rank = F.softplus(-(pos_s.unsqueeze(1) - neg_s.unsqueeze(0))).mean()

            np_pos_s = sl_logit[(ty == 1) & (thom < 0.5)]
            np_neg_s = sl_logit[(ty == 0) & (thom < 0.5)]
            if len(np_pos_s) >= 4 and len(np_neg_s) >= 8:
                loss_rank = loss_rank + 0.5 * F.softplus(-(np_pos_s.unsqueeze(1) - np_neg_s.unsqueeze(0))).mean()

            hom_pos_s = sl_logit[(ty == 1) & (thom > 0.5)]
            hom_neg_s = sl_logit[(ty == 0) & (thom > 0.5)]
            if len(hom_pos_s) >= 2 and len(hom_neg_s) >= 4:
                loss_rank = loss_rank + 0.35 * F.softplus(-(hom_pos_s.unsqueeze(1) - hom_neg_s.unsqueeze(0))).mean()

            loss = loss_bce + 0.30 * loss_huber + 0.25 * loss_rank
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if epoch >= 2 and (epoch % 2 == 0 or epoch == epochs):
            _, val_logits, val_epis = predict_pack(model, track_bundles, monitor_pack, len(monitor_df), epi_weight=0.22)
            best_ep_alpha = 0.22
            best_ep_res = None
            best_ep_comp = -1.0
            for alpha in (0.0, 0.12, 0.22, 0.35):
                cand = val_logits + alpha * val_epis
                res = _evaluate_arbitrary_df(monitor_df, cand)
                hl = res["headline"]
                np_term = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
                comp = 0.40 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.25 * np_term
                if comp > best_ep_comp:
                    best_ep_comp = comp
                    best_ep_alpha = alpha
                    best_ep_res = res

            assert best_ep_res is not None
            hl = best_ep_res["headline"]
            print(
                f"  [{tag} Ep {epoch:2d}/{epochs}] loss={ep_loss / steps_per_epoch:.4f} | "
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
                if stale_evals >= 2 and epoch >= 6:
                    print(f"  [{tag}] Early stopping at epoch {epoch}.")
                    break

    model.load_state_dict(best_state)
    print(
        f"[{tag}] Finished in {time.perf_counter() - t0:.1f}s "
        f"(best val composite={best_score:.4f}, alpha={best_epi_w:.2f})"
    )
    return model, best_epi_w


def split_xspecies_cv3_val(xtr_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create a strict homology-family-disjoint CV3 validation split inside non-human `xspecies_train`."""
    fams = pl.concat(
        [
            xtr_df.select(["species", pl.col("fam_a").alias("fam")]),
            xtr_df.select(["species", pl.col("fam_b").alias("fam")]),
        ]
    ).unique()

    is_val_fam: dict[tuple[str, str], bool] = {}
    for sp, fam in zip(fams["species"].to_list(), fams["fam"].to_list()):
        h = int(hashlib.blake2b(f"kr4sl_xs_val|{sp}|{fam}".encode(), digest_size=8).hexdigest(), 16) % 100
        is_val_fam[(sp, fam)] = h < 18

    sp_list = xtr_df["species"].to_list()
    fa_list = xtr_df["fam_a"].to_list()
    fb_list = xtr_df["fam_b"].to_list()
    va_mask = np.array(
        [is_val_fam[(s, a)] and is_val_fam[(s, b)] for s, a, b in zip(sp_list, fa_list, fb_list)],
        dtype=bool,
    )
    tr_mask = np.array(
        [(not is_val_fam[(s, a)]) and (not is_val_fam[(s, b)]) for s, a, b in zip(sp_list, fa_list, fb_list)],
        dtype=bool,
    )
    return xtr_df.filter(pl.Series(tr_mask)), xtr_df.filter(pl.Series(va_mask))


@torch.no_grad()
def verify_exact_symmetry(
    model: KR4SLModel,
    track_bundles: dict[str, dict[str, Any]],
    mp_mean: np.ndarray,
    mp_std: np.ndarray,
    epi_weight: float,
    *,
    include_per_species_svd_cos: bool,
) -> float:
    """Verify end-to-end pair symmetry `score(A, B) == score(B, A)` including meta-path extraction."""
    model.eval()
    rng = np.random.default_rng(77)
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

        m_ab = compute_metapath_features(b, ia, ib, include_per_species_svd_cos=include_per_species_svd_cos)
        m_ba = compute_metapath_features(b, ib, ia, include_per_species_svd_cos=include_per_species_svd_cos)
        z_ab = np.clip((m_ab - mp_mean) / mp_std, -5.0, 5.0).astype(np.float32)
        z_ba = np.clip((m_ba - mp_mean) / mp_std, -5.0, 5.0).astype(np.float32)

        u0, u1, u2 = model.encode_node_projections(
            b["x0_t"],
            b["x1_t"],
            b["x2_t"],
            b["mask1_t"],
            b["mask2_t"],
        )
        lab, eab = model.score_pairs_from_u(
            u0, u1, u2, torch.from_numpy(ia), torch.from_numpy(ib), torch.from_numpy(m_ab), torch.from_numpy(z_ab)
        )
        lba, eba = model.score_pairs_from_u(
            u0, u1, u2, torch.from_numpy(ib), torch.from_numpy(ia), torch.from_numpy(m_ba), torch.from_numpy(z_ba)
        )
        p_ab = (lab + epi_weight * eab).numpy()
        p_ba = (lba + epi_weight * eba).numpy()
        max_diff = max(max_diff, float(np.max(np.abs(p_ab - p_ba))))

    assert max_diff < 1e-5, f"Symmetry violation: max |score(A,B) - score(B,A)| = {max_diff}"
    return max_diff


def _assert_no_nans_in_metrics(res: dict[str, Any], label: str) -> None:
    """Verify headline metrics contain zero NaN or Inf values."""
    for k, v in res["headline"].items():
        if isinstance(v, list):
            assert all(np.isfinite(x) for x in v), f"Non-finite CI in {label}.{k}: {v}"
        else:
            assert np.isfinite(v), f"Non-finite metric in {label}.{k}: {v}"


def _print_summary(title: str, res: dict[str, Any]) -> None:
    hl = res["headline"]
    print(
        f"\n=== {title} ===\n"
        f"  HEADLINE  AUROC={hl['auroc']:.4f}  MF-AUROC={hl['mf_auroc']:.4f}  "
        f"NonPara={hl['nonpara_auroc']:.4f}  AUPRC={hl['auprc']:.4f}  "
        f"Lift@1%={hl['lift_1pct']:.2f}x  Spearman={hl['spearman']:.4f}"
    )
    for sp, d in res["species"].items():
        print(
            f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF-AUROC={d['mf_auroc']:.4f}  "
            f"NonPara={d['nonpara_auroc']:.4f}  AUPRC={d['auprc']:.4f}  "
            f"Lift@1%={d['lift_1pct']:.2f}x  Spearman={d['spearman']:.4f}  "
            f"(pos={d['pos']:,d}, screens={d['n_screens']})"
        )


def run_kr4sl() -> None:
    t_start = time.perf_counter()
    print("=== KR4SL (Bioinformatics/ISMB) on SLB 1 (CPU-Only, 6 Threads) ===")

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")

    base_bundles = load_species_kg_bundles(
        all_splits=[tr_df, va_df, te_df, xtr_df, xte_df],
        holdout_splits=[va_df, te_df, xte_df],
    )

    # =========================================================================
    # TRACK 1: SLB 1 Strict CV3
    # =========================================================================
    print("\n--- [Track 1] SLB 1 Strict CV3 ---")
    t_cv3 = time.perf_counter()
    cv3_bundles = build_track_node_inputs(base_bundles, tr_df, mask_per_species_svd=False)
    cv3_pools, cv3_mean, cv3_std = prepare_training_pools(
        tr_df,
        cv3_bundles,
        include_per_species_svd_cos=True,
        max_neg_per_species=160_000,
        seed=42,
    )
    va_pack = precompute_eval_pack(va_df, cv3_bundles, cv3_mean, cv3_std, include_per_species_svd_cos=True)
    te_pack = precompute_eval_pack(te_df, cv3_bundles, cv3_mean, cv3_std, include_per_species_svd_cos=True)
    va_mon_df, va_mon_pack = _slice_monitor_from_pack(va_df, va_pack, max_neg_per_species=40_000, seed=99)
    print(f"  [CV3] Feature & meta-path packs ready in {time.perf_counter() - t_cv3:.1f}s")

    cv3_val_preds: list[np.ndarray] = []
    cv3_test_preds: list[np.ndarray] = []
    cv3_sym_diffs: list[float] = []
    for seed in (42, 43):
        m_cv3, epi_w = train_kr4sl(
            cv3_bundles,
            cv3_pools,
            va_mon_df,
            va_mon_pack,
            epochs=10,
            steps_per_epoch=44,
            batch_size=1536,
            lr=1.3e-3,
            seed=seed,
            tag=f"CV3-s{seed}",
        )
        cv3_sym_diffs.append(
            verify_exact_symmetry(
                m_cv3,
                cv3_bundles,
                cv3_mean,
                cv3_std,
                epi_w,
                include_per_species_svd_cos=True,
            )
        )
        vp, _, _ = predict_pack(m_cv3, cv3_bundles, va_pack, len(va_df), epi_weight=epi_w)
        tp, _, _ = predict_pack(m_cv3, cv3_bundles, te_pack, len(te_df), epi_weight=epi_w)
        cv3_val_preds.append((vp - vp.mean()) / max(float(vp.std()), 1e-6))
        cv3_test_preds.append((tp - tp.mean()) / max(float(tp.std()), 1e-6))

    cv3_val_pred = np.mean(cv3_val_preds, axis=0)
    cv3_test_pred = np.mean(cv3_test_preds, axis=0)
    assert len(cv3_val_pred) == len(va_df) and np.isfinite(cv3_val_pred).all(), "NaN/Inf in CV3 val predictions!"
    assert len(cv3_test_pred) == len(te_df) and np.isfinite(cv3_test_pred).all(), "NaN/Inf in CV3 test predictions!"

    cv3_val_res = evaluate(cv3_val_pred, split="val")
    cv3_test_res = evaluate(cv3_test_pred, split="test", boot=100, seed=0)
    _assert_no_nans_in_metrics(cv3_val_res, "cv3_val")
    _assert_no_nans_in_metrics(cv3_test_res, "cv3_test")

    _print_summary("KR4SL SLB 1 Strict-CV3 VAL", cv3_val_res)
    _print_summary("KR4SL SLB 1 Strict-CV3 TEST", cv3_test_res)
    print(f"  Max symmetry |score(A,B) - score(B,A)| = {max(cv3_sym_diffs):.2e}")

    cv3_path = save_result(
        "kr4sl",
        cv3_test_res,
        family="Heterogeneous KG Reasoning",
        year="2024",
        paper="KR4SL (Bioinformatics/ISMB)",
        notes=(
            "Inductive 2-hop attentive relational GNN over 5-relation biological KG "
            "(PPI, STRING, Paralog, Co-Complex/Pathway, GO-IC neighborhood) + explicit 1-hop & 2-hop "
            "meta-paths (PPI-PPI, PPI-STRING, STRING-STRING, Paralog-PPI, Complex-PPI) + Residual MLP "
            "on SLB 1 strict CV3 (2 seeds, CPU)."
        ),
        track="cv3",
    )
    print(f"Saved -> {cv3_path}")

    # =========================================================================
    # TRACK 2: SLB 1 Cross-Species Zero-Shot Human (`xspecies`)
    # =========================================================================
    print("\n--- [Track 2] SLB 1 Cross-Species Zero-Shot Human ---")
    t_xs = time.perf_counter()
    assert "human" not in xtr_df["species"].unique().to_list(), "Unexpected human rows in xspecies_train!"
    xtr_fit, xtr_val = split_xspecies_cv3_val(xtr_df)
    print(
        f"  xspecies family-disjoint split: fit={len(xtr_fit):,d} (pos={int(xtr_fit['label'].sum()):,d}), "
        f"val={len(xtr_val):,d} (pos={int(xtr_val['label'].sum()):,d})"
    )

    xs_bundles = build_track_node_inputs(base_bundles, xtr_fit, mask_per_species_svd=True)
    xs_pools, xs_mean, xs_std = prepare_training_pools(
        xtr_fit,
        xs_bundles,
        include_per_species_svd_cos=False,
        max_neg_per_species=160_000,
        seed=101,
    )
    xs_val_pack = precompute_eval_pack(xtr_val, xs_bundles, xs_mean, xs_std, include_per_species_svd_cos=False)
    xva_mon_df, xs_mon_pack = _slice_monitor_from_pack(xtr_val, xs_val_pack, max_neg_per_species=40_000, seed=199)
    # Reuse precomputed human test meta-paths with cols 32:34 zeroed for xspecies!
    h_te_p = te_pack["human"]
    h_g2i = xs_bundles["human"]["g2i"]
    xte_ia = np.array([h_g2i[g] for g in xte_df["gene_a"].to_list()], dtype=np.int64)
    xte_ib = np.array([h_g2i[g] for g in xte_df["gene_b"].to_list()], dtype=np.int64)
    if np.array_equal(xte_ia, h_te_p["ia"]) and np.array_equal(xte_ib, h_te_p["ib"]):
        xte_mp_raw = h_te_p["mp_raw"].copy()
        xte_mp_raw[:, 32:34] = 0.0
        xs_test_pack = {
            "human": {
                "row_pos": np.arange(len(xte_df), dtype=np.int64),
                "ia": xte_ia,
                "ib": xte_ib,
                "mp_raw": xte_mp_raw,
                "mp_z": np.clip((xte_mp_raw - xs_mean) / xs_std, -5.0, 5.0).astype(np.float32),
            }
        }
    else:
        xs_test_pack = precompute_eval_pack(xte_df, xs_bundles, xs_mean, xs_std, include_per_species_svd_cos=False)
    print(f"  [XSpecies] Feature & meta-path packs ready in {time.perf_counter() - t_xs:.1f}s")

    xs_val_preds: list[np.ndarray] = []
    xs_test_preds: list[np.ndarray] = []
    xs_sym_diffs: list[float] = []
    for seed in (101, 102):
        m_xs, xs_epi_w = train_kr4sl(
            xs_bundles,
            xs_pools,
            xva_mon_df,
            xs_mon_pack,
            epochs=10,
            steps_per_epoch=44,
            batch_size=1536,
            lr=1.3e-3,
            seed=seed,
            tag=f"XSpecies-s{seed}",
        )
        xs_sym_diffs.append(
            verify_exact_symmetry(
                m_xs,
                xs_bundles,
                xs_mean,
                xs_std,
                xs_epi_w,
                include_per_species_svd_cos=False,
            )
        )
        xvp, _, _ = predict_pack(m_xs, xs_bundles, xs_val_pack, len(xtr_val), epi_weight=xs_epi_w)
        xtp, _, _ = predict_pack(m_xs, xs_bundles, xs_test_pack, len(xte_df), epi_weight=xs_epi_w)
        xs_val_preds.append((xvp - xvp.mean()) / max(float(xvp.std()), 1e-6))
        xs_test_preds.append((xtp - xtp.mean()) / max(float(xtp.std()), 1e-6))

    xs_val_pred = np.mean(xs_val_preds, axis=0)
    xs_test_pred = np.mean(xs_test_preds, axis=0)
    assert len(xs_test_pred) == len(xte_df) and np.isfinite(xs_test_pred).all(), "NaN/Inf in xspecies_test predictions!"

    xs_val_res = _evaluate_arbitrary_df(xtr_val, xs_val_pred)
    xs_test_res = evaluate(xs_test_pred, split="xspecies_test", boot=100, seed=0)
    _assert_no_nans_in_metrics(xs_val_res, "xspecies_val")
    _assert_no_nans_in_metrics(xs_test_res, "xspecies_test")

    _print_summary("KR4SL SLB 1 Cross-Species Family-Disjoint Non-Human VAL", xs_val_res)
    _print_summary("KR4SL SLB 1 Cross-Species Zero-Shot Human TEST", xs_test_res)
    print(f"  Max symmetry |score(A,B) - score(B,A)| = {max(xs_sym_diffs):.2e}")

    xs_path = save_result(
        "kr4sl",
        xs_test_res,
        family="Heterogeneous KG Reasoning",
        year="2024",
        paper="KR4SL (Bioinformatics/ISMB)",
        notes=(
            "Zero-shot human SL prediction on SLB 1: trained strictly on non-human SL screens using "
            "shared-basis ESM-C 6B (64d) + 2-hop attentive relational GNN over 5-relation biological KG "
            "+ universal 1-hop & 2-hop meta-path reasoning features (2 seeds, CPU)."
        ),
        track="xspecies",
    )
    print(f"Saved -> {xs_path}")
    print(f"\nTotal KR4SL wall time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    run_kr4sl()
