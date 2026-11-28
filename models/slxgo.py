#!/usr/bin/env python3
"""SLxGO (bioRxiv 2025/2026) — Network-Independent Ontology & BioText SL Predictor on SLB 1.

Faithful, strictly network-independent (zero PPI / zero STRING) SLxGO architecture
evaluated on both SLB 1 tracks (`cv3` strict out-of-family and `xspecies` zero-shot human):

1. Exact Vectorized Sparse CSR Ontology Information Content (IC) Similarities:
   - Per-species Information Content from static functional annotations:
       IC(t) = -log((count(t) + 1.0) / (N_genes + 1.0))
   - Computed in C-speed sparse CSR chunks across full Gene Ontology (`go`),
     aspect-specific GO (`P` Biological Process, `F` Molecular Function, `C` Cellular
     Component), `interpro` domains, `reactome` pathways, and `kegg` pathways:
     exact Resnik max shared IC, species-normalized Resnik, IC-weighted intersection sum,
     IC-weighted Jaccard (`sum_{A&B} IC / sum_{A|B} IC`), Lin similarity, Schlicker
     relevance similarity, sparse IC-TFIDF cosine, exact binary Jaccard & Szymkiewicz-Simpson
     overlap, `log1p(min/max/sum)` term counts, and cross-aspect buffering interactions.

2. Universal Biomedical Literature Semantics (`medcpt`) + Within-Species `go_svd`:
   - Shared 64d `TruncatedSVD` across species fit strictly on non-holdout genes,
     paired with exact 768d raw & background-centered MedCPT cosine and L2 distance.
   - `go_svd` (64d per-species GO SVD) is active in `cv3` and strictly zero-masked in
     `xspecies` so cross-species transfer relies exclusively on universal MedCPT + universal
     IC ontology semantics.

3. Dual Semantic Architecture + Val-Tuned Rank-Normalized Blend:
   - Symmetric `SLxGONeuralCrossEncoder` over `[med_a+med_b, |med_a-med_b|, med_a*med_b,
     go_a+go_b, |go_a-go_b|, go_a*go_b, scalar_ic_features]` with gated modality encoders,
     cross-modal BioText-GO bilinear interaction, and residual blocks trained with weighted
     BCE + `0.3 * Huber(-epistasis)` on balanced + fitness-matched & semantic-hard negatives.
   - Fast `LightGBM` Semantic Head (`n_jobs=6`) combining a binary SL classifier and
     continuous `-epistasis` Huber regressor over full-dim MedCPT cosine/L2, GO SVD
     cosine/L2, symmetric SVD interactions, and all GO/InterPro/Reactome/KEGG IC features.
   - Optimal per-species rank-normalized blend (evaluating Neural, LightGBM, 50/50, and
     fine blend grid) selected strictly on `val` (or non-human family-disjoint `xs_val`),
     then evaluated across all `test` and `xspecies_test` pairs.
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import lightgbm as lgb
import numpy as np
import polars as pl
import scipy.sparse as sp_sparse
from scipy.stats import ConstantInputWarning, rankdata, spearmanr
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.data import ALL_SPECIES, DATA_DIR, HEADLINE_SPECIES, load_families, load_split
from sl.eval import (
    MIN_NEG,
    MIN_POS,
    evaluate,
    fast_auprc,
    fast_auroc,
    lift_at_frac,
    matched_fitness_auroc,
    save_result,
)
from sl.features import load_gene_embeddings, load_gene_sets

warnings.filterwarnings("ignore", category=ConstantInputWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

torch.set_num_threads(6)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SVD_DIM = 64
TOP_SVD_LGB = 8
CSR_CHUNK = 65_536
ONTOLOGY_KINDS: tuple[str, ...] = ("go", "go_P", "go_F", "go_C", "interpro", "reactome", "kegg")


def set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Fast Sparse CSR Information Content (IC) Index & Universe Loader
# ---------------------------------------------------------------------------


@dataclass
class SparseICIndex:
    """Precomputed sparse CSR structures for exact C-speed pairwise IC similarities."""

    n_genes: int
    n_terms: int
    max_possible_ic: float
    w_sqrt_ic: sp_sparse.csr_matrix  # (N_genes, N_terms) entry = sqrt(IC(t))
    w_tfidf: sp_sparse.csr_matrix  # (N_genes, N_terms) row-unit L2 normalized IC vector
    term_cnt: np.ndarray  # (N_genes,) float32 term counts
    ic_sum: np.ndarray  # (N_genes,) float32 sum of IC(t) per gene


@dataclass
class SpeciesRawAnnotations:
    """Label-free, network-free static embeddings & ontology CSR indices for one species."""

    species: str
    genes: list[str]
    medcpt_raw: np.ndarray  # (N_genes, 768) float32 unit-normalized (0 if missing)
    medcpt_cov: np.ndarray  # (N_genes,) float32 {0.0, 1.0}
    gosvd_raw: np.ndarray  # (N_genes, 64) float32 unit-normalized (0 if missing)
    gosvd_cov: np.ndarray  # (N_genes,) float32 {0.0, 1.0}
    ontologies: dict[str, SparseICIndex]


@dataclass
class TrackFeatureSpace:
    """Leak-free projected embeddings & background normalizers for a specific track."""

    mask_gosvd: bool
    species_data: dict[str, dict[str, Any]]
    # Stacked global gene tensors for zero-copy neural mini-batch indexing
    global_med_svd: np.ndarray  # (N_total_genes, 64) float32
    global_go_svd: np.ndarray  # (N_total_genes, 64) float32
    sp_offsets: dict[str, int]


def _build_sparse_ic_index(
    genes: list[str],
    g2i: dict[str, int],
    gene_sets: dict[str, set[str]],
) -> SparseICIndex:
    """Build exact IC-weighted CSR matrices strictly from static gene annotations."""
    n_genes = len(genes)
    max_ic_bound = float(math.log(n_genes + 1.0)) if n_genes > 0 else 1.0
    if not gene_sets or n_genes == 0:
        empty = sp_sparse.csr_matrix((n_genes, 0), dtype=np.float32)
        z = np.zeros(n_genes, dtype=np.float32)
        return SparseICIndex(n_genes, 0, max_ic_bound, empty, empty, z, z)

    term_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for g, terms in gene_sets.items():
        gi = g2i.get(g)
        if gi is None or not terms:
            continue
        for t in terms:
            ti = term_to_idx.get(t)
            if ti is None:
                ti = len(term_to_idx)
                term_to_idx[t] = ti
            rows.append(gi)
            cols.append(ti)

    n_terms = len(term_to_idx)
    if n_terms == 0 or not rows:
        empty = sp_sparse.csr_matrix((n_genes, 0), dtype=np.float32)
        z = np.zeros(n_genes, dtype=np.float32)
        return SparseICIndex(n_genes, 0, max_ic_bound, empty, empty, z, z)

    ones = np.ones(len(rows), dtype=np.float32)
    b_mat = sp_sparse.coo_matrix(
        (ones, (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_genes, n_terms),
        dtype=np.float32,
    ).tocsr()
    # Deduplicate any accidental duplicate (gene, term) entries and clamp binary
    b_mat.sum_duplicates()
    b_mat.data.fill(1.0)
    b_mat.sort_indices()

    # Exact per-species Information Content: IC(t) = -log((count(t) + 1.0) / (N_genes + 1.0))
    df_t = np.asarray(b_mat.sum(axis=0)).ravel().astype(np.float64)
    ic = np.maximum(-np.log((df_t + 1.0) / (float(n_genes) + 1.0)), 1e-6).astype(np.float32)

    term_cnt = np.diff(b_mat.indptr).astype(np.float32)
    ic_sum = np.asarray(b_mat @ ic, dtype=np.float32).ravel()

    w_sqrt_ic = (b_mat @ sp_sparse.diags(np.sqrt(ic).astype(np.float32))).tocsr()
    w_sqrt_ic.sort_indices()

    w_ic = (b_mat @ sp_sparse.diags(ic)).tocsr()
    row_norms = np.sqrt(np.asarray(w_ic.power(2).sum(axis=1)).ravel())
    inv_norms = np.where(row_norms > 1e-12, 1.0 / np.maximum(row_norms, 1e-12), 0.0).astype(np.float32)
    w_tfidf = (sp_sparse.diags(inv_norms) @ w_ic).tocsr()
    w_tfidf.sort_indices()

    return SparseICIndex(
        n_genes=n_genes,
        n_terms=n_terms,
        max_possible_ic=max(max_ic_bound, 1e-6),
        w_sqrt_ic=w_sqrt_ic,
        w_tfidf=w_tfidf,
        term_cnt=term_cnt,
        ic_sum=ic_sum,
    )


def _load_go_aspect_sets() -> dict[str, dict[str, dict[str, set[str]]]]:
    """Load aspect-partitioned GO gene sets (`P`, `F`, `C`) from `go_clean.parquet` in one scan."""
    out: dict[str, dict[str, dict[str, set[str]]]] = {
        sp: {"P": {}, "F": {}, "C": {}} for sp in ALL_SPECIES
    }
    go_path = DATA_DIR / "features" / "go_clean.parquet"
    if not go_path.exists():
        return out
    schema = pl.scan_parquet(go_path).collect_schema()
    if "aspect" not in schema:
        return out

    df = (
        pl.scan_parquet(go_path)
        .filter(
            pl.col("species").is_in(ALL_SPECIES)
            & pl.col("aspect").is_in(["P", "F", "C"])
            & pl.col("gene_id").is_not_null()
            & pl.col("term").is_not_null()
        )
        .select(["species", "gene_id", "term", "aspect"])
        .collect()
    )
    for sp in ALL_SPECIES:
        sub = df.filter(pl.col("species") == sp)
        if sub.height == 0:
            continue
        for asp in ("P", "F", "C"):
            s_asp = sub.filter(pl.col("aspect") == asp)
            if s_asp.height == 0:
                continue
            target = out[sp][asp]
            for g, t in zip(s_asp["gene_id"].to_list(), s_asp["term"].to_list()):
                target.setdefault(g, set()).add(t)
    return out


def load_static_universe(
    splits: list[pl.DataFrame],
) -> tuple[dict[str, SpeciesRawAnnotations], pl.DataFrame]:
    """Load all static, network-free gene annotations and build fast Polars gene index."""
    t0 = time.perf_counter()
    # Collect all observed genes per species across split tables + annotation tables
    split_genes_by_sp: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    cat_genes = pl.concat(
        [
            pl.concat(
                [
                    df.select(["species", pl.col("gene_a").alias("gene")]),
                    df.select(["species", pl.col("gene_b").alias("gene")]),
                ]
            ).unique()
            for df in splits
        ]
    ).unique()
    for sp in ALL_SPECIES:
        sub = cat_genes.filter(pl.col("species") == sp)
        split_genes_by_sp[sp].update(sub["gene"].to_list())

    go_aspects_all = _load_go_aspect_sets()

    raw_by_sp: dict[str, SpeciesRawAnnotations] = {}
    index_frames: list[pl.DataFrame] = []
    global_offset = 0

    for sp_idx, sp in enumerate(ALL_SPECIES):
        go_sets = load_gene_sets(sp, "go")
        ipr_sets = load_gene_sets(sp, "interpro")
        rea_sets = load_gene_sets(sp, "reactome")
        keg_sets = load_gene_sets(sp, "kegg")

        emb_genes, raw_embs = load_gene_embeddings(sp, ["medcpt", "go_svd"])
        gene_universe = sorted(
            split_genes_by_sp[sp]
            | set(emb_genes)
            | set(go_sets.keys())
            | set(ipr_sets.keys())
            | set(rea_sets.keys())
            | set(keg_sets.keys())
        )
        g2i = {g: i for i, g in enumerate(gene_universe)}
        n_g = len(gene_universe)

        # Align MedCPT (768d) and GO_SVD (64d)
        e_g2i = {g: i for i, g in enumerate(emb_genes)}
        med_src = raw_embs.get("medcpt")
        med_dim = med_src.shape[1] if med_src is not None else 768
        med_mat = np.zeros((n_g, med_dim), dtype=np.float32)
        if med_src is not None:
            for gi, g in enumerate(gene_universe):
                ej = e_g2i.get(g)
                if ej is not None:
                    med_mat[gi] = med_src[ej]
        med_cov = (np.linalg.norm(med_mat, axis=1) > 0.5).astype(np.float32)

        go_src = raw_embs.get("go_svd")
        go_dim = go_src.shape[1] if go_src is not None else SVD_DIM
        go_mat = np.zeros((n_g, go_dim), dtype=np.float32)
        if go_src is not None:
            for gi, g in enumerate(gene_universe):
                ej = e_g2i.get(g)
                if ej is not None:
                    go_mat[gi] = go_src[ej]
        go_cov = (np.linalg.norm(go_mat, axis=1) > 0.5).astype(np.float32)

        ontologies = {
            "go": _build_sparse_ic_index(gene_universe, g2i, go_sets),
            "go_P": _build_sparse_ic_index(gene_universe, g2i, go_aspects_all[sp]["P"]),
            "go_F": _build_sparse_ic_index(gene_universe, g2i, go_aspects_all[sp]["F"]),
            "go_C": _build_sparse_ic_index(gene_universe, g2i, go_aspects_all[sp]["C"]),
            "interpro": _build_sparse_ic_index(gene_universe, g2i, ipr_sets),
            "reactome": _build_sparse_ic_index(gene_universe, g2i, rea_sets),
            "kegg": _build_sparse_ic_index(gene_universe, g2i, keg_sets),
        }

        raw_by_sp[sp] = SpeciesRawAnnotations(
            species=sp,
            genes=gene_universe,
            medcpt_raw=med_mat,
            medcpt_cov=med_cov,
            gosvd_raw=go_mat,
            gosvd_cov=go_cov,
            ontologies=ontologies,
        )

        local_ids = np.arange(n_g, dtype=np.int32)
        index_frames.append(
            pl.DataFrame(
                {
                    "species": [sp] * n_g,
                    "gene": gene_universe,
                    "sp_id": np.full(n_g, sp_idx, dtype=np.int16),
                    "local_gid": local_ids,
                    "global_gid": local_ids + global_offset,
                }
            )
        )
        global_offset += n_g

    gene_index_df = pl.concat(index_frames)
    dt = time.perf_counter() - t0
    print(
        f"[Universe] Loaded static network-free annotations across {len(ALL_SPECIES)} species "
        f"({global_offset:,d} genes) in {dt:.2f}s | device={DEVICE}"
    )
    return raw_by_sp, gene_index_df


def map_pairs_fast(df: pl.DataFrame, gene_index_df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Vectorized Polars Rust join mapping `(species, gene_a, gene_b)` to local & global indices."""
    ga_map = gene_index_df.select(
        [
            "species",
            pl.col("gene").alias("gene_a"),
            "sp_id",
            pl.col("local_gid").alias("ia"),
            pl.col("global_gid").alias("ga_glob"),
        ]
    )
    gb_map = gene_index_df.select(
        [
            "species",
            pl.col("gene").alias("gene_b"),
            pl.col("local_gid").alias("ib"),
            pl.col("global_gid").alias("gb_glob"),
        ]
    )
    joined = (
        df.select(["species", "gene_a", "gene_b"])
        .with_row_index("_ord")
        .join(ga_map, on=["species", "gene_a"], how="left")
        .join(gb_map, on=["species", "gene_b"], how="left")
        .sort("_ord")
    )
    return {
        "sp_id": joined["sp_id"].to_numpy(),
        "ia": joined["ia"].to_numpy(),
        "ib": joined["ib"].to_numpy(),
        "ga_glob": joined["ga_glob"].to_numpy(),
        "gb_glob": joined["gb_glob"].to_numpy(),
    }


# ---------------------------------------------------------------------------
# 2. Exact Vectorized Pairwise IC & BioText Feature Extraction
# ---------------------------------------------------------------------------


def _sparse_ic_chunk_metrics(
    idx: SparseICIndex,
    sa: np.ndarray,
    sb: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Compute exact symmetric IC similarity metrics for a chunk `(sa, sb)` in C-speed CSR."""
    m = len(sa)
    if idx.n_terms == 0 or m == 0:
        z = np.zeros(m, dtype=np.float32)
        return z, z, z, z, z, z, z, z, z, z, z, z, z

    ca = idx.term_cnt[sa]
    cb = idx.term_cnt[sb]
    both_ann = ((ca > 0.0) & (cb > 0.0)).astype(np.float32)
    min_c = np.minimum(ca, cb)
    max_c = np.maximum(ca, cb)
    sum_c = ca + cb
    log_min_c = np.log1p(min_c)
    log_max_c = np.log1p(max_c)
    log_sum_c = np.log1p(sum_c)

    # Elementwise product of sqrt(IC) CSR rows -> nonzeros are exact {IC(t) : t in A & B}!
    prod = idx.w_sqrt_ic[sa].multiply(idx.w_sqrt_ic[sb]).tocsr()
    nnz_row = np.diff(prod.indptr)
    has_inter = nnz_row > 0
    inter_cnt = nnz_row.astype(np.float32)

    if len(prod.data) > 0:
        safe_ptr = np.minimum(prod.indptr[:-1], len(prod.data) - 1)
        raw_sum_ic = np.add.reduceat(prod.data, safe_ptr)
        raw_max_ic = np.maximum.reduceat(prod.data, safe_ptr)
        inter_ic = np.where(has_inter, raw_sum_ic, 0.0).astype(np.float32)
        resnik_max = np.where(has_inter, raw_max_ic, 0.0).astype(np.float32)
    else:
        inter_ic = np.zeros(m, dtype=np.float32)
        resnik_max = np.zeros(m, dtype=np.float32)

    resnik_norm = np.clip(resnik_max / idx.max_possible_ic, 0.0, 1.5).astype(np.float32)
    log_sum_ic = np.log1p(np.maximum(inter_ic, 0.0))

    ica = idx.ic_sum[sa]
    icb = idx.ic_sum[sb]
    sum_ic_ab = ica + icb
    union_ic = np.maximum(sum_ic_ab - inter_ic, 0.0)

    ic_jaccard = np.where(union_ic > 1e-8, inter_ic / np.maximum(union_ic, 1e-8), 0.0).astype(np.float32)
    ic_jaccard = np.clip(ic_jaccard, 0.0, 1.0)

    lin_sim = np.where(sum_ic_ab > 1e-8, (2.0 * inter_ic) / np.maximum(sum_ic_ab, 1e-8), 0.0).astype(np.float32)
    lin_sim = np.clip(lin_sim, 0.0, 1.0)

    # Schlicker Relevance Similarity: Lin(A, B) * (1 - p(MICA)) = Lin(A, B) * (1 - exp(-max_IC))
    schlicker_rel = (lin_sim * (1.0 - np.exp(-np.maximum(resnik_max, 0.0)))).astype(np.float32)

    tfidf_cos = np.asarray(idx.w_tfidf[sa].multiply(idx.w_tfidf[sb]).sum(axis=1)).ravel().astype(np.float32)
    tfidf_cos = np.clip(tfidf_cos, 0.0, 1.0)

    union_cnt = np.maximum(sum_c - inter_cnt, 0.0)
    jaccard = np.where(union_cnt > 0.5, inter_cnt / np.maximum(union_cnt, 1.0), 0.0).astype(np.float32)
    overlap = np.where(min_c > 0.5, inter_cnt / np.maximum(min_c, 1.0), 0.0).astype(np.float32)

    return (
        both_ann,
        resnik_max,
        resnik_norm,
        log_sum_ic,
        ic_jaccard,
        lin_sim,
        schlicker_rel,
        tfidf_cos,
        jaccard,
        overlap,
        log_min_c,
        log_max_c,
        log_sum_c,
    )


def _compute_species_raw_scalars(
    sp_raw: SpeciesRawAnnotations,
    sp_proj: dict[str, Any],
    ia: np.ndarray,
    ib: np.ndarray,
    mask_gosvd: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact symmetric scalar semantic features (65 base cols) + LGB SVD extras (28 cols).

    Returns:
      base_scalars: (M, 65) float32 (before appending 5 background z-calibrated cols -> 70 cols)
      svd_lgb_feats: (M, 28) float32 symmetric SVD interaction summaries for LightGBM
    """
    n = len(ia)
    base_out = np.empty((n, 65), dtype=np.float32)
    svd_extra = np.empty((n, 28), dtype=np.float32)

    med_raw = sp_raw.medcpt_raw
    med_cov = sp_raw.medcpt_cov
    med_cent = sp_proj["med_cent"]
    med_svd = sp_proj["med_svd"]
    med_svd_u = sp_proj["med_svd_unit"]

    go_raw = sp_raw.gosvd_raw
    go_cov = sp_raw.gosvd_cov
    go_cent = sp_proj["go_cent"]
    go_svd = sp_proj["go_svd"]

    ont = sp_raw.ontologies

    for start in range(0, n, CSR_CHUNK):
        end = min(n, start + CSR_CHUNK)
        sa = ia[start:end]
        sb = ib[start:end]

        # --- 1. Universal MedCPT 768d + shared 64d SVD features (8 cols: 0..8) ---
        mca = med_cov[sa]
        mcb = med_cov[sb]
        m_both = mca * mcb
        m_mean = 0.5 * (mca + mcb)

        ra, rb = med_raw[sa], med_raw[sb]
        m_cos_raw = m_both * (ra * rb).sum(axis=1)
        diff_r = ra - rb
        m_l2_raw = m_both * np.sqrt(np.maximum((diff_r * diff_r).sum(axis=1), 0.0))

        ca_m, cb_m = med_cent[sa], med_cent[sb]
        m_cos_cent = m_both * (ca_m * cb_m).sum(axis=1)
        diff_c = ca_m - cb_m
        m_l2_cent = m_both * np.sqrt(np.maximum((diff_c * diff_c).sum(axis=1), 0.0))

        sua, sub_u = med_svd_u[sa], med_svd_u[sb]
        m_svd_cos = m_both * (sua * sub_u).sum(axis=1)
        sa_v, sb_v = med_svd[sa], med_svd[sb]
        diff_s = sa_v - sb_v
        m_svd_l2 = m_both * np.sqrt(np.maximum((diff_s * diff_s).sum(axis=1), 0.0))

        base_out[start:end, 0] = m_both
        base_out[start:end, 1] = m_mean
        base_out[start:end, 2] = m_cos_raw
        base_out[start:end, 3] = m_l2_raw
        base_out[start:end, 4] = m_cos_cent
        base_out[start:end, 5] = m_l2_cent
        base_out[start:end, 6] = m_svd_cos
        base_out[start:end, 7] = m_svd_l2

        # --- 2. GO_SVD 64d features (4 cols: 8..12; strictly zeroed in xspecies) ---
        if mask_gosvd:
            base_out[start:end, 8:12] = 0.0
        else:
            gca, gcb = go_cov[sa], go_cov[sb]
            g_both = gca * gcb
            gra, grb = go_raw[sa], go_raw[sb]
            g_cos_raw = g_both * (gra * grb).sum(axis=1)
            diff_gr = gra - grb
            g_l2_raw = g_both * np.sqrt(np.maximum((diff_gr * diff_gr).sum(axis=1), 0.0))
            gca_c, gcb_c = go_cent[sa], go_cent[sb]
            g_cos_cent = g_both * (gca_c * gcb_c).sum(axis=1)
            base_out[start:end, 8] = g_both
            base_out[start:end, 9] = g_cos_raw
            base_out[start:end, 10] = g_l2_raw
            base_out[start:end, 11] = g_cos_cent

        # --- 3. Full Exact GO IC Semantic Suite (13 cols: 12..25) ---
        go_m = _sparse_ic_chunk_metrics(ont["go"], sa, sb)
        for j, arr in enumerate(go_m):
            base_out[start:end, 12 + j] = arr
        go_ic_jac = go_m[4]

        # --- 4. Aspect-Specific GO IC Suites (`go_P`, `go_F`, `go_C`, 5 cols each: 25..40) ---
        col_ptr = 25
        aspect_ic_jac: dict[str, np.ndarray] = {}
        for asp_key in ("go_P", "go_F", "go_C"):
            am = _sparse_ic_chunk_metrics(ont[asp_key], sa, sb)
            # [resnik_norm, ic_jaccard, lin_sim, tfidf_cos, log_min_c]
            base_out[start:end, col_ptr + 0] = am[2]
            base_out[start:end, col_ptr + 1] = am[4]
            base_out[start:end, col_ptr + 2] = am[5]
            base_out[start:end, col_ptr + 3] = am[7]
            base_out[start:end, col_ptr + 4] = am[10]
            aspect_ic_jac[asp_key] = am[4]
            col_ptr += 5

        # --- 5. Cross-Aspect Redundancy & Buffering Interactions (3 cols: 40..43) ---
        bp_jac = aspect_ic_jac["go_P"]
        mf_jac = aspect_ic_jac["go_F"]
        cc_jac = aspect_ic_jac["go_C"]
        base_out[start:end, 40] = bp_jac * mf_jac  # functional isozyme redundancy
        base_out[start:end, 41] = bp_jac - mf_jac  # parallel pathway buffering (same BP, distinct MF)
        base_out[start:end, 42] = bp_jac * cc_jac  # co-localized biological process

        # --- 6. InterPro, Reactome, KEGG IC Suites (6 cols each = 18 cols: 43..61) ---
        col_ptr = 43
        ont_ic_jac: dict[str, np.ndarray] = {}
        for okind in ("interpro", "reactome", "kegg"):
            om = _sparse_ic_chunk_metrics(ont[okind], sa, sb)
            # [both_ann, resnik_norm, ic_jaccard, tfidf_cos, jaccard, log_sum_c]
            base_out[start:end, col_ptr + 0] = om[0]
            base_out[start:end, col_ptr + 1] = om[2]
            base_out[start:end, col_ptr + 2] = om[4]
            base_out[start:end, col_ptr + 3] = om[7]
            base_out[start:end, col_ptr + 4] = om[8]
            base_out[start:end, col_ptr + 5] = om[12]
            ont_ic_jac[okind] = om[4]
            col_ptr += 6

        # --- 7. Cross-Ontology Multimodal Synergies (4 cols: 61..65) ---
        pos_med_cos = np.maximum(m_cos_cent, 0.0)
        ipr_jac = ont_ic_jac["interpro"]
        base_out[start:end, 61] = pos_med_cos * go_ic_jac
        base_out[start:end, 62] = ipr_jac * pos_med_cos
        base_out[start:end, 63] = ipr_jac * mf_jac
        base_out[start:end, 64] = np.maximum(ont_ic_jac["reactome"], ont_ic_jac["kegg"])

        # --- LightGBM Symmetric Low-Rank SVD Interaction Features (28 cols) ---
        prod_med = sa_v * sb_v
        abs_med = np.abs(diff_s)
        svd_extra[start:end, 0:TOP_SVD_LGB] = prod_med[:, :TOP_SVD_LGB]
        svd_extra[start:end, TOP_SVD_LGB : 2 * TOP_SVD_LGB] = abs_med[:, :TOP_SVD_LGB]
        svd_extra[start:end, 16] = abs_med.sum(axis=1) * m_both
        svd_extra[start:end, 17] = prod_med.max(axis=1) * m_both
        svd_extra[start:end, 18] = prod_med.min(axis=1) * m_both

        if mask_gosvd:
            svd_extra[start:end, 19:28] = 0.0
        else:
            ga_v, gb_v = go_svd[sa], go_svd[sb]
            prod_go = ga_v * gb_v
            abs_go = np.abs(ga_v - gb_v)
            svd_extra[start:end, 19 : 19 + TOP_SVD_LGB] = prod_go[:, :TOP_SVD_LGB]
            svd_extra[start:end, 27] = abs_go.sum(axis=1) * g_both

    return base_out, svd_extra


# Indices of the 5 key similarities calibrated against each species' unlabeled random-pair background:
# [med_cos_cent (4), go_ic_jaccard (16), go_tfidf_cos (19), go_P_ic_jaccard (26), interpro_ic_jaccard (45)]
BG_CAL_COLS = np.array([4, 16, 19, 26, 45], dtype=np.int32)
TOTAL_SCALAR_DIM = 70
TOTAL_LGB_DIM = TOTAL_SCALAR_DIM + 28  # 98


def fit_track_feature_space(
    raw_by_sp: dict[str, SpeciesRawAnnotations],
    fit_gene_masks: dict[str, np.ndarray],
    svd_fit_species: tuple[str, ...],
    mask_gosvd: bool,
    seed: int = 42,
) -> TrackFeatureSpace:
    """Fit ONE shared 64d MedCPT TruncatedSVD + per-species unlabeled background stats leak-free."""
    rng = np.random.default_rng(seed)

    # 1. Gather non-holdout MedCPT 768d vectors across `svd_fit_species` for ONE shared 64d SVD
    med_blocks: list[np.ndarray] = []
    for sp in svd_fit_species:
        sp_raw = raw_by_sp[sp]
        valid = fit_gene_masks[sp] & (sp_raw.medcpt_cov > 0.5)
        if int(valid.sum()) > 0:
            med_blocks.append(sp_raw.medcpt_raw[valid])
    med_concat = np.vstack(med_blocks)
    if med_concat.shape[0] <= SVD_DIM:
        raise RuntimeError(f"Insufficient MedCPT fit genes: {med_concat.shape[0]}")

    shared_med_svd = TruncatedSVD(n_components=SVD_DIM, random_state=seed)
    shared_med_svd.fit(med_concat)
    med_fit_proj = shared_med_svd.transform(med_concat).astype(np.float32)
    shared_med_std = np.maximum(med_fit_proj.std(axis=0, keepdims=True), 1e-5).astype(np.float32)

    species_data: dict[str, dict[str, Any]] = {}
    global_med_list: list[np.ndarray] = []
    global_go_list: list[np.ndarray] = []
    sp_offsets: dict[str, int] = {}
    offset = 0

    for sp in ALL_SPECIES:
        sp_raw = raw_by_sp[sp]
        n_g = len(sp_raw.genes)
        fmask = fit_gene_masks[sp]

        # Per-species MedCPT mean-centering (strictly on non-holdout / unlabeled fit genes)
        m_valid = fmask & (sp_raw.medcpt_cov > 0.5)
        if int(m_valid.sum()) >= 8:
            mu_med = sp_raw.medcpt_raw[m_valid].mean(axis=0, keepdims=True)
        else:
            all_cov = sp_raw.medcpt_cov > 0.5
            mu_med = (
                sp_raw.medcpt_raw[all_cov].mean(axis=0, keepdims=True)
                if int(all_cov.sum()) > 0
                else np.zeros((1, sp_raw.medcpt_raw.shape[1]), dtype=np.float32)
            )
        med_cent = sp_raw.medcpt_raw - mu_med
        c_norm = np.maximum(np.linalg.norm(med_cent, axis=1, keepdims=True), 1e-8)
        med_cent = np.where(sp_raw.medcpt_cov[:, None] > 0.5, med_cent / c_norm, 0.0).astype(np.float32)

        # Project all species into the SAME shared 64d MedCPT SVD space
        med_svd_raw = shared_med_svd.transform(sp_raw.medcpt_raw).astype(np.float32)
        med_svd = np.clip(med_svd_raw / shared_med_std, -6.0, 6.0) * sp_raw.medcpt_cov[:, None]
        med_svd = med_svd.astype(np.float32)
        u_norm = np.maximum(np.linalg.norm(med_svd, axis=1, keepdims=True), 1e-8)
        med_svd_unit = np.where(sp_raw.medcpt_cov[:, None] > 0.5, med_svd / u_norm, 0.0).astype(np.float32)

        # Per-species GO_SVD centering & scaling (strictly zero-masked when `mask_gosvd=True`)
        if mask_gosvd:
            go_cent = np.zeros_like(sp_raw.gosvd_raw, dtype=np.float32)
            go_svd = np.zeros((n_g, SVD_DIM), dtype=np.float32)
        else:
            g_valid = fmask & (sp_raw.gosvd_cov > 0.5)
            if int(g_valid.sum()) >= 8:
                mu_go = sp_raw.gosvd_raw[g_valid].mean(axis=0, keepdims=True)
                std_go = np.maximum(sp_raw.gosvd_raw[g_valid].std(axis=0, keepdims=True), 1e-4)
            else:
                mu_go = np.zeros((1, SVD_DIM), dtype=np.float32)
                std_go = np.ones((1, SVD_DIM), dtype=np.float32)
            go_cent = sp_raw.gosvd_raw - mu_go
            gc_norm = np.maximum(np.linalg.norm(go_cent, axis=1, keepdims=True), 1e-8)
            go_cent = np.where(sp_raw.gosvd_cov[:, None] > 0.5, go_cent / gc_norm, 0.0).astype(np.float32)
            go_svd = np.clip((sp_raw.gosvd_raw - mu_go) / std_go, -6.0, 6.0) * sp_raw.gosvd_cov[:, None]
            go_svd = go_svd.astype(np.float32)

        sp_proj: dict[str, Any] = {
            "med_cent": med_cent,
            "med_svd": med_svd,
            "med_svd_unit": med_svd_unit,
            "go_cent": go_cent,
            "go_svd": go_svd,
        }

        # Unsupervised random-pair background calibration strictly over `fmask` genes (zero SL labels!)
        cand_idx = np.flatnonzero(fmask)
        if len(cand_idx) < 32:
            cand_idx = np.arange(n_g, dtype=np.int32)
        n_bg = min(24_576, max(2_048, len(cand_idx) * 2))
        ra = cand_idx[rng.integers(0, len(cand_idx), size=n_bg)]
        rb = cand_idx[rng.integers(0, len(cand_idx), size=n_bg)]
        neq = ra != rb
        ra, rb = ra[neq], rb[neq]
        bg_base, _ = _compute_species_raw_scalars(sp_raw, sp_proj, ra, rb, mask_gosvd=mask_gosvd)
        bg_slice = bg_base[:, BG_CAL_COLS]
        sp_proj["bg_mean"] = bg_slice.mean(axis=0).astype(np.float32)
        sp_proj["bg_std"] = np.maximum(bg_slice.std(axis=0), 1e-3).astype(np.float32)

        species_data[sp] = sp_proj
        sp_offsets[sp] = offset
        global_med_list.append(med_svd)
        global_go_list.append(go_svd)
        offset += n_g

    return TrackFeatureSpace(
        mask_gosvd=mask_gosvd,
        species_data=species_data,
        global_med_svd=np.vstack(global_med_list).astype(np.float32),
        global_go_svd=np.vstack(global_go_list).astype(np.float32),
        sp_offsets=sp_offsets,
    )


def extract_pair_features(
    mapped: dict[str, np.ndarray],
    raw_by_sp: dict[str, SpeciesRawAnnotations],
    space: TrackFeatureSpace,
    swap_ab: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(ga_glob, gb_glob, scalar_70, lgb_98)` aligned to `mapped` rows."""
    n = len(mapped["ia"])
    ia = mapped["ib"] if swap_ab else mapped["ia"]
    ib = mapped["ia"] if swap_ab else mapped["ib"]
    ga_glob = mapped["gb_glob"] if swap_ab else mapped["ga_glob"]
    gb_glob = mapped["ga_glob"] if swap_ab else mapped["gb_glob"]
    sp_id = mapped["sp_id"]

    scalars = np.empty((n, TOTAL_SCALAR_DIM), dtype=np.float32)
    lgb_mat = np.empty((n, TOTAL_LGB_DIM), dtype=np.float32)

    for s_idx, sp in enumerate(ALL_SPECIES):
        rows = np.flatnonzero(sp_id == s_idx)
        if len(rows) == 0:
            continue
        sp_raw = raw_by_sp[sp]
        sp_proj = space.species_data[sp]
        base_65, svd_28 = _compute_species_raw_scalars(
            sp_raw,
            sp_proj,
            ia[rows],
            ib[rows],
            mask_gosvd=space.mask_gosvd,
        )
        bg_z = np.clip(
            (base_65[:, BG_CAL_COLS] - sp_proj["bg_mean"][None, :]) / sp_proj["bg_std"][None, :],
            -6.0,
            8.0,
        ).astype(np.float32)

        scalars[rows, :65] = base_65
        scalars[rows, 65:70] = bg_z

        lgb_mat[rows, :65] = base_65
        lgb_mat[rows, 65:70] = bg_z
        lgb_mat[rows, 70:98] = svd_28

    scalars = np.nan_to_num(scalars, nan=0.0, posinf=10.0, neginf=-10.0)
    lgb_mat = np.nan_to_num(lgb_mat, nan=0.0, posinf=10.0, neginf=-10.0)
    return ga_glob, gb_glob, scalars, lgb_mat


# ---------------------------------------------------------------------------
# 3. Balanced + Fitness-Matched & Semantic-Hard Negative Sampling
# ---------------------------------------------------------------------------


@dataclass
class SampledTrainDataset:
    df_sub: pl.DataFrame
    ga_glob: np.ndarray
    gb_glob: np.ndarray
    scalars_norm: np.ndarray  # (N, 70) standardized float32 for neural net
    lgb_mat: np.ndarray  # (N, 98) raw float32 for LightGBM
    y: np.ndarray  # (N,) float32 {0, 1}
    z_neg_epi: np.ndarray  # (N,) float32 within-screen standardized -epistasis
    sample_weight: np.ndarray  # (N,) float32 species- & class-balanced weights
    sc_mean: np.ndarray  # (1, 70) float32
    sc_std: np.ndarray  # (1, 70) float32


def build_training_dataset(
    train_df: pl.DataFrame,
    gene_index_df: pl.DataFrame,
    raw_by_sp: dict[str, SpeciesRawAnnotations],
    space: TrackFeatureSpace,
    species_target_share: dict[str, float],
    neg_per_pos: int = 6,
    seed: int = 42,
) -> SampledTrainDataset:
    """Construct balanced + fitness-matched & semantic-hard negative training pool per screen."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Pre-map all train rows in Polars Rust (<0.08s) so semantic hardness is O(1) lookup
    mapped_all = map_pairs_fast(train_df, gene_index_df)
    med_u_all = space.global_med_svd

    y_all = train_df["label"].to_numpy().astype(np.int8)
    epi_all = train_df["score"].to_numpy().astype(np.float32)
    fa_all = train_df["fit_a"].fill_null(np.nan).to_numpy().astype(np.float32)
    fb_all = train_df["fit_b"].fill_null(np.nan).to_numpy().astype(np.float32)

    df_idx = train_df.select(["species", "source", "context"]).with_row_index("_idx")
    chosen_indices: list[np.ndarray] = []
    chosen_zepi: list[np.ndarray] = []

    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["_idx"].to_numpy()
        ys = y_all[idx]
        neg_epi_s = -epi_all[idx]

        # Within-screen robust standardization of -epistasis (strictly from train screen!)
        med_e = float(np.median(neg_epi_s))
        q75, q25 = np.percentile(neg_epi_s, [75.0, 25.0])
        iqr_std = max(float((q75 - q25) / 1.349), float(np.std(neg_epi_s)), 1e-4)
        z_epi_screen = np.clip((neg_epi_s - med_e) / iqr_std, -5.0, 5.5).astype(np.float32)

        pos_loc = np.flatnonzero(ys == 1)
        neg_loc = np.flatnonzero(ys == 0)
        if len(pos_loc) == 0:
            # Tiny screen with no positives: keep small random slice for continuous epistasis
            k_keep = min(len(neg_loc), 64)
            if k_keep > 0:
                sel = rng.choice(neg_loc, size=k_keep, replace=False)
                chosen_indices.append(idx[sel])
                chosen_zepi.append(z_epi_screen[sel])
            continue

        target_neg = min(len(neg_loc), len(pos_loc) * neg_per_pos)
        if target_neg == len(neg_loc):
            sel_loc = np.concatenate([pos_loc, neg_loc])
            chosen_indices.append(idx[sel_loc])
            chosen_zepi.append(z_epi_screen[sel_loc])
            continue

        # 1) 55% fitness-matched within-screen negatives (de-confounds single-gene essentiality!)
        n_fit_target = int(round(target_neg * 0.55))
        used_neg_mask = np.zeros(len(neg_loc), dtype=bool)
        fa_s, fb_s = fa_all[idx], fb_all[idx]
        valid_fit = np.isfinite(fa_s) & np.isfinite(fb_s)

        if n_fit_target > 0 and valid_fit[pos_loc].sum() >= 5 and valid_fit[neg_loc].sum() >= 20:
            f_lo = np.minimum(fa_s, fb_s)
            f_hi = np.maximum(fa_s, fb_s)
            v_all = valid_fit
            q_lo = np.unique(np.quantile(f_lo[v_all], np.linspace(0.0, 1.0, 9)[1:-1]))
            q_hi = np.unique(np.quantile(f_hi[v_all], np.linspace(0.0, 1.0, 9)[1:-1]))
            bins_all = np.searchsorted(q_lo, f_lo, side="right") * 10 + np.searchsorted(q_hi, f_hi, side="right")

            pos_bins = bins_all[pos_loc[valid_fit[pos_loc]]]
            uniq_b, b_counts = np.unique(pos_bins, return_counts=True)
            neg_bins = bins_all[neg_loc]
            neg_v = valid_fit[neg_loc]
            tot_pb = max(int(b_counts.sum()), 1)

            for b_val, p_cnt in zip(uniq_b, b_counts):
                want = int(round(n_fit_target * (float(p_cnt) / tot_pb)))
                if want <= 0:
                    continue
                cand = np.flatnonzero(neg_v & (~used_neg_mask) & (neg_bins == b_val))
                if len(cand) == 0:
                    continue
                take = cand if len(cand) <= want else rng.choice(cand, size=want, replace=False)
                used_neg_mask[take] = True

        # 2) 20% semantic-hard within-screen negatives (high MedCPT / GO coverage non-SL pairs)
        n_hard_target = int(round(target_neg * 0.20))
        rem_cand = np.flatnonzero(~used_neg_mask)
        if n_hard_target > 0 and len(rem_cand) > n_hard_target:
            pool_sub = (
                rem_cand
                if len(rem_cand) <= n_hard_target * 8
                else rng.choice(rem_cand, size=n_hard_target * 8, replace=False)
            )
            neg_rows_global = idx[neg_loc[pool_sub]]
            ga_g = mapped_all["ga_glob"][neg_rows_global]
            gb_g = mapped_all["gb_glob"][neg_rows_global]
            sim_proxy = (med_u_all[ga_g, :16] * med_u_all[gb_g, :16]).sum(axis=1)
            sp_go_cnt = raw_by_sp[sp].ontologies["go"].term_cnt
            ia_l = mapped_all["ia"][neg_rows_global]
            ib_l = mapped_all["ib"][neg_rows_global]
            go_cov_proxy = ((sp_go_cnt[ia_l] > 0) & (sp_go_cnt[ib_l] > 0)).astype(np.float32) * 0.5
            hardness = sim_proxy + go_cov_proxy + rng.normal(0.0, 0.15, size=len(pool_sub)).astype(np.float32)
            top_k = np.argpartition(-hardness, n_hard_target - 1)[:n_hard_target]
            used_neg_mask[pool_sub[top_k]] = True

        # 3) Fill remaining quota with uniform random within-screen negatives
        still_need = target_neg - int(used_neg_mask.sum())
        if still_need > 0:
            rem2 = np.flatnonzero(~used_neg_mask)
            take2 = rem2 if len(rem2) <= still_need else rng.choice(rem2, size=still_need, replace=False)
            used_neg_mask[take2] = True

        sel_neg_loc = neg_loc[used_neg_mask]
        sel_loc = np.concatenate([pos_loc, sel_neg_loc])
        chosen_indices.append(idx[sel_loc])
        chosen_zepi.append(z_epi_screen[sel_loc])

    keep_idx = np.concatenate(chosen_indices)
    z_neg_epi = np.concatenate(chosen_zepi).astype(np.float32)

    order = np.argsort(keep_idx)
    keep_idx = keep_idx[order]
    z_neg_epi = z_neg_epi[order]

    df_sub = train_df[keep_idx]
    mapped_sub = {k: v[keep_idx] for k, v in mapped_all.items()}
    ga_glob, gb_glob, scalars_raw, lgb_mat = extract_pair_features(
        mapped_sub, raw_by_sp, space, swap_ab=False
    )

    y_sub = df_sub["label"].to_numpy().astype(np.float32)
    sp_sub = df_sub["species"].to_numpy()

    # Fit StandardScaler strictly on `train` pair features (zero val/test leakage!)
    sc_mean = scalars_raw.mean(axis=0, keepdims=True).astype(np.float32)
    sc_std = np.maximum(scalars_raw.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    if space.mask_gosvd:
        sc_mean[:, 8:12] = 0.0
        sc_std[:, 8:12] = 1.0
    scalars_norm = np.clip((scalars_raw - sc_mean) / sc_std, -6.0, 6.0).astype(np.float32)
    if space.mask_gosvd:
        scalars_norm[:, 8:12] = 0.0

    # Compute species-balanced & class-balanced sample weights
    sample_w = np.ones(len(df_sub), dtype=np.float32)
    for sp, target_share in species_target_share.items():
        m_sp = sp_sub == sp
        n_sp = int(m_sp.sum())
        if n_sp == 0:
            continue
        pos_m = m_sp & (y_sub > 0.5)
        neg_m = m_sp & (y_sub <= 0.5)
        n_p = max(int(pos_m.sum()), 1)
        n_n = max(int(neg_m.sum()), 1)
        # Within each species, allocate 45% weight mass to positives and 55% to negatives
        sample_w[pos_m] = float(target_share * 0.45 / n_p)
        sample_w[neg_m] = float(target_share * 0.55 / n_n)
    sample_w *= float(len(df_sub) / max(float(sample_w.sum()), 1e-8))

    dt = time.perf_counter() - t0
    print(
        f"[TrainPool] Sampled {len(df_sub):,d} pairs (pos={int(y_sub.sum()):,d}, "
        f"neg={int((y_sub == 0).sum()):,d}) + extracted {TOTAL_LGB_DIM} semantic features in {dt:.2f}s"
    )
    return SampledTrainDataset(
        df_sub=df_sub,
        ga_glob=ga_glob,
        gb_glob=gb_glob,
        scalars_norm=scalars_norm,
        lgb_mat=lgb_mat,
        y=y_sub,
        z_neg_epi=z_neg_epi,
        sample_weight=sample_w,
        sc_mean=sc_mean,
        sc_std=sc_std,
    )


# ---------------------------------------------------------------------------
# 4. Evaluation & Per-Species Rank Normalization Helpers
# ---------------------------------------------------------------------------


def score_dataframe(df: pl.DataFrame, preds: np.ndarray) -> dict[str, Any]:
    """Fast in-memory SLB 1 evaluator mirroring `sl.eval.evaluate` for any split/subset DataFrame."""
    pred_arr = np.nan_to_num(np.asarray(preds, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    by_species: dict[str, list[dict[str, float]]] = {}
    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        y = y_all[idx]
        pos = int(y.sum())
        neg = len(y) - pos
        if pos < MIN_POS or neg < MIN_NEG:
            continue
        p = pred_arr[idx]
        auroc = fast_auroc(y, p)
        mf = matched_fitness_auroc(y, p, fa_all[idx], fb_all[idx])
        auprc = fast_auprc(y, p)
        lift1 = lift_at_frac(y, p, 0.01)
        rho = float(spearmanr(p, -epi_all[idx]).statistic)
        if not np.isfinite(rho):
            rho = 0.0
        np_mask = ~para_all[idx]
        np_y = y[np_mask]
        np_auroc = (
            fast_auroc(np_y, p[np_mask])
            if int(np_y.sum()) >= MIN_POS and (len(np_y) - int(np_y.sum())) >= MIN_NEG
            else float("nan")
        )
        by_species.setdefault(sp, []).append(
            {
                "pos": pos,
                "auroc": auroc,
                "mf_auroc": mf,
                "nonpara_auroc": np_auroc,
                "auprc": auprc,
                "lift_1pct": lift1,
                "spearman": rho,
            }
        )

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    sp_summary: dict[str, dict[str, float]] = {}
    for sp, s_list in sorted(by_species.items()):
        sp_summary[sp] = {}
        for m in metrics:
            valid = [(r[m], math.sqrt(r["pos"])) for r in s_list if np.isfinite(r[m]) and r["pos"] > 0]
            sp_summary[sp][m] = (
                float(np.average([v for v, _ in valid], weights=[w for _, w in valid]))
                if valid
                else float("nan")
            )
        sp_summary[sp]["n_screens"] = len(s_list)
        sp_summary[sp]["pos"] = int(sum(r["pos"] for r in s_list))

    present_hl = [sp for sp in HEADLINE_SPECIES if sp in sp_summary]
    use_sps = present_hl if present_hl else sorted(sp_summary.keys())
    headline = {
        m: float(np.nanmean([sp_summary[sp][m] for sp in use_sps])) if use_sps else float("nan")
        for m in metrics
    }
    return {"headline": headline, "species": sp_summary}


def composite_val_score(res: dict[str, Any]) -> float:
    """Validation selection objective aligned with SLB 1 headline metrics."""
    hl = res["headline"]
    auroc = hl.get("auroc", 0.5)
    mf = hl.get("mf_auroc", auroc)
    nonpara = hl.get("nonpara_auroc", auroc)
    rho = hl.get("spearman", 0.0)
    if not np.isfinite(mf):
        mf = auroc
    if not np.isfinite(nonpara):
        nonpara = auroc
    if not np.isfinite(rho):
        rho = 0.0
    return float(0.55 * auroc + 0.25 * mf + 0.12 * nonpara + 0.08 * rho)


def rank_normalize_by_species(scores: np.ndarray, sp_ids: np.ndarray) -> np.ndarray:
    """Tie-aware uniform rank normalization in (0, 1) within each species (exact symmetric)."""
    out = np.empty(len(scores), dtype=np.float64)
    for sid in np.unique(sp_ids):
        mask = sp_ids == sid
        sub = np.nan_to_num(scores[mask], nan=0.0, posinf=1e6, neginf=-1e6)
        n = len(sub)
        if n <= 1:
            out[mask] = 0.5
        else:
            out[mask] = rankdata(sub, method="average") / float(n + 1.0)
    return out


# ---------------------------------------------------------------------------
# 5. Symmetric SLxGO Neural Cross-Encoder
# ---------------------------------------------------------------------------


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.fc1(F.gelu(self.norm1(x))))
        h = self.drop(self.fc2(F.gelu(self.norm2(h))))
        return x + h


class SLxGONeuralCrossEncoder(nn.Module):
    """Strictly symmetric SLxGO Cross-Encoder over MedCPT, GO SVD, and exact IC semantics.

    Guarantees exact permutation invariance: `forward(A, B) == forward(B, A)`.
    """

    def __init__(
        self,
        svd_dim: int = SVD_DIM,
        scalar_dim: int = TOTAL_SCALAR_DIM,
        lat_dim: int = 64,
        cross_rank: int = 32,
        trunk_dim: int = 256,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        # Coverage-gated shared gene encoders so missing modalities map to exact 0
        self.med_enc = nn.Sequential(
            nn.Linear(svd_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, lat_dim),
            nn.LayerNorm(lat_dim),
            nn.GELU(),
        )
        self.go_enc = nn.Sequential(
            nn.Linear(svd_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, lat_dim),
            nn.LayerNorm(lat_dim),
            nn.GELU(),
        )

        # Symmetric low-rank bilinear & cross-modal BioText <-> GO projections
        self.med_bilin = nn.Linear(lat_dim, cross_rank, bias=False)
        self.go_bilin = nn.Linear(lat_dim, cross_rank, bias=False)

        self.ic_enc = nn.Sequential(
            nn.Linear(scalar_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Total symmetric input:
        # [med_a+med_b, |med_a-med_b|, med_a*med_b] (3 * svd_dim)
        # + [go_a+go_b, |go_a-go_b|, go_a*go_b] (3 * svd_dim)
        # + latent symmetric med & go (6 * lat_dim)
        # + within- & cross-modality bilinear (3 * cross_rank)
        # + raw scalar_ic + encoded scalar_ic (scalar_dim + 128)
        in_dim = (
            6 * svd_dim
            + 6 * lat_dim
            + 3 * cross_rank
            + scalar_dim
            + 128
        )

        self.trunk_in = nn.Sequential(
            nn.Linear(in_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = ResidualMLPBlock(trunk_dim, dropout=dropout)
        self.block2 = ResidualMLPBlock(trunk_dim, dropout=dropout)
        self.norm_out = nn.LayerNorm(trunk_dim)
        self.head_sl = nn.Linear(trunk_dim, 1)
        self.head_epi = nn.Linear(trunk_dim, 1)

    def _encode_mod(self, x: torch.Tensor, enc: nn.Module) -> torch.Tensor:
        mask = (x.abs().sum(dim=-1, keepdim=True) > 1e-6).to(x.dtype)
        return enc(x) * mask

    def forward(
        self,
        med_a: torch.Tensor,
        med_b: torch.Tensor,
        go_a: torch.Tensor,
        go_b: torch.Tensor,
        scalar_ic: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hm_a = self._encode_mod(med_a, self.med_enc)
        hm_b = self._encode_mod(med_b, self.med_enc)
        hg_a = self._encode_mod(go_a, self.go_enc)
        hg_b = self._encode_mod(go_b, self.go_enc)

        # Raw symmetric interactions explicitly specified in SLxGO
        raw_med_sym = torch.cat([med_a + med_b, torch.abs(med_a - med_b), med_a * med_b], dim=-1)
        raw_go_sym = torch.cat([go_a + go_b, torch.abs(go_a - go_b), go_a * go_b], dim=-1)

        # Latent symmetric interactions
        lat_med_sym = torch.cat([hm_a + hm_b, torch.abs(hm_a - hm_b), hm_a * hm_b], dim=-1)
        lat_go_sym = torch.cat([hg_a + hg_b, torch.abs(hg_a - hg_b), hg_a * hg_b], dim=-1)

        # Symmetric within- & cross-modality bilinear terms
        pm_a, pm_b = self.med_bilin(hm_a), self.med_bilin(hm_b)
        pg_a, pg_b = self.go_bilin(hg_a), self.go_bilin(hg_b)
        bilin_mm = pm_a * pm_b
        bilin_gg = pg_a * pg_b
        bilin_mg = 0.5 * (pm_a * pg_b + pm_b * pg_a)

        h_ic = self.ic_enc(scalar_ic)
        pair_vec = torch.cat(
            [
                raw_med_sym,
                raw_go_sym,
                lat_med_sym,
                lat_go_sym,
                bilin_mm,
                bilin_gg,
                bilin_mg,
                scalar_ic,
                h_ic,
            ],
            dim=-1,
        )

        h = self.trunk_in(pair_vec)
        h = self.block1(h)
        h = self.block2(h)
        h = F.gelu(self.norm_out(h))
        return self.head_sl(h).squeeze(-1), self.head_epi(h).squeeze(-1)


@torch.no_grad()
def predict_neural_batched(
    model: SLxGONeuralCrossEncoder,
    med_table_t: torch.Tensor,
    go_table_t: torch.Tensor,
    ga_glob: np.ndarray,
    gb_glob: np.ndarray,
    scalars_norm: np.ndarray,
    batch_size: int = 32_768,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast batched GPU/CPU inference returning `(sl_logits, neg_epi_preds)`."""
    model.eval()
    n = len(ga_glob)
    logits = np.empty(n, dtype=np.float32)
    epis = np.empty(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        ia_t = torch.from_numpy(ga_glob[start:end]).to(DEVICE, dtype=torch.long)
        ib_t = torch.from_numpy(gb_glob[start:end]).to(DEVICE, dtype=torch.long)
        sc_t = torch.from_numpy(scalars_norm[start:end]).to(DEVICE, dtype=torch.float32)
        lg, ep = model(med_table_t[ia_t], med_table_t[ib_t], go_table_t[ia_t], go_table_t[ib_t], sc_t)
        logits[start:end] = lg.detach().cpu().numpy()
        epis[start:end] = ep.detach().cpu().numpy()

    return logits, epis


def train_neural_ensemble(
    tr_ds: SampledTrainDataset,
    space: TrackFeatureSpace,
    val_df: pl.DataFrame,
    val_ga: np.ndarray,
    val_gb: np.ndarray,
    val_scalars_norm: np.ndarray,
    seeds: tuple[int, ...] = (42, 43),
    tag: str = "CV3",
) -> tuple[list[SLxGONeuralCrossEncoder], float, np.ndarray]:
    """Train 2-seed SLxGO Neural Cross-Encoder with BCE + 0.3 * Huber(-epistasis) & val early stop."""
    t0 = time.perf_counter()
    med_table_t = torch.from_numpy(space.global_med_svd).to(DEVICE, dtype=torch.float32)
    go_table_t = torch.from_numpy(space.global_go_svd).to(DEVICE, dtype=torch.float32)

    ga_t = torch.from_numpy(tr_ds.ga_glob).to(DEVICE, dtype=torch.long)
    gb_t = torch.from_numpy(tr_ds.gb_glob).to(DEVICE, dtype=torch.long)
    sc_t = torch.from_numpy(tr_ds.scalars_norm).to(DEVICE, dtype=torch.float32)
    y_t = torch.from_numpy(tr_ds.y).to(DEVICE, dtype=torch.float32)
    zepi_t = torch.from_numpy(tr_ds.z_neg_epi).to(DEVICE, dtype=torch.float32)
    w_t = torch.from_numpy(tr_ds.sample_weight).to(DEVICE, dtype=torch.float32)

    n_train = len(tr_ds.y)
    batch_size = 2048 if DEVICE.type == "cuda" else 1024
    epochs = 14 if DEVICE.type == "cuda" else 10
    steps_per_epoch = min(110 if DEVICE.type == "cuda" else 75, max(40, n_train // batch_size))

    models: list[SLxGONeuralCrossEncoder] = []
    val_logits_seeds: list[np.ndarray] = []
    val_epis_seeds: list[np.ndarray] = []

    # Sampling probabilities weighted by species balance so every mini-batch covers all species cleanly
    samp_p = tr_ds.sample_weight.astype(np.float64)
    samp_p /= samp_p.sum()

    for seed in seeds:
        set_seeds(seed)
        rng = np.random.default_rng(seed)
        model = SLxGONeuralCrossEncoder().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs * steps_per_epoch, eta_min=1e-4
        )

        best_score = -1e9
        best_state = copy.deepcopy(model.state_dict())
        patience = 4
        stale = 0

        for ep in range(1, epochs + 1):
            model.train()
            for _ in range(steps_per_epoch):
                b_idx_np = rng.choice(n_train, size=batch_size, replace=False, p=samp_p)
                b_idx = torch.from_numpy(b_idx_np).to(DEVICE, dtype=torch.long)

                # Random 50% (A, B) <-> (B, A) swap augmentation during training
                swap = torch.rand(batch_size, device=DEVICE) < 0.5
                ia = torch.where(swap, gb_t[b_idx], ga_t[b_idx])
                ib = torch.where(swap, ga_t[b_idx], gb_t[b_idx])

                logit, pred_epi = model(
                    med_table_t[ia],
                    med_table_t[ib],
                    go_table_t[ia],
                    go_table_t[ib],
                    sc_t[b_idx],
                )
                # Since batches are drawn from `samp_p`, unweighted mean inside the batch matches `sample_weight`!
                loss_bce = F.binary_cross_entropy_with_logits(logit, y_t[b_idx])
                loss_epi = F.huber_loss(pred_epi, zepi_t[b_idx], delta=1.5)
                loss = loss_bce + 0.30 * loss_epi

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            # Evaluate on CV3/xs_val every 2 epochs (and final epoch) for crisp early stopping
            if ep % 2 == 0 or ep == epochs:
                v_lg, v_ep = predict_neural_batched(
                    model, med_table_t, go_table_t, val_ga, val_gb, val_scalars_norm
                )
                v_comb = v_lg + 0.20 * v_ep
                v_res = score_dataframe(val_df, v_comb)
                c_score = composite_val_score(v_res)
                if c_score > best_score + 1e-5:
                    best_score = c_score
                    best_state = copy.deepcopy(model.state_dict())
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break

        model.load_state_dict(best_state)
        model.eval()
        models.append(model)
        v_lg, v_ep = predict_neural_batched(
            model, med_table_t, go_table_t, val_ga, val_gb, val_scalars_norm
        )
        # Standardize per seed using validation distribution so seeds average on equal scale
        v_lg_z = (v_lg - float(v_lg.mean())) / max(float(v_lg.std()), 1e-6)
        v_ep_z = (v_ep - float(v_ep.mean())) / max(float(v_ep.std()), 1e-6)
        val_logits_seeds.append(v_lg_z)
        val_epis_seeds.append(v_ep_z)

    mean_v_lg = np.mean(val_logits_seeds, axis=0)
    mean_v_ep = np.mean(val_epis_seeds, axis=0)

    # Tune auxiliary epistasis readout weight strictly on `val`
    best_alpha = 0.15
    best_val_c = -1e9
    for alpha in (0.0, 0.10, 0.20, 0.30):
        cand = mean_v_lg + alpha * mean_v_ep
        c = composite_val_score(score_dataframe(val_df, cand))
        if c > best_val_c:
            best_val_c = c
            best_alpha = alpha

    val_neural_pred = mean_v_lg + best_alpha * mean_v_ep
    dt = time.perf_counter() - t0
    v_hl = score_dataframe(val_df, val_neural_pred)["headline"]
    print(
        f"[{tag} Neural] {len(models)} seeds trained in {dt:.2f}s (alpha_epi={best_alpha:.2f}) | "
        f"Val AUROC={v_hl['auroc']:.4f} MF={v_hl['mf_auroc']:.4f} "
        f"NonPara={v_hl['nonpara_auroc']:.4f} rho={v_hl['spearman']:.4f}"
    )
    return models, best_alpha, val_neural_pred


def infer_neural_ensemble(
    models: list[SLxGONeuralCrossEncoder],
    alpha_epi: float,
    space: TrackFeatureSpace,
    ga_glob: np.ndarray,
    gb_glob: np.ndarray,
    scalars_norm: np.ndarray,
) -> np.ndarray:
    """Predict ensemble neural SL score across arbitrary pairs (exact symmetric)."""
    med_table_t = torch.from_numpy(space.global_med_svd).to(DEVICE, dtype=torch.float32)
    go_table_t = torch.from_numpy(space.global_go_svd).to(DEVICE, dtype=torch.float32)
    preds: list[np.ndarray] = []
    for m in models:
        lg, ep = predict_neural_batched(m, med_table_t, go_table_t, ga_glob, gb_glob, scalars_norm)
        lg_z = (lg - float(lg.mean())) / max(float(lg.std()), 1e-6)
        ep_z = (ep - float(ep.mean())) / max(float(ep.std()), 1e-6)
        preds.append(lg_z + alpha_epi * ep_z)
    return np.mean(preds, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# 6. Fast LightGBM Semantic Head (`n_jobs=6`)
# ---------------------------------------------------------------------------


def _make_val_weights(val_df: pl.DataFrame, species_target_share: dict[str, float]) -> np.ndarray:
    y_v = val_df["label"].to_numpy().astype(np.float32)
    sp_v = val_df["species"].to_numpy()
    w_v = np.ones(len(val_df), dtype=np.float32)
    for sp, share in species_target_share.items():
        m = sp_v == sp
        if int(m.sum()) == 0:
            continue
        pm = m & (y_v > 0.5)
        nm = m & (y_v <= 0.5)
        np_c = max(int(pm.sum()), 1)
        nn_c = max(int(nm.sum()), 1)
        w_v[pm] = float(share * 0.50 / np_c)
        w_v[nm] = float(share * 0.50 / nn_c)
    w_v *= float(len(val_df) / max(float(w_v.sum()), 1e-8))
    return w_v


def _compute_val_z_neg_epi(val_df: pl.DataFrame) -> np.ndarray:
    epi = val_df["score"].to_numpy().astype(np.float32)
    out = np.zeros(len(val_df), dtype=np.float32)
    df_idx = val_df.select(["species", "source", "context"]).with_row_index("_i")
    for _, grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["_i"].to_numpy()
        ne = -epi[idx]
        med = float(np.median(ne))
        q75, q25 = np.percentile(ne, [75.0, 25.0])
        std = max(float((q75 - q25) / 1.349), float(np.std(ne)), 1e-4)
        out[idx] = np.clip((ne - med) / std, -5.0, 5.5)
    return out


def train_lgbm_semantic_head(
    tr_ds: SampledTrainDataset,
    val_df: pl.DataFrame,
    val_lgb_mat: np.ndarray,
    val_sp_id: np.ndarray,
    species_target_share: dict[str, float],
    seed: int = 42,
    tag: str = "CV3",
) -> tuple[lgb.LGBMClassifier, lgb.LGBMRegressor, float, np.ndarray]:
    """Train LightGBM binary SL classifier + Huber `-epistasis` regressor (`n_jobs=6`)."""
    t0 = time.perf_counter()
    val_w = _make_val_weights(val_df, species_target_share)
    val_y = val_df["label"].to_numpy().astype(np.int32)
    val_zepi = _compute_val_z_neg_epi(val_df)

    # Subsample validation set to <=140k stratified rows if huge so early-stopping check is instant
    rng = np.random.default_rng(seed)
    if len(val_df) > 140_000:
        pos_i = np.flatnonzero(val_y == 1)
        neg_i = np.flatnonzero(val_y == 0)
        keep_n = rng.choice(neg_i, size=min(len(neg_i), 125_000), replace=False)
        es_idx = np.sort(np.concatenate([pos_i, keep_n]))
    else:
        es_idx = np.arange(len(val_df))

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=60,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=1.0,
        reg_lambda=3.0,
        max_bin=255,
        n_jobs=6,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(
        tr_ds.lgb_mat,
        tr_ds.y.astype(np.int32),
        sample_weight=tr_ds.sample_weight,
        eval_set=[(val_lgb_mat[es_idx], val_y[es_idx])],
        eval_sample_weight=[val_w[es_idx]],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    reg = lgb.LGBMRegressor(
        objective="huber",
        alpha=1.5,
        n_estimators=320,
        learning_rate=0.06,
        num_leaves=63,
        min_child_samples=60,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=1.0,
        reg_lambda=3.0,
        max_bin=255,
        n_jobs=6,
        random_state=seed + 17,
        verbose=-1,
    )
    reg.fit(
        tr_ds.lgb_mat,
        tr_ds.z_neg_epi,
        sample_weight=tr_ds.sample_weight,
        eval_set=[(val_lgb_mat[es_idx], val_zepi[es_idx])],
        eval_sample_weight=[val_w[es_idx]],
        callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
    )

    val_prob = clf.predict_proba(val_lgb_mat)[:, 1]
    val_epi = reg.predict(val_lgb_mat)
    r_prob = rank_normalize_by_species(val_prob, val_sp_id)
    r_epi = rank_normalize_by_species(val_epi, val_sp_id)

    best_w_epi = 0.15
    best_c = -1e9
    for w_epi in (0.0, 0.15, 0.25, 0.35):
        cand = (1.0 - w_epi) * r_prob + w_epi * r_epi
        c = composite_val_score(score_dataframe(val_df, cand))
        if c > best_c:
            best_c = c
            best_w_epi = w_epi

    val_lgb_pred = (1.0 - best_w_epi) * r_prob + best_w_epi * r_epi
    dt = time.perf_counter() - t0
    v_hl = score_dataframe(val_df, val_lgb_pred)["headline"]
    print(
        f"[{tag} LightGBM] Trained in {dt:.2f}s (trees={clf.best_iteration_}/{reg.best_iteration_}, "
        f"w_epi={best_w_epi:.2f}) | Val AUROC={v_hl['auroc']:.4f} MF={v_hl['mf_auroc']:.4f} "
        f"NonPara={v_hl['nonpara_auroc']:.4f} rho={v_hl['spearman']:.4f}"
    )
    return clf, reg, best_w_epi, val_lgb_pred


def infer_lgbm_semantic_head(
    clf: lgb.LGBMClassifier,
    reg: lgb.LGBMRegressor,
    w_epi: float,
    lgb_mat: np.ndarray,
    sp_id: np.ndarray,
) -> np.ndarray:
    prob = clf.predict_proba(lgb_mat)[:, 1]
    if w_epi <= 0.0:
        return rank_normalize_by_species(prob, sp_id)
    epi = reg.predict(lgb_mat)
    return (1.0 - w_epi) * rank_normalize_by_species(prob, sp_id) + w_epi * rank_normalize_by_species(
        epi, sp_id
    )


# ---------------------------------------------------------------------------
# 7. Val-Tuned Rank-Normalized Blend & Strict Symmetry Verification
# ---------------------------------------------------------------------------


def select_optimal_blend_on_val(
    val_df: pl.DataFrame,
    val_sp_id: np.ndarray,
    val_neural: np.ndarray,
    val_lgb: np.ndarray,
    tag: str = "CV3",
) -> tuple[float, np.ndarray, dict[str, dict[str, float]]]:
    """Select optimal per-species rank-normalized blend strictly on `val`."""
    r_nn = rank_normalize_by_species(val_neural, val_sp_id)
    r_gb = rank_normalize_by_species(val_lgb, val_sp_id)

    grid = (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
    best_w = 0.50
    best_c = -1e9
    best_pred = 0.50 * r_nn + 0.50 * r_gb
    ref_metrics: dict[str, dict[str, float]] = {}

    for w_nn in grid:
        cand = w_nn * r_nn + (1.0 - w_nn) * r_gb
        res = score_dataframe(val_df, cand)
        c = composite_val_score(res)
        if abs(w_nn - 1.0) < 1e-9:
            ref_metrics["neural"] = res["headline"]
        elif abs(w_nn - 0.0) < 1e-9:
            ref_metrics["lgbm"] = res["headline"]
        elif abs(w_nn - 0.50) < 1e-9:
            ref_metrics["blend_50_50"] = res["headline"]
        if c > best_c:
            best_c = c
            best_w = w_nn
            best_pred = cand

    ref_metrics["val_selected"] = score_dataframe(val_df, best_pred)["headline"]
    print(
        f"[{tag} Val Blend] Neural={ref_metrics['neural']['auroc']:.4f} | "
        f"LGBM={ref_metrics['lgbm']['auroc']:.4f} | "
        f"50/50={ref_metrics['blend_50_50']['auroc']:.4f} -> "
        f"Selected w_neural={best_w:.2f} (Val AUROC={ref_metrics['val_selected']['auroc']:.4f}, "
        f"MF={ref_metrics['val_selected']['mf_auroc']:.4f})"
    )
    return best_w, best_pred, ref_metrics


def verify_pair_symmetry(
    sample_df: pl.DataFrame,
    gene_index_df: pl.DataFrame,
    raw_by_sp: dict[str, SpeciesRawAnnotations],
    space: TrackFeatureSpace,
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    nn_models: list[SLxGONeuralCrossEncoder],
    alpha_epi: float,
    clf: lgb.LGBMClassifier,
    reg: lgb.LGBMRegressor,
    w_epi: float,
    w_neural: float,
) -> float:
    """Verify `score(A, B) == score(B, A)` across both Neural, LightGBM, and final blend."""
    sub = sample_df.head(min(4096, len(sample_df)))
    mapped = map_pairs_fast(sub, gene_index_df)

    ga1, gb1, sc1, lgb1 = extract_pair_features(mapped, raw_by_sp, space, swap_ab=False)
    ga2, gb2, sc2, lgb2 = extract_pair_features(mapped, raw_by_sp, space, swap_ab=True)

    sc1_n = np.clip((sc1 - sc_mean) / sc_std, -6.0, 6.0).astype(np.float32)
    sc2_n = np.clip((sc2 - sc_mean) / sc_std, -6.0, 6.0).astype(np.float32)
    if space.mask_gosvd:
        sc1_n[:, 8:12] = 0.0
        sc2_n[:, 8:12] = 0.0

    nn1 = infer_neural_ensemble(nn_models, alpha_epi, space, ga1, gb1, sc1_n)
    nn2 = infer_neural_ensemble(nn_models, alpha_epi, space, ga2, gb2, sc2_n)
    gb_p1 = infer_lgbm_semantic_head(clf, reg, w_epi, lgb1, mapped["sp_id"])
    gb_p2 = infer_lgbm_semantic_head(clf, reg, w_epi, lgb2, mapped["sp_id"])

    p1 = w_neural * rank_normalize_by_species(nn1, mapped["sp_id"]) + (1.0 - w_neural) * gb_p1
    p2 = w_neural * rank_normalize_by_species(nn2, mapped["sp_id"]) + (1.0 - w_neural) * gb_p2

    max_feat_asym = float(np.max(np.abs(lgb1 - lgb2)))
    max_pred_asym = float(np.max(np.abs(p1 - p2)))
    assert max_feat_asym < 1e-5, f"Feature symmetry violated: {max_feat_asym}"
    assert max_pred_asym < 1e-5, f"Prediction symmetry violated: {max_pred_asym}"
    return max_pred_asym


def _print_eval_summary(title: str, res: dict[str, Any]) -> None:
    hl = res["headline"]
    ci_str = ""
    if "auroc_ci95" in hl:
        lo, hi = hl["auroc_ci95"]
        ci_str = f" [{lo:.4f}, {hi:.4f}]"
    print(
        f"\n=== {title} ===\n"
        f"  HEADLINE  AUROC={hl['auroc']:.4f}{ci_str} | MF={hl['mf_auroc']:.4f} | "
        f"NonPara={hl['nonpara_auroc']:.4f} | Lift@1%={hl['lift_1pct']:.2f}x | Spearman={hl['spearman']:.4f}"
    )
    for sp, d in res["species"].items():
        print(
            f"  {sp:8s}  AUROC={d['auroc']:.4f} | MF={d['mf_auroc']:.4f} | "
            f"NonPara={d['nonpara_auroc']:.4f} | Lift@1%={d['lift_1pct']:.2f}x | "
            f"Spearman={d['spearman']:.4f} (pos={d['pos']:,d}, screens={d['n_screens']})"
        )


# ---------------------------------------------------------------------------
# 8. Main SLB 1 Execution: Strict CV3 & Cross-Species Zero-Shot Tracks
# ---------------------------------------------------------------------------


def run_slxgo() -> None:
    t_total = time.perf_counter()
    set_seeds(42)
    print(f"=== SLxGO (bioRxiv 2025/2026) on SLB 1 | device={DEVICE} ===")

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")
    fam_df = load_families()

    assert "human" not in xtr_df["species"].unique().to_list(), "Human rows found in xspecies_train!"

    raw_by_sp, gene_index_df = load_static_universe([tr_df, va_df, te_df, xtr_df, xte_df])

    # =========================================================================
    # TRACK 1: SLB 1 Strict CV3
    # =========================================================================
    print("\n--- [Track 1] SLB 1 Strict CV3 (Network-Independent GO IC + BioText) ---")
    cv3_fit_masks: dict[str, np.ndarray] = {}
    holdout_df = pl.concat(
        [
            fam_df.filter(pl.col("split").is_in(["val", "test"])).select(["species", "gene"]),
            va_df.select(["species", pl.col("gene_a").alias("gene")]),
            va_df.select(["species", pl.col("gene_b").alias("gene")]),
            te_df.select(["species", pl.col("gene_a").alias("gene")]),
            te_df.select(["species", pl.col("gene_b").alias("gene")]),
        ]
    ).unique()

    for sp in ALL_SPECIES:
        ho_genes = set(holdout_df.filter(pl.col("species") == sp)["gene"].to_list())
        sp_genes = raw_by_sp[sp].genes
        mask = np.array([g not in ho_genes for g in sp_genes], dtype=bool)
        assert not any(sp_genes[i] in ho_genes for i in np.flatnonzero(mask))
        cv3_fit_masks[sp] = mask

    cv3_space = fit_track_feature_space(
        raw_by_sp,
        fit_gene_masks=cv3_fit_masks,
        svd_fit_species=ALL_SPECIES,
        mask_gosvd=False,
        seed=42,
    )

    cv3_sp_shares = {
        "human": 0.34,
        "scer": 0.31,
        "spom": 0.28,
        "bsub": 0.03,
        "cele": 0.015,
        "dmel": 0.01,
        "mmus": 0.015,
    }
    cv3_tr_ds = build_training_dataset(
        tr_df,
        gene_index_df,
        raw_by_sp,
        cv3_space,
        species_target_share=cv3_sp_shares,
        neg_per_pos=6,
        seed=42,
    )

    # Extract CV3 Val & Test features
    t_f = time.perf_counter()
    va_mapped = map_pairs_fast(va_df, gene_index_df)
    va_ga, va_gb, va_sc_raw, va_lgb = extract_pair_features(va_mapped, raw_by_sp, cv3_space)
    va_sc_norm = np.clip((va_sc_raw - cv3_tr_ds.sc_mean) / cv3_tr_ds.sc_std, -6.0, 6.0).astype(np.float32)

    te_mapped = map_pairs_fast(te_df, gene_index_df)
    te_ga, te_gb, te_sc_raw, te_lgb = extract_pair_features(te_mapped, raw_by_sp, cv3_space)
    te_sc_norm = np.clip((te_sc_raw - cv3_tr_ds.sc_mean) / cv3_tr_ds.sc_std, -6.0, 6.0).astype(np.float32)
    print(
        f"[CV3 Features] Extracted val ({len(va_df):,d}) + test ({len(te_df):,d}) "
        f"pair features in {time.perf_counter() - t_f:.2f}s"
    )

    cv3_nn_models, cv3_alpha_epi, cv3_val_nn = train_neural_ensemble(
        cv3_tr_ds,
        cv3_space,
        va_df,
        va_ga,
        va_gb,
        va_sc_norm,
        seeds=(42, 43),
        tag="CV3",
    )
    cv3_clf, cv3_reg, cv3_w_epi, cv3_val_lgb = train_lgbm_semantic_head(
        cv3_tr_ds,
        va_df,
        va_lgb,
        va_mapped["sp_id"],
        species_target_share=cv3_sp_shares,
        seed=42,
        tag="CV3",
    )

    cv3_w_nn, cv3_val_blend, cv3_val_refs = select_optimal_blend_on_val(
        va_df, va_mapped["sp_id"], cv3_val_nn, cv3_val_lgb, tag="CV3"
    )

    cv3_sym = verify_pair_symmetry(
        te_df,
        gene_index_df,
        raw_by_sp,
        cv3_space,
        cv3_tr_ds.sc_mean,
        cv3_tr_ds.sc_std,
        cv3_nn_models,
        cv3_alpha_epi,
        cv3_clf,
        cv3_reg,
        cv3_w_epi,
        cv3_w_nn,
    )
    print(f"[CV3 Symmetry] Verified max |score(A,B) - score(B,A)| = {cv3_sym:.2e}")

    # Score ALL 633,747 CV3 test pairs
    cv3_te_nn = infer_neural_ensemble(
        cv3_nn_models, cv3_alpha_epi, cv3_space, te_ga, te_gb, te_sc_norm
    )
    cv3_te_lgb = infer_lgbm_semantic_head(cv3_clf, cv3_reg, cv3_w_epi, te_lgb, te_mapped["sp_id"])
    cv3_test_preds = (
        cv3_w_nn * rank_normalize_by_species(cv3_te_nn, te_mapped["sp_id"])
        + (1.0 - cv3_w_nn) * cv3_te_lgb
    ).astype(np.float64)

    assert len(cv3_test_preds) == len(te_df)
    assert np.isfinite(cv3_test_preds).all() and float(cv3_test_preds.std()) > 1e-6

    cv3_val_eval = evaluate(cv3_val_blend, split="val", boot=0)
    cv3_test_eval = evaluate(cv3_test_preds, split="test", boot=50, seed=0)
    _print_eval_summary("SLxGO SLB 1 Strict-CV3 VAL", cv3_val_eval)
    _print_eval_summary("SLxGO SLB 1 Strict-CV3 TEST", cv3_test_eval)

    cv3_notes = (
        "Strictly network-independent SLxGO (zero PPI/STRING): exact sparse CSR GO/aspect-GO/InterPro/"
        "Reactome/KEGG Information Content similarities (Resnik max IC, Lin, Schlicker relevance, IC-Jaccard, "
        "IC-TFIDF cosine) + shared 64d & full 768d MedCPT BioText + 64d GO SVD. "
        f"Dual Semantic Blend (w_neural={cv3_w_nn:.2f}: 2-seed Neural Cross-Encoder Val={cv3_val_refs['neural']['auroc']:.4f}, "
        f"LightGBM Val={cv3_val_refs['lgbm']['auroc']:.4f}, 50/50 Val={cv3_val_refs['blend_50_50']['auroc']:.4f})."
    )
    cv3_out = save_result(
        "slxgo",
        cv3_test_eval,
        family="GO Semantic + BioText",
        year="2026",
        paper="SLxGO (bioRxiv 2025/2026)",
        notes=cv3_notes,
        track="cv3",
    )
    print(f"[CV3] Saved -> {cv3_out}")

    # =========================================================================
    # TRACK 2: SLB 1 Cross-Species Zero-Shot (`xspecies`: Non-Human -> Human)
    # =========================================================================
    print("\n--- [Track 2] SLB 1 Cross-Species Zero-Shot Human (`xspecies`) ---")
    val_fam_genes = (
        fam_df.filter((pl.col("species") != "human") & (pl.col("split") == "val"))
        .select(["species", pl.col("gene").alias("gene_a")])
        .unique()
    )
    xs_val_df = xtr_df.join(val_fam_genes, on=["species", "gene_a"], how="semi")
    xs_fit_df = xtr_df.join(val_fam_genes, on=["species", "gene_a"], how="anti")

    # Verify strict family disjointness between `xs_fit_df` and `xs_val_df` and zero human rows
    assert "human" not in xs_fit_df["species"].unique().to_list()
    assert "human" not in xs_val_df["species"].unique().to_list()
    fit_fams = set(
        xs_fit_df.select(["species", pl.col("fam_a").alias("f")]).unique().iter_rows()
    ) | set(xs_fit_df.select(["species", pl.col("fam_b").alias("f")]).unique().iter_rows())
    val_fams = set(
        xs_val_df.select(["species", pl.col("fam_a").alias("f")]).unique().iter_rows()
    ) | set(xs_val_df.select(["species", pl.col("fam_b").alias("f")]).unique().iter_rows())
    assert fit_fams.isdisjoint(val_fams), "Family leak in xspecies validation split!"
    print(
        f"[XSpecies Split] Non-human family-disjoint xs_fit={len(xs_fit_df):,d} "
        f"(pos={int(xs_fit_df['label'].sum()):,d}), xs_val={len(xs_val_df):,d} "
        f"(pos={int(xs_val_df['label'].sum()):,d})"
    )

    non_human_species = tuple(sp for sp in ALL_SPECIES if sp != "human")
    xs_fit_masks: dict[str, np.ndarray] = {}
    xs_val_genes_df = pl.concat(
        [
            fam_df.filter((pl.col("species") != "human") & (pl.col("split") == "val")).select(
                ["species", "gene"]
            ),
            xs_val_df.select(["species", pl.col("gene_a").alias("gene")]),
            xs_val_df.select(["species", pl.col("gene_b").alias("gene")]),
        ]
    ).unique()

    for sp in ALL_SPECIES:
        sp_genes = raw_by_sp[sp].genes
        if sp == "human":
            # Unlabeled static proteome annotations for zero-shot centering; excluded from SVD fitting!
            xs_fit_masks[sp] = np.ones(len(sp_genes), dtype=bool)
        else:
            ho = set(xs_val_genes_df.filter(pl.col("species") == sp)["gene"].to_list())
            xs_fit_masks[sp] = np.array([g not in ho for g in sp_genes], dtype=bool)

    # Fit shared 64d MedCPT SVD strictly on non-human `xs_fit` genes; mask out `go_svd`!
    xs_space = fit_track_feature_space(
        raw_by_sp,
        fit_gene_masks=xs_fit_masks,
        svd_fit_species=non_human_species,
        mask_gosvd=True,
        seed=101,
    )

    xs_sp_shares = {
        "scer": 0.45,
        "spom": 0.41,
        "bsub": 0.06,
        "cele": 0.035,
        "dmel": 0.02,
        "mmus": 0.025,
    }
    xs_tr_ds = build_training_dataset(
        xs_fit_df,
        gene_index_df,
        raw_by_sp,
        xs_space,
        species_target_share=xs_sp_shares,
        neg_per_pos=6,
        seed=101,
    )

    xva_mapped = map_pairs_fast(xs_val_df, gene_index_df)
    xva_ga, xva_gb, xva_sc_raw, xva_lgb = extract_pair_features(xva_mapped, raw_by_sp, xs_space)
    xva_sc_norm = np.clip((xva_sc_raw - xs_tr_ds.sc_mean) / xs_tr_ds.sc_std, -6.0, 6.0).astype(np.float32)
    xva_sc_norm[:, 8:12] = 0.0

    xte_mapped = map_pairs_fast(xte_df, gene_index_df)
    xte_ga, xte_gb, xte_sc_raw, xte_lgb = extract_pair_features(xte_mapped, raw_by_sp, xs_space)
    xte_sc_norm = np.clip((xte_sc_raw - xs_tr_ds.sc_mean) / xs_tr_ds.sc_std, -6.0, 6.0).astype(np.float32)
    xte_sc_norm[:, 8:12] = 0.0

    xs_nn_models, xs_alpha_epi, xs_val_nn = train_neural_ensemble(
        xs_tr_ds,
        xs_space,
        xs_val_df,
        xva_ga,
        xva_gb,
        xva_sc_norm,
        seeds=(101, 102),
        tag="XSpecies",
    )
    xs_clf, xs_reg, xs_w_epi, xs_val_lgb = train_lgbm_semantic_head(
        xs_tr_ds,
        xs_val_df,
        xva_lgb,
        xva_mapped["sp_id"],
        species_target_share=xs_sp_shares,
        seed=101,
        tag="XSpecies",
    )

    xs_w_nn, _, xs_val_refs = select_optimal_blend_on_val(
        xs_val_df, xva_mapped["sp_id"], xs_val_nn, xs_val_lgb, tag="XSpecies"
    )

    xs_sym = verify_pair_symmetry(
        xte_df,
        gene_index_df,
        raw_by_sp,
        xs_space,
        xs_tr_ds.sc_mean,
        xs_tr_ds.sc_std,
        xs_nn_models,
        xs_alpha_epi,
        xs_clf,
        xs_reg,
        xs_w_epi,
        xs_w_nn,
    )
    print(f"[XSpecies Symmetry] Verified max |score(A,B) - score(B,A)| = {xs_sym:.2e}")

    xs_te_nn = infer_neural_ensemble(
        xs_nn_models, xs_alpha_epi, xs_space, xte_ga, xte_gb, xte_sc_norm
    )
    xs_te_lgb = infer_lgbm_semantic_head(xs_clf, xs_reg, xs_w_epi, xte_lgb, xte_mapped["sp_id"])
    xs_test_preds = (
        xs_w_nn * rank_normalize_by_species(xs_te_nn, xte_mapped["sp_id"])
        + (1.0 - xs_w_nn) * xs_te_lgb
    ).astype(np.float64)

    assert len(xs_test_preds) == len(xte_df)
    assert np.isfinite(xs_test_preds).all() and float(xs_test_preds.std()) > 1e-6

    xs_test_eval = evaluate(xs_test_preds, split="xspecies_test", boot=50, seed=0)
    _print_eval_summary("SLxGO SLB 1 Cross-Species Zero-Shot Human TEST", xs_test_eval)

    xs_notes = (
        "Zero-shot human SL prediction trained strictly on non-human SLB 1 xspecies_train (zero PPI/STRING, "
        "go_svd masked): universal 768d + shared 64d MedCPT BioText + universal GO/aspect-GO/InterPro/Reactome/KEGG "
        f"IC similarities with unsupervised species-background calibration (w_neural={xs_w_nn:.2f}; non-human Val "
        f"Neural={xs_val_refs['neural']['auroc']:.4f}, LGBM={xs_val_refs['lgbm']['auroc']:.4f}, "
        f"50/50={xs_val_refs['blend_50_50']['auroc']:.4f})."
    )
    xs_out = save_result(
        "slxgo",
        xs_test_eval,
        family="GO Semantic + BioText",
        year="2026",
        paper="SLxGO (bioRxiv 2025/2026)",
        notes=xs_notes,
        track="xspecies",
    )
    print(f"[XSpecies] Saved -> {xs_out}")
    print(f"\nTotal SLxGO wall time: {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    run_slxgo()
