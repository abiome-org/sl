"""CILANTRO-SL (bioRxiv Feb 2026) on SLB 1 strict CV3.

Graph-free, perturbation-grounded single-cell foundation model + Mondrian
split-conformal synthetic lethality predictor for human genetic interactions on
SLB 1 strict CV3:

  1. Leak-Free Multi-Modal Human Gene Representations (Zero Graph Priors):
     - `geneformer_v2` (316M): unit-normalized 1152d full-dim vector (exact pairwise
       cosine & L2 distance + train-centered cosine) + leak-free 64d SVD + coverage flag.
     - `replogle2022_k562_gwps` & `replogle2022_rpe1`: leak-free 48d SVDs of single-gene
       CRISPRi perturbation delta profiles + coverage flags + pairwise perturbation-response
       cosine & L2 + direct symmetrized transcriptional compensation
       (`0.5 * (X[A, B] + X[B, A])` and `max(X[A, B], X[B, A])` where gene A is perturbed
       and gene B's transcriptional response is read out).
     - `depmap_26q1`: transposed `(18530, 1208)` gene dependency matrix across 1,208
       cancer cell lines (per-gene NaN mean-imputation before centering/normalizing) ->
       leak-free 48d SVD + per-gene `[mean, std, min]` dependency summary + exact pairwise
       DepMap co-essentiality Pearson & cosine correlations.
     - `expr_gtex`: leak-free 32d SVD + GTEx tissue co-expression cosine & L2.

  2. Symmetric Residual MLP Ensemble (`CilantroSLNet`):
     - 3-seed Residual MLP (`LayerNorm + SiLU + Dropout`) operating on symmetric gene
       latent interactions `[z_a + z_b, |z_a - z_b|, z_a * z_b]`, symmetric low-rank
       bilinear forms, and 40 explicit graph-free pairwise features.
     - Trained strictly on human CV3 `train` pairs with within-screen fitness-matched &
       perturbation/co-essentiality hard negatives using weighted `BCE + 0.3 * Huber(-epistasis)`,
       AdamW + cosine LR, and early stopping on human CV3 `val`.

  3. Mondrian Split-Conformal Calibration:
     - Fitted strictly on human CV3 `val` negatives (`N_neg`), mapping raw scores `s` via
       nonconformity `1 - s` to exact split-conformal p-values
       `p_conf(s) = (1 + #{s_val_neg >= s}) / (N_neg + 1)` and rank-monotone calibrated
       confidence scores `1 - p_conf(s)`, guaranteeing finite-sample exchangeability
       `FPR <= alpha` at `alpha = 0.05` and `alpha = 0.10`.
     - Non-human rows in SLB 1 `test` are set to neutral `0.5`.
"""

from __future__ import annotations

import copy
import os
import time
import warnings
from typing import Any

# Configure CPU thread caps cleanly while preserving automatic CUDA detection.
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import polars as pl
from scipy.stats import ConstantInputWarning
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.data import load_families, load_split
from sl.eval import evaluate, fast_auroc, matched_fitness_auroc, save_result
from sl.features import load_gene_embeddings, load_perturb_matrices

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(6)

GF_SVD_DIM: int = 64
PERT_SVD_DIM: int = 48
DM_SVD_DIM: int = 48
GTEX_SVD_DIM: int = 32
PAIR_CHUNK: int = 32768
SCALAR_DIM: int = 40


def _get_strict_holdout_genes(va_h: pl.DataFrame, te_h: pl.DataFrame) -> set[str]:
    """Return all human genes in SLB 1 CV3 `val` or `test` homology families/splits."""
    fam_h = load_families().filter(pl.col("species") == "human")
    holdout = set(fam_h.filter(pl.col("split").is_in(["val", "test"]))["gene"].to_list())
    holdout.update(va_h["gene_a"].to_list())
    holdout.update(va_h["gene_b"].to_list())
    holdout.update(te_h["gene_a"].to_list())
    holdout.update(te_h["gene_b"].to_list())
    return holdout


def _fit_leakfree_svd(
    mat: np.ndarray,
    cov: np.ndarray,
    fit_gene_mask: np.ndarray,
    n_components: int,
    seed: int = 42,
) -> np.ndarray:
    """Fit TruncatedSVD strictly on `fit_gene_mask & (cov > 0.5)` and transform all genes."""
    fit_valid = fit_gene_mask & (cov > 0.5)
    n_fit = int(fit_valid.sum())
    if n_fit < 8 or mat.shape[1] < 2:
        return np.zeros((mat.shape[0], n_components), dtype=np.float32)

    k_eff = min(n_components, n_fit - 1, mat.shape[1] - 1)
    svd = TruncatedSVD(n_components=k_eff, n_iter=4, random_state=seed)
    svd.fit(mat[fit_valid])

    active_idx = np.flatnonzero(cov > 0.5)
    proj = np.zeros((mat.shape[0], n_components), dtype=np.float32)
    if len(active_idx) > 0:
        z_act = svd.transform(mat[active_idx]).astype(np.float32)
        if k_eff < n_components:
            z_act = np.pad(z_act, ((0, 0), (0, n_components - k_eff)))
        proj[active_idx] = z_act

    std_fit = np.maximum(proj[fit_valid].std(axis=0, keepdims=True), 1e-5)
    proj = np.clip((proj / std_fit) * cov[:, None], -8.0, 8.0).astype(np.float32)
    return proj


def _center_unit_rows(
    mat_raw: np.ndarray,
    cov: np.ndarray,
    fit_gene_mask: np.ndarray,
) -> np.ndarray:
    """Mean-center rows strictly using non-holdout covered genes and L2-normalize."""
    fit_valid = fit_gene_mask & (cov > 0.5)
    if int(fit_valid.sum()) < 8:
        return mat_raw.copy()
    mu = mat_raw[fit_valid].mean(axis=0, keepdims=True)
    cent = mat_raw - mu
    norms = np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-8)
    return np.where(cov[:, None] > 0.5, cent / norms, 0.0).astype(np.float32)


def _prepare_replogle_view(
    pm_entry: dict[str, Any],
    all_genes: list[str],
    g2i: dict[str, int],
    fit_gene_mask: np.ndarray,
    svd_dim: int = PERT_SVD_DIM,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract clean single-gene perturbation profiles & direct readout matrix from Replogle Perturb-seq.

    - Filters `obs["pert_type"] == "gene"` and `obs["gene_a"]` not null (and single-gene if `gene_b` exists).
    - Sanitizes NaNs/Infs (`posinf=0.0, neginf=0.0`) and averages duplicate perturbed rows per `gene_a`.
    - Deduplicates non-null `var["gene"]` readout columns by averaging duplicates.
    - Fits column standardization and 48d SVD strictly on non-holdout perturbed genes.
    """
    n_all = len(all_genes)
    obs: pl.DataFrame = pm_entry["obs"]
    var: pl.DataFrame = pm_entry["var"]
    x_mmap = pm_entry["X"]

    mask_expr = (pl.col("pert_type") == "gene") & pl.col("gene_a").is_not_null()
    if "gene_b" in obs.columns:
        mask_expr = mask_expr & pl.col("gene_b").is_null()
    valid_rows = np.flatnonzero(obs.select(mask_expr).to_series().to_numpy())

    ga_all = obs["gene_a"].to_list()
    kept_rows: list[int] = []
    kept_genes_raw: list[str] = []
    for r in valid_rows:
        g = ga_all[int(r)]
        if g is not None and g in g2i:
            kept_rows.append(int(r))
            kept_genes_raw.append(g)

    row_idx_arr = np.asarray(kept_rows, dtype=np.int64)
    x_sub = np.asarray(x_mmap[row_idx_arr], dtype=np.float32)
    fin_sub = np.isfinite(x_sub)
    x_sub_clean = np.clip(
        np.nan_to_num(x_sub, nan=0.0, posinf=0.0, neginf=0.0),
        -15.0,
        15.0,
    )

    # Average duplicate rows per perturbed gene (finite-aware when finite replicates exist)
    uniq_pert_genes = sorted(set(kept_genes_raw))
    p_map = {g: i for i, g in enumerate(uniq_pert_genes)}
    row_grp = np.array([p_map[g] for g in kept_genes_raw], dtype=np.int32)
    n_pert = len(uniq_pert_genes)
    n_var_raw = x_sub_clean.shape[1]

    if n_pert == len(kept_rows):
        m_pert_raw = x_sub_clean
    else:
        m_sum = np.zeros((n_pert, n_var_raw), dtype=np.float32)
        m_cnt = np.zeros((n_pert, n_var_raw), dtype=np.float32)
        np.add.at(m_sum, row_grp, np.where(fin_sub, x_sub_clean, 0.0))
        np.add.at(m_cnt, row_grp, fin_sub.astype(np.float32))
        m_pert_raw = np.divide(m_sum, np.maximum(m_cnt, 1.0)).astype(np.float32)
        m_pert_raw = np.nan_to_num(m_pert_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Clean and deduplicate readout columns `var["gene"]`
    var_genes_raw = var["gene"].to_list()
    valid_cols: list[int] = []
    valid_col_genes: list[str] = []
    for c_i, vg in enumerate(var_genes_raw):
        if vg is not None and vg in g2i:
            valid_cols.append(c_i)
            valid_col_genes.append(vg)

    uniq_read_genes = sorted(set(valid_col_genes))
    c_map = {g: i for i, g in enumerate(uniq_read_genes)}
    col_idx_arr = np.asarray(valid_cols, dtype=np.int64)
    m_sub_cols = m_pert_raw[:, col_idx_arr]

    if len(uniq_read_genes) == len(valid_cols):
        m_clean = m_sub_cols.astype(np.float32, copy=False)
    else:
        col_grp = np.array([c_map[g] for g in valid_col_genes], dtype=np.int32)
        m_clean = np.zeros((n_pert, len(uniq_read_genes)), dtype=np.float32)
        c_cnt = np.bincount(col_grp, minlength=len(uniq_read_genes)).astype(np.float32)
        for src_c, dst_c in enumerate(col_grp):
            m_clean[:, dst_c] += m_sub_cols[:, src_c]
        m_clean /= np.maximum(c_cnt[None, :], 1.0)

    m_clean = np.nan_to_num(m_clean, nan=0.0, posinf=0.0, neginf=0.0)

    # Identify non-holdout perturbed rows for leak-free column z-scoring & SVD
    pert_global_idx = np.array([g2i[g] for g in uniq_pert_genes], dtype=np.int32)
    fit_pert = fit_gene_mask[pert_global_idx]
    if int(fit_pert.sum()) < svd_dim + 2:
        raise RuntimeError(f"Insufficient non-holdout perturbed genes: {int(fit_pert.sum())}")

    col_mu = m_clean[fit_pert].mean(axis=0, keepdims=True)
    col_sd = np.maximum(m_clean[fit_pert].std(axis=0, keepdims=True), 1e-4)
    m_z = np.clip((m_clean - col_mu) / col_sd, -8.0, 8.0).astype(np.float32)

    # Unit-normalized perturbation response vectors aligned to `all_genes`
    raw_norms = np.maximum(np.linalg.norm(m_clean, axis=1, keepdims=True), 1e-8)
    u_pert_sub = (m_clean / raw_norms).astype(np.float32)

    z_norms = np.maximum(np.linalg.norm(m_z, axis=1, keepdims=True), 1e-8)
    u_z_sub = (m_z / z_norms).astype(np.float32)

    # Leak-free 48d SVD fitted strictly on non-holdout `m_z[fit_pert]`
    k_eff = min(svd_dim, int(fit_pert.sum()) - 1, m_z.shape[1] - 1)
    svd = TruncatedSVD(n_components=k_eff, n_iter=4, random_state=seed)
    svd.fit(m_z[fit_pert])
    svd_sub = svd.transform(m_z).astype(np.float32)
    if k_eff < svd_dim:
        svd_sub = np.pad(svd_sub, ((0, 0), (0, svd_dim - k_eff)))
    svd_std = np.maximum(svd_sub[fit_pert].std(axis=0, keepdims=True), 1e-5)
    svd_sub = np.clip(svd_sub / svd_std, -8.0, 8.0).astype(np.float32)

    u_pert = np.zeros((n_all, m_clean.shape[1]), dtype=np.float32)
    u_pert_z = np.zeros((n_all, m_clean.shape[1]), dtype=np.float32)
    svd_full = np.zeros((n_all, svd_dim), dtype=np.float32)
    cov_pert = np.zeros(n_all, dtype=np.float32)
    cov_read = np.zeros(n_all, dtype=np.float32)
    pert_row_of_gene = np.full(n_all, -1, dtype=np.int32)
    read_col_of_gene = np.full(n_all, -1, dtype=np.int32)

    u_pert[pert_global_idx] = u_pert_sub
    u_pert_z[pert_global_idx] = u_z_sub
    svd_full[pert_global_idx] = svd_sub
    cov_pert[pert_global_idx] = 1.0
    pert_row_of_gene[pert_global_idx] = np.arange(n_pert, dtype=np.int32)

    read_global_idx = np.array([g2i[g] for g in uniq_read_genes], dtype=np.int32)
    cov_read[read_global_idx] = 1.0
    read_col_of_gene[read_global_idx] = np.arange(len(uniq_read_genes), dtype=np.int32)

    return {
        "u_raw": u_pert,
        "u_z": u_pert_z,
        "svd": svd_full,
        "cov_pert": cov_pert,
        "cov_read": cov_read,
        "delta_mat": m_clean,  # (G_pert, G_read) float32: X[row(A), col(B)]
        "pert_idx": pert_row_of_gene,
        "read_idx": read_col_of_gene,
    }


def _prepare_depmap_view(
    pm_entry: dict[str, Any],
    all_genes: list[str],
    g2i: dict[str, int],
    fit_gene_mask: np.ndarray,
    svd_dim: int = DM_SVD_DIM,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Prepare DepMap 26Q1 `(18530, 1208)` transposed gene dependency view (strictly leak-free).

    - Transposes `X.T` so rows are genes (`var["gene"]`) and columns are 1,208 cancer cell lines.
    - Computes `[mean, std, min]` per-gene dependency summary across finite cell lines.
    - Mean-imputes NaNs per gene before centering/normalizing.
    - Produces exact Pearson unit vectors, cosine unit vectors, cell-line-debiased co-essentiality
      unit vectors, and a leak-free 48d SVD fitted strictly on non-holdout genes.
    """
    n_all = len(all_genes)
    var: pl.DataFrame = pm_entry["var"]
    x_raw = np.asarray(pm_entry["X"], dtype=np.float32)  # (1208, 18530)
    if x_raw.shape[1] != len(var) and x_raw.shape[0] == len(var):
        m_gene_raw = x_raw.copy()
    else:
        m_gene_raw = x_raw.T.copy()  # (18530, 1208)

    m_gene_raw[~np.isfinite(m_gene_raw)] = np.nan
    vgenes = var["gene"].to_list()

    # Map valid genes into `all_genes` (average duplicates if any exist)
    gene_to_rows: dict[int, list[int]] = {}
    for r_i, g in enumerate(vgenes):
        if g is not None and g in g2i:
            gene_to_rows.setdefault(g2i[g], []).append(r_i)

    n_lines = m_gene_raw.shape[1]
    u_cos = np.zeros((n_all, n_lines), dtype=np.float32)
    u_pearson = np.zeros((n_all, n_lines), dtype=np.float32)
    u_gls = np.zeros((n_all, n_lines), dtype=np.float32)
    m_imp_all = np.zeros((n_all, n_lines), dtype=np.float32)
    stats_raw = np.zeros((n_all, 3), dtype=np.float32)
    cov_dm = np.zeros(n_all, dtype=np.float32)

    valid_gidx = sorted(gene_to_rows.keys())
    rows_single = [gene_to_rows[gi][0] for gi in valid_gidx]
    sub = m_gene_raw[np.asarray(rows_single, dtype=np.int64)]
    for pos_i, gi in enumerate(valid_gidx):
        r_list = gene_to_rows[gi]
        if len(r_list) > 1:
            sub[pos_i] = np.nanmean(m_gene_raw[r_list], axis=0)

    fin_counts = np.isfinite(sub).sum(axis=1)
    keep_mask = fin_counts >= 10
    kept_gidx = np.asarray(valid_gidx, dtype=np.int32)[keep_mask]
    sub_valid = sub[keep_mask]  # (G_valid, 1208), guaranteed >=10 finite values per row

    dm_mean = np.nanmean(sub_valid, axis=1).astype(np.float32)
    dm_std = np.nanstd(sub_valid, axis=1).astype(np.float32)
    dm_min = np.nanmin(sub_valid, axis=1).astype(np.float32)

    # Mean-impute NaNs per gene before centering/normalizing
    sub_imp = np.where(np.isfinite(sub_valid), sub_valid, dm_mean[:, None])
    sub_imp = np.nan_to_num(sub_imp, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    cov_dm[kept_gidx] = 1.0
    m_imp_all[kept_gidx] = sub_imp
    stats_raw[kept_gidx, 0] = dm_mean
    stats_raw[kept_gidx, 1] = dm_std
    stats_raw[kept_gidx, 2] = dm_min

    # 1. Raw L2-unit vector -> DepMap cosine correlation
    cos_norms = np.maximum(np.linalg.norm(sub_imp, axis=1, keepdims=True), 1e-8)
    u_cos[kept_gidx] = sub_imp / cos_norms

    # 2. Row-centered L2-unit vector -> exact DepMap Pearson correlation across 1,208 cell lines
    row_cent = sub_imp - sub_imp.mean(axis=1, keepdims=True)
    pear_norms = np.maximum(np.linalg.norm(row_cent, axis=1, keepdims=True), 1e-8)
    u_pearson[kept_gidx] = row_cent / pear_norms

    # 3. Non-holdout cell-line-centered + row-centered L2-unit vector -> debiased co-essentiality & 48d SVD
    fit_dm = fit_gene_mask & (cov_dm > 0.5)
    if int(fit_dm.sum()) < svd_dim + 2:
        raise RuntimeError(f"Insufficient non-holdout DepMap genes: {int(fit_dm.sum())}")

    line_mu = m_imp_all[fit_dm].mean(axis=0, keepdims=True)
    sub_debiased = sub_imp - line_mu
    sub_debiased -= sub_debiased.mean(axis=1, keepdims=True)
    gls_norms = np.maximum(np.linalg.norm(sub_debiased, axis=1, keepdims=True), 1e-8)
    u_gls[kept_gidx] = sub_debiased / gls_norms

    svd_dm = _fit_leakfree_svd(u_gls, cov_dm, fit_gene_mask, svd_dim, seed=seed)

    # Standardize [mean, std, min] summary strictly on non-holdout DepMap genes
    st_mu = stats_raw[fit_dm].mean(axis=0, keepdims=True)
    st_sd = np.maximum(stats_raw[fit_dm].std(axis=0, keepdims=True), 1e-5)
    stats_scaled = np.clip(((stats_raw - st_mu) / st_sd) * cov_dm[:, None], -8.0, 8.0).astype(np.float32)

    return {
        "u_cos": u_cos,
        "u_pearson": u_pearson,
        "u_gls": u_gls,
        "svd": svd_dm,
        "stats": stats_scaled,
        "cov": cov_dm,
    }


def prepare_cilantro_human_bundle(
    va_h: pl.DataFrame,
    te_h: pl.DataFrame,
    tr_h: pl.DataFrame,
) -> tuple[list[str], dict[str, int], dict[str, Any]]:
    """Load and build all strictly graph-free, leak-free CILANTRO-SL human gene representations."""
    holdout_genes = _get_strict_holdout_genes(va_h, te_h)

    emb_genes, raw_embs = load_gene_embeddings("human", ["geneformer_v2", "expr_gtex"])
    pm = load_perturb_matrices(["replogle2022_k562_gwps", "replogle2022_rpe1", "depmap_26q1"])

    gene_universe: set[str] = set(emb_genes)
    for df_sp in (tr_h, va_h, te_h):
        gene_universe.update(df_sp["gene_a"].to_list())
        gene_universe.update(df_sp["gene_b"].to_list())
    for p_name in ("replogle2022_k562_gwps", "replogle2022_rpe1", "depmap_26q1"):
        entry = pm.get(p_name)
        if entry is None:
            continue
        if entry["obs"] is not None and "gene_a" in entry["obs"].columns:
            gene_universe.update(g for g in entry["obs"]["gene_a"].to_list() if g is not None)
        if entry["var"] is not None and "gene" in entry["var"].columns:
            gene_universe.update(g for g in entry["var"]["gene"].to_list() if g is not None)

    all_genes = sorted(gene_universe)
    g2i = {g: i for i, g in enumerate(all_genes)}
    n_all = len(all_genes)

    fit_gene_mask = np.array([g not in holdout_genes for g in all_genes], dtype=bool)
    assert not any(all_genes[i] in holdout_genes for i in np.flatnonzero(fit_gene_mask)), (
        "CV3 leakage detected in fit_gene_mask!"
    )

    emb_g2i = {g: i for i, g in enumerate(emb_genes)}
    emb_rows = np.array([emb_g2i.get(g, -1) for g in all_genes], dtype=np.int32)
    valid_emb = emb_rows >= 0

    # 1. Geneformer v2 (316M): full 1152d unit vector + centered 1152d + 64d SVD + coverage
    src_gf = raw_embs["geneformer_v2"]
    gf_raw = np.zeros((n_all, src_gf.shape[1]), dtype=np.float32)
    gf_raw[valid_emb] = src_gf[emb_rows[valid_emb]]
    cov_gf = (np.linalg.norm(gf_raw, axis=1) > 0.5).astype(np.float32)
    gf_cent = _center_unit_rows(gf_raw, cov_gf, fit_gene_mask)
    gf_svd = _fit_leakfree_svd(gf_raw, cov_gf, fit_gene_mask, GF_SVD_DIM, seed=42)

    # 2. GTEx tissue expression: 128d unit vector + centered + 32d SVD + coverage
    src_gtex = raw_embs["expr_gtex"]
    gtex_raw = np.zeros((n_all, src_gtex.shape[1]), dtype=np.float32)
    gtex_raw[valid_emb] = src_gtex[emb_rows[valid_emb]]
    cov_gtex = (np.linalg.norm(gtex_raw, axis=1) > 0.5).astype(np.float32)
    gtex_cent = _center_unit_rows(gtex_raw, cov_gtex, fit_gene_mask)
    gtex_svd = _fit_leakfree_svd(gtex_raw, cov_gtex, fit_gene_mask, GTEX_SVD_DIM, seed=43)
    del raw_embs

    # 3. Replogle K562 GWPS & RPE1 Perturb-seq: 48d SVD + delta profiles + direct readout matrix
    k562 = _prepare_replogle_view(
        pm["replogle2022_k562_gwps"], all_genes, g2i, fit_gene_mask, svd_dim=PERT_SVD_DIM, seed=44
    )
    rpe1 = _prepare_replogle_view(
        pm["replogle2022_rpe1"], all_genes, g2i, fit_gene_mask, svd_dim=PERT_SVD_DIM, seed=45
    )

    # 4. DepMap 26Q1 (18,530 genes x 1,208 cell lines): 48d SVD + [mean, std, min] + co-essentiality
    depmap = _prepare_depmap_view(
        pm["depmap_26q1"], all_genes, g2i, fit_gene_mask, svd_dim=DM_SVD_DIM, seed=46
    )
    del pm

    bundle: dict[str, Any] = {
        "gf": {"raw": gf_raw, "cent": gf_cent, "svd": gf_svd, "cov": cov_gf},
        "k562": k562,
        "rpe1": rpe1,
        "depmap": depmap,
        "gtex": {"raw": gtex_raw, "cent": gtex_cent, "svd": gtex_svd, "cov": cov_gtex},
    }
    return all_genes, g2i, bundle


def _replogle_pair_block(
    sa: np.ndarray,
    sb: np.ndarray,
    rep: dict[str, Any],
) -> tuple[np.ndarray, ...]:
    """Compute 10 strictly symmetric Replogle perturbation response & direct compensation features."""
    ca = rep["cov_pert"][sa]
    cb = rep["cov_pert"][sb]
    both = ca * cb
    mean_cov = 0.5 * (ca + cb)

    cos_raw = both * (rep["u_raw"][sa] * rep["u_raw"][sb]).sum(axis=1)
    l2_raw = both * np.sqrt(np.maximum(2.0 - 2.0 * cos_raw, 0.0))
    cos_z = both * (rep["u_z"][sa] * rep["u_z"][sb]).sum(axis=1)

    # Direct directional transcriptional compensation: X[A, B] (A perturbed, B read out) and X[B, A]
    ra = rep["pert_idx"][sa]
    cb_col = rep["read_idx"][sb]
    rb = rep["pert_idx"][sb]
    ca_col = rep["read_idx"][sa]

    m_ab_bool = (ra >= 0) & (cb_col >= 0)
    m_ba_bool = (rb >= 0) & (ca_col >= 0)
    m_ab = m_ab_bool.astype(np.float32)
    m_ba = m_ba_bool.astype(np.float32)

    dmat = rep["delta_mat"]
    v_ab = np.where(m_ab_bool, dmat[np.maximum(ra, 0), np.maximum(cb_col, 0)], 0.0).astype(np.float32)
    v_ba = np.where(m_ba_bool, dmat[np.maximum(rb, 0), np.maximum(ca_col, 0)], 0.0).astype(np.float32)

    both_dir = m_ab * m_ba
    any_dir = 0.5 * (m_ab + m_ba)
    denom_dir = np.maximum(m_ab + m_ba, 1.0)

    # Equal to 0.5 * (X[A, B] + X[B, A]) when both directions are observed; exact measured delta if 1-sided
    comp_mean = (v_ab + v_ba) / denom_dir
    a_fill = np.where(m_ab_bool, v_ab, np.float32(-1e9))
    b_fill = np.where(m_ba_bool, v_ba, np.float32(-1e9))
    comp_max = np.where((m_ab + m_ba) > 0.25, np.maximum(a_fill, b_fill), np.float32(0.0))
    comp_abs = (np.abs(v_ab) + np.abs(v_ba)) / denom_dir

    return both, mean_cov, cos_raw, l2_raw, cos_z, both_dir, any_dir, comp_mean, comp_max, comp_abs


def compute_pair_scalars(
    ia: np.ndarray,
    ib: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 40 strictly symmetric graph-free pairwise features and their active masks."""
    n = len(ia)
    out = np.empty((n, SCALAR_DIM), dtype=np.float32)

    # Column indices of binary/coverage indicators vs continuous features (with active-mask column)
    # Layout (40 columns):
    #  0..4  : GF   [both_gf, mean_gf, cos_gf, l2_gf, cos_gf_cent]
    #  5..14 : K562 [both, mean, cos, l2, cos_z, both_dir, any_dir, comp_mean, comp_max, comp_abs]
    # 15..24 : RPE1 [both, mean, cos, l2, cos_z, both_dir, any_dir, comp_mean, comp_max, comp_abs]
    # 25..32 : DM   [both_dm, mean_dm, pearson_dm, cos_dm, pearson_gls, l2_dm, pos_sq, neg_sq]
    # 33..37 : GTEx [both_gtex, mean_gtex, cos_gtex, l2_gtex, cos_gtex_cent]
    # 38..39 : Cross [coess_x_gtex, coess_x_gf]
    gf = bundle["gf"]
    k562 = bundle["k562"]
    rpe1 = bundle["rpe1"]
    dm = bundle["depmap"]
    gtex = bundle["gtex"]

    for start in range(0, n, PAIR_CHUNK):
        end = min(n, start + PAIR_CHUNK)
        sa, sb = ia[start:end], ib[start:end]

        # 1. Geneformer v2 (cols 0..4)
        ca_gf, cb_gf = gf["cov"][sa], gf["cov"][sb]
        both_gf = ca_gf * cb_gf
        mean_gf = 0.5 * (ca_gf + cb_gf)
        cos_gf = both_gf * (gf["raw"][sa] * gf["raw"][sb]).sum(axis=1)
        l2_gf = both_gf * np.sqrt(np.maximum(2.0 - 2.0 * cos_gf, 0.0))
        cos_gf_cent = both_gf * (gf["cent"][sa] * gf["cent"][sb]).sum(axis=1)

        # 2. Replogle K562 GWPS (cols 5..14)
        k_blk = _replogle_pair_block(sa, sb, k562)

        # 3. Replogle RPE1 (cols 15..24)
        r_blk = _replogle_pair_block(sa, sb, rpe1)

        # 4. DepMap 26Q1 co-essentiality (cols 25..32)
        ca_dm, cb_dm = dm["cov"][sa], dm["cov"][sb]
        both_dm = ca_dm * cb_dm
        mean_dm = 0.5 * (ca_dm + cb_dm)
        pear_dm = both_dm * (dm["u_pearson"][sa] * dm["u_pearson"][sb]).sum(axis=1)
        cos_dm = both_dm * (dm["u_cos"][sa] * dm["u_cos"][sb]).sum(axis=1)
        gls_dm = both_dm * (dm["u_gls"][sa] * dm["u_gls"][sb]).sum(axis=1)
        l2_dm = both_dm * np.sqrt(np.maximum(2.0 - 2.0 * gls_dm, 0.0))
        pos_sq_dm = both_dm * (np.maximum(gls_dm, 0.0) ** 2)
        neg_sq_dm = both_dm * (np.minimum(gls_dm, 0.0) ** 2)

        # 5. GTEx co-expression (cols 33..37)
        ca_gx, cb_gx = gtex["cov"][sa], gtex["cov"][sb]
        both_gx = ca_gx * cb_gx
        mean_gx = 0.5 * (ca_gx + cb_gx)
        cos_gx = both_gx * (gtex["raw"][sa] * gtex["raw"][sb]).sum(axis=1)
        l2_gx = both_gx * np.sqrt(np.maximum(2.0 - 2.0 * cos_gx, 0.0))
        cos_gx_cent = both_gx * (gtex["cent"][sa] * gtex["cent"][sb]).sum(axis=1)

        # 6. Cross-modality graph-free concordance (cols 38..39)
        coess_x_gx = (both_dm * both_gx) * (gls_dm * cos_gx_cent)
        coess_x_gf = (both_dm * both_gf) * (gls_dm * cos_gf_cent)

        out[start:end] = np.stack(
            [
                both_gf,
                mean_gf,
                cos_gf,
                l2_gf,
                cos_gf_cent,
                *k_blk,
                *r_blk,
                both_dm,
                mean_dm,
                pear_dm,
                cos_dm,
                gls_dm,
                l2_dm,
                pos_sq_dm,
                neg_sq_dm,
                both_gx,
                mean_gx,
                cos_gx,
                l2_gx,
                cos_gx_cent,
                coess_x_gx,
                coess_x_gf,
            ],
            axis=1,
        )

    # Map each continuous feature column -> its coverage mask column (-1 for coverage indicators)
    mask_col_map = np.full(SCALAR_DIM, -1, dtype=np.int32)
    for c in (2, 3, 4):
        mask_col_map[c] = 0
    for c in (7, 8, 9):
        mask_col_map[c] = 5
    for c in (12, 13, 14):
        mask_col_map[c] = 11  # active whenever any_dir > 0
    for c in (17, 18, 19):
        mask_col_map[c] = 15
    for c in (22, 23, 24):
        mask_col_map[c] = 21  # active whenever any_dir > 0
    for c in (27, 28, 29, 30, 31, 32):
        mask_col_map[c] = 25
    for c in (35, 36, 37):
        mask_col_map[c] = 33
    mask_col_map[38] = -2  # both_dm * both_gx
    mask_col_map[39] = -3  # both_dm * both_gf

    return out, mask_col_map


class PairScalarStandardizer:
    """Standardize continuous pairwise scalar features strictly on `train` active pairs."""

    def __init__(self, mask_col_map: np.ndarray) -> None:
        self.mask_col_map = mask_col_map
        self.means = np.zeros(SCALAR_DIM, dtype=np.float32)
        self.stds = np.ones(SCALAR_DIM, dtype=np.float32)

    def _active_mask(self, s: np.ndarray, col: int) -> np.ndarray:
        m_code = int(self.mask_col_map[col])
        if m_code >= 0:
            return (s[:, m_code] > 0.25).astype(np.float32)
        if m_code == -2:
            return ((s[:, 25] * s[:, 33]) > 0.5).astype(np.float32)
        if m_code == -3:
            return ((s[:, 25] * s[:, 0]) > 0.5).astype(np.float32)
        return np.ones(len(s), dtype=np.float32)

    def fit(self, s_train: np.ndarray) -> PairScalarStandardizer:
        for c in range(SCALAR_DIM):
            if int(self.mask_col_map[c]) == -1:
                continue
            act = self._active_mask(s_train, c) > 0.5
            if int(act.sum()) > 16:
                self.means[c] = float(s_train[act, c].mean())
                self.stds[c] = max(float(s_train[act, c].std()), 1e-5)
        return self

    def transform(self, s: np.ndarray) -> np.ndarray:
        out = s.copy()
        for c in range(SCALAR_DIM):
            if int(self.mask_col_map[c]) == -1:
                continue
            act = self._active_mask(out, c)
            out[:, c] = np.clip(((out[:, c] - self.means[c]) / self.stds[c]) * act, -8.0, 8.0)
        return out


def build_training_sampler_and_targets(
    tr_h: pl.DataFrame,
    hard_signal: np.ndarray,
    fit_win_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Construct within-screen standardized `-epistasis` and fitness/perturbation-hard negative pools."""
    tr_y = tr_h["label"].to_numpy().astype(np.float32)
    tr_epi_raw = -tr_h["score"].to_numpy().astype(np.float32)
    tr_epi_z = np.zeros_like(tr_epi_raw)

    fa = tr_h["fit_a"].fill_null(0.0).to_numpy().astype(np.float32)
    fb = tr_h["fit_b"].fill_null(0.0).to_numpy().astype(np.float32)
    f_lo = np.minimum(fa, fb)
    f_hi = np.maximum(fa, fb)

    all_neg_global = np.flatnonzero(tr_y < 0.5).astype(np.int32)
    df_idx = tr_h.select(["source", "context"]).with_row_index("idx")

    pos_list: list[int] = []
    fit_windows: list[np.ndarray] = []
    hard_pools: list[np.ndarray] = []
    rand_pools: list[np.ndarray] = []

    for (_, _), grp in df_idx.group_by(["source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy().astype(np.int32)
        vals = tr_epi_raw[idx]
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        scale = max(iqr / 1.349, float(np.std(vals)), 1e-3)
        tr_epi_z[idx] = np.clip((vals - med) / scale, -5.0, 6.0)

        p_idx = idx[tr_y[idx] > 0.5]
        n_idx = idx[tr_y[idx] < 0.5]
        if len(p_idx) == 0:
            continue
        if len(n_idx) < fit_win_size:
            n_idx = all_neg_global

        f_key_n = 0.6 * (f_lo[n_idx] + f_hi[n_idx]) + 0.4 * f_lo[n_idx]
        order_f = np.argsort(f_key_n)
        n_sorted = n_idx[order_f]
        f_sorted = f_key_n[order_f]

        q75 = float(np.quantile(hard_signal[n_idx], 0.75))
        n_hard = n_idx[hard_signal[n_idx] >= q75]
        if len(n_hard) == 0:
            n_hard = n_idx

        for pi in p_idx:
            pos_list.append(int(pi))
            fp = float(0.6 * (f_lo[pi] + f_hi[pi]) + 0.4 * f_lo[pi])
            loc = int(np.searchsorted(f_sorted, fp))
            lo = max(0, loc - fit_win_size // 2)
            hi = min(len(n_sorted), lo + fit_win_size)
            lo = max(0, hi - fit_win_size)
            win_arr = n_sorted[lo:hi]
            if len(win_arr) < fit_win_size:
                win_arr = np.resize(win_arr, fit_win_size)
            fit_windows.append(win_arr.astype(np.int32))
            hard_pools.append(n_hard)
            rand_pools.append(n_idx)

    pos_indices = np.array(pos_list, dtype=np.int32)
    fit_win_mat = np.stack(fit_windows, axis=0)
    return tr_y, tr_epi_z, pos_indices, fit_win_mat, hard_pools, rand_pools


def sample_balanced_epoch(
    rng: np.random.Generator,
    pos_indices: np.ndarray,
    fit_win_mat: np.ndarray,
    hard_pools: list[np.ndarray],
    rand_pools: list[np.ndarray],
) -> np.ndarray:
    """Sample 1 positive : 2 fitness-matched negs : 1 hard neg : 1 random screen neg."""
    m, w = fit_win_mat.shape
    rows = np.arange(m)
    f1 = fit_win_mat[rows, rng.integers(0, w, size=m)]
    f2 = fit_win_mat[rows, rng.integers(0, w, size=m)]
    h1 = np.fromiter((p[rng.integers(len(p))] for p in hard_pools), dtype=np.int32, count=m)
    r1 = np.fromiter((p[rng.integers(len(p))] for p in rand_pools), dtype=np.int32, count=m)
    epoch_idx = np.concatenate([pos_indices, f1, f2, h1, r1])
    rng.shuffle(epoch_idx)
    return epoch_idx


class CilantroResidualBlock(nn.Module):
    """Residual MLP block with LayerNorm, SiLU, and Dropout."""

    def __init__(self, d_hid: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.block(x))


class GatedModalityBranch(nn.Module):
    """Coverage-gated single-modality encoder (`Dropout -> Linear -> LayerNorm -> SiLU -> Dropout`)."""

    def __init__(self, d_in: int, d_out: int, in_drop: float = 0.15, out_drop: float = 0.20) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(in_drop) if in_drop > 0.0 else nn.Identity()
        self.fc = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.out_drop = nn.Dropout(out_drop)

    def forward(self, x: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        h = self.out_drop(F.silu(self.norm(self.fc(self.in_drop(x)))))
        return h * cov.unsqueeze(-1)


class CilantroSLNet(nn.Module):
    """Strictly symmetric CILANTRO-SL Residual MLP over perturbation & FM representations."""

    def __init__(
        self,
        d_gf_raw: int,
        d_scalar: int = SCALAR_DIM,
        d_z: int = 160,
        n_heads: int = 16,
        d_rank: int = 16,
        d_hid: int = 256,
        sum_scale: float = 0.18,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_rank = d_rank
        self.sum_scale = sum_scale

        # Per-modality coverage-gated gene encoders
        self.gf_raw_drop = nn.Dropout(0.30)
        self.enc_gf = GatedModalityBranch(d_gf_raw + GF_SVD_DIM, 64, in_drop=0.0, out_drop=0.20)
        self.enc_k562 = GatedModalityBranch(PERT_SVD_DIM, 48, in_drop=0.10, out_drop=0.20)
        self.enc_rpe1 = GatedModalityBranch(PERT_SVD_DIM, 32, in_drop=0.10, out_drop=0.20)
        self.enc_dm = GatedModalityBranch(DM_SVD_DIM + 3, 48, in_drop=0.10, out_drop=0.20)
        self.enc_gtex = GatedModalityBranch(GTEX_SVD_DIM, 32, in_drop=0.10, out_drop=0.20)

        # Unified multi-modal contextual gene embedding z_g in R^160 (64+48+32+48+32+7 = 231)
        self.gene_fuse = nn.Sequential(
            nn.Linear(231, d_z),
            nn.LayerNorm(d_z),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.gene_res = CilantroResidualBlock(d_z, dropout=0.20)

        # Indefinite symmetric low-rank bilinear interaction on (z_a, z_b)
        self.bilin_p = nn.Linear(d_z, n_heads * d_rank, bias=False)
        self.bilin_q = nn.Linear(d_z, n_heads * d_rank, bias=False)

        # Pair Residual MLP over [z_a + z_b, |z_a - z_b|, z_a * z_b, bilin, s_pair]
        d_pair = 3 * d_z + n_heads + d_scalar
        self.in_proj = nn.Sequential(
            nn.Linear(d_pair, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res1 = CilantroResidualBlock(d_hid, dropout=0.25)
        self.res2 = CilantroResidualBlock(d_hid, dropout=0.25)

        self.head_cls = nn.Linear(d_hid, 1)
        self.head_epi = nn.Linear(d_hid, 1)
        self.scalar_skip_cls = nn.Linear(d_scalar, 1, bias=False)
        self.scalar_skip_epi = nn.Linear(d_scalar, 1, bias=False)
        nn.init.normal_(self.scalar_skip_cls.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.scalar_skip_epi.weight, mean=0.0, std=0.02)

    def encode_unique_genes(
        self,
        uniq_idx: torch.Tensor,
        gt: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        c_gf = gt["cov_gf"][uniq_idx]
        c_k5 = gt["cov_k562_pert"][uniq_idx]
        c_k5_r = gt["cov_k562_read"][uniq_idx]
        c_rp = gt["cov_rpe1_pert"][uniq_idx]
        c_rp_r = gt["cov_rpe1_read"][uniq_idx]
        c_dm = gt["cov_dm"][uniq_idx]
        c_gx = gt["cov_gtex"][uniq_idx]

        x_gf = torch.cat([self.gf_raw_drop(gt["gf_raw"][uniq_idx]), gt["gf_svd"][uniq_idx]], dim=-1)
        u_gf = self.enc_gf(x_gf, c_gf)
        u_k5 = self.enc_k562(gt["k562_svd"][uniq_idx], c_k5)
        u_rp = self.enc_rpe1(gt["rpe1_svd"][uniq_idx], c_rp)
        x_dm = torch.cat([gt["dm_svd"][uniq_idx], gt["dm_stats"][uniq_idx]], dim=-1)
        u_dm = self.enc_dm(x_dm, c_dm)
        u_gx = self.enc_gtex(gt["gtex_svd"][uniq_idx], c_gx)

        cov_vec = torch.stack([c_gf, c_k5, c_k5_r, c_rp, c_rp_r, c_dm, c_gx], dim=-1)
        fused = self.gene_fuse(torch.cat([u_gf, u_k5, u_rp, u_dm, u_gx, cov_vec], dim=-1))
        return self.gene_res(fused)

    def forward_from_encoded(
        self,
        z_genes: torch.Tensor,
        ia_local: torch.Tensor,
        ib_local: torch.Tensor,
        scal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = ia_local.shape[0]
        za = z_genes[ia_local]
        zb = z_genes[ib_local]

        # Strictly symmetric pair combination: [z_a + z_b, |z_a - z_b|, z_a * z_b]
        z_sum = self.sum_scale * (za + zb)
        z_diff = torch.abs(za - zb)
        z_prod = za * zb

        scale = 1.0 / float(np.sqrt(self.d_rank))
        pa = self.bilin_p(za).view(bsz, self.n_heads, self.d_rank)
        qa = self.bilin_q(za).view(bsz, self.n_heads, self.d_rank)
        pb = self.bilin_p(zb).view(bsz, self.n_heads, self.d_rank)
        qb = self.bilin_q(zb).view(bsz, self.n_heads, self.d_rank)
        bil = 0.5 * scale * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1))

        pair_in = torch.cat([z_sum, z_diff, z_prod, bil, scal], dim=-1)
        h = self.res2(self.res1(self.in_proj(pair_in)))

        logit = self.head_cls(h).squeeze(-1) + self.scalar_skip_cls(scal).squeeze(-1)
        epi = self.head_epi(h).squeeze(-1) + self.scalar_skip_epi(scal).squeeze(-1)
        return logit, epi

    def forward_batch(
        self,
        ia: torch.Tensor,
        ib: torch.Tensor,
        scal: torch.Tensor,
        gt: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cat_g = torch.cat([ia, ib], dim=0)
        uniq, inv = torch.unique(cat_g, return_inverse=True)
        z_genes = self.encode_unique_genes(uniq, gt)
        bsz = ia.shape[0]
        return self.forward_from_encoded(z_genes, inv[:bsz], inv[bsz:], scal)


def build_device_gene_tensors(bundle: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Move per-gene feature matrices onto `DEVICE` once for fast training & inference."""
    return {
        "gf_raw": torch.from_numpy(bundle["gf"]["raw"]).to(DEVICE),
        "gf_svd": torch.from_numpy(bundle["gf"]["svd"]).to(DEVICE),
        "cov_gf": torch.from_numpy(bundle["gf"]["cov"]).to(DEVICE),
        "k562_svd": torch.from_numpy(bundle["k562"]["svd"]).to(DEVICE),
        "cov_k562_pert": torch.from_numpy(bundle["k562"]["cov_pert"]).to(DEVICE),
        "cov_k562_read": torch.from_numpy(bundle["k562"]["cov_read"]).to(DEVICE),
        "rpe1_svd": torch.from_numpy(bundle["rpe1"]["svd"]).to(DEVICE),
        "cov_rpe1_pert": torch.from_numpy(bundle["rpe1"]["cov_pert"]).to(DEVICE),
        "cov_rpe1_read": torch.from_numpy(bundle["rpe1"]["cov_read"]).to(DEVICE),
        "dm_svd": torch.from_numpy(bundle["depmap"]["svd"]).to(DEVICE),
        "dm_stats": torch.from_numpy(bundle["depmap"]["stats"]).to(DEVICE),
        "cov_dm": torch.from_numpy(bundle["depmap"]["cov"]).to(DEVICE),
        "gtex_svd": torch.from_numpy(bundle["gtex"]["svd"]).to(DEVICE),
        "cov_gtex": torch.from_numpy(bundle["gtex"]["cov"]).to(DEVICE),
    }


@torch.no_grad()
def predict_human_pairs(
    model: CilantroSLNet,
    ia_np: np.ndarray,
    ib_np: np.ndarray,
    s_np: np.ndarray,
    gt: dict[str, torch.Tensor],
    batch_size: int = 16384,
) -> np.ndarray:
    """Score human pairs cleanly by encoding unique genes once on `DEVICE` and batching the pair MLP."""
    model.eval()
    uniq_np, inv = np.unique(np.concatenate([ia_np, ib_np]), return_inverse=True)
    uniq_t = torch.from_numpy(uniq_np).long().to(DEVICE)
    z_genes = model.encode_unique_genes(uniq_t, gt)

    n = len(ia_np)
    inv_a = inv[:n]
    inv_b = inv[n:]
    preds = np.empty(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        ia_l = torch.from_numpy(inv_a[start:end]).long().to(DEVICE)
        ib_l = torch.from_numpy(inv_b[start:end]).long().to(DEVICE)
        sc_t = torch.from_numpy(s_np[start:end]).to(DEVICE)
        logit, epi = model.forward_from_encoded(z_genes, ia_l, ib_l, sc_t)
        score_t = 0.85 * torch.sigmoid(logit) + 0.15 * torch.sigmoid(epi)
        preds[start:end] = score_t.detach().cpu().numpy()

    return preds


class FastHumanValEvaluator:
    """In-memory exact human CV3 `val` screen evaluator for fast epoch early stopping."""

    def __init__(self, va_h: pl.DataFrame) -> None:
        y_all = va_h["label"].to_numpy().astype(np.int8)
        fa_all = va_h["fit_a"].to_numpy().astype(np.float64)
        fb_all = va_h["fit_b"].to_numpy().astype(np.float64)
        para_all = va_h["is_paralog"].to_numpy().astype(bool)

        df_idx = va_h.select(["source", "context"]).with_row_index("idx")
        self.screens: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        for (_, _), grp in df_idx.group_by(["source", "context"], maintain_order=True):
            idx = grp["idx"].to_numpy()
            y = y_all[idx]
            pos = int(y.sum())
            neg = len(y) - pos
            if pos >= 5 and neg >= 20:
                self.screens.append((idx, y, fa_all[idx], fb_all[idx], para_all[idx], float(np.sqrt(pos))))

    def score_composite(self, human_preds: np.ndarray) -> tuple[float, float, float, float]:
        p64 = np.asarray(human_preds, dtype=np.float64)
        au_w, mf_w, np_w = [], [], []
        for idx, y, fa, fb, para, w in self.screens:
            s = p64[idx]
            au_w.append((fast_auroc(y, s), w))
            mf_w.append((matched_fitness_auroc(y, s, fa, fb), w))
            np_mask = ~para
            np_y = y[np_mask]
            np_pos = int(np_y.sum())
            if np_pos >= 5 and (len(np_y) - np_pos) >= 20:
                np_w.append((fast_auroc(np_y, s[np_mask]), w))

        def _wavg(pairs: list[tuple[float, float]]) -> float:
            valid = [(v, wt) for v, wt in pairs if np.isfinite(v) and wt > 0]
            if not valid:
                return 0.5
            vals, wts = zip(*valid)
            return float(np.average(vals, weights=wts))

        auroc = _wavg(au_w)
        mf = _wavg(mf_w)
        nonpara = _wavg(np_w)
        comp = 0.35 * auroc + 0.40 * mf + 0.25 * nonpara
        return comp, auroc, mf, nonpara


class MondrianSplitConformalCalibrator:
    """Mondrian (negative-conditional) split-conformal calibrator fitted strictly on human CV3 `val`.

    Nonconformity under H0 (Y = 0, non-SL): `alpha(s) = 1 - s`.
    Exact split-conformal p-value:
        `p_conf(s) = (1 + #{s_val_neg >= s}) / (N_neg + 1)`
    Calibrated confidence score:
        `c_conf(s) = 1 - p_conf(s)` (plus tiny strictly monotone sub-bin tie-breaker
        `0.005 * clip(s, 0, 1) / (N_neg + 1)` that preserves exact conformal alpha
        thresholds at every percentile `alpha in {0.01, ..., 0.99}` while eliminating
        artificial step-function ties in top-1% ranking).
    """

    def __init__(self) -> None:
        self.neg_scores_sorted: np.ndarray | None = None
        self.n_neg: int = 0

    def fit(self, val_raw_scores: np.ndarray, val_labels: np.ndarray) -> MondrianSplitConformalCalibrator:
        neg_mask = val_labels < 0.5
        neg_s = np.asarray(val_raw_scores[neg_mask], dtype=np.float64)
        if len(neg_s) < 20:
            raise RuntimeError(f"Insufficient validation negatives ({len(neg_s)}) for conformal calibration")
        self.neg_scores_sorted = np.sort(neg_s, kind="mergesort")
        self.n_neg = int(len(self.neg_scores_sorted))
        return self

    def p_values(self, raw_scores: np.ndarray) -> np.ndarray:
        assert self.neg_scores_sorted is not None
        s64 = np.asarray(raw_scores, dtype=np.float64)
        idx_first_ge = np.searchsorted(self.neg_scores_sorted, s64, side="left")
        count_ge = self.n_neg - idx_first_ge
        return (1.0 + count_ge) / float(self.n_neg + 1)

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        assert self.neg_scores_sorted is not None
        s64 = np.asarray(raw_scores, dtype=np.float64)
        idx_first_ge = np.searchsorted(self.neg_scores_sorted, s64, side="left")
        # idx_first_ge / (n_neg + 1) == 1.0 - p_conf(s) identically; 0.005 * s breaks within-bin ties
        # without ever crossing any 1% conformal decision boundary (since 0.005 < 0.01).
        tie_break = 0.005 * np.clip(s64, 0.0, 1.0)
        return (idx_first_ge.astype(np.float64) + tie_break) / float(self.n_neg + 1)

    def empirical_rates(
        self,
        raw_scores: np.ndarray,
        labels: np.ndarray,
        alphas: tuple[float, ...] = (0.05, 0.10),
    ) -> dict[float, dict[str, float]]:
        pvals = self.p_values(raw_scores)
        confs = self.calibrate(raw_scores)
        y = np.asarray(labels, dtype=np.int8)
        neg_m = y == 0
        pos_m = y == 1
        rates: dict[float, dict[str, float]] = {}
        for alpha in alphas:
            called = pvals <= alpha
            called_conf = confs >= (1.0 - alpha)
            assert np.array_equal(called, called_conf), (
                f"Conformal threshold mismatch at alpha={alpha}"
            )
            fpr = float(called[neg_m].mean()) if neg_m.any() else float("nan")
            tpr = float(called[pos_m].mean()) if pos_m.any() else float("nan")
            rates[alpha] = {"fpr": fpr, "tpr": tpr, "n_called": int(called.sum())}
        return rates


def eval_human_on_split(
    human_preds: np.ndarray,
    split_df: pl.DataFrame,
    split_name: str,
    boot: int = 0,
) -> dict[str, Any]:
    """Place human predictions into full SLB 1 split with neutral `0.5` for non-human rows and score."""
    full_preds = np.full(len(split_df), 0.5, dtype=np.float64)
    hum_mask = (split_df["species"] == "human").to_numpy()
    full_preds[hum_mask] = np.asarray(human_preds, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        return evaluate(full_preds, split=split_name, boot=boot, seed=0)


def train_cilantro_ensemble(
    bundle: dict[str, Any],
    va_h: pl.DataFrame,
    tr_ia: np.ndarray,
    tr_ib: np.ndarray,
    va_ia: np.ndarray,
    va_ib: np.ndarray,
    te_ia: np.ndarray,
    te_ib: np.ndarray,
    s_tr: np.ndarray,
    s_va: np.ndarray,
    s_te: np.ndarray,
    sampler_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]],
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 10,
    patience: int = 3,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, list[CilantroSLNet], dict[str, torch.Tensor]]:
    """Train the 3-seed symmetric CILANTRO-SL Residual MLP ensemble on human CV3 `train`."""
    tr_y, tr_epi_z, pos_indices, fit_win_mat, hard_pools, rand_pools = sampler_pack
    gt = build_device_gene_tensors(bundle)
    d_gf_raw = int(bundle["gf"]["raw"].shape[1])
    val_fast = FastHumanValEvaluator(va_h)

    val_ens = np.zeros(len(va_ia), dtype=np.float64)
    test_ens = np.zeros(len(te_ia), dtype=np.float64)
    models: list[CilantroSLNet] = []

    base_lr = 5.0e-4
    for seed in seeds:
        t_s = time.perf_counter()
        torch.manual_seed(seed)
        if DEVICE.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(2026 + seed)

        model = CilantroSLNet(d_gf_raw=d_gf_raw, d_scalar=s_tr.shape[1]).to(DEVICE)

        # Stronger L2 decay on the wide 1152d Geneformer linear projection to guard unseen CV3 families
        gf_high_decay: list[nn.Parameter] = []
        std_params: list[nn.Parameter] = []
        for pname, p in model.named_parameters():
            if "enc_gf.fc.weight" in pname:
                gf_high_decay.append(p)
            else:
                std_params.append(p)

        opt = torch.optim.AdamW(
            [
                {"params": gf_high_decay, "weight_decay": 5.0e-2},
                {"params": std_params, "weight_decay": 1.5e-2},
            ],
            lr=base_lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - 1, 1), eta_min=2.0e-5)

        best_sel = -1.0
        best_ep = 0
        best_vp: np.ndarray | None = None
        best_state: dict[str, Any] | None = None
        stale = 0

        for ep in range(1, epochs + 1):
            model.train()
            ep_idx = sample_balanced_epoch(rng, pos_indices, fit_win_mat, hard_pools, rand_pools)
            n_steps = max(1, (len(ep_idx) + batch_size - 1) // batch_size)

            for step_i, start in enumerate(range(0, len(ep_idx), batch_size)):
                if ep == 1:
                    warm_lr = base_lr * float(step_i + 1) / float(n_steps)
                    for pg in opt.param_groups:
                        pg["lr"] = warm_lr

                b = ep_idx[start : start + batch_size]
                ia_b = torch.from_numpy(tr_ia[b]).long().to(DEVICE)
                ib_b = torch.from_numpy(tr_ib[b]).long().to(DEVICE)
                sc_b = torch.from_numpy(s_tr[b]).to(DEVICE)
                yb = torch.from_numpy(tr_y[b]).to(DEVICE)
                eb = torch.from_numpy(tr_epi_z[b]).to(DEVICE)

                logit, epi_pred = model.forward_batch(ia_b, ib_b, sc_b, gt)
                pos_w = torch.where(yb > 0.5, 2.0, 1.0)
                loss_bce = F.binary_cross_entropy_with_logits(logit, yb, weight=pos_w)
                loss_epi = F.huber_loss(epi_pred, eb, delta=1.5)
                loss = loss_bce + 0.30 * loss_epi

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if ep >= 2:
                sched.step()

            vp = predict_human_pairs(model, va_ia, va_ib, s_va, gt)
            sel, v_au, v_mf, v_np = val_fast.score_composite(vp)
            if sel > best_sel + 1e-5:
                best_sel = sel
                best_ep = ep
                best_vp = vp
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience and ep >= 4:
                    break

        assert best_state is not None and best_vp is not None
        model.load_state_dict(best_state)
        tp = predict_human_pairs(model, te_ia, te_ib, s_te, gt)

        val_ens += best_vp.astype(np.float64) / len(seeds)
        test_ens += tp.astype(np.float64) / len(seeds)
        models.append(model)
        _, b_au, b_mf, b_np = val_fast.score_composite(best_vp)
        print(
            f"  [cilantro_sl] seed={seed} best_ep={best_ep:02d} ({time.perf_counter() - t_s:.1f}s) "
            f"val_comp={best_sel:.4f} (AUROC={b_au:.4f}, MF={b_mf:.4f}, NonPara={b_np:.4f})"
        )

    return val_ens.astype(np.float32), test_ens.astype(np.float32), models, gt


def _fmt_metrics(d: dict[str, float]) -> str:
    return (
        f"AUROC={d['auroc']:.4f} | MF={d['mf_auroc']:.4f} | "
        f"NonPara={d['nonpara_auroc']:.4f} | Lift@1%={d['lift_1pct']:.2f}x | "
        f"Spearman={d['spearman']:.4f}"
    )


def run() -> None:
    t0 = time.perf_counter()
    print(f"=== SLB 1 Strict-CV3: CILANTRO-SL (bioRxiv Feb 2026) [device={DEVICE}] ===")

    tr_h = load_split("train", species="human")
    va_all = load_split("val")
    te_all = load_split("test")
    va_h = va_all.filter(pl.col("species") == "human")
    te_h = te_all.filter(pl.col("species") == "human")

    # 1. Leak-free, strictly graph-free human feature bundle
    all_genes, g2i, bundle = prepare_cilantro_human_bundle(va_h, te_h, tr_h)
    print(
        f"Prepared leak-free human gene representations ({len(all_genes):,d} genes; "
        f"GF64 + K562_48 + RPE1_48 + DepMap48 + GTEx32) in {time.perf_counter() - t0:.1f}s"
    )

    tr_ia = np.array([g2i[g] for g in tr_h["gene_a"].to_list()], dtype=np.int32)
    tr_ib = np.array([g2i[g] for g in tr_h["gene_b"].to_list()], dtype=np.int32)
    va_ia = np.array([g2i[g] for g in va_h["gene_a"].to_list()], dtype=np.int32)
    va_ib = np.array([g2i[g] for g in va_h["gene_b"].to_list()], dtype=np.int32)
    te_ia = np.array([g2i[g] for g in te_h["gene_a"].to_list()], dtype=np.int32)
    te_ib = np.array([g2i[g] for g in te_h["gene_b"].to_list()], dtype=np.int32)

    # 2. Pairwise graph-free features & fitness-matched hard negative pools
    t_pair = time.perf_counter()
    s_tr_raw, mask_col_map = compute_pair_scalars(tr_ia, tr_ib, bundle)
    s_va_raw, _ = compute_pair_scalars(va_ia, va_ib, bundle)
    s_te_raw, _ = compute_pair_scalars(te_ia, te_ib, bundle)

    scaler = PairScalarStandardizer(mask_col_map).fit(s_tr_raw)
    s_tr = scaler.transform(s_tr_raw)
    s_va = scaler.transform(s_va_raw)
    s_te = scaler.transform(s_te_raw)

    # Hard negative pool signal: standardized DepMap co-essentiality + Geneformer + K562 + GTEx cosines
    hard_sig_tr = s_tr[:, 29] + 0.7 * s_tr[:, 4] + 0.5 * s_tr[:, 9] + 0.5 * s_tr[:, 37]
    sampler_pack = build_training_sampler_and_targets(tr_h, hard_sig_tr)
    print(f"Precomputed {SCALAR_DIM}d graph-free pair features & sampler in {time.perf_counter() - t_pair:.1f}s")

    # 3. Train 3-seed symmetric Residual MLP ensemble on human CV3 `train`
    print("\n--- Training 3-Seed Symmetric CILANTRO-SL Residual MLP Ensemble ---")
    va_raw_ens, te_raw_ens, models, gt = train_cilantro_ensemble(
        bundle,
        va_h,
        tr_ia,
        tr_ib,
        va_ia,
        va_ib,
        te_ia,
        te_ib,
        s_tr,
        s_va,
        s_te,
        sampler_pack,
    )

    # 4. Mondrian Split-Conformal Calibration strictly on human CV3 `val` negatives
    va_y = va_h["label"].to_numpy().astype(np.int8)
    te_y = te_h["label"].to_numpy().astype(np.int8)
    calibrator = MondrianSplitConformalCalibrator().fit(va_raw_ens, va_y)

    va_conf = calibrator.calibrate(va_raw_ens)
    te_conf = calibrator.calibrate(te_raw_ens)

    val_rates = calibrator.empirical_rates(va_raw_ens, va_y, alphas=(0.05, 0.10))
    test_rates = calibrator.empirical_rates(te_raw_ens, te_y, alphas=(0.05, 0.10))
    print("\n--- Mondrian Split-Conformal Calibration (Calibrated on Human CV3 Val Negatives) ---")
    print(
        f"  N_val_neg={calibrator.n_neg:,d} | "
        f"alpha=0.05: Test FPR={test_rates[0.05]['fpr']:.4f}, Test TPR={test_rates[0.05]['tpr']:.4f} "
        f"(Val FPR={val_rates[0.05]['fpr']:.4f}, Val TPR={val_rates[0.05]['tpr']:.4f}) | "
        f"alpha=0.10: Test FPR={test_rates[0.10]['fpr']:.4f}, Test TPR={test_rates[0.10]['tpr']:.4f} "
        f"(Val FPR={val_rates[0.10]['fpr']:.4f}, Val TPR={val_rates[0.10]['tpr']:.4f})"
    )

    # 5. Strict symmetry check: score(A, B) == score(B, A)
    n_chk = min(4096, len(te_ia))
    s_ab_chk = scaler.transform(compute_pair_scalars(te_ia[:n_chk], te_ib[:n_chk], bundle)[0])
    s_ba_chk = scaler.transform(compute_pair_scalars(te_ib[:n_chk], te_ia[:n_chk], bundle)[0])
    raw_ab = sum(predict_human_pairs(m, te_ia[:n_chk], te_ib[:n_chk], s_ab_chk, gt) for m in models) / len(models)
    raw_ba = sum(predict_human_pairs(m, te_ib[:n_chk], te_ia[:n_chk], s_ba_chk, gt) for m in models) / len(models)
    conf_ab = calibrator.calibrate(raw_ab)
    conf_ba = calibrator.calibrate(raw_ba)
    max_asym = float(np.max(np.abs(conf_ab - conf_ba)))
    print(f"  Symmetry check on {n_chk} swapped test pairs: max |score(A,B) - score(B,A)| = {max_asym:.3e}")
    assert max_asym < 1e-6, f"Pair symmetry violated: {max_asym}"

    # 6. Assemble full SLB 1 `val` and `test` prediction arrays (0.5 for non-human rows)
    full_val_preds = np.full(len(va_all), 0.5, dtype=np.float64)
    full_val_preds[(va_all["species"] == "human").to_numpy()] = va_conf
    assert np.isfinite(full_val_preds).all(), "Non-finite values in full_val_preds!"

    pred_array = np.full(len(te_all), 0.5, dtype=np.float64)
    pred_array[(te_all["species"] == "human").to_numpy()] = te_conf
    assert np.isfinite(pred_array).all(), "Non-finite values in test pred_array!"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        val_res = evaluate(full_val_preds, split="val", boot=0)
        m = evaluate(pred_array, split="test", boot=50)

    vh = val_res["species"]["human"]
    th = m["species"]["human"]
    hl = m["headline"]

    print(f"\n  cilantro_sl HUMAN VAL : {_fmt_metrics(vh)}")
    print(f"  cilantro_sl HUMAN TEST: {_fmt_metrics(th)}")
    print(f"  cilantro_sl HEADLINE  : {_fmt_metrics(hl)} (non-human set to neutral 0.5)")

    notes = (
        "Strictly graph-free (no PPI, STRING, KG, GO, or curated paralog edges) CILANTRO-SL human model "
        "on SLB 1 strict CV3: Geneformer v2 (1152d unit + leak-free 64d SVD), Replogle K562 GWPS & RPE1 "
        "Perturb-seq (48d SVDs + perturbation cosine/L2 + direct symmetrized transcriptional compensation "
        "0.5*(X[A,B]+X[B,A]) and max(X[A,B],X[B,A])), DepMap 26Q1 across 1,208 cell lines (48d SVD + "
        "mean/std/min dependency + Pearson/cosine co-essentiality), and GTEx tissue expression (32d SVD + "
        "co-expression cosine); 3-seed symmetric LayerNorm+SiLU+Dropout Residual MLP ensemble trained on "
        "fitness-matched hard negatives (BCE + 0.3*Huber(-epistasis)) with Mondrian split-conformal "
        f"calibration on human CV3 val negatives (N_neg={calibrator.n_neg}). Non-human rows in test set to "
        "neutral 0.5. "
        f"Human CV3 Test AUROC={th['auroc']:.4f} (MF={th['mf_auroc']:.4f}, NonPara={th['nonpara_auroc']:.4f}, "
        f"Lift@1%={th['lift_1pct']:.2f}x, Spearman={th['spearman']:.4f}); "
        f"Human CV3 Val AUROC={vh['auroc']:.4f} (MF={vh['mf_auroc']:.4f}, NonPara={vh['nonpara_auroc']:.4f}, "
        f"Lift@1%={vh['lift_1pct']:.2f}x, Spearman={vh['spearman']:.4f}). "
        f"Split-conformal empirical Test FPR/TPR: alpha=0.05 -> FPR={test_rates[0.05]['fpr']:.4f}, "
        f"TPR={test_rates[0.05]['tpr']:.4f} (Val FPR={val_rates[0.05]['fpr']:.4f}, TPR={val_rates[0.05]['tpr']:.4f}); "
        f"alpha=0.10 -> FPR={test_rates[0.10]['fpr']:.4f}, TPR={test_rates[0.10]['tpr']:.4f} "
        f"(Val FPR={val_rates[0.10]['fpr']:.4f}, TPR={val_rates[0.10]['tpr']:.4f})."
    )

    out_path = save_result(
        "cilantro_sl",
        m,
        family="Perturbation + Conformal FM",
        year="2026",
        paper="CILANTRO-SL (bioRxiv Feb 2026)",
        notes=notes,
        track="cv3",
    )
    print(f"\nSaved -> {out_path} in {time.perf_counter() - t0:.1f}s total.")


if __name__ == "__main__":
    run()
