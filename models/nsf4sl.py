"""NSF4SL (Bioinformatics) on the SLB 1 strict-CV3 and zero-shot cross-species tracks.

Reference:
  Wang et al., "NSF4SL: negative-sample-free contrastive learning for ranking
  synthetic lethal partner genes in human cancers", Bioinformatics (2022/2023).

SLB 1 Strict-CV3 & Zero-Leakage Architecture:
  1. Multi-View Inductive Gene Representation (strictly gene-ID-free & label-free):
     - Shared 64d SVD of universal `esmc_6b` protein language model embeddings
       (fit once strictly on non-holdout training genes across species).
     - Shared 48d SVD of universal `harrier_0p6b` functional text embeddings
       (fit once strictly on non-holdout training genes across species).
     - Inductive 1-hop sparse `.tocsr()` symmetric-normalized PPI and STRING
       neighbor-smoothed `esmc_6b` (64d + 64d) and `harrier_0p6b` (48d + 48d),
       operating identically across all species including zero-shot `xspecies`.
     - CV3-only functional/interactome views (active in `cv3`, strictly zero-masked
       to 0.0 in `xspecies`): `go_svd` (48d), `domain_svd` (32d), plus non-holdout
       per-species 32d SVDs of `ppi_emb` and `string_emb`.
     - Standardized per view strictly on non-holdout training genes.
  2. True Positive-Only BYOL Contrastive Architecture (ZERO negative SL pairs seen):
     - Online encoder `f_online(x)`: 2-layer Residual MLP (`LayerNorm + GELU + Dropout`)
       mapping standardized multi-view gene inputs to L2-normalized `z in R^128`.
     - Online predictor `q_online(z)`: BYOL bottleneck (`128 -> 256 -> LayerNorm -> GELU -> 128`)
       producing L2-normalized `p in R^128`.
     - Momentum target encoder `f_target(x)`: stop-gradient exponential moving average
       of `f_online` with cosine `tau` schedule `0.99 -> 0.999`, producing L2-normalized `t in R^128`.
  3. Positive-Only Training Objective (strictly `label == 1` training pairs):
     - Global symmetric SL partner alignment:
         L_global = (2 - 2 * cos(q(f_online(A)), f_target(B)))
                  + (2 - 2 * cos(q(f_online(B)), f_target(A)))
     - Local multi-view dropout consistency:
         L_local  = (2 - 2 * cos(q(f_online(A_aug)), f_target(A)))
                  + (2 - 2 * cos(q(f_online(B_aug)), f_target(B)))
     - Gentle unit-sphere-calibrated VICReg variance/covariance regularizer
       (`L_var + 0.05 * L_cov`) across unique genes in each positive batch to
       prevent dimensional collapse over 25 epochs.
  4. Exact Symmetric Inference & 2-Seed Ensemble:
     - `score(A, B) = 0.5 * (cos(q(f_online(A)), f_target(B)) + cos(q(f_online(B)), f_target(A)))`
       guaranteeing exact `max_asym == 0.0`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Configure CPU BLAS thread caps prior to numerical imports (never mask CUDA!).
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sl.data import HEADLINE_SPECIES, load_families, load_split
from sl.eval import _eval_screen, _weighted_avg, evaluate, save_result
from sl.features import load_gene_embeddings, load_pair_edges

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    torch.set_num_threads(6)
    DEVICE = torch.device("cpu")

ESMC_DIM = 64
HARRIER_DIM = 48
GO_DIM = 48
DOM_DIM = 32
NET_EMB_DIM = 32
EMB_DIM = 128
HIDDEN_DIM = 256


# ---------------------------------------------------------------------------
# 1. Raw Unlabeled Biological Feature & Sparse Graph Cache
# ---------------------------------------------------------------------------


@dataclass
class SpeciesRawBio:
    species: str
    genes: list[str]
    gene_to_local: dict[str, int]
    esmc_raw: np.ndarray
    has_esmc: np.ndarray
    harrier_raw: np.ndarray
    has_harrier: np.ndarray
    go_48: np.ndarray
    has_go: np.ndarray
    dom_32: np.ndarray
    has_dom: np.ndarray
    ppi_emb_raw: np.ndarray
    has_ppi_emb: np.ndarray
    str_emb_raw: np.ndarray
    has_str_emb: np.ndarray
    a_ppi_sym: sp.csr_matrix
    a_str_sym: sp.csr_matrix


def _unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize non-zero rows and return `(unit_matrix, has_signal_mask)`."""
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 2 or arr.shape[1] == 0:
        n = arr.shape[0] if arr.ndim >= 1 else 0
        return np.zeros((n, 0), dtype=np.float32), np.zeros(n, dtype=bool)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    has = norms[:, 0] > 1e-6
    out = np.divide(arr, np.maximum(norms, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _slice_or_pad_unit(mat: np.ndarray, target_dim: int, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Slice or zero-pad embedding columns to `target_dim` and unit-normalize active rows."""
    if mat is None or mat.ndim != 2 or mat.shape[1] == 0:
        return np.zeros((n_rows, target_dim), dtype=np.float32), np.zeros(n_rows, dtype=bool)
    cur = mat.shape[1]
    if cur >= target_dim:
        sub = mat[:, :target_dim].astype(np.float32, copy=True)
    else:
        sub = np.zeros((n_rows, target_dim), dtype=np.float32)
        sub[:, :cur] = mat.astype(np.float32)
    return _unit_rows(sub)


def _build_sym_norm_csr(
    edges: dict[tuple[str, str], float],
    gene_to_idx: dict[str, int],
    n_genes: int,
) -> sp.csr_matrix:
    """Build symmetric degree-normalized sparse adjacency `D^{-1/2} A D^{-1/2}` as `.tocsr()`."""
    if not edges or n_genes == 0:
        return sp.csr_matrix((n_genes, n_genes), dtype=np.float32)

    us: list[int] = []
    vs: list[int] = []
    ws: list[float] = []
    get_idx = gene_to_idx.get
    for (ga, gb), w in edges.items():
        ia = get_idx(ga)
        ib = get_idx(gb)
        if ia is not None and ib is not None and ia != ib and w > 0.0 and np.isfinite(w):
            us.append(ia)
            vs.append(ib)
            ws.append(float(w))

    if not us:
        return sp.csr_matrix((n_genes, n_genes), dtype=np.float32)

    u_arr = np.asarray(us, dtype=np.int32)
    v_arr = np.asarray(vs, dtype=np.int32)
    w_arr = np.asarray(ws, dtype=np.float32)
    rows = np.concatenate([u_arr, v_arr])
    cols = np.concatenate([v_arr, u_arr])
    vals = np.concatenate([w_arr, w_arr])

    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n_genes, n_genes), dtype=np.float32).tocsr()
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    if adj.nnz == 0:
        return adj

    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    d_inv_sqrt = sp.diags(inv_sqrt).tocsr()
    return (d_inv_sqrt @ adj @ d_inv_sqrt).tocsr()


def load_species_raw_bio(species: str, extra_genes: set[str]) -> SpeciesRawBio:
    """Load strictly unlabeled gene views and sparse PPI/STRING graphs for one species."""
    emb_genes, raw_views = load_gene_embeddings(
        species,
        views=["esmc_6b", "harrier_0p6b", "go_svd", "domain_svd", "ppi_emb", "string_emb"],
        genes=None,
        pca_dim=None,
    )
    ppi_edges = load_pair_edges(species, "ppi")
    str_edges = load_pair_edges(species, "string")

    universe = set(emb_genes) | set(extra_genes)
    for ed in (ppi_edges, str_edges):
        for ga, gb in ed.keys():
            universe.add(ga)
            universe.add(gb)

    genes = sorted(universe)
    n = len(genes)
    gene_to_local = {g: i for i, g in enumerate(genes)}
    emb_idx = np.array([gene_to_local[g] for g in emb_genes], dtype=np.int32)

    def align_raw(name: str) -> np.ndarray:
        mat = raw_views.get(name)
        if mat is None or mat.ndim != 2 or mat.shape[1] == 0:
            return np.zeros((n, 0), dtype=np.float32)
        out = np.zeros((n, mat.shape[1]), dtype=np.float32)
        if len(emb_idx) > 0:
            out[emb_idx] = mat
        return out

    esmc_raw, has_esmc = _unit_rows(align_raw("esmc_6b"))
    harrier_raw, has_harrier = _unit_rows(align_raw("harrier_0p6b"))
    go_48, has_go = _slice_or_pad_unit(align_raw("go_svd"), GO_DIM, n)
    dom_32, has_dom = _slice_or_pad_unit(align_raw("domain_svd"), DOM_DIM, n)
    ppi_emb_raw, has_ppi_emb = _unit_rows(align_raw("ppi_emb"))
    str_emb_raw, has_str_emb = _unit_rows(align_raw("string_emb"))

    a_ppi_sym = _build_sym_norm_csr(ppi_edges, gene_to_local, n)
    a_str_sym = _build_sym_norm_csr(str_edges, gene_to_local, n)

    return SpeciesRawBio(
        species=species,
        genes=genes,
        gene_to_local=gene_to_local,
        esmc_raw=esmc_raw,
        has_esmc=has_esmc,
        harrier_raw=harrier_raw,
        has_harrier=has_harrier,
        go_48=go_48,
        has_go=has_go,
        dom_32=dom_32,
        has_dom=has_dom,
        ppi_emb_raw=ppi_emb_raw,
        has_ppi_emb=has_ppi_emb,
        str_emb_raw=str_emb_raw,
        has_str_emb=has_str_emb,
        a_ppi_sym=a_ppi_sym,
        a_str_sym=a_str_sym,
    )


def collect_strict_cv3_holdout_genes(holdout_dfs: list[pl.DataFrame]) -> dict[str, set[str]]:
    """Collect all CV3 `val` and `test` genes per species for strict leak-free verification."""
    holdout: dict[str, set[str]] = {}
    fam_df = load_families()
    non_train = fam_df.filter(pl.col("split") != "train")
    for sp_name in non_train["species"].unique().to_list():
        sub = non_train.filter(pl.col("species") == sp_name)
        holdout.setdefault(sp_name, set()).update(sub["gene"].to_list())
    for df in holdout_dfs:
        for sp_name in df["species"].unique().to_list():
            sub = df.filter(pl.col("species") == sp_name)
            s = holdout.setdefault(sp_name, set())
            s.update(sub["gene_a"].to_list())
            s.update(sub["gene_b"].to_list())
    return holdout


# ---------------------------------------------------------------------------
# 2. Leak-Free Multi-View Node Feature Space (Fit Strictly on Train Genes)
# ---------------------------------------------------------------------------


@dataclass
class TrackNodeSpace:
    species_list: list[str]
    species_offsets: dict[str, int]
    x_scaled: np.ndarray            # (G_total, D_in) float32
    col_active_mod: np.ndarray      # (D_in,) int64: 0..M_active-1 for active views, -1 for zero-masked views
    n_active_mods: int
    view_names: list[str]


def _fit_shared_svd(
    raw_cache: dict[str, SpeciesRawBio],
    fit_genes_by_sp: dict[str, set[str]],
    attr_mat: str,
    attr_has: str,
    n_components: int,
    max_per_species: int,
    seed: int,
) -> tuple[TruncatedSVD | None, int]:
    """Fit ONE shared cross-species TruncatedSVD strictly on non-holdout training genes."""
    rng = np.random.default_rng(seed)
    raw_dim = max((getattr(raw_cache[s], attr_mat).shape[1] for s in raw_cache), default=0)
    if raw_dim == 0:
        return None, 0

    blocks: list[np.ndarray] = []
    for sp_name in sorted(fit_genes_by_sp.keys()):
        fit_genes = fit_genes_by_sp[sp_name]
        if not fit_genes or sp_name not in raw_cache:
            continue
        bio = raw_cache[sp_name]
        mat: np.ndarray = getattr(bio, attr_mat)
        has: np.ndarray = getattr(bio, attr_has)
        if mat.shape[1] != raw_dim:
            continue
        idx = np.array(
            [bio.gene_to_local[g] for g in sorted(fit_genes) if g in bio.gene_to_local],
            dtype=np.int32,
        )
        if len(idx) == 0:
            continue
        idx = idx[has[idx]]
        if len(idx) == 0:
            continue
        if len(idx) > max_per_species:
            idx = rng.choice(idx, size=max_per_species, replace=False)
        blocks.append(mat[idx])

    if not blocks:
        return None, raw_dim
    stacked = np.vstack(blocks)
    if stacked.shape[0] <= n_components or raw_dim <= n_components:
        return None, raw_dim

    svd = TruncatedSVD(n_components=n_components, algorithm="randomized", n_iter=3, random_state=seed)
    svd.fit(stacked)
    return svd, raw_dim


def _project_shared_svd(
    mat: np.ndarray,
    has: np.ndarray,
    svd: TruncatedSVD | None,
    expected_raw_dim: int,
    out_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = mat.shape[0]
    if mat.shape[1] == 0 or not np.any(has):
        return np.zeros((n, out_dim), dtype=np.float32), np.zeros(n, dtype=bool)
    if svd is not None and mat.shape[1] == expected_raw_dim:
        proj = np.zeros((n, out_dim), dtype=np.float32)
        proj[has] = svd.transform(mat[has]).astype(np.float32)
        return _unit_rows(proj)
    return _slice_or_pad_unit(mat, out_dim, n)


def _fit_transform_species_svd(
    mat: np.ndarray,
    has: np.ndarray,
    fit_local_idx: np.ndarray,
    out_dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-species SVD strictly on `fit_local_idx` (CV3 only) and project all present nodes."""
    n = mat.shape[0]
    if mat.shape[1] == 0 or len(fit_local_idx) == 0:
        return np.zeros((n, out_dim), dtype=np.float32), np.zeros(n, dtype=bool)
    valid_fit = fit_local_idx[has[fit_local_idx]]
    kk = min(out_dim, len(valid_fit) - 1, mat.shape[1] - 1)
    if kk < 4:
        return np.zeros((n, out_dim), dtype=np.float32), np.zeros(n, dtype=bool)
    svd = TruncatedSVD(n_components=kk, algorithm="randomized", n_iter=3, random_state=seed)
    svd.fit(mat[valid_fit])
    proj = np.zeros((n, out_dim), dtype=np.float32)
    proj[has, :kk] = svd.transform(mat[has]).astype(np.float32)
    return _unit_rows(proj)


def build_track_node_space(
    raw_cache: dict[str, SpeciesRawBio],
    species_list: list[str],
    fit_genes_by_sp: dict[str, set[str]],
    forbidden_holdout_by_sp: dict[str, set[str]],
    *,
    is_cv3: bool,
    seed: int = 42,
) -> TrackNodeSpace:
    """Construct standardized multi-view node features strictly from non-holdout training genes."""
    # Strict zero-leakage verification before fitting any SVD or scaler
    for sp_name, fit_set in fit_genes_by_sp.items():
        overlap = fit_set & forbidden_holdout_by_sp.get(sp_name, set())
        if overlap:
            raise AssertionError(
                f"Holdout leakage detected in {sp_name}: {len(overlap)} genes overlap holdout!"
            )

    svd_esmc, esmc_raw_dim = _fit_shared_svd(
        raw_cache, fit_genes_by_sp, "esmc_raw", "has_esmc", ESMC_DIM, max_per_species=2500, seed=seed
    )
    svd_harrier, har_raw_dim = _fit_shared_svd(
        raw_cache, fit_genes_by_sp, "harrier_raw", "has_harrier", HARRIER_DIM, max_per_species=2500, seed=seed + 1
    )

    view_specs: list[tuple[str, int, bool]] = [
        ("esmc_6b_64", ESMC_DIM, True),
        ("harrier_48", HARRIER_DIM, True),
        ("1hop_ppi_esmc_64", ESMC_DIM, True),
        ("1hop_string_esmc_64", ESMC_DIM, True),
        ("1hop_ppi_harrier_48", HARRIER_DIM, True),
        ("1hop_string_harrier_48", HARRIER_DIM, True),
        ("go_svd_48", GO_DIM, is_cv3),
        ("domain_svd_32", DOM_DIM, is_cv3),
        ("ppi_emb_32", NET_EMB_DIM, is_cv3),
        ("string_emb_32", NET_EMB_DIM, is_cv3),
    ]
    n_views = len(view_specs)
    per_view_blocks: list[list[np.ndarray]] = [[] for _ in range(n_views)]
    per_view_has: list[list[np.ndarray]] = [[] for _ in range(n_views)]
    fit_mask_blocks: list[np.ndarray] = []
    sp_id_blocks: list[np.ndarray] = []

    species_offsets: dict[str, int] = {}
    offset = 0

    for sp_idx, sp_name in enumerate(species_list):
        bio = raw_cache[sp_name]
        n = len(bio.genes)
        species_offsets[sp_name] = offset
        offset += n

        fit_set = fit_genes_by_sp.get(sp_name, set())
        fit_mask = np.array([g in fit_set for g in bio.genes], dtype=bool)
        fit_local_idx = np.flatnonzero(fit_mask).astype(np.int32)
        fit_mask_blocks.append(fit_mask)
        sp_id_blocks.append(np.full(n, sp_idx, dtype=np.int32))

        # Universal sequence & text SVDs
        esmc_64, h_esmc = _project_shared_svd(bio.esmc_raw, bio.has_esmc, svd_esmc, esmc_raw_dim, ESMC_DIM)
        har_48, h_har = _project_shared_svd(bio.harrier_raw, bio.has_harrier, svd_harrier, har_raw_dim, HARRIER_DIM)

        # Universal 1-hop sparse .tocsr() PPI & STRING neighbor smoothing
        ppi_esmc_64, h_ppi_esmc = _unit_rows(bio.a_ppi_sym @ esmc_64)
        str_esmc_64, h_str_esmc = _unit_rows(bio.a_str_sym @ esmc_64)
        ppi_har_48, h_ppi_har = _unit_rows(bio.a_ppi_sym @ har_48)
        str_har_48, h_str_har = _unit_rows(bio.a_str_sym @ har_48)

        # CV3-only functional & interactome embeddings (strictly zero-masked in xspecies!)
        if is_cv3:
            go_48, h_go = bio.go_48, bio.has_go
            dom_32, h_dom = bio.dom_32, bio.has_dom
            ppi_32, h_ppi32 = _fit_transform_species_svd(
                bio.ppi_emb_raw, bio.has_ppi_emb, fit_local_idx, NET_EMB_DIM, seed=seed + 11 + sp_idx
            )
            str_32, h_str32 = _fit_transform_species_svd(
                bio.str_emb_raw, bio.has_str_emb, fit_local_idx, NET_EMB_DIM, seed=seed + 31 + sp_idx
            )
        else:
            go_48 = np.zeros((n, GO_DIM), dtype=np.float32)
            h_go = np.zeros(n, dtype=bool)
            dom_32 = np.zeros((n, DOM_DIM), dtype=np.float32)
            h_dom = np.zeros(n, dtype=bool)
            ppi_32 = np.zeros((n, NET_EMB_DIM), dtype=np.float32)
            h_ppi32 = np.zeros(n, dtype=bool)
            str_32 = np.zeros((n, NET_EMB_DIM), dtype=np.float32)
            h_str32 = np.zeros(n, dtype=bool)

        sp_views = [
            (esmc_64, h_esmc),
            (har_48, h_har),
            (ppi_esmc_64, h_ppi_esmc),
            (str_esmc_64, h_str_esmc),
            (ppi_har_48, h_ppi_har),
            (str_har_48, h_str_har),
            (go_48, h_go),
            (dom_32, h_dom),
            (ppi_32, h_ppi32),
            (str_32, h_str32),
        ]
        for v_i, (v_mat, v_has) in enumerate(sp_views):
            per_view_blocks[v_i].append(v_mat)
            per_view_has[v_i].append(v_has)

    fit_mask_all = np.concatenate(fit_mask_blocks)
    sp_id_all = np.concatenate(sp_id_blocks)
    rng_sc = np.random.default_rng(seed + 99)

    scaled_views: list[np.ndarray] = []
    col_active_parts: list[np.ndarray] = []
    active_mod_counter = 0

    for v_i, (v_name, v_dim, is_active) in enumerate(view_specs):
        full_v = np.vstack(per_view_blocks[v_i]).astype(np.float32, copy=False)
        full_h = np.concatenate(per_view_has[v_i])

        if not is_active:
            # Strictly zero-masked in xspecies
            z_zero = np.zeros_like(full_v, dtype=np.float32)
            scaled_views.append(z_zero)
            col_active_parts.append(np.full(v_dim, -1, dtype=np.int64))
            continue

        # Balanced non-holdout fit sample across species so no single proteome dominates standardization
        fit_present = fit_mask_all & full_h
        fit_indices: list[np.ndarray] = []
        for sp_idx in range(len(species_list)):
            sp_fit = np.flatnonzero(fit_present & (sp_id_all == sp_idx))
            if len(sp_fit) > 3000:
                sp_fit = rng_sc.choice(sp_fit, size=3000, replace=False)
            if len(sp_fit) > 0:
                fit_indices.append(sp_fit)

        out_v = np.zeros_like(full_v, dtype=np.float32)
        if fit_indices and np.any(full_h):
            fit_sel = np.concatenate(fit_indices)
            mu = full_v[fit_sel].mean(axis=0, keepdims=True)
            sd = np.maximum(full_v[fit_sel].std(axis=0, keepdims=True), 1e-3)
            out_v[full_h] = np.clip((full_v[full_h] - mu) / sd, -6.0, 6.0).astype(np.float32)

        scaled_views.append(out_v)
        col_active_parts.append(np.full(v_dim, active_mod_counter, dtype=np.int64))
        active_mod_counter += 1

    x_scaled = np.concatenate(scaled_views, axis=1).astype(np.float32)
    col_active_mod = np.concatenate(col_active_parts)

    if not is_cv3:
        inactive_cols = col_active_mod < 0
        assert np.all(x_scaled[:, inactive_cols] == 0.0), "CV3-only views must be exact 0.0 in xspecies!"

    return TrackNodeSpace(
        species_list=species_list,
        species_offsets=species_offsets,
        x_scaled=x_scaled,
        col_active_mod=col_active_mod,
        n_active_mods=active_mod_counter,
        view_names=[v[0] for v in view_specs],
    )


def map_df_pairs_to_global(
    df: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    node_space: TrackNodeSpace,
) -> tuple[np.ndarray, np.ndarray]:
    """Map `(species, gene_a, gene_b)` columns to global node indices `(ga, gb)`."""
    n = len(df)
    ga = np.empty(n, dtype=np.int64)
    gb = np.empty(n, dtype=np.int64)
    df_idx = df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")
    for (sp_name,), grp in df_idx.group_by(["species"], maintain_order=False):
        bio = raw_cache[sp_name]
        off = node_space.species_offsets[sp_name]
        g2l = bio.gene_to_local
        r_idx = grp["idx"].to_numpy()
        la = np.fromiter((g2l[g] + off for g in grp["gene_a"].to_list()), dtype=np.int64, count=len(r_idx))
        lb = np.fromiter((g2l[g] + off for g in grp["gene_b"].to_list()), dtype=np.int64, count=len(r_idx))
        ga[r_idx] = la
        gb[r_idx] = lb
    return ga, gb


# ---------------------------------------------------------------------------
# 3. Positive-Only Training Pool (Strictly `label == 1`, ZERO Negatives!)
# ---------------------------------------------------------------------------


@dataclass
class PositiveOnlyPool:
    ga: np.ndarray            # (N_pos,) int64
    gb: np.ndarray            # (N_pos,) int64
    sample_probs: np.ndarray  # (N_pos,) float64 species-balanced & positive-hub debiased
    unique_pos_genes: np.ndarray


def build_positive_only_pool(
    df_train: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    node_space: TrackNodeSpace,
    *,
    is_cv3: bool,
) -> PositiveOnlyPool:
    """Extract strictly `label == 1` positive SL pairs (zero negative pairs ever touched!)."""
    pos_df = df_train.filter(pl.col("label") == 1)
    labels_check = pos_df["label"].to_numpy()
    if len(pos_df) == 0 or not np.all(labels_check == 1):
        raise AssertionError("NSF4SL positive pool must contain strictly label == 1 pairs!")

    # Deduplicate canonical positive pairs across overlapping screens within a species
    pos_dedup = (
        pos_df.with_columns(
            pl.min_horizontal("gene_a", "gene_b").alias("_g1"),
            pl.max_horizontal("gene_a", "gene_b").alias("_g2"),
        )
        .select(["species", pl.col("_g1").alias("gene_a"), pl.col("_g2").alias("gene_b"), "label"])
        .unique(subset=["species", "gene_a", "gene_b"], maintain_order=True)
    )
    assert np.all(pos_dedup["label"].to_numpy() == 1), "Negative label leaked into deduplicated pool!"

    ga, gb = map_df_pairs_to_global(pos_dedup, raw_cache, node_space)
    n_nodes = len(node_space.x_scaled)

    # Positive-graph degree damping: 1 / sqrt((deg_pos(a) + 3) * (deg_pos(b) + 3))
    # Computed strictly over positive edges (`label == 1`) so pleiotropic hubs do not dominate BYOL.
    deg_pos = np.bincount(np.concatenate([ga, gb]), minlength=n_nodes).astype(np.float64)
    edge_w = 1.0 / np.sqrt((deg_pos[ga] + 3.0) * (deg_pos[gb] + 3.0))

    # Balance across species so headline species (or metazoan + yeast in xspecies) receive fair updates
    sp_arr = pos_dedup["species"].to_numpy()
    uniq_sp = sorted(set(sp_arr.tolist()))
    probs = np.zeros(len(ga), dtype=np.float64)

    if is_cv3:
        target_sp_mass: dict[str, float] = {}
        for s in uniq_sp:
            if s == "human":
                target_sp_mass[s] = 0.34
            elif s == "scer":
                target_sp_mass[s] = 0.32
            elif s == "spom":
                target_sp_mass[s] = 0.28
            else:
                target_sp_mass[s] = 0.02
    else:
        target_sp_mass = {}
        for s in uniq_sp:
            if s == "scer":
                target_sp_mass[s] = 0.42
            elif s == "spom":
                target_sp_mass[s] = 0.38
            else:
                # Non-human metazoans / bacteria (cele, dmel, mmus, bsub) aid cross-species generalization
                target_sp_mass[s] = 0.08

    for s in uniq_sp:
        m = sp_arr == s
        w_sub = edge_w[m]
        probs[m] = target_sp_mass[s] * (w_sub / max(float(w_sub.sum()), 1e-12))

    probs /= probs.sum()
    unique_pos_genes = np.unique(np.concatenate([ga, gb]))
    return PositiveOnlyPool(ga=ga, gb=gb, sample_probs=probs, unique_pos_genes=unique_pos_genes)


# ---------------------------------------------------------------------------
# 4. Faithful NSF4SL Architecture (Online Encoder + Predictor + EMA Target)
# ---------------------------------------------------------------------------


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm Residual MLP layer (`LayerNorm + Linear + GELU + Dropout`)."""

    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.act(self.fc(self.norm(x))))


class GeneEncoderMLP(nn.Module):
    """2-layer Residual MLP (`LayerNorm + GELU + Dropout`) -> L2-normalized `z in R^128`."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        emb_dim: int = EMB_DIM,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.block2 = ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.head_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        z = self.head_proj(self.head_norm(h))
        return F.normalize(z, p=2, dim=-1, eps=1e-8)


class BYOLPredictor(nn.Module):
    """BYOL bottleneck predictor (`128 -> 256 -> LayerNorm -> GELU -> 128`, L2-normalized `p`)."""

    def __init__(self, emb_dim: int = EMB_DIM, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        p = self.net(z)
        return F.normalize(p, p=2, dim=-1, eps=1e-8)


class NSF4SLModel(nn.Module):
    """Negative-Sample-Free BYOL Contrastive Model (`f_online`, `q_online`, EMA `f_target`)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        emb_dim: int = EMB_DIM,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.f_online = GeneEncoderMLP(in_dim, hidden_dim=hidden_dim, emb_dim=emb_dim, dropout=dropout)
        self.q_online = BYOLPredictor(emb_dim=emb_dim, hidden_dim=hidden_dim)
        self.f_target = copy.deepcopy(self.f_online)
        for param in self.f_target.parameters():
            param.requires_grad_(False)
        self.f_target.eval()

    def train(self, mode: bool = True) -> NSF4SLModel:
        super().train(mode)
        # Keep EMA target network deterministic (no target dropout jitter)
        self.f_target.eval()
        return self

    def encode_online(self, x: torch.Tensor) -> torch.Tensor:
        return self.f_online(x)

    def predict_online(self, z: torch.Tensor) -> torch.Tensor:
        return self.q_online(z)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        return self.f_target(x)

    @torch.no_grad()
    def update_ema(self, tau: float) -> None:
        for p_on, p_tg in zip(self.f_online.parameters(), self.f_target.parameters()):
            p_tg.data.mul_(tau).add_(p_on.data, alpha=1.0 - tau)


def augment_multi_view(
    x: torch.Tensor,
    col_mod_t: torch.Tensor,
    active_col_mask_t: torch.Tensor,
    n_active_mods: int,
    mod_drop_prob: float = 0.20,
    feat_drop_prob: float = 0.15,
    noise_std: float = 0.05,
) -> torch.Tensor:
    """Stochastic multi-view block dropout + feature dropout augmentation `x_aug`."""
    bsz = x.shape[0]
    if n_active_mods > 1 and mod_drop_prob > 0.0:
        keep_mods = (torch.rand((bsz, n_active_mods), device=x.device) >= mod_drop_prob).to(x.dtype)
        # Guarantee at least one active modality remains per gene
        none_kept = keep_mods.sum(dim=1) < 0.5
        if torch.any(none_kept):
            keep_mods[none_kept, 0] = 1.0
        # Append 0.0 sentinel at index `n_active_mods` for inactive (-1 -> n_active_mods) columns
        keep_padded = torch.cat([keep_mods, torch.zeros((bsz, 1), device=x.device, dtype=x.dtype)], dim=1)
        col_gate = keep_padded[:, col_mod_t]
        scale = float(n_active_mods) / torch.clamp(keep_mods.sum(dim=1, keepdim=True), min=1.0)
        x_aug = x * col_gate * scale
    else:
        x_aug = x

    x_aug = F.dropout(x_aug, p=feat_drop_prob, training=True)
    if noise_std > 0.0:
        present = (x != 0.0).to(x.dtype) * active_col_mask_t
        x_aug = x_aug + noise_std * torch.randn_like(x_aug) * present
    return x_aug


def vicreg_anti_collapse(
    u: torch.Tensor,
    gamma: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gentle VICReg variance & covariance regularizer scaled for unit-sphere vectors `u in R^{B x d}`."""
    b, d = u.shape
    if b < 4:
        zero = u.new_zeros(())
        return zero, zero

    # On unit sphere S^{d-1}, isotropic coordinates have variance 1/d; scale by sqrt(d) -> unit variance
    u_iso = u * math.sqrt(float(d))
    u_mean = u_iso.mean(dim=0, keepdim=True)
    u_centered = u_iso - u_mean

    std = torch.sqrt(u_centered.pow(2).mean(dim=0) + 1e-4)
    l_var = F.relu(gamma - std).mean() + 0.10 * u_mean.pow(2).mean()

    cov = (u_centered.T @ u_centered) / float(max(b - 1, 1))
    off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    l_cov = off_diag_sq / float(d)
    return l_var, l_cov


@torch.no_grad()
def compute_embedding_diagnostics(z: torch.Tensor) -> tuple[float, float, float]:
    """Compute `(raw_dim_std, isotropic_std, effective_rank)` across gene embeddings `z in R^{N x 128}`."""
    z_f = z.detach().float()
    if z_f.shape[0] > 8192:
        step = max(1, z_f.shape[0] // 8192)
        z_f = z_f[::step]
    n, d = z_f.shape
    if n < 4:
        return 0.0, 0.0, 1.0

    zc = z_f - z_f.mean(dim=0, keepdim=True)
    raw_std = float(zc.std(dim=0).mean().item())
    iso_std = raw_std * math.sqrt(float(d))

    cov = (zc.T @ zc) / float(max(n - 1, 1))
    eigvals = torch.linalg.eigvalsh(cov.cpu()).clamp(min=0.0)
    singular_vals = torch.sqrt(eigvals)
    s_sum = float(singular_vals.sum().item())
    if s_sum <= 1e-12:
        return raw_std, iso_std, 1.0
    p = singular_vals / s_sum
    entropy = -torch.sum(p * torch.log(p.clamp(min=1e-12))).item()
    eff_rank = float(math.exp(entropy))
    return raw_std, iso_std, eff_rank


# ---------------------------------------------------------------------------
# 5. Exact Symmetric Inference, Evaluation & XSpecies Family Split
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_all_nodes(
    model: NSF4SLModel,
    x_tensor: torch.Tensor,
    chunk_size: int = 32_768,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(Z_online, P_online, T_target)` over all nodes in `.eval()` mode."""
    model.eval()
    n = x_tensor.shape[0]
    if n <= chunk_size:
        z = model.encode_online(x_tensor)
        p = model.predict_online(z)
        t = model.encode_target(x_tensor)
        return z, p, t

    zs, ps, ts = [], [], []
    for s in range(0, n, chunk_size):
        xb = x_tensor[s : s + chunk_size]
        zb = model.encode_online(xb)
        zs.append(zb)
        ps.append(model.predict_online(zb))
        ts.append(model.encode_target(xb))
    return torch.cat(zs, dim=0), torch.cat(ps, dim=0), torch.cat(ts, dim=0)


@torch.no_grad()
def predict_pairs_symmetric(
    p_all: torch.Tensor,
    t_all: torch.Tensor,
    ga: np.ndarray,
    gb: np.ndarray,
    batch_size: int = 131_072,
) -> np.ndarray:
    """Exact symmetric NSF4SL BYOL score:
    `score(A, B) = 0.5 * (cos(q(f_online(A)), f_target(B)) + cos(q(f_online(B)), f_target(A)))`.
    """
    n = len(ga)
    scores = np.empty(n, dtype=np.float32)
    dev = p_all.device
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ia = torch.as_tensor(ga[s:e], dtype=torch.long, device=dev)
        ib = torch.as_tensor(gb[s:e], dtype=torch.long, device=dev)
        cos_ab = (p_all[ia] * t_all[ib]).sum(dim=-1)
        cos_ba = (p_all[ib] * t_all[ia]).sum(dim=-1)
        sc = 0.5 * (cos_ab + cos_ba)
        scores[s:e] = sc.detach().cpu().numpy()
    return scores


@torch.no_grad()
def verify_exact_symmetry(
    p_all: torch.Tensor,
    t_all: torch.Tensor,
    ga: np.ndarray,
    gb: np.ndarray,
    n_check: int = 8192,
) -> float:
    """Verify exact pair symmetry `max|score(A, B) - score(B, A)| == 0.0`."""
    m = min(n_check, len(ga))
    if m == 0:
        return 0.0
    s_ab = predict_pairs_symmetric(p_all, t_all, ga[:m], gb[:m])
    s_ba = predict_pairs_symmetric(p_all, t_all, gb[:m], ga[:m])
    max_asym = float(np.max(np.abs(s_ab - s_ba)))
    if max_asym != 0.0:
        raise AssertionError(f"Symmetry violation: expected max_asym == 0.0, got {max_asym}")
    return max_asym


def quick_eval_df(df: pl.DataFrame, pred: np.ndarray, *, headline_only: bool) -> dict[str, float]:
    """Fast screen-stratified SLB 1 metric evaluation on an arbitrary split DataFrame."""
    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)
    pred_f64 = np.asarray(pred, dtype=np.float64)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    by_species: dict[str, list[dict[str, float]]] = {}
    for (sp_name, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(
            y_all[idx],
            pred_f64[idx],
            epi_all[idx],
            fa_all[idx],
            fb_all[idx],
            para_all[idx],
        )
        if res is not None:
            by_species.setdefault(sp_name, []).append(res)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    sp_sum: dict[str, dict[str, float]] = {}
    for sp_name, s_list in by_species.items():
        sp_sum[sp_name] = {m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics}

    target_sp = [s for s in HEADLINE_SPECIES if s in sp_sum] if headline_only else sorted(sp_sum.keys())
    return {
        m: float(np.nanmean([sp_sum[s][m] for s in target_sp])) if target_sp else float("nan")
        for m in metrics
    }


def split_xspecies_family_holdout(df_xs_train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Hold out strict CV3 family-disjoint non-human validation families from `xspecies_train`."""
    if "human" in df_xs_train["species"].unique().to_list():
        raise AssertionError("Unexpected human rows inside xspecies_train!")

    fam_counts = (
        pl.concat(
            [
                df_xs_train.select(["species", pl.col("fam_a").alias("fam"), pl.col("gene_a").alias("g")]),
                df_xs_train.select(["species", pl.col("fam_b").alias("fam"), pl.col("gene_b").alias("g")]),
            ]
        )
        .unique()
        .group_by(["species", "fam"])
        .len()
    )
    giant = {
        (r["species"], r["fam"])
        for r in fam_counts.filter(pl.col("len") > 100).iter_rows(named=True)
    }

    uniq_sf = (
        pl.concat(
            [
                df_xs_train.select(["species", pl.col("fam_a").alias("fam")]),
                df_xs_train.select(["species", pl.col("fam_b").alias("fam")]),
            ]
        )
        .unique()
    )
    is_val_fam: dict[tuple[str, str], bool] = {}
    for sp_name, fam in zip(uniq_sf["species"].to_list(), uniq_sf["fam"].to_list()):
        if (sp_name, fam) in giant:
            is_val_fam[(sp_name, fam)] = False
        else:
            h = int(hashlib.blake2b(f"slb1|nsf4sl_xsval|{sp_name}|{fam}".encode(), digest_size=8).hexdigest(), 16) % 100
            is_val_fam[(sp_name, fam)] = h < 22

    sp_l = df_xs_train["species"].to_list()
    fa_l = df_xs_train["fam_a"].to_list()
    fb_l = df_xs_train["fam_b"].to_list()
    va = np.fromiter((is_val_fam[(s, f)] for s, f in zip(sp_l, fa_l)), dtype=bool, count=len(sp_l))
    vb = np.fromiter((is_val_fam[(s, f)] for s, f in zip(sp_l, fb_l)), dtype=bool, count=len(sp_l))

    df_fit = df_xs_train.filter(pl.Series((~va) & (~vb)))
    df_val = df_xs_train.filter(pl.Series(va & vb))

    fit_genes = set(zip(df_fit["species"].to_list(), df_fit["gene_a"].to_list())) | set(
        zip(df_fit["species"].to_list(), df_fit["gene_b"].to_list())
    )
    val_genes = set(zip(df_val["species"].to_list(), df_val["gene_a"].to_list())) | set(
        zip(df_val["species"].to_list(), df_val["gene_b"].to_list())
    )
    assert not (fit_genes & val_genes), "Gene overlap between xspecies fit and held-out family val!"
    return df_fit, df_val


# ---------------------------------------------------------------------------
# 6. Positive-Only BYOL Seed Trainer & Track Runner
# ---------------------------------------------------------------------------


def train_single_seed_nsf4sl(
    tag: str,
    node_space: TrackNodeSpace,
    pos_pool: PositiveOnlyPool,
    df_val: pl.DataFrame,
    val_ga: np.ndarray,
    val_gb: np.ndarray,
    test_ga: np.ndarray,
    test_gb: np.ndarray,
    *,
    is_cv3: bool,
    n_epochs: int = 25,
    steps_per_epoch: int = 45,
    batch_size: int = 1024,
    tau_base: float = 0.99,
    tau_max: float = 0.999,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one NSF4SL BYOL seed strictly on `label == 1` pairs for 25 epochs."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    x_tensor = torch.from_numpy(node_space.x_scaled).to(DEVICE)
    pos_ga_t = torch.from_numpy(pos_pool.ga).to(DEVICE)
    pos_gb_t = torch.from_numpy(pos_pool.gb).to(DEVICE)
    pos_genes_idx_t = torch.from_numpy(pos_pool.unique_pos_genes).to(DEVICE)

    col_mod_mapped = np.where(
        node_space.col_active_mod >= 0,
        node_space.col_active_mod,
        node_space.n_active_mods,
    ).astype(np.int64)
    col_mod_t = torch.from_numpy(col_mod_mapped).to(DEVICE)
    active_col_mask_t = torch.from_numpy((node_space.col_active_mod >= 0).astype(np.float32)).to(DEVICE)

    model = NSF4SLModel(
        in_dim=node_space.x_scaled.shape[1],
        hidden_dim=HIDDEN_DIM,
        emb_dim=EMB_DIM,
        dropout=0.15,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.f_online.parameters(), "lr": 1.2e-3, "weight_decay": 1.5e-4},
            {"params": model.q_online.parameters(), "lr": 2.4e-3, "weight_decay": 1.0e-4},
        ]
    )
    total_steps = n_epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1.0e-4)

    eval_epochs = {1, 4, 7, 10, 13, 16, 19, 22, n_epochs}
    best_sel_score = -1e9
    best_epoch = 1
    best_val_pred: np.ndarray | None = None
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    best_diag: tuple[float, float, float] = (0.0, 0.0, 1.0)

    global_step = 0
    n_pos_total = len(pos_pool.ga)

    for epoch in range(1, n_epochs + 1):
        model.train()
        # Sample positive-pair indices for all steps in this epoch on CPU once, transfer once
        ep_indices = rng.choice(n_pos_total, size=(steps_per_epoch, batch_size), replace=True, p=pos_pool.sample_probs)
        ep_indices_t = torch.from_numpy(ep_indices.astype(np.int64)).to(DEVICE)

        acc_glob = torch.zeros((), device=DEVICE)
        acc_loc = torch.zeros((), device=DEVICE)
        acc_vic = torch.zeros((), device=DEVICE)

        for step in range(steps_per_epoch):
            b_idx = ep_indices_t[step]
            ga_b = pos_ga_t[b_idx]
            gb_b = pos_gb_t[b_idx]

            # Encode only unique genes appearing in the positive batch
            uniq_g, inv = torch.unique(torch.cat([ga_b, gb_b], dim=0), return_inverse=True)
            inv_a = inv[:batch_size]
            inv_b = inv[batch_size:]

            x_u = x_tensor[uniq_g]
            x_u_aug = augment_multi_view(
                x_u,
                col_mod_t=col_mod_t,
                active_col_mask_t=active_col_mask_t,
                n_active_mods=node_space.n_active_mods,
                mod_drop_prob=0.20,
                feat_drop_prob=0.15,
                noise_std=0.05,
            )

            with torch.no_grad():
                t_u = model.encode_target(x_u)
            t_a = t_u[inv_a]
            t_b = t_u[inv_b]

            # Online clean/MLP-dropout forward for L_global
            z_u = model.encode_online(x_u)
            p_u = model.predict_online(z_u)
            p_a = p_u[inv_a]
            p_b = p_u[inv_b]

            cos_ab = (p_a * t_b).sum(dim=-1)
            cos_ba = (p_b * t_a).sum(dim=-1)
            loss_global = ((2.0 - 2.0 * cos_ab) + (2.0 - 2.0 * cos_ba)).mean()

            # Online augmented forward for L_local
            z_u_aug = model.encode_online(x_u_aug)
            p_u_aug = model.predict_online(z_u_aug)
            p_a_aug = p_u_aug[inv_a]
            p_b_aug = p_u_aug[inv_b]

            cos_aa = (p_a_aug * t_a).sum(dim=-1)
            cos_bb = (p_b_aug * t_b).sum(dim=-1)
            loss_local = ((2.0 - 2.0 * cos_aa) + (2.0 - 2.0 * cos_bb)).mean()

            # Gentle VICReg variance/covariance anti-collapse regularizer (`L_var + 0.05 * L_cov`)
            l_var_z, l_cov_z = vicreg_anti_collapse(z_u, gamma=0.85)
            l_var_p, l_cov_p = vicreg_anti_collapse(p_u, gamma=0.85)
            loss_vic = (l_var_z + 0.05 * l_cov_z) + 0.50 * (l_var_p + 0.05 * l_cov_p)

            loss = loss_global + 0.35 * loss_local + 0.75 * loss_vic

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            # Cosine EMA momentum schedule `0.99 -> 0.999`
            progress = float(global_step) / float(max(total_steps - 1, 1))
            tau = tau_max - (tau_max - tau_base) * 0.5 * (1.0 + math.cos(math.pi * progress))
            model.update_ema(tau)
            global_step += 1

            acc_glob += loss_global.detach()
            acc_loc += loss_local.detach()
            acc_vic += loss_vic.detach()

        mean_glob = float(acc_glob.item()) / steps_per_epoch
        mean_loc = float(acc_loc.item()) / steps_per_epoch
        mean_vic = float(acc_vic.item()) / steps_per_epoch
        if not (math.isfinite(mean_glob) and math.isfinite(mean_loc) and math.isfinite(mean_vic)):
            raise RuntimeError(f"[{tag}] Non-finite BYOL loss at epoch {epoch}!")

        if epoch in eval_epochs:
            z_all, p_all, t_all = encode_all_nodes(model, x_tensor)
            raw_std, iso_std, eff_rank = compute_embedding_diagnostics(z_all[pos_genes_idx_t])
            val_pred = predict_pairs_symmetric(p_all, t_all, val_ga, val_gb)
            val_m = quick_eval_df(df_val, val_pred, headline_only=is_cv3)

            auroc_v = val_m["auroc"]
            mf_v = val_m["mf_auroc"] if np.isfinite(val_m["mf_auroc"]) else auroc_v
            np_v = val_m["nonpara_auroc"] if np.isfinite(val_m["nonpara_auroc"]) else auroc_v
            sel_score = 0.50 * auroc_v + 0.30 * mf_v + 0.20 * np_v

            print(
                f"  [{tag} Ep {epoch:02d}/{n_epochs:02d}] "
                f"L_glob={mean_glob:.3f} L_loc={mean_loc:.3f} L_vic={mean_vic:.4f} tau={tau:.4f} | "
                f"z_std={raw_std:.4f} (iso={iso_std:.3f}) erank={eff_rank:.1f}/128 | "
                f"VAL AUROC={auroc_v:.4f} MF={mf_v:.4f} NP={np_v:.4f} Lift1%={val_m['lift_1pct']:.2f}x",
                flush=True,
            )

            if sel_score > best_sel_score:
                best_sel_score = sel_score
                best_epoch = epoch
                best_val_pred = val_pred
                best_val_metrics = val_m
                best_diag = (raw_std, iso_std, eff_rank)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_pred is not None
    model.load_state_dict(best_state)
    z_best, p_best, t_best = encode_all_nodes(model, x_tensor)
    max_asym = verify_exact_symmetry(p_best, t_best, test_ga, test_gb)
    test_pred = predict_pairs_symmetric(p_best, t_best, test_ga, test_gb)

    print(
        f"  [{tag}] Best ckpt Ep {best_epoch:02d} ({time.perf_counter() - t0:.1f}s) | "
        f"z_std={best_diag[0]:.4f} erank={best_diag[2]:.1f} max_asym={max_asym:.1e}",
        flush=True,
    )
    return {
        "val_pred": best_val_pred,
        "test_pred": test_pred,
        "val_metrics": best_val_metrics,
        "best_epoch": best_epoch,
        "z_std": best_diag[0],
        "iso_std": best_diag[1],
        "eff_rank": best_diag[2],
        "max_asym": max_asym,
    }


def run_track(
    track_name: str,
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    df_test: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    forbidden_holdout_by_sp: dict[str, set[str]],
    seeds: tuple[int, int] = (42, 43),
    n_epochs: int = 25,
    steps_per_epoch: int = 45,
    batch_size: int = 1024,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Run 2-seed Positive-Only BYOL NSF4SL ensemble on `cv3` or `xspecies`."""
    t0 = time.perf_counter()
    is_cv3 = track_name == "cv3"

    species_list = sorted(
        set(df_train["species"].unique().to_list())
        | set(df_val["species"].unique().to_list())
        | set(df_test["species"].unique().to_list())
    )
    fit_genes_by_sp: dict[str, set[str]] = {}
    for sp_name in species_list:
        sub = df_train.filter(pl.col("species") == sp_name)
        if len(sub) > 0:
            fit_genes_by_sp[sp_name] = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        else:
            fit_genes_by_sp[sp_name] = set()

    node_space = build_track_node_space(
        raw_cache=raw_cache,
        species_list=species_list,
        fit_genes_by_sp=fit_genes_by_sp,
        forbidden_holdout_by_sp=forbidden_holdout_by_sp,
        is_cv3=is_cv3,
        seed=seeds[0],
    )
    pos_pool = build_positive_only_pool(df_train, raw_cache, node_space, is_cv3=is_cv3)
    val_ga, val_gb = map_df_pairs_to_global(df_val, raw_cache, node_space)
    test_ga, test_gb = map_df_pairs_to_global(df_test, raw_cache, node_space)

    print(
        f"\n--- [{track_name.upper()}] Nodes={len(node_space.x_scaled):,} (dim={node_space.x_scaled.shape[1]}, "
        f"active_views={node_space.n_active_mods}/{len(node_space.view_names)}) | "
        f"PosOnly_Pairs={len(pos_pool.ga):,} (neg_seen=0) | "
        f"Val={len(df_val):,} | Test={len(df_test):,} ---",
        flush=True,
    )

    seed_outputs: list[dict[str, Any]] = []
    for s in seeds:
        out = train_single_seed_nsf4sl(
            tag=f"{track_name}-s{s}",
            node_space=node_space,
            pos_pool=pos_pool,
            df_val=df_val,
            val_ga=val_ga,
            val_gb=val_gb,
            test_ga=test_ga,
            test_gb=test_gb,
            is_cv3=is_cv3,
            n_epochs=n_epochs,
            steps_per_epoch=steps_per_epoch,
            batch_size=batch_size,
            seed=s,
        )
        seed_outputs.append(out)

    val_pred_ens = np.mean([o["val_pred"].astype(np.float64) for o in seed_outputs], axis=0)
    test_pred_ens = np.mean([o["test_pred"].astype(np.float64) for o in seed_outputs], axis=0)

    assert np.isfinite(val_pred_ens).all(), f"Non-finite validation predictions in {track_name}!"
    assert float(val_pred_ens.std()) > 1e-6, f"Collapsed validation predictions in {track_name}!"
    assert np.isfinite(test_pred_ens).all(), f"Non-finite test predictions in {track_name}!"
    assert float(test_pred_ens.std()) > 1e-6, f"Collapsed test predictions in {track_name}!"

    if is_cv3:
        val_res = evaluate(val_pred_ens, split="val", boot=0)
        val_hl = val_res["headline"]
        test_res = evaluate(test_pred_ens, split="test", boot=50, seed=seeds[0])
    else:
        val_hl = quick_eval_df(df_val, val_pred_ens, headline_only=False)
        test_res = evaluate(test_pred_ens, split="xspecies_test", boot=50, seed=seeds[0])

    for k, v in test_res["headline"].items():
        if isinstance(v, list):
            assert all(np.isfinite(x) for x in v), f"Non-finite CI in {track_name}.{k}: {v}"
        else:
            assert np.isfinite(v), f"Non-finite headline metric in {track_name}.{k}: {v}"

    elapsed = time.perf_counter() - t0
    diag_summary = {
        "elapsed_sec": elapsed,
        "mean_z_std": float(np.mean([o["z_std"] for o in seed_outputs])),
        "mean_iso_std": float(np.mean([o["iso_std"] for o in seed_outputs])),
        "mean_eff_rank": float(np.mean([o["eff_rank"] for o in seed_outputs])),
        "max_asym": float(max(o["max_asym"] for o in seed_outputs)),
        "pred_std": float(test_pred_ens.std()),
    }
    hl = test_res["headline"]
    print(
        f"[{track_name.upper()} Ensemble ({len(seeds)} seeds, {elapsed:.1f}s)] "
        f"TEST AUROC={hl['auroc']:.4f} | MF={hl['mf_auroc']:.4f} | "
        f"NonPara={hl['nonpara_auroc']:.4f} | AUPRC={hl['auprc']:.4f} | "
        f"Lift@1%={hl['lift_1pct']:.2f}x | Spearman={hl['spearman']:.4f} | "
        f"z_std={diag_summary['mean_z_std']:.4f} erank={diag_summary['mean_eff_rank']:.1f} "
        f"max_asym={diag_summary['max_asym']:.1e}",
        flush=True,
    )
    return test_res, val_hl, diag_summary


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== NSF4SL (Positive-Only BYOL Contrastive) on SLB 1 [device={DEVICE}] ===", flush=True)

    df_train = load_split("train")
    df_val = load_split("val")
    df_test = load_split("test")
    df_xs_train = load_split("xspecies_train")
    df_xs_test = load_split("xspecies_test")

    all_dfs = (df_train, df_val, df_test, df_xs_train, df_xs_test)
    all_species = sorted(set().union(*(set(d["species"].unique().to_list()) for d in all_dfs)))

    extra_genes_by_sp: dict[str, set[str]] = {sp_name: set() for sp_name in all_species}
    for d in all_dfs:
        for (sp_name,), grp in d.group_by(["species"], maintain_order=False):
            extra_genes_by_sp[sp_name].update(grp["gene_a"].to_list())
            extra_genes_by_sp[sp_name].update(grp["gene_b"].to_list())

    raw_cache: dict[str, SpeciesRawBio] = {}
    t_bio = time.perf_counter()
    for sp_name in all_species:
        raw_cache[sp_name] = load_species_raw_bio(sp_name, extra_genes_by_sp[sp_name])
    print(
        f"[bio] Loaded unlabeled multi-view embeddings & PPI/STRING CSRs for {len(all_species)} species "
        f"in {time.perf_counter() - t_bio:.1f}s",
        flush=True,
    )

    # 1. SLB 1 Strict CV3 Track
    cv3_holdout = collect_strict_cv3_holdout_genes([df_val, df_test, df_xs_test])
    cv3_res, cv3_val_hl, cv3_diag = run_track(
        track_name="cv3",
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        raw_cache=raw_cache,
        forbidden_holdout_by_sp=cv3_holdout,
        seeds=(42, 43),
        n_epochs=25,
        steps_per_epoch=45,
        batch_size=1024,
    )
    cv3_res["val_headline"] = cv3_val_hl
    cv3_notes = (
        f"SLB 1 strict-CV3 NSF4SL (true positive-only BYOL, 0 negative pairs seen): "
        f"shared 64d ESMC-6B + 48d Harrier SVDs + 1-hop sparse PPI/STRING smoothing + "
        f"CV3 GO/Domain/PPI/STRING views -> 2-layer LN+GELU ResMLP (128d) + BYOL predictor "
        f"+ EMA target (tau 0.99->0.999) + gentle VICReg (2-seed ensemble, 25 epochs, "
        f"z_std={cv3_diag['mean_z_std']:.4f}, erank={cv3_diag['mean_eff_rank']:.1f}/128, "
        f"max_asym={cv3_diag['max_asym']:.1e}, val AUROC={cv3_val_hl['auroc']:.4f})."
    )
    cv3_path = save_result(
        "nsf4sl",
        cv3_res,
        family="Positive-Only BYOL Contrastive",
        year="2023",
        paper="NSF4SL (Bioinformatics)",
        notes=cv3_notes,
        track="cv3",
    )

    # 2. SLB 1 Cross-Species Zero-Shot Track (Non-Human Positives -> Human Strict-CV3 Test)
    df_xs_fit, df_xs_val = split_xspecies_family_holdout(df_xs_train)
    xs_holdout: dict[str, set[str]] = {"human": set(raw_cache["human"].genes)}
    for (sp_name,), grp in df_xs_val.group_by(["species"], maintain_order=False):
        s = xs_holdout.setdefault(sp_name, set())
        s.update(grp["gene_a"].to_list())
        s.update(grp["gene_b"].to_list())

    xs_res, xs_val_hl, xs_diag = run_track(
        track_name="xspecies",
        df_train=df_xs_fit,
        df_val=df_xs_val,
        df_test=df_xs_test,
        raw_cache=raw_cache,
        forbidden_holdout_by_sp=xs_holdout,
        seeds=(101, 102),
        n_epochs=25,
        steps_per_epoch=45,
        batch_size=1024,
    )
    xs_res["val_nonhuman_headline"] = xs_val_hl
    xs_notes = (
        f"SLB 1 zero-shot cross-species NSF4SL (strictly non-human label==1 positives, 0 negatives, "
        f"GO/Domain/Node2Vec zero-masked): shared 64d ESMC-6B + 48d Harrier SVDs fit on non-human "
        f"train + universal 1-hop sparse PPI/STRING smoothing -> 2-layer ResMLP BYOL + EMA target "
        f"(2-seed ensemble, 25 epochs, z_std={xs_diag['mean_z_std']:.4f}, "
        f"erank={xs_diag['mean_eff_rank']:.1f}/128, max_asym={xs_diag['max_asym']:.1e}, "
        f"non-human val AUROC={xs_val_hl['auroc']:.4f})."
    )
    xs_path = save_result(
        "nsf4sl",
        xs_res,
        family="Positive-Only BYOL Contrastive",
        year="2023",
        paper="NSF4SL (Bioinformatics)",
        notes=xs_notes,
        track="xspecies",
    )

    for p in (cv3_path, xs_path):
        payload = json.loads(p.read_text())
        assert np.isfinite(payload["headline"]["auroc"]), f"Invalid AUROC written to {p}"

    print(
        f"\n=== Completed SLB 1 NSF4SL in {time.perf_counter() - t_start:.1f}s ===\n"
        f"Saved: {cv3_path}\nSaved: {xs_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
