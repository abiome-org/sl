#!/usr/bin/env python3
"""Open-Weight LLM & Genomic FM Frontier on SLB 1 (Strict CV3 & Cross-Species).

Evaluates 2026 open-weight masked text LLMs + genomic DNA foundation models on SLB 1
strictly without biological interaction graphs or curated functional ontologies
(ZERO PPI, STRING, GO, complexes, or paralog edges; strictly ID-free and CV3-safe):
  1. `qwen3_4b`     — Qwen3-4B masked functional text embeddings (2560d)
  2. `harrier_0p6b` — Harrier-0.6B masked cross-species text embeddings (1024d)
  3. `evo2_1b_tss`  — Evo 2 1B genomic promoter / TSS DNA embeddings (1920d)
  4. `generator_tx` — GENERator eukaryotic transcript / coding DNA embeddings (2048d)

Architecture (`LLMEvoFrontierNet`):
  - Shared Universal Cross-Species Space:
      Loads raw unit-normalized embeddings (`pca_dim=None`) across all SLB 1 species for
      all 4 foundation models. Fits per-species mean-centering + L2-renormalization strictly
      on non-holdout (train / unlabeled) genes to remove species domain shift while preserving
      relative functional geometry across yeast and human, then fits ONE shared 64d
      `TruncatedSVD` across all species per view.
  - Exact Full-Dimensional Pairwise Geometry:
      Computes all 16 exact full-dimensional raw & per-species-centered cosine similarities
      and L2 distances across the 4 views (`cos_raw`, `l2_raw`, `cos_cent`, `l2_cent`), plus
      64d SVD cosines, coverage indicators, and cross-domain LLM/DNA agreement invariants.
  - Symmetric Multi-View Bilinear + Residual MLP:
      Coverage-gated `Linear + LayerNorm + GELU` view projections -> symmetric interactions
      `[z_a + z_b, |z_a - z_b|, z_a * z_b]` + per-view indefinite low-rank symmetric bilinear
      forms `u_a^T W_v u_b` + cross-modal LLM <-> DNA symmetric bilinear coupling + 16 exact
      full-dim raw/centered cosine & L2 scalars -> Residual MLP jointly predicting binary SL
      logit (BCE + within-batch ranking) and within-screen standardized `-epistasis` (Huber).
  - 2-seed ensemble trained on balanced + within-screen fitness-matched & cosine-hard
    negatives for both `cv3` and `xspecies` tracks.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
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

import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.data import ALL_SPECIES, DATA_DIR, HEADLINE_SPECIES, load_families, load_split
from sl.eval import evaluate, save_result
from sl.features import EMBEDDING_REGISTRY, load_gene_embeddings

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(6)

FM_VIEWS: tuple[str, ...] = ("qwen3_4b", "harrier_0p6b", "evo2_1b_tss", "generator_tx")
LLM_VIEWS: tuple[str, ...] = ("qwen3_4b", "harrier_0p6b")
DNA_VIEWS: tuple[str, ...] = ("evo2_1b_tss", "generator_tx")

SVD_DIM: int = 64
N_VIEWS: int = len(FM_VIEWS)
FULL_DIM_SCALARS: int = 16  # 4 views * (cos_raw, l2_raw, cos_cent, l2_cent)
PAIR_CHUNK: int = 32768 if DEVICE.type == "cuda" else 16384


# ---------------------------------------------------------------------------
# 1. Fast, Leak-Free Multi-Species FM Embedding Loader (`pca_dim=None`)
# ---------------------------------------------------------------------------


@dataclass
class SpeciesRawViews:
    species: str
    genes: list[str]
    g2i: dict[str, int]
    raw_unit: dict[str, np.ndarray]  # view -> (N_sp, D_v) float32 unit vectors (0 if uncovered)
    cov: dict[str, np.ndarray]       # view -> (N_sp,) float32 in {0.0, 1.0}


def _unit_normalize_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize NaN/Inf and L2-normalize active rows to unit length (`pca_dim=None`)."""
    mat = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    cov = (norms[:, 0] > 1e-6).astype(np.float32)
    unit = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32)
    unit[cov < 0.5] = 0.0
    return unit, cov


def load_raw_fm_universe(
    splits: list[pl.DataFrame],
    fam_df: pl.DataFrame,
    views: tuple[str, ...] = FM_VIEWS,
) -> dict[str, SpeciesRawViews]:
    """Load raw unit-normalized embeddings (`pca_dim=None`) across all species for all 4 FMs.

    Uses zero-copy Arrow fixed-size array conversion when available (matching
    `sl.features.load_gene_embeddings(..., pca_dim=None)` bit-for-bit up to 10x faster)
    with automatic fallback to `load_gene_embeddings`.
    """
    t0 = time.perf_counter()
    feat_dir = DATA_DIR / "features"

    # Collect every benchmark gene per species across splits and homology table
    screen_genes: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    for sp, g in zip(fam_df["species"].to_list(), fam_df["gene"].to_list()):
        if sp in screen_genes and g is not None:
            screen_genes[sp].add(g)
    for df in splits:
        for sp in df["species"].unique().to_list():
            if sp not in screen_genes:
                continue
            sub = df.filter(pl.col("species") == sp)
            screen_genes[sp].update(sub["gene_a"].to_list())
            screen_genes[sp].update(sub["gene_b"].to_list())

    per_view_sp: dict[str, dict[str, tuple[list[str], np.ndarray, np.ndarray]]] = {
        v: {} for v in views
    }
    extra_genes: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}

    for vname in views:
        fname, col = EMBEDDING_REGISTRY[vname]
        p = feat_dir / fname
        schema = pl.read_parquet_schema(p)
        col_dtype = schema.get(col)

        if isinstance(col_dtype, pl.Array):
            df_v = (
                pl.scan_parquet(p)
                .filter(pl.col("species").is_in(ALL_SPECIES))
                .select(["species", "gene_id", col])
                .collect()
            )
            for (sp,), grp in df_v.group_by(["species"], maintain_order=False):
                # For minor non-headline species on huge pan-proteome tables (e.g. harrier_0p6b),
                # retain benchmark screen/proteome genes so unscreened minor-species genes do not
                # dominate shared SVD fitting while keeping 100% of headline species proteomes.
                if sp not in HEADLINE_SPECIES and vname == "harrier_0p6b":
                    keep_set = screen_genes[sp] | extra_genes[sp]
                    grp = grp.filter(pl.col("gene_id").is_in(list(keep_set)))
                if grp.height == 0:
                    continue
                g_list = grp["gene_id"].to_list()
                arr = grp[col].to_numpy()
                unit, cov = _unit_normalize_rows(arr)
                per_view_sp[vname][sp] = (g_list, unit, cov)
                if sp in HEADLINE_SPECIES or vname != "harrier_0p6b":
                    extra_genes[sp].update(g_list)
        else:
            for sp in ALL_SPECIES:
                g_list, loaded = load_gene_embeddings(sp, [vname], pca_dim=None)
                if vname in loaded and len(g_list) > 0:
                    unit, cov = _unit_normalize_rows(loaded[vname])
                    per_view_sp[vname][sp] = (g_list, unit, cov)
                    extra_genes[sp].update(g_list)

    universe: dict[str, SpeciesRawViews] = {}
    for sp in ALL_SPECIES:
        genes = sorted(screen_genes[sp] | extra_genes[sp])
        if not genes:
            continue
        g2i = {g: i for i, g in enumerate(genes)}
        n_sp = len(genes)
        raw_unit: dict[str, np.ndarray] = {}
        cov_map: dict[str, np.ndarray] = {}

        for vname in views:
            # Determine raw embedding dimensionality for this FM
            sample_dim = next(iter(per_view_sp[vname].values()))[1].shape[1]
            aligned = np.zeros((n_sp, sample_dim), dtype=np.float32)
            cov_arr = np.zeros(n_sp, dtype=np.float32)
            if sp in per_view_sp[vname]:
                src_genes, src_mat, src_cov = per_view_sp[vname][sp]
                src_idx = np.array([g2i[g] for g in src_genes if g in g2i], dtype=np.int32)
                if len(src_idx) == len(src_genes):
                    aligned[src_idx] = src_mat
                    cov_arr[src_idx] = src_cov
                else:
                    for j, g in enumerate(src_genes):
                         dst_i = g2i.get(g)
                         if dst_i is not None:
                             aligned[dst_i] = src_mat[j]
                             cov_arr[dst_i] = src_cov[j]
            raw_unit[vname] = aligned
            cov_map[vname] = cov_arr

        universe[sp] = SpeciesRawViews(
            species=sp,
            genes=genes,
            g2i=g2i,
            raw_unit=raw_unit,
            cov=cov_map,
        )

    dt = time.perf_counter() - t0
    hl_cov = ", ".join(
        f"{sp}={len(universe[sp].genes):,d}" for sp in HEADLINE_SPECIES if sp in universe
    )
    print(f"Loaded raw 4-FM universe across {len(universe)} species ({hl_cov}) in {dt:.1f}s")
    return universe


# ---------------------------------------------------------------------------
# 2. Leak-Free Universal Cross-Species Space (Per-Species Centering + Shared 64d SVD)
# ---------------------------------------------------------------------------


@dataclass
class SpeciesUniversalSpace:
    species: str
    genes: list[str]
    g2i: dict[str, int]
    raw_unit: dict[str, np.ndarray]   # (N_sp, D_v)
    cent_unit: dict[str, np.ndarray]  # (N_sp, D_v) per-species centered & L2-renormalized
    svd_feat: dict[str, np.ndarray]   # (N_sp, 64) shared 64d TruncatedSVD features
    svd_unit: dict[str, np.ndarray]   # (N_sp, 64) unit-normalized 64d SVD vectors
    cov: dict[str, np.ndarray]        # (N_sp,) float32 coverage mask
    svd_stack_t: torch.Tensor         # (N_sp, 4, 64) on DEVICE
    cov_stack_t: torch.Tensor         # (N_sp, 4) on DEVICE


def get_cv3_holdout_genes(
    fam_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
) -> dict[str, set[str]]:
    """Collect all `val` and `test` genes per species so zero holdout genes enter centering/SVD."""
    holdout: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    sub_fam = fam_df.filter(pl.col("split").is_in(["val", "test"]))
    for sp, g in zip(sub_fam["species"].to_list(), sub_fam["gene"].to_list()):
        if sp in holdout:
            holdout[sp].add(g)
    for df in (va_df, te_df):
        for sp in df["species"].unique().to_list():
            if sp in holdout:
                s = df.filter(pl.col("species") == sp)
                holdout[sp].update(s["gene_a"].to_list())
                holdout[sp].update(s["gene_b"].to_list())
    return holdout


def split_xspecies_cv3_val(xtr_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split `xspecies_train` (non-human only) into strict homology-family-disjoint fit & val sets."""
    fam_counts = (
        pl.concat(
            [
                xtr_df.select(["species", pl.col("fam_a").alias("fam"), pl.col("gene_a").alias("gene")]),
                xtr_df.select(["species", pl.col("fam_b").alias("fam"), pl.col("gene_b").alias("gene")]),
            ]
        )
        .unique()
        .group_by(["species", "fam"])
        .len()
    )
    is_val_fam: dict[tuple[str, str], bool] = {}
    for row in fam_counts.iter_rows(named=True):
        sp, fam, cnt = row["species"], row["fam"], row["len"]
        if cnt > 100:
            is_val_fam[(sp, fam)] = False
        else:
            digest = hashlib.blake2b(f"slb1_xs_val|{sp}|{fam}".encode(), digest_size=8).hexdigest()
            is_val_fam[(sp, fam)] = (int(digest, 16) % 100) < 20

    sp_col = xtr_df["species"].to_list()
    fa_col = xtr_df["fam_a"].to_list()
    fb_col = xtr_df["fam_b"].to_list()
    tr_mask = np.array(
        [(not is_val_fam[(s, a)]) and (not is_val_fam[(s, b)]) for s, a, b in zip(sp_col, fa_col, fb_col)],
        dtype=bool,
    )
    va_mask = np.array(
        [is_val_fam[(s, a)] and is_val_fam[(s, b)] for s, a, b in zip(sp_col, fa_col, fb_col)],
        dtype=bool,
    )
    xtr_fit = xtr_df.filter(pl.Series(tr_mask))
    xtr_val = xtr_df.filter(pl.Series(va_mask))

    # Programmatic family-disjointness check
    fit_fams = set(zip(xtr_fit["species"].to_list(), xtr_fit["fam_a"].to_list())) | set(
        zip(xtr_fit["species"].to_list(), xtr_fit["fam_b"].to_list())
    )
    val_fams = set(zip(xtr_val["species"].to_list(), xtr_val["fam_a"].to_list())) | set(
        zip(xtr_val["species"].to_list(), xtr_val["fam_b"].to_list())
    )
    assert fit_fams.isdisjoint(val_fams), "Family leak between xtr_fit and xtr_val!"
    return xtr_fit, xtr_val


def get_xspecies_holdout_genes(
    fam_df: pl.DataFrame,
    xtr_val: pl.DataFrame,
    va_df: pl.DataFrame,
    xte_df: pl.DataFrame,
) -> dict[str, set[str]]:
    """Holdout genes for `xspecies`: excludes all `xtr_val` non-human genes and all `val`/`test` human genes."""
    holdout: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    # Exclude all human CV3 val & test (`xspecies_test`) families/genes so only unlabeled non-holdout
    # human genes participate in unsupervised per-species centering & shared SVD.
    fam_h_hold = fam_df.filter((pl.col("species") == "human") & pl.col("split").is_in(["val", "test"]))
    holdout["human"].update(fam_h_hold["gene"].to_list())
    va_h = va_df.filter(pl.col("species") == "human")
    holdout["human"].update(va_h["gene_a"].to_list())
    holdout["human"].update(va_h["gene_b"].to_list())
    holdout["human"].update(xte_df["gene_a"].to_list())
    holdout["human"].update(xte_df["gene_b"].to_list())

    # Exclude all non-human `xtr_val` families and genes
    val_fams_by_sp: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    for sp, fa, fb, ga, gb in zip(
        xtr_val["species"].to_list(),
        xtr_val["fam_a"].to_list(),
        xtr_val["fam_b"].to_list(),
        xtr_val["gene_a"].to_list(),
        xtr_val["gene_b"].to_list(),
    ):
        holdout[sp].add(ga)
        holdout[sp].add(gb)
        val_fams_by_sp[sp].add(fa)
        val_fams_by_sp[sp].add(fb)

    for sp, fam, g in zip(fam_df["species"].to_list(), fam_df["family"].to_list(), fam_df["gene"].to_list()):
        if sp != "human" and sp in holdout and fam in val_fams_by_sp[sp]:
            holdout[sp].add(g)
    return holdout


def build_universal_space(
    raw_universe: dict[str, SpeciesRawViews],
    holdout_by_species: dict[str, set[str]],
    svd_dim: int = SVD_DIM,
    seed: int = 42,
    tag: str = "cv3",
) -> dict[str, SpeciesUniversalSpace]:
    """Per-species mean-centering + L2-renormalization -> ONE shared 64d TruncatedSVD across all species."""
    t0 = time.perf_counter()
    fit_masks: dict[str, np.ndarray] = {}
    for sp, rv in raw_universe.items():
        hold = holdout_by_species.get(sp, set())
        fmask = np.array([g not in hold for g in rv.genes], dtype=bool)
        # Zero-leakage check: zero holdout genes in fit mask
        assert not any(rv.genes[i] in hold for i in np.flatnonzero(fmask))
        fit_masks[sp] = fmask

    cent_by_sp: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in raw_universe}
    svd_by_sp: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in raw_universe}
    svd_unit_by_sp: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in raw_universe}

    for v_idx, vname in enumerate(FM_VIEWS):
        fit_blocks: list[np.ndarray] = []
        for sp, rv in raw_universe.items():
            e_raw = rv.raw_unit[vname]
            cov = rv.cov[vname]
            valid_fit = fit_masks[sp] & (cov > 0.5)

            if int(valid_fit.sum()) >= 2:
                mu = e_raw[valid_fit].mean(axis=0, keepdims=True)
            else:
                mu = np.zeros((1, e_raw.shape[1]), dtype=np.float32)

            shifted = e_raw - mu
            norms = np.maximum(np.linalg.norm(shifted, axis=1, keepdims=True), 1e-8)
            e_cent = np.where(cov[:, None] > 0.5, shifted / norms, 0.0).astype(np.float32)
            cent_by_sp[sp][vname] = e_cent

            if int(valid_fit.sum()) > 0:
                fit_blocks.append(e_cent[valid_fit])

        fit_concat = np.concatenate(fit_blocks, axis=0)
        svd = TruncatedSVD(n_components=svd_dim, n_iter=3, random_state=seed + v_idx)
        z_fit = svd.fit_transform(fit_concat).astype(np.float32)

        # Smooth per-component scaling strictly from `fit_concat` so axes are O(1) without amplifying tail noise
        comp_std = z_fit.std(axis=0, keepdims=True)
        rms = float(np.sqrt(np.mean(z_fit * z_fit)))
        scale = np.maximum(0.55 * comp_std + 0.45 * max(rms, 1e-6), 1e-6).astype(np.float32)

        for sp, rv in raw_universe.items():
            cov = rv.cov[vname]
            z_raw = svd.transform(cent_by_sp[sp][vname]).astype(np.float32)
            z_scaled = (z_raw / scale) * cov[:, None]
            z_norms = np.maximum(np.linalg.norm(z_raw, axis=1, keepdims=True), 1e-8)
            z_unit = np.where(cov[:, None] > 0.5, z_raw / z_norms, 0.0).astype(np.float32)
            svd_by_sp[sp][vname] = z_scaled
            svd_unit_by_sp[sp][vname] = z_unit

    spaces: dict[str, SpeciesUniversalSpace] = {}
    for sp, rv in raw_universe.items():
        svd_stack = np.stack([svd_by_sp[sp][v] for v in FM_VIEWS], axis=1).astype(np.float32)
        cov_stack = np.stack([rv.cov[v] for v in FM_VIEWS], axis=1).astype(np.float32)
        spaces[sp] = SpeciesUniversalSpace(
            species=sp,
            genes=rv.genes,
            g2i=rv.g2i,
            raw_unit=rv.raw_unit,
            cent_unit=cent_by_sp[sp],
            svd_feat=svd_by_sp[sp],
            svd_unit=svd_unit_by_sp[sp],
            cov=rv.cov,
            svd_stack_t=torch.from_numpy(svd_stack).to(DEVICE),
            cov_stack_t=torch.from_numpy(cov_stack).to(DEVICE),
        )

    print(f"Built [{tag}] shared 64d universal space across {len(spaces)} species in {time.perf_counter() - t0:.1f}s")
    return spaces


# ---------------------------------------------------------------------------
# 3. Exact Full-Dim Raw & Centered Cosine / L2 Scalars + Leak-Free Standardizer
# ---------------------------------------------------------------------------
# Layout of raw pair scalars (32 columns total, 100% symmetric in (A, B)):
#   Cols 0..15  : Exact 16 full-dim scalars: for each of 4 views -> [cos_raw, l2_raw, cos_cent, l2_cent]
#   Cols 16..19 : 4 per-view 64d SVD cosines -> [cos_svd_v]
#   Cols 20..27 : 8 coverage flags -> for each of 4 views -> [both_cov_v, mean_cov_v]
#   Cols 28..31 : 4 cross-domain summary scalars -> [mean_cos_cent, max_cos_cent, llm_cos_cent, dna_cos_cent]
PAIR_SCALAR_RAW_DIM: int = 32
PAIR_SCALAR_TOTAL_DIM: int = 32 + 20  # 32 raw + 20 standardized continuous per-view scalars = 52


def compute_species_pair_scalars(
    space: SpeciesUniversalSpace,
    ia: np.ndarray,
    ib: np.ndarray,
) -> np.ndarray:
    """Compute exact full-dim raw & centered cosine + L2 distance scalars (strictly symmetric)."""
    m = len(ia)
    if m == 0:
        return np.empty((0, PAIR_SCALAR_RAW_DIM), dtype=np.float32)

    out = np.empty((m, PAIR_SCALAR_RAW_DIM), dtype=np.float32)

    if DEVICE.type == "cuda":
        # Fast GPU chunked exact float32 inner products per view
        for v_idx, vname in enumerate(FM_VIEWS):
            raw_t = torch.from_numpy(space.raw_unit[vname]).to(DEVICE)
            cent_t = torch.from_numpy(space.cent_unit[vname]).to(DEVICE)
            svdu_t = torch.from_numpy(space.svd_unit[vname]).to(DEVICE)
            cov_t = space.cov_stack_t[:, v_idx]

            c_base = v_idx * 4
            cov_base = 20 + v_idx * 2

            for lo in range(0, m, PAIR_CHUNK):
                hi = min(lo + PAIR_CHUNK, m)
                ta = torch.from_numpy(ia[lo:hi]).to(DEVICE, dtype=torch.long)
                tb = torch.from_numpy(ib[lo:hi]).to(DEVICE, dtype=torch.long)

                ca = cov_t[ta]
                cb = cov_t[tb]
                both = ca * cb
                mean_c = 0.5 * (ca + cb)

                # Elementwise product `x * y == y * x` is bit-for-bit commutative in IEEE float32
                cos_raw = both * (raw_t[ta] * raw_t[tb]).sum(dim=1)
                l2_raw = both * torch.sqrt(torch.clamp(2.0 - 2.0 * cos_raw, min=0.0))

                cos_cent = both * (cent_t[ta] * cent_t[tb]).sum(dim=1)
                l2_cent = both * torch.sqrt(torch.clamp(2.0 - 2.0 * cos_cent, min=0.0))

                cos_svd = both * (svdu_t[ta] * svdu_t[tb]).sum(dim=1)

                block4 = torch.stack([cos_raw, l2_raw, cos_cent, l2_cent], dim=1)
                out[lo:hi, c_base : c_base + 4] = block4.cpu().numpy()
                out[lo:hi, 16 + v_idx] = cos_svd.cpu().numpy()
                out[lo:hi, cov_base] = both.cpu().numpy()
                out[lo:hi, cov_base + 1] = mean_c.cpu().numpy()

            del raw_t, cent_t, svdu_t
    else:
        for lo in range(0, m, PAIR_CHUNK):
            hi = min(lo + PAIR_CHUNK, m)
            sa, sb = ia[lo:hi], ib[lo:hi]
            for v_idx, vname in enumerate(FM_VIEWS):
                ca = space.cov[vname][sa]
                cb = space.cov[vname][sb]
                both = ca * cb
                mean_c = 0.5 * (ca + cb)

                cos_raw = both * (space.raw_unit[vname][sa] * space.raw_unit[vname][sb]).sum(axis=1)
                l2_raw = both * np.sqrt(np.maximum(2.0 - 2.0 * cos_raw, 0.0))

                cos_cent = both * (space.cent_unit[vname][sa] * space.cent_unit[vname][sb]).sum(axis=1)
                l2_cent = both * np.sqrt(np.maximum(2.0 - 2.0 * cos_cent, 0.0))

                cos_svd = both * (space.svd_unit[vname][sa] * space.svd_unit[vname][sb]).sum(axis=1)

                c_base = v_idx * 4
                cov_base = 20 + v_idx * 2
                out[lo:hi, c_base] = cos_raw
                out[lo:hi, c_base + 1] = l2_raw
                out[lo:hi, c_base + 2] = cos_cent
                out[lo:hi, c_base + 3] = l2_cent
                out[lo:hi, 16 + v_idx] = cos_svd
                out[lo:hi, cov_base] = both
                out[lo:hi, cov_base + 1] = mean_c

    # Cross-domain summary scalars across covered views (strictly symmetric functions of per-view scalars)
    cent_mat = out[:, [2, 6, 10, 14]]     # (m, 4) cos_cent per view
    both_mat = out[:, [20, 22, 24, 26]]   # (m, 4) both_cov per view

    cov_sum = np.maximum(both_mat.sum(axis=1), 1.0)
    mean_cent = (cent_mat * both_mat).sum(axis=1) / cov_sum

    masked_for_max = np.where(both_mat > 0.5, cent_mat, -2.0)
    max_cent = np.max(masked_for_max, axis=1)
    max_cent = np.where(both_mat.sum(axis=1) > 0.5, max_cent, 0.0)

    llm_cov = np.maximum(both_mat[:, 0] + both_mat[:, 1], 1.0)
    llm_cent = (cent_mat[:, 0] * both_mat[:, 0] + cent_mat[:, 1] * both_mat[:, 1]) / llm_cov

    dna_cov = np.maximum(both_mat[:, 2] + both_mat[:, 3], 1.0)
    dna_cent = (cent_mat[:, 2] * both_mat[:, 2] + cent_mat[:, 3] * both_mat[:, 3]) / dna_cov

    out[:, 28] = mean_cent
    out[:, 29] = max_cent
    out[:, 30] = llm_cent
    out[:, 31] = dna_cent
    return out


class PairScalarStandardizer:
    """Fit mean/std of the 20 per-view continuous scalars strictly on training covered pairs."""

    def __init__(self) -> None:
        self.means = np.zeros(20, dtype=np.float32)
        self.stds = np.ones(20, dtype=np.float32)

    def fit(self, s_list: list[np.ndarray]) -> PairScalarStandardizer:
        s_all = np.concatenate([s for s in s_list if len(s) > 0], axis=0)
        for v_idx in range(N_VIEWS):
            both = s_all[:, 20 + v_idx * 2] > 0.5
            cols = [v_idx * 4 + k for k in range(4)] + [16 + v_idx]
            z_offsets = [v_idx * 4 + k for k in range(4)] + [16 + v_idx]
            if int(both.sum()) > 16:
                for src_c, z_i in zip(cols, z_offsets):
                    self.means[z_i] = float(s_all[both, src_c].mean())
                    self.stds[z_i] = max(float(s_all[both, src_c].std()), 1e-5)
        return self

    def transform(self, s_raw: np.ndarray) -> np.ndarray:
        m = len(s_raw)
        if m == 0:
            return np.empty((0, PAIR_SCALAR_TOTAL_DIM), dtype=np.float32)
        z = np.empty((m, 20), dtype=np.float32)
        for v_idx in range(N_VIEWS):
            both = s_raw[:, 20 + v_idx * 2]
            for k in range(4):
                c = v_idx * 4 + k
                z[:, c] = np.clip((s_raw[:, c] - self.means[c]) / self.stds[c], -6.0, 6.0) * both
            c_svd = 16 + v_idx
            z[:, c_svd] = np.clip((s_raw[:, c_svd] - self.means[c_svd]) / self.stds[c_svd], -6.0, 6.0) * both
        return np.concatenate([s_raw, z], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Zero-Shot Cosine Evaluation per Individual FM on CV3 `val`
# ---------------------------------------------------------------------------


def evaluate_zeroshot_fm_views(
    va_df: pl.DataFrame,
    spaces: dict[str, SpeciesUniversalSpace],
) -> dict[str, dict[str, float]]:
    """Compute zero-shot cosine similarity AUROC on `val` for each individual FM."""
    results: dict[str, dict[str, float]] = {}
    df_idx = va_df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")

    sp_groups: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for (sp,), grp in df_idx.group_by(["species"], maintain_order=True):
        if sp not in spaces:
            continue
        g2i = spaces[sp].g2i
        idx = grp["idx"].to_numpy()
        ia = np.array([g2i[g] for g in grp["gene_a"].to_list()], dtype=np.int32)
        ib = np.array([g2i[g] for g in grp["gene_b"].to_list()], dtype=np.int32)
        sp_groups.append((sp, idx, ia, ib))

    for v_idx, vname in enumerate(FM_VIEWS):
        pred_cent = np.zeros(len(va_df), dtype=np.float64)
        pred_raw = np.zeros(len(va_df), dtype=np.float64)

        for sp, idx, ia, ib in sp_groups:
            sp_space = spaces[sp]
            ca = sp_space.cov[vname][ia]
            cb = sp_space.cov[vname][ib]
            both = (ca * cb) > 0.5

            m = len(ia)
            c_cent = np.zeros(m, dtype=np.float32)
            c_raw = np.zeros(m, dtype=np.float32)
            for lo in range(0, m, PAIR_CHUNK):
                hi = min(lo + PAIR_CHUNK, m)
                sa, sb = ia[lo:hi], ib[lo:hi]
                c_cent[lo:hi] = (sp_space.cent_unit[vname][sa] * sp_space.cent_unit[vname][sb]).sum(axis=1)
                c_raw[lo:hi] = (sp_space.raw_unit[vname][sa] * sp_space.raw_unit[vname][sb]).sum(axis=1)

            med_cent = float(np.median(c_cent[both])) if both.any() else 0.0
            med_raw = float(np.median(c_raw[both])) if both.any() else 0.0
            pred_cent[idx] = np.where(both, c_cent, med_cent)
            pred_raw[idx] = np.where(both, c_raw, med_raw)

        res_cent = evaluate(pred_cent, split="val", boot=0)["headline"]
        res_raw = evaluate(pred_raw, split="val", boot=0)["headline"]
        results[vname] = {
            "cent_auroc": float(res_cent["auroc"]),
            "cent_mf_auroc": float(res_cent["mf_auroc"]),
            "cent_nonpara_auroc": float(res_cent["nonpara_auroc"]),
            "cent_lift_1pct": float(res_cent["lift_1pct"]),
            "raw_auroc": float(res_raw["auroc"]),
        }
    return results


# ---------------------------------------------------------------------------
# 5. Balanced + Within-Screen Fitness-Matched & Cosine-Hard Negative Pools
# ---------------------------------------------------------------------------


@dataclass
class SpeciesTrainPool:
    species: str
    ia_t: torch.Tensor
    ib_t: torch.Tensor
    scalars_t: torch.Tensor
    y_t: torch.Tensor
    y_epi_t: torch.Tensor
    pos_idx: np.ndarray
    neg_idx: np.ndarray
    fm_probs: np.ndarray
    hard_neg_idx: np.ndarray


def _qbin_1d(vals: np.ndarray, k: int = 12) -> np.ndarray:
    qs = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, k + 1)[1:-1]))
    if len(qs) == 0:
        return np.zeros(len(vals), dtype=np.int32)
    return np.searchsorted(qs, vals, side="right").astype(np.int32)


def build_training_pools(
    tr_df: pl.DataFrame,
    spaces: dict[str, SpeciesUniversalSpace],
    max_neg_per_species: int = 180_000,
    seed: int = 42,
) -> tuple[dict[str, SpeciesTrainPool], PairScalarStandardizer]:
    """Construct within-screen fitness-matched + FM-cosine hard negative pools (strictly graph-free).

     Note: `fit_a` and `fit_b` are used ONLY on training rows to match negative sampling
    distributions to positives within each `(species, source, context)` screen (preventing
    single-gene fitness shortcuts); they are NEVER used as model features. `is_paralog` is
    never touched here.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    selected_by_sp: dict[str, dict[str, Any]] = {}
    raw_scalars_for_fit: list[np.ndarray] = []

    for (sp,), sp_df in tr_df.group_by(["species"], maintain_order=True):
        if sp not in spaces:
            continue
        space = spaces[sp]
        g2i = space.g2i
        n_rows = len(sp_df)

        ia_full = np.array([g2i[g] for g in sp_df["gene_a"].to_list()], dtype=np.int32)
        ib_full = np.array([g2i[g] for g in sp_df["gene_b"].to_list()], dtype=np.int32)
        y_full = sp_df["label"].to_numpy().astype(np.float32)
        epi_raw = -sp_df["score"].to_numpy().astype(np.float32)
        fa_full = sp_df["fit_a"].to_numpy().astype(np.float32)
        fb_full = sp_df["fit_b"].to_numpy().astype(np.float32)

        pos_mask = y_full > 0.5
        n_pos_total = int(pos_mask.sum())
        if n_pos_total == 0:
            continue

        # Fast 64d SVD mean cosine across all rows in this species to identify cosine-hard negatives
        mean_svd_cos = np.zeros(n_rows, dtype=np.float32)
        for vname in FM_VIEWS:
            svdu = space.svd_unit[vname]
            cov = space.cov[vname]
            for lo in range(0, n_rows, 65536):
                hi = min(lo + 65536, n_rows)
                sa, sb = ia_full[lo:hi], ib_full[lo:hi]
                both = cov[sa] * cov[sb]
                mean_svd_cos[lo:hi] += 0.25 * both * (svdu[sa] * svdu[sb]).sum(axis=1)

        # Within-screen standardized `-epistasis` and exact 12x12 `(f_lo, f_hi)` fitness-bin weights
        epi_z_full = np.zeros(n_rows, dtype=np.float32)
        fm_weight_full = np.zeros(n_rows, dtype=np.float64)
        hard_flag_full = np.zeros(n_rows, dtype=bool)

        scr_df = sp_df.select(["source", "context"]).with_row_index("idx")
        for (_, _), grp in scr_df.group_by(["source", "context"], maintain_order=True):
            idx = grp["idx"].to_numpy().astype(np.int32)
            vals = epi_raw[idx]
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            scale = max(iqr / 1.349, float(np.std(vals)), 1e-3)
            epi_z_full[idx] = np.clip((vals - med) / scale, -5.0, 6.0)

            ys = y_full[idx] > 0.5
            negs_local = np.flatnonzero(~ys)
            n_p = int(ys.sum())
            if len(negs_local) == 0:
                continue

            if n_p == 0:
                fm_weight_full[idx[negs_local]] = 0.05 / len(negs_local)
                continue

            fa_s = fa_full[idx]
            fb_s = fb_full[idx]
            valid_fit = np.isfinite(fa_s) & np.isfinite(fb_s)
            if int(valid_fit.sum()) >= 30 and int((ys & valid_fit).sum()) >= 2:
                k_bins = 12 if len(idx) >= 600 else 6
                # Impute rare missing fitness inside screen with screen median only for bin assignment
                med_f = float(np.nanmedian(np.concatenate([fa_s[valid_fit], fb_s[valid_fit]])))
                fa_clean = np.where(np.isfinite(fa_s), fa_s, med_f)
                fb_clean = np.where(np.isfinite(fb_s), fb_s, med_f)
                f_lo = np.minimum(fa_clean, fb_clean)
                f_hi = np.maximum(fa_clean, fb_clean)
                bins = _qbin_1d(f_lo, k_bins) * (k_bins + 1) + _qbin_1d(f_hi, k_bins)
                n_cells = (k_bins + 1) * (k_bins + 1)
                pos_cnt = np.bincount(bins[ys], minlength=n_cells).astype(np.float64)
                neg_cnt = np.bincount(bins[~ys], minlength=n_cells).astype(np.float64)
                cell_w = (pos_cnt + 0.02 * ( n_p / max(n_cells, 1))) / np.maximum(neg_cnt, 1.0)
                w_neg = cell_w[bins[negs_local]]
                w_neg = w_neg * (n_p / max(w_neg.sum(), 1e-12))
                fm_weight_full[idx[negs_local]] = w_neg
            else:
                fm_weight_full[idx[negs_local]] = float(n_p) / len(negs_local)

            # Top 12% highest-cosine negatives within each screen as FM-hard negatives
            n_hard_s = max(4, min(len(negs_local), max(n_p * 6, int(0.12 * len(negs_local)))))
            neg_cos = mean_svd_cos[idx[negs_local]]
            if n_hard_s < len(negs_local):
                top_local = np.argpartition(-neg_cos, n_hard_s - 1)[:n_hard_s]
                hard_flag_full[idx[negs_local[top_local]]] = True
            else:
                hard_flag_full[idx[negs_local]] = True

        all_pos = np.flatnonzero(pos_mask)
        all_neg = np.flatnonzero(~pos_mask)
        if len(all_neg) == 0:
            continue

        # Subsample giant negative arrays (e.g. 1.8M yeast pairs) while preserving 100% of positives
        # and balanced representation of fitness-matched, cosine-hard, and uniform negatives
        if len(all_neg) > max_neg_per_species:
            n_fm_keep = int(0.50 * max_neg_per_species)
            n_hd_keep = int(0.30 * max_neg_per_species)
            n_un_keep = max_neg_per_species - n_fm_keep - n_hd_keep

            w_neg_all = fm_weight_full[all_neg]
            p_fm = w_neg_all / max(w_neg_all.sum(), 1e-12)
            keep_fm = rng.choice(all_neg, size=min(n_fm_keep, len(all_neg)), replace=False, p=p_fm)

            hard_cands = np.flatnonzero((~pos_mask) & hard_flag_full)
            if len(hard_cands) > n_hd_keep:
                keep_hd = rng.choice(hard_cands, size=n_hd_keep, replace=False)
            else:
                keep_hd = hard_cands

            keep_un = rng.choice(all_neg, size=min(n_un_keep, len(all_neg)), replace=False)
            kept_neg = np.unique(np.concatenate([keep_fm, keep_hd, keep_un]))
        else:
            kept_neg = all_neg

        sel_rows = np.concatenate([all_pos, kept_neg])
        ia_sel = ia_full[sel_rows]
        ib_sel = ib_full[sel_rows]
        s_raw_sel = compute_species_pair_scalars(space, ia_sel, ib_sel)
        raw_scalars_for_fit.append(s_raw_sel)

        n_pos_sel = len(all_pos)
        neg_local_idx = np.arange(n_pos_sel, len(sel_rows), dtype=np.int32)
        fm_w_sel = fm_weight_full[kept_neg]
        if fm_w_sel.sum() > 0:
            fm_probs = (fm_w_sel / fm_w_sel.sum()).astype(np.float64)
        else:
            fm_probs = np.full(len(kept_neg), 1.0 / len(kept_neg), dtype=np.float64)

        hard_local_mask = hard_flag_full[kept_neg]
        hard_neg_idx = neg_local_idx[hard_local_mask] if hard_local_mask.any() else neg_local_idx

        selected_by_sp[sp] = {
            "ia": ia_sel,
            "ib": ib_sel,
            "s_raw": s_raw_sel,
            "y": y_full[sel_rows],
            "y_epi": epi_z_full[sel_rows],
            "pos_idx": np.arange(0, n_pos_sel, dtype=np.int32),
            "neg_idx": neg_local_idx,
            "fm_probs": fm_probs,
            "hard_neg_idx": hard_neg_idx,
        }

    scaler = PairScalarStandardizer().fit(raw_scalars_for_fit)

    pools: dict[str, SpeciesTrainPool] = {}
    for sp, d in selected_by_sp.items():
        s_full = scaler.transform(d["s_raw"])
        pools[sp] = SpeciesTrainPool(
            species=sp,
            ia_t=torch.from_numpy(d["ia"]).to(DEVICE, dtype=torch.long),
            ib_t=torch.from_numpy(d["ib"]).to(DEVICE, dtype=torch.long),
            scalars_t=torch.from_numpy(s_full).to(DEVICE),
            y_t=torch.from_numpy(d["y"]).to(DEVICE),
            y_epi_t=torch.from_numpy(d["y_epi"]).to(DEVICE),
            pos_idx=d["pos_idx"],
            neg_idx=d["neg_idx"],
            fm_probs=d["fm_probs"],
            hard_neg_idx=d["hard_neg_idx"],
        )

    print(
        f"Prepared {len(pools)} species pools & exact 16-scalar features in {time.perf_counter() - t0:.1f}s"
    )
    return pools, scaler


def precompute_eval_pack(
    df: pl.DataFrame,
    spaces: dict[str, SpeciesUniversalSpace],
    scaler: PairScalarStandardizer,
) -> dict[str, dict[str, Any]]:
    """Precompute indexed gene pairs and standardized full-dim pair scalars for an eval split."""
    pack: dict[str, dict[str, Any]] = {}
    df_idx = df.select(["species", "gene_a", "gene_b"]).with_row_index("row_pos")
    for (sp,), grp in df_idx.group_by(["species"], maintain_order=True):
        if sp not in spaces:
            continue
        space = spaces[sp]
        g2i = space.g2i
        row_pos = grp["row_pos"].to_numpy().astype(np.int64)
        ia = np.array([g2i[g] for g in grp["gene_a"].to_list()], dtype=np.int32)
        ib = np.array([g2i[g] for g in grp["gene_b"].to_list()], dtype=np.int32)
        s_raw = compute_species_pair_scalars(space, ia, ib)
        s_all = scaler.transform(s_raw)
        pack[sp] = {
            "row_pos": row_pos,
            "ia": ia,
            "ib": ib,
            "scalars": s_all,
        }
    return pack


# ---------------------------------------------------------------------------
# 6. Symmetric Multi-View Bilinear + Residual MLP (`LLMEvoFrontierNet`)
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.gelu(self.norm1(x)))
        h = self.drop(h)
        h = self.fc2(F.gelu(self.norm2(h)))
        return x + self.drop(h)


class LLMEvoFrontierNet(nn.Module):
    """Symmetric Multi-View Bilinear + Residual MLP for Open-Weight LLM & Genomic DNA FMs.

    Guarantees exact permutation invariance: `forward(A, B) == forward(B, A)` bit-for-bit.
    """

    def __init__(
        self,
        svd_dim: int = SVD_DIM,
        n_views: int = N_VIEWS,
        view_dim: int = 64,
        joint_dim: int = 128,
        bilinear_rank: int = 32,
        joint_bilinear_rank: int = 48,
        scalar_dim: int = PAIR_SCALAR_TOTAL_DIM,
        mlp_dim: int = 256,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.n_views = n_views
        self.view_dim = view_dim

        # Per-view coverage-gated Linear + LayerNorm + GELU projections
        self.view_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(dropout * 0.5),
                    nn.Linear(svd_dim, 96),
                    nn.LayerNorm(96),
                    nn.GELU(),
                    nn.Linear(96, view_dim),
                    nn.LayerNorm(view_dim),
                    nn.GELU(),
                )
                for _ in range(n_views)
            ]
        )

        # Coverage-normalized cross-modal single-gene encoder
        self.joint_gene_enc = nn.Sequential(
            nn.Linear(n_views * view_dim + n_views, joint_dim),
            nn.LayerNorm(joint_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(joint_dim, joint_dim),
            nn.LayerNorm(joint_dim),
            nn.GELU(),
        )

        # Per-view low-rank symmetric bilinear projections: u_{a,v}^T (P_v^T diag(lambda_v) P_v) u_{b,v}
        self.view_bilinear_proj = nn.ModuleList(
            [nn.Linear(view_dim, bilinear_rank, bias=False) for _ in range(n_views)]
        )
        init_eig = torch.cat(
            [torch.full((bilinear_rank // 2,), 0.15), torch.full((bilinear_rank - bilinear_rank // 2,), -0.15)]
        )
        self.view_bilinear_eig = nn.Parameter(init_eig.unsqueeze(0).repeat(n_views, 1))

        # Joint multi-modal low-rank symmetric bilinear form
        self.joint_bilinear_proj = nn.Linear(joint_dim, joint_bilinear_rank, bias=False)
        init_jeig = torch.cat(
            [
                torch.full((joint_bilinear_rank // 2,), 0.12),
                torch.full((joint_bilinear_rank - joint_bilinear_rank // 2,), -0.12),
            ]
        )
        self.joint_bilinear_eig = nn.Parameter(init_jeig)

        # Explicit cross-domain LLM <-> Genomic DNA symmetric bilinear coupling
        self.cross_llm_proj = nn.Linear(view_dim * 2, 32, bias=False)
        self.cross_dna_proj = nn.Linear(view_dim * 2, 32, bias=False)

        # Nonlinear scalar encoder + direct scalar skip
        self.scalar_enc = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        # Symmetric feature concatenation dimension:
        # - Per-view [z_a+z_b, |z_a-z_b|, z_a*z_b] : 3 * (n_views * view_dim) = 768
        # - Joint [h_a+h_b, |h_a-h_b|, h_a*h_b]    : 3 * joint_dim            = 384
        # - Per-view bilinear channels + 4 scalars : n_views * bilinear_rank + n_views = 132
        # - Joint bilinear channels + 1 scalar     : joint_bilinear_rank + 1  = 49
        # - Cross LLM<->DNA symmetric bilinear     : 32
        # - Raw/standardized 16 full-dim + cov + encoded scalars : scalar_dim + 64
        in_dim = (
            3 * (n_views * view_dim)
            + 3 * joint_dim
            + n_views * bilinear_rank
            + n_views
            + joint_bilinear_rank
            + 1
            + 32
            + scalar_dim
            + 64
        )

        self.pair_in = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = ResidualBlock(mlp_dim, dropout=dropout)
        self.block2 = ResidualBlock(mlp_dim, dropout=dropout)
        self.norm_out = nn.LayerNorm(mlp_dim)

        self.head_sl = nn.Linear(mlp_dim, 1)
        self.head_epi = nn.Linear(mlp_dim, 1)
        # Low-variance linear skip from standardized cosine/bilinear scalars
        self.scalar_skip = nn.Linear(scalar_dim + n_views + 1, 1)
        nn.init.zeros_(self.scalar_skip.weight)
        nn.init.zeros_(self.scalar_skip.bias)

    def encode_gene(
        self,
        x_svd: torch.Tensor,
        cov: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Encode one gene's 4 FM 64d SVD views with coverage gating."""
        u_list: list[torch.Tensor] = []
        for v_idx, enc in enumerate(self.view_encoders):
            cv = cov[:, v_idx : v_idx + 1]
            uv = enc(x_svd[:, v_idx, :]) * cv
            u_list.append(uv)
        z_cat = torch.cat(u_list, dim=-1)
        frac_cov = torch.clamp(cov.mean(dim=-1, keepdim=True), min=0.25)
        h_joint = self.joint_gene_enc(torch.cat([z_cat / frac_cov, cov], dim=-1))
        return u_list, z_cat, h_joint

    def forward(
        self,
        x_a: torch.Tensor,
        cov_a: torch.Tensor,
        x_b: torch.Tensor,
        cov_b: torch.Tensor,
        pair_scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ua_list, za, ha = self.encode_gene(x_a, cov_a)
        ub_list, zb, hb = self.encode_gene(x_b, cov_b)

        both_cov = cov_a * cov_b                       # (B, 4)
        denom_cov = torch.clamp(cov_a + cov_b, min=1.0)

        # Coverage-aware symmetric [z_a + z_b, |z_a - z_b|, z_a * z_b] per view
        both_rep = both_cov.unsqueeze(-1).expand(-1, -1, self.view_dim).reshape(za.shape[0], -1)
        denom_rep = denom_cov.unsqueeze(-1).expand(-1, -1, self.view_dim).reshape(za.shape[0], -1)

        z_sum = (za + zb) / denom_rep
        z_diff = torch.abs(za - zb) * both_rep
        z_prod = za * zb
        z_sym = torch.cat([z_sum, z_diff, z_prod], dim=-1)

        # Joint cross-modal symmetric interaction
        h_sym = torch.cat([0.5 * (ha + hb), torch.abs(ha - hb), ha * hb], dim=-1)

        # Per-view low-rank symmetric bilinear terms: u_a^T W_v u_b
        bilin_vecs: list[torch.Tensor] = []
        bilin_scalars: list[torch.Tensor] = []
        for v_idx, proj in enumerate(self.view_bilinear_proj):
            bv = both_cov[:, v_idx : v_idx + 1]
            pa = proj(ua_list[v_idx])
            pb = proj(ub_list[v_idx])
            prod_v = bv * (pa * pb)
            scal_v = (prod_v * self.view_bilinear_eig[v_idx : v_idx + 1]).sum(dim=-1, keepdim=True)
            bilin_vecs.append(prod_v)
            bilin_scalars.append(scal_v)

        bilin_vec_cat = torch.cat(bilin_vecs, dim=-1)
        bilin_scal_cat = torch.cat(bilin_scalars, dim=-1)

        # Joint symmetric bilinear term
        qa = self.joint_bilinear_proj(ha)
        qb = self.joint_bilinear_proj(hb)
        j_vec = qa * qb
        j_scal = (j_vec * self.joint_bilinear_eig.unsqueeze(0)).sum(dim=-1, keepdim=True)

        # Cross-domain LLM <-> Genomic DNA symmetric bilinear coupling
        ua_llm = torch.cat([ua_list[0], ua_list[1]], dim=-1)
        ub_llm = torch.cat([ub_list[0], ub_list[1]], dim=-1)
        ua_dna = torch.cat([ua_list[2], ua_list[3]], dim=-1)
        ub_dna = torch.cat([ub_list[2], ub_list[3]], dim=-1)
        la_llm, lb_llm = self.cross_llm_proj(ua_llm), self.cross_llm_proj(ub_llm)
        la_dna, lb_dna = self.cross_dna_proj(ua_dna), self.cross_dna_proj(ub_dna)
        cross_llm_dna = 0.5 * (la_llm * lb_dna + lb_llm * la_dna)

        s_enc = self.scalar_enc(pair_scalars)

        pair_feat = torch.cat(
            [
                z_sym,
                h_sym,
                bilin_vec_cat,
                bilin_scal_cat,
                j_vec,
                j_scal,
                cross_llm_dna,
                pair_scalars,
                s_enc,
            ],
            dim=-1,
        )

        h = self.pair_in(pair_feat)
        h = self.block1(h)
        h = self.block2(h)
        h = F.gelu(self.norm_out(h))

        skip_in = torch.cat([pair_scalars, bilin_scal_cat, j_scal], dim=-1)
        sl_logit = self.head_sl(h).squeeze(-1) + self.scalar_skip(skip_in).squeeze(-1)
        epi_pred = self.head_epi(h).squeeze(-1)
        return sl_logit, epi_pred


# ---------------------------------------------------------------------------
# 7. Training, Custom DF Scorer, Prediction & Exact Symmetry Verification
# ---------------------------------------------------------------------------


def _evaluate_df(df: pl.DataFrame, pred_arr: np.ndarray) -> dict[str, Any]:
    """Evaluate predictions on any SLB 1 DataFrame (standard split or `xtr_val` subset)."""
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
        species_summary[sp] = {
            m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics
        }
    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    if not present_hl:
        present_hl = list(species_summary.keys())
    headline = {
        m: float(np.nanmean([species_summary[sp][m] for sp in present_hl])) if present_hl else float("nan")
        for m in metrics
    }
    return {"headline": headline, "species": species_summary}


@torch.no_grad()
def predict_pack(
    model: LLMEvoFrontierNet,
    spaces: dict[str, SpeciesUniversalSpace],
    pack: dict[str, dict[str, Any]],
    n_total: int,
    epi_weight: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict SL score across all rows in `pack` (returns `combined`, `sl_logit`, `epi_pred`)."""
    model.eval()
    logits_all = np.zeros(n_total, dtype=np.float32)
    epis_all = np.zeros(n_total, dtype=np.float32)

    batch_sz = 32768 if DEVICE.type == "cuda" else 8192
    for sp, p in pack.items():
        space = spaces[sp]
        ia = p["ia"]
        ib = p["ib"]
        s_mat = p["scalars"]
        m = len(ia)
        sp_logit = np.empty(m, dtype=np.float32)
        sp_epi = np.empty(m, dtype=np.float32)

        for lo in range(0, m, batch_sz):
            hi = min(lo + batch_sz, m)
            ta = torch.from_numpy(ia[lo:hi]).to(DEVICE, dtype=torch.long)
            tb = torch.from_numpy(ib[lo:hi]).to(DEVICE, dtype=torch.long)
            ts = torch.from_numpy(s_mat[lo:hi]).to(DEVICE)
            sl_l, epi_p = model(
                space.svd_stack_t[ta],
                space.cov_stack_t[ta],
                space.svd_stack_t[tb],
                space.cov_stack_t[tb],
                ts,
            )
            sp_logit[lo:hi] = sl_l.cpu().numpy()
            sp_epi[lo:hi] = epi_p.cpu().numpy()

        logits_all[p["row_pos"]] = sp_logit
        epis_all[p["row_pos"]] = sp_epi

    combined = logits_all + epi_weight * epis_all
    return combined, logits_all, epis_all


def _sample_pool_batch(
    pool: SpeciesTrainPool,
    batch_size: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Sample 1:3 balanced positive : (fitness-matched + cosine-hard + uniform) negative batch."""
    n_pos = batch_size // 4
    n_neg = batch_size - n_pos

    sel_p = rng.choice(pool.pos_idx, size=n_pos, replace=len(pool.pos_idx) < n_pos)

    n_fm = int(0.50 * n_neg)
    n_hd = int(0.30 * n_neg)
    n_un = n_neg - n_fm - n_hd

    sel_fm = rng.choice(pool.neg_idx, size=n_fm, replace=len(pool.neg_idx) < n_fm, p=pool.fm_probs)
    sel_hd = rng.choice(pool.hard_neg_idx, size=n_hd, replace=len(pool.hard_neg_idx) < n_hd)
    sel_un = rng.choice(pool.neg_idx, size=n_un, replace=len(pool.neg_idx) < n_un)

    sel = np.concatenate([sel_p, sel_fm, sel_hd, sel_un])
    return torch.from_numpy(sel).to(DEVICE, dtype=torch.long)


def train_single_seed(
    spaces: dict[str, SpeciesUniversalSpace],
    pools: dict[str, SpeciesTrainPool],
    val_df: pl.DataFrame,
    val_pack: dict[str, dict[str, Any]],
    *,
    epochs: int = 14,
    steps_per_epoch: int = 100,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    seed: int = 42,
    tag: str = "CV3",
) -> tuple[LLMEvoFrontierNet, float, dict[str, Any]]:
    """Train one seed of `LLMEvoFrontierNet` and select best checkpoint strictly on validation."""
    t0 = time.perf_counter()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    model = LLMEvoFrontierNet(dropout=0.20).to(DEVICE)

    # Headline species get equal primary gradient budget; minor species provide multi-species regularization
    sp_schedule: list[str] = []
    for sp in sorted(pools.keys()):
        weight = 5 if sp in HEADLINE_SPECIES else 1
        sp_schedule.extend([sp] * weight)

    total_steps = epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)
    pos_weight = torch.tensor(2.2, device=DEVICE)

    best_comp = -1.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            sp = sp_schedule[int(rng.integers(0, len(sp_schedule)))]
            pool = pools[sp]
            space = spaces[sp]

            sel_t = _sample_pool_batch(pool, batch_size=batch_size, rng=rng)
            ta = pool.ia_t[sel_t]
            tb = pool.ib_t[sel_t]
            # Random 50% orientation swap during training under dropout
            if bool(rng.integers(0, 2)):
                ta, tb = tb, ta

            ts = pool.scalars_t[sel_t]
            ty = pool.y_t[sel_t]
            tepi = pool.y_epi_t[sel_t]

            sl_logit, epi_pred = model(
                space.svd_stack_t[ta],
                space.cov_stack_t[ta],
                space.svd_stack_t[tb],
                space.cov_stack_t[tb],
                ts,
            )

            loss_bce = F.binary_cross_entropy_with_logits(sl_logit, ty, pos_weight=pos_weight)
            loss_huber = F.huber_loss(epi_pred, tepi, delta=1.0)

            pos_s = sl_logit[ty > 0.5]
            neg_s = sl_logit[ty < 0.5]
            if len(pos_s) > 0 and len(neg_s) > 0:
                loss_rank = F.softplus(-(pos_s.unsqueeze(1) - neg_s.unsqueeze(0))).mean()
            else:
                loss_rank = sl_logit.new_tensor(0.0)

            loss = loss_bce + 0.30 * loss_huber + 0.25 * loss_rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if epoch % 2 == 0 or epoch == epochs:
            val_pred, _, _ = predict_pack(model, spaces, val_pack, len(val_df), epi_weight=0.20)
            res = _evaluate_df(val_df, val_pred)
            hl = res["headline"]
            np_term = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
            comp = 0.45 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.20 * np_term
            print(
                f"  [{tag} ep {epoch:02d}/{epochs}] loss={ep_loss / steps_per_epoch:.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
                f"NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x rho={hl['spearman']:.4f}"
            )
            if comp > best_comp:
                best_comp = comp
                best_ep = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= 3 and epoch >= 10:
                    break

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # Select optimal `-epistasis` blend weight strictly on validation
    _, val_logits, val_epis = predict_pack(model, spaces, val_pack, len(val_df), epi_weight=0.0)
    best_alpha = 0.20
    best_alpha_comp = -1.0
    best_val_res: dict[str, Any] = {}
    for alpha in (0.0, 0.15, 0.25, 0.40):
        cand = val_logits + alpha * val_epis
        res = _evaluate_df(val_df, cand)
        hl = res["headline"]
        np_term = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
        comp = 0.45 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.20 * np_term
        if comp > best_alpha_comp:
            best_alpha_comp = comp
            best_alpha = alpha
            best_val_res = res

    print(
        f"  [{tag}] best_ep={best_ep:02d} alpha={best_alpha:.2f} val_comp={best_alpha_comp:.4f} "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return model, best_alpha, best_val_res


@torch.no_grad()
def verify_exact_symmetry(
    model: LLMEvoFrontierNet,
    spaces: dict[str, SpeciesUniversalSpace],
    scaler: PairScalarStandardizer,
    epi_weight: float,
) -> float:
    """Verify end-to-end `score(A, B) == score(B, A)` including full-dim scalar extraction."""
    model.eval()
    rng = np.random.default_rng(2026)
    max_asym = 0.0
    for sp in HEADLINE_SPECIES:
        if sp not in spaces:
            continue
        space = spaces[sp]
        n_g = len(space.genes)
        if n_g < 4:
            continue
        ia = rng.integers(0, n_g, size=512, dtype=np.int32)
        ib = rng.integers(0, n_g, size=512, dtype=np.int32)
        valid = ia != ib
        ia, ib = ia[valid], ib[valid]

        s_ab = scaler.transform(compute_species_pair_scalars(space, ia, ib))
        s_ba = scaler.transform(compute_species_pair_scalars(space, ib, ia))

        ta = torch.from_numpy(ia).to(DEVICE, dtype=torch.long)
        tb = torch.from_numpy(ib).to(DEVICE, dtype=torch.long)
        lab, eab = model(
            space.svd_stack_t[ta],
            space.cov_stack_t[ta],
            space.svd_stack_t[tb],
            space.cov_stack_t[tb],
            torch.from_numpy(s_ab).to(DEVICE),
        )
        lba, eba = model(
            space.svd_stack_t[tb],
            space.cov_stack_t[tb],
            space.svd_stack_t[ta],
            space.cov_stack_t[ta],
            torch.from_numpy(s_ba).to(DEVICE),
        )
        p_ab = (lab + epi_weight * eab).cpu().numpy()
        p_ba = (lba + epi_weight * eba).cpu().numpy()
        asym = float(np.max(np.abs(p_ab - p_ba)))
        max_asym = max(max_asym, asym)

    assert max_asym < 1e-5, f"Symmetry violated: max |score(A,B) - score(B,A)| = {max_asym}"
    return max_asym


def _print_report(title: str, res: dict[str, Any]) -> None:
    hl = res["headline"]
    print(
        f"\n=== {title} ===\n"
        f"  HEADLINE  AUROC={hl['auroc']:.4f} | MF-AUROC={hl['mf_auroc']:.4f} | "
        f"NonPara={hl['nonpara_auroc']:.4f} | Lift@1%={hl['lift_1pct']:.2f}x | Spearman={hl['spearman']:.4f}"
    )
    for sp in HEADLINE_SPECIES:
        if sp in res.get("species", {}):
            d = res["species"][sp]
            print(
                f"  {sp:8s}  AUROC={d['auroc']:.4f} | MF-AUROC={d['mf_auroc']:.4f} | "
                f"NonPara={d['nonpara_auroc']:.4f} | Lift@1%={d['lift_1pct']:.2f}x | Spearman={d['spearman']:.4f}"
            )


# ---------------------------------------------------------------------------
# 8. Main SLB 1 Execution (`cv3` and `xspecies` Tracks)
# ---------------------------------------------------------------------------


def run() -> None:
    t_total = time.perf_counter()
    print(
        f"=== SLB 1 Open-Weight LLM & Genomic FM Frontier "
        f"(Qwen3-4B + Harrier-0.6B + Evo 2 1B + GENERator) [device={DEVICE}] ==="
    )

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")
    fam_df = load_families()

    raw_universe = load_raw_fm_universe([tr_df, va_df, te_df, xtr_df, xte_df], fam_df, FM_VIEWS)

    # =========================================================================
    # TRACK 1: SLB 1 Strict CV3 (`cv3`)
    # =========================================================================
    print("\n--- [Track 1] SLB 1 Strict CV3 ---")
    cv3_holdout = get_cv3_holdout_genes(fam_df, va_df, te_df)
    cv3_spaces = build_universal_space(raw_universe, cv3_holdout, svd_dim=SVD_DIM, seed=42, tag="cv3")

    # Individual FM zero-shot cosine evaluation on CV3 `val`
    print("\n--- Zero-Shot Cosine Similarity per Individual FM on SLB 1 CV3 `val` ---")
    zs_val = evaluate_zeroshot_fm_views(va_df, cv3_spaces)
    for vname in FM_VIEWS:
        zv = zs_val[vname]
        print(
            f"  {vname:14s} | cent cos AUROC={zv['cent_auroc']:.4f} "
            f"(MF={zv['cent_mf_auroc']:.4f}, NonPara={zv['cent_nonpara_auroc']:.4f}, "
            f"Lift@1%={zv['cent_lift_1pct']:.2f}x) | raw cos AUROC={zv['raw_auroc']:.4f}"
        )

    cv3_pools, cv3_scaler = build_training_pools(tr_df, cv3_spaces, max_neg_per_species=180_000, seed=42)
    va_pack = precompute_eval_pack(va_df, cv3_spaces, cv3_scaler)
    te_pack = precompute_eval_pack(te_df, cv3_spaces, cv3_scaler)

    cv3_val_preds: list[np.ndarray] = []
    cv3_test_preds: list[np.ndarray] = []
    cv3_sym_diffs: list[float] = []

    for seed in (42, 43):
        m_cv3, alpha_cv3, _ = train_single_seed(
            cv3_spaces,
            cv3_pools,
            va_df,
            va_pack,
            epochs=14,
            steps_per_epoch=100,
            batch_size=1024,
            lr=1.5e-3,
            seed=seed,
            tag=f"CV3-s{seed}",
        )
        cv3_sym_diffs.append(verify_exact_symmetry(m_cv3, cv3_spaces, cv3_scaler, alpha_cv3))
        vp, _, _ = predict_pack(m_cv3, cv3_spaces, va_pack, len(va_df), epi_weight=alpha_cv3)
        tp, _, _ = predict_pack(m_cv3, cv3_spaces, te_pack, len(te_df), epi_weight=alpha_cv3)

        # Standardize each seed strictly using validation mean/std (zero test statistics used)
        v_mean = float(vp.mean())
        v_std = max(float(vp.std()), 1e-6)
        cv3_val_preds.append((vp - v_mean) / v_std)
        cv3_test_preds.append((tp - v_mean) / v_std)

    cv3_val_arr = np.mean(cv3_val_preds, axis=0).astype(np.float64)
    cv3_test_arr = np.mean(cv3_test_preds, axis=0).astype(np.float64)
    assert np.isfinite(cv3_test_arr).all() and cv3_test_arr.std() > 1e-6, "Invalid CV3 test predictions!"

    m_cv3_val = evaluate(cv3_val_arr, split="val", boot=0)
    m_cv3_test = evaluate(cv3_test_arr, split="test", boot=50, seed=0)
    _print_report("llm_evo_frontier SLB 1 Strict-CV3 VAL", m_cv3_val)
    _print_report("llm_evo_frontier SLB 1 Strict-CV3 TEST", m_cv3_test)
    print(f"  Max CV3 symmetry |score(A,B) - score(B,A)| = {max(cv3_sym_diffs):.3e}")

    zs_notes_str = (
        f"CV3 val zero-shot cosine AUROC (centered/raw): "
        f"qwen3_4b={zs_val['qwen3_4b']['cent_auroc']:.4f}/{zs_val['qwen3_4b']['raw_auroc']:.4f}, "
        f"harrier_0p6b={zs_val['harrier_0p6b']['cent_auroc']:.4f}/{zs_val['harrier_0p6b']['raw_auroc']:.4f}, "
        f"evo2_1b_tss={zs_val['evo2_1b_tss']['cent_auroc']:.4f}/{zs_val['evo2_1b_tss']['raw_auroc']:.4f}, "
        f"generator_tx={zs_val['generator_tx']['cent_auroc']:.4f}/{zs_val['generator_tx']['raw_auroc']:.4f}."
    )
    hl_cv3_v = m_cv3_val["headline"]
    hl_cv3_t = m_cv3_test["headline"]
    cv3_notes = (
        "Strictly graph-free SLB 1 CV3 2-seed ensemble fusing Qwen3-4B (2560d), Harrier-0.6B (1024d), "
        "Evo 2 1B TSS (1920d), and GENERator TX (2048d) via leak-free per-species centering + shared "
        "cross-species 64d TruncatedSVD, coverage-gated symmetric bilinear + Residual MLP, and 16 exact "
        "full-dim raw/centered cosine & L2 scalars trained on within-screen fitness-matched & cosine-hard "
        f"negatives (BCE + Huber(-epistasis) + ranking). {zs_notes_str} "
        f"Supervised 2-seed CV3 Val AUROC={hl_cv3_v['auroc']:.4f} (MF={hl_cv3_v['mf_auroc']:.4f}, "
        f"NonPara={hl_cv3_v['nonpara_auroc']:.4f}); CV3 Test AUROC={hl_cv3_t['auroc']:.4f} "
        f"(MF={hl_cv3_t['mf_auroc']:.4f}, NonPara={hl_cv3_t['nonpara_auroc']:.4f}, "
        f"Lift@1%={hl_cv3_t['lift_1pct']:.2f}x)."
    )

    cv3_out = save_result(
        "llm_evo_frontier",
        m_cv3_test,
        family="LLM + DNA Genomic FM",
        year="2026",
        paper="Qwen3-4B + Harrier + Evo 2 1B + GENERator (2026)",
        notes=cv3_notes,
        track="cv3",
    )
    print(f"Saved CV3 result -> {cv3_out}")

    # Free CV3 GPU pool tensors before Track 2
    del cv3_pools, cv3_spaces

    # =========================================================================
    # TRACK 2: SLB 1 Cross-Species Zero-Shot Human (`xspecies`)
    # =========================================================================
    print("\n--- [Track 2] SLB 1 Cross-Species Zero-Shot Human (`xspecies`) ---")
    assert "human" not in xtr_df["species"].unique().to_list(), "Unexpected human pairs in xspecies_train!"
    xtr_fit, xtr_val = split_xspecies_cv3_val(xtr_df)
    print(
        f"  Non-human family-disjoint split: fit={len(xtr_fit):,d} (pos={int(xtr_fit['label'].sum()):,d}), "
        f"val={len(xtr_val):,d} (pos={int(xtr_val['label'].sum()):,d})"
    )

    xs_holdout = get_xspecies_holdout_genes(fam_df, xtr_val, va_df, xte_df)
    xs_spaces = build_universal_space(raw_universe, xs_holdout, svd_dim=SVD_DIM, seed=101, tag="xspecies")

    xs_pools, xs_scaler = build_training_pools(xtr_fit, xs_spaces, max_neg_per_species=180_000, seed=101)
    xs_val_pack = precompute_eval_pack(xtr_val, xs_spaces, xs_scaler)
    xs_test_pack = precompute_eval_pack(xte_df, xs_spaces, xs_scaler)

    xs_test_preds: list[np.ndarray] = []
    xs_sym_diffs: list[float] = []
    xs_val_aurocs: list[float] = []

    for seed in (101, 102):
        m_xs, alpha_xs, xs_vres = train_single_seed(
            xs_spaces,
            xs_pools,
            xtr_val,
            xs_val_pack,
            epochs=14,
            steps_per_epoch=100,
            batch_size=1024,
            lr=1.5e-3,
            seed=seed,
            tag=f"XSpecies-s{seed}",
        )
        xs_val_aurocs.append(float(xs_vres["headline"]["auroc"]))
        xs_sym_diffs.append(verify_exact_symmetry(m_xs, xs_spaces, xs_scaler, alpha_xs))
        xvp, _, _ = predict_pack(m_xs, xs_spaces, xs_val_pack, len(xtr_val), epi_weight=alpha_xs)
        xtp, _, _ = predict_pack(m_xs, xs_spaces, xs_test_pack, len(xte_df), epi_weight=alpha_xs)

        xv_mean = float(xvp.mean())
        xv_std = max(float(xvp.std()), 1e-6)
        xs_test_preds.append((xtp - xv_mean) / xv_std)

    xs_test_arr = np.mean(xs_test_preds, axis=0).astype(np.float64)
    assert np.isfinite(xs_test_arr).all() and xs_test_arr.std() > 1e-6, "Invalid xspecies_test predictions!"

    m_xs_test = evaluate(xs_test_arr, split="xspecies_test", boot=50, seed=0)
    _print_report("llm_evo_frontier SLB 1 Zero-Shot Human TEST (`xspecies`)", m_xs_test)
    print(f"  Max XSpecies symmetry |score(A,B) - score(B,A)| = {max(xs_sym_diffs):.3e}")

    hl_xs = m_xs_test["headline"]
    xs_notes = (
        "Zero-shot human SL prediction on SLB 1 trained strictly on non-human screens (zero human SL labels, "
        "zero PPI/STRING/GO/paralog graphs) in a shared per-species-centered 64d universal TruncatedSVD space "
        "across Qwen3-4B, Harrier-0.6B, Evo 2 1B TSS, and GENERator TX + 16 exact full-dim raw/centered cosine "
        f"& L2 scalars (2-seed ensemble; non-human family-disjoint val AUROC={np.mean(xs_val_aurocs):.4f}). "
        f"{zs_notes_str} Zero-shot Human Test AUROC={hl_xs['auroc']:.4f} (MF={hl_xs['mf_auroc']:.4f}, "
        f"NonPara={hl_xs['nonpara_auroc']:.4f}, Lift@1%={hl_xs['lift_1pct']:.2f}x)."
    )

    xs_out = save_result(
        "llm_evo_frontier",
        m_xs_test,
        family="LLM + DNA Genomic FM",
        year="2026",
        paper="Qwen3-4B + Harrier + Evo 2 1B + GENERator (2026)",
        notes=xs_notes,
        track="xspecies",
    )
    print(f"Saved XSpecies result -> {xs_out}")
    print(f"\nCompleted SLB 1 llm_evo_frontier in {time.perf_counter() - t_total:.1f}s total.")


if __name__ == "__main__":
    run()
