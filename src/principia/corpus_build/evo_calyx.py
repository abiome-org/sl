"""Calyx-computed multi-timescale, per-clade / per-cohort evolutionary epistasis tables.

Materializes three flat Arrow/Parquet tables in `/home/abiome/projects/sl/data/corpus/`:
1. `evo_pagel.parquet`  — Per-clade Pagel (1994) 4-state phylogenetic CTMC (`calyx.pagel_ctmc_batch`)
2. `evo_omega.parquet`  — Per-clade branch-conditional dN/dS shifts (`calyx.branch_omega_shift`)
3. `evo_rasch.parquet`  — Per-cohort Rasch + synteny-residualized co-inactivation (`calyx.rasch_fit_and_score`
                          / `libcalyx_cuda.so::calyx_cuda_rasch_score_pairs`) strictly on training cohorts
                          (hard leakage firewall blocking `msk_impact` and `metabric`).
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

_SRC_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT_DIR = Path(__file__).resolve().parents[3]
for _p in (str(_SRC_DIR), str(_REPO_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from principia.corpus_build import (
    ALL_SPECIES,
    CALYX_PYTHON_DIR,
    CORPUS_DIR,
    DATA_DIR,
)

if str(CALYX_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(CALYX_PYTHON_DIR))

import calyx  # noqa: E402

EVO_DIR = DATA_DIR / "evo"
EVOATLAS_DIR = DATA_DIR / "evoatlas"
EVOATLAS_RAW_DIR = Path("/home/abiome/projects/evoatlas/data/raw")
CALYX_CUDA_LIB_PATH = Path("/home/abiome/projects/calyx/build/libcalyx_cuda.so")

# Hard leakage firewall: held-out clinical somatic cohorts must NEVER enter training tables.
FORBIDDEN_RASCH_COHORTS: frozenset[str] = frozenset({"msk_impact", "metabric"})

# Clade definitions for Pagel 4-state CTMC across all 7 species.
# All entries use verified `loss.npz` + `atrisk.npz` (never censored `absent.npz`).
PAGEL_CLADE_PROFILES: dict[str, tuple[tuple[str, str], ...]] = {
    "compact": (
        ("human", "loss_human_mammalia"),
        ("human", "loss_human_vertebrata"),
        ("human", "loss_human_metazoa"),
        ("human", "loss_human_ensembl"),
        ("human", "loss_human_eukaryota"),
        ("scer", "wgd_scer_loss"),
        ("scer", "loss_scer_fungi"),
        ("spom", "loss_spom_fungi"),
        ("spom", "fungi_spom_loss"),
        ("spom", "loss_spom_eukaryota"),
        ("bsub", "loss_bsub_bacilli"),
        ("bsub", "loss_bsub_firmicutes"),
        ("cele", "loss_cele_odb_nematoda"),
        ("cele", "loss_cele_metazoa"),
        ("cele", "loss_cele_eukaryota"),
        ("dmel", "loss_dmel_metazoa"),
        ("mmus", "loss_mmus_mammalia"),
    ),
    "extended": (
        ("human", "loss_human_odb_mammalia"),
        ("human", "loss_human_ensembl"),
        ("human", "loss_human_vertebrata"),
        ("human", "loss_human_metazoa"),
        ("human", "loss_human_eukaryota"),
        ("scer", "wgd_scer_loss"),
        ("scer", "fungi_scer_loss"),
        ("scer", "loss_scer_odb_saccharomycetes"),
        ("spom", "fungi_spom_loss"),
        ("spom", "loss_spom_eukaryota"),
        ("bsub", "loss_bsub_bacilli"),
        ("bsub", "loss_bsub_firmicutes"),
        ("cele", "loss_cele_odb_nematoda"),
        ("cele", "loss_cele_metazoa"),
        ("dmel", "loss_dmel_metazoa"),
        ("mmus", "loss_mmus_mammalia"),
    ),
    "full": (
        ("human", "loss_human_odb_eukaryota"),
        ("human", "loss_human_odb_metazoa"),
        ("human", "loss_human_odb_vertebrata"),
        ("human", "loss_human_odb_mammalia"),
        ("human", "loss_human_ensembl"),
        ("scer", "loss_scer_odb_eukaryota"),
        ("scer", "loss_scer_odb_fungi"),
        ("scer", "loss_scer_odb_ascomycota"),
        ("scer", "loss_scer_odb_saccharomycetes"),
        ("scer", "y1000_scer_loss"),
        ("scer", "fungi_scer_loss"),
        ("scer", "wgd_scer_loss"),
        ("spom", "loss_spom_odb_fungi"),
        ("spom", "loss_spom_odb_ascomycota"),
        ("spom", "loss_spom_eukaryota"),
        ("spom", "fungi_spom_loss"),
        ("bsub", "loss_bsub_bacteria"),
        ("bsub", "loss_bsub_firmicutes"),
        ("bsub", "loss_bsub_bacilli"),
        ("cele", "loss_cele_odb_eukaryota"),
        ("cele", "loss_cele_odb_metazoa"),
        ("cele", "loss_cele_odb_nematoda"),
        ("dmel", "loss_dmel_metazoa"),
        ("mmus", "loss_mmus_mammalia"),
    ),
}

# Training-only somatic & population cohorts for Rasch + synteny co-inactivation.
# `gnomad_human` has only 14 aggregate population count rows (no per-sample binary matrix)
# and is therefore intentionally omitted.
RASCH_TRAINING_COHORTS: tuple[tuple[str, str, str, str, str | None], ...] = (
    ("human", "tcga_pancan", "inact.npz", "tcga_pancan_inact", None),
    ("human", "tcga_pancan", "homdel_abs.npz", "tcga_pancan_homdel_abs", None),
    ("human", "tcga_pancan", "del2.npz", "tcga_pancan_del2", None),
    ("human", "pcawg_wgs", "inact.npz", "pcawg_wgs_inact", None),
    ("human", "pcawg_wgs", "del2.npz", "pcawg_wgs_del2", None),
    ("human", "ccle_depmap", "inact.npz", "ccle_depmap_inact", None),
    ("human", "ccle_depmap", "homdel_abs.npz", "ccle_depmap_homdel_abs", "has_abs"),
    ("human", "kg_human", "loss_hom.npz", "kg_human_loss_hom", None),
    ("human", "kg_human", "loss_any.npz", "kg_human_loss_any", None),
    ("scer", "peter2018_scer", "lof_hom.npz", "peter2018_scer_lof_hom", None),
    ("scer", "peter2018_scer", "lof_or_absent.npz", "peter2018_scer_lof_or_absent", None),
    ("cele", "cendr_cele", "loss.npz", "cendr_cele_loss", None),
    ("spom", "jeffares2015_spom", "lof.npz", "jeffares2015_spom_lof", None),
    ("spom", "jeffares2015_spom", "deleted.npz", "jeffares2015_spom_deleted", None),
)

OMEGA_CLADES: tuple[str, ...] = ("toga2_mammals", "toga2_birds", "toga2_pondturtle")
ORTHO_PROJ_SPECIES: tuple[str, ...] = ("mmus", "dmel", "cele", "scer", "spom")
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Arrow NULL & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def _pa_float_array(arr: np.ndarray, *, dtype: pa.DataType = pa.float64()) -> pa.Array:
    """Convert numeric numpy array into a PyArrow array where every NaN/Inf is a true Arrow NULL."""
    a = np.asarray(arr, dtype=np.float64 if dtype == pa.float64() else np.float32)
    mask = ~np.isfinite(a)
    if mask.any():
        a = a.copy()
        a[mask] = 0.0
    return pa.array(a, mask=mask, type=dtype)


def _atomic_write_parquet(table: pa.Table, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, dst)


def _verify_no_nan_or_inf(path: Path) -> dict[str, Any]:
    """Read back a Parquet file and certify zero non-finite float values (strict Arrow NULLs)."""
    tbl = pq.read_table(path)
    n_rows = tbl.num_rows
    bad_cols: list[str] = []
    null_rates: dict[str, float] = {}
    for col_name in tbl.column_names:
        col = tbl[col_name]
        null_rates[col_name] = float(col.null_count) / max(n_rows, 1)
        if pa.types.is_floating(col.type):
            arr = col.to_numpy(zero_copy_only=False)
            valid = ~col.is_null().to_numpy(zero_copy_only=False)
            if valid.any() and not np.isfinite(arr[valid]).all():
                bad_cols.append(col_name)
    if bad_cols:
        raise AssertionError(f"{path.name} contains non-finite floats (expected Arrow NULL): {bad_cols}")
    return {"n_rows": n_rows, "null_rates": null_rates}


# ---------------------------------------------------------------------------
# Canonical Pair Universe Loader
# ---------------------------------------------------------------------------


def load_pair_universe(*, exclude_cross: bool = False) -> pl.DataFrame:
    """Load canonical `(species, gene_a, gene_b)` (`gene_a < gene_b`) pair universe."""
    pu_path = CORPUS_DIR / "pair_universe.parquet"
    if pu_path.exists():
        df = pl.read_parquet(pu_path)
        if exclude_cross and "pair_split" in df.columns:
            df = df.filter(pl.col("pair_split") != "cross")
        return df.select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            *[c for c in ("pair_split", "in_slb", "is_paralog", "in_ppi", "in_complex") if c in df.columns],
        )

    parts = [pl.read_parquet(p, columns=["species", "gene_a", "gene_b"]) for p in sorted((DATA_DIR / "slb").glob("pairs_*.parquet"))]
    for fn in ("paralog_diamond.parquet", "paralog_ensembl.parquet", "ppi_physical_union_v3.parquet"):
        parts.append(pl.read_parquet(DATA_DIR / "features" / fn, columns=["species", "gene_a", "gene_b"]))
    return (
        pl.concat(parts)
        .filter(pl.col("gene_a") != pl.col("gene_b"))
        .select(
            pl.col("species"),
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
        )
        .unique()
        .sort(["species", "gene_a", "gene_b"])
    )


# ---------------------------------------------------------------------------
# Exact Newick Parser (matching `calyx` `evo.parse_newick` & `evoatlas/tree.py`)
# ---------------------------------------------------------------------------


def parse_newick_arrays(text: str) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Parse a Newick string into `(parent_i32, length_f64, labels, leaves_i32)`.

    Node indexing matches `evoatlas/tree.py::parse_newick` and `calyx/pkg/evo/tree.blood::parse_newick`
    exactly so indices align 1-to-1 with `branch_dnds_v2.npz` and `branches.parquet`.
    """
    s = text.strip()
    while s.endswith(";"):
        s = s[:-1].strip()
    parent: list[int] = [-1]
    children: list[list[int]] = [[]]
    label: list[str] = [""]
    length: list[float] = [0.0]

    cur = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            idx = len(parent)
            parent.append(cur)
            children.append([])
            label.append("")
            length.append(0.0)
            children[cur].append(idx)
            cur = idx
            i += 1
        elif ch == ",":
            p = parent[cur]
            idx = len(parent)
            parent.append(p)
            children.append([])
            label.append("")
            length.append(0.0)
            children[p].append(idx)
            cur = idx
            i += 1
        elif ch == ")":
            cur = parent[cur]
            i += 1
        elif ch in " \t\n\r":
            i += 1
        else:
            j = i
            while j < n and s[j] not in "(),":
                j += 1
            tok = s[i:j].strip()
            if ":" in tok:
                nm, ln_s = tok.split(":", 1)
                nm = nm.strip().strip("'\"")
                lv = float(ln_s.strip())
                label[cur] = nm
                length[cur] = lv if lv > 0.0 else 0.0
            else:
                label[cur] = tok.strip("'\"")
            i = j

    leaves = np.array([v for v, chs in enumerate(children) if not chs], dtype=np.int32)
    return (
        np.asarray(parent, dtype=np.int32),
        np.asarray(length, dtype=np.float64),
        label,
        leaves,
    )


# ---------------------------------------------------------------------------
# 1. Branch-Conditional dN/dS (`evo_omega.parquet`) via `calyx.branch_omega_shift`
# ---------------------------------------------------------------------------

# Read-only worker globals shared via fork COW on Linux (zero IPC overhead).
_OMEGA_STATE: np.ndarray | None = None
_OMEGA_VAL: np.ndarray | None = None
_OMEGA_WT: np.ndarray | None = None
_OMEGA_FIN: np.ndarray | None = None
_OMEGA_PAR: np.ndarray | None = None
_OMEGA_BL: np.ndarray | None = None


def _omega_worker(pair_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute `calyx.branch_omega_shift` on a chunk of `(ia, ib)` human gene index pairs."""
    state = _OMEGA_STATE
    omega = _OMEGA_VAL
    wt = _OMEGA_WT
    fin = _OMEGA_FIN
    par = _OMEGA_PAR
    bl = _OMEGA_BL
    assert state is not None and omega is not None and wt is not None and fin is not None
    assert par is not None and bl is not None

    n = pair_chunk.shape[0]
    keep_idx = np.empty(n, dtype=np.int32)
    # 13 calyx outputs:
    # [0:d_ba, 1:d_ab, 2:d_sym, 3:se_sym, 4:t_sym, 5:p_sym,
    #  6:sis_ba, 7:sis_ab, 8:sis_sym, 9:sis_t, 10:sis_p, 11:n_inf, 12:n_sis]
    out_raw = np.full((n, 13), np.nan, dtype=np.float64)
    k_out = 0

    for idx in range(n):
        ia = int(pair_chunk[idx, 0])
        ib = int(pair_chunk[idx, 1])
        sa = state[:, ia]
        sb = state[:, ib]
        fa = fin[:, ia]
        fb = fin[:, ib]

        # Check true directional identifiability so zero-loss directions become Arrow NULL, never fake 0.0.
        ok_ba = bool(((sa == 0) & fb).any() and ((sa == 1) & fb).any())
        ok_ab = bool(((sb == 0) & fa).any() and ((sb == 1) & fa).any())
        if not (ok_ba or ok_ab):
            continue

        res = calyx.branch_omega_shift(
            par, bl, sa, omega[:, ia], sb, omega[:, ib], wt[:, ia], wt[:, ib]
        )
        r = res.raw.copy()
        if not ok_ba:
            r[0] = np.nan
            r[6] = np.nan
        if not ok_ab:
            r[1] = np.nan
            r[7] = np.nan
        n_sis = int(round(r[12]))
        if n_sis <= 0:
            r[6] = np.nan
            r[7] = np.nan
            r[8] = np.nan
            r[9] = np.nan
            r[10] = np.nan
        else:
            # If one direction had 0 sister contrasts, branch_omega_pair_tree outputs 0.0; mask to NaN if direction unidentifiable.
            if not ok_ba:
                r[6] = np.nan
            if not ok_ab:
                r[7] = np.nan

        keep_idx[k_out] = idx
        out_raw[k_out] = r
        k_out += 1

    return keep_idx[:k_out], out_raw[:k_out]


def _load_valid_gene_split_map() -> dict[tuple[str, str], str]:
    """Load `(species, gene_id) -> slb_split` restricted to valid non-null SLB splits."""
    genes_df = pl.read_parquet(CORPUS_DIR / "genes.parquet")
    split_col = "slb_split" if "slb_split" in genes_df.columns else "split"
    gvalid = genes_df.select(
        pl.col("species").cast(pl.String),
        pl.col("gene_id").cast(pl.String),
        pl.col(split_col).cast(pl.String).alias("slb_split"),
    ).filter(pl.col("slb_split").is_in(list(VALID_SPLITS)))
    return {(sp, g): s for sp, g, s in gvalid.iter_rows()}


def _build_ortholog_to_human_map(max_per_gene: int = 2) -> dict[str, dict[str, list[str]]]:
    """Build ranked `species -> gene_id -> [human_gene_1, ...]` map for ortholog projection.

    Strict cross-split firewall: only same-split ortholog edges (`tgt_split == src_split`, both in
    `VALID_SPLITS`) survive, enforced BEFORE ranking and capping to `max_per_gene`.
    """
    out: dict[str, dict[str, list[str]]] = {sp_n: {} for sp_n in ORTHO_PROJ_SPECIES}
    gene_split = _load_valid_gene_split_map()

    # 1. Primary SLB orthologs (`scer`, `spom` <-> `human`)
    slb_ort = pl.read_parquet(DATA_DIR / "slb/orthologs.parquet")
    for sa, ga, sb, gb in slb_ort.select("species_a", "gene_a", "species_b", "gene_b").iter_rows():
        if sa == "human" and sb in out:
            sp_o, g_o, h_g = sb, str(gb), str(ga)
        elif sb == "human" and sa in out:
            sp_o, g_o, h_g = sa, str(ga), str(gb)
        else:
            continue
        src_split = gene_split.get((sp_o, g_o))
        tgt_split = gene_split.get(("human", h_g))
        if src_split not in VALID_SPLITS or tgt_split not in VALID_SPLITS or tgt_split != src_split:
            continue
        lst = out[sp_o].setdefault(g_o, [])
        if len(lst) < max_per_gene and h_g not in lst:
            lst.append(h_g)

    # 2. Comprehensive multi-method `ortho_pairs.parquet` (covers `mmus`, `dmel`, `cele`, `scer`, `spom`)
    op_path = DATA_DIR / "features/ortho_pairs.parquet"
    if op_path.exists():
        op = pl.read_parquet(
            op_path,
            columns=["species_a", "gene_a", "species_b", "gene_b", "compara_high_conf", "n_methods", "identity"],
        )
        # Normalize direction so `other` -> `human`
        p1 = op.filter((pl.col("species_a") == "human") & pl.col("species_b").is_in(list(ORTHO_PROJ_SPECIES))).select(
            pl.col("species_b").alias("sp"),
            pl.col("gene_b").alias("g"),
            pl.col("gene_a").alias("h"),
            pl.col("compara_high_conf").fill_null(0).cast(pl.Int8).alias("hc"),
            pl.col("n_methods").fill_null(0).cast(pl.Int16).alias("nm"),
            pl.col("identity").fill_null(0.0).cast(pl.Float32).alias("id"),
        )
        p2 = op.filter((pl.col("species_b") == "human") & pl.col("species_a").is_in(list(ORTHO_PROJ_SPECIES))).select(
            pl.col("species_a").alias("sp"),
            pl.col("gene_a").alias("g"),
            pl.col("gene_b").alias("h"),
            pl.col("compara_high_conf").fill_null(0).cast(pl.Int8).alias("hc"),
            pl.col("n_methods").fill_null(0).cast(pl.Int16).alias("nm"),
            pl.col("identity").fill_null(0.0).cast(pl.Float32).alias("id"),
        )
        both = pl.concat([p1, p2]).sort(["hc", "nm", "id"], descending=True)
        for sp_n, g, h in both.select("sp", "g", "h").iter_rows():
            g_s, h_s = str(g), str(h)
            src_split = gene_split.get((sp_n, g_s))
            tgt_split = gene_split.get(("human", h_s))
            if src_split not in VALID_SPLITS or tgt_split not in VALID_SPLITS or tgt_split != src_split:
                continue
            lst = out[sp_n].setdefault(g_s, [])
            if len(lst) < max_per_gene and h_s not in lst:
                lst.append(h_s)

    # Cap every gene list cleanly to `max_per_gene`
    for sp_n in ORTHO_PROJ_SPECIES:
        for g, lst in out[sp_n].items():
            if len(lst) > max_per_gene:
                out[sp_n][g] = lst[:max_per_gene]
    return out


def _load_toga2_clade(clade: str) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load exact TOGA2 tree topology, 3-state branch status, codon omega, and site weights."""
    work_dir = EVOATLAS_DIR / "work" / clade
    macro_dir = EVOATLAS_DIR / "macro" / clade
    nh_path = EVOATLAS_RAW_DIR / clade / "speciesTree.nh"
    if not nh_path.exists():
        raise FileNotFoundError(f"Missing speciesTree.nh for {clade}: {nh_path}")

    parent_i32, raw_len, _labels, _leaves = parse_newick_arrays(nh_path.read_text())
    br_df = pl.read_parquet(macro_dir / "branches.parquet", columns=["branch_id", "parent_id", "length"])
    br_ids = br_df["branch_id"].to_numpy().astype(np.int32)
    br_pars = br_df["parent_id"].to_numpy().astype(np.int32)
    if not np.array_equal(parent_i32[br_ids], br_pars):
        raise AssertionError(f"{clade}: speciesTree.nh parent_id mismatch against branches.parquet")

    bl_f64 = np.maximum(raw_len, 1e-4)
    bl_f64[0] = 0.0
    n_nodes = len(parent_i32)

    syms: list[str] = json.loads((work_dir / "meta_v2.json").read_text())["syms"]
    G = len(syms)

    with np.load(work_dir / "branch_dnds_v2.npz") as z:
        n_N = z["n_N"]
        n_S = z["n_S"]
        N_st = z["N_st"]
        S_st = z["S_st"]
    if n_N.shape[0] != n_nodes or n_N.shape[1] != G:
        raise AssertionError(f"{clade}: branch_dnds_v2 shape {n_N.shape} != ({n_nodes}, {G})")

    with np.load(work_dir / "eco_state.npz") as e:
        onset_b = e["onset_b"]
        atrisk_b = e["atrisk_b"]
    if onset_b.shape != (len(br_ids), G):
        raise AssertionError(f"{clade}: eco_state onset_b shape {onset_b.shape} != ({len(br_ids)}, {G})")

    # Build exact 3-state branch status (-1=None/pre-MRCA/filtered, 0=lost [onset or post], 1=intact)
    state = np.full((n_nodes, G), -1, dtype=np.int8)
    ar_mask = atrisk_b > 0
    on_mask = onset_b > 0
    st_kept = np.full((len(br_ids), G), -1, dtype=np.int8)
    st_kept[ar_mask & (~on_mask)] = 1
    st_kept[on_mask] = 0
    state[br_ids] = st_kept

    # Recover 100% of post-loss branches (`loss_state == 2`) from `branch_gene_selection.parquet`
    post_df = (
        pl.scan_parquet(macro_dir / "branch_gene_selection.parquet")
        .filter(pl.col("loss_state") == 2)
        .select("branch_id", "gene_idx")
        .collect()
    )
    post_br = post_df["branch_id"].to_numpy()
    post_g = post_df["gene_idx"].to_numpy()
    state[post_br, post_g] = 0

    post_mask = np.zeros((n_nodes, G), dtype=bool)
    post_mask[post_br, post_g] = True

    # Regularized codon dN/dS matching `calyx::branch_omega_from_codon_counts` (pseudo=0.5, min_sites=10.0)
    omega = np.full((n_nodes, G), np.nan, dtype=np.float64)
    weights = np.zeros((n_nodes, G), dtype=np.float64)

    nN_k = n_N[br_ids].astype(np.float64)
    nS_k = n_S[br_ids].astype(np.float64)
    Ns_k = N_st[br_ids].astype(np.float64)
    Ss_k = S_st[br_ids].astype(np.float64)
    valid_om = (Ns_k >= 10.0) & (Ss_k >= 10.0) & (~post_mask[br_ids])
    dn = (nN_k + 0.5) / np.where(valid_om, Ns_k, 1.0)
    ds = (nS_k + 0.5) / np.where(valid_om, Ss_k, 1.0)
    om_k = np.where(valid_om & (ds > 1e-12), dn / np.where(ds > 1e-12, ds, 1.0), np.nan)
    wt_k = np.where(valid_om, Ns_k + Ss_k, 0.0)
    omega[br_ids] = om_k
    weights[br_ids] = wt_k

    return syms, parent_i32, bl_f64, state, omega, weights


def build_evo_omega(pair_universe: pl.DataFrame, *, workers: int = 80) -> Path:
    """Compute `data/corpus/evo_omega.parquet` via `calyx.branch_omega_shift` across all 3 TOGA2 clades."""
    t0 = time.perf_counter()
    print(f"[evo_omega] Building branch-conditional dN/dS shifts across {len(OMEGA_CLADES)} clades (workers={workers})...", flush=True)

    ortho_map = _build_ortholog_to_human_map(max_per_gene=2)

    # Extract native human pairs & ortholog-projected candidate human pairs per nonhuman species
    hum_df = pair_universe.filter(pl.col("species") == "human").select("gene_a", "gene_b")
    hum_native_a = hum_df["gene_a"].to_list()
    hum_native_b = hum_df["gene_b"].to_list()

    # For each nonhuman species, record ranked candidate `(h_a, h_b, swapped)` lists for each target pair
    proj_targets: dict[str, tuple[list[str], list[str], list[list[tuple[str, str, bool]]]]] = {}
    needed_human_pairs: set[tuple[str, str]] = set(zip(hum_native_a, hum_native_b))

    for sp_n in ORTHO_PROJ_SPECIES:
        gmap = ortho_map[sp_n]
        sub = pair_universe.filter(pl.col("species") == sp_n).select("gene_a", "gene_b")
        t_ga: list[str] = []
        t_gb: list[str] = []
        t_cands: list[list[tuple[str, str, bool]]] = []
        for ga, gb in sub.iter_rows():
            ha_list = gmap.get(ga)
            hb_list = gmap.get(gb)
            if not ha_list or not hb_list:
                continue
            cands: list[tuple[str, str, bool]] = []
            # Order by rank sum (ia + ib) so highest-confidence 1-to-1 orthologs come first
            for rsum in range(len(ha_list) + len(hb_list) - 1):
                for ia, ha in enumerate(ha_list):
                    ib = rsum - ia
                    if 0 <= ib < len(hb_list):
                        hb = hb_list[ib]
                        if ha == hb:
                            continue
                        if ha < hb:
                            cands.append((ha, hb, False))
                            needed_human_pairs.add((ha, hb))
                        else:
                            cands.append((hb, ha, True))
                            needed_human_pairs.add((hb, ha))
            if cands:
                t_ga.append(ga)
                t_gb.append(gb)
                t_cands.append(cands)
        proj_targets[sp_n] = (t_ga, t_gb, t_cands)
        print(f"[evo_omega]   ortho-proj {sp_n:5s}: {len(t_ga):7d}/{sub.height:7d} target pairs mapped", flush=True)

    print(f"[evo_omega] Total unique human pairs to evaluate (native + ortho-proj): {len(needed_human_pairs):,}", flush=True)
    all_h_pairs = sorted(needed_human_pairs)

    tables: list[pa.Table] = []
    # Parallel per-clade audit records: (is_proj, src_ha, src_hb) aligned with `tables` rows.
    audit_rows: list[tuple[list[bool], list[str | None], list[str | None]]] = []
    global _OMEGA_STATE, _OMEGA_VAL, _OMEGA_WT, _OMEGA_FIN, _OMEGA_PAR, _OMEGA_BL

    for clade in OMEGA_CLADES:
        tc = time.perf_counter()
        syms, parent_i32, bl_f64, state, omega, weights = _load_toga2_clade(clade)
        sym2i = {s: i for i, s in enumerate(syms)}
        fin_om = np.isfinite(omega)
        has_lost = (state == 0).any(axis=0)
        has_intact = (state == 1).any(axis=0)
        has_om = fin_om.any(axis=0)
        can_cond = has_lost & has_intact

        # Filter needed human pairs to those present in clade with at least one potentially identifiable direction
        eval_ia: list[int] = []
        eval_ib: list[int] = []
        eval_keys: list[tuple[str, str]] = []
        for ha, hb in all_h_pairs:
            ia = sym2i.get(ha)
            ib = sym2i.get(hb)
            if ia is None or ib is None:
                continue
            if not ((can_cond[ia] and has_om[ib]) or (can_cond[ib] and has_om[ia])):
                continue
            eval_ia.append(ia)
            eval_ib.append(ib)
            eval_keys.append((ha, hb))

        n_eval = len(eval_ia)
        print(f"[evo_omega] {clade}: nodes={len(parent_i32)}, genes={len(syms)}, candidate_pairs={n_eval:,}", flush=True)
        if n_eval == 0:
            continue

        pair_arr = np.column_stack([np.asarray(eval_ia, dtype=np.int32), np.asarray(eval_ib, dtype=np.int32)])
        chunk_sz = max(2048, min(16384, n_eval // (workers * 4) + 1))
        chunks = [pair_arr[s : s + chunk_sz] for s in range(0, n_eval, chunk_sz)]

        _OMEGA_STATE = state
        _OMEGA_VAL = omega
        _OMEGA_WT = weights
        _OMEGA_FIN = fin_om
        _OMEGA_PAR = parent_i32
        _OMEGA_BL = bl_f64

        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_omega_worker, chunks))

        _OMEGA_STATE = _OMEGA_VAL = _OMEGA_WT = _OMEGA_FIN = _OMEGA_PAR = _OMEGA_BL = None

        # Collect informative human pair results into compact lookup table
        kept_keys: list[tuple[str, str]] = []
        kept_blocks: list[np.ndarray] = []
        offset = 0
        for ch_arr, (k_rel, raw_blk) in zip(chunks, results):
            if len(k_rel) > 0:
                for r_i in k_rel.tolist():
                    kept_keys.append(eval_keys[offset + r_i])
                kept_blocks.append(raw_blk)
            offset += ch_arr.shape[0]

        if not kept_blocks:
            continue
        hum_res_mat = np.vstack(kept_blocks)
        hkey2row = {k: i for i, k in enumerate(kept_keys)}
        dt_eval = time.perf_counter() - tc
        print(
            f"[evo_omega] {clade}: {len(kept_keys):,}/{n_eval:,} informative human pairs in {dt_eval:.1f}s "
            f"(median delta_sym={np.nanmedian(hum_res_mat[:, 2]):.4f}, p<0.05={(hum_res_mat[:, 5] < 0.05).mean():.2%})",
            flush=True,
        )

        # Emit native human rows
        out_sp: list[str] = []
        out_ga: list[str] = []
        out_gb: list[str] = []
        out_proj: list[bool] = []
        out_rows_idx: list[int] = []
        out_swap: list[bool] = []
        out_src_ha: list[str | None] = []
        out_src_hb: list[str | None] = []

        for ha, hb in zip(hum_native_a, hum_native_b):
            ri = hkey2row.get((ha, hb))
            if ri is not None:
                out_sp.append("human")
                out_ga.append(ha)
                out_gb.append(hb)
                out_proj.append(False)
                out_rows_idx.append(ri)
                out_swap.append(False)
                out_src_ha.append(None)
                out_src_hb.append(None)

        # Emit ortholog-projected rows (best-ranked informative human ortholog pair, preserving exact directionality)
        for sp_n in ORTHO_PROJ_SPECIES:
            t_ga, t_gb, t_cands = proj_targets[sp_n]
            n_sp_hit = 0
            for ga, gb, cands in zip(t_ga, t_gb, t_cands):
                for ha, hb, sw in cands:
                    ri = hkey2row.get((ha, hb))
                    if ri is not None:
                        out_sp.append(sp_n)
                        out_ga.append(ga)
                        out_gb.append(gb)
                        out_proj.append(True)
                        out_rows_idx.append(ri)
                        out_swap.append(sw)
                        # When sw=True, `cands` stores (min_h, max_h) = (hb_orig, ha_orig), so the
                        # human ortholog of target gene `ga` is the tuple's second element.
                        out_src_ha.append(hb if sw else ha)
                        out_src_hb.append(ha if sw else hb)
                        n_sp_hit += 1
                        break
            print(f"[evo_omega]   {clade} -> {sp_n:5s}: {n_sp_hit:,} projected rows", flush=True)

        idx_arr = np.asarray(out_rows_idx, dtype=np.int32)
        sw_arr = np.asarray(out_swap, dtype=bool)
        M = hum_res_mat[idx_arr]

        d_ba = np.where(sw_arr, M[:, 1], M[:, 0])
        d_ab = np.where(sw_arr, M[:, 0], M[:, 1])
        sis_ba = np.where(sw_arr, M[:, 7], M[:, 6])
        sis_ab = np.where(sw_arr, M[:, 6], M[:, 7])
        n_inf = np.round(M[:, 11]).astype(np.int32)
        n_sis = np.round(M[:, 12]).astype(np.int32)

        n_tot = len(out_sp)
        tbl = pa.table(
            {
                "species": pa.array(out_sp, type=pa.string()),
                "clade_id": pa.array([clade] * n_tot, type=pa.string()),
                "gene_a": pa.array(out_ga, type=pa.string()),
                "gene_b": pa.array(out_gb, type=pa.string()),
                "delta_log_omega_b_given_a": _pa_float_array(d_ba, dtype=pa.float32()),
                "delta_log_omega_a_given_b": _pa_float_array(d_ab, dtype=pa.float32()),
                "delta_log_omega_sym": _pa_float_array(M[:, 2], dtype=pa.float32()),
                "se_sym": _pa_float_array(M[:, 3], dtype=pa.float32()),
                "t_stat_sym": _pa_float_array(M[:, 4], dtype=pa.float32()),
                "p_value_sym": _pa_float_array(M[:, 5], dtype=pa.float64()),
                "sister_delta_b_given_a": _pa_float_array(sis_ba, dtype=pa.float32()),
                "sister_delta_a_given_b": _pa_float_array(sis_ab, dtype=pa.float32()),
                "sister_delta_sym": _pa_float_array(M[:, 8], dtype=pa.float32()),
                "sister_t_stat_sym": _pa_float_array(M[:, 9], dtype=pa.float32()),
                "sister_p_value_sym": _pa_float_array(M[:, 10], dtype=pa.float64()),
                "n_informative_branches": pa.array(n_inf, type=pa.int32()),
                "n_sister_pairs": pa.array(n_sis, type=pa.int32()),
                "is_ortholog_proj": pa.array(out_proj, type=pa.bool_()),
            }
        )
        tables.append(tbl)
        audit_rows.append((out_proj, out_src_ha, out_src_hb))

    full_tbl = pa.concat_tables(tables)
    out_path = CORPUS_DIR / "evo_omega.parquet"
    _atomic_write_parquet(full_tbl, out_path)
    audit = _verify_no_nan_or_inf(out_path)
    _audit_omega_projection_firewall(out_path, audit_rows)
    print(f"[evo_omega] Wrote {out_path} ({audit['n_rows']:,} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


def _audit_omega_projection_firewall(
    out_path: Path,
    audit_rows: list[tuple[list[bool], list[str | None], list[str | None]]],
) -> dict[str, int]:
    """Post-build firewall audit of `evo_omega.parquet` ortholog-projected rows against gene/pair splits."""
    gene_split = _load_valid_gene_split_map()
    all_proj = np.concatenate([np.asarray(p, dtype=bool) for p, _, _ in audit_rows])
    src_ha = [h for p, ha_l, _ in audit_rows for h, keep in zip(ha_l, p) if keep]
    src_hb = [h for p, _, hb_l in audit_rows for h, keep in zip(hb_l, p) if keep]
    assert len(src_ha) == int(all_proj.sum()), "Projected source bookkeeping length mismatch"

    written = pq.read_table(out_path, columns=["species", "gene_a", "gene_b", "is_ortholog_proj"])
    w_proj = written.column("is_ortholog_proj").to_numpy(zero_copy_only=False).astype(bool)
    assert np.array_equal(w_proj, all_proj), "Parquet row order mismatch in projection audit"

    proj_df = pl.from_arrow(written).filter(pl.col("is_ortholog_proj")).select("species", "gene_a", "gene_b")
    proj_df = proj_df.with_columns(
        pl.Series("src_ha", src_ha, dtype=pl.String),
        pl.Series("src_hb", src_hb, dtype=pl.String),
    )

    pu_splits = pl.read_parquet(
        CORPUS_DIR / "pair_universe.parquet", columns=["species", "gene_a", "gene_b", "pair_split"]
    )
    proj_df = proj_df.join(pu_splits, on=["species", "gene_a", "gene_b"], how="left")

    # Build per-species gene -> split lookups for target and source genes
    ga_splits = [gene_split.get((sp, g)) for sp, g in proj_df.select("species", "gene_a").iter_rows()]
    gb_splits = [gene_split.get((sp, g)) for sp, g in proj_df.select("species", "gene_b").iter_rows()]
    ha_splits = [gene_split.get(("human", h)) for h in src_ha]
    hb_splits = [gene_split.get(("human", h)) for h in src_hb]

    n_mismatched_gene_splits = sum(
        1
        for sa, sb, sha, shb in zip(ga_splits, gb_splits, ha_splits, hb_splits)
        if sa not in VALID_SPLITS
        or sb not in VALID_SPLITS
        or sha not in VALID_SPLITS
        or shb not in VALID_SPLITS
        or sha != sa
        or shb != sb
    )
    assert n_mismatched_gene_splits == 0, (
        f"Firewall violated: {n_mismatched_gene_splits} projected rows have mismatched source/target gene splits"
    )

    train_mask = proj_df["pair_split"].to_numpy() == "train"
    n_train_from_nontrain_human_gene = sum(
        1
        for keep, sha, shb in zip(train_mask, ha_splits, hb_splits)
        if keep and (sha != "train" or shb != "train")
    )
    assert n_train_from_nontrain_human_gene == 0, (
        f"Firewall violated: {n_train_from_nontrain_human_gene} train projected rows from non-train human genes"
    )

    # Human test pair set from BOTH `data/slb/pairs_test.parquet` and `pair_universe` human `pair_split == 'test'`
    human_test_pairs: set[tuple[str, str]] = set()
    slb_test_path = DATA_DIR / "slb/pairs_test.parquet"
    if slb_test_path.exists():
        st = pl.read_parquet(slb_test_path, columns=["species", "gene_a", "gene_b"]).filter(pl.col("species") == "human")
        for a, b in st.select("gene_a", "gene_b").iter_rows():
            human_test_pairs.add((a, b) if a < b else (b, a))
    pu_h_test = pu_splits.filter((pl.col("species") == "human") & (pl.col("pair_split") == "test"))
    for a, b in pu_h_test.select("gene_a", "gene_b").iter_rows():
        human_test_pairs.add((a, b) if a < b else (b, a))

    train_src_pairs = {
        (ha, hb) if ha < hb else (hb, ha)
        for keep, ha, hb in zip(train_mask, src_ha, src_hb)
        if keep
    }
    leaked_human_test_srcs = train_src_pairs & human_test_pairs
    n_human_test_src_leaks = len(leaked_human_test_srcs)
    assert n_human_test_src_leaks == 0, (
        f"Firewall violated: {n_human_test_src_leaks} human test SLB pairs used as train projected sources"
    )

    res = {
        "projected_rows": int(all_proj.sum()),
        "mismatched_gene_splits": n_mismatched_gene_splits,
        "train_from_nontrain_human_gene": n_train_from_nontrain_human_gene,
        "human_test_source_leaks_in_train": n_human_test_src_leaks,
    }
    print(f"[evo_omega] Cross-split ortholog firewall audit PASSED: {res}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. Rasch + Synteny Co-Inactivation (`evo_rasch.parquet`)
# ---------------------------------------------------------------------------


def _load_grch38_centromeres() -> dict[str, int]:
    """Parse exact GRCh38 centromere midpoint (bp) per human chromosome from `cytoBand_hg38.txt.gz`."""
    path = EVO_DIR / "_raw/annot_human/cytoBand_hg38.txt.gz"
    cent: dict[str, list[int]] = {}
    if not path.exists():
        return {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5 and parts[4] == "acen":
                ch = parts[0].removeprefix("chr")
                cent.setdefault(ch, []).extend([int(parts[1]), int(parts[2])])
    return {ch: (min(vs) + max(vs)) // 2 for ch, vs in cent.items()}


def _load_genomic_loci(species: str, cohort_genes: list[str], cohort_genes_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact `(chrom_ids: u16, arm_ids: u8, start_bp: u64, end_bp: u64)` arrays for `cohort_genes`.

    Genes with missing chromosome receive unique sentinel `chrom_id >= 50000` so they are
    always classified as `Trans` and never falsely collide as `SameArmCis`.
    """
    centromeres = _load_grch38_centromeres() if species == "human" else {}

    # Primary source: canonical `data/corpus/genes.parquet` (or fallback `data/features/genes.parquet`)
    spine_path = CORPUS_DIR / "genes.parquet"
    if spine_path.exists():
        gdf = pl.read_parquet(spine_path, columns=["species", "gene_id", "chrom", "arm", "start_bp", "end_bp"]).filter(
            pl.col("species") == species
        )
        start_col, end_col = "start_bp", "end_bp"
    else:
        gdf = pl.read_parquet(DATA_DIR / "features/genes.parquet", columns=["species", "gene_id", "chrom", "start", "end"]).filter(
            pl.col("species") == species
        )
        gdf = gdf.with_columns(pl.lit(None, dtype=pl.String).alias("arm"))
        start_col, end_col = "start", "end"

    spine_map: dict[str, tuple[str | None, str | None, int | None, int | None]] = {}
    for gid, ch, arm, sb, eb in gdf.select("gene_id", "chrom", "arm", start_col, end_col).iter_rows():
        spine_map[str(gid)] = (
            str(ch) if ch is not None else None,
            str(arm) if arm is not None else None,
            int(sb) if sb is not None else None,
            int(eb) if eb is not None else None,
        )

    # Secondary source: cohort-local `genes.parquet` (provides `arm` e.g. L/R for yeast/pombe and fallback coords)
    local_cols = set(cohort_genes_df.columns)
    local_map: dict[str, tuple[str | None, str | None, int | None, int | None]] = {}
    g_col = "gene" if "gene" in local_cols else cohort_genes_df.columns[0]
    for row in cohort_genes_df.iter_rows(named=True):
        gid = str(row[g_col])
        ch = str(row["chrom"]) if row.get("chrom") is not None and str(row["chrom"]) != "" else None
        arm = str(row["arm"]) if row.get("arm") is not None and str(row["arm"]) != "" else None
        sb = row.get("start") if row.get("start") is not None else row.get("pos")
        eb = row.get("end") if row.get("end") is not None else sb
        local_map[gid] = (
            ch,
            arm,
            int(sb) if sb is not None and np.isfinite(float(sb)) and float(sb) >= 0 else None,
            int(eb) if eb is not None and np.isfinite(float(eb)) and float(eb) >= 0 else None,
        )

    n = len(cohort_genes)
    chrom_ids = np.zeros(n, dtype=np.uint16)
    arm_ids = np.zeros(n, dtype=np.uint8)
    start_bp = np.zeros(n, dtype=np.uint64)
    end_bp = np.zeros(n, dtype=np.uint64)

    chrom_vocab: dict[str, int] = {}
    next_unknown_chrom = 50000

    for i, g in enumerate(cohort_genes):
        s_ch, s_arm, s_sb, s_eb = spine_map.get(g, (None, None, None, None))
        l_ch, l_arm, l_sb, l_eb = local_map.get(g, (None, None, None, None))
        ch = s_ch if s_ch is not None else l_ch
        sb = s_sb if s_sb is not None else l_sb
        eb = s_eb if s_eb is not None else (l_eb if l_eb is not None else sb)

        if ch is None:
            # Assign unique chromosome ID so missing-coord genes are always `Trans`.
            chrom_ids[i] = next_unknown_chrom
            next_unknown_chrom += 1
            if next_unknown_chrom >= 65535:
                next_unknown_chrom = 50000
            continue

        ch_clean = ch.removeprefix("chr")
        if ch_clean not in chrom_vocab:
            chrom_vocab[ch_clean] = len(chrom_vocab) + 1
        chrom_ids[i] = chrom_vocab[ch_clean]

        sb_i = max(int(sb), 0) if sb is not None else 0
        eb_i = max(int(eb), sb_i) if eb is not None else sb_i
        start_bp[i] = sb_i
        end_bp[i] = eb_i

        # Exact arm encoding: 0 = p / left arm, 1 = q / right arm
        arm_str = l_arm if (species != "human" and l_arm is not None) else (s_arm if s_arm is not None else l_arm)
        if species == "human":
            if arm_str in ("p", "P") or (arm_str is not None and arm_str.endswith("p")):
                arm_ids[i] = 0
            elif arm_str in ("q", "Q") or (arm_str is not None and arm_str.endswith("q")):
                arm_ids[i] = 1
            elif ch_clean in centromeres and sb is not None:
                mid = (sb_i + eb_i) // 2
                arm_ids[i] = 0 if mid < centromeres[ch_clean] else 1
            else:
                arm_ids[i] = 0
        else:
            if arm_str is not None and (arm_str.endswith("R") or arm_str.endswith("q") or arm_str == "R"):
                arm_ids[i] = 1
            else:
                arm_ids[i] = 0

    return chrom_ids, arm_ids, start_bp, end_bp


def _fit_rasch_mle_grouped(obs_bin: np.ndarray, *, tol: float = 1e-12, max_iter: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Exact logistic Rasch MLE `p_{s,g} = sigmoid(alpha_s + beta_g)` for complete binary (0/1) matrices.

    Solves the exact same strictly convex objective and iterative all-0/all-1 peeling as
    `calyx/pkg/evo/rasch_synteny.blood::fit_rasch_mle`, exploiting identical row/column marginal buckets
    for O(U^3) exact Schur-complement Newton-Raphson convergence to `< 1e-12` max marginal residual.
    """
    n_s, n_g = obs_bin.shape
    act_s = np.ones(n_s, dtype=bool)
    act_g = np.ones(n_g, dtype=bool)
    fixed_s = np.zeros(n_s, dtype=np.uint8)
    fixed_g = np.zeros(n_g, dtype=np.uint8)

    while True:
        s_idx = np.flatnonzero(act_s)
        g_idx = np.flatnonzero(act_g)
        if len(s_idx) == 0 or len(g_idx) == 0:
            break
        sub = obs_bin[np.ix_(s_idx, g_idx)]
        rs = sub.sum(axis=1)
        m_g = len(g_idx)
        z_s = rs == 0
        o_s = rs == m_g
        if z_s.any() or o_s.any():
            act_s[s_idx[z_s]] = False
            fixed_s[s_idx[z_s]] = 1
            act_s[s_idx[o_s]] = False
            fixed_s[s_idx[o_s]] = 2
            continue
        cs = sub.sum(axis=0)
        m_s = len(s_idx)
        z_g = cs == 0
        o_g = cs == m_s
        if z_g.any() or o_g.any():
            act_g[g_idx[z_g]] = False
            fixed_g[g_idx[z_g]] = 1
            act_g[g_idx[o_g]] = False
            fixed_g[g_idx[o_g]] = 2
            continue
        break

    s_idx = np.flatnonzero(act_s)
    g_idx = np.flatnonzero(act_g)
    alpha = np.zeros(n_s, dtype=np.float64)
    beta = np.zeros(n_g, dtype=np.float64)
    if len(s_idx) == 0 or len(g_idx) == 0:
        return alpha, beta, fixed_s, fixed_g, 0.0, 0

    sub = obs_bin[np.ix_(s_idx, g_idx)]
    r_vals, r_inv, r_cnt = np.unique(sub.sum(axis=1).astype(np.float64), return_inverse=True, return_counts=True)
    c_vals, c_inv, c_cnt = np.unique(sub.sum(axis=0).astype(np.float64), return_inverse=True, return_counts=True)
    rc = r_cnt.astype(np.float64)
    cc = c_cnt.astype(np.float64)
    nr, nc = len(r_vals), len(c_vals)

    a = np.zeros(nr, dtype=np.float64)
    b = np.zeros(nc, dtype=np.float64)
    max_res = 0.0
    n_iter = 0

    def _nll(aa: np.ndarray, bb: np.ndarray) -> float:
        e = aa[:, None] + bb[None, :]
        sp_e = np.where(e > 35.0, e, np.where(e < -35.0, np.exp(e), np.log1p(np.exp(e))))
        return float((rc[:, None] * cc[None, :] * sp_e).sum() - (rc * r_vals * aa).sum() - (cc * c_vals * bb).sum())

    for it in range(max_iter):
        n_iter = it + 1
        eta = a[:, None] + b[None, :]
        P = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        W = P * (1.0 - P)
        ga = P @ cc - r_vals
        gb = P.T @ rc - c_vals
        max_res = max(float(np.max(np.abs(ga))), float(np.max(np.abs(gb))))
        if max_res < tol:
            break

        da = np.maximum(W @ cc, 1e-15)
        db = np.maximum(W.T @ rc, 1e-15)
        if nc <= nr:
            inv_da = 1.0 / da
            Wc = W * cc[None, :]
            S_sym = np.diag(cc * db) - (Wc.T * (rc * inv_da)[None, :]) @ Wc
            S_sym += np.outer(cc, cc) / float(len(g_idx)) + 1e-12 * np.eye(nc)
            rhs_sym = -cc * (gb - W.T @ (rc * inv_da * ga))
            db_step = np.linalg.solve(S_sym, rhs_sym)
            da_step = -(ga + Wc @ db_step) * inv_da
        else:
            inv_db = 1.0 / db
            Wr = W * rc[:, None]
            S_sym = np.diag(rc * da) - (Wr * (cc * inv_db)[None, :]) @ Wr.T
            S_sym += np.outer(rc, rc) / float(len(s_idx)) + 1e-12 * np.eye(nr)
            rhs_sym = -rc * (ga - W @ (cc * inv_db * gb))
            da_step = np.linalg.solve(S_sym, rhs_sym)
            db_step = -(gb + Wr.T @ da_step) * inv_db

        cur_nll = _nll(a, b)
        max_d = max(float(np.max(np.abs(da_step))), float(np.max(np.abs(db_step))))
        step = min(1.0, 5.0 / max_d) if max_d > 0 else 1.0
        for _ in range(25):
            na = a + step * da_step
            nb = b + step * db_step
            if _nll(na, nb) <= cur_nll + 1e-12:
                a, b = na, nb
                break
            step *= 0.5
        bm = float((cc * b).sum() / cc.sum())
        b -= bm
        a += bm

    alpha[s_idx] = a[r_inv]
    beta[g_idx] = b[c_inv]
    return alpha, beta, fixed_s, fixed_g, max_res, n_iter


def _synteny_residualize_and_fdr(
    raw10: np.ndarray,
    pairs: np.ndarray,
    chrom_ids: np.ndarray,
    arm_ids: np.ndarray,
    start_bp: np.ndarray,
    end_bp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of `calyx/pkg/evo/rasch_synteny.blood` cis-distance baseline, residualization, and BH FDR.

    Returns `(z_resid, log_odds_resid, p_resid, q_fdr, synteny_i32, dist_bp_f64_or_nan)`.
    """
    from scipy.special import erfc

    ga = pairs[:, 0]
    gb = pairs[:, 1]
    same_ch = chrom_ids[ga] == chrom_ids[gb]
    same_arm = same_ch & (arm_ids[ga] == arm_ids[gb])
    synteny = np.where(same_arm, 2, np.where(same_ch, 1, 0)).astype(np.int32)

    mid_a = (start_bp[ga] // 2) + (end_bp[ga] // 2) + ((start_bp[ga] & 1) & (end_bp[ga] & 1))
    mid_b = (start_bp[gb] // 2) + (end_bp[gb] // 2) + ((start_bp[gb] & 1) & (end_bp[gb] & 1))
    dist_u64 = np.where(mid_a >= mid_b, mid_a - mid_b, mid_b - mid_a)
    dist_f64 = np.where(same_ch, dist_u64.astype(np.float64), np.nan)

    n_sup = raw10[:, 0]
    z_raw = raw10[:, 4]
    lo_raw = raw10[:, 5]
    p_two = raw10[:, 8]

    # Exact 5 log-spaced genomic windows: <1Mb, <5Mb, <20Mb, <50Mb, >=50Mb
    edges = np.array([1.0e6, 5.0e6, 2.0e7, 5.0e7], dtype=np.float64)
    bins = np.searchsorted(edges, dist_u64.astype(np.float64), side="right")

    valid = n_sup > 0
    cis_mask = valid & (synteny == 2)
    da_mask = valid & (synteny == 1)

    bin_mz = np.zeros(5, dtype=np.float64)
    bin_sd = np.ones(5, dtype=np.float64)
    bin_mlo = np.zeros(5, dtype=np.float64)
    for b in range(5):
        m = cis_mask & (bins == b)
        cnt = int(m.sum())
        if cnt > 0:
            zv = z_raw[m]
            bin_mz[b] = float(zv.mean())
            bin_mlo[b] = float(lo_raw[m].mean())
            if cnt >= 2:
                sd = float(zv.std(ddof=1))
                bin_sd[b] = max(sd, 1.0) if np.isfinite(sd) else 1.0

    da_cnt = int(da_mask.sum())
    if da_cnt > 0:
        da_mz = float(z_raw[da_mask].mean())
        da_mlo = float(lo_raw[da_mask].mean())
        da_sd = max(float(z_raw[da_mask].std(ddof=1)), 1.0) if da_cnt >= 2 else 1.0
    else:
        da_mz, da_mlo, da_sd = 0.0, 0.0, 1.0

    z_resid = z_raw.copy()
    lo_resid = lo_raw.copy()
    p_resid = p_two.copy()

    # SameChromDiffArm
    m1 = synteny == 1
    if m1.any():
        zr = (z_raw[m1] - da_mz) / da_sd
        z_resid[m1] = zr
        lo_resid[m1] = lo_raw[m1] - da_mlo
        p_resid[m1] = np.minimum(1.0, erfc(np.abs(zr) * 0.7071067811865475))

    # SameArmCis
    m2 = synteny == 2
    if m2.any():
        b2 = bins[m2]
        zr = (z_raw[m2] - bin_mz[b2]) / bin_sd[b2]
        z_resid[m2] = zr
        lo_resid[m2] = lo_raw[m2] - bin_mlo[b2]
        p_resid[m2] = np.minimum(1.0, erfc(np.abs(zr) * 0.7071067811865475))

    # Exact Benjamini-Hochberg step-up FDR
    m_tot = len(p_resid)
    if m_tot == 0:
        q_fdr = np.empty(0, dtype=np.float64)
    else:
        order = np.argsort(p_resid, kind="mergesort")
        p_sorted = p_resid[order]
        ranks = np.arange(1, m_tot + 1, dtype=np.float64)
        q_sorted = np.minimum.accumulate((p_sorted * (m_tot / ranks))[::-1])[::-1]
        q_sorted = np.clip(q_sorted, 0.0, 1.0)
        q_fdr = np.empty(m_tot, dtype=np.float64)
        q_fdr[order] = q_sorted

    return z_resid, lo_resid, p_resid, q_fdr, synteny, dist_f64


def _load_calyx_cuda_rasch():
    if not CALYX_CUDA_LIB_PATH.exists():
        return None
    lib = ctypes.CDLL(str(CALYX_CUDA_LIB_PATH))
    lib.calyx_cuda_available.argtypes = []
    lib.calyx_cuda_available.restype = ctypes.c_int32
    if int(lib.calyx_cuda_available()) != 1:
        return None
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    lib.calyx_cuda_rasch_score_pairs.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_uint64,
        c_u32_p,
        ctypes.c_uint64,
        c_f64_p,
    ]
    lib.calyx_cuda_rasch_score_pairs.restype = ctypes.c_int32
    return lib


def _score_rasch_cuda(
    cuda_lib: ctypes.CDLL,
    obs_bin: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    fixed_s: np.ndarray,
    fixed_g: np.ndarray,
    pairs: np.ndarray,
    *,
    dp_threshold: int = 64,
    batch_pairs: int = 500_000,
) -> np.ndarray:
    """Invoke Calyx's native fp64 CUDA kernel `calyx_cuda_rasch_score_pairs` on active genes only."""
    n_s, n_g = obs_bin.shape
    # Compact to only genes referenced in `pairs` so VRAM footprint stays minimal (< 1.5 GB even for TCGA)
    used_g, inv_g = np.unique(pairs.reshape(-1), return_inverse=True)
    pairs_compact = inv_g.astype(np.uint32).reshape(-1, 2)
    n_gc = len(used_g)

    stride = ((n_s + 3) // 4) * 4
    obs_u = obs_bin[:, used_g]
    P_u = 1.0 / (1.0 + np.exp(-np.clip(alpha[:, None] + beta[used_g][None, :], -40.0, 40.0)))
    fixed_u = (fixed_s[:, None] != 0) | (fixed_g[used_g][None, :] != 0)
    P_u = np.where(fixed_u, obs_u.astype(np.float64), P_u)

    probs = np.zeros((n_gc, stride), dtype=np.float64)
    vals = np.zeros((n_gc, stride), dtype=np.float64)
    masks = np.zeros((n_gc, stride), dtype=np.float64)
    probs[:, :n_s] = P_u.T
    vals[:, :n_s] = obs_u.T.astype(np.float64)
    masks[:, :n_s] = 1.0

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    n_p = pairs_compact.shape[0]
    out_all = np.empty((n_p, 10), dtype=np.float64)

    for s in range(0, n_p, batch_pairs):
        e = min(s + batch_pairs, n_p)
        p_blk = np.ascontiguousarray(pairs_compact[s:e], dtype=np.uint32)
        out_blk = np.empty((e - s, 10), dtype=np.float64)
        rc = int(
            cuda_lib.calyx_cuda_rasch_score_pairs(
                n_s,
                stride,
                n_gc,
                probs.ctypes.data_as(c_f64_p),
                vals.ctypes.data_as(c_f64_p),
                masks.ctypes.data_as(c_f64_p),
                e - s,
                p_blk.reshape(-1).ctypes.data_as(c_u32_p),
                int(dp_threshold),
                out_blk.ctypes.data_as(c_f64_p),
            )
        )
        if rc != 0:
            raise RuntimeError(f"calyx_cuda_rasch_score_pairs failed with rc={rc}")
        out_all[s:e] = out_blk

    return out_all


def build_evo_rasch(pair_universe: pl.DataFrame) -> Path:
    """Compute `data/corpus/evo_rasch.parquet` strictly on training cohorts (zero `msk_impact`/`metabric`)."""
    t0 = time.perf_counter()
    cuda_lib = _load_calyx_cuda_rasch()
    print(f"[evo_rasch] Starting Rasch + synteny build across {len(RASCH_TRAINING_COHORTS)} cohorts (cuda={cuda_lib is not None})...", flush=True)

    # Hard leakage assertion on cohort manifest before reading any data
    for _sp, cdir, _fn, cid, _rf in RASCH_TRAINING_COHORTS:
        assert cdir not in FORBIDDEN_RASCH_COHORTS, f"LEAKAGE VIOLATION: {cdir} forbidden in evo_rasch!"
        assert cid not in FORBIDDEN_RASCH_COHORTS, f"LEAKAGE VIOLATION: {cid} forbidden in evo_rasch!"
        assert "msk_impact" not in cid and "metabric" not in cid

    # Runtime self-verification: certify < 1e-11 parity between grouped MLE + CUDA scorer + synteny
    # and direct `calyx.rasch_fit_and_score` on `jeffares2015_spom/lof.npz`!
    if cuda_lib is not None:
        jp = EVO_DIR / "jeffares2015_spom"
        Mj = (sp.load_npz(jp / "lof.npz").toarray() > 0).astype(np.int8)
        jgdf = pl.read_parquet(jp / "genes.parquet")
        jgenes = [str(g) for g in jgdf["gene"].to_list()]
        jch, jar, jsb, jeb = _load_genomic_loci("spom", jgenes, jgdf)
        act_jg = np.flatnonzero((Mj.sum(0) > 0) & (Mj.sum(0) < Mj.shape[0]))
        rng = np.random.default_rng(17)
        jpairs = np.column_stack([rng.choice(act_jg, 500), rng.choice(act_jg, 500)]).astype(np.uint32)
        ref = calyx.rasch_fit_and_score(Mj, jch, jar, jsb, jeb, jpairs, dp_threshold=64)
        aj, bj, fsj, fgj, _, _ = _fit_rasch_mle_grouped(Mj)
        raw10 = _score_rasch_cuda(cuda_lib, Mj, aj, bj, fsj, fgj, jpairs, dp_threshold=64)
        zr, lor, pr, qf, syn, _ = _synteny_residualize_and_fdr(raw10, jpairs, jch, jar, jsb, jeb)
        max_raw_err = float(np.max(np.abs(raw10[:, :9] - ref.raw[:, :9])))
        max_res_err = max(
            float(np.max(np.abs(zr - ref.z_residualized))),
            float(np.max(np.abs(lor - ref.log_odds_residualized))),
            float(np.max(np.abs(pr - ref.p_residualized))),
            float(np.max(np.abs(qf - ref.q_fdr))),
        )
        assert np.array_equal(syn, ref.synteny), "Synteny classification mismatch vs calyx.rasch_fit_and_score"
        assert max_raw_err < 1e-11 and max_res_err < 1e-10, f"Rasch parity failed: raw={max_raw_err}, res={max_res_err}"
        print(f"[evo_rasch] Parity verified vs calyx.rasch_fit_and_score: max_raw_err={max_raw_err:.2e}, max_res_err={max_res_err:.2e}", flush=True)

    sp_pairs_cache: dict[str, tuple[list[str], list[str]]] = {}
    for sp_n in ("human", "scer", "cele", "spom"):
        sub = pair_universe.filter(pl.col("species") == sp_n).select("gene_a", "gene_b")
        sp_pairs_cache[sp_n] = (sub["gene_a"].to_list(), sub["gene_b"].to_list())

    tables: list[pa.Table] = []

    for sp_n, cohort_dir, matrix_fn, cohort_id, row_filter_col in RASCH_TRAINING_COHORTS:
        assert cohort_dir not in FORBIDDEN_RASCH_COHORTS
        tc = time.perf_counter()
        cpath = EVO_DIR / cohort_dir
        gdf = pl.read_parquet(cpath / "genes.parquet")
        g_col = "gene" if "gene" in gdf.columns else gdf.columns[0]
        c_genes = [str(g) for g in gdf[g_col].to_list()]
        g2i = {g: i for i, g in enumerate(c_genes)}

        M_sp = sp.load_npz(cpath / matrix_fn)
        obs = (M_sp.toarray() > 0).astype(np.int8)
        if row_filter_col is not None:
            udf = pl.read_parquet(cpath / "units.parquet")
            keep_rows = np.array([str(v) in ("1", "True", "true", "yes") for v in udf[row_filter_col].to_list()], dtype=bool)
            obs = np.ascontiguousarray(obs[keep_rows])

        n_s, n_g = obs.shape
        col_sums = obs.sum(axis=0)
        act_gene = (col_sums > 0) & (col_sums < n_s)

        chrom_ids, arm_ids, start_bp, end_bp = _load_genomic_loci(sp_n, c_genes, gdf)

        # Map canonical universe pairs where both genes exist in cohort and are active (testable)
        u_ga, u_gb = sp_pairs_cache[sp_n]
        ia_l: list[int] = []
        ib_l: list[int] = []
        out_ga: list[str] = []
        out_gb: list[str] = []
        for ga, gb in zip(u_ga, u_gb):
            ia = g2i.get(ga)
            ib = g2i.get(gb)
            if ia is not None and ib is not None and act_gene[ia] and act_gene[ib]:
                ia_l.append(ia)
                ib_l.append(ib)
                out_ga.append(ga)
                out_gb.append(gb)

        n_p = len(ia_l)
        if n_p == 0:
            print(f"[evo_rasch] {cohort_id}: 0 active pairs, skipping", flush=True)
            continue
        pairs_u32 = np.column_stack([np.asarray(ia_l, dtype=np.uint32), np.asarray(ib_l, dtype=np.uint32)])

        n_act_s = int(((obs.sum(axis=1) > 0) & (obs.sum(axis=1) < n_g)).sum())
        if n_act_s <= 200 or cuda_lib is None:
            # Direct native Blood `calyx.rasch_fit_and_score`
            res = calyx.rasch_fit_and_score(obs, chrom_ids, arm_ids, start_bp, end_bp, pairs_u32, dp_threshold=64)
            n_sup = res.n_support
            obs_ab = res.obs_ab
            mu_ab = res.mu_ab
            var_ab = res.var_ab
            z_raw = res.z_score
            lo_raw = res.log_odds
            p_dep = res.p_depletion
            p_enr = res.p_enrichment
            p_two = res.p_two_sided
            z_res = res.z_residualized
            lo_res = res.log_odds_residualized
            p_res = res.p_residualized
            q_fdr = res.q_fdr
            syn = res.synteny
            ga_u, gb_u = pairs_u32[:, 0], pairs_u32[:, 1]
            same_ch = chrom_ids[ga_u] == chrom_ids[gb_u]
            mid_a = (start_bp[ga_u] // 2) + (end_bp[ga_u] // 2) + ((start_bp[ga_u] & 1) & (end_bp[ga_u] & 1))
            mid_b = (start_bp[gb_u] // 2) + (end_bp[gb_u] // 2) + ((start_bp[gb_u] & 1) & (end_bp[gb_u] & 1))
            dist_f64 = np.where(same_ch, np.where(mid_a >= mid_b, mid_a - mid_b, mid_b - mid_a).astype(np.float64), np.nan)
            fit_res = res.max_marginal_residual
            fit_it = res.n_iter
            backend = "calyx_cpu"
        else:
            alpha, beta, fs, fg, fit_res, fit_it = _fit_rasch_mle_grouped(obs)
            raw10 = _score_rasch_cuda(cuda_lib, obs, alpha, beta, fs, fg, pairs_u32, dp_threshold=64)
            z_res, lo_res, p_res, q_fdr, syn, dist_f64 = _synteny_residualize_and_fdr(
                raw10, pairs_u32, chrom_ids, arm_ids, start_bp, end_bp
            )
            n_sup = raw10[:, 0]
            obs_ab = raw10[:, 1]
            mu_ab = raw10[:, 2]
            var_ab = raw10[:, 3]
            z_raw = raw10[:, 4]
            lo_raw = raw10[:, 5]
            p_dep = raw10[:, 6]
            p_enr = raw10[:, 7]
            p_two = raw10[:, 8]
            backend = "calyx_cuda"

        dt = time.perf_counter() - tc
        cis_frac = float((syn == 2).mean())
        print(
            f"[evo_rasch] {cohort_id:28s} ({sp_n:5s}, {n_s:4d}x{n_g:5d}, {backend:10s}): "
            f"{n_p:7,d} pairs in {dt:5.1f}s | iter={fit_it:2d} res={fit_res:.1e} | "
            f"cis={cis_frac:.2%} z_res(med={np.nanmedian(z_res):+.3f}, sd={np.nanstd(z_res):.3f}) "
            f"p_dep<0.01={(p_dep < 0.01).mean():.3%}",
            flush=True,
        )

        # Convert genomic_dist_bp to nullable Int64 (Arrow NULL for Trans pairs)
        dist_mask = ~np.isfinite(dist_f64)
        dist_i64 = np.where(dist_mask, 0, np.round(np.where(dist_mask, 0.0, dist_f64))).astype(np.int64)

        tbl = pa.table(
            {
                "species": pa.array([sp_n] * n_p, type=pa.string()),
                "cohort_id": pa.array([cohort_id] * n_p, type=pa.string()),
                "gene_a": pa.array(out_ga, type=pa.string()),
                "gene_b": pa.array(out_gb, type=pa.string()),
                "n_support": pa.array(np.round(n_sup).astype(np.int32), type=pa.int32()),
                "obs_ab": pa.array(np.round(obs_ab).astype(np.int32), type=pa.int32()),
                "mu_ab": _pa_float_array(mu_ab, dtype=pa.float32()),
                "var_ab": _pa_float_array(var_ab, dtype=pa.float32()),
                "z_raw": _pa_float_array(z_raw, dtype=pa.float32()),
                "log_odds_raw": _pa_float_array(lo_raw, dtype=pa.float32()),
                "p_depletion": _pa_float_array(p_dep, dtype=pa.float64()),
                "p_enrichment": _pa_float_array(p_enr, dtype=pa.float64()),
                "p_two_sided": _pa_float_array(p_two, dtype=pa.float64()),
                "z_resid": _pa_float_array(z_res, dtype=pa.float32()),
                "log_odds_resid": _pa_float_array(lo_res, dtype=pa.float32()),
                "p_resid": _pa_float_array(p_res, dtype=pa.float64()),
                "q_fdr": _pa_float_array(q_fdr, dtype=pa.float64()),
                "synteny": pa.array(syn.astype(np.int8), type=pa.int8()),
                "genomic_dist_bp": pa.array(dist_i64, mask=dist_mask, type=pa.int64()),
            }
        )
        tables.append(tbl)

    full_tbl = pa.concat_tables(tables)
    # Final leakage verification before writing
    cohorts_written = set(full_tbl["cohort_id"].unique().to_pylist())
    for c_name in cohorts_written:
        assert c_name not in FORBIDDEN_RASCH_COHORTS and "msk_impact" not in c_name and "metabric" not in c_name

    out_path = CORPUS_DIR / "evo_rasch.parquet"
    _atomic_write_parquet(full_tbl, out_path)
    audit = _verify_no_nan_or_inf(out_path)
    print(f"[evo_rasch] Wrote {out_path} ({audit['n_rows']:,} rows, {len(cohorts_written)} cohorts, ZERO msk_impact/metabric) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# 3. Pagel 4-State Phylogenetic CTMC (`evo_pagel.parquet`)
# ---------------------------------------------------------------------------

_PAGEL_NWK: str = ""
_PAGEL_PRES: np.ndarray | None = None
_PAGEL_MAX_ITER: int = 12


def _pagel_worker(pair_chunk: np.ndarray) -> np.ndarray:
    pres = _PAGEL_PRES
    assert pres is not None
    sa = np.ascontiguousarray(pres[:, pair_chunk[:, 0]].T, dtype=np.int8)
    sb = np.ascontiguousarray(pres[:, pair_chunk[:, 1]].T, dtype=np.int8)
    return calyx.pagel_ctmc_batch(_PAGEL_NWK, sa, sb, max_iter=_PAGEL_MAX_ITER).raw


def _load_pagel_clade(clade_name: str) -> tuple[str, np.ndarray, list[str], list[str | None], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load exact phylogeny Newick (normalized by root age), 3-state leaf matrix `(-1=pre-MRCA, 0=lost, 1=present)`,
    per-gene `og` IDs (for shared-OG paralog filtering), and Euler-tour MRCA subtree metadata.

    Returns `(newick, pres_i8, genes, og_ids, mrca_node, tin, tout, leaf_tin)` where:
    - `pres_i8` has shape `(n_leaves, n_genes)` with `-1` strictly outside `descendants(mrca[g])`,
      `1` for `(atrisk & ~loss)` inside `descendants(mrca[g])`, and `0` for true post-MRCA loss inside `descendants(mrca[g])`.
    """
    p = EVO_DIR / clade_name
    if not ((p / "loss.npz").exists() and (p / "atrisk.npz").exists()):
        raise FileNotFoundError(f"{clade_name} missing loss.npz / atrisk.npz")

    gdf = pl.read_parquet(p / "genes.parquet")
    g_col = "gene" if "gene" in gdf.columns else gdf.columns[0]
    genes = [str(g) for g in gdf[g_col].to_list()]
    if "og" in gdf.columns:
        og_ids: list[str | None] = [str(v) if (v is not None and str(v) != "") else None for v in gdf["og"].to_list()]
    else:
        og_ids = [None] * len(genes)

    if (p / "tree.parquet").exists():
        tr = pl.read_parquet(p / "tree.parquet")
        nodes = tr["node"].to_list()
        parents = tr["parent"].to_list()
        lengths = tr["length"].to_list()
        tax2node = {int(t): int(n) for n, t in zip(nodes, tr["taxid"].to_list())}
        root_age = max(float(tr["age"].max()), 1e-6)
        nonroot = [n for n, pa_n in zip(nodes, parents) if pa_n >= 0]
        n2u = {n: i for i, n in enumerate(nonroot)}
    else:
        u = pl.read_parquet(p / "units.parquet")
        nodes = list(range(u.height))
        parents = u["parent"].to_list()
        lengths = u["length_myr"].to_list()
        tax2node = {}
        root_age = max(float(u["age_myr"].max()), 1e-6)
        n2u = {n: n for n in nodes}

    n_nodes = len(nodes)
    children: dict[int, list[int]] = {}
    root = -1
    for n, pa_n in zip(nodes, parents):
        if pa_n < 0:
            root = n
        else:
            children.setdefault(pa_n, []).append(n)
    len_map = {n: max(float(l), 0.0) / root_age for n, l in zip(nodes, lengths)}

    leaf_order: list[int] = []
    sys.setrecursionlimit(max(sys.getrecursionlimit(), n_nodes + 5000))

    def _rec(u_node: int) -> str:
        chs = children.get(u_node, [])
        if not chs:
            leaf_order.append(u_node)
            return f"L{u_node}:{len_map[u_node]:.6g}"
        inner = ",".join(_rec(c) for c in chs)
        return f"({inner});" if u_node == root else f"({inner}):{len_map[u_node]:.6g}"

    newick = _rec(root)
    leaf_u = [n2u[n] for n in leaf_order]

    # Recover true uncensored leaf presence = (atrisk & ~loss) on matched tree leaves (NEVER raw absent.npz!)
    L_l = sp.load_npz(p / "loss.npz")[leaf_u].toarray() > 0
    AR_l = sp.load_npz(p / "atrisk.npz")[leaf_u].toarray() > 0
    raw_pres = AR_l & (~L_l)

    # Compute Euler tour [tin, tout) and node depths for exact O(1) subtree membership & LCA
    tin = np.zeros(n_nodes, dtype=np.int32)
    tout = np.zeros(n_nodes, dtype=np.int32)
    depth = np.zeros(n_nodes, dtype=np.int32)
    par_arr = np.asarray(parents, dtype=np.int32)
    timer = 0
    estk: list[tuple[int, int]] = [(root, 0)]
    while estk:
        u_n, st = estk.pop()
        if st == 0:
            tin[u_n] = timer
            timer += 1
            estk.append((u_n, 1))
            for c in reversed(children.get(u_n, [])):
                depth[c] = depth[u_n] + 1
                estk.append((c, 0))
        else:
            tout[u_n] = timer

    leaf_tin = np.asarray([tin[v] for v in leaf_order], dtype=np.int32)
    n_l, n_g = raw_pres.shape

    def _lca(u_n: int, v_n: int) -> int:
        while depth[u_n] > depth[v_n]:
            u_n = int(par_arr[u_n])
        while depth[v_n] > depth[u_n]:
            v_n = int(par_arr[v_n])
        while u_n != v_n:
            u_n = int(par_arr[u_n])
            v_n = int(par_arr[v_n])
        return u_n

    # Determine exact MRCA node per gene (from `dollo_mrca` taxid when present, else exact LCA of present leaves)
    dollo_col = gdf["dollo_mrca"].to_list() if "dollo_mrca" in gdf.columns else None
    mrca_node = np.full(n_g, -1, dtype=np.int32)
    pres_i8 = np.full((n_l, n_g), -1, dtype=np.int8)

    for gi in range(n_g):
        m_n = -1
        if dollo_col is not None and dollo_col[gi] is not None:
            m_n = tax2node.get(int(dollo_col[gi]), -1)
        if m_n < 0:
            p_idx = np.flatnonzero(raw_pres[:, gi])
            if len(p_idx) == 0:
                continue
            cur = leaf_order[int(p_idx[0])]
            for li in p_idx[1:]:
                cur = _lca(cur, leaf_order[int(li)])
                if cur == root:
                    break
            m_n = cur
        mrca_node[gi] = m_n
        in_sub = (leaf_tin >= tin[m_n]) & (leaf_tin < tout[m_n])
        # Strictly encode pre-MRCA leaves as -1 (None/unobserved), post-MRCA present as 1, post-MRCA lost as 0.
        pres_i8[in_sub, gi] = np.where(raw_pres[in_sub, gi], 1, 0).astype(np.int8)

    return newick, pres_i8, genes, og_ids, mrca_node, tin, tout, leaf_tin


def _verify_pagel_monomorphic_invariance() -> None:
    """Certify on 100 monomorphic pairs that `calyx.pagel_ctmc_batch` returns exact LRT=0, log_ratio=0."""
    nwk, pres, _genes, _og, _mrca, _tin, _tout, _ltin = _load_pagel_clade("loss_human_ensembl")
    n_pos = (pres == 1).sum(axis=0)
    n_neg = (pres == 0).sum(axis=0)
    mono = np.flatnonzero((n_pos == 0) | (n_neg == 0))
    poly = np.flatnonzero((n_pos > 0) & (n_neg > 0))
    assert len(mono) > 0 and len(poly) > 0
    rng = np.random.default_rng(0)
    ma = rng.choice(mono, size=100)
    mb = rng.choice(poly, size=100)
    res = calyx.pagel_ctmc_batch(
        nwk,
        np.ascontiguousarray(pres[:, ma].T, dtype=np.int8),
        np.ascontiguousarray(pres[:, mb].T, dtype=np.int8),
        max_iter=12,
    )
    assert float(np.max(np.abs(res.lrt))) == 0.0
    assert float(np.max(np.abs(res.s_pagel))) == 0.0
    assert float(np.max(np.abs(res.log_ratio_b_given_a))) == 0.0
    assert float(np.max(np.abs(res.log_ratio_a_given_b))) == 0.0
    assert float(np.min(res.p_value)) == 1.0
    assert (pres == -1).any(), "Expected pre-MRCA leaves to be encoded as -1!"
    print(
        f"[evo_pagel] Verified 100 monomorphic pairs (max|LRT|=0.0, max|log_ratio|=0.0, min(p)=1.0) "
        f"and pre-MRCA -1 censoring ({(pres == -1).mean():.2%} leaves)",
        flush=True,
    )


def build_evo_pagel(
    pair_universe: pl.DataFrame,
    *,
    profile: str = "compact",
    clades_override: list[tuple[str, str]] | None = None,
    max_iter: int = 12,
    workers: int = 1,
    scer_max_sga_cap: int = 0,
    min_loss_leaves: int = 1,
    min_shared_leaves: int = 10,
) -> Path:
    """Compute per-clade `data/corpus/evo_pagel.parquet` via `calyx.pagel_ctmc_batch`."""
    t0 = time.perf_counter()
    clades = tuple(clades_override) if clades_override else PAGEL_CLADE_PROFILES[profile]
    print(
        f"[evo_pagel] Building Pagel 4-state CTMC across {len(clades)} clades "
        f"(profile={profile}, max_iter={max_iter}, workers={workers}, "
        f"min_loss_leaves={min_loss_leaves}, min_shared_leaves={min_shared_leaves})...",
        flush=True,
    )
    _verify_pagel_monomorphic_invariance()

    parts_dir = CORPUS_DIR / "_evo_pagel_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []

    global _PAGEL_NWK, _PAGEL_PRES, _PAGEL_MAX_ITER

    for sp_n, clade_name in clades:
        part_path = parts_dir / f"{clade_name}.parquet"
        if part_path.exists() and part_path.stat().st_size > 0:
            print(f"[evo_pagel] Reusing existing checkpoint {part_path.name}", flush=True)
            part_paths.append(part_path)
            continue

        tc = time.perf_counter()
        nwk, pres, c_genes, og_ids, mrca_node, tin, tout, leaf_tin = _load_pagel_clade(clade_name)
        n_l, n_g = pres.shape
        g2i = {g: i for i, g in enumerate(c_genes)}

        # Map non-null OG strings to compact int32 IDs (-1 for missing/unresolved OG) for vectorized C4a check
        og_vocab: dict[str, int] = {}
        og_int = np.full(n_g, -1, dtype=np.int32)
        for gi, ov in enumerate(og_ids):
            if ov is not None:
                oid = og_vocab.get(ov)
                if oid is None:
                    oid = len(og_vocab)
                    og_vocab[ov] = oid
                og_int[gi] = oid

        # Precompute exact (n_pres, n_loss) for every (unique_mrca_subtree, gene) so shared-subtree
        # polymorphism & shared-leaf counts are O(1) vectorized for all pairs!
        uniq_mrca = np.unique(mrca_node[mrca_node >= 0])
        mrca_to_uid = np.full(len(tin), -1, dtype=np.int32)
        mrca_to_uid[uniq_mrca] = np.arange(len(uniq_mrca), dtype=np.int32)
        n_um = len(uniq_mrca)
        sub_leaf_cnt = np.zeros(n_um, dtype=np.int32)
        sub_pres_cnt = np.zeros((n_um, n_g), dtype=np.int32)
        sub_loss_cnt = np.zeros((n_um, n_g), dtype=np.int32)
        for uid, mn in enumerate(uniq_mrca.tolist()):
            in_m = (leaf_tin >= tin[mn]) & (leaf_tin < tout[mn])
            sub_leaf_cnt[uid] = int(in_m.sum())
            sub_p = pres[in_m]
            sub_pres_cnt[uid] = (sub_p == 1).sum(axis=0)
            sub_loss_cnt[uid] = (sub_p == 0).sum(axis=0)

        sub = pair_universe.filter(pl.col("species") == sp_n)
        if sp_n == "scer" and scer_max_sga_cap > 0 and "is_paralog" in sub.columns:
            keep_priority = sub.filter(
                pl.col("is_paralog") | pl.col("in_ppi") | pl.col("in_complex") | (pl.col("pair_split") != "train")
            )
            rem = sub.filter(
                (~pl.col("is_paralog")) & (~pl.col("in_ppi")) & (~pl.col("in_complex")) & (pl.col("pair_split") == "train")
            )
            if rem.height > scer_max_sga_cap:
                rem = rem.sample(n=scer_max_sga_cap, seed=42)
            sub = pl.concat([keep_priority, rem]).unique(subset=["gene_a", "gene_b"])

        ga_all = sub["gene_a"].to_list()
        gb_all = sub["gene_b"].to_list()
        ia_raw = np.fromiter((g2i.get(g, -1) for g in ga_all), dtype=np.int32, count=len(ga_all))
        ib_raw = np.fromiter((g2i.get(g, -1) for g in gb_all), dtype=np.int32, count=len(gb_all))
        in_clade = (ia_raw >= 0) & (ib_raw >= 0)
        cand_idx = np.flatnonzero(in_clade)
        ia_c = ia_raw[cand_idx]
        ib_c = ib_raw[cand_idx]

        # C4a: strictly skip pairs sharing the same pre-duplication orthogroup `og` in this clade
        shared_og = (og_int[ia_c] >= 0) & (og_int[ia_c] == og_int[ib_c])
        n_skipped_og = int(shared_og.sum())

        # C4b: compute exact intersection of MRCA descendant subtrees (laminar family: smaller subtree or empty)
        ma = mrca_node[ia_c]
        mb = mrca_node[ib_c]
        valid_m = (~shared_og) & (ma >= 0) & (mb >= 0)
        tin_a, tout_a = tin[np.maximum(ma, 0)], tout[np.maximum(ma, 0)]
        tin_b, tout_b = tin[np.maximum(mb, 0)], tout[np.maximum(mb, 0)]
        b_in_a = (tin_a <= tin_b) & (tin_b < tout_a)
        a_in_b = (tin_b <= tin_a) & (tin_a < tout_b)
        has_inter = valid_m & (b_in_a | a_in_b)
        inter_node = np.where(b_in_a, mb, ma)
        inter_uid = np.where(has_inter, mrca_to_uid[np.maximum(inter_node, 0)], 0)

        n_shared = np.where(has_inter, sub_leaf_cnt[inter_uid], 0)
        la_shared = np.where(has_inter, sub_loss_cnt[inter_uid, ia_c], 0)
        pa_shared = np.where(has_inter, sub_pres_cnt[inter_uid, ia_c], 0)
        lb_shared = np.where(has_inter, sub_loss_cnt[inter_uid, ib_c], 0)
        pb_shared = np.where(has_inter, sub_pres_cnt[inter_uid, ib_c], 0)

        keep_mask = (
            has_inter
            & (n_shared >= min_shared_leaves)
            & (la_shared >= min_loss_leaves)
            & (pa_shared >= min_loss_leaves)
            & (lb_shared >= min_loss_leaves)
            & (pb_shared >= min_loss_leaves)
        )
        keep_pos = np.flatnonzero(keep_mask)
        ia_arr = ia_c[keep_pos]
        ib_arr = ib_c[keep_pos]
        n_loss_a = la_shared[keep_pos].astype(np.int32)
        n_loss_b = lb_shared[keep_pos].astype(np.int32)
        orig_pos = cand_idx[keep_pos]
        out_ga = [ga_all[i] for i in orig_pos.tolist()]
        out_gb = [gb_all[i] for i in orig_pos.tolist()]

        n_p = len(ia_arr)
        pre_mrca_pct = float((pres == -1).mean())
        print(
            f"[evo_pagel] {clade_name:30s} ({sp_n:5s}, L={n_l:4d}, G={n_g:5d}, pre_mrca={pre_mrca_pct:.1%}, "
            f"skipped_shared_og={n_skipped_og:,}): {n_p:,} informative pairs",
            flush=True,
        )
        if n_p == 0:
            continue

        pair_arr = np.column_stack([ia_arr, ib_arr])
        if workers <= 1:
            # Native 48-thread Blood `PoolTasks` inside `calyx.pagel_ctmc_batch` (zero oversubscription)
            chunk_sz = 32_768
            blocks: list[np.ndarray] = []
            for s in range(0, n_p, chunk_sz):
                e = min(s + chunk_sz, n_p)
                sa = np.ascontiguousarray(pres[:, pair_arr[s:e, 0]].T, dtype=np.int8)
                sb = np.ascontiguousarray(pres[:, pair_arr[s:e, 1]].T, dtype=np.int8)
                blocks.append(calyx.pagel_ctmc_batch(nwk, sa, sb, max_iter=max_iter).raw)
            raw = np.vstack(blocks)
        else:
            chunk_sz = max(64, min(2048, n_p // (workers * 8) + 1))
            chunks = [pair_arr[s : s + chunk_sz] for s in range(0, n_p, chunk_sz)]
            _PAGEL_NWK = nwk
            _PAGEL_PRES = pres
            _PAGEL_MAX_ITER = max_iter
            with ProcessPoolExecutor(max_workers=workers) as ex:
                blocks = list(ex.map(_pagel_worker, chunks))
            _PAGEL_PRES = None
            raw = np.vstack(blocks)
        dt = time.perf_counter() - tc

        print(
            f"[evo_pagel] {clade_name:30s} done in {dt:6.1f}s ({n_p / max(dt, 1e-3):7.1f} pairs/s) | "
            f"lrt med={np.nanmedian(raw[:, 2]):.3f} p<0.05={(raw[:, 3] < 0.05).mean():.2%} | "
            f"s_pagel med={np.nanmedian(raw[:, 6]):+.3f} sd={np.nanstd(raw[:, 6]):.3f}",
            flush=True,
        )

        tbl = pa.table(
            {
                "species": pa.array([sp_n] * n_p, type=pa.string()),
                "clade_id": pa.array([clade_name] * n_p, type=pa.string()),
                "gene_a": pa.array(out_ga, type=pa.string()),
                "gene_b": pa.array(out_gb, type=pa.string()),
                "ll_indep": _pa_float_array(raw[:, 0], dtype=pa.float64()),
                "ll_dep": _pa_float_array(raw[:, 1], dtype=pa.float64()),
                "lrt": _pa_float_array(raw[:, 2], dtype=pa.float32()),
                "p_value": _pa_float_array(raw[:, 3], dtype=pa.float64()),
                "log_ratio_b_given_a": _pa_float_array(raw[:, 4], dtype=pa.float32()),
                "log_ratio_a_given_b": _pa_float_array(raw[:, 5], dtype=pa.float32()),
                "s_pagel": _pa_float_array(raw[:, 6], dtype=pa.float32()),
                "n_tips_both_observed": pa.array(np.round(raw[:, 7]).astype(np.int32), type=pa.int32()),
                "expected_avoided_double_loss": _pa_float_array(raw[:, 8], dtype=pa.float32()),
                "expected_coloss": _pa_float_array(raw[:, 9], dtype=pa.float32()),
                "expected_loss_a": _pa_float_array(raw[:, 10], dtype=pa.float32()),
                "expected_loss_b": _pa_float_array(raw[:, 11], dtype=pa.float32()),
                "n_loss_leaves_a": pa.array(n_loss_a, type=pa.int32()),
                "n_loss_leaves_b": pa.array(n_loss_b, type=pa.int32()),
            }
        )
        _atomic_write_parquet(tbl, part_path)
        part_paths.append(part_path)

    # Include any previously checkpointed clades in `_evo_pagel_parts` so `--clades` appends cleanly
    all_part_map: dict[str, Path] = {p.stem: p for p in sorted(parts_dir.glob("*.parquet"))}
    for pp in part_paths:
        all_part_map[pp.stem] = pp
    ordered_parts = [all_part_map[k] for k in sorted(all_part_map)]
    full_tbl = pa.concat_tables([pq.read_table(pp) for pp in ordered_parts])
    out_path = CORPUS_DIR / "evo_pagel.parquet"
    _atomic_write_parquet(full_tbl, out_path)
    audit = _verify_no_nan_or_inf(out_path)
    print(f"[evo_pagel] Wrote {out_path} ({audit['n_rows']:,} rows across {len(ordered_parts)} clades) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Calyx per-clade / per-cohort evolutionary epistasis corpus tables.")
    ap.add_argument("--only", choices=("all", "omega", "rasch", "pagel"), default="all")
    ap.add_argument("--workers", type=int, default=80, help="CPU workers for omega (single-threaded per pair).")
    ap.add_argument(
        "--pagel-workers",
        type=int,
        default=1,
        help="Python processes for Pagel (default 1: uses native 48-thread PoolTasks inside libcalyx.so without oversubscription).",
    )
    ap.add_argument("--pagel-profile", choices=tuple(PAGEL_CLADE_PROFILES.keys()), default="compact")
    ap.add_argument(
        "--clades",
        "--pagel-clades",
        dest="pagel_clades",
        type=str,
        default="",
        help="Optional comma-separated species:clade_name overrides (appends to existing checkpoints cleanly).",
    )
    ap.add_argument("--pagel-max-iter", type=int, default=12)
    ap.add_argument("--pagel-min-loss-leaves", type=int, default=1)
    ap.add_argument("--pagel-include-cross", action="store_true", help="Include cross-split pairs in Pagel (default: exclude cross).")
    ap.add_argument("--pagel-scer-sga-cap", type=int, default=0, help="Optional cap on train-only scer SGA pairs (0 = no cap).")
    args = ap.parse_args()

    if args.only in ("all", "omega", "rasch"):
        pu_full = load_pair_universe(exclude_cross=False)
        print(f"[evo_calyx] Loaded full pair universe: {pu_full.height:,} pairs across {pu_full['species'].n_unique()} species", flush=True)
        if args.only in ("all", "omega"):
            build_evo_omega(pu_full, workers=args.workers)
        if args.only in ("all", "rasch"):
            build_evo_rasch(pu_full)

    if args.only in ("all", "pagel"):
        pu_pagel = load_pair_universe(exclude_cross=not args.pagel_include_cross)
        print(f"[evo_calyx] Loaded Pagel pair universe (exclude_cross={not args.pagel_include_cross}): {pu_pagel.height:,} pairs", flush=True)
        clades_ov: list[tuple[str, str]] | None = None
        if args.pagel_clades.strip():
            clades_ov = []
            for tok in args.pagel_clades.split(","):
                sp_n, cn = tok.strip().split(":", 1)
                clades_ov.append((sp_n.strip(), cn.strip()))
        build_evo_pagel(
            pu_pagel,
            profile=args.pagel_profile,
            clades_override=clades_ov,
            max_iter=args.pagel_max_iter,
            workers=args.pagel_workers,
            scer_max_sga_cap=args.pagel_scer_sga_cap,
            min_loss_leaves=args.pagel_min_loss_leaves,
        )


if __name__ == "__main__":
    main()
