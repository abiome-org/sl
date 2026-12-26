"""Build unlabeled PLM geometric / co-variation pair features and cross-species ortholog perturbation projections.

Outputs under ``data/corpus/``:
1. ``biophys_plm_geom.parquet`` — Pairwise ESMC-6B & SaProt-1B neighborhood geometry scalars,
   Y1000 growth co-variation (scer), native untreated co-expression correlation, and sequence
   homology isolation / WGD flags over all canonical pairs in ``pair_universe.parquet``.
2. ``pert_pair_ortho.parquet`` — Direction-preserving cross-species ortholog projections of
   ``pert_pair_surfaces.parquet`` onto ``pair_universe.parquet``.

Anti-leakage contract:
- Zero SL labels or GO/text embeddings ever enter table construction.
- Gene splits from `genes.parquet` are used strictly as an orthology firewall: an orthology edge
  is retained iff both endpoints have the same non-null SLB split in {train, val, test}.
- Raw PLM embedding vectors are never written to disk; only orthogroup-safe pairwise scalars.
- Unobserved values emit strict Arrow NULL bitmaps (0 NaN, 0 Inf).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sparse

from principia.corpus_build import ALL_SPECIES, CORPUS_DIR, DATA_DIR

PLM_TOP_K = 16
MAX_ORTHO_PER_GENE = 2
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")

# Untreated natural-variation / developmental expression vectors: (file, vector_col, row_center)
EXPR_POP_SPECS: dict[str, tuple[str, str, bool]] = {
    "human": ("expr_hsap_dev.parquet", "log1p_tpm", True),
    "mmus": ("expr_mmus_dev.parquet", "log1p_tpm", True),
    "cele": ("expr_cele_packer2019.parquet", "log1p_cpm", True),
    "dmel": ("expr_dmel_embryo_sc.parquet", "log1p_mean_all", True),
    "scer": ("expr_scer_isolates_svd.parquet", "svd", False),
    "spom": ("expr_spom_segregants_svd.parquet", "svd", False),
    "bsub": ("expr_bsub_growth.parquet", "signal", True),
}
# `n2v` is the canonical physical PPI graph embedding (`ppi_emb` in src/sl/features.py).
PPI_EMB_FILE = "ppi_phys_emb_v3.parquet"
PPI_EMB_COL = "n2v"

NATIVE_EXPR_SPECS: dict[str, tuple[str, str]] = {
    "scer": ("expr_scer_chemostat.parquet", "log2_ratio"),
    "spom": ("expr_spom_cellcycle.parquet", "log2_ratio"),
    "bsub": ("expr_bsub_growth.parquet", "signal"),
    "cele": ("expr_cele_cengen.parquet", "log1p_cpm"),
    "dmel": ("expr_dmel_modencode.parquet", "log1p_tpm"),
    "mmus": ("expr_fantom_mouse.parquet", "log1p_tpm"),
}

ORTHO_PROJECTION_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "human",
        (
            "depmap_26q1",
            "depmap_24q4",
            "demeter2",
            "projectscore",
            "replogle2022_k562_gwps",
        ),
        ("scer", "spom", "bsub", "cele", "dmel", "mmus"),
    ),
    (
        "scer",
        (
            "yeastphenome_haphom",
            "yeastphenome_het",
            "hillenmeyer2008_chemgen",
            "kemmeren2014_deleteome",
        ),
        ("human", "spom", "bsub", "cele", "dmel", "mmus"),
    ),
    (
        "spom",
        (
            "rodriguezlopez2023_phenomics",
            "oeztuerk2022_pombe_proteome",
        ),
        ("human", "scer", "bsub"),
    ),
)

SURFACE_VALUE_COLS: tuple[str, ...] = (
    "gls_coess",
    "cliff_lin_ab",
    "cliff_lin_ba",
    "cliff_hinge_ab",
    "cliff_hinge_ba",
    "cliff_cn_ab",
    "cliff_cn_ba",
    "cliff_prot_ab",
    "cliff_prot_ba",
    "cliff_inact_ab",
    "cliff_inact_ba",
    "recoil_ab",
    "recoil_ba",
    "profile_corr",
)

# Column index pairs in SURFACE_VALUE_COLS that flip under (gene_a, gene_b) -> (gene_b, gene_a).
DIRECTED_SWAP_IDX: tuple[tuple[int, int], ...] = (
    (1, 2),    # cliff_lin_ab <-> cliff_lin_ba
    (3, 4),    # cliff_hinge_ab <-> cliff_hinge_ba
    (5, 6),    # cliff_cn_ab <-> cliff_cn_ba
    (7, 8),    # cliff_prot_ab <-> cliff_prot_ba
    (9, 10),   # cliff_inact_ab <-> cliff_inact_ba
    (11, 12),  # recoil_ab <-> recoil_ba
)

FORBIDDEN_ASSAY_TOKENS: tuple[str, ...] = (
    "sga",
    "emap",
    "double",
    "pair",
    "combinatorial",
    "human_paralog",
    "yeast_sga",
    "costanzo",
)

BIOPHYS_PLM_GEOM_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("esmc_cos", pa.float32()),
    ("esmc_l2", pa.float32()),
    ("esmc_c3_max", pa.float32()),
    ("esmc_iso_margin", pa.float32()),
    ("esmc_recip_mnn", pa.float32()),
    ("saprot_cos", pa.float32()),
    ("saprot_l2", pa.float32()),
    ("saprot_c3_max", pa.float32()),
    ("saprot_iso_margin", pa.float32()),
    ("saprot_recip_mnn", pa.float32()),
    ("y1000_growth_corr", pa.float32()),
    ("expr_native_corr", pa.float32()),
    ("hom_ident", pa.float32()),
    ("hom_iso_margin", pa.float32()),
    ("is_wgd_pair", pa.bool_()),
    ("expr_pop_corr", pa.float32()),
    ("ppi_emb_cos", pa.float32()),
    ("ppi_transfer_aa2", pa.float32()),
])

PERT_PAIR_ORTHO_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("source_species", pa.string()),
    ("assay_id", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("n_ortho_pairs", pa.int16()),
    *[(c, pa.float32()) for c in SURFACE_VALUE_COLS],
])


def _pa_f32(arr: np.ndarray | None, n: int) -> pa.Array:
    """Convert float array to Arrow float32 with strict validity-bitmap NULLs (zero NaN/Inf)."""
    if arr is None:
        return pa.nulls(n, type=pa.float32())
    a = np.asarray(arr, dtype=np.float32)
    mask = ~np.isfinite(a)
    if mask.all():
        return pa.nulls(len(a), type=pa.float32())
    safe = np.where(mask, np.float32(0.0), a)
    return pa.array(safe, mask=mask, type=pa.float32())


def _pa_const_str(val: str, n: int) -> pa.Array:
    return pa.repeat(pa.scalar(val, type=pa.string()), n)


@contextmanager
def _atomic_parquet_writer(path: Path, schema: pa.Schema) -> Iterator[pq.ParquetWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    writer = pq.ParquetWriter(
        tmp,
        schema,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
        write_statistics=True,
    )
    ok = False
    try:
        yield writer
        ok = True
    finally:
        writer.close()
        if ok:
            os.replace(tmp, path)
        elif tmp.exists():
            tmp.unlink()


def _map_genes_to_idx(genes: list[str], g2i: dict[str, int]) -> np.ndarray:
    return np.fromiter((g2i.get(g, -1) for g in genes), dtype=np.int32, count=len(genes))


def _load_gene_split_table(corpus_dir: Path) -> pl.DataFrame:
    """Load `(species, gene_id, split)` restricted to non-null SLB splits in train/val/test."""
    return pl.read_parquet(corpus_dir / "genes.parquet", columns=["species", "gene_id", "split"]).filter(
        pl.col("split").is_in(list(VALID_SPLITS)).fill_null(False)
    )


def _filter_ortho_edges_by_split(edges: pl.DataFrame, split_df: pl.DataFrame) -> pl.DataFrame:
    """Keep only `(species_a, gene_a, species_b, gene_b)` edges with equal non-null SLB splits."""
    return (
        edges.join(
            split_df.rename({"species": "species_a", "gene_id": "gene_a", "split": "split_a"}),
            on=["species_a", "gene_a"],
            how="inner",
        )
        .join(
            split_df.rename({"species": "species_b", "gene_id": "gene_b", "split": "split_b"}),
            on=["species_b", "gene_b"],
            how="inner",
        )
        .filter(pl.col("split_a") == pl.col("split_b"))
        .select("species_a", "gene_a", "species_b", "gene_b")
    )


def _chunked_unit_dot(
    U: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    valid: np.ndarray,
    chunk: int = 250_000,
) -> np.ndarray:
    """Bitwise-symmetric elementwise dot product for unit-norm row vectors."""
    out = np.full(len(ia), np.nan, dtype=np.float32)
    idx = np.flatnonzero(valid)
    for s in range(0, len(idx), chunk):
        sl = idx[s : s + chunk]
        dots = np.einsum("ij,ij->i", U[ia[sl]], U[ib[sl]], optimize=True)
        out[sl] = np.clip(dots, -1.0, 1.0).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Table 1 helpers: PLM geometry, Y1000, native co-expression, sequence homology
# ---------------------------------------------------------------------------


def _load_plm_unit_vectors(
    path: Path,
    species: str,
) -> tuple[dict[str, int], np.ndarray]:
    """Load L2-normalized `mean` embeddings for one species from a PLM parquet."""
    df = (
        pl.scan_parquet(path)
        .filter(pl.col("species") == species)
        .select("gene_id", "mean")
        .sort("gene_id")
        .unique(subset=["gene_id"], keep="first", maintain_order=True)
        .collect()
    )
    if df.height == 0:
        return {}, np.zeros((0, 0), dtype=np.float32)
    genes = df["gene_id"].to_list()
    mat = df["mean"].to_numpy().astype(np.float32, copy=False)
    fin_row = np.isfinite(mat).all(axis=1)
    norms = np.linalg.norm(np.where(fin_row[:, None], mat, 0.0).astype(np.float64), axis=1)
    ok = fin_row & (norms > 1e-8)
    if not ok.all():
        keep = np.flatnonzero(ok)
        genes = [genes[i] for i in keep]
        mat = mat[keep]
        norms = norms[keep]
    U = np.ascontiguousarray((mat / norms[:, None]).astype(np.float32))
    g2i = {g: i for i, g in enumerate(genes)}
    return g2i, U


def _compute_plm_top_k(U: np.ndarray, k: int = PLM_TOP_K) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact symmetrized cosine matrix S and top-K neighbors (excluding self).

    Returns ``(S, nb_idx, nb_sim)`` where ``S`` is bitwise symmetric (``S[a, b] == S[b, a]``)
    and ``nb_idx[i]`` / ``nb_sim[i]`` are sorted descending by similarity with alphabetical
    index tie-breaking.
    """
    n_g = U.shape[0]
    kk = min(k, max(n_g - 1, 0))
    S = U @ U.T
    # Symmetrize so S[a, b] and S[b, a] are bitwise identical across BLAS GEMM tile orders.
    S = np.float32(0.5) * (S + S.T)
    np.clip(S, -1.0, 1.0, out=S)

    nb_idx = np.empty((n_g, kk), dtype=np.int32)
    nb_sim = np.empty((n_g, kk), dtype=np.float32)
    if kk == 0:
        return S, nb_idx, nb_sim

    blk = 2048
    for s in range(0, n_g, blk):
        e = min(s + blk, n_g)
        b = e - s
        sub = S[s:e].copy()
        sub[np.arange(b), np.arange(s, e)] = -np.inf
        if kk < n_g - 1:
            part = np.argpartition(-sub, kk - 1, axis=1)[:, :kk]
        else:
            part = np.argsort(-sub, axis=1)[:, :kk]
        # Sort candidate indices ascending first, then stable-argsort by -sim for deterministic ties.
        part.sort(axis=1)
        rows = np.arange(b)[:, None]
        psim = sub[rows, part]
        order = np.argsort(-psim, axis=1, kind="stable")
        nb_idx[s:e] = part[rows, order].astype(np.int32)
        nb_sim[s:e] = psim[rows, order].astype(np.float32)

    return S, nb_idx, nb_sim


def _compute_plm_pair_scalars(
    path: Path,
    species: str,
    ga_list: list[str],
    gb_list: list[str],
    k: int = PLM_TOP_K,
) -> dict[str, np.ndarray | None]:
    """Compute the 5 orthogroup-safe pairwise geometric scalars for one species and PLM."""
    n_pairs = len(ga_list)
    g2i, U = _load_plm_unit_vectors(path, species)
    if U.shape[0] < 3:
        return {
            "cos": None,
            "l2": None,
            "c3_max": None,
            "iso_margin": None,
            "recip_mnn": None,
        }

    ia = _map_genes_to_idx(ga_list, g2i)
    ib = _map_genes_to_idx(gb_list, g2i)
    valid = (ia >= 0) & (ib >= 0) & (ia != ib)
    if not valid.any():
        return {
            "cos": None,
            "l2": None,
            "c3_max": None,
            "iso_margin": None,
            "recip_mnn": None,
        }

    S, nb_idx, nb_sim = _compute_plm_top_k(U, k=k)
    del U

    cos_arr = np.full(n_pairs, np.nan, dtype=np.float32)
    l2_arr = np.full(n_pairs, np.nan, dtype=np.float32)
    c3_arr = np.full(n_pairs, np.nan, dtype=np.float32)
    iso_arr = np.full(n_pairs, np.nan, dtype=np.float32)
    mnn_arr = np.full(n_pairs, np.nan, dtype=np.float32)

    v_idx = np.flatnonzero(valid)
    chunk = 500_000
    for s in range(0, len(v_idx), chunk):
        sl = v_idx[s : s + chunk]
        a = ia[sl]
        b = ib[sl]
        cos_c = S[a, b]
        l2_c = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * cos_c, np.float32(0.0))).astype(np.float32)

        best_a = np.where(nb_idx[a, 0] != b, nb_sim[a, 0], nb_sim[a, 1])
        best_b = np.where(nb_idx[b, 0] != a, nb_sim[b, 0], nb_sim[b, 1])
        c3_c = np.maximum(np.maximum(best_a, best_b), np.float32(0.0)).astype(np.float32)
        iso_c = (cos_c - c3_c).astype(np.float32)

        n_closer_a = ((nb_idx[a] != b[:, None]) & (nb_sim[a] > cos_c[:, None])).sum(axis=1)
        n_closer_b = ((nb_idx[b] != a[:, None]) & (nb_sim[b] > cos_c[:, None])).sum(axis=1)
        mnn_c = (2.0 / (1.0 + n_closer_a + n_closer_b)).astype(np.float32)

        cos_arr[sl] = cos_c
        l2_arr[sl] = l2_c
        c3_arr[sl] = c3_c
        iso_arr[sl] = iso_c
        mnn_arr[sl] = mnn_c

    del S, nb_idx, nb_sim
    gc.collect()
    return {
        "cos": cos_arr,
        "l2": l2_arr,
        "c3_max": c3_arr,
        "iso_margin": iso_arr,
        "recip_mnn": mnn_arr,
    }


def _compute_y1000_scer_corr(
    data_dir: Path,
    ga_list: list[str],
    gb_list: list[str],
) -> np.ndarray:
    """Centered unit dot product across Y1000 `Y_rel` growth rates for native `scer` pairs."""
    y_dir = data_dir / "evoatlas/work/y1000"
    meta = json.loads((y_dir / "y1000_meta.json").read_text())
    genes: list[str] = [str(g) for g in meta["genes"]]
    with np.load(y_dir / "y1000_matrices.npz", allow_pickle=True) as z:
        Y = z["Y_rel"].astype(np.float32)

    fin = np.isfinite(Y)
    cnt = fin.sum(axis=0)
    mu = np.where(fin, Y, 0.0).sum(axis=0) / np.maximum(cnt, 1)
    Yc = np.where(fin, Y - mu[None, :], 0.0)
    nrm = np.linalg.norm(Yc.astype(np.float64), axis=0)
    ok = (cnt >= 10) & (nrm > 1e-6)
    U = np.ascontiguousarray(
        np.where(ok[None, :], Yc / np.maximum(nrm[None, :], 1e-6), 0.0).T.astype(np.float32)
    )
    g2i = {g: i for i, g in enumerate(genes) if ok[i]}
    ia = _map_genes_to_idx(ga_list, g2i)
    ib = _map_genes_to_idx(gb_list, g2i)
    valid = (ia >= 0) & (ib >= 0) & (ia != ib)
    return _chunked_unit_dot(U, ia, ib, valid)


def _load_human_lineages(data_dir: Path) -> dict[str, str]:
    """Canonical DepMap ModelID -> lineage map matching `cell_pert.py` precedence."""
    mid2lin: dict[str, str] = {}
    for name in ("depmap_26q1", "depmap_24q4", "demeter2", "projectscore"):
        p = data_dir / "outcomes" / name / "obs.parquet"
        if not p.exists():
            continue
        obs = pl.read_parquet(p, columns=["ModelID", "OncotreeLineage"])
        for mid, lin in obs.iter_rows():
            if mid and lin:
                m = str(mid).strip()
                if m not in mid2lin:
                    mid2lin[m] = str(lin).strip()
    ccle_p = data_dir / "evo/ccle_depmap/units.parquet"
    if ccle_p.exists():
        for u, lin in pl.read_parquet(ccle_p, columns=["unit", "lineage"]).iter_rows():
            if u and lin:
                m = str(u).strip()
                if m not in mid2lin:
                    mid2lin[m] = str(lin).strip()
    cmp_p = data_dir / "omics_human/CMP_model_list.csv"
    if cmp_p.exists():
        cmp_df = pl.read_csv(cmp_p, ignore_errors=True)
        if "BROAD_ID" in cmp_df.columns and "tissue" in cmp_df.columns:
            for b, tis in cmp_df.select("BROAD_ID", "tissue").iter_rows():
                if b and tis:
                    m = str(b).strip()
                    if m not in mid2lin:
                        mid2lin[m] = str(tis).strip()
    return mid2lin


def _lin_resid(X: np.ndarray, lineages: np.ndarray, *, min_lin_obs: int = 2) -> np.ndarray:
    """Subtract within-lineage per-gene mean; singleton or missing lineages emit NaN."""
    X = np.asarray(X, dtype=np.float32)
    out = np.full_like(X, np.nan, dtype=np.float32)
    fin = np.isfinite(X)
    for lin in np.unique(lineages):
        if not lin or str(lin) == "None":
            continue
        m = lineages == lin
        sub = X[m]
        fsub = fin[m]
        cnt = fsub.sum(axis=0)
        ok = cnt >= min_lin_obs
        mu = np.where(fsub, sub, 0.0).sum(axis=0) / np.maximum(cnt, 1)
        out[m] = np.where(fsub & ok[None, :], sub - mu[None, :], np.nan)
    return out


def _compute_native_expr_corr(
    data_dir: Path,
    species: str,
    ga_list: list[str],
    gb_list: list[str],
) -> np.ndarray:
    """Compute native untreated co-expression correlation for one species."""
    if species == "human":
        with np.load(data_dir / "x0_human.npz", allow_pickle=True) as x0:
            x0_ids = [str(s).strip() for s in x0["ids"]]
            genes = [str(g) for g in x0["expression_genes"]]
            E_raw = x0["expression_values"].astype(np.float32)

        mid2lin = _load_human_lineages(data_dir)
        lineages = np.array([mid2lin.get(m, "") for m in x0_ids], dtype=object)
        E_lin = _lin_resid(E_raw, lineages, min_lin_obs=2)
        del E_raw

        fin = np.isfinite(E_lin)
        cnt = fin.sum(axis=0)
        mu = np.where(fin, E_lin, 0.0).sum(axis=0) / np.maximum(cnt, 1)
        Xc = np.where(fin, E_lin - mu[None, :], 0.0)
        sd = np.sqrt((Xc * Xc).sum(axis=0) / np.maximum(cnt, 1))
        ok_z = (cnt >= 15) & (sd >= 1e-6)
        Xz = np.where(fin & ok_z[None, :], np.clip(Xc / np.where(ok_z[None, :], sd[None, :], 1.0), -5.0, 5.0), 0.0)
        nrm = np.linalg.norm(Xz.astype(np.float64), axis=0)
        ok = ok_z & (nrm > 1e-6)
        U = np.ascontiguousarray(
            np.where(ok[None, :], Xz / np.maximum(nrm[None, :], 1e-6), 0.0).T.astype(np.float32)
        )
        del E_lin, Xc, Xz
        g2i = {g: i for i, g in enumerate(genes) if ok[i]}
        ia = _map_genes_to_idx(ga_list, g2i)
        ib = _map_genes_to_idx(gb_list, g2i)
        valid = (ia >= 0) & (ib >= 0) & (ia != ib)
        return _chunked_unit_dot(U, ia, ib, valid, chunk=150_000)

    fn, col = NATIVE_EXPR_SPECS[species]
    df = (
        pl.scan_parquet(data_dir / "features" / fn)
        .filter(pl.col("species") == species)
        .select("gene_id", col)
        .sort("gene_id")
        .unique(subset=["gene_id"], keep="first", maintain_order=True)
        .collect()
    )
    genes = df["gene_id"].to_list()
    M = df[col].to_numpy().astype(np.float32, copy=False)
    fin = np.isfinite(M)
    cnt = fin.sum(axis=1)
    mu = np.where(fin, M, 0.0).sum(axis=1) / np.maximum(cnt, 1)
    Mc = np.where(fin, M - mu[:, None], 0.0)
    nrm = np.linalg.norm(Mc.astype(np.float64), axis=1)
    ok = (cnt >= 5) & (nrm > 1e-6)
    U = np.ascontiguousarray(
        np.where(ok[:, None], Mc / np.maximum(nrm[:, None], 1e-6), 0.0).astype(np.float32)
    )
    g2i = {g: i for i, g in enumerate(genes) if ok[i]}
    ia = _map_genes_to_idx(ga_list, g2i)
    ib = _map_genes_to_idx(gb_list, g2i)
    valid = (ia >= 0) & (ib >= 0) & (ia != ib)
    return _chunked_unit_dot(U, ia, ib, valid)


def _norm_unit_ident(expr: pl.Expr) -> pl.Expr:
    """Normalize identity scalar to [0, 1] with strict NULL for non-finite inputs."""
    c = expr.cast(pl.Float64)
    scaled = pl.when(c > 1.5).then(c / 100.0).otherwise(c)
    return pl.when(c.is_finite()).then(scaled.clip(0.0, 1.0).cast(pl.Float32)).otherwise(None)


def _build_homology_table(data_dir: Path) -> pl.DataFrame:
    """Unify `paralog_diamond` and `paralog_ensembl` into `(species, gene_a, gene_b, hom_ident, hom_iso_margin, is_wgd_pair)`."""
    pdiam = (
        pl.scan_parquet(data_dir / "features/paralog_diamond.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES))
        .select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            pl.max_horizontal(
                _norm_unit_ident(pl.col("ident_global")),
                _norm_unit_ident(pl.col("bsr_min")),
            ).alias("diam_ident"),
        )
        .filter(pl.col("gene_a") < pl.col("gene_b"))
        .group_by("species", "gene_a", "gene_b")
        .agg(pl.col("diam_ident").max())
        .collect()
    )

    pens = (
        pl.scan_parquet(data_dir / "features/paralog_ensembl.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES))
        .select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            _norm_unit_ident(
                pl.when(pl.col("identity_a").is_not_null() & pl.col("identity_b").is_not_null())
                .then((pl.col("identity_a") + pl.col("identity_b")) * 0.5)
                .otherwise(pl.coalesce([pl.col("identity_min"), pl.col("identity_max")]))
            ).alias("ens_ident"),
            ((pl.col("wgd_pair") == True) | (pl.col("ohnolog_level") >= 1))  # noqa: E712
            .fill_null(False)
            .alias("is_wgd_pair"),
        )
        .filter(pl.col("gene_a") < pl.col("gene_b"))
        .group_by("species", "gene_a", "gene_b")
        .agg(
            pl.col("ens_ident").max(),
            pl.col("is_wgd_pair").any(),
        )
        .collect()
    )

    hom = (
        pdiam.join(pens, on=["species", "gene_a", "gene_b"], how="full", coalesce=True)
        .select(
            "species",
            "gene_a",
            "gene_b",
            pl.max_horizontal("diam_ident", "ens_ident").cast(pl.Float32).alias("hom_ident"),
            pl.col("is_wgd_pair").fill_null(False).cast(pl.Boolean).alias("is_wgd_pair"),
        )
    )

    # Top-2 sequence homologs per (species, gene) for exact 3rd-homolog margin: hab - 0.5 * hc3.
    valid_edges = hom.filter(pl.col("hom_ident").is_not_null()).select("species", "gene_a", "gene_b", "hom_ident")
    directed = pl.concat([
        valid_edges.select("species", pl.col("gene_a").alias("gene"), pl.col("gene_b").alias("nb"), "hom_ident"),
        valid_edges.select("species", pl.col("gene_b").alias("gene"), pl.col("gene_a").alias("nb"), "hom_ident"),
    ])
    top2 = (
        directed.sort(["species", "gene", "hom_ident", "nb"], descending=[False, False, True, False])
        .group_by("species", "gene")
        .agg(
            pl.col("nb").first().alias("nb1"),
            pl.col("hom_ident").first().alias("h1"),
            pl.col("hom_ident").slice(1, 1).first().fill_null(0.0).cast(pl.Float32).alias("h2"),
        )
    )

    hom = (
        hom.join(
            top2.rename({"gene": "gene_a", "nb1": "_nb1_a", "h1": "_h1_a", "h2": "_h2_a"}),
            on=["species", "gene_a"],
            how="left",
        )
        .join(
            top2.rename({"gene": "gene_b", "nb1": "_nb1_b", "h1": "_h1_b", "h2": "_h2_b"}),
            on=["species", "gene_b"],
            how="left",
        )
        .with_columns(
            pl.when(pl.col("hom_ident").is_not_null())
            .then(
                pl.col("hom_ident")
                - pl.lit(0.5, dtype=pl.Float32)
                * pl.max_horizontal(
                    pl.when(pl.col("_nb1_a") != pl.col("gene_b")).then(pl.col("_h1_a")).otherwise(pl.col("_h2_a")).fill_null(0.0),
                    pl.when(pl.col("_nb1_b") != pl.col("gene_a")).then(pl.col("_h1_b")).otherwise(pl.col("_h2_b")).fill_null(0.0),
                )
            )
            .otherwise(None)
            .cast(pl.Float32)
            .alias("hom_iso_margin")
        )
        .select("species", "gene_a", "gene_b", "hom_ident", "hom_iso_margin", "is_wgd_pair")
    )
    return hom


def _load_feature_unit_vectors(
    path: Path,
    species: str,
    col: str,
    *,
    row_center: bool,
) -> tuple[dict[str, int], np.ndarray]:
    """Load fixed-size vector column, optionally row-center, L2 normalize (drop missing/zero-norm)."""
    df = (
        pl.scan_parquet(path)
        .filter(pl.col("species") == species)
        .select("gene_id", col)
        .sort("gene_id")
        .unique(subset=["gene_id"], keep="first", maintain_order=True)
        .collect()
    )
    if df.height == 0:
        return {}, np.zeros((0, 0), dtype=np.float32)
    genes = df["gene_id"].to_list()
    mat = df[col].to_numpy().astype(np.float32, copy=False)
    if mat.ndim == 1:
        mat = np.stack(mat.tolist()).astype(np.float32)
    fin = np.isfinite(mat)
    if row_center:
        cnt = np.maximum(fin.sum(axis=1), 1)
        mu = np.where(fin, mat, 0.0).sum(axis=1) / cnt
        mc = np.where(fin, mat - mu[:, None], 0.0)
    else:
        mc = np.where(fin, mat, 0.0)
    norms = np.linalg.norm(mc.astype(np.float64), axis=1)
    ok = (fin.any(axis=1)) & (norms > 1e-8)
    if not ok.all():
        keep = np.flatnonzero(ok)
        genes = [genes[i] for i in keep]
        mc = mc[keep]
        norms = norms[keep]
    U = np.ascontiguousarray((mc / norms[:, None]).astype(np.float32))
    return {g: i for i, g in enumerate(genes)}, U


def _compute_feature_cos(
    path: Path,
    species: str,
    col: str,
    row_center: bool,
    ga_list: list[str],
    gb_list: list[str],
) -> np.ndarray:
    g2i, U = _load_feature_unit_vectors(path, species, col, row_center=row_center)
    if U.shape[0] == 0:
        return np.full(len(ga_list), np.nan, dtype=np.float32)
    ia = _map_genes_to_idx(ga_list, g2i)
    ib = _map_genes_to_idx(gb_list, g2i)
    valid = (ia >= 0) & (ib >= 0) & (ia != ib)
    return _chunked_unit_dot(U, ia, ib, valid, chunk=250_000)


def _compute_pop_expr_corr(
    data_dir: Path,
    species: str,
    ga_list: list[str],
    gb_list: list[str],
) -> np.ndarray:
    fn, col, row_center = EXPR_POP_SPECS[species]
    return _compute_feature_cos(data_dir / "features" / fn, species, col, row_center, ga_list, gb_list)


def _compute_ppi_emb_cos(
    data_dir: Path,
    species: str,
    ga_list: list[str],
    gb_list: list[str],
) -> np.ndarray:
    return _compute_feature_cos(
        data_dir / "features" / PPI_EMB_FILE, species, PPI_EMB_COL, False, ga_list, gb_list
    )


def _sym_norm_bipartite(o: sparse.csr_matrix) -> sparse.csr_matrix:
    dr = np.asarray(o.sum(axis=1)).ravel()
    dc = np.asarray(o.sum(axis=0)).ravel()
    dr_s = sparse.diags(1.0 / np.sqrt(np.where(dr > 0, dr, 1.0)))
    dc_s = sparse.diags(1.0 / np.sqrt(np.where(dc > 0, dc, 1.0)))
    return (dr_s @ o @ dc_s).tocsr()


class TransferredPPIBuilder:
    """Orthology-transferred 2-hop physical PPI Adamic-Adar bridge (SL-free, zero self-species PPI)."""

    def __init__(self, data_dir: Path, corpus_dir: Path) -> None:
        genes_df = pl.read_parquet(corpus_dir / "genes.parquet", columns=["species", "gene_id"])
        self.genes: dict[str, list[str]] = {}
        self.g2i: dict[str, dict[str, int]] = {}
        self._gdf: dict[str, pl.DataFrame] = {}
        for s in ALL_SPECIES:
            gs = sorted(genes_df.filter(pl.col("species") == s)["gene_id"].unique().to_list())
            self.genes[s] = gs
            self.g2i[s] = {g: i for i, g in enumerate(gs)}
            self._gdf[s] = pl.DataFrame({"gene_id": gs, "_idx": np.arange(len(gs), dtype=np.int32)})

        ortho = (
            pl.scan_parquet(data_dir / "features/ortho_pairs.parquet")
            .filter(pl.col("n_methods") >= 2)
            .select("species_a", "gene_a", "species_b", "gene_b")
            .collect()
        )
        # Strict SLB split firewall: transferred PPI must never bridge train/val/test boundaries.
        self._ortho = _filter_ortho_edges_by_split(ortho, _load_gene_split_table(corpus_dir))
        del ortho
        self._o_cache: dict[tuple[str, str], sparse.csr_matrix] = {}

        ppi = pl.read_parquet(
            data_dir / "features/ppi_physical_union_v3.parquet", columns=["species", "gene_a", "gene_b"]
        )
        self._a_src: dict[str, sparse.csr_matrix] = {}
        for s in ALL_SPECIES:
            n = len(self.genes[s])
            sub = (
                ppi.filter(pl.col("species") == s)
                .join(self._gdf[s], left_on="gene_a", right_on="gene_id")
                .rename({"_idx": "ia"})
                .join(self._gdf[s], left_on="gene_b", right_on="gene_id")
                .rename({"_idx": "ib"})
            )
            ia = sub["ia"].to_numpy()
            ib = sub["ib"].to_numpy()
            ok = (ia >= 0) & (ib >= 0) & (ia != ib)
            rows = np.concatenate([ia[ok], ib[ok]])
            cols = np.concatenate([ib[ok], ia[ok]])
            a = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
            a.data[:] = 1.0
            a.setdiag(0)
            a.eliminate_zeros()
            self._a_src[s] = a.tocsr()
        self._b_cache: dict[str, tuple[sparse.csr_matrix, np.ndarray]] = {}

    def _ortho_norm(self, tgt: str, src: str) -> sparse.csr_matrix:
        key = (tgt, src)
        if key in self._o_cache:
            return self._o_cache[key]
        sub = (
            self._ortho.filter(
                ((pl.col("species_a") == tgt) & (pl.col("species_b") == src))
                | ((pl.col("species_b") == tgt) & (pl.col("species_a") == src))
            )
            .select(
                pl.when(pl.col("species_a") == tgt).then(pl.col("gene_a")).otherwise(pl.col("gene_b")).alias("gt"),
                pl.when(pl.col("species_a") == tgt).then(pl.col("gene_b")).otherwise(pl.col("gene_a")).alias("gs"),
            )
            .join(self._gdf[tgt], left_on="gt", right_on="gene_id")
            .rename({"_idx": "it"})
            .join(self._gdf[src], left_on="gs", right_on="gene_id")
            .rename({"_idx": "is_"})
        )
        it = sub["it"].to_numpy()
        is_ = sub["is_"].to_numpy()
        ok = (it >= 0) & (is_ >= 0)
        o = sparse.csr_matrix(
            (np.ones(int(ok.sum()), dtype=np.float32), (it[ok], is_[ok])),
            shape=(len(self.genes[tgt]), len(self.genes[src])),
        )
        o.data[:] = 1.0
        o.eliminate_zeros()
        on = _sym_norm_bipartite(o)
        self._o_cache[key] = on
        return on

    def b_matrix(self, tgt: str) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Return `(B, deg)` for target species where `B = A_bin @ diag(1/sqrt(max(log1p(deg), 1)))`."""
        if tgt in self._b_cache:
            return self._b_cache[tgt]
        n = len(self.genes[tgt])
        a_tr = sparse.csr_matrix((n, n), dtype=np.float32)
        for src in ALL_SPECIES:
            if src == tgt:
                continue
            o = self._ortho_norm(tgt, src)
            a_tr = a_tr + (o @ self._a_src[src] @ o.T)
        a_tr = a_tr.tocsr()
        a_tr.setdiag(0)
        a_tr.eliminate_zeros()

        # Undirected transferred adjacency: binarize positive symmetric weights with zero diagonal.
        a_bin = a_tr.copy()
        a_bin.data = (a_bin.data > 0).astype(np.float32)
        diff = (a_bin - a_bin.T).nnz
        assert diff == 0, f"Transferred PPI adjacency for {tgt} is not symmetric (nnz diff={diff})!"
        deg = np.asarray(a_bin.sum(axis=1)).ravel()
        weights = 1.0 / np.sqrt(np.maximum(np.log1p(deg), 1.0))
        b = (a_bin @ sparse.diags(weights)).tocsr()
        self._b_cache[tgt] = (b, deg)
        return b, deg

    def pair_scores(self, species: str, ga_list: list[str], gb_list: list[str]) -> np.ndarray:
        b, deg = self.b_matrix(species)
        g2i = self.g2i[species]
        ia = _map_genes_to_idx(ga_list, g2i)
        ib = _map_genes_to_idx(gb_list, g2i)
        out = np.full(len(ia), np.nan, dtype=np.float32)
        ia_c = np.clip(ia, 0, max(len(deg) - 1, 0))
        ib_c = np.clip(ib, 0, max(len(deg) - 1, 0))
        valid = (ia >= 0) & (ib >= 0) & (ia != ib) & (deg[ia_c] > 0) & (deg[ib_c] > 0)
        idx = np.flatnonzero(valid)
        chunk = 50_000
        for s in range(0, len(idx), chunk):
            sl = idx[s : s + chunk]
            lo = np.minimum(ia[sl], ib[sl])
            hi = np.maximum(ia[sl], ib[sl])
            vals = np.asarray(b[lo].multiply(b[hi]).sum(axis=1)).ravel().astype(np.float32)
            out[sl] = vals
        return out


def build_biophys_plm_geom(data_dir: Path = DATA_DIR, corpus_dir: Path = CORPUS_DIR) -> Path:
    """Build `data/corpus/biophys_plm_geom.parquet` across all 7,837,270 canonical pairs."""
    t0 = time.perf_counter()
    pu = pl.read_parquet(corpus_dir / "pair_universe.parquet", columns=["species", "gene_a", "gene_b"])
    assert pu.filter(pl.col("gene_a") >= pl.col("gene_b")).height == 0, "pair_universe is not canonical!"

    print(f"[geom] Loaded pair_universe ({pu.height:,} rows). Computing homology & WGD table ...")
    hom_df = _build_homology_table(data_dir)
    pu_hom = pu.join(hom_df, on=["species", "gene_a", "gene_b"], how="left").with_columns(
        pl.col("is_wgd_pair").fill_null(False).cast(pl.Boolean)
    )
    del pu, hom_df
    gc.collect()

    aa_builder = TransferredPPIBuilder(data_dir, corpus_dir)
    esmc_path = data_dir / "features/plm_esmc_6b.parquet"
    saprot_path = data_dir / "features/plm_saprot_1b.parquet"
    out_path = corpus_dir / "biophys_plm_geom.parquet"

    species_order = pu_hom["species"].unique(maintain_order=True).to_list()
    total_written = 0

    with _atomic_parquet_writer(out_path, BIOPHYS_PLM_GEOM_SCHEMA) as writer:
        for sp in species_order:
            ts = time.perf_counter()
            sub = pu_hom.filter(pl.col("species") == sp)
            n = sub.height
            ga_list = sub["gene_a"].to_list()
            gb_list = sub["gene_b"].to_list()

            esmc = _compute_plm_pair_scalars(esmc_path, sp, ga_list, gb_list, k=PLM_TOP_K)
            saprot = _compute_plm_pair_scalars(saprot_path, sp, ga_list, gb_list, k=PLM_TOP_K)
            y1000 = _compute_y1000_scer_corr(data_dir, ga_list, gb_list) if sp == "scer" else None
            expr_c = _compute_native_expr_corr(data_dir, sp, ga_list, gb_list)
            pop_c = _compute_pop_expr_corr(data_dir, sp, ga_list, gb_list)
            ppi_c = _compute_ppi_emb_cos(data_dir, sp, ga_list, gb_list)
            aa2 = aa_builder.pair_scores(sp, ga_list, gb_list)

            hom_ident = sub["hom_ident"].to_arrow().cast(pa.float32())
            hom_iso = sub["hom_iso_margin"].to_arrow().cast(pa.float32())
            is_wgd = sub["is_wgd_pair"].to_arrow().cast(pa.bool_())

            # Write in 1M-row chunks so row groups stay well-sized for downstream filtering.
            chunk = 1_000_000
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                nb = e - s
                tbl = pa.table(
                    {
                        "species": _pa_const_str(sp, nb),
                        "gene_a": pa.array(ga_list[s:e], type=pa.string()),
                        "gene_b": pa.array(gb_list[s:e], type=pa.string()),
                        "esmc_cos": _pa_f32(esmc["cos"][s:e] if esmc["cos"] is not None else None, nb),
                        "esmc_l2": _pa_f32(esmc["l2"][s:e] if esmc["l2"] is not None else None, nb),
                        "esmc_c3_max": _pa_f32(esmc["c3_max"][s:e] if esmc["c3_max"] is not None else None, nb),
                        "esmc_iso_margin": _pa_f32(esmc["iso_margin"][s:e] if esmc["iso_margin"] is not None else None, nb),
                        "esmc_recip_mnn": _pa_f32(esmc["recip_mnn"][s:e] if esmc["recip_mnn"] is not None else None, nb),
                        "saprot_cos": _pa_f32(saprot["cos"][s:e] if saprot["cos"] is not None else None, nb),
                        "saprot_l2": _pa_f32(saprot["l2"][s:e] if saprot["l2"] is not None else None, nb),
                        "saprot_c3_max": _pa_f32(saprot["c3_max"][s:e] if saprot["c3_max"] is not None else None, nb),
                        "saprot_iso_margin": _pa_f32(saprot["iso_margin"][s:e] if saprot["iso_margin"] is not None else None, nb),
                        "saprot_recip_mnn": _pa_f32(saprot["recip_mnn"][s:e] if saprot["recip_mnn"] is not None else None, nb),
                        "y1000_growth_corr": _pa_f32(y1000[s:e] if y1000 is not None else None, nb),
                        "expr_native_corr": _pa_f32(expr_c[s:e], nb),
                        "hom_ident": hom_ident.slice(s, nb),
                        "hom_iso_margin": hom_iso.slice(s, nb),
                        "is_wgd_pair": is_wgd.slice(s, nb),
                        "expr_pop_corr": _pa_f32(pop_c[s:e], nb),
                        "ppi_emb_cos": _pa_f32(ppi_c[s:e], nb),
                        "ppi_transfer_aa2": _pa_f32(aa2[s:e], nb),
                    },
                    schema=BIOPHYS_PLM_GEOM_SCHEMA,
                )
                writer.write_table(tbl)

            total_written += n
            esmc_nn = int(np.isfinite(esmc["cos"]).sum()) if esmc["cos"] is not None else 0
            sap_nn = int(np.isfinite(saprot["cos"]).sum()) if saprot["cos"] is not None else 0
            ex_nn = int(np.isfinite(expr_c).sum())
            print(
                f"  [geom] {sp:5s}: n={n:>9,d} | esmc={esmc_nn:>9,d} | saprot={sap_nn:>9,d} "
                f"| expr={ex_nn:>9,d} | pop={int(np.isfinite(pop_c).sum()):>9,d} "
                f"| ppi_emb={int(np.isfinite(ppi_c).sum()):>9,d} | aa2={int(np.isfinite(aa2).sum()):>9,d} "
                f"({time.perf_counter() - ts:.1f}s)",
                flush=True,
            )
            del sub, ga_list, gb_list, esmc, saprot, y1000, expr_c, pop_c, ppi_c, aa2, hom_ident, hom_iso, is_wgd
            gc.collect()

    print(f"[geom] Wrote {out_path} ({total_written:,} rows, {time.perf_counter() - t0:.1f}s)")
    return out_path


# ---------------------------------------------------------------------------
# Table 2 helpers: Cross-species ortholog projection of pert_pair_surfaces
# ---------------------------------------------------------------------------


def _build_ortholog_maps(
    data_dir: Path,
    corpus_dir: Path,
    max_per_gene: int = MAX_ORTHO_PER_GENE,
) -> dict[tuple[str, str], dict[str, list[str]]]:
    """Build deterministic ranked `(target_sp, source_sp) -> target_gene -> [source_gene, ...]` maps.

    Unifies `data/slb/orthologs.parquet` and `data/features/ortho_pairs.parquet`, ranking by
    SLB curation + Compara high-confidence + method support + identity + bitscore, with
    alphabetical `source_gene` tie-breaking. Only split-matched orthology edges survive:
    both target and source gene must share the same non-null split in {train, val, test}.
    """
    needed_pairs: set[tuple[str, str]] = {
        (tgt_sp, src_sp)
        for src_sp, _, targets in ORTHO_PROJECTION_SPECS
        for tgt_sp in targets
    }

    slb_raw = pl.read_parquet(
        data_dir / "slb/orthologs.parquet",
        columns=["species_a", "gene_a", "species_b", "gene_b"],
    )
    slb_dir = pl.concat([
        slb_raw.select(
            pl.col("species_a").alias("tgt_sp"),
            pl.col("gene_a").alias("tgt_g"),
            pl.col("species_b").alias("src_sp"),
            pl.col("gene_b").alias("src_g"),
        ),
        slb_raw.select(
            pl.col("species_b").alias("tgt_sp"),
            pl.col("gene_b").alias("tgt_g"),
            pl.col("species_a").alias("src_sp"),
            pl.col("gene_a").alias("src_g"),
        ),
    ]).unique().with_columns(pl.lit(1, dtype=pl.Int8).alias("in_slb"))

    op_raw = pl.read_parquet(
        data_dir / "features/ortho_pairs.parquet",
        columns=[
            "species_a",
            "gene_a",
            "species_b",
            "gene_b",
            "compara_high_conf",
            "n_methods",
            "identity",
            "bitscore",
        ],
    )
    op_dir = (
        pl.concat([
            op_raw.select(
                pl.col("species_a").alias("tgt_sp"),
                pl.col("gene_a").alias("tgt_g"),
                pl.col("species_b").alias("src_sp"),
                pl.col("gene_b").alias("src_g"),
                pl.col("compara_high_conf").fill_null(False).cast(pl.Int8).alias("hc"),
                pl.col("n_methods").fill_null(0).cast(pl.Int16).alias("nm"),
                pl.col("identity").fill_null(0.0).cast(pl.Float32).alias("ident"),
                pl.col("bitscore").fill_null(0.0).cast(pl.Float32).alias("bit"),
            ),
            op_raw.select(
                pl.col("species_b").alias("tgt_sp"),
                pl.col("gene_b").alias("tgt_g"),
                pl.col("species_a").alias("src_sp"),
                pl.col("gene_a").alias("src_g"),
                pl.col("compara_high_conf").fill_null(False).cast(pl.Int8).alias("hc"),
                pl.col("n_methods").fill_null(0).cast(pl.Int16).alias("nm"),
                pl.col("identity").fill_null(0.0).cast(pl.Float32).alias("ident"),
                pl.col("bitscore").fill_null(0.0).cast(pl.Float32).alias("bit"),
            ),
        ])
        .group_by("tgt_sp", "tgt_g", "src_sp", "src_g")
        .agg(
            pl.col("hc").max(),
            pl.col("nm").max(),
            pl.col("ident").max(),
            pl.col("bit").max(),
        )
    )

    # Filter to required (tgt_sp, src_sp) directions before full join & deterministic ranking.
    pair_filter = pl.DataFrame(
        {"tgt_sp": [p[0] for p in sorted(needed_pairs)], "src_sp": [p[1] for p in sorted(needed_pairs)]}
    )
    merged = (
        slb_dir.join(pair_filter, on=["tgt_sp", "src_sp"], how="semi")
        .join(
            op_dir.join(pair_filter, on=["tgt_sp", "src_sp"], how="semi"),
            on=["tgt_sp", "tgt_g", "src_sp", "src_g"],
            how="full",
            coalesce=True,
        )
        .with_columns(
            pl.col("in_slb").fill_null(0).cast(pl.Int8),
            pl.col("hc").fill_null(0).cast(pl.Int8),
            pl.col("nm").fill_null(0).cast(pl.Int16),
            pl.col("ident").fill_null(0.0).cast(pl.Float32),
            pl.col("bit").fill_null(0.0).cast(pl.Float32),
        )
    )
    # Strict split firewall before top-K ranking so cross-split orthologs never take a rank slot.
    split_df = _load_gene_split_table(corpus_dir)
    merged = (
        merged.join(
            split_df.rename({"species": "tgt_sp", "gene_id": "tgt_g", "split": "tgt_split"}),
            on=["tgt_sp", "tgt_g"],
            how="inner",
        )
        .join(
            split_df.rename({"species": "src_sp", "gene_id": "src_g", "split": "src_split"}),
            on=["src_sp", "src_g"],
            how="inner",
        )
        .filter(pl.col("tgt_split") == pl.col("src_split"))
        .drop("tgt_split", "src_split")
        .sort(
            ["tgt_sp", "src_sp", "tgt_g", "in_slb", "hc", "nm", "ident", "bit", "src_g"],
            descending=[False, False, False, True, True, True, True, True, False],
        )
        .with_columns(pl.cum_count("src_g").over(["tgt_sp", "src_sp", "tgt_g"]).alias("_rk"))
        .filter(pl.col("_rk") <= max_per_gene)
    )

    out: dict[tuple[str, str], dict[str, list[str]]] = {p: {} for p in needed_pairs}
    for tgt_sp, src_sp, tgt_g, src_g in merged.select("tgt_sp", "src_sp", "tgt_g", "src_g").iter_rows():
        out[(tgt_sp, src_sp)].setdefault(tgt_g, []).append(src_g)
    return out


def _build_candidate_ortholog_edges(
    pu_ga: list[str],
    pu_gb: list[str],
    ortho_map: dict[str, list[str]],
    src_g2i: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand target pairs `(ga, gb)` into non-self ordered ortholog candidates `(oa, ob)`.

    Returns `(cand_pidx, cand_src_key, cand_swapped)` sorted by `cand_pidx` ascending.
    """
    n_pairs = len(pu_ga)
    # Build dense per-gene [o0, o1] lookup over genes appearing in target pair_universe.
    tgt_genes = sorted(set(pu_ga) | set(pu_gb))
    tg2i = {g: i for i, g in enumerate(tgt_genes)}
    n_tg = len(tgt_genes)
    o0 = np.full(n_tg, -1, dtype=np.int32)
    o1 = np.full(n_tg, -1, dtype=np.int32)
    for g, ti in tg2i.items():
        lst = ortho_map.get(g)
        if not lst:
            continue
        mapped = [src_g2i[og] for og in lst if og in src_g2i]
        if len(mapped) >= 1:
            o0[ti] = mapped[0]
        if len(mapped) >= 2:
            o1[ti] = mapped[1]

    ta = _map_genes_to_idx(pu_ga, tg2i)
    tb = _map_genes_to_idx(pu_gb, tg2i)

    oa0, oa1 = o0[ta], o1[ta]
    ob0, ob1 = o0[tb], o1[tb]

    pidx_parts: list[np.ndarray] = []
    key_parts: list[np.ndarray] = []
    swap_parts: list[np.ndarray] = []

    all_pidx = np.arange(n_pairs, dtype=np.int32)
    for ca, cb in ((oa0, ob0), (oa0, ob1), (oa1, ob0), (oa1, ob1)):
        ok = (ca >= 0) & (cb >= 0) & (ca != cb)
        if not ok.any():
            continue
        a_v = ca[ok].astype(np.uint64)
        b_v = cb[ok].astype(np.uint64)
        swapped = a_v > b_v
        lo = np.where(swapped, b_v, a_v)
        hi = np.where(swapped, a_v, b_v)
        pidx_parts.append(all_pidx[ok])
        key_parts.append((lo << np.uint64(32)) | hi)
        swap_parts.append(swapped)

    if not pidx_parts:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=bool),
        )

    cand_pidx = np.concatenate(pidx_parts)
    cand_key = np.concatenate(key_parts)
    cand_swap = np.concatenate(swap_parts)

    order = np.argsort(cand_pidx, kind="stable")
    return cand_pidx[order], cand_key[order], cand_swap[order]


def build_pert_pair_ortho(data_dir: Path = DATA_DIR, corpus_dir: Path = CORPUS_DIR) -> Path:
    """Build `data/corpus/pert_pair_ortho.parquet` with exact directional swap preservation."""
    t0 = time.perf_counter()
    for _, assays, _ in ORTHO_PROJECTION_SPECS:
        for a in assays:
            low = a.lower()
            for tok in FORBIDDEN_ASSAY_TOKENS:
                assert tok not in low, f"Forbidden combinatorial assay token {tok!r} in {a!r}"

    ortho_maps = _build_ortholog_maps(data_dir, corpus_dir, max_per_gene=MAX_ORTHO_PER_GENE)

    # Load canonical pair_universe grouped per target species (already sorted by gene_a, gene_b).
    pu_df = pl.read_parquet(
        corpus_dir / "pair_universe.parquet", columns=["species", "gene_a", "gene_b", "pair_split"]
    )
    assert pu_df.filter(pl.col("gene_a") >= pl.col("gene_b")).height == 0, "pair_universe is not canonical!"
    pu_by_sp: dict[str, tuple[list[str], list[str]]] = {}
    pu_psplit_by_sp: dict[str, np.ndarray] = {}
    for sp in ALL_SPECIES:
        sub = pu_df.filter(pl.col("species") == sp)
        pu_by_sp[sp] = (sub["gene_a"].to_list(), sub["gene_b"].to_list())
        pu_psplit_by_sp[sp] = sub["pair_split"].to_numpy()
    del pu_df

    # Canonical source gene indices from corpus/genes.parquet.
    genes_df = pl.read_parquet(corpus_dir / "genes.parquet", columns=["species", "gene_id", "split"])
    src_g2i_map: dict[str, dict[str, int]] = {}
    src_split_arr: dict[str, np.ndarray] = {}
    split_code = {"train": 0, "val": 1, "test": 2}
    for src_sp, _, _ in ORTHO_PROJECTION_SPECS:
        sub_g = genes_df.filter(pl.col("species") == src_sp)
        glist = sorted(sub_g["gene_id"].unique().to_list())
        src_g2i_map[src_sp] = {g: i for i, g in enumerate(glist)}
        s_map = dict(sub_g.select("gene_id", "split").unique("gene_id").iter_rows())
        src_split_arr[src_sp] = np.array(
            [split_code.get(s_map.get(g), -1) for g in glist], dtype=np.int8
        )
    tgt_split_map: dict[str, int] = {
        (sp, gid): split_code.get(s, -1)
        for sp, gid, s in genes_df.select("species", "gene_id", "split").unique(["species", "gene_id"]).iter_rows()
    }
    del genes_df, sub_g

    # Precompute candidate ortholog pair expansions once per (src_sp, tgt_sp).
    cand_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for src_sp, _, targets in ORTHO_PROJECTION_SPECS:
        src_g2i = src_g2i_map[src_sp]
        s_sp_arr = src_split_arr[src_sp]
        for tgt_sp in targets:
            pu_ga, pu_gb = pu_by_sp[tgt_sp]
            cand_cache[(src_sp, tgt_sp)] = _build_candidate_ortholog_edges(
                pu_ga, pu_gb, ortho_maps[(tgt_sp, src_sp)], src_g2i
            )
            # Pre-write firewall check on the candidate superset of every source pair that can be projected.
            cp_idx, c_key, _ = cand_cache[(src_sp, tgt_sp)]
            if len(c_key):
                src_lo = (c_key >> np.uint64(32)).astype(np.int64)
                src_hi = (c_key & np.uint64(0xFFFFFFFF)).astype(np.int64)
                s_lo_sp = s_sp_arr[src_lo]
                s_hi_sp = s_sp_arr[src_hi]
                tgt_g_sp_a = np.array([tgt_split_map.get((tgt_sp, g), -1) for g in pu_ga], dtype=np.int8)
                tgt_g_sp_b = np.array([tgt_split_map.get((tgt_sp, g), -1) for g in pu_gb], dtype=np.int8)
                t_lo_sp = tgt_g_sp_a[cp_idx]
                t_hi_sp = tgt_g_sp_b[cp_idx]
                # c_key is canonicalized by source gene index (orientation tracked via cand_swap),
                # so compare {src_lo, src_hi} splits against {tgt_a, tgt_b} splits as an unordered pair.
                ok_edge = ((s_lo_sp == t_lo_sp) & (s_hi_sp == t_hi_sp)) | (
                    (s_lo_sp == t_hi_sp) & (s_hi_sp == t_lo_sp)
                )
                n_bad_edge = int(((~ok_edge) | (s_lo_sp < 0) | (s_hi_sp < 0)).sum())
                assert n_bad_edge == 0, (
                    f"Split firewall violated on candidates {src_sp}->{tgt_sp}: {n_bad_edge} cross-split edges"
                )
                is_tr_pair = pu_psplit_by_sp[tgt_sp][cp_idx] == "train"
                n_tr_bad_src = int(
                    (is_tr_pair & ((s_lo_sp != 0) | (s_hi_sp != 0))).sum()
                )
                assert n_tr_bad_src == 0, (
                    f"Train pair_split received non-train source genes on {src_sp}->{tgt_sp}: {n_tr_bad_src}"
                )
            print(
                f"  [ortho-cand] {src_sp:5s} -> {tgt_sp:5s}: "
                f"{len(cand_cache[(src_sp, tgt_sp)][0]):>9,d} split-matched candidate ortholog-pair edges"
            )

    surf_path = corpus_dir / "pert_pair_surfaces.parquet"
    out_path = corpus_dir / "pert_pair_ortho.parquet"
    total_rows = 0

    with _atomic_parquet_writer(out_path, PERT_PAIR_ORTHO_SCHEMA) as writer:
        for src_sp, assays, targets in ORTHO_PROJECTION_SPECS:
            src_g2i = src_g2i_map[src_sp]
            for assay_id in assays:
                ta = time.perf_counter()
                sdf = (
                    pl.scan_parquet(surf_path)
                    .filter((pl.col("species") == src_sp) & (pl.col("assay_id") == assay_id))
                    .select(["gene_a", "gene_b", *SURFACE_VALUE_COLS])
                    .collect()
                )
                if sdf.height == 0:
                    raise RuntimeError(f"No rows found in pert_pair_surfaces for ({src_sp}, {assay_id})")

                sa = _map_genes_to_idx(sdf["gene_a"].to_list(), src_g2i)
                sb = _map_genes_to_idx(sdf["gene_b"].to_list(), src_g2i)
                ok_s = (sa >= 0) & (sb >= 0) & (sa != sb)
                if not ok_s.all():
                    keep_s = np.flatnonzero(ok_s)
                    sa = sa[keep_s]
                    sb = sb[keep_s]
                    sdf = sdf[keep_s]

                # Canonical key in source index space; track if index ordering flips relative to string gene_a < gene_b.
                # Because src_g2i is sorted alphabetically by gene_id, gene_a < gene_b <=> sa < sb identically.
                assert bool((sa < sb).all()), f"Source gene index order violated string order for {src_sp}/{assay_id}"
                s_keys = (sa.astype(np.uint64) << np.uint64(32)) | sb.astype(np.uint64)
                s_order = np.argsort(s_keys)
                s_keys = s_keys[s_order]

                n_s = len(s_keys)
                s_vals = np.empty((n_s, len(SURFACE_VALUE_COLS)), dtype=np.float32)
                for j, col in enumerate(SURFACE_VALUE_COLS):
                    arr = sdf[col].fill_null(float("nan")).to_numpy().astype(np.float32, copy=False)
                    s_vals[:, j] = arr[s_order]
                del sdf, sa, sb, s_order

                assay_written = 0
                for tgt_sp in targets:
                    cand_pidx, cand_key, cand_swap = cand_cache[(src_sp, tgt_sp)]
                    if len(cand_key) == 0:
                        continue

                    pos = np.searchsorted(s_keys, cand_key)
                    safe_pos = np.minimum(pos, n_s - 1)
                    hit = (pos < n_s) & (s_keys[safe_pos] == cand_key)
                    if not hit.any():
                        continue

                    h_pidx = cand_pidx[hit]
                    h_pos = pos[hit]
                    h_swap = cand_swap[hit]

                    vals = s_vals[h_pos].copy()
                    # CRITICAL ORIENTATION SWAP: when oa > ob, source row is stored as (ob, oa),
                    # so source `_ab` is (ob -> oa) = (gb -> ga) and source `_ba` is (oa -> ob) = (ga -> gb).
                    if h_swap.any():
                        sw_rows = np.flatnonzero(h_swap)
                        for idx_ab, idx_ba in DIRECTED_SWAP_IDX:
                            tmp = vals[sw_rows, idx_ab].copy()
                            vals[sw_rows, idx_ab] = vals[sw_rows, idx_ba]
                            vals[sw_rows, idx_ba] = tmp

                    # h_pidx is already sorted ascending (preserving canonical pair_universe order).
                    uniq_pidx, first_pos, pair_counts = np.unique(
                        h_pidx, return_index=True, return_counts=True
                    )
                    fin = np.isfinite(vals)
                    vals0 = np.where(fin, vals, 0.0).astype(np.float64)
                    sum_vals = np.add.reduceat(vals0, first_pos, axis=0)
                    cnt_vals = np.add.reduceat(fin.astype(np.int32), first_pos, axis=0)

                    any_fin = (cnt_vals > 0).any(axis=1)
                    if not any_fin.all():
                        keep = np.flatnonzero(any_fin)
                        uniq_pidx = uniq_pidx[keep]
                        pair_counts = pair_counts[keep]
                        sum_vals = sum_vals[keep]
                        cnt_vals = cnt_vals[keep]

                    if len(uniq_pidx) == 0:
                        continue

                    mean_vals = np.where(
                        cnt_vals > 0,
                        sum_vals / np.maximum(cnt_vals, 1),
                        np.nan,
                    ).astype(np.float32)

                    pu_ga, pu_gb = pu_by_sp[tgt_sp]
                    n_out = len(uniq_pidx)
                    chunk = 1_000_000
                    for s in range(0, n_out, chunk):
                        e = min(s + chunk, n_out)
                        nb = e - s
                        p_sl = uniq_pidx[s:e]
                        cols_pa: dict[str, pa.Array] = {
                            "species": _pa_const_str(tgt_sp, nb),
                            "source_species": _pa_const_str(src_sp, nb),
                            "assay_id": _pa_const_str(assay_id, nb),
                            "gene_a": pa.array([pu_ga[int(i)] for i in p_sl], type=pa.string()),
                            "gene_b": pa.array([pu_gb[int(i)] for i in p_sl], type=pa.string()),
                            "n_ortho_pairs": pa.array(pair_counts[s:e].astype(np.int16), type=pa.int16()),
                        }
                        for j, cname in enumerate(SURFACE_VALUE_COLS):
                            cols_pa[cname] = _pa_f32(mean_vals[s:e, j], nb)
                        writer.write_table(pa.table(cols_pa, schema=PERT_PAIR_ORTHO_SCHEMA))

                    assay_written += n_out
                    total_rows += n_out

                print(
                    f"  [ortho] {src_sp:5s} / {assay_id:28s}: {assay_written:>9,d} projected rows "
                    f"({time.perf_counter() - ta:.1f}s)"
                )
                del s_keys, s_vals
                gc.collect()

    print(f"[ortho] Wrote {out_path} ({total_rows:,} rows, {time.perf_counter() - t0:.1f}s)")
    return out_path


# ---------------------------------------------------------------------------
# Comprehensive verification & train-only biological sanity diagnostics
# ---------------------------------------------------------------------------


def _safe_auroc(y: np.ndarray, scores: np.ndarray) -> float | None:
    fin = np.isfinite(scores)
    y_f = y[fin]
    s_f = scores[fin]
    n_pos = int((y_f == 1).sum())
    n_neg = int((y_f == 0).sum())
    if n_pos < 5 or n_neg < 5:
        return None
    # Exact rank-based Mann-Whitney U AUROC (no extra sklearn overhead needed).
    order = np.argsort(s_f, kind="mergesort")
    s_sorted = s_f[order]
    y_sorted = y_f[order]
    ranks = np.arange(1, len(s_sorted) + 1, dtype=np.float64)
    # Assign average rank to exact ties.
    diffs = np.flatnonzero(np.diff(s_sorted) != 0)
    starts = np.concatenate(([0], diffs + 1))
    ends = np.concatenate((diffs + 1, [len(s_sorted)]))
    for st, en in zip(starts, ends):
        if en - st > 1:
            ranks[st:en] = 0.5 * (st + 1 + en)
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def verify_biophys_plm_geom(data_dir: Path = DATA_DIR, corpus_dir: Path = CORPUS_DIR) -> dict[str, Any]:
    """Validate biophys_plm_geom.parquet: keys, NULLs, 0 NaN/Inf, symmetry, and train-only AUROCs."""
    path = corpus_dir / "biophys_plm_geom.parquet"
    pu = pl.read_parquet(corpus_dir / "pair_universe.parquet", columns=["species", "gene_a", "gene_b"])
    df = pl.read_parquet(path)

    assert df.height == pu.height, f"Row count mismatch: {df.height} != {pu.height}"
    assert df.filter(pl.col("gene_a") >= pl.col("gene_b")).height == 0, "Non-canonical gene_a >= gene_b found!"
    assert df.select("species", "gene_a", "gene_b").equals(pu), "Exact (species, gene_a, gene_b) mismatch with pair_universe!"
    assert df["is_wgd_pair"].null_count() == 0, "is_wgd_pair contains NULLs!"

    float_cols = [f.name for f in BIOPHYS_PLM_GEOM_SCHEMA if pa.types.is_floating(f.type)]
    for c in float_cols:
        s = df[c]
        n_nan = int(s.is_nan().sum())
        n_inf = int(s.is_infinite().sum())
        assert n_nan == 0 and n_inf == 0, f"{c} has NaN={n_nan}, Inf={n_inf}!"

    # Value bound checks
    for prefix in ("esmc", "saprot"):
        c_cos = df[f"{prefix}_cos"].drop_nulls()
        c_l2 = df[f"{prefix}_l2"].drop_nulls()
        c_c3 = df[f"{prefix}_c3_max"].drop_nulls()
        c_mnn = df[f"{prefix}_recip_mnn"].drop_nulls()
        assert float(c_cos.min()) >= -1.0001 and float(c_cos.max()) <= 1.0001
        assert float(c_l2.min()) >= -1e-6 and float(c_l2.max()) <= 2.0001
        assert float(c_c3.min()) >= -1e-6 and float(c_c3.max()) <= 1.0001
        assert float(c_mnn.min()) >= 2.0 / 33.0 - 1e-5 and float(c_mnn.max()) <= 2.0001

    assert df.filter(pl.col("species") != "scer")["y1000_growth_corr"].null_count() == df.filter(pl.col("species") != "scer").height
    y_nn = df["y1000_growth_corr"].drop_nulls()
    assert float(y_nn.min()) >= -1.0001 and float(y_nn.max()) <= 1.0001
    ex_nn = df["expr_native_corr"].drop_nulls()
    assert float(ex_nn.min()) >= -1.0001 and float(ex_nn.max()) <= 1.0001
    hi_nn = df["hom_ident"].drop_nulls()
    assert float(hi_nn.min()) >= -1e-6 and float(hi_nn.max()) <= 1.0001
    hm_nn = df["hom_iso_margin"].drop_nulls()
    assert float(hm_nn.min()) >= -0.5001 and float(hm_nn.max()) <= 1.0001
    for c in ("expr_pop_corr", "ppi_emb_cos"):
        nn_c = df[c].drop_nulls()
        assert float(nn_c.min()) >= -1.0001 and float(nn_c.max()) <= 1.0001, f"{c} out of [-1, 1]!"
    aa_nn = df["ppi_transfer_aa2"].drop_nulls()
    assert float(aa_nn.min()) >= 0.0, "ppi_transfer_aa2 has negative values!"

    # Independent A <-> B symmetry verification on 500 sampled pairs across species.
    rng = np.random.default_rng(42)
    sym_max_diff = 0.0
    esmc_path = data_dir / "features/plm_esmc_6b.parquet"
    saprot_path = data_dir / "features/plm_saprot_1b.parquet"
    aa_builder = TransferredPPIBuilder(data_dir, corpus_dir)

    # Verify TransferredPPIBuilder's orthology graph contains 0 cross-split or unassigned-split edges.
    sp_split = _load_gene_split_table(corpus_dir)
    ortho_checked = aa_builder._ortho.join(
        sp_split.rename({"species": "species_a", "gene_id": "gene_a", "split": "split_a"}),
        on=["species_a", "gene_a"],
        how="left",
    ).join(
        sp_split.rename({"species": "species_b", "gene_id": "gene_b", "split": "split_b"}),
        on=["species_b", "gene_b"],
        how="left",
    )
    n_bad_ppi_ortho = int(
        ortho_checked.filter(
            pl.col("split_a").is_null()
            | pl.col("split_b").is_null()
            | (pl.col("split_a") != pl.col("split_b"))
        ).height
    )
    assert n_bad_ppi_ortho == 0, f"TransferredPPIBuilder orthology graph has {n_bad_ppi_ortho} cross-split edges!"

    sample_sp = ("human", "scer", "spom")
    checked_sym = 0
    for sp in sample_sp:
        sub = df.filter((pl.col("species") == sp) & pl.col("esmc_cos").is_not_null() & pl.col("saprot_cos").is_not_null())
        k_s = min(200, sub.height)
        idx = rng.choice(sub.height, size=k_s, replace=False)
        s_sub = sub[idx]
        ga = s_sub["gene_a"].to_list()
        gb = s_sub["gene_b"].to_list()
        # Recompute PLM scalars with swapped (gb, ga) and compare to stored (ga, gb).
        for prefix, p_path in (("esmc", esmc_path), ("saprot", saprot_path)):
            rev = _compute_plm_pair_scalars(p_path, sp, gb, ga, k=PLM_TOP_K)
            for suf in ("cos", "l2", "c3_max", "iso_margin", "recip_mnn"):
                stored = s_sub[f"{prefix}_{suf}"].to_numpy()
                recomp = rev[suf]
                assert recomp is not None
                diff = float(np.max(np.abs(stored - recomp)))
                sym_max_diff = max(sym_max_diff, diff)
                assert diff < 1e-6, f"Symmetry violation on {sp} {prefix}_{suf}: max_diff={diff}"
        for col_name, rev_arr in (
            ("expr_pop_corr", _compute_pop_expr_corr(data_dir, sp, gb, ga)),
            ("ppi_emb_cos", _compute_ppi_emb_cos(data_dir, sp, gb, ga)),
            ("ppi_transfer_aa2", aa_builder.pair_scores(sp, gb, ga)),
        ):
            st_arr = s_sub[col_name].fill_null(float("nan")).to_numpy().astype(np.float32)
            assert bool(np.array_equal(np.isfinite(st_arr), np.isfinite(rev_arr))), f"NULL mask asymmetry on {col_name}"
            fin_v = np.isfinite(st_arr)
            if fin_v.any():
                diff = float(np.max(np.abs(st_arr[fin_v] - rev_arr[fin_v])))
                sym_max_diff = max(sym_max_diff, diff)
                assert diff < 1e-5, f"{col_name} symmetry violation on {sp}: max_diff={diff}"
        rev_expr = _compute_native_expr_corr(data_dir, sp, gb, ga)
        st_expr = s_sub["expr_native_corr"].fill_null(float("nan")).to_numpy().astype(np.float32)
        fin_e = np.isfinite(st_expr) | np.isfinite(rev_expr)
        assert bool(np.array_equal(np.isfinite(st_expr), np.isfinite(rev_expr)))
        if fin_e.any():
            diff = float(np.max(np.abs(st_expr[fin_e] - rev_expr[fin_e])))
            sym_max_diff = max(sym_max_diff, diff)
            assert diff < 1e-6, f"Expr symmetry violation on {sp}: max_diff={diff}"
        if sp == "scer":
            rev_y = _compute_y1000_scer_corr(data_dir, gb, ga)
            st_y = s_sub["y1000_growth_corr"].fill_null(float("nan")).to_numpy().astype(np.float32)
            assert bool(np.array_equal(np.isfinite(st_y), np.isfinite(rev_y)))
            fin_y = np.isfinite(st_y)
            if fin_y.any():
                diff = float(np.max(np.abs(st_y[fin_y] - rev_y[fin_y])))
                sym_max_diff = max(sym_max_diff, diff)
                assert diff < 1e-6, f"Y1000 symmetry violation: max_diff={diff}"
        checked_sym += k_s

    # Coverage summary
    cov_summary: dict[str, dict[str, Any]] = {}
    for c in float_cols:
        nn = df.height - df[c].null_count()
        s_nn = df[c].drop_nulls()
        cov_summary[c] = {
            "non_null": int(nn),
            "rate": round(nn / df.height, 4),
            "min": round(float(s_nn.min()), 4) if nn else None,
            "med": round(float(s_nn.median()), 4) if nn else None,
            "max": round(float(s_nn.max()), 4) if nn else None,
        }
    wgd_by_sp = (
        df.filter(pl.col("is_wgd_pair"))
        .group_by("species")
        .len()
        .sort("species")
        .to_dicts()
    )

    # Train-only biological sanity AUROCs (STRICTLY split == 'train' & in_main == True).
    sl_train = (
        pl.scan_parquet(corpus_dir / "sl_screens.parquet")
        .filter((pl.col("split") == "train") & pl.col("in_main"))
        .select("species", "gene_a", "gene_b", "label", "is_paralog")
        .group_by("species", "gene_a", "gene_b")
        .agg(pl.col("label").max().alias("label"), pl.col("is_paralog").any().alias("is_paralog"))
        .collect()
    )
    tr_j = sl_train.join(df, on=["species", "gene_a", "gene_b"], how="left")
    aurocs: dict[str, dict[str, float | None]] = {}
    check_cols = [
        "esmc_iso_margin",
        "esmc_cos",
        "esmc_recip_mnn",
        "saprot_iso_margin",
        "saprot_cos",
        "hom_iso_margin",
        "hom_ident",
        "expr_native_corr",
        "y1000_growth_corr",
    ]
    for sp in ("human", "scer", "spom"):
        sub_all = tr_j.filter(pl.col("species") == sp)
        y_all = sub_all["label"].to_numpy()
        aurocs[f"{sp}_all"] = {
            c: (round(v, 4) if (v := _safe_auroc(y_all, sub_all[c].fill_null(np.nan).to_numpy().astype(np.float64))) is not None else None)
            for c in check_cols
        }
        sub_par = sub_all.filter(pl.col("is_paralog"))
        y_par = sub_par["label"].to_numpy()
        aurocs[f"{sp}_paralog"] = {
            c: (round(v, 4) if (v := _safe_auroc(y_par, sub_par[c].fill_null(np.nan).to_numpy().astype(np.float64))) is not None else None)
            for c in check_cols
        }

    bridge_cov_by_sp: dict[str, dict[str, float]] = {}
    for sp_s in ("human", "scer", "spom"):
        sub_b = df.filter(pl.col("species") == sp_s)
        bridge_cov_by_sp[sp_s] = {
            c: round((sub_b.height - sub_b[c].null_count()) / sub_b.height, 4)
            for c in ("expr_pop_corr", "ppi_emb_cos", "ppi_transfer_aa2")
        }
    print(f"\n[verify-geom] PASS: rows={df.height:,}, 0 NaN/Inf, symmetry checked={checked_sym} (max_diff={sym_max_diff:.2e})")
    print("[verify-geom] New bridge non-null rates (human/scer/spom):", json.dumps(bridge_cov_by_sp, indent=2))
    print("[verify-geom] Coverage:", json.dumps(cov_summary, indent=2))
    print("[verify-geom] WGD pairs by species:", wgd_by_sp)
    print("[verify-geom] Train-only biological sanity AUROC:", json.dumps(aurocs, indent=2))
    return {
        "rows": df.height,
        "sym_checked": checked_sym,
        "sym_max_diff": sym_max_diff,
        "coverage": cov_summary,
        "wgd_by_sp": wgd_by_sp,
        "train_aurocs": aurocs,
    }


def verify_pert_pair_ortho(data_dir: Path = DATA_DIR, corpus_dir: Path = CORPUS_DIR) -> dict[str, Any]:
    """Validate pert_pair_ortho.parquet: split firewall, keys, 0 NaN/Inf, allowlist, 500-pair swap parity, train AUROCs."""
    path = corpus_dir / "pert_pair_ortho.parquet"
    df = pl.read_parquet(path)

    assert df.filter(pl.col("gene_a") >= pl.col("gene_b")).height == 0, "Non-canonical gene_a >= gene_b found!"
    n_uniq = df.select("species", "source_species", "assay_id", "gene_a", "gene_b").unique().height
    assert n_uniq == df.height, f"Duplicate keys in pert_pair_ortho: {df.height - n_uniq}"

    # Verify all keys belong to pair_universe and obey allowlist
    pu = pl.read_parquet(corpus_dir / "pair_universe.parquet", columns=["species", "gene_a", "gene_b"])
    not_in_pu = df.select("species", "gene_a", "gene_b").unique().join(pu, on=["species", "gene_a", "gene_b"], how="anti").height
    assert not_in_pu == 0, f"{not_in_pu} projected pairs are not in pair_universe!"

    allowed_triples = {
        (tgt_sp, src_sp, assay)
        for src_sp, assays, targets in ORTHO_PROJECTION_SPECS
        for assay in assays
        for tgt_sp in targets
    }
    observed_triples = set(df.select("species", "source_species", "assay_id").unique().iter_rows())
    assert observed_triples.issubset(allowed_triples), f"Unexpected triples: {observed_triples - allowed_triples}"

    assert int(df["n_ortho_pairs"].min()) >= 1 and int(df["n_ortho_pairs"].max()) <= MAX_ORTHO_PER_GENE ** 2
    assert df["n_ortho_pairs"].null_count() == 0

    for c in SURFACE_VALUE_COLS:
        s = df[c]
        n_nan = int(s.is_nan().sum())
        n_inf = int(s.is_infinite().sum())
        assert n_nan == 0 and n_inf == 0, f"{c} has NaN={n_nan}, Inf={n_inf}!"

    all_null_rows = df.filter(pl.all_horizontal([pl.col(c).is_null() for c in SURFACE_VALUE_COLS])).height
    assert all_null_rows == 0, f"Found {all_null_rows} all-null rows in pert_pair_ortho!"

    # Post-build split-firewall audit directly on emitted pert_pair_ortho.parquet rows.
    ortho_maps = _build_ortholog_maps(data_dir, corpus_dir, max_per_gene=MAX_ORTHO_PER_GENE)
    genes_sp = pl.read_parquet(corpus_dir / "genes.parquet", columns=["species", "gene_id", "split"])
    sp_map = {
        (r[0], r[1]): r[2]
        for r in genes_sp.select("species", "gene_id", "split").unique(["species", "gene_id"]).iter_rows()
    }
    pu_ps = pl.read_parquet(corpus_dir / "pair_universe.parquet", columns=["species", "gene_a", "gene_b", "pair_split"])
    tgt_j = df.select("species", "source_species", "gene_a", "gene_b").unique().join(
        pu_ps, on=["species", "gene_a", "gene_b"], how="left"
    )
    # Vectorized target split check via polars joins against genes.parquet splits.
    tgt_j = (
        tgt_j.join(
            genes_sp.rename({"gene_id": "gene_a", "split": "sp_a"}),
            on=["species", "gene_a"],
            how="left",
        )
        .join(
            genes_sp.rename({"gene_id": "gene_b", "split": "sp_b"}),
            on=["species", "gene_b"],
            how="left",
        )
    )
    # Target genes must have non-null SLB splits; pair_split == 'train' additionally implies both in 'train'.
    assert (
        tgt_j.filter(
            pl.col("sp_a").is_null()
            | pl.col("sp_b").is_null()
            | (~pl.col("sp_a").is_in(list(VALID_SPLITS)))
            | (~pl.col("sp_b").is_in(list(VALID_SPLITS)))
            | ((pl.col("pair_split") == "train") & ((pl.col("sp_a") != "train") | (pl.col("sp_b") != "train")))
        ).height
        == 0
    ), "Found target pairs in pert_pair_ortho with unassigned target splits or non-train genes in train pairs!"

    human_test_df = pu_ps.filter((pl.col("species") == "human") & (pl.col("pair_split") == "test")).select(
        "gene_a", "gene_b"
    )
    sp_code_map = {None: -1, "train": 0, "val": 1, "test": 2}
    n_train_tgt_rows = int((tgt_j["pair_split"] == "train").sum())
    n_train_src_leak = 0
    n_cross_split_src_leak = 0
    n_human_test_src_in_nonhuman_train = 0
    n_target_pairs_audited = 0
    src_sp_list = [sp for sp, _, _ in ORTHO_PROJECTION_SPECS]
    for src_sp in src_sp_list:
        sub_g_src = genes_sp.filter(pl.col("species") == src_sp)
        glist = sorted(sub_g_src["gene_id"].unique().to_list())
        src_g2i = {g: i for i, g in enumerate(glist)}
        s_map_src = dict(sub_g_src.select("gene_id", "split").unique("gene_id").iter_rows())
        src_g_sp_codes = np.array([sp_code_map.get(s_map_src.get(g), -1) for g in glist], dtype=np.int8)
        for tgt_sp in sorted(df.filter(pl.col("source_species") == src_sp)["species"].unique().to_list()):
            sub_t = tgt_j.filter((pl.col("species") == tgt_sp) & (pl.col("source_species") == src_sp))
            if sub_t.height == 0:
                continue
            pu_ga, pu_gb = sub_t["gene_a"].to_list(), sub_t["gene_b"].to_list()
            cp_idx, c_key, _ = _build_candidate_ortholog_edges(
                pu_ga, pu_gb, ortho_maps[(tgt_sp, src_sp)], src_g2i
            )
            n_target_pairs_audited += sub_t.height
            if len(c_key) == 0:
                continue
            src_lo_idx = (c_key >> np.uint64(32)).astype(np.int64)
            src_hi_idx = (c_key & np.uint64(0xFFFFFFFF)).astype(np.int64)
            s_a_code = src_g_sp_codes[src_lo_idx]
            s_b_code = src_g_sp_codes[src_hi_idx]
            t_a_code = np.array([sp_code_map.get(sp_map.get((tgt_sp, g)), -1) for g in pu_ga], dtype=np.int8)[cp_idx]
            t_b_code = np.array([sp_code_map.get(sp_map.get((tgt_sp, g)), -1) for g in pu_gb], dtype=np.int8)[cp_idx]
            is_tr = sub_t["pair_split"].to_numpy()[cp_idx] == "train"
            ok_e = ((s_a_code == t_a_code) & (s_b_code == t_b_code)) | (
                (s_a_code == t_b_code) & (s_b_code == t_a_code)
            )
            n_cross_split_src_leak += int(((~ok_e) | (s_a_code < 0) | (s_b_code < 0)).sum())
            n_train_src_leak += int((is_tr & ((s_a_code != 0) | (s_b_code != 0))).sum())
            if tgt_sp != "human" and is_tr.any():
                cand_src_df = pl.DataFrame(
                    {
                        "gene_a": np.array(glist, dtype=object)[np.minimum(src_lo_idx, src_hi_idx)][is_tr].tolist(),
                        "gene_b": np.array(glist, dtype=object)[np.maximum(src_lo_idx, src_hi_idx)][is_tr].tolist(),
                    }
                ).unique()
                n_human_test_src_in_nonhuman_train += cand_src_df.join(human_test_df, on=["gene_a", "gene_b"]).height

    assert n_cross_split_src_leak == 0, f"Post-build cross-split source leak: {n_cross_split_src_leak}"
    assert n_train_src_leak == 0, f"Post-build val/test source genes leaked into train pairs: {n_train_src_leak}"
    assert n_human_test_src_in_nonhuman_train == 0, (
        f"Human test SLB pairs projected into nonhuman train rows: {n_human_test_src_in_nonhuman_train}"
    )
    print(
        f"[verify-ortho] Split firewall PASS: {n_target_pairs_audited:,} target-pair/(src_sp) groups audited, "
        f"train target rows={n_train_tgt_rows:,}, cross-split leaks=0, train-source leaks=0, "
        f"human-test-in-nonhuman-train leaks=0"
    )

    # Independent 500-pair directional swap parity & oracle check directly against pert_pair_surfaces.parquet.
    rng = np.random.default_rng(123)

    # Sample 500 rows with at least one asymmetric directed value (cliff_* or recoil_*).
    dir_cols = [c for ab, ba in DIRECTED_SWAP_IDX for c in (SURFACE_VALUE_COLS[ab], SURFACE_VALUE_COLS[ba])]
    has_dir = df.filter(pl.any_horizontal([pl.col(c).is_not_null() for c in dir_cols]))
    assert has_dir.height >= 500, f"Too few directed rows ({has_dir.height}) for 500-pair check!"

    # Stratified sample ensuring multiple source assays, n_ortho_pairs > 1, and reversed ortholog pairs.
    multi = has_dir.filter(pl.col("n_ortho_pairs") >= 2)
    n_multi = min(200, multi.height)
    n_rem = 500 - n_multi
    idx_m = rng.choice(multi.height, size=n_multi, replace=False)
    single = has_dir.filter(pl.col("n_ortho_pairs") == 1)
    idx_s = rng.choice(single.height, size=n_rem, replace=False)
    probe = pl.concat([multi[idx_m], single[idx_s]])

    # Gather every source pair needed for these 500 probe rows from pert_pair_surfaces.parquet.
    needed_src: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for row in probe.select("species", "source_species", "assay_id", "gene_a", "gene_b").iter_rows(named=True):
        omap = ortho_maps[(row["species"], row["source_species"])]
        oa_list = omap.get(row["gene_a"], [])
        ob_list = omap.get(row["gene_b"], [])
        s = needed_src.setdefault((row["source_species"], row["assay_id"]), set())
        for oa in oa_list:
            for ob in ob_list:
                if oa != ob:
                    s.add((oa, ob) if oa < ob else (ob, oa))

    surf_lookup: dict[tuple[str, str, str, str], np.ndarray] = {}
    surf_path = corpus_dir / "pert_pair_surfaces.parquet"
    for (src_sp, assay_id), pair_set in needed_src.items():
        p_df = pl.DataFrame(
            {"gene_a": [p[0] for p in pair_set], "gene_b": [p[1] for p in pair_set]}
        )
        sub_s = (
            pl.scan_parquet(surf_path)
            .filter((pl.col("species") == src_sp) & (pl.col("assay_id") == assay_id))
            .join(p_df.lazy(), on=["gene_a", "gene_b"], how="inner")
            .select(["gene_a", "gene_b", *SURFACE_VALUE_COLS])
            .collect()
        )
        for r in sub_s.iter_rows():
            vals = np.array([np.nan if v is None else float(v) for v in r[2:]], dtype=np.float64)
            surf_lookup[(src_sp, assay_id, r[0], r[1])] = vals

    def _oracle_eval(tgt_sp: str, src_sp: str, assay_id: str, g1: str, g2: str) -> tuple[int, np.ndarray, int]:
        omap = ortho_maps[(tgt_sp, src_sp)]
        o1s = omap.get(g1, [])
        o2s = omap.get(g2, [])
        rows_v: list[np.ndarray] = []
        n_swapped = 0
        for o1 in o1s:
            for o2 in o2s:
                if o1 == o2:
                    continue
                swapped = o1 > o2
                lo, hi = (o2, o1) if swapped else (o1, o2)
                raw = surf_lookup.get((src_sp, assay_id, lo, hi))
                if raw is None:
                    continue
                v = raw.copy()
                if swapped:
                    n_swapped += 1
                    for i_ab, i_ba in DIRECTED_SWAP_IDX:
                        v[i_ab], v[i_ba] = v[i_ba], v[i_ab]
                rows_v.append(v)
        if not rows_v:
            return 0, np.full(len(SURFACE_VALUE_COLS), np.nan), 0
        stack = np.vstack(rows_v)
        fin = np.isfinite(stack)
        cnt = fin.sum(axis=0)
        mean = np.where(cnt > 0, np.where(fin, stack, 0.0).sum(axis=0) / np.maximum(cnt, 1), np.nan)
        return len(rows_v), mean.astype(np.float32), n_swapped

    max_oracle_diff = 0.0
    max_swap_diff = 0.0
    n_with_swapped_ortho = 0
    n_asym_checked = 0
    for r in probe.iter_rows(named=True):
        n_ab, v_ab, n_sw = _oracle_eval(r["species"], r["source_species"], r["assay_id"], r["gene_a"], r["gene_b"])
        n_ba, v_ba, _ = _oracle_eval(r["species"], r["source_species"], r["assay_id"], r["gene_b"], r["gene_a"])
        assert n_ab == r["n_ortho_pairs"] and n_ba == r["n_ortho_pairs"]
        if n_sw > 0:
            n_with_swapped_ortho += 1

        stored = np.array(
            [np.nan if r[c] is None else float(r[c]) for c in SURFACE_VALUE_COLS],
            dtype=np.float32,
        )
        assert bool(np.array_equal(np.isfinite(stored), np.isfinite(v_ab)))
        fin_st = np.isfinite(stored)
        if fin_st.any():
            d = float(np.max(np.abs(stored[fin_st] - v_ab[fin_st])))
            max_oracle_diff = max(max_oracle_diff, d)
            assert d < 1e-6, f"Oracle mismatch on {r['species']}/{r['assay_id']} ({r['gene_a']}, {r['gene_b']}): {d}"

        # Exact directional swap parity: ab(A, B) == ba(B, A), ba(A, B) == ab(B, A), sym(A, B) == sym(B, A).
        for idx_sym in (0, 13):
            assert np.isfinite(v_ab[idx_sym]) == np.isfinite(v_ba[idx_sym])
            if np.isfinite(v_ab[idx_sym]):
                d = abs(float(v_ab[idx_sym]) - float(v_ba[idx_sym]))
                max_swap_diff = max(max_swap_diff, d)
                assert d < 1e-6
        for idx_ab, idx_ba in DIRECTED_SWAP_IDX:
            assert np.isfinite(v_ab[idx_ab]) == np.isfinite(v_ba[idx_ba])
            assert np.isfinite(v_ab[idx_ba]) == np.isfinite(v_ba[idx_ab])
            if np.isfinite(v_ab[idx_ab]):
                d1 = abs(float(v_ab[idx_ab]) - float(v_ba[idx_ba]))
                max_swap_diff = max(max_swap_diff, d1)
                assert d1 < 1e-6
            if np.isfinite(v_ab[idx_ba]):
                d2 = abs(float(v_ab[idx_ba]) - float(v_ba[idx_ab]))
                max_swap_diff = max(max_swap_diff, d2)
                assert d2 < 1e-6
            if np.isfinite(v_ab[idx_ab]) and np.isfinite(v_ab[idx_ba]) and abs(float(v_ab[idx_ab]) - float(v_ab[idx_ba])) > 0.05:
                n_asym_checked += 1

    # Summary table by (source_species, species)
    by_pair = (
        df.group_by("source_species", "species")
        .agg(
            pl.len().alias("rows"),
            pl.col("assay_id").n_unique().alias("assays"),
            pl.col("n_ortho_pairs").mean().round(3).alias("mean_n_ortho"),
        )
        .sort(["source_species", "species"])
        .to_dicts()
    )
    col_nn = {
        c: {"non_null": int(df.height - df[c].null_count()), "rate": round((df.height - df[c].null_count()) / df.height, 4)}
        for c in SURFACE_VALUE_COLS
    }

    # Train-only sanity AUROC on projected signals
    sl_train = (
        pl.scan_parquet(corpus_dir / "sl_screens.parquet")
        .filter((pl.col("split") == "train") & pl.col("in_main"))
        .select("species", "gene_a", "gene_b", "label")
        .group_by("species", "gene_a", "gene_b")
        .agg(pl.col("label").max().alias("label"))
        .collect()
    )
    ortho_aurocs: dict[str, float | None] = {}
    for tgt_sp, src_sp, assay_id, col in (
        ("scer", "human", "depmap_26q1", "gls_coess"),
        ("spom", "human", "depmap_26q1", "gls_coess"),
        ("human", "scer", "yeastphenome_haphom", "profile_corr"),
        ("human", "scer", "hillenmeyer2008_chemgen", "profile_corr"),
        ("human", "spom", "rodriguezlopez2023_phenomics", "profile_corr"),
    ):
        sub_o = df.filter(
            (pl.col("species") == tgt_sp) & (pl.col("source_species") == src_sp) & (pl.col("assay_id") == assay_id)
        ).select("gene_a", "gene_b", col)
        j = sl_train.filter(pl.col("species") == tgt_sp).join(sub_o, on=["gene_a", "gene_b"], how="inner")
        if j.height > 0:
            v = _safe_auroc(j["label"].to_numpy(), j[col].fill_null(np.nan).to_numpy().astype(np.float64))
            ortho_aurocs[f"{src_sp}:{assay_id}->{tgt_sp}.{col} (n={j.height:,})"] = round(v, 4) if v is not None else None

    print(
        f"\n[verify-ortho] PASS: rows={df.height:,}, 0 NaN/Inf, 500-pair directional swap parity PASS "
        f"(oracle_diff={max_oracle_diff:.2e}, swap_diff={max_swap_diff:.2e}, "
        f"with_swapped_ortho={n_with_swapped_ortho}/500, asym_cols_checked={n_asym_checked})"
    )
    print("[verify-ortho] By (source_species, target_species):", json.dumps(by_pair, indent=2))
    print("[verify-ortho] Column non-null rates:", json.dumps(col_nn, indent=2))
    print("[verify-ortho] Train-only biological sanity AUROC:", json.dumps(ortho_aurocs, indent=2))
    return {
        "rows": df.height,
        "by_pair": by_pair,
        "col_nn": col_nn,
        "oracle_diff": max_oracle_diff,
        "swap_diff": max_swap_diff,
        "with_swapped_ortho": n_with_swapped_ortho,
        "asym_cols_checked": n_asym_checked,
        "train_aurocs": ortho_aurocs,
        "train_tgt_rows": n_train_tgt_rows,
        "train_src_leaks": n_train_src_leak,
        "cross_split_src_leaks": n_cross_split_src_leak,
        "human_test_src_in_nonhuman_train": n_human_test_src_in_nonhuman_train,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build biophys_plm_geom.parquet and pert_pair_ortho.parquet")
    ap.add_argument("--only", choices=("plm", "ortho"), default=None, help="Only build/verify one output table")
    ap.add_argument("--geom-only", action="store_true", help="Only build biophys_plm_geom.parquet")
    ap.add_argument("--ortho-only", action="store_true", help="Only build pert_pair_ortho.parquet")
    ap.add_argument("--verify-only", action="store_true", help="Only run verification checks")
    ap.add_argument("--no-verify", action="store_true", help="Skip verification checks after building")
    args = ap.parse_args()

    t0 = time.perf_counter()
    only_geom = args.only == "plm" or args.geom_only
    only_ortho = args.only == "ortho" or args.ortho_only
    do_geom = not only_ortho and not args.verify_only
    do_ortho = not only_geom and not args.verify_only

    if do_geom:
        build_biophys_plm_geom()
    if do_ortho:
        build_pert_pair_ortho()

    if not args.no_verify:
        if not only_ortho:
            verify_biophys_plm_geom()
        if not only_geom:
            verify_pert_pair_ortho()

    print(f"\n[plm_ortho_bridges] Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
