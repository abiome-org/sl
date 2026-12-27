"""Calyx-computed multi-species network route mechanics and complex stoichiometry tables.

Materializes two flat Arrow/Parquet tables in `/home/abiome/projects/sl/data/corpus/`:
1. `biophys_complex_stoich.parquet` — Co-complex Jaccard, NPMI, stoichiometry, and
   intra-assembly BFS distance via `calyx.complex_stoich_pairs(...)` using
   `data/features/complexes.parquet` over all pairs in `pair_universe.parquet` where
   at least one gene belongs to an annotated complex.
2. `biophys_route.parquet` — All 24 `RouteMechanicsResult` outputs over
   `pair_universe.parquet` across all 7 species (`human`, `scer`, `spom`, `bsub`,
   `cele`, `dmel`, `mmus`) on clean, strictly SL-free physical interaction / genomic-
   context pathway graphs (`ppi_physical_union_v3.parquet` + `string_safe_v3.parquet`
   with `safe >= 400`, zero GI/SL or STRING text-mining edges):
   - 15 electrical resistance & Dinic vertex-disjoint max-flow double-KO metrics via
     `calyx.route_mechanics(...)` on each pair's strictly `A <-> B` symmetric,
     Kirchhoff-reduced local pathway subgraph (preserving exact 2-hop parallel bypass
     conductance and vertex-disjoint capacity via `node_caps`).
   - 9 exact whole-interactome geodesic and 2-hop / 3-hop Adamic-Adar & Resource-
     Allocation socket-overlap metrics matching `calyx/pkg/evo/route_mechanics.blood`.
   - Strict Arrow `NULL`s everywhere a gene is absent from the species graph or a
     route metric is undefined (zero NaNs, zero Infs, zero fake `0.0`s).
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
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
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from principia.corpus_build import (  # noqa: E402
    ALL_SPECIES,
    CALYX_PYTHON_DIR,
    CORPUS_DIR,
    DATA_DIR,
)

if str(CALYX_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(CALYX_PYTHON_DIR))

import calyx  # noqa: E402

STRING_SAFE_MIN_SCORE = 400
TOP_COMMON_POLE_CANDIDATES = 6

# Exact 24 RouteMechanicsResult column names in canonical Calyx order.
ROUTE_RESIST_FLOW_FLOAT_COLS: tuple[str, ...] = (
    "r_wt",
    "r_minus_min",
    "r_minus_max",
    "r_minus_ab",
    "resistance_epistasis",
)
ROUTE_CUT_BOOL_COLS: tuple[str, ...] = (
    "any_single_cut",
    "both_single_cut",
    "double_cut_ab",
)
ROUTE_FLOW_INT_COLS: tuple[str, ...] = (
    "flow_wt",
    "flow_minus_min",
    "flow_minus_max",
    "flow_minus_ab",
    "synthetic_cut_gap",
)
ROUTE_FLAG_BOOL_COLS: tuple[str, ...] = (
    "is_series_tandem",
    "is_synthetic_cut",
)
ROUTE_SOCKET_FLOAT_COLS: tuple[str, ...] = (
    "aa_2hop_raw",
    "ra_2hop_raw",
    "aa_2hop_norm",
    "ra_2hop_norm",
    "aa_3hop_raw",
    "ra_3hop_raw",
    "aa_3hop_norm",
    "ra_3hop_norm",
)

# ---------------------------------------------------------------------------
# Arrow NULL & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def _pa_float_array(
    arr: np.ndarray,
    *,
    extra_null_mask: np.ndarray | None = None,
    dtype: pa.DataType = pa.float32(),
) -> pa.Array:
    """Convert numeric array into PyArrow float array where every NaN/Inf is Arrow NULL."""
    np_dt = np.float64 if dtype == pa.float64() else np.float32
    raw = np.asarray(arr, dtype=np.float64)
    casted = raw.astype(np_dt)
    mask = (~np.isfinite(raw)) | (~np.isfinite(casted))
    if extra_null_mask is not None:
        mask = mask | np.asarray(extra_null_mask, dtype=bool)
    if mask.any():
        casted = casted.copy()
        casted[mask] = 0.0
    return pa.array(casted, mask=mask, type=dtype)


def _pa_int_from_float(
    arr: np.ndarray,
    *,
    extra_null_mask: np.ndarray | None = None,
    dtype: pa.DataType = pa.int32(),
) -> pa.Array:
    """Convert float-encoded integer array (NaN -> Arrow NULL) to exact nullable PyArrow Int32."""
    raw = np.asarray(arr, dtype=np.float64)
    mask = ~np.isfinite(raw)
    if extra_null_mask is not None:
        mask = mask | np.asarray(extra_null_mask, dtype=bool)
    vals = np.zeros(raw.shape[0], dtype=np.int32)
    valid = ~mask
    if valid.any():
        vals[valid] = np.rint(raw[valid]).astype(np.int32)
    return pa.array(vals, mask=mask, type=dtype)


def _pa_bool_from_float(
    arr: np.ndarray,
    *,
    extra_null_mask: np.ndarray | None = None,
) -> pa.Array:
    """Convert float-encoded boolean array (NaN -> Arrow NULL) to nullable PyArrow Boolean."""
    raw = np.asarray(arr, dtype=np.float64)
    mask = ~np.isfinite(raw)
    if extra_null_mask is not None:
        mask = mask | np.asarray(extra_null_mask, dtype=bool)
    vals = np.zeros(raw.shape[0], dtype=bool)
    valid = ~mask
    if valid.any():
        vals[valid] = raw[valid] > 0.5
    return pa.array(vals, mask=mask, type=pa.bool_())


def _atomic_write_parquet(table: pa.Table, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, dst)


def verify_parquet_hygiene(path: Path) -> dict[str, Any]:
    """Read back a Parquet file and certify canonical ordering, uniqueness, and zero NaNs/Infs."""
    tbl = pq.read_table(path)
    n_rows = tbl.num_rows
    if n_rows == 0:
        raise AssertionError(f"{path.name} is empty")

    ga = tbl["gene_a"].to_pylist()
    gb = tbl["gene_b"].to_pylist()
    bad_order = sum(1 for a, b in zip(ga, gb) if a is None or b is None or not (a < b))
    if bad_order > 0:
        raise AssertionError(f"{path.name} has {bad_order} rows violating gene_a < gene_b")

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
# 1. Complex Stoichiometry (`biophys_complex_stoich.parquet`)
# ---------------------------------------------------------------------------

_CX_INDPTR: np.ndarray | None = None
_CX_GIDS: np.ndarray | None = None
_CX_STOICH: np.ndarray | None = None


def _cx_worker(pairs_chunk: np.ndarray) -> np.ndarray:
    assert _CX_INDPTR is not None and _CX_GIDS is not None and _CX_STOICH is not None
    res = calyx.complex_stoich_pairs(_CX_INDPTR, _CX_GIDS, _CX_STOICH, pairs_chunk)
    return res.raw


def _build_species_complex_csr(cx_sp: pl.DataFrame) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR complex table `(g2i, indptr, gene_ids, stoich)` for one species."""
    cx_dedup = cx_sp.select(["term", "gene_id"]).unique().sort(["term", "gene_id"])
    genes = sorted(cx_dedup["gene_id"].unique().to_list())
    g2i = {g: i for i, g in enumerate(genes)}

    indptr_list: list[int] = [0]
    gids_list: list[int] = []
    for _, grp in cx_dedup.group_by("term", maintain_order=True):
        for g in grp["gene_id"].to_list():
            gids_list.append(g2i[g])
        indptr_list.append(len(gids_list))

    indptr = np.asarray(indptr_list, dtype=np.uint64)
    gids = np.asarray(gids_list, dtype=np.uint32)
    stoich = np.ones(len(gids_list), dtype=np.float64)
    return g2i, indptr, gids, stoich


def build_complex_stoich_table(
    pu: pl.DataFrame,
    *,
    workers: int = 24,
    out_path: Path = CORPUS_DIR / "biophys_complex_stoich.parquet",
) -> dict[str, Any]:
    """Build `biophys_complex_stoich.parquet` via `calyx.complex_stoich_pairs`."""
    global _CX_INDPTR, _CX_GIDS, _CX_STOICH

    t_start = time.perf_counter()
    cx_all = pl.read_parquet(DATA_DIR / "features/complexes.parquet", columns=["species", "term", "gene_id"])

    # Warm up calyx library before forking workers.
    calyx.complex_stoich_pairs(
        np.array([0, 2], dtype=np.uint64),
        np.array([0, 1], dtype=np.uint32),
        np.array([1.0, 1.0], dtype=np.float64),
        np.array([[0, 1]], dtype=np.uint32),
    )

    tables: list[pa.Table] = []
    sp_stats: dict[str, dict[str, Any]] = {}
    ctx = mp.get_context("fork")

    for sp in ALL_SPECIES:
        cx_sp = cx_all.filter(pl.col("species") == sp)
        if cx_sp.height == 0:
            sp_stats[sp] = {"n_rows": 0, "n_both_in_cx": 0, "same_complex": 0}
            continue

        g2i, indptr, gids, stoich = _build_species_complex_csr(cx_sp)
        n_cx_genes = len(g2i)
        sentinel = np.uint32(n_cx_genes)

        pu_sp = pu.filter(pl.col("species") == sp).select(["gene_a", "gene_b"])
        ga_list = pu_sp["gene_a"].to_list()
        gb_list = pu_sp["gene_b"].to_list()
        ia = np.fromiter((g2i.get(g, n_cx_genes) for g in ga_list), dtype=np.uint32, count=len(ga_list))
        ib = np.fromiter((g2i.get(g, n_cx_genes) for g in gb_list), dtype=np.uint32, count=len(gb_list))

        keep = (ia < sentinel) | (ib < sentinel)
        n_keep = int(keep.sum())
        if n_keep == 0:
            sp_stats[sp] = {"n_rows": 0, "n_both_in_cx": 0, "same_complex": 0}
            continue

        keep_idx = np.flatnonzero(keep)
        pairs_arr = np.column_stack([ia[keep_idx], ib[keep_idx]]).astype(np.uint32, copy=False)
        both_in_cx = (pairs_arr[:, 0] < sentinel) & (pairs_arr[:, 1] < sentinel)

        t_sp = time.perf_counter()
        _CX_INDPTR, _CX_GIDS, _CX_STOICH = indptr, gids, stoich
        chunk_sz = 32_768
        if workers > 1 and n_keep > chunk_sz:
            chunks = [pairs_arr[i : i + chunk_sz] for i in range(0, n_keep, chunk_sz)]
            n_w = min(workers, len(chunks))
            with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
                raw = np.vstack(list(ex.map(_cx_worker, chunks)))
        else:
            raw = calyx.complex_stoich_pairs(indptr, gids, stoich, pairs_arr).raw
        _CX_INDPTR = _CX_GIDS = _CX_STOICH = None
        dt_sp = time.perf_counter() - t_sp

        # Symmetry check on up to 500 pairs for the first species with both-in-cx pairs.
        if sp in ("human", "scer") and int(both_in_cx.sum()) >= 50:
            chk = pairs_arr[both_in_cx][:500]
            r_ab = calyx.complex_stoich_pairs(indptr, gids, stoich, chk).raw
            r_ba = calyx.complex_stoich_pairs(indptr, gids, stoich, chk[:, ::-1]).raw
            if not np.array_equal(np.isnan(r_ab), np.isnan(r_ba)):
                raise AssertionError(f"complex_stoich_pairs NaN asymmetry in {sp}")
            fin = np.isfinite(r_ab)
            if not np.array_equal(r_ab[fin], r_ba[fin]):
                raise AssertionError(f"complex_stoich_pairs value asymmetry in {sp}")

        kept_ga = [ga_list[i] for i in keep_idx]
        kept_gb = [gb_list[i] for i in keep_idx]
        one_absent_mask = ~both_in_cx

        # When only one gene is annotated in complexes, NPMI is mathematically undefined (p=0),
        # so emit Arrow NULL rather than 0.0 (which denotes statistical independence).
        sp_tbl = pa.table(
            {
                "species": pa.array([sp] * n_keep, type=pa.string()),
                "gene_a": pa.array(kept_ga, type=pa.string()),
                "gene_b": pa.array(kept_gb, type=pa.string()),
                "same_complex": _pa_bool_from_float(raw[:, 0]),
                "shared_complex_count": _pa_int_from_float(raw[:, 1]),
                "co_complex_jaccard": _pa_float_array(raw[:, 2], dtype=pa.float32()),
                "subunit_pmi": _pa_float_array(raw[:, 3], extra_null_mask=one_absent_mask, dtype=pa.float32()),
                "min_shared_complex_size": _pa_int_from_float(raw[:, 4]),
                "max_stoich_product": _pa_float_array(raw[:, 5], dtype=pa.float32()),
                "intra_assembly_dist": _pa_int_from_float(raw[:, 6]),
            }
        )
        tables.append(sp_tbl)
        sp_stats[sp] = {
            "n_rows": n_keep,
            "n_both_in_cx": int(both_in_cx.sum()),
            "same_complex": int((raw[:, 0] > 0.5).sum()),
            "dist_non_null": int(np.isfinite(raw[:, 6]).sum()),
            "sec": round(dt_sp, 3),
            "pairs_per_sec": round(n_keep / max(dt_sp, 1e-6), 1),
        }
        print(
            f"[complex_stoich] {sp:5s}: rows={n_keep:9,d} (both_cx={int(both_in_cx.sum()):7,d}, "
            f"same_cx={int((raw[:, 0] > 0.5).sum()):6,d}) in {dt_sp:.2f}s ({n_keep / max(dt_sp, 1e-6):,.0f} pairs/s)",
            flush=True,
        )

    full_tbl = pa.concat_tables(tables)
    _atomic_write_parquet(full_tbl, out_path)
    hyg = verify_parquet_hygiene(out_path)
    elapsed = time.perf_counter() - t_start
    print(
        f"[complex_stoich] wrote {out_path} ({hyg['n_rows']:,d} rows) in {elapsed:.2f}s",
        flush=True,
    )
    return {
        "path": str(out_path),
        "n_rows": hyg["n_rows"],
        "elapsed_sec": round(elapsed, 2),
        "species": sp_stats,
        "null_rates": {k: round(v, 5) for k, v in hyg["null_rates"].items()},
    }


# ---------------------------------------------------------------------------
# 2. Clean SL-Free Physical / Pathway Graph Builder per Species
# ---------------------------------------------------------------------------


def build_species_physical_graph(
    sp: str,
    ppi_all: pl.DataFrame,
    ss_all: pl.DataFrame,
) -> tuple[
    list[str],
    dict[str, int],
    sparse.csr_matrix,
    sparse.csr_matrix,
    np.ndarray,
    list[dict[int, float]],
    list[list[tuple[int, float]]],
]:
    """Build strictly SL-free undirected physical/pathway graph for `sp`.

    Combines `ppi_physical_union_v3` (100% superset of BioGRID-phys-v3, IntAct-v3,
    BioPlex, HuRI, and yeast AP-MS-v3; SL papers already stripped) with genomic-context
    `string_safe_v3` (`safe >= 400`: chromosomal neighborhood/operons, gene fusion,
    phylogenetic cooccurrence; zero text-mining, zero GI/SL).

    Returns `(genes, g2i, adj_bin, cond_mat, deg, nbr_dicts, top_nbrs)`.
    """
    sub_p = ppi_all.filter(pl.col("species") == sp)
    sub_s = ss_all.filter((pl.col("species") == sp) & (pl.col("safe") >= STRING_SAFE_MIN_SCORE))

    eu: list[str] = []
    ev: list[str] = []
    ew_parts: list[np.ndarray] = []

    if sub_p.height > 0:
        misc = sub_p["miscore"].fill_null(0.45).to_numpy().astype(np.float64)
        nsrc = sub_p["n_sources"].fill_null(1).to_numpy().astype(np.float64)
        npub = sub_p["n_pubs"].fill_null(1).to_numpy().astype(np.float64)
        w_ppi = np.clip(misc, 0.25, 1.0) * (1.0 + 0.20 * np.log1p(npub) + 0.20 * np.maximum(nsrc - 1.0, 0.0))
        eu.extend(sub_p["gene_a"].to_list())
        ev.extend(sub_p["gene_b"].to_list())
        ew_parts.append(w_ppi)

    if sub_s.height > 0:
        w_ss = (sub_s["safe"].to_numpy().astype(np.float64) / 1000.0) * 0.50
        eu.extend(sub_s["gene_a"].to_list())
        ev.extend(sub_s["gene_b"].to_list())
        ew_parts.append(w_ss)

    ew = np.concatenate(ew_parts) if ew_parts else np.empty(0, dtype=np.float64)
    genes = sorted(set(eu) | set(ev))
    g2i = {g: i for i, g in enumerate(genes)}
    n = len(genes)

    u = np.fromiter((g2i[a] for a in eu), dtype=np.int32, count=len(eu))
    v = np.fromiter((g2i[b] for b in ev), dtype=np.int32, count=len(ev))
    ok = (u != v) & (ew > 0.0) & np.isfinite(ew)
    u, v, ew = u[ok], v[ok], ew[ok]

    # Coalesce duplicate undirected edges by taking max evidence weight (strictly symmetric).
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    keys = lo.astype(np.int64) * np.int64(n) + hi.astype(np.int64)
    ukeys, inv = np.unique(keys, return_inverse=True)
    wmax = np.zeros(len(ukeys), dtype=np.float64)
    np.maximum.at(wmax, inv, ew)
    u2 = (ukeys // n).astype(np.int32)
    v2 = (ukeys % n).astype(np.int32)

    row = np.concatenate([u2, v2])
    col = np.concatenate([v2, u2])
    val = np.concatenate([wmax, wmax])

    adj_bin = sparse.csr_matrix((np.ones(len(row), dtype=np.float64), (row, col)), shape=(n, n))
    adj_bin.sort_indices()
    deg = np.diff(adj_bin.indptr).astype(np.int64)

    # Symmetric degree-normalized electrical conductance g_uv = w_uv / sqrt(deg(u) * deg(v)).
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1).astype(np.float64))
    g_val = val * inv_sqrt_d[row] * inv_sqrt_d[col]
    cond_mat = sparse.csr_matrix((g_val, (row, col)), shape=(n, n))
    cond_mat.sort_indices()

    indptr = cond_mat.indptr
    indices = cond_mat.indices
    cdata = cond_mat.data
    nbr_dicts: list[dict[int, float]] = [
        dict(zip(indices[indptr[i] : indptr[i + 1]].tolist(), cdata[indptr[i] : indptr[i + 1]].tolist()))
        for i in range(n)
    ]
    top_nbrs: list[list[tuple[int, float]]] = []
    for i in range(n):
        s, e = int(indptr[i]), int(indptr[i + 1])
        if e == s:
            top_nbrs.append([])
        else:
            sub_i = indices[s:e]
            sub_w = cdata[s:e]
            # Descending conductance, tie-breaking by ascending node index for determinism.
            order = np.lexsort((sub_i, -sub_w))
            top_nbrs.append([(int(sub_i[k]), float(sub_w[k])) for k in order])

    return genes, g2i, adj_bin, cond_mat, deg, nbr_dicts, top_nbrs


# ---------------------------------------------------------------------------
# 3. Local Kirchhoff-Reduced `calyx.route_mechanics` + Full-Graph Socket Overlap
# ---------------------------------------------------------------------------

_SRC_SINGLE = np.array([0], dtype=np.uint32)
_SNK_SINGLE = np.array([1], dtype=np.uint32)
_PAIR_23 = np.array([[2, 3]], dtype=np.uint32)

# Read-only worker globals shared via Linux fork COW.
_RT_NBR_DICTS: list[dict[int, float]] | None = None
_RT_TOP_NBRS: list[list[tuple[int, float]]] | None = None
_RT_F_AA: np.ndarray | None = None
_RT_F_RA: np.ndarray | None = None
_RT_AA2_SUM: np.ndarray | None = None
_RT_RA2_SUM: np.ndarray | None = None
_RT_PA: np.ndarray | None = None
_RT_PB: np.ndarray | None = None

_SG_ADJ_BIN: sparse.csr_matrix | None = None
_SG_B_AA: sparse.csr_matrix | None = None
_SG_B_RA: sparse.csr_matrix | None = None
_SG_PAIR_POS: np.ndarray | None = None
_SG_PAIR_OTH: np.ndarray | None = None
_SG_ANC_OFFSETS: np.ndarray | None = None
_SG_UNIQ_ANC: np.ndarray | None = None


def _eval_local_kirchhoff_pair(
    a: int,
    b: int,
    nbr_dicts: list[dict[int, float]],
    top_nbrs: list[list[tuple[int, float]]],
    f_aa: np.ndarray,
    f_ra: np.ndarray,
    aa2_sum: np.ndarray,
    ra2_sum: np.ndarray,
    ip4: np.ndarray,
    ip5: np.ndarray,
    idx_buf: np.ndarray,
    w_buf: np.ndarray,
    caps5: np.ndarray,
    out_row: np.ndarray,
    *,
    canonicalize: bool = True,
) -> None:
    """Evaluate 15 Kirchhoff-reduced local `calyx.route_mechanics` metrics + 4 exact full-graph
    2-hop socket-overlap metrics for `(a, b)` into `out_row` (length 19).

    Layout of `out_row`:
      [0..14]: r_wt, r_minus_min, r_minus_max, r_minus_ab, resistance_epistasis,
               any_single_cut, both_single_cut, double_cut_ab,
               flow_wt, flow_minus_min, flow_minus_max, flow_minus_ab,
               synthetic_cut_gap, is_series_tandem, is_synthetic_cut
      [15..18]: aa_2hop_raw, ra_2hop_raw, aa_2hop_norm, ra_2hop_norm
    """
    if canonicalize and a > b:
        a, b = b, a
    da = nbr_dicts[a]
    db = nbr_dicts[b]
    if not da or not db:
        out_row[:15] = np.nan
        out_row[15:19] = 0.0
        return

    direct_ab = da.get(b, 0.0)
    if len(da) <= len(db):
        common = [u for u in da if u in db]
    else:
        common = [u for u in db if u in da]

    # Exact whole-interactome 2-hop AA & RA (identical to `route_mechanics.blood::raw_2hop_pair`).
    aa2 = 0.0
    ra2 = 0.0
    for u in common:
        aa2 += float(f_aa[u])
        ra2 += float(f_ra[u])
    sa_aa = float(aa2_sum[a])
    sb_aa = float(aa2_sum[b])
    sa_ra = float(ra2_sum[a])
    sb_ra = float(ra2_sum[b])
    out_row[15] = aa2
    out_row[16] = ra2
    out_row[17] = 0.5 * ((aa2 / sa_aa if sa_aa > 1.0e-18 else 0.0) + (aa2 / sb_aa if sb_aa > 1.0e-18 else 0.0))
    out_row[18] = 0.5 * ((ra2 / sa_ra if sa_ra > 1.0e-18 else 0.0) + (ra2 / sb_ra if sb_ra > 1.0e-18 else 0.0))

    # Best private neighbor of a and b (pre-sorted descending by conductance, tie-broken by node id).
    pa_best = -1
    pa_w = 0.0
    for u, w in top_nbrs[a]:
        if u != b and u not in db:
            pa_best = u
            pa_w = w
            break
    pb_best = -1
    pb_w = 0.0
    for u, w in top_nbrs[b]:
        if u != a and u not in da:
            pb_best = u
            pb_w = w
            break

    # Strictly A <-> B symmetric pole selection.
    s_node = -1
    t_node = -1
    if direct_ab > 0.0 and pa_best >= 0 and pb_best >= 0:
        s_node, t_node = pa_best, pb_best
    elif len(common) >= 2:
        scored = [(min(da[u], db[u]), -u, u) for u in common]
        scored.sort(reverse=True)
        cands = [x[2] for x in scored[:TOP_COMMON_POLE_CANDIDATES]]
        found = False
        n_c = len(cands)
        for i in range(n_c):
            ci = cands[i]
            dci = nbr_dicts[ci]
            for j in range(i + 1, n_c):
                cj = cands[j]
                if cj not in dci:
                    s_node, t_node = ci, cj
                    found = True
                    break
            if found:
                break
        if not found:
            s_node, t_node = cands[0], cands[1]
    elif pa_best >= 0 and pb_best >= 0:
        s_node, t_node = pa_best, pb_best
    elif len(common) == 1 and (pa_best >= 0 or pb_best >= 0):
        s_node = common[0]
        if pa_best >= 0 and pb_best >= 0:
            if pa_w > pb_w or (pa_w == pb_w and pa_best < pb_best):
                t_node = pa_best
            else:
                t_node = pb_best
        else:
            t_node = pa_best if pa_best >= 0 else pb_best
    else:
        out_row[:15] = np.nan
        return

    if s_node > t_node:
        s_node, t_node = t_node, s_node

    ds = nbr_dicts[s_node]
    dt = nbr_dicts[t_node]
    g_st = ds.get(t_node, 0.0)
    g_sa = ds.get(a, 0.0)
    g_sb = ds.get(b, 0.0)
    g_ta = dt.get(a, 0.0)
    g_tb = dt.get(b, 0.0)

    # Exact Kirchhoff Star-Mesh reduction over all 2-hop parallel bypass nodes w != a, b between s and t.
    n_bp = 0
    g_bg = 0.0
    if len(ds) <= len(dt):
        for w, gsw in ds.items():
            if w != a and w != b:
                gwt = dt.get(w)
                if gwt is not None:
                    n_bp += 1
                    g_bg += (gsw * gwt) / (gsw + gwt)
    else:
        for w, gwt in dt.items():
            if w != a and w != b:
                gsw = ds.get(w)
                if gsw is not None:
                    n_bp += 1
                    g_bg += (gsw * gwt) / (gsw + gwt)

    has_bg = n_bp > 0 and g_bg > 0.0
    pos = 0
    # Upper-triangle CSR packing for nodes {0=s, 1=t, 2=a, 3=b, [4=W_bg]}:
    # calyx_route_mechanics mirrors u < v automatically when is_directed=False.
    if g_st > 0.0:
        idx_buf[pos] = 1
        w_buf[pos] = g_st
        pos += 1
    if g_sa > 0.0:
        idx_buf[pos] = 2
        w_buf[pos] = g_sa
        pos += 1
    if g_sb > 0.0:
        idx_buf[pos] = 3
        w_buf[pos] = g_sb
        pos += 1
    if has_bg:
        idx_buf[pos] = 4
        w_buf[pos] = 2.0 * g_bg
        pos += 1
    r1 = pos

    if g_ta > 0.0:
        idx_buf[pos] = 2
        w_buf[pos] = g_ta
        pos += 1
    if g_tb > 0.0:
        idx_buf[pos] = 3
        w_buf[pos] = g_tb
        pos += 1
    if has_bg:
        idx_buf[pos] = 4
        w_buf[pos] = 2.0 * g_bg
        pos += 1
    r2 = pos

    if direct_ab > 0.0:
        idx_buf[pos] = 3
        w_buf[pos] = direct_ab
        pos += 1
    r3 = pos

    if r3 == 0:
        out_row[:15] = np.nan
        return

    if has_bg:
        ip5[0] = 0
        ip5[1] = r1
        ip5[2] = r2
        ip5[3] = r3
        ip5[4] = r3
        ip5[5] = r3
        caps5[4] = n_bp
        res = calyx.route_mechanics(
            ip5,
            idx_buf[:r3],
            _SRC_SINGLE,
            _SNK_SINGLE,
            _PAIR_23,
            weights=w_buf[:r3],
            node_caps=caps5,
        )
    else:
        ip4[0] = 0
        ip4[1] = r1
        ip4[2] = r2
        ip4[3] = r3
        ip4[4] = r3
        res = calyx.route_mechanics(
            ip4,
            idx_buf[:r3],
            _SRC_SINGLE,
            _SNK_SINGLE,
            _PAIR_23,
            weights=w_buf[:r3],
        )
    out_row[:15] = res.raw[0, :15]


def _kirchhoff_chunk_worker(span: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    assert (
        _RT_NBR_DICTS is not None
        and _RT_TOP_NBRS is not None
        and _RT_F_AA is not None
        and _RT_F_RA is not None
        and _RT_AA2_SUM is not None
        and _RT_RA2_SUM is not None
        and _RT_PA is not None
        and _RT_PB is not None
    )
    start, end = span
    m = end - start
    out = np.empty((m, 19), dtype=np.float64)
    ip4 = np.zeros(5, dtype=np.uint64)
    ip5 = np.zeros(6, dtype=np.uint64)
    idx_buf = np.zeros(8, dtype=np.uint32)
    w_buf = np.zeros(8, dtype=np.float64)
    caps5 = np.ones(5, dtype=np.uint64)

    pa = _RT_PA
    pb = _RT_PB
    nbr_dicts = _RT_NBR_DICTS
    top_nbrs = _RT_TOP_NBRS
    f_aa = _RT_F_AA
    f_ra = _RT_F_RA
    aa2_sum = _RT_AA2_SUM
    ra2_sum = _RT_RA2_SUM

    for k in range(m):
        _eval_local_kirchhoff_pair(
            int(pa[start + k]),
            int(pb[start + k]),
            nbr_dicts,
            top_nbrs,
            f_aa,
            f_ra,
            aa2_sum,
            ra2_sum,
            ip4,
            ip5,
            idx_buf,
            w_buf,
            caps5,
            out[k],
        )
    return start, end, out


def _diag_3hop_worker(span: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Compute exact diagonal `(B @ B @ A)[u, u]` for node batch `[start, end)`."""
    assert _SG_ADJ_BIN is not None and _SG_B_AA is not None and _SG_B_RA is not None
    start, end = span
    rows = np.arange(start, end, dtype=np.int32)
    w2_aa = (_SG_B_AA[rows] @ _SG_B_AA).toarray()
    w2_ra = (_SG_B_RA[rows] @ _SG_B_RA).toarray()
    indptr = _SG_ADJ_BIN.indptr
    indices = _SG_ADJ_BIN.indices
    m = end - start
    d_aa = np.empty(m, dtype=np.float64)
    d_ra = np.empty(m, dtype=np.float64)
    for local_i, u in enumerate(range(start, end)):
        nbrs = indices[indptr[u] : indptr[u + 1]]
        d_aa[local_i] = float(w2_aa[local_i, nbrs].sum()) if len(nbrs) else 0.0
        d_ra[local_i] = float(w2_ra[local_i, nbrs].sum()) if len(nbrs) else 0.0
    return start, end, d_aa, d_ra


def _bfs_and_3hop_anchor_worker(span: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact full-graph BFS `shortest_path_dist`, `aa_3hop_raw`, and `ra_3hop_raw`
    for a batch of unique anchor nodes `uniq_anc[start:end]`.
    """
    assert (
        _SG_ADJ_BIN is not None
        and _SG_B_AA is not None
        and _SG_B_RA is not None
        and _SG_PAIR_POS is not None
        and _SG_PAIR_OTH is not None
        and _SG_ANC_OFFSETS is not None
        and _SG_UNIQ_ANC is not None
    )
    a_start, a_end = span
    anc_nodes = _SG_UNIQ_ANC[a_start:a_end]

    p_lo = int(_SG_ANC_OFFSETS[a_start])
    p_hi = int(_SG_ANC_OFFSETS[a_end])
    out_pos = _SG_PAIR_POS[p_lo:p_hi].copy()
    m = len(out_pos)
    out_dist = np.empty(m, dtype=np.float64)
    out_aa3 = np.empty(m, dtype=np.float64)
    out_ra3 = np.empty(m, dtype=np.float64)

    dist_rows = shortest_path(_SG_ADJ_BIN, directed=False, unweighted=True, indices=anc_nodes)
    w2_aa = (_SG_B_AA[anc_nodes] @ _SG_B_AA).toarray()
    w2_ra = (_SG_B_RA[anc_nodes] @ _SG_B_RA).toarray()

    adj = _SG_ADJ_BIN
    for local_i in range(len(anc_nodes)):
        g_idx = a_start + local_i
        s0 = int(_SG_ANC_OFFSETS[g_idx])
        s1 = int(_SG_ANC_OFFSETS[g_idx + 1])
        rel0 = s0 - p_lo
        rel1 = s1 - p_lo
        oths = _SG_PAIR_OTH[s0:s1]
        out_dist[rel0:rel1] = dist_rows[local_i, oths]
        # Exact `sum_{y in N(v)} vec2[y]` via C-level CSR SpMV `A[oths] @ vec2`.
        sub_a = adj[oths]
        out_aa3[rel0:rel1] = sub_a @ w2_aa[local_i]
        out_ra3[rel0:rel1] = sub_a @ w2_ra[local_i]

    return out_pos, out_dist, out_aa3, out_ra3


def compute_full_graph_socket_3hop_and_bfs(
    adj_bin: sparse.csr_matrix,
    deg: np.ndarray,
    f_aa: np.ndarray,
    f_ra: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    workers: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact full-graph `shortest_path_dist`, `aa_3hop_raw/norm`, and `ra_3hop_raw/norm`.

    Matches `calyx/pkg/evo/route_mechanics.blood::socket_overlap` to machine precision (~1e-15).
    """
    global _SG_ADJ_BIN, _SG_B_AA, _SG_B_RA
    global _SG_PAIR_POS, _SG_PAIR_OTH, _SG_ANC_OFFSETS, _SG_UNIQ_ANC

    n = adj_bin.shape[0]
    n_pairs = len(pa)
    b_aa = (adj_bin @ sparse.diags(f_aa)).tocsr()
    b_ra = (adj_bin @ sparse.diags(f_ra)).tocsr()

    # Exact 3-hop off-diagonal row sums for ALL nodes: (B @ (B @ deg)) - diag(B @ B @ A).
    deg_f = deg.astype(np.float64)
    tot_aa3 = b_aa @ (b_aa @ deg_f)
    tot_ra3 = b_ra @ (b_ra @ deg_f)

    ctx = mp.get_context("fork")
    _SG_ADJ_BIN = adj_bin
    _SG_B_AA = b_aa
    _SG_B_RA = b_ra

    diag_aa = np.empty(n, dtype=np.float64)
    diag_ra = np.empty(n, dtype=np.float64)
    diag_bsz = 128
    diag_spans = [(i, min(i + diag_bsz, n)) for i in range(0, n, diag_bsz)]
    if workers > 1 and len(diag_spans) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(diag_spans)), mp_context=ctx) as ex:
            for s, e, daa, dra in ex.map(_diag_3hop_worker, diag_spans):
                diag_aa[s:e] = daa
                diag_ra[s:e] = dra
    else:
        for spn in diag_spans:
            s, e, daa, dra = _diag_3hop_worker(spn)
            diag_aa[s:e] = daa
            diag_ra[s:e] = dra

    aa3_row_sum = tot_aa3 - diag_aa
    ra3_row_sum = tot_ra3 - diag_ra

    # Orient each query pair toward its higher-query-degree endpoint to minimize unique anchors.
    qdeg = np.bincount(pa, minlength=n) + np.bincount(pb, minlength=n)
    swap = qdeg[pb] > qdeg[pa]
    anc = np.where(swap, pb, pa).astype(np.int32, copy=False)
    oth = np.where(swap, pa, pb).astype(np.int32, copy=False)

    order = np.argsort(anc, kind="mergesort")
    anc_sorted = anc[order]
    oth_sorted = oth[order]
    uniq_anc, first_idx = np.unique(anc_sorted, return_index=True)
    anc_offsets = np.append(first_idx, n_pairs).astype(np.int64)

    _SG_PAIR_POS = order.astype(np.int64, copy=False)
    _SG_PAIR_OTH = oth_sorted
    _SG_ANC_OFFSETS = anc_offsets
    _SG_UNIQ_ANC = uniq_anc.astype(np.int32, copy=False)

    dist_out = np.full(n_pairs, np.nan, dtype=np.float64)
    aa3_raw = np.zeros(n_pairs, dtype=np.float64)
    ra3_raw = np.zeros(n_pairs, dtype=np.float64)

    anc_bsz = 96
    n_anc = len(uniq_anc)
    anc_spans = [(i, min(i + anc_bsz, n_anc)) for i in range(0, n_anc, anc_bsz)]
    if workers > 1 and len(anc_spans) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(anc_spans)), mp_context=ctx) as ex:
            for pos_c, d_c, aa3_c, ra3_c in ex.map(_bfs_and_3hop_anchor_worker, anc_spans):
                dist_out[pos_c] = d_c
                aa3_raw[pos_c] = aa3_c
                ra3_raw[pos_c] = ra3_c
    else:
        for spn in anc_spans:
            pos_c, d_c, aa3_c, ra3_c = _bfs_and_3hop_anchor_worker(spn)
            dist_out[pos_c] = d_c
            aa3_raw[pos_c] = aa3_c
            ra3_raw[pos_c] = ra3_c

    _SG_ADJ_BIN = _SG_B_AA = _SG_B_RA = None
    _SG_PAIR_POS = _SG_PAIR_OTH = _SG_ANC_OFFSETS = _SG_UNIQ_ANC = None

    # Disconnected shortest paths come back from scipy as +inf; map to NaN -> Arrow NULL.
    dist_out = np.where(np.isfinite(dist_out), dist_out, np.nan)

    sa_aa3 = aa3_row_sum[pa]
    sb_aa3 = aa3_row_sum[pb]
    sa_ra3 = ra3_row_sum[pa]
    sb_ra3 = ra3_row_sum[pb]

    aa3_norm = 0.5 * (
        np.where(sa_aa3 > 1.0e-18, aa3_raw / np.maximum(sa_aa3, 1.0e-30), 0.0)
        + np.where(sb_aa3 > 1.0e-18, aa3_raw / np.maximum(sb_aa3, 1.0e-30), 0.0)
    )
    ra3_norm = 0.5 * (
        np.where(sa_ra3 > 1.0e-18, ra3_raw / np.maximum(sa_ra3, 1.0e-30), 0.0)
        + np.where(sb_ra3 > 1.0e-18, ra3_raw / np.maximum(sb_ra3, 1.0e-30), 0.0)
    )
    return dist_out, aa3_raw, ra3_raw, aa3_norm, ra3_norm


def build_route_mechanics_table(
    pu: pl.DataFrame,
    *,
    workers: int = 24,
    out_path: Path = CORPUS_DIR / "biophys_route.parquet",
) -> dict[str, Any]:
    """Build `biophys_route.parquet` with all 24 `RouteMechanicsResult` outputs across 7 species."""
    global _RT_NBR_DICTS, _RT_TOP_NBRS, _RT_F_AA, _RT_F_RA, _RT_AA2_SUM, _RT_RA2_SUM, _RT_PA, _RT_PB

    t_start = time.perf_counter()
    ppi_all = pl.read_parquet(
        DATA_DIR / "features/ppi_physical_union_v3.parquet",
        columns=["species", "gene_a", "gene_b", "n_sources", "n_pubs", "miscore"],
    )
    ss_all = pl.read_parquet(
        DATA_DIR / "features/string_safe_v3.parquet",
        columns=["species", "gene_a", "gene_b", "safe"],
    )

    # Warm up calyx library in parent before fork().
    calyx.route_mechanics(
        np.array([0, 1, 2, 2], dtype=np.uint64),
        np.array([1, 2], dtype=np.uint32),
        np.array([0], dtype=np.uint32),
        np.array([2], dtype=np.uint32),
        np.array([[1, 2]], dtype=np.uint32),
    )

    tables: list[pa.Table] = []
    sp_stats: dict[str, dict[str, Any]] = {}
    ctx = mp.get_context("fork")

    for sp in ALL_SPECIES:
        t_sp = time.perf_counter()
        genes, g2i, adj_bin, cond_mat, deg, nbr_dicts, top_nbrs = build_species_physical_graph(sp, ppi_all, ss_all)
        n_nodes = len(genes)
        n_edges = int(adj_bin.nnz // 2)

        f_aa = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2).astype(np.float64)), 0.0)
        f_ra = np.where(deg > 0, 1.0 / np.maximum(deg, 1).astype(np.float64), 0.0)
        aa2_sum = adj_bin @ (np.maximum(deg - 1, 0).astype(np.float64) * f_aa)
        ra2_sum = adj_bin @ (np.maximum(deg - 1, 0).astype(np.float64) * f_ra)

        pu_sp = pu.filter(pl.col("species") == sp).select(["gene_a", "gene_b"])
        n_rows = pu_sp.height
        ga_list = pu_sp["gene_a"].to_list()
        gb_list = pu_sp["gene_b"].to_list()
        ia = np.fromiter((g2i.get(g, -1) for g in ga_list), dtype=np.int32, count=n_rows)
        ib = np.fromiter((g2i.get(g, -1) for g in gb_list), dtype=np.int32, count=n_rows)
        valid_mask = (ia >= 0) & (ib >= 0)
        valid_idx = np.flatnonzero(valid_mask)
        n_valid = len(valid_idx)

        pa_v = ia[valid_idx]
        pb_v = ib[valid_idx]

        # Allocate full-length arrays initialized to NaN (absent-gene rows become strict Arrow NULLs).
        rf_19 = np.full((n_rows, 19), np.nan, dtype=np.float64)
        dist_full = np.full(n_rows, np.nan, dtype=np.float64)
        aa3_raw_full = np.full(n_rows, np.nan, dtype=np.float64)
        ra3_raw_full = np.full(n_rows, np.nan, dtype=np.float64)
        aa3_norm_full = np.full(n_rows, np.nan, dtype=np.float64)
        ra3_norm_full = np.full(n_rows, np.nan, dtype=np.float64)

        if n_valid > 0:
            # Stage A: Local Kirchhoff-reduced calyx.route_mechanics (15 cols) + exact 2-hop AA/RA (4 cols).
            t_k = time.perf_counter()
            _RT_NBR_DICTS = nbr_dicts
            _RT_TOP_NBRS = top_nbrs
            _RT_F_AA = f_aa
            _RT_F_RA = f_ra
            _RT_AA2_SUM = aa2_sum
            _RT_RA2_SUM = ra2_sum
            _RT_PA = pa_v
            _RT_PB = pb_v

            chunk_sz = 16_384
            spans = [(i, min(i + chunk_sz, n_valid)) for i in range(0, n_valid, chunk_sz)]
            rf_valid = np.empty((n_valid, 19), dtype=np.float64)
            if workers > 1 and len(spans) > 1:
                with ProcessPoolExecutor(max_workers=min(workers, len(spans)), mp_context=ctx) as ex:
                    for s, e, blk in ex.map(_kirchhoff_chunk_worker, spans):
                        rf_valid[s:e] = blk
            else:
                for spn in spans:
                    s, e, blk = _kirchhoff_chunk_worker(spn)
                    rf_valid[s:e] = blk

            _RT_NBR_DICTS = _RT_TOP_NBRS = None
            _RT_F_AA = _RT_F_RA = _RT_AA2_SUM = _RT_RA2_SUM = None
            _RT_PA = _RT_PB = None
            rf_19[valid_idx] = rf_valid
            del rf_valid
            dt_k = time.perf_counter() - t_k

            # Verify bit-for-bit A <-> B symmetry (WITHOUT canonicalize) on 250 random in-graph pairs.
            rng = np.random.default_rng(20261223)
            n_sym = min(250, n_valid)
            sym_sel = rng.choice(n_valid, size=n_sym, replace=False)
            ip4 = np.zeros(5, dtype=np.uint64)
            ip5 = np.zeros(6, dtype=np.uint64)
            idx_buf = np.zeros(8, dtype=np.uint32)
            w_buf = np.zeros(8, dtype=np.float64)
            caps5 = np.ones(5, dtype=np.uint64)
            r_ab = np.empty(19, dtype=np.float64)
            r_ba = np.empty(19, dtype=np.float64)
            for idx_s in sym_sel:
                ua, ub = int(pa_v[idx_s]), int(pb_v[idx_s])
                _eval_local_kirchhoff_pair(
                    ua, ub, nbr_dicts, top_nbrs, f_aa, f_ra, aa2_sum, ra2_sum,
                    ip4, ip5, idx_buf, w_buf, caps5, r_ab, canonicalize=False,
                )
                _eval_local_kirchhoff_pair(
                    ub, ua, nbr_dicts, top_nbrs, f_aa, f_ra, aa2_sum, ra2_sum,
                    ip4, ip5, idx_buf, w_buf, caps5, r_ba, canonicalize=False,
                )
                if not np.array_equal(np.isnan(r_ab), np.isnan(r_ba)):
                    raise AssertionError(f"route_mechanics NaN asymmetry in {sp} for ({ua}, {ub})")
                fin = np.isfinite(r_ab)
                if fin.any() and not np.allclose(r_ab[fin], r_ba[fin], rtol=1e-12, atol=1e-12):
                    raise AssertionError(f"route_mechanics value asymmetry in {sp} for ({ua}, {ub})")

            # Free per-node Python dicts before launching BFS/3-hop workers to keep RSS minimal.
            del nbr_dicts, top_nbrs, cond_mat
            gc.collect()

            # Stage B: Exact whole-interactome shortest_path_dist + 3-hop AA/RA (5 cols).
            t_sg = time.perf_counter()
            d_v, aa3_r_v, ra3_r_v, aa3_n_v, ra3_n_v = compute_full_graph_socket_3hop_and_bfs(
                adj_bin, deg, f_aa, f_ra, pa_v, pb_v, workers=workers,
            )
            dist_full[valid_idx] = d_v
            aa3_raw_full[valid_idx] = aa3_r_v
            ra3_raw_full[valid_idx] = ra3_r_v
            aa3_norm_full[valid_idx] = aa3_n_v
            ra3_norm_full[valid_idx] = ra3_n_v
            del d_v, aa3_r_v, ra3_r_v, aa3_n_v, ra3_n_v
            dt_sg = time.perf_counter() - t_sg
        else:
            dt_k = dt_sg = 0.0
            del nbr_dicts, top_nbrs, cond_mat

        # Pack strict Arrow table with exact NULL bitmaps (absent-gene rows are NULL on all 24 cols).
        absent_mask = ~valid_mask
        sp_tbl = pa.table(
            {
                "species": pa.array([sp] * n_rows, type=pa.string()),
                "gene_a": pa.array(ga_list, type=pa.string()),
                "gene_b": pa.array(gb_list, type=pa.string()),
                # 15 resistance & vertex-disjoint flow metrics from calyx.route_mechanics
                "r_wt": _pa_float_array(rf_19[:, 0], extra_null_mask=absent_mask),
                "r_minus_min": _pa_float_array(rf_19[:, 1], extra_null_mask=absent_mask),
                "r_minus_max": _pa_float_array(rf_19[:, 2], extra_null_mask=absent_mask),
                "r_minus_ab": _pa_float_array(rf_19[:, 3], extra_null_mask=absent_mask),
                "resistance_epistasis": _pa_float_array(rf_19[:, 4], extra_null_mask=absent_mask),
                "any_single_cut": _pa_bool_from_float(rf_19[:, 5], extra_null_mask=absent_mask),
                "both_single_cut": _pa_bool_from_float(rf_19[:, 6], extra_null_mask=absent_mask),
                "double_cut_ab": _pa_bool_from_float(rf_19[:, 7], extra_null_mask=absent_mask),
                "flow_wt": _pa_int_from_float(rf_19[:, 8], extra_null_mask=absent_mask),
                "flow_minus_min": _pa_int_from_float(rf_19[:, 9], extra_null_mask=absent_mask),
                "flow_minus_max": _pa_int_from_float(rf_19[:, 10], extra_null_mask=absent_mask),
                "flow_minus_ab": _pa_int_from_float(rf_19[:, 11], extra_null_mask=absent_mask),
                "synthetic_cut_gap": _pa_int_from_float(rf_19[:, 12], extra_null_mask=absent_mask),
                "is_series_tandem": _pa_bool_from_float(rf_19[:, 13], extra_null_mask=absent_mask),
                "is_synthetic_cut": _pa_bool_from_float(rf_19[:, 14], extra_null_mask=absent_mask),
                # 9 whole-interactome geodesic & 2-hop/3-hop socket-overlap metrics
                "shortest_path_dist": _pa_int_from_float(dist_full, extra_null_mask=absent_mask),
                "aa_2hop_raw": _pa_float_array(rf_19[:, 15], extra_null_mask=absent_mask),
                "ra_2hop_raw": _pa_float_array(rf_19[:, 16], extra_null_mask=absent_mask),
                "aa_2hop_norm": _pa_float_array(rf_19[:, 17], extra_null_mask=absent_mask),
                "ra_2hop_norm": _pa_float_array(rf_19[:, 18], extra_null_mask=absent_mask),
                "aa_3hop_raw": _pa_float_array(aa3_raw_full, extra_null_mask=absent_mask),
                "ra_3hop_raw": _pa_float_array(ra3_raw_full, extra_null_mask=absent_mask),
                "aa_3hop_norm": _pa_float_array(aa3_norm_full, extra_null_mask=absent_mask),
                "ra_3hop_norm": _pa_float_array(ra3_norm_full, extra_null_mask=absent_mask),
            }
        )
        tables.append(sp_tbl)

        dt_sp = time.perf_counter() - t_sp
        r_wt_nn = int(np.isfinite(rf_19[:, 0]).sum())
        eps_nn = int(np.isfinite(rf_19[:, 4]).sum())
        ser_cnt = int(np.nansum(rf_19[:, 13] > 0.5))
        cut_cnt = int(np.nansum(rf_19[:, 14] > 0.5))
        sp_stats[sp] = {
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "n_rows": n_rows,
            "n_in_graph": n_valid,
            "r_wt_non_null": r_wt_nn,
            "eps_non_null": eps_nn,
            "is_series_tandem": ser_cnt,
            "is_synthetic_cut": cut_cnt,
            "kirchhoff_sec": round(dt_k, 2),
            "socket_bfs_sec": round(dt_sg, 2),
            "total_sec": round(dt_sp, 2),
        }
        print(
            f"[route] {sp:5s}: nodes={n_nodes:5,d} edges={n_edges:7,d} | rows={n_rows:9,d} "
            f"(in_graph={n_valid:9,d} [{100.0 * n_valid / max(n_rows, 1):5.1f}%], "
            f"r_wt={r_wt_nn:9,d}, eps={eps_nn:9,d}, ser={ser_cnt:7,d}, cut={cut_cnt:6,d}) | "
            f"kirch={dt_k:.1f}s bfs+3hop={dt_sg:.1f}s total={dt_sp:.1f}s",
            flush=True,
        )
        del adj_bin, rf_19, dist_full, aa3_raw_full, ra3_raw_full, aa3_norm_full, ra3_norm_full
        gc.collect()

    full_tbl = pa.concat_tables(tables)
    _atomic_write_parquet(full_tbl, out_path)
    hyg = verify_parquet_hygiene(out_path)
    elapsed = time.perf_counter() - t_start
    print(
        f"[route] wrote {out_path} ({hyg['n_rows']:,d} rows) in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "path": str(out_path),
        "n_rows": hyg["n_rows"],
        "elapsed_sec": round(elapsed, 2),
        "species": sp_stats,
        "null_rates": {k: round(v, 5) for k, v in hyg["null_rates"].items()},
    }


# ---------------------------------------------------------------------------
# 4. Benchmark & Train-Only Biological Sanity Report
# ---------------------------------------------------------------------------


def run_benchmark(n_pairs: int = 5000, workers: int = 24) -> None:
    """Benchmark 5,000-pair throughput (1-core & multi-core), symmetry, and exact socket parity."""
    global _RT_NBR_DICTS, _RT_TOP_NBRS, _RT_F_AA, _RT_F_RA, _RT_AA2_SUM, _RT_RA2_SUM, _RT_PA, _RT_PB

    ppi_all = pl.read_parquet(
        DATA_DIR / "features/ppi_physical_union_v3.parquet",
        columns=["species", "gene_a", "gene_b", "n_sources", "n_pubs", "miscore"],
    )
    ss_all = pl.read_parquet(
        DATA_DIR / "features/string_safe_v3.parquet",
        columns=["species", "gene_a", "gene_b", "safe"],
    )
    pu = pl.read_parquet(CORPUS_DIR / "pair_universe.parquet", columns=["species", "gene_a", "gene_b"])

    # 1. Exact full-graph socket_overlap parity vs calyx.route_mechanics on bsub.
    genes_b, g2i_b, adj_b, _, deg_b, nbr_b, top_b = build_species_physical_graph("bsub", ppi_all, ss_all)
    f_aa_b = np.where(deg_b > 1, 1.0 / np.log(np.maximum(deg_b, 2).astype(np.float64)), 0.0)
    f_ra_b = np.where(deg_b > 0, 1.0 / np.maximum(deg_b, 1).astype(np.float64), 0.0)
    aa2_b = adj_b @ (np.maximum(deg_b - 1, 0).astype(np.float64) * f_aa_b)
    ra2_b = adj_b @ (np.maximum(deg_b - 1, 0).astype(np.float64) * f_ra_b)

    rng = np.random.default_rng(77)
    p_chk = rng.integers(0, len(genes_b), size=(40, 2), dtype=np.int32)
    p_chk = p_chk[p_chk[:, 0] != p_chk[:, 1]]
    ref = calyx.route_mechanics(
        adj_b.indptr.astype(np.uint64),
        adj_b.indices.astype(np.uint32),
        np.array([0], dtype=np.uint32),
        np.array([1], dtype=np.uint32),
        p_chk.astype(np.uint32),
    )
    d_got, aa3_r_g, ra3_r_g, aa3_n_g, ra3_n_g = compute_full_graph_socket_3hop_and_bfs(
        adj_b, deg_b, f_aa_b, f_ra_b, p_chk[:, 0], p_chk[:, 1], workers=1,
    )
    assert np.array_equal(np.isnan(d_got), np.isnan(ref.shortest_path_dist))
    fin = np.isfinite(d_got)
    assert np.allclose(d_got[fin], ref.shortest_path_dist[fin], atol=0.0)
    assert np.allclose(aa3_r_g, ref.aa_3hop_raw, rtol=1e-12, atol=1e-12)
    assert np.allclose(ra3_r_g, ref.ra_3hop_raw, rtol=1e-12, atol=1e-12)
    assert np.allclose(aa3_n_g, ref.aa_3hop_norm, rtol=1e-12, atol=1e-12)
    assert np.allclose(ra3_n_g, ref.ra_3hop_norm, rtol=1e-12, atol=1e-12)
    print(f"[bench] full-graph socket_overlap parity vs calyx.route_mechanics on bsub ({len(p_chk)} pairs): EXACT (<1e-12)")

    # 2. Benchmark 5,000 human pairs (single-core & multi-core fork).
    genes_h, g2i_h, adj_h, _, deg_h, nbr_h, top_h = build_species_physical_graph("human", ppi_all, ss_all)
    f_aa_h = np.where(deg_h > 1, 1.0 / np.log(np.maximum(deg_h, 2).astype(np.float64)), 0.0)
    f_ra_h = np.where(deg_h > 0, 1.0 / np.maximum(deg_h, 1).astype(np.float64), 0.0)
    aa2_h = adj_h @ (np.maximum(deg_h - 1, 0).astype(np.float64) * f_aa_h)
    ra2_h = adj_h @ (np.maximum(deg_h - 1, 0).astype(np.float64) * f_ra_h)

    pu_h = pu.filter(pl.col("species") == "human")
    ia = np.fromiter((g2i_h.get(g, -1) for g in pu_h["gene_a"].to_list()), dtype=np.int32, count=pu_h.height)
    ib = np.fromiter((g2i_h.get(g, -1) for g in pu_h["gene_b"].to_list()), dtype=np.int32, count=pu_h.height)
    ok = (ia >= 0) & (ib >= 0)
    idx_ok = np.flatnonzero(ok)
    sel = rng.choice(idx_ok, size=min(n_pairs, len(idx_ok)), replace=False)
    pa_s = ia[sel]
    pb_s = ib[sel]

    _RT_NBR_DICTS = nbr_h
    _RT_TOP_NBRS = top_h
    _RT_F_AA = f_aa_h
    _RT_F_RA = f_ra_h
    _RT_AA2_SUM = aa2_h
    _RT_RA2_SUM = ra2_h
    _RT_PA = pa_s
    _RT_PB = pb_s

    t0 = time.perf_counter()
    _, _, out_1c = _kirchhoff_chunk_worker((0, len(pa_s)))
    dt_1c = time.perf_counter() - t0
    print(f"[bench] human {len(pa_s):,d} pairs (1 core):  {dt_1c:.3f}s ({len(pa_s) / dt_1c:,.0f} pairs/s)")

    ctx = mp.get_context("fork")
    csz = max(1, (len(pa_s) + workers - 1) // workers)
    spans = [(i, min(i + csz, len(pa_s))) for i in range(0, len(pa_s), csz)]
    t1 = time.perf_counter()
    out_mc = np.empty_like(out_1c)
    with ProcessPoolExecutor(max_workers=min(workers, len(spans)), mp_context=ctx) as ex:
        for s, e, blk in ex.map(_kirchhoff_chunk_worker, spans):
            out_mc[s:e] = blk
    dt_mc = time.perf_counter() - t1
    assert np.array_equal(np.isnan(out_1c), np.isnan(out_mc))
    fin_m = np.isfinite(out_1c)
    assert np.array_equal(out_1c[fin_m], out_mc[fin_m])
    print(
        f"[bench] human {len(pa_s):,d} pairs ({workers} cores): {dt_mc:.3f}s "
        f"({len(pa_s) / dt_mc:,.0f} pairs/s) — bit-identical to 1-core"
    )
    _RT_NBR_DICTS = _RT_TOP_NBRS = None
    _RT_F_AA = _RT_F_RA = _RT_AA2_SUM = _RT_RA2_SUM = None
    _RT_PA = _RT_PB = None


def run_biological_sanity_check(
    route_path: Path = CORPUS_DIR / "biophys_route.parquet",
    complex_path: Path = CORPUS_DIR / "biophys_complex_stoich.parquet",
) -> dict[str, Any]:
    """Check biological separation on SLB `train` split (never touching `test`)."""
    sl_tr = (
        pl.read_parquet(
            CORPUS_DIR / "sl_screens.parquet",
            columns=["split", "species", "gene_a", "gene_b", "gi_class", "is_paralog"],
        )
        .filter(pl.col("split") == "train")
        .group_by(["species", "gene_a", "gene_b"])
        .agg([
            pl.col("gi_class").max().alias("max_gi"),
            pl.col("gi_class").min().alias("min_gi"),
            pl.col("is_paralog").any().alias("is_paralog"),
        ])
        .with_columns(
            pl.when(pl.col("max_gi") == 1)
            .then(pl.lit(1))
            .when(pl.col("min_gi") == -1)
            .then(pl.lit(-1))
            .otherwise(pl.lit(0))
            .alias("gi_class")
        )
        .select(["species", "gene_a", "gene_b", "gi_class", "is_paralog"])
    )

    rt = pl.read_parquet(
        route_path,
        columns=[
            "species",
            "gene_a",
            "gene_b",
            "r_wt",
            "resistance_epistasis",
            "synthetic_cut_gap",
            "is_series_tandem",
            "is_synthetic_cut",
            "shortest_path_dist",
            "aa_2hop_norm",
            "aa_3hop_norm",
        ],
    )
    cx = pl.read_parquet(
        complex_path,
        columns=["species", "gene_a", "gene_b", "same_complex", "co_complex_jaccard", "subunit_pmi"],
    )

    joined = sl_tr.join(rt, on=["species", "gene_a", "gene_b"], how="left").join(
        cx, on=["species", "gene_a", "gene_b"], how="left"
    )

    report: dict[str, Any] = {}
    for sp in ("human", "scer", "spom", "bsub"):
        sub = joined.filter(pl.col("species") == sp)
        if sub.height == 0:
            continue
        sp_rep: dict[str, Any] = {}
        slices = {
            "paralog_SL": sub.filter((pl.col("gi_class") == 1) & pl.col("is_paralog")),
            "nonparalog_SL": sub.filter((pl.col("gi_class") == 1) & ~pl.col("is_paralog")),
            "same_complex_BUF": sub.filter((pl.col("gi_class") == -1) & (pl.col("same_complex").fill_null(False))),
            "all_BUF": sub.filter(pl.col("gi_class") == -1),
            "neutral": sub.filter(pl.col("gi_class") == 0),
        }
        print(f"\n[sanity train] === {sp.upper()} ===")
        for label, df_s in slices.items():
            if df_s.height == 0:
                continue
            eps_s = df_s["resistance_epistasis"].drop_nulls()
            ser_s = df_s["is_series_tandem"].drop_nulls()
            cut_s = df_s["is_synthetic_cut"].drop_nulls()
            gap_s = df_s["synthetic_cut_gap"].drop_nulls()
            scx_s = df_s["same_complex"].fill_null(False)
            aa2_s = df_s["aa_2hop_norm"].drop_nulls()
            aa3_s = df_s["aa_3hop_norm"].drop_nulls()
            d_s = df_s["shortest_path_dist"].drop_nulls()
            row_stats = {
                "n": int(df_s.height),
                "eps_med": float(eps_s.median()) if len(eps_s) else None,
                "eps_neg_pct": float((eps_s < -1e-9).mean() * 100.0) if len(eps_s) else None,
                "gap_mean": float(gap_s.mean()) if len(gap_s) else None,
                "series_pct": float(ser_s.mean() * 100.0) if len(ser_s) else None,
                "syncut_pct": float(cut_s.mean() * 100.0) if len(cut_s) else None,
                "same_cx_pct": float(scx_s.mean() * 100.0),
                "dist1_pct": float((d_s == 1).mean() * 100.0) if len(d_s) else None,
                "aa2_norm_mean": float(aa2_s.mean()) if len(aa2_s) else None,
                "aa3_norm_mean": float(aa3_s.mean()) if len(aa3_s) else None,
            }
            sp_rep[label] = row_stats
            eps_str = f"{row_stats['eps_med']:+.4g}" if row_stats["eps_med"] is not None else "NULL"
            gap_str = f"{row_stats['gap_mean']:+.3f}" if row_stats["gap_mean"] is not None else "NULL"
            ser_str = f"{row_stats['series_pct']:5.1f}%" if row_stats["series_pct"] is not None else "  NULL"
            cut_str = f"{row_stats['syncut_pct']:4.1f}%" if row_stats["syncut_pct"] is not None else " NULL"
            aa2_str = f"{row_stats['aa2_norm_mean']:.4f}" if row_stats["aa2_norm_mean"] is not None else "  NULL"
            aa3_str = f"{row_stats['aa3_norm_mean']:.4f}" if row_stats["aa3_norm_mean"] is not None else "  NULL"
            print(
                f"  {label:18s} (n={df_s.height:7,d}): eps_med={eps_str:>9s} | gap={gap_str:>7s} | "
                f"ser={ser_str} | cut={cut_str} | same_cx={row_stats['same_cx_pct']:5.1f}% | "
                f"aa2={aa2_str} aa3={aa3_str}"
            )
        report[sp] = sp_rep
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Build biophys_route.parquet and biophys_complex_stoich.parquet via Calyx.")
    parser.add_argument("--workers", type=int, default=24, help="Forked worker processes (default: 24)")
    parser.add_argument("--only", choices=("all", "route", "complex"), default="all")
    parser.add_argument("--exclude-cross", action="store_true", help="Exclude pair_split == 'cross' rows")
    parser.add_argument("--benchmark", type=int, default=0, help="Run N-pair benchmark and exit")
    parser.add_argument("--skip-sanity", action="store_true", help="Skip train-split biological sanity check")
    args = parser.parse_args()

    if args.benchmark > 0:
        run_benchmark(n_pairs=args.benchmark, workers=args.workers)
        return

    pu = pl.read_parquet(CORPUS_DIR / "pair_universe.parquet", columns=["species", "gene_a", "gene_b", "pair_split"])
    if args.exclude_cross:
        pu = pu.filter(pl.col("pair_split") != "cross")
    pu = pu.select(["species", "gene_a", "gene_b"]).sort(["species", "gene_a", "gene_b"])
    print(f"[route_calyx] loaded pair_universe: {pu.height:,d} canonical pairs (workers={args.workers})", flush=True)

    summary: dict[str, Any] = {}
    if args.only in ("all", "complex"):
        summary["complex_stoich"] = build_complex_stoich_table(pu, workers=args.workers)
    if args.only in ("all", "route"):
        summary["route"] = build_route_mechanics_table(pu, workers=args.workers)
    if args.only == "all" and not args.skip_sanity:
        summary["sanity_train"] = run_biological_sanity_check()

    print("\n=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
