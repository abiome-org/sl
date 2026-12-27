"""Calyx-computed 3D structural biophysics and backup-homolog tables.

Materializes five flat Arrow/Parquet tables in `/home/abiome/projects/sl/data/corpus/`:
1. `biophys_heteromer.parquet` — Direct A:B heteromer physical interface separation via
   `calyx.heteromer_features(...)` for all verified co-occurring heteromer gene pairs in
   `pdb_complex_chains.parquet` (canonical `gene_a < gene_b`).
2. `biophys_assembly.parquet` — Multi-subunit GNM/ANM/PRS/Fiedler/Voronoi assembly
   coupling via `calyx.assembly_coupling(...)` across staged multi-chain PDB assemblies.
3. `biophys_pocket.parquet` — All-atom active-site/pocket equivalence via
   `calyx.pocket_equivalence(...)` across homologous/paralogous AFDB v6 monomer pairs.
4. `biophys_swap.parquet` — Directed (`A->B` and `B->A`) and reciprocal in-silico
   partner-swap binding energetics via `calyx.partner_swap_ddg(...)`.
5. `backups.parquet` — Per-gene top-K (`K=8`) structural/homolog backup table across all
   7 species unifying `paralog_diamond`, `paralog_ensembl`, `biophys_pocket`,
   `biophys_swap`, and `calyx.tmalign_ca(...)`.

Every missing/non-applicable/non-finite numeric value is emitted as a strict Arrow NULL
(zero NaNs, zero Infs, zero fake 0.0s).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

_SRC_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from principia.corpus_build import (  # noqa: E402
    ALL_SPECIES,
    CALYX_PYTHON_DIR,
    CORPUS_DIR,
    DATA_DIR,
)

if str(CALYX_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(CALYX_PYTHON_DIR))

import calyx  # noqa: E402

WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "H2O"})

# Bondi (1964) van der Waals radii (A) matching `calyx/pkg/chem` + `pkg/geom/model.blood`.
BONDI_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "SE": 1.90,
    "BR": 1.85,
    "I": 1.98,
    "MG": 1.73,
    "CA": 2.31,
    "MN": 1.61,
    "FE": 1.56,
    "CO": 1.52,
    "NI": 1.63,
    "CU": 1.40,
    "ZN": 1.39,
    "NA": 2.27,
    "K": 2.75,
}

RESOLU_PATH = CORPUS_DIR / "_structures/_meta/resolu.idx"
MANIFEST_PATH = CORPUS_DIR / "structures_manifest.parquet"
PDB_CHAINS_PATH = CORPUS_DIR / "pdb_complex_chains.parquet"

HETEROMER_OUT = CORPUS_DIR / "biophys_heteromer.parquet"
ASSEMBLY_OUT = CORPUS_DIR / "biophys_assembly.parquet"
POCKET_OUT = CORPUS_DIR / "biophys_pocket.parquet"
SWAP_OUT = CORPUS_DIR / "biophys_swap.parquet"
BACKUPS_OUT = CORPUS_DIR / "backups.parquet"


# ---------------------------------------------------------------------------
# Logging, Arrow NULL Hygiene, and Atomic I/O
# ---------------------------------------------------------------------------


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _worker_init(nice_val: int) -> None:
    if nice_val > 0:
        try:
            os.nice(nice_val)
        except OSError:
            pass


def _pa_float32(arr: np.ndarray, *, extra_null_mask: np.ndarray | None = None) -> pa.Array:
    raw = np.asarray(arr, dtype=np.float64)
    casted = raw.astype(np.float32)
    mask = (~np.isfinite(raw)) | (~np.isfinite(casted))
    if extra_null_mask is not None:
        mask = mask | np.asarray(extra_null_mask, dtype=bool)
    if mask.any():
        casted = casted.copy()
        casted[mask] = 0.0
    return pa.array(casted, mask=mask, type=pa.float32())


def _pa_bool(vals: list[bool | None] | np.ndarray, *, null_mask: np.ndarray | None = None) -> pa.Array:
    if isinstance(vals, np.ndarray):
        arr = vals.astype(bool)
        if null_mask is not None:
            mask = np.asarray(null_mask, dtype=bool)
            if mask.any():
                arr = arr.copy()
                arr[mask] = False
            return pa.array(arr, mask=mask, type=pa.bool_())
        return pa.array(arr, type=pa.bool_())
    return pa.array(vals, type=pa.bool_())


def _pa_int32(vals: np.ndarray | list[int | None], *, null_mask: np.ndarray | None = None) -> pa.Array:
    if isinstance(vals, np.ndarray):
        arr = vals.astype(np.int32)
        if null_mask is not None:
            mask = np.asarray(null_mask, dtype=bool)
            if mask.any():
                arr = arr.copy()
                arr[mask] = 0
            return pa.array(arr, mask=mask, type=pa.int32())
        return pa.array(arr, type=pa.int32())
    return pa.array(vals, type=pa.int32())


def _atomic_write_parquet(table: pa.Table, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, dst)


def verify_table_hygiene(
    path: Path,
    expected_schema: list[tuple[str, pa.DataType]],
    *,
    is_pair_table: bool = True,
) -> dict[str, Any]:
    """Read back a Parquet file and assert exact schema, key invariants, and zero NaN/Inf."""
    tbl = pq.read_table(path)
    actual_schema = [(f.name, f.type) for f in tbl.schema]
    if actual_schema != expected_schema:
        raise AssertionError(f"{path.name} schema mismatch:\n  actual:   {actual_schema}\n  expected: {expected_schema}")

    n_rows = tbl.num_rows
    if n_rows == 0:
        raise AssertionError(f"{path.name} is empty")

    if is_pair_table:
        sp = tbl["species"].to_pylist()
        ga = tbl["gene_a"].to_pylist()
        gb = tbl["gene_b"].to_pylist()
        bad_order = sum(1 for a, b in zip(ga, gb) if a is None or b is None or not (a < b))
        if bad_order > 0:
            raise AssertionError(f"{path.name} has {bad_order} rows violating gene_a < gene_b")
        n_uniq = len(set(zip(sp, ga, gb)))
        if n_uniq != n_rows:
            raise AssertionError(f"{path.name} has duplicate (species, gene_a, gene_b) keys: {n_rows} vs {n_uniq}")
    else:
        sp = tbl["species"].to_pylist()
        g = tbl["gene_id"].to_pylist()
        b = tbl["backup_gene_id"].to_pylist()
        rk = tbl["rank"].to_pylist()
        bad_self = sum(1 for x, y in zip(g, b) if x is None or y is None or x == y)
        if bad_self > 0:
            raise AssertionError(f"{path.name} has {bad_self} self-backup rows")
        bad_rk = sum(1 for r in rk if r is None or not (0 <= r <= 7))
        if bad_rk > 0:
            raise AssertionError(f"{path.name} has {bad_rk} rows with rank outside 0..7")
        n_uniq = len(set(zip(sp, g, b)))
        if n_uniq != n_rows:
            raise AssertionError(f"{path.name} has duplicate (species, gene_id, backup_gene_id) rows")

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
        raise AssertionError(f"{path.name} has NaN/Inf in non-null floats: {bad_cols}")

    return {"n_rows": n_rows, "null_rates": null_rates}


# ---------------------------------------------------------------------------
# Shared PDB / AFDB Parsing Helpers
# ---------------------------------------------------------------------------


def load_pdb_resolutions(resolu_path: Path = RESOLU_PATH) -> dict[str, float]:
    res_map: dict[str, float] = {}
    if not resolu_path.exists():
        return res_map
    with open(resolu_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if ";" not in line:
                continue
            parts = line.split(";")
            if len(parts) != 2:
                continue
            pid = parts[0].strip().lower()
            if len(pid) != 4:
                continue
            try:
                v = float(parts[1].strip())
                res_map[pid] = v if v > 0.0 else 99.0
            except ValueError:
                pass
    return res_map


def split_pdb_chains_model1(raw: bytes, keep_chains: set[str] | None = None) -> dict[str, bytes]:
    """Split MODEL 1 protein ATOM lines by 1-char chain ID (matches Calyx Model.from_pdb_text)."""
    by_ch: dict[str, list[bytes]] = {}
    for line in raw.splitlines(keepends=True):
        if line.startswith(b"ENDMDL"):
            break
        if not line.startswith(b"ATOM  ") or len(line) < 54:
            continue
        if line[16:17] not in (b" ", b"A"):
            continue
        ch = line[21:22].decode("ascii", errors="ignore").strip()
        if not ch or (keep_chains is not None and ch not in keep_chains):
            continue
        by_ch.setdefault(ch, []).append(line)
    return {ch: b"".join(lines) for ch, lines in by_ch.items()}


def filter_afdb_plddt(raw: bytes, min_plddt: float = 50.0, min_residues: int = 40) -> bytes:
    """Drop low-confidence disordered AFDB residues (B-factor/pLDDT < threshold) with graceful fallback."""
    if min_plddt <= 0.0:
        return raw

    def _keep_above(thr: float) -> tuple[bytes, int]:
        kept: list[bytes] = []
        n_ca = 0
        for line in raw.splitlines(keepends=True):
            if line.startswith(b"ENDMDL"):
                break
            if not line.startswith(b"ATOM  ") or len(line) < 66:
                continue
            try:
                bfac = float(line[60:66])
            except ValueError:
                bfac = 100.0
            if bfac >= thr:
                kept.append(line)
                if line[12:16].strip() == b"CA":
                    n_ca += 1
        return b"".join(kept), n_ca

    out, n_ca = _keep_above(min_plddt)
    if n_ca >= min_residues:
        return out
    if min_plddt > 50.0:
        out50, n_ca50 = _keep_above(50.0)
        if n_ca50 >= min_residues:
            return out50
    return raw


def parse_pdb_ca_and_heavy(
    raw: bytes,
    keep_chains: list[str],
    *,
    need_heavy: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Parse MODEL 1 protein CA coordinates and optional heavy-atom (xyz, bondi_radius) per chain."""
    keep_set = set(keep_chains)
    ca_by_ch: dict[str, list[tuple[float, float, float]]] = {c: [] for c in keep_set}
    heavy_xyz_by_ch: dict[str, list[tuple[float, float, float]]] = {c: [] for c in keep_set}
    heavy_rad_by_ch: dict[str, list[float]] = {c: [] for c in keep_set}
    seen_ca: set[tuple[str, bytes]] = set()

    for line in raw.splitlines():
        if line.startswith(b"ENDMDL"):
            break
        if not line.startswith(b"ATOM  ") or len(line) < 54:
            continue
        if line[16:17] not in (b" ", b"A"):
            continue
        ch = line[21:22].decode("ascii", errors="ignore").strip()
        if ch not in keep_set:
            continue
        resname = line[17:20].strip().decode("ascii", errors="ignore")
        if resname in WATER_RESNAMES:
            continue
        aname = line[12:16].strip().decode("ascii", errors="ignore")
        esym = line[76:78].strip().decode("ascii", errors="ignore").upper() if len(line) >= 78 else ""
        if not esym:
            esym = aname[:1].upper()
        if esym == "H":
            continue
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        if need_heavy:
            heavy_xyz_by_ch[ch].append((x, y, z))
            heavy_rad_by_ch[ch].append(BONDI_RADII.get(esym, 1.70))
        if aname == "CA":
            rk = (ch, line[22:27])
            if rk not in seen_ca:
                seen_ca.add(rk)
                ca_by_ch[ch].append((x, y, z))

    ca_out = {c: np.asarray(v, dtype=np.float64) for c, v in ca_by_ch.items() if v}
    heavy_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if need_heavy:
        for c in ca_out:
            heavy_out[c] = (
                np.asarray(heavy_xyz_by_ch[c], dtype=np.float32),
                np.asarray(heavy_rad_by_ch[c], dtype=np.float32),
            )
    return ca_out, heavy_out


def extract_afdb_ca(path: str | Path) -> np.ndarray:
    """Extract `(N, 3)` float32 CA coordinates from a staged AFDB `.pdb.gz` monomer."""
    raw = gzip.decompress(Path(path).read_bytes())
    pts: list[tuple[float, float, float]] = []
    seen: set[bytes] = set()
    for line in raw.splitlines():
        if line.startswith(b"ENDMDL"):
            break
        if not line.startswith(b"ATOM  ") or len(line) < 54:
            continue
        if line[16:17] not in (b" ", b"A"):
            continue
        if line[12:16].strip() != b"CA":
            continue
        rk = line[22:27]
        if rk in seen:
            continue
        seen.add(rk)
        pts.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return np.asarray(pts, dtype=np.float32) if pts else np.empty((0, 3), dtype=np.float32)


def _count_ca_contacts(xa: np.ndarray, xb: np.ndarray, cutoff: float = 10.0) -> tuple[int, float]:
    """Return `(n_ca_pairs_within_cutoff, min_ca_dist)` using fast bounding-box + cKDTree."""
    if len(xa) == 0 or len(xb) == 0:
        return 0, 999.0
    if (
        xa[:, 0].max() + cutoff < xb[:, 0].min()
        or xb[:, 0].max() + cutoff < xa[:, 0].min()
        or xa[:, 1].max() + cutoff < xb[:, 1].min()
        or xb[:, 1].max() + cutoff < xa[:, 1].min()
        or xa[:, 2].max() + cutoff < xb[:, 2].min()
        or xb[:, 2].max() + cutoff < xa[:, 2].min()
    ):
        return 0, 999.0
    ta = cKDTree(xa)
    tb = cKDTree(xb)
    n_c = int(ta.count_neighbors(tb, r=cutoff))
    if n_c == 0:
        dists, _ = tb.query(xa, k=1)
        return 0, float(np.min(dists))
    dists, _ = tb.query(xa, k=1, distance_upper_bound=cutoff)
    return n_c, float(np.min(dists))


# ---------------------------------------------------------------------------
# Pre-Index: Contact-Aware PDB Complex Index (shared by Heteromer, Assembly, Swap)
# ---------------------------------------------------------------------------


def _scan_one_pdb_contacts(
    task: tuple[str, str, list[tuple[str, str, str]], float],
) -> tuple[str, int, list[tuple[str, str, str, str, str, str, int, int, int, float, float]]]:
    """Scan one staged PDB biological assembly and measure inter-chain CA contacts."""
    pid, path, entries, res_val = task
    keep_chains = sorted({ch for _, _, ch in entries})
    raw = gzip.decompress(Path(path).read_bytes())
    ca_by_ch, _ = parse_pdb_ca_and_heavy(raw, keep_chains, need_heavy=False)
    total_ca = sum(len(v) for v in ca_by_ch.values())

    by_sp: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sp, gene, ch in entries:
        if ch in ca_by_ch:
            by_sp[sp].append((gene, ch))

    pair_rows: list[tuple[str, str, str, str, str, str, int, int, int, float, float]] = []
    for sp, items in by_sp.items():
        n = len(items)
        for i in range(n):
            ga, ca = items[i]
            xa = ca_by_ch[ca]
            for j in range(i + 1, n):
                gb, cb = items[j]
                if ga == gb:
                    continue
                xb = ca_by_ch[cb]
                n_c, min_d = _count_ca_contacts(xa, xb, cutoff=10.0)
                if ga < gb:
                    pair_rows.append((sp, ga, gb, pid, ca, cb, len(xa), len(xb), n_c, min_d, res_val))
                else:
                    pair_rows.append((sp, gb, ga, pid, cb, ca, len(xb), len(xa), n_c, min_d, res_val))
    return pid, total_ca, pair_rows


def build_pdb_contact_index(
    chains_df: pl.DataFrame,
    res_map: dict[str, float],
    *,
    workers: int = 24,
    nice_val: int = 5,
) -> tuple[pl.DataFrame, dict[str, str], dict[str, int]]:
    """Scan all staged multi-chain PDBs once to measure inter-chain CA contacts and sizes.

    Returns:
      - `pair_candidates`: DataFrame of all `(species, gene_a, gene_b, pdb_id, chain_a, chain_b,
        len_a, len_b, n_contacts_10a, min_ca_dist, resolution)` with `gene_a < gene_b`
      - `pdb_paths`: `{pdb_id: path}`
      - `pdb_total_ca`: `{pdb_id: n_mapped_ca}`
    """
    t0 = time.perf_counter()
    pdb_paths: dict[str, str] = {}
    by_pdb: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for row in chains_df.select("pdb_id", "path", "species", "gene_id", "chain_id").iter_rows():
        pid, path, sp, g, ch = row
        pdb_paths[pid] = path
        by_pdb[pid].append((sp, g, ch))

    tasks = [(pid, pdb_paths[pid], entries, res_map.get(pid, 99.0)) for pid, entries in by_pdb.items()]
    all_rows: list[tuple[str, str, str, str, str, str, int, int, int, float, float]] = []
    pdb_total_ca: dict[str, int] = {}

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(nice_val,),
    ) as ex:
        for pid, tot_ca, rows in ex.map(_scan_one_pdb_contacts, tasks, chunksize=16):
            pdb_total_ca[pid] = tot_ca
            all_rows.extend(rows)

    df = pl.DataFrame(
        all_rows,
        orient="row",
        schema={
            "species": pl.String,
            "gene_a": pl.String,
            "gene_b": pl.String,
            "pdb_id": pl.String,
            "chain_a": pl.String,
            "chain_b": pl.String,
            "len_a": pl.Int32,
            "len_b": pl.Int32,
            "n_contacts_10a": pl.Int32,
            "min_ca_dist": pl.Float32,
            "resolution": pl.Float32,
        },
    )
    _log(
        f"Indexed {len(tasks)} PDB assemblies in {time.perf_counter() - t0:.1f}s: "
        f"{len(df)} chain-pair instances -> {df.select('species', 'gene_a', 'gene_b').n_unique()} unique gene pairs"
    )
    return df, pdb_paths, pdb_total_ca


def select_best_pdb_per_pair(pair_candidates: pl.DataFrame) -> pl.DataFrame:
    """Pick the single best `(pdb_id, chain_a, chain_b)` per unique `(species, gene_a, gene_b)`.

    Prioritizes directly contacting chains (`n_contacts_10a > 0`), high resolution (`<= 3.5 A`),
    strongest contact interface, and highest residue coverage.
    """
    return (
        pair_candidates.with_columns(
            (pl.col("n_contacts_10a") > 0).alias("_has_contact"),
            (pl.col("resolution") <= 3.5).alias("_hi_res"),
            (pl.col("resolution") * 2.0).round().alias("_res_bin"),
            (pl.col("len_a") + pl.col("len_b")).alias("_cov"),
        )
        .sort(
            [
                "species",
                "gene_a",
                "gene_b",
                "_has_contact",
                "_hi_res",
                "_res_bin",
                "n_contacts_10a",
                "_cov",
                "resolution",
                "pdb_id",
                "chain_a",
                "chain_b",
            ],
            descending=[False, False, False, True, True, False, True, True, False, False, False, False],
        )
        .unique(subset=["species", "gene_a", "gene_b"], keep="first")
        .drop(["_has_contact", "_hi_res", "_res_bin", "_cov"])
        .sort(["species", "gene_a", "gene_b"])
    )


# ---------------------------------------------------------------------------
# 1. `biophys_heteromer.parquet`
# ---------------------------------------------------------------------------

HETEROMER_SCHEMA: list[tuple[str, pa.DataType]] = [
    ("species", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("pdb_id", pa.string()),
    ("interface_bsa", pa.float32()),
    ("interface_bsa_frac", pa.float32()),
    ("voronoi_contact_area", pa.float32()),
    ("dg_bind_ab", pa.float32()),
    ("has_dca", pa.bool_()),
    ("inter_dca_mean_contact", pa.float32()),
    ("inter_dca_max", pa.float32()),
    ("inter_dca_enrichment", pa.float32()),
    ("anm_inter_dccm_mean", pa.float32()),
    ("prs_inter_bidir_mean", pa.float32()),
    ("obligate_score", pa.float32()),
    ("het_vs_backup_margin", pa.float32()),
]


def _heteromer_pdb_worker(
    task: tuple[str, str, list[tuple[str, str, str, str, str]], int],
) -> list[tuple[str, str, str, str, np.ndarray, bool]]:
    """Run `calyx.heteromer_features` for all selected pairs belonging to one PDB complex."""
    pid, path, pairs, anm_n_modes = task
    keep_chains = {ca for _, _, _, ca, _ in pairs} | {cb for _, _, _, _, cb in pairs}
    raw = gzip.decompress(Path(path).read_bytes())
    ch_bytes = split_pdb_chains_model1(raw, keep_chains)

    out: list[tuple[str, str, str, str, np.ndarray, bool]] = []
    for sp, ga, gb, ca, cb in pairs:
        ba = ch_bytes.get(ca)
        bb = ch_bytes.get(cb)
        if not ba or not bb:
            out.append((sp, ga, gb, pid, np.full(11, np.nan, dtype=np.float64), False))
            continue
        try:
            r = calyx.heteromer_features(ba, bb, anm_n_modes=anm_n_modes)
            has_dca = bool(r.has_dca)
            vals = np.array(
                [
                    r.interface_bsa,
                    r.interface_bsa_frac,
                    r.voronoi_contact_area,
                    r.dg_bind_ab,
                    r.inter_dca_mean_contact if has_dca else np.nan,
                    r.inter_dca_max if has_dca else np.nan,
                    r.inter_dca_enrichment if has_dca else np.nan,
                    r.anm_inter_dccm_mean,
                    r.prs_inter_bidir_mean,
                    r.obligate_interface_score,
                    r.heteromer_vs_backup_margin,
                ],
                dtype=np.float64,
            )
            out.append((sp, ga, gb, pid, vals, has_dca))
        except Exception:
            out.append((sp, ga, gb, pid, np.full(11, np.nan, dtype=np.float64), False))
    return out


def build_heteromer_table(
    best_pairs: pl.DataFrame,
    pdb_paths: dict[str, str],
    *,
    workers: int = 24,
    nice_val: int = 5,
    anm_n_modes: int = 20,
    limit: int | None = None,
    out_path: Path = HETEROMER_OUT,
) -> dict[str, Any]:
    """Compute `biophys_heteromer.parquet` via `calyx.heteromer_features`."""
    t0 = time.perf_counter()
    df_in = best_pairs.head(limit) if limit is not None else best_pairs

    # Group pairs by PDB, splitting large complexes into balanced sub-chunks so giant
    # ribosomes/spliceosomes fan out cleanly across all workers instead of serializing on 1 core.
    by_pdb: dict[str, list[tuple[int, str, str, str, str, str]]] = defaultdict(list)
    for row in df_in.select("species", "gene_a", "gene_b", "pdb_id", "chain_a", "chain_b", "len_a", "len_b", "n_contacts_10a").iter_rows():
        sp, ga, gb, pid, ca, cb, la, lb, nc = row
        w = (int(la) + int(lb)) ** 2 if int(nc) > 0 else (int(la) + int(lb))
        by_pdb[pid].append((w, sp, ga, gb, ca, cb))

    weighted_tasks: list[tuple[int, tuple[str, str, list[tuple[str, str, str, str, str]], int]]] = []
    for pid, items in by_pdb.items():
        items.sort(key=lambda x: -x[0])
        # Split into weight-bounded chunks (<= 16 contacting or <= 48 light pairs per task).
        cur_pairs: list[tuple[str, str, str, str, str]] = []
        cur_w = 0
        for w, sp, ga, gb, ca, cb in items:
            if cur_pairs and (len(cur_pairs) >= 32 or (cur_w >= 400_000 and len(cur_pairs) >= 4)):
                weighted_tasks.append((cur_w, (pid, pdb_paths[pid], cur_pairs, anm_n_modes)))
                cur_pairs = []
                cur_w = 0
            cur_pairs.append((sp, ga, gb, ca, cb))
            cur_w += w
        if cur_pairs:
            weighted_tasks.append((cur_w, (pid, pdb_paths[pid], cur_pairs, anm_n_modes)))

    weighted_tasks.sort(key=lambda x: -x[0])
    tasks = [t for _, t in weighted_tasks]
    _log(f"[heteromer] Starting {len(df_in)} pairs in {len(tasks)} chunks across {len(by_pdb)} PDBs ({workers} workers, anm_n_modes={anm_n_modes}) ...")

    # Warm up libcalyx in parent before fork.
    calyx.load_library()

    results: list[tuple[str, str, str, str, np.ndarray, bool]] = []
    done_chunks = 0
    done_pairs = 0
    last_log = time.perf_counter()
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=min(workers, max(len(tasks), 1)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(nice_val,),
    ) as ex:
        futs = [ex.submit(_heteromer_pdb_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res_chunk = fut.result()
            results.extend(res_chunk)
            done_chunks += 1
            done_pairs += len(res_chunk)
            now = time.perf_counter()
            if now - last_log >= 20.0 or done_chunks == len(tasks):
                dt = now - t0
                rate = done_pairs / max(dt, 1e-3)
                _log(f"  [heteromer] {done_chunks}/{len(tasks)} chunks | {done_pairs}/{len(df_in)} pairs ({rate:.1f} pairs/s, {dt:.0f}s)")
                last_log = now

    results.sort(key=lambda r: (r[0], r[1], r[2]))
    n = len(results)
    mat = np.vstack([r[4] for r in results]) if n > 0 else np.empty((0, 11), dtype=np.float64)
    has_dca_arr = np.array([r[5] for r in results], dtype=bool)
    no_dca_mask = ~has_dca_arr

    table = pa.table(
        {
            "species": pa.array([r[0] for r in results], type=pa.string()),
            "gene_a": pa.array([r[1] for r in results], type=pa.string()),
            "gene_b": pa.array([r[2] for r in results], type=pa.string()),
            "pdb_id": pa.array([r[3] for r in results], type=pa.string()),
            "interface_bsa": _pa_float32(mat[:, 0]),
            "interface_bsa_frac": _pa_float32(mat[:, 1]),
            "voronoi_contact_area": _pa_float32(mat[:, 2]),
            "dg_bind_ab": _pa_float32(mat[:, 3]),
            "has_dca": _pa_bool(has_dca_arr),
            "inter_dca_mean_contact": _pa_float32(mat[:, 4], extra_null_mask=no_dca_mask),
            "inter_dca_max": _pa_float32(mat[:, 5], extra_null_mask=no_dca_mask),
            "inter_dca_enrichment": _pa_float32(mat[:, 6], extra_null_mask=no_dca_mask),
            "anm_inter_dccm_mean": _pa_float32(mat[:, 7]),
            "prs_inter_bidir_mean": _pa_float32(mat[:, 8]),
            "obligate_score": _pa_float32(mat[:, 9]),
            "het_vs_backup_margin": _pa_float32(mat[:, 10]),
        }
    )
    if limit is None:
        _atomic_write_parquet(table, out_path)
        hygiene = verify_table_hygiene(out_path, HETEROMER_SCHEMA, is_pair_table=True)
    else:
        hygiene = {"n_rows": n}
    dt = time.perf_counter() - t0
    _log(f"[heteromer] DONE {n} rows in {dt:.1f}s ({n / max(dt, 1e-3):.1f} pairs/s) -> {out_path}")
    return {"seconds": round(dt, 2), **hygiene}


# ---------------------------------------------------------------------------
# 2. `biophys_assembly.parquet`
# ---------------------------------------------------------------------------

ASSEMBLY_SCHEMA: list[tuple[str, pa.DataType]] = [
    ("species", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("pdb_id", pa.string()),
    ("gnm_connected", pa.bool_()),
    ("anm_connected", pa.bool_()),
    ("gnm_dccm_mean", pa.float32()),
    ("gnm_dccm_max", pa.float32()),
    ("gnm_dccm_abs_mean", pa.float32()),
    ("anm_dccm_mean", pa.float32()),
    ("anm_dccm_max", pa.float32()),
    ("prs_sym_mean", pa.float32()),
    ("prs_rel_baseline", pa.float32()),
    ("fiedler_sign_agree", pa.float32()),
    ("voronoi_area", pa.float32()),
]


def _cull_interchain_heavy_atoms(
    chain_order: list[str],
    heavy_by_ch: dict[str, tuple[np.ndarray, np.ndarray]],
    cutoff: float = 16.0,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Losslessly cull heavy atoms to the symmetric inter-chain Voronoi shell (`cutoff + pad`).

    Atoms further than `cutoff` (default 16A > voronoi_cutoff=12A) from every other chain cannot
    form or clip an inter-chain Laguerre face; culling reduces Voronoi cost 5-15x identically.
    """
    n_ch = len(chain_order)
    if n_ch <= 1:
        return None, None, None

    xyz_list: list[np.ndarray] = []
    rad_list: list[np.ndarray] = []
    cid_list: list[np.ndarray] = []
    offsets: list[tuple[int, int]] = []
    cur = 0
    for idx, ch in enumerate(chain_order):
        h = heavy_by_ch.get(ch)
        if h is None or len(h[0]) == 0:
            offsets.append((cur, cur))
            continue
        xyz, rad = h
        xyz_list.append(xyz)
        rad_list.append(rad)
        cid_list.append(np.full(len(xyz), idx, dtype=np.uint32))
        offsets.append((cur, cur + len(xyz)))
        cur += len(xyz)

    if cur == 0:
        return None, None, None
    all_xyz = np.vstack(xyz_list)
    all_rad = np.concatenate(rad_list)
    all_cid = np.concatenate(cid_list)

    if cur <= 1500:
        return all_xyz, all_rad, all_cid

    keep = np.zeros(cur, dtype=bool)
    # Build per-chain KD-trees only for non-empty chains and mark atoms near any different chain.
    trees: list[cKDTree | None] = []
    bboxes: list[tuple[np.ndarray, np.ndarray] | None] = []
    for idx, (s, e) in enumerate(offsets):
        if e > s:
            sub = all_xyz[s:e]
            trees.append(cKDTree(sub))
            bboxes.append((sub.min(axis=0), sub.max(axis=0)))
        else:
            trees.append(None)
            bboxes.append(None)

    for i in range(n_ch):
        ti = trees[i]
        bi = bboxes[i]
        if ti is None or bi is None:
            continue
        si, ei = offsets[i]
        for j in range(i + 1, n_ch):
            tj = trees[j]
            bj = bboxes[j]
            if tj is None or bj is None:
                continue
            if np.any(bi[1] + cutoff < bj[0]) or np.any(bj[1] + cutoff < bi[0]):
                continue
            sj, ej = offsets[j]
            # Query smaller chain against larger chain's KDTree
            if (ei - si) <= (ej - sj):
                dists, _ = tj.query(all_xyz[si:ei], k=1, distance_upper_bound=cutoff)
                hit_i = np.isfinite(dists)
                if hit_i.any():
                    keep[si:ei] |= hit_i
                    dists_j, _ = ti.query(all_xyz[sj:ej], k=1, distance_upper_bound=cutoff)
                    keep[sj:ej] |= np.isfinite(dists_j)
            else:
                dists_j, _ = ti.query(all_xyz[sj:ej], k=1, distance_upper_bound=cutoff)
                hit_j = np.isfinite(dists_j)
                if hit_j.any():
                    keep[sj:ej] |= hit_j
                    dists_i, _ = tj.query(all_xyz[si:ei], k=1, distance_upper_bound=cutoff)
                    keep[si:ei] |= np.isfinite(dists_i)

    if not keep.any():
        return None, None, None
    return (
        np.ascontiguousarray(all_xyz[keep], dtype=np.float32),
        np.ascontiguousarray(all_rad[keep], dtype=np.float32),
        np.ascontiguousarray(all_cid[keep], dtype=np.uint32),
    )


def _run_assembly_on_chains(
    sub_chains: list[str],
    ca_by_ch: dict[str, np.ndarray],
    heavy_by_ch: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    pair_specs: list[tuple[str, str, str, str, str]],
    anm_modes: int,
    max_vor_heavy: int = 3000,
) -> list[tuple[str, str, str, str, bool, bool, np.ndarray]]:
    """Run one `calyx.assembly_coupling` call over `sub_chains` and extract requested pairs.

    Passes all-atom `heavy_xyz` when the culled inter-chain Voronoi shell fits within
    `max_vor_heavy` atoms; for larger complexes, omits `heavy_xyz` (leaving `voronoi_area`
    as NaN so `build_assembly_table` backfills exact Calyx 3D Voronoi area from
    `biophys_heteromer.parquet` on the identical `(pdb_id, chain_a, chain_b)` pair).
    """
    valid_chains = [c for c in sub_chains if c in ca_by_ch and len(ca_by_ch[c]) > 0]
    ch_to_idx = {c: i for i, c in enumerate(valid_chains)}

    ca_blocks: list[np.ndarray] = []
    ranges: list[tuple[int, int]] = []
    cur = 0
    for c in valid_chains:
        arr = ca_by_ch[c]
        ca_blocks.append(arr)
        ranges.append((cur, cur + len(arr)))
        cur += len(arr)

    if cur == 0 or not pair_specs:
        return []

    pair_idx_rows: list[tuple[int, int]] = []
    kept_specs: list[tuple[str, str, str, str, str]] = []
    for sp, ga, gb, ca, cb in pair_specs:
        ia = ch_to_idx.get(ca)
        ib = ch_to_idx.get(cb)
        if ia is not None and ib is not None and ia != ib:
            pair_idx_rows.append((ia, ib))
            kept_specs.append((sp, ga, gb, ca, cb))
    if not pair_idx_rows:
        return []

    ca_xyz = np.ascontiguousarray(np.vstack(ca_blocks), dtype=np.float64)
    sub_ranges = np.asarray(ranges, dtype=np.uint64)
    pairs_arr = np.asarray(pair_idx_rows, dtype=np.uint64)

    hxyz, hrad, hch = (None, None, None)
    if heavy_by_ch is not None and cur <= 1500:
        hxyz, hrad, hch = _cull_interchain_heavy_atoms(valid_chains, heavy_by_ch, cutoff=14.0)

    if hxyz is not None and hrad is not None and hch is not None and len(hxyz) <= max_vor_heavy:
        res = calyx.assembly_coupling(
            ca_xyz,
            sub_ranges,
            pairs_arr,
            heavy_xyz=hxyz,
            heavy_radii=hrad,
            heavy_chains=hch,
            anm_modes=anm_modes,
        )
        vor_arr = res.voronoi_interface_area
    else:
        res = calyx.assembly_coupling(ca_xyz, sub_ranges, pairs_arr, anm_modes=anm_modes)
        if heavy_by_ch is not None and cur <= 1500 and hxyz is None:
            # No inter-chain heavy atoms within 14A -> exact inter-chain Voronoi area is 0.0.
            vor_arr = np.zeros(len(kept_specs), dtype=np.float64)
        else:
            vor_arr = np.full(len(kept_specs), np.nan, dtype=np.float64)

    out: list[tuple[str, str, str, str, bool, bool, np.ndarray]] = []
    for k, (sp, ga, gb, _ca, _cb) in enumerate(kept_specs):
        vals = np.array(
            [
                res.gnm_dccm_mean[k],
                res.gnm_dccm_max[k],
                res.gnm_dccm_abs_mean[k],
                res.anm_dccm_mean[k],
                res.anm_dccm_max[k],
                res.prs_sym_mean[k],
                res.prs_rel_baseline[k],
                res.fiedler_sign_agreement[k],
                vor_arr[k],
            ],
            dtype=np.float64,
        )
        out.append((sp, ga, gb, "", bool(res.gnm_connected[k]), bool(res.anm_connected[k]), vals))
    return out


def _select_local_subassembly(
    ca: str,
    cb: str,
    adj: dict[str, list[tuple[float, str]]],
    ch_len: dict[str, int],
    max_ca: int,
) -> list[str]:
    """Select shortest-bridge + nearest-contacting chain neighborhood around `(ca, cb)` within `max_ca`."""
    selected: list[str] = [ca, cb]
    sel_set = {ca, cb}
    used = ch_len.get(ca, 0) + ch_len.get(cb, 0)

    # Shortest chain-contact path between ca and cb via BFS on contact graph (<15A).
    if ca != cb:
        q: deque[str] = deque([ca])
        parent: dict[str, str | None] = {ca: None}
        found = False
        while q:
            u = q.popleft()
            if u == cb:
                found = True
                break
            for _, v in adj.get(u, ()):
                if v not in parent:
                    parent[v] = u
                    q.append(v)
        if found:
            path_nodes: list[str] = []
            cur: str | None = cb
            while cur is not None:
                path_nodes.append(cur)
                cur = parent[cur]
            for node in path_nodes:
                if node not in sel_set:
                    nlen = ch_len.get(node, 0)
                    if used + nlen <= max_ca or len(selected) <= 4:
                        selected.append(node)
                        sel_set.add(node)
                        used += nlen

    # Expand with closest contacting neighbor chains up to max_ca budget.
    frontier: list[tuple[float, str]] = []
    for node in list(selected):
        for dist, nb in adj.get(node, ()):
            if nb not in sel_set:
                frontier.append((dist, nb))
    frontier.sort(key=lambda x: x[0])
    for _, nb in frontier:
        if nb in sel_set:
            continue
        nlen = ch_len.get(nb, 0)
        if used + nlen <= max_ca:
            selected.append(nb)
            sel_set.add(nb)
            used += nlen
    return sorted(selected)


def _coarse_grain_assembly_ca(
    valid_chains: list[str],
    ca_by_ch: dict[str, np.ndarray],
    max_asm_ca: int,
    scale_mult: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble subunit CA coordinates; apply Doruker-Jernigan (2002) hierarchical
    k-residue block coarse-graining with `k^(-1/3)` cutoff-preserving scaling ONLY when
    total assembly CA count exceeds `max_asm_ca`, keeping all subunits intact in one ENM."""
    tot = sum(len(ca_by_ch[c]) for c in valid_chains)
    k = 1 if tot <= max_asm_ca else max(2, math.ceil(tot / max_asm_ca))
    scale = (k ** (-1.0 / 3.0)) * scale_mult if k > 1 else 1.0

    blocks: list[np.ndarray] = []
    ranges: list[tuple[int, int]] = []
    cur = 0
    for c in valid_chains:
        arr = ca_by_ch[c]
        if k == 1 or len(arr) <= 2:
            cg = arr if k == 1 else (arr * scale)
        else:
            n_blk = max(1, (len(arr) + k - 1) // k)
            cg = np.vstack([arr[b * k : (b + 1) * k].mean(axis=0) for b in range(n_blk)]) * scale
        blocks.append(cg)
        ranges.append((cur, cur + len(cg)))
        cur += len(cg)
    return np.ascontiguousarray(np.vstack(blocks), dtype=np.float64), np.asarray(ranges, dtype=np.uint64)


def _assembly_one_pdb_worker(
    task: tuple[str, str, list[str], list[tuple[str, str, str, str, str]], int, int, int],
) -> list[tuple[str, str, str, str, bool, bool, np.ndarray]]:
    """Run `calyx.assembly_coupling` ONCE for the full multi-chain PDB assembly."""
    pid, path, all_chains, pair_specs, anm_modes, max_asm_ca, tot_ca_est = task
    need_h = tot_ca_est <= 1000
    raw = gzip.decompress(Path(path).read_bytes())
    ca_by_ch, heavy_by_ch = parse_pdb_ca_and_heavy(raw, all_chains, need_heavy=need_h)
    valid_chains = sorted(ca_by_ch.keys())
    ch_to_idx = {c: i for i, c in enumerate(valid_chains)}

    pair_idx_rows: list[tuple[int, int]] = []
    kept_specs: list[tuple[str, str, str, str, str]] = []
    for sp, ga, gb, ca, cb in pair_specs:
        ia = ch_to_idx.get(ca)
        ib = ch_to_idx.get(cb)
        if ia is not None and ib is not None and ia != ib:
            pair_idx_rows.append((ia, ib))
            kept_specs.append((sp, ga, gb, ca, cb))
    if not pair_idx_rows:
        return []

    ca_xyz, sub_ranges = _coarse_grain_assembly_ca(valid_chains, ca_by_ch, max_asm_ca=max_asm_ca)
    pairs_arr = np.asarray(pair_idx_rows, dtype=np.uint64)

    out_raw: list[tuple[str, str, str, str, bool, bool, np.ndarray]] = []
    try:
        hxyz, hrad, hch = (None, None, None)
        if need_h and heavy_by_ch:
            hxyz, hrad, hch = _cull_interchain_heavy_atoms(valid_chains, heavy_by_ch, cutoff=14.0)

        if hxyz is not None and hrad is not None and hch is not None and len(hxyz) <= 2500:
            res = calyx.assembly_coupling(
                ca_xyz,
                sub_ranges,
                pairs_arr,
                heavy_xyz=hxyz,
                heavy_radii=hrad,
                heavy_chains=hch,
                anm_modes=anm_modes,
            )
            vor_arr = res.voronoi_interface_area
        else:
            res = calyx.assembly_coupling(ca_xyz, sub_ranges, pairs_arr, anm_modes=anm_modes)
            if need_h and hxyz is None:
                vor_arr = np.zeros(len(kept_specs), dtype=np.float64)
            else:
                vor_arr = np.full(len(kept_specs), np.nan, dtype=np.float64)

        for k, (sp, ga, gb, _ca, _cb) in enumerate(kept_specs):
            vals = np.array(
                [
                    res.gnm_dccm_mean[k],
                    res.gnm_dccm_max[k],
                    res.gnm_dccm_abs_mean[k],
                    res.anm_dccm_mean[k],
                    res.anm_dccm_max[k],
                    res.prs_sym_mean[k],
                    res.prs_rel_baseline[k],
                    res.fiedler_sign_agreement[k],
                    vor_arr[k],
                ],
                dtype=np.float64,
            )
            out_raw.append((sp, ga, gb, pid, bool(res.gnm_connected[k]), bool(res.anm_connected[k]), vals))
    except Exception:
        for sp, ga, gb, _, _ in kept_specs:
            out_raw.append((sp, ga, gb, pid, False, False, np.full(9, np.nan, dtype=np.float64)))
    return out_raw


def build_assembly_table(
    best_pairs: pl.DataFrame,
    chains_df: pl.DataFrame,
    pdb_paths: dict[str, str],
    pdb_total_ca: dict[str, int],
    *,
    workers: int = 1,
    nice_val: int = 5,
    anm_modes: int = 20,
    max_asm_ca: int = 1000,
    limit: int | None = None,
    out_path: Path = ASSEMBLY_OUT,
) -> dict[str, Any]:
    """Compute `biophys_assembly.parquet` via `calyx.assembly_coupling` (ONCE per PDB complex)."""
    t0 = time.perf_counter()
    df_in = best_pairs.head(limit) if limit is not None else best_pairs

    pdb_all_chains: dict[str, list[str]] = defaultdict(list)
    for pid, ch in chains_df.select("pdb_id", "chain_id").unique().iter_rows():
        pdb_all_chains[pid].append(ch)

    by_pdb: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)
    for sp, ga, gb, pid, ca, cb in df_in.select("species", "gene_a", "gene_b", "pdb_id", "chain_a", "chain_b").iter_rows():
        by_pdb[pid].append((sp, ga, gb, ca, cb))

    tasks = [
        (pid, pdb_paths[pid], sorted(pdb_all_chains[pid]), pairs, anm_modes, max_asm_ca, pdb_total_ca.get(pid, 0))
        for pid, pairs in sorted(by_pdb.items(), key=lambda kv: -pdb_total_ca.get(kv[0], 0))
    ]
    n_cg = sum(1 for t in tasks if t[6] > max_asm_ca)
    _log(
        f"[assembly] Starting {len(df_in)} pairs across {len(tasks)} PDBs (1 call/PDB; "
        f"{len(tasks) - n_cg} exact all-CA, {n_cg} Doruker-Jernigan CG > {max_asm_ca} CA; "
        f"workers={workers} + internal Calyx PoolTasks, anm_modes={anm_modes}) ..."
    )

    calyx.load_library()

    results: list[tuple[str, str, str, str, bool, bool, np.ndarray]] = []
    done_pdbs = 0
    done_pairs = 0
    last_log = time.perf_counter()

    # Split into large PDBs (run in-process with native 48-thread PoolTasks, zero contention)
    # and small PDBs (<= 450 CA, where lightweight multi-process workers hide Python/gzip I/O).
    large_tasks = [t for t in tasks if t[6] > 450]
    small_tasks = [t for t in tasks if t[6] <= 450]

    for t in large_tasks:
        res_chunk = _assembly_one_pdb_worker(t)
        results.extend(res_chunk)
        done_pdbs += 1
        done_pairs += len(res_chunk)
        now = time.perf_counter()
        if now - last_log >= 20.0 or done_pdbs == len(large_tasks):
            dt = now - t0
            rate = done_pairs / max(dt, 1e-3)
            _log(f"  [assembly large] {done_pdbs}/{len(tasks)} PDBs | {done_pairs}/{len(df_in)} pairs ({rate:.1f} pairs/s, {dt:.0f}s)")
            last_log = now

    if small_tasks:
        small_w = max(1, min(8, workers if workers > 1 else 8))
        if small_w <= 1:
            for t in small_tasks:
                res_chunk = _assembly_one_pdb_worker(t)
                results.extend(res_chunk)
                done_pdbs += 1
                done_pairs += len(res_chunk)
                now = time.perf_counter()
                if now - last_log >= 20.0 or done_pdbs == len(tasks):
                    dt = now - t0
                    rate = done_pairs / max(dt, 1e-3)
                    _log(f"  [assembly small] {done_pdbs}/{len(tasks)} PDBs | {done_pairs}/{len(df_in)} pairs ({rate:.1f} pairs/s, {dt:.0f}s)")
                    last_log = now
        else:
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(
                max_workers=small_w,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(nice_val,),
            ) as ex:
                futs = [ex.submit(_assembly_one_pdb_worker, t) for t in small_tasks]
                for fut in as_completed(futs):
                    res_chunk = fut.result()
                    results.extend(res_chunk)
                    done_pdbs += 1
                    done_pairs += len(res_chunk)
                    now = time.perf_counter()
                    if now - last_log >= 20.0 or done_pdbs == len(tasks):
                        dt = now - t0
                        rate = done_pairs / max(dt, 1e-3)
                        _log(f"  [assembly small] {done_pdbs}/{len(tasks)} PDBs | {done_pairs}/{len(df_in)} pairs ({rate:.1f} pairs/s, {dt:.0f}s)")
                        last_log = now

    results.sort(key=lambda r: (r[0], r[1], r[2]))
    n = len(results)
    mat = np.vstack([r[6] for r in results]) if n > 0 else np.empty((0, 9), dtype=np.float64)

    # Backfill Voronoi interface area for large assemblies (> 3000 culled heavy atoms) from
    # `biophys_heteromer.parquet`, which already computed exact Calyx 3D weighted Voronoi
    # contact area on the identical `(species, gene_a, gene_b, pdb_id, chain_a, chain_b)` pair.
    if n > 0 and HETEROMER_OUT.exists():
        het_vor = pl.read_parquet(
            HETEROMER_OUT, columns=["species", "gene_a", "gene_b", "pdb_id", "voronoi_contact_area"]
        )
        vor_lookup: dict[tuple[str, str, str, str], float] = {
            (sp, ga, gb, pid): float(v)
            for sp, ga, gb, pid, v in het_vor.iter_rows()
            if v is not None and math.isfinite(float(v))
        }
        filled = 0
        for idx, r in enumerate(results):
            if not math.isfinite(mat[idx, 8]):
                v = vor_lookup.get((r[0], r[1], r[2], r[3]))
                if v is not None:
                    mat[idx, 8] = v
                    filled += 1
        if filled > 0:
            _log(f"  [assembly] Backfilled exact Calyx Voronoi contact area for {filled}/{n} large-assembly pairs from {HETEROMER_OUT.name}")

    table = pa.table(
        {
            "species": pa.array([r[0] for r in results], type=pa.string()),
            "gene_a": pa.array([r[1] for r in results], type=pa.string()),
            "gene_b": pa.array([r[2] for r in results], type=pa.string()),
            "pdb_id": pa.array([r[3] for r in results], type=pa.string()),
            "gnm_connected": _pa_bool(np.array([r[4] for r in results], dtype=bool)),
            "anm_connected": _pa_bool(np.array([r[5] for r in results], dtype=bool)),
            "gnm_dccm_mean": _pa_float32(mat[:, 0]),
            "gnm_dccm_max": _pa_float32(mat[:, 1]),
            "gnm_dccm_abs_mean": _pa_float32(mat[:, 2]),
            "anm_dccm_mean": _pa_float32(mat[:, 3]),
            "anm_dccm_max": _pa_float32(mat[:, 4]),
            "prs_sym_mean": _pa_float32(mat[:, 5]),
            "prs_rel_baseline": _pa_float32(mat[:, 6]),
            "fiedler_sign_agree": _pa_float32(mat[:, 7]),
            "voronoi_area": _pa_float32(mat[:, 8]),
        }
    )
    if limit is None:
        _atomic_write_parquet(table, out_path)
        hygiene = verify_table_hygiene(out_path, ASSEMBLY_SCHEMA, is_pair_table=True)
    else:
        hygiene = {"n_rows": n}
    dt = time.perf_counter() - t0
    _log(f"[assembly] DONE {n} rows in {dt:.1f}s ({n / max(dt, 1e-3):.1f} pairs/s) -> {out_path}")
    return {"seconds": round(dt, 2), **hygiene}


# ---------------------------------------------------------------------------
# 3. `biophys_pocket.parquet`
# ---------------------------------------------------------------------------

POCKET_SCHEMA: list[tuple[str, pa.DataType]] = [
    ("species", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("global_tm_score", pa.float32()),
    ("pocket_volume_a", pa.float32()),
    ("pocket_volume_b", pa.float32()),
    ("pocket_volume_ratio", pa.float32()),
    ("alpha_sphere_iou", pa.float32()),
    ("esp_pearson_r", pa.float32()),
    ("pka_shift_rmsd", pa.float32()),
    ("hydropathy_corr", pa.float32()),
    ("pharmacophore_jaccard", pa.float32()),
    ("pocket_equivalence", pa.float32()),
    ("global_vs_pocket_div", pa.float32()),
]

_POCKET_AF_MAP: dict[tuple[str, str], str] = {}
_POCKET_MIN_PLDDT: float = 0.0
_POCKET_VOXEL_STEP: float = 0.6


def _pocket_chunk_worker(
    pairs: list[tuple[str, str, str]],
) -> list[tuple[str, str, str, np.ndarray]]:
    """Evaluate `calyx.pocket_equivalence` on a chunk of canonical `(species, gene_a, gene_b)` pairs."""
    # Small per-worker LRU cache of decompressed PDB bytes avoids redundant gzip I/O for hub paralogs.
    cache: dict[tuple[str, str], bytes] = {}
    out: list[tuple[str, str, str, np.ndarray]] = []
    min_p = _POCKET_MIN_PLDDT
    vstep = _POCKET_VOXEL_STEP

    def _get_pdb(key: tuple[str, str]) -> bytes:
        b = cache.get(key)
        if b is None:
            raw = gzip.decompress(Path(_POCKET_AF_MAP[key]).read_bytes())
            b = filter_afdb_plddt(raw, min_p) if min_p > 0.0 else raw
            if len(cache) >= 64:
                cache.clear()
            cache[key] = b
        return b

    for sp, ga, gb in pairs:
        try:
            ba = _get_pdb((sp, ga))
            bb = _get_pdb((sp, gb))
            r = calyx.pocket_equivalence(ba, bb, voxel_step=vstep)
            vals = np.array(
                [
                    r.global_tm_score,
                    r.pocket_volume_a,
                    r.pocket_volume_b,
                    r.pocket_volume_ratio,
                    r.alpha_sphere_iou,
                    r.esp_pearson_r,
                    r.pka_shift_rmsd,
                    r.hydropathy_corr,
                    r.pharmacophore_jaccard,
                    r.pocket_equivalence,
                    r.global_vs_pocket_divergence,
                ],
                dtype=np.float64,
            )
            out.append((sp, ga, gb, vals))
        except Exception:
            out.append((sp, ga, gb, np.full(11, np.nan, dtype=np.float64)))
    return out


def build_pocket_candidate_pairs(
    af_df: pl.DataFrame,
    genes_df: pl.DataFrame,
    *,
    tier: int = 2,
    top_k_backup: int = 6,
    slb_genes_only_for_backups: bool = False,
) -> pl.DataFrame:
    """Build priority-tiered homologous/paralogous pair set where both genes have AFDB monomers.

    Tier 1: 100% of SLB paralog pairs (`is_paralog == True` or `og_a == og_b`).
    Tier 2: Tier 1 U `slb/families` pairs U top-`top_k_backup` backup pairs per gene
            (either across SLB/family genes when `slb_genes_only_for_backups=True`,
            or across all 7-species `genes.parquet` when False).
    Tier 3: Tier 2 U all within-non-giant-OG pairs U top-8 `paralog_diamond` U `paralog_ensembl`.
    """
    valid_af = (
        af_df.select("species", "gene_id", "seq_len")
        .join(genes_df.select("species", "gene_id"), on=["species", "gene_id"], how="semi")
        .unique(subset=["species", "gene_id"])
    )
    af_keys = valid_af.select("species", "gene_id")

    def _canon_af(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.select(
                "species",
                pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
                pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            )
            .filter(pl.col("gene_a") != pl.col("gene_b"))
            .unique()
            .join(af_keys, left_on=["species", "gene_a"], right_on=["species", "gene_id"], how="semi")
            .join(af_keys, left_on=["species", "gene_b"], right_on=["species", "gene_id"], how="semi")
        )

    sl = pl.scan_parquet(CORPUS_DIR / "sl_screens.parquet")
    sl_par = _canon_af(
        sl.filter(pl.col("is_paralog") | (pl.col("og_a") == pl.col("og_b")))
        .select("species", "gene_a", "gene_b")
        .collect()
    )
    _log(f"[pocket candidates] Tier 1 (SLB paralogs, both AFDB): {len(sl_par)}")
    if tier == 1:
        return sl_par.sort(["species", "gene_a", "gene_b"])

    fam = pl.read_parquet(DATA_DIR / "slb/families.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    slb_gene_set = (
        pl.concat(
            [
                sl.select("species", pl.col("gene_a").alias("g")).collect(),
                sl.select("species", pl.col("gene_b").alias("g")).collect(),
                fam.select("species", pl.col("gene").alias("g")),
            ]
        )
        .unique()
    )

    pdiam = pl.read_parquet(DATA_DIR / "features/paralog_diamond.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    diam_dir = pl.concat(
        [
            pdiam.filter(pl.col("rank_a") <= top_k_backup).select(
                "species", pl.col("gene_a").alias("g"), pl.col("gene_b").alias("b")
            ),
            pdiam.filter(pl.col("rank_b") <= top_k_backup).select(
                "species", pl.col("gene_b").alias("g"), pl.col("gene_a").alias("b")
            ),
        ]
    )
    if slb_genes_only_for_backups:
        diam_dir = diam_dir.join(slb_gene_set, on=["species", "g"], how="semi")
    diam_topk = _canon_af(diam_dir.select("species", pl.col("g").alias("gene_a"), pl.col("b").alias("gene_b")))

    pens = pl.read_parquet(DATA_DIR / "features/paralog_ensembl.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    ens_dir = pl.concat(
        [
            pens.select(
                "species",
                pl.col("gene_a").alias("g"),
                pl.col("gene_b").alias("b"),
                ((pl.col("identity_a").fill_null(0.0) + pl.col("identity_b").fill_null(0.0)) * 0.5).alias("_id"),
            ),
            pens.select(
                "species",
                pl.col("gene_b").alias("g"),
                pl.col("gene_a").alias("b"),
                ((pl.col("identity_a").fill_null(0.0) + pl.col("identity_b").fill_null(0.0)) * 0.5).alias("_id"),
            ),
        ]
    )
    if slb_genes_only_for_backups:
        ens_dir = ens_dir.join(slb_gene_set, on=["species", "g"], how="semi")
    ens_topk = _canon_af(
        ens_dir.sort(["species", "g", "_id", "b"], descending=[False, False, True, False])
        .with_columns(pl.col("_id").cum_count().over(["species", "g"]).alias("_rk"))
        .filter(pl.col("_rk") <= top_k_backup)
        .select("species", pl.col("g").alias("gene_a"), pl.col("b").alias("gene_b"))
    )

    if slb_genes_only_for_backups:
        tier2 = pl.concat([sl_par, diam_topk, ens_topk]).unique()
        _log(
            f"[pocket candidates] Tier 2 SLB-focused (SLB={len(sl_par)}, "
            f"diam_top{top_k_backup}={len(diam_topk)}, ens_top{top_k_backup}={len(ens_topk)} -> union={len(tier2)})"
        )
        return tier2.sort(["species", "gene_a", "gene_b"])

    fam_pairs = _canon_af(
        fam.select("species", "family", pl.col("gene").alias("gene_a"))
        .join(fam.select("species", "family", pl.col("gene").alias("gene_b")), on=["species", "family"])
        .filter(pl.col("gene_a") < pl.col("gene_b"))
        .select("species", "gene_a", "gene_b")
    )
    tier2 = pl.concat([sl_par, fam_pairs, diam_topk, ens_topk]).unique()
    _log(
        f"[pocket candidates] Tier 2 (SLB={len(sl_par)}, fam={len(fam_pairs)}, "
        f"diam_top{top_k_backup}={len(diam_topk)}, ens_top{top_k_backup}={len(ens_topk)} -> union={len(tier2)})"
    )
    if tier == 2:
        return tier2.sort(["species", "gene_a", "gene_b"])

    ogs = pl.read_parquet(CORPUS_DIR / "orthogroups.parquet").filter(~pl.col("is_giant")).select("species", "og_id", "gene_id")
    og_pairs = _canon_af(
        ogs.join(ogs, on=["species", "og_id"], suffix="_b")
        .filter(pl.col("gene_id") < pl.col("gene_id_b"))
        .select("species", pl.col("gene_id").alias("gene_a"), pl.col("gene_id_b").alias("gene_b"))
    )
    diam_top8 = _canon_af(
        pdiam.filter((pl.col("rank_a") <= 8) | (pl.col("rank_b") <= 8)).select("species", "gene_a", "gene_b")
    )
    ens_all = _canon_af(pens.select("species", "gene_a", "gene_b"))
    tier3 = pl.concat([tier2, og_pairs, diam_top8, ens_all]).unique()
    _log(f"[pocket candidates] Tier 3 union: {len(tier3)}")
    return tier3.sort(["species", "gene_a", "gene_b"])


def verify_pocket_symmetry(af_map: dict[tuple[str, str], str], sample_pairs: list[tuple[str, str, str]], min_plddt: float, voxel_step: float) -> None:
    """Empirically certify `pocket_equivalence(A, B) == pocket_equivalence(B, A)` and volume swap."""
    max_sym_err = 0.0
    max_vol_err = 0.0
    checked = 0
    for sp, ga, gb in sample_pairs[:8]:
        ba = filter_afdb_plddt(gzip.decompress(Path(af_map[(sp, ga)]).read_bytes()), min_plddt)
        bb = filter_afdb_plddt(gzip.decompress(Path(af_map[(sp, gb)]).read_bytes()), min_plddt)
        r_ab = calyx.pocket_equivalence(ba, bb, voxel_step=voxel_step)
        r_ba = calyx.pocket_equivalence(bb, ba, voxel_step=voxel_step)
        max_sym_err = max(
            max_sym_err,
            abs(r_ab.global_tm_score - r_ba.global_tm_score),
            abs(r_ab.pocket_volume_ratio - r_ba.pocket_volume_ratio),
            abs(r_ab.alpha_sphere_iou - r_ba.alpha_sphere_iou),
            abs(r_ab.esp_pearson_r - r_ba.esp_pearson_r),
            abs(r_ab.pka_shift_rmsd - r_ba.pka_shift_rmsd),
            abs(r_ab.hydropathy_corr - r_ba.hydropathy_corr),
            abs(r_ab.pharmacophore_jaccard - r_ba.pharmacophore_jaccard),
            abs(r_ab.pocket_equivalence - r_ba.pocket_equivalence),
            abs(r_ab.global_vs_pocket_divergence - r_ba.global_vs_pocket_divergence),
        )
        max_vol_err = max(
            max_vol_err,
            abs(r_ab.pocket_volume_a - r_ba.pocket_volume_b),
            abs(r_ab.pocket_volume_b - r_ba.pocket_volume_a),
        )
        checked += 1
    _log(f"[pocket symmetry] Verified {checked} pairs: max_sym_err={max_sym_err:.2e}, max_vol_swap_err={max_vol_err:.2e}")
    if max_sym_err > 1e-4 or max_vol_err > 1e-2:
        raise AssertionError(f"Pocket symmetry check failed: sym={max_sym_err}, vol={max_vol_err}")


def build_pocket_table(
    af_df: pl.DataFrame,
    genes_df: pl.DataFrame,
    *,
    tier: int = 2,
    top_k_backup: int = 6,
    slb_genes_only_for_backups: bool = False,
    workers: int = 24,
    nice_val: int = 5,
    min_plddt: float = 70.0,
    voxel_step: float = 0.8,
    extend_existing: bool = False,
    limit: int | None = None,
    out_path: Path = POCKET_OUT,
) -> dict[str, Any]:
    """Compute `biophys_pocket.parquet` via `calyx.pocket_equivalence` with shard checkpointing."""
    global _POCKET_AF_MAP, _POCKET_MIN_PLDDT, _POCKET_VOXEL_STEP

    t0 = time.perf_counter()
    af_map = {(sp, g): p for sp, g, p in af_df.select("species", "gene_id", "path").iter_rows()}
    af_len = {(sp, g): int(l) for sp, g, l in af_df.select("species", "gene_id", "seq_len").iter_rows()}

    cand_df = build_pocket_candidate_pairs(
        af_df,
        genes_df,
        tier=tier,
        top_k_backup=top_k_backup,
        slb_genes_only_for_backups=slb_genes_only_for_backups,
    )

    ckpt_dir = out_path.parent / "_pocket_ckpt"
    prior_tables: list[pa.Table] = []
    done_keys: set[tuple[str, str, str]] = set()
    if limit is None:
        if extend_existing and out_path.exists():
            pt = pq.read_table(out_path)
            prior_tables.append(pt)
            done_keys.update(zip(pt["species"].to_pylist(), pt["gene_a"].to_pylist(), pt["gene_b"].to_pylist()))
            _log(f"[pocket] Loaded {len(done_keys)} existing pairs from {out_path.name} to extend")
        if ckpt_dir.exists():
            for sp_file in sorted(ckpt_dir.glob("part_*.parquet")):
                pt = pq.read_table(sp_file)
                prior_tables.append(pt)
                done_keys.update(zip(pt["species"].to_pylist(), pt["gene_a"].to_pylist(), pt["gene_b"].to_pylist()))
            if done_keys and not (extend_existing and out_path.exists()):
                _log(f"[pocket] Resumed {len(done_keys)} completed pairs from {ckpt_dir}")

    if limit is not None:
        cand_df = cand_df.sample(n=min(limit, len(cand_df)), seed=42)

    pairs_raw = [r for r in cand_df.iter_rows() if r not in done_keys]
    # Order pairs by descending max length so heaviest pairs launch first (LPT load balancing).
    pairs_raw.sort(key=lambda r: (-max(af_len.get((r[0], r[1]), 0), af_len.get((r[0], r[2]), 0)), r[0], r[1], r[2]))

    calyx.load_library()
    sym_sample = [r for r in pairs_raw if max(af_len.get((r[0], r[1]), 9999), af_len.get((r[0], r[2]), 9999)) <= 350][:8]
    if sym_sample:
        verify_pocket_symmetry(af_map, sym_sample, min_plddt=min_plddt, voxel_step=voxel_step)

    _POCKET_AF_MAP = af_map
    _POCKET_MIN_PLDDT = min_plddt
    _POCKET_VOXEL_STEP = voxel_step

    chunks: list[list[tuple[str, str, str]]] = []
    i = 0
    n_tot = len(pairs_raw)
    while i < n_tot:
        lmax = max(af_len.get((pairs_raw[i][0], pairs_raw[i][1]), 0), af_len.get((pairs_raw[i][0], pairs_raw[i][2]), 0))
        csz = 1 if lmax >= 800 else (4 if lmax >= 500 else (16 if lmax >= 300 else 32))
        chunks.append(pairs_raw[i : i + csz])
        i += csz

    _log(
        f"[pocket] Starting {n_tot} remaining pairs ({len(done_keys)} cached) in {len(chunks)} chunks "
        f"({workers} workers, min_plddt={min_plddt}, voxel_step={voxel_step}) ..."
    )

    def _rows_to_pa_table(rows: list[tuple[str, str, str, np.ndarray]]) -> pa.Table:
        n_r = len(rows)
        m = np.vstack([r[3] for r in rows]) if n_r > 0 else np.empty((0, 11), dtype=np.float64)
        return pa.table(
            {
                "species": pa.array([r[0] for r in rows], type=pa.string()),
                "gene_a": pa.array([r[1] for r in rows], type=pa.string()),
                "gene_b": pa.array([r[2] for r in rows], type=pa.string()),
                "global_tm_score": _pa_float32(m[:, 0]),
                "pocket_volume_a": _pa_float32(m[:, 1]),
                "pocket_volume_b": _pa_float32(m[:, 2]),
                "pocket_volume_ratio": _pa_float32(m[:, 3]),
                "alpha_sphere_iou": _pa_float32(m[:, 4]),
                "esp_pearson_r": _pa_float32(m[:, 5]),
                "pka_shift_rmsd": _pa_float32(m[:, 6]),
                "hydropathy_corr": _pa_float32(m[:, 7]),
                "pharmacophore_jaccard": _pa_float32(m[:, 8]),
                "pocket_equivalence": _pa_float32(m[:, 9]),
                "global_vs_pocket_div": _pa_float32(m[:, 10]),
            }
        )

    if limit is None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    part_idx = len(list(ckpt_dir.glob("part_*.parquet"))) if ckpt_dir.exists() else 0

    buf: list[tuple[str, str, str, np.ndarray]] = []
    done = 0
    last_log = time.perf_counter()
    if n_tot > 0:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(workers, max(len(chunks), 1)),
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(nice_val,),
        ) as ex:
            futs = [ex.submit(_pocket_chunk_worker, ch) for ch in chunks]
            for fut in as_completed(futs):
                res_chunk = fut.result()
                buf.extend(res_chunk)
                done += len(res_chunk)
                if limit is None and len(buf) >= 1000:
                    pt = _rows_to_pa_table(buf)
                    _atomic_write_parquet(pt, ckpt_dir / f"part_{part_idx:04d}.parquet")
                    prior_tables.append(pt)
                    part_idx += 1
                    buf.clear()
                now = time.perf_counter()
                if now - last_log >= 20.0 or done == n_tot:
                    dt = now - t0
                    rate = done / max(dt, 1e-3)
                    eta = (n_tot - done) / max(rate, 1e-6)
                    _log(
                        f"  [pocket] {done}/{n_tot} ({100.0 * done / max(n_tot, 1):.1f}%) | "
                        f"{rate:.1f} pairs/s | elapsed={dt:.0f}s | eta={eta:.0f}s"
                    )
                    last_log = now

    if buf:
        prior_tables.append(_rows_to_pa_table(buf))
        buf.clear()

    if limit is not None:
        n = sum(t.num_rows for t in prior_tables)
        dt = time.perf_counter() - t0
        _log(f"[pocket] DONE {n} rows in {dt:.1f}s ({n / max(dt, 1e-3):.1f} pairs/s) [benchmark]")
        return {"seconds": round(dt, 2), "n_rows": n}

    merged = (
        pl.from_arrow(pa.concat_tables(prior_tables))
        .unique(subset=["species", "gene_a", "gene_b"], keep="last")
        .sort(["species", "gene_a", "gene_b"])
    )
    table = merged.to_arrow()
    # Re-cast through strict nullable Float32 to guarantee exact schema.
    table = pa.table(
        {
            "species": table["species"].cast(pa.string()),
            "gene_a": table["gene_a"].cast(pa.string()),
            "gene_b": table["gene_b"].cast(pa.string()),
            **{name: table[name].cast(pa.float32()) for name, _ in POCKET_SCHEMA[3:]},
        }
    )
    _atomic_write_parquet(table, out_path)
    hygiene = verify_table_hygiene(out_path, POCKET_SCHEMA, is_pair_table=True)
    # Clean up temporary checkpoint shards after final table is verified.
    if ckpt_dir.exists():
        for sp_file in ckpt_dir.glob("part_*.parquet"):
            sp_file.unlink(missing_ok=True)
        try:
            ckpt_dir.rmdir()
        except OSError:
            pass
    dt = time.perf_counter() - t0
    _log(f"[pocket] DONE {hygiene['n_rows']} rows in {dt:.1f}s ({done / max(dt, 1e-3):.1f} new pairs/s) -> {out_path}")
    return {"seconds": round(dt, 2), **hygiene}


# ---------------------------------------------------------------------------
# 4. `biophys_swap.parquet`
# ---------------------------------------------------------------------------

SWAP_SCHEMA: list[tuple[str, pa.DataType]] = [
    ("species", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("dg_bind_a", pa.float32()),
    ("dg_bind_b", pa.float32()),
    ("ddg_swap_ab", pa.float32()),
    ("ddg_swap_ba", pa.float32()),
    ("clash_delta_ab", pa.float32()),
    ("clash_delta_ba", pa.float32()),
    ("bsa_delta_ab", pa.float32()),
    ("bsa_delta_ba", pa.float32()),
    ("hbond_pres_ab", pa.float32()),
    ("hbond_pres_ba", pa.float32()),
    ("swap_feas_ab", pa.float32()),
    ("swap_feas_ba", pa.float32()),
    ("mean_ddg_swap", pa.float32()),
    ("max_ddg_swap", pa.float32()),
    ("min_swap_feas", pa.float32()),
    ("mean_swap_feas", pa.float32()),
    ("n_partners_a", pa.int32()),
    ("n_partners_b", pa.int32()),
]

_SWAP_AF_MAP: dict[tuple[str, str], str] = {}
_SWAP_PDB_PATHS: dict[str, str] = {}
_SWAP_REPACK: bool = True
_SWAP_RELAX_ITERS: int = 5
_SWAP_MIN_PLDDT: float = 50.0


def _swap_chunk_worker(
    items: list[
        tuple[
            str,
            str,
            str,
            tuple[str, str, str] | None,
            tuple[str, str, str] | None,
            int,
            int,
        ]
    ],
) -> list[tuple[str, str, str, np.ndarray, int, int]]:
    """Run directed `calyx.partner_swap_ddg` for `A->B` and/or `B->A` and compute reciprocal summaries."""
    pdb_cache: dict[str, dict[str, bytes]] = {}
    af_cache: dict[tuple[str, str], bytes] = {}
    repack = _SWAP_REPACK
    relax = _SWAP_RELAX_ITERS
    min_p = _SWAP_MIN_PLDDT

    def _get_pdb_chains(pid: str) -> dict[str, bytes]:
        cm = pdb_cache.get(pid)
        if cm is None:
            raw = gzip.decompress(Path(_SWAP_PDB_PATHS[pid]).read_bytes())
            cm = split_pdb_chains_model1(raw)
            if len(pdb_cache) >= 32:
                pdb_cache.clear()
            pdb_cache[pid] = cm
        return cm

    def _get_af(key: tuple[str, str]) -> bytes:
        b = af_cache.get(key)
        if b is None:
            raw = gzip.decompress(Path(_SWAP_AF_MAP[key]).read_bytes())
            b = filter_afdb_plddt(raw, min_p)
            if len(af_cache) >= 64:
                af_cache.clear()
            af_cache[key] = b
        return b

    out: list[tuple[str, str, str, np.ndarray, int, int]] = []
    for sp, ga, gb, spec_ab, spec_ba, np_a, np_b in items:
        vals = np.full(16, np.nan, dtype=np.float64)
        # Direction A -> B: swap B (AFDB) onto A in complex (A:P)
        if spec_ab is not None and (sp, gb) in _SWAP_AF_MAP:
            pid_a, ch_a, ch_p = spec_ab
            try:
                cm = _get_pdb_chains(pid_a)
                ba_c = cm.get(ch_a)
                bp_c = cm.get(ch_p)
                bb_af = _get_af((sp, gb))
                if ba_c and bp_c and bb_af:
                    r = calyx.partner_swap_ddg(
                        ba_c,
                        bp_c,
                        bb_af,
                        repack_interface=repack,
                        relax_iters=relax,
                    )
                    vals[0] = r.dg_bind_a
                    vals[2] = r.ddg_swap
                    vals[4] = r.steric_clash_delta
                    vals[6] = r.bsa_delta
                    vals[8] = r.hbond_preservation_frac
                    vals[10] = r.swap_feasibility
            except Exception:
                pass

        # Direction B -> A: swap A (AFDB) onto B in complex (B:Q)
        if spec_ba is not None and (sp, ga) in _SWAP_AF_MAP:
            pid_b, ch_b, ch_q = spec_ba
            try:
                cm = _get_pdb_chains(pid_b)
                bb_c = cm.get(ch_b)
                bq_c = cm.get(ch_q)
                ba_af = _get_af((sp, ga))
                if bb_c and bq_c and ba_af:
                    r = calyx.partner_swap_ddg(
                        bb_c,
                        bq_c,
                        ba_af,
                        repack_interface=repack,
                        relax_iters=relax,
                    )
                    vals[1] = r.dg_bind_a
                    vals[3] = r.ddg_swap
                    vals[5] = r.steric_clash_delta
                    vals[7] = r.bsa_delta
                    vals[9] = r.hbond_preservation_frac
                    vals[11] = r.swap_feasibility
            except Exception:
                pass

        ddg_list = [x for x in (vals[2], vals[3]) if math.isfinite(x)]
        feas_list = [x for x in (vals[10], vals[11]) if math.isfinite(x)]
        if ddg_list:
            vals[12] = float(sum(ddg_list) / len(ddg_list))
            vals[13] = float(max(ddg_list))
        if feas_list:
            vals[14] = float(min(feas_list))
            vals[15] = float(sum(feas_list) / len(feas_list))

        if ddg_list or feas_list:
            out.append((sp, ga, gb, vals, np_a, np_b))
    return out


def build_swap_table(
    pair_candidates: pl.DataFrame,
    pdb_paths: dict[str, str],
    af_df: pl.DataFrame,
    genes_df: pl.DataFrame,
    *,
    workers: int = 24,
    nice_val: int = 5,
    repack_interface: bool = True,
    relax_iters: int = 0,
    min_plddt: float = 50.0,
    scope: str = "slb_fam",
    limit: int | None = None,
    out_path: Path = SWAP_OUT,
) -> dict[str, Any]:
    """Compute `biophys_swap.parquet` across paralog pairs with contacting PDB partner complexes."""
    global _SWAP_AF_MAP, _SWAP_PDB_PATHS, _SWAP_REPACK, _SWAP_RELAX_ITERS, _SWAP_MIN_PLDDT

    t0 = time.perf_counter()
    af_map = {(sp, g): p for sp, g, p in af_df.select("species", "gene_id", "path").iter_rows()}
    valid_genes = set(genes_df.select("species", "gene_id").iter_rows())

    # Extract directly contacting partner complexes (n_contacts_10a >= 1, prioritizing >= 5, high-res, strong contact).
    contacting = pair_candidates.filter(pl.col("n_contacts_10a") > 0)
    # Directed view: gene -> (partner_gene, pdb_id, chain_self, chain_partner, n_contacts, res, cov)
    dir_a = contacting.select(
        "species",
        pl.col("gene_a").alias("gene"),
        pl.col("gene_b").alias("partner"),
        "pdb_id",
        pl.col("chain_a").alias("ch_self"),
        pl.col("chain_b").alias("ch_partner"),
        "n_contacts_10a",
        "resolution",
        (pl.col("len_a") + pl.col("len_b")).alias("cov"),
    )
    dir_b = contacting.select(
        "species",
        pl.col("gene_b").alias("gene"),
        pl.col("gene_a").alias("partner"),
        "pdb_id",
        pl.col("chain_b").alias("ch_self"),
        pl.col("chain_a").alias("ch_partner"),
        "n_contacts_10a",
        "resolution",
        (pl.col("len_a") + pl.col("len_b")).alias("cov"),
    )
    dir_all = (
        pl.concat([dir_a, dir_b])
        .with_columns(
            (pl.col("n_contacts_10a") >= 5).alias("_strong"),
            (pl.col("resolution") <= 3.5).alias("_hi_res"),
        )
        .sort(
            ["species", "gene", "_strong", "_hi_res", "n_contacts_10a", "resolution", "cov", "pdb_id"],
            descending=[False, False, True, True, True, False, True, False],
        )
    )

    # For each (species, gene), keep count of distinct contacting partner genes and top-2 distinct partner templates
    # (keeping top-2 distinct partners ensures we can pick a third partner P != B whenever one exists!).
    n_partners_map: dict[tuple[str, str], int] = {}
    top_templates: dict[tuple[str, str], list[tuple[str, str, str, str]]] = defaultdict(list)
    seen_partners: dict[tuple[str, str], set[str]] = defaultdict(set)
    for sp, g, p, pid, ch_s, ch_p in dir_all.select("species", "gene", "partner", "pdb_id", "ch_self", "ch_partner").iter_rows():
        key = (sp, g)
        pset = seen_partners[key]
        if p not in pset:
            pset.add(p)
            if len(top_templates[key]) < 2:
                top_templates[key].append((p, pid, ch_s, ch_p))
    for key, pset in seen_partners.items():
        n_partners_map[key] = len(pset)

    def _pick_template(gene_key: tuple[str, str], other_gene: str) -> tuple[str, str, str] | None:
        tpls = top_templates.get(gene_key)
        if not tpls:
            return None
        for p, pid, ch_s, ch_p in tpls:
            if p != other_gene:
                return (pid, ch_s, ch_p)
        # Fallback to A:B heteromer complex if the only contacting partner is the paralog itself.
        _, pid, ch_s, ch_p = tpls[0]
        return (pid, ch_s, ch_p)

    # Build paralog pair universe:
    # - scope="slb_fam": 100% SLB paralogs U slb/families U top-2 diamond backups (~22k-28k pairs)
    # - scope="all":     also adds all non-giant orthogroups U diamond top-8 (~49k pairs)
    sl = pl.scan_parquet(CORPUS_DIR / "sl_screens.parquet")
    sl_par = (
        sl.filter(pl.col("is_paralog") | (pl.col("og_a") == pl.col("og_b")))
        .select("species", "gene_a", "gene_b")
        .collect()
    )
    fam = pl.read_parquet(DATA_DIR / "slb/families.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    fam_p = (
        fam.select("species", "family", pl.col("gene").alias("gene_a"))
        .join(fam.select("species", "family", pl.col("gene").alias("gene_b")), on=["species", "family"])
        .filter(pl.col("gene_a") < pl.col("gene_b"))
        .select("species", "gene_a", "gene_b")
    )
    pdiam = pl.read_parquet(DATA_DIR / "features/paralog_diamond.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    if scope == "slb_fam":
        diam_p = pdiam.filter((pl.col("rank_a") <= 2) | (pl.col("rank_b") <= 2)).select("species", "gene_a", "gene_b")
        par_parts = [sl_par, fam_p, diam_p]
    else:
        ogs = pl.read_parquet(CORPUS_DIR / "orthogroups.parquet").filter(~pl.col("is_giant")).select("species", "og_id", "gene_id")
        og_p = (
            ogs.join(ogs, on=["species", "og_id"], suffix="_b")
            .filter(pl.col("gene_id") < pl.col("gene_id_b"))
            .select("species", pl.col("gene_id").alias("gene_a"), pl.col("gene_id_b").alias("gene_b"))
        )
        diam_p = pdiam.filter((pl.col("rank_a") <= 8) | (pl.col("rank_b") <= 8)).select("species", "gene_a", "gene_b")
        par_parts = [sl_par, fam_p, og_p, diam_p]

    all_par = (
        pl.concat(par_parts)
        .select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
        )
        .filter(pl.col("gene_a") != pl.col("gene_b"))
        .unique()
        .sort(["species", "gene_a", "gene_b"])
    )

    work_items: list[
        tuple[str, str, str, tuple[str, str, str] | None, tuple[str, str, str] | None, int, int]
    ] = []
    n_both = 0
    for sp, ga, gb in all_par.iter_rows():
        if (sp, ga) not in valid_genes or (sp, gb) not in valid_genes:
            continue
        tpl_ab = _pick_template((sp, ga), gb) if (sp, gb) in af_map else None
        tpl_ba = _pick_template((sp, gb), ga) if (sp, ga) in af_map else None
        if tpl_ab is None and tpl_ba is None:
            continue
        if tpl_ab is not None and tpl_ba is not None:
            n_both += 1
        work_items.append(
            (sp, ga, gb, tpl_ab, tpl_ba, n_partners_map.get((sp, ga), 0), n_partners_map.get((sp, gb), 0))
        )

    if limit is not None:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(work_items), size=min(limit, len(work_items)), replace=False)
        work_items = [work_items[i] for i in idx]

    # Sort by descending protein length so large complexes launch first (LPT) while keeping small chunks.
    af_len_map = {(sp, g): int(l) for sp, g, l in af_df.select("species", "gene_id", "seq_len").iter_rows()}
    work_items.sort(
        key=lambda x: (
            -max(af_len_map.get((x[0], x[1]), 0), af_len_map.get((x[0], x[2]), 0)),
            x[3][0] if x[3] is not None else x[4][0],
            x[0],
            x[1],
            x[2],
        )
    )

    _SWAP_AF_MAP = af_map
    _SWAP_PDB_PATHS = pdb_paths
    _SWAP_REPACK = repack_interface
    _SWAP_RELAX_ITERS = relax_iters
    _SWAP_MIN_PLDDT = min_plddt

    calyx.load_library()
    chunks = []
    i = 0
    while i < len(work_items):
        x = work_items[i]
        lmax = max(af_len_map.get((x[0], x[1]), 0), af_len_map.get((x[0], x[2]), 0))
        csz = 1 if lmax >= 900 else (4 if lmax >= 500 else 12)
        chunks.append(work_items[i : i + csz])
        i += csz
    _log(
        f"[swap] Starting {len(work_items)} paralog pairs ({n_both} bidirectional, "
        f"{len(chunks)} chunks, {workers} workers, repack={repack_interface}, relax={relax_iters}, min_plddt={min_plddt}) ..."
    )

    results: list[tuple[str, str, str, np.ndarray, int, int]] = []
    done = 0
    last_log = time.perf_counter()
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=min(workers, max(len(chunks), 1)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(nice_val,),
    ) as ex:
        futs = [ex.submit(_swap_chunk_worker, ch) for ch in chunks]
        for fut in as_completed(futs):
            res_chunk = fut.result()
            results.extend(res_chunk)
            done += len(res_chunk)
            now = time.perf_counter()
            if now - last_log >= 20.0 or done >= len(work_items):
                dt = now - t0
                rate = done / max(dt, 1e-3)
                eta = max(len(work_items) - done, 0) / max(rate, 1e-6)
                _log(f"  [swap] {done}/{len(work_items)} ({100.0 * done / max(len(work_items), 1):.1f}%) | {rate:.1f} pairs/s | elapsed={dt:.0f}s | eta={eta:.0f}s")
                last_log = now

    results.sort(key=lambda r: (r[0], r[1], r[2]))
    n = len(results)
    mat = np.vstack([r[3] for r in results]) if n > 0 else np.empty((0, 16), dtype=np.float64)

    table = pa.table(
        {
            "species": pa.array([r[0] for r in results], type=pa.string()),
            "gene_a": pa.array([r[1] for r in results], type=pa.string()),
            "gene_b": pa.array([r[2] for r in results], type=pa.string()),
            "dg_bind_a": _pa_float32(mat[:, 0]),
            "dg_bind_b": _pa_float32(mat[:, 1]),
            "ddg_swap_ab": _pa_float32(mat[:, 2]),
            "ddg_swap_ba": _pa_float32(mat[:, 3]),
            "clash_delta_ab": _pa_float32(mat[:, 4]),
            "clash_delta_ba": _pa_float32(mat[:, 5]),
            "bsa_delta_ab": _pa_float32(mat[:, 6]),
            "bsa_delta_ba": _pa_float32(mat[:, 7]),
            "hbond_pres_ab": _pa_float32(mat[:, 8]),
            "hbond_pres_ba": _pa_float32(mat[:, 9]),
            "swap_feas_ab": _pa_float32(mat[:, 10]),
            "swap_feas_ba": _pa_float32(mat[:, 11]),
            "mean_ddg_swap": _pa_float32(mat[:, 12]),
            "max_ddg_swap": _pa_float32(mat[:, 13]),
            "min_swap_feas": _pa_float32(mat[:, 14]),
            "mean_swap_feas": _pa_float32(mat[:, 15]),
            "n_partners_a": _pa_int32(np.array([r[4] for r in results], dtype=np.int32)),
            "n_partners_b": _pa_int32(np.array([r[5] for r in results], dtype=np.int32)),
        }
    )
    if limit is None:
        _atomic_write_parquet(table, out_path)
        hygiene = verify_table_hygiene(out_path, SWAP_SCHEMA, is_pair_table=True)
    else:
        hygiene = {"n_rows": n}
    dt = time.perf_counter() - t0
    _log(f"[swap] DONE {n} rows in {dt:.1f}s ({n / max(dt, 1e-3):.1f} pairs/s) -> {out_path}")
    return {"seconds": round(dt, 2), **hygiene}


# ---------------------------------------------------------------------------
# 5. `backups.parquet`
# ---------------------------------------------------------------------------

BACKUPS_SCHEMA: list[tuple[str, pa.DataType]] = [
    ("species", pa.string()),
    ("gene_id", pa.string()),
    ("backup_gene_id", pa.string()),
    ("rank", pa.int8()),
    ("seq_id", pa.float32()),
    ("tm_score", pa.float32()),
    ("pocket_eq", pa.float32()),
    ("swap_feas", pa.float32()),
    ("is_wgd", pa.bool_()),
]

_TM_AF_MAP: dict[tuple[str, str], str] = {}


def _tmalign_chunk_worker(pairs: list[tuple[str, str, str]]) -> list[tuple[str, str, str, float]]:
    """Compute symmetric `calyx.tmalign_ca` scores for canonical `(species, gene_a, gene_b)` pairs."""
    ca_cache: dict[tuple[str, str], np.ndarray] = {}

    def _get_ca(key: tuple[str, str]) -> np.ndarray:
        arr = ca_cache.get(key)
        if arr is None:
            arr = extract_afdb_ca(_TM_AF_MAP[key])
            if len(ca_cache) >= 128:
                ca_cache.clear()
            ca_cache[key] = arr
        return arr

    out: list[tuple[str, str, str, float]] = []
    for sp, ga, gb in pairs:
        try:
            ca_a = _get_ca((sp, ga))
            ca_b = _get_ca((sp, gb))
            if len(ca_a) < 5 or len(ca_b) < 5:
                out.append((sp, ga, gb, math.nan))
                continue
            r = calyx.tmalign_ca(ca_a, ca_b)
            tm = 0.5 * (float(r.tm_norm_a) + float(r.tm_norm_b))
            out.append((sp, ga, gb, tm if math.isfinite(tm) else math.nan))
        except Exception:
            out.append((sp, ga, gb, math.nan))
    return out


def build_backups_table(
    af_df: pl.DataFrame,
    genes_df: pl.DataFrame,
    *,
    top_k: int = 8,
    workers: int = 24,
    nice_val: int = 5,
    pocket_path: Path = POCKET_OUT,
    swap_path: Path = SWAP_OUT,
    out_path: Path = BACKUPS_OUT,
) -> dict[str, Any]:
    """Build per-gene top-8 structural/homolog backup table `backups.parquet` across all 7 species."""
    global _TM_AF_MAP

    t0 = time.perf_counter()
    valid_genes = genes_df.select("species", "gene_id").unique()
    af_map = {(sp, g): p for sp, g, p in af_df.select("species", "gene_id", "path").iter_rows()}

    # 1. Load canonical pair-level features from DIAMOND, Ensembl, Pocket, Swap, Families, and non-giant OGs.
    pdiam = (
        pl.read_parquet(DATA_DIR / "features/paralog_diamond.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES))
        .select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            pl.coalesce([pl.col("ident_global"), pl.col("pident")]).cast(pl.Float32).alias("diam_seq_id"),
            pl.col("bitscore").cast(pl.Float32).alias("diam_bitscore"),
            pl.col("rank_a"),
            pl.col("rank_b"),
        )
        .filter(pl.col("gene_a") != pl.col("gene_b"))
        .sort(["species", "gene_a", "gene_b", "diam_seq_id"], descending=[False, False, False, True])
        .unique(subset=["species", "gene_a", "gene_b"], keep="first")
    )

    pens = (
        pl.read_parquet(DATA_DIR / "features/paralog_ensembl.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES))
        .select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            pl.when(pl.col("identity_a").is_not_null() & pl.col("identity_b").is_not_null())
            .then(((pl.col("identity_a") + pl.col("identity_b")) * 0.5).cast(pl.Float32))
            .otherwise(pl.coalesce([pl.col("identity_min"), pl.col("identity_max")]).cast(pl.Float32))
            .alias("ens_seq_id"),
            ((pl.col("wgd_pair") == True) | (pl.col("ohnolog_level") >= 1)).fill_null(False).alias("is_wgd"),  # noqa: E712
        )
        .filter(pl.col("gene_a") != pl.col("gene_b"))
        .sort(["species", "gene_a", "gene_b", "is_wgd", "ens_seq_id"], descending=[False, False, False, True, True])
        .unique(subset=["species", "gene_a", "gene_b"], keep="first")
    )

    pocket_df = (
        pl.read_parquet(pocket_path, columns=["species", "gene_a", "gene_b", "global_tm_score", "pocket_equivalence"])
        if pocket_path.exists()
        else pl.DataFrame(
            schema={
                "species": pl.String,
                "gene_a": pl.String,
                "gene_b": pl.String,
                "global_tm_score": pl.Float32,
                "pocket_equivalence": pl.Float32,
            }
        )
    )
    swap_df = (
        pl.read_parquet(
            swap_path,
            columns=["species", "gene_a", "gene_b", "swap_feas_ab", "swap_feas_ba", "mean_swap_feas"],
        )
        if swap_path.exists()
        else pl.DataFrame(
            schema={
                "species": pl.String,
                "gene_a": pl.String,
                "gene_b": pl.String,
                "swap_feas_ab": pl.Float32,
                "swap_feas_ba": pl.Float32,
                "mean_swap_feas": pl.Float32,
            }
        )
    )

    # Also include slb/families and small non-giant orthogroups (size <= 25) so family paralogs are always eligible.
    fam = pl.read_parquet(DATA_DIR / "slb/families.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    fam_pairs = (
        fam.select("species", "family", pl.col("gene").alias("gene_a"))
        .join(fam.select("species", "family", pl.col("gene").alias("gene_b")), on=["species", "family"])
        .filter(pl.col("gene_a") < pl.col("gene_b"))
        .select("species", "gene_a", "gene_b")
        .unique()
    )
    ogs = (
        pl.read_parquet(CORPUS_DIR / "orthogroups.parquet")
        .filter((~pl.col("is_giant")) & (pl.col("og_size") <= 25))
        .select("species", "og_id", "gene_id")
    )
    og_pairs = (
        ogs.join(ogs, on=["species", "og_id"], suffix="_b")
        .filter(pl.col("gene_id") < pl.col("gene_id_b"))
        .select("species", pl.col("gene_id").alias("gene_a"), pl.col("gene_id_b").alias("gene_b"))
        .unique()
    )

    # Keep top-16 per gene from diamond/ensembl plus all pocket/swap/fam/small-OG pairs before unified ranking.
    diam_pre = pdiam.filter((pl.col("rank_a") <= 16) | (pl.col("rank_b") <= 16)).select("species", "gene_a", "gene_b")
    ens_pre = (
        pl.concat(
            [
                pens.select("species", pl.col("gene_a").alias("g"), pl.col("gene_b").alias("b"), "ens_seq_id", "is_wgd"),
                pens.select("species", pl.col("gene_b").alias("g"), pl.col("gene_a").alias("b"), "ens_seq_id", "is_wgd"),
            ]
        )
        .sort(["species", "g", "is_wgd", "ens_seq_id", "b"], descending=[False, False, True, True, False])
        .with_columns(pl.col("g").cum_count().over(["species", "g"]).alias("_rk"))
        .filter(pl.col("_rk") <= 16)
        .select(
            "species",
            pl.min_horizontal("g", "b").alias("gene_a"),
            pl.max_horizontal("g", "b").alias("gene_b"),
        )
        .unique()
    )

    cand_undir = (
        pl.concat(
            [
                diam_pre,
                ens_pre,
                pocket_df.select("species", "gene_a", "gene_b"),
                swap_df.select("species", "gene_a", "gene_b"),
                fam_pairs,
                og_pairs,
            ]
        )
        .unique()
        .join(valid_genes, left_on=["species", "gene_a"], right_on=["species", "gene_id"], how="semi")
        .join(valid_genes, left_on=["species", "gene_b"], right_on=["species", "gene_id"], how="semi")
    )

    # Attach all pair attributes onto the undirected candidate table.
    enriched = (
        cand_undir.join(pdiam.select("species", "gene_a", "gene_b", "diam_seq_id"), on=["species", "gene_a", "gene_b"], how="left")
        .join(pens.select("species", "gene_a", "gene_b", "ens_seq_id", "is_wgd"), on=["species", "gene_a", "gene_b"], how="left")
        .join(pocket_df, on=["species", "gene_a", "gene_b"], how="left")
        .join(swap_df, on=["species", "gene_a", "gene_b"], how="left")
        .with_columns(
            pl.coalesce([pl.col("diam_seq_id"), pl.col("ens_seq_id")]).cast(pl.Float32).alias("seq_id"),
            pl.col("global_tm_score").cast(pl.Float32).alias("tm_score"),
            pl.col("pocket_equivalence").cast(pl.Float32).alias("pocket_eq"),
            pl.col("is_wgd").fill_null(False).alias("is_wgd"),
        )
    )

    # Expand to directed (species, gene_id -> backup_gene_id) keeping directed swap_feas where available.
    dir_fwd = enriched.select(
        "species",
        pl.col("gene_a").alias("gene_id"),
        pl.col("gene_b").alias("backup_gene_id"),
        "seq_id",
        "tm_score",
        "pocket_eq",
        pl.coalesce([pl.col("swap_feas_ab"), pl.col("mean_swap_feas")]).cast(pl.Float32).alias("swap_feas"),
        "is_wgd",
    )
    dir_rev = enriched.select(
        "species",
        pl.col("gene_b").alias("gene_id"),
        pl.col("gene_a").alias("backup_gene_id"),
        "seq_id",
        "tm_score",
        "pocket_eq",
        pl.coalesce([pl.col("swap_feas_ba"), pl.col("mean_swap_feas")]).cast(pl.Float32).alias("swap_feas"),
        "is_wgd",
    )
    directed = pl.concat([dir_fwd, dir_rev]).filter(pl.col("gene_id") != pl.col("backup_gene_id"))

    # Clean non-finite floats before ranking
    for col in ("seq_id", "tm_score", "pocket_eq", "swap_feas"):
        directed = directed.with_columns(
            pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None).cast(pl.Float32).alias(col)
        )

    # Composite structural/sequence substitutability ranking score (strictly normalized over observed modalities).
    w_p = pl.when(pl.col("pocket_eq").is_not_null()).then(0.45).otherwise(0.0)
    w_t = pl.when(pl.col("tm_score").is_not_null()).then(0.35).otherwise(0.0)
    w_s = pl.when(pl.col("seq_id").is_not_null()).then(0.20).otherwise(0.0)
    w_sum = w_p + w_t + w_s
    base_score = (
        pl.when(w_sum > 0.0)
        .then(
            (
                w_p * pl.col("pocket_eq").fill_null(0.0)
                + w_t * pl.col("tm_score").fill_null(0.0)
                + w_s * pl.col("seq_id").fill_null(0.0)
            )
            / w_sum
        )
        .otherwise(0.0)
    )
    rank_score = (
        base_score
        + 0.03 * pl.col("swap_feas").fill_null(0.0)
        + pl.when(pl.col("is_wgd")).then(0.01).otherwise(0.0)
        + pl.when(pl.col("pocket_eq").is_not_null() | pl.col("tm_score").is_not_null()).then(0.005).otherwise(0.0)
    )

    top_df = (
        directed.with_columns(rank_score.alias("_score"))
        .sort(["species", "gene_id", "_score", "seq_id", "backup_gene_id"], descending=[False, False, True, True, False])
        .with_columns((pl.col("backup_gene_id").cum_count().over(["species", "gene_id"]) - 1).alias("rank"))
        .filter(pl.col("rank") < top_k)
        .with_columns(pl.col("rank").cast(pl.Int8))
        .drop("_score")
    )

    # Backfill missing `tm_score` via `calyx.tmalign_ca` on ALL top-8 candidates where both genes have AFDB monomers.
    need_tm_df = (
        top_df.filter(pl.col("tm_score").is_null())
        .select(
            "species",
            pl.min_horizontal("gene_id", "backup_gene_id").alias("gene_a"),
            pl.max_horizontal("gene_id", "backup_gene_id").alias("gene_b"),
        )
        .unique()
    )
    need_tm_pairs = [
        (sp, ga, gb)
        for sp, ga, gb in need_tm_df.iter_rows()
        if (sp, ga) in af_map and (sp, gb) in af_map
    ]
    _log(f"[backups] Top-{top_k} table has {len(top_df)} rows across {top_df.select('species', 'gene_id').n_unique()} genes; {len(need_tm_pairs)} unique AFDB pairs need calyx.tmalign_ca backfill ...")

    if need_tm_pairs:
        need_tm_pairs.sort()
        _TM_AF_MAP = af_map
        calyx.load_library()
        csz = 64
        chunks = [need_tm_pairs[i : i + csz] for i in range(0, len(need_tm_pairs), csz)]
        tm_results: list[tuple[str, str, str, float]] = []
        done = 0
        t_tm = time.perf_counter()
        last_log = t_tm
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(workers, max(len(chunks), 1)),
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(nice_val,),
        ) as ex:
            futs = [ex.submit(_tmalign_chunk_worker, ch) for ch in chunks]
            for fut in as_completed(futs):
                rc = fut.result()
                tm_results.extend(rc)
                done += len(rc)
                now = time.perf_counter()
                if now - last_log >= 20.0 or done == len(need_tm_pairs):
                    dt_tm = now - t_tm
                    rate = done / max(dt_tm, 1e-3)
                    _log(f"  [backups tmalign] {done}/{len(need_tm_pairs)} ({rate:.1f} pairs/s, {dt_tm:.0f}s)")
                    last_log = now

        tm_fill_df = pl.DataFrame(
            tm_results,
            orient="row",
            schema={"species": pl.String, "gene_a": pl.String, "gene_b": pl.String, "_tm_fill": pl.Float64},
        ).with_columns(
            pl.when(pl.col("_tm_fill").is_finite()).then(pl.col("_tm_fill").cast(pl.Float32)).otherwise(None).alias("_tm_fill")
        )
        top_df = (
            top_df.with_columns(
                pl.min_horizontal("gene_id", "backup_gene_id").alias("_ga"),
                pl.max_horizontal("gene_id", "backup_gene_id").alias("_gb"),
            )
            .join(tm_fill_df, left_on=["species", "_ga", "_gb"], right_on=["species", "gene_a", "gene_b"], how="left")
            .with_columns(pl.coalesce([pl.col("tm_score"), pl.col("_tm_fill")]).cast(pl.Float32).alias("tm_score"))
            .drop(["_ga", "_gb", "_tm_fill"])
        )

        # Re-rank top-K with freshly populated tm_score!
        w_p2 = pl.when(pl.col("pocket_eq").is_not_null()).then(0.45).otherwise(0.0)
        w_t2 = pl.when(pl.col("tm_score").is_not_null()).then(0.35).otherwise(0.0)
        w_s2 = pl.when(pl.col("seq_id").is_not_null()).then(0.20).otherwise(0.0)
        w_sum2 = w_p2 + w_t2 + w_s2
        score2 = (
            pl.when(w_sum2 > 0.0)
            .then(
                (
                    w_p2 * pl.col("pocket_eq").fill_null(0.0)
                    + w_t2 * pl.col("tm_score").fill_null(0.0)
                    + w_s2 * pl.col("seq_id").fill_null(0.0)
                )
                / w_sum2
            )
            .otherwise(0.0)
            + 0.03 * pl.col("swap_feas").fill_null(0.0)
            + pl.when(pl.col("is_wgd")).then(0.01).otherwise(0.0)
        )
        top_df = (
            top_df.with_columns(score2.alias("_score"))
            .sort(["species", "gene_id", "_score", "seq_id", "backup_gene_id"], descending=[False, False, True, True, False])
            .with_columns((pl.col("backup_gene_id").cum_count().over(["species", "gene_id"]) - 1).cast(pl.Int8).alias("rank"))
            .drop("_score")
        )

    top_df = top_df.sort(["species", "gene_id", "rank"]).select(
        "species",
        "gene_id",
        "backup_gene_id",
        "rank",
        "seq_id",
        "tm_score",
        "pocket_eq",
        "swap_feas",
        "is_wgd",
    )

    table = pa.table(
        {
            "species": pa.array(top_df["species"].to_list(), type=pa.string()),
            "gene_id": pa.array(top_df["gene_id"].to_list(), type=pa.string()),
            "backup_gene_id": pa.array(top_df["backup_gene_id"].to_list(), type=pa.string()),
            "rank": pa.array(top_df["rank"].to_numpy(), type=pa.int8()),
            "seq_id": _pa_float32(top_df["seq_id"].fill_null(np.nan).to_numpy()),
            "tm_score": _pa_float32(top_df["tm_score"].fill_null(np.nan).to_numpy()),
            "pocket_eq": _pa_float32(top_df["pocket_eq"].fill_null(np.nan).to_numpy()),
            "swap_feas": _pa_float32(top_df["swap_feas"].fill_null(np.nan).to_numpy()),
            "is_wgd": _pa_bool(top_df["is_wgd"].to_numpy()),
        }
    )
    _atomic_write_parquet(table, out_path)
    hygiene = verify_table_hygiene(out_path, BACKUPS_SCHEMA, is_pair_table=False)
    dt = time.perf_counter() - t0
    _log(f"[backups] DONE {len(top_df)} rows in {dt:.1f}s -> {out_path}")
    return {"seconds": round(dt, 2), **hygiene}


# ---------------------------------------------------------------------------
# Biological Sanity Check (Strictly Train-Only SLB Pairs)
# ---------------------------------------------------------------------------


def run_train_biological_sanity() -> None:
    """Print train-only biological sanity diagnostics (obligate heteromers vs interchangeable paralogs)."""
    sl_train = (
        pl.scan_parquet(CORPUS_DIR / "sl_screens.parquet")
        .filter(pl.col("split") == "train")
        .select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            "is_paralog",
            "gi_class",
        )
        .group_by("species", "gene_a", "gene_b")
        .agg(
            pl.col("is_paralog").any().alias("is_paralog"),
            pl.col("gi_class").max().alias("max_gi"),
            pl.col("gi_class").min().alias("min_gi"),
        )
        .collect()
    )

    _log("=== Train-Only Biological Sanity Checks ===")
    if HETEROMER_OUT.exists():
        het = pl.read_parquet(HETEROMER_OUT).join(sl_train, on=["species", "gene_a", "gene_b"], how="inner")
        for cls_name, flt in [
            ("Buffering (min_gi=-1)", pl.col("min_gi") == -1),
            ("Neutral (max_gi=0,min_gi=0)", (pl.col("max_gi") == 0) & (pl.col("min_gi") == 0)),
            ("SL (max_gi=+1)", pl.col("max_gi") == 1),
        ]:
            sub = het.filter(flt)
            if len(sub) > 0:
                _log(
                    f"  [heteromer | {cls_name:27s}] n={len(sub):5d} | "
                    f"bsa_med={sub['interface_bsa'].median():.1f} | "
                    f"bsa>0={100.0 * (sub['interface_bsa'] > 0).mean():.1f}% | "
                    f"oblig_mean={sub['obligate_score'].mean():.3f} | "
                    f"margin_mean={sub['het_vs_backup_margin'].mean():.3f}"
                )

    if ASSEMBLY_OUT.exists():
        asm = pl.read_parquet(ASSEMBLY_OUT).join(sl_train, on=["species", "gene_a", "gene_b"], how="inner")
        for cls_name, flt in [
            ("Buffering (min_gi=-1)", pl.col("min_gi") == -1),
            ("Neutral", (pl.col("max_gi") == 0) & (pl.col("min_gi") == 0)),
            ("SL (max_gi=+1)", pl.col("max_gi") == 1),
        ]:
            sub = asm.filter(flt)
            if len(sub) > 0:
                _log(
                    f"  [assembly  | {cls_name:27s}] n={len(sub):5d} | "
                    f"gnm_conn={100.0 * sub['gnm_connected'].mean():.1f}% | "
                    f"gnm_dccm={sub['gnm_dccm_mean'].mean():.3f} | "
                    f"prs_rel={sub['prs_rel_baseline'].mean():.3f}"
                )

    if POCKET_OUT.exists():
        pkt = pl.read_parquet(POCKET_OUT).join(sl_train.filter(pl.col("is_paralog")), on=["species", "gene_a", "gene_b"], how="inner")
        for cls_name, flt in [
            ("Paralog SL (max_gi=+1)", pl.col("max_gi") == 1),
            ("Paralog Neutral", (pl.col("max_gi") == 0) & (pl.col("min_gi") == 0)),
            ("Paralog Buffering (min_gi=-1)", pl.col("min_gi") == -1),
        ]:
            sub = pkt.filter(flt)
            if len(sub) > 0:
                _log(
                    f"  [pocket    | {cls_name:27s}] n={len(sub):5d} | "
                    f"tm={sub['global_tm_score'].mean():.3f} | "
                    f"pocket_eq={sub['pocket_equivalence'].mean():.3f} | "
                    f"esp_r={sub['esp_pearson_r'].mean():.3f} | "
                    f"div={sub['global_vs_pocket_div'].mean():.3f}"
                )

    if SWAP_OUT.exists():
        sw = pl.read_parquet(SWAP_OUT).join(sl_train.filter(pl.col("is_paralog")), on=["species", "gene_a", "gene_b"], how="inner")
        for cls_name, flt in [
            ("Paralog SL (max_gi=+1)", pl.col("max_gi") == 1),
            ("Paralog Neutral", (pl.col("max_gi") == 0) & (pl.col("min_gi") == 0)),
            ("Paralog Buffering (min_gi=-1)", pl.col("min_gi") == -1),
        ]:
            sub = sw.filter(flt)
            if len(sub) > 0:
                _log(
                    f"  [swap      | {cls_name:27s}] n={len(sub):5d} | "
                    f"ddg_med={sub['mean_ddg_swap'].median():.1f} | "
                    f"feas_mean={sub['mean_swap_feas'].mean():.3f}"
                )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Calyx 3D structural biophysics & backup-homolog tables.")
    parser.add_argument(
        "--only",
        choices=("all", "heteromer", "assembly", "pocket", "swap", "backups", "sanity"),
        default="all",
        help="Which table(s) to materialize",
    )
    parser.add_argument("--workers", type=int, default=28, help="ProcessPool workers")
    parser.add_argument("--nice", type=int, default=5, help="Worker process niceness")
    parser.add_argument("--skip-existing", action="store_true", help="Skip output files that already exist")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for benchmarking (does not write output)")
    parser.add_argument("--anm-modes", type=int, default=20, help="Number of Lanczos ANM modes for heteromer & assembly")
    parser.add_argument("--max-asm-ca", type=int, default=2500, help="Max CA residues per full assembly ENM call")
    parser.add_argument("--pocket-tier", type=int, choices=(1, 2, 3), default=2, help="Pocket candidate pool tier")
    parser.add_argument("--pocket-top-k", type=int, default=6, help="Top-K backups per gene in pocket Tier 2")
    parser.add_argument("--pocket-slb-backups-only", action="store_true", help="Restrict Tier-2 backup expansion to genes in SLB/families")
    parser.add_argument("--pocket-min-plddt", type=float, default=70.0, help="pLDDT floor for AFDB pocket monomers (fallback 50->raw)")
    parser.add_argument("--pocket-voxel-step", type=float, default=0.8, help="Pocket alpha-sphere voxel grid spacing (A)")
    parser.add_argument("--pocket-extend", action="store_true", help="Extend existing biophys_pocket.parquet instead of recomputing done pairs")
    parser.add_argument("--swap-no-repack", action="store_true", help="Disable interface sidechain repacking in partner_swap_ddg")
    parser.add_argument("--swap-relax-iters", type=int, default=0, help="Clash-relaxation L-BFGS iterations in partner_swap_ddg")
    parser.add_argument("--swap-min-plddt", type=float, default=50.0, help="pLDDT floor when trimming disordered AFDB tails for partner swap")
    parser.add_argument("--swap-scope", choices=("slb_fam", "all"), default="slb_fam", help="Paralog candidate scope for swap")
    args = parser.parse_args()

    if args.only == "sanity":
        run_train_biological_sanity()
        return

    t_all = time.perf_counter()
    manifest = pl.read_parquet(MANIFEST_PATH)
    af_df = manifest.filter(pl.col("kind") == "afdb_monomer")
    genes_df = pl.read_parquet(CORPUS_DIR / "genes.parquet")
    chains_df = pl.read_parquet(PDB_CHAINS_PATH)
    res_map = load_pdb_resolutions()

    need_pdb_index = args.only in ("all", "heteromer", "assembly", "swap")
    pair_candidates: pl.DataFrame | None = None
    best_pairs: pl.DataFrame | None = None
    pdb_paths: dict[str, str] = {}
    pdb_total_ca: dict[str, int] = {}

    if need_pdb_index:
        pair_candidates, pdb_paths, pdb_total_ca = build_pdb_contact_index(
            chains_df, res_map, workers=max(16, args.workers), nice_val=args.nice
        )
        best_pairs = select_best_pdb_per_pair(pair_candidates)

    if args.only in ("all", "heteromer"):
        if args.skip_existing and HETEROMER_OUT.exists() and args.limit is None:
            _log(f"[heteromer] Skipping existing {HETEROMER_OUT}")
        else:
            assert best_pairs is not None
            build_heteromer_table(
                best_pairs,
                pdb_paths,
                workers=args.workers,
                nice_val=args.nice,
                anm_n_modes=args.anm_modes,
                limit=args.limit,
            )
            gc.collect()

    if args.only in ("all", "assembly"):
        if args.skip_existing and ASSEMBLY_OUT.exists() and args.limit is None:
            _log(f"[assembly] Skipping existing {ASSEMBLY_OUT}")
        else:
            assert best_pairs is not None
            build_assembly_table(
                best_pairs,
                chains_df,
                pdb_paths,
                pdb_total_ca,
                workers=args.workers,
                nice_val=args.nice,
                anm_modes=args.anm_modes,
                max_asm_ca=args.max_asm_ca,
                limit=args.limit,
            )
            gc.collect()

    if args.only in ("all", "swap"):
        if args.skip_existing and SWAP_OUT.exists() and args.limit is None:
            _log(f"[swap] Skipping existing {SWAP_OUT}")
        else:
            assert pair_candidates is not None
            build_swap_table(
                pair_candidates,
                pdb_paths,
                af_df,
                genes_df,
                workers=args.workers,
                nice_val=args.nice,
                repack_interface=not args.swap_no_repack,
                relax_iters=args.swap_relax_iters,
                min_plddt=args.swap_min_plddt,
                scope=args.swap_scope,
                limit=args.limit,
            )
            gc.collect()

    if args.only in ("all", "pocket"):
        if args.skip_existing and POCKET_OUT.exists() and args.limit is None:
            _log(f"[pocket] Skipping existing {POCKET_OUT}")
        else:
            build_pocket_table(
                af_df,
                genes_df,
                tier=args.pocket_tier,
                top_k_backup=args.pocket_top_k,
                slb_genes_only_for_backups=args.pocket_slb_backups_only,
                workers=args.workers,
                nice_val=args.nice,
                min_plddt=args.pocket_min_plddt,
                voxel_step=args.pocket_voxel_step,
                extend_existing=args.pocket_extend,
                limit=args.limit,
            )
            gc.collect()

    if args.only in ("all", "backups"):
        if args.skip_existing and BACKUPS_OUT.exists() and args.limit is None:
            _log(f"[backups] Skipping existing {BACKUPS_OUT}")
        else:
            build_backups_table(
                af_df,
                genes_df,
                top_k=8,
                workers=args.workers,
                nice_val=args.nice,
            )
            gc.collect()

    if args.limit is None and args.only == "all":
        run_train_biological_sanity()

    _log(f"struct_calyx.py finished in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
