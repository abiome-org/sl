"""Build unified basal cell-state and strictly single-gene perturbation corpus tables.

Writes five flat Arrow/Parquet tables under ``data/corpus/``:
1. ``context_aliases.parquet``    — Deterministic alias map to canonical ``(species, context_id)``.
2. ``cell_states.parquet``        — Multi-species basal multi-omic & condition states (strict Arrow NULLs).
3. ``pert_single.parquet``        — Strictly single-gene viability/knockout profiles across all 7 species.
4. ``pert_single_recoil.parquet`` — Strictly single-gene transcriptional/proteomic recoil matrices.
5. ``pert_pair_surfaces.parquet`` — Per-assay directional & symmetric single-perturbation pair summaries
                                    over the canonical unordered SLB + paralog + PPI pair universe.

Anti-leakage contract:
- Zero combinatorial double-perturbation tables ever enter (explicit assertions on ``gene_b`` / ``is_gi``).
- Zero SLB labels or splits ever enter any computation; all standardization and whitening run solely on
  full unlabeled assay matrices.
- Unobserved cells, unassayed panels (e.g. ``has_abs == 0``), and singleton lineages emit strict Arrow
  NULL bitmaps (never fake ``0.0`` and never floating-point ``NaN``/``Inf``).
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import os
import re
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

from sl.data import DATA_DIR, human_cell_alias_map

SPECIES_LIST = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")
FORBIDDEN_ASSAY_TOKENS = (
    "sga",
    "emap",
    "double",
    "pair",
    "combinatorial",
    "human_paralog",
    "yeast_sga",
    "costanzo",
)
_EXCEL_DATE_RE = re.compile(
    r"^(?:\d{1,2}-(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
    r"|(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)-\d{1,2})$",
    re.IGNORECASE,
)

# Verified clonal derivatives whose parental/euploid DepMap models carry full x0 + CCLE profiles.
HUMAN_CLONAL_DERIVATIVES: dict[str, str] = {
    "RPE1": "ACH-002462",      # RPE1-ss48 (diploid ploidy=2.03, r=0.98-0.99 across all 5 DepMap RPE1 clones)
    "HTERTRPE1": "ACH-002462",
    "HELASS3": "ACH-001086",
    "HELAS3": "ACH-001086",    # HeLa S3 clonal derivative of HeLa (ACH-001086)
}

NONHUMAN_SLB_BASELINES: dict[str, tuple[str, ...]] = {
    "scer": ("S288C", "BY4741", "BY4743"),
    "spom": ("972h-", "972 h-"),
    "bsub": ("168",),
    "cele": ("N2",),
    "dmel": ("S2", "S2R+"),
    "mmus": ("fibroblast",),
}

# ---------------------------------------------------------------------------
# PyArrow schemas & safe writers
# ---------------------------------------------------------------------------

CONTEXT_ALIASES_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("raw_alias", pa.string()),
    ("alias_key", pa.string()),
    ("context_id", pa.string()),
    ("lineage", pa.string()),
    ("alias_type", pa.string()),
    ("has_cell_state", pa.bool_()),
])

CELL_STATES_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("context_id", pa.string()),
    ("lineage", pa.string()),
    ("gene_id", pa.string()),
    ("mrna_raw", pa.float32()),
    ("mrna_z", pa.float32()),
    ("mrna_lin_z", pa.float32()),
    ("protein1_z", pa.float32()),
    ("protein2_z", pa.float32()),
    ("cn_raw", pa.float32()),
    ("cn_z", pa.float32()),
    ("somatic_inact", pa.int8()),
    ("somatic_homdel", pa.int8()),
    ("meth_z", pa.float32()),
])

PERT_SINGLE_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("assay_id", pa.string()),
    ("mechanism", pa.string()),
    ("context_id", pa.string()),
    ("lineage", pa.string()),
    ("gene_id", pa.string()),
    ("viab_raw", pa.float32()),
    ("viab_z", pa.float32()),
    ("viab_cis_resid_z", pa.float32()),
])

PERT_SINGLE_RECOIL_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("assay_id", pa.string()),
    ("mechanism", pa.string()),
    ("context_id", pa.string()),
    ("pert_gene_id", pa.string()),
    ("resp_gene_id", pa.string()),
    ("recoil_raw", pa.float32()),
    ("recoil_z", pa.float32()),
])

PERT_PAIR_SURFACES_SCHEMA = pa.schema([
    ("species", pa.string()),
    ("assay_id", pa.string()),
    ("gene_a", pa.string()),
    ("gene_b", pa.string()),
    ("gls_coess", pa.float32()),
    ("cliff_lin_ab", pa.float32()),
    ("cliff_lin_ba", pa.float32()),
    ("cliff_hinge_ab", pa.float32()),
    ("cliff_hinge_ba", pa.float32()),
    ("cliff_cn_ab", pa.float32()),
    ("cliff_cn_ba", pa.float32()),
    ("cliff_prot_ab", pa.float32()),
    ("cliff_prot_ba", pa.float32()),
    ("cliff_inact_ab", pa.float32()),
    ("cliff_inact_ba", pa.float32()),
    ("recoil_ab", pa.float32()),
    ("recoil_ba", pa.float32()),
    ("profile_corr", pa.float32()),
])


def _clean_key(s: object) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _is_excel_date_symbol(sym: str) -> bool:
    return bool(_EXCEL_DATE_RE.match(sym.strip()))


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


def _pa_i8(arr: np.ndarray | None, valid: np.ndarray | None, n: int) -> pa.Array:
    """Convert int8 array + validity mask to Arrow int8 with strict validity-bitmap NULLs."""
    if arr is None or valid is None:
        return pa.nulls(n, type=pa.int8())
    v = np.asarray(valid, dtype=bool)
    if not v.any():
        return pa.nulls(len(v), type=pa.int8())
    safe = np.where(v, np.asarray(arr, dtype=np.int8), np.int8(0))
    return pa.array(safe, mask=~v, type=pa.int8())


def _pa_const_str(val: str | None, n: int) -> pa.Array:
    if val is None:
        return pa.nulls(n, type=pa.string())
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


def _assert_single_gene_only(assay_id: str, df: pl.DataFrame | None = None) -> None:
    """Enforce hard firewall against combinatorial / double-gene perturbation tables."""
    low = assay_id.lower()
    for tok in FORBIDDEN_ASSAY_TOKENS:
        if tok in low:
            raise ValueError(f"Forbidden combinatorial assay rejected: {assay_id!r} (matched {tok!r})")
    if df is not None:
        if "gene_b" in df.columns:
            nn = df["gene_b"].drop_nulls().len()
            assert nn == 0, f"Assay {assay_id!r} contains {nn} non-null gene_b rows (combinatorial perturbation!)"
        if "is_gi" in df.columns:
            gi_n = int(df["is_gi"].fill_null(False).sum())
            assert gi_n == 0, f"Assay {assay_id!r} contains {gi_n} genetic-interaction rows (is_gi=True)!"


# ---------------------------------------------------------------------------
# Pure unlabeled matrix statistics (zero labels, zero split transductivity)
# ---------------------------------------------------------------------------


def _col_z(X: np.ndarray, *, min_obs: int = 2, clip: float = 6.0) -> np.ndarray:
    """Per-column (per-gene) z-score across rows, preserving NaN where unobserved or degenerate."""
    X = np.asarray(X, dtype=np.float32)
    fin = np.isfinite(X)
    cnt = fin.sum(axis=0, keepdims=True)
    Xf = np.where(fin, X, 0.0)
    mu = Xf.sum(axis=0, keepdims=True) / np.maximum(cnt, 1)
    Xc = np.where(fin, Xf - mu, 0.0)
    var = (Xc * Xc).sum(axis=0, keepdims=True) / np.maximum(cnt, 1)
    sd = np.sqrt(var)
    ok = (cnt >= min_obs) & (sd >= 1e-6)
    z = np.where(fin & ok, np.clip(Xc / np.where(ok, sd, 1.0), -clip, clip), np.nan)
    return z.astype(np.float32)


def _vec_z(x: np.ndarray, *, min_obs: int = 2, clip: float = 6.0) -> np.ndarray:
    """1D z-score across finite entries, preserving NaN."""
    x = np.asarray(x, dtype=np.float32)
    fin = np.isfinite(x)
    if int(fin.sum()) < min_obs:
        return np.full_like(x, np.nan, dtype=np.float32)
    vals = x[fin]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd < 1e-6:
        return np.full_like(x, np.nan, dtype=np.float32)
    return np.where(fin, np.clip((x - mu) / sd, -clip, clip), np.nan).astype(np.float32)


def _lin_resid(X: np.ndarray, lineages: np.ndarray, *, min_lin_obs: int = 2) -> np.ndarray:
    """Subtract within-lineage per-gene mean; singleton lineages (<min_lin_obs) emit NaN."""
    X = np.asarray(X, dtype=np.float32)
    out = np.full_like(X, np.nan, dtype=np.float32)
    fin = np.isfinite(X)
    for lin in np.unique(lineages):
        if lin is None or str(lin) == "" or str(lin) == "None":
            continue
        m = lineages == lin
        sub = X[m]
        fsub = fin[m]
        cnt = fsub.sum(axis=0)
        ok = cnt >= min_lin_obs
        mu = np.where(fsub, sub, 0.0).sum(axis=0) / np.maximum(cnt, 1)
        out[m] = np.where(fsub & ok[None, :], sub - mu[None, :], np.nan)
    return out


def _unit_cols(X: np.ndarray, *, clip: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Column-z-score then normalize each column to unit L2 norm; returns ((N_g, N_r), obs_g)."""
    Xz = _col_z(X, min_obs=2, clip=clip)
    Xf = np.nan_to_num(Xz, nan=0.0)
    nrm = np.linalg.norm(Xf, axis=0, keepdims=True)
    ok = nrm[0] > 1e-6
    U = np.where(ok[None, :], Xf / np.maximum(nrm, 1e-6), 0.0)
    return np.ascontiguousarray(U.T.astype(np.float32)), ok


def _cis_residualize(
    D_raw: np.ndarray,
    E_raw: np.ndarray,
    CN_raw: np.ndarray,
    *,
    min_shared: int = 15,
    clip: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove each gene's own cis-(mRNA, CN) linear effect from its viability profile.

    Returns ``(D_cis_raw_z, D_cis_std_z)`` where entries lacking either ``D_raw`` or both ``(E_raw, CN_raw)``
    on that cell line (or genes with fewer than ``min_shared`` finite pairs) are strictly ``NaN``.
    """
    Dz = _col_z(D_raw, min_obs=min_shared, clip=5.0)
    Ez_raw = _col_z(E_raw, min_obs=min_shared, clip=5.0)
    Cz_raw = _col_z(CN_raw, min_obs=min_shared, clip=5.0)

    has_e = np.isfinite(Ez_raw)
    has_c = np.isfinite(Cz_raw)
    has_cis = has_e | has_c
    fin_d = np.isfinite(Dz) & has_cis
    gene_ok = fin_d.sum(axis=0) >= min_shared

    Ez = np.where(has_e & fin_d, Ez_raw, 0.0)
    Cz = np.where(has_c & fin_d, Cz_raw, 0.0)
    Df = np.where(fin_d, Dz, 0.0)

    # Exact 2-variable Gram-Schmidt projection per gene over finite entries
    en2 = np.maximum((Ez * Ez).sum(axis=0, keepdims=True), 1.0)
    beta_e = (Df * Ez).sum(axis=0, keepdims=True) / en2
    D1 = np.where(fin_d, Df - beta_e * Ez, 0.0)
    gamma = (Cz * Ez).sum(axis=0, keepdims=True) / en2
    Co = np.where(fin_d, Cz - gamma * Ez, 0.0)
    cn2 = np.maximum((Co * Co).sum(axis=0, keepdims=True), 1.0)
    beta_c = (D1 * Co).sum(axis=0, keepdims=True) / cn2
    D_cis = np.where(fin_d & gene_ok[None, :], D1 - beta_c * Co, np.nan).astype(np.float32)
    D_cis_z = _col_z(D_cis, min_obs=min_shared, clip=clip)
    return D_cis, D_cis_z


def _wainberg_gls(D_cis: np.ndarray, *, min_obs: int = 15, shrink: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Wainberg shrinkage-GLS whitening across cell lines; returns ((N_g, C) unit vectors, obs_g)."""
    C = D_cis.shape[0]
    obs = np.isfinite(D_cis).sum(axis=0) >= min_obs
    if int(obs.sum()) < 10 or C < 5:
        return np.zeros((D_cis.shape[1], max(C, 1)), dtype=np.float32), np.zeros(D_cis.shape[1], dtype=bool)
    Dz_all = _col_z(D_cis, min_obs=min_obs, clip=5.0)
    Dz_s = np.nan_to_num(Dz_all[:, obs], nan=0.0)
    Dz_s = Dz_s / np.maximum(Dz_s.std(axis=1, keepdims=True), 1e-4)
    cov = (Dz_s @ Dz_s.T) / float(Dz_s.shape[1])
    tr = float(np.trace(cov)) / float(C)
    reg = (1.0 - shrink) * cov + shrink * tr * np.eye(C, dtype=np.float32)
    ev, u = np.linalg.eigh(reg)
    W = ((u * (1.0 / np.sqrt(np.maximum(ev, 1e-5)))[None, :]) @ u.T).astype(np.float32)
    Dg = W @ np.nan_to_num(Dz_all, nan=0.0)
    nrm = np.linalg.norm(Dg, axis=0, keepdims=True)
    obs = obs & (nrm[0] > 1e-6)
    V = np.where(obs[None, :], Dg / np.maximum(nrm, 1e-6), 0.0)
    return np.ascontiguousarray(V.T.astype(np.float32)), obs


def _qr_whiten(X: np.ndarray, *, k: int = 5, min_obs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Remove top-k global condition PCs via exact randomized range-finder SVD; returns ((N_g, N_r), obs_g)."""
    n_r, n_g = X.shape
    m_req = min_obs if min_obs is not None else max(3, min(10, n_r // 5))
    obs = np.isfinite(X).sum(axis=0) >= m_req
    if int(obs.sum()) < 4 or n_r < 5:
        return np.zeros((n_g, max(n_r, 1)), dtype=np.float32), np.zeros(n_g, dtype=bool)
    Xz = np.nan_to_num(_col_z(X, min_obs=m_req, clip=5.0), nan=0.0)
    nrm = np.linalg.norm(Xz, axis=0, keepdims=True)
    obs = obs & (nrm[0] > 1e-6)
    Xn = np.where(obs[None, :], Xz / np.maximum(nrm, 1e-6), 0.0)
    if min(n_r, int(obs.sum())) <= k + 8:
        return np.ascontiguousarray(Xn.T.astype(np.float32)), obs

    X_sub = Xn[:, obs]
    rng = np.random.default_rng(0)
    p_dim = min(k + 8, min(X_sub.shape) - 1)
    q, _ = np.linalg.qr(X_sub @ rng.standard_normal((X_sub.shape[1], p_dim)).astype(np.float32), mode="reduced")
    q, _ = np.linalg.qr(X_sub @ (X_sub.T @ q), mode="reduced")
    ub, _, _ = np.linalg.svd(q.T @ X_sub, full_matrices=False)
    u = q @ ub[:, :k]  # (n_r, k) orthonormal top-k left singular vectors
    Xw = Xn - u @ (u.T @ Xn)
    nrm2 = np.linalg.norm(Xw, axis=0, keepdims=True)
    obs = obs & (nrm2[0] > 1e-6)
    Xu = np.where(obs[None, :], Xw / np.maximum(nrm2, 1e-6), 0.0)
    return np.ascontiguousarray(Xu.T.astype(np.float32)), obs


def _align_mat(
    M: np.ndarray,
    col_genes: list[str | None],
    g2i: dict[str, int],
    n_g: int,
    row_ids: list[str] | None = None,
    r2i: dict[str, int] | None = None,
    n_r: int | None = None,
) -> np.ndarray:
    """Align (R_src, C_src) matrix into (R_dst, n_g) float32 preserving NaN for unobserved cells."""
    cs, cd, seen_c = [], [], set()
    for j, g in enumerate(col_genes):
        if g is None:
            continue
        ci = g2i.get(str(g))
        if ci is not None and ci not in seen_c:
            seen_c.add(ci)
            cs.append(j)
            cd.append(ci)
    if row_ids is None or r2i is None:
        out = np.full((M.shape[0], n_g), np.nan, dtype=np.float32)
        if cs:
            out[:, np.asarray(cd, dtype=np.int64)] = M[:, np.asarray(cs, dtype=np.int64)]
        return out
    rs, rd, seen_r = [], [], set()
    for i, a in enumerate(row_ids):
        ri = r2i.get(str(a))
        if ri is not None and ri not in seen_r:
            seen_r.add(ri)
            rs.append(i)
            rd.append(ri)
    out = np.full((int(n_r or 0), n_g), np.nan, dtype=np.float32)
    if rs and cs:
        out[np.ix_(np.asarray(rd, dtype=np.int64), np.asarray(cd, dtype=np.int64))] = M[
            np.asarray(rs, dtype=np.int64)
        ][:, np.asarray(cs, dtype=np.int64)]
    return out


def _chunked_dot(A: np.ndarray, B: np.ndarray, ia: np.ndarray, ib: np.ndarray, chunk: int = 32768) -> np.ndarray:
    """Compute row-wise inner product A[ia] . B[ib] in RAM-bounded chunks."""
    n = len(ia)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        out[s:e] = np.einsum("ij,ij->i", A[ia[s:e]], B[ib[s:e]])
    return out


# ---------------------------------------------------------------------------
# Step 1: Canonical gene spine & ID maps
# ---------------------------------------------------------------------------


def load_canonical_genes(data_dir: Path, out_dir: Path) -> dict[str, tuple[list[str], dict[str, int]]]:
    """Load canonical sorted gene lists per species from features/genes + SLB (+ corpus/genes if present)."""
    by_sp: dict[str, set[str]] = {sp_n: set() for sp_n in SPECIES_LIST}
    fg = data_dir / "features/genes.parquet"
    if fg.exists():
        df = pl.read_parquet(fg, columns=["species", "gene_id"])
        for sp_n, gid in df.iter_rows():
            if sp_n in by_sp and gid:
                by_sp[sp_n].add(str(gid))
    cg = out_dir / "genes.parquet"
    if cg.exists():
        df = pl.read_parquet(cg, columns=["species", "gene_id"])
        for sp_n, gid in df.iter_rows():
            if sp_n in by_sp and gid:
                by_sp[sp_n].add(str(gid))
    for p in sorted((data_dir / "slb").glob("pairs_*.parquet")):
        df = pl.scan_parquet(p).select("species", "gene_a", "gene_b").collect()
        for sp_n, ga, gb in df.iter_rows():
            if sp_n in by_sp:
                if ga:
                    by_sp[sp_n].add(str(ga))
                if gb:
                    by_sp[sp_n].add(str(gb))
    out: dict[str, tuple[list[str], dict[str, int]]] = {}
    for sp_n in SPECIES_LIST:
        gs = sorted(by_sp[sp_n])
        out[sp_n] = (gs, {g: i for i, g in enumerate(gs)})
    return out


def load_human_id_lookups(data_dir: Path, h_g2i: dict[str, int]) -> tuple[dict[str, str], dict[str, str]]:
    """Return (uniprot_to_gene, symbol_to_gene) strictly mapped onto canonical human gene IDs."""
    up2gene: dict[str, str] = {}
    sym2gene: dict[str, str] = {}
    idm_path = data_dir / "features/id_map.parquet"
    if not idm_path.exists():
        return up2gene, sym2gene
    idm = pl.read_parquet(idm_path).filter(pl.col("species") == "human")
    for gid, term in idm.select("gene_id", "term").iter_rows():
        if gid not in h_g2i or not term:
            continue
        if term.startswith(("uniprot:", "uniprot_entry:")):
            up2gene.setdefault(term.split(":", 1)[1].strip().upper(), gid)
        elif term.startswith(("symbol:", "alias:", "canonical:")):
            k = term.split(":", 1)[1].strip().upper()
            if k and not _is_excel_date_symbol(k):
                sym2gene.setdefault(k, gid)
    return up2gene, sym2gene


# ---------------------------------------------------------------------------
# Step 2: Human context & multi-omic basal state loader
# ---------------------------------------------------------------------------


@dataclass
class HumanBasalData:
    model_ids: list[str]
    mid2r: dict[str, int]
    lineages: np.ndarray            # (C,) str/object
    mrna_raw: np.ndarray            # (C, G) float32
    cn_raw: np.ndarray              # (C, G) float32
    procan_raw: np.ndarray          # (C, G) float32
    gygi_raw: np.ndarray            # (C, G) float32
    rrbs_raw: np.ndarray            # (C, G) float32
    inact_val: np.ndarray           # (C, G) int8 (0/1 where inact_obs)
    inact_obs: np.ndarray           # (C, G) bool
    homdel_val: np.ndarray          # (C, G) int8 (0/1 where homdel_obs)
    homdel_obs: np.ndarray          # (C, G) bool
    alias_rows: list[tuple[str, str, str, str, str | None, str, bool]]


def load_human_basal_and_aliases(
    data_dir: Path,
    h_genes: list[str],
    h_g2i: dict[str, int],
) -> HumanBasalData:
    """Load all human basal omics matrices aligned by canonical DepMap ModelID and build context aliases."""
    n_g = len(h_genes)
    up2gene, sym2gene = load_human_id_lookups(data_dir, h_g2i)
    omics_dir = data_dir / "omics_human"

    x0 = np.load(data_dir / "x0_human.npz", allow_pickle=True)
    x0_ids = [str(s).strip() for s in x0["ids"]]

    obs_tables: dict[str, pl.DataFrame] = {}
    for name in ("depmap_26q1", "depmap_24q4", "demeter2", "projectscore"):
        p = data_dir / "outcomes" / name / "obs.parquet"
        if p.exists():
            obs_tables[name] = pl.read_parquet(p)

    ccle_dir = data_dir / "evo/ccle_depmap"
    ccle_u = pl.read_parquet(ccle_dir / "units.parquet") if (ccle_dir / "units.parquet").exists() else None
    cmp_df = pl.read_csv(omics_dir / "CMP_model_list.csv", ignore_errors=True) if (omics_dir / "CMP_model_list.csv").exists() else None
    met_df = pl.read_csv(omics_dir / "CCLE_metabolomics.csv", ignore_errors=True) if (omics_dir / "CCLE_metabolomics.csv").exists() else None
    pro_map_df = (
        pl.read_csv(omics_dir / "ProCan_mapping.txt", separator="\t", ignore_errors=True)
        if (omics_dir / "ProCan_mapping.txt").exists()
        else None
    )

    # Full universe of known DepMap ModelIDs (for resolving aliases across all assays/omics)
    all_known_mids: set[str] = set(x0_ids)
    for o in obs_tables.values():
        all_known_mids.update(str(m).strip() for m in o["ModelID"].drop_nulls().to_list() if m)
    if ccle_u is not None:
        all_known_mids.update(str(u).strip() for u in ccle_u["unit"].drop_nulls().to_list() if u)
    if cmp_df is not None:
        all_known_mids.update(
            str(b).strip()
            for b in cmp_df["BROAD_ID"].drop_nulls().to_list()
            if str(b).strip().startswith("ACH-")
        )
    known_sorted = sorted(all_known_mids)
    known2i = {m: i for i, m in enumerate(known_sorted)}

    # Canonical lineage per ModelID (priority: DepMap 26q1 -> 24q4 -> DEMETER2 -> ProjectScore -> CCLE -> CMP)
    mid2lin: dict[str, str] = {}
    for name in ("depmap_26q1", "depmap_24q4", "demeter2", "projectscore"):
        if name not in obs_tables:
            continue
        for mid, lin in obs_tables[name].select("ModelID", "OncotreeLineage").iter_rows():
            if mid and lin and str(mid).strip() not in mid2lin:
                mid2lin[str(mid).strip()] = str(lin).strip()
    if ccle_u is not None:
        for u, lin in ccle_u.select("unit", "lineage").iter_rows():
            if u and lin and str(u).strip() not in mid2lin:
                mid2lin[str(u).strip()] = str(lin).strip()
    if cmp_df is not None and "tissue" in cmp_df.columns:
        for b, tis in cmp_df.select("BROAD_ID", "tissue").iter_rows():
            if b and tis and str(b).strip() not in mid2lin:
                mid2lin[str(b).strip()] = str(tis).strip()

    # Build comprehensive alias map anchored on sl.data.human_cell_alias_map + CMP + CCLE + ProCan
    amap_idx = human_cell_alias_map(known2i)
    alias_to_mid: dict[str, str] = {k: known_sorted[v] for k, v in amap_idx.items()}

    # Track explicit typed aliases for context_aliases.parquet
    # Priority order: lower int = higher precedence when deduplicating (species, raw_alias)
    raw_alias_records: dict[str, tuple[int, str, str]] = {}  # raw_alias -> (prio, context_id, alias_type)

    def _reg_alias(raw: object, mid: str, alias_type: str, prio: int, *, add_key: bool = True) -> None:
        if not raw or mid not in known2i:
            return
        r_str = str(raw).strip()
        if not r_str:
            return
        cur = raw_alias_records.get(r_str)
        if cur is None or prio < cur[0]:
            raw_alias_records[r_str] = (prio, mid, alias_type)
        if add_key:
            k = _clean_key(r_str)
            if k:
                alias_to_mid.setdefault(k, mid)
                if k.startswith("NCI") and len(k) > 4:
                    alias_to_mid.setdefault(k[3:], mid)

    for mid in known_sorted:
        _reg_alias(mid, mid, "model_id", 0, add_key=False)
        alias_to_mid[mid.upper()] = mid
        alias_to_mid[_clean_key(mid)] = mid

    for name in ("depmap_26q1", "depmap_24q4", "demeter2", "projectscore"):
        if name not in obs_tables:
            continue
        for r in obs_tables[name].iter_rows(named=True):
            mid = str(r.get("ModelID") or "").strip()
            if mid not in known2i:
                continue
            _reg_alias(r.get("CellLineName"), mid, "cell_line_name", 2)
            _reg_alias(r.get("StrippedCellLineName"), mid, "stripped_name", 3)
            _reg_alias(r.get("cell"), mid, "cell_line_name", 4)
            rrid = str(r.get("RRID") or "").strip()
            if rrid:
                _reg_alias(rrid, mid, "rrid", 6, add_key=False)
                alias_to_mid.setdefault(rrid.upper(), mid)
                if rrid.startswith("CVCL_"):
                    _reg_alias(f"RRID:{rrid}", mid, "rrid", 6, add_key=False)

    sidm2mid: dict[str, str] = {}
    ccle2mid: dict[str, str] = {}
    if cmp_df is not None:
        for r in cmp_df.iter_rows(named=True):
            mid = str(r.get("BROAD_ID") or "").strip()
            if mid not in known2i:
                continue
            sidm = str(r.get("model_id") or "").strip()
            ccle_id = str(r.get("CCLE_ID") or "").strip()
            mname = str(r.get("model_name") or "").strip()
            if sidm:
                sidm2mid[sidm] = mid
                _reg_alias(sidm, mid, "sidm_id", 5, add_key=False)
                alias_to_mid.setdefault(sidm.upper(), mid)
            if ccle_id:
                ccle2mid[ccle_id.upper()] = mid
                _reg_alias(ccle_id, mid, "ccle_id", 4, add_key=False)
                alias_to_mid.setdefault(ccle_id.upper(), mid)
            if mname:
                _reg_alias(mname, mid, "cell_line_name", 3)
            for syn in str(r.get("synonyms") or "").split(";"):
                s = syn.strip()
                if len(_clean_key(s)) >= 3:
                    _reg_alias(s, mid, "cmp_synonym", 7)

    if met_df is not None:
        for cid, ach in met_df.filter(pl.col("DepMap_ID").is_not_null()).select("CCLE_ID", "DepMap_ID").iter_rows():
            mid = str(ach).strip()
            if cid and mid in known2i:
                ccle2mid[str(cid).strip().upper()] = mid
                _reg_alias(str(cid).strip(), mid, "ccle_id", 4, add_key=False)

    if pro_map_df is not None:
        for cl_name, sidm in pro_map_df.select("Cell_line", "SIDM").iter_rows():
            s = str(sidm or "").strip()
            mid = sidm2mid.get(s)
            if mid:
                _reg_alias(cl_name, mid, "cell_line_name", 4)

    for cname_k, target_mid in HUMAN_CLONAL_DERIVATIVES.items():
        if target_mid in known2i:
            alias_to_mid.setdefault(cname_k, target_mid)

    def _resolve_human_context(ctx: str) -> tuple[str | None, str]:
        s = str(ctx or "").strip()
        if not s:
            return None, "unresolved"
        if "|ACH-" in s:
            cand = s.split("|", 1)[1].strip()
            if cand in known2i:
                return cand, "slb_context"
        for part in reversed(s.split("|")):
            p_up = part.strip().upper()
            p_cl = _clean_key(p_up)
            if p_up in alias_to_mid:
                return alias_to_mid[p_up], ("clonal_derivative" if p_cl in HUMAN_CLONAL_DERIVATIVES else "slb_context")
            if p_cl in alias_to_mid:
                atype = "clonal_derivative" if p_cl in HUMAN_CLONAL_DERIVATIVES else "slb_context"
                return alias_to_mid[p_cl], atype
            if p_cl.startswith("NCI") and len(p_cl) > 4 and p_cl[3:] in alias_to_mid:
                return alias_to_mid[p_cl[3:]], "slb_context"
        return None, "unresolved"

    # Resolve all SLB human contexts
    slb_h_ctxs = sorted(
        pl.concat([
            pl.scan_parquet(p).filter(pl.col("species") == "human").select("context")
            for p in sorted((data_dir / "slb").glob("pairs_*.parquet"))
        ])
        .unique()
        .collect()["context"]
        .to_list()
    )
    slb_resolved_mids: set[str] = set()
    for ctx in slb_h_ctxs:
        mid, atype = _resolve_human_context(ctx)
        if mid is not None:
            slb_resolved_mids.add(mid)
            _reg_alias(ctx, mid, atype, 1 if atype == "slb_context" else 8, add_key=False)

    # Parse ProCan, Gygi, RRBS first so we capture every ModelID with basal omics
    procan_rows: dict[str, list[np.ndarray]] = {}
    procan_genes: list[str] = []
    pro_path = omics_dir / "ProCan_protein_8498.txt"
    if pro_path.exists():
        with pro_path.open("rt") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            keep_c: list[int] = []
            seen_g: set[str] = set()
            for idx, col in enumerate(hdr[1:], 1):
                pts = col.split(";")
                g = up2gene.get(pts[1].strip().upper() if len(pts) > 1 else "") or up2gene.get(pts[0].strip().upper())
                if g and g in h_g2i and g not in seen_g and not _is_excel_date_symbol(g):
                    seen_g.add(g)
                    procan_genes.append(g)
                    keep_c.append(idx)
            for line in fh:
                pts = line.rstrip("\n").split("\t")
                p0 = pts[0].split(";")
                sidm = p0[0].strip()
                cname = p0[1] if len(p0) > 1 else ""
                mid = sidm2mid.get(sidm) or alias_to_mid.get(_clean_key(cname))
                if not mid or mid not in known2i:
                    continue
                row = np.full(len(keep_c), np.nan, dtype=np.float32)
                for j, sj in enumerate(keep_c):
                    if sj < len(pts) and pts[sj]:
                        try:
                            row[j] = float(pts[sj])
                        except ValueError:
                            pass
                procan_rows.setdefault(mid, []).append(row)

    gygi_mids: list[str] = []
    gygi_genes: list[str] = []
    gygi_mat_raw: np.ndarray | None = None
    gygi_path = omics_dir / "Gygi_protein_quant.csv.gz"
    if gygi_path.exists():
        with gzip.open(gygi_path, "rt") as fh:
            rdr = csv.reader(fh)
            hdr = next(rdr)
            g_col = hdr.index("Gene_Symbol")
            u_col = hdr.index("Uniprot_Acc") if "Uniprot_Acc" in hdr else -1
            s_idx: list[int] = []
            seen_m: set[str] = set()
            for ci, c in enumerate(hdr):
                if "_TenPx" not in c:
                    continue
                cid = c.split("_TenPx")[0].strip().upper()
                mid = ccle2mid.get(cid) or alias_to_mid.get(_clean_key(cid.split("_")[0]))
                if mid and mid in known2i and mid not in seen_m:
                    seen_m.add(mid)
                    s_idx.append(ci)
                    gygi_mids.append(mid)
            if s_idx:
                gene_acc: dict[str, list[np.ndarray]] = {}
                for row in rdr:
                    if len(row) <= g_col:
                        continue
                    gs = row[g_col].strip()
                    if _is_excel_date_symbol(gs):
                        continue
                    g: str | None = gs if gs in h_g2i else None
                    if g is None and u_col >= 0 and len(row) > u_col:
                        ua = row[u_col].strip().split("-")[0].upper()
                        g = up2gene.get(ua)
                    if g is None:
                        g = sym2gene.get(gs.upper())
                    if not g or g not in h_g2i:
                        continue
                    vec = np.full(len(s_idx), np.nan, dtype=np.float32)
                    for k, ci in enumerate(s_idx):
                        if ci < len(row) and row[ci]:
                            try:
                                vec[k] = float(row[ci])
                            except ValueError:
                                pass
                    gene_acc.setdefault(g, []).append(vec)
                if gene_acc:
                    gygi_genes = sorted(gene_acc)
                    gygi_mat_raw = np.empty((len(gygi_mids), len(gygi_genes)), dtype=np.float32)
                    with warnings.catch_warnings(), np.errstate(all="ignore"):
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for j, g in enumerate(gygi_genes):
                            arrs = gene_acc[g]
                            gygi_mat_raw[:, j] = arrs[0] if len(arrs) == 1 else np.nanmean(np.vstack(arrs), axis=0)

    rrbs_mids: list[str] = []
    rrbs_genes: list[str] = []
    rrbs_mat_raw: np.ndarray | None = None
    rrbs_path = omics_dir / "CCLE_RRBS_TSS1kb.txt.gz"
    if rrbs_path.exists():
        with gzip.open(rrbs_path, "rt") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            r_idx: list[int] = []
            seen_m = set()
            for ci, cid_raw in enumerate(hdr[3:], 3):
                cid = cid_raw.strip().upper()
                mid = ccle2mid.get(cid) or alias_to_mid.get(_clean_key(cid.split("_")[0]))
                if mid and mid in known2i and mid not in seen_m:
                    seen_m.add(mid)
                    r_idx.append(ci)
                    rrbs_mids.append(mid)
            if r_idx:
                g_acc: dict[str, list[np.ndarray]] = {}
                for line in fh:
                    pts = line.rstrip("\n").split("\t")
                    raw_g = pts[0].split("_")[0].strip()
                    if not raw_g or _is_excel_date_symbol(raw_g):
                        continue
                    g = raw_g if raw_g in h_g2i else sym2gene.get(raw_g.upper())
                    if not g or g not in h_g2i:
                        continue
                    vec = np.full(len(r_idx), np.nan, dtype=np.float32)
                    for k, ci in enumerate(r_idx):
                        if ci < len(pts):
                            v = pts[ci].strip()
                            if v and v.lower() != "nan":
                                try:
                                    vec[k] = float(v)
                                except ValueError:
                                    pass
                    g_acc.setdefault(g, []).append(vec)
                if g_acc:
                    rrbs_genes = sorted(g_acc)
                    rrbs_mat_raw = np.empty((len(rrbs_mids), len(rrbs_genes)), dtype=np.float32)
                    with warnings.catch_warnings(), np.errstate(all="ignore"):
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for j, g in enumerate(rrbs_genes):
                            arrs = g_acc[g]
                            rrbs_mat_raw[:, j] = arrs[0] if len(arrs) == 1 else np.nanmean(np.vstack(arrs), axis=0)

    # Canonical active human cell-line spine: all lines in x0, viability screens, ProCan, Gygi, RRBS, or SLB
    active_mids_set: set[str] = (
        set(x0_ids)
        | set(procan_rows.keys())
        | set(gygi_mids)
        | set(rrbs_mids)
        | slb_resolved_mids
    )
    for o in obs_tables.values():
        active_mids_set.update(str(m).strip() for m in o["ModelID"].drop_nulls().to_list() if m)
    model_ids = sorted(active_mids_set)
    mid2r = {m: i for i, m in enumerate(model_ids)}
    n_c = len(model_ids)
    lineages = np.array([mid2lin.get(m, "") for m in model_ids], dtype=object)

    # Align all basal modalities onto (n_c, n_g)
    mrna_raw = _align_mat(
        x0["expression_values"].astype(np.float32),
        [str(g) for g in x0["expression_genes"]],
        h_g2i,
        n_g,
        x0_ids,
        mid2r,
        n_c,
    )
    cn_raw = _align_mat(
        x0["copy_number_values"].astype(np.float32),
        [str(g) for g in x0["copy_number_genes"]],
        h_g2i,
        n_g,
        x0_ids,
        mid2r,
        n_c,
    )

    procan_raw = np.full((n_c, n_g), np.nan, dtype=np.float32)
    if procan_rows and procan_genes:
        p_mids = sorted(procan_rows)
        M_pro = np.empty((len(p_mids), len(procan_genes)), dtype=np.float32)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            for i, m in enumerate(p_mids):
                arrs = procan_rows[m]
                M_pro[i] = arrs[0] if len(arrs) == 1 else np.nanmean(np.vstack(arrs), axis=0)
        procan_raw = _align_mat(M_pro, procan_genes, h_g2i, n_g, p_mids, mid2r, n_c)

    gygi_raw = (
        _align_mat(gygi_mat_raw, gygi_genes, h_g2i, n_g, gygi_mids, mid2r, n_c)
        if gygi_mat_raw is not None
        else np.full((n_c, n_g), np.nan, dtype=np.float32)
    )
    rrbs_raw = (
        _align_mat(rrbs_mat_raw, rrbs_genes, h_g2i, n_g, rrbs_mids, mid2r, n_c)
        if rrbs_mat_raw is not None
        else np.full((n_c, n_g), np.nan, dtype=np.float32)
    )

    # Somatic inactivation & absolute homozygous deletion with STRICT panel/assay coverage masks
    inact_val = np.zeros((n_c, n_g), dtype=np.int8)
    inact_obs = np.zeros((n_c, n_g), dtype=bool)
    homdel_val = np.zeros((n_c, n_g), dtype=np.int8)
    homdel_obs = np.zeros((n_c, n_g), dtype=bool)
    if ccle_u is not None and (ccle_dir / "genes.parquet").exists():
        ccle_genes = [str(g) for g in pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()]
        cs, cd, seen_c = [], [], set()
        for j, g in enumerate(ccle_genes):
            ci = h_g2i.get(g)
            if ci is not None and ci not in seen_c:
                seen_c.add(ci)
                cs.append(j)
                cd.append(ci)
        cs_arr = np.asarray(cs, dtype=np.int64)
        cd_arr = np.asarray(cd, dtype=np.int64)
        u_list = [str(u).strip() for u in ccle_u["unit"].to_list()]
        has_abs_flags = [str(x) == "1" for x in ccle_u["has_abs"].to_list()]

        rs_all, rd_all, rs_abs, rd_abs = [], [], [], []
        seen_r: set[int] = set()
        for i, (u, habs) in enumerate(zip(u_list, has_abs_flags)):
            ri = mid2r.get(u)
            if ri is not None and ri not in seen_r:
                seen_r.add(ri)
                rs_all.append(i)
                rd_all.append(ri)
                if habs:
                    rs_abs.append(i)
                    rd_abs.append(ri)

        if rs_all and cs and (ccle_dir / "inact.npz").exists():
            M_in = sp.load_npz(ccle_dir / "inact.npz").tocsr()
            sub_in = (M_in[np.asarray(rs_all)][:, cs_arr].toarray() > 0).astype(np.int8)
            inact_val[np.ix_(np.asarray(rd_all), cd_arr)] = sub_in
            inact_obs[np.ix_(np.asarray(rd_all), cd_arr)] = True

        # Only cell lines with has_abs == '1' were assayed for absolute homozygous deletion; has_abs == '0' stays NULL!
        if rs_abs and cs and (ccle_dir / "homdel_abs.npz").exists():
            M_hd = sp.load_npz(ccle_dir / "homdel_abs.npz").tocsr()
            sub_hd = (M_hd[np.asarray(rs_abs)][:, cs_arr].toarray() > 0).astype(np.int8)
            homdel_val[np.ix_(np.asarray(rd_abs), cd_arr)] = sub_hd
            homdel_obs[np.ix_(np.asarray(rd_abs), cd_arr)] = True

    # Determine which human contexts actually have >= 1 basal cell-state observation
    has_basal_row = (
        np.isfinite(mrna_raw).any(axis=1)
        | np.isfinite(cn_raw).any(axis=1)
        | np.isfinite(procan_raw).any(axis=1)
        | np.isfinite(gygi_raw).any(axis=1)
        | np.isfinite(rrbs_raw).any(axis=1)
        | inact_obs.any(axis=1)
        | homdel_obs.any(axis=1)
    )
    mids_with_state = {model_ids[i] for i in np.flatnonzero(has_basal_row)}

    alias_rows: list[tuple[str, str, str, str, str | None, str, bool]] = []
    for raw_a, (_, mid, atype) in sorted(raw_alias_records.items()):
        lin = mid2lin.get(mid)
        alias_rows.append(("human", raw_a, _clean_key(raw_a), mid, lin if lin else None, atype, mid in mids_with_state))

    return HumanBasalData(
        model_ids=model_ids,
        mid2r=mid2r,
        lineages=lineages,
        mrna_raw=mrna_raw,
        cn_raw=cn_raw,
        procan_raw=procan_raw,
        gygi_raw=gygi_raw,
        rrbs_raw=rrbs_raw,
        inact_val=inact_val,
        inact_obs=inact_obs,
        homdel_val=homdel_val,
        homdel_obs=homdel_obs,
        alias_rows=alias_rows,
    )


# ---------------------------------------------------------------------------
# Step 3: Emit context_aliases.parquet
# ---------------------------------------------------------------------------


def write_context_aliases(out_dir: Path, data_dir: Path, human_basal: HumanBasalData) -> int:
    rows = list(human_basal.alias_rows)
    # Nonhuman canonical baseline aliases + screen/condition aliases
    for sp_n, aliases in NONHUMAN_SLB_BASELINES.items():
        for raw_a in aliases:
            rows.append((sp_n, raw_a, _clean_key(raw_a), "__pan__", "__pan__", "nonhuman_baseline", True))
        rows.append((sp_n, "__pan__", "PAN", "__pan__", "__pan__", "nonhuman_baseline", True))
    rows.append(("human", "__pan__", "PAN", "__pan__", "__pan__", "human_pan", True))

    # Add RodriguezLopez spom conditions and bsub_iyo844 media as explicit aliases
    rl_obs_p = data_dir / "outcomes/rodriguezlopez2023_phenomics/obs.parquet"
    if rl_obs_p.exists():
        rl_obs = pl.read_parquet(rl_obs_p)
        for cond, media in rl_obs.select("condition", "media").iter_rows():
            if cond:
                c = str(cond).strip()
                rows.append(("spom", c, _clean_key(c), c, str(media) if media else None, "pert_condition", False))

    bsub_ko_p = data_dir / "outcomes/bsub_iyo844/ko.parquet"
    if bsub_ko_p.exists():
        for med in sorted(pl.read_parquet(bsub_ko_p)["medium"].drop_nulls().unique().to_list()):
            m = str(med).strip()
            rows.append(("bsub", m, _clean_key(m), m, m, "pert_condition", False))

    # Deduplicate cleanly on (species, raw_alias) preserving first entry
    seen: set[tuple[str, str]] = set()
    uniq_rows = []
    for r in rows:
        k = (r[0], r[1])
        if k not in seen:
            seen.add(k)
            uniq_rows.append(r)

    tbl = pa.table(
        {
            "species": pa.array([r[0] for r in uniq_rows], type=pa.string()),
            "raw_alias": pa.array([r[1] for r in uniq_rows], type=pa.string()),
            "alias_key": pa.array([r[2] for r in uniq_rows], type=pa.string()),
            "context_id": pa.array([r[3] for r in uniq_rows], type=pa.string()),
            "lineage": pa.array([r[4] for r in uniq_rows], type=pa.string()),
            "alias_type": pa.array([r[5] for r in uniq_rows], type=pa.string()),
            "has_cell_state": pa.array([r[6] for r in uniq_rows], type=pa.bool_()),
        },
        schema=CONTEXT_ALIASES_SCHEMA,
    )
    out_path = out_dir / "context_aliases.parquet"
    with _atomic_parquet_writer(out_path, CONTEXT_ALIASES_SCHEMA) as w:
        w.write_table(tbl)
    return len(uniq_rows)


# ---------------------------------------------------------------------------
# Step 4: Emit cell_states.parquet (all 7 species + __pan__ summaries)
# ---------------------------------------------------------------------------


def _load_paxdb_map(data_dir: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {sp_n: {} for sp_n in SPECIES_LIST}
    p = data_dir / "features/protein_abundance_paxdb.parquet"
    if not p.exists():
        return out
    df = pl.read_parquet(p, columns=["species", "gene_id", "log10_ppm"])
    for sp_n, gid, lp in df.iter_rows():
        if sp_n in out and gid and lp is not None and np.isfinite(lp):
            out[sp_n][str(gid)] = float(lp)
    return out


def write_cell_states(
    out_dir: Path,
    data_dir: Path,
    canonical: dict[str, tuple[list[str], dict[str, int]]],
    hb: HumanBasalData,
) -> int:
    total_rows = 0
    paxdb = _load_paxdb_map(data_dir)
    out_path = out_dir / "cell_states.parquet"

    with _atomic_parquet_writer(out_path, CELL_STATES_SCHEMA) as writer:
        # ---- 1. Human cell lines + __pan__ ----
        h_genes, h_g2i = canonical["human"]
        h_genes_arr = np.asarray(h_genes, dtype=object)
        n_c, n_g = hb.mrna_raw.shape

        mrna_z = _col_z(hb.mrna_raw, min_obs=2, clip=6.0)
        mrna_lin_z = _col_z(_lin_resid(hb.mrna_raw, hb.lineages, min_lin_obs=2), min_obs=2, clip=6.0)
        pro1_z = _col_z(hb.procan_raw, min_obs=2, clip=6.0)
        pro2_z = _col_z(hb.gygi_raw, min_obs=2, clip=6.0)
        cn_z = _col_z(hb.cn_raw, min_obs=2, clip=6.0)
        meth_z = _col_z(hb.rrbs_raw, min_obs=2, clip=6.0)

        # Stream human rows in chunks of 32 cell lines (~1M rows/chunk)
        step = 32
        for s in range(0, n_c, step):
            e = min(s + step, n_c)
            m_obs = (
                np.isfinite(hb.mrna_raw[s:e])
                | np.isfinite(hb.cn_raw[s:e])
                | np.isfinite(pro1_z[s:e])
                | np.isfinite(pro2_z[s:e])
                | np.isfinite(meth_z[s:e])
                | hb.inact_obs[s:e]
                | hb.homdel_obs[s:e]
            )
            rr, gg = np.nonzero(m_obs)
            if len(rr) == 0:
                continue
            r_glob = rr + s
            n_b = len(rr)
            ctx_col = pa.array([hb.model_ids[int(i)] for i in r_glob], type=pa.string())
            lin_col = pa.array([hb.lineages[int(i)] or None for i in r_glob], type=pa.string())
            gene_col = pa.array(h_genes_arr[gg], type=pa.string())
            batch = pa.table(
                {
                    "species": _pa_const_str("human", n_b),
                    "context_id": ctx_col,
                    "lineage": lin_col,
                    "gene_id": gene_col,
                    "mrna_raw": _pa_f32(hb.mrna_raw[r_glob, gg], n_b),
                    "mrna_z": _pa_f32(mrna_z[r_glob, gg], n_b),
                    "mrna_lin_z": _pa_f32(mrna_lin_z[r_glob, gg], n_b),
                    "protein1_z": _pa_f32(pro1_z[r_glob, gg], n_b),
                    "protein2_z": _pa_f32(pro2_z[r_glob, gg], n_b),
                    "cn_raw": _pa_f32(hb.cn_raw[r_glob, gg], n_b),
                    "cn_z": _pa_f32(cn_z[r_glob, gg], n_b),
                    "somatic_inact": _pa_i8(hb.inact_val[r_glob, gg], hb.inact_obs[r_glob, gg], n_b),
                    "somatic_homdel": _pa_i8(hb.homdel_val[r_glob, gg], hb.homdel_obs[r_glob, gg], n_b),
                    "meth_z": _pa_f32(meth_z[r_glob, gg], n_b),
                },
                schema=CELL_STATES_SCHEMA,
            )
            writer.write_table(batch)
            total_rows += n_b

        # Human __pan__ summary row per gene
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            h_mrna_pan = np.nanmean(hb.mrna_raw, axis=0).astype(np.float32)
            h_pro1_pan = np.nanmean(hb.procan_raw, axis=0).astype(np.float32)
            h_pro2_pan = np.nanmean(hb.gygi_raw, axis=0).astype(np.float32)
            h_cn_pan = np.nanmean(hb.cn_raw, axis=0).astype(np.float32)
            h_meth_pan = np.nanmean(hb.rrbs_raw, axis=0).astype(np.float32)
        h_pan_ok = (
            np.isfinite(h_mrna_pan)
            | np.isfinite(h_pro1_pan)
            | np.isfinite(h_pro2_pan)
            | np.isfinite(h_cn_pan)
            | np.isfinite(h_meth_pan)
        )
        gg = np.flatnonzero(h_pan_ok)
        n_b = len(gg)
        if n_b:
            writer.write_table(
                pa.table(
                    {
                        "species": _pa_const_str("human", n_b),
                        "context_id": _pa_const_str("__pan__", n_b),
                        "lineage": _pa_const_str("__pan__", n_b),
                        "gene_id": pa.array(h_genes_arr[gg], type=pa.string()),
                        "mrna_raw": _pa_f32(h_mrna_pan[gg], n_b),
                        "mrna_z": _pa_f32(_vec_z(h_mrna_pan)[gg], n_b),
                        "mrna_lin_z": pa.nulls(n_b, type=pa.float32()),
                        "protein1_z": _pa_f32(_vec_z(h_pro1_pan)[gg], n_b),
                        "protein2_z": _pa_f32(_vec_z(h_pro2_pan)[gg], n_b),
                        "cn_raw": _pa_f32(h_cn_pan[gg], n_b),
                        "cn_z": _pa_f32(_vec_z(h_cn_pan)[gg], n_b),
                        "somatic_inact": pa.nulls(n_b, type=pa.int8()),
                        "somatic_homdel": pa.nulls(n_b, type=pa.int8()),
                        "meth_z": _pa_f32(_vec_z(h_meth_pan)[gg], n_b),
                    },
                    schema=CELL_STATES_SCHEMA,
                )
            )
            total_rows += n_b

        del mrna_z, mrna_lin_z, pro1_z, pro2_z, cn_z, meth_z
        gc.collect()

        # ---- 2. Nonhuman basal condition & proteome matrices + __pan__ ----
        def _emit_cond_matrix(
            sp_n: str,
            prefix: str,
            lineage: str,
            gene_ids: list[str],
            mat: np.ndarray,  # (N_cond, N_genes_sub)
        ) -> None:
            nonlocal total_rows
            n_cond, n_sub = mat.shape
            mz = _col_z(mat, min_obs=2, clip=6.0)
            g_arr = np.asarray(gene_ids, dtype=object)
            pad = max(2, len(str(max(n_cond - 1, 0))))
            c_names = [f"{prefix}:{i:0{pad}d}" for i in range(n_cond)]
            chunk_c = max(1, min(n_cond, 600_000 // max(n_sub, 1)))
            for cs in range(0, n_cond, chunk_c):
                ce = min(cs + chunk_c, n_cond)
                sub_m = mat[cs:ce]
                rr, gg_l = np.nonzero(np.isfinite(sub_m))
                if len(rr) == 0:
                    continue
                rg = rr + cs
                nb = len(rr)
                writer.write_table(
                    pa.table(
                        {
                            "species": _pa_const_str(sp_n, nb),
                            "context_id": pa.array([c_names[int(i)] for i in rg], type=pa.string()),
                            "lineage": _pa_const_str(lineage, nb),
                            "gene_id": pa.array(g_arr[gg_l], type=pa.string()),
                            "mrna_raw": _pa_f32(mat[rg, gg_l], nb),
                            "mrna_z": _pa_f32(mz[rg, gg_l], nb),
                            "mrna_lin_z": pa.nulls(nb, type=pa.float32()),
                            "protein1_z": pa.nulls(nb, type=pa.float32()),
                            "protein2_z": pa.nulls(nb, type=pa.float32()),
                            "cn_raw": pa.nulls(nb, type=pa.float32()),
                            "cn_z": pa.nulls(nb, type=pa.float32()),
                            "somatic_inact": pa.nulls(nb, type=pa.int8()),
                            "somatic_homdel": pa.nulls(nb, type=pa.int8()),
                            "meth_z": pa.nulls(nb, type=pa.float32()),
                        },
                        schema=CELL_STATES_SCHEMA,
                    )
                )
                total_rows += nb

        def _emit_single_ctx(
            sp_n: str,
            ctx_id: str,
            lineage: str,
            genes: list[str],
            mrna_raw_v: np.ndarray,
            prot1_raw_v: np.ndarray | None = None,
            prot2_raw_v: np.ndarray | None = None,
        ) -> None:
            nonlocal total_rows
            m_z = _vec_z(mrna_raw_v)
            p1_z = _vec_z(prot1_raw_v) if prot1_raw_v is not None else np.full(len(genes), np.nan, dtype=np.float32)
            p2_z = _vec_z(prot2_raw_v) if prot2_raw_v is not None else np.full(len(genes), np.nan, dtype=np.float32)
            ok = np.isfinite(mrna_raw_v) | np.isfinite(p1_z) | np.isfinite(p2_z)
            idx = np.flatnonzero(ok)
            nb = len(idx)
            if nb == 0:
                return
            g_arr = np.asarray(genes, dtype=object)
            writer.write_table(
                pa.table(
                    {
                        "species": _pa_const_str(sp_n, nb),
                        "context_id": _pa_const_str(ctx_id, nb),
                        "lineage": _pa_const_str(lineage, nb),
                        "gene_id": pa.array(g_arr[idx], type=pa.string()),
                        "mrna_raw": _pa_f32(mrna_raw_v[idx], nb),
                        "mrna_z": _pa_f32(m_z[idx], nb),
                        "mrna_lin_z": pa.nulls(nb, type=pa.float32()),
                        "protein1_z": _pa_f32(p1_z[idx], nb),
                        "protein2_z": _pa_f32(p2_z[idx], nb),
                        "cn_raw": pa.nulls(nb, type=pa.float32()),
                        "cn_z": pa.nulls(nb, type=pa.float32()),
                        "somatic_inact": pa.nulls(nb, type=pa.int8()),
                        "somatic_homdel": pa.nulls(nb, type=pa.int8()),
                        "meth_z": pa.nulls(nb, type=pa.float32()),
                    },
                    schema=CELL_STATES_SCHEMA,
                )
            )
            total_rows += nb

        def _load_expr_array(fn: str, sp_n: str, col: str) -> tuple[list[str], np.ndarray]:
            p = data_dir / "features" / fn
            if not p.exists():
                return [], np.zeros((0, 0), dtype=np.float32)
            df = pl.read_parquet(p, columns=["species", "gene_id", col]).filter(pl.col("species") == sp_n)
            _, g2i = canonical[sp_n]
            keep_g, keep_rows = [], []
            seen: set[str] = set()
            arr_raw = df[col].to_numpy().astype(np.float32)
            for ri, gid in enumerate(df["gene_id"].to_list()):
                g = str(gid)
                if g in g2i and g not in seen:
                    seen.add(g)
                    keep_g.append(g)
                    keep_rows.append(ri)
            if not keep_rows:
                return [], np.zeros((0, 0), dtype=np.float32)
            mat = arr_raw[np.asarray(keep_rows, dtype=np.int64)].T  # (N_cond, N_genes_sub)
            return keep_g, np.ascontiguousarray(mat, dtype=np.float32)

        def _pax_vec(sp_n: str, genes: list[str]) -> np.ndarray:
            pm = paxdb[sp_n]
            return np.array([pm.get(g, np.nan) for g in genes], dtype=np.float32)

        # ---- scer ----
        sc_genes, sc_g2i = canonical["scer"]
        g_ch, mat_ch = _load_expr_array("expr_scer_chemostat.parquet", "scer", "log2_ratio")
        if mat_ch.size:
            _emit_cond_matrix("scer", "scer_chemostat", "chemostat", g_ch, mat_ch)
        sc_mrna_pan = np.full(len(sc_genes), np.nan, dtype=np.float32)
        sc_rpf_pan = np.full(len(sc_genes), np.nan, dtype=np.float32)
        tr_p = data_dir / "features/expr_scer_translation.parquet"
        if tr_p.exists():
            tdf = pl.read_parquet(tr_p).filter(pl.col("species") == "scer")
            for g, rna, rpf in tdf.select("gene_id", "log2_rna_rpkm", "log2_rpf_rpkm").iter_rows():
                gi = sc_g2i.get(str(g))
                if gi is not None:
                    if rna is not None and np.isfinite(rna):
                        sc_mrna_pan[gi] = float(rna)
                    if rpf is not None and np.isfinite(rpf):
                        sc_rpf_pan[gi] = float(rpf)
            _emit_single_ctx("scer", "scer_translation", "translation", sc_genes, sc_mrna_pan, sc_rpf_pan, None)
        # Supplement scer __pan__ mRNA from expr_scer_isolates where translation RNA is missing
        iso_p = data_dir / "features/expr_scer_isolates.parquet"
        if iso_p.exists():
            idf = pl.read_parquet(iso_p).filter(pl.col("species") == "scer")
            for g, mu in idf.select("gene_id", "mean").iter_rows():
                gi = sc_g2i.get(str(g))
                if gi is not None and not np.isfinite(sc_mrna_pan[gi]) and mu is not None and np.isfinite(mu):
                    sc_mrna_pan[gi] = float(mu)
        _emit_single_ctx("scer", "__pan__", "__pan__", sc_genes, sc_mrna_pan, sc_rpf_pan, _pax_vec("scer", sc_genes))

        # ---- spom ----
        sp_genes, sp_g2i = canonical["spom"]
        g_cc, mat_cc = _load_expr_array("expr_spom_cellcycle.parquet", "spom", "log2_ratio")
        if mat_cc.size:
            _emit_cond_matrix("spom", "spom_cellcycle", "cellcycle", g_cc, mat_cc)
        sp_mrna_pan = np.full(len(sp_genes), np.nan, dtype=np.float32)
        sp_pro1_pan = np.full(len(sp_genes), np.nan, dtype=np.float32)
        sp_pro2_pan = np.full(len(sp_genes), np.nan, dtype=np.float32)
        ab_p = data_dir / "features/expr_spom_abundance.parquet"
        if ab_p.exists():
            adf = pl.read_parquet(ab_p).filter(pl.col("species") == "spom")
            for g, m, p1, p2 in adf.select(
                "gene_id", "log10_mrna_cpc", "log10_protein_cpc", "log10_carpy_protein_cpc"
            ).iter_rows():
                gi = sp_g2i.get(str(g))
                if gi is not None:
                    if m is not None and np.isfinite(m):
                        sp_mrna_pan[gi] = float(m)
                    if p1 is not None and np.isfinite(p1):
                        sp_pro1_pan[gi] = float(p1)
                    if p2 is not None and np.isfinite(p2):
                        sp_pro2_pan[gi] = float(p2)
            _emit_single_ctx("spom", "spom_abundance", "basal_abundance", sp_genes, sp_mrna_pan, sp_pro1_pan, sp_pro2_pan)
        seg_p = data_dir / "features/expr_spom_segregants.parquet"
        if seg_p.exists():
            sdf = pl.read_parquet(seg_p).filter(pl.col("species") == "spom")
            for g, mu in sdf.select("gene_id", "mean").iter_rows():
                gi = sp_g2i.get(str(g))
                if gi is not None and not np.isfinite(sp_mrna_pan[gi]) and mu is not None and np.isfinite(mu):
                    sp_mrna_pan[gi] = float(mu)
        # Fill missing spom protein1_z in __pan__ using PaxDB only where primary abundance is missing
        sp_pax = _pax_vec("spom", sp_genes)
        sp_pro1_use = np.where(np.isfinite(sp_pro1_pan), sp_pro1_pan, np.nan)
        sp_pro2_use = np.where(np.isfinite(sp_pro2_pan), sp_pro2_pan, sp_pax)
        _emit_single_ctx("spom", "__pan__", "__pan__", sp_genes, sp_mrna_pan, sp_pro1_use, sp_pro2_use)

        # ---- bsub, cele, dmel, mmus ----
        nonhuman_specs = (
            ("bsub", "expr_bsub_growth.parquet", "signal", "bsub_growth", "growth", None),
            ("cele", "expr_cele_cengen.parquet", "log1p_cpm", "cele_cengen", "cengen", "expr_cele_modencode.parquet"),
            ("dmel", "expr_dmel_modencode.parquet", "log1p_tpm", "dmel_modencode", "modencode", None),
            ("mmus", "expr_fantom_mouse.parquet", "log1p_tpm", "mmus_fantom", "fantom_mouse", "expr_mmus_tissue.parquet"),
        )
        for sp_n, fn, col, prefix, lin_name, pan_supp_fn in nonhuman_specs:
            sp_gs, sp_m = canonical[sp_n]
            g_sub, mat_sub = _load_expr_array(fn, sp_n, col)
            if mat_sub.size:
                _emit_cond_matrix(sp_n, prefix, lin_name, g_sub, mat_sub)
            pan_mrna = np.full(len(sp_gs), np.nan, dtype=np.float32)
            if mat_sub.size:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m_mean = np.nanmean(mat_sub, axis=0)
                for j, g in enumerate(g_sub):
                    gi = sp_m.get(g)
                    if gi is not None and np.isfinite(m_mean[j]):
                        pan_mrna[gi] = float(m_mean[j])
            if pan_supp_fn is not None:
                supp_p = data_dir / "features" / pan_supp_fn
                if supp_p.exists():
                    sdf = pl.read_parquet(supp_p, columns=["species", "gene_id", "mean"]).filter(pl.col("species") == sp_n)
                    for g, mu in sdf.select("gene_id", "mean").iter_rows():
                        gi = sp_m.get(str(g))
                        if gi is not None and not np.isfinite(pan_mrna[gi]) and mu is not None and np.isfinite(mu):
                            pan_mrna[gi] = float(mu)
            _emit_single_ctx(sp_n, "__pan__", "__pan__", sp_gs, pan_mrna, _pax_vec(sp_n, sp_gs), None)

    return total_rows


# ---------------------------------------------------------------------------
# Step 5: Emit pert_single.parquet (strictly single-gene perturbations)
# ---------------------------------------------------------------------------


def write_pert_single(
    out_dir: Path,
    data_dir: Path,
    canonical: dict[str, tuple[list[str], dict[str, int]]],
    hb: HumanBasalData,
) -> int:
    total_rows = 0
    out_path = out_dir / "pert_single.parquet"

    with _atomic_parquet_writer(out_path, PERT_SINGLE_SCHEMA) as writer:
        def _emit_matrix_assay(
            sp_n: str,
            assay_id: str,
            mech_per_row: list[str],
            ctx_ids: list[str],
            lin_per_row: list[str | None],
            gene_ids: list[str],
            raw_mat: np.ndarray,
            z_mat: np.ndarray,
            cis_z_mat: np.ndarray | None,
            *,
            target_chunk_rows: int = 800_000,
        ) -> None:
            nonlocal total_rows
            n_r, n_c = raw_mat.shape
            if n_r == 0 or n_c == 0:
                return
            g_arr = np.asarray(gene_ids, dtype=object)
            step = max(1, min(n_r, target_chunk_rows // max(n_c, 1)))
            for s in range(0, n_r, step):
                e = min(s + step, n_r)
                rr, cc = np.nonzero(np.isfinite(raw_mat[s:e]))
                if len(rr) == 0:
                    continue
                rg = rr + s
                nb = len(rr)
                writer.write_table(
                    pa.table(
                        {
                            "species": _pa_const_str(sp_n, nb),
                            "assay_id": _pa_const_str(assay_id, nb),
                            "mechanism": pa.array([mech_per_row[int(i)] for i in rg], type=pa.string()),
                            "context_id": pa.array([ctx_ids[int(i)] for i in rg], type=pa.string()),
                            "lineage": pa.array([lin_per_row[int(i)] for i in rg], type=pa.string()),
                            "gene_id": pa.array(g_arr[cc], type=pa.string()),
                            "viab_raw": _pa_f32(raw_mat[rg, cc], nb),
                            "viab_z": _pa_f32(z_mat[rg, cc], nb),
                            "viab_cis_resid_z": _pa_f32(cis_z_mat[rg, cc], nb) if cis_z_mat is not None else pa.nulls(nb, type=pa.float32()),
                        },
                        schema=PERT_SINGLE_SCHEMA,
                    )
                )
                total_rows += nb

        # ---- 1. Human viability assays (4 assays) ----
        h_genes, h_g2i = canonical["human"]
        n_hg = len(h_genes)
        human_assays = (
            ("depmap_26q1", "X.npy", 1.0, "KO"),
            # Negate dependency probability so lower/more negative = more lethal across all human viability assays.
            ("depmap_24q4", "layer_dependency.npy", -1.0, "KO"),
            ("demeter2", "X.npy", 1.0, "KD"),
            ("projectscore", "X.npy", 1.0, "KO"),
        )
        for assay_id, npy_name, sign, mech in human_assays:
            adir = data_dir / "outcomes" / assay_id
            if not (adir / npy_name).exists():
                continue
            obs = pl.read_parquet(adir / "obs.parquet")
            var = pl.read_parquet(adir / "var.parquet")
            _assert_single_gene_only(assay_id, obs)

            mids = [str(m).strip() for m in obs["ModelID"].to_list()]
            lins = [str(l).strip() if l else None for l in obs["OncotreeLineage"].to_list()]
            X_src = (sign * np.load(adir / npy_name).astype(np.float32)).astype(np.float32)

            # Restrict to canonical human genes (deduplicated)
            keep_c, keep_g, seen_g = [], [], set()
            for j, g in enumerate(var["gene"].to_list()):
                if g is None:
                    continue
                gs = str(g)
                if gs in h_g2i and gs not in seen_g:
                    seen_g.add(gs)
                    keep_c.append(j)
                    keep_g.append(gs)
            X_raw = np.ascontiguousarray(X_src[:, np.asarray(keep_c, dtype=np.int64)], dtype=np.float32)
            del X_src
            X_z = _col_z(X_raw, min_obs=2, clip=6.0)

            # Align x0 mRNA & CN on the exact cell lines & genes of this assay for cis-residualization
            g_idx_h = np.asarray([h_g2i[g] for g in keep_g], dtype=np.int64)
            n_r = len(mids)
            E_sub = np.full((n_r, len(keep_g)), np.nan, dtype=np.float32)
            CN_sub = np.full((n_r, len(keep_g)), np.nan, dtype=np.float32)
            hb_r_src, dst_r = [], []
            for ri, mid in enumerate(mids):
                hr = hb.mid2r.get(mid)
                if hr is not None:
                    hb_r_src.append(hr)
                    dst_r.append(ri)
            if hb_r_src:
                hr_arr = np.asarray(hb_r_src, dtype=np.int64)
                dr_arr = np.asarray(dst_r, dtype=np.int64)
                E_sub[dr_arr] = hb.mrna_raw[hr_arr][:, g_idx_h]
                CN_sub[dr_arr] = hb.cn_raw[hr_arr][:, g_idx_h]
            _, X_cis_z = _cis_residualize(X_raw, E_sub, CN_sub, min_shared=15, clip=6.0)
            del E_sub, CN_sub

            _emit_matrix_assay("human", assay_id, [mech] * n_r, mids, lins, keep_g, X_raw, X_z, X_cis_z)
            del X_raw, X_z, X_cis_z
            gc.collect()

        # ---- 2. Nonhuman matrix assays ----
        def _ingest_nonhuman_matrix(
            sp_n: str,
            assay_id: str,
            ctx_fn,
            lin_fn,
            mech_fn,
            *,
            per_context_z: bool = False,
        ) -> None:
            adir = data_dir / "outcomes" / assay_id
            if not (adir / "X.npy").exists():
                return
            obs = pl.read_parquet(adir / "obs.parquet")
            var = pl.read_parquet(adir / "var.parquet")
            _assert_single_gene_only(assay_id, obs)
            _, g2i = canonical[sp_n]

            keep_c, keep_g, seen_g = [], [], set()
            for j, g in enumerate(var["gene"].to_list()):
                if g is None:
                    continue
                gs = str(g)
                if gs in g2i and gs not in seen_g:
                    seen_g.add(gs)
                    keep_c.append(j)
                    keep_g.append(gs)

            X_src = np.load(adir / "X.npy").astype(np.float32)
            X_raw = np.ascontiguousarray(X_src[:, np.asarray(keep_c, dtype=np.int64)], dtype=np.float32)
            del X_src
            if per_context_z:
                # Few conditions (<5 screens): z-score per screen across genes so essential genes stay sharply negative.
                X_z = _col_z(X_raw.T, min_obs=2, clip=6.0).T
            else:
                X_z = _col_z(X_raw, min_obs=2, clip=6.0)
            ctxs = ctx_fn(obs)
            lins = lin_fn(obs)
            mechs = mech_fn(obs)
            _emit_matrix_assay(sp_n, assay_id, mechs, ctxs, lins, keep_g, X_raw, X_z, None)
            del X_raw, X_z
            gc.collect()

        _ingest_nonhuman_matrix(
            "scer",
            "yeastphenome_haphom",
            lambda o: [f"yp_haphom:{x}" for x in o["id"].to_list()],
            lambda o: [str(x) if x else None for x in o["medium"].to_list()],
            lambda o: ["KO"] * len(o),
        )
        _ingest_nonhuman_matrix(
            "scer",
            "yeastphenome_het",
            lambda o: [f"yp_het:{x}" for x in o["id"].to_list()],
            lambda o: [str(x) if x else None for x in o["medium"].to_list()],
            lambda o: ["KD"] * len(o),
        )
        _ingest_nonhuman_matrix(
            "scer",
            "hillenmeyer2008_chemgen",
            lambda o: [f"hillenmeyer:{x}" for x in o["file"].to_list()],
            lambda o: [str(x) if x else None for x in o["pool"].to_list()],
            lambda o: ["KO" if str(x) == "hom" else "KD" for x in o["pool"].to_list()],
        )
        _ingest_nonhuman_matrix(
            "spom",
            "rodriguezlopez2023_phenomics",
            lambda o: [str(x) for x in o["condition"].to_list()],
            lambda o: [str(x) if x else None for x in o["media"].to_list()],
            lambda o: ["KO"] * len(o),
        )
        _ingest_nonhuman_matrix(
            "dmel",
            "orcs_fly",
            lambda o: [f"orcs:{x}" for x in o["screen_id"].to_list()],
            lambda o: [str(x) if x else None for x in o["cell"].to_list()],
            lambda o: ["KO"] * len(o),
            per_context_z=True,
        )

        # ---- 3. bsub_iyo844 (table format, 2 media) ----
        bsub_p = data_dir / "outcomes/bsub_iyo844/ko.parquet"
        if bsub_p.exists():
            ko = pl.read_parquet(bsub_p)
            _assert_single_gene_only("bsub_iyo844", ko)
            _, b_g2i = canonical["bsub"]
            ko = (
                ko.filter(pl.col("gene").is_in(list(b_g2i.keys())) & pl.col("wt_growth").gt(0))
                .with_columns((pl.col("growth") / pl.col("wt_growth")).cast(pl.Float32).alias("viab_raw"))
                .group_by(["medium", "gene"])
                .agg(pl.col("viab_raw").mean().alias("viab_raw"))
                .sort(["medium", "gene"])
            )
            for med_key, sub in ko.partition_by("medium", as_dict=True).items():
                med = str(med_key[0] if isinstance(med_key, tuple) else med_key)
                vr = sub["viab_raw"].to_numpy().astype(np.float32)
                vz = _vec_z(vr)
                nb = len(sub)
                writer.write_table(
                    pa.table(
                        {
                            "species": _pa_const_str("bsub", nb),
                            "assay_id": _pa_const_str("bsub_iyo844", nb),
                            "mechanism": _pa_const_str("KO", nb),
                            "context_id": _pa_const_str(med, nb),
                            "lineage": _pa_const_str(med, nb),
                            "gene_id": pa.array(sub["gene"].to_list(), type=pa.string()),
                            "viab_raw": _pa_f32(vr, nb),
                            "viab_z": _pa_f32(vz, nb),
                            "viab_cis_resid_z": pa.nulls(nb, type=pa.float32()),
                        },
                        schema=PERT_SINGLE_SCHEMA,
                    )
                )
                total_rows += nb

        # ---- 4. impc_viability (mmus KO viability, pct_hom survival fraction) ----
        impc_p = data_dir / "outcomes/impc_viability/table.parquet"
        if impc_p.exists():
            impc = pl.read_parquet(impc_p)
            _assert_single_gene_only("impc_viability", impc)
            _, m_g2i = canonical["mmus"]
            impc = (
                impc.filter(pl.col("gene_a").is_not_null() & pl.col("gene_a").is_in(list(m_g2i.keys())))
                .with_columns(
                    pl.concat_str([pl.lit("impc:"), pl.col("center").fill_null("__pan__")]).alias("context_id"),
                    pl.col("pct_hom").cast(pl.Float32).alias("viab_raw"),
                )
                .group_by(["context_id", "gene_a"])
                .agg(
                    pl.col("strain").first().alias("lineage"),
                    pl.col("viab_raw").mean().alias("viab_raw"),
                )
                .sort(["context_id", "gene_a"])
            )
            vr_all = impc["viab_raw"].to_numpy().astype(np.float32)
            vz_all = _vec_z(vr_all)
            nb = len(impc)
            writer.write_table(
                pa.table(
                    {
                        "species": _pa_const_str("mmus", nb),
                        "assay_id": _pa_const_str("impc_viability", nb),
                        "mechanism": _pa_const_str("KO", nb),
                        "context_id": pa.array(impc["context_id"].to_list(), type=pa.string()),
                        "lineage": pa.array(impc["lineage"].to_list(), type=pa.string()),
                        "gene_id": pa.array(impc["gene_a"].to_list(), type=pa.string()),
                        "viab_raw": _pa_f32(vr_all, nb),
                        "viab_z": _pa_f32(vz_all, nb),
                        "viab_cis_resid_z": pa.nulls(nb, type=pa.float32()),
                    },
                    schema=PERT_SINGLE_SCHEMA,
                )
            )
            total_rows += nb

    return total_rows


# ---------------------------------------------------------------------------
# Step 6: Emit pert_single_recoil.parquet (strictly single-gene recoil)
# ---------------------------------------------------------------------------


@dataclass
class RecoilMatrix:
    """Aggregated strictly single-gene perturbation -> response matrix (N_pert, N_resp)."""

    pert_genes: list[str]
    resp_genes: list[str]
    raw_mat: np.ndarray      # (N_pert, N_resp) float32
    z_mat: np.ndarray        # (N_pert, N_resp) float32 (per-response-gene z-score across perturbations)
    pert_g2r: np.ndarray     # (N_g_species,) int32
    resp_g2c: np.ndarray     # (N_g_species,) int32


def _load_recoil_assay(
    data_dir: Path,
    assay_id: str,
    g2i: dict[str, int],
    n_g: int,
    *,
    allowed_modalities: tuple[str, ...] | None = None,
) -> RecoilMatrix | None:
    """Load and aggregate single-gene perturbation recoil matrix, asserting gene_b is 100% null."""
    adir = data_dir / "outcomes" / assay_id
    if not (adir / "X.npy").exists():
        return None
    obs = pl.read_parquet(adir / "obs.parquet")
    var = pl.read_parquet(adir / "var.parquet")
    _assert_single_gene_only(assay_id, obs)

    X = np.load(adir / "X.npy").astype(np.float32)

    # Deduplicate response genes onto canonical species genes
    keep_c, resp_genes, seen_c = [], [], set()
    for j, g in enumerate(var["gene"].to_list()):
        if g is None:
            continue
        gs = str(g)
        if gs in g2i and gs not in seen_c:
            seen_c.add(gs)
            keep_c.append(j)
            resp_genes.append(gs)
    if not keep_c:
        return None
    c_arr = np.asarray(keep_c, dtype=np.int64)

    # Group strictly single-gene perturbations (skipping controls / unmapped / excluded modalities)
    pert_types = obs["pert_type"].to_list() if "pert_type" in obs.columns else ["gene"] * len(obs)
    modalities = obs["modality"].to_list() if "modality" in obs.columns else [None] * len(obs)
    gene_as = obs["gene_a"].to_list()

    buckets: dict[str, list[int]] = {}
    for ri, (ga, pt, mod) in enumerate(zip(gene_as, pert_types, modalities)):
        if ga is None or str(pt) == "control":
            continue
        if allowed_modalities is not None and str(mod).lower() not in allowed_modalities:
            continue
        gs = str(ga)
        if gs in g2i:
            buckets.setdefault(gs, []).append(ri)
    if not buckets:
        return None

    pert_genes = sorted(buckets)
    raw_mat = np.full((len(pert_genes), len(resp_genes)), np.nan, dtype=np.float32)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for out_r, g in enumerate(pert_genes):
            rlist = buckets[g]
            if len(rlist) == 1:
                raw_mat[out_r] = X[rlist[0], c_arr]
            else:
                raw_mat[out_r] = np.nanmean(X[np.asarray(rlist, dtype=np.int64)][:, c_arr], axis=0)
    del X

    z_mat = _col_z(raw_mat, min_obs=5, clip=6.0)
    pert_g2r = np.full(n_g, -1, dtype=np.int32)
    for r, g in enumerate(pert_genes):
        pert_g2r[g2i[g]] = r
    resp_g2c = np.full(n_g, -1, dtype=np.int32)
    for c, g in enumerate(resp_genes):
        resp_g2c[g2i[g]] = c
    return RecoilMatrix(pert_genes, resp_genes, raw_mat, z_mat, pert_g2r, resp_g2c)


def write_pert_single_recoil(
    out_dir: Path,
    data_dir: Path,
    canonical: dict[str, tuple[list[str], dict[str, int]]],
) -> int:
    total_rows = 0
    out_path = out_dir / "pert_single_recoil.parquet"

    recoil_specs = (
        ("human", "replogle2022_k562_gwps", "KD", "ACH-000551", None),
        ("human", "replogle2022_rpe1", "KD", "ACH-002462", None),
        ("scer", "kemmeren2014_deleteome", "KO", "BY4741", None),
        ("spom", "oeztuerk2022_pombe_proteome", "KO", "972h-", None),
        ("mmus", "creeds_mouse", "KO", "__pan__", ("ko",)),
        ("mmus", "creeds_mouse", "KD", "__pan__", ("kd",)),
    )

    with _atomic_parquet_writer(out_path, PERT_SINGLE_RECOIL_SCHEMA) as writer:
        for sp_n, assay_id, mech, ctx_id, mods in recoil_specs:
            sp_genes, g2i = canonical[sp_n]
            rm = _load_recoil_assay(data_dir, assay_id, g2i, len(sp_genes), allowed_modalities=mods)
            if rm is None:
                continue
            n_p, n_r = rm.raw_mat.shape
            pg_arr = np.asarray(rm.pert_genes, dtype=object)
            rg_arr = np.asarray(rm.resp_genes, dtype=object)
            step = max(1, min(n_p, 2_000_000 // max(n_r, 1)))
            for s in range(0, n_p, step):
                e = min(s + step, n_p)
                rr, cc = np.nonzero(np.isfinite(rm.raw_mat[s:e]))
                if len(rr) == 0:
                    continue
                rg = rr + s
                nb = len(rr)
                writer.write_table(
                    pa.table(
                        {
                            "species": _pa_const_str(sp_n, nb),
                            "assay_id": _pa_const_str(assay_id, nb),
                            "mechanism": _pa_const_str(mech, nb),
                            "context_id": _pa_const_str(ctx_id, nb),
                            "pert_gene_id": pa.array(pg_arr[rg], type=pa.string()),
                            "resp_gene_id": pa.array(rg_arr[cc], type=pa.string()),
                            "recoil_raw": _pa_f32(rm.raw_mat[rg, cc], nb),
                            "recoil_z": _pa_f32(rm.z_mat[rg, cc], nb),
                        },
                        schema=PERT_SINGLE_RECOIL_SCHEMA,
                    )
                )
                total_rows += nb
            del rm
            gc.collect()

    return total_rows


# ---------------------------------------------------------------------------
# Step 7: Build canonical pair universe & emit pert_pair_surfaces.parquet
# ---------------------------------------------------------------------------


def build_pair_universe(
    data_dir: Path,
    canonical: dict[str, tuple[list[str], dict[str, int]]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build canonical unordered pair universe (ia < ib) from SLB + paralogs + PPI.

    Reads strictly ``(species, gene_a, gene_b)`` — zero SLB labels or split columns ever touch this step.
    """
    frames: list[pl.LazyFrame] = []
    for p in sorted((data_dir / "slb").glob("pairs_*.parquet")):
        frames.append(pl.scan_parquet(p).select("species", "gene_a", "gene_b"))
    for fn in ("paralog_diamond.parquet", "paralog_ensembl.parquet", "ppi_physical_union_v3.parquet"):
        fp = data_dir / "features" / fn
        if fp.exists():
            frames.append(pl.scan_parquet(fp).select("species", "gene_a", "gene_b"))

    all_pairs = (
        pl.concat(frames)
        .filter(pl.col("species").is_in(SPECIES_LIST) & pl.col("gene_a").is_not_null() & pl.col("gene_b").is_not_null())
        .with_columns(
            pl.min_horizontal("gene_a", "gene_b").alias("ga"),
            pl.max_horizontal("gene_a", "gene_b").alias("gb"),
        )
        .filter(pl.col("ga") != pl.col("gb"))
        .select("species", pl.col("ga").alias("gene_a"), pl.col("gb").alias("gene_b"))
        .unique()
        .sort(["species", "gene_a", "gene_b"])
        .collect()
    )

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sp_n in SPECIES_LIST:
        sub = all_pairs.filter(pl.col("species") == sp_n)
        _, g2i = canonical[sp_n]
        ia = np.fromiter((g2i.get(g, -1) for g in sub["gene_a"].to_list()), dtype=np.int32, count=len(sub))
        ib = np.fromiter((g2i.get(g, -1) for g in sub["gene_b"].to_list()), dtype=np.int32, count=len(sub))
        ok = (ia >= 0) & (ib >= 0) & (ia < ib)
        out[sp_n] = (np.ascontiguousarray(ia[ok]), np.ascontiguousarray(ib[ok]))
    return out


def _emit_surface_rows(
    writer: pq.ParquetWriter,
    sp_n: str,
    assay_id: str,
    genes_arr: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    cols: dict[str, np.ndarray | None],
    chunk: int = 500_000,
) -> int:
    """Filter to pairs with at least one finite signal and stream-write to pert_pair_surfaces.parquet."""
    n = len(ia)
    if n == 0:
        return 0
    any_fin = np.zeros(n, dtype=bool)
    for arr in cols.values():
        if arr is not None:
            any_fin |= np.isfinite(arr)
    keep = np.flatnonzero(any_fin)
    n_keep = len(keep)
    if n_keep == 0:
        return 0

    all_col_names = (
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
    for s in range(0, n_keep, chunk):
        e = min(s + chunk, n_keep)
        idx = keep[s:e]
        nb = len(idx)
        data = {
            "species": _pa_const_str(sp_n, nb),
            "assay_id": _pa_const_str(assay_id, nb),
            "gene_a": pa.array(genes_arr[ia[idx]], type=pa.string()),
            "gene_b": pa.array(genes_arr[ib[idx]], type=pa.string()),
        }
        for cname in all_col_names:
            arr = cols.get(cname)
            data[cname] = _pa_f32(arr[idx], nb) if arr is not None else pa.nulls(nb, type=pa.float32())
        writer.write_table(pa.table(data, schema=PERT_PAIR_SURFACES_SCHEMA))
    return n_keep


def _compute_human_viability_surface(
    data_dir: Path,
    assay_id: str,
    npy_name: str,
    sign: float,
    h_g2i: dict[str, int],
    n_g: int,
    hb: HumanBasalData,
    ia: np.ndarray,
    ib: np.ndarray,
) -> dict[str, np.ndarray | None]:
    """Compute GLS co-essentiality and all 5 directed cis-deconfounded viability cliffs for one human assay."""
    adir = data_dir / "outcomes" / assay_id
    obs = pl.read_parquet(adir / "obs.parquet")
    var = pl.read_parquet(adir / "var.parquet")
    _assert_single_gene_only(assay_id, obs)

    a_mids = [str(m).strip() for m in obs["ModelID"].to_list()]
    a_mid2r = {m: i for i, m in enumerate(a_mids)}
    X_src = (sign * np.load(adir / npy_name).astype(np.float32)).astype(np.float32)
    v_genes = var["gene"].to_list()

    # Shared cell lines between this viability assay and x0 (mRNA + CN)
    x0_has_m_or_c = np.isfinite(hb.mrna_raw).any(axis=1) | np.isfinite(hb.cn_raw).any(axis=1)
    shared_mids = [m for i, m in enumerate(hb.model_ids) if x0_has_m_or_c[i] and m in a_mid2r]
    C = len(shared_mids)
    s_mid2r = {m: i for i, m in enumerate(shared_mids)}
    hb_idx = np.asarray([hb.mid2r[m] for m in shared_mids], dtype=np.int64)
    lins = hb.lineages[hb_idx]

    D_raw = _align_mat(X_src, v_genes, h_g2i, n_g, a_mids, s_mid2r, C)
    E_raw = hb.mrna_raw[hb_idx]
    CN_raw = hb.cn_raw[hb_idx]

    E_obs = np.isfinite(E_raw).sum(axis=0) >= 15
    CN_obs = np.isfinite(CN_raw).sum(axis=0) >= 15
    D_obs = np.isfinite(D_raw).sum(axis=0) >= 15

    D_cis, _ = _cis_residualize(D_raw, E_raw, CN_raw, min_shared=15, clip=5.0)
    D_cis_obs = np.isfinite(D_cis).sum(axis=0) >= 15

    # 1. Wainberg shrinkage-GLS co-essentiality (symmetric)
    D_gls, gls_obs = _wainberg_gls(D_cis, min_obs=15, shrink=0.15)
    ok_gls = gls_obs[ia] & gls_obs[ib]
    gls_coess = np.where(ok_gls, np.clip(_chunked_dot(D_gls, D_gls, ia, ib), -1.0, 1.0), np.nan).astype(np.float32)
    del D_gls

    # 2. Lineage-residualized mRNA, CN, and cis-deconfounded viability cliffs (directed AB & BA)
    E_lin = _lin_resid(E_raw, lins, min_lin_obs=2)
    CN_lin = _lin_resid(CN_raw, lins, min_lin_obs=2)
    Dc_lin = _lin_resid(D_cis, lins, min_lin_obs=2)

    E_l, E_l_ok = _unit_cols(E_lin)
    C_l, C_l_ok = _unit_cols(CN_lin)
    Dc_l, Dc_l_ok = _unit_cols(Dc_lin)
    E_ok = E_obs & E_l_ok
    CN_ok = CN_obs & C_l_ok
    Dc_ok = D_cis_obs & Dc_l_ok

    cliff_lin_ab = np.where(E_ok[ia] & Dc_ok[ib], np.clip(_chunked_dot(E_l, Dc_l, ia, ib), -1.0, 1.0), np.nan).astype(np.float32)
    cliff_lin_ba = np.where(E_ok[ib] & Dc_ok[ia], np.clip(_chunked_dot(E_l, Dc_l, ib, ia), -1.0, 1.0), np.nan).astype(np.float32)

    cliff_cn_ab = np.where(CN_ok[ia] & Dc_ok[ib], np.clip(_chunked_dot(C_l, Dc_l, ia, ib), -1.0, 1.0), np.nan).astype(np.float32)
    cliff_cn_ba = np.where(CN_ok[ib] & Dc_ok[ia], np.clip(_chunked_dot(C_l, Dc_l, ib, ia), -1.0, 1.0), np.nan).astype(np.float32)
    del E_l, C_l, Dc_l

    # 3. Asymmetric low-expression depletion hinge against negative viability tail (directed AB & BA)
    Ez_l = np.nan_to_num(_col_z(E_lin, min_obs=15, clip=5.0), nan=0.0)
    Dl_z = np.nan_to_num(_col_z(Dc_lin, min_obs=15, clip=5.0), nan=0.0)
    Elo = np.maximum(-Ez_l - 0.8, 0.0)
    Ehi = np.maximum(Ez_l - 0.8, 0.0)
    E_hg = np.ascontiguousarray(
        ((Elo / np.maximum(Elo.sum(axis=0, keepdims=True), 1.0)) - 0.5 * (Ehi / np.maximum(Ehi.sum(axis=0, keepdims=True), 1.0))).T.astype(np.float32)
    )
    D_ng = np.ascontiguousarray(
        (-0.5 * Dl_z + np.maximum(-Dl_z - 0.3, 0.0) - 0.25 * np.maximum(Dl_z - 0.8, 0.0)).T.astype(np.float32)
    )
    cliff_hinge_ab = np.where(E_ok[ia] & Dc_ok[ib], _chunked_dot(E_hg, D_ng, ia, ib), np.nan).astype(np.float32)
    cliff_hinge_ba = np.where(E_ok[ib] & Dc_ok[ia], _chunked_dot(E_hg, D_ng, ib, ia), np.nan).astype(np.float32)
    del E_lin, CN_lin, Dc_lin, Ez_l, E_hg, D_ng

    # 4. ProCan protein-to-viability cliff (restricted to cell lines observed in ProCan & assay)
    pro_has = np.isfinite(hb.procan_raw[hb_idx]).any(axis=1)
    cliff_prot_ab: np.ndarray | None = None
    cliff_prot_ba: np.ndarray | None = None
    if int(pro_has.sum()) >= 20:
        P_sub = hb.procan_raw[hb_idx[pro_has]]
        Dp_sub = D_cis[pro_has]
        lins_p = lins[pro_has]
        P_obs = np.isfinite(P_sub).sum(axis=0) >= 15
        Dp_obs = np.isfinite(Dp_sub).sum(axis=0) >= 15
        P_l, P_ok = _unit_cols(_lin_resid(P_sub, lins_p, min_lin_obs=2))
        Dp_l, Dp_ok = _unit_cols(_lin_resid(Dp_sub, lins_p, min_lin_obs=2))
        P_use = P_obs & P_ok
        Dp_use = Dp_obs & Dp_ok
        cliff_prot_ab = np.where(P_use[ia] & Dp_use[ib], np.clip(_chunked_dot(P_l, Dp_l, ia, ib), -1.0, 1.0), np.nan).astype(np.float32)
        cliff_prot_ba = np.where(P_use[ib] & Dp_use[ia], np.clip(_chunked_dot(P_l, Dp_l, ib, ia), -1.0, 1.0), np.nan).astype(np.float32)
        del P_sub, Dp_sub, P_l, Dp_l

    # 5. Somatic inactivation-to-viability cliff: mean(-Dl_z[B] | inact_A=1) - mean(-Dl_z[B] | inact_A=0)
    # Positive when somatic inactivation of A makes B MORE lethal (Dl_z[B] more negative).
    in_obs_sub = hb.inact_obs[hb_idx]
    in_any = (
        ((hb.inact_val[hb_idx] > 0) & in_obs_sub)
        | ((hb.homdel_val[hb_idx] > 0) & hb.homdel_obs[hb_idx])
    )
    in_f = in_any.astype(np.float32)
    n1 = in_f.sum(axis=0, keepdims=True)
    n0 = np.where(in_obs_sub, 1.0 - in_f, 0.0).sum(axis=0, keepdims=True)
    in_ok = (n1[0] >= 3) & (n0[0] >= 10)
    in_w = np.where(
        in_ok[None, :] & in_obs_sub,
        (in_f / np.maximum(n1, 1.0)) - ((1.0 - in_f) / np.maximum(n0, 1.0)),
        0.0,
    )
    W_in = np.ascontiguousarray(in_w.T.astype(np.float32))
    Neg_D = np.ascontiguousarray((-Dl_z).T.astype(np.float32))
    cliff_inact_ab = np.where(in_ok[ia] & Dc_ok[ib], _chunked_dot(W_in, Neg_D, ia, ib), np.nan).astype(np.float32)
    cliff_inact_ba = np.where(in_ok[ib] & Dc_ok[ia], _chunked_dot(W_in, Neg_D, ib, ia), np.nan).astype(np.float32)

    del X_src, D_raw, D_cis, Dl_z, W_in, Neg_D
    gc.collect()

    return {
        "gls_coess": gls_coess,
        "cliff_lin_ab": cliff_lin_ab,
        "cliff_lin_ba": cliff_lin_ba,
        "cliff_hinge_ab": cliff_hinge_ab,
        "cliff_hinge_ba": cliff_hinge_ba,
        "cliff_cn_ab": cliff_cn_ab,
        "cliff_cn_ba": cliff_cn_ba,
        "cliff_prot_ab": cliff_prot_ab,
        "cliff_prot_ba": cliff_prot_ba,
        "cliff_inact_ab": cliff_inact_ab,
        "cliff_inact_ba": cliff_inact_ba,
        "recoil_ab": None,
        "recoil_ba": None,
        "profile_corr": None,
    }


def _profile_corr_from_unit(V: np.ndarray, obs: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Fast exact correlation lookup via full SGEMM when G <= 7000, or chunked dot otherwise."""
    n_g = V.shape[0]
    ok = obs[ia] & obs[ib]
    if not ok.any():
        return np.full(len(ia), np.nan, dtype=np.float32)
    if n_g <= 7000:
        C = np.clip(V @ V.T, -1.0, 1.0)
        return np.where(ok, C[ia, ib], np.nan).astype(np.float32)
    return np.where(ok, np.clip(_chunked_dot(V, V, ia, ib), -1.0, 1.0), np.nan).astype(np.float32)


def _direct_recoil_ab_ba(
    rm: RecoilMatrix, ia: np.ndarray, ib: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lookup exact directed X_z[ΔA -> B] and X_z[ΔB -> A] with strict NaN where unobserved."""
    ra, rb = rm.pert_g2r[ia], rm.pert_g2r[ib]
    ca, cb = rm.resp_g2c[ia], rm.resp_g2c[ib]
    ok_ab = (ra >= 0) & (cb >= 0)
    ok_ba = (rb >= 0) & (ca >= 0)
    recoil_ab = np.where(ok_ab, rm.z_mat[np.maximum(ra, 0), np.maximum(cb, 0)], np.nan).astype(np.float32)
    recoil_ba = np.where(ok_ba, rm.z_mat[np.maximum(rb, 0), np.maximum(ca, 0)], np.nan).astype(np.float32)
    return recoil_ab, recoil_ba


def write_pert_pair_surfaces(
    out_dir: Path,
    data_dir: Path,
    canonical: dict[str, tuple[list[str], dict[str, int]]],
    hb: HumanBasalData,
    pair_universe: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    out_path = out_dir / "pert_pair_surfaces.parquet"

    with _atomic_parquet_writer(out_path, PERT_PAIR_SURFACES_SCHEMA) as writer:
        # ---- 1. Human viability assays (GLS + 5 directed cliffs) ----
        h_genes, h_g2i = canonical["human"]
        h_genes_arr = np.asarray(h_genes, dtype=object)
        ia_h, ib_h = pair_universe["human"]
        for assay_id, npy_name, sign in (
            ("depmap_26q1", "X.npy", 1.0),
            ("depmap_24q4", "layer_dependency.npy", -1.0),
            ("demeter2", "X.npy", 1.0),
            ("projectscore", "X.npy", 1.0),
        ):
            if not (data_dir / "outcomes" / assay_id / npy_name).exists():
                continue
            cols = _compute_human_viability_surface(
                data_dir, assay_id, npy_name, sign, h_g2i, len(h_genes), hb, ia_h, ib_h
            )
            counts[("human", assay_id)] = _emit_surface_rows(writer, "human", assay_id, h_genes_arr, ia_h, ib_h, cols)
            del cols
            gc.collect()

        # ---- 2. Recoil + perturbation-profile assays (pert-side recoil & profile_corr + resp-side profile_corr) ----
        recoil_surface_specs = (
            ("human", "replogle2022_k562_gwps", None),
            ("human", "replogle2022_rpe1", None),
            ("scer", "kemmeren2014_deleteome", None),
            ("spom", "oeztuerk2022_pombe_proteome", None),
            ("mmus", "creeds_mouse", ("ko", "kd")),
        )
        for sp_n, assay_id, mods in recoil_surface_specs:
            sp_genes, g2i = canonical[sp_n]
            g_arr = np.asarray(sp_genes, dtype=object)
            ia, ib = pair_universe[sp_n]
            if len(ia) == 0:
                continue
            rm = _load_recoil_assay(data_dir, assay_id, g2i, len(sp_genes), allowed_modalities=mods)
            if rm is None:
                continue
            recoil_ab, recoil_ba = _direct_recoil_ab_ba(rm, ia, ib)

            # Perturbation-side QR-whitened profile correlation (each perturbed gene's readout signature)
            al_pert = np.full((len(rm.resp_genes), len(sp_genes)), np.nan, dtype=np.float32)
            p_cols = np.asarray([g2i[g] for g in rm.pert_genes], dtype=np.int64)
            al_pert[:, p_cols] = rm.raw_mat.T
            V_pert, obs_pert = _qr_whiten(al_pert, k=5)
            pcorr_pert = _profile_corr_from_unit(V_pert, obs_pert, ia, ib)
            del al_pert, V_pert

            counts[(sp_n, assay_id)] = _emit_surface_rows(
                writer,
                sp_n,
                assay_id,
                g_arr,
                ia,
                ib,
                {"recoil_ab": recoil_ab, "recoil_ba": recoil_ba, "profile_corr": pcorr_pert},
            )

            # Response-side QR-whitened co-response correlation across single-gene perturbations
            al_resp = np.full((len(rm.pert_genes), len(sp_genes)), np.nan, dtype=np.float32)
            r_cols = np.asarray([g2i[g] for g in rm.resp_genes], dtype=np.int64)
            al_resp[:, r_cols] = rm.raw_mat
            V_resp, obs_resp = _qr_whiten(al_resp, k=5)
            pcorr_resp = _profile_corr_from_unit(V_resp, obs_resp, ia, ib)
            del al_resp, V_resp, rm

            resp_assay = f"{assay_id}_resp"
            counts[(sp_n, resp_assay)] = _emit_surface_rows(
                writer, sp_n, resp_assay, g_arr, ia, ib, {"profile_corr": pcorr_resp}
            )
            gc.collect()

        # ---- 3. Nonhuman multi-condition single-KO/KD profile assays ----
        panel_specs = (
            ("scer", "yeastphenome_haphom", False),
            ("scer", "yeastphenome_het", False),
            ("scer", "hillenmeyer2008_chemgen", False),
            ("spom", "rodriguezlopez2023_phenomics", False),
            # Single-kinase deletion microarray expression profile (not viability; excluded from pert_single.parquet).
            ("spom", "spom_kinase_deletions_nitrogen", True),
        )
        for sp_n, assay_id, also_recoil in panel_specs:
            adir = data_dir / "outcomes" / assay_id
            if not (adir / "X.npy").exists():
                continue
            obs = pl.read_parquet(adir / "obs.parquet")
            var = pl.read_parquet(adir / "var.parquet")
            _assert_single_gene_only(assay_id, obs)
            sp_genes, g2i = canonical[sp_n]
            g_arr = np.asarray(sp_genes, dtype=object)
            ia, ib = pair_universe[sp_n]
            if len(ia) == 0:
                continue

            X = np.load(adir / "X.npy").astype(np.float32)
            al = _align_mat(X, var["gene"].to_list(), g2i, len(sp_genes))
            del X
            V_q, obs_q = _qr_whiten(al, k=5)
            del al
            pcorr = _profile_corr_from_unit(V_q, obs_q, ia, ib)
            del V_q

            recoil_ab = recoil_ba = None
            if also_recoil:
                rm = _load_recoil_assay(data_dir, assay_id, g2i, len(sp_genes))
                if rm is not None:
                    recoil_ab, recoil_ba = _direct_recoil_ab_ba(rm, ia, ib)
                    del rm

            counts[(sp_n, assay_id)] = _emit_surface_rows(
                writer,
                sp_n,
                assay_id,
                g_arr,
                ia,
                ib,
                {"recoil_ab": recoil_ab, "recoil_ba": recoil_ba, "profile_corr": pcorr},
            )
            gc.collect()

    return counts


# ---------------------------------------------------------------------------
# Step 8: End-to-end verification & diagnostics
# ---------------------------------------------------------------------------


def verify_corpus(out_dir: Path, data_dir: Path) -> None:
    print("\n================ CORPUS VERIFICATION ================")
    files = [
        "context_aliases.parquet",
        "cell_states.parquet",
        "pert_single.parquet",
        "pert_single_recoil.parquet",
        "pert_pair_surfaces.parquet",
    ]
    for fn in files:
        p = out_dir / fn
        assert p.exists(), f"Missing output file: {p}"
        pf = pq.ParquetFile(p)
        sz_mb = p.stat().st_size / 1e6
        print(f"\n[{fn}] rows={pf.metadata.num_rows:,}, row_groups={pf.num_row_groups}, size={sz_mb:.1f} MB")

        lf = pl.scan_parquet(p)
        schema = lf.collect_schema()
        exprs = [pl.len().alias("_n")]
        float_cols = []
        for col, dt in schema.items():
            exprs.append(pl.col(col).null_count().alias(f"null__{col}"))
            if dt in (pl.Float32, pl.Float64):
                float_cols.append(col)
                exprs.append(pl.col(col).is_nan().sum().alias(f"nan__{col}"))
                exprs.append(pl.col(col).is_infinite().sum().alias(f"inf__{col}"))
        stats = lf.select(exprs).collect().to_dicts()[0]
        n_tot = stats["_n"]
        for col in float_cols:
            assert stats[f"nan__{col}"] == 0, f"{fn}.{col} has {stats[f'nan__{col}']} NaNs (must be Arrow NULLs!)"
            assert stats[f"inf__{col}"] == 0, f"{fn}.{col} has {stats[f'inf__{col}']} Infs!"
        null_summary = {
            col: f"{100.0 * stats[f'null__{col}'] / max(n_tot, 1):.1f}%"
            for col in schema
            if stats[f"null__{col}"] > 0
        }
        print(f"  0 NaN / 0 Inf verified across {len(float_cols)} float columns.")
        print(f"  Null rates: {null_summary}")

        if "species" in schema:
            sp_cnts = lf.group_by("species").len().sort("species").collect().to_dicts()
            print(f"  By species: {sp_cnts}")
        if "assay_id" in schema:
            as_cnts = lf.group_by("species", "assay_id").len().sort(["species", "assay_id"]).collect().to_dicts()
            print(f"  By (species, assay_id): {as_cnts}")

    # 1. Verify SLB human validation/test context alias hit rate
    aliases = pl.read_parquet(out_dir / "context_aliases.parquet").filter(pl.col("species") == "human")
    alias_raw_map = dict(zip(aliases["raw_alias"].to_list(), aliases["context_id"].to_list()))
    alias_has_state = dict(zip(aliases["raw_alias"].to_list(), aliases["has_cell_state"].to_list()))
    print("\n[SLB Human Context Alias Hit Rate]")
    for split in ("train", "val", "test"):
        sub = pl.scan_parquet(data_dir / f"slb/pairs_{split}.parquet").filter(pl.col("species") == "human").select("context").collect()
        ctxs = sub["context"].to_list()
        uniq = sorted(set(ctxs))
        u_hit = sum(c in alias_raw_map for c in uniq)
        u_state = sum(alias_has_state.get(c, False) for c in uniq)
        r_hit = sum(c in alias_raw_map for c in ctxs)
        r_state = sum(alias_has_state.get(c, False) for c in ctxs)
        missing = [c for c in uniq if c not in alias_raw_map]
        print(
            f"  {split:5s}: contexts={u_hit}/{len(uniq)} ({100*u_hit/len(uniq):.1f}%, with_state={u_state}), "
            f"rows={r_hit:,}/{len(ctxs):,} ({100*r_hit/len(ctxs):.2f}%, with_state={100*r_state/len(ctxs):.2f}%), "
            f"unmatched={missing}"
        )

    # 2. Verify canonical gene_a < gene_b ordering, viability assay whitelist, and primary key uniqueness
    ps_assays = set(
        pl.scan_parquet(out_dir / "pert_single.parquet")
        .select("assay_id")
        .unique()
        .collect()["assay_id"]
        .to_list()
    )
    assert "spom_kinase_deletions_nitrogen" not in ps_assays, "Non-viability assay leaked into pert_single.parquet!"
    expected_viab_assays = {
        "depmap_26q1",
        "depmap_24q4",
        "demeter2",
        "projectscore",
        "yeastphenome_haphom",
        "yeastphenome_het",
        "hillenmeyer2008_chemgen",
        "rodriguezlopez2023_phenomics",
        "bsub_iyo844",
        "orcs_fly",
        "impc_viability",
    }
    assert ps_assays == expected_viab_assays, f"Unexpected pert_single assays: {ps_assays ^ expected_viab_assays}"

    bad_ord = (
        pl.scan_parquet(out_dir / "pert_pair_surfaces.parquet")
        .filter(pl.col("gene_a") >= pl.col("gene_b"))
        .select(pl.len())
        .collect()
        .item()
    )
    assert bad_ord == 0, f"Found {bad_ord} rows violating gene_a < gene_b!"

    al_all = pl.read_parquet(out_dir / "context_aliases.parquet")
    assert len(al_all) == al_all.unique(["species", "raw_alias"]).height, "Duplicate (species, raw_alias) in context_aliases!"

    n_ps_tot = pl.scan_parquet(out_dir / "pert_pair_surfaces.parquet").select(pl.len()).collect().item()
    n_ps_uniq = (
        pl.scan_parquet(out_dir / "pert_pair_surfaces.parquet")
        .select("species", "assay_id", "gene_a", "gene_b")
        .unique()
        .select(pl.len())
        .collect()
        .item()
    )
    assert n_ps_tot == n_ps_uniq, f"Duplicate keys in pert_pair_surfaces: {n_ps_tot - n_ps_uniq}"

    # Verify strict Arrow NULL masks for unassayed somatic homdel (has_abs == '0') and singleton lineages
    ccle_u_p = data_dir / "evo/ccle_depmap/units.parquet"
    if ccle_u_p.exists():
        no_abs = pl.read_parquet(ccle_u_p).filter(pl.col("has_abs") == "0")["unit"].to_list()
        bad_hd = (
            pl.scan_parquet(out_dir / "cell_states.parquet")
            .filter((pl.col("species") == "human") & pl.col("context_id").is_in(no_abs) & pl.col("somatic_homdel").is_not_null())
            .select(pl.len())
            .collect()
            .item()
        )
        assert bad_hd == 0, f"Found {bad_hd} non-null somatic_homdel rows on has_abs=='0' cell lines!"
    bad_sing = (
        pl.scan_parquet(out_dir / "cell_states.parquet")
        .filter((pl.col("species") == "human") & pl.col("lineage").is_in(["Other", "Adrenal Gland", "Fibroblast"]) & pl.col("mrna_lin_z").is_not_null())
        .select(pl.len())
        .collect()
        .item()
    )
    assert bad_sing == 0, f"Found {bad_sing} non-null mrna_lin_z rows on singleton lineages!"
    print("\n[Integrity & Null Masks] 0 ordering violations, 0 key duplicates, 0 fake zeros on has_abs==0 / singleton lineages.")

    # 3. Verify exact A <-> B swap consistency & biological directionality on canonical SL pairs
    print("\n[Exact A <-> B Swap Consistency & Biological Directionality]")
    surf_dm = (
        pl.scan_parquet(out_dir / "pert_pair_surfaces.parquet")
        .filter((pl.col("species") == "human") & (pl.col("assay_id") == "depmap_26q1"))
    )
    probe_pairs = [
        ("ARID1A", "ARID1B"),
        ("SMARCA2", "SMARCA4"),
        ("STAG1", "STAG2"),
        ("CREBBP", "EP300"),
    ]
    probe_df = pl.DataFrame(
        {"gene_a": [min(a, b) for a, b in probe_pairs], "gene_b": [max(a, b) for a, b in probe_pairs]}
    )
    res = surf_dm.join(probe_df.lazy(), on=["gene_a", "gene_b"], how="inner").sort(["gene_a", "gene_b"]).collect()
    assert len(res) == len(probe_pairs), f"Expected {len(probe_pairs)} probe pairs in pert_pair_surfaces, got {len(res)}"
    for r in res.iter_rows(named=True):
        print(
            f"  {r['gene_a']}-{r['gene_b']}: gls={r['gls_coess']}, "
            f"lin(ab={r['cliff_lin_ab']}, ba={r['cliff_lin_ba']}), "
            f"hinge(ab={r['cliff_hinge_ab']}, ba={r['cliff_hinge_ba']}), "
            f"cn(ab={r['cliff_cn_ab']}, ba={r['cliff_cn_ba']}), "
            f"prot(ab={r['cliff_prot_ab']}, ba={r['cliff_prot_ba']}), "
            f"inact(ab={r['cliff_inact_ab']}, ba={r['cliff_inact_ba']})"
        )

    # Direct recomputation swap check on depmap_26q1, demeter2, replogle2022_k562_gwps, kemmeren2014_deleteome:
    # Verify f_ab(A, B) computed on (A, B) == f_ba(B, A) computed on swapped (B, A) to float32 exactness!
    canonical = load_canonical_genes(data_dir, out_dir)
    h_genes, h_g2i = canonical["human"]
    hb = load_human_basal_and_aliases(data_dir, h_genes, h_g2i)
    ia_t = np.array([h_g2i[g] for g in res["gene_a"].to_list()], dtype=np.int32)
    ib_t = np.array([h_g2i[g] for g in res["gene_b"].to_list()], dtype=np.int32)
    fwd = _compute_human_viability_surface(data_dir, "depmap_26q1", "X.npy", 1.0, h_g2i, len(h_genes), hb, ia_t, ib_t)
    rev = _compute_human_viability_surface(data_dir, "depmap_26q1", "X.npy", 1.0, h_g2i, len(h_genes), hb, ib_t, ia_t)

    assert np.allclose(fwd["gls_coess"], rev["gls_coess"], equal_nan=True, atol=1e-6), "gls_coess swap mismatch!"
    persisted_gls = np.array([v if v is not None else np.nan for v in res["gls_coess"].to_list()], dtype=np.float32)
    assert np.allclose(fwd["gls_coess"], persisted_gls, equal_nan=True, atol=1e-6), "gls_coess persisted mismatch!"
    for stem in ("cliff_lin", "cliff_hinge", "cliff_cn", "cliff_prot", "cliff_inact"):
        ab_f, ba_f = fwd[f"{stem}_ab"], fwd[f"{stem}_ba"]
        ab_r, ba_r = rev[f"{stem}_ab"], rev[f"{stem}_ba"]
        assert np.allclose(ab_f, ba_r, equal_nan=True, atol=1e-6), f"{stem} ab(A,B) != ba(B,A)!"
        assert np.allclose(ba_f, ab_r, equal_nan=True, atol=1e-6), f"{stem} ba(A,B) != ab(B,A)!"
        persisted_ab = np.array([v if v is not None else np.nan for v in res[f"{stem}_ab"].to_list()], dtype=np.float32)
        persisted_ba = np.array([v if v is not None else np.nan for v in res[f"{stem}_ba"].to_list()], dtype=np.float32)
        assert np.allclose(ab_f, persisted_ab, equal_nan=True, atol=1e-6), f"{stem}_ab persisted mismatch!"
        assert np.allclose(ba_f, persisted_ba, equal_nan=True, atol=1e-6), f"{stem}_ba persisted mismatch!"

    # Swap check on recoil (kemmeren2014_deleteome & replogle2022_k562_gwps)
    for sp_chk, assay_chk in (("scer", "kemmeren2014_deleteome"), ("human", "replogle2022_k562_gwps")):
        sp_gs, sp_g2i = canonical[sp_chk]
        rm_chk = _load_recoil_assay(data_dir, assay_chk, sp_g2i, len(sp_gs))
        assert rm_chk is not None
        sub_r = (
            pl.scan_parquet(out_dir / "pert_pair_surfaces.parquet")
            .filter(
                (pl.col("species") == sp_chk)
                & (pl.col("assay_id") == assay_chk)
                & pl.col("recoil_ab").is_not_null()
                & pl.col("recoil_ba").is_not_null()
            )
            .head(64)
            .collect()
        )
        ia_k = np.array([sp_g2i[g] for g in sub_r["gene_a"].to_list()], dtype=np.int32)
        ib_k = np.array([sp_g2i[g] for g in sub_r["gene_b"].to_list()], dtype=np.int32)
        rab_f, rba_f = _direct_recoil_ab_ba(rm_chk, ia_k, ib_k)
        rab_r, rba_r = _direct_recoil_ab_ba(rm_chk, ib_k, ia_k)
        assert np.allclose(rab_f, rba_r, equal_nan=True, atol=1e-6), f"{assay_chk} recoil ab(A,B) != ba(B,A)!"
        assert np.allclose(rba_f, rab_r, equal_nan=True, atol=1e-6), f"{assay_chk} recoil ba(A,B) != ab(B,A)!"
        assert np.allclose(rab_f, sub_r["recoil_ab"].to_numpy(), equal_nan=True, atol=1e-6), f"{assay_chk} recoil_ab persisted mismatch!"
        assert np.allclose(rba_f, sub_r["recoil_ba"].to_numpy(), equal_nan=True, atol=1e-6), f"{assay_chk} recoil_ba persisted mismatch!"
    print("  PASS: Exact A <-> B swap consistency verified across all directed cliffs, GLS co-essentiality, and direct recoil!")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def build_all(data_dir: Path = DATA_DIR, out_dir: Path | None = None) -> None:
    t0 = time.perf_counter()
    out_dir = out_dir or (data_dir / "corpus")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading canonical 7-species gene spine from {data_dir} ...")
    canonical = load_canonical_genes(data_dir, out_dir)
    for sp_n, (gs, _) in canonical.items():
        print(f"  {sp_n}: {len(gs):,} canonical genes")

    print(f"[2/6] Loading human basal omics & context aliases ({time.perf_counter() - t0:.1f}s) ...")
    h_genes, h_g2i = canonical["human"]
    hb = load_human_basal_and_aliases(data_dir, h_genes, h_g2i)
    print(f"  Human cell lines: {len(hb.model_ids):,}, aliases: {len(hb.alias_rows):,}")

    n_aliases = write_context_aliases(out_dir, data_dir, hb)
    print(f"  -> Wrote context_aliases.parquet ({n_aliases:,} rows, {time.perf_counter() - t0:.1f}s)")

    print(f"[3/6] Writing cell_states.parquet ({time.perf_counter() - t0:.1f}s) ...")
    n_cs = write_cell_states(out_dir, data_dir, canonical, hb)
    print(f"  -> Wrote cell_states.parquet ({n_cs:,} rows, {time.perf_counter() - t0:.1f}s)")

    print(f"[4/6] Writing pert_single.parquet ({time.perf_counter() - t0:.1f}s) ...")
    n_ps = write_pert_single(out_dir, data_dir, canonical, hb)
    print(f"  -> Wrote pert_single.parquet ({n_ps:,} rows, {time.perf_counter() - t0:.1f}s)")

    print(f"[5/6] Writing pert_single_recoil.parquet ({time.perf_counter() - t0:.1f}s) ...")
    n_pr = write_pert_single_recoil(out_dir, data_dir, canonical)
    print(f"  -> Wrote pert_single_recoil.parquet ({n_pr:,} rows, {time.perf_counter() - t0:.1f}s)")

    print(f"[6/6] Building canonical pair universe & writing pert_pair_surfaces.parquet ({time.perf_counter() - t0:.1f}s) ...")
    pair_univ = build_pair_universe(data_dir, canonical)
    tot_u = sum(len(ia) for ia, _ in pair_univ.values())
    print(f"  Canonical pair universe: {tot_u:,} unordered pairs across 7 species")
    surf_counts = write_pert_pair_surfaces(out_dir, data_dir, canonical, hb, pair_univ)
    print(f"  -> Wrote pert_pair_surfaces.parquet ({sum(surf_counts.values()):,} rows, {time.perf_counter() - t0:.1f}s)")

    del hb, pair_univ
    gc.collect()
    verify_corpus(out_dir, data_dir)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


def rebuild_pert_single(data_dir: Path = DATA_DIR, out_dir: Path | None = None) -> None:
    t0 = time.perf_counter()
    out_dir = out_dir or (data_dir / "corpus")
    out_dir.mkdir(parents=True, exist_ok=True)
    canonical = load_canonical_genes(data_dir, out_dir)
    h_genes, h_g2i = canonical["human"]
    hb = load_human_basal_and_aliases(data_dir, h_genes, h_g2i)
    n_ps = write_pert_single(out_dir, data_dir, canonical, hb)
    print(f"-> Rebuilt pert_single.parquet ({n_ps:,} rows, {time.perf_counter() - t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build basal cell-state and single-gene perturbation corpus tables.")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--only-pert-single", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir or (args.data_dir / "corpus")
    if args.verify_only:
        verify_corpus(out_dir, args.data_dir)
    elif args.only_pert_single:
        rebuild_pert_single(args.data_dir, out_dir)
    else:
        build_all(args.data_dir, out_dir)


if __name__ == "__main__":
    main()
