"""Monomodal multi-species corpus index with orthogroup-invariant pair-edge physics and living cliff-edge backgrounds.

Each scene packs 4 genes (A, B, W1 pathway partner, W2 3rd-paralog buffer):
- 4 orthogroup-safe intrinsic tokens (48-d physical/structural/PCA summary; no raw 1152-d gene-ID memorization)
- 6 pure monomodal pair-interaction edge tokens EDGE(i, j) for all unordered pairs in {A, B, W1, W2} (74-d exact
  full-corpus correlations, cross-modal capacity cliffs, Wainberg GLS DepMap, direct perturbation recoil,
  3rd-paralog isolation, and target-context state)
- 4 x 16 = 64 living gene-background tokens (exact target c* + 15 cliff-edge living lines; full-corpus static
  correlation/cliff statistics live losslessly in EDGE without per-gene eigen-fingerprints)
- 16 [REG] + 1 [QUERY] = 91 tokens total. Strictly zero SL labels in corpus construction.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

from sl.data import DATA_DIR, load_orthologs

SPECIES_LIST = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")
CACHE_VERSION = "v4"
CACHE_DIR = DATA_DIR / "_principia_cache"

N_GENES = 4
N_EDGES = 6  # unordered pairs in K_4: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
EDGE_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
N_EIGEN_BGS = 0
N_RAW_REF_BGS = 15  # 1 exact target context c* + 15 cliff-edge living lines (full-corpus physics live losslessly in EDGE)
N_BGS = 1 + N_RAW_REF_BGS + N_EIGEN_BGS  # 16 (91 tokens total; zero static per-gene eigen-fingerprint memorization)
N_SLOTS = 13
D_READ = 14
D_ESMC = 1152
D_ESMC_PCA = 16
D_AF = 17
D_EVO = 15  # 2 obs flags + 3 paxdb + 10 evo rates
D_INTR = D_AF + D_EVO + D_ESMC_PCA  # 48 orthogroup-safe physical/structural/PCA intrinsic dims
D_EDGE = 74


def _make_edge_slot_deps() -> np.ndarray:
    """Return (D_EDGE, N_SLOTS) bool table marking which modality slots each edge feature depends on."""
    m = np.zeros((D_EDGE, N_SLOTS), dtype=bool)
    # 6..31: per-slot same-modality full-corpus correlation + obs flag
    for s in range(N_SLOTS):
        m[6 + 2 * s, s] = True
        m[6 + 2 * s + 1, s] = True
    # 32..45: cross-modal physical capacity cliffs
    m[32:36, [0, 7]] = True
    m[36:38, [0, 10]] = True
    m[38, [0, 9]] = True
    m[39:41, [1, 7]] = True
    m[41:43, [3, 7]] = True
    m[43:45, [4, 5, 7]] = True
    m[45, [0, 7]] = True
    # 46..49: direct perturbation-to-response recoil X[i,j]
    m[46:50, 11] = True
    # 54..62: target-context un-residualized val_std pairwise state
    m[54:57, 0] = True
    m[57:59, 1] = True
    m[59, 2] = True
    m[60, [3, 4, 5]] = True
    m[61:63, [7, 10]] = True
    # 64..71: Wainberg GLS dep, 3rd-paralog isolation/ctx, residualized ctx devs, RRBS, DEMETER2
    m[64, 7] = True
    m[66, 0] = True
    m[67, 0] = True
    m[68, 1] = True
    m[69, [7, 10]] = True
    m[70, 6] = True
    m[71, 10] = True
    return m


EDGE_CONT_MASK = np.ones(D_EDGE, dtype=bool)
EDGE_CONT_MASK[[2, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 49, 50, 63, 72]] = False
EDGE_SLOT_DEPS = _make_edge_slot_deps()  # (74, 13) bool
# Pure monomodal signed capacity-cliff and paralog-isolation channels where higher value strictly increases SL
# (excludes symmetric co-variation channels that elevate both SL and positive buffering, and all target-context marginals).
PHYS_POS_IDX = (0, 3, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 52, 64, 65, 72, 73)
PHYS_RECIP_POS = PHYS_POS_IDX.index(72)
# Ortholog-imputed cliff positions inside PHYS_POS_IDX (downweighted on nonhuman pairs where native assays exist)
PHYS_CLIFF_POS = tuple(i for i, d in enumerate(PHYS_POS_IDX) if (32 <= d <= 44) or d == 64)
# Native experimental assay correlations used by species lacking cell-line cross-modal cliffs (scer/spom/bsub)
NONHUMAN_NATIVE_IDX = (6, 8, 20, 22, 26, 28)

SLOT_NAMES = (
    "mrna",           # 0: intact mRNA abundance (delta=0.0, tau=0.0, ch=0)
    "protein_1",      # 1: mass-spec proteomics primary (ProCan / pombe proteome)
    "protein_2",      # 2: mass-spec proteomics secondary (Gygi)
    "copy_number",    # 3: intact DNA copy number
    "somatic_inact",  # 4: binary somatic inactivation (CCLE/TCGA)
    "somatic_homdel", # 5: binary homozygous deletion (CCLE/TCGA)
    "epigenetic",     # 6: promoter methylation / phospho (RRBS / RPPA)
    "viab_ko_1",      # 7: complete KO viability primary (DepMap26q1 / yeastphenome_haphom / rodriguezlopez / bsub_gem / orcs_fly)
    "viab_ko_2",      # 8: complete KO viability secondary (DepMap24q4 prob / hillenmeyer / spom_kinase)
    "viab_ko_3",      # 9: complete KO viability tertiary (ProjectScore)
    "viab_kd",        # 10: partial knockdown viability (DEMETER2 RNAi / yeastphenome_het, delta=-0.5)
    "perturb_recoil", # 11: single-gene perturb-seq / deleteome transcriptional recoil
    "evo_loss",       # 12: phylogenetic gene loss across species/branches
)


def _make_slot_meta() -> np.ndarray:
    # Columns: [status_binary, dosage, log10_tau, ch0..ch6]
    specs = [
        (0.0,  0.0,  0.0, 0),  # 0 mrna
        (0.0,  0.0,  0.0, 1),  # 1 protein_1
        (0.0,  0.0,  0.0, 1),  # 2 protein_2
        (0.0,  0.0,  0.0, 2),  # 3 copy_number
        (1.0, -1.0,  0.5, 2),  # 4 somatic_inact
        (1.0, -1.0,  0.5, 2),  # 5 somatic_homdel
        (0.0,  0.0,  0.0, 4),  # 6 epigenetic
        (0.0, -1.0,  0.1, 3),  # 7 viab_ko_1
        (0.0, -1.0,  0.1, 3),  # 8 viab_ko_2
        (0.0, -1.0,  0.1, 3),  # 9 viab_ko_3
        (0.0, -0.5,  0.1, 3),  # 10 viab_kd
        (0.0, -0.5, -0.4, 5),  # 11 perturb_recoil
        (1.0, -1.0,  0.9, 6),  # 12 evo_loss
    ]
    out = np.zeros((len(specs), 10), dtype=np.float32)
    for i, (sb, dos, tau, ch) in enumerate(specs):
        out[i, 0] = sb
        out[i, 1] = dos
        out[i, 2] = tau
        out[i, 3 + ch] = 1.0
    return out


SLOT_META = _make_slot_meta()  # (13, 10) float32
BASELINE_SLOTS = (0, 1, 2, 3, 4, 5, 6, 12)


def _robust_std_and_dev(X: np.ndarray, *, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Compute (val_std, dev_gene_med) preserving NaN for unobserved entries."""
    X = np.asarray(X, dtype=np.float32)
    fin = np.isfinite(X)
    if not fin.any():
        nan = np.full(X.shape, np.nan, dtype=np.float16)
        return nan, nan

    if binary:
        Xf = np.where(fin, (X > 0).astype(np.float32), 0.0)
        cnt = np.maximum(fin.sum(axis=0, keepdims=True), 1)
        freq = Xf.sum(axis=0, keepdims=True) / cnt
        sd_g = np.sqrt(np.maximum(freq * (1.0 - freq), 1e-3))
        val_std = np.where(fin, np.where(Xf > 0.5, 2.0, -0.2), np.nan)
        dev_med = np.where(fin, np.clip((Xf - freq) / sd_g, -6.0, 6.0), np.nan)
        return val_std.astype(np.float16), dev_med.astype(np.float16)

    vals_f = X[fin]
    g_med = float(np.median(vals_f))
    g_mad = float(np.median(np.abs(vals_f - g_med))) * 1.4826
    g_scale = g_mad if g_mad > 1e-4 else max(float(np.std(vals_f)), 1e-4)
    val_std = np.where(fin, np.clip((X - g_med) / g_scale, -6.0, 6.0), np.nan)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        col_med = np.nanmedian(X, axis=0)
        col_mad = np.nanmedian(np.abs(X - col_med[None, :]), axis=0) * 1.4826
        col_std = np.nanstd(X, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, g_med)
    col_scale = np.where(col_mad > 1e-4, col_mad, np.where(col_std > 1e-4, col_std, g_scale))
    dev_med = np.where(fin, np.clip((X - col_med[None, :]) / col_scale[None, :], -6.0, 6.0), np.nan)
    return val_std.astype(np.float16), dev_med.astype(np.float16)


def _lineage_residualize(M: np.ndarray, lineages: np.ndarray) -> np.ndarray:
    """Subtract within-lineage per-gene means while keeping unobserved entries as NaN."""
    M = np.asarray(M, dtype=np.float32)
    out = np.full_like(M, np.nan)
    for lin in np.unique(lineages):
        m = lineages == lin
        sub = M[m]
        fin = np.isfinite(sub)
        mu = np.where(fin, sub, 0.0).sum(axis=0) / np.maximum(fin.sum(axis=0), 1)
        out[m] = np.where(fin, sub - mu[None, :], np.nan)
    return out


def _eigen_project_matrix(X: np.ndarray, k: int, *, drop_top: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Compress full (N_rows, N_g) matrix into k orthonormal eigen-backgrounds (k, N_g) via randomized/Gram SVD.

    Returns (val_proj, dev_proj) as float16 with NaN for genes unobserved in X.
    """
    n_r, n_g = X.shape
    nan_out = np.full((k, n_g), np.nan, dtype=np.float16)
    if n_r < 2 or k <= 0:
        return nan_out, nan_out

    fin_cnt = np.isfinite(X).sum(axis=0)
    obs_g = fin_cnt >= max(2, min(5, n_r // 4))
    if obs_g.sum() < 4:
        return nan_out, nan_out

    Xf = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Center per-gene across rows
    mu = Xf.sum(axis=0, keepdims=True) / np.maximum(fin_cnt[None, :], 1)
    Xc = np.where(np.isfinite(X), Xf - mu, 0.0)
    sd = np.sqrt(np.maximum((Xc * Xc).sum(axis=0, keepdims=True) / np.maximum(fin_cnt[None, :], 1), 1e-6))
    Xz = np.clip(Xc / sd, -6.0, 6.0)

    k_need = min(k + drop_top, min(n_r, int(obs_g.sum())) - 1)
    if k_need <= drop_top:
        return nan_out, nan_out

    # Fast exact Gram SVD when n_r <= 2000; randomized range finder when n_r > 2000 (e.g. yeastphenome 8372)
    X_sub = Xz[:, obs_g]
    if n_r <= 2000:
        gram = X_sub @ X_sub.T
        _, evecs = np.linalg.eigh(gram)
        u_cols = evecs[:, -(k_need):][:, ::-1]  # descending singular value order
    else:
        rng = np.random.default_rng(42)
        p_dim = min(k_need + 16, min(n_r, X_sub.shape[1]))
        omega = rng.standard_normal((X_sub.shape[1], p_dim)).astype(np.float32)
        y_mat = X_sub @ omega
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
        # One power iteration for clean singular spectrum
        y_mat = X_sub @ (X_sub.T @ q_mat)
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
        b_mat = q_mat.T @ X_sub
        ub, _, _ = np.linalg.svd(b_mat, full_matrices=False)
        u_cols = (q_mat @ ub)[:, :k_need]

    u_use = u_cols[:, drop_top : drop_top + k]  # (n_r, k_eff)
    k_eff = u_use.shape[1]
    proj = u_use.T @ Xz  # (k_eff, n_g)
    # Scale to unit per-gene RMS (~O(1)) so inner products across eigen-bgs stay directly comparable
    norms = np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-6)
    proj_norm = np.clip(proj * (np.sqrt(float(k_eff)) / norms), -6.0, 6.0)

    out = np.full((k, n_g), np.nan, dtype=np.float16)
    out[:k_eff, obs_g] = proj_norm[:, obs_g].astype(np.float16)
    return out, out.copy()


def _topk_cosine_neighbors(X: np.ndarray, k: int = 8, chunk: int = 2048) -> np.ndarray:
    """Return (N, k) int32 top-k cosine neighbors excluding self (-1 where norm == 0)."""
    n = X.shape[0]
    out = np.full((n, k), -1, dtype=np.int32)
    if n <= 1:
        return out
    Xf = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(Xf, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    if valid.sum() <= 1:
        return out
    Xn = np.divide(Xf, np.maximum(norms, 1e-8), dtype=np.float32)
    Xn[~valid] = 0.0
    k_eff = min(k, int(valid.sum()) - 1)
    Xt = Xn.T
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sim = Xn[s:e] @ Xt
        sim[:, ~valid] = -2.0
        rows = np.arange(e - s)
        sim[rows, s + rows] = -2.0
        idx = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
        vals = np.take_along_axis(sim, idx, axis=1)
        order = np.argsort(-vals, axis=1)
        top_idx = np.take_along_axis(idx, order, axis=1)
        top_vals = np.take_along_axis(vals, order, axis=1)
        top_idx = np.where(top_vals > -1.5, top_idx, -1)
        out[s:e, :k_eff] = np.where(valid[s:e, None], top_idx, -1)
    return out


def _clean_ctx_key(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _canonical_species_genes(species: str, data_dir: Path) -> list[str]:
    genes: set[str] = set()
    g_path = data_dir / "features/genes.parquet"
    if g_path.exists():
        df = pl.read_parquet(g_path).filter(pl.col("species") == species)
        genes.update(df["gene_id"].drop_nulls().to_list())
    for p in sorted((data_dir / "slb").glob("pairs_*.parquet")):
        df = pl.scan_parquet(p).filter(pl.col("species") == species).select("gene_a", "gene_b").collect()
        if len(df):
            genes.update(df["gene_a"].to_list())
            genes.update(df["gene_b"].to_list())
    return sorted(genes)


@dataclass
class BgGroup:
    """Compact dense modal block for one coherent family of raw living backgrounds."""

    name: str
    slots: tuple[int, ...]
    val_std: np.ndarray     # (N_bg, N_g, S) float16 (un-residualized standardized value for target context)
    dev_med: np.ndarray     # (N_bg, N_g, S) float16 (lineage-residualized deviation where lineages exist)
    bg_keys: list[str]
    offset: int = 0


@dataclass
class DirectPertMatrix:
    """Compact direct single-gene perturbation-to-response lookup X[pert_gene, resp_gene]."""

    mat: np.ndarray        # (N_obs_g, N_var_g) float16
    obs_g2r: np.ndarray    # (N_g,) int32 -> row in mat or -1
    var_g2c: np.ndarray    # (N_g,) int32 -> col in mat or -1


@dataclass
class SpeciesStore:
    species: str
    genes: list[str]
    g2i: dict[str, int]
    intr: np.ndarray                      # (N_g, 48) float16 (orthogroup-safe physical/structural/PCA)
    esmc: np.ndarray                      # (N_g, 1152) float16 unit-norm (strictly for pairwise edge geometry)
    esmc_obs: np.ndarray                  # (N_g,) bool
    af_vec: np.ndarray                    # (N_g, 17) float16 standardized
    af_obs: np.ndarray                    # (N_g,) bool
    wing_intr: np.ndarray                 # (N_g, 8) int32
    wing_cov: np.ndarray                  # (N_g, 8) int32
    groups: list[BgGroup]
    n_bgs: int
    bg_to_group: np.ndarray               # (n_bgs, 2) int32 -> (group_idx, local_bg_idx)
    ctx_map: dict[str, int]               # uppercase stripped context key -> global raw bg_idx
    low_bgs: np.ndarray                   # (N_g, 16) int32
    high_bgs: np.ndarray                  # (N_g, 8) int32
    rich_bgs: np.ndarray                  # (N_rich,) int32
    multimodal_bgs: np.ndarray            # (N_mm,) int32
    eigen_val: np.ndarray                 # (N_g, 48, 13) float16 (NaN where unobserved)
    # Full-corpus pairwise edge lookup stores (zero lossy compression)
    slot_vecs: dict[int, np.ndarray]      # slot -> (N_g, R) float16 unit-norm centered vectors
    slot_obs: dict[int, np.ndarray]       # slot -> (N_g,) bool
    slot_corr: dict[int, np.ndarray]      # slot -> (N_g, N_g) float16 exact corr for large-row small-gene matrices
    cliff_mats: dict[str, np.ndarray]     # named (N_g, N_cl) float16 matrices for human cross-modal cliffs
    direct_pert: DirectPertMatrix | None  # direct X[i, j] single-gene perturbation response matrix


def _centered_unit_rows(X: np.ndarray, *, max_dim: int = 1500, drop_top: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N_rows, N_g) matrix into unit-norm (N_g, R) float16 + (N_g,) bool obs mask for exact dot-product corr."""
    n_r, n_g = X.shape
    fin = np.isfinite(X)
    cnt = fin.sum(axis=0)
    obs = cnt >= max(2, min(5, n_r // 4))
    if not obs.any() or n_r < 2:
        return np.zeros((n_g, 1), dtype=np.float16), np.zeros(n_g, dtype=bool)
    # Keep rows with at least 2 finite entries
    row_ok = fin.sum(axis=1) >= 2
    X_use = X[row_ok]
    fin_u = fin[row_ok]
    n_ru = X_use.shape[0]
    if n_ru < 2:
        return np.zeros((n_g, 1), dtype=np.float16), np.zeros(n_g, dtype=bool)
    Xf = np.nan_to_num(X_use.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.where(fin_u, Xf, 0.0).sum(axis=0, keepdims=True) / np.maximum(fin_u.sum(axis=0, keepdims=True), 1)
    Xc = np.where(fin_u, Xf - mu, 0.0)
    if n_ru <= max_dim and drop_top == 0:
        vecs = Xc.T  # (N_g, n_ru)
    else:
        k_use = min(256, min(n_ru, int(obs.sum())) - 1 - drop_top)
        if k_use <= 0:
            return np.zeros((n_g, 1), dtype=np.float16), np.zeros(n_g, dtype=bool)
        rng = np.random.default_rng(42)
        X_sub = Xc[:, obs]
        p_dim = min(k_use + drop_top + 16, min(n_ru, X_sub.shape[1]))
        omega = rng.standard_normal((X_sub.shape[1], p_dim)).astype(np.float32)
        q_mat, _ = np.linalg.qr(X_sub @ omega, mode="reduced")
        q_mat, _ = np.linalg.qr(X_sub @ (X_sub.T @ q_mat), mode="reduced")
        ub, _, _ = np.linalg.svd(q_mat.T @ X_sub, full_matrices=False)
        u_cols = (q_mat @ ub)[:, drop_top : drop_top + k_use]
        vecs = (u_cols.T @ Xc).T  # (N_g, k_use)
    nrm = np.linalg.norm(vecs, axis=1, keepdims=True)
    obs = obs & (nrm[:, 0] > 1e-6)
    vecs_n = np.where(obs[:, None], vecs / np.maximum(nrm, 1e-6), 0.0)
    return np.ascontiguousarray(vecs_n.astype(np.float16)), obs


def _exact_corr_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact full-rank (N_g, N_g) float16 correlation matrix for compact genomes (N_g <= 7000)."""
    n_r = X.shape[0]
    fin = np.isfinite(X)
    cnt = fin.sum(axis=0)
    obs = cnt >= max(2, min(5, n_r // 4))
    Xf = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.where(fin, Xf, 0.0).sum(axis=0, keepdims=True) / np.maximum(cnt[None, :], 1)
    Xc = np.where(fin, Xf - mu, 0.0)
    nrm = np.linalg.norm(Xc, axis=0, keepdims=True)
    obs = obs & (nrm[0] > 1e-6)
    Xn = np.where(obs[None, :], Xc / np.maximum(nrm, 1e-6), 0.0)
    C = np.clip(Xn.T @ Xn, -1.0, 1.0).astype(np.float16)
    return np.ascontiguousarray(C), obs


def _build_direct_pert_matrix(
    X: np.ndarray, obs_genes: list[str | None], var_genes: list[str | None], g2i: dict[str, int], n_g: int
) -> DirectPertMatrix | None:
    """Pack direct perturbation->response matrix X[pert_g, resp_g] into compact float16 indexed by species gene IDs."""
    obs_buckets: dict[int, list[int]] = {}
    for ri, g in enumerate(obs_genes):
        if g is not None:
            gi = g2i.get(str(g))
            if gi is not None:
                obs_buckets.setdefault(gi, []).append(ri)
    var_map: dict[int, int] = {}
    for ci, g in enumerate(var_genes):
        if g is not None:
            gi = g2i.get(str(g))
            if gi is not None and gi not in var_map:
                var_map[gi] = ci
    if not obs_buckets or not var_map:
        return None
    obs_ids = sorted(obs_buckets)
    var_ids = sorted(var_map)
    var_cols = np.array([var_map[gi] for gi in var_ids], dtype=np.int64)
    mat = np.full((len(obs_ids), len(var_ids)), np.nan, dtype=np.float32)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for out_r, gi in enumerate(obs_ids):
            rlist = obs_buckets[gi]
            if len(rlist) == 1:
                mat[out_r] = X[rlist[0], var_cols]
            else:
                mat[out_r] = np.nanmean(X[rlist][:, var_cols], axis=0)
    # Robust global standardization so values sit cleanly on ~[-5, +5]
    fin = np.isfinite(mat)
    if fin.any():
        vals = mat[fin]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        sc = mad if mad > 1e-4 else max(float(np.std(vals)), 1e-4)
        mat = np.where(fin, np.clip((mat - med) / sc, -6.0, 6.0), np.nan)
    obs_g2r = np.full(n_g, -1, dtype=np.int32)
    for out_r, gi in enumerate(obs_ids):
        obs_g2r[gi] = out_r
    var_g2c = np.full(n_g, -1, dtype=np.int32)
    for out_c, gi in enumerate(var_ids):
        var_g2c[gi] = out_c
    return DirectPertMatrix(np.ascontiguousarray(mat.astype(np.float16)), obs_g2r, var_g2c)


def _load_intrinsic_matrix(
    species: str, genes: list[str], g2i: dict[str, int], data_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load orthogroup-safe 48-d intrinsic matrix plus separate unit-norm ESMC & AF arrays for pairwise edge geometry."""
    n_g = len(genes)
    intr = np.zeros((n_g, D_INTR), dtype=np.float32)
    esmc = np.zeros((n_g, D_ESMC), dtype=np.float32)
    esmc_obs = np.zeros(n_g, dtype=bool)
    af_vec = np.zeros((n_g, D_AF), dtype=np.float32)
    af_obs = np.zeros(n_g, dtype=bool)

    esmc_path = data_dir / "features/plm_esmc_600m.parquet"
    if esmc_path.exists():
        df = pl.read_parquet(esmc_path, columns=["species", "gene_id", "mean"]).filter(pl.col("species") == species)
        if len(df):
            g_ids = df["gene_id"].to_list()
            vecs = df["mean"].to_numpy()
            if vecs.ndim == 2 and vecs.shape[1] == D_ESMC:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                valid = norms[:, 0] > 1e-6
                vecs_n = np.where(valid[:, None], vecs / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
                for r, gid in enumerate(g_ids):
                    idx = g2i.get(gid)
                    if idx is not None and valid[r]:
                        esmc[idx] = vecs_n[r]
                        esmc_obs[idx] = True

    af_path = data_dir / "features/structure_af.parquet"
    if af_path.exists():
        df = pl.read_parquet(af_path).filter(pl.col("species") == species)
        af_cols = [c for c in df.columns if c not in ("species", "gene_id", "uniprot")][:D_AF]
        if len(df) and af_cols:
            mat = df.select(af_cols).to_numpy().astype(np.float32)
            for c in range(mat.shape[1]):
                col = mat[:, c]
                fin = np.isfinite(col)
                if fin.sum() > 2:
                    med = float(np.median(col[fin]))
                    mad = float(np.median(np.abs(col[fin] - med))) * 1.4826
                    sc = mad if mad > 1e-4 else max(float(np.std(col[fin])), 1e-4)
                    mat[:, c] = np.where(fin, np.clip((col - med) / sc, -5.0, 5.0), 0.0)
                else:
                    mat[:, c] = 0.0
            for r, gid in enumerate(df["gene_id"].to_list()):
                idx = g2i.get(gid)
                if idx is not None:
                    af_vec[idx, : mat.shape[1]] = mat[r]
                    af_obs[idx] = np.linalg.norm(mat[r]) > 1e-4

    # Layout of orthogroup-safe 48-d intr:
    # [0..16]: AF 17-d, [17..18]: has_esmc/has_af, [19..21]: PaxDB (3), [22..31]: evo rates (10), [32..47]: global ESMC PCA-16
    intr[:, :D_AF] = af_vec
    evo_base = D_AF
    intr[:, evo_base + 0] = esmc_obs.astype(np.float32)
    intr[:, evo_base + 1] = af_obs.astype(np.float32)

    pax_path = data_dir / "features/protein_abundance_paxdb.parquet"
    if pax_path.exists():
        df = pl.read_parquet(pax_path).filter(pl.col("species") == species)
        if len(df):
            lp = df["log10_ppm"].to_numpy().astype(np.float32)
            rp = df["rank_pct"].to_numpy().astype(np.float32)
            fin = np.isfinite(lp)
            mu = float(np.median(lp[fin])) if fin.any() else 0.0
            sd = max(float(np.std(lp[fin])), 1e-3) if fin.any() else 1.0
            for r, gid in enumerate(df["gene_id"].to_list()):
                idx = g2i.get(gid)
                if idx is not None:
                    if np.isfinite(lp[r]):
                        intr[idx, evo_base + 2] = float(np.clip((lp[r] - mu) / sd, -5.0, 5.0))
                        intr[idx, evo_base + 4] = 1.0
                    if np.isfinite(rp[r]):
                        intr[idx, evo_base + 3] = float(rp[r] * 2.0 - 1.0)

    evo_dirs_by_sp = {
        "human": [
            ("evo/loss_human_eukaryota", "loss.npz"),
            ("evo/loss_human_metazoa", "loss.npz"),
            ("evo/loss_human_mammalia", "loss.npz"),
            ("evo/ccle_depmap", "inact.npz"),
            ("evo/ccle_depmap", "homdel_abs.npz"),
            ("evo/tcga_pancan", "del2.npz"),
            ("evo/tcga_pancan", "dmg.npz"),
        ],
        "scer": [
            ("evo/y1000_scer", "absent.npz"),
            ("evo/fungi_scer", "absent.npz"),
            ("evo/loss_scer_eukaryota", "loss.npz"),
            ("evo/loss_scer_fungi", "loss.npz"),
            ("evo/peter2018_scer", "loss.npz"),
        ],
        "spom": [
            ("evo/fungi_spom", "absent.npz"),
            ("evo/loss_spom_fungi", "loss.npz"),
            ("evo/loss_spom_eukaryota", "loss.npz"),
        ],
        "bsub": [
            ("evo/loss_bsub_bacteria", "loss.npz"),
            ("evo/loss_bsub_firmicutes", "loss.npz"),
            ("evo/loss_bsub_bacilli", "loss.npz"),
        ],
        "cele": [("evo/loss_cele_eukaryota", "loss.npz"), ("evo/loss_cele_metazoa", "loss.npz")],
        "dmel": [("evo/loss_dmel_metazoa", "loss.npz")],
        "mmus": [("evo/loss_mmus_mammalia", "loss.npz")],
    }
    for j, (rel_dir, npz_name) in enumerate(evo_dirs_by_sp.get(species, [])[:10]):
        p = data_dir / rel_dir
        fp = p / npz_name
        gp = p / "genes.parquet"
        if not (fp.exists() and gp.exists()):
            continue
        gdf = pl.read_parquet(gp)
        gcol = "gene" if "gene" in gdf.columns else gdf.columns[0]
        M = sp.load_npz(fp)
        rate = np.asarray((M > 0).mean(axis=0)).ravel().astype(np.float32)
        if rate.size:
            mu, sd = float(np.mean(rate)), max(float(np.std(rate)), 1e-4)
            z = np.clip((rate - mu) / sd, -5.0, 5.0)
            for c_idx, gname in enumerate(gdf[gcol].to_list()):
                gi = g2i.get(str(gname))
                if gi is not None and c_idx < len(z):
                    intr[gi, evo_base + 5 + j] = float(z[c_idx])

    # Unsupervised low-rank global PCA-16 of ESMC (broad biochemical fold class without 1152-d gene-ID memorization)
    if int(esmc_obs.sum()) > D_ESMC_PCA + 4:
        E_sub = esmc[esmc_obs]
        mu_e = E_sub.mean(axis=0, keepdims=True)
        Ec = E_sub - mu_e
        # Exact covariance eigendecomposition on 1152x1152 (< 0.1s)
        cov = (Ec.T @ Ec) / float(len(Ec))
        _, evecs = np.linalg.eigh(cov)
        basis = evecs[:, -D_ESMC_PCA:][:, ::-1]
        proj = Ec @ basis
        sd_p = np.maximum(proj.std(axis=0, keepdims=True), 1e-4)
        intr[esmc_obs, D_AF + D_EVO :] = np.clip(proj / sd_p, -5.0, 5.0)

    return (
        intr.astype(np.float16),
        np.ascontiguousarray(esmc.astype(np.float16)),
        esmc_obs,
        np.ascontiguousarray(af_vec.astype(np.float16)),
        af_obs,
    )


def _align_perturbation_rows_to_genes(
    X: np.ndarray, obs_genes: list[str | None], g2i: dict[str, int], n_g: int
) -> np.ndarray:
    """Aggregate perturbation-side profiles (rows=perturbed genes, cols=measured readouts) into (N_readouts, N_g)."""
    buckets: dict[int, list[int]] = {}
    for ri, g in enumerate(obs_genes):
        if g is None:
            continue
        gi = g2i.get(str(g))
        if gi is not None:
            buckets.setdefault(gi, []).append(ri)
    out = np.full((X.shape[1], n_g), np.nan, dtype=np.float32)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for gi, rlist in buckets.items():
            if len(rlist) == 1:
                out[:, gi] = X[rlist[0]]
            else:
                out[:, gi] = np.nanmean(X[rlist], axis=0)
    return out


def _align_matrix_to_genes(X: np.ndarray, src_genes: list[str], g2i: dict[str, int], n_g: int) -> np.ndarray:
    out = np.full((X.shape[0], n_g), np.nan, dtype=np.float32)
    src_idx, dst_idx = [], []
    seen: set[int] = set()
    for si, g in enumerate(src_genes):
        di = g2i.get(str(g))
        if di is not None and di not in seen:
            seen.add(di)
            src_idx.append(si)
            dst_idx.append(di)
    if src_idx:
        out[:, np.array(dst_idx, dtype=np.int64)] = X[:, np.array(src_idx, dtype=np.int64)]
    return out


def _build_human_groups(
    genes: list[str], g2i: dict[str, int], data_dir: Path
) -> tuple[
    list[BgGroup],
    dict[str, int],
    np.ndarray,
    np.ndarray,
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[str, np.ndarray],
    DirectPertMatrix | None,
]:
    """Build lineage-residualized human living cell-line block + shared 48-mode multi-omic eigen-backgrounds."""
    n_g = len(genes)
    ctx_map: dict[str, int] = {}

    dm_obs = pl.read_parquet(data_dir / "outcomes/depmap_26q1/obs.parquet")
    dm_var = pl.read_parquet(data_dir / "outcomes/depmap_26q1/var.parquet")
    dm_achs = dm_obs["ModelID"].to_list()
    id2lin = dict(zip(dm_achs, dm_obs["OncotreeLineage"].to_list()))

    x0 = np.load(data_dir / "x0_human.npz", allow_pickle=True)
    x0_achs = [str(s) for s in x0["ids"]]

    ach_set = sorted(set(dm_achs) | set(x0_achs))
    ach2r = {a: i for i, a in enumerate(ach_set)}
    n_cl = len(ach_set)
    lins = np.array([str(id2lin.get(a, "UNK")) for a in ach_set])

    for mid, stripped, cname in dm_obs.select("ModelID", "StrippedCellLineName", "CellLineName").iter_rows():
        r = ach2r.get(str(mid))
        if r is None:
            continue
        for k in filter(None, [str(mid).upper(), str(stripped or "").upper(), _clean_ctx_key(cname)]):
            ctx_map[k] = r

    sidm2ach: dict[str, str] = {}
    ccle2ach: dict[str, str] = {}
    name2ach: dict[str, str] = {k: ach_set[v] for k, v in ctx_map.items()}
    omics_dir = data_dir / "omics_human"
    cmp_path = omics_dir / "CMP_model_list.csv"
    if cmp_path.exists():
        cmp = pl.read_csv(cmp_path, ignore_errors=True)
        for sidm, broad, ccle, mname in cmp.select("model_id", "BROAD_ID", "CCLE_ID", "model_name").iter_rows():
            if broad and str(broad) in ach2r:
                if sidm:
                    sidm2ach[str(sidm)] = str(broad)
                if ccle:
                    ccle2ach[str(ccle).upper()] = str(broad)
                if mname:
                    name2ach.setdefault(_clean_ctx_key(mname), str(broad))
    met_path = omics_dir / "CCLE_metabolomics.csv"
    if met_path.exists():
        met_df = pl.read_csv(met_path, ignore_errors=True).filter(pl.col("DepMap_ID").is_not_null())
        for cid, ach in met_df.select("CCLE_ID", "DepMap_ID").iter_rows():
            if cid and ach and str(ach) in ach2r:
                ccle2ach[str(cid).upper()] = str(ach)

    cl_slots = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    cl_val = np.full((n_cl, n_g, len(cl_slots)), np.nan, dtype=np.float16)
    cl_dev = np.full((n_cl, n_g, len(cl_slots)), np.nan, dtype=np.float16)

    def _place_slot(slot_pos: int, row_achs: list[str], src_genes: list[str], mat: np.ndarray, *, binary: bool = False) -> None:
        rows_src, rows_dst = [], []
        seen_r: set[int] = set()
        for i, a in enumerate(row_achs):
            r = ach2r.get(a)
            if r is not None and r not in seen_r:
                seen_r.add(r)
                rows_src.append(i)
                rows_dst.append(r)
        if not rows_src:
            return
        sub = mat[np.array(rows_src, dtype=np.int64)]
        aligned = _align_matrix_to_genes(sub, src_genes, g2i, n_g)
        vs, dm = _robust_std_and_dev(aligned, binary=binary)
        dst_arr = np.array(rows_dst, dtype=np.int64)
        # Keep un-residualized val_std for exact target context c*; lineage-residualize dev_med for cliff comparisons.
        dm_lin = _lineage_residualize(dm.astype(np.float32), lins[dst_arr]) if not binary else dm.astype(np.float32)
        cl_val[dst_arr, :, slot_pos] = vs
        cl_dev[dst_arr, :, slot_pos] = np.clip(dm_lin, -6.0, 6.0).astype(np.float16)

    _place_slot(0, x0_achs, [str(s) for s in x0["expression_genes"]], x0["expression_values"].astype(np.float32))
    _place_slot(3, x0_achs, [str(s) for s in x0["copy_number_genes"]], x0["copy_number_values"].astype(np.float32))

    pro_path = omics_dir / "ProCan_protein_8498.txt"
    if pro_path.exists():
        up2gene: dict[str, str] = {}
        idm = pl.read_parquet(data_dir / "features/id_map.parquet").filter(pl.col("species") == "human")
        for g, term in idm.select("gene_id", "term").iter_rows():
            if term.startswith(("uniprot_entry:", "uniprot:")):
                up2gene[term.split(":", 1)[1].upper()] = g
        with pro_path.open("rt") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            p_genes, keep_c, seen = [], [], set()
            for idx, col in enumerate(hdr[1:], 1):
                pts = col.split(";")
                g = up2gene.get(pts[1].strip().upper() if len(pts) > 1 else "") or up2gene.get(pts[0].strip().upper())
                if g and g in g2i and g not in seen:
                    seen.add(g)
                    p_genes.append(g)
                    keep_c.append(idx)
            ach_rows: dict[str, list[np.ndarray]] = {}
            for line in fh:
                pts = line.rstrip("\n").split("\t")
                p0 = pts[0].split(";")
                cname = p0[1] if len(p0) > 1 else ""
                ach = sidm2ach.get(p0[0].strip()) or name2ach.get(_clean_ctx_key(cname))
                if not ach or ach not in ach2r:
                    continue
                row = np.full(len(keep_c), np.nan, dtype=np.float32)
                for j, sj in enumerate(keep_c):
                    if sj < len(pts) and pts[sj]:
                        try:
                            row[j] = float(pts[sj])
                        except ValueError:
                            pass
                ach_rows.setdefault(ach, []).append(row)
        if ach_rows:
            p_achs = sorted(ach_rows)
            M_pro = np.empty((len(p_achs), len(p_genes)), dtype=np.float32)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                for i, a in enumerate(p_achs):
                    M_pro[i] = ach_rows[a][0] if len(ach_rows[a]) == 1 else np.nanmean(np.vstack(ach_rows[a]), axis=0)
            _place_slot(1, p_achs, p_genes, M_pro)

    gygi_path = omics_dir / "Gygi_protein_quant.csv.gz"
    if gygi_path.exists():
        with gzip.open(gygi_path, "rt") as fh:
            rdr = csv.reader(fh)
            hdr = next(rdr)
            g_col = hdr.index("Gene_Symbol")
            samp_cols = [(i, c.split("_TenPx")[0].upper()) for i, c in enumerate(hdr) if "_TenPx" in c]
            s_idx, s_achs = [], []
            seen_a: set[str] = set()
            for ci, cid in samp_cols:
                ach = ccle2ach.get(cid) or name2ach.get(_clean_ctx_key(cid.split("_")[0]))
                if ach and ach in ach2r and ach not in seen_a:
                    seen_a.add(ach)
                    s_idx.append(ci)
                    s_achs.append(ach)
            if s_idx:
                gene_acc: dict[str, list[np.ndarray]] = {}
                for row in rdr:
                    if len(row) <= g_col:
                        continue
                    g = row[g_col].strip()
                    if g not in g2i:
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
                    g_list = sorted(gene_acc)
                    M_gygi = np.empty((len(s_achs), len(g_list)), dtype=np.float32)
                    with warnings.catch_warnings(), np.errstate(all="ignore"):
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for j, g in enumerate(g_list):
                            M_gygi[:, j] = gene_acc[g][0] if len(gene_acc[g]) == 1 else np.nanmean(np.vstack(gene_acc[g]), axis=0)
                    _place_slot(2, s_achs, g_list, M_gygi)

    ccle_dir = data_dir / "evo/ccle_depmap"
    if (ccle_dir / "inact.npz").exists():
        cu = pl.read_parquet(ccle_dir / "units.parquet")["unit"].to_list()
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        _place_slot(4, [str(u) for u in cu], [str(g) for g in cg], sp.load_npz(ccle_dir / "inact.npz").toarray().astype(np.float32), binary=True)
    if (ccle_dir / "homdel_abs.npz").exists():
        cu = pl.read_parquet(ccle_dir / "units.parquet")["unit"].to_list()
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        _place_slot(5, [str(u) for u in cu], [str(g) for g in cg], sp.load_npz(ccle_dir / "homdel_abs.npz").toarray().astype(np.float32), binary=True)

    rrbs_path = omics_dir / "CCLE_RRBS_TSS1kb.txt.gz"
    if rrbs_path.exists():
        with gzip.open(rrbs_path, "rt") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            r_idx, r_achs = [], []
            seen_r: set[str] = set()
            for ci, cid in enumerate(hdr[3:], 3):
                c_up = cid.strip().upper()
                ach = ccle2ach.get(c_up) or name2ach.get(_clean_ctx_key(c_up.split("_")[0]))
                if ach and ach in ach2r and ach not in seen_r:
                    seen_r.add(ach)
                    r_idx.append(ci)
                    r_achs.append(ach)
            if r_idx:
                g_rows: dict[str, np.ndarray] = {}
                for line in fh:
                    pts = line.rstrip("\n").split("\t")
                    g = pts[0].split("_")[0]
                    if g not in g2i or g in g_rows:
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
                    g_rows[g] = vec
                if g_rows:
                    g_list = sorted(g_rows)
                    _place_slot(6, r_achs, g_list, np.stack([g_rows[g] for g in g_list], axis=1))

    _place_slot(7, dm_achs, dm_var["gene"].to_list(), np.load(data_dir / "outcomes/depmap_26q1/X.npy").astype(np.float32))
    obs24 = pl.read_parquet(data_dir / "outcomes/depmap_24q4/obs.parquet")
    var24 = pl.read_parquet(data_dir / "outcomes/depmap_24q4/var.parquet")
    _place_slot(8, obs24["ModelID"].to_list(), var24["gene"].to_list(), -np.load(data_dir / "outcomes/depmap_24q4/layer_dependency.npy").astype(np.float32))
    obsp = pl.read_parquet(data_dir / "outcomes/projectscore/obs.parquet")
    varp = pl.read_parquet(data_dir / "outcomes/projectscore/var.parquet")
    _place_slot(9, obsp["ModelID"].to_list(), varp["gene"].to_list(), np.load(data_dir / "outcomes/projectscore/X.npy").astype(np.float32))
    obsd = pl.read_parquet(data_dir / "outcomes/demeter2/obs.parquet")
    vard = pl.read_parquet(data_dir / "outcomes/demeter2/var.parquet")
    _place_slot(10, obsd["ModelID"].to_list(), vard["gene"].to_list(), np.load(data_dir / "outcomes/demeter2/X.npy").astype(np.float32))

    # --- Disjoint 48-mode eigen-backgrounds (used during cache build for co-essential wing neighbor indexing) ---
    n_eig_build = 48
    n_cl_eig = 30
    E_lin = np.nan_to_num(cl_dev[:, :, 0].astype(np.float32), nan=0.0)
    D_lin = np.nan_to_num(cl_dev[:, :, 7].astype(np.float32), nan=0.0)
    g_ok = (np.isfinite(cl_dev[:, :, 0]).sum(0) > 200) & (np.isfinite(cl_dev[:, :, 7]).sum(0) > 200)
    M_joint = np.concatenate([E_lin[:, g_ok], D_lin[:, g_ok]], axis=1)
    _, evecs = np.linalg.eigh(M_joint @ M_joint.T)
    drop_pc = 5
    U_cl = evecs[:, -(n_cl_eig + drop_pc) : -drop_pc][:, ::-1]  # (n_cl, 30) orthonormal

    eigen_val = np.full((n_eig_build, n_g, N_SLOTS), np.nan, dtype=np.float16)
    for si in range(len(cl_slots)):
        arr = cl_dev[:, :, si].astype(np.float32)
        obs_g = np.isfinite(arr).sum(axis=0) >= 10
        if not obs_g.any():
            continue
        af = np.nan_to_num(arr, nan=0.0)
        proj = U_cl.T @ af  # (30, n_g)
        norms = np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-6)
        proj_n = np.clip(proj * (np.sqrt(float(n_cl_eig)) / norms), -6.0, 6.0)
        eigen_val[:n_cl_eig, obs_g, si] = proj_n[:, obs_g].astype(np.float16)

    # --- Full-corpus pairwise edge lookup stores (zero lossy compression, exact 1,216-line inner products) ---
    slot_vecs: dict[int, np.ndarray] = {}
    slot_obs: dict[int, np.ndarray] = {}
    slot_corr: dict[int, np.ndarray] = {}
    for si, sid in enumerate(cl_slots):
        v_s, o_s = _centered_unit_rows(cl_dev[:, :, si].astype(np.float32), max_dim=1500)
        slot_vecs[sid] = v_s
        slot_obs[sid] = o_s

    # Precompute compact aligned (N_g, N_cl) matrices for exact cross-modal physical capacity cliffs (all 1,216 lines)
    def _aligned_norm_t(slot_pos: int) -> np.ndarray:
        arr = np.nan_to_num(cl_dev[:, :, slot_pos].astype(np.float32), nan=0.0)
        nrm = np.maximum(np.linalg.norm(arr, axis=0, keepdims=True), 1e-6)
        return np.ascontiguousarray((arr / nrm).T.astype(np.float16))  # (N_g, n_cl)

    def _aligned_tail_t(slot_pos: int, *, upper: bool = False) -> np.ndarray:
        arr = np.nan_to_num(cl_dev[:, :, slot_pos].astype(np.float32), nan=0.0)
        w = np.maximum(arr - 1.0, 0.0) if upper else np.maximum(-arr - 1.0, 0.0)
        cnt = np.maximum(w.sum(axis=0, keepdims=True), 1.0)
        return np.ascontiguousarray((w / cnt).T.astype(np.float16))  # (N_g, n_cl)

    inact_bin = (
        np.where(np.isfinite(cl_val[:, :, 4]) & (cl_val[:, :, 4] > 0.5), 1.0, 0.0)
        + np.where(np.isfinite(cl_val[:, :, 5]) & (cl_val[:, :, 5] > 0.5), 1.0, 0.0)
    ).clip(0.0, 1.0).astype(np.float32)
    inact_w = inact_bin / np.maximum(inact_bin.sum(axis=0, keepdims=True), 1.0)

    cliff_mats: dict[str, np.ndarray] = {
        "mrna_n": _aligned_norm_t(0),
        "mrna_lo": _aligned_tail_t(0, upper=False),
        "mrna_hi": _aligned_tail_t(0, upper=True),
        "pro_n": _aligned_norm_t(1),
        "pro_lo": _aligned_tail_t(1, upper=False),
        "cn_n": _aligned_norm_t(3),
        "cn_lo": _aligned_tail_t(3, upper=False),
        "inact_w": np.ascontiguousarray(inact_w.T.astype(np.float16)),
        "dep26_n": _aligned_norm_t(7),
        "dep26_d": np.ascontiguousarray(np.nan_to_num(cl_dev[:, :, 7].astype(np.float32), nan=0.0).T.astype(np.float16)),
        "proj_n": _aligned_norm_t(9),
        "dem_n": _aligned_norm_t(10),
        "dem_d": np.ascontiguousarray(np.nan_to_num(cl_dev[:, :, 10].astype(np.float32), nan=0.0).T.astype(np.float16)),
    }

    # [30:38]: Replogle K562 GWPS perturbation-side recoil (11,258 knocked-down genes -> slot 11)
    # [38:42]: Replogle K562 GWPS measured-gene transcriptional response (8,248 measured genes -> slot 0)
    direct_pert: DirectPertMatrix | None = None
    rep_dir = data_dir / "outcomes/replogle2022_k562_gwps"
    if (rep_dir / "X.npy").exists():
        Xr = np.load(rep_dir / "X.npy").astype(np.float32)
        obs_r = pl.read_parquet(rep_dir / "obs.parquet")
        vr = pl.read_parquet(rep_dir / "var.parquet")["gene"].to_list()
        if "gene_a" in obs_r.columns:
            obs_g = obs_r["gene_a"].to_list()
            al_pert = _align_perturbation_rows_to_genes(Xr, obs_g, g2i, n_g)
            ev_rp, _ = _eigen_project_matrix(al_pert, 8, drop_top=2)
            eigen_val[30:38, :, 11] = ev_rp
            v_rp, o_rp = _centered_unit_rows(al_pert, max_dim=1500, drop_top=2)
            slot_vecs[11] = v_rp
            slot_obs[11] = o_rp
            direct_pert = _build_direct_pert_matrix(Xr, obs_g, vr, g2i, n_g)
        al_resp = _align_matrix_to_genes(Xr, vr, g2i, n_g)
        ev_rr, _ = _eigen_project_matrix(al_resp, 4, drop_top=2)
        eigen_val[38:42, :, 0] = ev_rr

    # [42:48]: Human eukaryota phylogenetic loss (736 branches -> slot 12)
    evo_dir = data_dir / "evo/loss_human_eukaryota"
    if (evo_dir / "loss.npz").exists():
        M_ev = sp.load_npz(evo_dir / "loss.npz").toarray().astype(np.float32)
        eg = pl.read_parquet(evo_dir / "genes.parquet")["gene"].to_list()
        al_e = _align_matrix_to_genes(M_ev, [str(g) for g in eg], g2i, n_g)
        ev_e, _ = _eigen_project_matrix(al_e, 6, drop_top=1)
        eigen_val[42:48, :, 12] = ev_e
        v_ev, o_ev = _centered_unit_rows(al_e, max_dim=1500)
        slot_vecs[12] = v_ev
        slot_obs[12] = o_ev

    groups = [BgGroup("human_cell_lines", cl_slots, cl_val, cl_dev, ach_set)]
    cov_src = np.concatenate(
        [
            np.nan_to_num(eigen_val[:n_cl_eig, :, 7].astype(np.float32), nan=0.0).T,
            0.5 * np.nan_to_num(eigen_val[:n_cl_eig, :, 0].astype(np.float32), nan=0.0).T,
            0.7 * np.nan_to_num(eigen_val[30:38, :, 11].astype(np.float32), nan=0.0).T,
        ],
        axis=1,
    )
    return (
        groups,
        ctx_map,
        cov_src,
        np.ascontiguousarray(eigen_val.transpose(1, 0, 2)),
        slot_vecs,
        slot_obs,
        slot_corr,
        cliff_mats,
        direct_pert,
    )


def _build_nonhuman_groups(
    species: str, genes: list[str], g2i: dict[str, int], data_dir: Path
) -> tuple[
    list[BgGroup],
    dict[str, int],
    np.ndarray,
    np.ndarray,
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[str, np.ndarray],
    DirectPertMatrix | None,
]:
    """Build raw background groups, disjoint eigen-bgs, and exact full-corpus pairwise stores."""
    n_g = len(genes)
    groups: list[BgGroup] = []
    ctx_map: dict[str, int] = {}
    cov_parts: list[np.ndarray] = []
    n_eig_build = 48
    eigen_val = np.full((n_eig_build, n_g, N_SLOTS), np.nan, dtype=np.float16)
    slot_vecs: dict[int, np.ndarray] = {}
    slot_obs: dict[int, np.ndarray] = {}
    slot_corr: dict[int, np.ndarray] = {}
    cliff_mats: dict[str, np.ndarray] = {}
    direct_pert: DirectPertMatrix | None = None

    def _register_pair_slot(sid: int, mat: np.ndarray) -> None:
        if mat.shape[0] > 1500 and n_g <= 7000:
            c_mat, o_s = _exact_corr_matrix(mat)
            slot_corr[sid] = c_mat
            slot_obs[sid] = o_s
        else:
            v_s, o_s = _centered_unit_rows(mat, max_dim=1500)
            slot_vecs[sid] = v_s
            slot_obs[sid] = o_s

    def _add_outcome_full(
        name: str,
        rel_dir: str,
        slot: int,
        eig_slice: slice | None,
        *,
        pert_eig_slice: slice | None = None,
        pert_slot: int = 11,
        build_direct: bool = False,
        max_raw_rows: int = 256,
        ctx_col: str | None = None,
        drop_top: int = 1,
    ) -> None:
        nonlocal direct_pert
        p = data_dir / "outcomes" / rel_dir
        if not (p / "X.npy").exists():
            return
        X_full = np.load(p / "X.npy").astype(np.float32)
        var = pl.read_parquet(p / "var.parquet")["gene"].to_list()
        obs = pl.read_parquet(p / "obs.parquet")
        al_full = _align_matrix_to_genes(X_full, [str(g) for g in var], g2i, n_g)
        _register_pair_slot(slot, al_full)

        # Compress measured-gene side (columns=var) into disjoint eigen_val[eig_slice, :, slot]
        if eig_slice is not None:
            k_sl = (eig_slice.stop or n_eig_build) - (eig_slice.start or 0)
            ev, _ = _eigen_project_matrix(al_full, k_sl, drop_top=drop_top)
            eigen_val[eig_slice, :, slot] = ev
            cov_parts.append(np.nan_to_num(ev.astype(np.float32), nan=0.0).T)

        # Compress perturbation-recoil side (rows=obs["gene_a"]) into disjoint eigen_val[pert_eig_slice, :, pert_slot]
        if pert_eig_slice is not None and "gene_a" in obs.columns:
            obs_g = obs["gene_a"].to_list()
            k_p = (pert_eig_slice.stop or n_eig_build) - (pert_eig_slice.start or 0)
            al_pert = _align_perturbation_rows_to_genes(X_full, obs_g, g2i, n_g)
            _register_pair_slot(pert_slot, al_pert)
            ev_p, _ = _eigen_project_matrix(al_pert, k_p, drop_top=drop_top)
            eigen_val[pert_eig_slice, :, pert_slot] = ev_p
            cov_parts.append(np.nan_to_num(ev_p.astype(np.float32), nan=0.0).T)
            if build_direct and direct_pert is None:
                direct_pert = _build_direct_pert_matrix(X_full, obs_g, var, g2i, n_g)

        # Keep top raw rows for cliff-edge / target context matching
        n_r = al_full.shape[0]
        if n_r > max_raw_rows:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                sc = np.nanvar(al_full, axis=1) * np.isfinite(al_full).mean(axis=1)
            sc = np.nan_to_num(sc, nan=-1.0)
            keep = np.sort(np.argpartition(sc, -max_raw_rows)[-max_raw_rows:])
        else:
            keep = np.arange(n_r, dtype=np.int64)
        vs, dm = _robust_std_and_dev(al_full[keep])
        names = [str(obs[ctx_col][int(i)]) for i in keep] if (ctx_col and ctx_col in obs.columns) else [f"{name}:{int(i)}" for i in keep]
        offset = sum(g.val_std.shape[0] for g in groups)
        if ctx_col:
            for li, nm in enumerate(names):
                k = _clean_ctx_key(nm)
                if k and k not in ctx_map:
                    ctx_map[k] = offset + li
        groups.append(BgGroup(name, (slot,), vs[:, :, None], dm[:, :, None], names))

    def _add_evo_full(name: str, rel_dir: str, npz_file: str, eig_slice: slice | None, max_raw_rows: int = 256) -> None:
        p = data_dir / "evo" / rel_dir
        fp = p / npz_file
        if not fp.exists():
            return
        M = sp.load_npz(fp).toarray().astype(np.float32)
        eg = pl.read_parquet(p / "genes.parquet")
        gcol = "gene" if "gene" in eg.columns else eg.columns[0]
        al_full = _align_matrix_to_genes(M, [str(g) for g in eg[gcol].to_list()], g2i, n_g)
        if 12 not in slot_vecs and 12 not in slot_corr:
            _register_pair_slot(12, al_full)

        if eig_slice is not None:
            k_sl = (eig_slice.stop or n_eig_build) - (eig_slice.start or 0)
            ev, _ = _eigen_project_matrix(al_full, k_sl, drop_top=1)
            eigen_val[eig_slice, :, 12] = ev
            cov_parts.append(0.5 * np.nan_to_num(ev.astype(np.float32), nan=0.0).T)

        cnts = (M > 0).sum(axis=1)
        keep = np.flatnonzero((cnts >= 10) & (cnts <= int(0.85 * M.shape[1])))
        if len(keep) > max_raw_rows:
            keep = keep[np.linspace(0, len(keep) - 1, max_raw_rows, dtype=np.int64)]
        if len(keep):
            vs, dm = _robust_std_and_dev(al_full[keep], binary=True)
            groups.append(BgGroup(name, (12,), vs[:, :, None], dm[:, :, None], [f"{name}:{int(i)}" for i in keep]))

    if species == "scer":
        _add_outcome_full("scer_yp_haphom", "yeastphenome_haphom", slot=7, eig_slice=slice(0, 14), max_raw_rows=256)
        _add_outcome_full("scer_yp_het", "yeastphenome_het", slot=10, eig_slice=slice(14, 24), max_raw_rows=192)
        _add_outcome_full("scer_hillenmeyer", "hillenmeyer2008_chemgen", slot=8, eig_slice=slice(24, 30), max_raw_rows=128)
        _add_outcome_full(
            "scer_kemmeren", "kemmeren2014_deleteome", slot=0, eig_slice=slice(36, 40),
            pert_eig_slice=slice(30, 36), pert_slot=11, build_direct=True, max_raw_rows=192,
        )
        _add_evo_full("scer_y1000", "y1000_scer", "absent.npz", eig_slice=slice(40, 48), max_raw_rows=192)
    elif species == "spom":
        _add_outcome_full("spom_rodriguezlopez", "rodriguezlopez2023_phenomics", slot=7, eig_slice=slice(0, 12), max_raw_rows=131, ctx_col="condition")
        _add_outcome_full(
            "spom_proteome", "oeztuerk2022_pombe_proteome", slot=1, eig_slice=slice(26, 34),
            pert_eig_slice=slice(12, 26), pert_slot=11, build_direct=True, max_raw_rows=256,
        )
        _add_outcome_full("spom_kinase_del", "spom_kinase_deletions_nitrogen", slot=8, eig_slice=slice(34, 40), max_raw_rows=148)
        _add_evo_full("spom_fungi", "fungi_spom", "absent.npz", eig_slice=slice(40, 48), max_raw_rows=256)
    elif species == "bsub":
        ko_p = data_dir / "outcomes/bsub_iyo844/ko.parquet"
        if ko_p.exists():
            df = pl.read_parquet(ko_p)
            media = sorted(df["medium"].unique().to_list())
            m2r = {m: i for i, m in enumerate(media)}
            mat = np.full((len(media), n_g), np.nan, dtype=np.float32)
            for g, med, gr, wt in df.select("gene", "medium", "growth", "wt_growth").iter_rows():
                gi = g2i.get(str(g))
                if gi is not None and med in m2r and wt and wt > 0:
                    mat[m2r[med], gi] = float(gr) / float(wt)
            _register_pair_slot(7, mat)
            ev_b, _ = _eigen_project_matrix(mat, 8, drop_top=1)
            eigen_val[40:48, :, 7] = ev_b
            cov_parts.append(np.nan_to_num(ev_b.astype(np.float32), nan=0.0).T)
            vs, dm = _robust_std_and_dev(mat)
            groups.append(BgGroup("bsub_gem", (7,), vs[:, :, None], dm[:, :, None], [str(m) for m in media]))
        _add_evo_full("bsub_bacteria", "loss_bsub_bacteria", "loss.npz", eig_slice=slice(0, 24), max_raw_rows=256)
        _add_evo_full("bsub_bacilli", "loss_bsub_bacilli", "loss.npz", eig_slice=slice(24, 40), max_raw_rows=192)
    elif species == "cele":
        _add_evo_full("cele_metazoa", "loss_cele_metazoa", "loss.npz", eig_slice=slice(0, 48), max_raw_rows=256)
    elif species == "dmel":
        _add_outcome_full("dmel_orcs", "orcs_fly", slot=7, eig_slice=slice(0, 16), max_raw_rows=64)
        _add_evo_full("dmel_metazoa", "loss_dmel_metazoa", "loss.npz", eig_slice=slice(16, 48), max_raw_rows=256)
    elif species == "mmus":
        _add_outcome_full(
            "mmus_creeds", "creeds_mouse", slot=0, eig_slice=slice(12, 24),
            pert_eig_slice=slice(0, 12), pert_slot=11, build_direct=True, max_raw_rows=256,
        )
        _add_evo_full("mmus_mammalia", "loss_mmus_mammalia", "loss.npz", eig_slice=slice(24, 48), max_raw_rows=256)

    cov_src = np.concatenate(cov_parts, axis=1) if cov_parts else np.zeros((n_g, 1), dtype=np.float32)
    return (
        groups,
        ctx_map,
        cov_src,
        np.ascontiguousarray(eigen_val.transpose(1, 0, 2)),
        slot_vecs,
        slot_obs,
        slot_corr,
        cliff_mats,
        direct_pert,
    )


def _compute_cliff_bg_indices(groups: list[BgGroup], n_g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-gene lowest-state and highest-state backgrounds plus global rich/multimodal sets."""
    total_bgs = sum(g.val_std.shape[0] for g in groups)
    low_bgs = np.full((n_g, 16), -1, dtype=np.int32)
    high_bgs = np.full((n_g, 8), -1, dtype=np.int32)
    if total_bgs == 0:
        return low_bgs, high_bgs, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    state_score = np.full((total_bgs, n_g), np.nan, dtype=np.float32)
    bg_obs_density = np.zeros(total_bgs, dtype=np.float32)
    mm_mask = np.zeros(total_bgs, dtype=bool)

    offset = 0
    for grp in groups:
        nb = grp.val_std.shape[0]
        sl = slice(offset, offset + nb)
        fin_any = np.isfinite(grp.dev_med)
        bg_obs_density[sl] = fin_any.mean(axis=(1, 2))
        if len(grp.slots) >= 2:
            mm_mask[sl] = True

        base_pos = [i for i, s in enumerate(grp.slots) if s in BASELINE_SLOTS]
        use_pos = base_pos if base_pos else list(range(len(grp.slots)))
        acc = np.zeros((nb, n_g), dtype=np.float32)
        cnt = np.zeros((nb, n_g), dtype=np.float32)
        for pi in use_pos:
            sid = grp.slots[pi]
            arr = grp.dev_med[:, :, pi].astype(np.float32)
            f = np.isfinite(arr)
            sign = -1.5 if sid in (4, 5, 12) else 1.0
            acc += np.where(f, sign * arr, 0.0)
            cnt += f.astype(np.float32)
        state_score[sl] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
        offset += nb

    use_bg_mask = mm_mask if int(mm_mask.sum()) >= 32 else np.ones(total_bgs, dtype=bool)
    state_score[~use_bg_mask, :] = np.nan

    for s in range(0, n_g, 2048):
        e = min(s + 2048, n_g)
        block = state_score[:, s:e]
        lo_in = np.where(np.isfinite(block), block, 1e6)
        k_lo = min(16, total_bgs)
        idx_lo = np.argpartition(lo_in, k_lo - 1, axis=0)[:k_lo, :]
        val_lo = np.take_along_axis(lo_in, idx_lo, axis=0)
        ord_lo = np.argsort(val_lo, axis=0)
        top_lo = np.take_along_axis(idx_lo, ord_lo, axis=0)
        top_vlo = np.take_along_axis(val_lo, ord_lo, axis=0)
        low_bgs[s:e, :k_lo] = np.where(top_vlo < 1e5, top_lo, -1).T

        hi_in = np.where(np.isfinite(block), block, -1e6)
        k_hi = min(8, total_bgs)
        idx_hi = np.argpartition(hi_in, total_bgs - k_hi, axis=0)[-k_hi:, :]
        val_hi = np.take_along_axis(hi_in, idx_hi, axis=0)
        ord_hi = np.argsort(-val_hi, axis=0)
        top_hi = np.take_along_axis(idx_hi, ord_hi, axis=0)
        top_vhi = np.take_along_axis(val_hi, ord_hi, axis=0)
        high_bgs[s:e, :k_hi] = np.where(top_vhi > -1e5, top_hi, -1).T

    rich_bgs = np.argsort(-bg_obs_density).astype(np.int32)
    multimodal_bgs = np.flatnonzero(mm_mask).astype(np.int32)
    return low_bgs, high_bgs, rich_bgs, multimodal_bgs


def _build_or_load_species(species: str, data_dir: Path, cache_dir: Path, rebuild: bool = False) -> SpeciesStore:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"species_{species}_{CACHE_VERSION}.pt"
    if cpath.exists() and not rebuild:
        blob = torch.load(cpath, map_location="cpu", weights_only=False)
        groups = [
            BgGroup(g["name"], tuple(g["slots"]), g["val_std"], g["dev_med"], g["bg_keys"], g["offset"])
            for g in blob["groups"]
        ]
        dp_blob = blob.get("direct_pert")
        dp = DirectPertMatrix(dp_blob["mat"], dp_blob["obs_g2r"], dp_blob["var_g2c"]) if dp_blob is not None else None
        return SpeciesStore(
            species=species,
            genes=blob["genes"],
            g2i={g: i for i, g in enumerate(blob["genes"])},
            intr=blob["intr"],
            esmc=blob["esmc"],
            esmc_obs=blob["esmc_obs"],
            af_vec=blob["af_vec"],
            af_obs=blob["af_obs"],
            wing_intr=blob["wing_intr"],
            wing_cov=blob["wing_cov"],
            groups=groups,
            n_bgs=blob["n_bgs"],
            bg_to_group=blob["bg_to_group"],
            ctx_map=blob["ctx_map"],
            low_bgs=blob["low_bgs"],
            high_bgs=blob["high_bgs"],
            rich_bgs=blob["rich_bgs"],
            multimodal_bgs=blob["multimodal_bgs"],
            eigen_val=blob["eigen_val"],
            slot_vecs=blob["slot_vecs"],
            slot_obs=blob["slot_obs"],
            slot_corr=blob["slot_corr"],
            cliff_mats=blob["cliff_mats"],
            direct_pert=dp,
        )

    genes = _canonical_species_genes(species, data_dir)
    g2i = {g: i for i, g in enumerate(genes)}
    intr, esmc, esmc_obs, af_vec, af_obs = _load_intrinsic_matrix(species, genes, g2i, data_dir)
    if species == "human":
        groups, ctx_map, cov_src, eigen_val, slot_vecs, slot_obs, slot_corr, cliff_mats, direct_pert = (
            _build_human_groups(genes, g2i, data_dir)
        )
    else:
        groups, ctx_map, cov_src, eigen_val, slot_vecs, slot_obs, slot_corr, cliff_mats, direct_pert = (
            _build_nonhuman_groups(species, genes, g2i, data_dir)
        )

    offset = 0
    bg_to_group_rows = []
    for gi, grp in enumerate(groups):
        grp.offset = offset
        nb = grp.val_std.shape[0]
        bg_to_group_rows.append(np.stack([np.full(nb, gi, dtype=np.int32), np.arange(nb, dtype=np.int32)], axis=1))
        offset += nb
    bg_to_group = np.concatenate(bg_to_group_rows, axis=0) if bg_to_group_rows else np.zeros((0, 2), dtype=np.int32)

    wing_intr = _topk_cosine_neighbors(esmc, k=8)
    wing_cov = _topk_cosine_neighbors(cov_src, k=8)
    low_bgs, high_bgs, rich_bgs, multimodal_bgs = _compute_cliff_bg_indices(groups, len(genes))

    dp_blob = (
        {"mat": direct_pert.mat, "obs_g2r": direct_pert.obs_g2r, "var_g2c": direct_pert.var_g2c}
        if direct_pert is not None
        else None
    )
    blob = {
        "genes": genes,
        "intr": intr,
        "esmc": esmc,
        "esmc_obs": esmc_obs,
        "af_vec": af_vec,
        "af_obs": af_obs,
        "wing_intr": wing_intr,
        "wing_cov": wing_cov,
        "groups": [
            {
                "name": g.name,
                "slots": list(g.slots),
                "val_std": g.val_std,
                "dev_med": g.dev_med,
                "bg_keys": g.bg_keys,
                "offset": g.offset,
            }
            for g in groups
        ],
        "n_bgs": offset,
        "bg_to_group": bg_to_group,
        "ctx_map": ctx_map,
        "low_bgs": low_bgs,
        "high_bgs": high_bgs,
        "rich_bgs": rich_bgs,
        "multimodal_bgs": multimodal_bgs,
        "eigen_val": eigen_val,
        "slot_vecs": slot_vecs,
        "slot_obs": slot_obs,
        "slot_corr": slot_corr,
        "cliff_mats": cliff_mats,
        "direct_pert": dp_blob,
    }
    torch.save(blob, cpath)
    return SpeciesStore(
        species=species,
        genes=genes,
        g2i=g2i,
        intr=intr,
        esmc=esmc,
        esmc_obs=esmc_obs,
        af_vec=af_vec,
        af_obs=af_obs,
        wing_intr=wing_intr,
        wing_cov=wing_cov,
        groups=groups,
        n_bgs=offset,
        bg_to_group=bg_to_group,
        ctx_map=ctx_map,
        low_bgs=low_bgs,
        high_bgs=high_bgs,
        rich_bgs=rich_bgs,
        multimodal_bgs=multimodal_bgs,
        eigen_val=eigen_val,
        slot_vecs=slot_vecs,
        slot_obs=slot_obs,
        slot_corr=slot_corr,
        cliff_mats=cliff_mats,
        direct_pert=direct_pert,
    )


def _deterministic_seed(species: str, ia: int, ib: int, target_bg: int, salt: int = 0) -> int:
    lo, hi = (ia, ib) if ia <= ib else (ib, ia)
    h = hashlib.blake2b(f"{species}:{lo}:{hi}:{target_bg}:{salt}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


class MonomodalCorpus:
    """Multi-species monomodal corpus assembling 277-token scenes with 48 full-corpus eigen-backgrounds."""

    def __init__(
        self,
        species: tuple[str, ...] = SPECIES_LIST,
        data_dir: Path = DATA_DIR,
        cache_dir: Path = CACHE_DIR,
        rebuild: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.stores: dict[str, SpeciesStore] = {
            sp: _build_or_load_species(sp, data_dir, cache_dir, rebuild=rebuild) for sp in species
        }
        self.orth: dict[tuple[str, int], list[tuple[str, int]]] = {}
        orth_df = load_orthologs()
        for spa, ga, spb, gb in orth_df.select("species_a", "gene_a", "species_b", "gene_b").iter_rows():
            if spa in self.stores and spb in self.stores:
                ia = self.stores[spa].g2i.get(ga)
                ib = self.stores[spb].g2i.get(gb)
                if ia is not None and ib is not None:
                    self.orth.setdefault((spa, ia), []).append((spb, ib))
                    self.orth.setdefault((spb, ib), []).append((spa, ia))
        for k in self.orth:
            self.orth[k].sort()
        # Compute Wainberg shrinkage-GLS whitened DepMap matrix on human (~1s, zero cache rebuild, zero SL labels!)
        self.human_dep_gls: np.ndarray | None = None
        if "human" in self.stores and self.stores["human"].groups:
            h_dep = self.stores["human"].groups[0].dev_med[:, :, 7].astype(np.float32)  # (1216, N_g)
            X = np.nan_to_num(h_dep, nan=0.0)
            rsd = np.maximum(X.std(axis=1, keepdims=True), 1e-4)
            Xn = X / rsd
            cov = (Xn @ Xn.T) / float(max(X.shape[1], 1))
            tr = float(np.trace(cov)) / float(cov.shape[0])
            reg = 0.85 * cov + 0.15 * tr * np.eye(cov.shape[0], dtype=np.float32)
            evals, evecs = np.linalg.eigh(reg)
            inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 1e-5))
            W = (evecs * inv_sqrt[None, :]) @ evecs.T
            Xw = W @ Xn
            nrm = np.maximum(np.linalg.norm(Xw, axis=0, keepdims=True), 1e-6)
            self.human_dep_gls = np.ascontiguousarray((Xw / nrm).T.astype(np.float16))  # (N_g, 1216)

        # Fill empty spom slot 0 (mRNA) from living cell-cycle expression at load time (<0.05s, zero cache rebuild)
        spom_expr_p = data_dir / "features/expr_spom_cellcycle.parquet"
        if "spom" in self.stores and 0 not in self.stores["spom"].slot_vecs and spom_expr_p.exists():
            sst = self.stores["spom"]
            edf = pl.read_parquet(spom_expr_p)
            if "species" in edf.columns:
                edf = edf.filter(pl.col("species") == "spom")
            if len(edf) and "log2_ratio" in edf.columns:
                arr = np.nan_to_num(edf["log2_ratio"].to_numpy().astype(np.float32), nan=0.0)
                arr = arr - arr.mean(axis=1, keepdims=True)
                nrm = np.linalg.norm(arr, axis=1, keepdims=True)
                ok_r = nrm[:, 0] > 1e-6
                arr_n = np.where(ok_r[:, None], arr / np.maximum(nrm, 1e-6), 0.0)
                s_vec = np.zeros((len(sst.genes), arr.shape[1]), dtype=np.float16)
                s_obs = np.zeros(len(sst.genes), dtype=bool)
                for ri, gid in enumerate(edf["gene_id"].to_list()):
                    gi = sst.g2i.get(str(gid))
                    if gi is not None and ok_r[ri]:
                        s_vec[gi] = arr_n[ri].astype(np.float16)
                        s_obs[gi] = True
                sst.slot_vecs[0] = np.ascontiguousarray(s_vec)
                sst.slot_obs[0] = s_obs

        # Precompute top-8 ESMC neighbor cosines once at load (<0.05s, zero cache rebuild) for fast 3rd-paralog isolation
        self.wing_intr_sim: dict[str, np.ndarray] = {}
        for sp_name, store in self.stores.items():
            e_mat = store.esmc.astype(np.float32)
            nbs = store.wing_intr
            ok_nb = store.esmc_obs[:, None] & (nbs >= 0)
            sims = np.zeros(nbs.shape, dtype=np.float32)
            for k in range(nbs.shape[1]):
                m = ok_nb[:, k]
                if m.any():
                    sims[m, k] = np.clip((e_mat[m] * e_mat[nbs[m, k]]).sum(axis=-1), -1.0, 1.0)
            self.wing_intr_sim[sp_name] = np.ascontiguousarray(sims.astype(np.float16))

        # Unsupervised per-species unit-variance standardization of continuous EDGE features (zero SL labels!)
        self.edge_mu: dict[str, np.ndarray] = {}
        self.edge_sd: dict[str, np.ndarray] = {}
        self._fit_edge_scalers()

    def _fit_edge_scalers(self, n_sample: int = 4096) -> None:
        """Fit per-species (mu, sd) on random monomodal gene pairs so 0.02-std cliffs and 1.0-std devs share O(1) scale."""
        rng = np.random.default_rng(12345)
        for sp_name, store in self.stores.items():
            n_g = len(store.genes)
            mu = np.zeros(D_EDGE, dtype=np.float32)
            sd = np.ones(D_EDGE, dtype=np.float32)
            if n_g >= 8:
                n_s = min(n_sample, max(512, n_g))
                ia = rng.integers(0, n_g, size=n_s, dtype=np.int32)
                ib = rng.integers(0, n_g, size=n_s, dtype=np.int32)
                ib = np.where(ib == ia, (ia + 1) % n_g, ib)
                # Build dummy 4-gene tuples [ia, ib, -1, -1] and compute edge 0 = (ia, ib) vectorized
                gids_b = np.full((n_s, N_GENES), -1, dtype=np.int32)
                gids_b[:, 0] = ia
                gids_b[:, 1] = ib
                tbg_b = np.full(n_s, -1, dtype=np.int32)
                if len(store.multimodal_bgs) > 0:
                    tbg_b = rng.choice(store.multimodal_bgs, size=n_s, replace=True).astype(np.int32)
                val_b = np.zeros((n_s, N_GENES, 1, N_SLOTS), dtype=np.float32)
                dev_b = np.zeros((n_s, N_GENES, 1, N_SLOTS), dtype=np.float32)
                obs_b = np.zeros((n_s, N_GENES, 1, N_SLOTS), dtype=bool)
                if store.n_bgs > 0 and (tbg_b >= 0).any():
                    valid_t = np.flatnonzero(tbg_b >= 0)
                    g_map = store.bg_to_group[tbg_b[valid_t]]
                    for grp_i in np.unique(g_map[:, 0]):
                        m = g_map[:, 0] == grp_i
                        r_pos = valid_t[m]
                        b_loc = g_map[m, 1]
                        grp = store.groups[int(grp_i)]
                        for g_col in (0, 1):
                            g_idx = gids_b[r_pos, g_col]
                            v_s = grp.val_std[b_loc, g_idx].astype(np.float32)
                            d_s = grp.dev_med[b_loc, g_idx].astype(np.float32)
                            f_s = np.isfinite(v_s) & np.isfinite(d_s)
                            for si, gslot in enumerate(grp.slots):
                                val_b[r_pos, g_col, 0, gslot] = np.where(f_s[:, si], v_s[:, si], 0.0)
                                dev_b[r_pos, g_col, 0, gslot] = np.where(f_s[:, si], d_s[:, si], 0.0)
                                obs_b[r_pos, g_col, 0, gslot] = f_s[:, si]
                orth_b = None
                if sp_name != "human" and "human" in self.stores:
                    orth_b = np.full((n_s, N_GENES), -1, dtype=np.int32)
                    for r in range(n_s):
                        for gc in (0, 1):
                            for osp, ogi in self.orth.get((sp_name, int(gids_b[r, gc])), ()):
                                if osp == "human":
                                    orth_b[r, gc] = ogi
                                    break
                e_raw = self._compute_edges_species_batch(
                    store, gids_b, tbg_b, val_b, dev_b, obs_b, orth_b, standardize=False
                )[:, 0, :]  # (n_s, 64)
                for d in range(D_EDGE):
                    if not EDGE_CONT_MASK[d]:
                        continue
                    col = e_raw[:, d]
                    nz = np.abs(col) > 1e-7
                    if int(nz.sum()) >= 32:
                        c_use = col[nz]
                        s_v = float(np.std(c_use))
                        if s_v > 1e-4:
                            mu[d] = float(np.mean(c_use))
                            sd[d] = s_v
            self.edge_mu[sp_name] = mu
            self.edge_sd[sp_name] = sd

    def resolve_target_bg(self, species: str, context: str) -> int:
        store = self.stores.get(species)
        if store is None or not context:
            return -1
        ck = _clean_ctx_key(context)
        tbg = store.ctx_map.get(str(context).upper(), store.ctx_map.get(ck, -1))
        if tbg < 0 and "|" in str(context):
            for part in str(context).split("|"):
                tbg = store.ctx_map.get(part.strip().upper(), store.ctx_map.get(_clean_ctx_key(part), -1))
                if tbg >= 0:
                    break
        return tbg

    def _gather_scene(
        self,
        store: SpeciesStore,
        gene_ids: np.ndarray,      # (4,) int32
        raw_bg_ids: np.ndarray,    # (16,) int32: [target_bg, ref_1..ref_15]
        *,
        orth_human_g: np.ndarray | None = None,  # (4,) mapped human gene_ids for cross-species transfer
        eigen_perm: np.ndarray | None = None,    # optional permutation of 48 eigen-bgs
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gather (intr[4,1185], val[4,64,13], dev[4,64,13], obs[4,64,13])."""
        intr = np.zeros((N_GENES, D_INTR), dtype=np.float32)
        valid_g = gene_ids >= 0
        if valid_g.any():
            intr[valid_g] = store.intr[gene_ids[valid_g]].astype(np.float32)

        val = np.zeros((N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        dev = np.zeros((N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        obs = np.zeros((N_GENES, N_BGS, N_SLOTS), dtype=bool)

        if valid_g.any():
            g_pos = np.flatnonzero(valid_g)
            g_idx = gene_ids[g_pos]

            # 1. Raw living backgrounds [0..15] (0 = exact target context c*, 1..15 = cliff-edge living lines)
            if store.n_bgs > 0:
                valid_b = np.flatnonzero((raw_bg_ids >= 0) & (raw_bg_ids < store.n_bgs))
                if len(valid_b):
                    g_map = store.bg_to_group[raw_bg_ids[valid_b]]
                    for grp_i in np.unique(g_map[:, 0]):
                        m = g_map[:, 0] == grp_i
                        b_pos = valid_b[m]
                        b_loc = g_map[m, 1]
                        grp = store.groups[int(grp_i)]
                        v_sub = grp.val_std[b_loc[:, None], g_idx[None, :]].astype(np.float32).transpose(1, 0, 2)
                        d_sub = grp.dev_med[b_loc[:, None], g_idx[None, :]].astype(np.float32).transpose(1, 0, 2)
                        f_sub = np.isfinite(v_sub) & np.isfinite(d_sub)
                        g_sl = np.asarray(grp.slots, dtype=np.intp)
                        val[g_pos[:, None, None], b_pos[None, :, None], g_sl[None, None, :]] = np.where(f_sub, v_sub, 0.0)
                        dev[g_pos[:, None, None], b_pos[None, :, None], g_sl[None, None, :]] = np.where(f_sub, d_sub, 0.0)
                        obs[g_pos[:, None, None], b_pos[None, :, None], g_sl[None, None, :]] = f_sub

            # 2. Optional full-corpus eigen-backgrounds when N_EIGEN_BGS > 0
            if N_EIGEN_BGS > 0:
                ev_sub = store.eigen_val[g_idx, :N_EIGEN_BGS, :].astype(np.float32)
                if eigen_perm is not None:
                    ev_sub = ev_sub[:, eigen_perm, :]
                f_ev = np.isfinite(ev_sub)
                val[g_pos, 1 + N_RAW_REF_BGS :, :] = np.where(f_ev, ev_sub, 0.0)
                dev[g_pos, 1 + N_RAW_REF_BGS :, :] = np.where(f_ev, ev_sub, 0.0)
                obs[g_pos, 1 + N_RAW_REF_BGS :, :] = f_ev

        # 3. Optional cross-species ortholog human eigen-backgrounds placed in last 8 raw ref slots [8..15]
        if orth_human_g is not None and "human" in self.stores:
            hstore = self.stores["human"]
            vg = np.flatnonzero(orth_human_g >= 0)
            if len(vg):
                hg = orth_human_g[vg]
                hev = hstore.eigen_val[hg, :8, :].astype(np.float32)  # (vg, 8, 13)
                f_h = np.isfinite(hev)
                val[vg, 8:16, :] = np.where(f_h, hev, 0.0)
                dev[vg, 8:16, :] = np.where(f_h, hev, 0.0)
                obs[vg, 8:16, :] = f_h

        return intr, val, dev, obs

    def _select_symmetric_panel(
        self,
        store: SpeciesStore,
        ia: int,
        ib: int,
        context: str,
        *,
        use_cliff_sampling: bool = True,
        use_ortholog_bgs: bool = True,
        rng: np.random.Generator | None = None,
        salt: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Select 4 genes and 16 raw bgs (+ 48 eigen-bgs) with exact A <-> B swap symmetry."""
        n_g = len(store.genes)
        target_bg = self.resolve_target_bg(store.species, context)
        local_rng = rng if rng is not None else np.random.default_rng(_deterministic_seed(store.species, ia, ib, target_bg, salt))

        # 2 unlabeled local wing genes: 1 best co-essential pathway partner + 1 best sequence paralog (3rd-paralog buffer).
        # Symmetric rank-order pick across {ia, ib} with canonical tie-break -> exact A <-> B swap invariance.
        exclude_g = {ia, ib}
        wing: list[int] = []
        if use_cliff_sampling:
            for arr in (store.wing_cov, store.wing_intr):
                if len(wing) >= N_GENES - 2:
                    break
                best_rank: dict[int, int] = {}
                for gi in (ia, ib):
                    if gi >= 0:
                        for rk, nb in enumerate(arr[gi]):
                            ni = int(nb)
                            if ni >= 0 and ni not in exclude_g and ni not in wing:
                                # Reward shared neighbors of both A and B (half rank bonus) while staying swap-invariant
                                if ni in best_rank:
                                    best_rank[ni] = min(best_rank[ni], rk) - 10
                                else:
                                    best_rank[ni] = rk
                if best_rank:
                    pick_g = min(best_rank.items(), key=lambda kv: (kv[1], kv[0]))[0]
                    wing.append(pick_g)
        while len(wing) < N_GENES - 2 and n_g > len(exclude_g) + len(wing):
            cand_g = int(local_rng.integers(0, n_g))
            if cand_g not in exclude_g and cand_g not in wing:
                wing.append(cand_g)
        while len(wing) < N_GENES - 2:
            wing.append(-1)
        gene_ids = np.array([ia, ib, *wing[: N_GENES - 2]], dtype=np.int32)

        # Optional human ortholog mapping for nonhuman species (uses slots 8..15 of raw_bg_ids)
        orth_human_g: np.ndarray | None = None
        n_raw_native = N_RAW_REF_BGS  # 15
        if use_ortholog_bgs and store.species != "human" and "human" in self.stores:
            mapped = np.full(N_GENES, -1, dtype=np.int32)
            for pos, gi in enumerate(gene_ids):
                if gi >= 0:
                    for osp, ogi in self.orth.get((store.species, int(gi)), ()):
                        if osp == "human":
                            mapped[pos] = ogi
                            break
            if mapped[0] >= 0 and mapped[1] >= 0:
                orth_human_g = mapped
                n_raw_native = 7  # bg[1..7] native cliff, bg[8..15] ortholog human eigen-bgs

        # Select native cliff-edge living backgrounds symmetrically
        ref_bgs: list[int] = []
        used_b: set[int] = {target_bg} if target_bg >= 0 else set()
        if store.n_bgs > 0:
            if use_cliff_sampling:
                lo_u: set[int] = set()
                hi_u: set[int] = set()
                for gi in (ia, ib):
                    if gi >= 0:
                        for b in store.low_bgs[gi, :6]:
                            if int(b) >= 0 and int(b) not in used_b:
                                lo_u.add(int(b))
                        for b in store.high_bgs[gi, :2]:
                            if int(b) >= 0 and int(b) not in used_b:
                                hi_u.add(int(b))
                for bi in sorted(lo_u):
                    if len(ref_bgs) < min(12, n_raw_native):
                        ref_bgs.append(bi)
                        used_b.add(bi)
                for bi in sorted(hi_u):
                    if bi not in used_b and len(ref_bgs) < n_raw_native:
                        ref_bgs.append(bi)
                        used_b.add(bi)
            pool = store.multimodal_bgs if len(store.multimodal_bgs) >= n_raw_native else store.rich_bgs
            if len(pool) > 0 and len(ref_bgs) < n_raw_native:
                need = n_raw_native - len(ref_bgs)
                for b in local_rng.choice(pool, size=min(len(pool), need * 2 + 4), replace=False):
                    bi = int(b)
                    if bi not in used_b:
                        ref_bgs.append(bi)
                        used_b.add(bi)
                        if len(ref_bgs) >= n_raw_native:
                            break

        raw_bg_ids = np.full(1 + N_RAW_REF_BGS, -1, dtype=np.int32)
        raw_bg_ids[0] = target_bg
        for k, bi in enumerate(ref_bgs[:n_raw_native]):
            raw_bg_ids[1 + k] = bi
        return gene_ids, raw_bg_ids, orth_human_g

    def _compute_edges_species_batch(
        self,
        store: SpeciesStore,
        gids_b: np.ndarray,       # (M, 4) int32
        tbg_b: np.ndarray,        # (M,) int32
        val_b: np.ndarray,        # (M, 4, >=1, 13)
        dev_b: np.ndarray,        # (M, 4, >=1, 13)
        obs_b: np.ndarray,        # (M, 4, >=1, 13)
        orth_b: np.ndarray | None = None,  # (M, 4) int32
        *,
        standardize: bool = True,
    ) -> np.ndarray:
        """Vectorized batch computation of exact 64-d symmetric monomodal pair-edge physics for M scenes of one species."""
        m_sz = gids_b.shape[0]
        edges = np.zeros((m_sz, N_EDGES, D_EDGE), dtype=np.float32)
        valid = gids_b >= 0  # (M, 4)
        g_safe = np.where(valid, gids_b, 0)  # (M, 4)
        p_i = np.array([p[0] for p in EDGE_PAIRS], dtype=np.int64)
        p_j = np.array([p[1] for p in EDGE_PAIRS], dtype=np.int64)
        pair_valid = valid[:, p_i] & valid[:, p_j]  # (M, 6)
        if not pair_valid.any():
            return edges

        # Block 1 [0:6]: exact 1,152-d ESMC & 17-d AlphaFold geometry
        e4 = store.esmc[g_safe].astype(np.float32)  # (M, 4, 1152)
        eo = valid & store.esmc_obs[g_safe]
        e_both = eo[:, p_i] & eo[:, p_j]
        e_cos = np.clip((e4[:, p_i] * e4[:, p_j]).sum(axis=-1), -1.0, 1.0)
        e_l2 = np.sqrt(np.maximum(2.0 - 2.0 * e_cos, 0.0))
        edges[:, :, 0] = np.where(e_both, e_cos, 0.0)
        edges[:, :, 1] = np.where(e_both, e_l2, 0.0)
        edges[:, :, 2] = e_both.astype(np.float32)

        a4 = store.af_vec[g_safe].astype(np.float32)  # (M, 4, 17)
        ao = valid & store.af_obs[g_safe]
        a_both = ao[:, p_i] & ao[:, p_j]
        a_nrm = np.maximum(np.linalg.norm(a4, axis=-1, keepdims=True), 1e-6)
        a_u = a4 / a_nrm
        a_cos = np.clip((a_u[:, p_i] * a_u[:, p_j]).sum(axis=-1), -1.0, 1.0)
        a_l2 = np.linalg.norm(a4[:, p_i] - a4[:, p_j], axis=-1) / np.sqrt(float(D_AF))
        edges[:, :, 3] = np.where(a_both, a_cos, 0.0)
        edges[:, :, 4] = np.where(a_both, np.clip(a_l2, 0.0, 5.0), 0.0)
        edges[:, :, 5] = a_both.astype(np.float32)

        # Block 2 [6:32]: exact full-corpus same-modality correlations across all 13 slots
        for sid in range(N_SLOTS):
            if sid in store.slot_corr:
                so = valid & store.slot_obs[sid][g_safe]
                sb = so[:, p_i] & so[:, p_j]
                if sb.any():
                    r_v = store.slot_corr[sid][g_safe[:, p_i], g_safe[:, p_j]].astype(np.float32)
                    edges[:, :, 6 + 2 * sid] = np.where(sb, np.clip(r_v, -1.0, 1.0), 0.0)
                    edges[:, :, 6 + 2 * sid + 1] = sb.astype(np.float32)
            elif sid in store.slot_vecs:
                so = valid & store.slot_obs[sid][g_safe]
                sb = so[:, p_i] & so[:, p_j]
                if sb.any():
                    v4 = store.slot_vecs[sid][g_safe].astype(np.float32)  # (M, 4, R)
                    r_v = (v4[:, p_i] * v4[:, p_j]).sum(axis=-1)
                    edges[:, :, 6 + 2 * sid] = np.where(sb, np.clip(r_v, -1.0, 1.0), 0.0)
                    edges[:, :, 6 + 2 * sid + 1] = sb.astype(np.float32)

        # Block 3 [32:46]: exact full-corpus cross-modal physical capacity cliffs (human aligned 1,216 living lines)
        cm = store.cliff_mats
        if cm:
            cache_f32: dict[str, np.ndarray] = {}

            def _get(k: str) -> np.ndarray:
                if k not in cache_f32:
                    cache_f32[k] = cm[k][g_safe].astype(np.float32)
                return cache_f32[k]

            def _sym_cliff(ka: str, kb: str, *, sign: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
                ma, mb = _get(ka), _get(kb)
                cij = np.clip((ma[:, p_i] * mb[:, p_j]).sum(axis=-1) * sign, -5.0, 5.0)
                cji = np.clip((ma[:, p_j] * mb[:, p_i]).sum(axis=-1) * sign, -5.0, 5.0)
                return np.where(pair_valid, 0.5 * (cij + cji), 0.0), np.where(pair_valid, np.maximum(cij, cji), 0.0)

            edges[:, :, 32], edges[:, :, 33] = _sym_cliff("mrna_n", "dep26_n", sign=1.0)
            edges[:, :, 34], edges[:, :, 35] = _sym_cliff("mrna_lo", "dep26_d", sign=-1.0)
            edges[:, :, 36], _ = _sym_cliff("mrna_n", "dem_n", sign=1.0)
            edges[:, :, 37], _ = _sym_cliff("mrna_lo", "dem_d", sign=-1.0)
            edges[:, :, 38], _ = _sym_cliff("mrna_n", "proj_n", sign=1.0)
            edges[:, :, 39], _ = _sym_cliff("pro_n", "dep26_n", sign=1.0)
            edges[:, :, 40], _ = _sym_cliff("pro_lo", "dep26_d", sign=-1.0)
            edges[:, :, 41], _ = _sym_cliff("cn_n", "dep26_n", sign=1.0)
            edges[:, :, 42], _ = _sym_cliff("cn_lo", "dep26_d", sign=-1.0)
            edges[:, :, 43], edges[:, :, 44] = _sym_cliff("inact_w", "dep26_d", sign=-1.0)
            edges[:, :, 45], _ = _sym_cliff("mrna_hi", "dep26_d", sign=-1.0)

        # Block 3b [46:50]: direct single-gene perturbation-to-response recoil X[i, j] & X[j, i]
        dp = store.direct_pert
        if dp is not None:
            r4 = dp.obs_g2r[g_safe]  # (M, 4)
            c4 = dp.var_g2c[g_safe]  # (M, 4)
            r_i, r_j = r4[:, p_i], r4[:, p_j]
            c_i, c_j = c4[:, p_i], c4[:, p_j]
            ok_ij = pair_valid & (r_i >= 0) & (c_j >= 0)
            ok_ji = pair_valid & (r_j >= 0) & (c_i >= 0)
            v_ij = np.where(ok_ij, dp.mat[np.maximum(r_i, 0), np.maximum(c_j, 0)].astype(np.float32), np.nan)
            v_ji = np.where(ok_ji, dp.mat[np.maximum(r_j, 0), np.maximum(c_i, 0)].astype(np.float32), np.nan)
            f_ij = ok_ij & np.isfinite(v_ij)
            f_ji = ok_ji & np.isfinite(v_ji)
            any_f = f_ij | f_ji
            cnt_f = f_ij.astype(np.float32) + f_ji.astype(np.float32)
            mean_v = (np.where(f_ij, v_ij, 0.0) + np.where(f_ji, v_ji, 0.0)) / np.maximum(cnt_f, 1.0)
            min_v = np.where(f_ij & f_ji, np.minimum(v_ij, v_ji), np.where(f_ij, v_ij, np.where(f_ji, v_ji, 0.0)))
            max_v = np.where(f_ij & f_ji, np.maximum(v_ij, v_ji), np.where(f_ij, v_ij, np.where(f_ji, v_ji, 0.0)))
            edges[:, :, 46] = np.where(any_f, mean_v, 0.0)
            edges[:, :, 47] = np.where(any_f, min_v, 0.0)
            edges[:, :, 48] = np.where(any_f, max_v, 0.0)
            edges[:, :, 49] = any_f.astype(np.float32)

        # Block 4 [50:54] + Unified Cross-Species Physical Cliffs [32:46]:
        # When a nonhuman species maps to human orthologs, project ALL 14 human cross-modal cliffs directly into the
        # shared channels [32:46] (with dim 50 = is_ortholog_imputed) so xspecies trains & transfers on identical axes!
        orth_imputed = np.zeros((m_sz, N_EDGES), dtype=bool)
        if orth_b is not None and "human" in self.stores:
            hstore = self.stores["human"]
            ov = orth_b >= 0
            oh_safe = np.where(ov, orth_b, 0)
            ob = ov[:, p_i] & ov[:, p_j]
            if ob.any():
                orth_imputed = ob
                edges[:, :, 50] = ob.astype(np.float32)
                he4 = hstore.esmc[oh_safe].astype(np.float32)
                edges[:, :, 52] = np.where(ob, np.clip((he4[:, p_i] * he4[:, p_j]).sum(axis=-1), -1.0, 1.0), 0.0)
                if 11 in hstore.slot_vecs:
                    hrp = hstore.slot_vecs[11][oh_safe].astype(np.float32)
                    edges[:, :, 53] = np.where(ob, np.clip((hrp[:, p_i] * hrp[:, p_j]).sum(axis=-1), -1.0, 1.0), 0.0)
                hcm = hstore.cliff_mats
                if hcm:
                    hcache: dict[str, np.ndarray] = {}

                    def _hget(k: str) -> np.ndarray:
                        if k not in hcache:
                            hcache[k] = hcm[k][oh_safe].astype(np.float32)
                        return hcache[k]

                    def _hsym(ka: str, kb: str, *, sign: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
                        ma, mb = _hget(ka), _hget(kb)
                        cij = np.clip((ma[:, p_i] * mb[:, p_j]).sum(axis=-1) * sign, -5.0, 5.0)
                        cji = np.clip((ma[:, p_j] * mb[:, p_i]).sum(axis=-1) * sign, -5.0, 5.0)
                        return np.where(ob, 0.5 * (cij + cji), 0.0), np.where(ob, np.maximum(cij, cji), 0.0)

                    hd4 = _hget("dep26_n")
                    edges[:, :, 51] = np.where(ob, np.clip((hd4[:, p_i] * hd4[:, p_j]).sum(axis=-1), -1.0, 1.0), 0.0)
                    edges[:, :, 32], edges[:, :, 33] = _hsym("mrna_n", "dep26_n", sign=1.0)
                    edges[:, :, 34], edges[:, :, 35] = _hsym("mrna_lo", "dep26_d", sign=-1.0)
                    edges[:, :, 36], _ = _hsym("mrna_n", "dem_n", sign=1.0)
                    edges[:, :, 37], _ = _hsym("mrna_lo", "dem_d", sign=-1.0)
                    edges[:, :, 38], _ = _hsym("mrna_n", "proj_n", sign=1.0)
                    edges[:, :, 39], _ = _hsym("pro_n", "dep26_n", sign=1.0)
                    edges[:, :, 40], _ = _hsym("pro_lo", "dep26_d", sign=-1.0)
                    edges[:, :, 41], _ = _hsym("cn_n", "dep26_n", sign=1.0)
                    edges[:, :, 42], _ = _hsym("cn_lo", "dep26_d", sign=-1.0)
                    edges[:, :, 43], edges[:, :, 44] = _hsym("inact_w", "dep26_d", sign=-1.0)
                    edges[:, :, 45], _ = _hsym("mrna_hi", "dep26_d", sign=-1.0)

        # Block 5 [54:64]: target-context c* UN-RESIDUALIZED val_std pairwise state (preserves cross-lineage Context!)
        has_t = (tbg_b >= 0)[:, None]  # (M, 1)
        if has_t.any():
            d0 = dev_b[:, :, 0, :]  # (M, 4, 13) lineage-residualized dev_med in c*
            o0 = obs_b[:, :, 0, :]  # (M, 4, 13) bool
            v0 = val_b[:, :, 0, :]  # (M, 4, 13) un-residualized val_std in c*
            # mRNA val_std (slot 0 -> Ctx=0.561!)
            bm = has_t & o0[:, p_i, 0] & o0[:, p_j, 0]
            edges[:, :, 54] = np.where(bm, np.minimum(v0[:, p_i, 0], v0[:, p_j, 0]), 0.0)
            edges[:, :, 55] = np.where(bm, np.maximum(v0[:, p_i, 0], v0[:, p_j, 0]), 0.0)
            edges[:, :, 56] = np.where(bm, np.abs(v0[:, p_i, 0] - v0[:, p_j, 0]), 0.0)
            # ProCan protein val_std (slot 1 -> Ctx=0.536!)
            bp = has_t & o0[:, p_i, 1] & o0[:, p_j, 1]
            edges[:, :, 57] = np.where(bp, np.minimum(v0[:, p_i, 1], v0[:, p_j, 1]), 0.0)
            edges[:, :, 58] = np.where(bp, np.maximum(v0[:, p_i, 1], v0[:, p_j, 1]), 0.0)
            # Gygi protein val_std (slot 2)
            bg2 = has_t & o0[:, p_i, 2] & o0[:, p_j, 2]
            edges[:, :, 59] = np.where(bg2, np.minimum(v0[:, p_i, 2], v0[:, p_j, 2]), 0.0)
            # Copy number val_std min (slot 3 -> Ctx=0.527!)
            bc = has_t & o0[:, p_i, 3] & o0[:, p_j, 3]
            edges[:, :, 60] = np.where(bc, np.minimum(v0[:, p_i, 3], v0[:, p_j, 3]), 0.0)
            # Dep26q1 / DEMETER2 val_std in c*
            dep_v0 = np.where(o0[:, :, 7], v0[:, :, 7], np.where(o0[:, :, 10], v0[:, :, 10], 0.0))
            dep_o0 = o0[:, :, 7] | o0[:, :, 10]
            bd = has_t & dep_o0[:, p_i] & dep_o0[:, p_j]
            edges[:, :, 61] = np.where(bd, np.minimum(dep_v0[:, p_i], dep_v0[:, p_j]), 0.0)
            edges[:, :, 62] = np.where(bd, np.maximum(dep_v0[:, p_i], dep_v0[:, p_j]), 0.0)
            edges[:, :, 63] = has_t.astype(np.float32)

            # Residualized within-lineage deviations + RRBS + DEMETER2 in [67:72]
            edges[:, :, 67] = np.where(bm, np.minimum(d0[:, p_i, 0], d0[:, p_j, 0]), 0.0)
            edges[:, :, 68] = np.where(bp, np.minimum(d0[:, p_i, 1], d0[:, p_j, 1]), 0.0)
            dep_d0 = np.where(o0[:, :, 7], d0[:, :, 7], np.where(o0[:, :, 10], d0[:, :, 10], 0.0))
            edges[:, :, 69] = np.where(bd, np.minimum(dep_d0[:, p_i], dep_d0[:, p_j]), 0.0)
            br = has_t & o0[:, p_i, 6] & o0[:, p_j, 6]
            edges[:, :, 70] = np.where(br, np.minimum(v0[:, p_i, 6], v0[:, p_j, 6]), 0.0)
            bd2 = has_t & o0[:, p_i, 10] & o0[:, p_j, 10]
            edges[:, :, 71] = np.where(bd2, np.minimum(v0[:, p_i, 10], v0[:, p_j, 10]), 0.0)

        # Block 6 [64:67]: Wainberg shrinkage-GLS DepMap + 3rd-paralog isolation + 3rd-paralog context buffer
        if self.human_dep_gls is not None:
            if store.species == "human":
                dg = self.human_dep_gls[g_safe].astype(np.float32)
                edges[:, :, 64] = np.where(pair_valid, np.clip((dg[:, p_i] * dg[:, p_j]).sum(axis=-1), -1.0, 1.0), 0.0)
            elif orth_b is not None and orth_imputed.any():
                oh_safe = np.where(orth_b >= 0, orth_b, 0)
                dg = self.human_dep_gls[oh_safe].astype(np.float32)
                edges[:, :, 64] = np.where(orth_imputed, np.clip((dg[:, p_i] * dg[:, p_j]).sum(axis=-1), -1.0, 1.0), 0.0)

        # 3rd-paralog isolation (65: -max_c3, 72: scale-free reciprocal MNN 2/(1+n_closer_than_partner), 73: e_cos - max_c3)
        nbs4 = store.wing_intr[g_safe]  # (M, 4, 8)
        sim4 = self.wing_intr_sim[store.species][g_safe].astype(np.float32)  # (M, 4, 8)
        wi0, wi1 = nbs4[:, :, 0], nbs4[:, :, 1]
        s0, s1 = sim4[:, :, 0], sim4[:, :, 1]
        use0_i = wi0[:, p_i] != g_safe[:, p_j]
        use0_j = wi0[:, p_j] != g_safe[:, p_i]
        w_pi = np.where(use0_i, wi0[:, p_i], wi1[:, p_i])  # (M, 6)
        w_pj = np.where(use0_j, wi0[:, p_j], wi1[:, p_j])  # (M, 6)
        c3_i = np.where(e_both & (w_pi >= 0), np.where(use0_i, s0[:, p_i], s1[:, p_i]), 0.0)
        c3_j = np.where(e_both & (w_pj >= 0), np.where(use0_j, s0[:, p_j], s1[:, p_j]), 0.0)
        max_c3 = np.maximum(c3_i, c3_j)
        edges[:, :, 65] = np.where(e_both, -max_c3, 0.0)
        cnt_i = ((nbs4[:, p_i, :] >= 0) & (nbs4[:, p_i, :] != g_safe[:, p_j, None]) & (sim4[:, p_i, :] > e_cos[:, :, None])).sum(axis=-1)
        cnt_j = ((nbs4[:, p_j, :] >= 0) & (nbs4[:, p_j, :] != g_safe[:, p_i, None]) & (sim4[:, p_j, :] > e_cos[:, :, None])).sum(axis=-1)
        edges[:, :, 72] = np.where(e_both, 2.0 / (1.0 + (cnt_i + cnt_j).astype(np.float32)), 0.0)
        edges[:, :, 73] = np.where(e_both, e_cos - max_c3, 0.0)

        # 3rd-paralog buffer mRNA in target cell line c* (human living cell lines)
        if store.species == "human" and has_t.any() and store.groups:
            h_mrna_v = store.groups[0].val_std[:, :, 0]  # (1216, N_g) float16
            tb_s = np.maximum(tbg_b, 0)[:, None]  # (M, 1)
            ok3_i = has_t & (w_pi >= 0)
            ok3_j = has_t & (w_pj >= 0)
            m3_i = np.where(ok3_i, h_mrna_v[tb_s, np.maximum(w_pi, 0)].astype(np.float32), np.nan)
            m3_j = np.where(ok3_j, h_mrna_v[tb_s, np.maximum(w_pj, 0)].astype(np.float32), np.nan)
            f3_i = ok3_i & np.isfinite(m3_i)
            f3_j = ok3_j & np.isfinite(m3_j)
            cnt3 = f3_i.astype(np.float32) + f3_j.astype(np.float32)
            buf3 = -(np.where(f3_i, m3_i, 0.0) + np.where(f3_j, m3_j, 0.0)) / np.maximum(cnt3, 1.0)
            edges[:, :, 66] = np.where(cnt3 > 0, buf3, 0.0)

        if standardize and store.species in self.edge_mu:
            mu = self.edge_mu[store.species].copy()
            sd = self.edge_sd[store.species].copy()
            # Use human scalers on shared human-ortholog channels [32:46] and [64] (Wainberg GLS)
            if orth_imputed.any() and "human" in self.edge_mu:
                mu[32:46] = self.edge_mu["human"][32:46]
                sd[32:46] = self.edge_sd["human"][32:46]
                mu[64] = self.edge_mu["human"][64]
                sd[64] = self.edge_sd["human"][64]
            nz = np.abs(edges) > 1e-7
            z = np.clip((edges - mu[None, None, :]) / sd[None, None, :], -6.0, 6.0)
            edges = np.where(EDGE_CONT_MASK[None, None, :] & nz, z, edges)

        return edges

    def assemble_pair_batch(
        self,
        species_list: list[str] | np.ndarray,
        gene_a_list: list[str] | np.ndarray,
        gene_b_list: list[str] | np.ndarray,
        context_list: list[str] | np.ndarray,
        *,
        use_cliff_sampling: bool = True,
        use_ortholog_bgs: bool = True,
        salt: int = 0,
    ) -> dict[str, torch.Tensor]:
        bsz = len(gene_a_list)
        intr_b = np.zeros((bsz, N_GENES, D_INTR), dtype=np.float32)
        edge_b = np.zeros((bsz, N_EDGES, D_EDGE), dtype=np.float32)
        val_b = np.zeros((bsz, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        dev_b = np.zeros((bsz, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        obs_b = np.zeros((bsz, N_GENES, N_BGS, N_SLOTS), dtype=bool)
        gids_all = np.full((bsz, N_GENES), -1, dtype=np.int32)
        tbg_all = np.full(bsz, -1, dtype=np.int32)
        orth_all = np.full((bsz, N_GENES), -1, dtype=np.int32)
        sp_rows: dict[str, list[int]] = {}

        for i in range(bsz):
            sp_name = str(species_list[i])
            sp_rows.setdefault(sp_name, []).append(i)
            store = self.stores[sp_name]
            ia = store.g2i.get(str(gene_a_list[i]), -1)
            ib = store.g2i.get(str(gene_b_list[i]), -1)
            gids, raw_bids, orth_hg = self._select_symmetric_panel(
                store,
                ia,
                ib,
                str(context_list[i] or ""),
                use_cliff_sampling=use_cliff_sampling,
                use_ortholog_bgs=use_ortholog_bgs,
                salt=salt,
            )
            intr, val, dev, obs = self._gather_scene(store, gids, raw_bids, orth_human_g=orth_hg)
            intr_b[i] = intr
            val_b[i] = val
            dev_b[i] = dev
            obs_b[i] = obs
            gids_all[i] = gids
            tbg_all[i] = int(raw_bids[0])
            if orth_hg is not None:
                orth_all[i] = orth_hg

        # Vectorized batch edge computation per species (~5x faster than per-scene loop!)
        for sp_name, rows in sp_rows.items():
            idx = np.array(rows, dtype=np.int64)
            orth_sub = orth_all[idx] if (orth_all[idx] >= 0).any() else None
            edge_b[idx] = self._compute_edges_species_batch(
                self.stores[sp_name],
                gids_all[idx],
                tbg_all[idx],
                val_b[idx],
                dev_b[idx],
                obs_b[idx],
                orth_sub,
                standardize=True,
            )

        return {
            "intr": torch.from_numpy(intr_b),
            "edge": torch.from_numpy(edge_b),
            "val": torch.from_numpy(val_b),
            "dev": torch.from_numpy(dev_b),
            "obs": torch.from_numpy(obs_b),
        }

    def sample_pretrain_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        allowed_species: tuple[str, ...] = ("human", "scer", "spom", "bsub"),
        species_probs: tuple[float, ...] = (0.50, 0.25, 0.15, 0.10),
        use_cliff_sampling: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Sample a Stage 1 monomodal masked-prediction batch over observations AND standardized pair-edge physics."""
        sps = [s for s in allowed_species if s in self.stores and self.stores[s].n_bgs >= 4]
        probs = np.array([species_probs[allowed_species.index(s)] for s in sps], dtype=np.float64)
        probs /= probs.sum()

        intr_b = np.zeros((batch_size, N_GENES, D_INTR), dtype=np.float32)
        edge_t = np.zeros((batch_size, N_EDGES, D_EDGE), dtype=np.float32)
        edge_mask = np.zeros((batch_size, N_EDGES, D_EDGE), dtype=bool)
        val_t = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        dev_t = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        obs_t = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=bool)
        mask_r = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=bool)
        gids_all = np.full((batch_size, N_GENES), -1, dtype=np.int32)
        tbg_all = np.full(batch_size, -1, dtype=np.int32)
        sp_rows: dict[str, list[int]] = {}

        for i in range(batch_size):
            sp_name = str(rng.choice(sps, p=probs))
            sp_rows.setdefault(sp_name, []).append(i)
            store = self.stores[sp_name]
            n_g = len(store.genes)

            ia = int(rng.integers(0, n_g))
            if rng.random() < 0.55:
                cands = [int(x) for x in store.wing_cov[ia] if int(x) >= 0] + [
                    int(x) for x in store.wing_intr[ia] if int(x) >= 0
                ]
                ib = int(rng.choice(cands)) if cands else int(rng.integers(0, n_g))
            else:
                ib = int(rng.integers(0, n_g))
            if ib == ia:
                ib = (ia + 1) % n_g

            pool = store.multimodal_bgs if len(store.multimodal_bgs) >= 8 else store.rich_bgs
            t_bg = int(rng.choice(pool)) if len(pool) else 0
            cliff_flag = use_cliff_sampling and (rng.random() < 0.70)
            ctx_key = store.groups[int(store.bg_to_group[t_bg, 0])].bg_keys[int(store.bg_to_group[t_bg, 1])]
            gids, raw_bids, _ = self._select_symmetric_panel(
                store, ia, ib, ctx_key, use_cliff_sampling=cliff_flag, use_ortholog_bgs=False, rng=rng
            )
            raw_bids[0] = t_bg
            intr, val, dev, obs = self._gather_scene(store, gids, raw_bids, orth_human_g=None)

            m = np.zeros_like(obs)
            u = rng.random()
            if u < 0.45:
                active_slots = np.flatnonzero(obs.any(axis=(0, 1)))
                if len(active_slots) >= 2:
                    n_hide = 1 if len(active_slots) <= 3 else int(rng.integers(1, 3))
                    hide_s = rng.choice(active_slots, size=n_hide, replace=False)
                    k_b = min(N_BGS - 1, int(rng.integers(max(2, N_BGS // 3), max(3, N_BGS))))
                    b_sel = np.concatenate([[0], rng.choice(np.arange(1, N_BGS), size=k_b, replace=False)])
                    m[:, b_sel[:, None], hide_s[None, :]] = obs[:, b_sel[:, None], hide_s[None, :]]
            elif u < 0.75:
                has_kd = obs[:, :, 10].any()
                has_ko = obs[:, :, 7:10].any()
                k_b = min(N_BGS, int(rng.integers(max(3, N_BGS // 2), N_BGS + 1)))
                b_sel = rng.choice(np.arange(0, N_BGS), size=k_b, replace=False)
                if has_kd and (not has_ko or rng.random() < 0.5):
                    m[:, b_sel, 10] = obs[:, b_sel, 10]
                elif has_ko:
                    m[:, b_sel, 7:10] = obs[:, b_sel, 7:10]

            if not m.any():
                g_sel = rng.choice(np.arange(0, N_GENES), size=1, replace=False)
                k_b = min(N_BGS, int(rng.integers(max(2, N_BGS // 3), N_BGS + 1)))
                b_sel = rng.choice(np.arange(0, N_BGS), size=k_b, replace=False)
                m[np.ix_(g_sel, b_sel)] = obs[np.ix_(g_sel, b_sel)]
                if not m.any() and obs.any():
                    nz = np.argwhere(obs)
                    pick = nz[int(rng.integers(0, len(nz)))]
                    m[pick[0], pick[1], pick[2]] = True

            hidden_slots = m.any(axis=(0, 1))
            e_dim_mask = (EDGE_SLOT_DEPS & hidden_slots[None, :]).any(axis=1)
            em = np.broadcast_to(e_dim_mask[None, :], (N_EDGES, D_EDGE)).copy()
            if rng.random() < 0.5:
                em[0, 32:50] = True

            intr_b[i] = intr
            edge_mask[i] = em
            val_t[i] = val
            dev_t[i] = dev
            obs_t[i] = obs
            mask_r[i] = m
            gids_all[i] = gids
            tbg_all[i] = t_bg

        for sp_name, rows in sp_rows.items():
            idx = np.array(rows, dtype=np.int64)
            edge_t[idx] = self._compute_edges_species_batch(
                self.stores[sp_name],
                gids_all[idx],
                tbg_all[idx],
                val_t[idx],
                dev_t[idx],
                obs_t[idx],
                None,
                standardize=True,
            )

        obs_s = obs_t & (~mask_r)
        val_s = np.where(obs_s, val_t, 0.0)
        dev_s = np.where(obs_s, dev_t, 0.0)
        edge_s = np.where(edge_mask, 0.0, edge_t)

        return {
            "intr": torch.from_numpy(intr_b),
            "edge_s": torch.from_numpy(edge_s),
            "edge_t": torch.from_numpy(edge_t),
            "edge_mask": torch.from_numpy(edge_mask),
            "val_s": torch.from_numpy(val_s),
            "dev_s": torch.from_numpy(dev_s),
            "obs_s": torch.from_numpy(obs_s),
            "val_t": torch.from_numpy(val_t),
            "dev_t": torch.from_numpy(dev_t),
            "obs_t": torch.from_numpy(obs_t),
            "mask_r": torch.from_numpy(mask_r),
        }
