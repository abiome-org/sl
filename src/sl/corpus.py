"""Unified multi-species perturbation corpus, basal cell-state bank, and inductive universe for Principia."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from sl.data import DATA_DIR, ensure_data_links, load_split
from sl.features import EMBEDDING_REGISTRY, load_gene_sets, load_pair_edges

CACHE_DIR = DATA_DIR / "principia_cache"
CACHE_VERSION = "v2"

# Perturbation mode IDs (signed biological intervention semantics)
MODE_KO = 0      # CRISPR KO / deletion / tet-off
MODE_KD = 1      # shRNA / CRISPRi knockdown
MODE_OE = 2      # Overexpression / CRISPRa
MODE_DRUG = 3    # Small-molecule perturbation mapped to gene targets
MODE_DOUBLE = 4  # Combinatorial genetic double perturbation
NUM_MODES = 5

MAX_TARGETS = 6
MAX_COMBO_TARGETS = 4
PAIR_FEAT_DIM = 48
CELL_X0_DIM = 256
DOSAGE_DIM = 5
DOSAGE_SCALE = 4.0 / 127.0

# Transcriptional / proteomic perturbation corpora: (name, mode, species_hint)
PERT_CORPORA: list[tuple[str, int, str]] = [
    ("tahoe100m", MODE_DRUG, "human"),
    ("lincs_xpr_cell", MODE_KO, "human"),
    ("lincs_sh_cgs", MODE_KD, "human"),
    ("lincs_oe_cell", MODE_OE, "human"),
    ("lincs_xpr_gene", MODE_KO, "human"),
    ("lincs_sh_gene", MODE_KD, "human"),
    ("lincs_oe_gene", MODE_OE, "human"),
    ("xatlas_orion", MODE_KO, "human"),
    ("viperturb_gw", MODE_KO, "human"),
    ("replogle2022_k562_gwps", MODE_KD, "human"),
    ("replogle2022_rpe1", MODE_KD, "human"),
    ("replogle_nadig", MODE_KD, "human"),
    ("replogle2022_k562_essential", MODE_KD, "human"),
    ("feng2026_ipsc_gw", MODE_KO, "human"),
    ("feng2026_ipsc_targeted", MODE_KO, "human"),
    ("ipsc_kolf_pan", MODE_KO, "human"),
    ("ipsc_kolf_chromatin", MODE_KO, "human"),
    ("ipsc_kolf_metabolic", MODE_KO, "human"),
    ("creeds_human", MODE_KO, "human"),
    ("frangieh2021", MODE_KO, "human"),
    ("jiang2025", MODE_KO, "human"),
    ("tian2021_crispri", MODE_KD, "human"),
    ("tian2021_crispra", MODE_OE, "human"),
    ("adamson2016", MODE_KD, "human"),
    ("datlinger2017", MODE_KO, "human"),
    ("datlinger2021", MODE_KO, "human"),
    ("dixit2016", MODE_KO, "human"),
    ("papalexi2021", MODE_KO, "human"),
    ("shifrut2018", MODE_KO, "human"),
    ("vcc2025_h1", MODE_KO, "human"),
    ("norman2019", MODE_DOUBLE, "human"),
    ("wessels2023", MODE_DOUBLE, "human"),
    ("oeztuerk2022_pombe_proteome", MODE_KO, "spom"),
    ("spom_kinase_deletions_nitrogen", MODE_KO, "spom"),
    ("kemmeren2014_deleteome", MODE_KO, "scer"),
    ("holstege_doubles", MODE_DOUBLE, "scer"),
    ("hughes2000_rosetta", MODE_KO, "scer"),
    ("mnaimneh2004_tet", MODE_KO, "scer"),
    ("hu2007_tf_deletions", MODE_KO, "scer"),
    ("braberg2013_rnapii_expr", MODE_KO, "scer"),
    ("invivo_brain_gene", MODE_KO, "mmus"),
    ("creeds_mouse", MODE_KO, "mmus"),
]

# Viability / fitness landscape corpora (rows = contexts/conditions, cols = perturbed genes)
VIAB_CORPORA: list[tuple[str, str]] = [
    ("depmap_26q1", "human"),
    ("orcs_human", "human"),
    ("demeter2", "human"),
    ("projectscore", "human"),
    ("hart_tko", "human"),
    ("horlbeck2016_k562", "human"),
    ("yeastphenome_haphom", "scer"),
    ("yeastphenome_het", "scer"),
    ("hillenmeyer2008_chemgen", "scer"),
    ("costanzo2021_fitness", "scer"),
    ("orcs_yeast", "scer"),
    ("rodriguezlopez2023_phenomics", "spom"),
    ("orcs_mouse", "mmus"),
    ("orcs_fly", "dmel"),
]

# Context-specific human monotherapy pharmacology screens: (name, score_col)
# Lower score = more cell killing across all 5 corpora (matches DepMap Chronos sign).
MONO_CORPORA: list[tuple[str, str]] = [
    ("prism_primary_19q4", "lfc"),
    ("prism_secondary_19q4", "auc"),
    ("gdsc1", "ln_ic50"),
    ("gdsc2", "ln_ic50"),
    ("ctrpv2", "auc"),
]

# Compositional double-perturbation synergy / conditional epistasis corpora:
# (name, species, score_cols, sign_mult, mode) where sign_mult * score < 0 means synthetic lethal / synergistic killing.
COMBO_CORPORA: list[tuple[str, str, tuple[str, ...], float, int]] = [
    ("drugcomb", "human", ("zip",), -1.0, MODE_DRUG),
    ("gdsc_combos", "human", ("delta_auc",), -1.0, MODE_DRUG),
    ("nci_almanac", "human", ("combo_score",), -1.0, MODE_DRUG),
    ("costanzo2021_cond_gi", "scer", ("eps_cond",), 1.0, MODE_KO),
    ("guenole2013_cond_gi", "scer", ("s_mms", "s_cpt", "s_zeo"), 1.0, MODE_KO),
]

GEM_CORPORA: list[tuple[str, str]] = [
    ("human_gem", "human"),
    ("yeast_gem", "scer"),
    ("pombe_gem", "spom"),
    ("worm_gem", "cele"),
    ("fruitfly_gem", "dmel"),
    ("mouse_gem", "mmus"),
    ("bsub_iyo844", "bsub"),
]

SPECIES_LIST = ["human", "scer", "spom", "mmus", "bsub", "cele", "dmel"]
SP_TO_ID = {sp: i for i, sp in enumerate(SPECIES_LIST)}

AF_COLS = [
    "n_res", "plddt_mean", "plddt_median", "frac_lt50", "frac_50_70",
    "frac_70_90", "frac_ge90", "longest_disordered", "n_conf_segments",
    "rg", "rg_norm", "asphericity", "mean_neighbors", "rel_contact_order",
    "frac_helix", "frac_strand", "frac_coil",
]


def _l2_norm(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, np.maximum(n, 1e-8), dtype=np.float32)


def _norm_adj(n: int, edges: dict[tuple[str, str], float], g2i: dict[str, int]) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is None or ib is None or ia == ib or not math.isfinite(w) or w <= 0:
            continue
        rows.extend([ia, ib])
        cols.extend([ib, ia])
        vals.extend([float(w), float(w)])
    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    A = sparse.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    D = sparse.diags(inv_sqrt)
    return (D @ A @ D).tocsr()


def _resolve_cell_str(raw: str | None, alias_to_idx: dict[str, int]) -> int:
    """Resolve a human cell-line label or DepMap ACH ID into `1..N_cells` (0 = unmapped)."""
    if not raw:
        return 0
    s = str(raw).strip()
    if not s:
        return 0
    idx = alias_to_idx.get(s)
    if idx is not None:
        return idx
    if "|ACH-" in s:
        idx = alias_to_idx.get(s.split("|")[1].strip())
        if idx is not None:
            return idx
    head = s.split("|")[0].strip()
    norm = re.sub(r"[^A-Z0-9]", "", head.upper())
    if norm:
        idx = alias_to_idx.get(norm)
        if idx is not None:
            return idx
    # Fallback for strings like "A375 melanoma" or "HepG2/C3A"
    tok = re.split(r"[\s/]+", head)[0]
    norm_tok = re.sub(r"[^A-Z0-9]", "", tok.upper())
    if norm_tok:
        idx = alias_to_idx.get(norm_tok)
        if idx is not None:
            return idx
    return 0


def _load_raw_view_all(view_name: str, gene_keys: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Load raw unit-normalized embedding matrix aligned to `(species, gene_id)` keys."""
    fname, col = EMBEDDING_REGISTRY[view_name]
    p = DATA_DIR / "features" / fname
    key_to_i = {k: i for i, k in enumerate(gene_keys)}
    if not p.exists():
        return np.zeros((len(gene_keys), 1), dtype=np.float32), np.zeros(len(gene_keys), dtype=np.float32)

    df = pl.scan_parquet(p).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id", col]).collect()
    sps = df["species"].to_list()
    gids = df["gene_id"].to_list()
    vecs = df[col].to_list()
    dim = 0
    for v in vecs:
        if v is not None and len(v) > 0:
            dim = len(v)
            break
    if dim == 0:
        return np.zeros((len(gene_keys), 1), dtype=np.float32), np.zeros(len(gene_keys), dtype=np.float32)

    mat = np.zeros((len(gene_keys), dim), dtype=np.float32)
    cov = np.zeros(len(gene_keys), dtype=np.float32)
    for sp, g, v in zip(sps, gids, vecs):
        idx = key_to_i.get((sp, g))
        if idx is not None and v is not None and len(v) == dim:
            arr = np.asarray(v, dtype=np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            nm = float(np.linalg.norm(arr))
            if nm > 1e-8:
                mat[idx] = arr / nm
                cov[idx] = 1.0
    return mat, cov


def _fit_shared_svd(
    mat: np.ndarray,
    cov: np.ndarray,
    fit_mask: np.ndarray,
    species_ids: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Per-species mean-center using train genes only, then fit ONE shared cross-species SVD."""
    n, d = mat.shape
    if d <= 1 or cov.sum() < 10:
        return np.zeros((n, n_comp), dtype=np.float32)
    centered = mat.copy()
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        if m_sp.sum() == 0:
            continue
        m_fit = m_sp & fit_mask
        mu = centered[m_fit].mean(axis=0) if m_fit.sum() >= 16 else centered[m_sp].mean(axis=0)
        centered[m_sp] -= mu
        centered[m_sp] = _l2_norm(centered[m_sp])

    k = min(n_comp, d, max(1, int((fit_mask & (cov > 0.5)).sum()) - 1))
    svd = TruncatedSVD(n_components=k, random_state=0)
    fit_idx = np.flatnonzero(fit_mask & (cov > 0.5))
    svd.fit(centered[fit_idx])
    proj = svd.transform(centered).astype(np.float32)
    proj = np.where(cov[:, None] > 0.5, _l2_norm(proj), 0.0).astype(np.float32)
    if k < n_comp:
        out = np.zeros((n, n_comp), dtype=np.float32)
        out[:, :k] = proj
        return out
    return proj


def _load_per_species_svd(
    view_name: str,
    gene_keys: list[tuple[str, str]],
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load per-species embedding/SVD views (used in CV3; masked out in xspecies zero-shot)."""
    mat, cov = _load_raw_view_all(view_name, gene_keys)
    n, d = mat.shape
    out = np.zeros((n, n_comp), dtype=np.float32)
    if d <= 1:
        return out, cov
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        cnt = int(m_sp.sum())
        if cnt < 4:
            continue
        sub = mat[m_sp]
        if d <= n_comp:
            out[m_sp, :d] = _l2_norm(sub)
        else:
            m_fit = m_sp & fit_mask
            fit_rows = mat[m_fit] if int(m_fit.sum()) >= n_comp + 4 else sub
            k = min(n_comp, d, fit_rows.shape[0] - 1)
            svd = TruncatedSVD(n_components=k, random_state=0).fit(fit_rows)
            out[m_sp, :k] = _l2_norm(svd.transform(sub).astype(np.float32))
    return out, cov


def _load_shared_euk_evo(
    prefix: str,
    mat_fname: str,
    gene_keys: list[tuple[str, str]],
    key_to_i: dict[tuple[str, str], int],
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build shared-Eukaryota evolutionary SVD aligned on exact common taxon/branch units."""
    evo_dir = DATA_DIR / "evo"
    euk_sps = ["human", "scer", "spom", "cele"]
    avail = []
    unit_lists: dict[str, list[str]] = {}
    for sp in euk_sps:
        dp = evo_dir / f"{prefix}_{sp}_eukaryota"
        if (dp / mat_fname).exists() and (dp / "units.parquet").exists() and (dp / "genes.parquet").exists():
            avail.append(sp)
            unit_lists[sp] = pl.read_parquet(dp / "units.parquet")["unit"].cast(pl.String).to_list()

    n_genes = len(gene_keys)
    if len(avail) < 2:
        z = np.zeros((n_genes, n_comp), dtype=np.float32)
        z1 = np.zeros(n_genes, dtype=np.float32)
        return z, z1, z1, z1

    # Align rows strictly on the intersection of taxon/branch IDs across all available species
    common_units = sorted(set.intersection(*(set(unit_lists[sp]) for sp in avail)))
    n_u = len(common_units)
    raw = np.zeros((n_genes, n_u), dtype=np.float32)
    cov = np.zeros(n_genes, dtype=np.float32)
    frac_stat = np.zeros(n_genes, dtype=np.float32)
    rate_stat = np.zeros(n_genes, dtype=np.float32)

    for sp in avail:
        dp = evo_dir / f"{prefix}_{sp}_eukaryota"
        u2r = {u: i for i, u in enumerate(unit_lists[sp])}
        row_order = np.array([u2r[u] for u in common_units], dtype=np.int32)
        M = sparse.load_npz(dp / mat_fname).tocsr()[row_order].tocsc()  # (n_u, G_sp)
        gdf = pl.read_parquet(dp / "genes.parquet")
        genes_sp = gdf["gene"].to_list()
        rates_sp = gdf["ml_loss_rate"].to_numpy().astype(np.float32) if "ml_loss_rate" in gdf.columns else None

        col_idx_list = []
        glob_idx_list = []
        for ci, g in enumerate(genes_sp):
            gi = key_to_i.get((sp, g)) if g else None
            if gi is not None:
                col_idx_list.append(ci)
                glob_idx_list.append(gi)
        if not col_idx_list:
            continue
        sub = M[:, col_idx_list].toarray().T.astype(np.float32)  # (G_mapped, n_u)
        glob_arr = np.asarray(glob_idx_list, dtype=np.int32)
        frac_stat[glob_arr] = sub.mean(axis=1)
        if rates_sp is not None:
            rv = np.nan_to_num(rates_sp[col_idx_list], nan=0.0, posinf=0.0, neginf=0.0)
            rate_stat[glob_arr] = np.log1p(np.maximum(0.0, rv))
        # Unit-normalize nonzero profiles while marking all mapped genes covered
        raw[glob_arr] = _l2_norm(sub)
        cov[glob_arr] = 1.0

    svd_proj = _fit_shared_svd(raw, cov, fit_mask, species_ids, n_comp)
    return svd_proj, cov, frac_stat, rate_stat


def _load_drug_targets() -> dict[str, list[str]]:
    p = DATA_DIR / "outcomes" / "drug_targets" / "table.parquet"
    if not p.exists():
        return {}
    df = pl.read_parquet(p).filter(pl.col("species") == "human")
    out: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    if "primary" in df.columns:
        df = df.sort("primary", descending=True)
    for dn, ga in zip(df["drug_name"].to_list(), df["gene_a"].to_list()):
        if not dn or not ga:
            continue
        key = dn.lower().strip()
        s = seen.setdefault(key, set())
        if ga not in s and len(s) < MAX_TARGETS:
            s.add(ga)
            out.setdefault(key, []).append(ga)
    return out


def _build_cell_state_bank(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
    n_genes: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Build 1,186-row human basal cell-state bank (row 0 = pan-cancer/unmapped, 1..N = DepMap x0)."""
    x0_path = DATA_DIR / "x0_human.npz"
    if not x0_path.exists():
        empty_bank = {
            "cell_x0": np.zeros((1, CELL_X0_DIM), dtype=np.float32),
            "cell_lineage_id": np.zeros(1, dtype=np.int32),
            "cell_lesion_indptr": np.zeros(2, dtype=np.int32),
            "cell_lesion_gids": np.zeros(0, dtype=np.int32),
            "gene_to_hslot": np.zeros(n_genes, dtype=np.int32),
            "cell_dosage_i8": np.zeros((1, 1, 4), dtype=np.int8),
            "n_lineages": 1,
            "n_cells": 1,
        }
        return empty_bank, {}

    z = np.load(x0_path, allow_pickle=True)
    x0_ids = [str(x) for x in z["ids"]]
    n_x0 = len(x0_ids)
    n_cells = n_x0 + 1  # row 0 = pan-cancer/default, rows 1..n_x0 = real DepMap cell lines
    id_to_cidx = {mid: i + 1 for i, mid in enumerate(x0_ids)}
    alias_to_cidx: dict[str, int] = dict(id_to_cidx)

    # Gather rich cell-line name aliases from DepMap / DEMETER2 / ProjectScore metadata
    lin_map: dict[str, str] = {}
    for vname in ("depmap_26q1", "demeter2", "projectscore"):
        op = DATA_DIR / "outcomes" / vname / "obs.parquet"
        if not op.exists():
            continue
        od = pl.read_parquet(op)
        for r in od.iter_rows(named=True):
            mid = str(r.get("ModelID") or "").strip()
            cidx = id_to_cidx.get(mid)
            if cidx is None:
                continue
            lin = r.get("OncotreeLineage") or r.get("lineage")
            if lin and mid not in lin_map:
                lin_map[mid] = str(lin).strip()
            for col in ("CellLineName", "StrippedCellLineName", "cell"):
                v = r.get(col)
                if v:
                    s = re.sub(r"[^A-Z0-9]", "", str(v).upper())
                    if s:
                        alias_to_cidx.setdefault(s, cidx)
                        if s.startswith("NCI") and len(s) > 4:
                            alias_to_cidx.setdefault(s[3:], cidx)

    # Human gene slot indexing for compact GPU-resident per-cell dosage lookup (cell_idx, hslot) -> 4 int8s
    h_genes = sorted(g for (sp, g) in key_to_i if sp == "human")
    gene_to_hslot = np.zeros(n_genes, dtype=np.int32)
    hgene_to_slot: dict[str, int] = {}
    for slot_i, g in enumerate(h_genes, start=1):
        hgene_to_slot[g] = slot_i
        gene_to_hslot[key_to_i[("human", g)]] = slot_i
    n_hslots = len(h_genes) + 1  # slot 0 = non-human / unmapped
    cell_dosage_i8 = np.zeros((n_cells, n_hslots, 4), dtype=np.int8)

    def _quant(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(arr / DOSAGE_SCALE), -127, 127).astype(np.int8)

    # 1. Basal expression SVD (128d) strictly using train-split (split==0) genes + per-cell dosage ch 0
    ex_genes = [str(g) for g in z["expression_genes"]]
    ex_raw = np.asarray(z["expression_values"], dtype=np.float32)  # (n_x0, G_ex)
    ex_train_cols = [
        ci for ci, g in enumerate(ex_genes)
        if ("human", g) in key_to_i and int(gene_splits[key_to_i[("human", g)]]) == 0
    ]
    ex_fin = np.isfinite(ex_raw)
    ex_tr_vals = ex_raw[:, ex_train_cols]
    ex_tr_fin = ex_tr_vals[np.isfinite(ex_tr_vals)]
    ex_mu = float(ex_tr_fin.mean()) if len(ex_tr_fin) else 0.0
    ex_sd = max(float(ex_tr_fin.std()), 1e-4) if len(ex_tr_fin) else 1.0
    ex_z = np.where(ex_fin, np.clip((ex_raw - ex_mu) / ex_sd, -4.0, 4.0), 0.0).astype(np.float32)

    ex_col_slots = [(ci, hgene_to_slot[g]) for ci, g in enumerate(ex_genes) if g in hgene_to_slot]
    if ex_col_slots:
        c_src = np.array([a for a, _ in ex_col_slots], dtype=np.int32)
        c_dst = np.array([b for _, b in ex_col_slots], dtype=np.int32)
        cell_dosage_i8[1:, c_dst, 0] = _quant(ex_z[:, c_src])

    ex_sub = ex_z[:, ex_train_cols]
    ex_sub = ex_sub - ex_sub.mean(axis=0, keepdims=True)
    k_ex = min(128, ex_sub.shape[0] - 1, ex_sub.shape[1] - 1)
    ex_128 = np.zeros((n_cells, 128), dtype=np.float32)
    if k_ex >= 4:
        ex_128[1:, :k_ex] = _l2_norm(TruncatedSVD(n_components=k_ex, random_state=0).fit_transform(ex_sub).astype(np.float32))

    # 2. Basal copy-number SVD (64d) strictly using train-split genes + per-cell dosage ch 1
    cn_64 = np.zeros((n_cells, 64), dtype=np.float32)
    if "copy_number_values" in z and "copy_number_genes" in z:
        cn_genes = [str(g) for g in z["copy_number_genes"]]
        cn_raw = np.asarray(z["copy_number_values"], dtype=np.float32)
        cn_train_cols = [
            ci for ci, g in enumerate(cn_genes)
            if ("human", g) in key_to_i and int(gene_splits[key_to_i[("human", g)]]) == 0
        ]
        cn_fin = np.isfinite(cn_raw)
        cn_tr_vals = cn_raw[:, cn_train_cols]
        cn_tr_fin = cn_tr_vals[np.isfinite(cn_tr_vals)]
        cn_mu = float(cn_tr_fin.mean()) if len(cn_tr_fin) else 1.0
        cn_sd = max(float(cn_tr_fin.std()), 1e-4) if len(cn_tr_fin) else 1.0
        cn_z = np.where(cn_fin, np.clip((cn_raw - cn_mu) / cn_sd, -4.0, 4.0), 0.0).astype(np.float32)

        cn_col_slots = [(ci, hgene_to_slot[g]) for ci, g in enumerate(cn_genes) if g in hgene_to_slot]
        if cn_col_slots:
            c_src = np.array([a for a, _ in cn_col_slots], dtype=np.int32)
            c_dst = np.array([b for _, b in cn_col_slots], dtype=np.int32)
            cell_dosage_i8[1:, c_dst, 1] = _quant(cn_z[:, c_src])

        cn_sub = cn_z[:, cn_train_cols]
        cn_sub = cn_sub - cn_sub.mean(axis=0, keepdims=True)
        k_cn = min(64, cn_sub.shape[0] - 1, cn_sub.shape[1] - 1)
        if k_cn >= 4:
            cn_64[1:, :k_cn] = _l2_norm(TruncatedSVD(n_components=k_cn, random_state=0).fit_transform(cn_sub).astype(np.float32))

    # 3. CCLE/DepMap somatic alterations (inact + mut_dam): 64d SVD (train genes) + ch 2/3 + natural lesions
    som_64 = np.zeros((n_cells, 64), dtype=np.float32)
    lesion_lists: list[list[int]] = [[] for _ in range(n_cells)]
    ccle_dir = DATA_DIR / "evo" / "ccle_depmap"
    if (ccle_dir / "units.parquet").exists() and (ccle_dir / "inact.npz").exists():
        cu = pl.read_parquet(ccle_dir / "units.parquet")
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        inact_m = sparse.load_npz(ccle_dir / "inact.npz").tocsr()
        mut_m = sparse.load_npz(ccle_dir / "mut_dam.npz").tocsr() if (ccle_dir / "mut_dam.npz").exists() else None

        unit_to_r = {str(u): i for i, u in enumerate(cu["unit"].to_list())}
        if "lineage" in cu.columns:
            for u, lin in zip(cu["unit"].to_list(), cu["lineage"].to_list()):
                if u and lin:
                    lin_map.setdefault(str(u), str(lin).strip())

        matched_cidx = []
        matched_r = []
        for mid, cidx in id_to_cidx.items():
            ri = unit_to_r.get(mid)
            if ri is not None:
                matched_cidx.append(cidx)
                matched_r.append(ri)

        if matched_r:
            inact_sub = inact_m[matched_r]
            mut_sub = mut_m[matched_r] if mut_m is not None else None
            # Map somatic columns to human dosage slots + record strictly train-split natural biallelic lesions
            col_to_slot = np.array([hgene_to_slot.get(g, 0) for g in cg], dtype=np.int32)
            col_to_glob = np.array([key_to_i.get(("human", g), -1) for g in cg], dtype=np.int32)
            train_som_cols = np.array([
                ci for ci in range(len(cg))
                if col_to_glob[ci] >= 0 and int(gene_splits[col_to_glob[ci]]) == 0
            ], dtype=np.int32)

            inact_coo = inact_sub.tocoo()
            for r_loc, c_loc in zip(inact_coo.row, inact_coo.col):
                cidx = matched_cidx[r_loc]
                sl = int(col_to_slot[c_loc])
                if sl > 0:
                    cell_dosage_i8[cidx, sl, 2] = 127
                gi = int(col_to_glob[c_loc])
                if gi >= 0 and int(gene_splits[gi]) == 0:
                    lesion_lists[cidx].append(gi)

            if mut_sub is not None:
                mut_coo = mut_sub.tocoo()
                for r_loc, c_loc in zip(mut_coo.row, mut_coo.col):
                    sl = int(col_to_slot[c_loc])
                    if sl > 0:
                        cell_dosage_i8[matched_cidx[r_loc], sl, 3] = 127

            if len(train_som_cols) >= 16:
                comb = inact_sub[:, train_som_cols].astype(np.float32)
                if mut_sub is not None:
                    comb = comb + 0.5 * mut_sub[:, train_som_cols].astype(np.float32)
                k_som = min(64, comb.shape[0] - 1, comb.shape[1] - 1)
                if k_som >= 4:
                    proj_s = TruncatedSVD(n_components=k_som, random_state=0).fit_transform(comb).astype(np.float32)
                    som_64[np.asarray(matched_cidx, dtype=np.int32), :k_som] = _l2_norm(proj_s)

    cell_x0 = np.concatenate([ex_128, cn_64, som_64], axis=1).astype(np.float32)
    cell_x0[0] = 0.0

    # Lineage vocabulary
    uniq_lin = sorted(set(lin_map.values()))
    lin_to_id = {ln: i + 1 for i, ln in enumerate(uniq_lin)}
    cell_lineage_id = np.zeros(n_cells, dtype=np.int32)
    for mid, cidx in id_to_cidx.items():
        ln = lin_map.get(mid)
        if ln:
            cell_lineage_id[cidx] = lin_to_id[ln]

    # Pack natural lesions into CSR arrays
    indptr = np.zeros(n_cells + 1, dtype=np.int32)
    flat_les: list[int] = []
    for cidx in range(n_cells):
        uniq_l = sorted(set(lesion_lists[cidx]))
        flat_les.extend(uniq_l)
        indptr[cidx + 1] = len(flat_les)

    bank = {
        "cell_x0": cell_x0,
        "cell_lineage_id": cell_lineage_id,
        "cell_lesion_indptr": indptr,
        "cell_lesion_gids": np.asarray(flat_les, dtype=np.int32),
        "gene_to_hslot": gene_to_hslot,
        "cell_dosage_i8": cell_dosage_i8,
        "n_lineages": len(uniq_lin) + 1,
        "n_cells": n_cells,
    }
    return bank, alias_to_cidx


def build_principia_cache(force: bool = False) -> Path:
    """Build shared gene universe, cell-state bank, and leak-free FP16 perturbation/viability/pharmacology cache."""
    ensure_data_links()
    meta_path = CACHE_DIR / "meta.json"
    if meta_path.exists() and not force:
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("version") == CACHE_VERSION:
                return CACHE_DIR
        except Exception:
            pass

    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "corpora").mkdir(exist_ok=True)
    (CACHE_DIR / "viab").mkdir(exist_ok=True)

    # 1. Gather complete multi-species gene vocabulary across SLB 1 splits, families, and perturbation/viability corpora
    gene_set: set[tuple[str, str]] = set()
    fam_df = pl.read_parquet(DATA_DIR / "slb1" / "families.parquet")
    gene_split_map: dict[tuple[str, str], int] = {}
    split_code = {"train": 0, "val": 1, "test": 2}
    for sp, g, s in zip(fam_df["species"].to_list(), fam_df["gene"].to_list(), fam_df["split"].to_list()):
        if sp in SP_TO_ID and g:
            gene_set.add((sp, g))
            gene_split_map[(sp, g)] = split_code.get(s, 0)

    for split_name in ("train", "val", "test"):
        sdf = load_split(split_name)
        sc = split_code[split_name]
        for sp, ga, gb in zip(sdf["species"].to_list(), sdf["gene_a"].to_list(), sdf["gene_b"].to_list()):
            if sp in SP_TO_ID:
                gene_set.add((sp, ga))
                gene_set.add((sp, gb))
                gene_split_map.setdefault((sp, ga), sc)
                gene_split_map.setdefault((sp, gb), sc)

    out_dir = DATA_DIR / "outcomes"
    drug_targets = _load_drug_targets()

    for cname, mode, sp_hint in PERT_CORPORA:
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp in SP_TO_ID and "gene" in var.columns:
            for g in var["gene"].drop_nulls().to_list():
                gene_set.add((vsp, g))
        osp = obs["species"][0] if "species" in obs.columns and obs.height > 0 else sp_hint
        if osp in SP_TO_ID:
            if "gene_a" in obs.columns:
                for g in obs["gene_a"].drop_nulls().to_list():
                    gene_set.add((osp, g))
            if "gene_b" in obs.columns:
                for g in obs["gene_b"].drop_nulls().to_list():
                    gene_set.add((osp, g))
            if mode == MODE_DRUG and "drug" in obs.columns:
                for d in obs["drug"].drop_nulls().unique().to_list():
                    for tg in drug_targets.get(d.lower().strip(), []):
                        gene_set.add((osp, tg))

    for vname, sp_hint in VIAB_CORPORA:
        vp = out_dir / vname
        if not (vp / "X.npy").exists():
            continue
        var = pl.read_parquet(vp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp in SP_TO_ID and "gene" in var.columns:
            for g in var["gene"].drop_nulls().to_list():
                gene_set.add((vsp, g))

    ccle_g_p = DATA_DIR / "evo" / "ccle_depmap" / "genes.parquet"
    if ccle_g_p.exists():
        for g in pl.read_parquet(ccle_g_p)["gene"].drop_nulls().to_list():
            gene_set.add(("human", g))

    gene_keys = sorted(gene_set)
    n_genes = len(gene_keys)
    key_to_i = {k: i for i, k in enumerate(gene_keys)}
    species_ids = np.array([SP_TO_ID[sp] for sp, _ in gene_keys], dtype=np.int16)
    gene_splits = np.array([gene_split_map.get(k, 0) for k in gene_keys], dtype=np.int8)
    # Fit SVDs and scalers strictly on non-holdout (split == 0) genes
    fit_mask = gene_splits == 0

    print(
        f"[corpus] Gene universe: {n_genes:,d} genes across {len(SPECIES_LIST)} species "
        f"(train={int((gene_splits==0).sum()):,d}, val={int((gene_splits==1).sum()):,d}, test={int((gene_splits==2).sum()):,d})"
    )

    # 2. Build basal cell-state bank (1,185 DepMap lines + row 0 pan-cancer/default)
    cell_bank, alias_to_cidx = _build_cell_state_bank(key_to_i, gene_splits, n_genes)
    np.savez(
        CACHE_DIR / "cell_states.npz",
        cell_x0=cell_bank["cell_x0"],
        cell_lineage_id=cell_bank["cell_lineage_id"],
        cell_lesion_indptr=cell_bank["cell_lesion_indptr"],
        cell_lesion_gids=cell_bank["cell_lesion_gids"],
        gene_to_hslot=cell_bank["gene_to_hslot"],
        cell_dosage_i8=cell_bank["cell_dosage_i8"],
    )
    (CACHE_DIR / "cell_alias_map.json").write_text(json.dumps(alias_to_cidx))
    n_les_cells = int((np.diff(cell_bank["cell_lesion_indptr"]) > 0).sum())
    print(
        f"[corpus] Built cell-state bank: {cell_bank['n_cells']-1} human cell lines, "
        f"{cell_bank['n_lineages']-1} lineages, {n_les_cells} cells with train-split natural lesions "
        f"({len(cell_bank['cell_lesion_gids']):,d} lesions), dosage={cell_bank['cell_dosage_i8'].shape}"
    )

    # 3. Universal cross-species embeddings (identical coordinates across all species)
    esmc_raw, esmc_cov = _load_raw_view_all("esmc_6b", gene_keys)
    esmc_128 = _fit_shared_svd(esmc_raw, esmc_cov, fit_mask, species_ids, 128)
    del esmc_raw

    saprot_raw, saprot_cov = _load_raw_view_all("saprot_1b", gene_keys)
    saprot_64 = _fit_shared_svd(saprot_raw, saprot_cov, fit_mask, species_ids, 64)
    del saprot_raw

    harrier_raw, harrier_cov = _load_raw_view_all("harrier_0p6b", gene_keys)
    harrier_64 = _fit_shared_svd(harrier_raw, harrier_cov, fit_mask, species_ids, 64)
    del harrier_raw

    qwen_raw, qwen_cov = _load_raw_view_all("qwen3_4b_256", gene_keys)
    qwen_64 = _fit_shared_svd(qwen_raw, qwen_cov, fit_mask, species_ids, 64)
    del qwen_raw

    medcpt_raw, medcpt_cov = _load_raw_view_all("medcpt", gene_keys)
    medcpt_64 = _fit_shared_svd(medcpt_raw, medcpt_cov, fit_mask, species_ids, 64)
    del medcpt_raw

    # AlphaFold 3D structural descriptors (17d standardized on train genes + coverage)
    af_mat = np.zeros((n_genes, len(AF_COLS)), dtype=np.float32)
    af_cov = np.zeros(n_genes, dtype=np.float32)
    af_path = DATA_DIR / "features" / "structure_af.parquet"
    if af_path.exists():
        af_df = pl.scan_parquet(af_path).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id"] + AF_COLS).collect()
        vals = af_df.select(AF_COLS).to_numpy().astype(np.float32)
        for row_i, (sp, g) in enumerate(zip(af_df["species"].to_list(), af_df["gene_id"].to_list())):
            idx = key_to_i.get((sp, g))
            if idx is not None:
                af_mat[idx] = np.nan_to_num(vals[row_i], nan=0.0, posinf=0.0, neginf=0.0)
                af_cov[idx] = 1.0
        af_fit = fit_mask & (af_cov > 0.5)
        if af_fit.sum() > 16:
            mu = af_mat[af_fit].mean(axis=0)
            sd = np.maximum(af_mat[af_fit].std(axis=0), 1e-6)
            af_mat = np.where(af_cov[:, None] > 0.5, np.clip((af_mat - mu) / sd, -5.0, 5.0), 0.0).astype(np.float32)

    # 4. Inductive 1-hop & 2-hop biological graph context over universal esmc/harrier features
    ppi_ctx = np.zeros((n_genes, 96), dtype=np.float32)
    str_ctx = np.zeros((n_genes, 96), dtype=np.float32)
    para_ctx = np.zeros((n_genes, 64), dtype=np.float32)
    hop2_ctx = np.zeros((n_genes, 64), dtype=np.float32)
    deg_feats = np.zeros((n_genes, 6), dtype=np.float32)

    base_96 = np.concatenate([esmc_128[:, :64], harrier_64[:, :32]], axis=1)
    base_64 = esmc_128[:, :64]

    for sp_id, sp in enumerate(SPECIES_LIST):
        sp_idx = np.flatnonzero(species_ids == sp_id)
        if len(sp_idx) == 0:
            continue
        sp_genes = [gene_keys[i][1] for i in sp_idx]
        g2local = {g: j for j, g in enumerate(sp_genes)}
        n_sp = len(sp_idx)

        A_ppi = _norm_adj(n_sp, load_pair_edges(sp, "ppi"), g2local)
        A_str = _norm_adj(n_sp, load_pair_edges(sp, "string"), g2local)
        para_edges = load_pair_edges(sp, "paralog")
        diam_edges = load_pair_edges(sp, "diamond")
        merged_para = dict(para_edges)
        for k, v in diam_edges.items():
            merged_para[k] = max(merged_para.get(k, 0.0), v)
        A_para = _norm_adj(n_sp, merged_para, g2local)

        b96 = base_96[sp_idx]
        b64 = base_64[sp_idx]
        p1 = A_ppi @ b96
        s1 = A_str @ b96
        pa1 = A_para @ b64
        h2 = 0.5 * (A_ppi @ (A_ppi @ b64)) + 0.5 * (A_para @ (A_ppi @ b64))

        ppi_ctx[sp_idx] = _l2_norm(p1)
        str_ctx[sp_idx] = _l2_norm(s1)
        para_ctx[sp_idx] = _l2_norm(pa1)
        hop2_ctx[sp_idx] = _l2_norm(h2)

        go_sets = load_gene_sets(sp, "go")
        cpx_sets = load_gene_sets(sp, "complexes")
        deg_ppi = np.log1p(np.diff(A_ppi.indptr).astype(np.float32))
        deg_str = np.log1p(np.diff(A_str.indptr).astype(np.float32))
        deg_par = np.log1p(np.diff(A_para.indptr).astype(np.float32))
        deg_go = np.log1p(np.array([len(go_sets.get(g, ())) for g in sp_genes], dtype=np.float32))
        deg_cpx = np.log1p(np.array([len(cpx_sets.get(g, ())) for g in sp_genes], dtype=np.float32))
        max_para = np.zeros(n_sp, dtype=np.float32)
        for (a, b), w in merged_para.items():
            ia, ib = g2local.get(a), g2local.get(b)
            if ia is not None and ib is not None:
                if w > max_para[ia]:
                    max_para[ia] = w
                if w > max_para[ib]:
                    max_para[ib] = w
        deg_feats[sp_idx] = np.stack([deg_ppi, deg_str, deg_par, deg_go, deg_cpx, max_para], axis=1)

    d_mu = deg_feats[fit_mask].mean(axis=0)
    d_sd = np.maximum(deg_feats[fit_mask].std(axis=0), 1e-6)
    deg_feats = np.clip((deg_feats - d_mu) / d_sd, -5.0, 5.0).astype(np.float32)

    cov_flags = np.stack([esmc_cov, saprot_cov, harrier_cov, qwen_cov, medcpt_cov, af_cov], axis=1).astype(np.float32)

    # 5. Universal shared-Eukaryota evolutionary profiles + FBA GEM metabolic essentiality
    phylo_64, phylo_cov, frac_abs, _ = _load_shared_euk_evo(
        "phylo", "absent.npz", gene_keys, key_to_i, species_ids, fit_mask, 64
    )
    loss_32, loss_cov, _, log_loss_rate = _load_shared_euk_evo(
        "loss", "loss.npz", gene_keys, key_to_i, species_ids, fit_mask, 32
    )
    evo_cov = np.maximum(phylo_cov, loss_cov)
    for arr, cm in ((frac_abs, phylo_cov), (log_loss_rate, loss_cov)):
        fm = fit_mask & (cm > 0.5)
        if fm.sum() > 16:
            m0, s0 = float(arr[fm].mean()), max(float(arr[fm].std()), 1e-4)
            arr[:] = np.where(cm > 0.5, np.clip((arr - m0) / s0, -4.0, 4.0), 0.0).astype(np.float32)

    fba_ratio = np.zeros(n_genes, dtype=np.float32)
    fba_ess = np.zeros(n_genes, dtype=np.float32)
    fba_cov = np.zeros(n_genes, dtype=np.float32)
    for gname, gsp in GEM_CORPORA:
        kp = out_dir / gname / "ko.parquet"
        if not kp.exists():
            continue
        gdf = pl.read_parquet(kp).group_by("gene").agg([
            pl.col("ratio").cast(pl.Float64).mean().alias("ratio"),
            pl.col("essential").cast(pl.Float64).max().alias("ess"),
        ])
        for g, rv, ev in zip(gdf["gene"].to_list(), gdf["ratio"].to_list(), gdf["ess"].to_list()):
            gi = key_to_i.get((gsp, g))
            if gi is not None:
                if rv is not None and math.isfinite(rv):
                    fba_ratio[gi] = float(np.clip(rv, 0.0, 1.0))
                if ev is not None and math.isfinite(ev):
                    fba_ess[gi] = float(np.clip(ev, 0.0, 1.0))
                fba_cov[gi] = 1.0

    evo_fba_scalars = np.stack([frac_abs, log_loss_rate, fba_ratio, fba_ess], axis=1).astype(np.float32)
    evo_fba_cov = np.stack([evo_cov, fba_cov], axis=1).astype(np.float32)

    # Universal block (835d): identical coordinate semantics across all species
    X_univ = np.concatenate(
        [
            esmc_128, saprot_64, harrier_64, qwen_64, medcpt_64, af_mat,
            ppi_ctx, str_ctx, para_ctx, hop2_ctx, deg_feats, cov_flags,
            phylo_64, loss_32, evo_fba_scalars, evo_fba_cov,
        ],
        axis=1,
    ).astype(np.float32)

    # 6. Per-species block (352d): active in CV3/LOAO, zeroed in xspecies zero-shot
    go_64, _ = _load_per_species_svd("go_svd", gene_keys, species_ids, fit_mask, 64)
    dom_32, _ = _load_per_species_svd("domain_svd", gene_keys, species_ids, fit_mask, 32)
    expr_32 = np.zeros((n_genes, 32), dtype=np.float32)
    for sp_name, vname in [("human", "expr_gtex"), ("scer", "expr_scer_ymc"), ("spom", "expr_spom_cc")]:
        e_mat, _ = _load_per_species_svd(vname, gene_keys, species_ids, fit_mask, 32)
        m = species_ids == SP_TO_ID[sp_name]
        expr_32[m] = e_mat[m]
    state_64, _ = _load_per_species_svd("state_se600m", gene_keys, species_ids, fit_mask, 64)
    tahoe_64, _ = _load_per_species_svd("tahoe_x1_3b", gene_keys, species_ids, fit_mask, 64)
    gf_64, _ = _load_per_species_svd("geneformer_v2", gene_keys, species_ids, fit_mask, 64)
    expr2_32 = np.zeros((n_genes, 32), dtype=np.float32)
    for sp_name, vname in [("human", "expr_ts"), ("spom", "expr_spom_segregants")]:
        e2_mat, _ = _load_per_species_svd(vname, gene_keys, species_ids, fit_mask, 32)
        m = species_ids == SP_TO_ID[sp_name]
        expr2_32[m] = e2_mat[m]
    X_spec = np.concatenate([go_64, dom_32, expr_32, state_64, tahoe_64, gf_64, expr2_32], axis=1).astype(np.float32)

    np.save(CACHE_DIR / "X_univ.npy", X_univ)
    np.save(CACHE_DIR / "X_spec.npy", X_spec)
    np.save(CACHE_DIR / "species_ids.npy", species_ids)
    np.save(CACHE_DIR / "gene_splits.npy", gene_splits)
    pl.DataFrame({
        "gene_idx": np.arange(n_genes, dtype=np.int32),
        "species": [sp for sp, _ in gene_keys],
        "gene_id": [g for _, g in gene_keys],
        "split": gene_splits,
    }).write_parquet(CACHE_DIR / "genes.parquet")
    print(f"[corpus] Saved inductive gene features: X_univ={X_univ.shape}, X_spec={X_spec.shape} in {time.perf_counter()-t0:.1f}s")

    # 7. Pack standardized FP16 perturbation trajectories with strict CV3 family splits & real cell_idx
    context_vocab: dict[str, int] = {"<unk>": 0}
    pert_meta: list[dict[str, Any]] = []
    tot_tr_rows = 0
    tot_va_rows = 0
    tot_entries = 0
    tot_pert_mapped_cells = 0

    for cid, (cname, mode, sp_hint) in enumerate(PERT_CORPORA):
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        X_raw = np.load(cp / "X.npy", mmap_mode="r")
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        osp = obs["species"][0] if "species" in obs.columns and obs.height > 0 else sp_hint
        if vsp not in SP_TO_ID or osp not in SP_TO_ID:
            continue

        col_keep = []
        col_gids = []
        seen_c: set[int] = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = key_to_i.get((vsp, g)) if g else None
            if gi is not None and gi not in seen_c:
                seen_c.add(gi)
                col_keep.append(ci)
                col_gids.append(gi)
        if len(col_keep) < 32:
            continue
        col_keep_arr = np.asarray(col_keep, dtype=np.int32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)

        ga_list = obs["gene_a"].to_list() if "gene_a" in obs.columns else [None] * obs.height
        gb_list = obs["gene_b"].to_list() if "gene_b" in obs.columns else [None] * obs.height
        pt_list = obs["pert_type"].to_list() if "pert_type" in obs.columns else [None] * obs.height
        drug_list = obs["drug"].to_list() if "drug" in obs.columns else [None] * obs.height
        dose_list = obs["dose_um"].to_list() if "dose_um" in obs.columns else [0.0] * obs.height
        cell_list = obs["cell"].to_list() if "cell" in obs.columns else [cname] * obs.height

        row_keep = []
        row_targets = []
        row_modes = []
        row_doses = []
        row_ctxs = []
        row_cidxs = []
        row_splits = []

        for ri in range(obs.height):
            pt = str(pt_list[ri] or "").lower()
            if pt == "control":
                continue
            tgs: list[int] = []
            rmode = mode
            if mode == MODE_DRUG:
                dn = drug_list[ri]
                if dn:
                    for tg in drug_targets.get(str(dn).lower().strip(), []):
                        gi = key_to_i.get((osp, tg))
                        if gi is not None and gi not in tgs:
                            tgs.append(gi)
            else:
                ga = ga_list[ri]
                gb = gb_list[ri]
                if ga:
                    gi = key_to_i.get((osp, ga))
                    if gi is not None:
                        tgs.append(gi)
                if gb:
                    gj = key_to_i.get((osp, gb))
                    if gj is not None and gj not in tgs:
                        tgs.append(gj)
                if len(tgs) >= 2:
                    rmode = MODE_DOUBLE
                elif mode == MODE_DOUBLE and len(tgs) == 1:
                    rmode = MODE_KO
            if not tgs:
                continue
            tgs = tgs[:MAX_TARGETS]

            # Strict CV3 split: exclude test-family perturbations (split==2), hold out val-family (split==1)
            splits_t = [int(gene_splits[g]) for g in tgs]
            if any(s == 2 for s in splits_t):
                continue
            rsplit = 1 if any(s == 1 for s in splits_t) else 0

            pad = tgs + [-1] * (MAX_TARGETS - len(tgs))
            c_str = cell_list[ri]
            ctx_str = f"{cname}:{c_str or 'default'}"
            if ctx_str not in context_vocab:
                context_vocab[ctx_str] = len(context_vocab)
            cidx = _resolve_cell_str(c_str, alias_to_cidx) if osp == "human" else 0
            dv = dose_list[ri]
            dose_f = float(math.log1p(max(0.0, float(dv)))) if (dv is not None and math.isfinite(float(dv))) else 0.0

            row_keep.append(ri)
            row_targets.append(pad)
            row_modes.append(rmode)
            row_doses.append(dose_f)
            row_ctxs.append(context_vocab[ctx_str])
            row_cidxs.append(cidx)
            row_splits.append(rsplit)

        if len(row_keep) < 8:
            continue
        row_keep_arr = np.asarray(row_keep, dtype=np.int32)
        row_splits_arr = np.asarray(row_splits, dtype=np.int8)
        row_cidxs_arr = np.asarray(row_cidxs, dtype=np.int32)
        tr_pos = np.flatnonzero(row_splits_arr == 0)
        va_pos = np.flatnonzero(row_splits_arr == 1)
        if len(tr_pos) < 4:
            continue

        rng_s = np.random.default_rng(cid)
        samp_r = tr_pos[rng_s.choice(len(tr_pos), size=min(256, len(tr_pos)), replace=False)]
        samp_c = col_keep_arr[rng_s.choice(len(col_keep_arr), size=min(1024, len(col_keep_arr)), replace=False)]
        sample_blk = np.asarray(X_raw[row_keep_arr[samp_r]][:, samp_c], dtype=np.float32)
        fin = sample_blk[np.isfinite(sample_blk)]
        if len(fin) < 64:
            continue
        c_mu = float(np.mean(fin))
        c_sd = float(np.std(fin))
        if c_sd < 1e-6:
            continue

        n_r = len(row_keep_arr)
        n_c = len(col_keep_arr)
        out_fp = CACHE_DIR / "corpora" / f"{cname}.npy"
        X_out = np.lib.format.open_memmap(out_fp, mode="w+", dtype=np.float16, shape=(n_r, n_c))
        chunk = 2048
        for s0 in range(0, n_r, chunk):
            s1 = min(n_r, s0 + chunk)
            blk = np.asarray(X_raw[row_keep_arr[s0:s1]][:, col_keep_arr], dtype=np.float32)
            blk = (blk - c_mu) / c_sd
            blk = np.where(np.isfinite(blk), np.clip(blk, -8.0, 8.0), np.nan)
            X_out[s0:s1] = blk.astype(np.float16)
        del X_out

        np.savez(
            CACHE_DIR / "corpora" / f"{cname}_meta.npz",
            col_gids=col_gids_arr,
            targets=np.asarray(row_targets, dtype=np.int32),
            modes=np.asarray(row_modes, dtype=np.int8),
            doses=np.asarray(row_doses, dtype=np.float32),
            ctxs=np.asarray(row_ctxs, dtype=np.int32),
            cell_idxs=row_cidxs_arr,
            splits=row_splits_arr,
        )
        pert_meta.append({
            "name": cname,
            "corpus_id": cid,
            "species": osp,
            "species_id": SP_TO_ID[osp],
            "n_rows": int(n_r),
            "n_train": int(len(tr_pos)),
            "n_val": int(len(va_pos)),
            "n_cols": int(n_c),
            "n_mapped_cells": int((row_cidxs_arr > 0).sum()),
            "mu": c_mu,
            "sd": c_sd,
        })
        tot_tr_rows += len(tr_pos)
        tot_va_rows += len(va_pos)
        tot_entries += n_r * n_c
        tot_pert_mapped_cells += int((row_cidxs_arr > 0).sum())

    print(
        f"[corpus] Packed {len(pert_meta)} perturbation corpora: "
        f"{tot_tr_rows:,d} train + {tot_va_rows:,d} val trajectories "
        f"({tot_pert_mapped_cells:,d} with real x0 cell state, {tot_entries/1e9:.2f}B readouts) in {time.perf_counter()-t0:.1f}s"
    )

    # 8. Pack standardized FP16 viability landscapes (rows = contexts with real cell_idx, cols = perturbed genes)
    # Build train-split reference essentiality profiles (negative = lethal) to orient heterogeneous ORCS/BF screens
    ref_viab_profiles: dict[str, dict[int, float]] = {}
    for ref_name, ref_sp in (("depmap_26q1", "human"), ("yeastphenome_haphom", "scer")):
        rp = out_dir / ref_name
        if (rp / "X.npy").exists():
            Xr = np.asarray(np.load(rp / "X.npy"), dtype=np.float32)
            vg = pl.read_parquet(rp / "var.parquet")["gene"].to_list()
            gm = np.nanmean(Xr, axis=0)
            pmap: dict[int, float] = {}
            for g, v in zip(vg, gm):
                gi = key_to_i.get((ref_sp, g)) if g else None
                if gi is not None and int(gene_splits[gi]) == 0 and np.isfinite(v):
                    pmap[gi] = float(v)
            ref_viab_profiles[ref_sp] = pmap

    viab_meta: list[dict[str, Any]] = []
    tot_v_entries = 0
    for vid, (vname, sp_hint) in enumerate(VIAB_CORPORA):
        vp = out_dir / vname
        if not (vp / "X.npy").exists():
            continue
        X_raw = np.load(vp / "X.npy", mmap_mode="r")
        obs = pl.read_parquet(vp / "obs.parquet")
        var = pl.read_parquet(vp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp not in SP_TO_ID:
            continue

        # Filter ORCS screens to clean single-gene proliferation/viability screens (drop GI & positive-selection screens)
        is_orcs = vname.startswith("orcs_")
        if is_orcs:
            keep_rows = np.ones(obs.height, dtype=bool)
            if "is_gi" in obs.columns:
                keep_rows &= ~obs["is_gi"].fill_null(False).to_numpy()
            if "screen_type" in obs.columns:
                st = obs["screen_type"].fill_null("").to_list()
                keep_rows &= np.array([s in ("Negative Selection", "Positive and Negative Selection") for s in st], dtype=bool)
            row_idx_arr = np.flatnonzero(keep_rows).astype(np.int32)
        else:
            row_idx_arr = np.arange(obs.height, dtype=np.int32)
        if len(row_idx_arr) == 0:
            continue

        col_keep, col_gids, col_splits = [], [], []
        seen_c = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = key_to_i.get((vsp, g)) if g else None
            if gi is None or gi in seen_c:
                continue
            gs = int(gene_splits[gi])
            if gs == 2:
                continue
            seen_c.add(gi)
            col_keep.append(ci)
            col_gids.append(gi)
            col_splits.append(gs)
        if len(col_keep) < 64:
            continue
        col_keep_arr = np.asarray(col_keep, dtype=np.int32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)
        col_splits_arr = np.asarray(col_splits, dtype=np.int8)
        tr_cols = np.flatnonzero(col_splits_arr == 0)
        if len(tr_cols) < 32:
            continue

        blk = np.asarray(X_raw[row_idx_arr][:, col_keep_arr], dtype=np.float32)
        # Hart TKO reports BAGEL Bayes Factors (positive = essential); negate to canonical negative = lethal
        if vname == "hart_tko":
            blk = -blk
        if is_orcs:
            # Per-screen standardization + train-gene sign alignment against species reference essentiality
            ref_map = ref_viab_profiles.get(vsp)
            ref_tr_vec = np.array([ref_map.get(int(col_gids_arr[c]), np.nan) for c in tr_cols], dtype=np.float32) if ref_map else None
            valid_rows = []
            norm_rows = []
            for r_i in range(blk.shape[0]):
                rv = blk[r_i]
                fin_r = rv[tr_cols]
                fin_ok = np.isfinite(fin_r)
                if fin_ok.sum() < 64:
                    continue
                rm, rs = float(np.mean(fin_r[fin_ok])), float(np.std(fin_r[fin_ok]))
                if rs < 1e-6:
                    continue
                sign = 1.0
                if ref_tr_vec is not None:
                    both = fin_ok & np.isfinite(ref_tr_vec)
                    if both.sum() >= 100:
                        rr = float(np.corrcoef(fin_r[both], ref_tr_vec[both])[0, 1])
                        if math.isfinite(rr) and rr < -0.05:
                            sign = -1.0
                valid_rows.append(r_i)
                norm_rows.append(np.where(np.isfinite(rv), np.clip(sign * (rv - rm) / rs, -8.0, 8.0), np.nan))
            if not valid_rows:
                continue
            row_idx_arr = row_idx_arr[np.asarray(valid_rows, dtype=np.int32)]
            blk = np.asarray(norm_rows, dtype=np.float16)
            v_mu, v_sd = 0.0, 1.0
        else:
            fin = blk[:, tr_cols]
            fin = fin[np.isfinite(fin)]
            if len(fin) < 64:
                continue
            v_mu = float(np.mean(fin))
            v_sd = float(np.std(fin))
            if v_sd < 1e-6:
                continue
            blk = (blk - v_mu) / v_sd
            blk = np.where(np.isfinite(blk), np.clip(blk, -8.0, 8.0), np.nan).astype(np.float16)

        # Map human viability rows to DepMap cell-state bank
        row_cidxs = np.zeros(len(row_idx_arr), dtype=np.int32)
        if vsp == "human":
            mids = obs["ModelID"].to_list() if "ModelID" in obs.columns else [None] * obs.height
            cells = obs["cell"].to_list() if "cell" in obs.columns else [None] * obs.height
            for k_i, orig_r in enumerate(row_idx_arr):
                ci = _resolve_cell_str(mids[orig_r], alias_to_cidx)
                if ci == 0:
                    ci = _resolve_cell_str(cells[orig_r], alias_to_cidx)
                row_cidxs[k_i] = ci

        np.save(CACHE_DIR / "viab" / f"{vname}.npy", blk)
        np.savez(
            CACHE_DIR / "viab" / f"{vname}_meta.npz",
            col_gids=col_gids_arr,
            col_splits=col_splits_arr,
            row_cell_idxs=row_cidxs,
        )
        viab_meta.append({
            "name": vname,
            "viab_id": vid,
            "species": vsp,
            "species_id": SP_TO_ID[vsp],
            "n_contexts": int(blk.shape[0]),
            "n_mapped_cells": int((row_cidxs > 0).sum()),
            "n_train_genes": int(len(tr_cols)),
            "n_val_genes": int((col_splits_arr == 1).sum()),
            "mu": v_mu,
            "sd": v_sd,
        })
        tot_v_entries += blk.size

    print(f"[corpus] Packed {len(viab_meta)} viability corpora ({tot_v_entries/1e6:.1f}M entries) in {time.perf_counter()-t0:.1f}s")

    # 9. Pack context-specific human monotherapy pharmacology screens (strict CV3 split)
    mono_tgs: list[np.ndarray] = []
    mono_cidx: list[np.ndarray] = []
    mono_ds: list[np.ndarray] = []
    mono_y: list[np.ndarray] = []
    mono_sp: list[np.ndarray] = []
    mono_meta: list[dict[str, Any]] = []

    for did, (mname, scol) in enumerate(MONO_CORPORA):
        tp = out_dir / mname / "table.parquet"
        if not tp.exists():
            continue
        df = pl.read_parquet(tp, columns=["depmap_id", "targets_a", "n_targets_a", scol]).filter(
            pl.col("depmap_id").is_not_null()
            & (pl.col("n_targets_a") >= 1)
            & (pl.col("n_targets_a") <= MAX_TARGETS)
            & pl.col(scol).is_finite()
        )
        t_rows, c_rows, y_rows, s_rows = [], [], [], []
        for mid, tlist, yv in zip(df["depmap_id"].to_list(), df["targets_a"].to_list(), df[scol].to_list()):
            ci = alias_to_cidx.get(str(mid))
            if ci is None or not tlist:
                continue
            gids = []
            has_test = False
            has_val = False
            for tg in tlist:
                gi = key_to_i.get(("human", tg))
                if gi is None:
                    continue
                gs = int(gene_splits[gi])
                if gs == 2:
                    has_test = True
                    break
                if gs == 1:
                    has_val = True
                if gi not in gids and len(gids) < MAX_TARGETS:
                    gids.append(gi)
            if has_test or not gids:
                continue
            t_rows.append(gids + [-1] * (MAX_TARGETS - len(gids)))
            c_rows.append(ci)
            y_rows.append(float(yv))
            s_rows.append(1 if has_val else 0)
        if not t_rows:
            continue
        y_arr = np.asarray(y_rows, dtype=np.float32)
        s_arr = np.asarray(s_rows, dtype=np.int8)
        tr_m = s_arr == 0
        if tr_m.sum() < 64:
            continue
        m_mu = float(y_arr[tr_m].mean())
        m_sd = max(float(y_arr[tr_m].std()), 1e-4)
        y_std = np.clip((y_arr - m_mu) / m_sd, -6.0, 6.0).astype(np.float16)

        mono_tgs.append(np.asarray(t_rows, dtype=np.int32))
        mono_cidx.append(np.asarray(c_rows, dtype=np.int32))
        mono_ds.append(np.full(len(t_rows), did, dtype=np.int8))
        mono_y.append(y_std)
        mono_sp.append(s_arr)
        mono_meta.append({
            "name": mname,
            "dataset_id": did,
            "n_train": int(tr_m.sum()),
            "n_val": int((s_arr == 1).sum()),
        })

    if mono_tgs:
        np.savez(
            CACHE_DIR / "mono_pharm.npz",
            targets=np.concatenate(mono_tgs, axis=0),
            cell_idx=np.concatenate(mono_cidx, axis=0),
            dataset_id=np.concatenate(mono_ds, axis=0),
            y=np.concatenate(mono_y, axis=0),
            splits=np.concatenate(mono_sp, axis=0),
        )
    tot_mono_tr = sum(x["n_train"] for x in mono_meta)
    tot_mono_va = sum(x["n_val"] for x in mono_meta)
    print(f"[corpus] Packed {len(mono_meta)} monotherapy pharmacology corpora: {tot_mono_tr:,d} train + {tot_mono_va:,d} val rows")

    # 10. Pack compositional double-perturbation synergy / conditional epistasis corpora (strict CV3 split)
    combo_ta: list[np.ndarray] = []
    combo_tb: list[np.ndarray] = []
    combo_cidx: list[np.ndarray] = []
    combo_spid: list[np.ndarray] = []
    combo_cid: list[np.ndarray] = []
    combo_mode: list[np.ndarray] = []
    combo_y: list[np.ndarray] = []
    combo_spl: list[np.ndarray] = []
    combo_meta: list[dict[str, Any]] = []

    for cid_k, (cname, csp, scols, sign_mult, cmode) in enumerate(COMBO_CORPORA):
        tp = out_dir / cname / "table.parquet"
        if not tp.exists():
            continue
        ta_rows, tb_rows, c_rows, y_rows, s_rows = [], [], [], [], []
        if csp == "human":
            sc = scols[0]
            df = pl.read_parquet(
                tp, columns=["depmap_id", "targets_a", "targets_b", "n_targets_a", "n_targets_b", sc]
            ).filter(
                pl.col("depmap_id").is_not_null()
                & (pl.col("n_targets_a") >= 1) & (pl.col("n_targets_a") <= MAX_COMBO_TARGETS)
                & (pl.col("n_targets_b") >= 1) & (pl.col("n_targets_b") <= MAX_COMBO_TARGETS)
                & pl.col(sc).is_finite()
            )
            for mid, la, lb, yv in zip(
                df["depmap_id"].to_list(), df["targets_a"].to_list(), df["targets_b"].to_list(), df[sc].to_list()
            ):
                ci = alias_to_cidx.get(str(mid))
                if ci is None or not la or not lb:
                    continue
                ga_ids, gb_ids = [], []
                has_test, has_val = False, False
                for tg in la:
                    gi = key_to_i.get(("human", tg))
                    if gi is None:
                        continue
                    gs = int(gene_splits[gi])
                    if gs == 2:
                        has_test = True
                        break
                    if gs == 1:
                        has_val = True
                    if gi not in ga_ids and len(ga_ids) < MAX_COMBO_TARGETS:
                        ga_ids.append(gi)
                if has_test or not ga_ids:
                    continue
                for tg in lb:
                    gi = key_to_i.get(("human", tg))
                    if gi is None:
                        continue
                    gs = int(gene_splits[gi])
                    if gs == 2:
                        has_test = True
                        break
                    if gs == 1:
                        has_val = True
                    if gi not in gb_ids and len(gb_ids) < MAX_COMBO_TARGETS:
                        gb_ids.append(gi)
                if has_test or not gb_ids or (set(ga_ids) & set(gb_ids)):
                    continue
                ta_rows.append(ga_ids + [-1] * (MAX_COMBO_TARGETS - len(ga_ids)))
                tb_rows.append(gb_ids + [-1] * (MAX_COMBO_TARGETS - len(gb_ids)))
                c_rows.append(ci)
                y_rows.append(float(yv) * sign_mult)
                s_rows.append(1 if has_val else 0)
        else:
            df = pl.read_parquet(tp, columns=["gene_a", "gene_b", *scols])
            ga_col = df["gene_a"].to_list()
            gb_col = df["gene_b"].to_list()
            val_cols = [df[c].to_numpy().astype(np.float64) for c in scols]
            for ri in range(df.height):
                gi = key_to_i.get((csp, ga_col[ri]))
                gj = key_to_i.get((csp, gb_col[ri]))
                if gi is None or gj is None or gi == gj:
                    continue
                sa, sb = int(gene_splits[gi]), int(gene_splits[gj])
                if sa == 2 or sb == 2:
                    continue
                rs = 1 if (sa == 1 or sb == 1) else 0
                for vc in val_cols:
                    yv = vc[ri]
                    if math.isfinite(yv):
                        ta_rows.append([gi, -1, -1, -1])
                        tb_rows.append([gj, -1, -1, -1])
                        c_rows.append(0)
                        y_rows.append(float(yv) * sign_mult)
                        s_rows.append(rs)

        if not ta_rows:
            continue
        y_arr = np.asarray(y_rows, dtype=np.float32)
        s_arr = np.asarray(s_rows, dtype=np.int8)
        tr_m = s_arr == 0
        if tr_m.sum() < 64:
            continue
        c_mu = float(y_arr[tr_m].mean())
        c_sd = max(float(y_arr[tr_m].std()), 1e-4)
        y_std = np.clip((y_arr - c_mu) / c_sd, -6.0, 6.0).astype(np.float16)

        n_k = len(ta_rows)
        combo_ta.append(np.asarray(ta_rows, dtype=np.int32))
        combo_tb.append(np.asarray(tb_rows, dtype=np.int32))
        combo_cidx.append(np.asarray(c_rows, dtype=np.int32))
        combo_spid.append(np.full(n_k, SP_TO_ID[csp], dtype=np.int8))
        combo_cid.append(np.full(n_k, cid_k, dtype=np.int8))
        combo_mode.append(np.full(n_k, cmode, dtype=np.int8))
        combo_y.append(y_std)
        combo_spl.append(s_arr)
        combo_meta.append({
            "name": cname,
            "combo_id": cid_k,
            "species": csp,
            "n_train": int(tr_m.sum()),
            "n_val": int((s_arr == 1).sum()),
        })

    if combo_ta:
        np.savez(
            CACHE_DIR / "combo_epistasis.npz",
            targets_a=np.concatenate(combo_ta, axis=0),
            targets_b=np.concatenate(combo_tb, axis=0),
            cell_idx=np.concatenate(combo_cidx, axis=0),
            species_id=np.concatenate(combo_spid, axis=0),
            corpus_id=np.concatenate(combo_cid, axis=0),
            mode=np.concatenate(combo_mode, axis=0),
            y=np.concatenate(combo_y, axis=0),
            splits=np.concatenate(combo_spl, axis=0),
        )
    tot_combo_tr = sum(x["n_train"] for x in combo_meta)
    tot_combo_va = sum(x["n_val"] for x in combo_meta)
    print(f"[corpus] Packed {len(combo_meta)} compositional epistasis corpora: {tot_combo_tr:,d} train + {tot_combo_va:,d} val rows")

    meta = {
        "version": CACHE_VERSION,
        "n_genes": n_genes,
        "d_univ": int(X_univ.shape[1]),
        "d_spec": int(X_spec.shape[1]),
        "d_cell_x0": CELL_X0_DIM,
        "n_cells": int(cell_bank["n_cells"]),
        "n_lineages": int(cell_bank["n_lineages"]),
        "n_contexts": len(context_vocab),
        "n_pert_corpora": len(pert_meta),
        "n_viab_corpora": len(viab_meta),
        "n_mono_corpora": len(mono_meta),
        "n_combo_corpora": len(combo_meta),
        "tot_train_trajectories": int(tot_tr_rows),
        "tot_val_trajectories": int(tot_va_rows),
        "tot_readout_entries": int(tot_entries),
        "tot_viab_entries": int(tot_v_entries),
        "tot_mono_train": int(tot_mono_tr),
        "tot_mono_val": int(tot_mono_va),
        "tot_combo_train": int(tot_combo_tr),
        "tot_combo_val": int(tot_combo_va),
        "pert_corpora": pert_meta,
        "viab_corpora": viab_meta,
        "mono_corpora": mono_meta,
        "combo_corpora": combo_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[corpus] Cache build complete in {time.perf_counter()-t0:.1f}s")
    return CACHE_DIR


class PrincipiaUniverse:
    """Fast memory-mapped loader for gene features, cell-state bank, perturbations, viability, and pair priors."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or build_principia_cache(force=False)
        self.meta = json.loads((self.cache_dir / "meta.json").read_text())
        self.X_univ = np.load(self.cache_dir / "X_univ.npy")
        self.X_spec = np.load(self.cache_dir / "X_spec.npy")
        self.species_ids = np.load(self.cache_dir / "species_ids.npy")
        self.gene_splits = np.load(self.cache_dir / "gene_splits.npy")

        gdf = pl.read_parquet(self.cache_dir / "genes.parquet")
        self.key_to_i: dict[tuple[str, str], int] = {
            (sp, g): int(i)
            for i, sp, g in zip(gdf["gene_idx"].to_list(), gdf["species"].to_list(), gdf["gene_id"].to_list())
        }
        self.n_genes = self.X_univ.shape[0]
        self.d_univ = self.X_univ.shape[1]
        self.d_spec = self.X_spec.shape[1]
        self.n_contexts = int(self.meta["n_contexts"])
        self.n_cells = int(self.meta["n_cells"])
        self.n_lineages = int(self.meta["n_lineages"])
        self.d_cell_x0 = int(self.meta["d_cell_x0"])

        # Cell-state bank & natural lesion index
        cs = np.load(self.cache_dir / "cell_states.npz")
        self.cell_x0 = cs["cell_x0"]
        self.cell_lineage_id = cs["cell_lineage_id"]
        self.cell_lesion_indptr = cs["cell_lesion_indptr"]
        self.cell_lesion_gids = cs["cell_lesion_gids"]
        self.gene_to_hslot = cs["gene_to_hslot"]
        self.cell_dosage_i8 = cs["cell_dosage_i8"]
        self.alias_to_cidx: dict[str, int] = json.loads((self.cache_dir / "cell_alias_map.json").read_text())
        self.lesion_cells = np.flatnonzero(np.diff(self.cell_lesion_indptr) > 0).astype(np.int32)
        self.lesion_cells = self.lesion_cells[self.lesion_cells > 0]

        # Memory-map perturbation corpora (OS page cache shares memory across dual-GPU processes)
        self.pert_corpora: list[dict[str, Any]] = []
        for cm in self.meta["pert_corpora"]:
            cname = cm["name"]
            X_mm = np.load(self.cache_dir / "corpora" / f"{cname}.npy", mmap_mode="r")
            mz = np.load(self.cache_dir / "corpora" / f"{cname}_meta.npz")
            splits = mz["splits"]
            self.pert_corpora.append({
                **cm,
                "X": X_mm,
                "col_gids": mz["col_gids"],
                "targets": mz["targets"],
                "modes": mz["modes"],
                "doses": mz["doses"],
                "ctxs": mz["ctxs"],
                "cell_idxs": mz["cell_idxs"],
                "splits": splits,
                "tr_idx": np.flatnonzero(splits == 0).astype(np.int32),
                "va_idx": np.flatnonzero(splits == 1).astype(np.int32),
            })

        w = np.array([math.sqrt(max(1, len(c["tr_idx"]))) for c in self.pert_corpora], dtype=np.float64)
        for i, c in enumerate(self.pert_corpora):
            if c["name"] in ("norman2019", "wessels2023", "holstege_doubles"):
                w[i] *= 3.0
        self.pert_probs = w / w.sum()

        self.viab_corpora: list[dict[str, Any]] = []
        for vm in self.meta["viab_corpora"]:
            vname = vm["name"]
            X_mm = np.load(self.cache_dir / "viab" / f"{vname}.npy", mmap_mode="r")
            mz = np.load(self.cache_dir / "viab" / f"{vname}_meta.npz")
            cs_arr = mz["col_splits"]
            self.viab_corpora.append({
                **vm,
                "X": X_mm,
                "col_gids": mz["col_gids"],
                "row_cell_idxs": mz["row_cell_idxs"],
                "tr_cols": np.flatnonzero(cs_arr == 0).astype(np.int32),
                "va_cols": np.flatnonzero(cs_arr == 1).astype(np.int32),
            })
        vw = np.array([math.sqrt(max(1, c["n_contexts"] * len(c["tr_cols"]))) for c in self.viab_corpora], dtype=np.float64)
        self.viab_probs = vw / vw.sum()

        # Monotherapy pharmacology pool (human cell-specific drug sensitivity)
        self.mono_data: dict[str, np.ndarray] | None = None
        self.mono_tr_by_ds: list[np.ndarray] = []
        self.mono_va_by_ds: list[np.ndarray] = []
        self.mono_ds_probs: np.ndarray = np.empty(0, dtype=np.float64)
        mp = self.cache_dir / "mono_pharm.npz"
        if mp.exists():
            md = np.load(mp)
            self.mono_data = {k: md[k] for k in md.files}
            ds_ids = self.mono_data["dataset_id"]
            spl = self.mono_data["splits"]
            mw = []
            for did in range(len(MONO_CORPORA)):
                tr_i = np.flatnonzero((ds_ids == did) & (spl == 0)).astype(np.int32)
                va_i = np.flatnonzero((ds_ids == did) & (spl == 1)).astype(np.int32)
                if len(tr_i) > 0:
                    self.mono_tr_by_ds.append(tr_i)
                    self.mono_va_by_ds.append(va_i)
                    mw.append(math.sqrt(len(tr_i)))
            if mw:
                arr = np.asarray(mw, dtype=np.float64)
                self.mono_ds_probs = arr / arr.sum()

        # Compositional double-perturbation synergy / conditional epistasis pool
        self.combo_data: dict[str, np.ndarray] | None = None
        self.combo_tr_by_c: list[np.ndarray] = []
        self.combo_va_by_c: list[np.ndarray] = []
        self.combo_probs: np.ndarray = np.empty(0, dtype=np.float64)
        cp = self.cache_dir / "combo_epistasis.npz"
        if cp.exists():
            cd = np.load(cp)
            self.combo_data = {k: cd[k] for k in cd.files}
            cids = self.combo_data["corpus_id"]
            spl = self.combo_data["splits"]
            cw = []
            for cid_k in range(len(COMBO_CORPORA)):
                tr_i = np.flatnonzero((cids == cid_k) & (spl == 0)).astype(np.int32)
                va_i = np.flatnonzero((cids == cid_k) & (spl == 1)).astype(np.int32)
                if len(tr_i) > 0:
                    self.combo_tr_by_c.append(tr_i)
                    self.combo_va_by_c.append(va_i)
                    cw.append(math.sqrt(len(tr_i)))
            if cw:
                arr = np.asarray(cw, dtype=np.float64)
                self.combo_probs = arr / arr.sum()

        self._pair_cache: dict[str, dict[str, Any]] = {}

    def resolve_context_cell_idx(self, contexts: list[str] | None, sp: str) -> np.ndarray:
        """Map SL screen `context` strings to cell-state bank indices (`0` if non-human or unmapped)."""
        if contexts is None:
            return np.zeros(0, dtype=np.int64)
        n = len(contexts)
        if sp != "human":
            return np.zeros(n, dtype=np.int64)
        cache: dict[str, int] = {}
        out = np.empty(n, dtype=np.int64)
        for i, c in enumerate(contexts):
            ci = cache.get(c)
            if ci is None:
                ci = _resolve_cell_str(c, self.alias_to_cidx)
                cache[c] = ci
            out[i] = ci
        return out

    def sample_pert_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        n_readouts: int | None = None,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample a homogeneous corpus batch as raw fp16 (NaNs preserved for fused GPU masking)."""
        if split == "train":
            ci = int(rng.choice(len(self.pert_corpora), p=self.pert_probs))
            c = self.pert_corpora[ci]
            pool = c["tr_idx"]
        else:
            valid = [i for i, x in enumerate(self.pert_corpora) if len(x["va_idx"]) >= 4]
            ci = int(rng.choice(valid))
            c = self.pert_corpora[ci]
            pool = c["va_idx"]

        n_b = min(batch_size, len(pool)) if split != "train" else batch_size
        ridx = pool[rng.integers(0, len(pool), size=n_b)]
        n_c = len(c["col_gids"])
        if n_readouts is None or n_readouts >= n_c:
            X_sub = np.asarray(c["X"][ridx])
            rgids = c["col_gids"].astype(np.int64)
        else:
            r_sel = rng.choice(n_c, size=n_readouts, replace=False)
            X_sub = np.asarray(c["X"][ridx][:, r_sel])
            rgids = c["col_gids"][r_sel].astype(np.int64)

        return {
            "corpus_id": np.full(n_b, c["corpus_id"], dtype=np.int64),
            "species_id": np.full(n_b, c["species_id"], dtype=np.int64),
            "ctx_id": c["ctxs"][ridx].astype(np.int64),
            "cell_idx": c["cell_idxs"][ridx].astype(np.int64),
            "mode": c["modes"][ridx].astype(np.int64),
            "dose": c["doses"][ridx].astype(np.float32),
            "targets": c["targets"][ridx].astype(np.int64),
            "readout_gids": rgids,
            "y_f16": X_sub,
        }

    def build_fixed_val_pert_batches(
        self,
        n_batches: int | None = None,
        batch_size: int = 128,
        n_readouts: int = 256,
        seed: int = 12345,
    ) -> list[dict[str, np.ndarray]]:
        """Deterministic held-out unseen-gene validation suite covering every corpus & species."""
        rng = np.random.default_rng(seed)
        valid_c = [i for i, x in enumerate(self.pert_corpora) if len(x["va_idx"]) >= 8]
        n_b_tot = len(valid_c) if n_batches is None else max(n_batches, len(valid_c))
        w = np.array([math.sqrt(len(self.pert_corpora[i]["va_idx"])) for i in valid_c], dtype=np.float64)
        w /= w.sum()
        batches = []
        for bi in range(n_b_tot):
            ci = valid_c[bi] if bi < len(valid_c) else int(rng.choice(valid_c, p=w))
            c = self.pert_corpora[ci]
            pool = c["va_idx"]
            n_b = min(batch_size, len(pool))
            ridx = pool[rng.choice(len(pool), size=n_b, replace=len(pool) < n_b)]
            n_c = len(c["col_gids"])
            r_sel = rng.choice(n_c, size=min(n_readouts, n_c), replace=False) if n_c > n_readouts else np.arange(n_c)
            X_sub = np.asarray(c["X"][ridx][:, r_sel], dtype=np.float32)
            valid_mask = np.isfinite(X_sub)
            X_sub = np.where(valid_mask, X_sub, 0.0)
            batches.append({
                "name": c["name"],
                "corpus_id": np.full(n_b, c["corpus_id"], dtype=np.int64),
                "species_id": np.full(n_b, c["species_id"], dtype=np.int64),
                "ctx_id": c["ctxs"][ridx].astype(np.int64),
                "cell_idx": c["cell_idxs"][ridx].astype(np.int64),
                "mode": c["modes"][ridx].astype(np.int64),
                "dose": c["doses"][ridx].astype(np.float32),
                "targets": c["targets"][ridx].astype(np.int64),
                "readout_gids": c["col_gids"][r_sel].astype(np.int64),
                "y": X_sub,
                "mask": valid_mask.astype(np.float32),
            })
        return batches

    def sample_viab_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample single-gene viability measurements with real DepMap cell-state indices."""
        if split == "train":
            vi = int(rng.choice(len(self.viab_corpora), p=self.viab_probs))
        else:
            valid = [i for i, v in enumerate(self.viab_corpora) if len(v["va_cols"]) >= 8]
            vi = int(rng.choice(valid))
        v = self.viab_corpora[vi]
        cpool = v["tr_cols"] if split == "train" else v["va_cols"]
        ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
        col_idx = cpool[rng.integers(0, len(cpool), size=batch_size)]
        y = np.asarray(v["X"][ctx_idx, col_idx], dtype=np.float32)
        mask = np.isfinite(y).astype(np.float32)
        y = np.where(mask > 0.5, y, 0.0)
        return {
            "viab_id": np.full(batch_size, v["viab_id"], dtype=np.int64),
            "species_id": np.full(batch_size, v["species_id"], dtype=np.int64),
            "ctx_hash": (ctx_idx % 256).astype(np.int64),
            "cell_idx": v["row_cell_idxs"][ctx_idx].astype(np.int64),
            "gene_id": v["col_gids"][col_idx].astype(np.int64),
            "y": y,
            "mask": mask,
        }

    def build_fixed_val_viab_batches(self, n_batches: int = 14, batch_size: int = 256, seed: int = 54321) -> list[dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        valid = [i for i, v in enumerate(self.viab_corpora) if len(v["va_cols"]) >= 8]
        out = []
        for bi in range(n_batches):
            v = self.viab_corpora[valid[bi % len(valid)]]
            cpool = v["va_cols"]
            ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
            col_idx = cpool[rng.integers(0, len(cpool), size=batch_size)]
            y = np.asarray(v["X"][ctx_idx, col_idx], dtype=np.float32)
            mask = np.isfinite(y).astype(np.float32)
            y = np.where(mask > 0.5, y, 0.0)
            out.append({
                "viab_id": np.full(batch_size, v["viab_id"], dtype=np.int64),
                "species_id": np.full(batch_size, v["species_id"], dtype=np.int64),
                "ctx_hash": (ctx_idx % 256).astype(np.int64),
                "cell_idx": v["row_cell_idxs"][ctx_idx].astype(np.int64),
                "gene_id": v["col_gids"][col_idx].astype(np.int64),
                "y": y,
                "mask": mask,
            })
        return out

    def sample_mono_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample human cell-line monotherapy drug viability rows."""
        assert self.mono_data is not None and len(self.mono_tr_by_ds) > 0
        if split == "train":
            di = int(rng.choice(len(self.mono_tr_by_ds), p=self.mono_ds_probs))
            pool = self.mono_tr_by_ds[di]
        else:
            valid = [i for i, a in enumerate(self.mono_va_by_ds) if len(a) >= 8]
            di = int(rng.choice(valid))
            pool = self.mono_va_by_ds[di]
        sel = pool[rng.integers(0, len(pool), size=batch_size)]
        md = self.mono_data
        return {
            "targets": md["targets"][sel].astype(np.int64),
            "cell_idx": md["cell_idx"][sel].astype(np.int64),
            "dataset_id": md["dataset_id"][sel].astype(np.int64),
            "species_id": np.full(batch_size, SP_TO_ID["human"], dtype=np.int64),
            "y": md["y"][sel].astype(np.float32),
            "mask": np.ones(batch_size, dtype=np.float32),
        }

    def sample_combo_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample compositional double-perturbation synergy / conditional epistasis pairs."""
        assert self.combo_data is not None and len(self.combo_tr_by_c) > 0
        if split == "train":
            ci = int(rng.choice(len(self.combo_tr_by_c), p=self.combo_probs))
            pool = self.combo_tr_by_c[ci]
        else:
            valid = [i for i, a in enumerate(self.combo_va_by_c) if len(a) >= 8]
            ci = int(rng.choice(valid))
            pool = self.combo_va_by_c[ci]
        sel = pool[rng.integers(0, len(pool), size=batch_size)]
        cd = self.combo_data
        return {
            "targets_a": cd["targets_a"][sel].astype(np.int64),
            "targets_b": cd["targets_b"][sel].astype(np.int64),
            "cell_idx": cd["cell_idx"][sel].astype(np.int64),
            "species_id": cd["species_id"][sel].astype(np.int64),
            "corpus_id": cd["corpus_id"][sel].astype(np.int64),
            "mode": cd["mode"][sel].astype(np.int64),
            "y": cd["y"][sel].astype(np.float32),
        }

    def build_fixed_val_combo_batches(self, n_batches: int = 10, batch_size: int = 256, seed: int = 98765) -> list[dict[str, np.ndarray]]:
        if self.combo_data is None:
            return []
        valid = [i for i, a in enumerate(self.combo_va_by_c) if len(a) >= 8]
        if not valid:
            return []
        rng = np.random.default_rng(seed)
        cd = self.combo_data
        out = []
        for bi in range(n_batches):
            pool = self.combo_va_by_c[valid[bi % len(valid)]]
            sel = pool[rng.integers(0, len(pool), size=batch_size)]
            out.append({
                "targets_a": cd["targets_a"][sel].astype(np.int64),
                "targets_b": cd["targets_b"][sel].astype(np.int64),
                "cell_idx": cd["cell_idx"][sel].astype(np.int64),
                "species_id": cd["species_id"][sel].astype(np.int64),
                "corpus_id": cd["corpus_id"][sel].astype(np.int64),
                "mode": cd["mode"][sel].astype(np.int64),
                "y": cd["y"][sel].astype(np.float32),
            })
        return out

    def sample_lesion_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 128,
        max_lesions: int = 8,
    ) -> dict[str, np.ndarray]:
        """Sample DepMap cell lines with their natural train-split biallelic KO lesions for latent JEPA."""
        cidxs = self.lesion_cells[rng.integers(0, len(self.lesion_cells), size=batch_size)]
        lesions = np.full((batch_size, max_lesions), -1, dtype=np.int64)
        indptr = self.cell_lesion_indptr
        gids = self.cell_lesion_gids
        for i, c in enumerate(cidxs):
            s0, s1 = int(indptr[c]), int(indptr[c + 1])
            arr = gids[s0:s1]
            if len(arr) <= max_lesions:
                lesions[i, :len(arr)] = arr
            else:
                lesions[i] = rng.choice(arr, size=max_lesions, replace=False)
        return {
            "cell_idx": cidxs.astype(np.int64),
            "lineage_id": self.cell_lineage_id[cidxs].astype(np.int64),
            "species_id": np.full(batch_size, SP_TO_ID["human"], dtype=np.int64),
            "lesions": lesions,
        }

    # ------------------------------------------------------------------
    # Fast vectorized pair biological, 2-hop KG, evolutionary, perturbation & cell-state features (48d)
    # ------------------------------------------------------------------
    def _load_sparse_evo_unit_rows(self, prefix: str, mat_fname: str, sp: str, g2l: dict[str, int], n: int) -> sparse.csr_matrix:
        dp = DATA_DIR / "evo" / f"{prefix}_{sp}_eukaryota"
        if not (dp / mat_fname).exists() or not (dp / "genes.parquet").exists():
            return sparse.csr_matrix((n, 1), dtype=np.float32)
        M = sparse.load_npz(dp / mat_fname).tocsc()  # (U, G_sp)
        genes_sp = pl.read_parquet(dp / "genes.parquet")["gene"].to_list()
        cols, loc_rows = [], []
        for ci, g in enumerate(genes_sp):
            li = g2l.get(g)
            if li is not None:
                cols.append(ci)
                loc_rows.append(li)
        if not cols:
            return sparse.csr_matrix((n, 1), dtype=np.float32)
        sub = M[:, cols].T.tocsr().astype(np.float32)  # (G_mapped, U)
        rn = np.sqrt(np.asarray(sub.power(2).sum(axis=1)).ravel())
        sub = (sparse.diags(np.where(rn > 0, 1.0 / np.maximum(rn, 1e-8), 0.0).astype(np.float32)) @ sub).tocsr()
        coo = sub.tocoo()
        loc_arr = np.asarray(loc_rows, dtype=np.int32)
        return sparse.coo_matrix((coo.data, (loc_arr[coo.row], coo.col)), shape=(n, M.shape[0]), dtype=np.float32).tocsr()

    def _load_single_pert_profiles(
        self,
        cname: str,
        sp: str,
        keep_direct: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, int], np.ndarray | None, dict[str, int]]:
        """Load single-gene perturbation matrix averaged per gene_a -> L2-normed profile cosine & optional direct Z[A->B]."""
        cp = DATA_DIR / "outcomes" / cname
        if not (cp / "X.npy").exists():
            return None, {}, None, {}
        X_raw = np.asarray(np.load(cp / "X.npy"), dtype=np.float32)
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        if "gene_a" not in obs.columns or "gene" not in var.columns:
            return None, {}, None, {}
        ga_list = obs["gene_a"].to_list()
        pt_list = obs["pert_type"].to_list() if "pert_type" in obs.columns else [""] * obs.height
        g_rows: dict[str, list[int]] = {}
        for ri, (g, pt) in enumerate(zip(ga_list, pt_list)):
            if g and str(pt or "").lower() != "control":
                g_rows.setdefault(g, []).append(ri)
        if not g_rows:
            return None, {}, None, {}
        uniq_g = sorted(g_rows.keys())
        g2r = {g: i for i, g in enumerate(uniq_g)}
        M = np.empty((len(uniq_g), X_raw.shape[1]), dtype=np.float32)
        for i, g in enumerate(uniq_g):
            rows_i = g_rows[g]
            if len(rows_i) == 1:
                M[i] = X_raw[rows_i[0]]
            else:
                sub_r = X_raw[rows_i]
                fin_r = np.isfinite(sub_r)
                cnt_r = fin_r.sum(axis=0)
                sum_r = np.where(fin_r, sub_r, 0.0).sum(axis=0)
                M[i] = np.where(cnt_r > 0, sum_r / np.maximum(cnt_r, 1), 0.0)
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        # Center per readout column strictly on split == 0 perturbed genes
        tr_rows = [i for i, g in enumerate(uniq_g) if int(self.gene_splits[self.key_to_i.get((sp, g), 0)]) == 0]
        if len(tr_rows) >= 16:
            mu = M[tr_rows].mean(axis=0, keepdims=True)
            sd = np.maximum(M[tr_rows].std(axis=0, keepdims=True), 1e-4)
        else:
            mu = M.mean(axis=0, keepdims=True)
            sd = np.maximum(M.std(axis=0, keepdims=True), 1e-4)
        Z = np.clip((M - mu) / sd, -6.0, 6.0).astype(np.float32)
        prof_unit = _l2_norm(Z)
        if not keep_direct:
            return prof_unit, g2r, None, {}
        var_g = var["gene"].to_list()
        v2c = {g: i for i, g in enumerate(var_g) if g}
        return prof_unit, g2r, Z.astype(np.float16), v2c

    def _load_cofitness_unit(self, vname: str, sp: str) -> tuple[np.ndarray | None, dict[str, int]]:
        """Load single-gene fitness matrix across conditions -> L2-normed gene co-fitness vectors (train-centered)."""
        vp = DATA_DIR / "outcomes" / vname
        if not (vp / "X.npy").exists():
            return None, {}
        Xd = np.asarray(np.load(vp / "X.npy"), dtype=np.float32)  # (C, G)
        vd = pl.read_parquet(vp / "var.parquet")["gene"].to_list()
        tr_c = [i for i, g in enumerate(vd) if g and int(self.gene_splits[self.key_to_i.get((sp, g), 0)]) == 0]
        # Center per condition strictly on train genes, then per gene across conditions
        if len(tr_c) >= 16:
            row_mu = np.nanmean(Xd[:, tr_c], axis=1, keepdims=True)
            Xd = Xd - np.nan_to_num(row_mu, 0.0)
        col_mu = np.nanmean(Xd, axis=0, keepdims=True)
        Xd = np.where(np.isfinite(Xd), Xd - np.nan_to_num(col_mu, 0.0), 0.0).astype(np.float32)
        return _l2_norm(Xd.T), {g: i for i, g in enumerate(vd) if g}

    def _ensure_species_pair_cache(self, sp: str) -> dict[str, Any]:
        if sp in self._pair_cache:
            return self._pair_cache[sp]
        gdf = pl.read_parquet(self.cache_dir / "genes.parquet").filter(pl.col("species") == sp)
        genes = gdf["gene_id"].to_list()
        g2l = {g: i for i, g in enumerate(genes)}
        n = len(genes)

        ppi = load_pair_edges(sp, "ppi")
        string = load_pair_edges(sp, "string")
        para = load_pair_edges(sp, "paralog")
        diam = load_pair_edges(sp, "diamond")
        go_sets = load_gene_sets(sp, "go")
        cpx_sets = load_gene_sets(sp, "complexes")
        react_sets = load_gene_sets(sp, "reactome")

        term_cnt: dict[str, int] = {}
        for ts in go_sets.values():
            for t in ts:
                term_cnt[t] = term_cnt.get(t, 0) + 1
        n_go = max(1, len(go_sets))
        term_ic = {t: -math.log((c + 1.0) / (n_go + 1.0)) for t, c in term_cnt.items()}

        A_ppi = _norm_adj(n, ppi, g2l)
        A_str = _norm_adj(n, string, g2l)
        merged_para = dict(para)
        for k, v in diam.items():
            merged_para[k] = max(merged_para.get(k, 0.0), v)
        A_para = _norm_adj(n, merged_para, g2l)
        P2_ppi = (A_ppi @ A_ppi).tocsr()
        P2_ps = (A_ppi @ A_str + A_str @ A_ppi).tocsr()
        P2_para_ppi = (A_para @ A_ppi + A_ppi @ A_para).tocsr()

        p_rows, p_cols, p_vals = [], [], []
        for (a, b), w in ppi.items():
            ia, ib = g2l.get(a), g2l.get(b)
            if ia is not None and ib is not None and ia != ib and math.isfinite(w) and w > 0:
                p_rows.extend([ia, ib])
                p_cols.extend([ib, ia])
                p_vals.extend([float(w), float(w)])
        if p_rows:
            raw_ppi = sparse.coo_matrix((np.asarray(p_vals, dtype=np.float32), (p_rows, p_cols)), shape=(n, n)).tocsr()
            rn = np.sqrt(np.asarray(raw_ppi.power(2).sum(axis=1)).ravel())
            U_ppi = (sparse.diags(np.where(rn > 0, 1.0 / np.maximum(rn, 1e-8), 0.0).astype(np.float32)) @ raw_ppi).tocsr()
        else:
            U_ppi = sparse.csr_matrix((n, n), dtype=np.float32)

        # Universal exact sparse eukaryotic co-absence and co-loss row-unit matrices
        U_phylo = self._load_sparse_evo_unit_rows("phylo", "absent.npz", sp, g2l, n)
        U_loss = self._load_sparse_evo_unit_rows("loss", "loss.npz", sp, g2l, n)

        # Universal cross-species protein abundance (PaxDB rank_pct centered at 0.5 -> [-0.5, +0.5])
        pax_rank = np.zeros(n, dtype=np.float32)
        pax_path = DATA_DIR / "features" / "protein_abundance_paxdb.parquet"
        if pax_path.exists():
            pdf = pl.scan_parquet(pax_path).filter(pl.col("species") == sp).select(["gene_id", "rank_pct"]).collect()
            for g, v in zip(pdf["gene_id"].to_list(), pdf["rank_pct"].to_list()):
                li = g2l.get(g)
                if li is not None and v is not None and math.isfinite(v):
                    pax_rank[li] = float(v) - 0.5

        n_paralogs = np.zeros(n, dtype=np.float32)
        age_mya = np.zeros(n, dtype=np.float32)
        pa_path = DATA_DIR / "features" / "paralog_age.parquet"
        if pa_path.exists():
            padf = pl.scan_parquet(pa_path).filter(pl.col("species") == sp).select(["gene_id", "n_paralogs", "age_median_mya"]).collect()
            for g, np_v, ag_v in zip(padf["gene_id"].to_list(), padf["n_paralogs"].to_list(), padf["age_median_mya"].to_list()):
                li = g2l.get(g)
                if li is not None:
                    if np_v is not None and math.isfinite(np_v):
                        n_paralogs[li] = float(np_v)
                    if ag_v is not None and math.isfinite(ag_v):
                        age_mya[li] = float(ag_v)

        phast_rank = np.zeros(n, dtype=np.float32)
        ph_path = DATA_DIR / "features" / "conservation_phastcons.parquet"
        if ph_path.exists():
            phdf = pl.scan_parquet(ph_path).filter(pl.col("species") == sp).select(["gene_id", "exon_mean"]).collect()
            if phdf.height > 10:
                pvals = phdf["exon_mean"].to_numpy().astype(np.float64)
                pfin = np.isfinite(pvals)
                if pfin.sum() > 10:
                    order = np.argsort(pvals[pfin], kind="mergesort")
                    ranks = np.empty(int(pfin.sum()), dtype=np.float32)
                    ranks[order] = np.linspace(-0.5, 0.5, int(pfin.sum()), dtype=np.float32)
                    g_fin = [g for g, ok in zip(phdf["gene_id"].to_list(), pfin) if ok]
                    for g, rk in zip(g_fin, ranks):
                        li = g2l.get(g)
                        if li is not None:
                            phast_rank[li] = float(rk)

        # Species-specific basal cell state, co-fitness & single-gene perturbation caches
        dep_mat, dep_g2i = None, {}
        x0_ex_z = x0_ex_pan = x0_ex_unit = None
        x0_ex_g2i: dict[str, int] = {}
        x0_cn_z = x0_cn_pan = None
        x0_cn_g2i: dict[str, int] = {}
        loeuf_z = np.zeros(n, dtype=np.float32)
        spom_ribo_z = np.zeros(n, dtype=np.float32)
        spom_mrna_z = np.zeros(n, dtype=np.float32)

        pert_prof_1 = pert_g2r_1 = pert_direct_1 = pert_v2c_1 = None
        pert_prof_2 = pert_g2r_2 = None
        cofit_mat = cofit_g2i = None

        if sp == "human":
            dep_mat, dep_g2i = self._load_cofitness_unit("depmap_26q1", "human")
            pert_prof_1, pert_g2r_1, pert_direct_1, pert_v2c_1 = self._load_single_pert_profiles(
                "replogle2022_k562_gwps", "human", keep_direct=True
            )
            pert_prof_2, pert_g2r_2, _, _ = self._load_single_pert_profiles("lincs_xpr_gene", "human", keep_direct=False)

            x0p = DATA_DIR / "x0_human.npz"
            if x0p.exists():
                z = np.load(x0p, allow_pickle=True)
                if "ids" in z and "expression_values" in z and "expression_genes" in z:
                    ex_genes = [str(g) for g in z["expression_genes"]]
                    x0_ex_g2i = {g: i for i, g in enumerate(ex_genes)}
                    ex_raw = np.asarray(z["expression_values"], dtype=np.float32)
                    ex_tr_cols = [
                        ci for ci, g in enumerate(ex_genes)
                        if ("human", g) in self.key_to_i and int(self.gene_splits[self.key_to_i[("human", g)]]) == 0
                    ]
                    fin_e = np.isfinite(ex_raw)
                    tr_ev = ex_raw[:, ex_tr_cols]
                    tr_ef = tr_ev[np.isfinite(tr_ev)]
                    g_mu = float(tr_ef.mean()) if len(tr_ef) else 0.0
                    g_sd = max(float(tr_ef.std()), 1e-4) if len(tr_ef) else 1.0
                    x0_ex_z = np.where(fin_e, np.clip((ex_raw - g_mu) / g_sd, -4.0, 4.0), np.nan).astype(np.float32)
                    x0_ex_pan = np.nan_to_num(np.nanmean(x0_ex_z, axis=0), nan=0.0).astype(np.float32)
                    ex_c = np.where(fin_e, x0_ex_z - x0_ex_pan[None, :], 0.0).astype(np.float32)
                    x0_ex_unit = _l2_norm(ex_c.T)

                    if "copy_number_values" in z and "copy_number_genes" in z:
                        cn_genes = [str(g) for g in z["copy_number_genes"]]
                        x0_cn_g2i = {g: i for i, g in enumerate(cn_genes)}
                        cn_raw = np.asarray(z["copy_number_values"], dtype=np.float32)
                        cn_tr_cols = [
                            ci for ci, g in enumerate(cn_genes)
                            if ("human", g) in self.key_to_i and int(self.gene_splits[self.key_to_i[("human", g)]]) == 0
                        ]
                        fin_c = np.isfinite(cn_raw)
                        tr_cv = cn_raw[:, cn_tr_cols]
                        tr_cf = tr_cv[np.isfinite(tr_cv)]
                        c_mu = float(tr_cf.mean()) if len(tr_cf) else 1.0
                        c_sd = max(float(tr_cf.std()), 1e-4) if len(tr_cf) else 1.0
                        x0_cn_z = np.where(fin_c, np.clip((cn_raw - c_mu) / c_sd, -4.0, 4.0), np.nan).astype(np.float32)
                        x0_cn_pan = np.nan_to_num(np.nanmean(x0_cn_z, axis=0), nan=0.0).astype(np.float32)

            gno_p = DATA_DIR / "features" / "constraint_gnomad.parquet"
            if gno_p.exists():
                gdf_l = pl.read_parquet(gno_p).select(["gene_id", "loeuf"])
                lv = gdf_l["loeuf"].to_numpy().astype(np.float32)
                g_l = gdf_l["gene_id"].to_list()
                tr_m = np.array([
                    math.isfinite(v) and int(self.gene_splits[self.key_to_i.get(("human", g), 0)]) == 0
                    for g, v in zip(g_l, lv)
                ], dtype=bool)
                if tr_m.sum() > 16:
                    l_mu, l_sd = float(lv[tr_m].mean()), max(float(lv[tr_m].std()), 1e-4)
                    for g, v in zip(g_l, lv):
                        li = g2l.get(g)
                        if li is not None and math.isfinite(v):
                            loeuf_z[li] = float(np.clip((v - l_mu) / l_sd, -4.0, 4.0))

        elif sp == "spom":
            cofit_mat, cofit_g2i = self._load_cofitness_unit("rodriguezlopez2023_phenomics", "spom")
            pert_prof_1, pert_g2r_1, pert_direct_1, pert_v2c_1 = self._load_single_pert_profiles(
                "oeztuerk2022_pombe_proteome", "spom", keep_direct=True
            )
            ab_p = DATA_DIR / "features" / "expr_spom_abundance.parquet"
            if ab_p.exists():
                adf = pl.read_parquet(ab_p).select(["gene_id", "ribosome_occupancy", "log10_mrna_cpc"])
                g_a = adf["gene_id"].to_list()
                for col_name, target_arr in (("ribosome_occupancy", spom_ribo_z), ("log10_mrna_cpc", spom_mrna_z)):
                    vals = adf[col_name].to_numpy().astype(np.float32)
                    tr_m = np.array([
                        math.isfinite(v) and int(self.gene_splits[self.key_to_i.get(("spom", g), 0)]) == 0
                        for g, v in zip(g_a, vals)
                    ], dtype=bool)
                    if tr_m.sum() > 16:
                        mu, sd = float(vals[tr_m].mean()), max(float(vals[tr_m].std()), 1e-4)
                        for g, v in zip(g_a, vals):
                            li = g2l.get(g)
                            if li is not None and math.isfinite(v):
                                target_arr[li] = float(np.clip((v - mu) / sd, -4.0, 4.0))

        elif sp == "scer":
            cofit_mat, cofit_g2i = self._load_cofitness_unit("yeastphenome_haphom", "scer")
            pert_prof_1, pert_g2r_1, pert_direct_1, pert_v2c_1 = self._load_single_pert_profiles(
                "kemmeren2014_deleteome", "scer", keep_direct=True
            )

        self._pair_cache[sp] = {
            "g2l": g2l,
            "ppi": ppi,
            "string": string,
            "para": para,
            "diam": diam,
            "go": go_sets,
            "go_ic": term_ic,
            "cpx": cpx_sets,
            "react": react_sets,
            "P2_ppi": P2_ppi,
            "P2_ps": P2_ps,
            "P2_para_ppi": P2_para_ppi,
            "U_ppi": U_ppi,
            "U_phylo": U_phylo,
            "U_loss": U_loss,
            "pax_rank": pax_rank,
            "n_paralogs": n_paralogs,
            "age_mya": age_mya,
            "phast_rank": phast_rank,
            "dep_mat": dep_mat,
            "dep_g2i": dep_g2i,
            "x0_ex_z": x0_ex_z,
            "x0_ex_pan": x0_ex_pan,
            "x0_ex_unit": x0_ex_unit,
            "x0_ex_g2i": x0_ex_g2i,
            "x0_cn_z": x0_cn_z,
            "x0_cn_pan": x0_cn_pan,
            "x0_cn_g2i": x0_cn_g2i,
            "loeuf_z": loeuf_z,
            "spom_ribo_z": spom_ribo_z,
            "spom_mrna_z": spom_mrna_z,
            "pert_prof_1": pert_prof_1,
            "pert_g2r_1": pert_g2r_1,
            "pert_direct_1": pert_direct_1,
            "pert_v2c_1": pert_v2c_1,
            "pert_prof_2": pert_prof_2,
            "pert_g2r_2": pert_g2r_2,
            "cofit_mat": cofit_mat,
            "cofit_g2i": cofit_g2i,
        }
        return self._pair_cache[sp]

    def extract_pair_features(
        self,
        sp: str,
        genes_a: list[str],
        genes_b: list[str],
        universal_only: bool = False,
        contexts: list[str] | None = None,
    ) -> np.ndarray:
        """Compute 48 strictly symmetric biological, 2-hop KG, evolutionary, perturbation & cell-state features."""
        n = len(genes_a)
        feats = np.zeros((n, PAIR_FEAT_DIM), dtype=np.float32)
        if sp not in SP_TO_ID or n == 0:
            return feats
        pc = self._ensure_species_pair_cache(sp)
        g2l = pc["g2l"]
        ppi, string, para, diam = pc["ppi"], pc["string"], pc["para"], pc["diam"]
        go_sets, go_ic, cpx_sets, react_sets = pc["go"], pc["go_ic"], pc["cpx"], pc["react"]

        la = np.array([g2l.get(a, -1) for a in genes_a], dtype=np.int32)
        lb = np.array([g2l.get(b, -1) for b in genes_b], dtype=np.int32)
        ga_glob = np.array([self.key_to_i.get((sp, a), 0) for a in genes_a], dtype=np.int32)
        gb_glob = np.array([self.key_to_i.get((sp, b), 0) for b in genes_b], dtype=np.int32)

        # Universal view cosines (slices of X_univ)
        U = self.X_univ
        feats[:, 0] = (U[ga_glob, 0:128] * U[gb_glob, 0:128]).sum(axis=1)
        feats[:, 1] = (U[ga_glob, 128:192] * U[gb_glob, 128:192]).sum(axis=1)
        feats[:, 2] = (U[ga_glob, 192:256] * U[gb_glob, 192:256]).sum(axis=1)
        feats[:, 3] = (U[ga_glob, 256:320] * U[gb_glob, 256:320]).sum(axis=1)
        feats[:, 4] = (U[ga_glob, 320:384] * U[gb_glob, 320:384]).sum(axis=1)
        feats[:, 5] = (U[ga_glob, 401:497] * U[gb_glob, 401:497]).sum(axis=1)

        # Universal evolutionary & metabolic features (36..41)
        feats[:, 36] = (U[ga_glob, 733:797] * U[gb_glob, 733:797]).sum(axis=1)
        feats[:, 37] = (U[ga_glob, 797:829] * U[gb_glob, 797:829]).sum(axis=1)
        fba_drop_a = U[ga_glob, 834] * (1.0 - U[ga_glob, 831])
        fba_drop_b = U[gb_glob, 834] * (1.0 - U[gb_glob, 831])
        feats[:, 40] = np.maximum(fba_drop_a, fba_drop_b)
        feats[:, 41] = U[ga_glob, 832] + U[gb_glob, 832]

        valid_l = (la >= 0) & (lb >= 0)
        if valid_l.any():
            vi = np.flatnonzero(valid_l)
            va, vb = la[vi], lb[vi]
            feats[vi, 6] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_ppi"][va, vb]).ravel()))
            feats[vi, 7] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_ps"][va, vb]).ravel()))
            feats[vi, 8] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_para_ppi"][va, vb]).ravel()))
            U_ppi = pc["U_ppi"]
            if U_ppi.nnz > 0:
                feats[vi, 23] = np.asarray(U_ppi[va].multiply(U_ppi[vb]).sum(axis=1)).ravel()
            U_phylo = pc["U_phylo"]
            if U_phylo.nnz > 0:
                feats[vi, 38] = np.asarray(U_phylo[va].multiply(U_phylo[vb]).sum(axis=1)).ravel()
            U_loss = pc["U_loss"]
            if U_loss.nnz > 0:
                feats[vi, 39] = np.asarray(U_loss[va].multiply(U_loss[vb]).sum(axis=1)).ravel()

            pa_r = pc["pax_rank"][va]
            pb_r = pc["pax_rank"][vb]
            feats[vi, 20] = np.minimum(pa_r, pb_r)
            feats[vi, 21] = 0.5 * (pa_r + pb_r)
            feats[vi, 22] = np.abs(pa_r - pb_r)

            ca_r = pc["phast_rank"][va]
            cb_r = pc["phast_rank"][vb]
            feats[vi, 26] = np.minimum(ca_r, cb_r)
            feats[vi, 27] = 0.5 * (ca_r + cb_r)

        n_par = pc["n_paralogs"]
        age_m = pc["age_mya"]
        for i, (a, b) in enumerate(zip(genes_a, genes_b)):
            k = (a, b) if a < b else (b, a)
            feats[i, 9] = ppi.get(k, 0.0)
            feats[i, 10] = string.get(k, 0.0)
            p_w = para.get(k, 0.0)
            d_w = diam.get(k, 0.0)
            feats[i, 11] = p_w
            feats[i, 12] = d_w
            if (p_w > 0.0 or d_w > 0.0) and la[i] >= 0 and lb[i] >= 0:
                mx_np = max(float(n_par[la[i]]), float(n_par[lb[i]]))
                feats[i, 24] = 1.0 / math.log1p(1.0 + mx_np)
                feats[i, 25] = math.log1p(0.5 * (float(age_m[la[i]]) + float(age_m[lb[i]]))) / 8.0
            sa, sb = go_sets.get(a), go_sets.get(b)
            if sa and sb:
                inter = sa & sb
                if inter:
                    uni = sa | sb
                    feats[i, 13] = len(inter) / len(uni)
                    ic_in = sum(go_ic.get(t, 1.0) for t in inter)
                    ic_un = sum(go_ic.get(t, 1.0) for t in uni)
                    feats[i, 14] = ic_in / max(ic_un, 1e-6)
                    feats[i, 15] = max(go_ic.get(t, 0.0) for t in inter) / 10.0
            ca, cb = cpx_sets.get(a), cpx_sets.get(b)
            if ca and cb and (ca & cb):
                feats[i, 16] = 1.0
            ra, rb = react_sets.get(a), react_sets.get(b)
            if ra and rb:
                ri = ra & rb
                if ri:
                    feats[i, 17] = len(ri) / len(ra | rb)

        # Species-specific & cell-line context features (strictly zeroed in universal_only/xspecies mode)
        if not universal_only:
            S = self.X_spec
            feats[:, 18] = (S[ga_glob, 0:64] * S[gb_glob, 0:64]).sum(axis=1)
            # Slot 19: unified single-gene co-fitness cosine across species (DepMap / YeastPhenome / Rodriguez-Lopez)
            cf_mat = pc["dep_mat"] if sp == "human" else pc["cofit_mat"]
            cf_g2i = pc["dep_g2i"] if sp == "human" else pc["cofit_g2i"]
            if cf_mat is not None:
                da = np.array([cf_g2i.get(a, -1) for a in genes_a], dtype=np.int32)
                db = np.array([cf_g2i.get(b, -1) for b in genes_b], dtype=np.int32)
                vm = (da >= 0) & (db >= 0)
                if vm.any():
                    vi = np.flatnonzero(vm)
                    feats[vi, 19] = (cf_mat[da[vi]] * cf_mat[db[vi]]).sum(axis=1)

            # Slots 42..44: unified direct single-gene perturbation compensation (mean, max) & profile cosine
            # (human: Replogle K562; scer: Kemmeren deleteome; spom: Oeztuerk proteome)
            if pc["pert_prof_1"] is not None:
                pm1, g2r1 = pc["pert_prof_1"], pc["pert_g2r_1"]
                ra1 = np.array([g2r1.get(a, -1) for a in genes_a], dtype=np.int32)
                rb1 = np.array([g2r1.get(b, -1) for b in genes_b], dtype=np.int32)
                vp1 = (ra1 >= 0) & (rb1 >= 0)
                if vp1.any():
                    vi = np.flatnonzero(vp1)
                    feats[vi, 44] = (pm1[ra1[vi]] * pm1[rb1[vi]]).sum(axis=1)
                if pc["pert_direct_1"] is not None:
                    zd1, v2c1 = pc["pert_direct_1"], pc["pert_v2c_1"]
                    ca1 = np.array([v2c1.get(a, -1) for a in genes_a], dtype=np.int32)
                    cb1 = np.array([v2c1.get(b, -1) for b in genes_b], dtype=np.int32)
                    m_ab = (ra1 >= 0) & (cb1 >= 0)
                    m_ba = (rb1 >= 0) & (ca1 >= 0)
                    dab = np.zeros(n, dtype=np.float32)
                    dba = np.zeros(n, dtype=np.float32)
                    if m_ab.any():
                        ii = np.flatnonzero(m_ab)
                        dab[ii] = np.abs(zd1[ra1[ii], cb1[ii]].astype(np.float32))
                    if m_ba.any():
                        ii = np.flatnonzero(m_ba)
                        dba[ii] = np.abs(zd1[rb1[ii], ca1[ii]].astype(np.float32))
                    cnt_d = m_ab.astype(np.float32) + m_ba.astype(np.float32)
                    feats[:, 42] = np.where(cnt_d > 0, (dab + dba) / np.maximum(cnt_d, 1.0), 0.0)
                    feats[:, 43] = np.maximum(dab, dba)

            if sp == "human":
                cidxs = self.resolve_context_cell_idx(contexts, "human") if contexts is not None else np.zeros(n, dtype=np.int64)
                x0_rows = cidxs - 1

                if pc["x0_ex_z"] is not None:
                    ex_z = pc["x0_ex_z"]
                    ex_pan = pc["x0_ex_pan"]
                    ex_unit = pc["x0_ex_unit"]
                    eg = pc["x0_ex_g2i"]
                    ea_i = np.array([eg.get(a, -1) for a in genes_a], dtype=np.int32)
                    eb_i = np.array([eg.get(b, -1) for b in genes_b], dtype=np.int32)
                    ve = (ea_i >= 0) & (eb_i >= 0)
                    if ve.any():
                        vi = np.flatnonzero(ve)
                        vai, vbi = ea_i[vi], eb_i[vi]
                        va_val = ex_pan[vai].copy()
                        vb_val = ex_pan[vbi].copy()
                        c_rows = x0_rows[vi]
                        has_c = c_rows >= 0
                        if has_c.any():
                            hc_i = np.flatnonzero(has_c)
                            ea_c = ex_z[c_rows[hc_i], vai[hc_i]]
                            eb_c = ex_z[c_rows[hc_i], vbi[hc_i]]
                            ok_a = np.isfinite(ea_c)
                            ok_b = np.isfinite(eb_c)
                            va_val[hc_i[ok_a]] = ea_c[ok_a]
                            vb_val[hc_i[ok_b]] = eb_c[ok_b]
                        feats[vi, 28] = np.minimum(va_val, vb_val)
                        feats[vi, 29] = 0.5 * (va_val + vb_val)
                        feats[vi, 30] = np.abs(va_val - vb_val)
                        feats[vi, 31] = (ex_unit[vai] * ex_unit[vbi]).sum(axis=1)

                if pc["x0_cn_z"] is not None:
                    cn_z = pc["x0_cn_z"]
                    cn_pan = pc["x0_cn_pan"]
                    cg = pc["x0_cn_g2i"]
                    ca_i = np.array([cg.get(a, -1) for a in genes_a], dtype=np.int32)
                    cb_i = np.array([cg.get(b, -1) for b in genes_b], dtype=np.int32)
                    vc = (ca_i >= 0) & (cb_i >= 0)
                    if vc.any():
                        vi = np.flatnonzero(vc)
                        vai, vbi = ca_i[vi], cb_i[vi]
                        va_c = cn_pan[vai].copy()
                        vb_c = cn_pan[vbi].copy()
                        c_rows = x0_rows[vi]
                        has_c = c_rows >= 0
                        if has_c.any():
                            hc_i = np.flatnonzero(has_c)
                            ca_c = cn_z[c_rows[hc_i], vai[hc_i]]
                            cb_c = cn_z[c_rows[hc_i], vbi[hc_i]]
                            ok_a = np.isfinite(ca_c)
                            ok_b = np.isfinite(cb_c)
                            va_c[hc_i[ok_a]] = ca_c[ok_a]
                            vb_c[hc_i[ok_b]] = cb_c[ok_b]
                        feats[vi, 32] = np.minimum(va_c, vb_c)

                if valid_l.any():
                    vi = np.flatnonzero(valid_l)
                    lz = pc["loeuf_z"]
                    feats[vi, 33] = -np.maximum(lz[la[vi]], lz[lb[vi]])
                feats[:, 34] = (S[ga_glob, 128:192] * S[gb_glob, 128:192]).sum(axis=1)
                feats[:, 35] = (S[ga_glob, 192:256] * S[gb_glob, 192:256]).sum(axis=1)

                # Slot 45: secondary functional profile cosine (LINCS CRISPR)
                if pc["pert_prof_2"] is not None:
                    pm2, g2r2 = pc["pert_prof_2"], pc["pert_g2r_2"]
                    ra2 = np.array([g2r2.get(a, -1) for a in genes_a], dtype=np.int32)
                    rb2 = np.array([g2r2.get(b, -1) for b in genes_b], dtype=np.int32)
                    vp2 = (ra2 >= 0) & (rb2 >= 0)
                    if vp2.any():
                        vi = np.flatnonzero(vp2)
                        feats[vi, 45] = (pm2[ra2[vi]] * pm2[rb2[vi]]).sum(axis=1)

                # Slots 46..47: cell-line somatic inactivation & damaging mutation status
                has_cell = cidxs > 0
                if has_cell.any():
                    hi = np.flatnonzero(has_cell)
                    sa_s = self.gene_to_hslot[ga_glob[hi]]
                    sb_s = self.gene_to_hslot[gb_glob[hi]]
                    ci_h = cidxs[hi]
                    in_a = (self.cell_dosage_i8[ci_h, sa_s, 2] > 0).astype(np.float32)
                    in_b = (self.cell_dosage_i8[ci_h, sb_s, 2] > 0).astype(np.float32)
                    mu_a = (self.cell_dosage_i8[ci_h, sa_s, 3] > 0).astype(np.float32)
                    mu_b = (self.cell_dosage_i8[ci_h, sb_s, 3] > 0).astype(np.float32)
                    feats[hi, 46] = np.maximum(in_a, in_b)
                    feats[hi, 47] = np.maximum(mu_a, mu_b)

            elif sp == "spom":
                if valid_l.any():
                    vi = np.flatnonzero(valid_l)
                    ra, rb = pc["spom_ribo_z"][la[vi]], pc["spom_ribo_z"][lb[vi]]
                    ma, mb = pc["spom_mrna_z"][la[vi]], pc["spom_mrna_z"][lb[vi]]
                    feats[vi, 28] = np.minimum(ra, rb)
                    feats[vi, 29] = 0.5 * (ra + rb)
                    feats[vi, 30] = np.minimum(ma, mb)
                    feats[vi, 31] = 0.5 * (ma + mb)
                feats[:, 32] = (S[ga_glob, 64:96] * S[gb_glob, 64:96]).sum(axis=1)
                feats[:, 33] = (S[ga_glob, 96:128] * S[gb_glob, 96:128]).sum(axis=1)
                feats[:, 45] = (S[ga_glob, 320:352] * S[gb_glob, 320:352]).sum(axis=1)

            else:
                feats[:, 32] = (S[ga_glob, 64:96] * S[gb_glob, 64:96]).sum(axis=1)
                feats[:, 33] = (S[ga_glob, 96:128] * S[gb_glob, 96:128]).sum(axis=1)
                feats[:, 45] = (S[ga_glob, 96:128] * S[gb_glob, 96:128]).sum(axis=1)

        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
