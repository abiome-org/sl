"""Unified multi-species perturbation, evolutionary-knockout, phenotype, and lossless feature corpus for Principia."""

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

CACHE_DIR = DATA_DIR / "principia_corpus"
CACHE_VERSION = "3"

# Perturbation mode IDs (signed biological intervention semantics)
MODE_KO = 0      # CRISPR KO / deletion / tet-off
MODE_KD = 1      # shRNA / CRISPRi knockdown
MODE_OE = 2      # Overexpression / CRISPRa
MODE_DRUG = 3    # Small-molecule perturbation mapped to gene targets
MODE_DOUBLE = 4  # Combinatorial genetic double perturbation
NUM_MODES = 5

MAX_TARGETS = 6
MAX_COMBO_TARGETS = 4
PAIR_FEAT_DIM = 96
CELL_X0_DIM = 256
DOSAGE_DIM = 5
DOSAGE_SCALE = 4.0 / 127.0
N_PHENO_TERMS = 1024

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

# Double-KO perturbation corpora containing matched (A, B, A+B) transcriptional epistasis triples
PERT_EPI_CORPORA: list[tuple[str, str, int]] = [
    ("norman2019", "human", MODE_OE),
    ("wessels2023", "human", MODE_KD),
    ("adamson2016", "human", MODE_KD),
    ("holstege_doubles", "scer", MODE_KO),
]

# Dense viability / fitness landscape corpora (rows = contexts/conditions, cols = perturbed genes)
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
    ("han2010_barseq", "spom"),
    ("malecki2016_respiration", "spom"),
    ("orcs_mouse", "mmus"),
    ("orcs_fly", "dmel"),
]

# Context-specific human monotherapy pharmacology screens: (name, score_col, sign_mult)
# Canonical sign: sign_mult * score < 0 means stronger cell killing (matches DepMap Chronos).
MONO_CORPORA: list[tuple[str, str, float]] = [
    ("prism_primary_19q4", "lfc", 1.0),
    ("prism_secondary_19q4", "auc", 1.0),
    ("gdsc1", "ln_ic50", 1.0),
    ("gdsc2", "ln_ic50", 1.0),
    ("ctrpv2", "auc", 1.0),
    ("drugcomb_mono", "ri", -1.0),
    ("gcsi", "auc", 1.0),
    ("ccle_pharm", "auc", 1.0),
]

# Compositional double-perturbation synergy / conditional epistasis corpora (ZERO human SL labels!):
# (name, species, score_cols, sign_mult, mode) where sign_mult * score < 0 means synergistic killing.
COMBO_CORPORA: list[tuple[str, str, tuple[str, ...], float, int]] = [
    ("drugcomb", "human", ("zip",), -1.0, MODE_DRUG),
    ("gdsc_combos", "human", ("delta_auc",), -1.0, MODE_DRUG),
    ("nci_almanac", "human", ("combo_score",), -1.0, MODE_DRUG),
    ("costanzo2021_cond_gi", "scer", ("eps_cond",), 1.0, MODE_KO),
    ("guenole2013_cond_gi", "scer", ("s_mms", "s_cpt", "s_zeo"), 1.0, MODE_KO),
    ("braberg2013_pemap", "scer", ("pemap_score",), 1.0, MODE_KO),
    ("flybase_gene_gi", "dmel", ("interaction",), 1.0, MODE_KO),
]

# Covariate-adjusted evolutionary, population & tumor double-LOF knockout cohorts (34 cohorts across all 7 species)
# Tuple: (dir_name, parquet_name, species, kind) where kind in {"tumor", "pop", "phylo"}
EVO_KO_CORPORA: list[tuple[str, str, str, str]] = [
    ("tcga_pancan", "pairs_inact.cohort+b_inact.parquet", "human", "tumor"),
    ("tcga_pancan", "pairs_del2.cohort+wgd+b_del2.parquet", "human", "tumor"),
    ("tcga_pancan", "pairs_loss1.cohort+b_loss1.parquet", "human", "tumor"),
    ("tcga_pancan", "pairs_dmg.cohort+b_dmg.parquet", "human", "tumor"),
    ("pcawg_wgs", "pairs_inact.cancer+b_inact.parquet", "human", "tumor"),
    ("pcawg_wgs", "pairs_del2.cancer+b_del2.parquet", "human", "tumor"),
    ("pcawg_wgs", "pairs_loss1.cancer+b_loss1.parquet", "human", "tumor"),
    ("msk_impact", "pairs_del2.cancer+panel+b_del2.parquet", "human", "tumor"),
    ("msk_impact", "pairs_hit.cancer+panel+b_hit.parquet", "human", "tumor"),
    ("metabric", "pairs_inact.cancer+b_inact.parquet", "human", "tumor"),
    ("cmp_wes", "pairs_del2.tissue+b_del2.parquet", "human", "tumor"),
    ("ccle_depmap", "pairs_inact.lineage+has_loh+b_inact.parquet", "human", "tumor"),
    ("kg_human", "pairs_lofall_any.super_pop+sex.parquet", "human", "pop"),
    ("synteny_human", "pairs_broken.class.parquet", "human", "phylo"),
    ("loss_human_odb_eukaryota", "pairs_loss.group+lenbin.parquet", "human", "phylo"),
    ("loss_human_odb_metazoa", "pairs_loss.group+lenbin.parquet", "human", "phylo"),
    ("loss_human_odb_vertebrata", "pairs_loss.group+lenbin.parquet", "human", "phylo"),
    ("loss_human_odb_mammalia", "pairs_loss.group+lenbin.parquet", "human", "phylo"),
    ("phylo_human_odb_eukaryota", "pairs_absent.group.parquet", "human", "phylo"),
    ("peter2018_scer", "pairs_lof_any.clade+ploidy.parquet", "scer", "pop"),
    ("y1000_scer_loss", "pairs_loss.age_class.parquet", "scer", "phylo"),
    ("fungi_scer_loss", "pairs_loss.age_class.parquet", "scer", "phylo"),
    ("loss_scer_odb_fungi", "pairs_loss.group+lenbin.parquet", "scer", "phylo"),
    ("loss_scer_odb_eukaryota", "pairs_loss.group+lenbin.parquet", "scer", "phylo"),
    ("jeffares2015_spom", "pairs_lof.continent.parquet", "spom", "pop"),
    ("fungi_spom_loss", "pairs_loss.age_class.parquet", "spom", "phylo"),
    ("loss_spom_odb_fungi", "pairs_loss.group+lenbin.parquet", "spom", "phylo"),
    ("loss_spom_odb_ascomycota", "pairs_loss.group+lenbin.parquet", "spom", "phylo"),
    ("cendr_cele", "pairs_lof.cluster.parquet", "cele", "pop"),
    ("loss_cele_odb_eukaryota", "pairs_loss.group+lenbin.parquet", "cele", "phylo"),
    ("loss_cele_odb_metazoa", "pairs_loss.group+lenbin.parquet", "cele", "phylo"),
    ("loss_dmel_metazoa", "pairs_loss.group+lenbin.parquet", "dmel", "phylo"),
    ("loss_mmus_mammalia", "pairs_loss.group+lenbin.parquet", "mmus", "phylo"),
    ("loss_bsub_bacteria", "pairs_loss.group+lenbin.parquet", "bsub", "phylo"),
]

# Representative cohort IDs queried by the world-model invariant dynamics head
CANONICAL_EVO_TUMOR_IDS = (0, 1, 2)    # TCGA PanCan inact / del2 / loss1
CANONICAL_EVO_PHYLO_IDS = (14, 15, 22) # OrthoDB Eukaryota / Metazoa / Fungi co-loss

# Multi-species single-gene mutant phenotype ontology corpora: (dir_name, species, term_col)
PHENO_CORPORA: list[tuple[str, str, str]] = [
    ("sgd_phenotypes", "scer", "apo_id"),
    ("pombase_phenotypes", "spom", "fypo_id"),
    ("wormbase_phenotypes", "cele", "phenotype_id"),
    ("impc_phenotypes", "mmus", "mp_id"),
]

GEM_CORPORA: list[tuple[str, str]] = [
    ("human_gem", "human"),
    ("recon3d", "human"),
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

# Full-resolution FP16 centered unit-normed FMs cached for lossless exact pairwise cosine extraction
FULL_FM_VIEWS: list[tuple[str, tuple[str, ...]]] = [
    ("esmc_6b", ("esmc_6b",)),
    ("prott5", ("prott5",)),
    ("saprot_1b", ("saprot_1b",)),
    ("esm2_3b", ("esm2_3b",)),
    ("ankh3_large", ("ankh3_large",)),
    ("harrier_0p6b", ("harrier_0p6b",)),
    ("qwen3_4b", ("qwen3_4b",)),
    ("medcpt", ("medcpt",)),
    ("tf_exemplar", ("transcriptformer", "transcriptformer_ood")),
    ("generator_tx", ("generator_tx",)),
    ("ppi_spec", ("ppi_spec",)),
    ("ppi_emb", ("ppi_emb",)),
    ("string_spec", ("string_spec",)),
    ("state_se600m", ("state_se600m",)),
    ("tahoe_x1_3b", ("tahoe_x1_3b",)),
    ("geneformer_v2", ("geneformer_v2",)),
    ("tf_sapiens", ("transcriptformer_sapiens",)),
    ("scconcept_multi", ("scconcept_multi",)),
    ("genecompass", ("genecompass",)),
    ("scgpt", ("scgpt",)),
    ("uce", ("uce",)),
    ("scyeast_g2v", ("scyeast_g2v",)),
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
    tok = re.split(r"[\s/]+", head)[0]
    norm_tok = re.sub(r"[^A-Z0-9]", "", tok.upper())
    if norm_tok:
        idx = alias_to_idx.get(norm_tok)
        if idx is not None:
            return idx
    return 0


def _load_raw_views_merged(
    view_names: tuple[str, ...],
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one or more aligned embedding tables (e.g., TranscriptFormer + OOD) into a single matrix."""
    feat_dir = DATA_DIR / "features"
    mat: np.ndarray | None = None
    cov = np.zeros(n_genes, dtype=np.float32)
    dim = 0

    for view_name in view_names:
        if view_name not in EMBEDDING_REGISTRY:
            continue
        fname, col = EMBEDDING_REGISTRY[view_name]
        p = feat_dir / fname
        if not p.exists():
            continue
        df = pl.scan_parquet(p).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id", col]).collect()
        if df.height == 0:
            continue
        sps = df["species"].to_list()
        gids = df["gene_id"].to_list()
        vecs = df[col].to_list()
        if dim == 0:
            for v in vecs:
                if v is not None and len(v) > 0:
                    dim = len(v)
                    break
            if dim == 0:
                continue
            mat = np.zeros((n_genes, dim), dtype=np.float32)
        assert mat is not None
        for sp, g, v in zip(sps, gids, vecs):
            idx = key_to_i.get((sp, g))
            if idx is not None and cov[idx] < 0.5 and v is not None and len(v) == dim:
                arr = np.asarray(v, dtype=np.float32)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                nm = float(np.linalg.norm(arr))
                if nm > 1e-8:
                    mat[idx] = arr / nm
                    cov[idx] = 1.0
    if mat is None:
        return np.zeros((n_genes, 1), dtype=np.float32), cov
    return mat, cov


def _center_unit_by_species(
    mat: np.ndarray,
    cov: np.ndarray,
    fit_mask: np.ndarray,
    species_ids: np.ndarray,
) -> np.ndarray:
    """Mean-center strictly on split==0 train genes per species, then L2-normalize."""
    centered = mat.copy()
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        if m_sp.sum() == 0:
            continue
        m_fit = m_sp & fit_mask
        mu = centered[m_fit].mean(axis=0) if m_fit.sum() >= 16 else centered[m_sp].mean(axis=0)
        centered[m_sp] -= mu
        centered[m_sp] = _l2_norm(centered[m_sp])
    return centered


def _save_full_fm_fp16(
    out_dir: Path,
    name: str,
    centered_unit: np.ndarray,
    cov: np.ndarray,
) -> None:
    """Save compact FP16 full-resolution centered unit vectors (covered rows only) for lossless cosines."""
    valid_idx = np.flatnonzero(cov > 0.5).astype(np.int32)
    if len(valid_idx) < 16 or centered_unit.shape[1] <= 1:
        return
    np.save(out_dir / f"{name}_mat.npy", centered_unit[valid_idx].astype(np.float16))
    np.save(out_dir / f"{name}_idx.npy", valid_idx)


def _fit_shared_svd_centered(
    centered: np.ndarray,
    cov: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Fit ONE shared cross-species SVD on already-centered unit embeddings strictly on train genes."""
    n, d = centered.shape
    if d <= 1 or cov.sum() < 10:
        return np.zeros((n, n_comp), dtype=np.float32)
    if d <= n_comp:
        out = np.zeros((n, n_comp), dtype=np.float32)
        out[:, :d] = np.where(cov[:, None] > 0.5, centered, 0.0)
        return out
    fit_idx = np.flatnonzero(fit_mask & (cov > 0.5))
    k = min(n_comp, d, max(1, len(fit_idx) - 1))
    svd = TruncatedSVD(n_components=k, random_state=0).fit(centered[fit_idx])
    proj = svd.transform(centered).astype(np.float32)
    proj = np.where(cov[:, None] > 0.5, _l2_norm(proj), 0.0).astype(np.float32)
    if k < n_comp:
        out = np.zeros((n, n_comp), dtype=np.float32)
        out[:, :k] = proj
        return out
    return proj


def _fit_per_species_svd_centered(
    centered: np.ndarray,
    cov: np.ndarray,
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Fit per-species SVDs on train-centered embeddings (prevents housekeeping PC1 collapse)."""
    n, d = centered.shape
    out = np.zeros((n, n_comp), dtype=np.float32)
    if d <= 1:
        return out
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        cnt = int(m_sp.sum())
        if cnt < 4:
            continue
        sub = centered[m_sp]
        if d <= n_comp:
            out[m_sp, :d] = _l2_norm(sub)
        else:
            m_fit = m_sp & fit_mask
            fit_rows = centered[m_fit] if int(m_fit.sum()) >= n_comp + 4 else sub
            k = min(n_comp, d, fit_rows.shape[0] - 1)
            svd = TruncatedSVD(n_components=k, random_state=0).fit(fit_rows)
            out[m_sp, :k] = _l2_norm(svd.transform(sub).astype(np.float32))
    return out


def _load_per_species_svd(
    view_name: str,
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray]:
    mat, cov = _load_raw_views_merged((view_name,), key_to_i, n_genes)
    if mat.shape[1] <= 1:
        return np.zeros((n_genes, n_comp), dtype=np.float32), cov
    centered = _center_unit_by_species(mat, cov, fit_mask, species_ids)
    return _fit_per_species_svd_centered(centered, cov, species_ids, fit_mask, n_comp), cov


def _load_shared_euk_evo(
    prefix: str,
    suffix: str,
    mat_fname: str,
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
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
        dp = evo_dir / f"{prefix}_{sp}_{suffix}"
        if (dp / mat_fname).exists() and (dp / "units.parquet").exists() and (dp / "genes.parquet").exists():
            avail.append(sp)
            unit_lists[sp] = pl.read_parquet(dp / "units.parquet")["unit"].cast(pl.String).to_list()

    if len(avail) < 2:
        z = np.zeros((n_genes, n_comp), dtype=np.float32)
        z1 = np.zeros(n_genes, dtype=np.float32)
        return z, z1, z1, z1

    common_units = sorted(set.intersection(*(set(unit_lists[sp]) for sp in avail)))
    n_u = len(common_units)
    raw = np.zeros((n_genes, n_u), dtype=np.float32)
    cov = np.zeros(n_genes, dtype=np.float32)
    frac_stat = np.zeros(n_genes, dtype=np.float32)
    rate_stat = np.zeros(n_genes, dtype=np.float32)

    for sp in avail:
        dp = evo_dir / f"{prefix}_{sp}_{suffix}"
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
        sub = M[:, col_idx_list].toarray().T.astype(np.float32)
        glob_arr = np.asarray(glob_idx_list, dtype=np.int32)
        frac_stat[glob_arr] = sub.mean(axis=1)
        if rates_sp is not None:
            rv = np.nan_to_num(rates_sp[col_idx_list], nan=0.0, posinf=0.0, neginf=0.0)
            rate_stat[glob_arr] = np.log1p(np.maximum(0.0, rv))
        raw[glob_arr] = _l2_norm(sub)
        cov[glob_arr] = 1.0

    centered = _center_unit_by_species(raw, cov, fit_mask, species_ids)
    svd_proj = _fit_shared_svd_centered(centered, cov, fit_mask, n_comp)
    return svd_proj, cov, frac_stat, rate_stat


def _fit_sparse_npz_svd(
    dir_name: str,
    mat_fname: str,
    sp: str,
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
    fit_mask: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Fit a train-only TruncatedSVD on a single evolutionary/tumor sparse `(U, G)` `.npz` matrix."""
    dp = DATA_DIR / "evo" / dir_name
    out = np.zeros((n_genes, n_comp), dtype=np.float32)
    if not (dp / mat_fname).exists() or not (dp / "genes.parquet").exists():
        return out
    M = sparse.load_npz(dp / mat_fname).tocsc()
    genes_sp = pl.read_parquet(dp / "genes.parquet")["gene"].to_list()
    cols, globs = [], []
    for ci, g in enumerate(genes_sp):
        gi = key_to_i.get((sp, g)) if g else None
        if gi is not None:
            cols.append(ci)
            globs.append(gi)
    if len(cols) < n_comp + 8:
        return out
    G = M[:, cols].T.tocsr().astype(np.float32)  # (G_mapped, U)
    rn = np.sqrt(np.asarray(G.power(2).sum(axis=1)).ravel())
    G = (sparse.diags(np.where(rn > 0, 1.0 / np.maximum(rn, 1e-8), 0.0).astype(np.float32)) @ G).tocsr()
    glob_arr = np.asarray(globs, dtype=np.int32)
    tr_loc = np.flatnonzero(fit_mask[glob_arr])
    fit_G = G[tr_loc] if len(tr_loc) >= n_comp + 8 else G
    k = min(n_comp, fit_G.shape[0] - 1, fit_G.shape[1] - 1)
    if k < 4:
        return out
    svd = TruncatedSVD(n_components=k, random_state=0).fit(fit_G)
    out[glob_arr, :k] = _l2_norm(svd.transform(G).astype(np.float32))
    return out


def _load_mouse_to_human_orthologs() -> dict[str, list[str]]:
    p = DATA_DIR / "features" / "ortho_pairs.parquet"
    if not p.exists():
        return {}
    df = pl.read_parquet(p, columns=["species_a", "gene_a", "species_b", "gene_b"])
    m2h: dict[str, list[str]] = {}
    for sa, ga, sb, gb in zip(
        df["species_a"].to_list(), df["gene_a"].to_list(), df["species_b"].to_list(), df["gene_b"].to_list()
    ):
        if sa == "mmus" and sb == "human" and ga and gb:
            m2h.setdefault(ga, []).append(gb)
        elif sa == "human" and sb == "mmus" and ga and gb:
            m2h.setdefault(gb, []).append(ga)
    return m2h


def _load_phenotype_sets(sp: str) -> dict[str, set[str]]:
    """Load single-gene mutant phenotype term sets per species (human via IMPC mouse orthologs)."""
    out_dir = DATA_DIR / "outcomes"
    sets: dict[str, set[str]] = {}
    if sp == "scer":
        p = out_dir / "sgd_phenotypes" / "table.parquet"
        if p.exists():
            df = pl.read_parquet(p, columns=["gene_a", "apo_id"])
            for g, t in zip(df["gene_a"].to_list(), df["apo_id"].to_list()):
                if g and t:
                    sets.setdefault(g, set()).add(t)
    elif sp == "spom":
        p = out_dir / "pombase_phenotypes" / "table.parquet"
        if p.exists():
            df = pl.read_parquet(p, columns=["gene_a", "fypo_id"])
            for g, t in zip(df["gene_a"].to_list(), df["fypo_id"].to_list()):
                if g and t:
                    sets.setdefault(g, set()).add(t)
    elif sp == "cele":
        p = out_dir / "wormbase_phenotypes" / "table.parquet"
        if p.exists():
            df = pl.read_parquet(p, columns=["gene_a", "phenotype_id"])
            for g, t in zip(df["gene_a"].to_list(), df["phenotype_id"].to_list()):
                if g and t:
                    sets.setdefault(g, set()).add(t)
    elif sp == "mmus":
        p = out_dir / "impc_phenotypes" / "table.parquet"
        if p.exists():
            df = pl.read_parquet(p, columns=["gene_a", "mp_id"])
            for g, t in zip(df["gene_a"].to_list(), df["mp_id"].to_list()):
                if g and t:
                    sets.setdefault(g, set()).add(t)
    elif sp == "human":
        p = out_dir / "impc_phenotypes" / "table.parquet"
        if p.exists():
            m2h = _load_mouse_to_human_orthologs()
            df = pl.read_parquet(p, columns=["gene_a", "mp_id"])
            for mg, t in zip(df["gene_a"].to_list(), df["mp_id"].to_list()):
                if mg and t:
                    for hg in m2h.get(mg, ()):
                        sets.setdefault(hg, set()).add(t)
    return sets


def _fit_geneset_svd(
    sets: dict[str, set[str]],
    sp: str,
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
    fit_mask: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Fit a train-only TF-IDF SVD over sparse gene->term annotations."""
    out = np.zeros((n_genes, n_comp), dtype=np.float32)
    if len(sets) < 32:
        return out
    t_cnt: dict[str, int] = {}
    mapped: list[tuple[int, set[str]]] = []
    for g, ts in sets.items():
        gi = key_to_i.get((sp, g))
        if gi is not None and ts:
            mapped.append((gi, ts))
            if fit_mask[gi]:
                for t in ts:
                    t_cnt[t] = t_cnt.get(t, 0) + 1
    vocab = [t for t, c in sorted(t_cnt.items()) if c >= 3]
    if len(vocab) < 8 or len(mapped) < 32:
        return out
    t2c = {t: i for i, t in enumerate(vocab)}
    n_tr = max(1, sum(1 for gi, _ in mapped if fit_mask[gi]))
    idf = np.array([math.log((n_tr + 1.0) / (t_cnt[t] + 1.0)) + 1.0 for t in vocab], dtype=np.float32)
    rows, cols, vals = [], [], []
    globs = []
    for r_i, (gi, ts) in enumerate(mapped):
        globs.append(gi)
        for t in ts:
            ci = t2c.get(t)
            if ci is not None:
                rows.append(r_i)
                cols.append(ci)
                vals.append(float(idf[ci]))
    if not rows:
        return out
    X = sparse.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(len(mapped), len(vocab))).tocsr()
    glob_arr = np.asarray(globs, dtype=np.int32)
    tr_loc = np.flatnonzero(fit_mask[glob_arr])
    fit_X = X[tr_loc] if len(tr_loc) >= n_comp + 8 else X
    k = min(n_comp, fit_X.shape[0] - 1, fit_X.shape[1] - 1)
    if k < 4:
        return out
    svd = TruncatedSVD(n_components=k, random_state=0).fit(fit_X)
    out[glob_arr, :k] = _l2_norm(svd.transform(X).astype(np.float32))
    return out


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
    n_cells = n_x0 + 1
    id_to_cidx = {mid: i + 1 for i, mid in enumerate(x0_ids)}
    alias_to_cidx: dict[str, int] = dict(id_to_cidx)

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

    h_genes = sorted(g for (sp, g) in key_to_i if sp == "human")
    gene_to_hslot = np.zeros(n_genes, dtype=np.int32)
    hgene_to_slot: dict[str, int] = {}
    for slot_i, g in enumerate(h_genes, start=1):
        hgene_to_slot[g] = slot_i
        gene_to_hslot[key_to_i[("human", g)]] = slot_i
    n_hslots = len(h_genes) + 1
    cell_dosage_i8 = np.zeros((n_cells, n_hslots, 4), dtype=np.int8)

    def _quant(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(arr / DOSAGE_SCALE), -127, 127).astype(np.int8)

    # 1. Basal expression SVD (128d) strictly using train-split (split==0) genes + per-cell dosage ch 0
    ex_genes = [str(g) for g in z["expression_genes"]]
    ex_raw = np.asarray(z["expression_values"], dtype=np.float32)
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

        matched_cidx, matched_r = [], []
        for mid, cidx in id_to_cidx.items():
            ri = unit_to_r.get(mid)
            if ri is not None:
                matched_cidx.append(cidx)
                matched_r.append(ri)

        if matched_r:
            inact_sub = inact_m[matched_r]
            mut_sub = mut_m[matched_r] if mut_m is not None else None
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

    uniq_lin = sorted(set(lin_map.values()))
    lin_to_id = {ln: i + 1 for i, ln in enumerate(uniq_lin)}
    cell_lineage_id = np.zeros(n_cells, dtype=np.int32)
    for mid, cidx in id_to_cidx.items():
        ln = lin_map.get(mid)
        if ln:
            cell_lineage_id[cidx] = lin_to_id[ln]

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


def _pack_tabular_viab_corpora(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
    viab_start_id: int,
) -> tuple[list[dict[str, Any]], int]:
    """Pack tabular single-gene viability/essentiality resources into unified viability matrices."""
    out_dir = DATA_DIR / "outcomes"
    tab_specs: list[tuple[str, str, dict[str, float]]] = []

    # 1. Costanzo 2016 single-mutant fitness (scer, lower = sicker)
    p = out_dir / "costanzo2016_smf" / "table.parquet"
    if p.exists():
        df = pl.read_parquet(p)
        fcol = "fitness_30" if "fitness_30" in df.columns else "fitness_26"
        agg = (
            df.filter(pl.col("gene_a").is_not_null() & pl.col(fcol).is_finite())
            .group_by("gene_a")
            .agg(pl.col(fcol).mean().alias("v"))
        )
        tab_specs.append(("costanzo2016_smf", "scer", dict(zip(agg["gene_a"].to_list(), agg["v"].to_list()))))

    # 2. Hayles 2013 pombe deletion dispensability (E = essential -> -1, V = viable -> +0.3)
    p = out_dir / "hayles2013_deletions" / "table.parquet"
    if p.exists():
        df = pl.read_parquet(p, columns=["gene_a", "dispensability"])
        mp: dict[str, float] = {}
        for g, d in zip(df["gene_a"].to_list(), df["dispensability"].to_list()):
            if g and d in ("E", "V"):
                mp[g] = -1.0 if d == "E" else 0.3
        tab_specs.append(("hayles2013_deletions", "spom", mp))

    # 3. IMPC mouse in-vivo knockout viability
    p = out_dir / "impc_viability" / "table.parquet"
    if p.exists():
        df = pl.read_parquet(p, columns=["gene_a", "gene_call"])
        cmap = {"lethal": -1.0, "subviable": -0.5, "viable": 0.3}
        mp = {}
        for g, c in zip(df["gene_a"].to_list(), df["gene_call"].to_list()):
            if g and c in cmap:
                mp[g] = min(mp.get(g, 1.0), cmap[c])
        tab_specs.append(("impc_viability", "mmus", mp))

    # 4. Multi-species essentiality consensus calls (5 species: human, scer, spom, cele, mmus)
    p = out_dir / "essentiality_calls" / "table.parquet"
    if p.exists():
        df = pl.read_parquet(p, columns=["species", "gene_a", "call"])
        cmap = {"essential": -1.0, "partial": -0.5, "non_essential": 0.3}
        for sp in ("human", "scer", "spom", "cele", "mmus"):
            sub = df.filter(pl.col("species") == sp)
            mp = {}
            for g, c in zip(sub["gene_a"].to_list(), sub["call"].to_list()):
                if g and c in cmap:
                    mp[g] = cmap[c]
            if len(mp) >= 100:
                tab_specs.append((f"essentiality_{sp}", sp, mp))

    viab_meta: list[dict[str, Any]] = []
    tot_entries = 0
    vid = viab_start_id
    for vname, vsp, gmap in tab_specs:
        col_gids, col_splits, vals = [], [], []
        for g, v in sorted(gmap.items()):
            gi = key_to_i.get((vsp, g))
            if gi is None or not math.isfinite(v):
                continue
            gs = int(gene_splits[gi])
            if gs == 2:
                continue
            col_gids.append(gi)
            col_splits.append(gs)
            vals.append(float(v))
        if len(col_gids) < 64:
            continue
        arr = np.asarray(vals, dtype=np.float32)
        sp_arr = np.asarray(col_splits, dtype=np.int8)
        tr_m = sp_arr == 0
        if tr_m.sum() < 32:
            continue
        mu = float(arr[tr_m].mean())
        sd = max(float(arr[tr_m].std()), 1e-4)
        blk = np.clip((arr - mu) / sd, -8.0, 8.0).astype(np.float16)[None, :]
        np.save(CACHE_DIR / "viab" / f"{vname}.npy", blk)
        np.savez(
            CACHE_DIR / "viab" / f"{vname}_meta.npz",
            col_gids=np.asarray(col_gids, dtype=np.int32),
            col_splits=sp_arr,
            row_cell_idxs=np.zeros(1, dtype=np.int32),
        )
        viab_meta.append({
            "name": vname,
            "viab_id": vid,
            "species": vsp,
            "species_id": SP_TO_ID[vsp],
            "n_contexts": 1,
            "n_mapped_cells": 0,
            "n_train_genes": int(tr_m.sum()),
            "n_val_genes": int((sp_arr == 1).sum()),
            "mu": mu,
            "sd": sd,
        })
        tot_entries += blk.size
        vid += 1
    return viab_meta, tot_entries


def _pack_pert_epi_triples(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
    alias_to_cidx: dict[str, int],
) -> list[dict[str, Any]]:
    """Extract matched (A, B, A+B) double-KO transcriptional epistasis triples (Y_AB - Y_A - Y_B)."""
    out_dir = DATA_DIR / "outcomes"
    epi_dir = CACHE_DIR / "pert_epi"
    epi_dir.mkdir(exist_ok=True)
    epi_meta: list[dict[str, Any]] = []

    for cid, (cname, csp, base_mode) in enumerate(PERT_EPI_CORPORA):
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        X_raw = np.asarray(np.load(cp / "X.npy"), dtype=np.float32)
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")

        col_keep, col_gids = [], []
        seen_c: set[int] = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = key_to_i.get((csp, g)) if g else None
            if gi is not None and gi not in seen_c:
                seen_c.add(gi)
                col_keep.append(ci)
                col_gids.append(gi)
        if len(col_keep) < 64:
            continue
        col_keep_arr = np.asarray(col_keep, dtype=np.int32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)

        singles: dict[tuple[str, str], list[int]] = {}
        doubles: list[tuple[int, str, str, str, str]] = []
        for ri, r in enumerate(obs.iter_rows(named=True)):
            pt = str(r.get("pert_type") or "").lower()
            if pt == "control":
                continue
            ga, gb = r.get("gene_a"), r.get("gene_b")
            cell = str(r.get("cell") or "")
            cond = str(r.get("condition") or r.get("study") or "")
            ctx = f"{cell}|{cond}"
            if ga and not gb:
                singles.setdefault((ctx, ga), []).append(ri)
                singles.setdefault(("", ga), []).append(ri)
            elif ga and gb and ga != gb:
                doubles.append((ri, ctx, cell, ga, gb))

        ga_l, gb_l, cidx_l, spl_l, y_epi_l = [], [], [], [], []
        for ri_ab, ctx, cell, ga, gb in doubles:
            ia = key_to_i.get((csp, ga))
            ib = key_to_i.get((csp, gb))
            if ia is None or ib is None:
                continue
            sa, sb = int(gene_splits[ia]), int(gene_splits[ib])
            if sa == 2 or sb == 2:
                continue
            rs_a = singles.get((ctx, ga)) or singles.get(("", ga))
            rs_b = singles.get((ctx, gb)) or singles.get(("", gb))
            if not rs_a or not rs_b:
                continue
            y_ab = X_raw[ri_ab, col_keep_arr]
            y_a = np.nanmean(X_raw[rs_a][:, col_keep_arr], axis=0)
            y_b = np.nanmean(X_raw[rs_b][:, col_keep_arr], axis=0)
            y_epi = y_ab - y_a - y_b
            ga_l.append(ia)
            gb_l.append(ib)
            cidx_l.append(_resolve_cell_str(cell, alias_to_cidx) if csp == "human" else 0)
            spl_l.append(1 if (sa == 1 or sb == 1) else 0)
            y_epi_l.append(y_epi)

        if not ga_l:
            continue
        Y = np.asarray(y_epi_l, dtype=np.float32)
        spl_arr = np.asarray(spl_l, dtype=np.int8)
        tr_m = spl_arr == 0
        if tr_m.sum() < 4:
            continue
        fin = Y[tr_m]
        fin = fin[np.isfinite(fin)]
        sd = max(float(np.std(fin)), 1e-4)
        Y = np.where(np.isfinite(Y), np.clip(Y / sd, -8.0, 8.0), np.nan).astype(np.float16)

        np.save(epi_dir / f"{cname}.npy", Y)
        np.savez(
            epi_dir / f"{cname}_meta.npz",
            col_gids=col_gids_arr,
            gene_a=np.asarray(ga_l, dtype=np.int32),
            gene_b=np.asarray(gb_l, dtype=np.int32),
            cell_idx=np.asarray(cidx_l, dtype=np.int32),
            splits=spl_arr,
        )
        epi_meta.append({
            "name": cname,
            "epi_id": cid,
            "species": csp,
            "species_id": SP_TO_ID[csp],
            "base_mode": base_mode,
            "n_train": int(tr_m.sum()),
            "n_val": int((spl_arr == 1).sum()),
            "n_cols": int(len(col_gids_arr)),
            "sd": sd,
        })
    return epi_meta


def _pack_evo_ko_corpus(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
) -> tuple[list[dict[str, Any]], int, int]:
    """Pack covariate-adjusted evolutionary & tumor double-LOF selection cohorts (strictly split != 2)."""
    evo_dir = DATA_DIR / "evo"
    ga_parts, gb_parts, sp_parts, cid_parts, yz_parts, dep_parts, spl_parts = [], [], [], [], [], [], []
    evo_meta: list[dict[str, Any]] = []

    for cid, (dname, fname, csp, kind) in enumerate(EVO_KO_CORPORA):
        fp = evo_dir / dname / fname
        if not fp.exists():
            continue
        df = pl.read_parquet(fp)
        zcol = "z_loc" if "z_loc" in df.columns else ("z" if "z" in df.columns else None)
        if zcol is None:
            continue
        has_dir = "direction" in df.columns
        ga_col = df["gene_a"].to_list()
        gb_col = df["gene_b"].to_list()
        z_col = df[zcol].to_numpy().astype(np.float32)
        d_col = df["direction"].to_list() if has_dir else None

        # Vectorized gene lookup
        ga_ids = np.array([key_to_i.get((csp, g), -1) for g in ga_col], dtype=np.int32)
        gb_ids = np.array([key_to_i.get((csp, g), -1) for g in gb_col], dtype=np.int32)
        ok = (ga_ids >= 0) & (gb_ids >= 0) & (ga_ids != gb_ids) & np.isfinite(z_col)
        if not ok.any():
            continue
        ga_ids = ga_ids[ok]
        gb_ids = gb_ids[ok]
        z_ok = z_col[ok]
        sa = gene_splits[ga_ids]
        sb = gene_splits[gb_ids]
        keep = (sa != 2) & (sb != 2)
        if not keep.any():
            continue
        ga_ids = ga_ids[keep]
        gb_ids = gb_ids[keep]
        z_ok = z_ok[keep]
        spl = np.where((sa[keep] == 1) | (sb[keep] == 1), 1, 0).astype(np.int8)
        tr_m = spl == 0
        if int(tr_m.sum()) < 64:
            continue

        if d_col is not None:
            ok_idx = np.flatnonzero(ok)[keep]
            is_dep = np.array([1 if d_col[i] == "depleted" else 0 for i in ok_idx], dtype=np.int8)
        else:
            is_dep = (z_ok < 0.0).astype(np.int8)

        # Robust train-only standardization of z_loc (asinh compresses extreme tails cleanly)
        z_tr = np.arcsinh(z_ok)
        mu = float(z_tr[tr_m].mean())
        sd = max(float(z_tr[tr_m].std()), 1e-4)
        yz = np.clip((z_tr - mu) / sd, -6.0, 6.0).astype(np.float16)

        n_k = len(ga_ids)
        ga_parts.append(ga_ids)
        gb_parts.append(gb_ids)
        sp_parts.append(np.full(n_k, SP_TO_ID[csp], dtype=np.int8))
        cid_parts.append(np.full(n_k, cid, dtype=np.int8))
        yz_parts.append(yz)
        dep_parts.append(is_dep)
        spl_parts.append(spl)
        evo_meta.append({
            "name": f"{dname}/{fname}",
            "cohort_id": cid,
            "species": csp,
            "kind": kind,
            "n_train": int(tr_m.sum()),
            "n_val": int((spl == 1).sum()),
            "mu": mu,
            "sd": sd,
        })

    if ga_parts:
        np.savez(
            CACHE_DIR / "evo_ko.npz",
            gene_a=np.concatenate(ga_parts, axis=0),
            gene_b=np.concatenate(gb_parts, axis=0),
            species_id=np.concatenate(sp_parts, axis=0),
            cohort_id=np.concatenate(cid_parts, axis=0),
            y_z=np.concatenate(yz_parts, axis=0),
            is_dep=np.concatenate(dep_parts, axis=0),
            splits=np.concatenate(spl_parts, axis=0),
        )
    tot_tr = sum(x["n_train"] for x in evo_meta)
    tot_va = sum(x["n_val"] for x in evo_meta)
    return evo_meta, tot_tr, tot_va


def _pack_pheno_corpus(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
) -> dict[str, Any]:
    """Pack multi-species single-gene mutant phenotype multi-label supervision (strictly split != 2)."""
    per_sp_cap = N_PHENO_TERMS // len(PHENO_CORPORA)
    term_vocab: list[str] = []
    term_to_id: dict[str, int] = {}
    gene_terms: dict[int, list[int]] = {}
    gene_sp: dict[int, int] = {}

    for _, sp, _ in PHENO_CORPORA:
        sets = _load_phenotype_sets(sp)
        t_cnt: dict[str, int] = {}
        for g, ts in sets.items():
            gi = key_to_i.get((sp, g))
            if gi is not None and int(gene_splits[gi]) == 0:
                for t in ts:
                    t_cnt[t] = t_cnt.get(t, 0) + 1
        top_t = [t for t, c in sorted(t_cnt.items(), key=lambda x: -x[1]) if c >= 10][:per_sp_cap]
        for t in top_t:
            key = f"{sp}:{t}"
            if key not in term_to_id:
                term_to_id[key] = len(term_vocab)
                term_vocab.append(key)
        for g, ts in sets.items():
            gi = key_to_i.get((sp, g))
            if gi is None or int(gene_splits[gi]) == 2:
                continue
            tids = sorted({term_to_id[f"{sp}:{t}"] for t in ts if f"{sp}:{t}" in term_to_id})
            if tids:
                gene_terms[gi] = tids
                gene_sp[gi] = SP_TO_ID[sp]

    n_terms = len(term_vocab)
    if not gene_terms or n_terms < 16:
        return {"n_terms": 0, "n_train_genes": 0, "n_val_genes": 0}

    gids = np.array(sorted(gene_terms.keys()), dtype=np.int32)
    sps = np.array([gene_sp[int(g)] for g in gids], dtype=np.int8)
    spls = np.array([int(gene_splits[int(g)]) for g in gids], dtype=np.int8)
    indptr = np.zeros(len(gids) + 1, dtype=np.int32)
    flat_t: list[int] = []
    for i, g in enumerate(gids):
        ts = gene_terms[int(g)]
        flat_t.extend(ts)
        indptr[i + 1] = len(flat_t)

    # Also save term-to-species ID for species-scoped negative BCE masking
    term_sp = np.array([SP_TO_ID[t.split(":", 1)[0]] for t in term_vocab], dtype=np.int8)
    np.savez(
        CACHE_DIR / "pheno_multilabel.npz",
        gene_ids=gids,
        species_id=sps,
        splits=spls,
        indptr=indptr,
        term_ids=np.asarray(flat_t, dtype=np.int16),
        term_species=term_sp,
    )
    (CACHE_DIR / "pheno_vocab.json").write_text(json.dumps(term_vocab))
    return {
        "n_terms": int(n_terms),
        "n_train_genes": int((spls == 0).sum()),
        "n_val_genes": int((spls == 1).sum()),
    }


def build_principia_cache(force: bool = False) -> Path:
    """Build unified gene universe, lossless full-FM cache, cell-state bank, and zero-leakage corpora."""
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
    (CACHE_DIR / "full_fms").mkdir(exist_ok=True)

    # 1. Gather complete multi-species gene vocabulary across SLB 1 splits, families, outcomes & evo cohorts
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

    # Add genes from master features/genes.parquet + ccle_depmap so evo_ko and pheno have 100% gene coverage
    gf_path = DATA_DIR / "features" / "genes.parquet"
    if gf_path.exists():
        gdf_all = pl.scan_parquet(gf_path).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id"]).collect()
        for sp, g in zip(gdf_all["species"].to_list(), gdf_all["gene_id"].to_list()):
            if g:
                gene_set.add((sp, g))

    ccle_g_p = DATA_DIR / "evo" / "ccle_depmap" / "genes.parquet"
    if ccle_g_p.exists():
        for g in pl.read_parquet(ccle_g_p)["gene"].drop_nulls().to_list():
            gene_set.add(("human", g))

    gene_keys = sorted(gene_set)
    n_genes = len(gene_keys)
    key_to_i = {k: i for i, k in enumerate(gene_keys)}
    species_ids = np.array([SP_TO_ID[sp] for sp, _ in gene_keys], dtype=np.int16)
    gene_splits = np.array([gene_split_map.get(k, 0) for k in gene_keys], dtype=np.int8)
    fit_mask = gene_splits == 0

    print(
        f"[corpus] Gene universe: {n_genes:,d} genes across {len(SPECIES_LIST)} species "
        f"(train={int((gene_splits==0).sum()):,d}, val={int((gene_splits==1).sum()):,d}, test={int((gene_splits==2).sum()):,d})"
    )

    # 2. Build basal cell-state bank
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
        f"[corpus] Cell-state bank: {cell_bank['n_cells']-1} human lines, {cell_bank['n_lineages']-1} lineages, "
        f"{n_les_cells} cells with train-split lesions ({len(cell_bank['cell_lesion_gids']):,d})"
    )

    # 3. Universal cross-species embeddings + lossless full-resolution FP16 cache
    fm_dir = CACHE_DIR / "full_fms"

    def _load_center_save_shared(
        fm_name: str, views: tuple[str, ...], n_comp: int
    ) -> tuple[np.ndarray, np.ndarray]:
        raw, cov = _load_raw_views_merged(views, key_to_i, n_genes)
        cent = _center_unit_by_species(raw, cov, fit_mask, species_ids)
        del raw
        _save_full_fm_fp16(fm_dir, fm_name, cent, cov)
        svd_p = _fit_shared_svd_centered(cent, cov, fit_mask, n_comp)
        del cent
        return svd_p, cov

    esmc_192, esmc_cov = _load_center_save_shared("esmc_6b", ("esmc_6b",), 192)
    prott5_128, prott5_cov = _load_center_save_shared("prott5", ("prott5",), 128)
    saprot_96, saprot_cov = _load_center_save_shared("saprot_1b", ("saprot_1b",), 96)
    ankh3_64, ankh3_cov = _load_center_save_shared("ankh3_large", ("ankh3_large",), 64)
    harrier_96, harrier_cov = _load_center_save_shared("harrier_0p6b", ("harrier_0p6b",), 96)
    qwen_128, qwen_cov = _load_center_save_shared("qwen3_4b", ("qwen3_4b",), 128)
    medcpt_64, medcpt_cov = _load_center_save_shared("medcpt", ("medcpt",), 64)
    tf_euk_128, tf_euk_cov = _load_center_save_shared("tf_exemplar", ("transcriptformer", "transcriptformer_ood"), 128)
    dna_gen_64, dna_gen_cov = _load_center_save_shared("generator_tx", ("generator_tx",), 64)

    # Save additional full-res universal FMs used in exact pairwise cosines (`esm2_3b`, `ppi_spec`, `ppi_emb`, `string_spec`)
    for extra_name, extra_views in (
        ("esm2_3b", ("esm2_3b",)),
        ("ppi_spec", ("ppi_spec",)),
        ("ppi_emb", ("ppi_emb",)),
        ("string_spec", ("string_spec",)),
    ):
        raw, cov = _load_raw_views_merged(extra_views, key_to_i, n_genes)
        cent = _center_unit_by_species(raw, cov, fit_mask, species_ids)
        _save_full_fm_fp16(fm_dir, extra_name, cent, cov)
        del raw, cent

    # AlphaFold 3D structural descriptors (17d standardized on train genes)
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

    # Universal mRNA/protein stability (2d) + paralog family size stats (4d)
    stab_parafam = np.zeros((n_genes, 6), dtype=np.float32)
    gs_path = DATA_DIR / "features" / "gene_stability.parquet"
    if gs_path.exists():
        gs_df = pl.scan_parquet(gs_path).filter(pl.col("species").is_in(SPECIES_LIST)).select(
            ["species", "gene_id", "mrna_hl_consensus_z", "prot_hl_consensus_z"]
        ).collect()
        for sp, g, mh, ph in zip(
            gs_df["species"].to_list(), gs_df["gene_id"].to_list(),
            gs_df["mrna_hl_consensus_z"].to_list(), gs_df["prot_hl_consensus_z"].to_list(),
        ):
            idx = key_to_i.get((sp, g))
            if idx is not None:
                if mh is not None and math.isfinite(mh):
                    stab_parafam[idx, 0] = float(np.clip(mh, -4.0, 4.0))
                if ph is not None and math.isfinite(ph):
                    stab_parafam[idx, 1] = float(np.clip(ph, -4.0, 4.0))
    pf_path = DATA_DIR / "features" / "paralog_family_stats.parquet"
    if pf_path.exists():
        pfd = pl.scan_parquet(pf_path).filter(pl.col("species").is_in(SPECIES_LIST)).select(
            ["species", "gene_id", "n_hits", "n_e10", "n_id30", "n_id50"]
        ).collect()
        for sp, g, c0, c1, c2, c3 in zip(
            pfd["species"].to_list(), pfd["gene_id"].to_list(),
            pfd["n_hits"].to_list(), pfd["n_e10"].to_list(), pfd["n_id30"].to_list(), pfd["n_id50"].to_list(),
        ):
            idx = key_to_i.get((sp, g))
            if idx is not None:
                for k, v in enumerate((c0, c1, c2, c3)):
                    if v is not None and math.isfinite(v):
                        stab_parafam[idx, 2 + k] = math.log1p(max(0.0, float(v)))
        for k in range(2, 6):
            fm = fit_mask & (stab_parafam[:, k] > 0)
            if fm.sum() > 16:
                m0, s0 = float(stab_parafam[fm, k].mean()), max(float(stab_parafam[fm, k].std()), 1e-4)
                stab_parafam[:, k] = np.clip((stab_parafam[:, k] - m0) / s0, -4.0, 4.0)

    # 4. Inductive 1-hop & 2-hop biological graph context over esmc + prott5 + harrier
    ppi_ctx = np.zeros((n_genes, 96), dtype=np.float32)
    str_ctx = np.zeros((n_genes, 96), dtype=np.float32)
    para_ctx = np.zeros((n_genes, 64), dtype=np.float32)
    hop2_ctx = np.zeros((n_genes, 64), dtype=np.float32)
    deg_feats = np.zeros((n_genes, 6), dtype=np.float32)

    base_96 = np.concatenate([esmc_192[:, :32], prott5_128[:, :32], harrier_96[:, :32]], axis=1)
    base_64 = np.concatenate([esmc_192[:, :32], prott5_128[:, :32]], axis=1)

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
        ppi_ctx[sp_idx] = _l2_norm(A_ppi @ b96)
        str_ctx[sp_idx] = _l2_norm(A_str @ b96)
        para_ctx[sp_idx] = _l2_norm(A_para @ b64)
        hop2_ctx[sp_idx] = _l2_norm(0.5 * (A_ppi @ (A_ppi @ b64)) + 0.5 * (A_para @ (A_ppi @ b64)))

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

    cov_flags = np.stack([
        esmc_cov, prott5_cov, saprot_cov, ankh3_cov, harrier_cov,
        qwen_cov, medcpt_cov, tf_euk_cov, dna_gen_cov, af_cov,
    ], axis=1).astype(np.float32)

    # 5. Universal shared-Eukaryota evolutionary profiles (5,245 OrthoDB species!) + FBA GEM essentiality
    phylo_96, phylo_cov, frac_abs, _ = _load_shared_euk_evo(
        "phylo", "odb_eukaryota", "absent.npz", key_to_i, n_genes, species_ids, fit_mask, 96
    )
    loss_48, loss_cov, _, log_loss_rate = _load_shared_euk_evo(
        "loss", "eukaryota", "loss.npz", key_to_i, n_genes, species_ids, fit_mask, 48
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
                    r_clip = float(np.clip(rv, 0.0, 1.0))
                    fba_ratio[gi] = min(fba_ratio[gi], r_clip) if fba_cov[gi] > 0.5 else r_clip
                if ev is not None and math.isfinite(ev):
                    fba_ess[gi] = max(fba_ess[gi], float(np.clip(ev, 0.0, 1.0)))
                fba_cov[gi] = 1.0

    evo_fba_scalars = np.stack([frac_abs, log_loss_rate, fba_ratio, fba_ess], axis=1).astype(np.float32)
    evo_fba_cov = np.stack([evo_cov, fba_cov], axis=1).astype(np.float32)

    univ_blocks = [
        ("esmc", esmc_192), ("prott5", prott5_128), ("saprot", saprot_96), ("ankh3", ankh3_64),
        ("harrier", harrier_96), ("qwen", qwen_128), ("medcpt", medcpt_64), ("tf_euk", tf_euk_128),
        ("dna_gen", dna_gen_64), ("af", af_mat), ("stab_parafam", stab_parafam),
        ("ppi_ctx", ppi_ctx), ("str_ctx", str_ctx), ("para_ctx", para_ctx), ("hop2_ctx", hop2_ctx),
        ("deg", deg_feats), ("cov", cov_flags), ("phylo_odb", phylo_96), ("loss_euk", loss_48),
        ("evo_fba", evo_fba_scalars), ("evo_fba_cov", evo_fba_cov),
    ]
    univ_slices: dict[str, list[int]] = {}
    off = 0
    for bname, arr in univ_blocks:
        univ_slices[bname] = [off, off + arr.shape[1]]
        off += arr.shape[1]
    X_univ = np.concatenate([a for _, a in univ_blocks], axis=1).astype(np.float32)

    # 6. Per-species rich representation (active in CV3/LOAO; zeroed in xspecies zero-shot)
    def _load_center_save_spec(fm_name: str, views: tuple[str, ...], n_comp: int) -> np.ndarray:
        raw, cov = _load_raw_views_merged(views, key_to_i, n_genes)
        cent = _center_unit_by_species(raw, cov, fit_mask, species_ids)
        del raw
        _save_full_fm_fp16(fm_dir, fm_name, cent, cov)
        svd_p = _fit_per_species_svd_centered(cent, cov, species_ids, fit_mask, n_comp)
        del cent
        return svd_p

    go_64, _ = _load_per_species_svd("go_svd", key_to_i, n_genes, species_ids, fit_mask, 64)
    dom_32, _ = _load_per_species_svd("domain_svd", key_to_i, n_genes, species_ids, fit_mask, 32)
    ppi_spec_64, _ = _load_per_species_svd("ppi_spec", key_to_i, n_genes, species_ids, fit_mask, 64)

    expr1_64 = np.zeros((n_genes, 64), dtype=np.float32)
    for sp_name, vname in [
        ("human", "expr_gtex"), ("scer", "expr_scer_ymc"), ("spom", "expr_spom_cc"),
        ("cele", "expr_cele_modencode"), ("dmel", "expr_dmel_fca"),
        ("mmus", "expr_mmus_tissue"), ("bsub", "expr_bsub_growth"),
    ]:
        e_mat, _ = _load_per_species_svd(vname, key_to_i, n_genes, species_ids, fit_mask, 64)
        m = species_ids == SP_TO_ID[sp_name]
        expr1_64[m] = e_mat[m]

    expr2_64 = np.zeros((n_genes, 64), dtype=np.float32)
    for sp_name, vname in [
        ("human", "expr_hsap_dev"), ("scer", "expr_scer_isolates"), ("spom", "expr_spom_segregants"),
    ]:
        e2_mat, _ = _load_per_species_svd(vname, key_to_i, n_genes, species_ids, fit_mask, 64)
        m = species_ids == SP_TO_ID[sp_name]
        expr2_64[m] = e2_mat[m]

    expr3_32 = np.zeros((n_genes, 32), dtype=np.float32)
    for sp_name, vname in [("human", "expr_ts"), ("scer", "expr_scer_chemostat")]:
        e3_mat, _ = _load_per_species_svd(vname, key_to_i, n_genes, species_ids, fit_mask, 32)
        m = species_ids == SP_TO_ID[sp_name]
        expr3_32[m] = e3_mat[m]

    state_128 = _load_center_save_spec("state_se600m", ("state_se600m",), 128)
    tahoe_128 = _load_center_save_spec("tahoe_x1_3b", ("tahoe_x1_3b",), 128)
    gf_96 = _load_center_save_spec("geneformer_v2", ("geneformer_v2",), 96)
    tf_sap_128 = _load_center_save_spec("tf_sapiens", ("transcriptformer_sapiens",), 128)
    scc_96 = _load_center_save_spec("scconcept_multi", ("scconcept_multi",), 96)
    gcomp_64 = _load_center_save_spec("genecompass", ("genecompass",), 64)
    scgpt_64 = _load_center_save_spec("scgpt", ("scgpt",), 64)
    # Save UCE and scYeast full-res FMs + fold scyeast into scgpt_64's scer slice
    raw_uce, cov_uce = _load_raw_views_merged(("uce",), key_to_i, n_genes)
    _save_full_fm_fp16(fm_dir, "uce", _center_unit_by_species(raw_uce, cov_uce, fit_mask, species_ids), cov_uce)
    del raw_uce
    scy_64 = _load_center_save_spec("scyeast_g2v", ("scyeast_g2v",), 64)
    m_scer = species_ids == SP_TO_ID["scer"]
    scgpt_64[m_scer] = scy_64[m_scer]

    # Species-specific evolutionary & somatic tumor dense .npz SVDs (64d = 32d + 32d)
    evo_sp_a = np.zeros((n_genes, 32), dtype=np.float32)
    evo_sp_b = np.zeros((n_genes, 32), dtype=np.float32)
    for sp_n, d1, f1, d2, f2 in [
        ("human", "tcga_pancan", "inact.npz", "loss_human_odb_metazoa", "loss.npz"),
        ("scer", "loss_scer_odb_fungi", "loss.npz", "peter2018_scer", "lof_any.npz"),
        ("spom", "loss_spom_odb_ascomycota", "loss.npz", "loss_spom_odb_fungi", "loss.npz"),
        ("cele", "loss_cele_odb_metazoa", "loss.npz", "cendr_cele", "lof.npz"),
    ]:
        m = species_ids == SP_TO_ID[sp_n]
        evo_sp_a[m] = _fit_sparse_npz_svd(d1, f1, sp_n, key_to_i, n_genes, fit_mask, 32)[m]
        evo_sp_b[m] = _fit_sparse_npz_svd(d2, f2, sp_n, key_to_i, n_genes, fit_mask, 32)[m]

    # Species-specific single-gene mutant phenotype SVDs (32d)
    pheno_sp_32 = np.zeros((n_genes, 32), dtype=np.float32)
    for sp_n in ("human", "scer", "spom", "cele", "mmus"):
        psets = _load_phenotype_sets(sp_n)
        if psets:
            m = species_ids == SP_TO_ID[sp_n]
            pheno_sp_32[m] = _fit_geneset_svd(psets, sp_n, key_to_i, n_genes, fit_mask, 32)[m]

    spec_blocks = [
        ("go", go_64), ("dom", dom_32), ("ppi_spec", ppi_spec_64),
        ("expr1", expr1_64), ("expr2", expr2_64), ("expr3", expr3_32),
        ("state", state_128), ("tahoe", tahoe_128), ("gf", gf_96),
        ("tf_sap", tf_sap_128), ("scconcept", scc_96), ("genecompass", gcomp_64), ("scgpt", scgpt_64),
        ("evo_sp_a", evo_sp_a), ("evo_sp_b", evo_sp_b), ("pheno_sp", pheno_sp_32),
    ]
    spec_slices: dict[str, list[int]] = {}
    off = 0
    for bname, arr in spec_blocks:
        spec_slices[bname] = [off, off + arr.shape[1]]
        off += arr.shape[1]
    X_spec = np.concatenate([a for _, a in spec_blocks], axis=1).astype(np.float32)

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
    print(f"[corpus] Saved gene features + full-res FMs: X_univ={X_univ.shape}, X_spec={X_spec.shape} in {time.perf_counter()-t0:.1f}s")

    # 7. Pack standardized FP16 perturbation trajectories (strictly split != 2)
    context_vocab: dict[str, int] = {"<unk>": 0}
    pert_meta: list[dict[str, Any]] = []
    tot_tr_rows = tot_va_rows = tot_entries = tot_pert_mapped_cells = 0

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

        col_keep, col_gids = [], []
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

        row_keep, row_targets, row_modes, row_doses, row_ctxs, row_cidxs, row_splits = [], [], [], [], [], [], []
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
        c_mu, c_sd = float(np.mean(fin)), float(np.std(fin))
        if c_sd < 1e-6:
            continue

        n_r, n_c = len(row_keep_arr), len(col_keep_arr)
        out_fp = CACHE_DIR / "corpora" / f"{cname}.npy"
        X_out = np.lib.format.open_memmap(out_fp, mode="w+", dtype=np.float16, shape=(n_r, n_c))
        for s0 in range(0, n_r, 2048):
            s1 = min(n_r, s0 + 2048)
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
            "name": cname, "corpus_id": cid, "species": osp, "species_id": SP_TO_ID[osp],
            "n_rows": int(n_r), "n_train": int(len(tr_pos)), "n_val": int(len(va_pos)),
            "n_cols": int(n_c), "n_mapped_cells": int((row_cidxs_arr > 0).sum()),
            "mu": c_mu, "sd": c_sd,
        })
        tot_tr_rows += len(tr_pos)
        tot_va_rows += len(va_pos)
        tot_entries += n_r * n_c
        tot_pert_mapped_cells += int((row_cidxs_arr > 0).sum())

    print(
        f"[corpus] Packed {len(pert_meta)} perturbation corpora: {tot_tr_rows:,d} train + {tot_va_rows:,d} val "
        f"({tot_pert_mapped_cells:,d} with x0, {tot_entries/1e9:.2f}B readouts) in {time.perf_counter()-t0:.1f}s"
    )

    # 7b. Pack matched double-KO transcriptional epistasis triples (A, B, A+B)
    pert_epi_meta = _pack_pert_epi_triples(key_to_i, gene_splits, alias_to_cidx)
    print(
        f"[corpus] Packed {len(pert_epi_meta)} double-KO transcriptional epistasis corpora: "
        f"{sum(x['n_train'] for x in pert_epi_meta)} train + {sum(x['n_val'] for x in pert_epi_meta)} val triples"
    )

    # 8. Pack standardized FP16 viability landscapes (dense + tabular)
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
        if vname == "hart_tko":
            blk = -blk
        if is_orcs:
            ref_map = ref_viab_profiles.get(vsp)
            ref_tr_vec = np.array([ref_map.get(int(col_gids_arr[c]), np.nan) for c in tr_cols], dtype=np.float32) if ref_map else None
            valid_rows, norm_rows = [], []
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
            v_mu, v_sd = float(np.mean(fin)), float(np.std(fin))
            if v_sd < 1e-6:
                continue
            blk = np.where(np.isfinite(blk), np.clip((blk - v_mu) / v_sd, -8.0, 8.0), np.nan).astype(np.float16)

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
            "name": vname, "viab_id": vid, "species": vsp, "species_id": SP_TO_ID[vsp],
            "n_contexts": int(blk.shape[0]), "n_mapped_cells": int((row_cidxs > 0).sum()),
            "n_train_genes": int(len(tr_cols)), "n_val_genes": int((col_splits_arr == 1).sum()),
            "mu": v_mu, "sd": v_sd,
        })
        tot_v_entries += blk.size

    tab_v_meta, tab_v_entries = _pack_tabular_viab_corpora(key_to_i, gene_splits, len(VIAB_CORPORA))
    viab_meta.extend(tab_v_meta)
    tot_v_entries += tab_v_entries
    print(f"[corpus] Packed {len(viab_meta)} viability corpora ({tot_v_entries/1e6:.1f}M entries) in {time.perf_counter()-t0:.1f}s")

    # 9. Pack context-specific human monotherapy pharmacology screens (8 corpora, strict CV3 split)
    mono_tgs, mono_cidx, mono_ds, mono_y, mono_sp = [], [], [], [], []
    mono_meta: list[dict[str, Any]] = []

    for did, (mname, scol, sign_mult) in enumerate(MONO_CORPORA):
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
            has_test = has_val = False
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
            y_rows.append(float(yv) * sign_mult)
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
            "name": mname, "dataset_id": did,
            "n_train": int(tr_m.sum()), "n_val": int((s_arr == 1).sum()),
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
    combo_ta, combo_tb, combo_cidx, combo_spid, combo_cid, combo_mode, combo_y, combo_spl = [], [], [], [], [], [], [], []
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
                has_test = has_val = False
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
        elif cname == "flybase_gene_gi":
            df = pl.read_parquet(tp, columns=["gene_a", "gene_b", "interaction"])
            imap = {"enhanceable": -1.0, "suppressible": 1.0}
            for ga, gb, inter in zip(df["gene_a"].to_list(), df["gene_b"].to_list(), df["interaction"].to_list()):
                yv = imap.get(inter)
                if yv is None:
                    continue
                gi, gj = key_to_i.get((csp, ga)), key_to_i.get((csp, gb))
                if gi is None or gj is None or gi == gj:
                    continue
                sa, sb = int(gene_splits[gi]), int(gene_splits[gj])
                if sa == 2 or sb == 2:
                    continue
                ta_rows.append([gi, -1, -1, -1])
                tb_rows.append([gj, -1, -1, -1])
                c_rows.append(0)
                y_rows.append(yv)
                s_rows.append(1 if (sa == 1 or sb == 1) else 0)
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
            "name": cname, "combo_id": cid_k, "species": csp,
            "n_train": int(tr_m.sum()), "n_val": int((s_arr == 1).sum()),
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

    # 11. Pack evolutionary & somatic tumor double-knockout corpus (34 cohorts, ~7.2M train pairs!)
    evo_meta, tot_evo_tr, tot_evo_va = _pack_evo_ko_corpus(key_to_i, gene_splits)
    print(f"[corpus] Packed {len(evo_meta)} evolutionary-knockout cohorts: {tot_evo_tr:,d} train + {tot_evo_va:,d} val pairs in {time.perf_counter()-t0:.1f}s")

    # 12. Pack multi-species single-gene mutant phenotype ontology corpus
    pheno_meta = _pack_pheno_corpus(key_to_i, gene_splits)
    print(
        f"[corpus] Packed mutant phenotype corpus: {pheno_meta['n_terms']} terms across "
        f"{pheno_meta['n_train_genes']:,d} train + {pheno_meta['n_val_genes']:,d} val genes"
    )

    meta = {
        "version": CACHE_VERSION,
        "n_genes": n_genes,
        "d_univ": int(X_univ.shape[1]),
        "d_spec": int(X_spec.shape[1]),
        "univ_slices": univ_slices,
        "spec_slices": spec_slices,
        "d_cell_x0": CELL_X0_DIM,
        "n_cells": int(cell_bank["n_cells"]),
        "n_lineages": int(cell_bank["n_lineages"]),
        "n_contexts": len(context_vocab),
        "n_pert_corpora": len(pert_meta),
        "n_pert_epi_corpora": len(pert_epi_meta),
        "n_viab_corpora": len(viab_meta),
        "n_mono_corpora": len(mono_meta),
        "n_combo_corpora": len(combo_meta),
        "n_evo_ko_cohorts": len(evo_meta),
        "n_pheno_terms": pheno_meta["n_terms"],
        "tot_train_trajectories": int(tot_tr_rows),
        "tot_val_trajectories": int(tot_va_rows),
        "tot_readout_entries": int(tot_entries),
        "tot_viab_entries": int(tot_v_entries),
        "tot_mono_train": int(tot_mono_tr),
        "tot_mono_val": int(tot_mono_va),
        "tot_combo_train": int(tot_combo_tr),
        "tot_combo_val": int(tot_combo_va),
        "tot_evo_ko_train": int(tot_evo_tr),
        "tot_evo_ko_val": int(tot_evo_va),
        "pert_corpora": pert_meta,
        "pert_epi_corpora": pert_epi_meta,
        "viab_corpora": viab_meta,
        "mono_corpora": mono_meta,
        "combo_corpora": combo_meta,
        "evo_ko_cohorts": evo_meta,
        "pheno": pheno_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[corpus] Cache build complete in {time.perf_counter()-t0:.1f}s")
    return CACHE_DIR


class PrincipiaUniverse:
    """Fast memory-mapped loader for gene features, lossless full-res FMs, cell-state bank, and corpora."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or build_principia_cache(force=False)
        self.meta = json.loads((self.cache_dir / "meta.json").read_text())
        self.X_univ = np.load(self.cache_dir / "X_univ.npy")
        self.X_spec = np.load(self.cache_dir / "X_spec.npy")
        self.species_ids = np.load(self.cache_dir / "species_ids.npy")
        self.gene_splits = np.load(self.cache_dir / "gene_splits.npy")
        self.univ_slices: dict[str, list[int]] = self.meta["univ_slices"]
        self.spec_slices: dict[str, list[int]] = self.meta["spec_slices"]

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
        self.n_evo_ko_cohorts = int(self.meta.get("n_evo_ko_cohorts", 0))
        self.n_pheno_terms = int(self.meta.get("n_pheno_terms", 0))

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

        # Memory-map full-resolution FP16 FMs for zero-loss exact pairwise cosines
        self._full_fms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        fm_dir = self.cache_dir / "full_fms"
        if fm_dir.exists():
            for fm_name, _ in FULL_FM_VIEWS:
                mp = fm_dir / f"{fm_name}_mat.npy"
                ip = fm_dir / f"{fm_name}_idx.npy"
                if mp.exists() and ip.exists():
                    mat_mm = np.load(mp, mmap_mode="r")
                    gids = np.load(ip)
                    g2row = np.full(self.n_genes, -1, dtype=np.int32)
                    g2row[gids] = np.arange(len(gids), dtype=np.int32)
                    self._full_fms[fm_name] = (mat_mm, g2row)

        # Memory-map perturbation corpora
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

        # Double-KO transcriptional epistasis triples
        self.pert_epi_corpora: list[dict[str, Any]] = []
        for em in self.meta.get("pert_epi_corpora", []):
            ename = em["name"]
            Y_mm = np.load(self.cache_dir / "pert_epi" / f"{ename}.npy", mmap_mode="r")
            mz = np.load(self.cache_dir / "pert_epi" / f"{ename}_meta.npz")
            splits = mz["splits"]
            self.pert_epi_corpora.append({
                **em,
                "Y": Y_mm,
                "col_gids": mz["col_gids"],
                "gene_a": mz["gene_a"],
                "gene_b": mz["gene_b"],
                "cell_idx": mz["cell_idx"],
                "tr_idx": np.flatnonzero(splits == 0).astype(np.int32),
                "va_idx": np.flatnonzero(splits == 1).astype(np.int32),
            })
        if self.pert_epi_corpora:
            ew = np.array([math.sqrt(max(1, len(e["tr_idx"]))) for e in self.pert_epi_corpora], dtype=np.float64)
            self.pert_epi_probs = ew / ew.sum()
        else:
            self.pert_epi_probs = np.empty(0, dtype=np.float64)

        # Viability corpora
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

        # Monotherapy pharmacology pool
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

        # Compositional double-perturbation synergy pool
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

        # Evolutionary & somatic tumor double-knockout pool
        self.evo_ko_data: dict[str, np.ndarray] | None = None
        self.evo_tr_by_c: list[np.ndarray] = []
        self.evo_va_by_c: list[np.ndarray] = []
        self.evo_probs: np.ndarray = np.empty(0, dtype=np.float64)
        ep = self.cache_dir / "evo_ko.npz"
        if ep.exists():
            ed = np.load(ep)
            self.evo_ko_data = {k: ed[k] for k in ed.files}
            cids = self.evo_ko_data["cohort_id"]
            spl = self.evo_ko_data["splits"]
            ew = []
            for cid_k in range(len(EVO_KO_CORPORA)):
                tr_i = np.flatnonzero((cids == cid_k) & (spl == 0)).astype(np.int32)
                va_i = np.flatnonzero((cids == cid_k) & (spl == 1)).astype(np.int32)
                if len(tr_i) > 0:
                    self.evo_tr_by_c.append(tr_i)
                    self.evo_va_by_c.append(va_i)
                    # Gently upweight human somatic tumor cohorts + OrthoDB eukaryota/metazoa/fungi
                    kind = EVO_KO_CORPORA[cid_k][3]
                    mult = 1.4 if kind == "tumor" else 1.0
                    ew.append(mult * math.sqrt(len(tr_i)))
            if ew:
                arr = np.asarray(ew, dtype=np.float64)
                self.evo_probs = arr / arr.sum()

        # Multi-species single-gene mutant phenotype multi-label pool
        self.pheno_data: dict[str, np.ndarray] | None = None
        self.pheno_tr_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.pheno_va_idx: np.ndarray = np.empty(0, dtype=np.int32)
        pp = self.cache_dir / "pheno_multilabel.npz"
        if pp.exists():
            pd_z = np.load(pp)
            self.pheno_data = {k: pd_z[k] for k in pd_z.files}
            self.pheno_tr_idx = np.flatnonzero(self.pheno_data["splits"] == 0).astype(np.int32)
            self.pheno_va_idx = np.flatnonzero(self.pheno_data["splits"] == 1).astype(np.int32)

        self._pair_cache: dict[str, dict[str, Any]] = {}

    def resolve_context_cell_idx(self, contexts: list[str] | None, sp: str) -> np.ndarray:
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

    def _full_fm_cos(self, fm_name: str, ga_glob: np.ndarray, gb_glob: np.ndarray) -> np.ndarray:
        """Compute exact uncompressed full-resolution pairwise cosine similarity from FP16 mmap cache."""
        out = np.zeros(len(ga_glob), dtype=np.float32)
        entry = self._full_fms.get(fm_name)
        if entry is None:
            return out
        mat, g2r = entry
        ra = g2r[ga_glob]
        rb = g2r[gb_glob]
        vm = (ra >= 0) & (rb >= 0)
        if not vm.any():
            return out
        vi = np.flatnonzero(vm)
        ra_v, rb_v = ra[vi], rb[vi]
        uniq, inv = np.unique(np.concatenate([ra_v, rb_v]), return_inverse=True)
        # Fast BLAS Gram path: 1,500..8,000 unique genes take <20ms for millions of pairs
        if len(uniq) <= 8192 and len(vi) > len(uniq) * 2:
            sub = np.asarray(mat[uniq], dtype=np.float32)
            gram = sub @ sub.T
            la = inv[:len(vi)]
            lb = inv[len(vi):]
            out[vi] = gram[np.minimum(la, lb), np.maximum(la, lb)]
            return out
        for s0 in range(0, len(vi), 32768):
            s1 = min(len(vi), s0 + 32768)
            ii = vi[s0:s1]
            va = np.asarray(mat[ra[ii]], dtype=np.float32)
            vb = np.asarray(mat[rb[ii]], dtype=np.float32)
            out[ii] = (va * vb).sum(axis=1)
        return out

    def sample_pert_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        n_readouts: int | None = None,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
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

    def sample_pert_epi_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 32,
        n_readouts: int = 1024,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample matched (A, B, A+B) double-KO transcriptional epistasis triples."""
        assert len(self.pert_epi_corpora) > 0
        if split == "train":
            ei = int(rng.choice(len(self.pert_epi_corpora), p=self.pert_epi_probs))
            e = self.pert_epi_corpora[ei]
            pool = e["tr_idx"]
        else:
            valid = [i for i, x in enumerate(self.pert_epi_corpora) if len(x["va_idx"]) >= 2]
            ei = int(rng.choice(valid))
            e = self.pert_epi_corpora[ei]
            pool = e["va_idx"]

        n_b = min(batch_size, len(pool)) if split != "train" else batch_size
        ridx = pool[rng.integers(0, len(pool), size=n_b)]
        n_c = len(e["col_gids"])
        if n_readouts >= n_c:
            Y_sub = np.asarray(e["Y"][ridx])
            rgids = e["col_gids"].astype(np.int64)
        else:
            r_sel = rng.choice(n_c, size=n_readouts, replace=False)
            Y_sub = np.asarray(e["Y"][ridx][:, r_sel])
            rgids = e["col_gids"][r_sel].astype(np.int64)

        return {
            "species_id": np.full(n_b, e["species_id"], dtype=np.int64),
            "base_mode": np.full(n_b, e["base_mode"], dtype=np.int64),
            "gene_a": e["gene_a"][ridx].astype(np.int64),
            "gene_b": e["gene_b"][ridx].astype(np.int64),
            "cell_idx": e["cell_idx"][ridx].astype(np.int64),
            "readout_gids": rgids,
            "y_f16": Y_sub,
        }

    def build_fixed_val_pert_batches(
        self,
        n_batches: int | None = None,
        batch_size: int = 128,
        n_readouts: int = 256,
        seed: int = 12345,
    ) -> list[dict[str, np.ndarray]]:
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

    def build_fixed_val_viab_batches(self, n_batches: int = 16, batch_size: int = 256, seed: int = 54321) -> list[dict[str, np.ndarray]]:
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

    def sample_evo_ko_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample covariate-adjusted evolutionary & tumor double-LOF selection pairs."""
        assert self.evo_ko_data is not None and len(self.evo_tr_by_c) > 0
        if split == "train":
            ci = int(rng.choice(len(self.evo_tr_by_c), p=self.evo_probs))
            pool = self.evo_tr_by_c[ci]
        else:
            valid = [i for i, a in enumerate(self.evo_va_by_c) if len(a) >= 16]
            ci = int(rng.choice(valid))
            pool = self.evo_va_by_c[ci]
        sel = pool[rng.integers(0, len(pool), size=batch_size)]
        ed = self.evo_ko_data
        ga = ed["gene_a"][sel].astype(np.int64)
        gb = ed["gene_b"][sel].astype(np.int64)
        # Random symmetric swap for orientation invariance
        sw = rng.random(batch_size) < 0.5
        a_out = np.where(sw, gb, ga)
        b_out = np.where(sw, ga, gb)
        return {
            "gene_a": a_out,
            "gene_b": b_out,
            "species_id": ed["species_id"][sel].astype(np.int64),
            "cohort_id": ed["cohort_id"][sel].astype(np.int64),
            "y_z": ed["y_z"][sel].astype(np.float32),
            "is_dep": ed["is_dep"][sel].astype(np.float32),
        }

    def build_fixed_val_evo_ko_batches(self, n_batches: int = 12, batch_size: int = 256, seed: int = 24680) -> list[dict[str, np.ndarray]]:
        if self.evo_ko_data is None:
            return []
        valid = [i for i, a in enumerate(self.evo_va_by_c) if len(a) >= 32]
        if not valid:
            return []
        rng = np.random.default_rng(seed)
        ed = self.evo_ko_data
        out = []
        for bi in range(n_batches):
            pool = self.evo_va_by_c[valid[bi % len(valid)]]
            sel = pool[rng.integers(0, len(pool), size=batch_size)]
            out.append({
                "gene_a": ed["gene_a"][sel].astype(np.int64),
                "gene_b": ed["gene_b"][sel].astype(np.int64),
                "species_id": ed["species_id"][sel].astype(np.int64),
                "cohort_id": ed["cohort_id"][sel].astype(np.int64),
                "y_z": ed["y_z"][sel].astype(np.float32),
                "is_dep": ed["is_dep"][sel].astype(np.float32),
            })
        return out

    def sample_pheno_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample single-gene mutant phenotype multi-label batch with species-scoped term mask."""
        assert self.pheno_data is not None and len(self.pheno_tr_idx) > 0
        pool = self.pheno_tr_idx if split == "train" else self.pheno_va_idx
        n_b = min(batch_size, len(pool)) if split != "train" else batch_size
        sel = pool[rng.integers(0, len(pool), size=n_b)]
        pd_d = self.pheno_data
        indptr = pd_d["indptr"]
        tids = pd_d["term_ids"]
        tsp = pd_d["term_species"]
        n_terms = len(tsp)
        y = np.zeros((n_b, n_terms), dtype=np.float32)
        for i, ri in enumerate(sel):
            s0, s1 = int(indptr[ri]), int(indptr[ri + 1])
            if s1 > s0:
                y[i, tids[s0:s1]] = 1.0
        sp_b = pd_d["species_id"][sel].astype(np.int64)
        mask = (sp_b[:, None] == tsp[None, :]).astype(np.float32)
        return {
            "gene_id": pd_d["gene_ids"][sel].astype(np.int64),
            "species_id": sp_b,
            "y": y,
            "mask": mask,
        }

    def sample_lesion_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 128,
        max_lesions: int = 8,
    ) -> dict[str, np.ndarray]:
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
    # Fast vectorized lossless 96d pair feature extraction (strictly symmetric)
    # ------------------------------------------------------------------
    def _load_sparse_evo_rows(
        self,
        dir_name: str,
        mat_fname: str,
        g2l: dict[str, int],
        n: int,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, int]:
        """Load sparse `(G_local, U)` unit-normed matrix, raw binary matrix, gene marginal counts, and N_units."""
        dp = DATA_DIR / "evo" / dir_name
        empty = sparse.csr_matrix((n, 1), dtype=np.float32)
        if not (dp / mat_fname).exists() or not (dp / "genes.parquet").exists():
            return empty, empty, np.zeros(n, dtype=np.float32), 1
        M = sparse.load_npz(dp / mat_fname).tocsc()  # (U, G_sp)
        n_u = max(1, int(M.shape[0]))
        genes_sp = pl.read_parquet(dp / "genes.parquet")["gene"].to_list()
        cols, loc_rows = [], []
        for ci, g in enumerate(genes_sp):
            li = g2l.get(g)
            if li is not None:
                cols.append(ci)
                loc_rows.append(li)
        if not cols:
            return empty, empty, np.zeros(n, dtype=np.float32), n_u
        sub_raw = (M[:, cols].T > 0).astype(np.float32).tocsr()
        loc_arr = np.asarray(loc_rows, dtype=np.int32)
        coo_r = sub_raw.tocoo()
        R_mat = sparse.coo_matrix((coo_r.data, (loc_arr[coo_r.row], coo_r.col)), shape=(n, n_u), dtype=np.float32).tocsr()
        cnt = np.asarray(R_mat.sum(axis=1)).ravel().astype(np.float32)
        rn = np.sqrt(np.maximum(cnt, 0.0))
        U_mat = (sparse.diags(np.where(rn > 0, 1.0 / np.maximum(rn, 1e-8), 0.0).astype(np.float32)) @ R_mat).tocsr()
        return U_mat, R_mat, cnt, n_u

    @staticmethod
    def _dense_cos(mat: np.ndarray, ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
        """Compute exact pairwise cosine similarity on unit-normed dense matrix using fast BLAS Gram when U <= 8192."""
        if len(ra) == 0:
            return np.zeros(0, dtype=np.float32)
        uniq, inv = np.unique(np.concatenate([ra, rb]), return_inverse=True)
        if len(uniq) <= 8192 and len(ra) > len(uniq) * 2:
            sub = np.asarray(mat[uniq], dtype=np.float32)
            gram = sub @ sub.T
            la, lb = inv[:len(ra)], inv[len(ra):]
            return gram[np.minimum(la, lb), np.maximum(la, lb)]
        out = np.empty(len(ra), dtype=np.float32)
        for s0 in range(0, len(ra), 32768):
            s1 = min(len(ra), s0 + 32768)
            out[s0:s1] = (mat[ra[s0:s1]] * mat[rb[s0:s1]]).sum(axis=1)
        return out

    @staticmethod
    def _sparse_dot(M: sparse.csr_matrix, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        """Fast exact row-pair dot products <M[va], M[vb]> via column-chunked BLAS Gram (immune to dense columns)."""
        if M.nnz == 0 or len(va) == 0:
            return np.zeros(len(va), dtype=np.float32)
        uniq, inv = np.unique(np.concatenate([va, vb]), return_inverse=True)
        if len(uniq) <= 8192 and len(va) > len(uniq) * 2:
            sub = M[uniq].tocsc()
            u, c = sub.shape
            gram = np.zeros((u, u), dtype=np.float32)
            step = max(256, min(4096, 16_000_000 // max(1, u)))
            for c0 in range(0, c, step):
                blk = sub[:, c0:min(c, c0 + step)].toarray().astype(np.float32)
                gram += blk @ blk.T
            la, lb = inv[:len(va)], inv[len(va):]
            return gram[np.minimum(la, lb), np.maximum(la, lb)]
        return np.asarray(M[va].multiply(M[vb]).sum(axis=1)).ravel().astype(np.float32)

    @classmethod
    def _sparse_cos(cls, U_mat: sparse.csr_matrix, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        return cls._sparse_dot(U_mat, va, vb)

    @classmethod
    def _sparse_pmi(
        cls,
        R_mat: sparse.csr_matrix,
        cnt: np.ndarray,
        n_u: int,
        va: np.ndarray,
        vb: np.ndarray,
    ) -> np.ndarray:
        """Compute exact smoothed pairwise log2(O/E) PMI on sparse binary event matrices."""
        if R_mat.nnz == 0 or len(va) == 0:
            return np.zeros(len(va), dtype=np.float32)
        n11 = cls._sparse_dot(R_mat, va, vb)
        exp = (cnt[va] * cnt[vb]) / float(max(1, n_u))
        return np.clip(np.log2((n11 + 0.5) / (exp + 0.5)), -4.0, 4.0).astype(np.float32)

    @staticmethod
    def _load_evo_pair_zmap(dir_name: str, fname: str) -> dict[tuple[str, str], float]:
        fp = DATA_DIR / "evo" / dir_name / fname
        if not fp.exists():
            return {}
        sc = pl.scan_parquet(fp)
        cols = list(sc.collect_schema().names())
        zcol = "z_loc" if "z_loc" in cols else ("z" if "z" in cols else None)
        if zcol is None:
            return {}
        df = (
            sc.select(["gene_a", "gene_b", zcol])
            .filter(pl.col("gene_a").is_not_null() & pl.col("gene_b").is_not_null() & pl.col(zcol).is_finite())
            .with_columns(
                pl.min_horizontal("gene_a", "gene_b").alias("g1"),
                pl.max_horizontal("gene_a", "gene_b").alias("g2"),
                pl.col(zcol).clip(-6.0, 6.0).cast(pl.Float32).alias("zv"),
            )
            .select(["g1", "g2", "zv"])
            .collect()
        )
        return dict(zip(zip(df["g1"].to_list(), df["g2"].to_list()), df["zv"].to_list()))

    @staticmethod
    def _build_ic_map(sets: dict[str, set[str]]) -> dict[str, float]:
        t_cnt: dict[str, int] = {}
        for ts in sets.values():
            for t in ts:
                t_cnt[t] = t_cnt.get(t, 0) + 1
        ng = max(1, len(sets))
        return {t: -math.log((c + 1.0) / (ng + 1.0)) for t, c in t_cnt.items()}

    @staticmethod
    def _build_ic_sparse(
        sets: dict[str, set[str]],
        g2l: dict[str, int],
        n: int,
    ) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Build exact IC-weighted sparse `(G, T)` matrix W[g,t]=sqrt(ic[t]) and row IC totals for fast exact IC-Jaccard."""
        if not sets:
            return sparse.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
        t_cnt: dict[str, int] = {}
        for ts in sets.values():
            for t in ts:
                t_cnt[t] = t_cnt.get(t, 0) + 1
        ng = max(1, len(sets))
        t2c = {t: i for i, t in enumerate(t_cnt.keys())}
        ic_arr = np.array([-math.log((c + 1.0) / (ng + 1.0)) for c in t_cnt.values()], dtype=np.float32)
        sqrt_ic = np.sqrt(np.maximum(ic_arr, 1e-8))
        rows, cols, vals = [], [], []
        tot_ic = np.zeros(n, dtype=np.float32)
        for g, ts in sets.items():
            li = g2l.get(g)
            if li is None or not ts:
                continue
            s_ic = 0.0
            for t in ts:
                ci = t2c[t]
                rows.append(li)
                cols.append(ci)
                vals.append(float(sqrt_ic[ci]))
                s_ic += float(ic_arr[ci])
            tot_ic[li] = s_ic
        if not rows:
            return sparse.csr_matrix((n, 1), dtype=np.float32), tot_ic
        W = sparse.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, len(t2c))).tocsr()
        return W, tot_ic

    @classmethod
    def _sparse_ic_jaccard(
        cls,
        W: sparse.csr_matrix,
        tot_ic: np.ndarray,
        va: np.ndarray,
        vb: np.ndarray,
    ) -> np.ndarray:
        """Exact IC-weighted Jaccard via column-chunked BLAS Gram (bit-exact symmetric, immune to root terms)."""
        if W.nnz == 0 or len(va) == 0:
            return np.zeros(len(va), dtype=np.float32)
        inter = cls._sparse_dot(W, va, vb)
        union = tot_ic[va] + tot_ic[vb] - inter
        return np.where(inter > 1e-7, inter / np.maximum(union, 1e-6), 0.0).astype(np.float32)

    def _load_single_pert_profiles(
        self,
        cname: str,
        sp: str,
        keep_direct: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, int], np.ndarray | None, dict[str, int]]:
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
        vp = DATA_DIR / "outcomes" / vname
        if not (vp / "X.npy").exists():
            return None, {}
        Xd = np.asarray(np.load(vp / "X.npy"), dtype=np.float32)
        vd = pl.read_parquet(vp / "var.parquet")["gene"].to_list()
        tr_c = [i for i, g in enumerate(vd) if g and int(self.gene_splits[self.key_to_i.get((sp, g), 0)]) == 0]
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
        go_prop = load_gene_sets(sp, "go_prop")
        cpx_sets = load_gene_sets(sp, "complexes")
        react_sets = load_gene_sets(sp, "reactome")
        loc_sets = load_gene_sets(sp, "loc")
        ukw_sets = load_gene_sets(sp, "uniprot_kw")
        kegg_sets = load_gene_sets(sp, "kegg")
        ipr_sets = load_gene_sets(sp, "interpro")
        og_sets = load_gene_sets(sp, "ortho_groups")
        ec_sets = load_gene_sets(sp, "ec")
        rhea_sets = load_gene_sets(sp, "rhea")
        enz_sets: dict[str, set[str]] = {}
        for d in (ec_sets, rhea_sets):
            for g, ts in d.items():
                enz_sets.setdefault(g, set()).update(ts)

        go_ic = self._build_ic_map(go_sets)
        W_go_prop = self._build_ic_sparse(go_prop, g2l, n)
        W_loc = self._build_ic_sparse(loc_sets, g2l, n)
        W_ukw = self._build_ic_sparse(ukw_sets, g2l, n)
        W_kegg = self._build_ic_sparse(kegg_sets, g2l, n)
        W_ipr = self._build_ic_sparse(ipr_sets, g2l, n)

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

        # Universal exact sparse eukaryotic co-absence (5,250 OrthoDB species!) & co-loss
        U_phylo_odb, R_phylo_odb, cnt_phylo_odb, nu_phylo_odb = self._load_sparse_evo_rows(
            f"phylo_{sp}_odb_eukaryota", "absent.npz", g2l, n
        )
        if U_phylo_odb.nnz == 0:
            U_phylo_odb, R_phylo_odb, cnt_phylo_odb, nu_phylo_odb = self._load_sparse_evo_rows(
                f"phylo_{sp}_eukaryota", "absent.npz", g2l, n
            )
        U_loss_euk, _, _, _ = self._load_sparse_evo_rows(f"loss_{sp}_eukaryota", "loss.npz", g2l, n)

        # Universal protein abundance, paralog age, conservation, stability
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

        # Species-specific caches
        pheno_sets = _load_phenotype_sets(sp)
        W_pheno = self._build_ic_sparse(pheno_sets, g2l, n)
        loc_sp_sets: dict[str, set[str]] = {}
        extra_ppi: dict[tuple[str, str], float] = {}

        cofit_1, cofit_g1 = None, {}
        cofit_2, cofit_g2 = None, {}
        pert_p1 = pert_g1 = pert_d1 = pert_v1 = None
        pert_p2 = pert_g2 = pert_d2 = pert_v2 = None
        pert_p3 = pert_g3 = None

        x0_ex_z = x0_ex_pan = x0_ex_unit = None
        x0_ex_g2i: dict[str, int] = {}
        x0_cn_z = x0_cn_pan = None
        x0_cn_g2i: dict[str, int] = {}
        loeuf_z = np.zeros(n, dtype=np.float32)
        phaplo = np.zeros(n, dtype=np.float32)
        ptriplo = np.zeros(n, dtype=np.float32)
        sp_ab1 = np.zeros(n, dtype=np.float32)
        sp_ab2 = np.zeros(n, dtype=np.float32)

        evo_npz_slots: list[tuple[str, sparse.csr_matrix, sparse.csr_matrix, np.ndarray, int]] = []
        evo_zmaps: list[dict[tuple[str, str], float]] = []

        if sp == "human":
            cofit_1, cofit_g1 = self._load_cofitness_unit("depmap_26q1", "human")
            cofit_2, cofit_g2 = self._load_cofitness_unit("projectscore", "human")
            pert_p1, pert_g1, pert_d1, pert_v1 = self._load_single_pert_profiles("replogle2022_k562_gwps", "human", keep_direct=True)
            pert_p2, pert_g2, pert_d2, pert_v2 = self._load_single_pert_profiles("lincs_xpr_gene", "human", keep_direct=True)
            pert_p3, pert_g3, _, _ = self._load_single_pert_profiles("replogle2022_rpe1", "human", keep_direct=False)
            loc_sp_sets = load_gene_sets("human", "loc_hpa")

            bp = DATA_DIR / "features" / "ppi_bioplex.parquet"
            if bp.exists():
                bdf = pl.read_parquet(bp, columns=["gene_a", "gene_b", "pint_293t"])
                for a, b, v in zip(bdf["gene_a"].to_list(), bdf["gene_b"].to_list(), bdf["pint_293t"].to_list()):
                    if a and b and v is not None and math.isfinite(v):
                        k = (a, b) if a < b else (b, a)
                        extra_ppi[k] = max(extra_ppi.get(k, 0.0), float(v))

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
                    tr_ef = ex_raw[:, ex_tr_cols]
                    tr_ef = tr_ef[np.isfinite(tr_ef)]
                    g_mu = float(tr_ef.mean()) if len(tr_ef) else 0.0
                    g_sd = max(float(tr_ef.std()), 1e-4) if len(tr_ef) else 1.0
                    x0_ex_z = np.where(fin_e, np.clip((ex_raw - g_mu) / g_sd, -4.0, 4.0), np.nan).astype(np.float32)
                    x0_ex_pan = np.nan_to_num(np.nanmean(x0_ex_z, axis=0), nan=0.0).astype(np.float32)
                    x0_ex_unit = _l2_norm(np.where(fin_e, x0_ex_z - x0_ex_pan[None, :], 0.0).astype(np.float32).T)

                    if "copy_number_values" in z and "copy_number_genes" in z:
                        cn_genes = [str(g) for g in z["copy_number_genes"]]
                        x0_cn_g2i = {g: i for i, g in enumerate(cn_genes)}
                        cn_raw = np.asarray(z["copy_number_values"], dtype=np.float32)
                        cn_tr_cols = [
                            ci for ci, g in enumerate(cn_genes)
                            if ("human", g) in self.key_to_i and int(self.gene_splits[self.key_to_i[("human", g)]]) == 0
                        ]
                        fin_c = np.isfinite(cn_raw)
                        tr_cf = cn_raw[:, cn_tr_cols]
                        tr_cf = tr_cf[np.isfinite(tr_cf)]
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

            hi_p = DATA_DIR / "features" / "haploinsufficiency.parquet"
            if hi_p.exists():
                hidf = pl.read_parquet(hi_p).select(["gene_id", "phaplo", "ptriplo"])
                for g, phv, ptv in zip(hidf["gene_id"].to_list(), hidf["phaplo"].to_list(), hidf["ptriplo"].to_list()):
                    li = g2l.get(g)
                    if li is not None:
                        if phv is not None and math.isfinite(phv):
                            phaplo[li] = float(phv)
                        if ptv is not None and math.isfinite(ptv):
                            ptriplo[li] = float(ptv)

            for kind, dname, mfn in [
                ("cos", "loss_human_odb_metazoa", "loss.npz"),
                ("cos", "loss_human_odb_vertebrata", "loss.npz"),
                ("pmi", "tcga_pancan", "inact.npz"),
                ("pmi", "tcga_pancan", "del2.npz"),
                ("cos", "synteny_human", "broken.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))

            z_tcga = self._load_evo_pair_zmap("tcga_pancan", "pairs_del2.cohort+wgd+b_del2.parquet")
            for k, v in self._load_evo_pair_zmap("tcga_pancan", "pairs_inact.cohort+b_inact.parquet").items():
                z_tcga[k] = 0.5 * (z_tcga[k] + v) if k in z_tcga else v
            z_som = self._load_evo_pair_zmap("pcawg_wgs", "pairs_inact.cancer+b_inact.parquet")
            for d_s, f_s in (
                ("msk_impact", "pairs_del2.cancer+panel+b_del2.parquet"),
                ("cmp_wes", "pairs_del2.tissue+b_del2.parquet"),
                ("metabric", "pairs_inact.cancer+b_inact.parquet"),
            ):
                for k, v in self._load_evo_pair_zmap(d_s, f_s).items():
                    z_som[k] = 0.5 * (z_som[k] + v) if k in z_som else v
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_human_odb_eukaryota", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("loss_human_odb_metazoa", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("loss_human_odb_vertebrata", "pairs_loss.group+lenbin.parquet"),
                z_tcga,
                z_som,
            ]

        elif sp == "scer":
            cofit_1, cofit_g1 = self._load_cofitness_unit("yeastphenome_haphom", "scer")
            cofit_2, cofit_g2 = self._load_cofitness_unit("yeastphenome_het", "scer")
            pert_p1, pert_g1, pert_d1, pert_v1 = self._load_single_pert_profiles("kemmeren2014_deleteome", "scer", keep_direct=True)
            pert_p2, pert_g2, pert_d2, pert_v2 = self._load_single_pert_profiles("hughes2000_rosetta", "scer", keep_direct=True)
            pert_p3, pert_g3, _, _ = self._load_single_pert_profiles("mnaimneh2004_tet", "scer", keep_direct=False)
            loc_sp_sets = load_gene_sets("scer", "loc_scer_gfp")

            yp = DATA_DIR / "features" / "ppi_yeast_apms_v3.parquet"
            if yp.exists():
                ydf = pl.read_parquet(yp, columns=["gene_a", "gene_b"])
                for a, b in zip(ydf["gene_a"].to_list(), ydf["gene_b"].to_list()):
                    if a and b and a != b:
                        extra_ppi[(a, b) if a < b else (b, a)] = 1.0

            tr_p = DATA_DIR / "features" / "expr_scer_translation.parquet"
            if tr_p.exists():
                tdf = pl.read_parquet(tr_p).select(["gene_id", "log2_te", "log2_rna_rpkm"])
                g_t = tdf["gene_id"].to_list()
                for col_name, target_arr in (("log2_te", sp_ab1), ("log2_rna_rpkm", sp_ab2)):
                    vals = tdf[col_name].to_numpy().astype(np.float32)
                    tr_m = np.array([
                        math.isfinite(v) and int(self.gene_splits[self.key_to_i.get(("scer", g), 0)]) == 0
                        for g, v in zip(g_t, vals)
                    ], dtype=bool)
                    if tr_m.sum() > 16:
                        mu, sd = float(vals[tr_m].mean()), max(float(vals[tr_m].std()), 1e-4)
                        for g, v in zip(g_t, vals):
                            li = g2l.get(g)
                            if li is not None and math.isfinite(v):
                                target_arr[li] = float(np.clip((v - mu) / sd, -4.0, 4.0))

            for kind, dname, mfn in [
                ("cos", "loss_scer_odb_fungi", "loss.npz"),
                ("cos", "loss_scer_odb_eukaryota", "loss.npz"),
                ("pmi", "peter2018_scer", "lof_any.npz"),
                ("pmi", "y1000_scer_loss", "loss.npz"),
                ("cos", "fungi_scer_loss", "loss.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_scer_odb_fungi", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("loss_scer_odb_eukaryota", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("y1000_scer_loss", "pairs_loss.age_class.parquet"),
                self._load_evo_pair_zmap("peter2018_scer", "pairs_lof_any.clade+ploidy.parquet"),
                self._load_evo_pair_zmap("fungi_scer_loss", "pairs_loss.age_class.parquet"),
            ]

        elif sp == "spom":
            cofit_1, cofit_g1 = self._load_cofitness_unit("rodriguezlopez2023_phenomics", "spom")
            cofit_2, cofit_g2 = self._load_cofitness_unit("han2010_barseq", "spom")
            pert_p1, pert_g1, pert_d1, pert_v1 = self._load_single_pert_profiles("oeztuerk2022_pombe_proteome", "spom", keep_direct=True)
            pert_p2, pert_g2, _, _ = self._load_single_pert_profiles("spom_kinase_deletions_nitrogen", "spom", keep_direct=False)

            ab_p = DATA_DIR / "features" / "expr_spom_abundance.parquet"
            if ab_p.exists():
                adf = pl.read_parquet(ab_p).select(["gene_id", "ribosome_occupancy", "log10_mrna_cpc"])
                g_a = adf["gene_id"].to_list()
                for col_name, target_arr in (("ribosome_occupancy", sp_ab1), ("log10_mrna_cpc", sp_ab2)):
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

            for kind, dname, mfn in [
                ("cos", "loss_spom_odb_ascomycota", "loss.npz"),
                ("cos", "loss_spom_odb_fungi", "loss.npz"),
                ("cos", "phylo_spom_odb_fungi", "absent.npz"),
                ("cos", "fungi_spom_loss", "loss.npz"),
                ("pmi", "jeffares2015_spom", "lof.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_spom_odb_fungi", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("fungi_spom_loss", "pairs_loss.age_class.parquet"),
                self._load_evo_pair_zmap("loss_spom_odb_ascomycota", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("jeffares2015_spom", "pairs_lof.continent.parquet"),
                {},
            ]

        W_loc_sp = self._build_ic_sparse(loc_sp_sets, g2l, n)
        self._pair_cache[sp] = {
            "g2l": g2l,
            "ppi": ppi, "string": string, "para": para, "diam": diam, "extra_ppi": extra_ppi,
            "go": go_sets, "go_ic": go_ic, "W_go_prop": W_go_prop,
            "cpx": cpx_sets, "react": react_sets,
            "W_loc": W_loc, "W_loc_sp": W_loc_sp,
            "W_ukw": W_ukw, "W_kegg": W_kegg, "W_ipr": W_ipr,
            "og": og_sets, "enz": enz_sets,
            "W_pheno": W_pheno,
            "P2_ppi": P2_ppi, "P2_ps": P2_ps, "P2_para_ppi": P2_para_ppi, "U_ppi": U_ppi,
            "U_phylo_odb": U_phylo_odb, "R_phylo_odb": R_phylo_odb,
            "cnt_phylo_odb": cnt_phylo_odb, "nu_phylo_odb": nu_phylo_odb,
            "U_loss_euk": U_loss_euk,
            "pax_rank": pax_rank, "n_paralogs": n_paralogs, "age_mya": age_mya, "phast_rank": phast_rank,
            "cofit_1": cofit_1, "cofit_g1": cofit_g1, "cofit_2": cofit_2, "cofit_g2": cofit_g2,
            "pert_p1": pert_p1, "pert_g1": pert_g1, "pert_d1": pert_d1, "pert_v1": pert_v1,
            "pert_p2": pert_p2, "pert_g2": pert_g2, "pert_d2": pert_d2, "pert_v2": pert_v2,
            "pert_p3": pert_p3, "pert_g3": pert_g3,
            "x0_ex_z": x0_ex_z, "x0_ex_pan": x0_ex_pan, "x0_ex_unit": x0_ex_unit, "x0_ex_g2i": x0_ex_g2i,
            "x0_cn_z": x0_cn_z, "x0_cn_pan": x0_cn_pan, "x0_cn_g2i": x0_cn_g2i,
            "loeuf_z": loeuf_z, "phaplo": phaplo, "ptriplo": ptriplo, "sp_ab1": sp_ab1, "sp_ab2": sp_ab2,
            "evo_npz_slots": evo_npz_slots, "evo_zmaps": evo_zmaps,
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
        """Compute 96 strictly symmetric lossless biological, evolutionary-knockout, phenotype & cell-state features."""
        n = len(genes_a)
        feats = np.zeros((n, PAIR_FEAT_DIM), dtype=np.float32)
        if sp not in SP_TO_ID or n == 0:
            return feats
        pc = self._ensure_species_pair_cache(sp)
        g2l = pc["g2l"]
        la = np.array([g2l.get(a, -1) for a in genes_a], dtype=np.int32)
        lb = np.array([g2l.get(b, -1) for b in genes_b], dtype=np.int32)
        ga_glob = np.array([self.key_to_i.get((sp, a), 0) for a in genes_a], dtype=np.int32)
        gb_glob = np.array([self.key_to_i.get((sp, b), 0) for b in genes_b], dtype=np.int32)

        # ---- UNIVERSAL BLOCK (0..51): IDENTICAL SEMANTICS ACROSS ALL SPECIES ----
        # 0..9: Exact uncompressed full-resolution foundation-model cosines
        for fi, fm_name in enumerate((
            "esmc_6b", "prott5", "saprot_1b", "esm2_3b", "ankh3_large",
            "harrier_0p6b", "qwen3_4b", "medcpt", "tf_exemplar", "generator_tx",
        )):
            feats[:, fi] = self._full_fm_cos(fm_name, ga_glob, gb_glob)

        # 10: 1-hop PPI context cosine; 19..21: clean network embedding cosines
        U = self.X_univ
        s0, s1 = self.univ_slices["ppi_ctx"]
        feats[:, 10] = (U[ga_glob, s0:s1] * U[gb_glob, s0:s1]).sum(axis=1)
        feats[:, 19] = self._full_fm_cos("ppi_spec", ga_glob, gb_glob)
        feats[:, 20] = self._full_fm_cos("ppi_emb", ga_glob, gb_glob)
        feats[:, 21] = self._full_fm_cos("string_spec", ga_glob, gb_glob)

        # 41..43: mRNA & protein stability priors
        st0, _ = self.univ_slices["stab_parafam"]
        ma_hl, mb_hl = U[ga_glob, st0], U[gb_glob, st0]
        pa_hl, pb_hl = U[ga_glob, st0 + 1], U[gb_glob, st0 + 1]
        feats[:, 41] = 0.5 * (ma_hl + mb_hl)
        feats[:, 42] = np.abs(ma_hl - mb_hl)
        feats[:, 43] = 0.5 * (pa_hl + pb_hl)

        # 44..51: Universal shared-Eukaryota evolutionary & FBA metabolic priors
        p0, p1 = self.univ_slices["phylo_odb"]
        l0, l1 = self.univ_slices["loss_euk"]
        ef0, _ = self.univ_slices["evo_fba"]
        ec0, _ = self.univ_slices["evo_fba_cov"]
        feats[:, 44] = (U[ga_glob, p0:p1] * U[gb_glob, p0:p1]).sum(axis=1)
        feats[:, 45] = (U[ga_glob, l0:l1] * U[gb_glob, l0:l1]).sum(axis=1)
        feats[:, 48] = -0.5 * (U[ga_glob, ef0] + U[gb_glob, ef0])  # evolutionary conservation
        fba_drop_a = U[ga_glob, ec0 + 1] * (1.0 - U[ga_glob, ef0 + 2])
        fba_drop_b = U[gb_glob, ec0 + 1] * (1.0 - U[gb_glob, ef0 + 2])
        feats[:, 50] = np.maximum(fba_drop_a, fba_drop_b)
        feats[:, 51] = U[ga_glob, ef0 + 3] + U[gb_glob, ef0 + 3]

        valid_l = (la >= 0) & (lb >= 0)
        if valid_l.any():
            vi = np.flatnonzero(valid_l)
            va, vb = la[vi], lb[vi]
            vlo, vhi = np.minimum(va, vb), np.maximum(va, vb)
            feats[vi, 11] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_ppi"][vlo, vhi]).ravel()))
            feats[vi, 12] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_ps"][vlo, vhi]).ravel()))
            feats[vi, 13] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_para_ppi"][vlo, vhi]).ravel()))
            if pc["U_ppi"].nnz > 0:
                feats[vi, 14] = self._sparse_cos(pc["U_ppi"], va, vb)
            if pc["U_phylo_odb"].nnz > 0:
                feats[vi, 46] = self._sparse_cos(pc["U_phylo_odb"], va, vb)
                feats[vi, 47] = self._sparse_pmi(pc["R_phylo_odb"], pc["cnt_phylo_odb"], pc["nu_phylo_odb"], va, vb)
            if pc["U_loss_euk"].nnz > 0:
                feats[vi, 49] = self._sparse_cos(pc["U_loss_euk"], va, vb)

            # Fast exact sparse-matrix IC-Jaccard for dense annotation ontologies
            feats[vi, 25] = self._sparse_ic_jaccard(*pc["W_go_prop"], va, vb)
            feats[vi, 28] = self._sparse_ic_jaccard(*pc["W_loc"], va, vb)
            feats[vi, 29] = self._sparse_ic_jaccard(*pc["W_ukw"], va, vb)
            feats[vi, 30] = self._sparse_ic_jaccard(*pc["W_kegg"], va, vb)
            feats[vi, 31] = self._sparse_ic_jaccard(*pc["W_ipr"], va, vb)

            pa_r, pb_r = pc["pax_rank"][va], pc["pax_rank"][vb]
            feats[vi, 36] = np.minimum(pa_r, pb_r)
            feats[vi, 37] = 0.5 * (pa_r + pb_r)
            feats[vi, 38] = np.abs(pa_r - pb_r)
            ca_r, cb_r = pc["phast_rank"][va], pc["phast_rank"][vb]
            feats[vi, 39] = np.minimum(ca_r, cb_r)
            feats[vi, 40] = 0.5 * (ca_r + cb_r)

        ppi, string, para, diam = pc["ppi"], pc["string"], pc["para"], pc["diam"]
        go_sets, go_ic = pc["go"], pc["go_ic"]
        cpx_sets, react_sets = pc["cpx"], pc["react"]
        og_sets, enz_sets = pc["og"], pc["enz"]
        n_par, age_m = pc["n_paralogs"], pc["age_mya"]

        for i, (a, b) in enumerate(zip(genes_a, genes_b)):
            k = (a, b) if a < b else (b, a)
            feats[i, 15] = ppi.get(k, 0.0)
            feats[i, 16] = string.get(k, 0.0)
            p_w, d_w = para.get(k, 0.0), diam.get(k, 0.0)
            feats[i, 17] = p_w
            feats[i, 18] = d_w
            if (p_w > 0.0 or d_w > 0.0) and la[i] >= 0 and lb[i] >= 0:
                mx_np = max(float(n_par[la[i]]), float(n_par[lb[i]]))
                feats[i, 34] = 1.0 / math.log1p(1.0 + mx_np)
                feats[i, 35] = math.log1p(0.5 * (float(age_m[la[i]]) + float(age_m[lb[i]]))) / 8.0
            sa, sb = go_sets.get(a), go_sets.get(b)
            if sa and sb:
                inter = sa & sb
                if inter:
                    uni = sa | sb
                    feats[i, 22] = len(inter) / len(uni)
                    feats[i, 23] = sum(go_ic.get(t, 1.0) for t in inter) / max(sum(go_ic.get(t, 1.0) for t in uni), 1e-6)
                    feats[i, 24] = max(go_ic.get(t, 0.0) for t in inter) / 10.0
            ca, cb = cpx_sets.get(a), cpx_sets.get(b)
            if ca and cb and (ca & cb):
                feats[i, 26] = 1.0
            ra, rb = react_sets.get(a), react_sets.get(b)
            if ra and rb:
                ri = ra & rb
                if ri:
                    feats[i, 27] = len(ri) / len(ra | rb)
            oa, ob = og_sets.get(a), og_sets.get(b)
            if oa and ob and (oa & ob):
                feats[i, 32] = 1.0
            ea, eb = enz_sets.get(a), enz_sets.get(b)
            if ea and eb and (ea & eb):
                feats[i, 33] = 1.0

        # ---- SPECIES-SPECIFIC, EVO-KNOCKOUT, PHENOTYPE & CELL-STATE BLOCK (52..95) ----
        if not universal_only:
            S = self.X_spec
            g0, g1 = self.spec_slices["go"]
            feats[:, 60] = (S[ga_glob, g0:g1] * S[gb_glob, g0:g1]).sum(axis=1)

            # 61..62: Primary & secondary co-fitness cosines
            for slot_i, (cm, cg) in ((61, (pc["cofit_1"], pc["cofit_g1"])), (62, (pc["cofit_2"], pc["cofit_g2"]))):
                if cm is not None:
                    da = np.array([cg.get(a, -1) for a in genes_a], dtype=np.int32)
                    db = np.array([cg.get(b, -1) for b in genes_b], dtype=np.int32)
                    vm = (da >= 0) & (db >= 0)
                    if vm.any():
                        vi = np.flatnonzero(vm)
                        feats[vi, slot_i] = self._dense_cos(cm, da[vi], db[vi])

            # 63..68: Direct single-gene perturbation compensation & profile cosines
            if pc["pert_p1"] is not None:
                pm1, g2r1 = pc["pert_p1"], pc["pert_g1"]
                ra1 = np.array([g2r1.get(a, -1) for a in genes_a], dtype=np.int32)
                rb1 = np.array([g2r1.get(b, -1) for b in genes_b], dtype=np.int32)
                vp1 = (ra1 >= 0) & (rb1 >= 0)
                if vp1.any():
                    vi = np.flatnonzero(vp1)
                    feats[vi, 65] = self._dense_cos(pm1, ra1[vi], rb1[vi])
                if pc["pert_d1"] is not None:
                    zd1, v2c1 = pc["pert_d1"], pc["pert_v1"]
                    ca1 = np.array([v2c1.get(a, -1) for a in genes_a], dtype=np.int32)
                    cb1 = np.array([v2c1.get(b, -1) for b in genes_b], dtype=np.int32)
                    m_ab, m_ba = (ra1 >= 0) & (cb1 >= 0), (rb1 >= 0) & (ca1 >= 0)
                    dab = np.zeros(n, dtype=np.float32)
                    dba = np.zeros(n, dtype=np.float32)
                    if m_ab.any():
                        ii = np.flatnonzero(m_ab)
                        dab[ii] = np.abs(zd1[ra1[ii], cb1[ii]].astype(np.float32))
                    if m_ba.any():
                        ii = np.flatnonzero(m_ba)
                        dba[ii] = np.abs(zd1[rb1[ii], ca1[ii]].astype(np.float32))
                    cnt_d = m_ab.astype(np.float32) + m_ba.astype(np.float32)
                    feats[:, 63] = np.where(cnt_d > 0, (dab + dba) / np.maximum(cnt_d, 1.0), 0.0)
                    feats[:, 64] = np.maximum(dab, dba)

            if pc["pert_p2"] is not None:
                pm2, g2r2 = pc["pert_p2"], pc["pert_g2"]
                ra2 = np.array([g2r2.get(a, -1) for a in genes_a], dtype=np.int32)
                rb2 = np.array([g2r2.get(b, -1) for b in genes_b], dtype=np.int32)
                vp2 = (ra2 >= 0) & (rb2 >= 0)
                if vp2.any():
                    vi = np.flatnonzero(vp2)
                    feats[vi, 66] = self._dense_cos(pm2, ra2[vi], rb2[vi])
                if pc["pert_d2"] is not None:
                    zd2, v2c2 = pc["pert_d2"], pc["pert_v2"]
                    ca2 = np.array([v2c2.get(a, -1) for a in genes_a], dtype=np.int32)
                    cb2 = np.array([v2c2.get(b, -1) for b in genes_b], dtype=np.int32)
                    m_ab, m_ba = (ra2 >= 0) & (cb2 >= 0), (rb2 >= 0) & (ca2 >= 0)
                    dab = np.zeros(n, dtype=np.float32)
                    dba = np.zeros(n, dtype=np.float32)
                    if m_ab.any():
                        ii = np.flatnonzero(m_ab)
                        dab[ii] = np.abs(zd2[ra2[ii], cb2[ii]].astype(np.float32))
                    if m_ba.any():
                        ii = np.flatnonzero(m_ba)
                        dba[ii] = np.abs(zd2[rb2[ii], ca2[ii]].astype(np.float32))
                    feats[:, 68] = np.maximum(dab, dba)

            if pc["pert_p3"] is not None:
                pm3, g2r3 = pc["pert_p3"], pc["pert_g3"]
                ra3 = np.array([g2r3.get(a, -1) for a in genes_a], dtype=np.int32)
                rb3 = np.array([g2r3.get(b, -1) for b in genes_b], dtype=np.int32)
                vp3 = (ra3 >= 0) & (rb3 >= 0)
                if vp3.any():
                    vi = np.flatnonzero(vp3)
                    feats[vi, 67] = self._dense_cos(pm3, ra3[vi], rb3[vi])

            # 83..85: Single-gene mutant phenotype IC-Jaccard, Phenotype SVD cosine & Extra physical PPI
            ph0, ph1 = self.spec_slices["pheno_sp"]
            feats[:, 84] = (S[ga_glob, ph0:ph1] * S[gb_glob, ph0:ph1]).sum(axis=1)
            extra_ppi = pc["extra_ppi"]
            evo_zmaps = pc["evo_zmaps"]

            if valid_l.any():
                vi = np.flatnonzero(valid_l)
                va, vb = la[vi], lb[vi]
                feats[vi, 83] = self._sparse_ic_jaccard(*pc["W_pheno"], va, vb)
                if sp == "human":
                    feats[vi, 77] = self._sparse_ic_jaccard(*pc["W_loc_sp"], va, vb)
                elif sp == "scer":
                    feats[vi, 57] = self._sparse_ic_jaccard(*pc["W_loc_sp"], va, vb)
                # 86..90: Dense evolutionary & somatic tumor .npz exact pairwise cosines / PMIs
                for ei, (kind, U_e, R_e, cnt_e, nu_e) in enumerate(pc["evo_npz_slots"][:5]):
                    if kind == "cos":
                        if U_e.nnz > 0:
                            feats[vi, 86 + ei] = self._sparse_cos(U_e, va, vb)
                    else:
                        feats[vi, 86 + ei] = self._sparse_pmi(R_e, cnt_e, nu_e, va, vb)

            if extra_ppi or any(evo_zmaps):
                for i, (a, b) in enumerate(zip(genes_a, genes_b)):
                    k = (a, b) if a < b else (b, a)
                    if extra_ppi:
                        feats[i, 85] = extra_ppi.get(k, 0.0)
                    for zi, zm in enumerate(evo_zmaps[:5]):
                        if zm:
                            feats[i, 91 + zi] = zm.get(k, 0.0)

            if sp == "human":
                # 52..59: Exact full-res human single-cell / virtual-cell FM cosines (zero SVD loss!)
                for fi, fm_name in enumerate((
                    "state_se600m", "tahoe_x1_3b", "geneformer_v2", "tf_sapiens",
                    "scconcept_multi", "genecompass", "scgpt", "uce",
                )):
                    feats[:, 52 + fi] = self._full_fm_cos(fm_name, ga_glob, gb_glob)

                e20, e21 = self.spec_slices["expr2"]
                feats[:, 76] = (S[ga_glob, e20:e21] * S[gb_glob, e20:e21]).sum(axis=1)

                cidxs = self.resolve_context_cell_idx(contexts, "human") if contexts is not None else np.zeros(n, dtype=np.int64)
                x0_rows = cidxs - 1

                if pc["x0_ex_z"] is not None:
                    ex_z, ex_pan, ex_unit, eg = pc["x0_ex_z"], pc["x0_ex_pan"], pc["x0_ex_unit"], pc["x0_ex_g2i"]
                    ea_i = np.array([eg.get(a, -1) for a in genes_a], dtype=np.int32)
                    eb_i = np.array([eg.get(b, -1) for b in genes_b], dtype=np.int32)
                    ve = (ea_i >= 0) & (eb_i >= 0)
                    if ve.any():
                        vi = np.flatnonzero(ve)
                        vai, vbi = ea_i[vi], eb_i[vi]
                        va_val, vb_val = ex_pan[vai].copy(), ex_pan[vbi].copy()
                        c_rows = x0_rows[vi]
                        has_c = c_rows >= 0
                        if has_c.any():
                            hc_i = np.flatnonzero(has_c)
                            ea_c = ex_z[c_rows[hc_i], vai[hc_i]]
                            eb_c = ex_z[c_rows[hc_i], vbi[hc_i]]
                            ok_a, ok_b = np.isfinite(ea_c), np.isfinite(eb_c)
                            va_val[hc_i[ok_a]] = ea_c[ok_a]
                            vb_val[hc_i[ok_b]] = eb_c[ok_b]
                        feats[vi, 69] = np.minimum(va_val, vb_val)
                        feats[vi, 70] = 0.5 * (va_val + vb_val)
                        feats[vi, 71] = np.abs(va_val - vb_val)
                        feats[vi, 72] = self._dense_cos(ex_unit, vai, vbi)

                if pc["x0_cn_z"] is not None:
                    cn_z, cn_pan, cg = pc["x0_cn_z"], pc["x0_cn_pan"], pc["x0_cn_g2i"]
                    ca_i = np.array([cg.get(a, -1) for a in genes_a], dtype=np.int32)
                    cb_i = np.array([cg.get(b, -1) for b in genes_b], dtype=np.int32)
                    vc = (ca_i >= 0) & (cb_i >= 0)
                    if vc.any():
                        vi = np.flatnonzero(vc)
                        vai, vbi = ca_i[vi], cb_i[vi]
                        va_c, vb_c = cn_pan[vai].copy(), cn_pan[vbi].copy()
                        c_rows = x0_rows[vi]
                        has_c = c_rows >= 0
                        if has_c.any():
                            hc_i = np.flatnonzero(has_c)
                            ca_c = cn_z[c_rows[hc_i], vai[hc_i]]
                            cb_c = cn_z[c_rows[hc_i], vbi[hc_i]]
                            ok_a, ok_b = np.isfinite(ca_c), np.isfinite(cb_c)
                            va_c[hc_i[ok_a]] = ca_c[ok_a]
                            vb_c[hc_i[ok_b]] = cb_c[ok_b]
                        feats[vi, 73] = np.minimum(va_c, vb_c)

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
                    feats[hi, 74] = np.maximum(in_a, in_b)
                    feats[hi, 75] = np.maximum(mu_a, mu_b)

                if valid_l.any():
                    vi = np.flatnonzero(valid_l)
                    va, vb = la[vi], lb[vi]
                    lz = pc["loeuf_z"]
                    feats[vi, 78] = -np.maximum(lz[va], lz[vb])
                    pha, phb = pc["phaplo"][va], pc["phaplo"][vb]
                    pta, ptb = pc["ptriplo"][va], pc["ptriplo"][vb]
                    feats[vi, 79] = np.minimum(pha, phb)
                    feats[vi, 80] = 0.5 * (pha + phb)
                    feats[vi, 81] = np.minimum(pta, ptb)
                    feats[vi, 82] = 0.5 * (pta + ptb)

            else:
                # Non-human species expression, domain & abundance cosines
                d0, d1 = self.spec_slices["dom"]
                e10, e11 = self.spec_slices["expr1"]
                e20, e21 = self.spec_slices["expr2"]
                e30, e31 = self.spec_slices["expr3"]
                feats[:, 52] = self._full_fm_cos("scyeast_g2v", ga_glob, gb_glob) if sp == "scer" else 0.0
                feats[:, 53] = (S[ga_glob, e10:e11] * S[gb_glob, e10:e11]).sum(axis=1)
                feats[:, 54] = (S[ga_glob, e20:e21] * S[gb_glob, e20:e21]).sum(axis=1)
                feats[:, 55] = (S[ga_glob, e30:e31] * S[gb_glob, e30:e31]).sum(axis=1)
                feats[:, 56] = (S[ga_glob, d0:d1] * S[gb_glob, d0:d1]).sum(axis=1)
                if valid_l.any() and sp in ("spom", "scer"):
                    vi = np.flatnonzero(valid_l)
                    va, vb = la[vi], lb[vi]
                    a1, b1 = pc["sp_ab1"][va], pc["sp_ab1"][vb]
                    a2, b2 = pc["sp_ab2"][va], pc["sp_ab2"][vb]
                    feats[vi, 69] = np.minimum(a1, b1)
                    feats[vi, 70] = 0.5 * (a1 + b1)
                    feats[vi, 71] = np.minimum(a2, b2)
                    feats[vi, 72] = 0.5 * (a2 + b2)

        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
