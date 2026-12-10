"""Unified multi-species perturbation, evolutionary-knockout, phenotype, and lossless feature corpus for Principia."""

from __future__ import annotations

import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from sl.data import DATA_DIR, REPO_ROOT, ensure_data_links, load_families, load_split
from sl.features import EMBEDDING_REGISTRY, load_gene_sets, load_pair_edges

CACHE_DIR = DATA_DIR / "principia_corpus"
CACHE_VERSION = "7"
EVOATLAS_DIR = REPO_ROOT.parent / "evoatlas" / "data" / "release"

# Strict zero-SL / zero-GI leakage blocklist across EvoAtlas cohorts, views, and embeddings.
FORBIDDEN_EVOATLAS_TOKENS: tuple[str, ...] = (
    "ext_scer_costanzo2016_sga_gi",
    "ext_human_paralog_dko_sl",
    "ext_human_combinatorial_crispr_gi",
    "epistasis_genetic_interactions",
    "biogrid_genetic",
    "ext_bacterial_invertebrate_gi",
    "emb_sga_epistasis",
    "emb_epistasis_graph",
    "emb_fused",
    "emb_multiscale_profile",
    "human_multiscale_genes",
    "yeast_multiscale_genes",
    "human_multiscale_pairs",
    "yeast_multiscale_pairs",
    "timescale=perturbation",
    "costanzo2021_cond_gi",
    "guenole2013_cond_gi",
    "braberg2013_pemap",
    "flybase_gene_gi",
    "scer_emaps",
    "conditional_sl_pairs",
)

# Perturbation mode IDs (signed biological intervention semantics)
MODE_KO = 0      # CRISPR KO / deletion / tet-off
MODE_KD = 1      # shRNA / CRISPRi knockdown
MODE_OE = 2      # Overexpression / CRISPRa
MODE_DRUG = 3    # Small-molecule perturbation mapped to gene targets
MODE_DOUBLE = 4  # Combinatorial genetic double perturbation
NUM_MODES = 5

MAX_TARGETS = 6
MAX_COMBO_TARGETS = 4
PAIR_FEAT_DIM = 112
CELL_X0_DIM = 256
CELL_FOCAL_SLOTS = 16
COND_VEC_DIM = 128
DOSAGE_DIM = 5
DOSAGE_SCALE = 4.0 / 127.0
N_PHENO_TERMS = 1536
N_LEGACY_PHENO_CAP = 1024
EVO_SUBGRAPH_GENES = 64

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

# Single-cell Perturb-seq corpora (`*_cells/counts.npz`) for sub-population mean + dispersion modeling
SINGLE_CELL_CORPORA: list[tuple[str, int, str]] = [
    ("adamson2016_cells", MODE_KD, "human"),
    ("datlinger2017_cells", MODE_KO, "human"),
    ("datlinger2021_cells", MODE_KO, "human"),
    ("dixit2016_cells", MODE_KO, "human"),
    ("norman2019_cells", MODE_OE, "human"),
    ("papalexi2021_cells", MODE_KO, "human"),
    ("wessels2023_cells", MODE_KD, "human"),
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
    ("orcs_human_cond", "human"),
    ("depmap_24q4_screens", "human"),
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
    ("orcs_mouse_cond", "mmus"),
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
    ("ctrpv2_native", "ec50_log10", 1.0),
]

# Strictly zero-GI compositional synergy, chemogenetic & somatic-background conditional dependency corpora:
# (name, species, score_cols, sign_mult, mode) where sign_mult * score < 0 means synergistic killing.
# Zero SGA GI, zero E-MAP GI, zero BioGRID/FlyBase GI, zero combinatorial CRISPR GI screens!
COMBO_CORPORA: list[tuple[str, str, tuple[str, ...], float, int]] = [
    ("drugcomb", "human", ("zip",), -1.0, MODE_DRUG),
    ("nci_almanac", "human", ("combo_score",), -1.0, MODE_DRUG),
    ("orcs_human_chemogen", "human", ("chemogen_z",), 1.0, MODE_DRUG),
    ("yeast_chemogen", "scer", ("chemogen_z",), 1.0, MODE_DRUG),
    ("spom_chemogen", "spom", ("chemogen_z",), 1.0, MODE_DRUG),
    ("depmap_somatic_cond_sl", "human", ("cond_sl_t",), 1.0, MODE_KO),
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
N_LEGACY_EVO_COHORTS = len(EVO_KO_CORPORA)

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
    ("evo2_1b_tss", ("evo2_1b_tss",)),
    ("nt2_500m_tx", ("nt2_500m_tx",)),
    ("ppi_spec", ()),
    ("ppi_emb", ()),
    ("string_spec", ()),
    ("state_se600m", ("state_se600m",)),
    ("tahoe_x1_3b", ("tahoe_x1_3b",)),
    ("geneformer_v2", ("geneformer_v2",)),
    ("tf_sapiens", ("transcriptformer_sapiens", "transcriptformer_metazoa", "transcriptformer_metazoa_ood", "transcriptformer_metazoa_scer")),
    ("scconcept_multi", ("scconcept_multi",)),
    ("genecompass", ("genecompass",)),
    ("scgpt", ("scgpt",)),
    ("uce", ("uce",)),
    ("stack_large", ("stack_large",)),
    ("nicheformer", ("nicheformer",)),
    ("scyeast_g2v", ("scyeast_g2v",)),
]


def _assert_zero_sl_evoatlas_source(path_or_name: str | Path, cols: list[str] | tuple[str, ...] = ()) -> None:
    s = str(path_or_name)
    for tok in FORBIDDEN_EVOATLAS_TOKENS:
        assert tok not in s, f"Zero-leakage violation: forbidden EvoAtlas path/cohort {tok!r} in {s!r}"
        for c in cols:
            assert tok not in c, f"Zero-leakage violation: forbidden EvoAtlas column {tok!r} in {c!r}"


def _pack_pair_keys_i64(ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
    lo = np.minimum(ga, gb).astype(np.int64)
    hi = np.maximum(ga, gb).astype(np.int64)
    return (lo << 20) | hi


def _dedup_packed_pairs(ga: np.ndarray, gb: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(ga) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float16)
    keys = _pack_pair_keys_i64(ga, gb)
    order = np.argsort(-np.abs(vals), kind="mergesort")
    k_ord = keys[order]
    v_ord = vals[order]
    uniq_k, first_idx = np.unique(k_ord, return_index=True)
    return uniq_k, np.clip(v_ord[first_idx], -16.0, 16.0).astype(np.float16)


def _lookup_packed_pairs(keys_sorted: np.ndarray, vals: np.ndarray, q_keys: np.ndarray) -> np.ndarray:
    out = np.zeros(len(q_keys), dtype=np.float32)
    if len(keys_sorted) == 0 or len(q_keys) == 0:
        return out
    pos = np.searchsorted(keys_sorted, q_keys)
    ok = (pos < len(keys_sorted)) & (keys_sorted[np.minimum(pos, len(keys_sorted) - 1)] == q_keys)
    if ok.any():
        out[ok] = vals[pos[ok]].astype(np.float32)
    return out


def _std_by_species_on_fit(
    arr: np.ndarray,
    cov: np.ndarray,
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    clip: float = 4.0,
) -> np.ndarray:
    """Standardize a 1-D or 2-D gene array strictly on `fit_mask & (cov > 0.5)` per species (with global train fallback)."""
    is_1d = arr.ndim == 1
    work = arr[:, None] if is_1d else arr
    res = np.zeros_like(work, dtype=np.float32)
    g_fit = fit_mask & (cov > 0.5)
    g_mu = work[g_fit].mean(axis=0) if int(g_fit.sum()) >= 16 else np.zeros(work.shape[1], dtype=np.float32)
    g_sd = np.maximum(work[g_fit].std(axis=0), 1e-4) if int(g_fit.sum()) >= 16 else np.ones(work.shape[1], dtype=np.float32)
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        if not m_sp.any():
            continue
        m_f = m_sp & fit_mask
        if int(m_f.sum()) >= 16:
            mu = work[m_f].mean(axis=0)
            sd_raw = work[m_f].std(axis=0)
            sd = np.where(sd_raw > 1e-4, sd_raw, g_sd)
        else:
            mu, sd = g_mu, g_sd
        res[m_sp] = np.clip((work[m_sp] - mu) / np.maximum(sd, 1e-4), -clip, clip).astype(np.float32)
    return res[:, 0] if is_1d else res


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


def _build_strict_eff_splits(
    gene_keys: list[tuple[str, str]],
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
) -> np.ndarray:
    """Propagate val (1) and test (2) splits from `gene_splits` across aliases, orthologs, and compact paralogs.

    `families.parquet` genes keep their exact `gene_splits` assignment so benchmark splits remain untouched,
    while non-benchmark genes (retired symbol aliases, mouse/fly/worm/bacterial homologs) inherit the strictest
    split (`2 > 1 > 0`) of any benchmark homolog/alias so zero cross-species or alias leakage can occur.
    """
    n_genes = len(gene_keys)
    eff = gene_splits.copy()
    fam_df = load_families()
    in_bench = np.zeros(n_genes, dtype=bool)
    for sp, g in zip(fam_df["species"].to_list(), fam_df["gene"].to_list()):
        gi = key_to_i.get((sp, g))
        if gi is not None:
            in_bench[gi] = True

    adj: list[list[int]] = [[] for _ in range(n_genes)]

    def _link(ia: int | None, ib: int | None) -> None:
        if ia is not None and ib is not None and ia != ib:
            adj[ia].append(ib)
            adj[ib].append(ia)

    gf_p = DATA_DIR / "features" / "genes.parquet"
    if gf_p.exists():
        gdf = pl.scan_parquet(gf_p).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id", "alias_of"]).collect()
        for sp, gid, aof in zip(gdf["species"].to_list(), gdf["gene_id"].to_list(), gdf["alias_of"].to_list()):
            if gid and aof:
                _link(key_to_i.get((sp, gid)), key_to_i.get((sp, aof)))

    op_p = DATA_DIR / "features" / "ortho_pairs.parquet"
    if op_p.exists():
        odf = (
            pl.scan_parquet(op_p)
            .filter(
                pl.col("species_a").is_in(SPECIES_LIST)
                & pl.col("species_b").is_in(SPECIES_LIST)
                & ((pl.col("n_methods") >= 2) | (pl.col("identity") >= 0.25))
            )
            .select(["species_a", "gene_a", "species_b", "gene_b"])
            .collect()
        )
        for sa, ga, sb, gb in zip(
            odf["species_a"].to_list(), odf["gene_a"].to_list(),
            odf["species_b"].to_list(), odf["gene_b"].to_list(),
        ):
            _link(key_to_i.get((sa, ga)), key_to_i.get((sb, gb)))

    pe_p = DATA_DIR / "features" / "paralog_ensembl.parquet"
    if pe_p.exists():
        pdf = pl.scan_parquet(pe_p).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_a", "gene_b"]).collect()
        deg_cnt: dict[int, int] = {}
        raw_edges: list[tuple[int, int]] = []
        for sp, ga, gb in zip(pdf["species"].to_list(), pdf["gene_a"].to_list(), pdf["gene_b"].to_list()):
            ia, ib = key_to_i.get((sp, ga)), key_to_i.get((sp, gb))
            if ia is not None and ib is not None and ia != ib:
                raw_edges.append((ia, ib))
                deg_cnt[ia] = deg_cnt.get(ia, 0) + 1
                deg_cnt[ib] = deg_cnt.get(ib, 0) + 1
        for ia, ib in raw_edges:
            if deg_cnt[ia] <= 24 and deg_cnt[ib] <= 24:
                _link(ia, ib)

    if EVOATLAS_DIR.exists():
        p_sg = EVOATLAS_DIR / "spine" / "genes.parquet"
        uid_map_s: dict[str, int] = {f"{sp}:{g}": gi for gi, (sp, g) in enumerate(gene_keys)}
        if p_sg.exists():
            sg_df = pl.read_parquet(p_sg, columns=["gene_uid", "species", "gene_id", "symbol", "homology_family_id"])
            fam_members: dict[str, list[int]] = {}
            for uid, sp, gid, sym, fam in zip(
                sg_df["gene_uid"].to_list(), sg_df["species"].to_list(),
                sg_df["gene_id"].to_list(), sg_df["symbol"].to_list(), sg_df["homology_family_id"].to_list(),
            ):
                if sp in SP_TO_ID:
                    gi = key_to_i.get((sp, gid)) if gid else None
                    if gi is None and sym:
                        gi = key_to_i.get((sp, sym))
                    if gi is not None:
                        if uid:
                            uid_map_s[uid] = gi
                        if fam:
                            fam_members.setdefault(fam, []).append(gi)
            for members in fam_members.values():
                um = sorted(set(members))
                if 2 <= len(um) <= 24:
                    mx_f = int(gene_splits[um].max())
                    if mx_f > 0:
                        eff[um] = np.maximum(eff[um], mx_f)
                    for i in range(len(um)):
                        for j in range(i + 1, len(um)):
                            _link(um[i], um[j])
        p_ok = EVOATLAS_DIR / "spine" / "orthologs_cross_kingdom.parquet"
        if p_ok.exists():
            ok_df = (
                pl.scan_parquet(p_ok)
                .filter((pl.col("n_methods") >= 2) | (pl.col("identity") >= 0.25))
                .select(["gene_uid_a", "species_a", "gene_uid_b", "species_b"])
                .collect()
            )
            for ua, sa, ub, sb in zip(
                ok_df["gene_uid_a"].to_list(), ok_df["species_a"].to_list(),
                ok_df["gene_uid_b"].to_list(), ok_df["species_b"].to_list(),
            ):
                ia = uid_map_s.get(ua) if sa in SP_TO_ID else None
                ib = uid_map_s.get(ub) if sb in SP_TO_ID else None
                if ia is not None and ib is not None:
                    if gene_splits[ib] > eff[ia]:
                        eff[ia] = gene_splits[ib]
                    if gene_splits[ia] > eff[ib]:
                        eff[ib] = gene_splits[ia]
                    _link(ia, ib)

    # Propagate strict split guard across aliases and non-benchmark homologs
    for _ in range(3):
        nxt = eff.copy()
        for gi in range(n_genes):
            if in_bench[gi]:
                continue
            nbrs = adj[gi]
            if nbrs:
                mx = max(int(eff[nb]) for nb in nbrs)
                if mx > int(nxt[gi]):
                    nxt[gi] = mx
        eff = nxt
    return np.maximum(eff, gene_splits).astype(np.int8)


def _center_unit_by_species(
    mat: np.ndarray,
    cov: np.ndarray,
    fit_mask: np.ndarray,
    species_ids: np.ndarray,
) -> np.ndarray:
    """Mean-center strictly on `fit_mask` (`eff_splits == 0`) genes per species (global fit fallback), then L2-normalize."""
    centered = mat.copy()
    g_fit = fit_mask & (cov > 0.5)
    g_mu = centered[g_fit].mean(axis=0) if int(g_fit.sum()) >= 4 else np.zeros(centered.shape[1], dtype=np.float32)
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        if m_sp.sum() == 0:
            continue
        m_fit = m_sp & fit_mask
        mu = centered[m_fit].mean(axis=0) if int(m_fit.sum()) >= 8 else g_mu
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
    """Fit ONE shared cross-species SVD on already-centered unit embeddings strictly on `fit_mask` genes."""
    n, d = centered.shape
    if d <= 1 or (fit_mask & (cov > 0.5)).sum() < 4:
        return np.zeros((n, n_comp), dtype=np.float32)
    if d <= n_comp:
        out = np.zeros((n, n_comp), dtype=np.float32)
        out[:, :d] = np.where(cov[:, None] > 0.5, centered, 0.0)
        return out
    fit_idx = np.flatnonzero(fit_mask & (cov > 0.5))
    k = min(n_comp, d - 1, max(1, len(fit_idx) - 1))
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
    """Fit per-species SVDs strictly on `fit_mask` (`eff_splits == 0`) rows; zero fallback to non-fit genes."""
    n, d = centered.shape
    out = np.zeros((n, n_comp), dtype=np.float32)
    if d <= 1:
        return out
    g_fit = np.flatnonzero(fit_mask & (cov > 0.5))
    global_svd = None
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        cnt = int(m_sp.sum())
        if cnt < 2:
            continue
        sub = centered[m_sp]
        if d <= n_comp:
            out[m_sp, :d] = _l2_norm(sub)
            continue
        m_fit = m_sp & fit_mask
        n_fit = int(m_fit.sum())
        if n_fit >= 8:
            k = min(n_comp, d - 1, n_fit - 1)
            svd = TruncatedSVD(n_components=k, random_state=0).fit(centered[m_fit])
            out[m_sp, :k] = _l2_norm(svd.transform(sub).astype(np.float32))
        elif len(g_fit) >= 8:
            if global_svd is None:
                kg = min(n_comp, d - 1, len(g_fit) - 1)
                global_svd = (kg, TruncatedSVD(n_components=kg, random_state=0).fit(centered[g_fit]))
            kg, svd_g = global_svd
            out[m_sp, :kg] = _l2_norm(svd_g.transform(sub).astype(np.float32))
    return out


def _fit_raw_sparse_tfidf_svd(
    fnames: tuple[str, ...],
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
    per_species: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build TF-IDF + TruncatedSVD directly from raw sparse `(species, gene_id, term)` tables strictly on `fit_mask`."""
    feat_dir = DATA_DIR / "features"
    out = np.zeros((n_genes, n_comp), dtype=np.float32)
    cov = np.zeros(n_genes, dtype=np.float32)
    gene_terms: dict[int, set[str]] = {}
    for fn in fnames:
        p = feat_dir / fn
        if not p.exists():
            continue
        cols = pl.scan_parquet(p).collect_schema().names()
        gcol = "gene_id" if "gene_id" in cols else ("gene" if "gene" in cols else None)
        tcol = "term" if "term" in cols else ("tf" if "tf" in cols else None)
        if gcol is None or tcol is None:
            continue
        df = pl.scan_parquet(p).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", gcol, tcol]).collect()
        for sp, g, t in zip(df["species"].to_list(), df[gcol].to_list(), df[tcol].to_list()):
            if g and t:
                gi = key_to_i.get((sp, str(g)))
                if gi is not None:
                    gene_terms.setdefault(gi, set()).add(f"{fn}:{t}")
    if len(gene_terms) < 32:
        return out, cov

    def _fit_subset(gids_sub: list[int]) -> None:
        t_cnt: dict[str, int] = {}
        n_tr = 0
        for gi in gids_sub:
            if fit_mask[gi]:
                n_tr += 1
                for t in gene_terms[gi]:
                    t_cnt[t] = t_cnt.get(t, 0) + 1
        vocab = [t for t, c in sorted(t_cnt.items()) if c >= 3]
        if len(vocab) < 4 or n_tr < 8:
            return
        t2c = {t: i for i, t in enumerate(vocab)}
        idf = np.array([math.log((n_tr + 1.0) / (t_cnt[t] + 1.0)) + 1.0 for t in vocab], dtype=np.float32)
        rows, cols_l, vals = [], [], []
        kept_g = []
        for gi in gids_sub:
            ts = [t2c[t] for t in gene_terms[gi] if t in t2c]
            if not ts:
                continue
            ri = len(kept_g)
            kept_g.append(gi)
            w_arr = idf[ts]
            nrm = float(np.linalg.norm(w_arr))
            if nrm > 1e-8:
                w_arr = w_arr / nrm
            rows.extend([ri] * len(ts))
            cols_l.extend(ts)
            vals.extend(w_arr.tolist())
        if len(kept_g) < 8:
            return
        X = sparse.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols_l)), shape=(len(kept_g), len(vocab))).tocsr()
        glob_a = np.asarray(kept_g, dtype=np.int32)
        tr_loc = np.flatnonzero(fit_mask[glob_a])
        if len(tr_loc) < 6:
            return
        k = min(n_comp, len(tr_loc) - 1, len(vocab) - 1)
        if k < 2:
            return
        svd = TruncatedSVD(n_components=k, random_state=0).fit(X[tr_loc])
        proj = _l2_norm(svd.transform(X).astype(np.float32))
        out[glob_a, :k] = proj
        cov[glob_a] = 1.0

    if per_species:
        by_sp: dict[int, list[int]] = {}
        for gi in sorted(gene_terms.keys()):
            by_sp.setdefault(int(species_ids[gi]), []).append(gi)
        for g_list in by_sp.values():
            _fit_subset(g_list)
    else:
        _fit_subset(sorted(gene_terms.keys()))
    return out, cov


def _fit_raw_graph_anchor_svd(
    kind: str,
    key_to_i: dict[tuple[str, str], int],
    gene_keys: list[tuple[str, str]],
    n_genes: int,
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed PPI / STRING graphs strictly via adjacency to `fit_mask` (`eff_splits == 0`) anchor nodes.

    Every gene `i` (train, val, or test) is represented exclusively by its edges to `fit_mask` anchor genes
    `A[i, fit_anchors]`, and `TruncatedSVD` is fitted exclusively on `A[fit_anchors, fit_anchors]`, eliminating
    100% of transductive test-test / val-test graph eigenspace leakage.
    """
    out = np.zeros((n_genes, n_comp), dtype=np.float32)
    cov = np.zeros(n_genes, dtype=np.float32)
    for sp_id, sp in enumerate(SPECIES_LIST):
        sp_idx = np.flatnonzero(species_ids == sp_id)
        if len(sp_idx) < 16:
            continue
        edges = dict(load_pair_edges(sp, kind))
        if kind == "ppi" and sp == "human":
            bp = DATA_DIR / "features" / "ppi_bioplex.parquet"
            if bp.exists():
                bdf = pl.read_parquet(bp, columns=["gene_a", "gene_b", "pint_293t"])
                for a, b, v in zip(bdf["gene_a"].to_list(), bdf["gene_b"].to_list(), bdf["pint_293t"].to_list()):
                    if a and b and a != b and v is not None and math.isfinite(v) and v > 0:
                        k_e = (a, b) if a < b else (b, a)
                        edges[k_e] = max(edges.get(k_e, 0.0), float(v))
        elif kind == "ppi" and sp == "scer":
            yp = DATA_DIR / "features" / "ppi_yeast_apms_v3.parquet"
            if yp.exists():
                ydf = pl.read_parquet(yp, columns=["gene_a", "gene_b"])
                for a, b in zip(ydf["gene_a"].to_list(), ydf["gene_b"].to_list()):
                    if a and b and a != b:
                        k_e = (a, b) if a < b else (b, a)
                        edges[k_e] = max(edges.get(k_e, 0.0), 1.0)
        if not edges:
            continue
        g2glob = {gene_keys[int(gi)][1]: int(gi) for gi in sp_idx}
        fit_sp = sp_idx[fit_mask[sp_idx]]
        if len(fit_sp) < 8:
            continue
        anchor_map = {int(gi): ci for ci, gi in enumerate(fit_sp)}
        loc_map = {int(gi): ri for ri, gi in enumerate(sp_idx)}
        rows, cols_l, vals = [], [], []
        for (a, b), w in edges.items():
            ia, ib = g2glob.get(a), g2glob.get(b)
            if ia is None or ib is None or ia == ib or not math.isfinite(w) or w <= 0:
                continue
            wf = math.log1p(float(w))
            if ib in anchor_map:
                rows.append(loc_map[ia]); cols_l.append(anchor_map[ib]); vals.append(wf)
            if ia in anchor_map:
                rows.append(loc_map[ib]); cols_l.append(anchor_map[ia]); vals.append(wf)
        if not rows:
            continue
        A_anc = sparse.coo_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols_l)), shape=(len(sp_idx), len(fit_sp))
        ).tocsr()
        # Also include 2-step anchor walk `A_anc @ A_fit_fit` strictly within `fit_sp`!
        fit_rows_loc = np.array([loc_map[int(gi)] for gi in fit_sp], dtype=np.int32)
        A_ff = A_anc[fit_rows_loc]
        deg_f = np.asarray(A_ff.sum(axis=1)).ravel()
        inv_f = sparse.diags(np.where(deg_f > 0, 1.0 / np.maximum(deg_f, 1e-6), 0.0).astype(np.float32))
        P_ff = (inv_f @ A_ff).tocsr()
        M_anc = (A_anc + 0.5 * (A_anc @ P_ff)).tocsr()
        rn = np.sqrt(np.asarray(M_anc.power(2).sum(axis=1)).ravel())
        has_e = rn > 1e-8
        if int((has_e & fit_mask[sp_idx]).sum()) < 8:
            continue
        M_unit = (sparse.diags(np.where(has_e, 1.0 / np.maximum(rn, 1e-8), 0.0).astype(np.float32)) @ M_anc).tocsr()
        fit_e_loc = np.flatnonzero(has_e & fit_mask[sp_idx])
        k = min(n_comp, len(fit_e_loc) - 1, M_unit.shape[1] - 1)
        if k < 2:
            continue
        svd = TruncatedSVD(n_components=k, random_state=0).fit(M_unit[fit_e_loc])
        proj = svd.transform(M_unit[has_e]).astype(np.float32)
        cov_g = sp_idx[has_e]
        out[cov_g, :k] = _l2_norm(proj)
        cov[cov_g] = 1.0
    centered = _center_unit_by_species(out, cov, fit_mask, species_ids)
    return centered, cov


def _load_raw_expr_matrix(fname: str, sp: str) -> tuple[list[str], np.ndarray] | None:
    """Load raw unperturbed `(n_genes_file, n_conds)` expression matrix from `features/expr_*.parquet`."""
    p = DATA_DIR / "features" / f"{fname}.parquet"
    if not p.exists():
        return None
    df = pl.read_parquet(p).filter(pl.col("species") == sp)
    if df.height < 16:
        return None
    arr_col = None
    for c, dt in zip(df.columns, df.dtypes):
        if isinstance(dt, pl.Array):
            arr_col = c
            break
    if arr_col is None:
        # Scalar-only expression tables (e.g. isolates / segregants / abundance / translation)
        num_cols = [
            c for c, dt in zip(df.columns, df.dtypes)
            if c not in ("species", "gene_id") and dt in (pl.Float32, pl.Float64)
        ]
        if not num_cols:
            return None
        M = df.select(num_cols).to_numpy().astype(np.float32)
        return df["gene_id"].to_list(), M
    M = df[arr_col].to_numpy().astype(np.float32)
    return df["gene_id"].to_list(), M


def _fit_raw_expr_atlas_svd(
    sp_atlas_pairs: list[tuple[str, str]],
    key_to_i: dict[tuple[str, str], int],
    n_genes: int,
    fit_mask: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Fit per-species expression SVDs directly on raw `expr_*.parquet` matrices strictly on `fit_mask` genes."""
    out = np.zeros((n_genes, n_comp), dtype=np.float32)
    for sp, fname in sp_atlas_pairs:
        loaded = _load_raw_expr_matrix(fname, sp)
        if loaded is None:
            continue
        gids, M = loaded
        keep_r, globs = [], []
        for ri, g in enumerate(gids):
            gi = key_to_i.get((sp, g)) if g else None
            if gi is not None:
                keep_r.append(ri)
                globs.append(gi)
        if len(globs) < 16:
            continue
        E = np.nan_to_num(M[keep_r], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        glob_a = np.asarray(globs, dtype=np.int32)
        tr_loc = np.flatnonzero(fit_mask[glob_a])
        if len(tr_loc) < 8:
            continue
        # Standardize each condition strictly on `fit_mask` genes, then center per gene across conditions
        c_mu = E[tr_loc].mean(axis=0, keepdims=True)
        c_sd = np.maximum(E[tr_loc].std(axis=0, keepdims=True), 1e-4)
        Ez = np.clip((E - c_mu) / c_sd, -5.0, 5.0).astype(np.float32)
        if Ez.shape[1] >= 4:
            Ez = Ez - Ez.mean(axis=1, keepdims=True)
            Ez = _l2_norm(Ez)
        if Ez.shape[1] <= n_comp:
            out[glob_a, :Ez.shape[1]] = _l2_norm(Ez)
        else:
            k = min(n_comp, len(tr_loc) - 1, Ez.shape[1] - 1)
            if k >= 2:
                svd = TruncatedSVD(n_components=k, random_state=0).fit(Ez[tr_loc])
                out[glob_a, :k] = _l2_norm(svd.transform(Ez).astype(np.float32))
    return out


def _compute_split_half_cond_vecs(
    blk_f32: np.ndarray,
    tr_cols: np.ndarray,
    col_gids: np.ndarray,
    gene_basis: np.ndarray,
    dim: int = COND_VEC_DIM,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute basis-aligned disjoint split-half environmental condition vectors strictly from `tr_cols`.

    Projects each context's gene-centered differential fitness profile on even (`cond_a`) vs odd (`cond_b`)
    `eff_splits == 0` training genes onto ONE shared leak-free universal gene-feature basis (`gene_basis`,
    fitted strictly on `X_univ[fit_mask]`). Guarantees identical coordinate axes across `cond_a`, `cond_b`,
    corpora, and species with zero sign flips, zero small-N SVD overfitting, and zero self-target leakage.
    """
    n_ctx = blk_f32.shape[0]
    zero = np.zeros((n_ctx, dim), dtype=np.float16)
    if n_ctx < 4 or len(tr_cols) < 32:
        return zero, zero, False
    z_tr = blk_f32[:, tr_cols]
    fin = np.isfinite(z_tr)
    cnt = fin.sum(axis=0, keepdims=True)
    g_mu = np.where(cnt > 0, np.where(fin, z_tr, 0.0).sum(axis=0, keepdims=True) / np.maximum(cnt, 1), 0.0)
    z_dev = np.where(fin, z_tr - g_mu, 0.0).astype(np.float32)
    out_pair: list[np.ndarray] = []
    for sl in (slice(0, None, 2), slice(1, None, 2)):
        g_sub = col_gids[tr_cols[sl]]
        e_sub = gene_basis[g_sub]  # [n_half, dim]
        proj = z_dev[:, sl] @ e_sub
        nrm = np.linalg.norm(proj, axis=1, keepdims=True)
        vec = np.where(nrm > 1e-6, proj / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)
        out_pair.append(vec.astype(np.float16))
    ok = float(np.abs(out_pair[0]).max()) > 1e-4 and float(np.abs(out_pair[1]).max()) > 1e-4
    return out_pair[0], out_pair[1], ok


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


_SALT_SUFFIX_RE = re.compile(
    r"\b(hydrochloride|hcl|olamine|sodium|potassium|mesylate|tosylate|sulfate|maleate|tartrate|dihydrate|hydrate|acetate|citrate|succinate|fumarate|phosphate|bromide|chloride)\b",
    re.IGNORECASE,
)


def _norm_drug_name(s: str | None) -> str:
    if not s:
        return ""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _drug_lookup_keys(raw: str | None) -> list[str]:
    if not raw:
        return []
    s = str(raw).strip()
    if not s or s in ("-", "standard", "control", "dmso", "water", "none"):
        return []
    base = re.sub(r"\[.*?\]|\(.*?\)", " ", s).strip()
    desalt = _SALT_SUFFIX_RE.sub(" ", base).strip()
    keys: list[str] = []
    for cand in (s.lower(), base.lower(), desalt.lower(), _norm_drug_name(s), _norm_drug_name(base), _norm_drug_name(desalt)):
        if len(cand) >= 3 and cand not in keys:
            keys.append(cand)
    return keys


def _load_drug_targets() -> dict[str, list[str]]:
    """Resolve compound names & synonyms across `drug_master`, `drug_xref`, and `drug_targets` to human targets."""
    p_dt = DATA_DIR / "outcomes" / "drug_targets" / "table.parquet"
    if not p_dt.exists():
        return {}
    df = pl.read_parquet(p_dt).filter(pl.col("species") == "human")
    if "primary" in df.columns:
        df = df.sort("primary", descending=True)

    did_to_tgs: dict[str, list[str]] = {}
    did_seen: dict[str, set[str]] = {}
    out: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}

    for did, dn, ga in zip(df["drug_id"].to_list(), df["drug_name"].to_list(), df["gene_a"].to_list()):
        if not ga:
            continue
        if did:
            sd = did_seen.setdefault(did, set())
            if ga not in sd and len(sd) < MAX_TARGETS:
                sd.add(ga)
                did_to_tgs.setdefault(did, []).append(ga)
        for k_str in (str(dn or "").lower().strip(), _norm_drug_name(dn)):
            if k_str:
                sk = seen.setdefault(k_str, set())
                if ga not in sk and len(sk) < MAX_TARGETS:
                    sk.add(ga)
                    out.setdefault(k_str, []).append(ga)

    for fn, cols in (("table.parquet", ("drug_id", "name")), ("xref.parquet", ("drug_id", "key", "name"))):
        pm = DATA_DIR / "outcomes" / "drug_master" / fn
        if not pm.exists():
            continue
        mdf = pl.read_parquet(pm, columns=list(cols))
        for row in mdf.iter_rows(named=True):
            did = row.get("drug_id")
            tgs = did_to_tgs.get(did or "")
            if not tgs:
                continue
            for c_n in cols[1:]:
                val = row.get(c_n)
                if not val:
                    continue
                for k_str in (str(val).lower().strip(), _norm_drug_name(val)):
                    if k_str and k_str not in out:
                        out[k_str] = list(tgs)
    return out


def _build_cell_state_bank(
    key_to_i: dict[tuple[str, str], int],
    eff_splits: np.ndarray,
    n_genes: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Build ~1,932-row human basal cell-state bank (`x0_human` + `ccle_depmap` + `RPE1` + `293T`).

    Fits all expression, copy-number, and somatic SVDs strictly on `eff_splits == 0` genes,
    scrapes comprehensive cell-line aliases (DepMap, CMP, PRISM, GDSC, CTRPv2, DrugComb), and stores
    both 5-channel per-gene dosage (`[ex_z, cn_z, inact, mut_dam, homdel_loss]`) and up to 16 focal
    `eff_splits == 0` somatic/silenced background driver tokens per cell line.
    """
    x0_path = DATA_DIR / "x0_human.npz"
    if not x0_path.exists():
        empty_bank = {
            "cell_x0": np.zeros((1, CELL_X0_DIM), dtype=np.float32),
            "cell_lineage_id": np.zeros(1, dtype=np.int32),
            "cell_lesion_indptr": np.zeros(2, dtype=np.int32),
            "cell_lesion_gids": np.zeros(0, dtype=np.int32),
            "cell_focal_gids": np.full((1, CELL_FOCAL_SLOTS), -1, dtype=np.int32),
            "cell_focal_types": np.zeros((1, CELL_FOCAL_SLOTS), dtype=np.int8),
            "gene_to_hslot": np.zeros(n_genes, dtype=np.int32),
            "cell_dosage_i8": np.zeros((1, 1, DOSAGE_DIM), dtype=np.int8),
            "n_lineages": 1,
            "n_cells": 1,
        }
        return empty_bank, {}

    z = np.load(x0_path, allow_pickle=True)
    x0_ids = [str(x) for x in z["ids"]]
    n_x0 = len(x0_ids)

    # Expand cell roster with CCLE/DepMap lines missing from x0_human (fixes ~30 ACH-* SLB lines!) + RPE1 + 293T
    ccle_dir = DATA_DIR / "evo" / "ccle_depmap"
    extra_ids: list[str] = []
    seen_ids = set(x0_ids)
    cu = pl.read_parquet(ccle_dir / "units.parquet") if (ccle_dir / "units.parquet").exists() else None
    if cu is not None:
        for u in cu["unit"].to_list():
            us = str(u or "").strip()
            if us and us not in seen_ids:
                seen_ids.add(us)
                extra_ids.append(us)
    for syn_id in ("SYNTH-RPE1", "SYNTH-293T", "SYNTH-IPSC", "SYNTH-NEURON"):
        if syn_id not in seen_ids:
            seen_ids.add(syn_id)
            extra_ids.append(syn_id)

    all_ids = x0_ids + extra_ids
    n_cells = len(all_ids) + 1
    id_to_cidx = {mid: i + 1 for i, mid in enumerate(all_ids)}
    alias_to_cidx: dict[str, int] = dict(id_to_cidx)

    def _reg_alias(raw_name: str | None, cidx: int) -> None:
        if not raw_name:
            return
        raw_s = str(raw_name).strip()
        if raw_s:
            alias_to_cidx.setdefault(raw_s, cidx)
            alias_to_cidx.setdefault(raw_s.upper(), cidx)
        norm_s = re.sub(r"[^A-Z0-9]", "", raw_s.upper())
        if norm_s:
            alias_to_cidx.setdefault(norm_s, cidx)
            if norm_s.startswith("NCI") and len(norm_s) > 4:
                alias_to_cidx.setdefault(norm_s[3:], cidx)

    # Register RPE1, 293T, iPSC/hESC, and iPSC-Neuron aliases explicitly
    rpe1_cidx = id_to_cidx["SYNTH-RPE1"]
    for a in ("RPE1", "RPE-1", "hTERT-RPE1", "hTERT-RPE-1", "RPE1-hTERT"):
        _reg_alias(a, rpe1_cidx)
    hek_cidx = id_to_cidx["SYNTH-293T"]
    for a in ("293T", "HEK293T", "HEK-293T", "HEK293", "HEK-293", "293FT", "HEK293FT", "HEKTE"):
        _reg_alias(a, hek_cidx)
    ipsc_cidx = id_to_cidx["SYNTH-IPSC"]
    for a in ("IPSC", "H1", "H1-HESC", "HESC", "WTC11", "WTC-11", "KOLF2.1J", "KOLF2", "KOLF2_1J", "IPSC_KOLF"):
        _reg_alias(a, ipsc_cidx)
    neuron_cidx = id_to_cidx["SYNTH-NEURON"]
    for a in ("IPSC-NEURON", "IPSC_NEURON", "NEURON", "GLUTAMATERGIC_NEURON", "CORTICAL_NEURON", "INDUCED_NEURON"):
        _reg_alias(a, neuron_cidx)

    lin_map: dict[str, str] = {
        "SYNTH-RPE1": "Eye",
        "SYNTH-293T": "Kidney",
        "SYNTH-IPSC": "Embryonic",
        "SYNTH-NEURON": "CNS/Brain",
    }
    for vname in ("depmap_26q1", "depmap_24q4_screens", "demeter2", "projectscore"):
        op = DATA_DIR / "outcomes" / vname / "obs.parquet"
        if not op.exists():
            continue
        od = pl.read_parquet(op)
        for r in od.iter_rows(named=True):
            mid = str(r.get("ModelID") or "").strip()
            cidx = id_to_cidx.get(mid)
            if cidx is None:
                # Map RPE1-ss* isogenic clones onto RPE1 if their ACH isn't in x0/ccle
                cname_u = str(r.get("CellLineName") or "").upper()
                if cname_u.startswith("RPE1"):
                    cidx = rpe1_cidx
                    if mid:
                        alias_to_cidx.setdefault(mid, rpe1_cidx)
                else:
                    continue
            lin = r.get("OncotreeLineage") or r.get("lineage")
            if lin and mid and mid not in lin_map:
                lin_map[mid] = str(lin).strip()
            for col in ("CellLineName", "StrippedCellLineName", "cell"):
                _reg_alias(r.get(col), cidx)

    # Scrape pharmacology & CMP tables so lines like PC-9 (ACH-000779) resolve 100% cleanly
    for p_name in ("prism_primary_19q4", "gdsc1", "gdsc2", "ctrpv2_native", "drugcomb"):
        tp = DATA_DIR / "outcomes" / p_name / "table.parquet"
        if not tp.exists():
            continue
        sch = pl.scan_parquet(tp).collect_schema().names()
        if "depmap_id" in sch and "cell_line" in sch:
            pdf = pl.scan_parquet(tp).select(["depmap_id", "cell_line"]).unique().collect()
            for mid, cl in zip(pdf["depmap_id"].to_list(), pdf["cell_line"].to_list()):
                if mid and cl:
                    ci = id_to_cidx.get(str(mid).strip())
                    if ci is not None:
                        _reg_alias(cl, ci)

    cmp_csv = DATA_DIR / "evo" / "_raw" / "cmp" / "model_list_20250630.csv"
    if cmp_csv.exists():
        try:
            cdf = pl.read_csv(cmp_csv, ignore_errors=True)
            if "BROAD_ID" in cdf.columns and "model_name" in cdf.columns:
                for bid, mname in zip(cdf["BROAD_ID"].to_list(), cdf["model_name"].to_list()):
                    ci = id_to_cidx.get(str(bid or "").strip())
                    if ci is not None and mname:
                        _reg_alias(mname, ci)
        except Exception:
            pass

    for deriv_alias, base_alias in (("A375P", "A375"), ("HUH751", "HUH7"), ("JURKATE61", "JURKAT")):
        if base_alias in alias_to_cidx:
            _reg_alias(deriv_alias, alias_to_cidx[base_alias])

    h_genes = sorted(g for (sp, g) in key_to_i if sp == "human")
    gene_to_hslot = np.zeros(n_genes, dtype=np.int32)
    hgene_to_slot: dict[str, int] = {}
    for slot_i, g in enumerate(h_genes, start=1):
        hgene_to_slot[g] = slot_i
        gene_to_hslot[key_to_i[("human", g)]] = slot_i
    n_hslots = len(h_genes) + 1
    cell_dosage_i8 = np.zeros((n_cells, n_hslots, DOSAGE_DIM), dtype=np.int8)

    def _quant(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(arr / DOSAGE_SCALE), -127, 127).astype(np.int8)

    # 1. Basal expression SVD (128d) strictly fitted on `eff_splits == 0` genes + RPE1 / 293T synthesis
    ex_genes = [str(g) for g in z["expression_genes"]]
    ex_g2col = {g: ci for ci, g in enumerate(ex_genes)}
    ex_raw = np.asarray(z["expression_values"], dtype=np.float32)
    ex_train_cols = [
        ci for ci, g in enumerate(ex_genes)
        if ("human", g) in key_to_i and int(eff_splits[key_to_i[("human", g)]]) == 0
    ]
    ex_fin = np.isfinite(ex_raw)
    ex_tr_vals = ex_raw[:, ex_train_cols]
    ex_tr_fin = ex_tr_vals[np.isfinite(ex_tr_vals)]
    ex_mu = float(ex_tr_fin.mean()) if len(ex_tr_fin) else 0.0
    ex_sd = max(float(ex_tr_fin.std()), 1e-4) if len(ex_tr_fin) else 1.0
    ex_z = np.where(ex_fin, np.clip((ex_raw - ex_mu) / ex_sd, -4.0, 4.0), 0.0).astype(np.float32)
    ex_pan_col_mu = ex_z[:, ex_train_cols].mean(axis=0, keepdims=True)

    ex_col_slots = [(ci, hgene_to_slot[g]) for ci, g in enumerate(ex_genes) if g in hgene_to_slot]
    c_src = np.array([a for a, _ in ex_col_slots], dtype=np.int32)
    c_dst = np.array([b for _, b in ex_col_slots], dtype=np.int32)
    if len(c_src) > 0:
        cell_dosage_i8[1:1 + n_x0, c_dst, 0] = _quant(ex_z[:, c_src])

    # Build RPE1 & 293T basal expression vectors from HPA retinal pigment epithelial & FANTOM/HDBR embryonic kidney
    synth_ex_z: dict[int, np.ndarray] = {}
    hpa_p = DATA_DIR / "features" / "expr_hpa_celltype.parquet"
    if hpa_p.exists():
        hdf = pl.read_parquet(hpa_p).filter(pl.col("species") == "human")
        # In expr_hpa_celltype (154 conditions, alphabetical), index 125 is 'retinal pigment epithelial cells'
        import pyarrow.parquet as pq
        meta_hpa = json.loads(pq.ParquetFile(hpa_p).metadata.metadata[b"slp.store"])
        cond_str = meta_hpa.get("desc", "").split("Conditions in order:")[-1]
        cond_names = [c.strip().lower() for c in cond_str.split(";")]
        rpe_col = next((i for i, nm in enumerate(cond_names) if "retinal pigment epithelial" in nm), None)
        if rpe_col is not None:
            h_mat = hdf["log1p"].to_numpy().astype(np.float32)
            v_rpe = np.full(len(ex_genes), np.nan, dtype=np.float32)
            for g, val in zip(hdf["gene_id"].to_list(), h_mat[:, rpe_col]):
                ci = ex_g2col.get(g)
                if ci is not None and math.isfinite(float(val)):
                    # Convert log1p(nCPM) onto log2(TPM+1) scale strictly standardized via train genes
                    v_rpe[ci] = float(val) / math.log(2.0)
            tr_ok = np.array([math.isfinite(v_rpe[ci]) for ci in ex_train_cols], dtype=bool)
            if tr_ok.sum() >= 100:
                v_tr = v_rpe[np.asarray(ex_train_cols)[tr_ok]]
                m_r, s_r = float(v_tr.mean()), max(float(v_tr.std()), 1e-4)
                z_rpe = np.where(np.isfinite(v_rpe), np.clip((v_rpe - m_r) / s_r, -4.0, 4.0), 0.0).astype(np.float32)
                synth_ex_z[rpe1_cidx] = z_rpe
                cell_dosage_i8[rpe1_cidx, c_dst, 0] = _quant(z_rpe[c_src])
        neu_cols = [i for i, nm in enumerate(cond_names) if "brain excitatory neurons" in nm or "brain inhibitory neurons" in nm]
        if neu_cols:
            h_mat = hdf["log1p"].to_numpy().astype(np.float32)
            v_neu = np.full(len(ex_genes), np.nan, dtype=np.float32)
            neu_mean = np.nanmean(h_mat[:, neu_cols], axis=1)
            for g, val in zip(hdf["gene_id"].to_list(), neu_mean):
                ci = ex_g2col.get(g)
                if ci is not None and math.isfinite(float(val)):
                    v_neu[ci] = float(val) / math.log(2.0)
            tr_ok = np.array([math.isfinite(v_neu[ci]) for ci in ex_train_cols], dtype=bool)
            if tr_ok.sum() >= 100:
                v_tr = v_neu[np.asarray(ex_train_cols)[tr_ok]]
                m_n, s_n = float(v_tr.mean()), max(float(v_tr.std()), 1e-4)
                z_neu = np.where(np.isfinite(v_neu), np.clip((v_neu - m_n) / s_n, -4.0, 4.0), 0.0).astype(np.float32)
                synth_ex_z[neuron_cidx] = z_neu
                cell_dosage_i8[neuron_cidx, c_dst, 0] = _quant(z_neu[c_src])

    dev_p = DATA_DIR / "features" / "expr_hsap_dev.parquet"
    if dev_p.exists():
        import pyarrow.parquet as pq
        ddf_dev = pl.read_parquet(dev_p).filter(pl.col("species") == "human")
        meta_d = json.loads(pq.ParquetFile(dev_p).metadata.metadata[b"slp.store"])
        cond_d = [c.strip().lower() for c in meta_d.get("desc", "").split("Conditions in order:")[-1].split(";")]
        emb_cols = [i for i, nm in enumerate(cond_d) if "4 week post conception" in nm]
        arr_col_d = next((c for c, dt in zip(ddf_dev.columns, ddf_dev.dtypes) if isinstance(dt, pl.Array)), None)
        if emb_cols and arr_col_d is not None:
            d_mat = ddf_dev[arr_col_d].to_numpy().astype(np.float32)
            v_ipsc = np.full(len(ex_genes), np.nan, dtype=np.float32)
            emb_mean = np.nanmean(d_mat[:, emb_cols], axis=1)
            for g, val in zip(ddf_dev["gene_id"].to_list(), emb_mean):
                ci = ex_g2col.get(g)
                if ci is not None and math.isfinite(float(val)):
                    v_ipsc[ci] = float(val) / math.log(2.0)
            tr_ok = np.array([math.isfinite(v_ipsc[ci]) for ci in ex_train_cols], dtype=bool)
            if tr_ok.sum() >= 100:
                v_tr = v_ipsc[np.asarray(ex_train_cols)[tr_ok]]
                m_i, s_i = float(v_tr.mean()), max(float(v_tr.std()), 1e-4)
                z_ipsc = np.where(np.isfinite(v_ipsc), np.clip((v_ipsc - m_i) / s_i, -4.0, 4.0), 0.0).astype(np.float32)
                synth_ex_z[ipsc_cidx] = z_ipsc
                cell_dosage_i8[ipsc_cidx, c_dst, 0] = _quant(z_ipsc[c_src])

    fan_p = DATA_DIR / "features" / "expr_fantom.parquet"
    if fan_p.exists():
        import pyarrow.parquet as pq
        fdf = pl.read_parquet(fan_p).filter(pl.col("species") == "human")
        meta_f = json.loads(pq.ParquetFile(fan_p).metadata.metadata[b"slp.store"])
        cond_names = [c.strip().lower() for c in meta_f.get("desc", "").split("Conditions in order:")[-1].split(";")]
        kid_col = next((i for i, nm in enumerate(cond_names) if "kidney" in nm), None)
        if kid_col is not None:
            f_mat = fdf["log1p"].to_numpy().astype(np.float32)
            v_hek = np.full(len(ex_genes), np.nan, dtype=np.float32)
            for g, val in zip(fdf["gene_id"].to_list(), f_mat[:, kid_col]):
                ci = ex_g2col.get(g)
                if ci is not None and math.isfinite(float(val)):
                    v_hek[ci] = float(val) / math.log(2.0)
            tr_ok = np.array([math.isfinite(v_hek[ci]) for ci in ex_train_cols], dtype=bool)
            if tr_ok.sum() >= 100:
                v_tr = v_hek[np.asarray(ex_train_cols)[tr_ok]]
                m_h, s_h = float(v_tr.mean()), max(float(v_tr.std()), 1e-4)
                z_hek = np.where(np.isfinite(v_hek), np.clip((v_hek - m_h) / s_h, -4.0, 4.0), 0.0).astype(np.float32)
                synth_ex_z[hek_cidx] = z_hek
                cell_dosage_i8[hek_cidx, c_dst, 0] = _quant(z_hek[c_src])

    ex_sub = ex_z[:, ex_train_cols] - ex_pan_col_mu
    k_ex = min(128, ex_sub.shape[0] - 1, ex_sub.shape[1] - 1)
    ex_128 = np.zeros((n_cells, 128), dtype=np.float32)
    if k_ex >= 4:
        svd_ex = TruncatedSVD(n_components=k_ex, random_state=0).fit(ex_sub)
        ex_128[1:1 + n_x0, :k_ex] = _l2_norm(svd_ex.transform(ex_sub).astype(np.float32))
        for syn_cidx, z_vec in synth_ex_z.items():
            s_in = (z_vec[ex_train_cols][None, :] - ex_pan_col_mu).astype(np.float32)
            ex_128[syn_cidx, :k_ex] = _l2_norm(svd_ex.transform(s_in).astype(np.float32))[0]

    # 2. Basal copy-number SVD (64d) strictly fitted on `eff_splits == 0` genes
    cn_64 = np.zeros((n_cells, 64), dtype=np.float32)
    if "copy_number_values" in z and "copy_number_genes" in z:
        cn_genes = [str(g) for g in z["copy_number_genes"]]
        cn_raw = np.asarray(z["copy_number_values"], dtype=np.float32)
        cn_train_cols = [
            ci for ci, g in enumerate(cn_genes)
            if ("human", g) in key_to_i and int(eff_splits[key_to_i[("human", g)]]) == 0
        ]
        cn_fin = np.isfinite(cn_raw)
        cn_tr_vals = cn_raw[:, cn_train_cols]
        cn_tr_fin = cn_tr_vals[np.isfinite(cn_tr_vals)]
        cn_mu = float(cn_tr_fin.mean()) if len(cn_tr_fin) else 1.0
        cn_sd = max(float(cn_tr_fin.std()), 1e-4) if len(cn_tr_fin) else 1.0
        cn_z = np.where(cn_fin, np.clip((cn_raw - cn_mu) / cn_sd, -4.0, 4.0), 0.0).astype(np.float32)

        cn_col_slots = [(ci, hgene_to_slot[g]) for ci, g in enumerate(cn_genes) if g in hgene_to_slot]
        if cn_col_slots:
            c_src_cn = np.array([a for a, _ in cn_col_slots], dtype=np.int32)
            c_dst_cn = np.array([b for _, b in cn_col_slots], dtype=np.int32)
            cell_dosage_i8[1:1 + n_x0, c_dst_cn, 1] = _quant(cn_z[:, c_src_cn])

        cn_sub = cn_z[:, cn_train_cols] - cn_z[:, cn_train_cols].mean(axis=0, keepdims=True)
        k_cn = min(64, cn_sub.shape[0] - 1, cn_sub.shape[1] - 1)
        if k_cn >= 4:
            cn_64[1:1 + n_x0, :k_cn] = _l2_norm(TruncatedSVD(n_components=k_cn, random_state=0).fit_transform(cn_sub).astype(np.float32))

    # 3. CCLE/DepMap somatic alterations (inact + mut_dam + del2/homdel): 64d SVD (eff_splits==0) + focal background drivers
    som_64 = np.zeros((n_cells, 64), dtype=np.float32)
    lesion_lists: list[list[int]] = [[] for _ in range(n_cells)]
    focal_cands: list[list[tuple[float, int, int]]] = [[] for _ in range(n_cells)]

    if cu is not None and (ccle_dir / "inact.npz").exists():
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        inact_m = sparse.load_npz(ccle_dir / "inact.npz").tocsr()
        mut_m = sparse.load_npz(ccle_dir / "mut_dam.npz").tocsr() if (ccle_dir / "mut_dam.npz").exists() else None
        del2_m = sparse.load_npz(ccle_dir / "del2.npz").tocsr() if (ccle_dir / "del2.npz").exists() else None
        homdel_m = sparse.load_npz(ccle_dir / "homdel_abs.npz").tocsr() if (ccle_dir / "homdel_abs.npz").exists() else None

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
            del2_sub = del2_m[matched_r] if del2_m is not None else None
            homdel_sub = homdel_m[matched_r] if homdel_m is not None else None

            col_to_slot = np.array([hgene_to_slot.get(g, 0) for g in cg], dtype=np.int32)
            col_to_glob = np.array([key_to_i.get(("human", g), -1) for g in cg], dtype=np.int32)
            train_som_cols = np.array([
                ci for ci in range(len(cg))
                if col_to_glob[ci] >= 0 and int(eff_splits[col_to_glob[ci]]) == 0
            ], dtype=np.int32)

            # Weight focal somatic driver lesions by rarity/specificity across cell lines (focal > passenger arm loss)
            gene_freq = np.asarray(inact_sub.mean(axis=0)).ravel() + 1e-3

            inact_coo = inact_sub.tocoo()
            for r_loc, c_loc in zip(inact_coo.row, inact_coo.col):
                cidx = matched_cidx[r_loc]
                sl = int(col_to_slot[c_loc])
                if sl > 0:
                    cell_dosage_i8[cidx, sl, 2] = 127
                gi = int(col_to_glob[c_loc])
                if gi >= 0 and int(eff_splits[gi]) == 0:
                    lesion_lists[cidx].append(gi)
                    focal_cands[cidx].append((-math.log(float(gene_freq[c_loc])), gi, 1))

            if mut_sub is not None:
                mut_coo = mut_sub.tocoo()
                for r_loc, c_loc in zip(mut_coo.row, mut_coo.col):
                    cidx = matched_cidx[r_loc]
                    sl = int(col_to_slot[c_loc])
                    if sl > 0:
                        cell_dosage_i8[cidx, sl, 3] = 127
                    gi = int(col_to_glob[c_loc])
                    if gi >= 0 and int(eff_splits[gi]) == 0:
                        focal_cands[cidx].append((0.6 * (-math.log(float(gene_freq[c_loc]))), gi, 2))

            for m_del, q_val in ((del2_sub, -96), (homdel_sub, -127)):
                if m_del is not None:
                    d_coo = m_del.tocoo()
                    for r_loc, c_loc in zip(d_coo.row, d_coo.col):
                        cidx = matched_cidx[r_loc]
                        sl = int(col_to_slot[c_loc])
                        if sl > 0:
                            cell_dosage_i8[cidx, sl, 4] = min(int(cell_dosage_i8[cidx, sl, 4]), q_val)
                            # Populate CN channel 1 fallback for CCLE lines not in x0_human
                            if cidx > n_x0 and cell_dosage_i8[cidx, sl, 1] == 0:
                                cell_dosage_i8[cidx, sl, 1] = q_val

            if len(train_som_cols) >= 16:
                comb = inact_sub[:, train_som_cols].astype(np.float32)
                if mut_sub is not None:
                    comb = comb + 0.5 * mut_sub[:, train_som_cols].astype(np.float32)
                if del2_sub is not None:
                    comb = comb + 0.5 * del2_sub[:, train_som_cols].astype(np.float32)
                k_som = min(64, comb.shape[0] - 1, comb.shape[1] - 1)
                if k_som >= 4:
                    proj_s = TruncatedSVD(n_components=k_som, random_state=0).fit_transform(comb).astype(np.float32)
                    som_64[np.asarray(matched_cidx, dtype=np.int32), :k_som] = _l2_norm(proj_s)

    # Also add top deeply silenced `eff_splits == 0` genes from basal expression into focal tokens if slots remain
    ex_tr_globs = np.array([key_to_i[("human", ex_genes[ci])] for ci in ex_train_cols], dtype=np.int32)
    ex_tr_dev = ex_z[:, ex_train_cols] - ex_pan_col_mu
    for i_x0 in range(n_x0):
        cidx = i_x0 + 1
        row_d = ex_tr_dev[i_x0]
        low_idx = np.flatnonzero(row_d < -2.2)
        if len(low_idx) > 0:
            if len(low_idx) > 8:
                low_idx = low_idx[np.argpartition(row_d[low_idx], 8)[:8]]
            for li in low_idx:
                focal_cands[cidx].append((float(-row_d[li]), int(ex_tr_globs[li]), 3))

    cell_focal_gids = np.full((n_cells, CELL_FOCAL_SLOTS), -1, dtype=np.int32)
    cell_focal_types = np.zeros((n_cells, CELL_FOCAL_SLOTS), dtype=np.int8)
    for cidx in range(1, n_cells):
        cands = focal_cands[cidx]
        if not cands:
            continue
        cands.sort(key=lambda x: -x[0])
        used_g: set[int] = set()
        slot_k = 0
        for _, gi, tp_id in cands:
            if gi not in used_g:
                used_g.add(gi)
                cell_focal_gids[cidx, slot_k] = gi
                cell_focal_types[cidx, slot_k] = tp_id
                slot_k += 1
                if slot_k == CELL_FOCAL_SLOTS:
                    break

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
        "cell_focal_gids": cell_focal_gids,
        "cell_focal_types": cell_focal_types,
        "gene_to_hslot": gene_to_hslot,
        "cell_dosage_i8": cell_dosage_i8,
        "n_lineages": len(uniq_lin) + 1,
        "n_cells": n_cells,
    }
    return bank, alias_to_cidx


def _pack_tabular_viab_corpora(
    key_to_i: dict[tuple[str, str], int],
    eff_splits: np.ndarray,
    viab_start_id: int,
    gene_basis: np.ndarray,
    bridge: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Pack tabular single-gene viability + 7-species GEM media-specific metabolic KO landscapes."""
    out_dir = DATA_DIR / "outcomes"
    tab_specs: list[tuple[str, str, dict[str, float]]] = []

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

    p = out_dir / "hayles2013_deletions" / "table.parquet"
    if p.exists():
        df = pl.read_parquet(p, columns=["gene_a", "dispensability"])
        mp: dict[str, float] = {}
        for g, d in zip(df["gene_a"].to_list(), df["dispensability"].to_list()):
            if g and d in ("E", "V"):
                mp[g] = -1.0 if d == "E" else 0.3
        tab_specs.append(("hayles2013_deletions", "spom", mp))

    p = out_dir / "impc_viability" / "table.parquet"
    if p.exists():
        df = pl.read_parquet(p, columns=["gene_a", "gene_call"])
        cmap = {"lethal": -1.0, "subviable": -0.5, "viable": 0.3}
        mp = {}
        for g, c in zip(df["gene_a"].to_list(), df["gene_call"].to_list()):
            if g and c in cmap:
                mp[g] = min(mp.get(g, 1.0), cmap[c])
        tab_specs.append(("impc_viability", "mmus", mp))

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
            gs = int(eff_splits[gi])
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
        z_cond = np.zeros((1, COND_VEC_DIM), dtype=np.float16)
        np.save(CACHE_DIR / "viab" / f"{vname}.npy", blk)
        np.savez(
            CACHE_DIR / "viab" / f"{vname}_meta.npz",
            col_gids=np.asarray(col_gids, dtype=np.int32),
            col_splits=sp_arr,
            row_cell_idxs=np.zeros(1, dtype=np.int32),
            row_cond_a=z_cond,
            row_cond_b=z_cond,
            has_cond_vec=np.array(False),
        )
        viab_meta.append({
            "name": vname,
            "viab_id": vid,
            "species": vsp,
            "species_id": SP_TO_ID[vsp],
            "n_contexts": 1,
            "n_mapped_cells": 0,
            "has_cond_vec": False,
            "n_train_genes": int(tr_m.sum()),
            "n_val_genes": int((sp_arr == 1).sum()),
            "mu": mu,
            "sd": sd,
        })
        tot_entries += blk.size
        vid += 1

    # Unlock genome-scale metabolic single-KO growth landscapes (`GEM_CORPORA`) across all 7 species
    for gname, gsp in GEM_CORPORA:
        kp = out_dir / gname / "ko.parquet"
        if not kp.exists():
            continue
        kdf = pl.read_parquet(kp, columns=["gene", "medium", "ratio"]).filter(
            pl.col("gene").is_not_null() & pl.col("ratio").is_finite()
        )
        if kdf.height < 128:
            continue
        piv = kdf.pivot(on="medium", index="gene", values="ratio", aggregate_function="mean")
        med_cols = [c for c in piv.columns if c != "gene"]
        g_list = piv["gene"].to_list()
        mat_g = piv.select(med_cols).to_numpy().astype(np.float32).T  # (n_media, n_genes)
        col_keep, col_gids, col_splits = [], [], []
        seen_g: set[int] = set()
        for ci, g in enumerate(g_list):
            gi = key_to_i.get((gsp, str(g)))
            if gi is None or gi in seen_g:
                continue
            es = int(eff_splits[gi])
            if es == 2:
                continue
            seen_g.add(gi)
            col_keep.append(ci)
            col_gids.append(gi)
            col_splits.append(es)
        if len(col_gids) < 64:
            continue
        sp_arr = np.asarray(col_splits, dtype=np.int8)
        tr_cols = np.flatnonzero(sp_arr == 0)
        if len(tr_cols) < 32:
            continue
        blk_f = mat_g[:, col_keep]
        fin_tr = blk_f[:, tr_cols]
        fin_tr = fin_tr[np.isfinite(fin_tr)]
        if len(fin_tr) < 32:
            continue
        mu = float(np.mean(fin_tr))
        sd = float(np.std(fin_tr))
        if sd < 1e-5:
            continue
        blk_std = np.where(np.isfinite(blk_f), np.clip((blk_f - mu) / sd, -8.0, 8.0), np.nan)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)
        cond_a, cond_b, has_cv = _compute_split_half_cond_vecs(blk_std, tr_cols, col_gids_arr, gene_basis)
        blk_f16 = blk_std.astype(np.float16)
        vtag = f"gem_{gname}"
        np.save(CACHE_DIR / "viab" / f"{vtag}.npy", blk_f16)
        np.savez(
            CACHE_DIR / "viab" / f"{vtag}_meta.npz",
            col_gids=col_gids_arr,
            col_splits=sp_arr,
            row_cell_idxs=np.zeros(blk_f16.shape[0], dtype=np.int32),
            row_cond_a=cond_a,
            row_cond_b=cond_b,
            has_cond_vec=np.array(has_cv),
        )
        viab_meta.append({
            "name": vtag,
            "viab_id": vid,
            "species": gsp,
            "species_id": SP_TO_ID[gsp],
            "n_contexts": int(blk_f16.shape[0]),
            "n_mapped_cells": 0,
            "has_cond_vec": bool(has_cv),
            "n_train_genes": int(len(tr_cols)),
            "n_val_genes": int((sp_arr == 1).sum()),
            "mu": mu,
            "sd": sd,
        })
        tot_entries += blk_f16.size
        vid += 1

    # Also lift prokaryotic metabolic GEMs (`ecoli_iml1515`, `spne_ids372`) onto `bsub`
    if bridge is not None:
        ext_uid_to_slb = bridge["ext_uid_to_slb"]
        prok_gene_to_og = bridge["prok_gene_to_og"]
        og_to_sp_gis = bridge["og_to_sp_gis"]
        sp_sym_to_gi = bridge["sp_sym_to_gi"]
        for pg_name, src_sp in (("ecoli_iml1515", "ecol"), ("spne_ids372", "spne")):
            kp = out_dir / pg_name / "ko.parquet"
            if not kp.exists():
                continue
            kdf = pl.read_parquet(kp, columns=["gene", "gene_id", "medium", "ratio"]).filter(
                pl.col("ratio").is_finite()
            )
            if kdf.height < 64:
                continue
            meds = sorted(kdf["medium"].unique().to_list())
            m2r = {m: i for i, m in enumerate(meds)}
            bsub_gids = sorted(gi for (sp, _), gi in key_to_i.items() if sp == "bsub")
            b2c = {gi: i for i, gi in enumerate(bsub_gids)}
            acc = np.zeros((len(meds), len(bsub_gids)), dtype=np.float32)
            cnt = np.zeros((len(meds), len(bsub_gids)), dtype=np.float32)
            for gn, gid_s, med, rv in zip(
                kdf["gene"].to_list(), kdf["gene_id"].to_list(), kdf["medium"].to_list(), kdf["ratio"].to_list()
            ):
                b_gis: list[int] = []
                for cand_g in (gid_s, gn):
                    if cand_g and not b_gis:
                        b_gis = ext_uid_to_slb.get((f"{src_sp}:{cand_g}", "bsub"), [])
                if not b_gis and gid_s:
                    og_k = prok_gene_to_og.get(f"{src_sp}:{gid_s}") or prok_gene_to_og.get(gid_s)
                    if og_k:
                        b_gis = og_to_sp_gis.get(og_k, {}).get("bsub", [])[:2]
                if not b_gis and gn:
                    gi0 = sp_sym_to_gi.get(("bsub", str(gn)))
                    if gi0 is not None:
                        b_gis = [gi0]
                ri = m2r[med]
                for bgi in b_gis:
                    ci = b2c.get(bgi)
                    if ci is not None:
                        acc[ri, ci] += float(rv)
                        cnt[ri, ci] += 1.0
            mat_p = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
            col_keep, col_gids, col_splits = [], [], []
            for ci, gi in enumerate(bsub_gids):
                if np.isfinite(mat_p[:, ci]).sum() == 0:
                    continue
                es = int(eff_splits[gi])
                if es == 2:
                    continue
                col_keep.append(ci)
                col_gids.append(gi)
                col_splits.append(es)
            if len(col_gids) < 64:
                continue
            sp_arr = np.asarray(col_splits, dtype=np.int8)
            tr_cols = np.flatnonzero(sp_arr == 0)
            if len(tr_cols) < 32:
                continue
            blk_f = mat_p[:, col_keep]
            fin_tr = blk_f[:, tr_cols]
            fin_tr = fin_tr[np.isfinite(fin_tr)]
            if len(fin_tr) < 32:
                continue
            mu, sd = float(np.mean(fin_tr)), float(np.std(fin_tr))
            if sd < 1e-5:
                continue
            blk_std = np.where(np.isfinite(blk_f), np.clip((blk_f - mu) / sd, -8.0, 8.0), np.nan)
            col_gids_arr = np.asarray(col_gids, dtype=np.int32)
            cond_a, cond_b, has_cv = _compute_split_half_cond_vecs(blk_std, tr_cols, col_gids_arr, gene_basis)
            blk_f16 = blk_std.astype(np.float16)
            vtag = f"gem_{pg_name}_bsub"
            np.save(CACHE_DIR / "viab" / f"{vtag}.npy", blk_f16)
            np.savez(
                CACHE_DIR / "viab" / f"{vtag}_meta.npz",
                col_gids=col_gids_arr,
                col_splits=sp_arr,
                row_cell_idxs=np.zeros(blk_f16.shape[0], dtype=np.int32),
                row_cond_a=cond_a,
                row_cond_b=cond_b,
                has_cond_vec=np.array(has_cv),
            )
            viab_meta.append({
                "name": vtag,
                "viab_id": vid,
                "species": "bsub",
                "species_id": SP_TO_ID["bsub"],
                "n_contexts": int(blk_f16.shape[0]),
                "n_mapped_cells": 0,
                "has_cond_vec": bool(has_cv),
                "n_train_genes": int(len(tr_cols)),
                "n_val_genes": int((sp_arr == 1).sum()),
                "mu": mu,
                "sd": sd,
            })
            tot_entries += blk_f16.size
            vid += 1
    return viab_meta, tot_entries


def _sparse_log1p_cp10k(counts_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    """In-place sparse row-normalized log1p(UMI / total_UMI * 1e4) without dense allocation."""
    mat = counts_csr.tocsr().astype(np.float32, copy=True)
    rs = np.asarray(mat.sum(axis=1)).ravel()
    scale = np.where(rs > 0, 10_000.0 / np.maximum(rs, 1.0), 0.0).astype(np.float32)
    mat = (sparse.diags(scale) @ mat).tocsr()
    np.log1p(mat.data, out=mat.data)
    return mat


def _pack_single_cell_pert_corpora(
    key_to_i: dict[tuple[str, str], int],
    eff_splits: np.ndarray,
    alias_to_cidx: dict[str, int],
    context_vocab: dict[str, int],
    start_cid: int,
) -> tuple[list[dict[str, Any]], int, int, int, int]:
    """Unlock all 7 single-cell Perturb-seq `*_cells` matrices (`324,870` cells) into sub-population mean + dispersion trajectories."""
    out_dir = DATA_DIR / "outcomes"
    sc_meta: list[dict[str, Any]] = []
    tot_tr = tot_va = tot_ent = tot_mapped = 0
    cid = start_cid
    rng = np.random.default_rng(202606)

    for sc_dir_name, base_mode, sp_hint in SINGLE_CELL_CORPORA:
        cp = out_dir / sc_dir_name
        if not (cp / "counts.npz").exists():
            continue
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
        if len(col_keep) < 256:
            continue

        counts = _sparse_log1p_cp10k(sparse.load_npz(cp / "counts.npz"))[:, np.asarray(col_keep, dtype=np.int32)].tocsr()
        # Select top 4,096 variable readout genes strictly estimated on control cells (zero target-gene leakage!)
        pt_list = [str(x or "").lower() for x in obs["pert_type"].to_list()]
        ctrl_rows = np.array([i for i, pt in enumerate(pt_list) if pt == "control"], dtype=np.int32)
        if len(ctrl_rows) < 16:
            continue
        c_sub = counts[ctrl_rows]
        c_mu_all = np.asarray(c_sub.mean(axis=0)).ravel()
        c_sq_all = np.asarray(c_sub.power(2).mean(axis=0)).ravel()
        c_var_all = np.maximum(c_sq_all - c_mu_all ** 2, 0.0)
        max_hvg = min(4096, len(col_gids))
        hvg_loc = np.sort(np.argsort(-c_var_all)[:max_hvg])
        counts = counts[:, hvg_loc].tocsr()
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)[hvg_loc]

        cond_list = [str(x or "default") for x in (obs["condition"].to_list() if "condition" in obs.columns else ["default"] * obs.height)]
        cell_list = [str(x or sc_dir_name) for x in (obs["cell"].to_list() if "cell" in obs.columns else [sc_dir_name] * obs.height)]
        ga_list = obs["gene_a"].to_list() if "gene_a" in obs.columns else [None] * obs.height
        gb_list = obs["gene_b"].to_list() if "gene_b" in obs.columns else [None] * obs.height

        # Control mean & std per condition
        ctrl_by_cond: dict[str, list[int]] = {}
        for ri, pt in enumerate(pt_list):
            if pt == "control":
                ctrl_by_cond.setdefault(cond_list[ri], []).append(ri)
        cond_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for c_k, c_r in ctrl_by_cond.items():
            if len(c_r) >= 8:
                cm_s = counts[np.asarray(c_r, dtype=np.int32)]
                mu_k = np.asarray(cm_s.mean(axis=0)).ravel().astype(np.float32)
                sq_k = np.asarray(cm_s.power(2).mean(axis=0)).ravel().astype(np.float32)
                sd_k = np.sqrt(np.maximum(sq_k - mu_k ** 2, 1e-3)).astype(np.float32)
                cond_stats[c_k] = (mu_k, np.maximum(sd_k, 0.08))
        if not cond_stats:
            continue
        default_stat = next(iter(cond_stats.values()))

        # Group perturbed single cells by (condition, cell, gene_a, gene_b)
        pert_groups: dict[tuple[str, str, str, str], list[int]] = {}
        for ri, pt in enumerate(pt_list):
            if pt in ("control", ""):
                continue
            ga, gb = ga_list[ri], gb_list[ri]
            if not ga:
                continue
            pert_groups.setdefault((cond_list[ri], cell_list[ri], str(ga), str(gb or "")), []).append(ri)

        grp_cell_rows: list[np.ndarray] = []
        row_targets, row_modes, row_doses, row_ctxs, row_cidxs, row_splits, row_weights = [], [], [], [], [], [], []
        row_cond_keys: list[str] = []

        for (cond_k, cell_s, ga_s, gb_s), r_idxs in sorted(pert_groups.items()):
            if len(r_idxs) < 12:
                continue
            tgs: list[int] = []
            gi_a = key_to_i.get((osp, ga_s))
            if gi_a is not None:
                tgs.append(gi_a)
            if gb_s:
                gi_b = key_to_i.get((osp, gb_s))
                if gi_b is not None and gi_b not in tgs:
                    tgs.append(gi_b)
            if not tgs:
                continue
            splits_t = [int(eff_splits[g]) for g in tgs]
            if any(s == 2 for s in splits_t):
                continue
            rsplit = 1 if any(s == 1 for s in splits_t) else 0
            rmode = MODE_DOUBLE if len(tgs) >= 2 else base_mode
            pad = tgs + [-1] * (MAX_TARGETS - len(tgs))
            ctx_str = f"sc_{sc_dir_name}:{cell_s}:{cond_k}"
            if ctx_str not in context_vocab:
                context_vocab[ctx_str] = len(context_vocab)
            cidx = _resolve_cell_str(cell_s, alias_to_cidx) if osp == "human" else 0

            r_arr = np.asarray(r_idxs, dtype=np.int32)
            # Split abundant training perturbations into up to 3 disjoint single-cell sub-populations (~25+ cells each)
            n_sub = min(3, max(1, len(r_arr) // 30)) if rsplit == 0 else 1
            if n_sub > 1:
                perm_c = rng.permutation(r_arr)
                chunks = np.array_split(perm_c, n_sub)
            else:
                chunks = [r_arr]
            for ch in chunks:
                grp_cell_rows.append(ch)
                row_targets.append(pad)
                row_modes.append(rmode)
                row_doses.append(math.log1p(len(ch) / 25.0))
                row_ctxs.append(context_vocab[ctx_str])
                row_cidxs.append(cidx)
                row_splits.append(rsplit)
                row_weights.append(min(2.0, math.sqrt(len(ch) / 20.0)))
                row_cond_keys.append(cond_k)

        if len(grp_cell_rows) < 8:
            continue
        row_splits_arr = np.asarray(row_splits, dtype=np.int8)
        tr_pos = np.flatnonzero(row_splits_arr == 0)
        va_pos = np.flatnonzero(row_splits_arr == 1)
        if len(tr_pos) < 4:
            continue

        # Fast sparse aggregation `[n_groups, n_cells] @ counts`
        g_rows_l, g_cols_l, g_vals_l = [], [], []
        for gi_r, ch in enumerate(grp_cell_rows):
            w_c = 1.0 / float(len(ch))
            g_rows_l.extend([gi_r] * len(ch))
            g_cols_l.extend(ch.tolist())
            g_vals_l.extend([w_c] * len(ch))
        G_mat = sparse.coo_matrix(
            (np.asarray(g_vals_l, dtype=np.float32), (g_rows_l, g_cols_l)), shape=(len(grp_cell_rows), counts.shape[0])
        ).tocsr()
        grp_mu = (G_mat @ counts).toarray().astype(np.float32)
        grp_sq = (G_mat @ counts.power(2)).toarray().astype(np.float32)
        grp_sd = np.sqrt(np.maximum(grp_sq - grp_mu ** 2, 1e-4)).astype(np.float32)

        Z_mat = np.empty_like(grp_mu, dtype=np.float32)
        disp_mat = np.empty_like(grp_mu, dtype=np.float32)
        for ri, ck in enumerate(row_cond_keys):
            mu_c, sd_c = cond_stats.get(ck, default_stat)
            Z_mat[ri] = (grp_mu[ri] - mu_c) / sd_c
            disp_mat[ri] = np.log(np.maximum(grp_sd[ri], 0.02) / sd_c)
        tr_fin = Z_mat[tr_pos]
        g_sd = max(float(np.std(tr_fin)), 1e-4)
        Z_f16 = np.clip(Z_mat / g_sd, -8.0, 8.0).astype(np.float16)
        disp_f16 = np.clip(disp_mat - math.log(g_sd), -3.0, 3.0).astype(np.float16)

        tr_col_sd = np.clip(np.nan_to_num(Z_mat[tr_pos].std(axis=0), nan=0.5), 0.20, 2.50).astype(np.float32)
        col_w = (tr_col_sd / max(float(tr_col_sd.mean()), 1e-4)).astype(np.float32)
        rw_arr = np.asarray(row_weights, dtype=np.float32)
        rw_arr /= max(float(rw_arr[tr_pos].mean()), 1e-4)
        cidx_arr = np.asarray(row_cidxs, dtype=np.int32)

        cname = f"sc_{sc_dir_name.replace('_cells', '')}"
        np.save(CACHE_DIR / "corpora" / f"{cname}.npy", Z_f16)
        np.save(CACHE_DIR / "corpora" / f"{cname}_disp.npy", disp_f16)
        np.savez(
            CACHE_DIR / "corpora" / f"{cname}_meta.npz",
            col_gids=col_gids_arr,
            col_weights=col_w,
            targets=np.asarray(row_targets, dtype=np.int32),
            modes=np.asarray(row_modes, dtype=np.int8),
            doses=np.asarray(row_doses, dtype=np.float32),
            ctxs=np.asarray(row_ctxs, dtype=np.int32),
            cell_idxs=cidx_arr,
            row_weights=rw_arr,
            splits=row_splits_arr,
        )
        sc_meta.append({
            "name": cname,
            "corpus_id": cid,
            "species": osp,
            "species_id": SP_TO_ID[osp],
            "n_rows": int(Z_f16.shape[0]),
            "n_train": int(len(tr_pos)),
            "n_val": int(len(va_pos)),
            "n_cols": int(Z_f16.shape[1]),
            "n_mapped_cells": int((cidx_arr > 0).sum()),
            "has_disp": True,
            "mu": 0.0,
            "sd": g_sd,
        })
        tot_tr += len(tr_pos)
        tot_va += len(va_pos)
        tot_ent += Z_f16.size
        tot_mapped += int((cidx_arr > 0).sum())
        cid += 1
    return sc_meta, tot_tr, tot_va, tot_ent, tot_mapped


def _pack_obs_state_manifold(
    key_to_i: dict[tuple[str, str], int],
    eff_splits: np.ndarray,
) -> dict[str, Any]:
    """Pack all 29 multi-species unperturbed expression atlases + `x0_human` (`4,000+` viable states) strictly on `eff_splits == 0`."""
    obs_dir = CACHE_DIR / "obs_states"
    obs_dir.mkdir(exist_ok=True)
    sp_states: dict[str, list[tuple[dict[int, float], str]]] = {sp: [] for sp in SPECIES_LIST}

    for p in sorted((DATA_DIR / "features").glob("expr_*.parquet")):
        if p.stem.endswith("_svd"):
            continue
        df = pl.read_parquet(p)
        if df.height < 64:
            continue
        sp = str(df["species"][0])
        if sp not in SP_TO_ID:
            continue
        arr_col = next((c for c, dt in zip(df.columns, df.dtypes) if isinstance(dt, pl.Array)), None)
        if arr_col is None:
            continue
        M = df[arr_col].to_numpy().astype(np.float32)  # (G_file, n_cond)
        gids_f = df["gene_id"].to_list()
        valid_r, globs = [], []
        for ri, g in enumerate(gids_f):
            gi = key_to_i.get((sp, g)) if g else None
            if gi is not None and int(eff_splits[gi]) == 0:
                valid_r.append(ri)
                globs.append(gi)
        if len(globs) < 128:
            continue
        sub = np.nan_to_num(M[valid_r], nan=0.0, posinf=0.0, neginf=0.0)
        # Standardize per gene across atlas conditions (if >= 6 conditions) or per condition across train genes
        if sub.shape[1] >= 6:
            g_mu = sub.mean(axis=1, keepdims=True)
            g_sd = np.maximum(sub.std(axis=1, keepdims=True), 0.15)
            Z = np.clip((sub - g_mu) / g_sd, -5.0, 5.0)
        else:
            c_mu = sub.mean(axis=0, keepdims=True)
            c_sd = np.maximum(sub.std(axis=0, keepdims=True), 0.15)
            Z = np.clip((sub - c_mu) / c_sd, -5.0, 5.0)
        for ci in range(Z.shape[1]):
            col_v = Z[:, ci]
            if float(np.std(col_v)) > 0.05:
                sp_states[sp].append(({int(g): float(v) for g, v in zip(globs, col_v)}, f"{p.stem}:{ci}"))

    # Add human basal cancer transcriptomes (`x0_human.npz`) over `eff_splits == 0` genes
    x0_p = DATA_DIR / "x0_human.npz"
    if x0_p.exists():
        z0 = np.load(x0_p, allow_pickle=True)
        ex_g = [str(g) for g in z0["expression_genes"]]
        ex_v = np.asarray(z0["expression_values"], dtype=np.float32)
        c_idx, globs = [], []
        for ci, g in enumerate(ex_g):
            gi = key_to_i.get(("human", g))
            if gi is not None and int(eff_splits[gi]) == 0:
                c_idx.append(ci)
                globs.append(gi)
        if len(globs) >= 256:
            sub = np.nan_to_num(ex_v[:, c_idx], nan=0.0)
            g_mu = sub.mean(axis=0, keepdims=True)
            g_sd = np.maximum(sub.std(axis=0, keepdims=True), 0.2)
            Z = np.clip((sub - g_mu) / g_sd, -5.0, 5.0)
            for ri in range(Z.shape[0]):
                sp_states["human"].append(({int(g): float(v) for g, v in zip(globs, Z[ri])}, f"x0_human:{ri}"))

    obs_meta: list[dict[str, Any]] = []
    tot_states = 0
    for sp in SPECIES_LIST:
        st_list = sp_states[sp]
        if len(st_list) < 8:
            continue
        g_cnt: dict[int, int] = {}
        for gmap, _ in st_list:
            for gi in gmap:
                g_cnt[gi] = g_cnt.get(gi, 0) + 1
        min_cov = max(4, int(0.35 * len(st_list)))
        kept_g = sorted([gi for gi, c in g_cnt.items() if c >= min_cov])
        if len(kept_g) < 128:
            kept_g = sorted(g_cnt.keys())
        if len(kept_g) > 6144:
            # Keep highest-coverage train genes up to 6,144 columns for compact GPU residence
            kept_g = sorted([gi for gi, _ in sorted(g_cnt.items(), key=lambda x: (-x[1], x[0]))[:6144]])
        g2c = {gi: ci for ci, gi in enumerate(kept_g)}
        X_sp = np.full((len(st_list), len(kept_g)), np.nan, dtype=np.float16)
        for ri, (gmap, _) in enumerate(st_list):
            for gi, val in gmap.items():
                ci = g2c.get(gi)
                if ci is not None:
                    X_sp[ri, ci] = np.float16(val)
        col_gids_a = np.asarray(kept_g, dtype=np.int32)
        assert np.all(eff_splits[col_gids_a] == 0), f"Zero-leakage violation in obs_states:{sp}!"
        np.save(obs_dir / f"{sp}.npy", X_sp)
        np.savez(obs_dir / f"{sp}_meta.npz", col_gids=col_gids_a)
        obs_meta.append({
            "species": sp,
            "species_id": SP_TO_ID[sp],
            "n_states": int(X_sp.shape[0]),
            "n_cols": int(X_sp.shape[1]),
        })
        tot_states += int(X_sp.shape[0])
    return {"corpora": obs_meta, "tot_states": tot_states}


def _pack_pert_epi_triples(
    key_to_i: dict[tuple[str, str], int],
    eff_splits: np.ndarray,
    alias_to_cidx: dict[str, int],
) -> list[dict[str, Any]]:
    """Extract matched (A, B, A+B) double-KO transcriptional epistasis triples + single-cell sub-population replicates."""
    out_dir = DATA_DIR / "outcomes"
    epi_dir = CACHE_DIR / "pert_epi"
    epi_dir.mkdir(exist_ok=True)
    epi_meta: list[dict[str, Any]] = []
    rng = np.random.default_rng(202607)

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
            sa, sb = int(eff_splits[ia]), int(eff_splits[ib])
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

        # Augment `split == 0` training triples with disjoint single-cell sub-population replicates (`*_cells`)
        sc_cp = out_dir / f"{cname}_cells"
        if (sc_cp / "counts.npz").exists() and csp == "human":
            sc_obs = pl.read_parquet(sc_cp / "obs.parquet")
            sc_var = pl.read_parquet(sc_cp / "var.parquet")["gene"].to_list()
            sc_v2c = {g: ci for ci, g in enumerate(sc_var) if g}
            matched_sc = [sc_v2c.get(var["gene"][int(ci)], -1) for ci in col_keep_arr]
            if all(c >= 0 for c in matched_sc):
                sc_mat = _sparse_log1p_cp10k(sparse.load_npz(sc_cp / "counts.npz"))[:, np.asarray(matched_sc, dtype=np.int32)].tocsr()
                pt_sc = [str(x or "").lower() for x in sc_obs["pert_type"].to_list()]
                cond_sc = [str(x or "") for x in (sc_obs["condition"].to_list() if "condition" in sc_obs.columns else [""] * sc_obs.height)]
                cell_sc = [str(x or "") for x in (sc_obs["cell"].to_list() if "cell" in sc_obs.columns else [""] * sc_obs.height)]
                ga_sc = sc_obs["gene_a"].to_list()
                gb_sc = sc_obs["gene_b"].to_list()

                ctrl_sc: dict[str, list[int]] = {}
                sng_sc: dict[tuple[str, str], list[int]] = {}
                dbl_sc: dict[tuple[str, str, str, str], list[int]] = {}
                for ri, pt in enumerate(pt_sc):
                    if pt == "control":
                        ctrl_sc.setdefault(cond_sc[ri], []).append(ri)
                    elif ga_sc[ri] and not gb_sc[ri]:
                        sng_sc.setdefault((cond_sc[ri], str(ga_sc[ri])), []).append(ri)
                        sng_sc.setdefault(("", str(ga_sc[ri])), []).append(ri)
                    elif ga_sc[ri] and gb_sc[ri] and ga_sc[ri] != gb_sc[ri]:
                        dbl_sc.setdefault((cond_sc[ri], cell_sc[ri], str(ga_sc[ri]), str(gb_sc[ri])), []).append(ri)

                all_ctrl = [ri for rlist in ctrl_sc.values() for ri in rlist]
                if len(all_ctrl) >= 16 and dbl_sc:
                    ctrl_mu_map = {
                        ck: np.asarray(sc_mat[np.asarray(rl, dtype=np.int32)].mean(axis=0)).ravel()
                        for ck, rl in ctrl_sc.items() if len(rl) >= 8
                    }
                    def_ctrl_mu = np.asarray(sc_mat[np.asarray(all_ctrl, dtype=np.int32)].mean(axis=0)).ravel()
                    sng_mu_map = {
                        k: np.asarray(sc_mat[np.asarray(rl, dtype=np.int32)].mean(axis=0)).ravel()
                        for k, rl in sng_sc.items() if len(rl) >= 8
                    }
                    for (ck, cl_s, ga_s, gb_s), rl_ab in sorted(dbl_sc.items()):
                        ia = key_to_i.get((csp, ga_s))
                        ib = key_to_i.get((csp, gb_s))
                        if ia is None or ib is None or int(eff_splits[ia]) != 0 or int(eff_splits[ib]) != 0:
                            continue
                        ma = sng_mu_map.get((ck, ga_s))
                        if ma is None:
                            ma = sng_mu_map.get(("", ga_s))
                        mb = sng_mu_map.get((ck, gb_s))
                        if mb is None:
                            mb = sng_mu_map.get(("", gb_s))
                        if ma is None or mb is None or len(rl_ab) < 20:
                            continue
                        mc = ctrl_mu_map.get(ck, def_ctrl_mu)
                        n_rep = min(4, max(2, len(rl_ab) // 35))
                        perm_ab = rng.permutation(np.asarray(rl_ab, dtype=np.int32))
                        cidx_sc = _resolve_cell_str(cl_s, alias_to_cidx)
                        for ch in np.array_split(perm_ab, n_rep):
                            mab = np.asarray(sc_mat[ch].mean(axis=0)).ravel()
                            # Epistasis shift: (mu_AB - mu_ctrl) - (mu_A - mu_ctrl) - (mu_B - mu_ctrl)
                            y_e_sc = ((mab - mc) - (ma - mc) - (mb - mc)).astype(np.float32)
                            ga_l.append(ia)
                            gb_l.append(ib)
                            cidx_l.append(cidx_sc)
                            spl_l.append(0)
                            y_epi_l.append(y_e_sc)

        if not ga_l:
            continue
        Y = np.asarray(y_epi_l, dtype=np.float32)
        spl_arr = np.asarray(spl_l, dtype=np.int8)
        tr_m = spl_arr == 0
        if tr_m.sum() < 2:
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


def _build_evoatlas_bridge_and_features(
    gene_keys: list[tuple[str, str]],
    key_to_i: dict[tuple[str, str], int],
    species_ids: np.ndarray,
    gene_splits: np.ndarray,
    eff_splits_in: np.ndarray,
    fit_mask: np.ndarray,
) -> dict[str, Any]:
    """Build leak-free EvoAtlas orthology bridge and strictly sequence/duplication/germline gene priors."""
    assert EVOATLAS_DIR.exists(), f"Missing EvoAtlas release directory: {EVOATLAS_DIR}"
    n_genes = len(gene_keys)
    eff_splits = eff_splits_in.copy()

    uid_to_gi: dict[str, int] = {}
    sp_sym_to_gi: dict[tuple[str, str], int] = {}
    for gi, (sp, g) in enumerate(gene_keys):
        uid_to_gi[f"{sp}:{g}"] = gi
        sp_sym_to_gi[(sp, g)] = gi
        sp_sym_to_gi[(sp, g.upper())] = gi

    # 1. Spine genes: exact ID/symbol resolution + WGD ohnolog flags + homology families
    is_ohnolog = np.zeros(n_genes, dtype=np.float32)
    paralog_fam_log = np.zeros(n_genes, dtype=np.float32)
    paralog_fam_cov = np.zeros(n_genes, dtype=np.float32)
    fam_slb_members: dict[str, list[int]] = {}
    uid_to_fam: dict[str, str] = {}

    p_spine_g = EVOATLAS_DIR / "spine" / "genes.parquet"
    _assert_zero_sl_evoatlas_source(p_spine_g)
    sg_df = pl.read_parquet(
        p_spine_g,
        columns=["gene_uid", "species", "gene_id", "symbol", "homology_family_id", "is_ohnolog", "paralog_family_size"],
    )
    for uid, sp, gid, sym, fam, ohn, pfs in zip(
        sg_df["gene_uid"].to_list(),
        sg_df["species"].to_list(),
        sg_df["gene_id"].to_list(),
        sg_df["symbol"].to_list(),
        sg_df["homology_family_id"].to_list(),
        sg_df["is_ohnolog"].to_list(),
        sg_df["paralog_family_size"].to_list(),
    ):
        if fam:
            uid_to_fam[uid] = fam
        if sp in SP_TO_ID:
            gi = key_to_i.get((sp, gid))
            if gi is None and sym:
                gi = key_to_i.get((sp, sym))
            if gi is not None:
                uid_to_gi[uid] = gi
                if gid:
                    sp_sym_to_gi.setdefault((sp, gid), gi)
                    sp_sym_to_gi.setdefault((sp, gid.upper()), gi)
                if sym:
                    sp_sym_to_gi.setdefault((sp, sym), gi)
                    sp_sym_to_gi.setdefault((sp, sym.upper()), gi)
                if ohn is not None and int(ohn) > 0:
                    is_ohnolog[gi] = 1.0
                if pfs is not None and int(pfs) >= 1:
                    paralog_fam_log[gi] = math.log1p(max(0, int(pfs) - 1))
                    paralog_fam_cov[gi] = 1.0
                if fam:
                    fam_slb_members.setdefault(fam, []).append(gi)

    for members in fam_slb_members.values():
        uniq_m = sorted(set(members))
        if 2 <= len(uniq_m) <= 24:
            mx_s = int(gene_splits[uniq_m].max())
            if mx_s > 0:
                eff_splits[uniq_m] = np.maximum(eff_splits[uniq_m], mx_s)

    # 2. Cross-kingdom orthology spine: 1-hop split guard + high-specificity cross-species ortholog tables
    p_orth = EVOATLAS_DIR / "spine" / "orthologs_cross_kingdom.parquet"
    _assert_zero_sl_evoatlas_source(p_orth)
    odf = (
        pl.scan_parquet(p_orth)
        .filter((pl.col("n_methods") >= 2) | (pl.col("identity") >= 0.25))
        .select(["gene_uid_a", "species_a", "gene_a", "gene_uid_b", "species_b", "gene_b", "n_methods", "identity"])
        .collect()
    )
    slb_best_tmp: dict[tuple[int, str], list[tuple[int, float, int]]] = {}
    ext_best_tmp: dict[tuple[str, str], list[tuple[int, float, int]]] = {}
    base_gs = gene_splits.copy()

    for ua, sa, ga, ub, sb, gb, nm, ident in zip(
        odf["gene_uid_a"].to_list(),
        odf["species_a"].to_list(),
        odf["gene_a"].to_list(),
        odf["gene_uid_b"].to_list(),
        odf["species_b"].to_list(),
        odf["gene_b"].to_list(),
        odf["n_methods"].to_list(),
        odf["identity"].to_list(),
    ):
        nm_i = int(nm or 0)
        id_f = float(ident or 0.0)
        ia = uid_to_gi.get(ua) if sa in SP_TO_ID else None
        ib = uid_to_gi.get(ub) if sb in SP_TO_ID else None
        if ia is not None and ib is not None:
            if base_gs[ib] > eff_splits[ia]:
                eff_splits[ia] = base_gs[ib]
            if base_gs[ia] > eff_splits[ib]:
                eff_splits[ib] = base_gs[ia]
            if sa != sb:
                slb_best_tmp.setdefault((ia, sb), []).append((nm_i, id_f, ib))
                slb_best_tmp.setdefault((ib, sa), []).append((nm_i, id_f, ia))
        elif ia is not None and sb not in SP_TO_ID:
            ext_best_tmp.setdefault((ub, sa), []).append((nm_i, id_f, ia))
            if gb:
                ext_best_tmp.setdefault((f"{sb}:{gb}", sa), []).append((nm_i, id_f, ia))
        elif ib is not None and sa not in SP_TO_ID:
            ext_best_tmp.setdefault((ua, sb), []).append((nm_i, id_f, ib))
            if ga:
                ext_best_tmp.setdefault((f"{sa}:{ga}", sb), []).append((nm_i, id_f, ib))

    slb_orth_map: dict[tuple[int, str], list[int]] = {}
    for k, cand in slb_best_tmp.items():
        cand.sort(key=lambda x: (-x[0], -x[1], x[2]))
        uniq_t: list[int] = []
        for _, _, tgi in cand:
            if tgi not in uniq_t:
                uniq_t.append(tgi)
                if len(uniq_t) == 2:
                    break
        slb_orth_map[k] = uniq_t

    ext_uid_to_slb: dict[tuple[str, str], list[int]] = {}
    for k, cand in ext_best_tmp.items():
        cand.sort(key=lambda x: (-x[0], -x[1], x[2]))
        uniq_t = []
        for _, _, tgi in cand:
            if tgi not in uniq_t:
                uniq_t.append(tgi)
                if len(uniq_t) == 2:
                    break
        ext_uid_to_slb[k] = uniq_t

    # Compact homology-family fallback for unmapped external species genes (e.g. ecol/mtub/spne -> bsub)
    fam_by_sp: dict[tuple[str, str], list[int]] = {}
    for fam, members in fam_slb_members.items():
        by_s: dict[str, set[int]] = {}
        for mgi in members:
            by_s.setdefault(gene_keys[mgi][0], set()).add(mgi)
        for sp_t, sset in by_s.items():
            if len(sset) <= 2:
                fam_by_sp[(fam, sp_t)] = sorted(sset)
    for uid, fam in uid_to_fam.items():
        sp_src = uid.split(":", 1)[0]
        if sp_src not in SP_TO_ID:
            for sp_t in ("bsub", "human", "scer", "dmel", "mmus"):
                if (uid, sp_t) not in ext_uid_to_slb and (fam, sp_t) in fam_by_sp:
                    ext_uid_to_slb[(uid, sp_t)] = fam_by_sp[(fam, sp_t)]

    # 3. Orthogroup (eggNOG / COG / KOG / Y1000) & AFDB fold mappings across all 7 SLB species
    og_to_sp_sets: dict[str, dict[str, set[int]]] = {}
    og_path = DATA_DIR / "features" / "ortho_groups.parquet"
    if og_path.exists():
        og_df = pl.read_parquet(og_path, columns=["species", "gene_id", "term"])
        for sp, gid, term in zip(og_df["species"].to_list(), og_df["gene_id"].to_list(), og_df["term"].to_list()):
            if sp in SP_TO_ID and term and term.startswith("eggnog:"):
                gi = key_to_i.get((sp, gid))
                if gi is not None:
                    og_id = term.rsplit(":", 1)[-1]
                    og_to_sp_sets.setdefault(og_id, {}).setdefault(sp, set()).add(gi)

    p_bsub_m = EVOATLAS_DIR / "macro" / "prok_bsub_bacteria" / "genes.parquet"
    if p_bsub_m.exists():
        _assert_zero_sl_evoatlas_source(p_bsub_m)
        bdf_m = pl.read_parquet(p_bsub_m, columns=["gene", "og"])
        for g, og_id in zip(bdf_m["gene"].to_list(), bdf_m["og"].to_list()):
            gi = sp_sym_to_gi.get(("bsub", str(g or "")))
            if gi is not None and og_id:
                og_to_sp_sets.setdefault(str(og_id), {}).setdefault("bsub", set()).add(gi)

    p_y1000_og = EVOATLAS_DIR / "pan_tree" / "y1000_gene_to_og"
    if p_y1000_og.exists():
        _assert_zero_sl_evoatlas_source(p_y1000_og)
        yog_df = (
            pl.scan_parquet(sorted(p_y1000_og.glob("*.parquet")))
            .filter(pl.col("species") == "saccharomyces_cerevisiae.sgd")
            .select(["og_id", "gene_id"])
            .collect()
        )
        for og_id, gid in zip(yog_df["og_id"].to_list(), yog_df["gene_id"].to_list()):
            gi = sp_sym_to_gi.get(("scer", str(gid or "")))
            if gi is not None and og_id:
                og_to_sp_sets.setdefault(str(og_id), {}).setdefault("scer", set()).add(gi)
                for spom_gi in slb_orth_map.get((gi, "spom"), ()):
                    og_to_sp_sets.setdefault(str(og_id), {}).setdefault("spom", set()).add(spom_gi)

    og_to_sp_gis: dict[str, dict[str, list[int]]] = {
        og_id: {sp: sorted(gs) for sp, gs in sp_d.items()}
        for og_id, sp_d in og_to_sp_sets.items()
    }

    # Prokaryotic locus/gene/COG -> bsub (& conserved OG) lookup for 62-organism RB-TnSeq & prok embeddings
    prok_gene_to_og: dict[str, str] = {}
    p_cog = EVOATLAS_DIR / "pan_tree" / "cog2024_gene_to_og.parquet"
    if p_cog.exists():
        _assert_zero_sl_evoatlas_source(p_cog)
        cdf = pl.read_parquet(p_cog, columns=["gene_id", "cog_id"])
        for gid, cid_s in zip(cdf["gene_id"].to_list(), cdf["cog_id"].to_list()):
            if gid and cid_s:
                prok_gene_to_og[gid] = cid_s

    p_prok_emb = EVOATLAS_DIR / "unified" / "embeddings" / "prok_gene_embeddings.parquet"
    if p_prok_emb.exists():
        _assert_zero_sl_evoatlas_source(p_prok_emb)
        pe_df = pl.read_parquet(p_prok_emb, columns=["gene_uid", "locus_tag", "symbol", "macro_og"])
        for uid_p, loc_p, sym_p, mog in zip(
            pe_df["gene_uid"].to_list(),
            pe_df["locus_tag"].to_list(),
            pe_df["symbol"].to_list(),
            pe_df["macro_og"].to_list(),
        ):
            if mog:
                if uid_p:
                    prok_gene_to_og[uid_p] = mog
                if loc_p:
                    prok_gene_to_og.setdefault(loc_p, mog)
                if sym_p and len(sym_p) >= 3:
                    prok_gene_to_og.setdefault(f"sym:{sym_p}", mog)

    # 4. Paralog & 2R/post-WGD ohnolog gene scalars + exact pair tables
    ohnolog_level_arr = np.zeros(n_genes, dtype=np.float32)
    max_para_id_arr = np.zeros(n_genes, dtype=np.float32)
    min_dup_age_arr = np.zeros(n_genes, dtype=np.float32)
    dup_age_cov = np.zeros(n_genes, dtype=np.float32)

    p_para_oh = EVOATLAS_DIR / "spine" / "paralogs_ohnologs.parquet"
    _assert_zero_sl_evoatlas_source(p_para_oh)
    podf = pl.read_parquet(
        p_para_oh,
        columns=["species", "gene_uid_a", "gene_uid_b", "identity_min", "dup_age_mya", "wgd_pair", "ohnolog_level"],
    )
    wgd_ga, wgd_gb, wgd_fl, wgd_cp = [], [], [], []
    for sp, ua, ub, idm, age_m, wgd_p, oh_l in zip(
        podf["species"].to_list(),
        podf["gene_uid_a"].to_list(),
        podf["gene_uid_b"].to_list(),
        podf["identity_min"].to_list(),
        podf["dup_age_mya"].to_list(),
        podf["wgd_pair"].to_list(),
        podf["ohnolog_level"].to_list(),
    ):
        if sp not in SP_TO_ID:
            continue
        ia, ib = uid_to_gi.get(ua), uid_to_gi.get(ub)
        if ia is None or ib is None or ia == ib:
            continue
        id_v = float(idm) if (idm is not None and math.isfinite(idm)) else 0.0
        oh_v = float(oh_l) / 2.0 if (oh_l is not None and oh_l > 0) else 0.0
        w_f = 1.0 if (wgd_p is not None and int(wgd_p) > 0) else 0.0
        if w_f > 0.0:
            is_ohnolog[ia] = 1.0
            is_ohnolog[ib] = 1.0
        if oh_v > ohnolog_level_arr[ia]:
            ohnolog_level_arr[ia] = oh_v
        if oh_v > ohnolog_level_arr[ib]:
            ohnolog_level_arr[ib] = oh_v
        if id_v > max_para_id_arr[ia]:
            max_para_id_arr[ia] = id_v
        if id_v > max_para_id_arr[ib]:
            max_para_id_arr[ib] = id_v
        if age_m is not None and math.isfinite(age_m) and age_m > 0:
            la_age = math.log1p(float(age_m))
            min_dup_age_arr[ia] = min(min_dup_age_arr[ia], la_age) if dup_age_cov[ia] > 0.5 else la_age
            min_dup_age_arr[ib] = min(min_dup_age_arr[ib], la_age) if dup_age_cov[ib] > 0.5 else la_age
            dup_age_cov[ia] = 1.0
            dup_age_cov[ib] = 1.0
        coup = 0.5 * (max(w_f, oh_v) + id_v)
        if w_f > 0.0 or coup > 0.05:
            wgd_ga.append(ia)
            wgd_gb.append(ib)
            wgd_fl.append(w_f)
            wgd_cp.append(coup)

    p_scer_wgd = EVOATLAS_DIR / "macro" / "wgd_scer_postwgd" / "pair_coevolution.parquet"
    if p_scer_wgd.exists():
        _assert_zero_sl_evoatlas_source(p_scer_wgd)
        sw_df = pl.read_parquet(p_scer_wgd, columns=["gene_a", "gene_b"])
        for ga, gb in zip(sw_df["gene_a"].to_list(), sw_df["gene_b"].to_list()):
            ia, ib = sp_sym_to_gi.get(("scer", str(ga or ""))), sp_sym_to_gi.get(("scer", str(gb or "")))
            if ia is not None and ib is not None and ia != ib:
                is_ohnolog[ia] = 1.0
                is_ohnolog[ib] = 1.0
                ohnolog_level_arr[ia] = max(ohnolog_level_arr[ia], 1.0)
                ohnolog_level_arr[ib] = max(ohnolog_level_arr[ib], 1.0)
                wgd_ga.append(ia)
                wgd_gb.append(ib)
                wgd_fl.append(1.0)
                wgd_cp.append(0.85)

    # 5. Pan-life AFDB fold evolutionary scalars (zero pre-baked genome-wide fold embeddings)
    afdb_scalars = np.zeros((n_genes, 3), dtype=np.float32)
    afdb_cov = np.zeros(n_genes, dtype=np.float32)
    afdb_rep_to_og: dict[str, str] = {}

    p_afdb_g = EVOATLAS_DIR / "macro" / "fold_afdb_pan_life_evolution" / "genes.parquet"
    _assert_zero_sl_evoatlas_source(p_afdb_g)
    afg_df = pl.read_parquet(
        p_afdb_g,
        columns=["rep_id", "dominant_og", "n_species_total", "loss_rate_per_atrisk", "top_trait_t_phylo"],
    )
    for rep_id, dom_og, n_sp_t, lr_ar, top_t in zip(
        afg_df["rep_id"].to_list(),
        afg_df["dominant_og"].to_list(),
        afg_df["n_species_total"].to_list(),
        afg_df["loss_rate_per_atrisk"].to_list(),
        afg_df["top_trait_t_phylo"].to_list(),
    ):
        if rep_id and dom_og:
            afdb_rep_to_og[rep_id] = dom_og
            sp_d = og_to_sp_gis.get(dom_og)
            if sp_d:
                v0 = math.log1p(max(0.0, float(lr_ar or 0.0))) if (lr_ar is not None and math.isfinite(lr_ar)) else 0.0
                v1 = math.log1p(max(0, int(n_sp_t or 0)))
                v2 = min(15.0, abs(float(top_t))) if (top_t is not None and math.isfinite(top_t)) else 0.0
                for gis in sp_d.values():
                    if len(gis) <= 8:
                        for gi in gis:
                            afdb_scalars[gi, 0] += v0
                            afdb_scalars[gi, 1] += v1
                            afdb_scalars[gi, 2] = max(afdb_scalars[gi, 2], v2)
                            afdb_cov[gi] += 1.0

    p_dark_x = EVOATLAS_DIR / "macro" / "fold_dark_og_crosslink" / "genes.parquet"
    if p_dark_x.exists():
        _assert_zero_sl_evoatlas_source(p_dark_x)
        dxf = pl.read_parquet(p_dark_x, columns=["og_id", "afdb_rep_id"])
        for og_id, rep_id in zip(dxf["og_id"].to_list(), dxf["afdb_rep_id"].to_list()):
            if rep_id and og_id and rep_id not in afdb_rep_to_og and og_id in og_to_sp_gis:
                afdb_rep_to_og[rep_id] = og_id

    m_af = afdb_cov > 0.5
    afdb_scalars[m_af, :2] /= afdb_cov[m_af, None]
    afdb_cov = m_af.astype(np.float32)

    # 6. Universal multi-timescale purifying selection, clade Dollo loss, population LOF, and biophysical ddG
    log_omega_raw = np.zeros(n_genes, dtype=np.float32)
    omega_cov = np.zeros(n_genes, dtype=np.float32)
    clade_loss_raw = np.zeros(n_genes, dtype=np.float32)
    clade_loss_cov = np.zeros(n_genes, dtype=np.float32)
    pop_lof_raw = np.zeros(n_genes, dtype=np.float32)
    pop_lof_cov = np.zeros(n_genes, dtype=np.float32)
    ddg_stab_raw = np.zeros(n_genes, dtype=np.float32)
    ddg_cov = np.zeros(n_genes, dtype=np.float32)

    p_tm_g = EVOATLAS_DIR / "macro" / "toga2_mammals" / "genes.parquet"
    _assert_zero_sl_evoatlas_source(p_tm_g)
    tm_df = pl.read_parquet(p_tm_g, columns=["symbol", "n_onset_losses", "n_atrisk_branches", "baseline_omega"])
    for sym, n_ol, n_ar, om in zip(
        tm_df["symbol"].to_list(), tm_df["n_onset_losses"].to_list(),
        tm_df["n_atrisk_branches"].to_list(), tm_df["baseline_omega"].to_list(),
    ):
        gi = sp_sym_to_gi.get(("human", str(sym or "")))
        if gi is None:
            continue
        targets = [gi, *slb_orth_map.get((gi, "mmus"), ())]
        if om is not None and math.isfinite(om) and om > 0:
            lw = math.log(max(float(om), 1e-4))
            for tgi in targets:
                log_omega_raw[tgi] = lw
                omega_cov[tgi] = 1.0
        if n_ol is not None and n_ar is not None and n_ar > 0:
            lr = math.log1p(100.0 * float(n_ol) / float(n_ar))
            for tgi in targets:
                clade_loss_raw[tgi] = lr
                clade_loss_cov[tgi] = 1.0

    p_y1_g = EVOATLAS_DIR / "macro" / "y1000_yeasts" / "genes.parquet"
    _assert_zero_sl_evoatlas_source(p_y1_g)
    y1_df = pl.read_parquet(p_y1_g, columns=["orf_id", "symbol", "n_onset_losses", "n_atrisk_branches"])
    for orf, sym, n_ol, n_ar in zip(
        y1_df["orf_id"].to_list(), y1_df["symbol"].to_list(),
        y1_df["n_onset_losses"].to_list(), y1_df["n_atrisk_branches"].to_list(),
    ):
        gi = sp_sym_to_gi.get(("scer", str(orf or ""))) or sp_sym_to_gi.get(("scer", str(sym or "")))
        if gi is not None and n_ol is not None and n_ar is not None and n_ar > 0:
            lr = math.log1p(100.0 * float(n_ol) / float(n_ar))
            for tgi in (gi, *slb_orth_map.get((gi, "spom"), ())):
                clade_loss_raw[tgi] = lr
                clade_loss_cov[tgi] = 1.0

    for d_rel, sp_c in (
        ("prok_bsub_bacteria", "bsub"),
        ("odb_cele_nematoda", "cele"),
        ("odb_dmel_metazoa", "dmel"),
    ):
        p_cg = EVOATLAS_DIR / "macro" / d_rel / "genes.parquet"
        if p_cg.exists():
            _assert_zero_sl_evoatlas_source(p_cg)
            cdf = pl.read_parquet(p_cg, columns=["gene", "n_onset_losses", "n_atrisk_branches"])
            for g, n_ol, n_ar in zip(cdf["gene"].to_list(), cdf["n_onset_losses"].to_list(), cdf["n_atrisk_branches"].to_list()):
                gi = sp_sym_to_gi.get((sp_c, str(g or "")))
                if gi is not None and n_ol is not None and n_ar is not None and n_ar > 0:
                    clade_loss_raw[gi] = math.log1p(100.0 * float(n_ol) / float(n_ar))
                    clade_loss_cov[gi] = 1.0

    # Species-specific EvoAtlas constraint & multi-timescale matrix (16d) + universal omega / pop_lof / ddG
    evoatlas_spec_raw = np.zeros((n_genes, 16), dtype=np.float32)
    evoatlas_spec_cov = np.zeros((n_genes, 16), dtype=np.float32)

    def _set_spec(gi: int, col: int, val: float | None) -> None:
        if val is not None and math.isfinite(val):
            evoatlas_spec_raw[gi, col] = float(val)
            evoatlas_spec_cov[gi, col] = 1.0

    # Human gnomAD v4.1
    p_gno4 = EVOATLAS_DIR / "popgen" / "human_gnomad_v4_1" / "genes.parquet"
    _assert_zero_sl_evoatlas_source(p_gno4)
    g4_df = (
        pl.scan_parquet(p_gno4)
        .sort(["is_mane_select", "is_canonical"], descending=True)
        .unique(subset=["symbol"], keep="first")
        .select(["symbol", "loeuf", "mis_z", "pli", "lof_oe"])
        .collect()
    )
    for sym, loeuf, misz, pli, lof_oe in zip(
        g4_df["symbol"].to_list(), g4_df["loeuf"].to_list(),
        g4_df["mis_z"].to_list(), g4_df["pli"].to_list(), g4_df["lof_oe"].to_list(),
    ):
        gi = sp_sym_to_gi.get(("human", str(sym or "")))
        if gi is not None:
            _set_spec(gi, 0, loeuf)
            _set_spec(gi, 1, misz)
            _set_spec(gi, 2, pli)
            if lof_oe is not None and math.isfinite(lof_oe):
                lv = math.log1p(max(0.0, float(lof_oe)))
                pop_lof_raw[gi] = lv
                pop_lof_cov[gi] = 1.0
                for mgi in slb_orth_map.get((gi, "mmus"), ()):
                    if pop_lof_cov[mgi] < 0.5:
                        pop_lof_raw[mgi] = lv
                        pop_lof_cov[mgi] = 1.0

    # Human GeneBayes s_het, AlphaMissense, RMC
    p_hsc = EVOATLAS_DIR / "popgen" / "ext_human_selection_constraint" / "genes.parquet"
    _assert_zero_sl_evoatlas_source(p_hsc)
    hsc_df = pl.read_parquet(
        p_hsc, columns=["symbol", "shet_post_mean", "am_mean_pathogenicity", "min_rmc_mis_oe"]
    )
    shet_raw = np.zeros(n_genes, dtype=np.float32)
    shet_cov = np.zeros(n_genes, dtype=np.float32)
    for sym, shet, am_p, rmc_oe in zip(
        hsc_df["symbol"].to_list(), hsc_df["shet_post_mean"].to_list(),
        hsc_df["am_mean_pathogenicity"].to_list(), hsc_df["min_rmc_mis_oe"].to_list(),
    ):
        gi = sp_sym_to_gi.get(("human", str(sym or "")))
        if gi is not None:
            if shet is not None and math.isfinite(shet) and shet >= 0:
                ls = math.log10(float(shet) + 1e-5)
                _set_spec(gi, 3, ls)
                shet_raw[gi] = ls
                shet_cov[gi] = 1.0
            _set_spec(gi, 4, am_p)
            _set_spec(gi, 5, rmc_oe)

    # Primate/Mammal PhyloP-447 (shared mammalian conservation lifted to mouse orthologs)
    p_pp4 = EVOATLAS_DIR / "macro" / "ext_primate_mammal_phylop447" / "genes.parquet"
    if p_pp4.exists():
        _assert_zero_sl_evoatlas_source(p_pp4)
        pp_df = pl.read_parquet(p_pp4, columns=["symbol", "phylop447_codon12_mean"])
        for sym, v in zip(pp_df["symbol"].to_list(), pp_df["phylop447_codon12_mean"].to_list()):
            gi = sp_sym_to_gi.get(("human", str(sym or "")))
            if gi is not None:
                _set_spec(gi, 6, v)
                for mgi in slb_orth_map.get((gi, "mmus"), ()):
                    _set_spec(mgi, 6, v)

    # Human 310-Myr site multiscale aggregation (mammal vs sauropsid log2 omega + site stability/DMS)
    p_hsm = EVOATLAS_DIR / "unified" / "views" / "human_site_multiscale.parquet"
    mvs_raw = np.zeros(n_genes, dtype=np.float32)
    mvs_cov = np.zeros(n_genes, dtype=np.float32)
    if p_hsm.exists():
        _assert_zero_sl_evoatlas_source(p_hsm, ("mam_vs_sauropsid_log2_omega", "amniote_omega_min", "domainome_mean_stability"))
        hsm_agg = (
            pl.scan_parquet(p_hsm)
            .group_by("symbol")
            .agg([
                pl.col("mam_vs_sauropsid_log2_omega").mean().alias("mvs_mean"),
                pl.col("mam_vs_sauropsid_log2_omega").abs().quantile(0.90).alias("mvs_aq90"),
                pl.col("amniote_omega_min").mean().alias("om_min"),
                pl.col("domainome_mean_stability").mean().alias("dom_stab"),
                pl.col("ddpca_folding_ddg").mean().alias("ddpca_ddg"),
                pl.col("proteingym_mean_score").mean().alias("pg_score"),
            ])
            .collect()
        )
        for sym, mv_m, mv_q, om_m, dst, ddg_v, pg_s in zip(
            hsm_agg["symbol"].to_list(), hsm_agg["mvs_mean"].to_list(),
            hsm_agg["mvs_aq90"].to_list(), hsm_agg["om_min"].to_list(),
            hsm_agg["dom_stab"].to_list(), hsm_agg["ddpca_ddg"].to_list(), hsm_agg["pg_score"].to_list(),
        ):
            gi = sp_sym_to_gi.get(("human", str(sym or "")))
            if gi is not None:
                om_log = math.log(max(float(om_m), 1e-4)) if (om_m is not None and math.isfinite(om_m) and om_m > 0) else None
                stab_v = dst if (dst is not None and math.isfinite(dst)) else (-float(ddg_v) if (ddg_v is not None and math.isfinite(ddg_v)) else None)
                for tgi in (gi, *slb_orth_map.get((gi, "mmus"), ())):
                    _set_spec(tgi, 7, mv_m)
                    _set_spec(tgi, 8, mv_q)
                    _set_spec(tgi, 9, om_log)
                    if stab_v is not None:
                        _set_spec(tgi, 14, stab_v)
                    _set_spec(tgi, 15, pg_s)
                if mv_m is not None and math.isfinite(mv_m):
                    mvs_raw[gi] = float(mv_m)
                    mvs_cov[gi] = 1.0
                if stab_v is not None:
                    ddg_stab_raw[gi] = float(stab_v)
                    ddg_cov[gi] = 1.0

    # Domainome & MaveDB & ProteinGym supplements
    p_dom_h = EVOATLAS_DIR / "experimental_evo" / "ext_ddg_domainome_human" / "domains.parquet"
    if p_dom_h.exists():
        _assert_zero_sl_evoatlas_source(p_dom_h)
        ddf = pl.read_parquet(p_dom_h, columns=["hgnc_symbol", "median_missense_stability"]).group_by("hgnc_symbol").agg(
            pl.col("median_missense_stability").mean().alias("st")
        )
        for sym, st_v in zip(ddf["hgnc_symbol"].to_list(), ddf["st"].to_list()):
            gi = sp_sym_to_gi.get(("human", str(sym or "")))
            if gi is not None and st_v is not None and math.isfinite(st_v):
                _set_spec(gi, 14, st_v)
                ddg_stab_raw[gi] = float(st_v)
                ddg_cov[gi] = 1.0
                for t_sp in ("mmus", "scer", "spom", "cele", "dmel", "bsub"):
                    for tgi in slb_orth_map.get((gi, t_sp), ()):
                        if ddg_cov[tgi] < 0.5:
                            ddg_stab_raw[tgi] = float(st_v)
                            ddg_cov[tgi] = 1.0

    # Normal-tissue aging vs cancer somatic selection + ClinVar regime
    nvc_raw = np.zeros(n_genes, dtype=np.float32)
    nvc_cov = np.zeros(n_genes, dtype=np.float32)
    p_nta = EVOATLAS_DIR / "somatic" / "normal_tissue_aging_atlas" / "genes.parquet"
    if p_nta.exists():
        _assert_zero_sl_evoatlas_source(p_nta)
        nt_df = pl.read_parquet(p_nta, columns=["gene", "max_log_dnds_trunc", "max_delta_normal_vs_cancer", "tcga_log_dnds_dmg"])
        for g, m_tr, d_nc, t_dm in zip(
            nt_df["gene"].to_list(), nt_df["max_log_dnds_trunc"].to_list(),
            nt_df["max_delta_normal_vs_cancer"].to_list(), nt_df["tcga_log_dnds_dmg"].to_list(),
        ):
            gi = sp_sym_to_gi.get(("human", str(g or "")))
            if gi is not None:
                _set_spec(gi, 10, m_tr)
                _set_spec(gi, 11, d_nc)
                _set_spec(gi, 12, t_dm)
                if d_nc is not None and math.isfinite(d_nc):
                    nvc_raw[gi] = float(d_nc)
                    nvc_cov[gi] = 1.0

    p_cv = EVOATLAS_DIR / "popgen" / "ext_human_clinvar_selection" / "genes.parquet"
    if p_cv.exists():
        _assert_zero_sl_evoatlas_source(p_cv)
        cv_df = pl.read_parquet(p_cv, columns=["symbol", "mis_vs_lof_path_log_or_1s"])
        for sym, v in zip(cv_df["symbol"].to_list(), cv_df["mis_vs_lof_path_log_or_1s"].to_list()):
            gi = sp_sym_to_gi.get(("human", str(sym or "")))
            if gi is not None:
                _set_spec(gi, 13, v)

    # Yeast 1011 isolates selection (scer -> spom)
    p_s1011 = EVOATLAS_DIR / "popgen" / "ext_scer_1011_selection" / "genes.parquet"
    if p_s1011.exists():
        _assert_zero_sl_evoatlas_source(p_s1011)
        s1_df = pl.read_parquet(
            p_s1011,
            columns=["orf_id", "presence_freq", "dosage_constraint_score", "dnds_yn00_median", "lof_carrier_freq_1011", "cnv_del_freq", "cnv_amp_freq"],
        )
        for orf, pf_v, dc_v, yn_v, lf_v, cd_v, ca_v in zip(
            s1_df["orf_id"].to_list(), s1_df["presence_freq"].to_list(),
            s1_df["dosage_constraint_score"].to_list(), s1_df["dnds_yn00_median"].to_list(),
            s1_df["lof_carrier_freq_1011"].to_list(), s1_df["cnv_del_freq"].to_list(), s1_df["cnv_amp_freq"].to_list(),
        ):
            gi = sp_sym_to_gi.get(("scer", str(orf or "")))
            if gi is not None:
                _set_spec(gi, 0, pf_v)
                _set_spec(gi, 1, dc_v)
                _set_spec(gi, 2, yn_v)
                _set_spec(gi, 3, lf_v)
                _set_spec(gi, 4, cd_v)
                _set_spec(gi, 5, ca_v)
                if yn_v is not None and math.isfinite(yn_v) and yn_v > 0:
                    lw = math.log(max(float(yn_v), 1e-4))
                    log_omega_raw[gi] = lw
                    omega_cov[gi] = 1.0
                    for sgi in slb_orth_map.get((gi, "spom"), ()):
                        log_omega_raw[sgi] = lw
                        omega_cov[sgi] = 1.0
                if lf_v is not None and math.isfinite(lf_v):
                    pop_lof_raw[gi] = math.log1p(10.0 * max(0.0, float(lf_v)))
                    pop_lof_cov[gi] = 1.0

    # Spom & Cele & Dmel popgen LOF / MKT
    for p_rel, sp_c, gcol, lcol in (
        ("spom_jeffares2015", "spom", "gene", "lof_carrier_freq"),
        ("cele_cendr", "cele", "gene", "lof_carrier_freq"),
        ("ext_dmel_dgrp2", "dmel", "gene_id", "lof_carrier_freq"),
    ):
        pp = EVOATLAS_DIR / "popgen" / p_rel / "genes.parquet"
        if pp.exists():
            _assert_zero_sl_evoatlas_source(pp)
            pdf = pl.read_parquet(pp, columns=[gcol, lcol])
            for g, lv in zip(pdf[gcol].to_list(), pdf[lcol].to_list()):
                gi = sp_sym_to_gi.get((sp_c, str(g or "")))
                if gi is not None and lv is not None and math.isfinite(lv):
                    pop_lof_raw[gi] = math.log1p(10.0 * max(0.0, float(lv)))
                    pop_lof_cov[gi] = 1.0
                    _set_spec(gi, 0, lv)

    p_dmkt = EVOATLAS_DIR / "popgen" / "ext_dmel_popfly_mkt" / "genes.parquet"
    if p_dmkt.exists():
        _assert_zero_sl_evoatlas_source(p_dmkt)
        dmdf = pl.read_parquet(
            p_dmkt, columns=["gene_id", "pn_ps_median", "dn_ds_median", "alpha_fww_median", "dos_median", "daf_skew_0v4_median"]
        )
        for gid, pnps, dnds, afww, dos_m, dsk in zip(
            dmdf["gene_id"].to_list(), dmdf["pn_ps_median"].to_list(), dmdf["dn_ds_median"].to_list(),
            dmdf["alpha_fww_median"].to_list(), dmdf["dos_median"].to_list(), dmdf["daf_skew_0v4_median"].to_list(),
        ):
            gi = sp_sym_to_gi.get(("dmel", str(gid or "")))
            if gi is not None:
                _set_spec(gi, 1, pnps)
                _set_spec(gi, 2, dnds)
                _set_spec(gi, 3, afww)
                _set_spec(gi, 4, dos_m)
                _set_spec(gi, 5, dsk)
                if dnds is not None and math.isfinite(dnds) and dnds > 0:
                    log_omega_raw[gi] = math.log(max(float(dnds), 1e-4))
                    omega_cov[gi] = 1.0

    # Prokaryote selection (ecol 10k pangenome + mtub GenomegaMap + ALE parallelism -> bsub)
    p_ec10 = EVOATLAS_DIR / "popgen" / "ext_ecol_10k_pangenome_selection" / "genes.parquet"
    if p_ec10.exists():
        _assert_zero_sl_evoatlas_source(p_ec10)
        ecdf = pl.read_parquet(p_ec10, columns=["k12_locus_tag", "global_freq", "lineage_fst_pav"]).filter(pl.col("k12_locus_tag").is_not_null())
        for loc, gf, fst in zip(ecdf["k12_locus_tag"].to_list(), ecdf["global_freq"].to_list(), ecdf["lineage_fst_pav"].to_list()):
            b_gis = ext_uid_to_slb.get((f"ecol:{loc}", "bsub"), [])
            if not b_gis and loc in prok_gene_to_og:
                b_gis = og_to_sp_gis.get(prok_gene_to_og[loc], {}).get("bsub", [])[:2]
            for bgi in b_gis:
                _set_spec(bgi, 0, gf)
                _set_spec(bgi, 1, fst)
                if gf is not None and math.isfinite(gf):
                    pop_lof_raw[bgi] = 1.0 - float(np.clip(gf, 0.0, 1.0))
                    pop_lof_cov[bgi] = 1.0

    p_mt10 = EVOATLAS_DIR / "popgen" / "ext_mtub_genomegamap_10k" / "genes.parquet"
    if p_mt10.exists():
        _assert_zero_sl_evoatlas_source(p_mt10)
        mtdf = pl.read_parquet(p_mt10, columns=["gene_id", "symbol", "omega_median", "frac_codons_omega_lt02", "pi_n_pi_s"])
        for gid, sym, omm, fc02, pnp in zip(
            mtdf["gene_id"].to_list(), mtdf["symbol"].to_list(),
            mtdf["omega_median"].to_list(), mtdf["frac_codons_omega_lt02"].to_list(), mtdf["pi_n_pi_s"].to_list(),
        ):
            b_gis = ext_uid_to_slb.get((f"mtub:{gid}", "bsub"), [])
            if not b_gis and sym:
                bgi0 = sp_sym_to_gi.get(("bsub", sym))
                if bgi0 is not None:
                    b_gis = [bgi0]
            for bgi in b_gis:
                _set_spec(bgi, 2, omm)
                _set_spec(bgi, 3, fc02)
                _set_spec(bgi, 4, pnp)
                if omm is not None and math.isfinite(omm) and omm > 0:
                    log_omega_raw[bgi] = math.log(max(float(omm), 1e-4))
                    omega_cov[bgi] = 1.0

    p_ale = EVOATLAS_DIR / "experimental_evo" / "ale_verified_atlas" / "gene_parallelism.parquet"
    if p_ale.exists():
        _assert_zero_sl_evoatlas_source(p_ale)
        aldf = pl.read_parquet(p_ale, columns=["proteome_key", "gene_canonical", "n_independent_line_events", "gof_vs_lof_log2"])
        for pk, gcan, n_ev, gvl in zip(
            aldf["proteome_key"].to_list(), aldf["gene_canonical"].to_list(),
            aldf["n_independent_line_events"].to_list(), aldf["gof_vs_lof_log2"].to_list(),
        ):
            if not gcan:
                continue
            sp_t = "scer" if "yeast" in str(pk) or "cerev" in str(pk) else "bsub"
            gi = sp_sym_to_gi.get((sp_t, gcan))
            if gi is not None:
                _set_spec(gi, 6, math.log1p(max(0, int(n_ev or 0))))
                _set_spec(gi, 7, gvl)

    # Standardize universal 12d + species 16d strictly on fit_mask = (gene_splits == 0)
    log_omega_z = _std_by_species_on_fit(log_omega_raw, omega_cov, species_ids, fit_mask)
    clade_loss_z = _std_by_species_on_fit(clade_loss_raw, clade_loss_cov, species_ids, fit_mask)
    pop_lof_z = _std_by_species_on_fit(pop_lof_raw, pop_lof_cov, species_ids, fit_mask)
    dup_age_z = _std_by_species_on_fit(min_dup_age_arr, dup_age_cov, species_ids, fit_mask)
    pfam_z = _std_by_species_on_fit(paralog_fam_log, paralog_fam_cov, species_ids, fit_mask)
    afdb_z = _std_by_species_on_fit(afdb_scalars, afdb_cov, species_ids, fit_mask)
    ddg_z = _std_by_species_on_fit(ddg_stab_raw, ddg_cov, species_ids, fit_mask)

    evoatlas_univ_12 = np.column_stack([
        log_omega_z,
        clade_loss_z,
        pop_lof_z,
        is_ohnolog,
        ohnolog_level_arr,
        max_para_id_arr,
        dup_age_z,
        pfam_z,
        afdb_z[:, 0],
        afdb_z[:, 1],
        afdb_z[:, 2],
        ddg_z,
    ]).astype(np.float32)
    evoatlas_univ_cov_4 = np.column_stack([omega_cov, pop_lof_cov, afdb_cov, ddg_cov]).astype(np.float32)

    evoatlas_spec_16 = np.zeros((n_genes, 16), dtype=np.float32)
    for col_i in range(16):
        evoatlas_spec_16[:, col_i] = _std_by_species_on_fit(
            evoatlas_spec_raw[:, col_i], evoatlas_spec_cov[:, col_i], species_ids, fit_mask
        )

    shet_z = _std_by_species_on_fit(shet_raw, shet_cov, species_ids, fit_mask)
    mvs_z = _std_by_species_on_fit(mvs_raw, mvs_cov, species_ids, fit_mask)
    nvc_comb_z = 0.6 * _std_by_species_on_fit(nvc_raw, nvc_cov, species_ids, fit_mask) + 0.4 * ddg_z

    # bsub multi-condition cofitness unit profiles strictly standardized on `fit_mask`:
    # (1) Koo 2017 38 conditions; (2) 62-organism raw RB-TnSeq fitness profiles projected onto bsub
    bsub_cofit1_mat = np.zeros((0, 1), dtype=np.float16)
    bsub_cofit1_gids = np.zeros(0, dtype=np.int32)
    p_koo = EVOATLAS_DIR / "perturbation" / "ext_prok_essentiality_compendium" / "bsub_koo2017_cond_fitness.parquet"
    if p_koo.exists():
        _assert_zero_sl_evoatlas_source(p_koo)
        kdf = pl.read_parquet(p_koo, columns=["locus_tag", "condition", "relative_fitness"])
        piv = kdf.pivot(on="condition", index="locus_tag", values="relative_fitness", aggregate_function="mean")
        cond_cols = [c for c in piv.columns if c != "locus_tag"]
        locs = piv["locus_tag"].to_list()
        mat_k = piv.select(cond_cols).to_numpy().astype(np.float32).T  # (n_cond, n_genes_k)
        keep_c, keep_g = [], []
        seen_bg: set[int] = set()
        for ci, lc in enumerate(locs):
            gi = sp_sym_to_gi.get(("bsub", str(lc or "")))
            if gi is not None and gi not in seen_bg:
                seen_bg.add(gi)
                keep_c.append(ci)
                keep_g.append(gi)
        if len(keep_g) >= 64:
            Xk = mat_k[:, keep_c]
            bsub_cofit1_gids = np.asarray(keep_g, dtype=np.int32)
            tr_c = np.flatnonzero(fit_mask[bsub_cofit1_gids])
            if len(tr_c) >= 16:
                Xk = Xk - np.nan_to_num(np.nanmean(Xk[:, tr_c], axis=1, keepdims=True), 0.0)
            c_mu = np.nanmean(Xk, axis=0, keepdims=True)
            Xk = np.where(np.isfinite(Xk), Xk - np.nan_to_num(c_mu, 0.0), 0.0).astype(np.float32)
            bsub_cofit1_mat = _l2_norm(Xk.T).astype(np.float16)

    bsub_cofit2_mat = np.zeros((0, 1), dtype=np.float16)
    bsub_cofit2_gids = np.zeros(0, dtype=np.int32)
    p_rbt_cf = EVOATLAS_DIR / "perturbation" / "ext_prok_rbtnseq_fitness_browser" / "genes.parquet"
    if p_rbt_cf.exists():
        _assert_zero_sl_evoatlas_source(p_rbt_cf)
        rdf = pl.read_parquet(p_rbt_cf, columns=["org_id", "locus_id", "sys_name", "gene_name", "mean_fit", "gene_uid"])
        orgs = sorted(rdf["org_id"].unique().to_list())
        org2r = {o: i for i, o in enumerate(orgs)}
        bsub_all_g = sorted({gi for (sp, _), gi in sp_sym_to_gi.items() if sp == "bsub"})
        bgi2c = {gi: i for i, gi in enumerate(bsub_all_g)}
        acc_cf = np.zeros((len(orgs), len(bsub_all_g)), dtype=np.float32)
        cnt_cf = np.zeros((len(orgs), len(bsub_all_g)), dtype=np.float32)
        for org, loc, sys_n, gn, mf, uid in zip(
            rdf["org_id"].to_list(), rdf["locus_id"].to_list(), rdf["sys_name"].to_list(),
            rdf["gene_name"].to_list(), rdf["mean_fit"].to_list(), rdf["gene_uid"].to_list(),
        ):
            if mf is None or not math.isfinite(mf):
                continue
            b_gis = ext_uid_to_slb.get((uid, "bsub"), [])
            if not b_gis and sys_n:
                b_gis = ext_uid_to_slb.get((f"ecol:{sys_n}", "bsub"), [])
            if not b_gis:
                og_k = prok_gene_to_og.get(uid) or prok_gene_to_og.get(loc or "") or (prok_gene_to_og.get(f"sym:{gn}") if gn else None)
                if og_k:
                    b_gis = og_to_sp_gis.get(og_k, {}).get("bsub", [])[:2]
            if not b_gis and gn:
                gi0 = sp_sym_to_gi.get(("bsub", gn))
                if gi0 is not None:
                    b_gis = [gi0]
            ri = org2r[org]
            for bgi in b_gis:
                ci = bgi2c.get(bgi)
                if ci is not None:
                    acc_cf[ri, ci] += float(mf)
                    cnt_cf[ri, ci] += 1.0
        cov_cols = np.flatnonzero((cnt_cf > 0).sum(axis=0) >= 4)
        if len(cov_cols) >= 64:
            Xr = np.where(cnt_cf[:, cov_cols] > 0, acc_cf[:, cov_cols] / np.maximum(cnt_cf[:, cov_cols], 1.0), np.nan)
            bsub_cofit2_gids = np.asarray([bsub_all_g[int(c)] for c in cov_cols], dtype=np.int32)
            tr_c2 = np.flatnonzero(fit_mask[bsub_cofit2_gids])
            if len(tr_c2) >= 16:
                Xr = Xr - np.nan_to_num(np.nanmean(Xr[:, tr_c2], axis=1, keepdims=True), 0.0)
            c_mu2 = np.nanmean(Xr, axis=0, keepdims=True)
            Xr = np.where(np.isfinite(Xr), Xr - np.nan_to_num(c_mu2, 0.0), 0.0).astype(np.float32)
            bsub_cofit2_mat = _l2_norm(Xr.T).astype(np.float16)

    # Helper Polars frames for fast Rust hash-join lifting of orthogroup & cross-species pair tables
    og_sp_dfs: dict[str, pl.DataFrame] = {}
    for sp in SPECIES_LIST:
        rows_og, rows_gi = [], []
        for og_id, sp_d in og_to_sp_gis.items():
            gis = sp_d.get(sp)
            if gis and len(gis) <= 3:
                for gi in gis:
                    rows_og.append(og_id)
                    rows_gi.append(gi)
        og_sp_dfs[sp] = pl.DataFrame({"og": rows_og, "gi": np.asarray(rows_gi, dtype=np.int32)})

    slb_lift_dfs: dict[tuple[str, str], pl.DataFrame] = {}
    lift_buckets: dict[tuple[str, str], tuple[list[int], list[int]]] = {}
    for (src_gi, tgt_sp), t_gis in slb_orth_map.items():
        src_sp = gene_keys[src_gi][0]
        b_s, b_t = lift_buckets.setdefault((src_sp, tgt_sp), ([], []))
        for tgi in t_gis:
            b_s.append(src_gi)
            b_t.append(tgi)
    for k_st, (b_s, b_t) in lift_buckets.items():
        slb_lift_dfs[k_st] = pl.DataFrame({"src_gi": np.asarray(b_s, dtype=np.int32), "gi": np.asarray(b_t, dtype=np.int32)})

    ext_lift_buckets: dict[tuple[str, str], tuple[list[str], list[int]]] = {}
    for (uid_e, tgt_sp), t_gis in ext_uid_to_slb.items():
        if ":" in uid_e:
            es, eg = uid_e.split(":", 1)
            b_g, b_t = ext_lift_buckets.setdefault((es, tgt_sp), ([], []))
            for tgi in t_gis:
                b_g.append(eg)
                b_t.append(tgi)
    ext_lift_dfs: dict[tuple[str, str], pl.DataFrame] = {
        k_et: pl.DataFrame({"src_g": b_g, "gi": np.asarray(b_t, dtype=np.int32)}).unique()
        for k_et, (b_g, b_t) in ext_lift_buckets.items()
    }

    # Build compact single-gene constraint & WGD/ohnolog duplication priors (zero pair-target leakage)
    wgd_keys, wgd_flag = _dedup_packed_pairs(
        np.asarray(wgd_ga, dtype=np.int32), np.asarray(wgd_gb, dtype=np.int32), np.asarray(wgd_fl, dtype=np.float32)
    )
    _, wgd_coup = _dedup_packed_pairs(
        np.asarray(wgd_ga, dtype=np.int32), np.asarray(wgd_gb, dtype=np.int32), np.asarray(wgd_cp, dtype=np.float32)
    )

    priors_save: dict[str, np.ndarray] = {
        "is_ohnolog": is_ohnolog,
        "ohnolog_level": ohnolog_level_arr,
        "max_para_id": max_para_id_arr,
        "dup_age_z": dup_age_z,
        "ddg_z": ddg_z,
        "log_omega_z": log_omega_z,
        "clade_loss_z": clade_loss_z,
        "pop_lof_z": pop_lof_z,
        "shet_z": shet_z,
        "mam_vs_saur_z": mvs_z,
        "norm_vs_canc_z": nvc_comb_z,
        "wgd_keys": wgd_keys,
        "wgd_flag": wgd_flag,
        "wgd_coup": wgd_coup,
        "bsub_cofit1_mat": bsub_cofit1_mat,
        "bsub_cofit1_gids": bsub_cofit1_gids,
        "bsub_cofit2_mat": bsub_cofit2_mat,
        "bsub_cofit2_gids": bsub_cofit2_gids,
    }
    np.savez(CACHE_DIR / "evoatlas_pair_priors.npz", **priors_save)

    return {
        "eff_splits": np.maximum(eff_splits, eff_splits_in).astype(np.int8),
        "uid_to_gi": uid_to_gi,
        "sp_sym_to_gi": sp_sym_to_gi,
        "slb_orth_map": slb_orth_map,
        "ext_uid_to_slb": ext_uid_to_slb,
        "og_to_sp_gis": og_to_sp_gis,
        "og_sp_dfs": og_sp_dfs,
        "slb_lift_dfs": slb_lift_dfs,
        "ext_lift_dfs": ext_lift_dfs,
        "prok_gene_to_og": prok_gene_to_og,
        "afdb_rep_to_og": afdb_rep_to_og,
        "is_ohnolog": is_ohnolog,
        "ohnolog_level": ohnolog_level_arr,
        "max_para_id": max_para_id_arr,
        "dup_age_z": dup_age_z,
        "ddg_z": ddg_z,
        "shet_z": shet_z,
        "evoatlas_univ_12": evoatlas_univ_12,
        "evoatlas_univ_cov_4": evoatlas_univ_cov_4,
        "evoatlas_spec_16": evoatlas_spec_16,
        "bsub_cofit1_mat": bsub_cofit1_mat,
        "bsub_cofit1_gids": bsub_cofit1_gids,
        "bsub_cofit2_mat": bsub_cofit2_mat,
        "bsub_cofit2_gids": bsub_cofit2_gids,
    }


def _pack_evoatlas_viab_corpora(
    bridge: dict[str, Any],
    gene_splits: np.ndarray,
    viab_start_id: int,
    gene_basis: np.ndarray,
) -> tuple[list[dict[str, Any]], int]:
    """Pack zero-SL EvoAtlas prokaryotic & eukaryotic single-gene viability matrices (eff_splits != 2)."""
    eff_splits = bridge["eff_splits"]
    sp_sym_to_gi = bridge["sp_sym_to_gi"]
    uid_to_gi = bridge["uid_to_gi"]
    ext_uid_to_slb = bridge["ext_uid_to_slb"]
    og_to_sp_gis = bridge["og_to_sp_gis"]
    prok_gene_to_og = bridge["prok_gene_to_og"]

    viab_meta: list[dict[str, Any]] = []
    tot_entries = 0
    vid = viab_start_id

    def _save_viab_mat(vname: str, vsp: str, gids_list: list[int], raw_mat: np.ndarray) -> None:
        nonlocal vid, tot_entries
        col_keep, col_gids, col_splits = [], [], []
        seen: set[int] = set()
        for ci, gi in enumerate(gids_list):
            if gi < 0 or gi in seen:
                continue
            es = max(int(gene_splits[gi]), int(eff_splits[gi]))
            if es == 2:
                continue
            seen.add(gi)
            col_keep.append(ci)
            col_gids.append(gi)
            col_splits.append(es)
        if len(col_gids) < 64:
            return
        sp_arr = np.asarray(col_splits, dtype=np.int8)
        tr_cols = np.flatnonzero(sp_arr == 0)
        if len(tr_cols) < 32:
            return
        blk = np.asarray(raw_mat[:, col_keep], dtype=np.float32)
        fin = blk[:, tr_cols]
        fin = fin[np.isfinite(fin)]
        if len(fin) < 64:
            return
        mu = float(np.mean(fin))
        sd = float(np.std(fin))
        if sd < 1e-6:
            return
        blk_std = np.where(np.isfinite(blk), np.clip((blk - mu) / sd, -8.0, 8.0), np.nan).astype(np.float32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)
        cond_a, cond_b, has_cv = _compute_split_half_cond_vecs(blk_std, tr_cols, col_gids_arr, gene_basis)
        blk_f16 = blk_std.astype(np.float16)
        np.save(CACHE_DIR / "viab" / f"{vname}.npy", blk_f16)
        np.savez(
            CACHE_DIR / "viab" / f"{vname}_meta.npz",
            col_gids=col_gids_arr,
            col_splits=sp_arr,
            row_cell_idxs=np.zeros(blk_f16.shape[0], dtype=np.int32),
            row_cond_a=cond_a,
            row_cond_b=cond_b,
            has_cond_vec=np.array(has_cv),
        )
        viab_meta.append({
            "name": vname,
            "viab_id": vid,
            "species": vsp,
            "species_id": SP_TO_ID[vsp],
            "n_contexts": int(blk_f16.shape[0]),
            "n_mapped_cells": 0,
            "has_cond_vec": bool(has_cv),
            "n_train_genes": int(len(tr_cols)),
            "n_val_genes": int((sp_arr == 1).sum()),
            "mu": mu,
            "sd": sd,
        })
        tot_entries += blk_f16.size
        vid += 1

    # 1. B. subtilis Koo 2017 38-condition fitness matrix (multi-context selectivity on bsub!)
    p_koo = EVOATLAS_DIR / "perturbation" / "ext_prok_essentiality_compendium" / "bsub_koo2017_cond_fitness.parquet"
    if p_koo.exists():
        _assert_zero_sl_evoatlas_source(p_koo)
        kdf = pl.read_parquet(p_koo, columns=["locus_tag", "condition", "relative_fitness"])
        piv = kdf.pivot(on="condition", index="locus_tag", values="relative_fitness", aggregate_function="mean")
        conds = [c for c in piv.columns if c != "locus_tag"]
        gids_k = [sp_sym_to_gi.get(("bsub", str(lc or "")), -1) for lc in piv["locus_tag"].to_list()]
        mat_k = piv.select(conds).to_numpy().astype(np.float32).T
        _save_viab_mat("bsub_koo2017_cond", "bsub", gids_k, mat_k)

    # 2. 62-organism prokaryotic RB-TnSeq fitness browser projected onto bsub (multi-species bacterial contexts!)
    p_rbt = EVOATLAS_DIR / "perturbation" / "ext_prok_rbtnseq_fitness_browser" / "genes.parquet"
    if p_rbt.exists():
        _assert_zero_sl_evoatlas_source(p_rbt)
        rdf = pl.read_parquet(p_rbt, columns=["org_id", "locus_id", "sys_name", "gene_name", "mean_fit", "min_fit", "gene_uid"])
        orgs = sorted(rdf["org_id"].unique().to_list())
        org2r = {o: i for i, o in enumerate(orgs)}
        bsub_gids = sorted({gi for (sp, _), gi in sp_sym_to_gi.items() if sp == "bsub"})
        bgi2c = {gi: i for i, gi in enumerate(bsub_gids)}
        acc = np.zeros((len(orgs), len(bsub_gids)), dtype=np.float32)
        cnt = np.zeros((len(orgs), len(bsub_gids)), dtype=np.float32)
        for org, loc, sys_n, gn, mf, mnf, uid in zip(
            rdf["org_id"].to_list(), rdf["locus_id"].to_list(), rdf["sys_name"].to_list(),
            rdf["gene_name"].to_list(), rdf["mean_fit"].to_list(), rdf["min_fit"].to_list(), rdf["gene_uid"].to_list(),
        ):
            if mf is None or not math.isfinite(mf):
                continue
            val = 0.65 * float(mf) + 0.35 * float(mnf if (mnf is not None and math.isfinite(mnf)) else mf)
            b_gis = ext_uid_to_slb.get((uid, "bsub"), [])
            if not b_gis and sys_n:
                b_gis = ext_uid_to_slb.get((f"ecol:{sys_n}", "bsub"), [])
            if not b_gis:
                og_k = prok_gene_to_og.get(uid) or prok_gene_to_og.get(loc or "") or (prok_gene_to_og.get(f"sym:{gn}") if gn else None)
                if og_k:
                    b_gis = og_to_sp_gis.get(og_k, {}).get("bsub", [])[:2]
            if not b_gis and gn:
                gi0 = sp_sym_to_gi.get(("bsub", gn))
                if gi0 is not None:
                    b_gis = [gi0]
            ri = org2r[org]
            for bgi in b_gis:
                ci = bgi2c.get(bgi)
                if ci is not None:
                    acc[ri, ci] += val
                    cnt[ri, ci] += 1.0
        mat_r = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
        keep_r = (np.isfinite(mat_r).sum(axis=1) >= 128)
        if keep_r.sum() >= 4:
            _save_viab_mat("prok_rbtnseq_bsub", "bsub", bsub_gids, mat_r[keep_r])

    # 3. 74-prokaryote essentiality compendium mapped to bsub
    p_pec = EVOATLAS_DIR / "perturbation" / "ext_prok_essentiality_compendium" / "genes.parquet"
    if p_pec.exists():
        _assert_zero_sl_evoatlas_source(p_pec)
        pec_df = pl.read_parquet(p_pec, columns=["species", "gene_id", "symbol", "gene_uid", "is_essential", "n_conditions_defect"])
        b_acc: dict[int, list[float]] = {}
        for sp_p, gid, sym, uid, is_e, n_def in zip(
            pec_df["species"].to_list(), pec_df["gene_id"].to_list(), pec_df["symbol"].to_list(),
            pec_df["gene_uid"].to_list(), pec_df["is_essential"].to_list(), pec_df["n_conditions_defect"].to_list(),
        ):
            if is_e is None:
                continue
            sc_v = -1.2 if int(is_e) == 1 else (0.35 - 0.10 * math.log1p(max(0, int(n_def or 0))))
            b_gis: list[int] = []
            if sp_p == "bsub":
                gi = uid_to_gi.get(uid) or sp_sym_to_gi.get(("bsub", str(gid or ""))) or sp_sym_to_gi.get(("bsub", str(sym or "")))
                if gi is not None:
                    b_gis = [gi]
            else:
                b_gis = ext_uid_to_slb.get((uid, "bsub"), [])
                if not b_gis:
                    og_k = prok_gene_to_og.get(uid) or prok_gene_to_og.get(str(gid or ""))
                    if og_k:
                        b_gis = og_to_sp_gis.get(og_k, {}).get("bsub", [])[:2]
                if not b_gis and sym:
                    gi0 = sp_sym_to_gi.get(("bsub", sym))
                    if gi0 is not None:
                        b_gis = [gi0]
            for bgi in b_gis:
                b_acc.setdefault(bgi, []).append(sc_v)
        if len(b_acc) >= 100:
            ks = sorted(b_acc.keys())
            vs = np.array([[float(np.mean(b_acc[k])) for k in ks]], dtype=np.float32)
            _save_viab_mat("prok_essentiality_bsub", "bsub", ks, vs)

    # 4. Eukaryotic tree-of-life essentiality across SLB species (especially dmel, scer, spom, cele, human, mmus)
    p_etol = EVOATLAS_DIR / "perturbation" / "ext_euk_treeoflife_essentiality" / "genes.parquet"
    if p_etol.exists():
        _assert_zero_sl_evoatlas_source(p_etol)
        et_df = pl.read_parquet(p_etol, columns=["species", "gene_id", "symbol", "gene_uid", "is_essential"])
        by_sp: dict[str, dict[int, list[float]]] = {sp: {} for sp in SPECIES_LIST}
        for sp_e, gid, sym, uid, is_e in zip(
            et_df["species"].to_list(), et_df["gene_id"].to_list(), et_df["symbol"].to_list(),
            et_df["gene_uid"].to_list(), et_df["is_essential"].to_list(),
        ):
            if is_e is None:
                continue
            sc_v = -1.0 if int(is_e) == 1 else 0.35
            if sp_e in SP_TO_ID:
                gi = uid_to_gi.get(uid) or sp_sym_to_gi.get((sp_e, str(gid or ""))) or sp_sym_to_gi.get((sp_e, str(sym or "")))
                if gi is not None:
                    by_sp[sp_e].setdefault(gi, []).append(sc_v)
            else:
                for tgt_sp in ("scer", "spom", "dmel", "cele", "human"):
                    for tgi in ext_uid_to_slb.get((uid, tgt_sp), ()):
                        by_sp[tgt_sp].setdefault(tgi, []).append(sc_v)
        for sp_t, g_dict in by_sp.items():
            if len(g_dict) >= 128:
                ks = sorted(g_dict.keys())
                vs = np.array([[float(np.mean(g_dict[k])) for k in ks]], dtype=np.float32)
                _save_viab_mat(f"euk_tol_ess_{sp_t}", sp_t, ks, vs)

    # 5. Expanded IMPC mouse viability with pleiotropic organ-system burden
    p_impc = EVOATLAS_DIR / "perturbation" / "impc_mouse_viability" / "genes.parquet"
    if p_impc.exists():
        _assert_zero_sl_evoatlas_source(p_impc)
        im_df = pl.read_parquet(p_impc, columns=["symbol", "gene_uid", "is_lethal", "is_subviable", "n_mp_hits"])
        m_dict: dict[int, float] = {}
        for sym, uid, il, isub, nmp in zip(
            im_df["symbol"].to_list(), im_df["gene_uid"].to_list(),
            im_df["is_lethal"].to_list(), im_df["is_subviable"].to_list(), im_df["n_mp_hits"].to_list(),
        ):
            gi = uid_to_gi.get(uid) or sp_sym_to_gi.get(("mmus", str(sym or "")))
            if gi is not None:
                if int(il or 0) == 1:
                    m_dict[gi] = -1.25
                elif int(isub or 0) == 1:
                    m_dict[gi] = -0.60
                else:
                    m_dict[gi] = 0.35 - 0.06 * math.log1p(max(0, int(nmp or 0)))
        if len(m_dict) >= 128:
            ks = sorted(m_dict.keys())
            vs = np.array([[m_dict[k] for k in ks]], dtype=np.float32)
            _save_viab_mat("evoatlas_impc_mmus", "mmus", ks, vs)

    return viab_meta, tot_entries


def _build_evo_subgraphs(
    evo_data: dict[str, np.ndarray],
    evo_meta: list[dict[str, Any]],
    gene_splits: np.ndarray,
    eff_splits: np.ndarray,
) -> dict[str, Any]:
    """Build static-shape 64-gene induced-subgraph tiles over eff_splits==0 evolutionary/somatic/cofit cohorts."""
    U = EVO_SUBGRAPH_GENES
    ga_all = evo_data["gene_a"]
    gb_all = evo_data["gene_b"]
    cid_all = evo_data["cohort_id"]
    yz_all = evo_data["y_z"]
    dep_all = evo_data["is_dep"]
    spl_all = evo_data["splits"]

    tr_mask = spl_all == 0
    ga_tr = ga_all[tr_mask]
    gb_tr = gb_all[tr_mask]
    cid_tr = cid_all[tr_mask]
    yz_tr = yz_all[tr_mask]
    dep_tr = dep_all[tr_mask].astype(np.uint8)
    assert np.all(gene_splits[ga_tr] == 0) and np.all(gene_splits[gb_tr] == 0), "Zero-leakage violation in evo_ko train split!"
    assert np.all(eff_splits[ga_tr] == 0) and np.all(eff_splits[gb_tr] == 0), "Homolog zero-leakage violation in evo_ko train split!"

    order_c = np.argsort(cid_tr, kind="mergesort")
    ga_s, gb_s, cid_s, yz_s, dep_s = ga_tr[order_c], gb_tr[order_c], cid_tr[order_c], yz_tr[order_c], dep_tr[order_c]
    uniq_cids, c_starts, c_counts = np.unique(cid_s, return_index=True, return_counts=True)
    cid_bounds = {int(c): (int(s), int(s + cnt)) for c, s, cnt in zip(uniq_cids, c_starts, c_counts)}

    rng = np.random.default_rng(202601)
    tile_genes_l: list[np.ndarray] = []
    tile_cohort_l: list[int] = []
    tile_species_l: list[int] = []
    tile_estart_l: list[int] = []
    tile_ecount_l: list[int] = []
    c_tstart_l: list[int] = []
    c_tcount_l: list[int] = []
    sg_cids_l: list[int] = []
    sg_kinds_l: list[str] = []
    sg_sps_l: list[str] = []
    sg_ntrain_l: list[int] = []

    edge_la_l: list[np.ndarray] = []
    edge_lb_l: list[np.ndarray] = []
    edge_yz_l: list[np.ndarray] = []
    edge_dep_l: list[np.ndarray] = []
    tot_flat_edges = 0

    for cm in evo_meta:
        cid = int(cm["cohort_id"])
        bounds = cid_bounds.get(cid)
        if bounds is None:
            continue
        s0, s1 = bounds
        n_e = s1 - s0
        if n_e < 128:
            continue
        c_ga = ga_s[s0:s1]
        c_gb = gb_s[s0:s1]
        c_yz = yz_s[s0:s1]
        c_dep = dep_s[s0:s1]

        u_gids, inv = np.unique(np.concatenate([c_ga, c_gb]), return_inverse=True)
        n_u = len(u_gids)
        if n_u < U:
            continue
        la_e = inv[:n_e].astype(np.int32)
        lb_e = inv[n_e:].astype(np.int32)

        # Undirected CSR graph over local split==0 nodes 0..n_u-1
        src = np.concatenate([la_e, lb_e])
        dst = np.concatenate([lb_e, la_e])
        eyz = np.concatenate([c_yz, c_yz])
        edep = np.concatenate([c_dep, c_dep])
        ord_adj = np.lexsort((dst, src))
        src_o, dst_o, eyz_o, edep_o = src[ord_adj], dst[ord_adj], eyz[ord_adj], edep[ord_adj]
        deg = np.bincount(src_o, minlength=n_u)
        indptr = np.zeros(n_u + 1, dtype=np.int32)
        indptr[1:] = np.cumsum(deg)

        active_nodes = np.flatnonzero(deg >= 2)
        if len(active_nodes) < 16:
            active_nodes = np.flatnonzero(deg >= 1)
        if len(active_nodes) == 0:
            continue

        n_target_tiles = int(np.clip(max(16, (2 * n_e) // 192), 16, 224))
        seeds = rng.permutation(active_nodes)
        if len(seeds) < n_target_tiles:
            reps = (n_target_tiles + len(seeds) - 1) // len(seeds)
            seeds = np.tile(seeds, reps)[:n_target_tiles]
        else:
            seeds = seeds[:n_target_tiles]

        in_set = np.full(n_u, -1, dtype=np.int32)
        lpos = np.zeros(n_u, dtype=np.uint8)
        t_start_c = len(tile_genes_l)
        sp_id_c = SP_TO_ID[cm["species"]]
        jump_cur = 0

        for ti, seed_raw in enumerate(seeds):
            chosen_list = [int(seed_raw)]
            in_set[int(seed_raw)] = ti
            ptr = 0
            while len(chosen_list) < U:
                if ptr < len(chosen_list):
                    u = chosen_list[ptr]
                    ptr += 1
                    nbrs = dst_o[indptr[u]:indptr[u + 1]]
                    if len(nbrs) > 10:
                        st = max(1, len(nbrs) // 10)
                        off = int(rng.integers(0, st))
                        nbrs = nbrs[off::st]
                    for v in nbrs:
                        vi = int(v)
                        if in_set[vi] != ti:
                            in_set[vi] = ti
                            chosen_list.append(vi)
                            if len(chosen_list) == U:
                                break
                else:
                    tries = 0
                    while tries < len(active_nodes):
                        cand = int(active_nodes[jump_cur % len(active_nodes)])
                        jump_cur += 1
                        tries += 1
                        if in_set[cand] != ti:
                            in_set[cand] = ti
                            chosen_list.append(cand)
                            break
                    else:
                        cand = int(rng.integers(0, n_u))
                        while in_set[cand] == ti:
                            cand = (cand + 1) % n_u
                        in_set[cand] = ti
                        chosen_list.append(cand)

            chosen_arr = np.asarray(chosen_list, dtype=np.int32)
            lpos[chosen_arr] = np.arange(U, dtype=np.uint8)
            la_t, lb_t, yz_t, dep_t = [], [], [], []
            for u_loc, u in enumerate(chosen_list):
                p0, p1 = int(indptr[u]), int(indptr[u + 1])
                nbrs = dst_o[p0:p1]
                hit = np.flatnonzero((in_set[nbrs] == ti) & (nbrs > u))
                if len(hit) > 0:
                    ep = p0 + hit
                    la_t.append(np.full(len(hit), u_loc, dtype=np.uint8))
                    lb_t.append(lpos[nbrs[hit]])
                    yz_t.append(eyz_o[ep])
                    dep_t.append(edep_o[ep])
            if not la_t:
                continue
            la_cat = np.concatenate(la_t)
            if len(la_cat) < 24:
                continue
            lb_cat = np.concatenate(lb_t)
            yz_cat = np.concatenate(yz_t)
            dep_cat = np.concatenate(dep_t)

            tile_genes_l.append(u_gids[chosen_arr].astype(np.int32))
            tile_cohort_l.append(cid)
            tile_species_l.append(sp_id_c)
            tile_estart_l.append(tot_flat_edges)
            tile_ecount_l.append(len(la_cat))
            edge_la_l.append(la_cat)
            edge_lb_l.append(lb_cat)
            edge_yz_l.append(yz_cat)
            edge_dep_l.append(dep_cat)
            tot_flat_edges += len(la_cat)

        t_cnt_c = len(tile_genes_l) - t_start_c
        if t_cnt_c > 0:
            c_tstart_l.append(t_start_c)
            c_tcount_l.append(t_cnt_c)
            sg_cids_l.append(cid)
            sg_kinds_l.append(cm["kind"])
            sg_sps_l.append(cm["species"])
            sg_ntrain_l.append(int(cm["n_train"]))

    tile_genes_arr = np.stack(tile_genes_l, axis=0).astype(np.int32)
    assert np.all(gene_splits[tile_genes_arr] == 0) and np.all(eff_splits[tile_genes_arr] == 0), (
        "Zero-leakage violation in evo_subgraphs tile_genes!"
    )
    ecount_arr = np.asarray(tile_ecount_l, dtype=np.int32)

    np.savez(
        CACHE_DIR / "evo_subgraphs.npz",
        tile_genes=tile_genes_arr,
        tile_cohort=np.asarray(tile_cohort_l, dtype=np.int16),
        tile_species=np.asarray(tile_species_l, dtype=np.int8),
        tile_edge_start=np.asarray(tile_estart_l, dtype=np.int64),
        tile_edge_count=ecount_arr,
        cohort_tile_start=np.asarray(c_tstart_l, dtype=np.int32),
        cohort_tile_count=np.asarray(c_tcount_l, dtype=np.int32),
        cohort_ids=np.asarray(sg_cids_l, dtype=np.int16),
        cohort_ntrain=np.asarray(sg_ntrain_l, dtype=np.int32),
        edge_la=np.concatenate(edge_la_l),
        edge_lb=np.concatenate(edge_lb_l),
        edge_yz=np.concatenate(edge_yz_l),
        edge_dep=np.concatenate(edge_dep_l),
    )
    return {
        "n_cohorts": len(sg_cids_l),
        "n_tiles": int(len(tile_genes_arr)),
        "tot_tile_edges": int(tot_flat_edges),
        "median_edges_per_tile": float(np.median(ecount_arr)),
        "mean_edges_per_tile": round(float(np.mean(ecount_arr)), 1),
        "cohort_ids": sg_cids_l,
        "cohort_kinds": sg_kinds_l,
        "cohort_species": sg_sps_l,
    }


def _pack_evo_ko_corpus(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
    bridge: dict[str, Any],
) -> tuple[list[dict[str, Any]], int, int, dict[str, Any]]:
    """Pack legacy 34 + zero-SL EvoAtlas somatic, conditional-SL, Eco-ERC, Dollo co-loss & prok co-fitness cohorts."""
    evo_dir = DATA_DIR / "evo"
    eff_splits = bridge["eff_splits"]
    sp_sym_to_gi = bridge["sp_sym_to_gi"]
    og_sp_dfs = bridge["og_sp_dfs"]
    slb_lift_dfs = bridge["slb_lift_dfs"]
    ext_lift_dfs = bridge["ext_lift_dfs"]
    ext_uid_to_slb = bridge["ext_uid_to_slb"]
    og_to_sp_gis = bridge["og_to_sp_gis"]
    prok_gene_to_og = bridge["prok_gene_to_og"]
    afdb_rep_to_og = bridge["afdb_rep_to_og"]

    ga_parts, gb_parts, sp_parts, cid_parts, yz_parts, dep_parts, spl_parts = [], [], [], [], [], [], []
    evo_meta: list[dict[str, Any]] = []

    # 1. Preserve legacy cohorts 0..33 at exact IDs for apples-to-apples validation & canonical world-model probes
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

        ga_ids = np.array([key_to_i.get((csp, g), -1) for g in ga_col], dtype=np.int32)
        gb_ids = np.array([key_to_i.get((csp, g), -1) for g in gb_col], dtype=np.int32)
        ok = (ga_ids >= 0) & (gb_ids >= 0) & (ga_ids != gb_ids) & np.isfinite(z_col)
        if not ok.any():
            continue
        ga_ids = ga_ids[ok]
        gb_ids = gb_ids[ok]
        z_ok = z_col[ok]
        sa = np.maximum(gene_splits[ga_ids], eff_splits[ga_ids])
        sb = np.maximum(gene_splits[gb_ids], eff_splits[gb_ids])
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

        z_tr = np.arcsinh(z_ok)
        mu = float(z_tr[tr_m].mean())
        sd = max(float(z_tr[tr_m].std()), 1e-4)
        yz = np.clip((z_tr - mu) / sd, -6.0, 6.0).astype(np.float16)

        n_k = len(ga_ids)
        ga_parts.append(ga_ids)
        gb_parts.append(gb_ids)
        sp_parts.append(np.full(n_k, SP_TO_ID[csp], dtype=np.int8))
        cid_parts.append(np.full(n_k, cid, dtype=np.int16))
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

    next_cid = N_LEGACY_EVO_COHORTS

    def _append_evoatlas_cohort(
        cname: str,
        csp: str,
        kind: str,
        ga_in: np.ndarray,
        gb_in: np.ndarray,
        raw_z: np.ndarray,
    ) -> None:
        nonlocal next_cid
        ok = (ga_in >= 0) & (gb_in >= 0) & (ga_in != gb_in) & np.isfinite(raw_z) & (raw_z != 0.0)
        if int(ok.sum()) < 256:
            return
        ga_o = ga_in[ok].astype(np.int32)
        gb_o = gb_in[ok].astype(np.int32)
        zv_o = raw_z[ok].astype(np.float32)

        # Symmetrize & deduplicate unordered gene pairs keeping strongest-magnitude observation
        lo = np.minimum(ga_o, gb_o)
        hi = np.maximum(ga_o, gb_o)
        k64 = (lo.astype(np.int64) << 20) | hi.astype(np.int64)
        ord_m = np.argsort(-np.abs(zv_o), kind="mergesort")
        _, first_i = np.unique(k64[ord_m], return_index=True)
        pick = ord_m[first_i]
        ga_u = lo[pick]
        gb_u = hi[pick]
        zv_u = zv_o[pick]

        # Strict split & cross-species ortholog split guard
        sa = np.maximum(gene_splits[ga_u], eff_splits[ga_u])
        sb = np.maximum(gene_splits[gb_u], eff_splits[gb_u])
        keep = (sa != 2) & (sb != 2)
        if int(keep.sum()) < 256:
            return
        ga_k = ga_u[keep]
        gb_k = gb_u[keep]
        zv_k = zv_u[keep]
        spl = np.where((sa[keep] == 1) | (sb[keep] == 1), 1, 0).astype(np.int8)
        tr_m = spl == 0
        n_tr = int(tr_m.sum())
        if n_tr < 192:
            return
        if len(np.unique(np.concatenate([ga_k[tr_m], gb_k[tr_m]]))) < EVO_SUBGRAPH_GENES:
            return

        is_dep = (zv_k < 0.0).astype(np.int8)
        n_dep_tr = int(is_dep[tr_m].sum())
        if n_dep_tr < 24 or n_dep_tr > n_tr - 24:
            return
        z_tr = np.arcsinh(zv_k)
        mu = float(z_tr[tr_m].mean())
        sd = float(z_tr[tr_m].std())
        if sd < 0.04:
            return
        yz = np.clip((z_tr - mu) / sd, -6.0, 6.0).astype(np.float16)

        cid = next_cid
        next_cid += 1
        n_k = len(ga_k)
        ga_parts.append(ga_k)
        gb_parts.append(gb_k)
        sp_parts.append(np.full(n_k, SP_TO_ID[csp], dtype=np.int8))
        cid_parts.append(np.full(n_k, cid, dtype=np.int16))
        yz_parts.append(yz)
        dep_parts.append(is_dep)
        spl_parts.append(spl)
        evo_meta.append({
            "name": cname,
            "cohort_id": cid,
            "species": csp,
            "kind": kind,
            "n_train": n_tr,
            "n_val": int((spl == 1).sum()),
            "mu": mu,
            "sd": sd,
        })

    # 2A. Human TMB-deconfounded somatic selection meta-atlas + non-overlapping cancer & normal-tissue cohorts
    p_tmb = EVOATLAS_DIR / "somatic" / "ext_tmb_deconfounded_meta" / "pair_selection.parquet"
    _assert_zero_sl_evoatlas_source(p_tmb)
    tmb_df = pl.read_parquet(
        p_tmb, columns=["gene_a", "gene_b", "n_cohorts_omega", "pooled_delta_log_omega_dmg", "meta_z_me_inact", "epistasis_class"]
    )
    t_ga = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in tmb_df["gene_a"].to_list()], dtype=np.int32)
    t_gb = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in tmb_df["gene_b"].to_list()], dtype=np.int32)
    ecls = tmb_df["epistasis_class"].to_list()
    is_red = np.array([c == "pathway_redundancy" for c in ecls], dtype=bool)
    is_cne = np.array([c == "copy_number_epistasis" for c in ecls], dtype=bool)

    dw_v = tmb_df["pooled_delta_log_omega_dmg"].to_numpy().astype(np.float32)
    m_om = (tmb_df["n_cohorts_omega"].fill_null(0).to_numpy() >= 1) & (~is_red)
    _append_evoatlas_cohort("evoatlas:tmb_delta_log_omega", "human", "somatic_omega", t_ga[m_om], t_gb[m_om], dw_v[m_om])

    zm_v = tmb_df["meta_z_me_inact"].to_numpy().astype(np.float32)
    m_zm = (~is_cne) & (~is_red)
    _append_evoatlas_cohort("evoatlas:tmb_meta_z_me", "human", "somatic_me", t_ga[m_zm], t_gb[m_zm], zm_v[m_zm])

    legacy_som_dirs = {"tcga_pancan", "pcawg_wgs", "msk_impact", "metabric", "cmp_wes", "ccle_depmap", "ext_tmb_deconfounded_meta"}
    wes_dw_ga, wes_dw_gb, wes_dw_v = [], [], []
    for sdir in sorted((EVOATLAS_DIR / "somatic").iterdir()):
        if not sdir.is_dir() or sdir.name in legacy_som_dirs:
            continue
        ps = sdir / "pair_selection.parquet"
        if not ps.exists():
            continue
        _assert_zero_sl_evoatlas_source(ps)
        cols_ps = list(pl.scan_parquet(ps).collect_schema().names())
        if sdir.name == "normal_tissue_aging_atlas" and "z_me_normal_dmg" in cols_ps:
            sdf = pl.read_parquet(ps, columns=["gene_a", "gene_b", "z_me_normal_dmg"])
            sga = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in sdf["gene_a"].to_list()], dtype=np.int32)
            sgb = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in sdf["gene_b"].to_list()], dtype=np.int32)
            _append_evoatlas_cohort(f"evoatlas:{sdir.name}", "human", "somatic_me", sga, sgb, sdf["z_me_normal_dmg"].to_numpy().astype(np.float32))
            continue
        req = ["gene_a", "gene_b"]
        for c_opt in ("z_me_inact", "delta_log_omega_dmg", "driver_redundancy_flag", "has_silent_norm"):
            if c_opt in cols_ps:
                req.append(c_opt)
        sdf = pl.read_parquet(ps, columns=req)
        sga = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in sdf["gene_a"].to_list()], dtype=np.int32)
        sgb = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in sdf["gene_b"].to_list()], dtype=np.int32)
        red_f = (sdf["driver_redundancy_flag"].fill_null(0).to_numpy() > 0) if "driver_redundancy_flag" in req else np.zeros(sdf.height, dtype=bool)
        keep_l = ~red_f
        if "z_me_inact" in req and keep_l.any():
            zv = sdf["z_me_inact"].to_numpy().astype(np.float32)
            _append_evoatlas_cohort(f"evoatlas:{sdir.name}:z_me", "human", "somatic_me", sga[keep_l], sgb[keep_l], zv[keep_l])
        if "delta_log_omega_dmg" in req and keep_l.any():
            dw = sdf["delta_log_omega_dmg"].to_numpy().astype(np.float32)
            if sdir.name == "normal_tissue_skin_ucsf":
                _append_evoatlas_cohort(f"evoatlas:{sdir.name}:delta_omega", "human", "somatic_omega", sga[keep_l], sgb[keep_l], dw[keep_l])
            elif "has_silent_norm" in req:
                hsn = (sdf["has_silent_norm"].fill_null(0).to_numpy() > 0) & keep_l
                if hsn.any():
                    wes_dw_ga.append(sga[hsn])
                    wes_dw_gb.append(sgb[hsn])
                    wes_dw_v.append(dw[hsn])

    if wes_dw_ga:
        _append_evoatlas_cohort(
            "evoatlas:ext_wes_pooled_delta_omega", "human", "somatic_omega",
            np.concatenate(wes_dw_ga), np.concatenate(wes_dw_gb), np.concatenate(wes_dw_v),
        )

    # 2B. Unlock additional clean evolutionary & population LOF cohorts in data/evo
    for extra_d, extra_f, extra_sp, extra_kind in (
        ("loss_scer_odb_ascomycota", "pairs_loss.group+lenbin.parquet", "scer", "phylo"),
        ("loss_cele_odb_nematoda", "pairs_loss.group+lenbin.parquet", "cele", "phylo"),
        ("loss_bsub_firmicutes", "pairs_loss.group+lenbin.parquet", "bsub", "phylo"),
        ("human_1kg", "pairs_lofall_any.super_pop+sex.parquet", "human", "pop"),
    ):
        pe_extra = evo_dir / extra_d / extra_f
        if pe_extra.exists():
            edf_x = pl.read_parquet(pe_extra)
            zc_x = "z_loc" if "z_loc" in edf_x.columns else ("z" if "z" in edf_x.columns else None)
            if zc_x is not None:
                xga = np.array([key_to_i.get((extra_sp, str(g or "")), -1) for g in edf_x["gene_a"].to_list()], dtype=np.int32)
                xgb = np.array([key_to_i.get((extra_sp, str(g or "")), -1) for g in edf_x["gene_b"].to_list()], dtype=np.int32)
                _append_evoatlas_cohort(f"evo_extra:{extra_d}", extra_sp, extra_kind, xga, xgb, edf_x[zc_x].to_numpy().astype(np.float32))

    # 2C. Macro-evolutionary Eco-ERC & Dollo co-loss across vertebrates, fungi, insects, orthogroups & 3D folds
    for d_toga, cols_t, lift_mmus in (
        ("toga2_mammals", (("t_erc_eco", "macro_erc"), ("z_coloss", "macro_coloss")), True),
        ("toga2_birds", (("t_erc_eco", "macro_erc"), ("z_coloss", "macro_coloss")), True),
        ("toga2_pondturtle", (("t_erc_eco", "macro_erc"), ("z_coloss", "macro_coloss")), False),
        ("toga2_fish_halibut", (("z_coloss", "macro_coloss"),), False),
    ):
        pt = EVOATLAS_DIR / "macro" / d_toga / "pair_coevolution.parquet"
        if not pt.exists():
            continue
        _assert_zero_sl_evoatlas_source(pt)
        tdf = pl.read_parquet(pt, columns=["gene_a", "gene_b", *[c for c, _ in cols_t]])
        h_ga = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in tdf["gene_a"].to_list()], dtype=np.int32)
        h_gb = np.array([sp_sym_to_gi.get(("human", str(x or "")), -1) for x in tdf["gene_b"].to_list()], dtype=np.int32)
        for col_n, kind_n in cols_t:
            vals_n = tdf[col_n].to_numpy().astype(np.float32)
            _append_evoatlas_cohort(f"evoatlas:{d_toga}:{col_n}:human", "human", kind_n, h_ga, h_gb, vals_n)
            if lift_mmus and ("human", "mmus") in slb_lift_dfs:
                ok_h = (h_ga >= 0) & (h_gb >= 0) & np.isfinite(vals_n) & (vals_n != 0.0)
                ldf = slb_lift_dfs[("human", "mmus")]
                j = (
                    pl.DataFrame({"sa": h_ga[ok_h], "sb": h_gb[ok_h], "v": vals_n[ok_h]})
                    .join(ldf.rename({"src_gi": "sa", "gi": "ma"}), on="sa", how="inner")
                    .join(ldf.rename({"src_gi": "sb", "gi": "mb"}), on="sb", how="inner")
                    .filter(pl.col("ma") != pl.col("mb"))
                )
                if j.height >= 256:
                    _append_evoatlas_cohort(f"evoatlas:{d_toga}:{col_n}:mmus", "mmus", kind_n, j["ma"].to_numpy(), j["mb"].to_numpy(), j["v"].to_numpy())

    # Y1000 yeasts & Y1000 pan-orthogroups & post-WGD yeast
    p_y1 = EVOATLAS_DIR / "macro" / "y1000_yeasts" / "pair_coevolution.parquet"
    if p_y1.exists():
        _assert_zero_sl_evoatlas_source(p_y1)
        ydf = pl.read_parquet(p_y1, columns=["gene_a", "gene_b", "t_erc_eco", "z_coloss"])
        y_ga = np.array([sp_sym_to_gi.get(("scer", str(x or "")), -1) for x in ydf["gene_a"].to_list()], dtype=np.int32)
        y_gb = np.array([sp_sym_to_gi.get(("scer", str(x or "")), -1) for x in ydf["gene_b"].to_list()], dtype=np.int32)
        for col_n, kind_n in (("t_erc_eco", "macro_erc"), ("z_coloss", "macro_coloss")):
            vals_n = ydf[col_n].to_numpy().astype(np.float32)
            _append_evoatlas_cohort(f"evoatlas:y1000_yeasts:{col_n}:scer", "scer", kind_n, y_ga, y_gb, vals_n)
            if ("scer", "spom") in slb_lift_dfs:
                ok_y = (y_ga >= 0) & (y_gb >= 0) & np.isfinite(vals_n) & (vals_n != 0.0)
                ldf = slb_lift_dfs[("scer", "spom")]
                j = (
                    pl.DataFrame({"sa": y_ga[ok_y], "sb": y_gb[ok_y], "v": vals_n[ok_y]})
                    .join(ldf.rename({"src_gi": "sa", "gi": "ma"}), on="sa", how="inner")
                    .join(ldf.rename({"src_gi": "sb", "gi": "mb"}), on="sb", how="inner")
                    .filter(pl.col("ma") != pl.col("mb"))
                )
                if j.height >= 256:
                    _append_evoatlas_cohort(f"evoatlas:y1000_yeasts:{col_n}:spom", "spom", kind_n, j["ma"].to_numpy(), j["mb"].to_numpy(), j["v"].to_numpy())

    p_wgd_s = EVOATLAS_DIR / "macro" / "wgd_scer_postwgd" / "pair_coevolution.parquet"
    if p_wgd_s.exists():
        _assert_zero_sl_evoatlas_source(p_wgd_s)
        wdf = pl.read_parquet(p_wgd_s, columns=["gene_a", "gene_b", "z_loc"])
        w_ga = np.array([sp_sym_to_gi.get(("scer", str(x or "")), -1) for x in wdf["gene_a"].to_list()], dtype=np.int32)
        w_gb = np.array([sp_sym_to_gi.get(("scer", str(x or "")), -1) for x in wdf["gene_b"].to_list()], dtype=np.int32)
        _append_evoatlas_cohort("evoatlas:wgd_scer_postwgd", "scer", "macro_coloss", w_ga, w_gb, wdf["z_loc"].to_numpy().astype(np.float32))

    # Orthogroup-indexed macro Dollo co-loss cohorts across kingdoms
    for d_og, a_col, b_col, z_col_n, tgt_sps in (
        ("eggnog5_metazoa", "og_a", "og_b", "z_coloss", ("human", "mmus", "cele", "dmel")),
        ("eggnog5_fungi", "og_a", "og_b", "z_coloss", ("scer", "spom")),
        ("eggnog5_bacteria", "og_a", "og_b", "z_coloss", ("bsub", "human", "scer")),
        ("eggnog5_archaea", "og_a", "og_b", "z_coloss", ("bsub", "scer", "human")),
        ("y1000_pan_orthogroups", "og_a", "og_b", "z_coloss", ("scer", "spom")),
        ("prok_trait_cog2024_phylo_g2p", "gene_a", "gene_b", "z_coloss_gtdb", ("bsub",)),
    ):
        pog = EVOATLAS_DIR / "macro" / d_og / "pair_coevolution.parquet"
        if not pog.exists():
            continue
        _assert_zero_sl_evoatlas_source(pog)
        odf_m = (
            pl.read_parquet(pog, columns=[a_col, b_col, z_col_n])
            .rename({a_col: "og_a", b_col: "og_b", z_col_n: "zv"})
            .filter(pl.col("zv").is_finite() & (pl.col("zv") != 0.0))
        )
        for sp_t in tgt_sps:
            om = og_sp_dfs[sp_t]
            if om.height < 64:
                continue
            j = (
                odf_m.join(om.rename({"og": "og_a", "gi": "ga"}), on="og_a", how="inner")
                .join(om.rename({"og": "og_b", "gi": "gb"}), on="og_b", how="inner")
                .filter(pl.col("ga") != pl.col("gb"))
            )
            if j.height >= 256:
                _append_evoatlas_cohort(f"evoatlas:{d_og}:{sp_t}", sp_t, "macro_coloss", j["ga"].to_numpy(), j["gb"].to_numpy(), j["zv"].to_numpy())

    # Pan-life AFDB 3D fold Dollo co-loss projected across all 7 SLB species
    p_af_p = EVOATLAS_DIR / "macro" / "fold_afdb_pan_life_evolution" / "pair_coevolution.parquet"
    if p_af_p.exists():
        _assert_zero_sl_evoatlas_source(p_af_p)
        afp_df = pl.read_parquet(p_af_p, columns=["fold_a", "fold_b", "z_coloss"]).filter(pl.col("z_coloss").is_finite())
        af_og_df = pl.DataFrame({
            "og_a": [afdb_rep_to_og.get(x, "") for x in afp_df["fold_a"].to_list()],
            "og_b": [afdb_rep_to_og.get(x, "") for x in afp_df["fold_b"].to_list()],
            "zv": afp_df["z_coloss"].to_numpy().astype(np.float32),
        }).filter((pl.col("og_a") != "") & (pl.col("og_b") != "") & (pl.col("og_a") != pl.col("og_b")))
        for sp_t in SPECIES_LIST:
            om = og_sp_dfs[sp_t]
            j = (
                af_og_df.join(om.rename({"og": "og_a", "gi": "ga"}), on="og_a", how="inner")
                .join(om.rename({"og": "og_b", "gi": "gb"}), on="og_b", how="inner")
                .filter(pl.col("ga") != pl.col("gb"))
            )
            if j.height >= 256:
                _append_evoatlas_cohort(f"evoatlas:fold_afdb_coloss:{sp_t}", sp_t, "macro_coloss", j["ga"].to_numpy(), j["gb"].to_numpy(), j["zv"].to_numpy())

    # Cross-species prokaryotic Dollo co-loss (ecol, mtub, spne -> bsub) & OrthoDB nematoda
    for src_sp, d_pr in (("ecol", "prok_ecol_bacteria"), ("mtub", "prok_mtub_bacteria"), ("spne", "prok_spne_bacteria")):
        p_pr = EVOATLAS_DIR / "macro" / d_pr / "pair_coevolution.parquet"
        if p_pr.exists() and (src_sp, "bsub") in ext_lift_dfs:
            _assert_zero_sl_evoatlas_source(p_pr)
            pr_df = pl.read_parquet(p_pr, columns=["gene_a", "gene_b", "z_loc"]).filter(pl.col("z_loc").is_finite())
            ldf = ext_lift_dfs[(src_sp, "bsub")]
            j = (
                pr_df.join(ldf.rename({"src_g": "gene_a", "gi": "ga"}), on="gene_a", how="inner")
                .join(ldf.rename({"src_g": "gene_b", "gi": "gb"}), on="gene_b", how="inner")
                .filter(pl.col("ga") != pl.col("gb"))
            )
            if j.height >= 256:
                _append_evoatlas_cohort(f"evoatlas:{d_pr}:bsub", "bsub", "macro_coloss", j["ga"].to_numpy(), j["gb"].to_numpy(), j["z_loc"].to_numpy().astype(np.float32))

    p_ocn = EVOATLAS_DIR / "macro" / "odb_cele_nematoda" / "pair_coevolution.parquet"
    if p_ocn.exists():
        _assert_zero_sl_evoatlas_source(p_ocn)
        oc_df = pl.read_parquet(p_ocn, columns=["gene_a", "gene_b", "z_loc"])
        c_ga = np.array([sp_sym_to_gi.get(("cele", str(x or "")), -1) for x in oc_df["gene_a"].to_list()], dtype=np.int32)
        c_gb = np.array([sp_sym_to_gi.get(("cele", str(x or "")), -1) for x in oc_df["gene_b"].to_list()], dtype=np.int32)
        _append_evoatlas_cohort("evoatlas:odb_cele_nematoda", "cele", "macro_coloss", c_ga, c_gb, oc_df["z_loc"].to_numpy().astype(np.float32))

    # Pangenome population co-absence / frameshift selection (scer 1011 & ecol 10k -> bsub)
    p_s1011_p = EVOATLAS_DIR / "popgen" / "ext_scer_1011_selection" / "pair_trans_copav_fs.parquet"
    if p_s1011_p.exists():
        _assert_zero_sl_evoatlas_source(p_s1011_p)
        sp_df = pl.read_parquet(p_s1011_p, columns=["gene_a", "gene_b", "z_pc_resid", "is_trans_chrom"]).filter(
            (pl.col("is_trans_chrom").fill_null(1) != 0) & pl.col("z_pc_resid").is_finite()
        )
        s_ga = np.array([sp_sym_to_gi.get(("scer", str(x or "")), -1) for x in sp_df["gene_a"].to_list()], dtype=np.int32)
        s_gb = np.array([sp_sym_to_gi.get(("scer", str(x or "")), -1) for x in sp_df["gene_b"].to_list()], dtype=np.int32)
        _append_evoatlas_cohort("evoatlas:scer_1011_copav", "scer", "pop", s_ga, s_gb, sp_df["z_pc_resid"].to_numpy().astype(np.float32))

    p_ec10_p = EVOATLAS_DIR / "popgen" / "ext_ecol_10k_pangenome_selection" / "pair_lineage_cooccurrence.parquet"
    if p_ec10_p.exists() and ("ecol", "bsub") in ext_lift_dfs:
        _assert_zero_sl_evoatlas_source(p_ec10_p)
        ep_df = pl.read_parquet(p_ec10_p, columns=["gene_a", "gene_b", "z_pc_resid"]).filter(pl.col("z_pc_resid").is_finite())
        ldf = ext_lift_dfs[("ecol", "bsub")]
        j = (
            ep_df.join(ldf.rename({"src_g": "gene_a", "gi": "ga"}), on="gene_a", how="inner")
            .join(ldf.rename({"src_g": "gene_b", "gi": "gb"}), on="gene_b", how="inner")
            .filter(pl.col("ga") != pl.col("gb"))
        )
        if j.height >= 256:
            _append_evoatlas_cohort("evoatlas:ecol_10k_pangenome:bsub", "bsub", "pop", j["ga"].to_numpy(), j["gb"].to_numpy(), j["z_pc_resid"].to_numpy().astype(np.float32))

    # 2D. Prokaryotic 62-organism RB-TnSeq co-fitness pairs + B. subtilis Koo 2017 multi-condition co-fitness
    p_rcf = EVOATLAS_DIR / "perturbation" / "ext_prok_rbtnseq_fitness_browser" / "cofitness_pairs.parquet"
    if p_rcf.exists():
        _assert_zero_sl_evoatlas_source(p_rcf)
        rcf_df = pl.read_parquet(
            p_rcf, columns=["locus_a", "locus_b", "cofit", "sys_a", "gene_a", "gene_uid_a", "sys_b", "gene_b", "gene_uid_b"]
        )
        # Fast dictionary cache from prokaryotic identifier -> target species gene IDs
        prok_uid_cache: dict[tuple[str, str, str, str], list[int]] = {}

        def _resolve_prok_bsub(uid: str, loc: str, sys_n: str, gn: str) -> list[int]:
            key = (uid, loc, sys_n, gn)
            res = prok_uid_cache.get(key)
            if res is not None:
                return res
            out_g = ext_uid_to_slb.get((uid, "bsub"), [])
            if not out_g and sys_n:
                out_g = ext_uid_to_slb.get((f"ecol:{sys_n}", "bsub"), [])
            if not out_g:
                og_k = prok_gene_to_og.get(uid) or prok_gene_to_og.get(loc) or (prok_gene_to_og.get(f"sym:{gn}") if gn else None)
                if og_k:
                    out_g = og_to_sp_gis.get(og_k, {}).get("bsub", [])[:2]
            if not out_g and gn:
                gi0 = sp_sym_to_gi.get(("bsub", gn))
                if gi0 is not None:
                    out_g = [gi0]
            prok_uid_cache[key] = out_g
            return out_g

        pos_map_bsub: dict[tuple[int, int], list[float]] = {}
        for la, lb, cf, sa_n, ga_n, ua, sb_n, gb_n, ub in zip(
            rcf_df["locus_a"].to_list(), rcf_df["locus_b"].to_list(), rcf_df["cofit"].to_list(),
            rcf_df["sys_a"].to_list(), rcf_df["gene_a"].to_list(), rcf_df["gene_uid_a"].to_list(),
            rcf_df["sys_b"].to_list(), rcf_df["gene_b"].to_list(), rcf_df["gene_uid_b"].to_list(),
        ):
            if cf is None or not math.isfinite(cf) or cf <= 0.0:
                continue
            ga_l = _resolve_prok_bsub(ua or "", la or "", sa_n or "", ga_n or "")
            if not ga_l:
                continue
            gb_l = _resolve_prok_bsub(ub or "", lb or "", sb_n or "", gb_n or "")
            if not gb_l:
                continue
            zv = 3.0 * math.atanh(min(0.99, float(cf)))
            for ia in ga_l:
                for ib in gb_l:
                    if ia != ib:
                        pk = (ia, ib) if ia < ib else (ib, ia)
                        pos_map_bsub.setdefault(pk, []).append(zv)

        if len(pos_map_bsub) >= 256:
            rng_cf = np.random.default_rng(7171)
            p_ga, p_gb, p_z = [], [], []
            tr_nodes: set[int] = set()
            va_nodes: set[int] = set()
            for (ia, ib), vlist in pos_map_bsub.items():
                sa_e = max(int(gene_splits[ia]), int(eff_splits[ia]))
                sb_e = max(int(gene_splits[ib]), int(eff_splits[ib]))
                if sa_e == 2 or sb_e == 2:
                    continue
                p_ga.append(ia)
                p_gb.append(ib)
                p_z.append(float(np.mean(vlist)))
                if sa_e == 0:
                    tr_nodes.add(ia)
                elif sa_e == 1:
                    va_nodes.add(ia)
                if sb_e == 0:
                    tr_nodes.add(ib)
                elif sb_e == 1:
                    va_nodes.add(ib)
            # Sample matched non-cofitness background pairs strictly within split==0 and within split==1
            tr_arr = np.array(sorted(tr_nodes), dtype=np.int32)
            va_arr = np.array(sorted(va_nodes), dtype=np.int32)
            pos_set = set(pos_map_bsub.keys())
            n_tr_pos = sum(
                1 for ia, ib in zip(p_ga, p_gb)
                if max(int(gene_splits[ia]), int(eff_splits[ia]), int(gene_splits[ib]), int(eff_splits[ib])) == 0
            )
            n_va_pos = len(p_ga) - n_tr_pos
            for pool_nodes, n_need in ((tr_arr, n_tr_pos), (va_arr, n_va_pos)):
                if len(pool_nodes) >= 32 and n_need > 0:
                    added = 0
                    tries = 0
                    while added < n_need and tries < n_need * 10:
                        ia = int(pool_nodes[int(rng_cf.integers(0, len(pool_nodes)))])
                        ib = int(pool_nodes[int(rng_cf.integers(0, len(pool_nodes)))])
                        tries += 1
                        if ia != ib:
                            pk = (ia, ib) if ia < ib else (ib, ia)
                            if pk not in pos_set:
                                pos_set.add(pk)
                                p_ga.append(pk[0])
                                p_gb.append(pk[1])
                                p_z.append(-1.2 + float(rng_cf.normal(0.0, 0.15)))
                                added += 1
            _append_evoatlas_cohort(
                "evoatlas:prok_rbtnseq_cofit:bsub", "bsub", "prok_cofit",
                np.asarray(p_ga, dtype=np.int32), np.asarray(p_gb, dtype=np.int32), np.asarray(p_z, dtype=np.float32),
            )

    # B. subtilis Koo 2017 signed co-fitness pairs (both positive co-fitness and negative anti-cofitness!)
    if len(bridge["bsub_cofit1_gids"]) >= 128:
        b_gids = bridge["bsub_cofit1_gids"].astype(np.int32)
        b_mat = bridge["bsub_cofit1_mat"].astype(np.float32)
        gram_k = b_mat @ b_mat.T
        iu, ju = np.triu_indices(len(b_gids), k=1)
        r_vals = gram_k[iu, ju]
        sig = np.abs(r_vals) >= 0.35
        if int(sig.sum()) >= 512:
            _append_evoatlas_cohort(
                "evoatlas:bsub_koo2017_cofit", "bsub", "prok_cofit",
                b_gids[iu[sig]], b_gids[ju[sig]], (3.0 * np.arctanh(np.clip(r_vals[sig], -0.98, 0.98))).astype(np.float32),
            )

    evo_data = {
        "gene_a": np.concatenate(ga_parts, axis=0),
        "gene_b": np.concatenate(gb_parts, axis=0),
        "species_id": np.concatenate(sp_parts, axis=0),
        "cohort_id": np.concatenate(cid_parts, axis=0),
        "y_z": np.concatenate(yz_parts, axis=0),
        "is_dep": np.concatenate(dep_parts, axis=0),
        "splits": np.concatenate(spl_parts, axis=0),
    }
    np.savez(CACHE_DIR / "evo_ko.npz", **evo_data)
    sg_meta = _build_evo_subgraphs(evo_data, evo_meta, gene_splits, eff_splits)
    tot_tr = sum(x["n_train"] for x in evo_meta)
    tot_va = sum(x["n_val"] for x in evo_meta)
    return evo_meta, tot_tr, tot_va, sg_meta


def _pack_pheno_corpus(
    key_to_i: dict[tuple[str, str], int],
    gene_splits: np.ndarray,
    bridge: dict[str, Any],
) -> dict[str, Any]:
    """Pack legacy mutant phenotype ontologies + convergent PhyloG2P evolutionary traits (strictly split != 2)."""
    eff_splits = bridge["eff_splits"]
    sp_sym_to_gi = bridge["sp_sym_to_gi"]
    slb_orth_map = bridge["slb_orth_map"]
    og_to_sp_gis = bridge["og_to_sp_gis"]
    afdb_rep_to_og = bridge["afdb_rep_to_og"]

    per_sp_cap = N_LEGACY_PHENO_CAP // len(PHENO_CORPORA)
    term_vocab: list[str] = []
    term_to_id: dict[str, int] = {}
    gene_terms: dict[int, set[int]] = {}
    gene_sp: dict[int, int] = {}
    legacy_genes: set[int] = set()

    # 1. Legacy mutant phenotype ontology terms first (indices 0 .. n_legacy_terms - 1)
    for _, sp, _ in PHENO_CORPORA:
        sets = _load_phenotype_sets(sp)
        t_cnt: dict[str, int] = {}
        for g, ts in sets.items():
            gi = key_to_i.get((sp, g))
            if gi is not None and int(gene_splits[gi]) == 0 and int(eff_splits[gi]) == 0:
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
            if gi is None or int(gene_splits[gi]) == 2 or int(eff_splits[gi]) == 2:
                continue
            tids = {term_to_id[f"{sp}:{t}"] for t in ts if f"{sp}:{t}" in term_to_id}
            if tids:
                gene_terms.setdefault(gi, set()).update(tids)
                gene_sp[gi] = SP_TO_ID[sp]
                legacy_genes.add(gi)

    n_legacy_terms = len(term_vocab)

    # 2. Convergent PhyloG2P trait associations mapped onto all 7 SLB species (remaining vocabulary budget)
    trait_budget = max(0, N_PHENO_TERMS - n_legacy_terms)
    p_traits_dir = EVOATLAS_DIR / "unified" / "facts" / "trait_associations"
    if trait_budget >= 32 and p_traits_dir.exists():
        sp_trait_hits: dict[str, dict[str, set[int]]] = {sp: {} for sp in SPECIES_LIST}
        for p_part in sorted(p_traits_dir.rglob("*.parquet")):
            _assert_zero_sl_evoatlas_source(p_part)
            tdf = (
                pl.scan_parquet(p_part)
                .filter(pl.col("t_stat").is_finite() & (pl.col("t_stat").abs() >= 2.5))
                .select(["cohort_id", "trait", "entity_uid", "symbol", "t_stat"])
                .collect()
            )
            for cid_t, tr_n, euid, sym, t_st in zip(
                tdf["cohort_id"].to_list(), tdf["trait"].to_list(),
                tdf["entity_uid"].to_list(), tdf["symbol"].to_list(), tdf["t_stat"].to_list(),
            ):
                sgn = "pos" if float(t_st) > 0 else "neg"
                t_label = f"phylog2p:{cid_t}:{tr_n}:{sgn}"
                if cid_t in ("toga2_mammals", "ext_phylog2p_mammals", "toga2_birds", "ext_phylog2p_birds", "toga2_pondturtle"):
                    gi = sp_sym_to_gi.get(("human", str(sym or euid or "")))
                    if gi is not None:
                        sp_trait_hits["human"].setdefault(t_label, set()).add(gi)
                        for mgi in slb_orth_map.get((gi, "mmus"), ()):
                            sp_trait_hits["mmus"].setdefault(t_label, set()).add(mgi)
                elif cid_t in ("y1000_yeasts", "ext_phylog2p_yeasts_ecology"):
                    gi = sp_sym_to_gi.get(("scer", str(euid or ""))) or sp_sym_to_gi.get(("scer", str(sym or "")))
                    if gi is not None:
                        sp_trait_hits["scer"].setdefault(t_label, set()).add(gi)
                        for sgi in slb_orth_map.get((gi, "spom"), ()):
                            sp_trait_hits["spom"].setdefault(t_label, set()).add(sgi)
                elif cid_t in ("y1000_pan_orthogroups", "prok_trait_cog2024_phylo_g2p", "prok_trait_eggnog5_bacteria_g2p", "prok_trait_eggnog5_archaea_g2p"):
                    sp_d = og_to_sp_gis.get(str(euid or ""))
                    if sp_d:
                        for sp_k, gis in sp_d.items():
                            if len(gis) <= 6:
                                sp_trait_hits[sp_k].setdefault(t_label, set()).update(gis)
                elif cid_t == "fold_afdb_pan_life_evolution":
                    og_k = afdb_rep_to_og.get(str(euid or ""), "")
                    sp_d = og_to_sp_gis.get(og_k) if og_k else None
                    if sp_d:
                        for sp_k, gis in sp_d.items():
                            if len(gis) <= 6:
                                sp_trait_hits[sp_k].setdefault(t_label, set()).update(gis)

        per_sp_trait_cap = max(32, trait_budget // len(SPECIES_LIST) + 24)
        cand_by_sp: list[tuple[int, str, str, set[int]]] = []
        for sp in SPECIES_LIST:
            ranked_sp: list[tuple[int, str, set[int]]] = []
            for t_lab, gset in sp_trait_hits[sp].items():
                n_tr_g = sum(1 for gi in gset if int(gene_splits[gi]) == 0 and int(eff_splits[gi]) == 0)
                if 10 <= n_tr_g <= 1500:
                    ranked_sp.append((n_tr_g, t_lab, gset))
            ranked_sp.sort(key=lambda x: -x[0])
            for rank_i, (n_tr_g, t_lab, gset) in enumerate(ranked_sp[:per_sp_trait_cap]):
                # Round-robin priority across species so bsub/human/dmel/yeast all get balanced trait slots
                cand_by_sp.append((rank_i * 10000 - n_tr_g, sp, t_lab, gset))
        cand_by_sp.sort(key=lambda x: x[0])

        for _, sp, t_lab, gset in cand_by_sp:
            if len(term_vocab) >= N_PHENO_TERMS:
                break
            key = f"{sp}:{t_lab}"
            if key in term_to_id:
                continue
            tid = len(term_vocab)
            term_to_id[key] = tid
            term_vocab.append(key)
            for gi in gset:
                if int(gene_splits[gi]) == 2 or int(eff_splits[gi]) == 2:
                    continue
                gene_terms.setdefault(gi, set()).add(tid)
                gene_sp[gi] = SP_TO_ID[sp]

    n_terms = len(term_vocab)
    if not gene_terms or n_terms < 16:
        return {"n_terms": 0, "n_legacy_terms": 0, "n_train_genes": 0, "n_val_genes": 0}

    gids = np.array(sorted(gene_terms.keys()), dtype=np.int32)
    sps = np.array([gene_sp[int(g)] for g in gids], dtype=np.int8)
    spls = np.array([max(int(gene_splits[int(g)]), int(eff_splits[int(g)])) for g in gids], dtype=np.int8)
    assert np.all(spls != 2) and np.all(gene_splits[gids[spls == 0]] == 0), "Zero-leakage violation in pheno_multilabel!"
    is_leg = np.array([1 if int(g) in legacy_genes else 0 for g in gids], dtype=np.uint8)
    indptr = np.zeros(len(gids) + 1, dtype=np.int32)
    flat_t: list[int] = []
    for i, g in enumerate(gids):
        ts = sorted(gene_terms[int(g)])
        flat_t.extend(ts)
        indptr[i + 1] = len(flat_t)

    term_sp = np.array([SP_TO_ID[t.split(":", 1)[0]] for t in term_vocab], dtype=np.int8)
    np.savez(
        CACHE_DIR / "pheno_multilabel.npz",
        gene_ids=gids,
        species_id=sps,
        splits=spls,
        is_legacy_gene=is_leg,
        n_legacy_terms=np.array(n_legacy_terms, dtype=np.int32),
        indptr=indptr,
        term_ids=np.asarray(flat_t, dtype=np.int16),
        term_species=term_sp,
    )
    (CACHE_DIR / "pheno_vocab.json").write_text(json.dumps(term_vocab))
    return {
        "n_terms": int(n_terms),
        "n_legacy_terms": int(n_legacy_terms),
        "n_phylog2p_terms": int(n_terms - n_legacy_terms),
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
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "corpora").mkdir(exist_ok=True)
    (CACHE_DIR / "viab").mkdir(exist_ok=True)
    (CACHE_DIR / "full_fms").mkdir(exist_ok=True)

    # 1. Gather complete multi-species gene vocabulary across orthogroup splits, outcomes & evo cohorts
    gene_set: set[tuple[str, str]] = set()
    fam_df = load_families()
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

    for sc_dir_name, _, sp_hint in SINGLE_CELL_CORPORA:
        cp = out_dir / sc_dir_name
        if not (cp / "counts.npz").exists():
            continue
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp in SP_TO_ID and "gene" in var.columns:
            for g in var["gene"].drop_nulls().to_list():
                gene_set.add((vsp, g))
        osp = obs["species"][0] if "species" in obs.columns and obs.height > 0 else sp_hint
        if osp in SP_TO_ID:
            for gcol in ("gene_a", "gene_b"):
                if gcol in obs.columns:
                    for g in obs[gcol].drop_nulls().to_list():
                        gene_set.add((osp, g))

    for vname, sp_hint in VIAB_CORPORA:
        vp = out_dir / (vname[:-5] if vname.endswith("_cond") else vname)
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

    # Strict cross-species / alias / compact-paralog split guard frozen BEFORE any SVD or scaler is fitted
    eff_splits_init = _build_strict_eff_splits(gene_keys, key_to_i, gene_splits)
    bridge = _build_evoatlas_bridge_and_features(
        gene_keys, key_to_i, species_ids, gene_splits, eff_splits_init, eff_splits_init == 0
    )
    eff_splits = bridge["eff_splits"]
    fit_mask = eff_splits == 0

    print(
        f"[corpus] Gene universe: {n_genes:,d} genes across {len(SPECIES_LIST)} species "
        f"(raw train={int((gene_splits==0).sum()):,d}, eff_fit={int(fit_mask.sum()):,d}, "
        f"val={int((eff_splits==1).sum()):,d}, test={int((eff_splits==2).sum()):,d})"
    )

    # 2. Build basal cell-state bank strictly fitted on `eff_splits == 0`
    cell_bank, alias_to_cidx = _build_cell_state_bank(key_to_i, eff_splits, n_genes)
    np.savez(
        CACHE_DIR / "cell_states.npz",
        cell_x0=cell_bank["cell_x0"],
        cell_lineage_id=cell_bank["cell_lineage_id"],
        cell_lesion_indptr=cell_bank["cell_lesion_indptr"],
        cell_lesion_gids=cell_bank["cell_lesion_gids"],
        cell_focal_gids=cell_bank["cell_focal_gids"],
        cell_focal_types=cell_bank["cell_focal_types"],
        gene_to_hslot=cell_bank["gene_to_hslot"],
        cell_dosage_i8=cell_bank["cell_dosage_i8"],
    )
    (CACHE_DIR / "cell_alias_map.json").write_text(json.dumps(alias_to_cidx))
    n_les_cells = int((np.diff(cell_bank["cell_lesion_indptr"]) > 0).sum())
    print(
        f"[corpus] Cell-state bank: {cell_bank['n_cells']-1} human lines, {cell_bank['n_lineages']-1} lineages, "
        f"{n_les_cells} cells with eff_fit lesions ({len(cell_bank['cell_lesion_gids']):,d})"
    )

    # 3. Universal cross-species embeddings + lossless full-resolution FP16 cache (strictly `fit_mask`)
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
    evo2_64, evo2_cov = _load_center_save_shared("evo2_1b_tss", ("evo2_1b_tss",), 64)
    nt2_64, nt2_cov = _load_center_save_shared("nt2_500m_tx", ("nt2_500m_tx",), 64)

    # Save `esm2_3b` full-res FM + inductive `fit_mask`-anchor graph SVDs (`ppi_spec`, `ppi_emb`, `string_spec`)
    raw_e2, cov_e2 = _load_raw_views_merged(("esm2_3b",), key_to_i, n_genes)
    _save_full_fm_fp16(fm_dir, "esm2_3b", _center_unit_by_species(raw_e2, cov_e2, fit_mask, species_ids), cov_e2)
    del raw_e2

    ppi_anc_64, ppi_anc_cov = _fit_raw_graph_anchor_svd("ppi", key_to_i, gene_keys, n_genes, species_ids, fit_mask, 64)
    ppi_anc_128, ppi_anc128_cov = _fit_raw_graph_anchor_svd("ppi", key_to_i, gene_keys, n_genes, species_ids, fit_mask, 128)
    str_anc_64, str_anc_cov = _fit_raw_graph_anchor_svd("string", key_to_i, gene_keys, n_genes, species_ids, fit_mask, 64)
    _save_full_fm_fp16(fm_dir, "ppi_spec", ppi_anc_64, ppi_anc_cov)
    _save_full_fm_fp16(fm_dir, "ppi_emb", ppi_anc_128, ppi_anc128_cov)
    _save_full_fm_fp16(fm_dir, "string_spec", str_anc_64, str_anc_cov)
    del ppi_anc_128

    ann_univ_64, ann_univ_cov = _fit_raw_sparse_tfidf_svd(
        ("interpro.parquet", "pfam.parquet", "ortho_groups.parquet", "ec.parquet", "rhea.parquet"),
        key_to_i, n_genes, species_ids, fit_mask, 64, per_species=False,
    )

    # AlphaFold 3D structural descriptors (17d standardized on fit_mask genes)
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

    # 4. Inductive 1-hop & 2-hop biological graph context strictly aggregated from `fit_mask` neighbors!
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
        fit_sp_m = fit_mask[sp_idx].astype(np.float32)[:, None]

        A_ppi = _norm_adj(n_sp, load_pair_edges(sp, "ppi"), g2local)
        A_str = _norm_adj(n_sp, load_pair_edges(sp, "string"), g2local)
        para_edges = load_pair_edges(sp, "paralog")
        diam_edges = load_pair_edges(sp, "diamond")
        merged_para = dict(para_edges)
        for k, v in diam_edges.items():
            merged_para[k] = max(merged_para.get(k, 0.0), v)
        A_para = _norm_adj(n_sp, merged_para, g2local)

        # Mask neighbor messages strictly to `fit_sp_m` so val/test genes never pass messages to each other
        b96_fit = base_96[sp_idx] * fit_sp_m
        b64_fit = base_64[sp_idx] * fit_sp_m
        ppi_ctx[sp_idx] = _l2_norm(A_ppi @ b96_fit)
        str_ctx[sp_idx] = _l2_norm(A_str @ b96_fit)
        para_ctx[sp_idx] = _l2_norm(A_para @ b64_fit)
        hop1_fit = (A_ppi @ b64_fit) * fit_sp_m
        hop2_ctx[sp_idx] = _l2_norm(0.5 * (A_ppi @ hop1_fit) + 0.5 * (A_para @ hop1_fit))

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
        qwen_cov, medcpt_cov, tf_euk_cov, dna_gen_cov, evo2_cov, nt2_cov, ann_univ_cov, af_cov,
    ], axis=1).astype(np.float32)

    # Strictly pure sequence + structure + transcriptome + physical-network universal representation
    # (ZERO `phylo_odb`, `loss_euk`, `evo_fba`, or pre-baked EvoAtlas embeddings!)
    univ_blocks = [
        ("esmc", esmc_192), ("prott5", prott5_128), ("saprot", saprot_96), ("ankh3", ankh3_64),
        ("harrier", harrier_96), ("qwen", qwen_128), ("medcpt", medcpt_64), ("tf_euk", tf_euk_128),
        ("dna_gen", dna_gen_64), ("evo2", evo2_64), ("nt2", nt2_64), ("ann_univ", ann_univ_64),
        ("af", af_mat), ("stab_parafam", stab_parafam),
        ("ppi_ctx", ppi_ctx), ("str_ctx", str_ctx), ("para_ctx", para_ctx), ("hop2_ctx", hop2_ctx),
        ("deg", deg_feats), ("cov", cov_flags),
        ("evoatlas_univ", bridge["evoatlas_univ_12"]), ("evoatlas_univ_cov", bridge["evoatlas_univ_cov_4"]),
    ]
    univ_slices: dict[str, list[int]] = {}
    off = 0
    for bname, arr in univ_blocks:
        univ_slices[bname] = [off, off + arr.shape[1]]
        off += arr.shape[1]
    X_univ = np.concatenate([a for _, a in univ_blocks], axis=1).astype(np.float32)

    # 6. Per-species rich representation fitted strictly from raw tables on `fit_mask` (zero pre-baked SVDs!)
    def _load_center_save_spec(fm_name: str, views: tuple[str, ...], n_comp: int) -> np.ndarray:
        raw, cov = _load_raw_views_merged(views, key_to_i, n_genes)
        cent = _center_unit_by_species(raw, cov, fit_mask, species_ids)
        del raw
        _save_full_fm_fp16(fm_dir, fm_name, cent, cov)
        svd_p = _fit_per_species_svd_centered(cent, cov, species_ids, fit_mask, n_comp)
        del cent
        return svd_p

    go_64, _ = _fit_raw_sparse_tfidf_svd(
        ("go.parquet", "reactome.parquet", "kegg.parquet", "complexes.parquet", "uniprot_kw.parquet", "loc.parquet"),
        key_to_i, n_genes, species_ids, fit_mask, 64, per_species=True,
    )
    dom_32, _ = _fit_raw_sparse_tfidf_svd(
        ("interpro.parquet", "pfam.parquet", "tf_targets.parquet"),
        key_to_i, n_genes, species_ids, fit_mask, 32, per_species=True,
    )
    ppi_spec_64 = ppi_anc_64

    expr1_64 = _fit_raw_expr_atlas_svd([
        ("human", "expr_gtex"), ("scer", "expr_scer_ymc"), ("spom", "expr_spom_cellcycle"),
        ("cele", "expr_cele_modencode"), ("dmel", "expr_dmel_fca_full"),
        ("mmus", "expr_mmus_tissue"), ("bsub", "expr_bsub_growth"),
    ], key_to_i, n_genes, fit_mask, 64)

    expr2_64 = _fit_raw_expr_atlas_svd([
        ("human", "expr_hsap_dev"), ("scer", "expr_scer_isolates"), ("spom", "expr_spom_segregants"),
        ("cele", "expr_cele_packer2019"), ("dmel", "expr_dmel_flyatlas2"),
        ("mmus", "expr_mmus_dev"),
    ], key_to_i, n_genes, fit_mask, 64)

    expr3_32 = _fit_raw_expr_atlas_svd([
        ("human", "expr_ts"), ("scer", "expr_scer_chemostat"), ("spom", "expr_spom_abundance"),
        ("cele", "expr_cele_cengen"), ("dmel", "expr_dmel_embryo_sc"), ("mmus", "expr_tms"),
    ], key_to_i, n_genes, fit_mask, 32)

    state_128 = _load_center_save_spec("state_se600m", ("state_se600m",), 128)
    tahoe_128 = _load_center_save_spec("tahoe_x1_3b", ("tahoe_x1_3b",), 128)
    gf_96 = _load_center_save_spec("geneformer_v2", ("geneformer_v2",), 96)
    tf_sap_128 = _load_center_save_spec(
        "tf_sapiens",
        ("transcriptformer_sapiens", "transcriptformer_metazoa", "transcriptformer_metazoa_ood", "transcriptformer_metazoa_scer"),
        128,
    )
    scc_96 = _load_center_save_spec("scconcept_multi", ("scconcept_multi",), 96)
    gcomp_64 = _load_center_save_spec("genecompass", ("genecompass",), 64)
    scgpt_64 = _load_center_save_spec("scgpt", ("scgpt",), 64)
    stack_64 = _load_center_save_spec("stack_large", ("stack_large",), 64)
    niche_64 = _load_center_save_spec("nicheformer", ("nicheformer",), 64)

    raw_uce, cov_uce = _load_raw_views_merged(("uce",), key_to_i, n_genes)
    _save_full_fm_fp16(fm_dir, "uce", _center_unit_by_species(raw_uce, cov_uce, fit_mask, species_ids), cov_uce)
    del raw_uce
    scy_64 = _load_center_save_spec("scyeast_g2v", ("scyeast_g2v",), 64)
    m_scer = species_ids == SP_TO_ID["scer"]
    scgpt_64[m_scer] = scy_64[m_scer]

    bmfm_48 = np.zeros((n_genes, 48), dtype=np.float32)
    bmfm_p = DATA_DIR / "features" / "scfm_bmfm_llama_47m_wced.parquet"
    if bmfm_p.exists():
        bdf_m = pl.read_parquet(bmfm_p, columns=["species", "gene_id", "emb"])
        b_raw = np.zeros((n_genes, 384), dtype=np.float32)
        b_cov = np.zeros(n_genes, dtype=np.float32)
        for sp_b, g_b, v_b in zip(bdf_m["species"].to_list(), bdf_m["gene_id"].to_list(), bdf_m["emb"].to_list()):
            gi_b = key_to_i.get((sp_b, g_b)) if (sp_b in SP_TO_ID and g_b) else None
            if gi_b is not None and v_b is not None and len(v_b) == 384:
                arr_b = np.nan_to_num(np.asarray(v_b, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                nm_b = float(np.linalg.norm(arr_b))
                if nm_b > 1e-8:
                    b_raw[gi_b] = arr_b / nm_b
                    b_cov[gi_b] = 1.0
        b_cent = _center_unit_by_species(b_raw, b_cov, fit_mask, species_ids)
        bmfm_48 = _fit_per_species_svd_centered(b_cent, b_cov, species_ids, fit_mask, 48)
        del b_raw, b_cent

    # Strictly zero `evo_sp_a`, `evo_sp_b`, `pheno_sp`, or pre-baked EvoAtlas embeddings in `X_spec`!
    spec_blocks = [
        ("go", go_64), ("dom", dom_32), ("ppi_spec", ppi_spec_64),
        ("expr1", expr1_64), ("expr2", expr2_64), ("expr3", expr3_32),
        ("state", state_128), ("tahoe", tahoe_128), ("gf", gf_96),
        ("tf_sap", tf_sap_128), ("scconcept", scc_96), ("genecompass", gcomp_64), ("scgpt", scgpt_64),
        ("stack", stack_64), ("niche", niche_64), ("bmfm", bmfm_48),
        ("evoatlas_spec", bridge["evoatlas_spec_16"]),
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
    np.save(CACHE_DIR / "eff_splits.npy", eff_splits)
    pl.DataFrame({
        "gene_idx": np.arange(n_genes, dtype=np.int32),
        "species": [sp for sp, _ in gene_keys],
        "gene_id": [g for _, g in gene_keys],
        "split": gene_splits,
        "eff_split": eff_splits,
    }).write_parquet(CACHE_DIR / "genes.parquet")
    print(f"[corpus] Saved leak-free gene features + full-res FMs: X_univ={X_univ.shape}, X_spec={X_spec.shape} in {time.perf_counter()-t0:.1f}s")

    # 7. Pack standardized FP16 perturbation trajectories (strictly `eff_splits != 2`) + quality/landmark weights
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

        fspace_list = var["feature_space"].to_list() if "feature_space" in var.columns else [None] * var.height
        has_lincs_fspace = sum(1 for x in fspace_list if str(x or "") == "landmark") >= 500
        col_keep, col_gids, col_prior_w, col_is_lm = [], [], [], []
        seen_c: set[int] = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = key_to_i.get((vsp, g)) if g else None
            if gi is not None and gi not in seen_c:
                fs_s = str(fspace_list[ci] or "")
                # Drop low-accuracy LINCS 'inferred' noise columns; retain all directly measured landmarks + best inferred
                if has_lincs_fspace and fs_s == "inferred":
                    continue
                seen_c.add(gi)
                col_keep.append(ci)
                col_gids.append(gi)
                is_lm = fs_s == "landmark"
                col_is_lm.append(is_lm)
                col_prior_w.append(2.5 if is_lm else 1.0)
        if len(col_keep) < 32:
            continue
        col_keep_arr = np.asarray(col_keep, dtype=np.int32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)
        col_prior_arr = np.asarray(col_prior_w, dtype=np.float32)
        col_is_lm_arr = np.asarray(col_is_lm, dtype=bool)

        ga_list = obs["gene_a"].to_list() if "gene_a" in obs.columns else [None] * obs.height
        gb_list = obs["gene_b"].to_list() if "gene_b" in obs.columns else [None] * obs.height
        pt_list = obs["pert_type"].to_list() if "pert_type" in obs.columns else [None] * obs.height
        drug_list = obs["drug"].to_list() if "drug" in obs.columns else [None] * obs.height
        dose_list = obs["dose_um"].to_list() if "dose_um" in obs.columns else [0.0] * obs.height
        cell_list = obs["cell"].to_list() if "cell" in obs.columns else [cname] * obs.height

        # Optional per-row experimental signal quality indicators (strictly for loss weighting, never input!)
        is_lincs_corp = cname.startswith("lincs_")
        ncells_l = obs["n_cells"].to_list() if "n_cells" in obs.columns else [None] * obs.height
        nsigs_l = obs["n_sigs"].to_list() if "n_sigs" in obs.columns else [None] * obs.height
        tas_l = obs["tas"].to_list() if "tas" in obs.columns else [None] * obs.height
        enp_l = obs["energy_p"].to_list() if "energy_p" in obs.columns else [None] * obs.height
        ndead_l = obs["n_de_ad"].to_list() if "n_de_ad" in obs.columns else (obs["n_degs"].to_list() if "n_degs" in obs.columns else [None] * obs.height)
        nresp_l = obs["n_resp"].to_list() if "n_resp" in obs.columns else [None] * obs.height

        row_keep, row_targets, row_modes, row_doses, row_ctxs, row_cidxs, row_splits, row_weights = [], [], [], [], [], [], [], []
        for ri in range(obs.height):
            pt = str(pt_list[ri] or "").lower()
            if pt == "control":
                continue
            tgs: list[int] = []
            rmode = mode
            if mode == MODE_DRUG:
                dn = drug_list[ri]
                if dn:
                    for lk in _drug_lookup_keys(str(dn)):
                        if lk in drug_targets:
                            for tg in drug_targets[lk]:
                                gi = key_to_i.get((osp, tg))
                                if gi is not None and gi not in tgs:
                                    tgs.append(gi)
                            if tgs:
                                break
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
            splits_t = [int(eff_splits[g]) for g in tgs]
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

            rw = 1.0
            if is_lincs_corp:
                # In LINCS, n_cells == n_sigs (median 2 replicates); weight continuously by TAS & replicate count
                if tas_l[ri] is not None and math.isfinite(float(tas_l[ri])):
                    rw *= 0.20 + 2.60 * float(np.clip(float(tas_l[ri]), 0.0, 1.0))
                if nsigs_l[ri] is not None and math.isfinite(float(nsigs_l[ri])):
                    rw *= float(np.clip(math.sqrt(max(float(nsigs_l[ri]), 1.0) / 2.0), 0.70, 1.80))
            else:
                if tas_l[ri] is not None and math.isfinite(float(tas_l[ri])):
                    rw *= 0.25 + 2.25 * float(np.clip(float(tas_l[ri]), 0.0, 1.0))
                if ncells_l[ri] is not None and math.isfinite(float(ncells_l[ri])):
                    rw *= float(np.clip(math.sqrt(max(float(ncells_l[ri]), 4.0) / 40.0), 0.40, 2.00))
                elif nsigs_l[ri] is not None and math.isfinite(float(nsigs_l[ri])):
                    rw *= float(np.clip(math.sqrt(max(float(nsigs_l[ri]), 1.0) / 3.0), 0.50, 1.80))
            if enp_l[ri] is not None and math.isfinite(float(enp_l[ri])):
                rw *= 0.30 + 0.70 * math.exp(-max(0.0, float(enp_l[ri])) / 0.08)
            if ndead_l[ri] is not None and math.isfinite(float(ndead_l[ri])):
                rw *= 0.55 + 0.45 * min(3.0, math.log1p(max(0.0, float(ndead_l[ri]))) / 3.0)
            elif nresp_l[ri] is not None and math.isfinite(float(nresp_l[ri])):
                rw *= 0.55 + 0.45 * min(3.0, math.log1p(max(0.0, float(nresp_l[ri]))) / 3.0)

            row_keep.append(ri)
            row_targets.append(pad)
            row_modes.append(rmode)
            row_doses.append(dose_f)
            row_ctxs.append(context_vocab[ctx_str])
            row_cidxs.append(cidx)
            row_splits.append(rsplit)
            row_weights.append(float(np.clip(rw, 0.20, 3.0)))

        if len(row_keep) < 8:
            continue
        row_keep_arr = np.asarray(row_keep, dtype=np.int32)
        row_splits_arr = np.asarray(row_splits, dtype=np.int8)
        row_cidxs_arr = np.asarray(row_cidxs, dtype=np.int32)
        rw_arr = np.asarray(row_weights, dtype=np.float32)
        tr_pos = np.flatnonzero(row_splits_arr == 0)
        va_pos = np.flatnonzero(row_splits_arr == 1)
        if len(tr_pos) < 4:
            continue
        rw_arr /= max(float(rw_arr[tr_pos].mean()), 1e-4)

        rng_s = np.random.default_rng(cid)
        samp_r = tr_pos[rng_s.choice(len(tr_pos), size=min(384, len(tr_pos)), replace=False)]
        sample_full_c = np.asarray(X_raw[row_keep_arr[samp_r]][:, col_keep_arr], dtype=np.float32)
        fin = sample_full_c[np.isfinite(sample_full_c)]
        if len(fin) < 64:
            continue
        c_mu, c_sd = float(np.mean(fin)), float(np.std(fin))
        if c_sd < 1e-6:
            continue
        col_sd_raw = np.nan_to_num(np.nanstd((sample_full_c - c_mu) / c_sd, axis=0), nan=0.5).astype(np.float32)
        # On LINCS, keep all 978 directly measured landmarks + top 2,048 highest-signal best-inferred columns (strictly on tr_pos)
        if has_lincs_fspace and len(col_keep_arr) > 3026:
            lm_idx = np.flatnonzero(col_is_lm_arr)
            bi_idx = np.flatnonzero(~col_is_lm_arr)
            n_bi = max(0, 3026 - len(lm_idx))
            if len(bi_idx) > n_bi:
                top_bi = bi_idx[np.argsort(-col_sd_raw[bi_idx])[:n_bi]]
                sub_c = np.sort(np.concatenate([lm_idx, top_bi]))
                col_keep_arr = col_keep_arr[sub_c]
                col_gids_arr = col_gids_arr[sub_c]
                col_prior_arr = col_prior_arr[sub_c]
                col_sd_raw = col_sd_raw[sub_c]
        col_sd_tr = np.clip(col_sd_raw, 0.20, 2.50).astype(np.float32)
        col_w = (col_sd_tr * col_prior_arr).astype(np.float32)
        col_w /= max(float(col_w.mean()), 1e-4)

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
            col_weights=col_w,
            targets=np.asarray(row_targets, dtype=np.int32),
            modes=np.asarray(row_modes, dtype=np.int8),
            doses=np.asarray(row_doses, dtype=np.float32),
            ctxs=np.asarray(row_ctxs, dtype=np.int32),
            cell_idxs=row_cidxs_arr,
            row_weights=rw_arr,
            splits=row_splits_arr,
        )
        pert_meta.append({
            "name": cname, "corpus_id": cid, "species": osp, "species_id": SP_TO_ID[osp],
            "n_rows": int(n_r), "n_train": int(len(tr_pos)), "n_val": int(len(va_pos)),
            "n_cols": int(n_c), "n_mapped_cells": int((row_cidxs_arr > 0).sum()),
            "has_disp": False, "mu": c_mu, "sd": c_sd,
        })
        tot_tr_rows += len(tr_pos)
        tot_va_rows += len(va_pos)
        tot_entries += n_r * n_c
        tot_pert_mapped_cells += int((row_cidxs_arr > 0).sum())

    sc_meta, sc_tr, sc_va, sc_ent, sc_mapped = _pack_single_cell_pert_corpora(
        key_to_i, eff_splits, alias_to_cidx, context_vocab, start_cid=len(PERT_CORPORA)
    )
    pert_meta.extend(sc_meta)
    tot_tr_rows += sc_tr
    tot_va_rows += sc_va
    tot_entries += sc_ent
    tot_pert_mapped_cells += sc_mapped

    print(
        f"[corpus] Packed {len(pert_meta)} perturbation corpora ({len(sc_meta)} single-cell w/ dispersion): "
        f"{tot_tr_rows:,d} train + {tot_va_rows:,d} val ({tot_pert_mapped_cells:,d} with x0, {tot_entries/1e9:.2f}B readouts) "
        f"in {time.perf_counter()-t0:.1f}s"
    )

    # 7b. Pack matched double-KO transcriptional epistasis triples (A, B, A+B) + viable observation manifold
    pert_epi_meta = _pack_pert_epi_triples(key_to_i, eff_splits, alias_to_cidx)
    obs_state_meta = _pack_obs_state_manifold(key_to_i, eff_splits)
    print(
        f"[corpus] Packed {len(pert_epi_meta)} double-KO transcriptional epistasis corpora "
        f"({sum(x['n_train'] for x in pert_epi_meta)} train + {sum(x['n_val'] for x in pert_epi_meta)} val triples) "
        f"& {obs_state_meta['tot_states']:,d} viable unperturbed cell/tissue states"
    )

    # 8. Pack standardized FP16 viability landscapes (dense + aligned universal-basis split-half cond_vecs + GEMs + EvoAtlas)
    svd_cond = TruncatedSVD(n_components=COND_VEC_DIM, random_state=0).fit(X_univ[fit_mask])
    cond_gene_basis = svd_cond.transform(X_univ).astype(np.float32)
    cb_nrm = np.linalg.norm(cond_gene_basis, axis=1, keepdims=True)
    cond_gene_basis = np.where(cb_nrm > 1e-6, cond_gene_basis / np.maximum(cb_nrm, 1e-6), 0.0).astype(np.float32)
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
                if gi is not None and int(eff_splits[gi]) == 0 and np.isfinite(v):
                    pmap[gi] = float(v)
            ref_viab_profiles[ref_sp] = pmap

    viab_meta: list[dict[str, Any]] = []
    tot_v_entries = 0
    vid_cur = 0
    for vname, sp_hint in VIAB_CORPORA:
        is_cond_split = vname.endswith("_cond")
        base_vname = vname[:-5] if is_cond_split else vname
        vp = out_dir / base_vname
        if not (vp / "X.npy").exists():
            continue
        X_raw = np.load(vp / "X.npy", mmap_mode="r")
        obs = pl.read_parquet(vp / "obs.parquet")
        var = pl.read_parquet(vp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp not in SP_TO_ID:
            continue

        is_orcs = base_vname.startswith("orcs_")
        if is_orcs:
            keep_rows = np.ones(obs.height, dtype=bool)
            if "is_gi" in obs.columns:
                keep_rows &= ~obs["is_gi"].fill_null(False).to_numpy()
            if "screen_type" in obs.columns:
                st = obs["screen_type"].fill_null("").to_list()
                keep_rows &= np.array([s in ("Negative Selection", "Positive and Negative Selection") for s in st], dtype=bool)
            if base_vname in ("orcs_human", "orcs_mouse") and "condition" in obs.columns and "phenotype" in obs.columns:
                cond_s = obs["condition"].fill_null("-").to_list()
                phen_s = [str(p or "").lower().strip() for p in obs["phenotype"].to_list()]
                is_base = np.array([c == "-" and p in ("cell proliferation", "viability") for c, p in zip(cond_s, phen_s)], dtype=bool)
                keep_rows &= (~is_base) if is_cond_split else is_base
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
            gs = int(eff_splits[gi])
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
            blk_f32 = np.asarray(norm_rows, dtype=np.float32)
            v_mu, v_sd = 0.0, 1.0
        else:
            fin = blk[:, tr_cols]
            fin = fin[np.isfinite(fin)]
            if len(fin) < 64:
                continue
            v_mu, v_sd = float(np.mean(fin)), float(np.std(fin))
            if v_sd < 1e-6:
                continue
            blk_f32 = np.where(np.isfinite(blk), np.clip((blk - v_mu) / v_sd, -8.0, 8.0), np.nan).astype(np.float32)

        cond_a, cond_b, has_cv = _compute_split_half_cond_vecs(blk_f32, tr_cols, col_gids_arr, cond_gene_basis)
        blk_f16 = blk_f32.astype(np.float16)

        row_cidxs = np.zeros(len(row_idx_arr), dtype=np.int32)
        if vsp == "human":
            mids = obs["ModelID"].to_list() if "ModelID" in obs.columns else [None] * obs.height
            cells = obs["cell"].to_list() if "cell" in obs.columns else [None] * obs.height
            for k_i, orig_r in enumerate(row_idx_arr):
                ci = _resolve_cell_str(mids[orig_r], alias_to_cidx)
                if ci == 0:
                    ci = _resolve_cell_str(cells[orig_r], alias_to_cidx)
                row_cidxs[k_i] = ci

        np.save(CACHE_DIR / "viab" / f"{vname}.npy", blk_f16)
        np.savez(
            CACHE_DIR / "viab" / f"{vname}_meta.npz",
            col_gids=col_gids_arr,
            col_splits=col_splits_arr,
            row_cell_idxs=row_cidxs,
            row_cond_a=cond_a,
            row_cond_b=cond_b,
            has_cond_vec=np.array(has_cv),
        )
        viab_meta.append({
            "name": vname, "viab_id": vid_cur, "species": vsp, "species_id": SP_TO_ID[vsp],
            "n_contexts": int(blk_f16.shape[0]), "n_mapped_cells": int((row_cidxs > 0).sum()),
            "has_cond_vec": bool(has_cv),
            "n_train_genes": int(len(tr_cols)), "n_val_genes": int((col_splits_arr == 1).sum()),
            "mu": v_mu, "sd": v_sd,
        })
        tot_v_entries += blk_f16.size
        vid_cur += 1

    tab_v_meta, tab_v_entries = _pack_tabular_viab_corpora(
        key_to_i, eff_splits, len(viab_meta), gene_basis=cond_gene_basis, bridge=bridge
    )
    viab_meta.extend(tab_v_meta)
    tot_v_entries += tab_v_entries
    n_legacy_viab_corpora = len(viab_meta)
    ea_v_meta, ea_v_entries = _pack_evoatlas_viab_corpora(
        bridge, eff_splits, len(viab_meta), gene_basis=cond_gene_basis
    )
    viab_meta.extend(ea_v_meta)
    tot_v_entries += ea_v_entries
    print(
        f"[corpus] Packed {len(viab_meta)} viability corpora "
        f"({n_legacy_viab_corpora} legacy/GEM + {len(ea_v_meta)} EvoAtlas, {tot_v_entries/1e6:.1f}M entries) in {time.perf_counter()-t0:.1f}s"
    )

    # 9. Pack context-specific human monotherapy pharmacology screens (strict `eff_splits`, `~is_combo`)
    mono_tgs, mono_cidx, mono_ds, mono_y, mono_sp = [], [], [], [], []
    mono_meta: list[dict[str, Any]] = []

    for did, (mname, scol, sign_mult) in enumerate(MONO_CORPORA):
        tp = out_dir / mname / "table.parquet"
        if not tp.exists():
            continue
        sch_m = pl.scan_parquet(tp).collect_schema().names()
        req_m = ["depmap_id", "targets_a", "n_targets_a", scol] + (["is_combo"] if "is_combo" in sch_m else [])
        df = pl.read_parquet(tp, columns=req_m)
        if "is_combo" in df.columns:
            df = df.filter(~pl.col("is_combo").fill_null(False))
        df = df.filter(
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
                gs = int(eff_splits[gi])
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

    # 10. Pack zero-GI compositional synergy, chemogenetic & somatic conditional-SL corpora (strict `eff_splits`)
    combo_ta, combo_tb, combo_cidx, combo_spid, combo_cid, combo_mode, combo_y, combo_spl = [], [], [], [], [], [], [], []
    combo_meta: list[dict[str, Any]] = []
    slb_orth_map = bridge["slb_orth_map"]

    def _resolve_drug_gids(raw_drug: str | None, tgt_sp: str) -> list[int]:
        if not raw_drug:
            return []
        h_syms: list[str] = []
        for lk in _drug_lookup_keys(raw_drug):
            if lk in drug_targets:
                h_syms = drug_targets[lk]
                break
        if not h_syms:
            return []
        out_g: list[int] = []
        for hs in h_syms:
            hgi = key_to_i.get(("human", hs))
            if hgi is None:
                continue
            cands = [hgi] if tgt_sp == "human" else slb_orth_map.get((hgi, tgt_sp), [])
            for tgi in cands:
                if tgi not in out_g and len(out_g) < MAX_COMBO_TARGETS:
                    out_g.append(tgi)
        return out_g

    def _split_combo_pair(ga_ids: list[int], gb_ids: list[int]) -> int:
        if not ga_ids or not gb_ids or (set(ga_ids) & set(gb_ids)):
            return 2
        mx = max(max(int(eff_splits[g]) for g in ga_ids), max(int(eff_splits[g]) for g in gb_ids))
        return mx

    def _extract_chemogen_rows(
        src_dirs_cols: list[tuple[str, tuple[str, ...], bool]],
        tgt_sp: str,
        z_thresh: float,
        max_per_screen: int,
    ) -> tuple[list[list[int]], list[list[int]], list[int], list[float], list[int]]:
        ta_r, tb_r, c_r, y_r, s_r = [], [], [], [], []
        for d_src, d_cols, is_orcs_src in src_dirs_cols:
            dp_s = out_dir / d_src
            if not (dp_s / "X.npy").exists():
                continue
            X_s = np.asarray(np.load(dp_s / "X.npy"), dtype=np.float32)
            obs_s = pl.read_parquet(dp_s / "obs.parquet")
            var_s = pl.read_parquet(dp_s / "var.parquet")["gene"].to_list()
            v_gids = np.array([key_to_i.get((tgt_sp, g), -1) if g else -1 for g in var_s], dtype=np.int32)
            tr_v = np.flatnonzero((v_gids >= 0) & (eff_splits[np.maximum(v_gids, 0)] == 0))
            if len(tr_v) < 64:
                continue
            # Standardize every screen strictly across `eff_splits == 0` genes
            Z_scr = np.full_like(X_s, np.nan, dtype=np.float32)
            ref_m = ref_viab_profiles.get(tgt_sp)
            ref_tv = np.array([ref_m.get(int(v_gids[c]), np.nan) for c in tr_v], dtype=np.float32) if ref_m else None
            valid_scr = np.zeros(obs_s.height, dtype=bool)
            for ri in range(obs_s.height):
                if is_orcs_src:
                    if "is_gi" in obs_s.columns and bool(obs_s["is_gi"][ri]):
                        continue
                    if "screen_type" in obs_s.columns and str(obs_s["screen_type"][ri] or "") not in ("Negative Selection", "Positive and Negative Selection"):
                        continue
                rv = X_s[ri]
                fr = rv[tr_v]
                fok = np.isfinite(fr)
                if fok.sum() < 64:
                    continue
                rm, rs = float(np.mean(fr[fok])), float(np.std(fr[fok]))
                if rs < 1e-5:
                    continue
                sgn = 1.0
                if is_orcs_src and ref_tv is not None:
                    both = fok & np.isfinite(ref_tv)
                    if both.sum() >= 100:
                        rr = float(np.corrcoef(fr[both], ref_tv[both])[0, 1])
                        if math.isfinite(rr) and rr < -0.05:
                            sgn = -1.0
                Z_scr[ri] = np.where(np.isfinite(rv), sgn * (rv - rm) / rs, np.nan)
                valid_scr[ri] = True
            if valid_scr.sum() < 3:
                continue
            # Subtract per-gene baseline median across valid screens so `chemogen_z` isolates specific drug x gene epistasis
            g_med = np.nan_to_num(np.nanmedian(Z_scr[valid_scr], axis=0), nan=0.0).astype(np.float32)
            Z_epi = Z_scr - g_med[None, :]

            col_lists = [obs_s[c].to_list() for c in d_cols if c in obs_s.columns]
            cells_s = obs_s["cell"].to_list() if "cell" in obs_s.columns else [None] * obs_s.height
            for ri in np.flatnonzero(valid_scr):
                dg_ids: list[int] = []
                for cl in col_lists:
                    raw_d = cl[int(ri)]
                    if raw_d:
                        # Also try splitting compound strings on common delimiters (`;`, `|`, `_`)
                        for part in [str(raw_d), *re.split(r"[;|_]", str(raw_d))]:
                            dg_ids = _resolve_drug_gids(part, tgt_sp)
                            if dg_ids:
                                break
                    if dg_ids:
                        break
                if not dg_ids or any(int(eff_splits[g]) == 2 for g in dg_ids):
                    continue
                cidx_s = _resolve_cell_str(cells_s[int(ri)], alias_to_cidx) if tgt_sp == "human" else 0
                ze = Z_epi[int(ri)]
                cand_c = np.flatnonzero((v_gids >= 0) & np.isfinite(ze) & (np.abs(ze) >= z_thresh))
                if len(cand_c) == 0:
                    continue
                if len(cand_c) > max_per_screen:
                    cand_c = cand_c[np.argsort(-np.abs(ze[cand_c]))[:max_per_screen]]
                pad_a = dg_ids + [-1] * (MAX_COMBO_TARGETS - len(dg_ids))
                for ci in cand_c:
                    gb = int(v_gids[int(ci)])
                    sp_c = _split_combo_pair(dg_ids, [gb])
                    if sp_c == 2:
                        continue
                    ta_r.append(pad_a)
                    tb_r.append([gb, -1, -1, -1])
                    c_r.append(cidx_s)
                    y_r.append(float(np.clip(ze[int(ci)], -8.0, 8.0)))
                    s_r.append(sp_c)
        return ta_r, tb_r, c_r, y_r, s_r

    for cid_k, (cname, csp, scols, sign_mult, cmode) in enumerate(COMBO_CORPORA):
        ta_rows: list[list[int]] = []
        tb_rows: list[list[int]] = []
        c_rows: list[int] = []
        y_rows: list[float] = []
        s_rows: list[int] = []
        tp = out_dir / cname / "table.parquet"

        if cname in ("drugcomb", "nci_almanac") and tp.exists():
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
                ga_ids = []
                for tg in la:
                    gi = key_to_i.get(("human", tg))
                    if gi is not None and gi not in ga_ids and len(ga_ids) < MAX_COMBO_TARGETS:
                        ga_ids.append(gi)
                gb_ids = []
                for tg in lb:
                    gi = key_to_i.get(("human", tg))
                    if gi is not None and gi not in gb_ids and len(gb_ids) < MAX_COMBO_TARGETS:
                        gb_ids.append(gi)
                sp_c = _split_combo_pair(ga_ids, gb_ids)
                if sp_c == 2:
                    continue
                ta_rows.append(ga_ids + [-1] * (MAX_COMBO_TARGETS - len(ga_ids)))
                tb_rows.append(gb_ids + [-1] * (MAX_COMBO_TARGETS - len(gb_ids)))
                c_rows.append(ci)
                y_rows.append(float(yv) * sign_mult)
                s_rows.append(sp_c)
        elif cname == "orcs_human_chemogen":
            ta_rows, tb_rows, c_rows, y_rows, s_rows = _extract_chemogen_rows(
                [("orcs_human", ("condition",), True)], "human", z_thresh=2.2, max_per_screen=96
            )
        elif cname == "yeast_chemogen":
            ta_rows, tb_rows, c_rows, y_rows, s_rows = _extract_chemogen_rows(
                [
                    ("yeastphenome_haphom", ("compound", "conditionset"), False),
                    ("yeastphenome_het", ("compound", "conditionset"), False),
                    ("hillenmeyer2008_chemgen", ("compound", "condition_label"), False),
                ],
                "scer", z_thresh=2.3, max_per_screen=48,
            )
        elif cname == "spom_chemogen":
            ta_rows, tb_rows, c_rows, y_rows, s_rows = _extract_chemogen_rows(
                [
                    ("rodriguezlopez2023_phenomics", ("description", "condition"), False),
                    ("malecki2016_respiration", ("drug", "description"), False),
                ],
                "spom", z_thresh=1.8, max_per_screen=128,
            )
        elif cname == "depmap_somatic_cond_sl":
            dm_p = out_dir / "depmap_26q1"
            cc_p = DATA_DIR / "evo" / "ccle_depmap"
            if (dm_p / "X.npy").exists() and (cc_p / "inact.npz").exists() and gf_path.exists():
                h_chr_df = pl.scan_parquet(gf_path).filter(pl.col("species") == "human").select(["gene_id", "chrom"]).collect()
                g2chr = {g: str(c) for g, c in zip(h_chr_df["gene_id"].to_list(), h_chr_df["chrom"].to_list()) if g and c}
                dm_obs = pl.read_parquet(dm_p / "obs.parquet")
                dm_var = pl.read_parquet(dm_p / "var.parquet")["gene"].to_list()
                dm_X_raw = np.asarray(np.load(dm_p / "X.npy"), dtype=np.float32)
                cc_u = pl.read_parquet(cc_p / "units.parquet")["unit"].to_list()
                cc_g = pl.read_parquet(cc_p / "genes.parquet")["gene"].to_list()
                inact_s = sparse.load_npz(cc_p / "inact.npz").tocsr()
                del2_s = sparse.load_npz(cc_p / "del2.npz").tocsr() if (cc_p / "del2.npz").exists() else None
                u2r = {str(u): i for i, u in enumerate(cc_u)}
                dm_mids = dm_obs["ModelID"].to_list()
                dm_lins = dm_obs["OncotreeLineage"].fill_null("unk").to_list()
                keep_dm = [i for i, m in enumerate(dm_mids) if str(m) in u2r]
                cc_rows = [u2r[str(dm_mids[i])] for i in keep_dm]
                X_raw_s = dm_X_raw[keep_dm]
                X_res = X_raw_s.copy()
                lins_s = [dm_lins[i] for i in keep_dm]
                for ln in set(lins_s):
                    idx_l = [i for i, l in enumerate(lins_s) if l == ln]
                    if len(idx_l) >= 5:
                        sub_l = X_res[idx_l]
                        fin_l = np.isfinite(sub_l)
                        cnt_l = fin_l.sum(axis=0, keepdims=True)
                        mu_l = np.where(cnt_l > 0, np.where(fin_l, sub_l, 0.0).sum(axis=0, keepdims=True) / np.maximum(cnt_l, 1), 0.0)
                        X_res[idx_l] -= mu_l

                M_def = (inact_s[cc_rows] > 0).astype(np.float32)
                if del2_s is not None:
                    M_def = M_def.maximum((del2_s[cc_rows] > 0).astype(np.float32))
                M_def = M_def.tocsc()
                cc_gids = np.array([key_to_i.get(("human", g), -1) for g in cc_g], dtype=np.int32)
                dm_gids = np.array([key_to_i.get(("human", g), -1) for g in dm_var], dtype=np.int32)
                n_def = np.asarray(M_def.sum(axis=0)).ravel()
                drv_cols = np.flatnonzero(
                    (n_def >= 12) & (n_def <= len(keep_dm) - 20)
                    & (cc_gids >= 0) & (eff_splits[np.maximum(cc_gids, 0)] != 2)
                )
                dep_cols = np.flatnonzero((dm_gids >= 0) & (eff_splits[np.maximum(dm_gids, 0)] != 2))
                if len(drv_cols) >= 8 and len(dep_cols) >= 64:
                    M_drv = M_def[:, drv_cols].T.tocsr()
                    Xr_d = X_res[:, dep_cols]
                    Xw_d = X_raw_s[:, dep_cols]
                    Xf = np.isfinite(Xr_d).astype(np.float32)
                    Xz = np.where(np.isfinite(Xr_d), Xr_d, 0.0)
                    Xwz = np.where(np.isfinite(Xw_d), Xw_d, 0.0)

                    n1 = np.maximum(M_drv @ Xf, 1.0)
                    n0 = np.maximum(Xf.sum(axis=0, keepdims=True) - n1, 1.0)
                    s1 = M_drv @ Xz
                    s0 = Xz.sum(axis=0, keepdims=True) - s1
                    s1_sq = M_drv @ (Xz ** 2)
                    s0_sq = (Xz ** 2).sum(axis=0, keepdims=True) - s1_sq
                    mu1 = s1 / n1
                    mu0 = s0 / n0
                    v1 = np.maximum(s1_sq / n1 - mu1 ** 2, 1e-4)
                    v0 = np.maximum(s0_sq / n0 - mu0 ** 2, 1e-4)
                    t_mat = (mu1 - mu0) / np.sqrt(v1 / n1 + v0 / n0)

                    raw_mu1 = (M_drv @ Xwz) / n1
                    raw_mu0 = (Xwz.sum(axis=0, keepdims=True) - (M_drv @ Xwz)) / n0

                    is_sl = (n1 >= 12) & (n0 >= 20) & (t_mat <= -3.0) & (raw_mu1 <= -0.18)
                    is_resc = (n1 >= 12) & (n0 >= 20) & (t_mat >= 3.0) & (raw_mu0 <= -0.18)
                    is_ts_sat = (n1 >= 12) & (n0 >= 20) & (t_mat <= -3.4) & (raw_mu0 >= 0.12) & (raw_mu1 > -0.10)
                    hit_m = is_sl | is_resc | is_ts_sat
                    ri_h, ci_h = np.nonzero(hit_m)
                    for r_i, c_i in zip(ri_h.tolist(), ci_h.tolist()):
                        ga_s = cc_g[int(drv_cols[r_i])]
                        gb_s = dm_var[int(dep_cols[c_i])]
                        cha, chb = g2chr.get(ga_s), g2chr.get(gb_s)
                        if not cha or not chb or cha == chb:
                            continue
                        gia = int(cc_gids[int(drv_cols[r_i])])
                        gib = int(dm_gids[int(dep_cols[c_i])])
                        sp_c = _split_combo_pair([gia], [gib])
                        if sp_c == 2:
                            continue
                        tv = float(t_mat[r_i, c_i])
                        if is_ts_sat[r_i, c_i]:
                            # Serial tumor-suppressor saturation (e.g. TP53 x CHEK2/CDKN1A) is positive buffering (>0), NOT SL!
                            tv = 0.75 * abs(tv)
                        ta_rows.append([gia, -1, -1, -1])
                        tb_rows.append([gib, -1, -1, -1])
                        c_rows.append(0)
                        y_rows.append(float(np.clip(tv, -12.0, 12.0)) * sign_mult)
                        s_rows.append(sp_c)

        if not ta_rows:
            continue
        y_arr = np.asarray(y_rows, dtype=np.float32)
        s_arr = np.asarray(s_rows, dtype=np.int8)
        tr_m = s_arr == 0
        if tr_m.sum() < 32:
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

    # 11. Pack evolutionary, somatic, Eco-ERC, Dollo co-loss & prok co-fitness corpus + 64-gene subgraphs
    evo_meta, tot_evo_tr, tot_evo_va, sg_meta = _pack_evo_ko_corpus(key_to_i, gene_splits, bridge)
    print(
        f"[corpus] Packed {len(evo_meta)} evolutionary/somatic/cofit cohorts ({N_LEGACY_EVO_COHORTS} legacy + "
        f"{len(evo_meta)-N_LEGACY_EVO_COHORTS} EvoAtlas): {tot_evo_tr:,d} train + {tot_evo_va:,d} val pairs, "
        f"{sg_meta['n_tiles']:,d} 64-gene subgraphs (median {sg_meta['median_edges_per_tile']:.0f} edges/tile) "
        f"in {time.perf_counter()-t0:.1f}s"
    )

    # 12. Pack multi-species single-gene mutant phenotype ontology + convergent PhyloG2P trait corpus
    pheno_meta = _pack_pheno_corpus(key_to_i, gene_splits, bridge)
    print(
        f"[corpus] Packed phenotype + PhyloG2P corpus: {pheno_meta['n_terms']} terms "
        f"({pheno_meta.get('n_legacy_terms', 0)} mutant ontology + {pheno_meta.get('n_phylog2p_terms', 0)} PhyloG2P) across "
        f"{pheno_meta['n_train_genes']:,d} train + {pheno_meta['n_val_genes']:,d} val genes"
    )

    # 13. Exhaustive zero-leakage verification audit across EVERY pretraining target table (against `eff_splits`!)
    ed_chk = np.load(CACHE_DIR / "evo_ko.npz")
    sg_chk = np.load(CACHE_DIR / "evo_subgraphs.npz")
    ph_chk = np.load(CACHE_DIR / "pheno_multilabel.npz")
    e_tr_m = ed_chk["splits"] == 0
    ph_tr_m = ph_chk["splits"] == 0
    leak_evo = int((eff_splits[ed_chk["gene_a"][e_tr_m]] != 0).sum() + (eff_splits[ed_chk["gene_b"][e_tr_m]] != 0).sum())
    leak_sg = int((eff_splits[sg_chk["tile_genes"]] != 0).sum())
    leak_ph = int((eff_splits[ph_chk["gene_ids"][ph_tr_m]] != 0).sum())
    leak_viab = 0
    for vm_i in viab_meta:
        vmz = np.load(CACHE_DIR / "viab" / f"{vm_i['name']}_meta.npz")
        v_tr_g = vmz["col_gids"][vmz["col_splits"] == 0]
        leak_viab += int((eff_splits[v_tr_g] != 0).sum())
        leak_viab += int((eff_splits[vmz["col_gids"]] == 2).sum())
    leak_pert = 0
    for pm_i in pert_meta:
        pmz = np.load(CACHE_DIR / "corpora" / f"{pm_i['name']}_meta.npz")
        t_all = pmz["targets"]
        t_tr = t_all[pmz["splits"] == 0]
        leak_pert += int((eff_splits[t_tr[t_tr >= 0]] != 0).sum())
        leak_pert += int((eff_splits[t_all[t_all >= 0]] == 2).sum())
    leak_mono = 0
    if (CACHE_DIR / "mono_pharm.npz").exists():
        mz_m = np.load(CACHE_DIR / "mono_pharm.npz")
        mt_all = mz_m["targets"]
        mt_tr = mt_all[mz_m["splits"] == 0]
        leak_mono += int((eff_splits[mt_tr[mt_tr >= 0]] != 0).sum())
        leak_mono += int((eff_splits[mt_all[mt_all >= 0]] == 2).sum())
    leak_combo = 0
    if (CACHE_DIR / "combo_epistasis.npz").exists():
        mz_c = np.load(CACHE_DIR / "combo_epistasis.npz")
        for tk in ("targets_a", "targets_b"):
            ct_all = mz_c[tk]
            ct_tr = ct_all[mz_c["splits"] == 0]
            leak_combo += int((eff_splits[ct_tr[ct_tr >= 0]] != 0).sum())
            leak_combo += int((eff_splits[ct_all[ct_all >= 0]] == 2).sum())
    leak_obs = 0
    for om_i in obs_state_meta["corpora"]:
        omz = np.load(CACHE_DIR / "obs_states" / f"{om_i['species']}_meta.npz")
        leak_obs += int((eff_splits[omz["col_gids"]] != 0).sum())
    tot_leaks = leak_evo + leak_sg + leak_ph + leak_viab + leak_pert + leak_mono + leak_combo + leak_obs
    assert tot_leaks == 0, (
        f"Zero-leakage audit failed: evo={leak_evo}, sg={leak_sg}, pheno={leak_ph}, viab={leak_viab}, "
        f"pert={leak_pert}, mono={leak_mono}, combo={leak_combo}, obs={leak_obs}"
    )
    leakage_audit = {
        "zero_forbidden_evoatlas_cohorts": True,
        "zero_forbidden_gi_embeddings": True,
        "zero_prebaked_transductive_svds": True,
        "zero_target_in_input_blocks": True,
        "evo_train_non_eff0_targets": leak_evo,
        "evo_subgraph_non_eff0_targets": leak_sg,
        "pheno_train_non_eff0_targets": leak_ph,
        "viab_non_eff0_or_test_targets": leak_viab,
        "pert_non_eff0_or_test_targets": leak_pert,
        "mono_non_eff0_or_test_targets": leak_mono,
        "combo_non_eff0_or_test_targets": leak_combo,
        "obs_states_non_eff0_cols": leak_obs,
        "eff_split_guarded_genes": int((eff_splits > gene_splits).sum()),
    }
    print(f"[corpus] Zero-leakage audit PASSED: {leakage_audit}")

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
        "n_obs_state_corpora": len(obs_state_meta["corpora"]),
        "tot_obs_states": int(obs_state_meta["tot_states"]),
        "n_viab_corpora": len(viab_meta),
        "n_legacy_viab_corpora": n_legacy_viab_corpora,
        "n_mono_corpora": len(mono_meta),
        "n_combo_corpora": len(combo_meta),
        "n_evo_ko_cohorts": len(evo_meta),
        "n_legacy_evo_cohorts": N_LEGACY_EVO_COHORTS,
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
        "obs_states": obs_state_meta,
        "viab_corpora": viab_meta,
        "mono_corpora": mono_meta,
        "combo_corpora": combo_meta,
        "evo_ko_cohorts": evo_meta,
        "evo_subgraphs": sg_meta,
        "pheno": pheno_meta,
        "leakage_audit": leakage_audit,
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
        eff_p = self.cache_dir / "eff_splits.npy"
        self.eff_splits = np.load(eff_p) if eff_p.exists() else self.gene_splits
        self.univ_slices: dict[str, list[int]] = self.meta["univ_slices"]
        self.spec_slices: dict[str, list[int]] = self.meta["spec_slices"]

        gdf = pl.read_parquet(self.cache_dir / "genes.parquet")
        self.gene_id_arr: list[str] = gdf["gene_id"].to_list()
        self.key_to_i: dict[tuple[str, str], int] = {
            (sp, g): int(i)
            for i, sp, g in zip(gdf["gene_idx"].to_list(), gdf["species"].to_list(), self.gene_id_arr)
        }
        self.n_genes = self.X_univ.shape[0]
        self.d_univ = self.X_univ.shape[1]
        self.d_spec = self.X_spec.shape[1]
        self.n_contexts = int(self.meta["n_contexts"])
        self.n_cells = int(self.meta["n_cells"])
        self.n_lineages = int(self.meta["n_lineages"])
        self.d_cell_x0 = int(self.meta["d_cell_x0"])
        self.n_legacy_viab_corpora = int(self.meta.get("n_legacy_viab_corpora", len(VIAB_CORPORA)))
        self.n_evo_ko_cohorts = int(self.meta.get("n_evo_ko_cohorts", 0))
        self.n_pheno_terms = int(self.meta.get("n_pheno_terms", 0))
        self.n_legacy_pheno_terms = int(self.meta.get("pheno", {}).get("n_legacy_terms", self.n_pheno_terms))

        # Load compact precomputed EvoAtlas pair prior tables
        ep_priors_path = self.cache_dir / "evoatlas_pair_priors.npz"
        self.evoatlas_priors: dict[str, np.ndarray] = {}
        if ep_priors_path.exists():
            epz = np.load(ep_priors_path)
            self.evoatlas_priors = {k: epz[k] for k in epz.files}

        # Cell-state bank & natural lesion / focal driver index
        cs = np.load(self.cache_dir / "cell_states.npz")
        self.cell_x0 = cs["cell_x0"]
        self.cell_lineage_id = cs["cell_lineage_id"]
        self.cell_lesion_indptr = cs["cell_lesion_indptr"]
        self.cell_lesion_gids = cs["cell_lesion_gids"]
        self.cell_focal_gids = cs["cell_focal_gids"] if "cell_focal_gids" in cs else np.full((self.n_cells, CELL_FOCAL_SLOTS), -1, dtype=np.int32)
        self.cell_focal_types = cs["cell_focal_types"] if "cell_focal_types" in cs else np.zeros((self.n_cells, CELL_FOCAL_SLOTS), dtype=np.int8)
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

        # Memory-map perturbation corpora (broad stable mix + WSD cooldown epistasis/CRISPR/single-cell mix)
        self.pert_corpora: list[dict[str, Any]] = []
        for cm in self.meta["pert_corpora"]:
            cname = cm["name"]
            X_mm = np.load(self.cache_dir / "corpora" / f"{cname}.npy", mmap_mode="r")
            disp_p = self.cache_dir / "corpora" / f"{cname}_disp.npy"
            disp_mm = np.load(disp_p, mmap_mode="r") if disp_p.exists() else None
            mz = np.load(self.cache_dir / "corpora" / f"{cname}_meta.npz")
            splits = mz["splits"]
            col_g = mz["col_gids"]
            col_w = mz["col_weights"].astype(np.float32) if "col_weights" in mz else np.ones(len(col_g), dtype=np.float32)
            col_w = np.maximum(np.nan_to_num(col_w, nan=1.0, posinf=1.0, neginf=1.0), 1e-4).astype(np.float32)
            cw64 = col_w.astype(np.float64)
            col_p = cw64 / max(float(cw64.sum()), 1e-12)
            row_w = mz["row_weights"].astype(np.float32) if "row_weights" in mz else np.ones(len(splits), dtype=np.float32)
            row_w = np.maximum(np.nan_to_num(row_w, nan=1.0, posinf=1.0, neginf=1.0), 1e-4).astype(np.float32)
            self.pert_corpora.append({
                **cm,
                "X": X_mm,
                "disp": disp_mm,
                "has_disp": disp_mm is not None,
                "col_gids": col_g,
                "col_weights": col_w,
                "col_probs": col_p,
                "targets": mz["targets"],
                "modes": mz["modes"],
                "doses": mz["doses"],
                "ctxs": mz["ctxs"],
                "cell_idxs": mz["cell_idxs"],
                "row_weights": row_w,
                "splits": splits,
                "tr_idx": np.flatnonzero(splits == 0).astype(np.int32),
                "va_idx": np.flatnonzero(splits == 1).astype(np.int32),
            })

        w = np.array([math.sqrt(max(1, len(c["tr_idx"]))) for c in self.pert_corpora], dtype=np.float64)
        w_dec = w.copy()
        high_pert = {
            "replogle2022_k562_gwps", "replogle2022_rpe1", "replogle2022_k562_essential",
            "kemmeren2014_deleteome", "oeztuerk2022_pombe_proteome", "lincs_xpr_gene",
        }
        for i, c in enumerate(self.pert_corpora):
            nm = c["name"]
            if nm in ("norman2019", "wessels2023", "holstege_doubles"):
                w[i] *= 2.5
                w_dec[i] *= 4.5
            elif nm.startswith("sc_"):
                w[i] *= 1.5
                w_dec[i] *= 2.2
            elif nm == "adamson2016":
                w_dec[i] *= 2.0
            elif nm in high_pert:
                w_dec[i] *= 1.6
            elif nm in ("tahoe100m", "creeds_human", "creeds_mouse"):
                w_dec[i] *= 0.65
        self.pert_probs = w / w.sum()
        self.pert_probs_decay = w_dec / w_dec.sum()

        # Unperturbed viable cell/tissue state manifold (`obs_states`) across species (`eff_splits == 0` columns)
        self.obs_states: list[dict[str, Any]] = []
        self.obs_state_probs: np.ndarray = np.empty(0, dtype=np.float64)
        obs_dir = self.cache_dir / "obs_states"
        for om in self.meta.get("obs_states", {}).get("corpora", []):
            sp_o = om["species"]
            op = obs_dir / f"{sp_o}.npy"
            omp = obs_dir / f"{sp_o}_meta.npz"
            if op.exists() and omp.exists():
                self.obs_states.append({
                    **om,
                    "X": np.load(op, mmap_mode="r"),
                    "col_gids": np.load(omp)["col_gids"],
                })
        if self.obs_states:
            ow = np.array([math.sqrt(max(1, o["n_states"])) for o in self.obs_states], dtype=np.float64)
            self.obs_state_probs = ow / ow.sum()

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

        # Viability corpora (broad stable mix + WSD cooldown selectivity-quartet mix + split-half cond_vecs)
        self.viab_corpora: list[dict[str, Any]] = []
        for vm in self.meta["viab_corpora"]:
            vname = vm["name"]
            X_mm = np.load(self.cache_dir / "viab" / f"{vname}.npy", mmap_mode="r")
            mz = np.load(self.cache_dir / "viab" / f"{vname}_meta.npz")
            cs_arr = mz["col_splits"]
            tr_cols = np.flatnonzero(cs_arr == 0).astype(np.int32)
            va_cols = np.flatnonzero(cs_arr == 1).astype(np.int32)
            n_ctx = int(X_mm.shape[0])
            cond_a = mz["row_cond_a"] if "row_cond_a" in mz else np.zeros((n_ctx, COND_VEC_DIM), dtype=np.float16)
            cond_b = mz["row_cond_b"] if "row_cond_b" in mz else np.zeros((n_ctx, COND_VEC_DIM), dtype=np.float16)
            has_cv = bool(mz["has_cond_vec"]) if "has_cond_vec" in mz else False
            col_use_b = np.zeros(len(cs_arr), dtype=bool)
            col_use_b[tr_cols[0::2]] = True
            self.viab_corpora.append({
                **vm,
                "X": X_mm,
                "col_gids": mz["col_gids"],
                "row_cell_idxs": mz["row_cell_idxs"],
                "row_cond_a": cond_a,
                "row_cond_b": cond_b,
                "has_cond_vec": has_cv,
                "col_use_b": col_use_b,
                "tr_cols": tr_cols,
                "va_cols": va_cols,
            })
        vw = np.array([math.sqrt(max(1, c["n_contexts"] * len(c["tr_cols"]))) for c in self.viab_corpora], dtype=np.float64)
        vw_dec = vw.copy()
        for i, c in enumerate(self.viab_corpora):
            if c["species"] == "bsub":
                vw[i] *= 1.3
                vw_dec[i] *= 1.7
            if c["n_contexts"] >= 8:
                vw_dec[i] *= 1.30
            else:
                vw_dec[i] *= 0.88
        self.viab_probs = vw / vw.sum()
        self.viab_probs_decay = vw_dec / vw_dec.sum()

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
        self.combo_probs_decay: np.ndarray = np.empty(0, dtype=np.float64)
        cp = self.cache_dir / "combo_epistasis.npz"
        if cp.exists():
            cd = np.load(cp)
            self.combo_data = {k: cd[k] for k in cd.files}
            cids = self.combo_data["corpus_id"]
            spl = self.combo_data["splits"]
            cw, cw_dec = [], []
            for cid_k in range(len(COMBO_CORPORA)):
                tr_i = np.flatnonzero((cids == cid_k) & (spl == 0)).astype(np.int32)
                va_i = np.flatnonzero((cids == cid_k) & (spl == 1)).astype(np.int32)
                if len(tr_i) > 0:
                    self.combo_tr_by_c.append(tr_i)
                    self.combo_va_by_c.append(va_i)
                    base_c = math.sqrt(len(tr_i))
                    cw.append(base_c)
                    cmode_k = COMBO_CORPORA[cid_k][4]
                    cw_dec.append(base_c * (1.65 if cmode_k == MODE_KO else 1.15))
            if cw:
                arr = np.asarray(cw, dtype=np.float64)
                arr_d = np.asarray(cw_dec, dtype=np.float64)
                self.combo_probs = arr / arr.sum()
                self.combo_probs_decay = arr_d / arr_d.sum()

        # Evolutionary, somatic, conditional-SL, Eco-ERC, Dollo co-loss & prok co-fitness pool
        self.evo_ko_data: dict[str, np.ndarray] | None = None
        self.evo_tr_by_c: list[np.ndarray] = []
        self.evo_va_by_c: list[np.ndarray] = []
        self.evo_cohort_ids: list[int] = []
        self.evo_probs: np.ndarray = np.empty(0, dtype=np.float64)
        evo_meta_by_cid: dict[int, dict[str, Any]] = {
            int(m["cohort_id"]): m for m in self.meta.get("evo_ko_cohorts", [])
        }

        def _evo_cohort_weights(cid_k: int, sp_c: str, kind: str, n_tr_c: int) -> tuple[float, float]:
            root = math.sqrt(max(1, min(n_tr_c, 100_000)))
            is_leg = cid_k < N_LEGACY_EVO_COHORTS
            if is_leg:
                if kind == "phylo":
                    m_st, m_dc = 2.50, 2.50
                elif kind == "tumor":
                    m_st, m_dc = 1.45, 1.25
                else:
                    m_st, m_dc = 1.35, 1.15
                if cid_k in CANONICAL_EVO_TUMOR_IDS:
                    m_st, m_dc = 1.90, 2.10
                elif cid_k in CANONICAL_EVO_PHYLO_IDS:
                    m_st, m_dc = 3.00, 3.25
                if sp_c == "dmel":
                    m_st *= 1.8
                    m_dc *= 1.8
            else:
                if kind == "somatic_omega":
                    m_st, m_dc = 1.40, 2.80
                elif kind == "cond_sl":
                    m_st, m_dc = 2.00, 3.60
                elif kind == "macro_erc":
                    m_st, m_dc = 1.30, 2.40
                elif kind == "prok_cofit":
                    m_st, m_dc = 1.20, 2.00
                elif kind == "macro_coloss":
                    m_st, m_dc = 0.85, 1.00
                elif kind == "somatic_me":
                    m_st = 0.65 if n_tr_c >= 15_000 else 0.18
                    m_dc = 0.65 if n_tr_c >= 15_000 else 0.12
                else:
                    m_st, m_dc = 0.80, 0.80
                if sp_c in ("mmus", "cele"):
                    m_st *= 0.45
                    m_dc *= 0.45
            if sp_c in ("scer", "spom"):
                m_st *= 1.35
                m_dc *= 1.45
            elif sp_c == "bsub":
                m_st *= 1.25
                m_dc *= 1.40
            return m_st * root, m_dc * root

        ep = self.cache_dir / "evo_ko.npz"
        if ep.exists():
            ed = np.load(ep)
            self.evo_ko_data = {k: ed[k] for k in ed.files}
            cids = self.evo_ko_data["cohort_id"]
            spl = self.evo_ko_data["splits"]
            ew = []
            for cid_k in sorted(evo_meta_by_cid.keys()):
                tr_i = np.flatnonzero((cids == cid_k) & (spl == 0)).astype(np.int32)
                va_i = np.flatnonzero((cids == cid_k) & (spl == 1)).astype(np.int32)
                if len(tr_i) > 0:
                    self.evo_tr_by_c.append(tr_i)
                    self.evo_va_by_c.append(va_i)
                    self.evo_cohort_ids.append(cid_k)
                    cm = evo_meta_by_cid[cid_k]
                    w_st, _ = _evo_cohort_weights(cid_k, cm["species"], cm["kind"], len(tr_i))
                    ew.append(w_st)
            if ew:
                arr = np.asarray(ew, dtype=np.float64)
                self.evo_probs = arr / arr.sum()

        # Pre-indexed 64-gene induced-subgraph tiles for GPU pretraining
        self.evo_subgraphs: dict[str, np.ndarray] | None = None
        self.evo_sg_probs: np.ndarray = np.empty(0, dtype=np.float64)
        self.evo_sg_probs_decay: np.ndarray = np.empty(0, dtype=np.float64)
        sgp = self.cache_dir / "evo_subgraphs.npz"
        if sgp.exists():
            sgz = np.load(sgp)
            self.evo_subgraphs = {k: sgz[k] for k in sgz.files}
            sg_cids = self.evo_subgraphs["cohort_ids"]
            sg_ntrain = self.evo_subgraphs["cohort_ntrain"]
            sw_st, sw_dc = [], []
            for cid_raw, ntr_raw in zip(sg_cids.tolist(), sg_ntrain.tolist()):
                cm = evo_meta_by_cid.get(int(cid_raw), {"species": "human", "kind": "phylo"})
                wst, wdc = _evo_cohort_weights(int(cid_raw), cm["species"], cm["kind"], int(ntr_raw))
                sw_st.append(wst)
                sw_dc.append(wdc)
            if sw_st:
                a_st = np.asarray(sw_st, dtype=np.float64)
                a_dc = np.asarray(sw_dc, dtype=np.float64)
                self.evo_sg_probs = a_st / a_st.sum()
                self.evo_sg_probs_decay = a_dc / a_dc.sum()

        # Multi-species single-gene mutant phenotype + PhyloG2P multi-label pool
        self.pheno_data: dict[str, np.ndarray] | None = None
        self.pheno_tr_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.pheno_va_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.pheno_va_legacy_idx: np.ndarray = np.empty(0, dtype=np.int32)
        pp = self.cache_dir / "pheno_multilabel.npz"
        if pp.exists():
            pd_z = np.load(pp)
            self.pheno_data = {k: pd_z[k] for k in pd_z.files}
            self.pheno_tr_idx = np.flatnonzero(self.pheno_data["splits"] == 0).astype(np.int32)
            self.pheno_va_idx = np.flatnonzero(self.pheno_data["splits"] == 1).astype(np.int32)
            if "is_legacy_gene" in self.pheno_data:
                self.pheno_va_legacy_idx = np.flatnonzero(
                    (self.pheno_data["splits"] == 1) & (self.pheno_data["is_legacy_gene"] > 0)
                ).astype(np.int32)
            else:
                self.pheno_va_legacy_idx = self.pheno_va_idx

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
        # Read every unique gene row from the mmap once, then gather per-pair rows from memory.
        sub = np.asarray(mat[uniq], dtype=np.float32)
        la_all, lb_all = inv[:len(vi)], inv[len(vi):]
        for s0 in range(0, len(vi), 32768):
            s1 = min(len(vi), s0 + 32768)
            out[vi[s0:s1]] = (sub[la_all[s0:s1]] * sub[lb_all[s0:s1]]).sum(axis=1)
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
            col_w = c["col_weights"].astype(np.float32)
            disp_sub = np.asarray(c["disp"][ridx]) if c["disp"] is not None else np.zeros_like(X_sub, dtype=np.float16)
        else:
            if split == "train" and rng.random() < 0.55:
                r_sel = rng.choice(n_c, size=n_readouts, replace=False, p=c["col_probs"])
            else:
                r_sel = rng.choice(n_c, size=n_readouts, replace=False)
            X_sub = np.asarray(c["X"][ridx][:, r_sel])
            rgids = c["col_gids"][r_sel].astype(np.int64)
            col_w = c["col_weights"][r_sel].astype(np.float32)
            disp_sub = np.asarray(c["disp"][ridx][:, r_sel]) if c["disp"] is not None else np.zeros_like(X_sub, dtype=np.float16)

        return {
            "corpus_id": np.full(n_b, c["corpus_id"], dtype=np.int64),
            "species_id": np.full(n_b, c["species_id"], dtype=np.int64),
            "ctx_id": c["ctxs"][ridx].astype(np.int64),
            "cell_idx": c["cell_idxs"][ridx].astype(np.int64),
            "mode": c["modes"][ridx].astype(np.int64),
            "dose": c["doses"][ridx].astype(np.float32),
            "targets": c["targets"][ridx].astype(np.int64),
            "row_weight": c["row_weights"][ridx].astype(np.float32),
            "col_weight": col_w,
            "readout_gids": rgids,
            "y_f16": X_sub,
            "disp_f16": disp_sub,
            "has_disp": np.array(1.0 if c["has_disp"] else 0.0, dtype=np.float32),
        }

    def sample_obs_state_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 128,
        n_readouts: int = 512,
    ) -> dict[str, np.ndarray]:
        """Sample unperturbed viable multi-species cell/tissue states (`eff_splits == 0` genes) for manifold grounding."""
        assert len(self.obs_states) > 0
        oi = int(rng.choice(len(self.obs_states), p=self.obs_state_probs))
        o = self.obs_states[oi]
        n_s = int(o["n_states"])
        n_c = len(o["col_gids"])
        ridx = rng.integers(0, n_s, size=batch_size)
        if n_readouts >= n_c:
            X_sub = np.asarray(o["X"][ridx])
            rgids = o["col_gids"].astype(np.int64)
        else:
            r_sel = rng.choice(n_c, size=n_readouts, replace=False)
            X_sub = np.asarray(o["X"][ridx][:, r_sel])
            rgids = o["col_gids"][r_sel].astype(np.int64)
        return {
            "species_id": np.full(batch_size, o["species_id"], dtype=np.int64),
            "readout_gids": rgids,
            "x_f16": X_sub,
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
        # On multi-context viability corpora (e.g. DepMap 1,208 cell lines), sample 4-cell-line quartets per gene
        # so pretraining directly supervises within-gene cross-cell-line selectivity (`y - mean_c(y)`).
        if split == "train" and v["n_contexts"] >= 8 and batch_size >= 16 and (batch_size % 4 == 0):
            n_g = batch_size // 4
            g_cols = cpool[rng.integers(0, len(cpool), size=n_g)]
            col_idx = np.repeat(g_cols, 4)
            ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
            grp_sz = 4
        else:
            ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
            col_idx = cpool[rng.integers(0, len(cpool), size=batch_size)]
            grp_sz = 1
        y = np.asarray(v["X"][ctx_idx, col_idx], dtype=np.float32)
        mask = np.isfinite(y).astype(np.float32)
        y = np.where(mask > 0.5, y, 0.0)
        if v["has_cond_vec"]:
            ca = np.asarray(v["row_cond_a"][ctx_idx], dtype=np.float32)
            cb = np.asarray(v["row_cond_b"][ctx_idx], dtype=np.float32)
            if split == "train":
                use_b = v["col_use_b"][col_idx][:, None]
                cond_v = np.where(use_b, cb, ca).astype(np.float32)
            else:
                cond_v = (0.5 * (ca + cb)).astype(np.float32)
        else:
            cond_v = np.zeros((batch_size, COND_VEC_DIM), dtype=np.float32)
        return {
            "viab_id": np.full(batch_size, v["viab_id"], dtype=np.int64),
            "species_id": np.full(batch_size, v["species_id"], dtype=np.int64),
            "cell_idx": v["row_cell_idxs"][ctx_idx].astype(np.int64),
            "cond_vec": cond_v,
            "gene_id": v["col_gids"][col_idx].astype(np.int64),
            "y": y,
            "mask": mask,
            "group_size": np.array(grp_sz, dtype=np.int64),
        }

    def build_fixed_val_viab_batches(
        self,
        n_batches: int = 16,
        batch_size: int = 256,
        seed: int = 54321,
        legacy_only: bool = True,
    ) -> list[dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        valid = [
            i for i, v in enumerate(self.viab_corpora)
            if len(v["va_cols"]) >= 8 and (not legacy_only or int(v["viab_id"]) < self.n_legacy_viab_corpora)
        ]
        out = []
        for bi in range(n_batches):
            v = self.viab_corpora[valid[bi % len(valid)]]
            cpool = v["va_cols"]
            ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
            col_idx = cpool[rng.integers(0, len(cpool), size=batch_size)]
            y = np.asarray(v["X"][ctx_idx, col_idx], dtype=np.float32)
            mask = np.isfinite(y).astype(np.float32)
            y = np.where(mask > 0.5, y, 0.0)
            if v["has_cond_vec"]:
                ca = np.asarray(v["row_cond_a"][ctx_idx], dtype=np.float32)
                cb = np.asarray(v["row_cond_b"][ctx_idx], dtype=np.float32)
                cond_v = (0.5 * (ca + cb)).astype(np.float32)
            else:
                cond_v = np.zeros((batch_size, COND_VEC_DIM), dtype=np.float32)
            out.append({
                "viab_id": np.full(batch_size, v["viab_id"], dtype=np.int64),
                "species_id": np.full(batch_size, v["species_id"], dtype=np.int64),
                "cell_idx": v["row_cell_idxs"][ctx_idx].astype(np.int64),
                "cond_vec": cond_v,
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

    def build_fixed_val_evo_ko_batches(
        self,
        n_batches: int = 16,
        batch_size: int = 256,
        seed: int = 24680,
        legacy_only: bool = True,
        expanded_only: bool = False,
    ) -> list[dict[str, np.ndarray]]:
        if self.evo_ko_data is None:
            return []
        valid = []
        for i, a in enumerate(self.evo_va_by_c):
            if len(a) < 32:
                continue
            cid_i = self.evo_cohort_ids[i]
            if expanded_only:
                if cid_i < N_LEGACY_EVO_COHORTS:
                    continue
            elif legacy_only:
                if cid_i >= N_LEGACY_EVO_COHORTS:
                    continue
            valid.append(i)
        if not valid:
            return []
        rng = np.random.default_rng(seed)
        ed = self.evo_ko_data
        # Spread validation batches evenly across eligible cohorts
        pick_idx = np.unique(np.round(np.linspace(0, len(valid) - 1, min(n_batches, len(valid)))).astype(int))
        out = []
        for pi in pick_idx:
            pool = self.evo_va_by_c[valid[int(pi)]]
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
        legacy_only: bool = False,
    ) -> dict[str, np.ndarray]:
        """Sample single-gene mutant phenotype + convergent PhyloG2P trait multi-label batch."""
        assert self.pheno_data is not None and len(self.pheno_tr_idx) > 0
        if split == "train":
            pool = self.pheno_tr_idx
        elif legacy_only and len(self.pheno_va_legacy_idx) >= 16:
            pool = self.pheno_va_legacy_idx
        else:
            pool = self.pheno_va_idx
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

    def _is_fit_gene(self, sp: str, g: str | None) -> bool:
        if not g:
            return False
        gi = self.key_to_i.get((sp, g))
        return gi is not None and int(self.eff_splits[gi]) == 0

    def _build_ic_map(self, sets: dict[str, set[str]], sp: str) -> dict[str, float]:
        t_cnt: dict[str, int] = {}
        n_fit = 0
        for g, ts in sets.items():
            if self._is_fit_gene(sp, g):
                n_fit += 1
                for t in ts:
                    t_cnt[t] = t_cnt.get(t, 0) + 1
        ng = max(1, n_fit)
        default_ic = math.log(ng + 1.0)
        all_terms = {t for ts in sets.values() for t in ts}
        return {t: (-math.log((t_cnt.get(t, 0) + 1.0) / (ng + 1.0)) if t in t_cnt else default_ic) for t in all_terms}

    def _build_ic_sparse(
        self,
        sets: dict[str, set[str]],
        g2l: dict[str, int],
        n: int,
        sp: str,
    ) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Build exact IC-weighted sparse `(G, T)` matrix with IC fitted strictly on `eff_splits == 0` genes."""
        if not sets:
            return sparse.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
        t_cnt: dict[str, int] = {}
        n_fit = 0
        all_terms_set: set[str] = set()
        for g, ts in sets.items():
            all_terms_set.update(ts)
            if self._is_fit_gene(sp, g):
                n_fit += 1
                for t in ts:
                    t_cnt[t] = t_cnt.get(t, 0) + 1
        ng = max(1, n_fit)
        all_terms = sorted(all_terms_set)
        t2c = {t: i for i, t in enumerate(all_terms)}
        ic_arr = np.array([-math.log((t_cnt.get(t, 0) + 1.0) / (ng + 1.0)) for t in all_terms], dtype=np.float32)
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
        tr_rows = [i for i, g in enumerate(uniq_g) if self._is_fit_gene(sp, g)]
        if len(tr_rows) >= 8:
            mu = M[tr_rows].mean(axis=0, keepdims=True)
            sd = np.maximum(M[tr_rows].std(axis=0, keepdims=True), 1e-4)
        else:
            mu = np.zeros((1, M.shape[1]), dtype=np.float32)
            sd = np.ones((1, M.shape[1]), dtype=np.float32)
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
        tr_c = [i for i, g in enumerate(vd) if self._is_fit_gene(sp, g)]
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

        go_ic = self._build_ic_map(go_sets, sp)
        W_go_prop = self._build_ic_sparse(go_prop, g2l, n, sp)
        W_loc = self._build_ic_sparse(loc_sets, g2l, n, sp)
        W_ukw = self._build_ic_sparse(ukw_sets, g2l, n, sp)
        W_kegg = self._build_ic_sparse(kegg_sets, g2l, n, sp)
        W_ipr = self._build_ic_sparse(ipr_sets, g2l, n, sp)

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
                pgids = phdf["gene_id"].to_list()
                pfit = np.array([math.isfinite(v) and self._is_fit_gene(sp, g) for g, v in zip(pgids, pvals)], dtype=bool)
                if pfit.sum() > 10:
                    fit_sorted = np.sort(pvals[pfit])
                    for g, v in zip(pgids, pvals):
                        li = g2l.get(g)
                        if li is not None and math.isfinite(v):
                            pct = float(np.searchsorted(fit_sorted, v, side="right")) / float(len(fit_sorted))
                            phast_rank[li] = pct - 0.5

        # Species-specific caches
        pheno_sets = _load_phenotype_sets(sp)
        W_pheno = self._build_ic_sparse(pheno_sets, g2l, n, sp)
        loc_sp_sets: dict[str, set[str]] = {}
        extra_ppi: dict[tuple[str, str], float] = {}

        cofit_1, cofit_g1 = None, {}
        cofit_2, cofit_g2 = None, {}
        pert_p1 = pert_g1 = pert_d1 = pert_v1 = None
        pert_p2 = pert_g2 = pert_d2 = pert_v2 = None
        pert_p3 = pert_g3 = None

        x0_ex_z = x0_ex_pan = x0_ex_gsd = x0_ex_raw_ok = x0_ex_unit = None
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
                    ex_tr_cols = [ci for ci, g in enumerate(ex_genes) if self._is_fit_gene("human", g)]
                    fin_e = np.isfinite(ex_raw)
                    tr_ef = ex_raw[:, ex_tr_cols]
                    tr_ef = tr_ef[np.isfinite(tr_ef)]
                    g_mu = float(tr_ef.mean()) if len(tr_ef) else 0.0
                    g_sd = max(float(tr_ef.std()), 1e-4) if len(tr_ef) else 1.0
                    x0_ex_z = np.where(fin_e, np.clip((ex_raw - g_mu) / g_sd, -4.0, 4.0), np.nan).astype(np.float32)
                    x0_ex_pan = np.nan_to_num(np.nanmean(x0_ex_z, axis=0), nan=0.0).astype(np.float32)
                    x0_ex_gsd = np.maximum(np.nan_to_num(np.nanstd(x0_ex_z, axis=0), nan=1.0), 0.15).astype(np.float32)
                    x0_ex_raw_ok = (fin_e & (ex_raw >= 1.0)).astype(np.float32)
                    x0_ex_unit = _l2_norm(np.where(fin_e, x0_ex_z - x0_ex_pan[None, :], 0.0).astype(np.float32).T)

                    if "copy_number_values" in z and "copy_number_genes" in z:
                        cn_genes = [str(g) for g in z["copy_number_genes"]]
                        x0_cn_g2i = {g: i for i, g in enumerate(cn_genes)}
                        cn_raw = np.asarray(z["copy_number_values"], dtype=np.float32)
                        cn_tr_cols = [ci for ci, g in enumerate(cn_genes) if self._is_fit_gene("human", g)]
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
                tr_m = np.array([math.isfinite(v) and self._is_fit_gene("human", g) for g, v in zip(g_l, lv)], dtype=bool)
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
                    tr_m = np.array([math.isfinite(v) and self._is_fit_gene("scer", g) for g, v in zip(g_t, vals)], dtype=bool)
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
                    tr_m = np.array([math.isfinite(v) and self._is_fit_gene("spom", g) for g, v in zip(g_a, vals)], dtype=bool)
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

        elif sp == "bsub":
            ep = self.evoatlas_priors
            if "bsub_cofit1_mat" in ep and ep["bsub_cofit1_mat"].shape[0] > 0:
                cofit_1 = ep["bsub_cofit1_mat"]
                cofit_g1 = {self.gene_id_arr[int(gi)]: ri for ri, gi in enumerate(ep["bsub_cofit1_gids"].tolist())}
            if "bsub_cofit2_mat" in ep and ep["bsub_cofit2_mat"].shape[0] > 0:
                cofit_2 = ep["bsub_cofit2_mat"]
                cofit_g2 = {self.gene_id_arr[int(gi)]: ri for ri, gi in enumerate(ep["bsub_cofit2_gids"].tolist())}
            for kind, dname, mfn in [
                ("cos", "loss_bsub_bacteria", "loss.npz"),
                ("pmi", "loss_bsub_bacteria", "loss.npz"),
                ("cos", "loss_bsub_bacteria", "loss_ml.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_bsub_bacteria", "pairs_loss.group+lenbin.parquet"),
            ]

        elif sp == "cele":
            for kind, dname, mfn in [
                ("cos", "loss_cele_odb_metazoa", "loss.npz"),
                ("cos", "loss_cele_odb_eukaryota", "loss.npz"),
                ("pmi", "cendr_cele", "lof.npz"),
                ("cos", "cendr_cele", "loss.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_cele_odb_metazoa", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("loss_cele_odb_eukaryota", "pairs_loss.group+lenbin.parquet"),
                self._load_evo_pair_zmap("cendr_cele", "pairs_lof.cluster.parquet"),
            ]

        elif sp == "dmel":
            for kind, dname, mfn in [
                ("cos", "loss_dmel_metazoa", "loss.npz"),
                ("pmi", "loss_dmel_metazoa", "loss.npz"),
                ("cos", "loss_dmel_metazoa", "loss_ml.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_dmel_metazoa", "pairs_loss.group+lenbin.parquet"),
            ]

        elif sp == "mmus":
            for kind, dname, mfn in [
                ("cos", "loss_mmus_mammalia", "loss.npz"),
                ("pmi", "loss_mmus_mammalia", "loss.npz"),
                ("cos", "loss_mmus_mammalia", "loss_ml.npz"),
            ]:
                evo_npz_slots.append((kind, *self._load_sparse_evo_rows(dname, mfn, g2l, n)))
            evo_zmaps = [
                self._load_evo_pair_zmap("loss_mmus_mammalia", "pairs_loss.group+lenbin.parquet"),
            ]

        W_loc_sp = self._build_ic_sparse(loc_sp_sets, g2l, n, sp)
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
            "x0_ex_z": x0_ex_z, "x0_ex_pan": x0_ex_pan, "x0_ex_gsd": x0_ex_gsd, "x0_ex_raw_ok": x0_ex_raw_ok,
            "x0_ex_unit": x0_ex_unit, "x0_ex_g2i": x0_ex_g2i,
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
        """Compute 112 strictly symmetric lossless biological, multi-timescale evolutionary & cell-state features."""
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
        q_k64 = _pack_pair_keys_i64(ga_glob, gb_glob)
        ep = self.evoatlas_priors

        # ---- UNIVERSAL BLOCK (0..51, 96..105): IDENTICAL SEMANTICS ACROSS ALL SPECIES ----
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

        # 44..51: Universal physical-network context & single-gene germline/duplication priors (`eff_splits == 0` fitted)
        sc0, sc1 = self.univ_slices["str_ctx"]
        pc0, pc1 = self.univ_slices["para_ctx"]
        hc0, hc1 = self.univ_slices["hop2_ctx"]
        an0, an1 = self.univ_slices["ann_univ"]
        eu0, _ = self.univ_slices["evoatlas_univ"]
        feats[:, 44] = (U[ga_glob, sc0:sc1] * U[gb_glob, sc0:sc1]).sum(axis=1)
        feats[:, 45] = (U[ga_glob, pc0:pc1] * U[gb_glob, pc0:pc1]).sum(axis=1)
        feats[:, 48] = -0.5 * (U[ga_glob, eu0 + 1] + U[gb_glob, eu0 + 1])  # clade conservation
        feats[:, 50] = -np.maximum(U[ga_glob, eu0 + 2], U[gb_glob, eu0 + 2])  # min pop LOF intolerance
        feats[:, 51] = 0.5 * (U[ga_glob, eu0 + 5] + U[gb_glob, eu0 + 5])  # paralog sequence coupling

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

        # 96..105: Cross-species aligned DNA foundation cosines (`evo2`, `nt2`) + WGD/duplication/constraint priors
        feats[:, 96] = self._full_fm_cos("evo2_1b_tss", ga_glob, gb_glob)
        feats[:, 97] = self._full_fm_cos("nt2_500m_tx", ga_glob, gb_glob)
        feats[:, 102] = (U[ga_glob, hc0:hc1] * U[gb_glob, hc0:hc1]).sum(axis=1)
        feats[:, 103] = (U[ga_glob, an0:an1] * U[gb_glob, an0:an1]).sum(axis=1)
        if ep:
            feats[:, 98] = _lookup_packed_pairs(ep["wgd_keys"], ep["wgd_flag"], q_k64)
            feats[:, 99] = _lookup_packed_pairs(ep["wgd_keys"], ep["wgd_coup"], q_k64)
            feats[:, 100] = ep["is_ohnolog"][ga_glob] * ep["is_ohnolog"][gb_glob]
            feats[:, 101] = -np.maximum(ep["log_omega_z"][ga_glob], ep["log_omega_z"][gb_glob])
            feats[:, 104] = 0.5 * (ep["dup_age_z"][ga_glob] + ep["dup_age_z"][gb_glob])
            feats[:, 105] = np.minimum(ep["ddg_z"][ga_glob], ep["ddg_z"][gb_glob])

        # ---- SPECIES-SPECIFIC, EVO-KNOCKOUT, PHENOTYPE & CELL-STATE BLOCK (52..95, 106..111) ----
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

            # 83..85: Single-gene mutant phenotype IC-Jaccard, `fit_mask` PPI-anchor SVD cosine & Extra physical PPI
            ps0, ps1 = self.spec_slices["ppi_spec"]
            feats[:, 84] = (S[ga_glob, ps0:ps1] * S[gb_glob, ps0:ps1]).sum(axis=1)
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
                # 86..90: Sparse binary evolutionary & somatic tumor .npz exact pairwise cosines / PMIs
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
                    n_x0 = ex_z.shape[0]
                    ea_i = np.array([eg.get(a, -1) for a in genes_a], dtype=np.int32)
                    eb_i = np.array([eg.get(b, -1) for b in genes_b], dtype=np.int32)
                    ve = (ea_i >= 0) & (eb_i >= 0)
                    if ve.any():
                        vi = np.flatnonzero(ve)
                        vai, vbi = ea_i[vi], eb_i[vi]
                        va_val, vb_val = ex_pan[vai].copy(), ex_pan[vbi].copy()
                        c_rows = x0_rows[vi]
                        has_x0 = (c_rows >= 0) & (c_rows < n_x0)
                        if has_x0.any():
                            hc_i = np.flatnonzero(has_x0)
                            ea_c = ex_z[c_rows[hc_i], vai[hc_i]]
                            eb_c = ex_z[c_rows[hc_i], vbi[hc_i]]
                            ok_a, ok_b = np.isfinite(ea_c), np.isfinite(eb_c)
                            va_val[hc_i[ok_a]] = ea_c[ok_a]
                            vb_val[hc_i[ok_b]] = eb_c[ok_b]
                        has_ext = c_rows >= n_x0
                        if has_ext.any():
                            he_i = np.flatnonzero(has_ext)
                            ci_ext = cidxs[vi[he_i]]
                            sa_ext = self.gene_to_hslot[ga_glob[vi[he_i]]]
                            sb_ext = self.gene_to_hslot[gb_glob[vi[he_i]]]
                            qa = self.cell_dosage_i8[ci_ext, sa_ext, 0]
                            qb = self.cell_dosage_i8[ci_ext, sb_ext, 0]
                            va_val[he_i[qa != 0]] = qa[qa != 0].astype(np.float32) * DOSAGE_SCALE
                            vb_val[he_i[qb != 0]] = qb[qb != 0].astype(np.float32) * DOSAGE_SCALE
                        feats[vi, 69] = np.minimum(va_val, vb_val)
                        feats[vi, 70] = 0.5 * (va_val + vb_val)
                        feats[vi, 71] = np.abs(va_val - vb_val)
                        feats[vi, 72] = self._dense_cos(ex_unit, vai, vbi)

                if pc["x0_cn_z"] is not None:
                    cn_z, cn_pan, cg = pc["x0_cn_z"], pc["x0_cn_pan"], pc["x0_cn_g2i"]
                    n_cn = cn_z.shape[0]
                    ca_i = np.array([cg.get(a, -1) for a in genes_a], dtype=np.int32)
                    cb_i = np.array([cg.get(b, -1) for b in genes_b], dtype=np.int32)
                    vc = (ca_i >= 0) & (cb_i >= 0)
                    if vc.any():
                        vi = np.flatnonzero(vc)
                        vai, vbi = ca_i[vi], cb_i[vi]
                        va_c, vb_c = cn_pan[vai].copy(), cn_pan[vbi].copy()
                        c_rows = x0_rows[vi]
                        has_x0 = (c_rows >= 0) & (c_rows < n_cn)
                        if has_x0.any():
                            hc_i = np.flatnonzero(has_x0)
                            ca_c = cn_z[c_rows[hc_i], vai[hc_i]]
                            cb_c = cn_z[c_rows[hc_i], vbi[hc_i]]
                            ok_a, ok_b = np.isfinite(ca_c), np.isfinite(cb_c)
                            va_c[hc_i[ok_a]] = ca_c[ok_a]
                            vb_c[hc_i[ok_b]] = cb_c[ok_b]
                        has_ext = c_rows >= n_cn
                        if has_ext.any():
                            he_i = np.flatnonzero(has_ext)
                            ci_ext = cidxs[vi[he_i]]
                            sa_ext = self.gene_to_hslot[ga_glob[vi[he_i]]]
                            sb_ext = self.gene_to_hslot[gb_glob[vi[he_i]]]
                            qa = self.cell_dosage_i8[ci_ext, sa_ext, 1]
                            qb = self.cell_dosage_i8[ci_ext, sb_ext, 1]
                            va_c[he_i[qa != 0]] = qa[qa != 0].astype(np.float32) * DOSAGE_SCALE
                            vb_c[he_i[qb != 0]] = qb[qb != 0].astype(np.float32) * DOSAGE_SCALE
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

                feats[:, 106] = self._full_fm_cos("stack_large", ga_glob, gb_glob)
                feats[:, 107] = self._full_fm_cos("nicheformer", ga_glob, gb_glob)
                bm0, bm1 = self.spec_slices["bmfm"]
                feats[:, 108] = (S[ga_glob, bm0:bm1] * S[gb_glob, bm0:bm1]).sum(axis=1)
                if ep:
                    feats[:, 109] = np.minimum(ep["shet_z"][ga_glob], ep["shet_z"][gb_glob])
                    feats[:, 110] = -0.5 * (ep["mam_vs_saur_z"][ga_glob] + ep["mam_vs_saur_z"][gb_glob])
                    feats[:, 111] = 0.5 * (ep["norm_vs_canc_z"][ga_glob] + ep["norm_vs_canc_z"][gb_glob])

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

    CTX_PAIR_DIM: int = 16

    def extract_context_pair_features(
        self,
        sp: str,
        genes_a: list[str],
        genes_b: list[str],
        contexts: list[str] | None,
    ) -> np.ndarray:
        """Compute 16 strictly symmetric cell-line-specific multi-omics context features (exact 0 if unmapped/non-human)."""
        n = len(genes_a)
        out = np.zeros((n, self.CTX_PAIR_DIM), dtype=np.float32)
        if sp != "human" or contexts is None or n == 0:
            return out
        pc = self._ensure_species_pair_cache("human")
        cidxs = self.resolve_context_cell_idx(contexts, "human")
        has_cell = cidxs > 0
        if not has_cell.any():
            return out
        x0_rows = cidxs - 1
        out[:, 0] = has_cell.astype(np.float32)

        if pc["x0_ex_z"] is not None:
            ex_z, ex_pan, ex_gsd, ex_ok, eg = (
                pc["x0_ex_z"], pc["x0_ex_pan"], pc["x0_ex_gsd"], pc["x0_ex_raw_ok"], pc["x0_ex_g2i"]
            )
            n_x0 = ex_z.shape[0]
            ea_i = np.array([eg.get(a, -1) for a in genes_a], dtype=np.int32)
            eb_i = np.array([eg.get(b, -1) for b in genes_b], dtype=np.int32)
            ve = has_cell & (ea_i >= 0) & (eb_i >= 0)
            if ve.any():
                vi = np.flatnonzero(ve)
                cr, vai, vbi = x0_rows[vi], ea_i[vi], eb_i[vi]
                ea_c = ex_pan[vai].copy()
                eb_c = ex_pan[vbi].copy()
                oa = (ea_c > -0.5).astype(np.float32)
                ob = (eb_c > -0.5).astype(np.float32)
                in_x0 = (cr >= 0) & (cr < n_x0)
                if in_x0.any():
                    ix = np.flatnonzero(in_x0)
                    raw_a = ex_z[cr[ix], vai[ix]]
                    raw_b = ex_z[cr[ix], vbi[ix]]
                    ea_c[ix] = np.where(np.isfinite(raw_a), raw_a, ea_c[ix])
                    eb_c[ix] = np.where(np.isfinite(raw_b), raw_b, eb_c[ix])
                    oa[ix] = ex_ok[cr[ix], vai[ix]]
                    ob[ix] = ex_ok[cr[ix], vbi[ix]]
                in_ext = cr >= n_x0
                if in_ext.any():
                    ie = np.flatnonzero(in_ext)
                    ci_e = cidxs[vi[ie]]
                    sa_e = self.gene_to_hslot[np.array([self.key_to_i.get(("human", genes_a[int(k)]), 0) for k in vi[ie]], dtype=np.int32)]
                    sb_e = self.gene_to_hslot[np.array([self.key_to_i.get(("human", genes_b[int(k)]), 0) for k in vi[ie]], dtype=np.int32)]
                    qa = self.cell_dosage_i8[ci_e, sa_e, 0]
                    qb = self.cell_dosage_i8[ci_e, sb_e, 0]
                    ea_c[ie] = np.where(qa != 0, qa.astype(np.float32) * DOSAGE_SCALE, ea_c[ie])
                    eb_c[ie] = np.where(qb != 0, qb.astype(np.float32) * DOSAGE_SCALE, eb_c[ie])
                    oa[ie] = (ea_c[ie] > -0.5).astype(np.float32)
                    ob[ie] = (eb_c[ie] > -0.5).astype(np.float32)
                da = ea_c - ex_pan[vai]
                db = eb_c - ex_pan[vbi]
                za = np.clip(da / ex_gsd[vai], -4.0, 4.0)
                zb = np.clip(db / ex_gsd[vbi], -4.0, 4.0)
                out[vi, 1] = np.minimum(ea_c, eb_c)
                out[vi, 2] = 0.5 * (ea_c + eb_c)
                out[vi, 3] = np.abs(ea_c - eb_c)
                out[vi, 4] = np.minimum(da, db)
                out[vi, 5] = 0.5 * (da + db)
                out[vi, 6] = np.maximum(da, db)
                out[vi, 7] = np.abs(da - db)
                out[vi, 8] = np.minimum(za, zb)
                out[vi, 9] = 0.5 * (za + zb)
                out[vi, 10] = np.abs(za - zb)
                out[vi, 11] = oa * ob
                out[vi, 12] = np.abs(oa - ob)

        if pc["x0_cn_z"] is not None:
            cn_z, cn_pan, cg = pc["x0_cn_z"], pc["x0_cn_pan"], pc["x0_cn_g2i"]
            n_cn = cn_z.shape[0]
            ca_i = np.array([cg.get(a, -1) for a in genes_a], dtype=np.int32)
            cb_i = np.array([cg.get(b, -1) for b in genes_b], dtype=np.int32)
            vc = has_cell & (ca_i >= 0) & (cb_i >= 0)
            if vc.any():
                vi = np.flatnonzero(vc)
                cr, vai, vbi = x0_rows[vi], ca_i[vi], cb_i[vi]
                ca_c = cn_pan[vai].copy()
                cb_c = cn_pan[vbi].copy()
                in_x0 = (cr >= 0) & (cr < n_cn)
                if in_x0.any():
                    ix = np.flatnonzero(in_x0)
                    raw_ca = cn_z[cr[ix], vai[ix]]
                    raw_cb = cn_z[cr[ix], vbi[ix]]
                    ca_c[ix] = np.where(np.isfinite(raw_ca), raw_ca, ca_c[ix])
                    cb_c[ix] = np.where(np.isfinite(raw_cb), raw_cb, cb_c[ix])
                in_ext = cr >= n_cn
                if in_ext.any():
                    ie = np.flatnonzero(in_ext)
                    ci_e = cidxs[vi[ie]]
                    sa_e = self.gene_to_hslot[np.array([self.key_to_i.get(("human", genes_a[int(k)]), 0) for k in vi[ie]], dtype=np.int32)]
                    sb_e = self.gene_to_hslot[np.array([self.key_to_i.get(("human", genes_b[int(k)]), 0) for k in vi[ie]], dtype=np.int32)]
                    qa = self.cell_dosage_i8[ci_e, sa_e, 1]
                    qb = self.cell_dosage_i8[ci_e, sb_e, 1]
                    ca_c[ie] = np.where(qa != 0, qa.astype(np.float32) * DOSAGE_SCALE, ca_c[ie])
                    cb_c[ie] = np.where(qb != 0, qb.astype(np.float32) * DOSAGE_SCALE, cb_c[ie])
                out[vi, 13] = np.minimum(ca_c, cb_c)
                out[vi, 14] = np.minimum(ca_c - cn_pan[vai], cb_c - cn_pan[vbi])

        hi = np.flatnonzero(has_cell)
        ga_g = np.array([self.key_to_i.get(("human", genes_a[i]), 0) for i in hi], dtype=np.int32)
        gb_g = np.array([self.key_to_i.get(("human", genes_b[i]), 0) for i in hi], dtype=np.int32)
        sa_s = self.gene_to_hslot[ga_g]
        sb_s = self.gene_to_hslot[gb_g]
        ci_h = cidxs[hi]
        in_a = (self.cell_dosage_i8[ci_h, sa_s, 2] > 0).astype(np.float32)
        in_b = (self.cell_dosage_i8[ci_h, sb_s, 2] > 0).astype(np.float32)
        mu_a = (self.cell_dosage_i8[ci_h, sa_s, 3] > 0).astype(np.float32)
        mu_b = (self.cell_dosage_i8[ci_h, sb_s, 3] > 0).astype(np.float32)
        out[hi, 15] = np.maximum(np.maximum(in_a, in_b), 0.5 * np.maximum(mu_a, mu_b))
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
