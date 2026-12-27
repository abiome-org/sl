"""Clean, indexed, disk-cached loader for the flat `/home/abiome/projects/sl/data/corpus/` Parquet tables.

Design principles:
- Strict Arrow `NULL` handling: every missing measurement maps to `(value=0.0, observed=False)`.
- Train-only normalization: robust `(median, IQR)` scalers are fit strictly on `split == 'train'`
  genes/pairs (per-species for `cell_states` with per-species `ko_floor`), tied across paired
  `(a, b)` / `(ab, ba)` directional columns for exact `A <-> B` symmetry, and saved in checkpoints.
- Hard leakage firewall: verifies at load time that `evo_rasch.parquet` contains zero
  `msk_impact`/`metabric` rows and that `evo_*` / `pert_pair_surfaces` contain zero combinatorial
  screens. Pretraining samplers default strictly to `pair_split == 'train'`.
- Grouped cohort-family, cross-timescale, and physics-only masking in `Principia-Evo` prevent
  within-cohort twin and nested-clade leakage.
- Exact regime slicing (`regime='evo'` never touches `cell_states` or `pert_pair_surfaces`).
- Atomic self-invalidating disk cache under `data/corpus/_index_cache/` keyed by exact Parquet
  `(name, size, mtime_ns)` fingerprints so repeat loads finish in seconds.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import pickle
import re
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = REPO_ROOT / "data" / "corpus"
CACHE_VERSION = "v2.13"

SPECIES_LIST: tuple[str, ...] = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")
SPECIES_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SPECIES_LIST)}

SPLIT_TO_ID: dict[str, int] = {"train": 0, "val": 1, "test": 2, "cross": 3}

FORBIDDEN_RASCH_PATTERNS: tuple[str, ...] = ("msk_impact", "metabric")
FORBIDDEN_EVO_PERT_PATTERNS: tuple[str, ...] = (
    "yeast_sga",
    "human_paralog",
    "costanzo",
    "double_ko",
    "sl_screens",
)

# Short-read popgen LOF Rasch cohorts with tandem CNV/multi-mapping inversions: kept as input tokens
# & `aux_evo` reconstruction targets ONLY (excluded from signed `eta_evo` thermometer loss).
EXCLUDED_RASCH_THERMO_PREFIXES: tuple[str, ...] = (
    "kg_human",
    "peter2018_scer",
    "jeffares2015_spom",
)

# Non-viability assays excluded from `BasePertIndex` single-gene viability supervision
EXCLUDED_VIAB_ASSAYS: frozenset[str] = frozenset({"spom_kinase_deletions_nitrogen"})
# Human KO viability screens masked as a group whenever predicting any one of them
HUMAN_KO_VIAB_ASSAYS: frozenset[str] = frozenset({"depmap_26q1", "depmap_24q4", "projectscore"})

# Mechanism & dose conventions
MECH_KO_ID = 0
MECH_KD_ID = 1
MECH_UNK_ID = 2

KD_MECHANISM_NAMES: frozenset[str] = frozenset({"KD", "CRISPRi", "RNAi", "RNAi x mutant"})
KO_MECHANISM_NAMES: frozenset[str] = frozenset({"KO", "CRISPR-KO", "CRISPR-Cas12a", "SGA", "E-MAP"})
KD_DEFAULT_SPECIES: frozenset[str] = frozenset({"bsub", "cele", "dmel", "mmus"})

# Shared cross-species perturbation assay roles (enables xspecies transfer via assay-emb dropout)
PERT_ROLE_VIAB_KO_CLIFF = 0
PERT_ROLE_VIAB_KD_CLIFF = 1
PERT_ROLE_DIRECT_RECOIL = 2
PERT_ROLE_CHEMGEN_PROFILE = 3
N_PERT_ROLES = 4

# ---------------------------------------------------------------------------
# Feature dimensions (shared with `model.py`)
# ---------------------------------------------------------------------------

D_GENE_STATIC = 29
D_GENE_DIR_EVO = 11
D_GENE_CELL = 11       # 10 cell_states cols + is_exact_ctx
D_GENE_DIR_PERT = 6
D_GENE_TOTAL = D_GENE_STATIC + D_GENE_DIR_EVO + D_GENE_CELL + D_GENE_DIR_PERT  # 57

D_POCKET = 11
D_SWAP = 15
D_HETEROMER = 12
D_ASSEMBLY = 11
D_COMPLEX = 7
D_ROUTE = 24
D_PLM_GEOM = 18

D_PAGEL = 11
D_OMEGA = 11
D_RASCH = 13
D_EVO_MAX = max(D_PAGEL, D_OMEGA, D_RASCH)  # 13

D_BACKUP_STATIC = 11
D_BACKUP_CELL = 11
D_BACKUP_TOTAL = D_BACKUP_STATIC + D_BACKUP_CELL  # 22

D_PERT_RAW = 14
D_PERT = 16            # 14 symmetric pert features + is_ortholog_proj + log1p(n_ortho_pairs)
D_CTX = 15             # 11 standardized stoichiometry/backup + er_raw, min_cn_z, min_meth_z, act_c3_mm

MAX_EVO_TOKENS = 20
MAX_BACKUP_TOKENS = 6
MAX_PERT_TOKENS = 16

EVO_KIND_PAGEL = 0
EVO_KIND_OMEGA = 1
EVO_KIND_RASCH = 2

BIOPHYS_NAMES: tuple[str, ...] = (
    "pocket",
    "swap",
    "heteromer",
    "assembly",
    "complex",
    "route",
    "plm_geom",
)
BIOPHYS_DIMS: tuple[int, ...] = (
    D_POCKET,
    D_SWAP,
    D_HETEROMER,
    D_ASSEMBLY,
    D_COMPLEX,
    D_ROUTE,
    D_PLM_GEOM,
)

# Five Kirchhoff route & interactome socket thermometers on dedicated `eta_route_head` (0 pert, 0 SL)
# Layout: (tid, name, source_table, col_idx, negate, preserve_zero)
ROUTE_THERMO_SPECS: tuple[tuple[int, str, str, int, bool, bool], ...] = (
    (0, "route_thermo:route_epi", "route", 4, False, True),
    (1, "route_thermo:aa_2hop", "route", 16, False, False),
    (2, "route_thermo:aa_3hop", "route", 20, False, False),
    (3, "route_thermo:ppi_emb_cos", "plm_geom", 16, False, False),
    (4, "route_thermo:ppi_transfer_aa2", "plm_geom", 17, False, False),
)
N_ROUTE_THERMOS = len(ROUTE_THERMO_SPECS)

# Four obligate heteromer & co-complex buffering thermometers on dedicated `eta_het_head` (0 pert, 0 SL)
# All oriented NEGATIVE for obligate buffering so high `eta_het` = NOT an obligate buffering complex (matching SL polarity!)
# Layout: (tid, name, source_table, col_idx, negate, preserve_zero)
HET_THERMO_SPECS: tuple[tuple[int, str, str, int, bool, bool], ...] = (
    (0, "het_thermo:het_margin", "heteromer", 11, True, True),
    (1, "het_thermo:obligate", "heteromer", 10, True, False),
    (2, "het_thermo:cpx_jaccard", "complex", 2, True, False),
    (3, "het_thermo:subunit_pmi", "complex", 3, True, False),
)
N_HET_THERMOS = len(HET_THERMO_SPECS)

# Five cross-modal structural backup-redundancy thermometers on dedicated `eta_para_head` (0 pert, 0 SL)
# Layout: (tid, name, cross_modal_group)
PARA_THERMO_SPECS: tuple[tuple[int, str, str], ...] = (
    (0, "para_thermo:pocket_eq", "pocket_swap"),
    (1, "para_thermo:swap_feas", "pocket_swap"),
    (2, "para_thermo:esmc_iso", "esmc"),
    (3, "para_thermo:saprot_iso", "saprot"),
    (4, "para_thermo:hom_iso", "hom"),
)
N_PARA_THERMOS = len(PARA_THERMO_SPECS)

# Three disentangled Stage-2 pan-cell-line perturbation heads (0 combinatorial SL labels!)
PERT_HEAD_CLIFF = 0
PERT_HEAD_COESS = 1
PERT_HEAD_RECOIL = 2

# Twenty-eight leak-free cross-platform masked single-perturbation thermometers routed across 3 heads (0 SL!)
# Layout: (tid, head_id, name, group, source_assay, mode, col_a, col_b, mask_assay_names, weight)
PERT_THERMO_SPECS: tuple[tuple[int, int, str, str, str, str, int, int, tuple[str, ...], float], ...] = (
    # Head 0 (`eta_cliff_head`): Signed directional viability cliffs across Broad CRISPR, Sanger CRISPR, & DEMETER2 RNAi
    (0, 0, "pert_thermo:depmap_cliff_lin", "broad_crispr", "depmap_26q1", "max_pair", 2, 3, ("depmap_26q1", "depmap_24q4"), 1.0),
    (1, 0, "pert_thermo:depmap_cliff_hinge", "broad_crispr", "depmap_26q1", "max_pair", 4, 5, ("depmap_26q1", "depmap_24q4"), 1.0),
    (2, 0, "pert_thermo:depmap_cliff_cn", "broad_crispr", "depmap_26q1", "max_pair", 6, 7, ("depmap_26q1", "depmap_24q4"), 1.0),
    (3, 0, "pert_thermo:depmap_cliff_inact", "broad_crispr", "depmap_26q1", "max_pair", 10, 11, ("depmap_26q1", "depmap_24q4"), 1.0),
    (4, 0, "pert_thermo:pscore_cliff_lin", "sanger_crispr", "projectscore", "max_pair", 2, 3, ("projectscore",), 1.0),
    (5, 0, "pert_thermo:pscore_cliff_hinge", "sanger_crispr", "projectscore", "max_pair", 4, 5, ("projectscore",), 1.0),
    (6, 0, "pert_thermo:pscore_cliff_cn", "sanger_crispr", "projectscore", "max_pair", 6, 7, ("projectscore",), 1.0),
    (7, 0, "pert_thermo:demeter2_cliff_lin", "broad_rnai", "demeter2", "max_pair", 2, 3, ("demeter2",), 1.0),
    (8, 0, "pert_thermo:demeter2_cliff_hinge", "broad_rnai", "demeter2", "max_pair", 4, 5, ("demeter2",), 1.0),
    (9, 0, "pert_thermo:demeter2_cliff_cn", "broad_rnai", "demeter2", "max_pair", 6, 7, ("demeter2",), 1.0),
    # Head 1 (`eta_coess_head`): Unsigned GLS co-essentiality & single-pert profile coupling (each yeast/human panel masks ONLY itself!)
    (10, 1, "pert_thermo:depmap_gls", "broad_crispr", "depmap_26q1", "scalar", 0, -1, ("depmap_26q1", "depmap_24q4"), 1.0),
    (11, 1, "pert_thermo:pscore_gls", "sanger_crispr", "projectscore", "scalar", 0, -1, ("projectscore",), 1.0),
    (12, 1, "pert_thermo:demeter2_gls", "broad_rnai", "demeter2", "scalar", 0, -1, ("demeter2",), 1.0),
    (13, 1, "pert_thermo:replogle_k562_prof", "replogle_k562", "replogle2022_k562_gwps", "scalar", 1, -1, ("replogle2022_k562_gwps", "replogle2022_k562_gwps_resp"), 1.0),
    (14, 1, "pert_thermo:scer_yp_haphom", "scer_yp_haphom", "yeastphenome_haphom", "scalar", 1, -1, ("yeastphenome_haphom",), 1.0),
    (15, 1, "pert_thermo:scer_yp_het", "scer_yp_het", "yeastphenome_het", "scalar", 1, -1, ("yeastphenome_het",), 1.0),
    (16, 1, "pert_thermo:scer_hillenmeyer", "scer_hillenmeyer", "hillenmeyer2008_chemgen", "scalar", 1, -1, ("hillenmeyer2008_chemgen",), 1.0),
    (17, 1, "pert_thermo:spom_rl_prof", "spom_rl", "rodriguezlopez2023_phenomics", "scalar", 1, -1, ("rodriguezlopez2023_phenomics",), 1.0),
    (18, 1, "pert_thermo:spom_kinase_prof", "spom_kinase", "spom_kinase_deletions_nitrogen", "scalar", 1, -1, ("spom_kinase_deletions_nitrogen",), 1.0),
    (19, 1, "pert_thermo:scer_kem_prof", "scer_kem", "kemmeren2014_deleteome", "scalar", 1, -1, ("kemmeren2014_deleteome", "kemmeren2014_deleteome_resp"), 1.0),
    # Head 2 (`eta_recoil_head`): Direct asymmetric single-KO compensatory recoil across human, scer, & spom
    (20, 2, "pert_thermo:replogle_k562_recoil", "replogle_k562", "replogle2022_k562_gwps", "max_pair", 12, 13, ("replogle2022_k562_gwps", "replogle2022_k562_gwps_resp"), 1.0),
    (21, 2, "pert_thermo:replogle_rpe1_recoil", "replogle_rpe1", "replogle2022_rpe1", "max_pair", 12, 13, ("replogle2022_rpe1", "replogle2022_rpe1_resp"), 1.0),
    (22, 2, "pert_thermo:scer_kem_recoil", "scer_kem", "kemmeren2014_deleteome", "max_pair", 12, 13, ("kemmeren2014_deleteome", "kemmeren2014_deleteome_resp"), 1.0),
    (23, 2, "pert_thermo:spom_oez_recoil", "spom_oez", "oeztuerk2022_pombe_proteome", "max_pair", 12, 13, ("oeztuerk2022_pombe_proteome", "oeztuerk2022_pombe_proteome_resp"), 1.0),
    # Head 1 profile-coupling thermometers on spom OE proteome, scer deleteome response, and human RPE1 Perturb-seq
    (24, 1, "pert_thermo:spom_oez_prof", "spom_oez", "oeztuerk2022_pombe_proteome", "scalar", 1, -1, ("oeztuerk2022_pombe_proteome", "oeztuerk2022_pombe_proteome_resp"), 1.0),
    (25, 1, "pert_thermo:spom_oez_resp_prof", "spom_oez", "oeztuerk2022_pombe_proteome_resp", "scalar", 1, -1, ("oeztuerk2022_pombe_proteome", "oeztuerk2022_pombe_proteome_resp"), 0.8),
    (26, 1, "pert_thermo:scer_kem_resp_prof", "scer_kem", "kemmeren2014_deleteome_resp", "scalar", 1, -1, ("kemmeren2014_deleteome", "kemmeren2014_deleteome_resp"), 0.8),
    (27, 1, "pert_thermo:replogle_rpe1_prof", "replogle_rpe1", "replogle2022_rpe1", "scalar", 1, -1, ("replogle2022_rpe1", "replogle2022_rpe1_resp"), 0.8),
)
N_PERT_THERMOS = len(PERT_THERMO_SPECS)

# Canonical column specs: (name, transform, skip_scale)
# transform in {"none", "log1p", "slog1p", "neg_log10_p", "div2"}
GENE_STATIC_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("protein_len", "log1p", False),
    ("n_res", "log1p", False),
    ("plddt_mean", "none", False),
    ("frac_lt50", "none", False),
    ("frac_ge90", "none", False),
    ("longest_disordered", "log1p", False),
    ("rg_norm", "none", False),
    ("asphericity", "none", False),
    ("mean_neighbors", "none", False),
    ("rel_contact_order", "none", False),
    ("frac_helix", "none", False),
    ("frac_strand", "none", False),
    ("frac_coil", "none", False),
    ("paxdb_log10_ppm", "none", False),
    ("paxdb_rank_pct", "none", False),
    ("rsa_mean", "none", False),
    ("rsa_p90", "none", False),
    ("pocket_8a_mean_omega_constraint_mean", "none", False),
    ("pocket_8a_mean_omega_constraint_p90", "none", False),
    ("mam_omega_site_eb_mean", "none", False),
    ("mam_omega_site_eb_p90", "none", False),
    ("n_functional_sites", "log1p", False),
    ("ddpca_folding_ddg_mean", "none", False),
    ("ddpca_folding_ddg_p90", "none", False),
    ("ddpca_binding_ddg_mean", "none", False),
    ("ddpca_binding_ddg_p90", "none", False),
    ("og_size", "log1p", False),
    ("is_giant", "none", True),
    ("has_wgd", "none", True),
)
assert len(GENE_STATIC_SPEC) == D_GENE_STATIC

CELL_STATE_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("mrna_raw", "none", False),
    ("mrna_z", "none", False),
    ("mrna_lin_z", "none", False),
    ("protein1_z", "none", False),
    ("protein2_z", "none", False),
    ("cn_raw", "log1p", False),
    ("cn_z", "none", False),
    ("somatic_inact", "none", True),
    ("somatic_homdel", "none", True),
    ("meth_z", "none", False),
)
CELL_STATE_COLS: tuple[str, ...] = tuple(c for c, _, _ in CELL_STATE_SPEC)
N_CELL_RAW = len(CELL_STATE_SPEC)  # 10

POCKET_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("global_tm_score", "none", False),
    ("pocket_volume_a", "log1p", False),
    ("pocket_volume_b", "log1p", False),
    ("pocket_volume_ratio", "none", False),
    ("alpha_sphere_iou", "none", False),
    ("esp_pearson_r", "none", False),
    ("pka_shift_rmsd", "none", False),
    ("hydropathy_corr", "none", False),
    ("pharmacophore_jaccard", "none", False),
    ("pocket_equivalence", "none", False),
    ("global_vs_pocket_div", "none", False),
)
POCKET_TIED_PAIRS: tuple[tuple[int, int], ...] = ((1, 2),)

SWAP_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("dg_bind_a", "none", False),
    ("dg_bind_b", "none", False),
    ("ddg_swap_ab", "none", False),
    ("ddg_swap_ba", "none", False),
    ("clash_delta_ab", "none", False),
    ("clash_delta_ba", "none", False),
    ("bsa_delta_ab", "none", False),
    ("bsa_delta_ba", "none", False),
    ("hbond_pres_ab", "none", False),
    ("hbond_pres_ba", "none", False),
    ("swap_feas_ab", "none", False),
    ("swap_feas_ba", "none", False),
    ("mean_ddg_swap", "none", False),
    ("max_ddg_swap", "none", False),
    ("min_swap_feas", "none", False),
    ("mean_swap_feas", "none", False),
    ("n_partners_a", "log1p", False),
    ("n_partners_b", "log1p", False),
)
SWAP_TIED_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (16, 17))

HETEROMER_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("interface_bsa", "log1p", False),
    ("interface_bsa_frac", "none", False),
    ("voronoi_contact_area", "log1p", False),
    ("dg_bind_ab", "none", False),
    ("has_dca", "none", True),
    ("inter_dca_mean_contact", "none", False),
    ("inter_dca_max", "none", False),
    ("inter_dca_enrichment", "none", False),
    ("anm_inter_dccm_mean", "none", False),
    ("prs_inter_bidir_mean", "none", False),
    ("obligate_score", "none", False),
    ("het_vs_backup_margin", "none", False),
)
assert len(HETEROMER_RAW_SPEC) == D_HETEROMER

ASSEMBLY_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("gnm_connected", "none", True),
    ("anm_connected", "none", True),
    ("gnm_dccm_mean", "none", False),
    ("gnm_dccm_max", "none", False),
    ("gnm_dccm_abs_mean", "none", False),
    ("anm_dccm_mean", "none", False),
    ("anm_dccm_max", "none", False),
    ("prs_sym_mean", "none", False),
    ("prs_rel_baseline", "none", False),
    ("fiedler_sign_agree", "none", False),
    ("voronoi_area", "log1p", False),
)
assert len(ASSEMBLY_RAW_SPEC) == D_ASSEMBLY

COMPLEX_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("same_complex", "none", True),
    ("shared_complex_count", "log1p", False),
    ("co_complex_jaccard", "none", False),
    ("subunit_pmi", "none", False),
    ("min_shared_complex_size", "log1p", False),
    ("max_stoich_product", "log1p", False),
    ("intra_assembly_dist", "none", False),
)
assert len(COMPLEX_RAW_SPEC) == D_COMPLEX

ROUTE_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("r_wt", "none", False),
    ("r_minus_min", "none", False),
    ("r_minus_max", "none", False),
    ("r_minus_ab", "none", False),
    ("resistance_epistasis", "slog1p", False),
    ("any_single_cut", "none", True),
    ("both_single_cut", "none", True),
    ("double_cut_ab", "none", True),
    ("flow_wt", "slog1p", False),
    ("flow_minus_min", "slog1p", False),
    ("flow_minus_max", "slog1p", False),
    ("flow_minus_ab", "slog1p", False),
    ("synthetic_cut_gap", "none", False),
    ("is_series_tandem", "none", True),
    ("is_synthetic_cut", "none", True),
    ("shortest_path_dist", "none", False),
    ("aa_2hop_raw", "slog1p", False),
    ("ra_2hop_raw", "slog1p", False),
    ("aa_2hop_norm", "none", False),
    ("ra_2hop_norm", "none", False),
    ("aa_3hop_raw", "slog1p", False),
    ("ra_3hop_raw", "slog1p", False),
    ("aa_3hop_norm", "none", False),
    ("ra_3hop_norm", "none", False),
)
assert len(ROUTE_RAW_SPEC) == D_ROUTE

PLM_GEOM_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("esmc_cos", "none", False),
    ("esmc_l2", "none", False),
    ("esmc_c3_max", "none", False),
    ("esmc_iso_margin", "none", False),
    ("esmc_recip_mnn", "none", False),
    ("saprot_cos", "none", False),
    ("saprot_l2", "none", False),
    ("saprot_c3_max", "none", False),
    ("saprot_iso_margin", "none", False),
    ("saprot_recip_mnn", "none", False),
    ("y1000_growth_corr", "none", False),
    ("expr_native_corr", "none", False),
    ("hom_ident", "none", False),
    ("hom_iso_margin", "none", False),
    ("is_wgd_pair", "none", True),
    ("expr_pop_corr", "none", False),
    ("ppi_emb_cos", "none", False),
    ("ppi_transfer_aa2", "slog1p", False),
)
assert len(PLM_GEOM_RAW_SPEC) == D_PLM_GEOM

PAGEL_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("s_pagel", "none", False),
    ("lrt", "slog1p", False),
    ("p_value", "neg_log10_p", False),
    ("log_ratio_b_given_a", "none", False),
    ("log_ratio_a_given_b", "none", False),
    ("n_tips_both_observed", "log1p", False),
    ("expected_avoided_double_loss", "slog1p", False),
    ("expected_coloss", "slog1p", False),
    ("expected_loss_a", "log1p", False),
    ("expected_loss_b", "log1p", False),
    ("n_loss_leaves_a", "log1p", False),
    ("n_loss_leaves_b", "log1p", False),
)
PAGEL_TIED_PAIRS: tuple[tuple[int, int], ...] = ((3, 4), (8, 9), (10, 11))

OMEGA_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("delta_log_omega_sym", "none", False),
    ("delta_log_omega_b_given_a", "none", False),
    ("delta_log_omega_a_given_b", "none", False),
    ("se_sym", "none", False),
    ("t_stat_sym", "none", False),
    ("p_value_sym", "neg_log10_p", False),
    ("sister_delta_sym", "none", False),
    ("sister_delta_b_given_a", "none", False),
    ("sister_delta_a_given_b", "none", False),
    ("sister_t_stat_sym", "none", False),
    ("sister_p_value_sym", "neg_log10_p", False),
    ("n_informative_branches", "log1p", False),
    ("is_ortholog_proj", "none", True),
)
OMEGA_TIED_PAIRS: tuple[tuple[int, int], ...] = ((1, 2), (7, 8))

RASCH_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("n_support", "log1p", False),
    ("obs_ab", "log1p", False),
    ("mu_ab", "log1p", False),
    ("var_ab", "log1p", False),
    ("z_raw", "none", False),
    ("log_odds_raw", "none", False),
    ("p_depletion", "neg_log10_p", False),
    ("p_enrichment", "neg_log10_p", False),
    ("z_resid", "none", False),
    ("log_odds_resid", "none", False),
    ("p_resid", "neg_log10_p", False),
    ("synteny", "div2", True),  # 0=trans -> 0.0, 1=diff_arm -> 0.5, 2=same_arm -> 1.0
    ("genomic_dist_bp", "log1p", False),
)
assert len(RASCH_RAW_SPEC) == D_RASCH

PERT_RAW_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("gls_coess", "none", False),
    ("profile_corr", "none", False),
    ("cliff_lin_ab", "none", False),
    ("cliff_lin_ba", "none", False),
    ("cliff_hinge_ab", "none", False),
    ("cliff_hinge_ba", "none", False),
    ("cliff_cn_ab", "none", False),
    ("cliff_cn_ba", "none", False),
    ("cliff_prot_ab", "none", False),
    ("cliff_prot_ba", "none", False),
    ("cliff_inact_ab", "none", False),
    ("cliff_inact_ba", "none", False),
    ("recoil_ab", "none", False),
    ("recoil_ba", "none", False),
    ("is_ortholog_proj", "none", True),
    ("n_ortho_pairs", "log1p", True),
)
PERT_TIED_PAIRS: tuple[tuple[int, int], ...] = ((2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13))
assert len(PERT_RAW_SPEC) == D_PERT


# ---------------------------------------------------------------------------
# Numeric, Bitmask, and Cohort-Family Helpers
# ---------------------------------------------------------------------------


def _apply_transform(arr: np.ndarray, obs: np.ndarray, kind: str) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    if not obs.any():
        return out
    v = arr[obs].astype(np.float64)
    if kind == "none":
        t = v
    elif kind == "log1p":
        t = np.log1p(np.maximum(v, 0.0))
    elif kind == "slog1p":
        t = np.sign(v) * np.log1p(np.abs(v))
    elif kind == "neg_log10_p":
        t = -np.log10(np.clip(v, 1e-30, 1.0))
    elif kind == "div2":
        t = v * 0.5
    else:
        raise ValueError(f"Unknown transform: {kind}")
    out[obs] = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out


def _extract_col_polars(df: pl.DataFrame, col: str, tr: str) -> tuple[np.ndarray, np.ndarray]:
    """Read ONE Polars column into `(vals_f32 [N], obs_bool [N])` preserving true Arrow NULLs."""
    n = df.height
    if col not in df.columns:
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=bool)
    s = df[col]
    is_null = s.is_null().to_numpy().astype(bool, copy=False)
    if s.dtype == pl.Boolean:
        raw = s.fill_null(False).to_numpy().astype(np.float32)
        ok = ~is_null
    else:
        raw = s.fill_null(0).to_numpy().astype(np.float32, copy=False)
        ok = (~is_null) & np.isfinite(raw)
    return _apply_transform(raw, ok, tr), ok


def _fit_col_stats(
    vals_list: list[np.ndarray], obs_list: list[np.ndarray], train_mask: np.ndarray
) -> tuple[float, float]:
    tm = train_mask.astype(bool, copy=False)
    samples = []
    for v, o in zip(vals_list, obs_list):
        m = tm & o
        if m.any():
            arr = v[m]
            if arr.size > 300_000:
                arr = arr[:: max(1, arr.size // 300_000)]
            samples.append(arr.astype(np.float64))
    if not samples:
        return 0.0, 1.0
    pooled = np.concatenate(samples) if len(samples) > 1 else samples[0]
    q25, q50, q75 = np.percentile(pooled, [25.0, 50.0, 75.0])
    iqr_s = (q75 - q25) / 1.3489795
    sd = float(np.std(pooled))
    if iqr_s > 1e-4:
        # Guard zero-inflated heavy-tailed columns (e.g. resistance_epistasis) from crushing to +-6
        s_val = float(max(iqr_s, 0.25 * sd)) if sd > 1e-4 else float(iqr_s)
    else:
        s_val = sd if sd > 1e-4 else 1.0
    return float(q50), s_val


def _extract_pa_columns(
    tbl: pa.Table,
    spec: tuple[tuple[str, str, bool], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Read PyArrow columns into `(values_f32 [N, D], obs_bool [N, D])` preserving true Arrow NULLs."""
    n = tbl.num_rows
    d = len(spec)
    vals = np.zeros((n, d), dtype=np.float32)
    obs = np.zeros((n, d), dtype=bool)
    names = set(tbl.column_names)
    for j, (col, tr, _skip) in enumerate(spec):
        if col not in names:
            continue
        chunked = tbl[col].combine_chunks()
        is_null = chunked.is_null().to_numpy(zero_copy_only=False).astype(bool, copy=False)
        if pa.types.is_boolean(chunked.type):
            raw = chunked.fill_null(False).to_numpy(zero_copy_only=False).astype(np.float32)
            ok = ~is_null
        else:
            raw = chunked.fill_null(0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            ok = (~is_null) & np.isfinite(raw)
        vals[:, j] = _apply_transform(raw, ok, tr)
        obs[:, j] = ok
    return vals, obs


def _pack_bits_u32(obs: np.ndarray) -> np.ndarray:
    n, d = obs.shape
    assert d <= 32
    out = np.zeros(n, dtype=np.uint32)
    for j in range(d):
        out |= obs[:, j].astype(np.uint32) << np.uint32(j)
    return out


def _unpack_bits_u32(bits: np.ndarray, d: int) -> np.ndarray:
    shifts = np.arange(d, dtype=np.uint32)
    return ((bits[..., None] >> shifts) & np.uint32(1)).astype(bool)


def _norm_ctx_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).split("|", 1)[0].upper())


def _infer_timescale_id(kind: int, name: str) -> int:
    if kind == EVO_KIND_OMEGA:
        return 2
    if kind == EVO_KIND_RASCH:
        if any(tok in name for tok in ("tcga", "pcawg", "ccle")):
            return 4
        return 3
    if any(tok in name for tok in ("eukaryota", "metazoa", "bacteria", "odb_fungi", "ascomycota", "firmicutes")):
        return 0
    return 1


def infer_pert_role(assay_name: str) -> int:
    """Map perturbation assay name to shared cross-species functional role (`0..3`)."""
    a = assay_name.lower()
    if a in ("depmap_26q1", "depmap_24q4", "projectscore"):
        return PERT_ROLE_VIAB_KO_CLIFF
    if a == "demeter2":
        return PERT_ROLE_VIAB_KD_CLIFF
    # `*_resp` profile matrices only carry `profile_corr` (never `recoil_ab`), so share the profile role.
    if a.endswith("_resp"):
        return PERT_ROLE_CHEMGEN_PROFILE
    if any(tok in a for tok in ("replogle", "kemmeren", "oeztuerk", "creeds", "kinase_deletions")):
        return PERT_ROLE_DIRECT_RECOIL
    return PERT_ROLE_CHEMGEN_PROFILE


def evo_cohort_family(source_name: str) -> str:
    """Group twin event views of the same biological cohort & nested Pagel clade trees.

    Prevents within-cohort (`tcga_pancan_{inact,del2,homdel_abs}`, r=0.976) and nested-clade
    (`mammalia ⊂ vertebrata`, r=0.709) target leakage during `Principia-Evo` masked-clade training.
    """
    if source_name.startswith("rasch:"):
        cid = source_name.split(":", 1)[1]
        for prefix in (
            "tcga_pancan",
            "pcawg_wgs",
            "ccle_depmap",
            "kg_human",
            "peter2018_scer",
            "jeffares2015_spom",
            "cendr_cele",
        ):
            if cid.startswith(prefix):
                return f"rasch_fam:{prefix}"
        return f"rasch_fam:{cid}"
    if source_name.startswith("pagel:"):
        cid = source_name.split(":", 1)[1]
        for sp in SPECIES_LIST:
            if f"_{sp}_" in f"_{cid}_" or cid.startswith(f"loss_{sp}_") or cid.endswith(f"_{sp}_loss"):
                return f"pagel_fam:{sp}"
        return f"pagel_fam:{cid}"
    return source_name


def _pair_sym_max_min(
    va: np.ndarray, oa: np.ndarray, vb: np.ndarray, ob: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    both = oa & ob
    either = oa | ob
    mx = np.where(both, np.maximum(va, vb), np.where(oa, va, np.where(ob, vb, 0.0)))
    mn = np.where(both, np.minimum(va, vb), np.where(oa, va, np.where(ob, vb, 0.0)))
    return mx, either, mn, either


def _pair_sym_mean(
    va: np.ndarray, oa: np.ndarray, vb: np.ndarray, ob: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    both = oa & ob
    either = oa | ob
    mu = np.where(both, 0.5 * (va + vb), np.where(oa, va, np.where(ob, vb, 0.0)))
    return mu, either


# ---------------------------------------------------------------------------
# Train-Only Robust Scalers & Vocabularies (Serializable into Checkpoints)
# ---------------------------------------------------------------------------


@dataclass
class BlockScaler:
    median: np.ndarray     # float32 (D,)
    scale: np.ndarray      # float32 (D,)
    skip_scale: np.ndarray  # bool (D,)

    def transform(self, vals: np.ndarray, obs: np.ndarray, clip: float = 6.0) -> np.ndarray:
        out = np.zeros_like(vals, dtype=np.float32)
        if not obs.any():
            return out
        z = (vals.astype(np.float32) - self.median) / self.scale
        z = np.where(self.skip_scale, vals.astype(np.float32), np.clip(z, -clip, clip))
        return np.where(obs, z, 0.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
            "skip_scale": self.skip_scale.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BlockScaler:
        sk = d["skip_scale"] if "skip_scale" in d else d["is_binary"]
        return cls(
            median=np.asarray(d["median"], dtype=np.float32),
            scale=np.asarray(d["scale"], dtype=np.float32),
            skip_scale=np.asarray(sk, dtype=bool),
        )


def fit_block_scaler(
    vals: np.ndarray,
    obs: np.ndarray,
    train_mask: np.ndarray,
    skip_scale: tuple[bool, ...] | list[bool],
    tied_pairs: tuple[tuple[int, int], ...] = (),
) -> BlockScaler:
    """Fit robust median/IQR scaler strictly on `train_mask` rows with optional symmetry-tied pairs."""
    d = vals.shape[1]
    med = np.zeros(d, dtype=np.float32)
    sc = np.ones(d, dtype=np.float32)
    skip_arr = np.asarray(skip_scale, dtype=bool)
    tm = train_mask.astype(bool)

    tied_members: dict[int, int] = {}
    for i, j in tied_pairs:
        tied_members[i] = j
        tied_members[j] = i

    done: set[int] = set()
    for j in range(d):
        if j in done:
            continue
        if skip_arr[j]:
            med[j] = 0.0
            sc[j] = 1.0
            done.add(j)
            continue
        cols = [j, tied_members[j]] if j in tied_members else [j]
        v_list = [vals[:, c] for c in cols]
        o_list = [obs[:, c] for c in cols]
        m_val, s_val = _fit_col_stats(v_list, o_list, tm)
        for c in cols:
            med[c] = m_val
            sc[c] = s_val
            done.add(c)
    return BlockScaler(median=med, scale=sc, skip_scale=skip_arr)


@dataclass
class CorpusState:
    """Frozen train-only scalers, per-species cell-state scalers/floors, thermometer stats, and vocabularies."""

    scalers: dict[str, BlockScaler] = field(default_factory=dict)
    cell_state_scalers: dict[str, BlockScaler] = field(default_factory=dict)
    cell_ko_floor: dict[str, float] = field(default_factory=dict)
    thermo_stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    evo_source_to_id: dict[str, int] = field(default_factory=dict)
    pert_assay_to_id: dict[str, int] = field(default_factory=dict)
    lineage_to_id: dict[str, int] = field(default_factory=lambda: {"__unk__": 0, "__pan__": 1})

    def to_dict(self) -> dict[str, Any]:
        return {
            "scalers": {k: v.to_dict() for k, v in self.scalers.items()},
            "cell_state_scalers": {k: v.to_dict() for k, v in self.cell_state_scalers.items()},
            "cell_ko_floor": {k: float(v) for k, v in self.cell_ko_floor.items()},
            "thermo_stats": {k: [float(v[0]), float(v[1])] for k, v in self.thermo_stats.items()},
            "evo_source_to_id": dict(self.evo_source_to_id),
            "pert_assay_to_id": dict(self.pert_assay_to_id),
            "lineage_to_id": dict(self.lineage_to_id),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CorpusState:
        return cls(
            scalers={k: BlockScaler.from_dict(v) for k, v in d.get("scalers", {}).items()},
            cell_state_scalers={k: BlockScaler.from_dict(v) for k, v in d.get("cell_state_scalers", {}).items()},
            cell_ko_floor={k: float(v) for k, v in d.get("cell_ko_floor", {}).items()},
            thermo_stats={k: (float(v[0]), float(v[1])) for k, v in d.get("thermo_stats", {}).items()},
            evo_source_to_id=dict(d.get("evo_source_to_id", {})),
            pert_assay_to_id=dict(d.get("pert_assay_to_id", {})),
            lineage_to_id=dict(d.get("lineage_to_id", {"__unk__": 0, "__pan__": 1})),
        )


# ---------------------------------------------------------------------------
# Compact Indexed Table Containers
# ---------------------------------------------------------------------------


@dataclass
class PairFeatureStore:
    keys: np.ndarray       # uint64 (N,) strictly sorted unique
    vals: np.ndarray       # float16 (N, D)
    obs_bits: np.ndarray   # uint32 (N,)
    dim: int

    def lookup(self, pkeys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = len(pkeys)
        if len(self.keys) == 0 or b == 0:
            return (
                np.zeros((b, self.dim), dtype=np.float32),
                np.zeros((b, self.dim), dtype=bool),
                np.zeros(b, dtype=bool),
            )
        idx = np.searchsorted(self.keys, pkeys)
        safe = np.minimum(idx, len(self.keys) - 1)
        found = (idx < len(self.keys)) & (self.keys[safe] == pkeys)
        vals = np.zeros((b, self.dim), dtype=np.float32)
        obs = np.zeros((b, self.dim), dtype=bool)
        if found.any():
            fi = safe[found]
            vals[found] = self.vals[fi].astype(np.float32)
            obs[found] = _unpack_bits_u32(self.obs_bits[fi], self.dim)
        return vals, obs, found


@dataclass
class MultiRowPairStore:
    keys: np.ndarray         # uint64 (N,) sorted non-decreasing
    sub_id: np.ndarray       # int16 (N,)
    vals: np.ndarray         # float16 (N, D)
    obs_bits: np.ndarray     # uint32 (N,)
    dim: int
    y_signed: np.ndarray | None = None    # float32 (N,)
    y_obs: np.ndarray | None = None       # bool (N,)
    y_weight: np.ndarray | None = None    # float32 (N,)
    timescale: np.ndarray | None = None   # int8 (N,)

    def range_lookup(self, pkeys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(self.keys) == 0:
            z = np.zeros(len(pkeys), dtype=np.int64)
            return z, z
        lo = np.searchsorted(self.keys, pkeys, side="left")
        hi = np.searchsorted(self.keys, pkeys, side="right")
        return lo, hi


@dataclass
class SpeciesCellStates:
    ctx_to_idx: dict[str, int]
    ctx_lineage_id: np.ndarray   # int32 (n_ctx,)
    pan_idx: int
    gid_offset: int
    n_genes: int
    vals_raw: np.ndarray         # float16 (n_ctx, n_genes, 10)
    obs_bits: np.ndarray         # uint16 (n_ctx, n_genes)


@dataclass
class HumanViabAssay:
    assay_id: str
    pert_assay_idx: int
    mechanism: str
    dose_remaining: float
    ctx_cell_idx: np.ndarray
    ctx_lineage_id: np.ndarray
    viab: np.ndarray
    viab_obs: np.ndarray
    contrast_lin: dict[int, list[tuple[int, np.ndarray, np.ndarray]]]


@dataclass
class BasePertIndex:
    """Lazy-loaded single-gene perturbation & recoil supervision index (strictly train-split)."""

    splits: tuple[str, ...]
    human_train_gids: np.ndarray
    human_gid_to_col: dict[int, int]
    human_assays: list[HumanViabAssay]
    human_pair_a: np.ndarray
    human_pair_b: np.ndarray
    human_pair_high_signal_idx: np.ndarray  # indices of unlabeled paralog/PPI/complex pairs (zero SL labels!)
    nonhuman_gids: np.ndarray
    nonhuman_sp_ids: np.ndarray
    nonhuman_pert_assay_idx: np.ndarray
    nonhuman_dose: np.ndarray
    nonhuman_viab: np.ndarray
    nonhuman_partner_by_gid: dict[int, np.ndarray]
    nonhuman_train_gids_by_sp: dict[int, np.ndarray]
    recoil_sp_id: np.ndarray
    recoil_pert_gid: np.ndarray
    recoil_resp_gid: np.ndarray
    recoil_ctx_str: np.ndarray
    recoil_assay_id: np.ndarray
    recoil_dose: np.ndarray
    recoil_z: np.ndarray


# ---------------------------------------------------------------------------
# FlatCorpus
# ---------------------------------------------------------------------------


class FlatCorpus:
    """Unified flat-Parquet corpus loader for Principia-Evo, Principia-Base, and Principia."""

    def __init__(
        self,
        corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
        *,
        load_cell_pert: bool = True,
        frozen_state: CorpusState | None = None,
        freeze_vocabs: bool = False,
        freeze_evo_vocab: bool | None = None,
        freeze_pert_vocab: bool | None = None,
        strict_optional_tables: bool = False,
        use_cache: bool = True,
    ) -> None:
        self.corpus_dir = Path(corpus_dir).expanduser().resolve()
        self.load_cell_pert = bool(load_cell_pert)
        self._freeze_evo_vocab = bool(freeze_vocabs if freeze_evo_vocab is None else freeze_evo_vocab)
        self._freeze_pert_vocab = bool(freeze_vocabs if freeze_pert_vocab is None else freeze_pert_vocab)
        self._freeze_lineage_vocab = bool(freeze_vocabs if freeze_pert_vocab is None else freeze_pert_vocab)
        self.state = frozen_state if frozen_state is not None else CorpusState()
        self.missing_optional_tables: list[str] = []
        self._base_pert: BasePertIndex | None = None
        self.use_cache = bool(use_cache)

        if strict_optional_tables:
            expected_opt = [
                "biophys_pocket.parquet",
                "biophys_swap.parquet",
                "biophys_heteromer.parquet",
                "biophys_assembly.parquet",
                "biophys_complex_stoich.parquet",
                "biophys_route.parquet",
                "biophys_plm_geom.parquet",
                "evo_pagel.parquet",
                "evo_omega.parquet",
                "evo_rasch.parquet",
                "backups.parquet",
            ]
            if self.load_cell_pert:
                expected_opt.extend(["pert_pair_surfaces.parquet", "pert_pair_ortho.parquet"])
            absent = [t for t in expected_opt if not (self.corpus_dir / t).exists()]
            if absent:
                raise FileNotFoundError(
                    f"Optional corpus tables absent under strict_optional_tables=True in {self.corpus_dir}: {absent}"
                )

        cache_fp = self._compute_cache_fingerprint(frozen_state)
        cache_dir = self.corpus_dir / "_index_cache" / f"{CACHE_VERSION}_{cache_fp[:16]}_{'full' if load_cell_pert else 'evo'}"

        loaded_from_cache = False
        if self.use_cache and (cache_dir / "manifest.json").exists():
            loaded_from_cache = self._try_load_cache(cache_dir, cache_fp)

        if not loaded_from_cache:
            self._load_genes_and_orthogroups()
            self._load_pair_universe()
            self._load_biophys_tables()
            self._load_evo_tables()
            self._load_backups()
            self.cell_states: dict[int, SpeciesCellStates] = {}
            self.alias_exact: dict[tuple[int, str], tuple[str, str, bool]] = {}
            self.alias_norm: dict[tuple[int, str], tuple[str, str, bool]] = {}
            self.pert_surfaces = MultiRowPairStore(
                keys=np.empty(0, dtype=np.uint64),
                sub_id=np.empty(0, dtype=np.int16),
                vals=np.empty((0, D_PERT), dtype=np.float16),
                obs_bits=np.empty(0, dtype=np.uint32),
                dim=D_PERT,
            )
            if self.load_cell_pert:
                self._load_context_aliases()
                self._load_cell_states()
                self._load_pert_pair_surfaces()
            self._build_evo_pair_index()
            if self.use_cache:
                self._write_cache_atomic(cache_dir, cache_fp)

        # Build reverse map `evo_source_id -> cohort_family` for grouped masking
        self._evo_sid_to_family: dict[int, str] = {
            sid: evo_cohort_family(name) for name, sid in self.state.evo_source_to_id.items()
        }
        # Precompute human KO assay IDs, assay roles, and perturbation thermometer lookup maps
        self._human_ko_pert_ids: set[int] = {
            self.state.pert_assay_to_id[a]
            for a in HUMAN_KO_VIAB_ASSAYS
            if a in self.state.pert_assay_to_id
        }
        self._pert_aid_to_role: dict[int, int] = {
            aid: infer_pert_role(name) for name, aid in self.state.pert_assay_to_id.items()
        }
        self._pert_thermo_group_mask_aids: dict[str, set[int]] = {}
        self._pert_source_aid_to_thermos: dict[int, list[tuple[int, int, str, str, str, int, int, float]]] = {}
        for tid, hid, tname, gname, src_assay, mode, ca, cb, mask_names, w_t in PERT_THERMO_SPECS:
            gset = self._pert_thermo_group_mask_aids.setdefault(gname, set())
            for mn in mask_names:
                if mn in self.state.pert_assay_to_id:
                    gset.add(self.state.pert_assay_to_id[mn])
            if src_assay in self.state.pert_assay_to_id:
                src_aid = self.state.pert_assay_to_id[src_assay]
                self._pert_source_aid_to_thermos.setdefault(src_aid, []).append(
                    (tid, hid, tname, gname, mode, ca, cb, float(w_t))
                )
        h_scs = self.cell_states.get(SPECIES_TO_ID["human"])
        self._human_exact_ctxs: list[str] = (
            sorted(c for c in h_scs.ctx_to_idx.keys() if c != "__pan__")
            if h_scs is not None
            else []
        )

        if self.missing_optional_tables:
            msg = (
                f"Optional corpus tables absent in {self.corpus_dir} "
                f"(emitting all-NULL masks for those token families): {self.missing_optional_tables}"
            )
            if strict_optional_tables:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    # ------------------------------------------------------------------
    # Atomic Self-Invalidating Disk Cache
    # ------------------------------------------------------------------

    def _parquet_inventory(self) -> list[tuple[str, int, int]]:
        items = []
        for p in sorted(self.corpus_dir.glob("*.parquet")):
            st = p.stat()
            items.append((p.name, int(st.st_size), int(st.st_mtime_ns)))
        return items

    def _compute_cache_fingerprint(self, frozen_state: CorpusState | None) -> str:
        payload = {
            "ver": CACHE_VERSION,
            "load_cell_pert": self.load_cell_pert,
            "freeze_evo": self._freeze_evo_vocab,
            "freeze_pert": self._freeze_pert_vocab,
            "parquets": self._parquet_inventory(),
            "frozen_state": frozen_state.to_dict() if frozen_state is not None else None,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()

    def _save_pair_store(self, d: Path, name: str, store: PairFeatureStore) -> None:
        np.save(d / f"{name}_keys.npy", store.keys)
        np.save(d / f"{name}_vals.npy", store.vals)
        np.save(d / f"{name}_bits.npy", store.obs_bits)

    def _load_pair_store(self, d: Path, name: str, dim: int) -> PairFeatureStore:
        return PairFeatureStore(
            keys=np.load(d / f"{name}_keys.npy", mmap_mode="r"),
            vals=np.load(d / f"{name}_vals.npy", mmap_mode="r"),
            obs_bits=np.load(d / f"{name}_bits.npy", mmap_mode="r"),
            dim=dim,
        )

    def _save_multi_store(self, d: Path, name: str, store: MultiRowPairStore) -> None:
        np.save(d / f"{name}_keys.npy", store.keys)
        np.save(d / f"{name}_sub.npy", store.sub_id)
        np.save(d / f"{name}_vals.npy", store.vals)
        np.save(d / f"{name}_bits.npy", store.obs_bits)
        if store.y_signed is not None:
            np.save(d / f"{name}_ys.npy", store.y_signed)
            np.save(d / f"{name}_yo.npy", store.y_obs)
            np.save(d / f"{name}_yw.npy", store.y_weight)
            np.save(d / f"{name}_ts.npy", store.timescale)

    def _load_multi_store(self, d: Path, name: str, dim: int, *, has_targets: bool) -> MultiRowPairStore:
        return MultiRowPairStore(
            keys=np.load(d / f"{name}_keys.npy", mmap_mode="r"),
            sub_id=np.load(d / f"{name}_sub.npy", mmap_mode="r"),
            vals=np.load(d / f"{name}_vals.npy", mmap_mode="r"),
            obs_bits=np.load(d / f"{name}_bits.npy", mmap_mode="r"),
            dim=dim,
            y_signed=np.load(d / f"{name}_ys.npy", mmap_mode="r") if has_targets else None,
            y_obs=np.load(d / f"{name}_yo.npy", mmap_mode="r") if has_targets else None,
            y_weight=np.load(d / f"{name}_yw.npy", mmap_mode="r") if has_targets else None,
            timescale=np.load(d / f"{name}_ts.npy", mmap_mode="r") if has_targets else None,
        )

    def _write_cache_atomic(self, cache_dir: Path, fp: str) -> None:
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir.parent / f".tmp_{cache_dir.name}_{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            np.save(tmp / "gene_sp_id.npy", self.gene_sp_id)
            np.save(tmp / "gene_split_id.npy", self.gene_split_id)
            np.save(tmp / "gene_static_vals.npy", self.gene_static_vals)
            np.save(tmp / "gene_static_obs.npy", self.gene_static_obs)
            np.save(tmp / "pu_keys.npy", self.pu_keys)
            np.save(tmp / "pu_ga.npy", self.pu_ga)
            np.save(tmp / "pu_gb.npy", self.pu_gb)
            np.save(tmp / "pu_sp_id.npy", self.pu_sp_id)
            np.save(tmp / "pu_split_id.npy", self.pu_split_id)
            np.save(tmp / "pu_is_paralog.npy", self.pu_is_paralog)
            np.save(tmp / "pu_in_slb.npy", self.pu_in_slb)
            np.save(tmp / "pu_in_ppi.npy", self.pu_in_ppi)
            np.save(tmp / "pu_in_complex.npy", self.pu_in_complex)
            np.save(tmp / "pu_evo_count.npy", self.pu_evo_count)
            np.save(tmp / "pu_has_bio.npy", self.pu_has_bio)
            np.save(tmp / "pu_has_route.npy", self.pu_has_route)
            np.save(tmp / "pu_has_het_cpx.npy", self.pu_has_het_cpx)
            np.save(tmp / "pu_has_para_struct.npy", self.pu_has_para_struct)
            np.save(tmp / "pu_pert_count.npy", self.pu_pert_count)

            self._save_pair_store(tmp, "pocket", self.pocket_store)
            self._save_pair_store(tmp, "swap", self.swap_store)
            self._save_pair_store(tmp, "heteromer", self.heteromer_store)
            self._save_pair_store(tmp, "assembly", self.assembly_store)
            self._save_pair_store(tmp, "complex", self.complex_store)
            self._save_pair_store(tmp, "route", self.route_store)
            self._save_pair_store(tmp, "plm_geom", self.plm_geom_store)
            np.save(tmp / "route_epi_y.npy", self.route_epi_y)
            np.save(tmp / "route_epi_o.npy", self.route_epi_obs)
            np.save(tmp / "route_aa2_y.npy", self.route_aa2_y)
            np.save(tmp / "route_aa2_o.npy", self.route_aa2_obs)
            np.save(tmp / "route_aa3_y.npy", self.route_aa3_y)
            np.save(tmp / "route_aa3_o.npy", self.route_aa3_obs)
            np.save(tmp / "route_ppi_emb_y.npy", self.route_ppi_emb_y)
            np.save(tmp / "route_ppi_emb_o.npy", self.route_ppi_emb_obs)
            np.save(tmp / "route_ppi_tr_y.npy", self.route_ppi_tr_y)
            np.save(tmp / "route_ppi_tr_o.npy", self.route_ppi_tr_obs)
            np.save(tmp / "het_margin_y.npy", self.het_margin_y)
            np.save(tmp / "het_margin_o.npy", self.het_margin_obs)
            np.save(tmp / "het_obligate_y.npy", self.het_obligate_y)
            np.save(tmp / "het_obligate_o.npy", self.het_obligate_obs)
            np.save(tmp / "cpx_jaccard_y.npy", self.cpx_jaccard_y)
            np.save(tmp / "cpx_jaccard_o.npy", self.cpx_jaccard_obs)
            np.save(tmp / "cpx_pmi_y.npy", self.cpx_pmi_y)
            np.save(tmp / "cpx_pmi_o.npy", self.cpx_pmi_obs)
            np.save(tmp / "para_pocket_eq_y.npy", self.pocket_eq_y)
            np.save(tmp / "para_pocket_eq_o.npy", self.pocket_eq_obs)
            np.save(tmp / "para_swap_feas_y.npy", self.swap_feas_y)
            np.save(tmp / "para_swap_feas_o.npy", self.swap_feas_obs)
            np.save(tmp / "para_plm_esmc_y.npy", self.plm_esmc_y)
            np.save(tmp / "para_plm_esmc_o.npy", self.plm_esmc_obs)
            np.save(tmp / "para_plm_saprot_y.npy", self.plm_saprot_y)
            np.save(tmp / "para_plm_saprot_o.npy", self.plm_saprot_obs)
            np.save(tmp / "para_plm_hom_y.npy", self.plm_hom_y)
            np.save(tmp / "para_plm_hom_o.npy", self.plm_hom_obs)
            self._save_multi_store(tmp, "pagel", self.pagel_store)
            self._save_multi_store(tmp, "omega", self.omega_store)
            self._save_multi_store(tmp, "rasch", self.rasch_store)

            cs_meta: dict[str, Any] = {}
            if self.load_cell_pert:
                self._save_multi_store(tmp, "pert", self.pert_surfaces)
                for sp_i, scs in self.cell_states.items():
                    np.save(tmp / f"cs_{sp_i}_vals.npy", scs.vals_raw)
                    np.save(tmp / f"cs_{sp_i}_bits.npy", scs.obs_bits)
                    np.save(tmp / f"cs_{sp_i}_lin.npy", scs.ctx_lineage_id)
                    cs_meta[str(sp_i)] = {
                        "ctx_to_idx": scs.ctx_to_idx,
                        "pan_idx": scs.pan_idx,
                        "gid_offset": scs.gid_offset,
                        "n_genes": scs.n_genes,
                    }

            with open(tmp / "tables.pkl", "wb") as fh:
                pickle.dump(
                    {
                        "gene_species_str": self.gene_species_str,
                        "gene_id_str": self.gene_id_str,
                        "gene_og_str": self.gene_og_str,
                        "species_gid_span": self.species_gid_span,
                        "backups_by_gid": self.backups_by_gid,
                        "alias_exact": self.alias_exact,
                        "alias_norm": self.alias_norm,
                        "cs_meta": cs_meta,
                    },
                    fh,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            manifest = {
                "fingerprint": fp,
                "version": CACHE_VERSION,
                "state": self.state.to_dict(),
                "missing_optional_tables": self.missing_optional_tables,
                "n_genes": self.n_genes,
            }
            (tmp / "manifest.json").write_text(json.dumps(manifest))

            if cache_dir.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                os.replace(tmp, cache_dir)
        except Exception as exc:
            logger.warning(f"Failed writing FlatCorpus index cache ({exc}); continuing without cache")
            shutil.rmtree(tmp, ignore_errors=True)

    def _try_load_cache(self, cache_dir: Path, expected_fp: str) -> bool:
        try:
            manifest = json.loads((cache_dir / "manifest.json").read_text())
            if manifest.get("fingerprint") != expected_fp or manifest.get("version") != CACHE_VERSION:
                return False
            self.state = CorpusState.from_dict(manifest["state"])
            self.missing_optional_tables = list(manifest["missing_optional_tables"])
            self.n_genes = int(manifest["n_genes"])

            with open(cache_dir / "tables.pkl", "rb") as fh:
                pk = pickle.load(fh)
            self.gene_species_str = pk["gene_species_str"]
            self.gene_id_str = pk["gene_id_str"]
            self.gene_og_str = pk["gene_og_str"]
            self.species_gid_span = pk["species_gid_span"]
            self.backups_by_gid = pk["backups_by_gid"]
            self.alias_exact = pk["alias_exact"]
            self.alias_norm = pk["alias_norm"]

            self.gene_sp_id = np.load(cache_dir / "gene_sp_id.npy")
            self.gene_split_id = np.load(cache_dir / "gene_split_id.npy")
            self.gene_static_vals = np.load(cache_dir / "gene_static_vals.npy")
            self.gene_static_obs = np.load(cache_dir / "gene_static_obs.npy")
            self.gene_key_to_gid = {
                (int(sp), g): i for i, (sp, g) in enumerate(zip(self.gene_sp_id, self.gene_id_str))
            }
            self._gene_lookup_pl = pl.DataFrame(
                {
                    "species": self.gene_species_str,
                    "gene_id": self.gene_id_str,
                    "gid": np.arange(self.n_genes, dtype=np.int32),
                }
            )

            self.pu_keys = np.load(cache_dir / "pu_keys.npy", mmap_mode="r")
            self.pu_ga = np.load(cache_dir / "pu_ga.npy", mmap_mode="r")
            self.pu_gb = np.load(cache_dir / "pu_gb.npy", mmap_mode="r")
            self.pu_sp_id = np.load(cache_dir / "pu_sp_id.npy", mmap_mode="r")
            self.pu_split_id = np.load(cache_dir / "pu_split_id.npy", mmap_mode="r")
            self.pu_is_paralog = np.load(cache_dir / "pu_is_paralog.npy", mmap_mode="r")
            self.pu_in_slb = np.load(cache_dir / "pu_in_slb.npy", mmap_mode="r")
            self.pu_in_ppi = np.load(cache_dir / "pu_in_ppi.npy", mmap_mode="r")
            self.pu_in_complex = np.load(cache_dir / "pu_in_complex.npy", mmap_mode="r")
            self.pu_evo_count = np.load(cache_dir / "pu_evo_count.npy", mmap_mode="r")
            self.pu_has_bio = np.load(cache_dir / "pu_has_bio.npy", mmap_mode="r")
            self.pu_has_route = np.load(cache_dir / "pu_has_route.npy", mmap_mode="r")
            self.pu_has_het_cpx = np.load(cache_dir / "pu_has_het_cpx.npy", mmap_mode="r")
            self.pu_has_para_struct = np.load(cache_dir / "pu_has_para_struct.npy", mmap_mode="r")
            self.pu_pert_count = np.load(cache_dir / "pu_pert_count.npy", mmap_mode="r")

            self.pocket_store = self._load_pair_store(cache_dir, "pocket", len(POCKET_RAW_SPEC))
            self.swap_store = self._load_pair_store(cache_dir, "swap", len(SWAP_RAW_SPEC))
            self.heteromer_store = self._load_pair_store(cache_dir, "heteromer", len(HETEROMER_RAW_SPEC))
            self.assembly_store = self._load_pair_store(cache_dir, "assembly", len(ASSEMBLY_RAW_SPEC))
            self.complex_store = self._load_pair_store(cache_dir, "complex", len(COMPLEX_RAW_SPEC))
            self.route_store = self._load_pair_store(cache_dir, "route", len(ROUTE_RAW_SPEC))
            self.plm_geom_store = self._load_pair_store(cache_dir, "plm_geom", len(PLM_GEOM_RAW_SPEC))
            self.route_epi_y = np.load(cache_dir / "route_epi_y.npy", mmap_mode="r")
            self.route_epi_obs = np.load(cache_dir / "route_epi_o.npy", mmap_mode="r")
            self.route_aa2_y = np.load(cache_dir / "route_aa2_y.npy", mmap_mode="r")
            self.route_aa2_obs = np.load(cache_dir / "route_aa2_o.npy", mmap_mode="r")
            self.route_aa3_y = np.load(cache_dir / "route_aa3_y.npy", mmap_mode="r")
            self.route_aa3_obs = np.load(cache_dir / "route_aa3_o.npy", mmap_mode="r")
            self.route_ppi_emb_y = np.load(cache_dir / "route_ppi_emb_y.npy", mmap_mode="r")
            self.route_ppi_emb_obs = np.load(cache_dir / "route_ppi_emb_o.npy", mmap_mode="r")
            self.route_ppi_tr_y = np.load(cache_dir / "route_ppi_tr_y.npy", mmap_mode="r")
            self.route_ppi_tr_obs = np.load(cache_dir / "route_ppi_tr_o.npy", mmap_mode="r")
            self.het_margin_y = np.load(cache_dir / "het_margin_y.npy", mmap_mode="r")
            self.het_margin_obs = np.load(cache_dir / "het_margin_o.npy", mmap_mode="r")
            self.het_obligate_y = np.load(cache_dir / "het_obligate_y.npy", mmap_mode="r")
            self.het_obligate_obs = np.load(cache_dir / "het_obligate_o.npy", mmap_mode="r")
            self.cpx_jaccard_y = np.load(cache_dir / "cpx_jaccard_y.npy", mmap_mode="r")
            self.cpx_jaccard_obs = np.load(cache_dir / "cpx_jaccard_o.npy", mmap_mode="r")
            self.cpx_pmi_y = np.load(cache_dir / "cpx_pmi_y.npy", mmap_mode="r")
            self.cpx_pmi_obs = np.load(cache_dir / "cpx_pmi_o.npy", mmap_mode="r")
            self.pocket_eq_y = np.load(cache_dir / "para_pocket_eq_y.npy", mmap_mode="r")
            self.pocket_eq_obs = np.load(cache_dir / "para_pocket_eq_o.npy", mmap_mode="r")
            self.swap_feas_y = np.load(cache_dir / "para_swap_feas_y.npy", mmap_mode="r")
            self.swap_feas_obs = np.load(cache_dir / "para_swap_feas_o.npy", mmap_mode="r")
            self.plm_esmc_y = np.load(cache_dir / "para_plm_esmc_y.npy", mmap_mode="r")
            self.plm_esmc_obs = np.load(cache_dir / "para_plm_esmc_o.npy", mmap_mode="r")
            self.plm_saprot_y = np.load(cache_dir / "para_plm_saprot_y.npy", mmap_mode="r")
            self.plm_saprot_obs = np.load(cache_dir / "para_plm_saprot_o.npy", mmap_mode="r")
            self.plm_hom_y = np.load(cache_dir / "para_plm_hom_y.npy", mmap_mode="r")
            self.plm_hom_obs = np.load(cache_dir / "para_plm_hom_o.npy", mmap_mode="r")
            self.pagel_store = self._load_multi_store(cache_dir, "pagel", len(PAGEL_RAW_SPEC), has_targets=True)
            self.omega_store = self._load_multi_store(cache_dir, "omega", len(OMEGA_RAW_SPEC), has_targets=True)
            self.rasch_store = self._load_multi_store(cache_dir, "rasch", len(RASCH_RAW_SPEC), has_targets=True)

            self.cell_states = {}
            if self.load_cell_pert:
                self.pert_surfaces = self._load_multi_store(cache_dir, "pert", D_PERT, has_targets=False)
                for sp_k, meta in pk["cs_meta"].items():
                    sp_i = int(sp_k)
                    self.cell_states[sp_i] = SpeciesCellStates(
                        ctx_to_idx=meta["ctx_to_idx"],
                        ctx_lineage_id=np.load(cache_dir / f"cs_{sp_i}_lin.npy", mmap_mode="r"),
                        pan_idx=int(meta["pan_idx"]),
                        gid_offset=int(meta["gid_offset"]),
                        n_genes=int(meta["n_genes"]),
                        vals_raw=np.load(cache_dir / f"cs_{sp_i}_vals.npy", mmap_mode="r"),
                        obs_bits=np.load(cache_dir / f"cs_{sp_i}_bits.npy", mmap_mode="r"),
                    )
            else:
                self.pert_surfaces = MultiRowPairStore(
                    keys=np.empty(0, dtype=np.uint64),
                    sub_id=np.empty(0, dtype=np.int16),
                    vals=np.empty((0, D_PERT), dtype=np.float16),
                    obs_bits=np.empty(0, dtype=np.uint32),
                    dim=D_PERT,
                )
            return True
        except Exception as exc:
            logger.warning(f"Index cache load failed ({exc}); rebuilding from Parquet")
            return False

    # ------------------------------------------------------------------
    # Loading & Indexing from Flat Parquet Tables
    # ------------------------------------------------------------------

    def _fit_or_get_scaler(
        self,
        name: str,
        vals: np.ndarray,
        obs: np.ndarray,
        train_mask: np.ndarray,
        spec: tuple[tuple[str, str, bool], ...],
        tied_pairs: tuple[tuple[int, int], ...] = (),
    ) -> BlockScaler:
        if name in self.state.scalers:
            return self.state.scalers[name]
        scaler = fit_block_scaler(
            vals, obs, train_mask, [sk for _, _, sk in spec], tied_pairs=tied_pairs
        )
        self.state.scalers[name] = scaler
        return scaler

    def _register_evo_source(self, name: str) -> int:
        v = self.state.evo_source_to_id
        if name not in v:
            if self._freeze_evo_vocab:
                return -1
            v[name] = len(v)
        return v[name]

    def _register_pert_assay(self, name: str) -> int:
        v = self.state.pert_assay_to_id
        if name not in v:
            if self._freeze_pert_vocab:
                return -1
            v[name] = len(v)
        return v[name]

    def _register_lineage(self, name: str | None) -> int:
        if not name:
            return 0
        v = self.state.lineage_to_id
        if name not in v:
            if self._freeze_lineage_vocab:
                return 0
            v[name] = len(v)
        return v[name]

    def _load_genes_and_orthogroups(self) -> None:
        g_df = pl.read_parquet(self.corpus_dir / "genes.parquet")
        og_df = pl.read_parquet(
            self.corpus_dir / "orthogroups.parquet",
            columns=["species", "gene_id", "og_size", "is_giant", "has_wgd"],
        )
        merged = (
            g_df.join(og_df, on=["species", "gene_id"], how="left")
            .sort(["species", "gene_id"])
            .with_row_index("gid")
        )
        self.n_genes = merged.height
        self.gene_species_str = merged["species"].to_list()
        self.gene_id_str = merged["gene_id"].to_list()
        self.gene_sp_id = np.array([SPECIES_TO_ID[s] for s in self.gene_species_str], dtype=np.int8)
        self.gene_split_id = np.array([SPLIT_TO_ID.get(s, 3) for s in merged["split"].to_list()], dtype=np.int8)
        self.gene_og_str = merged["og_id"].fill_null("").to_list()
        self.gene_key_to_gid: dict[tuple[int, str], int] = {
            (int(sp), g): i for i, (sp, g) in enumerate(zip(self.gene_sp_id, self.gene_id_str))
        }
        self.species_gid_span: dict[int, tuple[int, int]] = {}
        for sp_i in range(len(SPECIES_LIST)):
            idx = np.flatnonzero(self.gene_sp_id == sp_i)
            self.species_gid_span[sp_i] = (int(idx[0]), int(idx[-1]) + 1) if idx.size > 0 else (0, 0)

        self._gene_lookup_pl = merged.select(
            pl.col("species").cast(pl.String),
            pl.col("gene_id").cast(pl.String),
            pl.col("gid").cast(pl.Int32),
        )
        tbl = merged.to_arrow()
        raw_vals, raw_obs = _extract_pa_columns(tbl, GENE_STATIC_SPEC)
        train_g = self.gene_split_id == SPLIT_TO_ID["train"]
        scaler = self._fit_or_get_scaler("gene_static", raw_vals, raw_obs, train_g, GENE_STATIC_SPEC)
        self.gene_static_vals = scaler.transform(raw_vals, raw_obs).astype(np.float32)
        self.gene_static_obs = raw_obs

    def _fit_and_pack_polars(
        self,
        df: pl.DataFrame,
        scaler_name: str,
        spec: tuple[tuple[str, str, bool], ...],
        train_mask: np.ndarray,
        *,
        tied_pairs: tuple[tuple[int, int], ...] = (),
        keep_raw_cols: tuple[int, ...] = (),
    ) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
        n = df.height
        d = len(spec)
        out_vals = np.zeros((n, d), dtype=np.float16)
        out_bits = np.zeros(n, dtype=np.uint32)
        kept: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        keep_set = set(keep_raw_cols)

        existing = self.state.scalers.get(scaler_name)
        med = existing.median.copy() if existing is not None else np.zeros(d, dtype=np.float32)
        sc = existing.scale.copy() if existing is not None else np.ones(d, dtype=np.float32)
        skip_arr = np.asarray([sk for _, _, sk in spec], dtype=bool)

        tied_map: dict[int, int] = {}
        for i, j in tied_pairs:
            tied_map[i] = j
            tied_map[j] = i

        done: set[int] = set()
        for j in range(d):
            if j in done:
                continue
            cols = [j, tied_map[j]] if j in tied_map else [j]
            v_list: list[np.ndarray] = []
            o_list: list[np.ndarray] = []
            for c in cols:
                v_c, o_c = _extract_col_polars(df, spec[c][0], spec[c][1])
                v_list.append(v_c)
                o_list.append(o_c)
                if c in keep_set:
                    kept[c] = (v_c.copy(), o_c.copy())

            if existing is None:
                if skip_arr[j]:
                    m_val, s_val = 0.0, 1.0
                else:
                    m_val, s_val = _fit_col_stats(v_list, o_list, train_mask)
                for c in cols:
                    med[c] = m_val
                    sc[c] = s_val

            for c, v_c, o_c in zip(cols, v_list, o_list):
                if o_c.any():
                    if skip_arr[c]:
                        z = np.where(o_c, v_c, 0.0)
                    else:
                        z = np.where(o_c, np.clip((v_c - med[c]) / sc[c], -6.0, 6.0), 0.0)
                    out_vals[:, c] = z.astype(np.float16)
                    out_bits |= o_c.astype(np.uint32) << np.uint32(c)
                done.add(c)

        if existing is None:
            self.state.scalers[scaler_name] = BlockScaler(median=med, scale=sc, skip_scale=skip_arr)
        return out_vals, out_bits, kept

    def _map_pair_df_to_gids(self, df: pl.DataFrame, *, keep_gids: bool = False) -> pl.DataFrame:
        la = self._gene_lookup_pl.rename({"gene_id": "gene_a", "gid": "_ga"})
        lb = self._gene_lookup_pl.rename({"gene_id": "gene_b", "gid": "_gb"})
        out = (
            df.with_columns(
                pl.col("species").cast(pl.String),
                pl.col("gene_a").cast(pl.String),
                pl.col("gene_b").cast(pl.String),
            )
            .join(la, on=["species", "gene_a"], how="inner")
            .join(lb, on=["species", "gene_b"], how="inner")
            .filter(pl.col("_ga") != pl.col("_gb"))
            .with_columns(
                pl.min_horizontal("_ga", "_gb").alias("_glo"),
                pl.max_horizontal("_ga", "_gb").alias("_ghi"),
            )
            .with_columns(
                (
                    pl.col("_glo").cast(pl.UInt64) * pl.lit(1 << 32, dtype=pl.UInt64)
                    + pl.col("_ghi").cast(pl.UInt64)
                ).alias("_pkey")
            )
        )
        drop_cols = ["species", "gene_a", "gene_b", "_ga", "_gb"]
        if not keep_gids:
            drop_cols.extend(["_glo", "_ghi"])
        return out.drop(drop_cols)

    def _load_pair_universe(self) -> None:
        pu = pl.read_parquet(
            self.corpus_dir / "pair_universe.parquet",
            columns=["species", "gene_a", "gene_b", "pair_split", "in_slb", "is_paralog", "in_ppi", "in_complex"],
        )
        mapped = self._map_pair_df_to_gids(pu, keep_gids=True).sort("_pkey")
        del pu
        self.pu_keys = mapped["_pkey"].to_numpy().astype(np.uint64)
        self.pu_ga = mapped["_glo"].to_numpy().astype(np.int32)
        self.pu_gb = mapped["_ghi"].to_numpy().astype(np.int32)
        self.pu_sp_id = self.gene_sp_id[self.pu_ga]
        self.pu_split_id = np.array([SPLIT_TO_ID.get(s, 3) for s in mapped["pair_split"].to_list()], dtype=np.int8)
        self.pu_is_paralog = mapped["is_paralog"].fill_null(False).to_numpy().astype(bool)
        self.pu_in_slb = mapped["in_slb"].fill_null(False).to_numpy().astype(bool)
        self.pu_in_ppi = mapped["in_ppi"].fill_null(False).to_numpy().astype(bool)
        self.pu_in_complex = mapped["in_complex"].fill_null(False).to_numpy().astype(bool)
        del mapped

    def _is_pair_train(self, pkeys: np.ndarray) -> np.ndarray:
        glo = (pkeys >> np.uint64(32)).astype(np.int64)
        ghi = (pkeys & np.uint64(0xFFFFFFFF)).astype(np.int64)
        return (self.gene_split_id[glo] == 0) & (self.gene_split_id[ghi] == 0)

    def _fit_or_get_thermo_stats(
        self,
        name: str,
        vals: np.ndarray,
        obs: np.ndarray,
        train_mask: np.ndarray,
        *,
        preserve_zero: bool = False,
    ) -> tuple[float, float]:
        if name in self.state.thermo_stats:
            return self.state.thermo_stats[name]
        m = train_mask.astype(bool, copy=False) & obs.astype(bool, copy=False)
        if not m.any():
            stats = (0.0, 1.0)
        else:
            arr = vals[m]
            if arr.size > 400_000:
                arr = arr[:: max(1, arr.size // 400_000)]
            arr64 = arr.astype(np.float64)
            center = 0.0 if preserve_zero else float(np.mean(arr64))
            sd = float(np.std(arr64))
            scale = sd if sd > 1e-4 else 1.0
            stats = (center, scale)
        self.state.thermo_stats[name] = stats
        return stats

    def _load_single_pair_table(
        self,
        filename: str,
        scaler_name: str,
        spec: tuple[tuple[str, str, bool], ...],
        *,
        tied_pairs: tuple[tuple[int, int], ...] = (),
        dedup_order_col: str | None = None,
        keep_raw_cols: tuple[int, ...] = (),
    ) -> tuple[PairFeatureStore, dict[int, tuple[np.ndarray, np.ndarray]]]:
        path = self.corpus_dir / filename
        d = len(spec)
        if not path.exists():
            self.missing_optional_tables.append(filename)
            empty_store = PairFeatureStore(
                keys=np.empty(0, dtype=np.uint64),
                vals=np.empty((0, d), dtype=np.float16),
                obs_bits=np.empty(0, dtype=np.uint32),
                dim=d,
            )
            empty_kept = {c: (np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)) for c in keep_raw_cols}
            return empty_store, empty_kept
        need_cols = ["species", "gene_a", "gene_b"] + [c for c, _, _ in spec]
        avail = set(pq.read_schema(path).names)
        df = pl.read_parquet(path, columns=[c for c in need_cols if c in avail])
        mapped = self._map_pair_df_to_gids(df)
        del df
        if dedup_order_col is not None and dedup_order_col in mapped.columns:
            mapped = mapped.sort(["_pkey", dedup_order_col], descending=[False, True], nulls_last=True)
            mapped = mapped.unique(subset=["_pkey"], keep="first", maintain_order=True)
            pkeys = mapped["_pkey"].to_numpy().astype(np.uint64)
            vals_f16, bits, kept = self._fit_and_pack_polars(
                mapped,
                scaler_name,
                spec,
                self._is_pair_train(pkeys),
                tied_pairs=tied_pairs,
                keep_raw_cols=keep_raw_cols,
            )
            del mapped
            gc.collect()
            return PairFeatureStore(keys=pkeys, vals=vals_f16, obs_bits=bits, dim=d), kept

        pkeys = mapped["_pkey"].to_numpy().astype(np.uint64)
        vals_f16, bits, kept = self._fit_and_pack_polars(
            mapped,
            scaler_name,
            spec,
            self._is_pair_train(pkeys),
            tied_pairs=tied_pairs,
            keep_raw_cols=keep_raw_cols,
        )
        del mapped
        order = np.argsort(pkeys, kind="mergesort")
        pkeys = pkeys[order]
        vals_f16 = vals_f16[order]
        bits = bits[order]
        kept = {c: (v[order], o[order]) for c, (v, o) in kept.items()}
        if len(pkeys) > 1 and (pkeys[1:] == pkeys[:-1]).any():
            keep = np.concatenate([[True], pkeys[1:] != pkeys[:-1]])
            pkeys = pkeys[keep]
            vals_f16 = vals_f16[keep]
            bits = bits[keep]
            kept = {c: (v[keep], o[keep]) for c, (v, o) in kept.items()}
        gc.collect()
        return PairFeatureStore(keys=pkeys, vals=vals_f16, obs_bits=bits, dim=d), kept

    def _load_biophys_tables(self) -> None:
        self.pocket_store, pocket_kept = self._load_single_pair_table(
            "biophys_pocket.parquet",
            "biophys_pocket",
            POCKET_RAW_SPEC,
            tied_pairs=POCKET_TIED_PAIRS,
            keep_raw_cols=(9,),
        )
        self.swap_store, swap_kept = self._load_single_pair_table(
            "biophys_swap.parquet",
            "biophys_swap",
            SWAP_RAW_SPEC,
            tied_pairs=SWAP_TIED_PAIRS,
            keep_raw_cols=(15,),
        )
        self.heteromer_store, het_kept = self._load_single_pair_table(
            "biophys_heteromer.parquet",
            "biophys_heteromer",
            HETEROMER_RAW_SPEC,
            dedup_order_col="interface_bsa",
            keep_raw_cols=(10, 11),
        )
        self.assembly_store, _ = self._load_single_pair_table(
            "biophys_assembly.parquet",
            "biophys_assembly",
            ASSEMBLY_RAW_SPEC,
            dedup_order_col="voronoi_area",
        )
        self.complex_store, cpx_kept = self._load_single_pair_table(
            "biophys_complex_stoich.parquet",
            "biophys_complex",
            COMPLEX_RAW_SPEC,
            keep_raw_cols=(2, 3),
        )
        self.route_store, route_kept = self._load_single_pair_table(
            "biophys_route.parquet",
            "biophys_route",
            ROUTE_RAW_SPEC,
            keep_raw_cols=(4, 16, 20),
        )
        self.plm_geom_store, plm_kept = self._load_single_pair_table(
            "biophys_plm_geom.parquet",
            "biophys_plm_geom",
            PLM_GEOM_RAW_SPEC,
            keep_raw_cols=(3, 8, 13, 16, 17),
        )

        # Build 5 Kirchhoff route & interactome socket thermometers for dedicated `eta_route_head` (strictly train stats)
        route_tr = self._is_pair_train(self.route_store.keys)
        re_v, re_o = route_kept[4]
        re_c, re_s = self._fit_or_get_thermo_stats("route_thermo:route_epi", re_v, re_o, route_tr, preserve_zero=True)
        self.route_epi_y = np.where(re_o, np.clip((re_v - re_c) / re_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.route_epi_obs = re_o.astype(bool)

        aa2_v, aa2_o = route_kept[16]
        aa2_c, aa2_s = self._fit_or_get_thermo_stats("route_thermo:aa_2hop", aa2_v, aa2_o, route_tr, preserve_zero=False)
        self.route_aa2_y = np.where(aa2_o, np.clip((aa2_v - aa2_c) / aa2_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.route_aa2_obs = aa2_o.astype(bool)

        aa3_v, aa3_o = route_kept[20]
        aa3_c, aa3_s = self._fit_or_get_thermo_stats("route_thermo:aa_3hop", aa3_v, aa3_o, route_tr, preserve_zero=False)
        self.route_aa3_y = np.where(aa3_o, np.clip((aa3_v - aa3_c) / aa3_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.route_aa3_obs = aa3_o.astype(bool)

        plm_tr = self._is_pair_train(self.plm_geom_store.keys)
        pe_v, pe_o = plm_kept[16]
        pe_c, pe_s = self._fit_or_get_thermo_stats("route_thermo:ppi_emb_cos", pe_v, pe_o, plm_tr, preserve_zero=False)
        self.route_ppi_emb_y = np.where(pe_o, np.clip((pe_v - pe_c) / pe_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.route_ppi_emb_obs = pe_o.astype(bool)

        pt_v, pt_o = plm_kept[17]
        pt_c, pt_s = self._fit_or_get_thermo_stats("route_thermo:ppi_transfer_aa2", pt_v, pt_o, plm_tr, preserve_zero=False)
        self.route_ppi_tr_y = np.where(pt_o, np.clip((pt_v - pt_c) / pt_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.route_ppi_tr_obs = pt_o.astype(bool)

        # Build 4 obligate heteromer & co-complex buffering thermometers for dedicated `eta_het_head` (all oriented - for buffering!)
        het_tr = self._is_pair_train(self.heteromer_store.keys)
        hm_v, hm_o = het_kept[11]
        hm_neg = -hm_v
        hm_c, hm_s = self._fit_or_get_thermo_stats("het_thermo:het_margin", hm_neg, hm_o, het_tr, preserve_zero=True)
        self.het_margin_y = np.where(hm_o, np.clip((hm_neg - hm_c) / hm_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.het_margin_obs = hm_o.astype(bool)

        ob_v, ob_o = het_kept[10]
        ob_neg = -ob_v
        ob_c, ob_s = self._fit_or_get_thermo_stats("het_thermo:obligate", ob_neg, ob_o, het_tr, preserve_zero=False)
        self.het_obligate_y = np.where(ob_o, np.clip((ob_neg - ob_c) / ob_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.het_obligate_obs = ob_o.astype(bool)

        cpx_tr = self._is_pair_train(self.complex_store.keys)
        cj_v, cj_o = cpx_kept[2]
        cj_neg = -cj_v
        cj_c, cj_s = self._fit_or_get_thermo_stats("het_thermo:cpx_jaccard", cj_neg, cj_o, cpx_tr, preserve_zero=False)
        self.cpx_jaccard_y = np.where(cj_o, np.clip((cj_neg - cj_c) / cj_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.cpx_jaccard_obs = cj_o.astype(bool)

        pm_v, pm_o = cpx_kept[3]
        pm_neg = -pm_v
        pm_c, pm_s = self._fit_or_get_thermo_stats("het_thermo:subunit_pmi", pm_neg, pm_o, cpx_tr, preserve_zero=False)
        self.cpx_pmi_y = np.where(pm_o, np.clip((pm_neg - pm_c) / pm_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.cpx_pmi_obs = pm_o.astype(bool)

        # Build 5 cross-modal structural backup-redundancy thermometers for dedicated `eta_para_head` (train-only z-scored)
        # Note: `plm_tr` above is also the `plm_geom_store` train mask used here.
        pk_v, pk_o = pocket_kept[9]
        pk_c, pk_s = self._fit_or_get_thermo_stats(
            "para_thermo:pocket_eq", pk_v, pk_o, self._is_pair_train(self.pocket_store.keys), preserve_zero=False
        )
        self.pocket_eq_y = np.where(pk_o, np.clip((pk_v - pk_c) / pk_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.pocket_eq_obs = pk_o.astype(bool)

        sw_v, sw_o = swap_kept[15]
        sw_c, sw_s = self._fit_or_get_thermo_stats(
            "para_thermo:swap_feas", sw_v, sw_o, self._is_pair_train(self.swap_store.keys), preserve_zero=False
        )
        self.swap_feas_y = np.where(sw_o, np.clip((sw_v - sw_c) / sw_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.swap_feas_obs = sw_o.astype(bool)

        ei_v, ei_o = plm_kept[3]
        ei_c, ei_s = self._fit_or_get_thermo_stats("para_thermo:esmc_iso", ei_v, ei_o, plm_tr, preserve_zero=False)
        self.plm_esmc_y = np.where(ei_o, np.clip((ei_v - ei_c) / ei_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.plm_esmc_obs = ei_o.astype(bool)

        si_v, si_o = plm_kept[8]
        si_c, si_s = self._fit_or_get_thermo_stats("para_thermo:saprot_iso", si_v, si_o, plm_tr, preserve_zero=False)
        self.plm_saprot_y = np.where(si_o, np.clip((si_v - si_c) / si_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.plm_saprot_obs = si_o.astype(bool)

        hi_v, hi_o = plm_kept[13]
        hi_c, hi_s = self._fit_or_get_thermo_stats("para_thermo:hom_iso", hi_v, hi_o, plm_tr, preserve_zero=False)
        self.plm_hom_y = np.where(hi_o, np.clip((hi_v - hi_c) / hi_s, -4.0, 4.0), 0.0).astype(np.float16)
        self.plm_hom_obs = hi_o.astype(bool)

        del pocket_kept, swap_kept, het_kept, cpx_kept, route_kept, plm_kept
        gc.collect()

    def _assert_clean_source_names(self, table_name: str, names: list[str], forbidden: tuple[str, ...]) -> None:
        for nm in names:
            low = nm.lower()
            for bad in forbidden:
                if bad in low:
                    raise RuntimeError(
                        f"LEAKAGE FIREWALL VIOLATION: {table_name} contains forbidden cohort/source '{nm}' "
                        f"(matched '{bad}')"
                    )

    def _empty_evo_store(self, dim: int) -> MultiRowPairStore:
        return MultiRowPairStore(
            keys=np.empty(0, dtype=np.uint64),
            sub_id=np.empty(0, dtype=np.int16),
            vals=np.empty((0, dim), dtype=np.float16),
            obs_bits=np.empty(0, dtype=np.uint32),
            dim=dim,
            y_signed=np.empty(0, dtype=np.float32),
            y_obs=np.empty(0, dtype=bool),
            y_weight=np.empty(0, dtype=np.float32),
            timescale=np.empty(0, dtype=np.int8),
        )

    def _load_evo_tables(self) -> None:
        # 1. Pagel 4-state CTMC (`evo_pagel.parquet`)
        pagel_path = self.corpus_dir / "evo_pagel.parquet"
        if pagel_path.exists():
            need = ["species", "clade_id", "gene_a", "gene_b"] + [c for c, _, _ in PAGEL_RAW_SPEC]
            avail = set(pq.read_schema(pagel_path).names)
            df = pl.read_parquet(pagel_path, columns=[c for c in need if c in avail])
            clades = sorted({str(c) for c in df["clade_id"].unique().to_list()})
            self._assert_clean_source_names("evo_pagel.parquet", clades, FORBIDDEN_EVO_PERT_PATTERNS)
            c2id = {c: self._register_evo_source(f"pagel:{c}") for c in clades}
            mapped = (
                self._map_pair_df_to_gids(df)
                .with_columns(pl.col("clade_id").replace_strict(c2id, default=-1).cast(pl.Int16).alias("_sid"))
                .drop("clade_id")
                .filter(pl.col("_sid") >= 0)
            )
            del df
            if mapped.height == 0:
                self.pagel_store = self._empty_evo_store(len(PAGEL_RAW_SPEC))
            else:
                pkeys = mapped["_pkey"].to_numpy().astype(np.uint64)
                sids = mapped["_sid"].to_numpy().astype(np.int16)
                norm_vals, bits, kept = self._fit_and_pack_polars(
                    mapped,
                    "evo_pagel",
                    PAGEL_RAW_SPEC,
                    self._is_pair_train(pkeys),
                    tied_pairs=PAGEL_TIED_PAIRS,
                    keep_raw_cols=(0, 1, 10, 11),
                )
                del mapped
                sp_v, sp_o = kept[0]
                lrt_v, _ = kept[1]
                nla_v, nla_o = kept[10]
                nlb_v, nlb_o = kept[11]
                # Physical sign: calyx `s_pagel` is < 0 for avoided double loss -> orient y_signed = -s_pagel (+) for SL
                y_signed = np.clip(-sp_v, -6.0, 6.0).astype(np.float32)
                y_obs = sp_o
                min_nl = np.where(nla_o & nlb_o, np.minimum(nla_v, nlb_v), 1.0)
                y_weight = np.clip(min_nl / 2.5, 0.25, 2.0).astype(np.float32)
                mono = (np.abs(sp_v) < 1e-6) & (lrt_v < 1e-6)
                y_weight = np.where(mono, 0.15, y_weight).astype(np.float32)
                ts_map = {sid: _infer_timescale_id(EVO_KIND_PAGEL, c) for c, sid in c2id.items() if sid >= 0}
                ts_arr = np.array([ts_map.get(int(s), 1) for s in sids], dtype=np.int8)

                order = np.lexsort((sids, pkeys))
                self.pagel_store = MultiRowPairStore(
                    keys=pkeys[order],
                    sub_id=sids[order],
                    vals=norm_vals[order],
                    obs_bits=bits[order],
                    dim=len(PAGEL_RAW_SPEC),
                    y_signed=y_signed[order],
                    y_obs=y_obs[order],
                    y_weight=y_weight[order],
                    timescale=ts_arr[order],
                )
                del kept, order, pkeys, sids, norm_vals, bits, y_signed, y_obs, y_weight, ts_arr
            gc.collect()
        else:
            self.missing_optional_tables.append("evo_pagel.parquet")
            self.pagel_store = self._empty_evo_store(len(PAGEL_RAW_SPEC))

        # 2. Branch-conditional dN/dS (`evo_omega.parquet`)
        omega_path = self.corpus_dir / "evo_omega.parquet"
        if omega_path.exists():
            need = ["species", "clade_id", "gene_a", "gene_b"] + [c for c, _, _ in OMEGA_RAW_SPEC]
            avail = set(pq.read_schema(omega_path).names)
            df = pl.read_parquet(omega_path, columns=[c for c in need if c in avail])
            clades = sorted({str(c) for c in df["clade_id"].unique().to_list()})
            self._assert_clean_source_names("evo_omega.parquet", clades, FORBIDDEN_EVO_PERT_PATTERNS)
            c2id = {c: self._register_evo_source(f"omega:{c}") for c in clades}
            mapped = (
                self._map_pair_df_to_gids(df)
                .with_columns(pl.col("clade_id").replace_strict(c2id, default=-1).cast(pl.Int16).alias("_sid"))
                .drop("clade_id")
                .filter(pl.col("_sid") >= 0)
            )
            del df
            if mapped.height == 0:
                self.omega_store = self._empty_evo_store(len(OMEGA_RAW_SPEC))
            else:
                pkeys = mapped["_pkey"].to_numpy().astype(np.uint64)
                sids = mapped["_sid"].to_numpy().astype(np.int16)
                norm_vals, bits, kept = self._fit_and_pack_polars(
                    mapped,
                    "evo_omega",
                    OMEGA_RAW_SPEC,
                    self._is_pair_train(pkeys),
                    tied_pairs=OMEGA_TIED_PAIRS,
                    keep_raw_cols=(0, 3, 12),
                )
                del mapped
                dlo_v, dlo_o = kept[0]
                se_v, se_o = kept[3]
                proj_v, _ = kept[12]
                y_signed = np.clip(-dlo_v, -4.0, 4.0).astype(np.float32)
                y_obs = dlo_o & (proj_v <= 0.5)
                se = np.where(se_o, np.abs(se_v), 1.0)
                y_weight = (np.clip(1.0 / (se * se + 0.25), 0.25, 2.0) * np.where(proj_v > 0.5, 0.5, 1.0)).astype(np.float32)
                ts_arr = np.full(len(sids), 2, dtype=np.int8)

                order = np.lexsort((sids, pkeys))
                self.omega_store = MultiRowPairStore(
                    keys=pkeys[order],
                    sub_id=sids[order],
                    vals=norm_vals[order],
                    obs_bits=bits[order],
                    dim=len(OMEGA_RAW_SPEC),
                    y_signed=y_signed[order],
                    y_obs=y_obs[order],
                    y_weight=y_weight[order],
                    timescale=ts_arr[order],
                )
                del kept, order, pkeys, sids, norm_vals, bits, y_signed, y_obs, y_weight, ts_arr
            gc.collect()
        else:
            self.missing_optional_tables.append("evo_omega.parquet")
            self.omega_store = self._empty_evo_store(len(OMEGA_RAW_SPEC))

        # 3. Rasch + synteny co-inactivation (`evo_rasch.parquet`) — STRICT LEAKAGE FIREWALL
        rasch_path = self.corpus_dir / "evo_rasch.parquet"
        if rasch_path.exists():
            need = ["species", "cohort_id", "gene_a", "gene_b"] + [c for c, _, _ in RASCH_RAW_SPEC]
            avail = set(pq.read_schema(rasch_path).names)
            df = pl.read_parquet(rasch_path, columns=[c for c in need if c in avail])
            cohorts = sorted({str(c) for c in df["cohort_id"].unique().to_list()})
            self._assert_clean_source_names("evo_rasch.parquet", cohorts, FORBIDDEN_RASCH_PATTERNS)
            self._assert_clean_source_names("evo_rasch.parquet", cohorts, FORBIDDEN_EVO_PERT_PATTERNS)
            c2id = {c: self._register_evo_source(f"rasch:{c}") for c in cohorts}
            mapped = (
                self._map_pair_df_to_gids(df)
                .with_columns(pl.col("cohort_id").replace_strict(c2id, default=-1).cast(pl.Int16).alias("_sid"))
                .drop("cohort_id")
                .filter(pl.col("_sid") >= 0)
            )
            del df
            if mapped.height == 0:
                self.rasch_store = self._empty_evo_store(len(RASCH_RAW_SPEC))
            else:
                pkeys = mapped["_pkey"].to_numpy().astype(np.uint64)
                sids = mapped["_sid"].to_numpy().astype(np.int16)
                norm_vals, bits, kept = self._fit_and_pack_polars(
                    mapped,
                    "evo_rasch",
                    RASCH_RAW_SPEC,
                    self._is_pair_train(pkeys),
                    keep_raw_cols=(2, 9, 11),
                )
                del mapped
                mu_v, mu_o = kept[2]
                lor_v, lor_o = kept[9]
                syn_v, syn_o = kept[11]  # div2-transformed: 0.0 == Trans (synteny == 0), 0.5/1.0 == Cis
                mu_raw = np.where(mu_o, np.expm1(np.maximum(mu_v, 0.0)), 0.0)
                y_signed = np.clip(-lor_v, -5.0, 5.0).astype(np.float32)
                # Exclude cis pairs (synteny != 0), zero-power pairs (mu_ab < 0.1), and short-read popgen
                # cohorts (kg_human_*, peter2018_scer_*, jeffares2015_spom_*) from signed `eta_evo` targets
                # while keeping ALL of them as input tokens & `aux_evo` reconstruction targets!
                is_trans = syn_o & (syn_v < 0.25)
                excluded_popgen_sids = {
                    sid
                    for cname, sid in c2id.items()
                    if sid >= 0 and any(cname.startswith(pref) for pref in EXCLUDED_RASCH_THERMO_PREFIXES)
                }
                is_clean_cohort = ~np.isin(sids, np.fromiter(excluded_popgen_sids, dtype=np.int16))
                y_obs = lor_o & (mu_raw >= 0.1) & is_trans & is_clean_cohort
                y_weight = np.clip(np.sqrt(np.maximum(mu_raw, 0.0)) / 2.0, 0.02, 2.0).astype(np.float32)
                ts_map = {sid: _infer_timescale_id(EVO_KIND_RASCH, c) for c, sid in c2id.items() if sid >= 0}
                ts_arr = np.array([ts_map.get(int(s), 4) for s in sids], dtype=np.int8)

                order = np.lexsort((sids, pkeys))
                self.rasch_store = MultiRowPairStore(
                    keys=pkeys[order],
                    sub_id=sids[order],
                    vals=norm_vals[order],
                    obs_bits=bits[order],
                    dim=len(RASCH_RAW_SPEC),
                    y_signed=y_signed[order],
                    y_obs=y_obs[order],
                    y_weight=y_weight[order],
                    timescale=ts_arr[order],
                )
                del kept, order, pkeys, sids, norm_vals, bits, y_signed, y_obs, y_weight, ts_arr
            gc.collect()
        else:
            self.missing_optional_tables.append("evo_rasch.parquet")
            self.rasch_store = self._empty_evo_store(len(RASCH_RAW_SPEC))

    def _load_backups(self) -> None:
        self.backups_by_gid: dict[int, list[tuple[int, float, bool, float, bool, float, bool, float, bool, float]]] = {}
        b_path = self.corpus_dir / "backups.parquet"
        if not b_path.exists():
            self.missing_optional_tables.append("backups.parquet")
            return

        df = pl.read_parquet(b_path)
        la = self._gene_lookup_pl.rename({"gid": "_g"})
        lb = self._gene_lookup_pl.rename({"gene_id": "backup_gene_id", "gid": "_bg"})
        mapped = (
            df.with_columns(
                pl.col("species").cast(pl.String),
                pl.col("gene_id").cast(pl.String),
                pl.col("backup_gene_id").cast(pl.String),
            )
            .join(la, on=["species", "gene_id"], how="inner")
            .join(lb, on=["species", "backup_gene_id"], how="inner")
            .filter(pl.col("_g") != pl.col("_bg"))
        )
        if "rank" in mapped.columns:
            mapped = mapped.sort(["_g", "rank"])
        tbl = mapped.to_arrow()
        spec = (
            ("seq_id", "none", False),
            ("tm_score", "none", False),
            ("pocket_eq", "none", False),
            ("swap_feas", "none", False),
            ("is_wgd", "none", True),
        )
        vals, obs = _extract_pa_columns(tbl, spec)
        gs = mapped["_g"].to_numpy().astype(np.int32)
        bgs = mapped["_bg"].to_numpy().astype(np.int32)
        for i in range(len(gs)):
            g = int(gs[i])
            lst = self.backups_by_gid.setdefault(g, [])
            if len(lst) < 8:
                lst.append(
                    (
                        int(bgs[i]),
                        float(vals[i, 0]),
                        bool(obs[i, 0]),
                        float(vals[i, 1]),
                        bool(obs[i, 1]),
                        float(vals[i, 2]),
                        bool(obs[i, 2]),
                        float(vals[i, 3]),
                        bool(obs[i, 3]),
                        float(vals[i, 4]) if obs[i, 4] else 0.0,
                    )
                )

    def _load_context_aliases(self) -> None:
        ca_path = self.corpus_dir / "context_aliases.parquet"
        if not ca_path.exists():
            self.missing_optional_tables.append("context_aliases.parquet")
            return
        df = pl.read_parquet(ca_path)
        for sp, raw_a, key_a, cid, lin, has_cs in df.select(
            "species", "raw_alias", "alias_key", "context_id", "lineage", "has_cell_state"
        ).iter_rows():
            sp_i = SPECIES_TO_ID.get(str(sp))
            if sp_i is None or cid is None:
                continue
            entry = (str(cid), str(lin or "__unk__"), bool(has_cs))
            if raw_a is not None:
                cur = self.alias_exact.get((sp_i, str(raw_a)))
                if cur is None or (entry[2] and not cur[2]):
                    self.alias_exact[(sp_i, str(raw_a))] = entry
            if key_a is not None:
                cur = self.alias_norm.get((sp_i, str(key_a)))
                if cur is None or (entry[2] and not cur[2]):
                    self.alias_norm[(sp_i, str(key_a))] = entry

    def _load_cell_states(self) -> None:
        cs_path = self.corpus_dir / "cell_states.parquet"
        if not cs_path.exists():
            self.missing_optional_tables.append("cell_states.parquet")
            return

        meta = (
            pl.scan_parquet(cs_path)
            .select(["species", "context_id", "lineage"])
            .group_by(["species", "context_id"])
            .agg(pl.col("lineage").first().alias("lineage"))
            .sort(["species", "context_id"])
            .collect()
        )
        ctx_map_rows: list[tuple[str, str, int, int]] = []
        for sp_i, sp_name in enumerate(SPECIES_LIST):
            gid_lo, gid_hi = self.species_gid_span[sp_i]
            n_g = gid_hi - gid_lo
            if n_g <= 0:
                continue
            sub_m = meta.filter(pl.col("species") == sp_name)
            if sub_m.height == 0:
                continue
            ctxs = sorted({str(c) for c in sub_m["context_id"].to_list()})
            if "__pan__" not in ctxs:
                ctxs.insert(0, "__pan__")
            ctx_to_idx = {c: i for i, c in enumerate(ctxs)}
            n_c = len(ctxs)
            ctx_lin = np.zeros(n_c, dtype=np.int32)
            for c_str, l_str in sub_m.select("context_id", "lineage").iter_rows():
                ci = ctx_to_idx.get(str(c_str))
                if ci is not None:
                    ctx_lin[ci] = self._register_lineage(str(l_str) if l_str else "__unk__")
            pan_idx = ctx_to_idx["__pan__"]
            if ctx_lin[pan_idx] == 0:
                ctx_lin[pan_idx] = self._register_lineage("__pan__")

            for c_str, ci in ctx_to_idx.items():
                ctx_map_rows.append((sp_name, c_str, sp_i, ci))

            self.cell_states[sp_i] = SpeciesCellStates(
                ctx_to_idx=ctx_to_idx,
                ctx_lineage_id=ctx_lin,
                pan_idx=pan_idx,
                gid_offset=gid_lo,
                n_genes=n_g,
                vals_raw=np.zeros((n_c, n_g, N_CELL_RAW), dtype=np.float16),
                obs_bits=np.zeros((n_c, n_g), dtype=np.uint16),
            )

        ctx_lookup_pl = pl.DataFrame(
            ctx_map_rows,
            schema={"species": pl.String, "context_id": pl.String, "_sp": pl.Int8, "_ci": pl.Int32},
            orient="row",
        )
        gene_lu = self._gene_lookup_pl.with_columns(
            pl.Series("_sp_off", [self.species_gid_span[int(s)][0] for s in self.gene_sp_id], dtype=pl.Int32)
        ).select("species", "gene_id", (pl.col("gid") - pl.col("_sp_off")).cast(pl.Int32).alias("_lg"))

        pf = pq.ParquetFile(cs_path)
        read_cols = ["species", "context_id", "gene_id"] + list(CELL_STATE_COLS)
        for rb in pf.iter_batches(batch_size=1_000_000, columns=read_cols):
            bdf = (
                pl.from_arrow(rb)
                .with_columns(
                    pl.col("species").cast(pl.String),
                    pl.col("context_id").cast(pl.String),
                    pl.col("gene_id").cast(pl.String),
                )
                .join(ctx_lookup_pl, on=["species", "context_id"], how="inner")
                .join(gene_lu, on=["species", "gene_id"], how="inner")
            )
            if bdf.height == 0:
                continue
            sp_b = bdf["_sp"].to_numpy()
            ci_b = bdf["_ci"].to_numpy()
            lg_b = bdf["_lg"].to_numpy()
            n_b = bdf.height
            v_b = np.zeros((n_b, N_CELL_RAW), dtype=np.float16)
            bits_b = np.zeros(n_b, dtype=np.uint16)
            for j, (col, tr, _sk) in enumerate(CELL_STATE_SPEC):
                vc, oc = _extract_col_polars(bdf, col, tr)
                if oc.any():
                    v_b[:, j] = np.clip(vc, -6e4, 6e4).astype(np.float16)
                    bits_b |= oc.astype(np.uint16) << np.uint16(j)

            for sp_i in np.unique(sp_b):
                m = sp_b == sp_i
                scs = self.cell_states[int(sp_i)]
                scs.vals_raw[ci_b[m], lg_b[m]] = v_b[m]
                scs.obs_bits[ci_b[m], lg_b[m]] = bits_b[m]

        # Fit strictly per-species train-only cell_state scalers and per-species `ko_floor` (`q01 <= 0.0`)
        skip_arr = np.asarray([sk for _, _, sk in CELL_STATE_SPEC], dtype=bool)
        for sp_i, scs in self.cell_states.items():
            sp_name = SPECIES_LIST[sp_i]
            if sp_name in self.state.cell_state_scalers and sp_name in self.state.cell_ko_floor:
                continue
            tr_lg = np.flatnonzero(self.gene_split_id[scs.gid_offset : scs.gid_offset + scs.n_genes] == 0)
            med = np.zeros(N_CELL_RAW, dtype=np.float32)
            sc = np.ones(N_CELL_RAW, dtype=np.float32)
            ko_fl = 0.0
            for j in range(N_CELL_RAW):
                if skip_arr[j] or tr_lg.size == 0:
                    continue
                bit_j = np.uint16(1 << j)
                sub_b = (scs.obs_bits[:, tr_lg] & bit_j) != 0
                if not sub_b.any():
                    continue
                vals_j = scs.vals_raw[:, tr_lg, j][sub_b]
                if vals_j.size > 300_000:
                    vals_j = vals_j[:: max(1, vals_j.size // 300_000)]
                arr_j = vals_j.astype(np.float64)
                q01, q25, q50, q75 = np.percentile(arr_j, [1.0, 25.0, 50.0, 75.0])
                iqr_s = (q75 - q25) / 1.3489795
                med[j] = float(q50)
                sd = float(np.std(arr_j))
                sc[j] = float(iqr_s) if iqr_s > 1e-4 else (sd if sd > 1e-4 else 1.0)
                if j == 0:
                    # Ensure KO floor sits at/below observed 1st percentile and <= 0.0 (never moves negative mRNA upward!)
                    ko_fl = float(min(q01, 0.0))
            if sp_name not in self.state.cell_state_scalers:
                self.state.cell_state_scalers[sp_name] = BlockScaler(median=med, scale=sc, skip_scale=skip_arr)
            if sp_name not in self.state.cell_ko_floor:
                self.state.cell_ko_floor[sp_name] = ko_fl
        gc.collect()

    def _load_pert_pair_surfaces(self) -> None:
        native_path = self.corpus_dir / "pert_pair_surfaces.parquet"
        ortho_path = self.corpus_dir / "pert_pair_ortho.parquet"
        base_cols = [c for c, _, _ in PERT_RAW_SPEC[:D_PERT_RAW]]
        parts: list[pl.DataFrame] = []

        if native_path.exists():
            avail = set(pq.read_schema(native_path).names)
            read_c = ["species", "assay_id", "gene_a", "gene_b"] + [c for c in base_cols if c in avail]
            df_nat = pl.read_parquet(native_path, columns=read_c)
            assays_n = sorted({str(a) for a in df_nat["assay_id"].unique().to_list()})
            self._assert_clean_source_names("pert_pair_surfaces.parquet", assays_n, FORBIDDEN_EVO_PERT_PATTERNS)
            for a in assays_n:
                self._register_pert_assay(a)
            df_nat = df_nat.with_columns(
                pl.lit(0.0, dtype=pl.Float32).alias("is_ortholog_proj"),
                pl.lit(None, dtype=pl.Float32).alias("n_ortho_pairs"),
            )
            parts.append(df_nat)
        else:
            self.missing_optional_tables.append("pert_pair_surfaces.parquet")

        if ortho_path.exists():
            avail_o = set(pq.read_schema(ortho_path).names)
            read_o = ["species", "assay_id", "gene_a", "gene_b"] + [c for c in base_cols if c in avail_o]
            if "n_ortho_pairs" in avail_o:
                read_o.append("n_ortho_pairs")
            df_ort = pl.read_parquet(ortho_path, columns=read_o)
            assays_o = sorted({str(a) for a in df_ort["assay_id"].unique().to_list()})
            self._assert_clean_source_names("pert_pair_ortho.parquet", assays_o, FORBIDDEN_EVO_PERT_PATTERNS)
            for a in assays_o:
                self._register_pert_assay(a)
            add_exprs = [pl.lit(1.0, dtype=pl.Float32).alias("is_ortholog_proj")]
            if "n_ortho_pairs" in df_ort.columns:
                add_exprs.append(pl.col("n_ortho_pairs").cast(pl.Float32))
            else:
                add_exprs.append(pl.lit(None, dtype=pl.Float32).alias("n_ortho_pairs"))
            df_ort = df_ort.with_columns(add_exprs)
            parts.append(df_ort)
        else:
            self.missing_optional_tables.append("pert_pair_ortho.parquet")

        if not parts:
            return

        df_all = pl.concat(parts, how="diagonal_relaxed")
        del parts
        a2id = dict(self.state.pert_assay_to_id)
        mapped = (
            self._map_pair_df_to_gids(df_all)
            .with_columns(pl.col("assay_id").replace_strict(a2id, default=-1).cast(pl.Int16).alias("_aid"))
            .drop("assay_id")
            .filter(pl.col("_aid") >= 0)
        )
        del df_all
        if mapped.height == 0:
            self.pert_surfaces = MultiRowPairStore(
                keys=np.empty(0, dtype=np.uint64),
                sub_id=np.empty(0, dtype=np.int16),
                vals=np.empty((0, D_PERT), dtype=np.float16),
                obs_bits=np.empty(0, dtype=np.uint32),
                dim=D_PERT,
            )
            return

        pkeys = mapped["_pkey"].to_numpy().astype(np.uint64)
        aids = mapped["_aid"].to_numpy().astype(np.int16)
        is_ortho_arr = (mapped["is_ortholog_proj"].to_numpy() > 0.5).astype(np.int8)
        tr_mask = self._is_pair_train(pkeys)

        # Per-(assay_id, is_ortholog_proj) train-only tied BlockScalers so low-variance assays
        # (demeter2, replogle, ortholog projections) are NOT crushed 4-6x by pooled scaling!
        n_rows = mapped.height
        norm_vals = np.zeros((n_rows, D_PERT), dtype=np.float16)
        bits = np.zeros(n_rows, dtype=np.uint32)
        skip_arr = np.asarray([sk for _, _, sk in PERT_RAW_SPEC], dtype=bool)
        id2a = {aid: name for name, aid in a2id.items()}

        # Group row indices once via argsort on (aid, is_ortho)
        grp_code = aids.astype(np.int32) * 2 + is_ortho_arr.astype(np.int32)
        g_ord = np.argsort(grp_code, kind="mergesort")
        g_sorted = grp_code[g_ord]
        g_cuts = np.flatnonzero(np.concatenate([[True], g_sorted[1:] != g_sorted[:-1], [True]]))
        grp_entries: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, bool]] = []
        for gi in range(len(g_cuts) - 1):
            idx_g = g_ord[g_cuts[gi] : g_cuts[gi + 1]]
            code = int(g_sorted[g_cuts[gi]])
            aid_g, is_o_g = code >> 1, code & 1
            s_key = f"pert:{id2a[aid_g]}:{'o' if is_o_g else 'n'}"
            existing = self.state.scalers.get(s_key)
            if existing is not None:
                grp_entries.append((s_key, idx_g, existing.median, existing.scale, True))
            else:
                grp_entries.append(
                    (s_key, idx_g, np.zeros(D_PERT, dtype=np.float32), np.ones(D_PERT, dtype=np.float32), False)
                )
        del grp_code, g_ord, g_sorted, g_cuts

        tied_map: dict[int, int] = {}
        for i_c, j_c in PERT_TIED_PAIRS:
            tied_map[i_c] = j_c
            tied_map[j_c] = i_c

        done_cols: set[int] = set()
        for j in range(D_PERT):
            if j in done_cols:
                continue
            cols = [j, tied_map[j]] if j in tied_map else [j]
            v_list: list[np.ndarray] = []
            o_list: list[np.ndarray] = []
            for c in cols:
                v_c, o_c = _extract_col_polars(mapped, PERT_RAW_SPEC[c][0], PERT_RAW_SPEC[c][1])
                v_list.append(v_c)
                o_list.append(o_c)
            for s_key, idx_g, med_g, sc_g, is_frozen in grp_entries:
                if not is_frozen:
                    if skip_arr[j]:
                        m_val, s_val = 0.0, 1.0
                    else:
                        tr_g = tr_mask[idx_g]
                        m_val, s_val = _fit_col_stats(
                            [v_c[idx_g] for v_c in v_list],
                            [o_c[idx_g] for o_c in o_list],
                            tr_g,
                        )
                    for c in cols:
                        med_g[c] = m_val
                        sc_g[c] = s_val
                for c, v_c, o_c in zip(cols, v_list, o_list):
                    vg = v_c[idx_g]
                    og = o_c[idx_g]
                    if og.any():
                        if skip_arr[c]:
                            zg = np.where(og, vg, 0.0)
                        else:
                            zg = np.where(og, np.clip((vg - med_g[c]) / sc_g[c], -6.0, 6.0), 0.0)
                        norm_vals[idx_g, c] = zg.astype(np.float16)
                        bits[idx_g] |= og.astype(np.uint32) << np.uint32(c)
            for c in cols:
                done_cols.add(c)
            del v_list, o_list

        for s_key, _idx_g, med_g, sc_g, is_frozen in grp_entries:
            if not is_frozen:
                self.state.scalers[s_key] = BlockScaler(median=med_g, scale=sc_g, skip_scale=skip_arr)
        del grp_entries, mapped
        gc.collect()

        # Fit strictly train-only standardization stats for all cross-platform single-perturbation thermometers
        for _tid, _hid, tname, _gname, src_assay, mode, ca, cb, _mnames, _wt in PERT_THERMO_SPECS:
            if tname in self.state.thermo_stats:
                continue
            src_aid = self.state.pert_assay_to_id.get(src_assay, -1)
            if src_aid < 0:
                self.state.thermo_stats[tname] = (0.0, 1.0)
                continue
            sel_tr = (aids == src_aid) & tr_mask
            if not sel_tr.any():
                self.state.thermo_stats[tname] = (0.0, 1.0)
                continue
            sub_v = norm_vals[sel_tr]
            sub_b = bits[sel_tr]
            oa = ((sub_b >> np.uint32(ca)) & np.uint32(1)) != 0
            va = sub_v[:, ca].astype(np.float32)
            if mode == "scalar":
                tv, to = va, oa
            else:
                ob = ((sub_b >> np.uint32(cb)) & np.uint32(1)) != 0
                vb = sub_v[:, cb].astype(np.float32)
                to = oa | ob
                tv = np.where(oa & ob, np.maximum(va, vb), np.where(oa, va, np.where(ob, vb, 0.0)))
            self._fit_or_get_thermo_stats(tname, tv, to, np.ones(len(tv), dtype=bool), preserve_zero=False)

        # Sort by (pkeys, is_ortholog_proj, aids) so native rows ALWAYS precede ortholog-projected rows
        order = np.lexsort((aids, is_ortho_arr, pkeys))
        self.pert_surfaces = MultiRowPairStore(
            keys=pkeys[order],
            sub_id=aids[order],
            vals=norm_vals[order],
            obs_bits=bits[order],
            dim=D_PERT,
        )
        del order, pkeys, aids, is_ortho_arr, norm_vals, bits, tr_mask
        gc.collect()

    def _build_evo_pair_index(self) -> None:
        c_p = (
            np.searchsorted(self.pagel_store.keys, self.pu_keys, side="right")
            - np.searchsorted(self.pagel_store.keys, self.pu_keys, side="left")
        )
        c_o = (
            np.searchsorted(self.omega_store.keys, self.pu_keys, side="right")
            - np.searchsorted(self.omega_store.keys, self.pu_keys, side="left")
        )
        c_r = (
            np.searchsorted(self.rasch_store.keys, self.pu_keys, side="right")
            - np.searchsorted(self.rasch_store.keys, self.pu_keys, side="left")
        )
        self.pu_evo_count = (c_p + c_o + c_r).astype(np.int16)

        has_bio = np.zeros(len(self.pu_keys), dtype=bool)
        for store in (
            self.pocket_store,
            self.swap_store,
            self.heteromer_store,
            self.assembly_store,
            self.complex_store,
            self.route_store,
            self.plm_geom_store,
        ):
            if len(store.keys) > 0:
                idx = np.searchsorted(store.keys, self.pu_keys)
                safe = np.minimum(idx, len(store.keys) - 1)
                has_bio |= (idx < len(store.keys)) & (store.keys[safe] == self.pu_keys)
        self.pu_has_bio = has_bio

        has_route = np.zeros(len(self.pu_keys), dtype=bool)
        if len(self.route_store.keys) > 0:
            idx = np.searchsorted(self.route_store.keys, self.pu_keys)
            safe = np.minimum(idx, len(self.route_store.keys) - 1)
            found = (idx < len(self.route_store.keys)) & (self.route_store.keys[safe] == self.pu_keys)
            has_route = found & (self.route_epi_obs[safe] | self.route_aa2_obs[safe] | self.route_aa3_obs[safe])
        self.pu_has_route = has_route

        has_het_cpx = np.zeros(len(self.pu_keys), dtype=bool)
        for store, obs_arr in (
            (self.heteromer_store, self.het_margin_obs | self.het_obligate_obs),
            (self.complex_store, self.cpx_jaccard_obs | self.cpx_pmi_obs),
        ):
            if len(store.keys) > 0:
                idx = np.searchsorted(store.keys, self.pu_keys)
                safe = np.minimum(idx, len(store.keys) - 1)
                found = (idx < len(store.keys)) & (store.keys[safe] == self.pu_keys)
                has_het_cpx |= found & obs_arr[safe]
        self.pu_has_het_cpx = has_het_cpx

        has_para = np.zeros(len(self.pu_keys), dtype=bool)
        for store, obs_arr in (
            (self.pocket_store, self.pocket_eq_obs),
            (self.swap_store, self.swap_feas_obs),
            (self.plm_geom_store, self.plm_esmc_obs | self.plm_saprot_obs | self.plm_hom_obs),
        ):
            if len(store.keys) > 0:
                idx = np.searchsorted(store.keys, self.pu_keys)
                safe = np.minimum(idx, len(store.keys) - 1)
                found = (idx < len(store.keys)) & (store.keys[safe] == self.pu_keys)
                has_para |= found & obs_arr[safe]
        self.pu_has_para_struct = has_para

        if len(self.pert_surfaces.keys) > 0:
            c_pt = (
                np.searchsorted(self.pert_surfaces.keys, self.pu_keys, side="right")
                - np.searchsorted(self.pert_surfaces.keys, self.pu_keys, side="left")
            )
            self.pu_pert_count = c_pt.astype(np.int16)
        else:
            self.pu_pert_count = np.zeros(len(self.pu_keys), dtype=np.int16)

    # ------------------------------------------------------------------
    # Context & Mechanism Resolution
    # ------------------------------------------------------------------

    def resolve_context(self, sp_id: int, context: str | None) -> tuple[int, int, bool]:
        scs = self.cell_states.get(sp_id)
        if scs is None:
            return -1, 0, False
        if not context:
            return scs.pan_idx, int(scs.ctx_lineage_id[scs.pan_idx]), False

        c_str = str(context).strip()
        if c_str in scs.ctx_to_idx:
            ci = scs.ctx_to_idx[c_str]
            return ci, int(scs.ctx_lineage_id[ci]), (ci != scs.pan_idx)

        if "|ACH-" in c_str:
            ach = c_str.split("|", 1)[1].strip()
            if ach in scs.ctx_to_idx:
                ci = scs.ctx_to_idx[ach]
                return ci, int(scs.ctx_lineage_id[ci]), (ci != scs.pan_idx)

        hit = self.alias_exact.get((sp_i := sp_id, c_str))
        if hit is not None and hit[2] and hit[0] in scs.ctx_to_idx:
            ci = scs.ctx_to_idx[hit[0]]
            return ci, int(scs.ctx_lineage_id[ci]), (ci != scs.pan_idx)

        nk = _norm_ctx_key(c_str)
        hit = self.alias_norm.get((sp_i, nk))
        if hit is None and nk.startswith("NCI") and len(nk) > 4:
            hit = self.alias_norm.get((sp_i, nk[3:]))
        if hit is not None and hit[2] and hit[0] in scs.ctx_to_idx:
            ci = scs.ctx_to_idx[hit[0]]
            return ci, int(scs.ctx_lineage_id[ci]), (ci != scs.pan_idx)

        return scs.pan_idx, int(scs.ctx_lineage_id[scs.pan_idx]), False

    @staticmethod
    def resolve_mechanism(
        species: str,
        mechanism: str | None = None,
        dose_remaining: float | None = None,
        *,
        track: str = "main",
    ) -> tuple[int, float]:
        if dose_remaining is not None and math.isfinite(float(dose_remaining)):
            u = float(np.clip(dose_remaining, 0.0, 1.0))
            return (MECH_KO_ID if u <= 0.05 else MECH_KD_ID), u
        if mechanism is not None and str(mechanism).strip():
            m = str(mechanism).strip()
            if m in KD_MECHANISM_NAMES:
                return MECH_KD_ID, 0.2
            if m in KO_MECHANISM_NAMES:
                return MECH_KO_ID, 0.0
        if track == "xmech":
            return MECH_KD_ID, 0.2
        if species in KD_DEFAULT_SPECIES:
            return MECH_KD_ID, 0.2
        return MECH_KO_ID, 0.0

    # ------------------------------------------------------------------
    # Cell-State Read & Per-Species Normalization
    # ------------------------------------------------------------------

    def _read_cell_state_raw(self, sp_id: int, ctx_idx: int, gid: int) -> tuple[np.ndarray, np.ndarray]:
        scs = self.cell_states.get(sp_id)
        if scs is None or ctx_idx < 0 or gid < 0:
            return np.zeros(N_CELL_RAW, dtype=np.float32), np.zeros(N_CELL_RAW, dtype=bool)
        lg = gid - scs.gid_offset
        if lg < 0 or lg >= scs.n_genes:
            return np.zeros(N_CELL_RAW, dtype=np.float32), np.zeros(N_CELL_RAW, dtype=bool)
        v = scs.vals_raw[ctx_idx, lg].astype(np.float32)
        o = _unpack_bits_u32(np.uint32(scs.obs_bits[ctx_idx, lg]), N_CELL_RAW)
        return v, o

    def get_species_ko_floor(self, sp_id: int) -> float:
        return float(self.state.cell_ko_floor.get(SPECIES_LIST[sp_id], 0.0))

    def _normalize_cell_state(self, sp_id: int, raw_v: np.ndarray, raw_o: np.ndarray) -> np.ndarray:
        scaler = self.state.cell_state_scalers.get(SPECIES_LIST[sp_id])
        if scaler is None:
            scaler = self.state.scalers.get("cell_state")
        if scaler is None:
            return np.where(raw_o, np.clip(raw_v, -6.0, 6.0), 0.0).astype(np.float32)
        return scaler.transform(raw_v[None, :], raw_o[None, :])[0]

    @staticmethod
    def _sigmoid(x: float) -> float:
        xc = max(-20.0, min(20.0, float(x)))
        return 1.0 / (1.0 + math.exp(-xc))

    @staticmethod
    def _fill_ctx_mech_row(
        ctx_val: np.ndarray,
        ctx_obs: np.ndarray,
        row: int,
        dose: float,
        is_exact_ctx: bool,
        ca_raw: np.ndarray,
        ca_obs: np.ndarray,
        ca_norm: np.ndarray,
        cb_raw: np.ndarray,
        cb_obs: np.ndarray,
        cb_norm: np.ndarray,
        best_bk_z: float,
        has_bk_z: bool,
        n_act_bk: float,
        has_bk: bool,
        bk_reserve: float = 0.0,
        act_c3_mm: float = 0.0,
        has_c3_mm: bool = False,
    ) -> None:
        """Populate species-agnostic biophysical stoichiometry & raw cell-state `[CTX_MECH]` features (D_CTX=15)."""
        ctx_val[row] = 0.0
        ctx_obs[row] = False
        ctx_val[row, 0] = float(dose)
        ctx_obs[row, 0] = True
        # Leave col 1 (`is_exact`) masked out to avoid discontinuous pan-vs-exact OOD shift;
        # exact human cell-line gating uses the dedicated boolean `is_human_exact_ctx` tensor.

        # Prefer observed mrna_z (col 1), falling back to per-species normalized mrna_raw (col 0)
        has_ea = bool(ca_obs[1] or ca_obs[0])
        has_eb = bool(cb_obs[1] or cb_obs[0])
        if has_ea and has_eb:
            eza = float(ca_raw[1]) if ca_obs[1] else float(ca_norm[0])
            ezb = float(cb_raw[1]) if cb_obs[1] else float(cb_norm[0])
            mn_ez = min(eza, ezb)
            mx_ez = max(eza, ezb)
            abs_d = abs(eza - ezb)
            ctx_val[row, 2] = float(np.clip(mn_ez, -4.0, 4.0))
            ctx_obs[row, 2] = True
            ctx_val[row, 3] = float(np.clip(mx_ez, -4.0, 4.0))
            ctx_obs[row, 3] = True
            # Stoichiometry ratio: min(ea,eb)/(max(ea,eb)+1) on non-negative log2-TPM scale,
            # else species-agnostic sigmoid(min(ez))/(sigmoid(max(ez))+0.5)
            if ca_obs[0] and cb_obs[0] and float(ca_raw[0]) >= 0.0 and float(cb_raw[0]) >= 0.0:
                ra = float(ca_raw[0])
                rb = float(cb_raw[0])
                er_raw = min(ra, rb) / (max(ra, rb) + 1.0)
                stoich_r = er_raw
                ctx_val[row, 11] = float(np.clip(er_raw, 0.0, 2.0))
                ctx_obs[row, 11] = True
            else:
                s_mn = FlatCorpus._sigmoid(mn_ez)
                s_mx = FlatCorpus._sigmoid(mx_ez)
                stoich_r = s_mn / (s_mx + 0.5)
            ctx_val[row, 4] = float(np.clip(stoich_r, 0.0, 2.0))
            ctx_obs[row, 4] = True
            ctx_val[row, 5] = float(-min(abs_d, 6.0))
            ctx_obs[row, 5] = True
            ctx_val[row, 10] = float(math.exp(-min(abs_d, 10.0)))
            ctx_obs[row, 10] = True
        if ca_obs[7] or cb_obs[7]:
            ia_v = float(ca_raw[7]) if ca_obs[7] else 0.0
            ib_v = float(cb_raw[7]) if cb_obs[7] else 0.0
            ctx_val[row, 6] = max(ia_v, ib_v)
            ctx_obs[row, 6] = True
        if has_bk_z:
            ctx_val[row, 7] = float(np.clip(best_bk_z, -4.0, 4.0))
            ctx_obs[row, 7] = True
            ctx_val[row, 9] = float(np.clip(bk_reserve, 0.0, 2.0))
            ctx_obs[row, 9] = True
        if has_bk:
            ctx_val[row, 8] = float(n_act_bk)
            ctx_obs[row, 8] = True
        # Clean symmetric raw cell-state physics: min_cn_z (col 6), min_meth_z (col 9), Michaelis-Menten 3rd backup
        if ca_obs[6] and cb_obs[6]:
            ctx_val[row, 12] = float(np.clip(min(float(ca_raw[6]), float(cb_raw[6])), -5.0, 5.0))
            ctx_obs[row, 12] = True
        if ca_obs[9] and cb_obs[9]:
            ctx_val[row, 13] = float(np.clip(min(float(ca_raw[9]), float(cb_raw[9])), -5.0, 5.0))
            ctx_obs[row, 13] = True
        if has_c3_mm:
            ctx_val[row, 14] = float(np.clip(act_c3_mm, 0.0, 2.0))
            ctx_obs[row, 14] = True

    # ------------------------------------------------------------------
    # Dynamic Backup Assembly (`[BACKUP_1..K]`, 100% A <-> B symmetric)
    # ------------------------------------------------------------------

    def _assemble_backups_for_pair(
        self,
        sp_id: int,
        gid_a: int,
        gid_b: int,
        ctx_idx: int,
        is_exact_ctx: bool,
        *,
        include_live_cell: bool,
        max_k: int = MAX_BACKUP_TOKENS,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, float, bool, float, float, bool]:
        b_vals = np.zeros((max_k, D_BACKUP_TOTAL), dtype=np.float32)
        b_obs = np.zeros((max_k, D_BACKUP_TOTAL), dtype=bool)
        b_valid = np.zeros(max_k, dtype=bool)

        la = self.backups_by_gid.get(gid_a, ())
        lb = self.backups_by_gid.get(gid_b, ())
        if not la and not lb:
            return b_vals, b_obs, b_valid, 0.0, False, 0.0, False, 0.0, 0.0, False

        map_a = {e[0]: e for e in la if e[0] != gid_a and e[0] != gid_b}
        map_b = {e[0]: e for e in lb if e[0] != gid_a and e[0] != gid_b}
        cand_ids = set(map_a.keys()) | set(map_b.keys())
        if not cand_ids:
            return b_vals, b_obs, b_valid, 0.0, False, 0.0, False, 0.0, 0.0, False

        def _subst(e: tuple | None) -> float:
            if e is None:
                return -1.0
            parts = []
            if e[6]:
                parts.append(e[5])
            if e[8]:
                parts.append(e[7])
            if e[4]:
                parts.append(e[3])
            if e[2]:
                parts.append(e[1])
            return float(sum(parts) / len(parts)) if parts else 0.0

        scored: list[tuple[float, int, int, tuple | None, tuple | None]] = []
        for w_gid in cand_ids:
            ea = map_a.get(w_gid)
            eb = map_b.get(w_gid)
            best_s = max(_subst(ea), _subst(eb))
            both_flag = 1 if (ea is not None and eb is not None) else 0
            scored.append((best_s, both_flag, w_gid, ea, eb))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        scored = scored[:max_k]

        best_live_z = -1e9
        best_bk_reserve = 0.0
        has_live_z = False
        best_c3_mm = 0.0
        has_c3_mm = False
        n_active_bk = 0

        for k, (best_s, both_flag, w_gid, ea, eb) in enumerate(scored):
            b_valid[k] = True
            sa, sb = _subst(ea), _subst(eb)
            min_s = min(sa, sb) if both_flag else best_s

            def _mm(v_idx: int, o_idx: int) -> tuple[float, float, bool]:
                oa = bool(ea[o_idx]) if ea is not None else False
                ob = bool(eb[o_idx]) if eb is not None else False
                va = float(ea[v_idx]) if oa else 0.0
                vb = float(eb[v_idx]) if ob else 0.0
                if oa and ob:
                    return max(va, vb), min(va, vb), True
                if oa:
                    return va, va, True
                if ob:
                    return vb, vb, True
                return 0.0, 0.0, False

            seq_mx, seq_mn, seq_o = _mm(1, 2)
            tm_mx, tm_mn, tm_o = _mm(3, 4)
            pk_mx, pk_mn, pk_o = _mm(5, 6)
            sw_mx, _sw_mn, sw_o = _mm(7, 8)
            wgd_any = float(max(ea[9] if ea is not None else 0.0, eb[9] if eb is not None else 0.0))

            b_vals[k, 0], b_obs[k, 0] = best_s, True
            b_vals[k, 1], b_obs[k, 1] = min_s, bool(both_flag)
            b_vals[k, 2], b_obs[k, 2] = float(both_flag), True
            b_vals[k, 3], b_vals[k, 4] = seq_mx, seq_mn
            b_obs[k, 3] = b_obs[k, 4] = seq_o
            b_vals[k, 5], b_vals[k, 6] = tm_mx, tm_mn
            b_obs[k, 5] = b_obs[k, 6] = tm_o
            b_vals[k, 7], b_vals[k, 8] = pk_mx, pk_mn
            b_obs[k, 7] = b_obs[k, 8] = pk_o
            b_vals[k, 9], b_obs[k, 9] = sw_mx, sw_o
            b_vals[k, 10], b_obs[k, 10] = wgd_any, True

            if include_live_cell:
                cw_raw, cw_obs = self._read_cell_state_raw(sp_id, ctx_idx, w_gid)
                cw_norm = self._normalize_cell_state(sp_id, cw_raw, cw_obs)
                b_vals[k, D_BACKUP_STATIC : D_BACKUP_STATIC + N_CELL_RAW] = cw_norm
                b_obs[k, D_BACKUP_STATIC : D_BACKUP_STATIC + N_CELL_RAW] = cw_obs
                # Keep trailing `is_exact` slot zeroed/unobserved to prevent pan-vs-exact OOD shift
                b_vals[k, D_BACKUP_STATIC + N_CELL_RAW] = 0.0
                b_obs[k, D_BACKUP_STATIC + N_CELL_RAW] = False
                if cw_obs[0]:
                    ew_raw_pos = max(float(cw_raw[0]), 0.0)
                    c3_k = max(best_s, 0.0) * (ew_raw_pos / (ew_raw_pos + 2.0))
                    if c3_k > best_c3_mm:
                        best_c3_mm = c3_k
                    has_c3_mm = True
                if cw_obs[1] or cw_obs[0]:
                    ew = float(cw_raw[1]) if cw_obs[1] else float(cw_norm[0])
                    weighted_z = ew * max(best_s, 0.1)
                    if weighted_z > best_live_z:
                        best_live_z = weighted_z
                    reserve_k = max(best_s, 0.0) * FlatCorpus._sigmoid(ew)
                    if reserve_k > best_bk_reserve:
                        best_bk_reserve = reserve_k
                    has_live_z = True
                    # Species-agnostic active-backup criterion using standardized expression z
                    if ew > -0.5:
                        n_active_bk += 1

        return (
            b_vals,
            b_obs,
            b_valid,
            float(best_live_z) if has_live_z else 0.0,
            has_live_z,
            math.log1p(float(n_active_bk)),
            True,
            float(best_bk_reserve),
            float(best_c3_mm),
            has_c3_mm,
        )

    # ------------------------------------------------------------------
    # Core Batch Assembly & Fast Counterfactual Trio
    # ------------------------------------------------------------------

    def resolve_gids(
        self,
        species: list[str] | np.ndarray,
        gene_a: list[str] | np.ndarray,
        gene_b: list[str] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = len(species)
        sp_ids = np.empty(b, dtype=np.int8)
        gids_a = np.empty(b, dtype=np.int32)
        gids_b = np.empty(b, dtype=np.int32)
        gmap = self.gene_key_to_gid
        for i in range(b):
            sp_i = SPECIES_TO_ID.get(str(species[i]), 0)
            sp_ids[i] = sp_i
            gids_a[i] = gmap.get((sp_i, str(gene_a[i])), -1)
            gids_b[i] = gmap.get((sp_i, str(gene_b[i])), -1)
        return sp_ids, gids_a, gids_b

    def _assemble_internal(
        self,
        sp_ids: np.ndarray,
        gids_a: np.ndarray,
        gids_b: np.ndarray,
        *,
        contexts: list[str | None] | np.ndarray | None = None,
        ctx_indices: np.ndarray | None = None,
        lineage_ids: np.ndarray | None = None,
        exact_ctx_flags: np.ndarray | None = None,
        mech_ids: np.ndarray | None = None,
        doses: np.ndarray | None = None,
        regime: str = "full",
        masked_evo_sources: list[set[int]] | None = None,
        masked_pert_assays: list[set[int]] | None = None,
        drop_biophys_idx: np.ndarray | None = None,
        drop_biophys_mask: np.ndarray | None = None,
        drop_all_backups_mask: np.ndarray | None = None,
        drop_all_pert_mask: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        evo_dropout: float = 0.0,
        pert_dropout: float = 0.0,
        backup_dropout: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if regime not in ("evo", "base", "full"):
            raise ValueError(f"Unknown regime: {regime!r}")

        use_live = regime != "evo" and self.load_cell_pert
        b = len(gids_a)

        valid_pair = (gids_a >= 0) & (gids_b >= 0) & (gids_a != gids_b)
        flipped = gids_a > gids_b
        g_lo = np.where(valid_pair, np.minimum(gids_a, gids_b), 0).astype(np.uint64)
        g_hi = np.where(valid_pair, np.maximum(gids_a, gids_b), 0).astype(np.uint64)
        pkeys = np.where(valid_pair, (g_lo << np.uint64(32)) | g_hi, np.uint64(0xFFFFFFFFFFFFFFFF))

        if use_live:
            if ctx_indices is not None and lineage_ids is not None and exact_ctx_flags is not None:
                c_idx = ctx_indices.astype(np.int32, copy=False)
                lin_id = lineage_ids.astype(np.int32, copy=False)
                ex_flag = exact_ctx_flags.astype(bool, copy=False)
            else:
                c_idx = np.full(b, -1, dtype=np.int32)
                lin_id = np.zeros(b, dtype=np.int32)
                ex_flag = np.zeros(b, dtype=bool)
                for i in range(b):
                    c_str = None if contexts is None else contexts[i]
                    ci, li, ef = self.resolve_context(int(sp_ids[i]), None if c_str is None else str(c_str))
                    c_idx[i], lin_id[i], ex_flag[i] = ci, li, ef
            if mech_ids is None or doses is None:
                m_id = np.zeros(b, dtype=np.int64)
                u_arr = np.zeros(b, dtype=np.float32)
                for i in range(b):
                    mi, u = self.resolve_mechanism(SPECIES_LIST[int(sp_ids[i])])
                    m_id[i], u_arr[i] = mi, u
            else:
                m_id = mech_ids.astype(np.int64, copy=False)
                u_arr = doses.astype(np.float32, copy=False)
        else:
            c_idx = np.full(b, -1, dtype=np.int32)
            lin_id = np.zeros(b, dtype=np.int32)
            ex_flag = np.zeros(b, dtype=bool)
            m_id = np.full(b, MECH_UNK_ID, dtype=np.int64)
            u_arr = np.zeros(b, dtype=np.float32)

        gene_a_val = np.zeros((b, D_GENE_TOTAL), dtype=np.float32)
        gene_a_obs = np.zeros((b, D_GENE_TOTAL), dtype=bool)
        gene_b_val = np.zeros((b, D_GENE_TOTAL), dtype=np.float32)
        gene_b_obs = np.zeros((b, D_GENE_TOTAL), dtype=bool)

        ok_a = gids_a >= 0
        ok_b = gids_b >= 0
        if ok_a.any():
            gene_a_val[ok_a, :D_GENE_STATIC] = self.gene_static_vals[gids_a[ok_a]]
            gene_a_obs[ok_a, :D_GENE_STATIC] = self.gene_static_obs[gids_a[ok_a]]
        if ok_b.any():
            gene_b_val[ok_b, :D_GENE_STATIC] = self.gene_static_vals[gids_b[ok_b]]
            gene_b_obs[ok_b, :D_GENE_STATIC] = self.gene_static_obs[gids_b[ok_b]]

        # Six Calyx biophysical/pathway pair tokens (all 100% A <-> B symmetric)
        pk_raw, pk_ro, pk_found = self.pocket_store.lookup(pkeys)
        pocket_val = np.zeros((b, D_POCKET), dtype=np.float32)
        pocket_obs = np.zeros((b, D_POCKET), dtype=bool)
        if pk_found.any():
            pocket_val[:, 0], pocket_obs[:, 0] = pk_raw[:, 0], pk_ro[:, 0]
            vmx, vo_mx, vmn, vo_mn = _pair_sym_max_min(pk_raw[:, 1], pk_ro[:, 1], pk_raw[:, 2], pk_ro[:, 2])
            pocket_val[:, 1], pocket_obs[:, 1] = vmn, vo_mn
            pocket_val[:, 2], pocket_obs[:, 2] = vmx, vo_mx
            pocket_val[:, 3:], pocket_obs[:, 3:] = pk_raw[:, 3:], pk_ro[:, 3:]
        pocket_valid = pk_found & pocket_obs.any(axis=1)

        sw_raw, sw_ro, sw_found = self.swap_store.lookup(pkeys)
        swap_val = np.zeros((b, D_SWAP), dtype=np.float32)
        swap_obs = np.zeros((b, D_SWAP), dtype=bool)
        if sw_found.any():
            dmx, do_mx, dmn, do_mn = _pair_sym_max_min(sw_raw[:, 0], sw_ro[:, 0], sw_raw[:, 1], sw_ro[:, 1])
            swap_val[:, 0], swap_obs[:, 0] = dmn, do_mn
            swap_val[:, 1], swap_obs[:, 1] = dmx, do_mx
            swap_val[:, 2], swap_obs[:, 2] = sw_raw[:, 12], sw_ro[:, 12]
            swap_val[:, 3], swap_obs[:, 3] = sw_raw[:, 13], sw_ro[:, 13]
            _, _, ddg_mn, ddg_o = _pair_sym_max_min(sw_raw[:, 2], sw_ro[:, 2], sw_raw[:, 3], sw_ro[:, 3])
            swap_val[:, 4], swap_obs[:, 4] = ddg_mn, ddg_o
            cl_mu, cl_o = _pair_sym_mean(sw_raw[:, 4], sw_ro[:, 4], sw_raw[:, 5], sw_ro[:, 5])
            cl_mx, _, _, _ = _pair_sym_max_min(sw_raw[:, 4], sw_ro[:, 4], sw_raw[:, 5], sw_ro[:, 5])
            swap_val[:, 5], swap_obs[:, 5] = cl_mu, cl_o
            swap_val[:, 6], swap_obs[:, 6] = cl_mx, cl_o
            bs_mu, bs_o = _pair_sym_mean(sw_raw[:, 6], sw_ro[:, 6], sw_raw[:, 7], sw_ro[:, 7])
            _, _, bs_mn, _ = _pair_sym_max_min(sw_raw[:, 6], sw_ro[:, 6], sw_raw[:, 7], sw_ro[:, 7])
            swap_val[:, 7], swap_obs[:, 7] = bs_mu, bs_o
            swap_val[:, 8], swap_obs[:, 8] = bs_mn, bs_o
            hb_mu, hb_o = _pair_sym_mean(sw_raw[:, 8], sw_ro[:, 8], sw_raw[:, 9], sw_ro[:, 9])
            _, _, hb_mn, _ = _pair_sym_max_min(sw_raw[:, 8], sw_ro[:, 8], sw_raw[:, 9], sw_ro[:, 9])
            swap_val[:, 9], swap_obs[:, 9] = hb_mu, hb_o
            swap_val[:, 10], swap_obs[:, 10] = hb_mn, hb_o
            swap_val[:, 11], swap_obs[:, 11] = sw_raw[:, 14], sw_ro[:, 14]
            swap_val[:, 12], swap_obs[:, 12] = sw_raw[:, 15], sw_ro[:, 15]
            pmx, po_mx, pmn, po_mn = _pair_sym_max_min(sw_raw[:, 16], sw_ro[:, 16], sw_raw[:, 17], sw_ro[:, 17])
            swap_val[:, 13], swap_obs[:, 13] = pmn, po_mn
            swap_val[:, 14], swap_obs[:, 14] = pmx, po_mx
        swap_valid = sw_found & swap_obs.any(axis=1)

        het_val, het_obs, het_found = self.heteromer_store.lookup(pkeys)
        het_valid = het_found & het_obs.any(axis=1)
        asm_val, asm_obs, asm_found = self.assembly_store.lookup(pkeys)
        asm_valid = asm_found & asm_obs.any(axis=1)
        cpx_val, cpx_obs, cpx_found = self.complex_store.lookup(pkeys)
        cpx_valid = cpx_found & cpx_obs.any(axis=1)
        rte_val, rte_obs, rte_found = self.route_store.lookup(pkeys)
        rte_valid = rte_found & rte_obs.any(axis=1)
        plm_val, plm_obs, plm_found = self.plm_geom_store.lookup(pkeys)
        plm_valid = plm_found & plm_obs.any(axis=1)

        pk_keep = pocket_valid.copy()
        sw_keep = swap_valid.copy()
        if drop_biophys_idx is not None:
            pk_keep &= drop_biophys_idx != 0
            sw_keep &= drop_biophys_idx != 1
            pocket_valid = pocket_valid & (drop_biophys_idx != 0)
            swap_valid = swap_valid & (drop_biophys_idx != 1)
            het_valid = het_valid & (drop_biophys_idx != 2)
            asm_valid = asm_valid & (drop_biophys_idx != 3)
            cpx_valid = cpx_valid & (drop_biophys_idx != 4)
            rte_valid = rte_valid & (drop_biophys_idx != 5)
            plm_valid = plm_valid & (drop_biophys_idx != 6)
        if drop_biophys_mask is not None:
            pk_keep &= ~drop_biophys_mask[:, 0]
            sw_keep &= ~drop_biophys_mask[:, 1]
            pocket_valid = pocket_valid & (~drop_biophys_mask[:, 0])
            swap_valid = swap_valid & (~drop_biophys_mask[:, 1])
            het_valid = het_valid & (~drop_biophys_mask[:, 2])
            asm_valid = asm_valid & (~drop_biophys_mask[:, 3])
            cpx_valid = cpx_valid & (~drop_biophys_mask[:, 4])
            rte_valid = rte_valid & (~drop_biophys_mask[:, 5])
            plm_valid = plm_valid & (~drop_biophys_mask[:, 6])

        dir_e_off = D_GENE_STATIC
        if pk_keep.any():
            pa_v = np.where(flipped, pk_raw[:, 2], pk_raw[:, 1])
            pa_o = np.where(flipped, pk_ro[:, 2], pk_ro[:, 1]) & pk_keep
            pb_v = np.where(flipped, pk_raw[:, 1], pk_raw[:, 2])
            pb_o = np.where(flipped, pk_ro[:, 1], pk_ro[:, 2]) & pk_keep
            gene_a_val[:, dir_e_off + 5] = np.where(pa_o, pa_v, 0.0)
            gene_a_obs[:, dir_e_off + 5] = pa_o
            gene_b_val[:, dir_e_off + 5] = np.where(pb_o, pb_v, 0.0)
            gene_b_obs[:, dir_e_off + 5] = pb_o

        if sw_keep.any():
            for slot, (ca, cb) in enumerate(((0, 1), (2, 3), (4, 5), (10, 11), (16, 17))):
                va = np.where(flipped, sw_raw[:, cb], sw_raw[:, ca])
                oa = np.where(flipped, sw_ro[:, cb], sw_ro[:, ca]) & sw_keep
                vb = np.where(flipped, sw_raw[:, ca], sw_raw[:, cb])
                ob = np.where(flipped, sw_ro[:, ca], sw_ro[:, cb]) & sw_keep
                gene_a_val[:, dir_e_off + 6 + slot] = np.where(oa, va, 0.0)
                gene_a_obs[:, dir_e_off + 6 + slot] = oa
                gene_b_val[:, dir_e_off + 6 + slot] = np.where(ob, vb, 0.0)
                gene_b_obs[:, dir_e_off + 6 + slot] = ob

        # Per-clade / per-cohort [EVO_1..M] tokens + unmasked directed evo channels
        evo_val = np.zeros((b, MAX_EVO_TOKENS, D_EVO_MAX), dtype=np.float32)
        evo_obs = np.zeros((b, MAX_EVO_TOKENS, D_EVO_MAX), dtype=bool)
        evo_valid = np.zeros((b, MAX_EVO_TOKENS), dtype=bool)
        evo_kind = np.zeros((b, MAX_EVO_TOKENS), dtype=np.int64)
        evo_sid = np.zeros((b, MAX_EVO_TOKENS), dtype=np.int64)
        evo_ts = np.zeros((b, MAX_EVO_TOKENS), dtype=np.int64)

        p_lo, p_hi = self.pagel_store.range_lookup(pkeys)
        o_lo, o_hi = self.omega_store.range_lookup(pkeys)
        r_lo, r_hi = self.rasch_store.range_lookup(pkeys)

        for i in range(b):
            if not valid_pair[i]:
                continue
            mset = masked_evo_sources[i] if masked_evo_sources is not None else None
            fl = bool(flipped[i])
            slot_m = 0

            pg_a_sum = np.zeros(3, dtype=np.float64)
            pg_a_cnt = np.zeros(3, dtype=np.int32)
            pg_b_sum = np.zeros(3, dtype=np.float64)
            pg_b_cnt = np.zeros(3, dtype=np.int32)
            om_a_sum = np.zeros(2, dtype=np.float64)
            om_a_cnt = np.zeros(2, dtype=np.int32)
            om_b_sum = np.zeros(2, dtype=np.float64)
            om_b_cnt = np.zeros(2, dtype=np.int32)

            for r in range(int(p_lo[i]), int(p_hi[i])):
                if slot_m >= MAX_EVO_TOKENS:
                    break
                sid = int(self.pagel_store.sub_id[r])
                if mset is not None and sid in mset:
                    continue
                if evo_dropout > 0.0 and rng is not None and rng.random() < evo_dropout:
                    continue
                rv = self.pagel_store.vals[r].astype(np.float32)
                ro = _unpack_bits_u32(self.pagel_store.obs_bits[r], len(PAGEL_RAW_SPEC))
                v_out = evo_val[i, slot_m]
                o_out = evo_obs[i, slot_m]
                v_out[0], o_out[0] = rv[0], ro[0]
                v_out[1], o_out[1] = rv[1], ro[1]
                v_out[2], o_out[2] = rv[2], ro[2]
                if ro[3] and ro[4]:
                    v_out[3], v_out[4], v_out[5] = min(rv[3], rv[4]), max(rv[3], rv[4]), abs(rv[3] - rv[4])
                    o_out[3] = o_out[4] = o_out[5] = True
                elif ro[3] or ro[4]:
                    val_lr = rv[3] if ro[3] else rv[4]
                    v_out[3] = v_out[4] = val_lr
                    o_out[3] = o_out[4] = True
                v_out[6], o_out[6] = rv[5], ro[5]
                v_out[7], o_out[7] = rv[6], ro[6]
                v_out[8], o_out[8] = rv[7], ro[7]
                if ro[8] and ro[9]:
                    v_out[9], o_out[9] = min(rv[8], rv[9]), True
                elif ro[8] or ro[9]:
                    v_out[9], o_out[9] = (rv[8] if ro[8] else rv[9]), True
                if ro[10] and ro[11]:
                    v_out[10], o_out[10] = min(rv[10], rv[11]), True
                elif ro[10] or ro[11]:
                    v_out[10], o_out[10] = (rv[10] if ro[10] else rv[11]), True

                evo_valid[i, slot_m] = True
                evo_kind[i, slot_m] = EVO_KIND_PAGEL
                evo_sid[i, slot_m] = sid
                evo_ts[i, slot_m] = int(self.pagel_store.timescale[r])
                slot_m += 1

                for k_d, (ca, cb) in enumerate(((3, 4), (8, 9), (10, 11))):
                    ia_c, ib_c = (cb, ca) if fl else (ca, cb)
                    if ro[ia_c]:
                        pg_a_sum[k_d] += float(rv[ia_c])
                        pg_a_cnt[k_d] += 1
                    if ro[ib_c]:
                        pg_b_sum[k_d] += float(rv[ib_c])
                        pg_b_cnt[k_d] += 1

            for r in range(int(o_lo[i]), int(o_hi[i])):
                if slot_m >= MAX_EVO_TOKENS:
                    break
                sid = int(self.omega_store.sub_id[r])
                if mset is not None and sid in mset:
                    continue
                if evo_dropout > 0.0 and rng is not None and rng.random() < evo_dropout:
                    continue
                rv = self.omega_store.vals[r].astype(np.float32)
                ro = _unpack_bits_u32(self.omega_store.obs_bits[r], len(OMEGA_RAW_SPEC))
                v_out = evo_val[i, slot_m]
                o_out = evo_obs[i, slot_m]
                v_out[0], o_out[0] = rv[0], ro[0]
                if ro[1] and ro[2]:
                    v_out[1], v_out[2] = min(rv[1], rv[2]), max(rv[1], rv[2])
                    o_out[1] = o_out[2] = True
                elif ro[1] or ro[2]:
                    val_d = rv[1] if ro[1] else rv[2]
                    v_out[1] = v_out[2] = val_d
                    o_out[1] = o_out[2] = True
                v_out[3], o_out[3] = rv[3], ro[3]
                v_out[4], o_out[4] = rv[4], ro[4]
                v_out[5], o_out[5] = rv[5], ro[5]
                v_out[6], o_out[6] = rv[6], ro[6]
                v_out[7], o_out[7] = rv[9], ro[9]
                v_out[8], o_out[8] = rv[10], ro[10]
                v_out[9], o_out[9] = rv[11], ro[11]
                v_out[10], o_out[10] = rv[12], ro[12]

                evo_valid[i, slot_m] = True
                evo_kind[i, slot_m] = EVO_KIND_OMEGA
                evo_sid[i, slot_m] = sid
                evo_ts[i, slot_m] = int(self.omega_store.timescale[r])
                slot_m += 1

                for k_d, (ca, cb) in enumerate(((1, 2), (7, 8))):
                    ia_c, ib_c = (cb, ca) if fl else (ca, cb)
                    if ro[ia_c]:
                        om_a_sum[k_d] += float(rv[ia_c])
                        om_a_cnt[k_d] += 1
                    if ro[ib_c]:
                        om_b_sum[k_d] += float(rv[ib_c])
                        om_b_cnt[k_d] += 1

            for r in range(int(r_lo[i]), int(r_hi[i])):
                if slot_m >= MAX_EVO_TOKENS:
                    break
                sid = int(self.rasch_store.sub_id[r])
                if mset is not None and sid in mset:
                    continue
                if evo_dropout > 0.0 and rng is not None and rng.random() < evo_dropout:
                    continue
                rv = self.rasch_store.vals[r].astype(np.float32)
                ro = _unpack_bits_u32(self.rasch_store.obs_bits[r], D_RASCH)
                evo_val[i, slot_m, :D_RASCH] = rv
                evo_obs[i, slot_m, :D_RASCH] = ro
                evo_valid[i, slot_m] = True
                evo_kind[i, slot_m] = EVO_KIND_RASCH
                evo_sid[i, slot_m] = sid
                evo_ts[i, slot_m] = int(self.rasch_store.timescale[r])
                slot_m += 1

            for k_d in range(3):
                if pg_a_cnt[k_d] > 0:
                    gene_a_val[i, dir_e_off + k_d] = pg_a_sum[k_d] / pg_a_cnt[k_d]
                    gene_a_obs[i, dir_e_off + k_d] = True
                if pg_b_cnt[k_d] > 0:
                    gene_b_val[i, dir_e_off + k_d] = pg_b_sum[k_d] / pg_b_cnt[k_d]
                    gene_b_obs[i, dir_e_off + k_d] = True
            for k_d in range(2):
                if om_a_cnt[k_d] > 0:
                    gene_a_val[i, dir_e_off + 3 + k_d] = om_a_sum[k_d] / om_a_cnt[k_d]
                    gene_a_obs[i, dir_e_off + 3 + k_d] = True
                if om_b_cnt[k_d] > 0:
                    gene_b_val[i, dir_e_off + 3 + k_d] = om_b_sum[k_d] / om_b_cnt[k_d]
                    gene_b_obs[i, dir_e_off + 3 + k_d] = True

        # Dynamic [BACKUP_1..K] + live [GENE_A/B] cell states + [CTX_MECH] + [PERT_1..P]
        backup_val = np.zeros((b, MAX_BACKUP_TOKENS, D_BACKUP_TOTAL), dtype=np.float32)
        backup_obs = np.zeros((b, MAX_BACKUP_TOKENS, D_BACKUP_TOTAL), dtype=bool)
        backup_valid = np.zeros((b, MAX_BACKUP_TOKENS), dtype=bool)

        pert_val = np.zeros((b, MAX_PERT_TOKENS, D_PERT), dtype=np.float32)
        pert_obs = np.zeros((b, MAX_PERT_TOKENS, D_PERT), dtype=bool)
        pert_valid = np.zeros((b, MAX_PERT_TOKENS), dtype=bool)
        pert_aid = np.zeros((b, MAX_PERT_TOKENS), dtype=np.int64)
        pert_role = np.zeros((b, MAX_PERT_TOKENS), dtype=np.int64)

        ctx_val = np.zeros((b, D_CTX), dtype=np.float32)
        ctx_obs = np.zeros((b, D_CTX), dtype=bool)
        ctx_valid = np.zeros(b, dtype=bool)
        is_human_exact_ctx = np.zeros(b, dtype=bool)

        cell_off = D_GENE_STATIC + D_GENE_DIR_EVO
        pert_off = cell_off + D_GENE_CELL

        h_sp = SPECIES_TO_ID["human"]
        for i in range(b):
            sp_i = int(sp_ids[i])
            ga = int(gids_a[i])
            gb = int(gids_b[i])
            if drop_all_backups_mask is not None and drop_all_backups_mask[i]:
                best_bk_z, has_bk_z, n_act_bk, has_bk, bk_reserve, act_c3_mm, has_c3_mm = (
                    0.0,
                    False,
                    0.0,
                    False,
                    0.0,
                    0.0,
                    False,
                )
            else:
                (
                    bv,
                    bo,
                    bval,
                    best_bk_z,
                    has_bk_z,
                    n_act_bk,
                    has_bk,
                    bk_reserve,
                    act_c3_mm,
                    has_c3_mm,
                ) = self._assemble_backups_for_pair(
                    sp_i, ga, gb, int(c_idx[i]), bool(ex_flag[i]), include_live_cell=use_live
                )
                if backup_dropout > 0.0 and rng is not None and bval.any():
                    drop_m = rng.random(MAX_BACKUP_TOKENS) < backup_dropout
                    bval = bval & (~drop_m)
                    bv[drop_m] = 0.0
                    bo[drop_m] = False
                backup_val[i] = bv
                backup_obs[i] = bo
                backup_valid[i] = bval

            if not use_live:
                continue

            is_human_exact_ctx[i] = (sp_i == h_sp) and bool(ex_flag[i])
            ca_raw, ca_obs = self._read_cell_state_raw(sp_i, int(c_idx[i]), ga)
            cb_raw, cb_obs = self._read_cell_state_raw(sp_i, int(c_idx[i]), gb)

            ca_norm = self._normalize_cell_state(sp_i, ca_raw, ca_obs)
            cb_norm = self._normalize_cell_state(sp_i, cb_raw, cb_obs)
            gene_a_val[i, cell_off : cell_off + N_CELL_RAW] = ca_norm
            gene_a_obs[i, cell_off : cell_off + N_CELL_RAW] = ca_obs
            # Keep discontinuous `is_exact` feature channel zeroed/unobserved (prevents pan-vs-exact OOD cliff)
            gene_a_val[i, cell_off + N_CELL_RAW] = 0.0
            gene_a_obs[i, cell_off + N_CELL_RAW] = False

            gene_b_val[i, cell_off : cell_off + N_CELL_RAW] = cb_norm
            gene_b_obs[i, cell_off : cell_off + N_CELL_RAW] = cb_obs
            gene_b_val[i, cell_off + N_CELL_RAW] = 0.0
            gene_b_obs[i, cell_off + N_CELL_RAW] = False

            ctx_valid[i] = True
            self._fill_ctx_mech_row(
                ctx_val,
                ctx_obs,
                i,
                float(u_arr[i]),
                bool(ex_flag[i]),
                ca_raw,
                ca_obs,
                ca_norm,
                cb_raw,
                cb_obs,
                cb_norm,
                best_bk_z,
                has_bk_z,
                n_act_bk,
                has_bk,
                bk_reserve,
                act_c3_mm,
                has_c3_mm,
            )

        if use_live and len(self.pert_surfaces.keys) > 0:
            ps_lo, ps_hi = self.pert_surfaces.range_lookup(pkeys)
            role_map = self._pert_aid_to_role
            for i in range(b):
                if not valid_pair[i]:
                    continue
                if drop_all_pert_mask is not None and drop_all_pert_mask[i]:
                    continue
                m_aset = masked_pert_assays[i] if masked_pert_assays is not None else None
                fl = bool(flipped[i])
                slot_p = 0
                nat_pa_sum = np.zeros(D_GENE_DIR_PERT, dtype=np.float64)
                nat_pa_cnt = np.zeros(D_GENE_DIR_PERT, dtype=np.int32)
                nat_pb_sum = np.zeros(D_GENE_DIR_PERT, dtype=np.float64)
                nat_pb_cnt = np.zeros(D_GENE_DIR_PERT, dtype=np.int32)
                ort_pa_sum = np.zeros(D_GENE_DIR_PERT, dtype=np.float64)
                ort_pa_cnt = np.zeros(D_GENE_DIR_PERT, dtype=np.int32)
                ort_pb_sum = np.zeros(D_GENE_DIR_PERT, dtype=np.float64)
                ort_pb_cnt = np.zeros(D_GENE_DIR_PERT, dtype=np.int32)

                for r in range(int(ps_lo[i]), int(ps_hi[i])):
                    if slot_p >= MAX_PERT_TOKENS:
                        break
                    aid = int(self.pert_surfaces.sub_id[r])
                    if m_aset is not None and aid in m_aset:
                        continue
                    if pert_dropout > 0.0 and rng is not None and rng.random() < pert_dropout:
                        continue
                    rv = self.pert_surfaces.vals[r].astype(np.float32)
                    ro = _unpack_bits_u32(self.pert_surfaces.obs_bits[r], D_PERT)
                    is_ort = bool(ro[14] and rv[14] > 0.5)
                    pv = pert_val[i, slot_p]
                    po = pert_obs[i, slot_p]
                    pv[0], po[0] = rv[0], ro[0]
                    pv[1], po[1] = rv[1], ro[1]
                    for k_p, (ca, cb) in enumerate(PERT_TIED_PAIRS):
                        if ro[ca] and ro[cb]:
                            pv[2 + 2 * k_p] = max(rv[ca], rv[cb])
                            pv[3 + 2 * k_p] = min(rv[ca], rv[cb])
                            po[2 + 2 * k_p] = po[3 + 2 * k_p] = True
                        elif ro[ca] or ro[cb]:
                            v_one = rv[ca] if ro[ca] else rv[cb]
                            pv[2 + 2 * k_p] = pv[3 + 2 * k_p] = v_one
                            po[2 + 2 * k_p] = po[3 + 2 * k_p] = True
                        ia_c, ib_c = (cb, ca) if fl else (ca, cb)
                        if ro[ia_c]:
                            if is_ort:
                                ort_pa_sum[k_p] += float(rv[ia_c])
                                ort_pa_cnt[k_p] += 1
                            else:
                                nat_pa_sum[k_p] += float(rv[ia_c])
                                nat_pa_cnt[k_p] += 1
                        if ro[ib_c]:
                            if is_ort:
                                ort_pb_sum[k_p] += float(rv[ib_c])
                                ort_pb_cnt[k_p] += 1
                            else:
                                nat_pb_sum[k_p] += float(rv[ib_c])
                                nat_pb_cnt[k_p] += 1
                    has_signal = bool(po[:D_PERT_RAW].any())
                    if has_signal:
                        pv[14], po[14] = (1.0 if is_ort else 0.0), True
                        pv[15], po[15] = (rv[15] if ro[15] else 0.0), bool(ro[15])
                        pert_valid[i, slot_p] = True
                        pert_aid[i, slot_p] = aid
                        pert_role[i, slot_p] = role_map.get(aid, PERT_ROLE_CHEMGEN_PROFILE)
                        slot_p += 1
                    else:
                        pv[:] = 0.0
                        po[:] = False

                # Prefer native directed cliffs/recoil; fall back to ortholog-projected when native is absent
                for k_p in range(D_GENE_DIR_PERT):
                    if nat_pa_cnt[k_p] > 0:
                        gene_a_val[i, pert_off + k_p] = nat_pa_sum[k_p] / nat_pa_cnt[k_p]
                        gene_a_obs[i, pert_off + k_p] = True
                    elif ort_pa_cnt[k_p] > 0:
                        gene_a_val[i, pert_off + k_p] = ort_pa_sum[k_p] / ort_pa_cnt[k_p]
                        gene_a_obs[i, pert_off + k_p] = True
                    if nat_pb_cnt[k_p] > 0:
                        gene_b_val[i, pert_off + k_p] = nat_pb_sum[k_p] / nat_pb_cnt[k_p]
                        gene_b_obs[i, pert_off + k_p] = True
                    elif ort_pb_cnt[k_p] > 0:
                        gene_b_val[i, pert_off + k_p] = ort_pb_sum[k_p] / ort_pb_cnt[k_p]
                        gene_b_obs[i, pert_off + k_p] = True

        pocket_val *= pocket_obs
        swap_val *= swap_obs
        het_val *= het_obs
        asm_val *= asm_obs
        cpx_val *= cpx_obs
        rte_val *= rte_obs
        plm_val *= plm_obs
        # Explicitly zero invalid biophysical tensors so no masked feature leaks
        pocket_val *= pocket_valid[:, None]
        pocket_obs &= pocket_valid[:, None]
        swap_val *= swap_valid[:, None]
        swap_obs &= swap_valid[:, None]
        het_val *= het_valid[:, None]
        het_obs &= het_valid[:, None]
        asm_val *= asm_valid[:, None]
        asm_obs &= asm_valid[:, None]
        cpx_val *= cpx_valid[:, None]
        cpx_obs &= cpx_valid[:, None]
        rte_val *= rte_valid[:, None]
        rte_obs &= rte_valid[:, None]
        plm_val *= plm_valid[:, None]
        plm_obs &= plm_valid[:, None]

        batch = {
            "gene_a_val": torch.from_numpy(gene_a_val),
            "gene_a_obs": torch.from_numpy(gene_a_obs),
            "gene_b_val": torch.from_numpy(gene_b_val),
            "gene_b_obs": torch.from_numpy(gene_b_obs),
            "pocket_val": torch.from_numpy(pocket_val),
            "pocket_obs": torch.from_numpy(pocket_obs),
            "pocket_valid": torch.from_numpy(pocket_valid),
            "swap_val": torch.from_numpy(swap_val),
            "swap_obs": torch.from_numpy(swap_obs),
            "swap_valid": torch.from_numpy(swap_valid),
            "heteromer_val": torch.from_numpy(het_val),
            "heteromer_obs": torch.from_numpy(het_obs),
            "heteromer_valid": torch.from_numpy(het_valid),
            "assembly_val": torch.from_numpy(asm_val),
            "assembly_obs": torch.from_numpy(asm_obs),
            "assembly_valid": torch.from_numpy(asm_valid),
            "complex_val": torch.from_numpy(cpx_val),
            "complex_obs": torch.from_numpy(cpx_obs),
            "complex_valid": torch.from_numpy(cpx_valid),
            "route_val": torch.from_numpy(rte_val),
            "route_obs": torch.from_numpy(rte_obs),
            "route_valid": torch.from_numpy(rte_valid),
            "plm_geom_val": torch.from_numpy(plm_val),
            "plm_geom_obs": torch.from_numpy(plm_obs),
            "plm_geom_valid": torch.from_numpy(plm_valid),
            "evo_val": torch.from_numpy(evo_val),
            "evo_obs": torch.from_numpy(evo_obs),
            "evo_valid": torch.from_numpy(evo_valid),
            "evo_kind": torch.from_numpy(evo_kind),
            "evo_sid": torch.from_numpy(evo_sid),
            "evo_ts": torch.from_numpy(evo_ts),
            "backup_val": torch.from_numpy(backup_val),
            "backup_obs": torch.from_numpy(backup_obs),
            "backup_valid": torch.from_numpy(backup_valid),
            "pert_val": torch.from_numpy(pert_val),
            "pert_obs": torch.from_numpy(pert_obs),
            "pert_valid": torch.from_numpy(pert_valid),
            "pert_aid": torch.from_numpy(pert_aid),
            "pert_role": torch.from_numpy(pert_role),
            "ctx_val": torch.from_numpy(ctx_val),
            "ctx_obs": torch.from_numpy(ctx_obs),
            "ctx_valid": torch.from_numpy(ctx_valid),
            "ctx_lineage_id": torch.from_numpy(lin_id.astype(np.int64)),
            "ctx_mech_id": torch.from_numpy(m_id.astype(np.int64)),
            "is_human_exact_ctx": torch.from_numpy(is_human_exact_ctx),
            "sp_id": torch.from_numpy(sp_ids.astype(np.int64)),
        }
        return batch

    def assemble_batch(
        self,
        sp_ids: np.ndarray,
        gids_a: np.ndarray,
        gids_b: np.ndarray,
        *,
        contexts: list[str | None] | np.ndarray | None = None,
        ctx_indices: np.ndarray | None = None,
        lineage_ids: np.ndarray | None = None,
        exact_ctx_flags: np.ndarray | None = None,
        mech_ids: np.ndarray | None = None,
        doses: np.ndarray | None = None,
        regime: str = "full",
        masked_evo_sources: list[set[int]] | None = None,
        masked_pert_assays: list[set[int]] | None = None,
        drop_biophys_idx: np.ndarray | None = None,
        drop_biophys_mask: np.ndarray | None = None,
        drop_all_backups_mask: np.ndarray | None = None,
        drop_all_pert_mask: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        evo_dropout: float = 0.0,
        pert_dropout: float = 0.0,
        backup_dropout: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        return self._assemble_internal(
            sp_ids,
            gids_a,
            gids_b,
            contexts=contexts,
            ctx_indices=ctx_indices,
            lineage_ids=lineage_ids,
            exact_ctx_flags=exact_ctx_flags,
            mech_ids=mech_ids,
            doses=doses,
            regime=regime,
            masked_evo_sources=masked_evo_sources,
            masked_pert_assays=masked_pert_assays,
            drop_biophys_idx=drop_biophys_idx,
            drop_biophys_mask=drop_biophys_mask,
            drop_all_backups_mask=drop_all_backups_mask,
            drop_all_pert_mask=drop_all_pert_mask,
            rng=rng,
            evo_dropout=evo_dropout,
            pert_dropout=pert_dropout,
            backup_dropout=backup_dropout,
        )

    # ------------------------------------------------------------------
    # Principia-Evo Grouped-Cohort / Cross-Timescale / Physics-Only Sampler
    # ------------------------------------------------------------------

    def get_evo_pool(
        self, splits: tuple[str, ...] = ("train",), *, min_evo_tokens: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        allow = np.zeros(len(self.pu_keys), dtype=bool)
        for sp_s in splits:
            allow |= self.pu_split_id == SPLIT_TO_ID[sp_s]
        mask = allow & (self.pu_evo_count >= min_evo_tokens)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise RuntimeError(f"No pairs with >= {min_evo_tokens} evo tokens in splits={splits}")

        sp_sub = self.pu_sp_id[idx]
        w = np.ones(idx.size, dtype=np.float64)
        for sp_i in np.unique(sp_sub):
            m = sp_sub == sp_i
            cnt = int(m.sum())
            w[m] = 1.0 / math.pow(max(cnt, 100), 0.75)
        w *= np.where(self.pu_evo_count[idx] >= 2, 2.0, 1.0)
        w *= np.where(self.pu_is_paralog[idx], 2.5, 1.0)
        probs = w / w.sum()
        cdf = np.cumsum(probs, dtype=np.float64)
        cdf[-1] = 1.0
        return idx.astype(np.int64), cdf

    @staticmethod
    def _lookup_scalar_arr(store: PairFeatureStore, y_arr: np.ndarray, obs_arr: np.ndarray, pkeys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = len(pkeys)
        if len(store.keys) == 0 or b == 0:
            return np.zeros(b, dtype=np.float32), np.zeros(b, dtype=bool)
        idx = np.searchsorted(store.keys, pkeys)
        safe = np.minimum(idx, len(store.keys) - 1)
        found = (idx < len(store.keys)) & (store.keys[safe] == pkeys)
        obs = found & obs_arr[safe]
        vals = np.where(obs, y_arr[safe].astype(np.float32), 0.0)
        return vals, obs

    def sample_evo_batch(
        self,
        pool_idx: np.ndarray,
        pool_cdf: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
        *,
        biophys_mask_prob: float = 0.25,
        all_evo_mask_prob: float = 0.18,
        cross_timescale_prob: float = 0.50,
    ) -> dict[str, torch.Tensor]:
        """Sample a strictly evolutionary `Principia-Evo` batch for `eta_evo_head` (0 pert, 0 SL).

        Masking modes per pair:
        1. All-Evo physics-only (18% when pair has evo targets & biophysical/route tokens): masks ALL evo
           tokens so `eta_evo` must be inferred purely from `Calyx` 3D biophysics, route, & PLM geometry.
        2. Cross-timescale block masking (50% of remaining multi-timescale pairs): masks an entire
           timescale block (ALL Pagel OR ALL Omega OR ALL Rasch).
        3. Cohort-family grouped masking: masks ALL twin views of each selected cohort family.
           Cis (`synteny != 0`) and popgen (`kg_human_*`, `peter2018_scer_*`, `jeffares2015_spom_*`) Rasch
           rows are excluded from signed `eta_evo` thermometer loss (`evo_tgt_is_clade=False`) while still
           receiving `aux_evo` masked vector reconstruction loss!
        """
        pos = np.searchsorted(pool_cdf, rng.random(batch_size), side="right")
        chosen = pool_idx[np.minimum(pos, len(pool_idx) - 1)]
        sp_ids = self.pu_sp_id[chosen]
        ga = self.pu_ga[chosen].copy()
        gb = self.pu_gb[chosen].copy()
        sw = rng.random(batch_size) < 0.5
        ga_in = np.where(sw, gb, ga)
        gb_in = np.where(sw, ga, gb)
        pkeys = self.pu_keys[chosen]

        p_lo, p_hi = self.pagel_store.range_lookup(pkeys)
        o_lo, o_hi = self.omega_store.range_lookup(pkeys)
        r_lo, r_hi = self.rasch_store.range_lookup(pkeys)

        masked_sets: list[set[int]] = []
        tgt_b: list[int] = []
        tgt_sid: list[int] = []
        tgt_ts: list[int] = []
        tgt_y: list[float] = []
        tgt_w: list[float] = []
        tgt_is_clade: list[bool] = []
        tgt_has_vec: list[bool] = []
        tgt_vec: list[np.ndarray] = []
        tgt_obs: list[np.ndarray] = []

        for i in range(batch_size):
            all_sids_by_fam: dict[str, set[int]] = {}
            all_sids_by_kind: dict[int, set[int]] = {}
            all_sids: set[int] = set()
            evo_cands: list[tuple[int, int, str, int, float, float, bool, np.ndarray, np.ndarray]] = []

            for r in range(int(p_lo[i]), int(p_hi[i])):
                sid = int(self.pagel_store.sub_id[r])
                fam = self._evo_sid_to_family.get(sid, f"sid:{sid}")
                all_sids.add(sid)
                all_sids_by_fam.setdefault(fam, set()).add(sid)
                all_sids_by_kind.setdefault(EVO_KIND_PAGEL, set()).add(sid)
                rv = self.pagel_store.vals[r].astype(np.float32)
                ro = _unpack_bits_u32(self.pagel_store.obs_bits[r], len(PAGEL_RAW_SPEC))
                vec = np.zeros(D_EVO_MAX, dtype=np.float32)
                vob = np.zeros(D_EVO_MAX, dtype=bool)
                vec[0], vob[0] = rv[0], ro[0]
                vec[1], vob[1] = rv[1], ro[1]
                vec[2], vob[2] = rv[2], ro[2]
                if ro[3] and ro[4]:
                    vec[3], vec[4], vec[5] = min(rv[3], rv[4]), max(rv[3], rv[4]), abs(rv[3] - rv[4])
                    vob[3] = vob[4] = vob[5] = True
                elif ro[3] or ro[4]:
                    val_lr = rv[3] if ro[3] else rv[4]
                    vec[3] = vec[4] = val_lr
                    vob[3] = vob[4] = True
                vec[6], vob[6] = rv[5], ro[5]
                vec[7], vob[7] = rv[6], ro[6]
                vec[8], vob[8] = rv[7], ro[7]
                if ro[8] and ro[9]:
                    vec[9], vob[9] = min(rv[8], rv[9]), True
                elif ro[8] or ro[9]:
                    vec[9], vob[9] = (rv[8] if ro[8] else rv[9]), True
                if ro[10] and ro[11]:
                    vec[10], vob[10] = min(rv[10], rv[11]), True
                elif ro[10] or ro[11]:
                    vec[10], vob[10] = (rv[10] if ro[10] else rv[11]), True
                evo_cands.append((
                    EVO_KIND_PAGEL,
                    sid,
                    fam,
                    int(self.pagel_store.timescale[r]),
                    float(self.pagel_store.y_signed[r]),
                    float(self.pagel_store.y_weight[r]),
                    bool(self.pagel_store.y_obs[r]),
                    vec,
                    vob,
                ))

            for r in range(int(o_lo[i]), int(o_hi[i])):
                sid = int(self.omega_store.sub_id[r])
                fam = self._evo_sid_to_family.get(sid, f"sid:{sid}")
                all_sids.add(sid)
                all_sids_by_fam.setdefault(fam, set()).add(sid)
                all_sids_by_kind.setdefault(EVO_KIND_OMEGA, set()).add(sid)
                rv = self.omega_store.vals[r].astype(np.float32)
                ro = _unpack_bits_u32(self.omega_store.obs_bits[r], len(OMEGA_RAW_SPEC))
                vec = np.zeros(D_EVO_MAX, dtype=np.float32)
                vob = np.zeros(D_EVO_MAX, dtype=bool)
                vec[0], vob[0] = rv[0], ro[0]
                if ro[1] and ro[2]:
                    vec[1], vec[2] = min(rv[1], rv[2]), max(rv[1], rv[2])
                    vob[1] = vob[2] = True
                elif ro[1] or ro[2]:
                    val_d = rv[1] if ro[1] else rv[2]
                    vec[1] = vec[2] = val_d
                    vob[1] = vob[2] = True
                vec[3], vob[3] = rv[3], ro[3]
                vec[4], vob[4] = rv[4], ro[4]
                vec[5], vob[5] = rv[5], ro[5]
                vec[6], vob[6] = rv[6], ro[6]
                vec[7], vob[7] = rv[9], ro[9]
                vec[8], vob[8] = rv[10], ro[10]
                vec[9], vob[9] = rv[11], ro[11]
                vec[10], vob[10] = rv[12], ro[12]
                evo_cands.append((
                    EVO_KIND_OMEGA,
                    sid,
                    fam,
                    int(self.omega_store.timescale[r]),
                    float(self.omega_store.y_signed[r]),
                    float(self.omega_store.y_weight[r]),
                    bool(self.omega_store.y_obs[r]),
                    vec,
                    vob,
                ))

            for r in range(int(r_lo[i]), int(r_hi[i])):
                sid = int(self.rasch_store.sub_id[r])
                fam = self._evo_sid_to_family.get(sid, f"sid:{sid}")
                all_sids.add(sid)
                all_sids_by_fam.setdefault(fam, set()).add(sid)
                all_sids_by_kind.setdefault(EVO_KIND_RASCH, set()).add(sid)
                rv = self.rasch_store.vals[r].astype(np.float32)
                ro = _unpack_bits_u32(self.rasch_store.obs_bits[r], D_RASCH)
                evo_cands.append((
                    EVO_KIND_RASCH,
                    sid,
                    fam,
                    int(self.rasch_store.timescale[r]),
                    float(self.rasch_store.y_signed[r]),
                    float(self.rasch_store.y_weight[r]),
                    bool(self.rasch_store.y_obs[r]),
                    rv,
                    ro,
                ))

            has_clade_evo = any(c[6] for c in evo_cands)
            mset: set[int] = set()
            selected_evo: list[tuple[int, int, str, int, float, float, bool, np.ndarray, np.ndarray]] = []

            if has_clade_evo and self.pu_has_bio[chosen[i]] and rng.random() < all_evo_mask_prob:
                mset.update(all_sids)
                selected_evo = evo_cands
            elif evo_cands:
                cand_kinds = sorted({c[0] for c in evo_cands})
                cand_fams = sorted({c[2] for c in evo_cands})
                if len(cand_kinds) >= 2 and rng.random() < cross_timescale_prob:
                    k_pick = cand_kinds[int(rng.integers(0, len(cand_kinds)))]
                    mset.update(all_sids_by_kind.get(k_pick, set()))
                    selected_evo = [c for c in evo_cands if c[0] == k_pick]
                else:
                    n_f = 1 if len(cand_fams) <= 2 else int(rng.integers(1, min(3, len(cand_fams))))
                    f_picks = {cand_fams[int(j)] for j in rng.choice(len(cand_fams), size=n_f, replace=False)}
                    for fp in f_picks:
                        mset.update(all_sids_by_fam.get(fp, set()))
                    selected_evo = [c for c in evo_cands if c[2] in f_picks]

            if selected_evo:
                fam_cnt: dict[str, int] = {}
                for c in selected_evo:
                    if c[6]:
                        fam_cnt[c[2]] = fam_cnt.get(c[2], 0) + 1
                for _kind, sid, fam, ts, y_v, w_v, is_cl, vec, vob in selected_evo:
                    tgt_b.append(i)
                    tgt_sid.append(sid)
                    tgt_ts.append(ts)
                    tgt_y.append(y_v)
                    tgt_w.append((w_v / float(max(fam_cnt.get(fam, 1), 1))) if is_cl else 0.0)
                    tgt_is_clade.append(is_cl)
                    tgt_has_vec.append(True)
                    tgt_vec.append(vec)
                    tgt_obs.append(vob)

            masked_sets.append(mset)

        bio_full = self.assemble_batch(
            sp_ids,
            ga_in,
            gb_in,
            regime="evo",
            masked_evo_sources=masked_sets,
            rng=rng,
            backup_dropout=0.10,
        )
        bio_tgt_b: list[int] = []
        bio_tgt_fam: list[int] = []
        bio_tgt_val: list[np.ndarray] = []
        bio_tgt_obs: list[np.ndarray] = []
        max_bio_d = max(BIOPHYS_DIMS)

        for i in range(batch_size):
            if rng.random() >= biophys_mask_prob:
                continue
            avail = [k for k, name in enumerate(BIOPHYS_NAMES) if bool(bio_full[f"{name}_valid"][i])]
            if not avail:
                continue
            fam = int(avail[int(rng.integers(0, len(avail)))])
            name = BIOPHYS_NAMES[fam]
            d_f = BIOPHYS_DIMS[fam]
            v_pad = np.zeros(max_bio_d, dtype=np.float32)
            o_pad = np.zeros(max_bio_d, dtype=bool)
            v_pad[:d_f] = bio_full[f"{name}_val"][i].numpy()
            o_pad[:d_f] = bio_full[f"{name}_obs"][i].numpy()
            bio_tgt_b.append(i)
            bio_tgt_fam.append(fam)
            bio_tgt_val.append(v_pad)
            bio_tgt_obs.append(o_pad)
            bio_full[f"{name}_valid"][i] = False
            bio_full[f"{name}_val"][i] = 0.0
            bio_full[f"{name}_obs"][i] = False
            if fam == 0:
                bio_full["gene_a_val"][i, D_GENE_STATIC + 5] = 0.0
                bio_full["gene_a_obs"][i, D_GENE_STATIC + 5] = False
                bio_full["gene_b_val"][i, D_GENE_STATIC + 5] = 0.0
                bio_full["gene_b_obs"][i, D_GENE_STATIC + 5] = False
            elif fam == 1:
                bio_full["gene_a_val"][i, D_GENE_STATIC + 6 : D_GENE_STATIC + 11] = 0.0
                bio_full["gene_a_obs"][i, D_GENE_STATIC + 6 : D_GENE_STATIC + 11] = False
                bio_full["gene_b_val"][i, D_GENE_STATIC + 6 : D_GENE_STATIC + 11] = 0.0
                bio_full["gene_b_obs"][i, D_GENE_STATIC + 6 : D_GENE_STATIC + 11] = False

        if tgt_b:
            bio_full["evo_tgt_b"] = torch.tensor(tgt_b, dtype=torch.long)
            bio_full["evo_tgt_sid"] = torch.tensor(tgt_sid, dtype=torch.long)
            bio_full["evo_tgt_ts"] = torch.tensor(tgt_ts, dtype=torch.long)
            bio_full["evo_tgt_y"] = torch.tensor(tgt_y, dtype=torch.float32)
            bio_full["evo_tgt_w"] = torch.tensor(tgt_w, dtype=torch.float32)
            bio_full["evo_tgt_is_clade"] = torch.tensor(tgt_is_clade, dtype=torch.bool)
            bio_full["evo_tgt_has_vec"] = torch.tensor(tgt_has_vec, dtype=torch.bool)
            bio_full["evo_tgt_vec"] = torch.from_numpy(np.stack(tgt_vec, axis=0))
            bio_full["evo_tgt_obs"] = torch.from_numpy(np.stack(tgt_obs, axis=0))
        else:
            bio_full["evo_tgt_b"] = torch.empty(0, dtype=torch.long)
            bio_full["evo_tgt_sid"] = torch.empty(0, dtype=torch.long)
            bio_full["evo_tgt_ts"] = torch.empty(0, dtype=torch.long)
            bio_full["evo_tgt_y"] = torch.empty(0, dtype=torch.float32)
            bio_full["evo_tgt_w"] = torch.empty(0, dtype=torch.float32)
            bio_full["evo_tgt_is_clade"] = torch.empty(0, dtype=torch.bool)
            bio_full["evo_tgt_has_vec"] = torch.empty(0, dtype=torch.bool)
            bio_full["evo_tgt_vec"] = torch.empty((0, D_EVO_MAX), dtype=torch.float32)
            bio_full["evo_tgt_obs"] = torch.empty((0, D_EVO_MAX), dtype=torch.bool)

        if bio_tgt_b:
            bio_full["bio_tgt_b"] = torch.tensor(bio_tgt_b, dtype=torch.long)
            bio_full["bio_tgt_fam"] = torch.tensor(bio_tgt_fam, dtype=torch.long)
            bio_full["bio_tgt_val"] = torch.from_numpy(np.stack(bio_tgt_val, axis=0))
            bio_full["bio_tgt_obs"] = torch.from_numpy(np.stack(bio_tgt_obs, axis=0))
        else:
            bio_full["bio_tgt_b"] = torch.empty(0, dtype=torch.long)
            bio_full["bio_tgt_fam"] = torch.empty(0, dtype=torch.long)
            bio_full["bio_tgt_val"] = torch.empty((0, max_bio_d), dtype=torch.float32)
            bio_full["bio_tgt_obs"] = torch.empty((0, max_bio_d), dtype=torch.bool)

        return bio_full

    # ------------------------------------------------------------------
    # Principia-Evo Disentangled Route & Heteromer/Complex Sampler (`eta_route` + `eta_het`, 0 pert, 0 SL!)
    # ------------------------------------------------------------------

    def get_route_het_pools(
        self, splits: tuple[str, ...] = ("train",)
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        allow = np.zeros(len(self.pu_keys), dtype=bool)
        for sp_s in splits:
            allow |= self.pu_split_id == SPLIT_TO_ID[sp_s]

        # 1. Route pool (upweight pairs with BOTH Kirchhoff flow & multi-hop AA/RA 3x for dense cross-group masking!)
        r_idx = np.flatnonzero(allow & self.pu_has_route)
        if r_idx.size > 0:
            sp_r = self.pu_sp_id[r_idx]
            wr = np.ones(r_idx.size, dtype=np.float64)
            for sp_i in np.unique(sp_r):
                m = sp_r == sp_i
                wr[m] = 1.0 / math.pow(max(int(m.sum()), 100), 0.75)
            if len(self.route_store.keys) > 0:
                rk = self.pu_keys[r_idx]
                pos_r = np.searchsorted(self.route_store.keys, rk)
                safe_r = np.minimum(pos_r, len(self.route_store.keys) - 1)
                fnd_r = (pos_r < len(self.route_store.keys)) & (self.route_store.keys[safe_r] == rk)
                has_both_rt = fnd_r & self.route_epi_obs[safe_r] & (self.route_aa2_obs[safe_r] | self.route_aa3_obs[safe_r])
                wr *= np.where(has_both_rt, 3.0, 1.0)
            wr *= np.where(self.pu_is_paralog[r_idx] | self.pu_in_ppi[r_idx] | self.pu_in_complex[r_idx], 2.0, 1.0)
            pr = wr / wr.sum()
            r_cdf = np.cumsum(pr, dtype=np.float64)
            r_cdf[-1] = 1.0
        else:
            r_cdf = np.empty(0, dtype=np.float64)

        # 2. Heteromer & co-complex pool: balanced 3-stratum mix (45% 3D heteromers [91% overlap with complex],
        #    25% co-complex without 3D heteromer, 30% non-complex negatives) so `[HETEROMER] <-> [COMPLEX]`
        #    cross-modal supervision AND obligate-vs-non-complex contrast are both crisp!
        h_idx = np.flatnonzero(allow & self.pu_has_het_cpx)
        if h_idx.size > 0:
            sp_h = self.pu_sp_id[h_idx]
            is_3d_het = np.zeros(h_idx.size, dtype=bool)
            if len(self.heteromer_store.keys) > 0:
                hk = self.pu_keys[h_idx]
                pos_h = np.searchsorted(self.heteromer_store.keys, hk)
                safe_h = np.minimum(pos_h, len(self.heteromer_store.keys) - 1)
                is_3d_het = (
                    (pos_h < len(self.heteromer_store.keys))
                    & (self.heteromer_store.keys[safe_h] == hk)
                    & (self.het_margin_obs[safe_h] | self.het_obligate_obs[safe_h])
                )
            in_cpx = self.pu_in_complex[h_idx]
            strata = (
                (is_3d_het, 0.45),
                ((~is_3d_het) & in_cpx, 0.25),
                ((~is_3d_het) & (~in_cpx), 0.30),
            )
            wh = np.zeros(h_idx.size, dtype=np.float64)
            for s_mask, s_share in strata:
                if not s_mask.any():
                    continue
                g_sp = sp_h[s_mask]
                gw = np.ones(int(s_mask.sum()), dtype=np.float64)
                for sp_i in np.unique(g_sp):
                    ms = g_sp == sp_i
                    gw[ms] = 1.0 / math.pow(max(int(ms.sum()), 50), 0.75)
                gw /= gw.sum()
                wh[s_mask] = gw * s_share
            ph = wh / wh.sum()
            h_cdf = np.cumsum(ph, dtype=np.float64)
            h_cdf[-1] = 1.0
        else:
            h_cdf = np.empty(0, dtype=np.float64)

        return r_idx.astype(np.int64), r_cdf, h_idx.astype(np.int64), h_cdf

    def sample_route_het_batch(
        self,
        route_idx: np.ndarray,
        route_cdf: np.ndarray,
        het_idx: np.ndarray,
        het_cdf: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> dict[str, torch.Tensor]:
        """Sample 50% cross-modal masked + 50% denoising-visible batches for `eta_route_head` & `eta_het_head`.

        - Route rows (`0..n_rt-1`):
          - 50% cross-modal masked: drop `[ASSEMBLY, COMPLEX, ROUTE]` AND `plm_geom` cols `16..17`
            (`ppi_emb_cos`, `ppi_transfer_aa2`), predicting route thermometers from `[EVO]`, `[PLM_GEOM 0..15]`,
            `[POCKET]`, `[SWAP]`, `[HETEROMER]`, `[BACKUP]`.
          - 50% denoising-visible: keep `[ROUTE]` and `plm_geom` cols `16..17` visible with `p = 0.25`
            per-feature dropout so `eta_route_head` learns to read visible `[ROUTE]` tokens at inference.
        - Het/Complex rows (`n_rt..B-1`): 50% full `[HETEROMER, ASSEMBLY, COMPLEX]` mask + 50%
          denoising-visible with `p = 0.25` per-feature dropout on `heteromer`/`complex` tokens.
        """
        n_rt = (batch_size // 2) if (len(route_idx) > 0 and len(het_idx) > 0) else (batch_size if len(route_idx) > 0 else 0)
        n_ht = batch_size - n_rt if len(het_idx) > 0 else 0
        chosen_parts = []
        if n_rt > 0:
            pr = np.searchsorted(route_cdf, rng.random(n_rt), side="right")
            chosen_parts.append(route_idx[np.minimum(pr, len(route_idx) - 1)])
        if n_ht > 0:
            ph = np.searchsorted(het_cdf, rng.random(n_ht), side="right")
            chosen_parts.append(het_idx[np.minimum(ph, len(het_idx) - 1)])
        chosen = np.concatenate(chosen_parts)
        b_act = len(chosen)
        sp_ids = self.pu_sp_id[chosen]
        ga = self.pu_ga[chosen].copy()
        gb = self.pu_gb[chosen].copy()
        sw = rng.random(b_act) < 0.5
        ga_in = np.where(sw, gb, ga)
        gb_in = np.where(sw, ga, gb)
        pkeys = self.pu_keys[chosen]

        drop_bio_mask = np.zeros((b_act, len(BIOPHYS_DIMS)), dtype=bool)
        rt_b: list[int] = []
        rt_tid: list[int] = []
        rt_y: list[float] = []
        rt_w: list[float] = []
        ht_b: list[int] = []
        ht_tid: list[int] = []
        ht_y: list[float] = []
        ht_w: list[float] = []

        rt_cross_mask = np.zeros(b_act, dtype=bool)
        ht_cross_mask = np.zeros(b_act, dtype=bool)
        if n_rt > 0:
            pk_rt = pkeys[:n_rt]
            re_y, re_o = self._lookup_scalar_arr(self.route_store, self.route_epi_y, self.route_epi_obs, pk_rt)
            a2_y, a2_o = self._lookup_scalar_arr(self.route_store, self.route_aa2_y, self.route_aa2_obs, pk_rt)
            a3_y, a3_o = self._lookup_scalar_arr(self.route_store, self.route_aa3_y, self.route_aa3_obs, pk_rt)
            pe_y, pe_o = self._lookup_scalar_arr(self.plm_geom_store, self.route_ppi_emb_y, self.route_ppi_emb_obs, pk_rt)
            pt_y, pt_o = self._lookup_scalar_arr(self.plm_geom_store, self.route_ppi_tr_y, self.route_ppi_tr_obs, pk_rt)
            rt_cross_mask[:n_rt] = rng.random(n_rt) < 0.5
            drop_bio_mask[:n_rt, 3:6] = rt_cross_mask[:n_rt, None]  # [ASSEMBLY, COMPLEX, ROUTE] on 50%
            for i in range(n_rt):
                items: list[tuple[int, float]] = []
                if re_o[i]:
                    items.append((0, float(re_y[i])))
                if a2_o[i]:
                    items.append((1, float(a2_y[i])))
                if a3_o[i]:
                    items.append((2, float(a3_y[i])))
                if pe_o[i]:
                    items.append((3, float(pe_y[i])))
                if pt_o[i]:
                    items.append((4, float(pt_y[i])))
                if items:
                    inv_k = 1.0 / float(len(items))
                    for tid, yv in items:
                        rt_b.append(i)
                        rt_tid.append(tid)
                        rt_y.append(yv)
                        rt_w.append(inv_k)

        if n_ht > 0:
            pk_ht = pkeys[n_rt:]
            hm_y, hm_o = self._lookup_scalar_arr(self.heteromer_store, self.het_margin_y, self.het_margin_obs, pk_ht)
            ob_y, ob_o = self._lookup_scalar_arr(self.heteromer_store, self.het_obligate_y, self.het_obligate_obs, pk_ht)
            cj_y, cj_o = self._lookup_scalar_arr(self.complex_store, self.cpx_jaccard_y, self.cpx_jaccard_obs, pk_ht)
            pm_y, pm_o = self._lookup_scalar_arr(self.complex_store, self.cpx_pmi_y, self.cpx_pmi_obs, pk_ht)
            ht_cross_mask[n_rt:] = rng.random(n_ht) < 0.5
            drop_bio_mask[n_rt:, 2:5] = ht_cross_mask[n_rt:, None]  # [HETEROMER, ASSEMBLY, COMPLEX] on 50%
            for k in range(n_ht):
                row_i = n_rt + k
                items = []
                if hm_o[k]:
                    items.append((0, float(hm_y[k])))
                if ob_o[k]:
                    items.append((1, float(ob_y[k])))
                if cj_o[k]:
                    items.append((2, float(cj_y[k])))
                if pm_o[k]:
                    items.append((3, float(pm_y[k])))
                if items:
                    inv_k = 1.0 / float(len(items))
                    for tid, yv in items:
                        ht_b.append(row_i)
                        ht_tid.append(tid)
                        ht_y.append(yv)
                        ht_w.append(inv_k)

        batch = self.assemble_batch(
            sp_ids,
            ga_in,
            gb_in,
            regime="evo",
            drop_biophys_mask=drop_bio_mask,
            rng=rng,
            evo_dropout=0.10,
            backup_dropout=0.10,
        )

        if n_rt > 0:
            cross_rt_idx = torch.from_numpy(np.flatnonzero(rt_cross_mask[:n_rt]))
            vis_rt_idx = torch.from_numpy(np.flatnonzero(~rt_cross_mask[:n_rt]))
            if cross_rt_idx.numel() > 0:
                batch["plm_geom_val"][cross_rt_idx, 16:18] = 0.0
                batch["plm_geom_obs"][cross_rt_idx, 16:18] = False
                batch["plm_geom_valid"][cross_rt_idx] = batch["plm_geom_obs"][cross_rt_idx].any(dim=-1)
            if vis_rt_idx.numel() > 0:
                drop_rt = torch.from_numpy(rng.random((vis_rt_idx.numel(), D_ROUTE)) < 0.25)
                r_obs = batch["route_obs"][vis_rt_idx] & ~drop_rt
                batch["route_obs"][vis_rt_idx] = r_obs
                batch["route_val"][vis_rt_idx] = batch["route_val"][vis_rt_idx] * r_obs
                batch["route_valid"][vis_rt_idx] = r_obs.any(dim=-1)

                drop_p2 = torch.from_numpy(rng.random((vis_rt_idx.numel(), 2)) < 0.25)
                p_obs2 = batch["plm_geom_obs"][vis_rt_idx, 16:18] & ~drop_p2
                batch["plm_geom_obs"][vis_rt_idx, 16:18] = p_obs2
                batch["plm_geom_val"][vis_rt_idx, 16:18] = batch["plm_geom_val"][vis_rt_idx, 16:18] * p_obs2
                batch["plm_geom_valid"][vis_rt_idx] = batch["plm_geom_obs"][vis_rt_idx].any(dim=-1)

        if n_ht > 0:
            vis_ht_idx = torch.from_numpy(np.flatnonzero(~ht_cross_mask[n_rt:]) + n_rt)
            if vis_ht_idx.numel() > 0:
                drop_h = torch.from_numpy(rng.random((vis_ht_idx.numel(), D_HETEROMER)) < 0.25)
                h_obs = batch["heteromer_obs"][vis_ht_idx] & ~drop_h
                batch["heteromer_obs"][vis_ht_idx] = h_obs
                batch["heteromer_val"][vis_ht_idx] = batch["heteromer_val"][vis_ht_idx] * h_obs
                batch["heteromer_valid"][vis_ht_idx] = h_obs.any(dim=-1)

                drop_c = torch.from_numpy(rng.random((vis_ht_idx.numel(), D_COMPLEX)) < 0.25)
                c_obs = batch["complex_obs"][vis_ht_idx] & ~drop_c
                batch["complex_obs"][vis_ht_idx] = c_obs
                batch["complex_val"][vis_ht_idx] = batch["complex_val"][vis_ht_idx] * c_obs
                batch["complex_valid"][vis_ht_idx] = c_obs.any(dim=-1)
        batch["route_tgt_b"] = torch.tensor(rt_b, dtype=torch.long) if rt_b else torch.empty(0, dtype=torch.long)
        batch["route_tgt_tid"] = torch.tensor(rt_tid, dtype=torch.long) if rt_tid else torch.empty(0, dtype=torch.long)
        batch["route_tgt_y"] = torch.tensor(rt_y, dtype=torch.float32) if rt_y else torch.empty(0, dtype=torch.float32)
        batch["route_tgt_w"] = torch.tensor(rt_w, dtype=torch.float32) if rt_w else torch.empty(0, dtype=torch.float32)
        batch["het_tgt_b"] = torch.tensor(ht_b, dtype=torch.long) if ht_b else torch.empty(0, dtype=torch.long)
        batch["het_tgt_tid"] = torch.tensor(ht_tid, dtype=torch.long) if ht_tid else torch.empty(0, dtype=torch.long)
        batch["het_tgt_y"] = torch.tensor(ht_y, dtype=torch.float32) if ht_y else torch.empty(0, dtype=torch.float32)
        batch["het_tgt_w"] = torch.tensor(ht_w, dtype=torch.float32) if ht_w else torch.empty(0, dtype=torch.float32)
        return batch

    # ------------------------------------------------------------------
    # Principia-Evo Cross-Modal Structural Backup Redundancy Sampler (`eta_para_head`, 0 pert, 0 SL!)
    # ------------------------------------------------------------------

    def get_para_struct_pool(
        self, splits: tuple[str, ...] = ("train",)
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pool over unlabeled pairs with structural backup observables (~50% paralog, ~50% non-paralog)."""
        allow = np.zeros(len(self.pu_keys), dtype=bool)
        for sp_s in splits:
            allow |= self.pu_split_id == SPLIT_TO_ID[sp_s]
        mask = allow & self.pu_has_para_struct
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise RuntimeError(f"No pairs with structural backup observables in splits={splits}")

        sp_sub = self.pu_sp_id[idx]
        is_p = self.pu_is_paralog[idx]
        sub_keys = self.pu_keys[idx]

        # Flag pairs with 3D AFDB pocket/swap observations so tid=0/1 get dense cross-modal supervision
        has_3d = np.zeros(idx.size, dtype=bool)
        for store, obs_arr in (
            (self.pocket_store, self.pocket_eq_obs),
            (self.swap_store, self.swap_feas_obs),
        ):
            if len(store.keys) > 0:
                hi = np.searchsorted(store.keys, sub_keys)
                safe = np.minimum(hi, len(store.keys) - 1)
                found = (hi < len(store.keys)) & (store.keys[safe] == sub_keys)
                has_3d |= found & obs_arr[safe]

        w = np.zeros(idx.size, dtype=np.float64)
        for grp_m, grp_share in ((is_p, 0.5), (~is_p, 0.5)):
            if not grp_m.any():
                continue
            g_sp = sp_sub[grp_m]
            gw = np.ones(int(grp_m.sum()), dtype=np.float64)
            for sp_i in np.unique(g_sp):
                ms = g_sp == sp_i
                gw[ms] = 1.0 / math.pow(max(int(ms.sum()), 100), 0.75)
            gw *= np.where(has_3d[grp_m], 4.0, 1.0)
            gw /= gw.sum()
            w[grp_m] = gw * grp_share

        probs = w / w.sum()
        cdf = np.cumsum(probs, dtype=np.float64)
        cdf[-1] = 1.0
        return idx.astype(np.int64), cdf

    def sample_para_struct_batch(
        self,
        pool_idx: np.ndarray,
        pool_cdf: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> dict[str, torch.Tensor]:
        """Sample strictly leak-free cross-modal structural redundancy batch for `eta_para_head` (5 thermos, 0 pert, 0 SL).

        Anti-leakage cross-modal masks per thermometer target:
        - `tid=0` (`pocket_eq`) & `tid=1` (`swap_feas`): mask `[POCKET, SWAP, BACKUP]` + directed
          pocket/swap channels on `[GENE_A/B]`; **`[PLM_GEOM]` stays VISIBLE**.
        - `tid=2` (`esmc_iso`): mask ONLY `esmc_*` cols `0..4` inside `[PLM_GEOM]`;
          `saprot_*`, `hom_*`, `expr_native_corr`, `is_wgd_pair`, `[POCKET]`, `[SWAP]`, `[BACKUP]` stay VISIBLE.
        - `tid=3` (`saprot_iso`): mask ONLY `saprot_*` cols `5..9` inside `[PLM_GEOM]` AND `[POCKET, SWAP]`
          + directed pocket/swap channels; `esmc_*`, `hom_*`, `expr_native_corr`, `is_wgd_pair`, `[BACKUP]` stay VISIBLE.
        - `tid=4` (`hom_iso`): mask ONLY `hom_*` cols `12..14` (`hom_ident, hom_iso_margin, is_wgd_pair`)
          inside `[PLM_GEOM]` AND `[BACKUP]`; `esmc_*`, `saprot_*`, `expr_native_corr`, `[POCKET]`, `[SWAP]` stay VISIBLE.
        """
        pos = np.searchsorted(pool_cdf, rng.random(batch_size), side="right")
        chosen = pool_idx[np.minimum(pos, len(pool_idx) - 1)]
        sp_ids = self.pu_sp_id[chosen]
        ga = self.pu_ga[chosen].copy()
        gb = self.pu_gb[chosen].copy()
        sw = rng.random(batch_size) < 0.5
        ga_in = np.where(sw, gb, ga)
        gb_in = np.where(sw, ga, gb)
        pkeys = self.pu_keys[chosen]

        pk_y, pk_o = self._lookup_scalar_arr(self.pocket_store, self.pocket_eq_y, self.pocket_eq_obs, pkeys)
        sw_y, sw_o = self._lookup_scalar_arr(self.swap_store, self.swap_feas_y, self.swap_feas_obs, pkeys)
        es_y, es_o = self._lookup_scalar_arr(self.plm_geom_store, self.plm_esmc_y, self.plm_esmc_obs, pkeys)
        sa_y, sa_o = self._lookup_scalar_arr(self.plm_geom_store, self.plm_saprot_y, self.plm_saprot_obs, pkeys)
        hm_y, hm_o = self._lookup_scalar_arr(self.plm_geom_store, self.plm_hom_y, self.plm_hom_obs, pkeys)

        drop_bio_mask = np.zeros((batch_size, len(BIOPHYS_DIMS)), dtype=bool)
        drop_bk_mask = np.zeros(batch_size, dtype=bool)
        mask_esmc_cols = np.zeros(batch_size, dtype=bool)
        mask_saprot_cols = np.zeros(batch_size, dtype=bool)
        mask_hom_cols = np.zeros(batch_size, dtype=bool)

        tgt_b: list[int] = []
        tgt_tid: list[int] = []
        tgt_y: list[float] = []
        tgt_w: list[float] = []

        for i in range(batch_size):
            groups: list[tuple[str, list[tuple[int, float]]]] = []
            ps_items: list[tuple[int, float]] = []
            if pk_o[i]:
                ps_items.append((0, float(pk_y[i])))
            if sw_o[i]:
                ps_items.append((1, float(sw_y[i])))
            if ps_items:
                groups.append(("pocket_swap", ps_items))
            if es_o[i]:
                groups.append(("esmc", [(2, float(es_y[i]))]))
            if sa_o[i]:
                groups.append(("saprot", [(3, float(sa_y[i]))]))
            if hm_o[i]:
                groups.append(("hom", [(4, float(hm_y[i]))]))
            if not groups:
                continue

            if len(groups) > 1 and groups[0][0] == "pocket_swap" and rng.random() < 0.40:
                gname, items = groups[0]
            else:
                g_pick = int(rng.integers(0, len(groups)))
                gname, items = groups[g_pick]

            if gname == "pocket_swap":
                drop_bio_mask[i, 0] = True  # [POCKET] (+ directed pocket channel)
                drop_bio_mask[i, 1] = True  # [SWAP] (+ directed swap channels)
                drop_bk_mask[i] = True      # [BACKUP_1..6]
            elif gname == "esmc":
                mask_esmc_cols[i] = True    # ONLY esmc_* cols 0..4 in [PLM_GEOM]
            elif gname == "saprot":
                mask_saprot_cols[i] = True  # saprot_* cols 5..9 in [PLM_GEOM]
                drop_bio_mask[i, 0] = True  # [POCKET] (+ directed pocket channel)
                drop_bio_mask[i, 1] = True  # [SWAP] (+ directed swap channels)
            elif gname == "hom":
                mask_hom_cols[i] = True     # ONLY hom_* cols 12..14 in [PLM_GEOM]
                drop_bk_mask[i] = True      # [BACKUP_1..6]

            inv_k = 1.0 / float(len(items))
            for tid, yv in items:
                tgt_b.append(i)
                tgt_tid.append(tid)
                tgt_y.append(yv)
                tgt_w.append(inv_k)

        batch = self.assemble_batch(
            sp_ids,
            ga_in,
            gb_in,
            regime="evo",
            drop_biophys_mask=drop_bio_mask,
            drop_all_backups_mask=drop_bk_mask,
            rng=rng,
            evo_dropout=0.10,
            backup_dropout=0.10,
        )

        # Apply strict per-column cross-modal masks inside [PLM_GEOM] and refresh plm_geom_valid
        if mask_esmc_cols.any():
            idx_e = torch.from_numpy(np.flatnonzero(mask_esmc_cols))
            batch["plm_geom_val"][idx_e, 0:5] = 0.0
            batch["plm_geom_obs"][idx_e, 0:5] = False
            batch["plm_geom_valid"][idx_e] = batch["plm_geom_obs"][idx_e].any(dim=-1)
        if mask_saprot_cols.any():
            idx_s = torch.from_numpy(np.flatnonzero(mask_saprot_cols))
            batch["plm_geom_val"][idx_s, 5:10] = 0.0
            batch["plm_geom_obs"][idx_s, 5:10] = False
            batch["plm_geom_valid"][idx_s] = batch["plm_geom_obs"][idx_s].any(dim=-1)
        if mask_hom_cols.any():
            idx_h = torch.from_numpy(np.flatnonzero(mask_hom_cols))
            batch["plm_geom_val"][idx_h, 12:15] = 0.0
            batch["plm_geom_obs"][idx_h, 12:15] = False
            batch["plm_geom_valid"][idx_h] = batch["plm_geom_obs"][idx_h].any(dim=-1)

        if tgt_b:
            batch["para_tgt_b"] = torch.tensor(tgt_b, dtype=torch.long)
            batch["para_tgt_tid"] = torch.tensor(tgt_tid, dtype=torch.long)
            batch["para_tgt_y"] = torch.tensor(tgt_y, dtype=torch.float32)
            batch["para_tgt_w"] = torch.tensor(tgt_w, dtype=torch.float32)
        else:
            batch["para_tgt_b"] = torch.empty(0, dtype=torch.long)
            batch["para_tgt_tid"] = torch.empty(0, dtype=torch.long)
            batch["para_tgt_y"] = torch.empty(0, dtype=torch.float32)
            batch["para_tgt_w"] = torch.empty(0, dtype=torch.float32)
        return batch

    # ------------------------------------------------------------------
    # Principia-Base Masked Single-Perturbation Thermometer Sampler (0 SL Labels!)
    # ------------------------------------------------------------------

    def get_base_pert_pool(
        self, splits: tuple[str, ...] = ("train",), *, min_pert_tokens: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        allow = np.zeros(len(self.pu_keys), dtype=bool)
        for sp_s in splits:
            allow |= self.pu_split_id == SPLIT_TO_ID[sp_s]
        mask = allow & (self.pu_pert_count >= min_pert_tokens)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise RuntimeError(f"No pairs with >= {min_pert_tokens} pert tokens in splits={splits}")
        sp_sub = self.pu_sp_id[idx]
        w = np.ones(idx.size, dtype=np.float64)
        for sp_i in np.unique(sp_sub):
            m = sp_sub == sp_i
            cnt = int(m.sum())
            w[m] = 1.0 / math.pow(max(cnt, 100), 0.75)
        w *= np.where(self.pu_is_paralog[idx] | self.pu_in_ppi[idx] | self.pu_in_complex[idx], 2.5, 1.0)
        probs = w / w.sum()
        cdf = np.cumsum(probs, dtype=np.float64)
        cdf[-1] = 1.0
        return idx.astype(np.int64), cdf

    def sample_base_pert_batch(
        self,
        pool_idx: np.ndarray,
        pool_cdf: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
        *,
        all_pert_mask_prob: float = 0.20,
        target_group_mask_prob: float = 0.45,
    ) -> dict[str, torch.Tensor]:
        """Sample masked single-perturbation assay thermometers for `eta_base` (0 combinatorial SL labels!).

        Per row masking regime: 20% all-pert masked (pure cross-modal imputation), 45% chosen assay-group
        masked (cross-assay / cross-species transfer with native AND ortholog-projected group assays hidden),
        and 35% denoising-visible (chosen groups stay visible with `p = 0.30` random feature dropout).
        Ortholog-projected rows (`is_ort`) are strictly input tokens and are NEVER supervision targets.
        """
        pos = np.searchsorted(pool_cdf, rng.random(batch_size), side="right")
        chosen = pool_idx[np.minimum(pos, len(pool_idx) - 1)]
        sp_ids = self.pu_sp_id[chosen]
        ga = self.pu_ga[chosen].copy()
        gb = self.pu_gb[chosen].copy()
        sw = rng.random(batch_size) < 0.5
        ga_in = np.where(sw, gb, ga)
        gb_in = np.where(sw, ga, gb)
        pkeys = self.pu_keys[chosen]

        ps_lo, ps_hi = self.pert_surfaces.range_lookup(pkeys)
        masked_perts: list[set[int]] = []
        drop_all_pert = np.zeros(batch_size, dtype=bool)
        denoise_vis = np.zeros(batch_size, dtype=bool)
        tgt_b: list[int] = []
        tgt_hid: list[int] = []
        tgt_tid: list[int] = []
        tgt_y: list[float] = []
        tgt_w: list[float] = []

        src_map = self._pert_source_aid_to_thermos
        grp_mask = self._pert_thermo_group_mask_aids
        t_stats = self.state.thermo_stats

        for i in range(batch_size):
            # group_name -> head_id -> list[(tid, y_std, base_weight)]
            by_group: dict[str, dict[int, list[tuple[int, float, float]]]] = {}
            seen_tid: set[int] = set()
            for r in range(int(ps_lo[i]), int(ps_hi[i])):
                aid = int(self.pert_surfaces.sub_id[r])
                specs = src_map.get(aid)
                if not specs:
                    continue
                rv = self.pert_surfaces.vals[r].astype(np.float32)
                bits_r = int(self.pert_surfaces.obs_bits[r])
                is_ort = bool(((bits_r >> 14) & 1) and rv[14] > 0.5)
                if is_ort:
                    continue
                for tid, hid, tname, gname, mode, ca, cb, w_t in specs:
                    if tid in seen_tid:
                        continue
                    oa = bool((bits_r >> ca) & 1)
                    if mode == "scalar":
                        if not oa:
                            continue
                        raw_t = float(rv[ca])
                    else:
                        ob = bool((bits_r >> cb) & 1)
                        if not (oa or ob):
                            continue
                        raw_t = max(float(rv[ca]), float(rv[cb])) if (oa and ob) else (float(rv[ca]) if oa else float(rv[cb]))
                    c_tr, s_tr = t_stats.get(tname, (0.0, 1.0))
                    y_std = float(np.clip((raw_t - c_tr) / max(s_tr, 1e-4), -5.0, 5.0))
                    by_group.setdefault(gname, {}).setdefault(hid, []).append((tid, y_std, w_t))
                    seen_tid.add(tid)

            mset: set[int] = set()
            if by_group:
                gnames = sorted(by_group.keys())
                u_mask = float(rng.random())
                if u_mask < all_pert_mask_prob:
                    drop_all_pert[i] = True
                    chosen_groups = gnames
                else:
                    n_g = 1 if len(gnames) <= 2 else int(rng.integers(1, min(3, len(gnames))))
                    chosen_groups = [gnames[int(j)] for j in rng.choice(len(gnames), size=n_g, replace=False)]
                    if u_mask < all_pert_mask_prob + target_group_mask_prob:
                        for g in chosen_groups:
                            mset.update(grp_mask.get(g, set()))
                    else:
                        denoise_vis[i] = True
                for g in chosen_groups:
                    # Normalize per (group, head_id) so cliff, coess, & recoil heads each get balanced weight!
                    for hid, items in by_group[g].items():
                        inv_n = 1.0 / float(len(items))
                        for tid, y_std, bw in items:
                            tgt_b.append(i)
                            tgt_hid.append(hid)
                            tgt_tid.append(tid)
                            tgt_y.append(y_std)
                            tgt_w.append(bw * inv_n)
            masked_perts.append(mset)

        doses = np.array([0.0 if int(s) in (0, 1, 2) else 0.2 for s in sp_ids], dtype=np.float32)
        mechs = np.where(doses <= 0.05, MECH_KO_ID, MECH_KD_ID).astype(np.int64)
        # Keep pan-cell-line perturbation heads strictly pan-clean (paired with `mask_live_cell=True` in encode)
        batch = self.assemble_batch(
            sp_ids,
            ga_in,
            gb_in,
            contexts=["__pan__"] * batch_size,
            mech_ids=mechs,
            doses=doses,
            regime="base",
            masked_pert_assays=masked_perts,
            drop_all_pert_mask=drop_all_pert,
            rng=rng,
            evo_dropout=0.10,
            backup_dropout=0.10,
        )
        den_idx = torch.from_numpy(np.flatnonzero(denoise_vis))
        if den_idx.numel() > 0:
            # Drop ONLY signal columns `:D_PERT_RAW` (0..13), keeping metadata cols 14..15 (`is_ortholog_proj`,
            # `n_ortho_pairs`) intact so ortholog tokens are never disguised as native tokens!
            drop_p = torch.from_numpy(
                rng.random((den_idx.numel(), batch["pert_obs"].shape[1], D_PERT_RAW)) < 0.30
            )
            p_obs_raw = batch["pert_obs"][den_idx, :, :D_PERT_RAW] & ~drop_p
            tok_alive = p_obs_raw.any(dim=-1)
            batch["pert_obs"][den_idx, :, :D_PERT_RAW] = p_obs_raw
            batch["pert_val"][den_idx, :, :D_PERT_RAW] = batch["pert_val"][den_idx, :, :D_PERT_RAW] * p_obs_raw
            batch["pert_obs"][den_idx, :, D_PERT_RAW:] = (
                batch["pert_obs"][den_idx, :, D_PERT_RAW:] & tok_alive.unsqueeze(-1)
            )
            batch["pert_val"][den_idx, :, D_PERT_RAW:] = (
                batch["pert_val"][den_idx, :, D_PERT_RAW:] * tok_alive.unsqueeze(-1)
            )
            batch["pert_valid"][den_idx] = tok_alive
        if tgt_b:
            batch["pert_tgt_b"] = torch.tensor(tgt_b, dtype=torch.long)
            batch["pert_tgt_hid"] = torch.tensor(tgt_hid, dtype=torch.long)
            batch["pert_tgt_tid"] = torch.tensor(tgt_tid, dtype=torch.long)
            batch["pert_tgt_y"] = torch.tensor(tgt_y, dtype=torch.float32)
            batch["pert_tgt_w"] = torch.tensor(tgt_w, dtype=torch.float32)
        else:
            batch["pert_tgt_b"] = torch.empty(0, dtype=torch.long)
            batch["pert_tgt_hid"] = torch.empty(0, dtype=torch.long)
            batch["pert_tgt_tid"] = torch.empty(0, dtype=torch.long)
            batch["pert_tgt_y"] = torch.empty(0, dtype=torch.float32)
            batch["pert_tgt_w"] = torch.empty(0, dtype=torch.float32)
        return batch

    # ------------------------------------------------------------------
    # Lazy Disk-Cached Single-Gene Perturbation & Recoil Index
    # ------------------------------------------------------------------

    def _base_pert_cache_fp(self, splits_key: tuple[str, ...]) -> str:
        rel = [
            (p.name, int(p.stat().st_size), int(p.stat().st_mtime_ns))
            for fn in ("pert_single.parquet", "pert_single_recoil.parquet", "cell_states.parquet", "pair_universe.parquet", "genes.parquet")
            if (p := self.corpus_dir / fn).exists()
        ]
        payload = {
            "ver": CACHE_VERSION,
            "splits": list(splits_key),
            "files": rel,
            "pert_vocab": self.state.pert_assay_to_id,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def ensure_base_pert_loaded(self, splits: tuple[str, ...] = ("train",)) -> BasePertIndex:
        splits_key = tuple(sorted(splits))
        if self._base_pert is not None and self._base_pert.splits == splits_key:
            return self._base_pert
        if not self.load_cell_pert:
            raise RuntimeError("FlatCorpus was initialized with load_cell_pert=False; cannot train Principia-Base")

        bp_fp = self._base_pert_cache_fp(splits_key)
        bp_cache = self.corpus_dir / "_index_cache" / f"base_pert_{CACHE_VERSION}_{bp_fp[:16]}.pkl"
        if self.use_cache and bp_cache.exists():
            try:
                with open(bp_cache, "rb") as fh:
                    cached = pickle.load(fh)
                if isinstance(cached, BasePertIndex) and cached.splits == splits_key:
                    self._base_pert = cached
                    return cached
            except Exception as exc:
                logger.warning(f"BasePertIndex cache load failed ({exc}); rebuilding")

        allow_g = np.zeros(self.n_genes, dtype=bool)
        for s in splits_key:
            allow_g |= self.gene_split_id == SPLIT_TO_ID[s]
        allow_p = np.zeros(len(self.pu_keys), dtype=bool)
        for s in splits_key:
            allow_p |= self.pu_split_id == SPLIT_TO_ID[s]

        # 1. Human single-gene viability matrices overlapping `cell_states`
        h_sp = SPECIES_TO_ID["human"]
        h_scs = self.cell_states[h_sp]
        h_train_gids = np.flatnonzero(allow_g & (self.gene_sp_id == h_sp)).astype(np.int32)
        h_gid_to_col = {int(g): i for i, g in enumerate(h_train_gids)}
        n_hg = len(h_train_gids)

        h_gene_pl = pl.DataFrame(
            {
                "gene_id": [self.gene_id_str[int(g)] for g in h_train_gids],
                "_col": np.arange(n_hg, dtype=np.int32),
            }
        )
        ps_lf = pl.scan_parquet(self.corpus_dir / "pert_single.parquet")
        all_ps_assays = sorted(
            {str(a) for a in ps_lf.select("assay_id").unique().collect()["assay_id"].to_list() if a is not None}
        )
        self._assert_clean_source_names("pert_single.parquet", all_ps_assays, FORBIDDEN_EVO_PERT_PATTERNS)
        h_assays_out: list[HumanViabAssay] = []

        h_meta = (
            ps_lf.filter(pl.col("species") == "human")
            .select(["assay_id", "mechanism"])
            .unique()
            .collect()
            .sort("assay_id")
        )
        for assay_id, mech in h_meta.iter_rows():
            aid_s = str(assay_id)
            mech_s = str(mech)
            dose = 0.0 if mech_s == "KO" else 0.2
            sub = (
                ps_lf.filter((pl.col("species") == "human") & (pl.col("assay_id") == aid_s))
                .join(h_gene_pl.lazy(), on="gene_id", how="inner")
                .select(["context_id", "_col", "viab_cis_resid_z", "viab_z"])
                .collect()
            )
            valid_ctxs = sorted(
                {str(c) for c in sub["context_id"].unique().to_list() if str(c) in h_scs.ctx_to_idx}
            )
            if len(valid_ctxs) < 10:
                continue
            c2r = {c: i for i, c in enumerate(valid_ctxs)}
            n_c = len(valid_ctxs)
            ctx_cell_idx = np.array([h_scs.ctx_to_idx[c] for c in valid_ctxs], dtype=np.int32)
            ctx_lin = h_scs.ctx_lineage_id[ctx_cell_idx].astype(np.int32)

            sub_m = sub.with_columns(
                pl.col("context_id").replace_strict(c2r, default=-1).cast(pl.Int32).alias("_r"),
                pl.coalesce(["viab_cis_resid_z", "viab_z"]).alias("_v"),
            ).filter((pl.col("_r") >= 0) & pl.col("_v").is_not_null() & pl.col("_v").is_finite())
            rr = sub_m["_r"].to_numpy().astype(np.int32)
            cc = sub_m["_col"].to_numpy().astype(np.int32)
            vv = np.clip(sub_m["_v"].to_numpy().astype(np.float32), -6.0, 6.0)

            mat_f = np.zeros((n_c, n_hg), dtype=np.float32)
            obs = np.zeros((n_c, n_hg), dtype=bool)
            mat_f[rr, cc] = vv
            obs[rr, cc] = True

            lg_train = h_train_gids - h_scs.gid_offset
            cs_sub_vals = h_scs.vals_raw[ctx_cell_idx][:, lg_train]
            cs_sub_bits = h_scs.obs_bits[ctx_cell_idx][:, lg_train]
            mrna_raw_m = cs_sub_vals[:, :, 0].astype(np.float64)
            mrna_raw_o = ((cs_sub_bits >> np.uint16(0)) & np.uint16(1)) != 0
            cn_raw_m = cs_sub_vals[:, :, 5].astype(np.float64)  # log1p(cn_raw) in cell_states
            cn_raw_o = ((cs_sub_bits >> np.uint16(5)) & np.uint16(1)) != 0
            cn_lin_m = np.expm1(np.maximum(cn_raw_m, 0.0))

            # Exact per-gene FWL within-lineage OLS cis-residualization:
            # absorbs gene mean + lineage means + cis mrna_raw + cis cn_raw (log1p & raw) using ONLY
            # basal cell_states & this assay's single-gene viability (0 SL labels!).
            # Preserves 100% of trans partner-gene dependencies E_A(c) -> V(B | c)!
            resid = np.zeros((n_c, n_hg), dtype=np.float64)
            obs_clean = np.zeros((n_c, n_hg), dtype=bool)
            for g in range(n_hg):
                m_g = obs[:, g]
                k_g = int(m_g.sum())
                if k_g < 5:
                    continue
                y = mat_f[m_g, g].astype(np.float64)
                lin_g = ctx_lin[m_g]

                # Build 3 cis covariates (mean-imputed on missing rows so zero-variance cols stay safe)
                xm = mrna_raw_m[m_g, g]
                om = mrna_raw_o[m_g, g]
                xm_imp = np.where(om, xm, float(xm[om].mean())) if om.any() else np.zeros(k_g, dtype=np.float64)

                xc = cn_raw_m[m_g, g]
                oc = cn_raw_o[m_g, g]
                xc_imp = np.where(oc, xc, float(xc[oc].mean())) if oc.any() else np.zeros(k_g, dtype=np.float64)

                xcl = cn_lin_m[m_g, g]
                xcl_imp = np.where(oc, xcl, float(xcl[oc].mean())) if oc.any() else np.zeros(k_g, dtype=np.float64)

                # Step 1: Absorb lineage means (pooling singleton lineages with <2 rows into bucket -1)
                uniq_l, inv_l, cnt_l = np.unique(lin_g, return_inverse=True, return_counts=True)
                big_l = cnt_l >= 2
                if big_l.any():
                    # Map singletons to a single extra bucket so all rows stay active and global mean == 0
                    n_big = int(big_l.sum())
                    b_id = np.full(len(uniq_l), n_big, dtype=np.int32)
                    b_id[big_l] = np.arange(n_big, dtype=np.int32)
                    grp_l = b_id[inv_l]
                    n_b = n_big + (1 if (~big_l).any() else 0)
                    b_cnt = np.bincount(grp_l, minlength=n_b).astype(np.float64)
                    b_cnt_safe = np.maximum(b_cnt, 1.0)
                    y_t = y - (np.bincount(grp_l, weights=y, minlength=n_b) / b_cnt_safe)[grp_l]
                    xm_t = xm_imp - (np.bincount(grp_l, weights=xm_imp, minlength=n_b) / b_cnt_safe)[grp_l]
                    xc_t = xc_imp - (np.bincount(grp_l, weights=xc_imp, minlength=n_b) / b_cnt_safe)[grp_l]
                    xcl_t = xcl_imp - (np.bincount(grp_l, weights=xcl_imp, minlength=n_b) / b_cnt_safe)[grp_l]
                else:
                    y_t = y - y.mean()
                    xm_t = xm_imp - xm_imp.mean()
                    xc_t = xc_imp - xc_imp.mean()
                    xcl_t = xcl_imp - xcl_imp.mean()

                # Step 2: 3x3 ridge-stabilized FWL OLS on within-lineage demeaned [mrna_raw, log1p(cn_raw), cn_raw]
                X = np.stack([xm_t, xc_t, xcl_t], axis=1)
                col_sd = X.std(axis=0)
                active_c = col_sd > 1e-6
                if active_c.any():
                    Xa = X[:, active_c] / col_sd[active_c]
                    xtx = Xa.T @ Xa + 1e-6 * np.eye(Xa.shape[1], dtype=np.float64)
                    beta = np.linalg.solve(xtx, Xa.T @ y_t)
                    r_g = y_t - Xa @ beta
                else:
                    r_g = y_t
                r_g = r_g - r_g.mean()
                resid[m_g, g] = r_g
                obs_clean[m_g, g] = True

            obs = obs_clean
            obs_vals = resid[obs]
            res_std = float(np.std(obs_vals, dtype=np.float64)) if obs_vals.size > 10 else 1.0
            if res_std < 1e-4:
                res_std = 1.0
            mat = np.where(obs, resid / res_std, 0.0).astype(np.float32)

            mrna_lz = cs_sub_vals[:, :, 2].astype(np.float32)
            mrna_lz_obs = ((cs_sub_bits >> np.uint16(2)) & np.uint16(1)) != 0
            inact_v = cs_sub_vals[:, :, 7].astype(np.float32)
            inact_obs = ((cs_sub_bits >> np.uint16(7)) & np.uint16(1)) != 0
            hdel_v = cs_sub_vals[:, :, 8].astype(np.float32)
            hdel_obs = ((cs_sub_bits >> np.uint16(8)) & np.uint16(1)) != 0

            is_low = (mrna_lz_obs & (mrna_lz < -1.0)) | (inact_obs & (inact_v > 0.5)) | (hdel_obs & (hdel_v > 0.5))
            is_hi = (mrna_lz_obs & (mrna_lz > -0.1)) & (~(inact_obs & (inact_v > 0.5))) & (~(hdel_obs & (hdel_v > 0.5)))

            lin_rows: dict[int, np.ndarray] = {}
            for lid in np.unique(ctx_lin):
                rows_l = np.flatnonzero(ctx_lin == lid)
                if rows_l.size >= 4:
                    lin_rows[int(lid)] = rows_l.astype(np.int32)

            contrast_lin: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
            for lid, rows_l in lin_rows.items():
                low_sub = is_low[rows_l]
                hi_sub = is_hi[rows_l]
                active_cols = np.flatnonzero((low_sub.sum(axis=0) >= 1) & (hi_sub.sum(axis=0) >= 2))
                for col_i in active_cols:
                    contrast_lin.setdefault(int(col_i), []).append(
                        (lid, rows_l[low_sub[:, col_i]], rows_l[hi_sub[:, col_i]])
                    )

            h_assays_out.append(
                HumanViabAssay(
                    assay_id=aid_s,
                    pert_assay_idx=self.state.pert_assay_to_id.get(aid_s, -1),
                    mechanism=mech_s,
                    dose_remaining=dose,
                    ctx_cell_idx=ctx_cell_idx,
                    ctx_lineage_id=ctx_lin,
                    viab=mat,
                    viab_obs=obs,
                    contrast_lin=contrast_lin,
                )
            )

        # Human train pairs + unlabeled high-signal subset (paralog / PPI / complex — zero SL labels!)
        hm = allow_p & (self.pu_sp_id == h_sp)
        h_pa = self.pu_ga[hm]
        h_pb = self.pu_gb[hm]
        h_high_mask = self.pu_is_paralog[hm] | self.pu_in_ppi[hm] | self.pu_in_complex[hm]
        h_high_idx = np.flatnonzero(h_high_mask).astype(np.int64)

        # 2. Non-human single-gene viability aggregated from `viab_raw` & z-scored ACROSS train genes per (assay, mech)!
        # Explicitly exclude microarray expression dataset `spom_kinase_deletions_nitrogen`.
        nh_gene_pl = self._gene_lookup_pl.filter(
            pl.Series("_m", allow_g & (self.gene_sp_id != h_sp))
        ).select("species", "gene_id", "gid")
        nh_raw_agg = (
            ps_lf.filter(
                (pl.col("species") != "human")
                & (~pl.col("assay_id").is_in(list(EXCLUDED_VIAB_ASSAYS)))
                & pl.col("viab_raw").is_not_null()
                & pl.col("viab_raw").is_finite()
            )
            .join(nh_gene_pl.lazy(), on=["species", "gene_id"], how="inner")
            .group_by(["species", "gid", "assay_id", "mechanism"])
            .agg(pl.col("viab_raw").mean().cast(pl.Float64).alias("gm"))
            .collect()
        )
        # Z-score across train genes within each (species, assay_id, mechanism) so std == 1.0
        nh_z_parts: list[pl.DataFrame] = []
        for _key, grp in nh_raw_agg.group_by(["species", "assay_id", "mechanism"], maintain_order=True):
            gm = grp["gm"].to_numpy()
            if gm.size < 10:
                continue
            sd = float(np.std(gm))
            if sd < 1e-6:
                continue
            mu = float(np.mean(gm))
            z = np.clip((gm - mu) / sd, -6.0, 6.0).astype(np.float32)
            nh_z_parts.append(grp.with_columns(pl.Series("vz", z)))
        nh_agg = pl.concat(nh_z_parts) if nh_z_parts else nh_raw_agg.head(0).with_columns(pl.lit(0.0, dtype=pl.Float32).alias("vz"))

        nh_gids = nh_agg["gid"].to_numpy().astype(np.int32)
        nh_sp = np.array([SPECIES_TO_ID[s] for s in nh_agg["species"].to_list()], dtype=np.int8)
        nh_paid = np.array(
            [self.state.pert_assay_to_id.get(str(a), -1) for a in nh_agg["assay_id"].to_list()],
            dtype=np.int16,
        )
        nh_dose = np.array([0.0 if str(m) == "KO" else 0.2 for m in nh_agg["mechanism"].to_list()], dtype=np.float32)
        nh_viab = nh_agg["vz"].to_numpy().astype(np.float32)

        nh_partner_map: dict[int, list[int]] = {}
        nh_pm = allow_p & (self.pu_sp_id != h_sp)
        for ga, gb in zip(self.pu_ga[nh_pm], self.pu_gb[nh_pm]):
            la = nh_partner_map.setdefault(int(ga), [])
            if len(la) < 32:
                la.append(int(gb))
            lb = nh_partner_map.setdefault(int(gb), [])
            if len(lb) < 32:
                lb.append(int(ga))
        nh_partners = {k: np.asarray(v, dtype=np.int32) for k, v in nh_partner_map.items()}
        nh_train_gids_by_sp: dict[int, np.ndarray] = {}
        for sp_i in range(len(SPECIES_LIST)):
            if sp_i == h_sp:
                continue
            g_arr = np.flatnonzero(allow_g & (self.gene_sp_id == sp_i)).astype(np.int32)
            if g_arr.size >= 2:
                nh_train_gids_by_sp[sp_i] = g_arr

        # 3. Directed single-KO/KD recoil restricted strictly to train pairs in `pair_universe`
        train_pkeys_pl = pl.DataFrame({"_pkey": self.pu_keys[allow_p]})
        la_r = self._gene_lookup_pl.rename({"gene_id": "pert_gene_id", "gid": "_pg"})
        lb_r = self._gene_lookup_pl.rename({"gene_id": "resp_gene_id", "gid": "_rg"})
        pr_lf = pl.scan_parquet(self.corpus_dir / "pert_single_recoil.parquet")
        all_pr_assays = sorted(
            {str(a) for a in pr_lf.select("assay_id").unique().collect()["assay_id"].to_list() if a is not None}
        )
        self._assert_clean_source_names("pert_single_recoil.parquet", all_pr_assays, FORBIDDEN_EVO_PERT_PATTERNS)
        rec_df = (
            pr_lf.filter(pl.col("recoil_z").is_not_null() & pl.col("recoil_z").is_finite())
            .join(la_r.lazy(), on=["species", "pert_gene_id"], how="inner")
            .join(lb_r.lazy(), on=["species", "resp_gene_id"], how="inner")
            .filter(pl.col("_pg") != pl.col("_rg"))
            .with_columns(
                (
                    pl.min_horizontal("_pg", "_rg").cast(pl.UInt64) * pl.lit(1 << 32, dtype=pl.UInt64)
                    + pl.max_horizontal("_pg", "_rg").cast(pl.UInt64)
                ).alias("_pkey")
            )
            .join(train_pkeys_pl.lazy(), on="_pkey", how="inner")
            .select(["species", "assay_id", "mechanism", "context_id", "_pg", "_rg", "recoil_z"])
            .collect()
        )
        rec_sp = np.array([SPECIES_TO_ID[s] for s in rec_df["species"].to_list()], dtype=np.int8)
        rec_pg = rec_df["_pg"].to_numpy().astype(np.int32)
        rec_rg = rec_df["_rg"].to_numpy().astype(np.int32)
        rec_ctx = np.asarray(rec_df["context_id"].fill_null("__pan__").to_list(), dtype=object)
        rec_aid = np.asarray(rec_df["assay_id"].to_list(), dtype=object)
        rec_dose = np.array([0.0 if str(m) == "KO" else 0.2 for m in rec_df["mechanism"].to_list()], dtype=np.float32)
        rec_z = np.clip(rec_df["recoil_z"].to_numpy().astype(np.float32), -6.0, 6.0)

        res = BasePertIndex(
            splits=splits_key,
            human_train_gids=h_train_gids,
            human_gid_to_col=h_gid_to_col,
            human_assays=h_assays_out,
            human_pair_a=h_pa,
            human_pair_b=h_pb,
            human_pair_high_signal_idx=h_high_idx,
            nonhuman_gids=nh_gids,
            nonhuman_sp_ids=nh_sp,
            nonhuman_pert_assay_idx=nh_paid,
            nonhuman_dose=nh_dose,
            nonhuman_viab=nh_viab,
            nonhuman_partner_by_gid=nh_partners,
            nonhuman_train_gids_by_sp=nh_train_gids_by_sp,
            recoil_sp_id=rec_sp,
            recoil_pert_gid=rec_pg,
            recoil_resp_gid=rec_rg,
            recoil_ctx_str=rec_ctx,
            recoil_assay_id=rec_aid,
            recoil_dose=rec_dose,
            recoil_z=rec_z,
        )
        self._base_pert = res
        if self.use_cache:
            try:
                bp_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = bp_cache.parent / f".tmp_{bp_cache.name}.{os.getpid()}"
                with open(tmp_p, "wb") as fh:
                    pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp_p, bp_cache)
            except Exception as exc:
                logger.warning(f"Failed writing BasePertIndex cache ({exc})")
        return res

    def sample_base_viab_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        splits: tuple[str, ...] = ("train",),
        human_frac: float = 0.75,
        high_signal_pair_frac: float = 0.50,
        drop_all_pert_prob: float = 0.45,
    ) -> dict[str, torch.Tensor]:
        """Sample paired same-lineage human `(c_low, c_hi)` contrasts + non-human KO/KD viability."""
        idx = self.ensure_base_pert_loaded(splits=splits)
        h_sp = SPECIES_TO_ID["human"]
        n_h_pairs = max(2, int((batch_size * human_frac) // 2))
        n_nh = max(0, batch_size - 2 * n_h_pairs)

        sp_l: list[int] = []
        ga_l: list[int] = []
        gb_l: list[int] = []
        cidx_l: list[int] = []
        lin_l: list[int] = []
        ex_l: list[bool] = []
        mech_l: list[int] = []
        dose_l: list[float] = []
        va_tgt: list[float] = []
        va_obs: list[bool] = []
        vb_tgt: list[float] = []
        vb_obs: list[bool] = []
        masked_perts: list[set[int]] = []

        n_hp = len(idx.human_pair_a)
        n_hi = len(idx.human_pair_high_signal_idx)
        n_assays = len(idx.human_assays)
        n_contrast = 0

        if n_hp > 0 and n_assays > 0:
            attempts = 0
            while n_contrast < n_h_pairs and attempts < n_h_pairs * 25:
                attempts += 1
                assay = idx.human_assays[int(rng.integers(0, n_assays))]
                # 50% unlabeled high-signal (paralog/PPI/complex) + 50% general train pairs
                if n_hi > 0 and rng.random() < high_signal_pair_frac:
                    pi = int(idx.human_pair_high_signal_idx[int(rng.integers(0, n_hi))])
                else:
                    pi = int(rng.integers(0, n_hp))
                if rng.random() < 0.5:
                    ga, gb = int(idx.human_pair_a[pi]), int(idx.human_pair_b[pi])
                else:
                    ga, gb = int(idx.human_pair_b[pi]), int(idx.human_pair_a[pi])
                ca = idx.human_gid_to_col.get(ga)
                cb = idx.human_gid_to_col.get(gb)
                if ca is None or cb is None:
                    continue
                lin_list = assay.contrast_lin.get(ca)
                if not lin_list:
                    continue
                lid, lo_rows, hi_rows = lin_list[int(rng.integers(0, len(lin_list)))]
                lo_ok = lo_rows[assay.viab_obs[lo_rows, cb]]
                hi_ok = hi_rows[assay.viab_obs[hi_rows, cb]]
                if lo_ok.size == 0 or hi_ok.size == 0:
                    continue
                r_lo = int(lo_ok[int(rng.integers(0, lo_ok.size))])
                r_hi = int(hi_ok[int(rng.integers(0, hi_ok.size))])

                # Mask ALL human KO viability screens as a group whenever predicting any one of them!
                if assay.assay_id in HUMAN_KO_VIAB_ASSAYS:
                    m_set = set(self._human_ko_pert_ids)
                elif assay.pert_assay_idx >= 0:
                    m_set = {assay.pert_assay_idx}
                else:
                    m_set = set()
                mi = MECH_KO_ID if assay.dose_remaining <= 0.05 else MECH_KD_ID
                for r_c in (r_lo, r_hi):
                    sp_l.append(h_sp)
                    ga_l.append(ga)
                    gb_l.append(gb)
                    cidx_l.append(int(assay.ctx_cell_idx[r_c]))
                    lin_l.append(int(lid))
                    ex_l.append(True)
                    mech_l.append(mi)
                    dose_l.append(float(assay.dose_remaining))
                    obs_a = bool(assay.viab_obs[r_c, ca])
                    va_tgt.append(float(assay.viab[r_c, ca]) if obs_a else 0.0)
                    va_obs.append(obs_a)
                    vb_tgt.append(float(assay.viab[r_c, cb]))
                    vb_obs.append(True)
                    masked_perts.append(m_set)
                n_contrast += 1

        n_nh_avail = len(idx.nonhuman_gids)
        if n_nh_avail > 0 and n_nh > 0:
            picks = rng.integers(0, n_nh_avail, size=n_nh)
            for p_i in picks:
                g_tgt = int(idx.nonhuman_gids[p_i])
                sp_i = int(idx.nonhuman_sp_ids[p_i])
                partners = idx.nonhuman_partner_by_gid.get(g_tgt)
                if partners is not None and partners.size > 0:
                    g_part = int(partners[int(rng.integers(0, partners.size))])
                else:
                    tr_pool = idx.nonhuman_train_gids_by_sp.get(sp_i)
                    if tr_pool is None or tr_pool.size < 2:
                        continue
                    r_pick = int(rng.integers(0, tr_pool.size))
                    g_part = int(tr_pool[r_pick])
                    if g_part == g_tgt:
                        g_part = int(tr_pool[(r_pick + 1) % tr_pool.size])
                scs = self.cell_states.get(sp_i)
                ci = scs.pan_idx if scs is not None else -1
                li = int(scs.ctx_lineage_id[ci]) if (scs is not None and ci >= 0) else 0
                d_val = float(idx.nonhuman_dose[p_i])
                mi = MECH_KO_ID if d_val <= 0.05 else MECH_KD_ID
                v_val = float(idx.nonhuman_viab[p_i])
                paid = int(idx.nonhuman_pert_assay_idx[p_i])
                m_set = {paid} if paid >= 0 else set()

                if rng.random() < 0.5:
                    ga_l.append(g_tgt)
                    gb_l.append(g_part)
                    va_tgt.append(v_val)
                    va_obs.append(True)
                    vb_tgt.append(0.0)
                    vb_obs.append(False)
                else:
                    ga_l.append(g_part)
                    gb_l.append(g_tgt)
                    va_tgt.append(0.0)
                    va_obs.append(False)
                    vb_tgt.append(v_val)
                    vb_obs.append(True)
                sp_l.append(sp_i)
                cidx_l.append(ci)
                lin_l.append(li)
                ex_l.append(False)
                mech_l.append(mi)
                dose_l.append(d_val)
                masked_perts.append(m_set)

        b_act = len(ga_l)
        drop_all_pert = rng.random(b_act) < drop_all_pert_prob
        for k in range(n_contrast):
            drop_all_pert[2 * k + 1] = drop_all_pert[2 * k]

        batch = self.assemble_batch(
            np.asarray(sp_l, dtype=np.int8),
            np.asarray(ga_l, dtype=np.int32),
            np.asarray(gb_l, dtype=np.int32),
            ctx_indices=np.asarray(cidx_l, dtype=np.int32),
            lineage_ids=np.asarray(lin_l, dtype=np.int32),
            exact_ctx_flags=np.asarray(ex_l, dtype=bool),
            mech_ids=np.asarray(mech_l, dtype=np.int64),
            doses=np.asarray(dose_l, dtype=np.float32),
            regime="base",
            masked_pert_assays=masked_perts,
            drop_all_pert_mask=drop_all_pert,
            rng=rng,
            evo_dropout=0.0,
            pert_dropout=0.0,
            backup_dropout=0.0,
        )
        batch["viab_tgt_a"] = torch.tensor(va_tgt, dtype=torch.float32)
        batch["viab_obs_a"] = torch.tensor(va_obs, dtype=torch.bool)
        batch["viab_tgt_b"] = torch.tensor(vb_tgt, dtype=torch.float32)
        batch["viab_obs_b"] = torch.tensor(vb_obs, dtype=torch.bool)
        batch["n_contrast_pairs"] = torch.tensor(n_contrast, dtype=torch.long)
        return batch

    def sample_base_recoil_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        splits: tuple[str, ...] = ("train",),
    ) -> dict[str, torch.Tensor]:
        idx = self.ensure_base_pert_loaded(splits=splits)
        n_r = len(idx.recoil_z)
        if n_r == 0:
            raise RuntimeError("No recoil rows available in pert_single_recoil.parquet for requested splits")
        picks = rng.integers(0, n_r, size=batch_size)
        sp_arr = idx.recoil_sp_id[picks]
        pg = idx.recoil_pert_gid[picks]
        rg = idx.recoil_resp_gid[picks]
        doses = idx.recoil_dose[picks]
        mechs = np.where(doses <= 0.05, MECH_KO_ID, MECH_KD_ID).astype(np.int64)
        ctxs = idx.recoil_ctx_str[picks]
        rz = idx.recoil_z[picks]

        sw = rng.random(batch_size) < 0.5
        ga = np.where(sw, rg, pg).astype(np.int32)
        gb = np.where(sw, pg, rg).astype(np.int32)
        rab_tgt = np.where(sw, 0.0, rz).astype(np.float32)
        rab_obs = ~sw
        rba_tgt = np.where(sw, rz, 0.0).astype(np.float32)
        rba_obs = sw

        masked_perts: list[set[int]] = []
        for p_i in picks:
            a_str = str(idx.recoil_assay_id[p_i])
            s_ids: set[int] = set()
            for cand in (a_str, f"{a_str}_resp"):
                if cand in self.state.pert_assay_to_id:
                    s_ids.add(self.state.pert_assay_to_id[cand])
            masked_perts.append(s_ids)

        batch = self.assemble_batch(
            sp_arr,
            ga,
            gb,
            contexts=ctxs,
            mech_ids=mechs,
            doses=doses,
            regime="base",
            masked_pert_assays=masked_perts,
            rng=rng,
            evo_dropout=0.10,
            pert_dropout=0.25,
        )
        batch["recoil_tgt_ab"] = torch.from_numpy(rab_tgt)
        batch["recoil_obs_ab"] = torch.from_numpy(rab_obs)
        batch["recoil_tgt_ba"] = torch.from_numpy(rba_tgt)
        batch["recoil_obs_ba"] = torch.from_numpy(rba_obs)
        return batch
