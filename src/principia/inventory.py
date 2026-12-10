"""Disposition of every on-disk data entry for Principia v2.

Each entry under data/features, data/outcomes, data/evo, and data/principia_corpus has
exactly one status: INGESTED (read by the base store or the full-data sidecar),
SUPERSEDED (its information is carried by an ingested entry), BLOCKED (leaks SLB labels,
genetic interactions, text, or all-gene fits), or EXCLUDED (not usable biology for this
model). verify-full-data checks that the table covers the disk exactly and agrees with
the files the builders actually read.
"""

from __future__ import annotations

import re
from pathlib import Path

INGESTED, SUPERSEDED, BLOCKED, EXCLUDED = "INGESTED", "SUPERSEDED", "BLOCKED", "EXCLUDED"
ROOTS = ("features", "outcomes", "evo", "principia_corpus")

_GI = "SL/GI label source (genetic-interaction or combination outcomes)"
_TEXT = "text or literature foundation-model features"
_SVD = "upstream SVD fitted on all genes, including held-out orthogroups; the raw table is ingested"
_PAIRS = "derived pair-level epistasis scores; raw single and double profiles are ingested instead"
_CELLS = "single-cell matrix; its pseudobulk perturbation profile is ingested"
# Read and audited by the full builder, which skips them: mouse and fly have under 50
# split-0 genes, below the 64-gene tile and cohort floors.
_BELOW = "below the split-0 floor: the builder reads it and skips it (fewer than 64 split-0 genes or 8 rows)"
BELOW_THRESHOLD = frozenset({
    "outcomes/orcs_mouse", "outcomes/invivo_brain_gene", "outcomes/creeds_mouse", "outcomes/impc_phenotypes",
    "evo/loss_dmel_metazoa", "evo/loss_mmus_mammalia",
})

# (directory, regex on the entry name, status, reason); the first match wins.
_RULES: tuple[tuple[str, str, str, str], ...] = (
    # ---- features
    ("features", r"_registry\.json", EXCLUDED, "build index of the feature directory, not data"),
    ("features", r"text_.*", BLOCKED, _TEXT),
    ("features", r"cellgemma_e4b_tokens", BLOCKED, "text/knowledge-graph LLM token embeddings"),
    ("features", r"cellgemma_e4b_pert", BLOCKED, "LLM perturbation embedding; text-trained and empirically noise"),
    ("features", r"gene_tabular.*", BLOCKED, "aggregate tables that embed text_meta columns"),
    ("features", r"scfm_.*_pert(_learn)?", BLOCKED,
     "perturbation-trained FM: its embeddings encode measured outcomes of held-out genes"),
    ("features", r"(plm|dna|scfm)_.*", INGESTED, "base store gene foundation-model modality"),
    ("features", r"(structure_af|gene_props|conservation_phastcons|constraint_gnomad|genes)", INGESTED,
     "base store modality or gene registry annotation"),
    ("features", r"(interpro|pfam)", INGESTED, "base store domain_rp, rebuilt with split-0 IDF"),
    ("features", r"domain_(rp|svd)", BLOCKED, "upstream IDF/SVD fitted on all genes; rebuilt from interpro/pfam"),
    ("features", r"expr_.*_svd", SUPERSEDED, _SVD),
    ("features", r"expr_.*", INGESTED, "raw expression atlas (phys or full sidecar)"),
    ("features", r"(go|go_prop)", BLOCKED, "includes IGI annotations inferred from genetic interactions"),
    ("features", r"go_svd(_clean)?", BLOCKED, "SVD fitted on all genes"),
    ("features", r"go_clean", SUPERSEDED, "unpropagated subset of go_prop_clean"),
    ("features", r"go_prop_clean", INGESTED, "full sidecar ann_go (process and function, split-0 IDF)"),
    ("features", r"(complexes|cofactor|ec|rhea|kegg|reactome|wikipathways|uniprot_kw|uniprot_pathway|ortho_groups)",
     INGESTED, "full sidecar annotation vocabulary (split-0 IDF)"),
    ("features", r"panther", SUPERSEDED, "PANTHER family and subfamily terms are inside ortho_groups"),
    ("features", r"loc", SUPERSEDED, "loc_clean is the same consensus without GO-inferred localization"),
    ("features", r"(loc_clean|loc_hpa|loc_scer_gfp)", INGESTED, "localization modality"),
    ("features", r"(gene_stability|ortho_stats|paralog_age|paralog_family_stats)", INGESTED,
     "full sidecar per-gene numeric modality"),
    ("features", r"(haploinsufficiency|protein_abundance_paxdb)", INGESTED, "phys sidecar numeric modality"),
    ("features", r"(paralog_ensembl|paralog_diamond)", INGESTED, "full sidecar paralog relation edges"),
    ("features", r"ortho_pairs", INGESTED,
     "one-to-one human-mouse orthologs, used only to orient mouse ORCS screens to the human split-0 reference"),
    ("features", r"(ppi_physical_union_v3|ppi_phys_emb_v3|ppi_stats_v3|string_safe_emb_v3)", INGESTED,
     "phys sidecar interactome modality or physical-binding edges"),
    ("features", r"string_safe_v3", INGESTED, "full sidecar genomic-context relation edges"),
    ("features", r"ppi_(biogrid_phys|intact|yeast_apms)(_v3)?|ppi_(bioplex|huri)", SUPERSEDED,
     "component source of ppi_physical_union_v3"),
    ("features", r"(ppi_phys_emb|ppi_physical_union|ppi_stats|string_safe|string_safe_emb)", BLOCKED,
     "pre-v3 table keeping edges that the v3 held-out pair scrub removed"),
    ("features", r"string_(bsub|cele|dmel|human|mmus|scer|spom)", BLOCKED,
     "combined STRING score includes text-mining and curated-database channels"),
    ("features", r"id_map", EXCLUDED, "identifier crosswalk; gene aliases come from the registry"),
    ("features", r"proteins", EXCLUDED, "raw protein sequences, represented by the seven PLM modalities"),
    # ---- outcomes
    ("outcomes", r"_dl", EXCLUDED, "raw download staging"),
    *(("outcomes", name, EXCLUDED, _BELOW) for name in ("orcs_mouse", "invivo_brain_gene", "creeds_mouse",
                                                       "impc_phenotypes")),
    ("outcomes", r"(biogrid_genetic|braberg2013_pemap|costanzo2021_cond_gi|flybase_gene_gi|guenole2013_cond_gi"
                 r"|gdsc_combos|gdsc_combos_genes|drugcomb|drugcomb_genes|nci_almanac|nci_almanac_genes)", BLOCKED, _GI),
    ("outcomes", r"drugcomb_mono", BLOCKED, "derived from the quarantined DrugComb combination export"),
    ("outcomes", r".*_pairs", BLOCKED, _PAIRS),
    ("outcomes", r".*_cells", SUPERSEDED, _CELLS),
    ("outcomes", r"braberg2013_rnapii_expr", EXCLUDED, "allele-specific RNAPII point mutants, not gene perturbations"),
    ("outcomes", r"(xatlas_orion|viperturb_gw|feng2026_ipsc_gw|feng2026_ipsc_targeted|ipsc_kolf_pan"
                 r"|ipsc_kolf_chromatin|ipsc_kolf_metabolic|frangieh2021|jiang2025|datlinger2017|datlinger2021"
                 r"|dixit2016|papalexi2021|shifrut2018|vcc2025_h1|lincs_.*|replogle.*|tian2021_.*|tahoe100m)",
     INGESTED, "base store Hours cohort"),
    ("outcomes", r"(adamson2016|wessels2023|norman2019)", INGESTED,
     "base store Hours singles; full sidecar adds the split-0 double perturbations"),
    ("outcomes", r"(depmap_26q1|depmap_24q4_screens|depmap_post26q1|projectscore|hart_tko|demeter2"
                 r"|costanzo2021_fitness|hillenmeyer2008_chemgen|han2010_barseq|malecki2016_respiration"
                 r"|rodriguezlopez2023_phenomics|yeastphenome_haphom|yeastphenome_het|costanzo2016_smf"
                 r"|bsub_iyo844|drug_targets)", INGESTED, "base store viability cohort or drug-target map"),
    ("outcomes", r"(kemmeren2014_deleteome|hu2007_tf_deletions|hughes2000_rosetta|mnaimneh2004_tet"
                 r"|oeztuerk2022_pombe_proteome|spom_kinase_deletions_nitrogen|holstege_doubles"
                 r"|invivo_brain_gene|creeds_human|creeds_mouse)", INGESTED, "full sidecar Hours cohort"),
    ("outcomes", r"(orcs_human|orcs_mouse|orcs_yeast|horlbeck2016_k562|essentiality_calls)", INGESTED,
     "full sidecar viability cohort"),
    ("outcomes", r"(human|yeast|pombe|worm|fruitfly|mouse)_gem", INGESTED, "full sidecar gem_knockouts cohort"),
    ("outcomes", r"(prism_primary_19q4|prism_secondary_19q4|gdsc1|gdsc2|ctrpv2|gcsi|ccle_pharm)", INGESTED,
     "full sidecar monotherapy cohort (single split-0 target drugs)"),
    ("outcomes", r"(sgd|pombase|wormbase|impc)_phenotypes", INGESTED, "full sidecar mutant-phenotype labels"),
    ("outcomes", r"orcs_fly", EXCLUDED, "three screens over a species with 45 split-0 genes"),
    ("outcomes", r"ctrpv2_native", SUPERSEDED, "native-format copy of ctrpv2 that also carries combination rows"),
    ("outcomes", r"depmap_24q4", SUPERSEDED, "gene-level 24Q4 release; its screens and 26Q1 are ingested"),
    ("outcomes", r"(essential_sets|impc_viability)", SUPERSEDED, "merged into essentiality_calls"),
    ("outcomes", r"hayles2013_deletions", SUPERSEDED,
     "the Bioneer deletion viability calls are carried by PomBase deletion phenotypes in essentiality_calls"),
    ("outcomes", r"invivo_brain_groups", SUPERSEDED, "group-level aggregate of invivo_brain_gene"),
    ("outcomes", r"recon3d", SUPERSEDED, "Human-GEM is the successor model of Recon3D"),
    ("outcomes", r"(ecoli_iml1515|spne_ids372)", EXCLUDED, "species outside the seven-species registry"),
    ("outcomes", r"drug_master", EXCLUDED, "drug identifier metadata, not a measurement"),
    # ---- evo
    ("evo", r"_raw", INGESTED, "base store Y1000 RBH hits and species tree"),
    ("evo", r"_tmp", EXCLUDED, "scratch intermediates"),
    ("evo", r"(tcga_pancan|y1000_scer_loss)", INGESTED, "base store somatic or Dollo cohort"),
    ("evo", r"(ccle_depmap|pcawg_wgs|metabric|msk_impact|kg_human|cendr_cele|jeffares2015_spom|peter2018_scer)",
     INGESTED, "co-inactivation cohort (trans tiles)"),
    ("evo", r"cmp_wes", SUPERSEDED, "Sanger WES calls on the cell lines covered by ccle_depmap"),
    ("evo", r"peter2018_scer_nr", SUPERSEDED, "non-redundant isolate subset of peter2018_scer"),
    ("evo", r"peter2018_scer_pan", EXCLUDED, "non-reference pangenome ORFs outside the gene registry"),
    ("evo", r"(ecol|mtub|spne)", EXCLUDED, "species outside the seven-species registry"),
    ("evo", r"(loss|phylo)_(ecol|mtub|spne)_.*", EXCLUDED, "species outside the seven-species registry"),
    *(("evo", name, EXCLUDED, _BELOW) for name in ("loss_dmel_metazoa", "loss_mmus_mammalia")),
    ("evo", r"loss_(spom_odb_fungi|scer_odb_fungi|bsub_firmicutes|cele_odb_nematoda|dmel_metazoa"
            r"|human_odb_vertebrata|human_eukaryota|human_ensembl|mmus_mammalia|scer_eukaryota|spom_eukaryota"
            r"|cele_eukaryota)|(fungi_scer|fungi_spom|wgd_scer)_loss", INGESTED,
     "full sidecar Dollo-loss clade (onset co-loss tiles)"),
    ("evo", r"loss_.*_odb_eukaryota|loss_(human|cele)_odb_metazoa|loss_bsub_bacteria", EXCLUDED,
     "more than 3,000 branches, above the shared clade-by-branch embedding bound"),
    ("evo", r"loss_.*", SUPERSEDED, "nested clade of an ingested broader tree from the same orthology source"),
    ("evo", r"y1000og_scer_loss", SUPERSEDED, "orthogroup-level variant of the base y1000_scer_loss clade"),
    ("evo", r"phylo_(human_odb_eukaryota|human_eukaryota|human_ensembl|scer_odb_eukaryota|scer_eukaryota"
            r"|spom_odb_eukaryota|spom_eukaryota|cele_odb_eukaryota|cele_eukaryota|dmel_metazoa|mmus_mammalia"
            r"|bsub_bacteria)|fungi_scer|fungi_spom|y1000_scer", INGESTED, "phylogenetic absence profile modality"),
    ("evo", r"phylo_.*|y1000og_scer|y1000_scer_wgd|wgd_scer", SUPERSEDED,
     "species set is a subset of an ingested profile from the same source"),
    ("evo", r"synteny_human|gnomad_human", INGESTED, "full sidecar synteny or population modality"),
    ("evo", r"synteny_pairs_human", INGESTED, "full sidecar conserved-adjacency relation edges"),
    ("evo", r"scer_synteny", SUPERSEDED, "ohnolog pairs are carried by paralog_ensembl WGD paralogs"),
    # ---- principia_corpus (v1 caches)
    ("principia_corpus", r"(eff_splits\.npy|genes)", INGESTED, "legacy effective split and gene registry"),
    ("principia_corpus", r"(X_spec\.npy|X_univ\.npy|meta\.json|combo_epistasis\.npz|evo_ko\.npz|evo_subgraphs\.npz"
                         r"|evoatlas_pair_priors\.npz|pert_epi|pair_feat_cache)", BLOCKED,
     "v1 cache mixing text features, pair labels, or all-gene fits"),
    ("principia_corpus", r"(corpora|viab|mono_pharm\.npz|pheno_multilabel\.npz|pheno_vocab\.json|obs_states"
                         r"|full_fms|cell_states\.npz|cell_alias_map\.json|gene_splits\.npy|species_ids\.npy)",
     SUPERSEDED, "v1 cache rebuilt from raw sources by the v2 builders"),
)


def _name(path: Path) -> str:
    return path.name[:-len(".parquet")] if path.name.endswith(".parquet") else path.name


def classify(root: str, name: str) -> tuple[str, str]:
    for directory, pattern, status, reason in _RULES:
        if directory == root and re.fullmatch(pattern, name):
            return status, reason
    raise KeyError(f"No disposition for {root}/{name}")


def inventory(data_root: Path) -> dict[str, dict[str, str]]:
    """Status and reason for every entry of the four data directories."""
    out = {}
    for root in ROOTS:
        for path in sorted((data_root / root).iterdir()):
            status, reason = classify(root, _name(path))
            out[f"{root}/{_name(path)}"] = {"status": status, "reason": reason}
    return out


def entry_of(relative: Path) -> str:
    """The inventory key that owns a source file path relative to the data root."""
    parts = relative.parts
    return f"{parts[0]}/{_name(Path(parts[1]))}"
