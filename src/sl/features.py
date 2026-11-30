"""Unified biological feature and thick perturbation loaders (strictly ID-free and CV3-safe)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

from sl.data import DATA_DIR, ensure_data_links

# Curated map of clean precomputed gene embeddings on disk -> (filename, vector_col)
EMBEDDING_REGISTRY: dict[str, tuple[str, str]] = {
    "esmc_6b": ("plm_esmc_6b.parquet", "mean"),
    "esm2_3b": ("plm_esm2_3b.parquet", "mean"),
    "esm2_650m": ("plm_esm2_650m.parquet", "mean"),
    "saprot_1b": ("plm_saprot_1b.parquet", "mean"),
    "prott5": ("plm_prott5.parquet", "mean"),
    "ankh3_large": ("plm_ankh3_large.parquet", "mean"),
    "evo2_1b_tx": ("dna_evo2_1b_tx.parquet", "mean"),
    "evo2_1b_tss": ("dna_evo2_1b_tss.parquet", "mean"),
    "generator_tx": ("dna_generator_euk_tx.parquet", "mean"),
    "generator_tss": ("dna_generator_euk_tss.parquet", "mean"),
    "nt2_500m_tx": ("dna_nt2_500m_tx.parquet", "mean"),
    "qwen3_4b": ("text_qwen3_4b_masked_v3.parquet", "emb"),
    "qwen3_4b_256": ("text_qwen3_4b_masked_v3.parquet", "emb256"),
    "harrier_0p6b": ("text_harrier_0p6b_masked_v3.parquet", "emb"),
    "medcpt": ("text_medcpt_masked_v3.parquet", "emb"),
    "genept": ("text_genept_ada.parquet", "emb"),
    "go_svd": ("go_svd_clean.parquet", "svd"),
    "domain_svd": ("domain_svd.parquet", "svd"),
    "ppi_emb": ("ppi_phys_emb_v3.parquet", "n2v"),
    "ppi_spec": ("ppi_phys_emb_v3.parquet", "spectral"),
    "string_emb": ("string_safe_emb_v3.parquet", "n2v"),
    "string_spec": ("string_safe_emb_v3.parquet", "spectral"),
    "expr_gtex": ("expr_gtex_svd.parquet", "svd"),
    "expr_ts": ("expr_ts_svd.parquet", "svd"),
    "expr_hsap_dev": ("expr_hsap_dev_svd.parquet", "svd"),
    "expr_hpa_celltype": ("expr_hpa_celltype_svd.parquet", "svd"),
    "expr_fantom": ("expr_fantom_svd.parquet", "svd"),
    "expr_scer_ymc": ("expr_scer_ymc_svd.parquet", "svd"),
    "expr_scer_isolates": ("expr_scer_isolates_svd.parquet", "svd"),
    "expr_scer_chemostat": ("expr_scer_chemostat_svd.parquet", "svd"),
    "expr_scer_meiosis": ("expr_scer_meiosis_svd.parquet", "svd"),
    "expr_spom_cc": ("expr_spom_cellcycle_svd.parquet", "svd"),
    "expr_spom_segregants": ("expr_spom_segregants_svd.parquet", "svd"),
    "expr_cele_modencode": ("expr_cele_modencode_svd.parquet", "svd"),
    "expr_dmel_fca": ("expr_dmel_fca_full_svd.parquet", "svd"),
    "expr_mmus_tissue": ("expr_mmus_tissue_svd.parquet", "svd"),
    "expr_bsub_growth": ("expr_bsub_growth_svd.parquet", "svd"),
    # Single-cell / virtual cell foundation models
    "state_se600m": ("scfm_state_se600m_pert.parquet", "emb"),
    "tahoe_x1_3b": ("scfm_tahoe_x1_3b_pert.parquet", "emb"),
    "tahoe_x1_1b": ("scfm_tahoe_x1_1b_pert.parquet", "emb"),
    "stack_large": ("scfm_stack_large_pert.parquet", "emb"),
    "geneformer_v2": ("scfm_geneformer_v2_316m.parquet", "emb"),
    "scgpt": ("scfm_scgpt_pan_cancer.parquet", "emb"),
    "transcriptformer": ("scfm_transcriptformer_exemplar.parquet", "emb"),
    "transcriptformer_ood": ("scfm_transcriptformer_exemplar_ood.parquet", "emb"),
    "transcriptformer_metazoa": ("scfm_transcriptformer_metazoa.parquet", "emb"),
    "transcriptformer_metazoa_ood": ("scfm_transcriptformer_metazoa_ood_pert.parquet", "emb"),
    "transcriptformer_metazoa_scer": ("scfm_transcriptformer_metazoa_scer_pert.parquet", "emb"),
    "transcriptformer_sapiens": ("scfm_transcriptformer_sapiens.parquet", "emb"),
    "scconcept_multi": ("scfm_scconcept_multi_pert.parquet", "emb"),
    "genecompass": ("scfm_genecompass_pert.parquet", "emb"),
    "nicheformer": ("scfm_nicheformer.parquet", "emb"),
    "uce": ("scfm_uce.parquet", "emb"),
    "scyeast_g2v": ("scfm_scyeast_gene2vec_pert.parquet", "emb"),
}


def _to_matrix(df: pl.DataFrame, col: str) -> tuple[list[str], np.ndarray]:
    genes = df["gene_id"].to_list()
    raw = df[col].to_list()
    dim = 0
    for v in raw:
        if v is not None and len(v) > 0:
            dim = len(v)
            break
    mat = np.zeros((len(genes), dim), dtype=np.float32)
    for i, v in enumerate(raw):
        if v is not None and len(v) == dim:
            mat[i] = np.asarray(v, dtype=np.float32)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = np.divide(mat, np.maximum(norms, 1e-8))
    return genes, mat


def load_gene_embeddings(
    species: str,
    views: Iterable[str],
    genes: list[str] | None = None,
    pca_dim: int | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load unit-normalized embedding matrices aligned to `genes` for one species."""
    ensure_data_links()
    feat_dir = DATA_DIR / "features"
    raw_loaded: dict[str, tuple[dict[str, int], np.ndarray]] = {}
    all_genes: set[str] = set()

    for name in views:
        if name not in EMBEDDING_REGISTRY:
            raise KeyError(f"Unknown view '{name}'. Available: {sorted(EMBEDDING_REGISTRY)}")
        fname, col = EMBEDDING_REGISTRY[name]
        p = feat_dir / fname
        if not p.exists():
            continue
        df = pl.scan_parquet(p).filter(pl.col("species") == species).select(["gene_id", col]).collect()
        if df.height == 0:
            continue
        g_list, mat = _to_matrix(df, col)
        if pca_dim is not None and mat.shape[1] > pca_dim and mat.shape[0] > pca_dim:
            from sklearn.decomposition import TruncatedSVD

            mat = TruncatedSVD(n_components=pca_dim, random_state=0).fit_transform(mat).astype(np.float32)
            mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
        raw_loaded[name] = ({g: i for i, g in enumerate(g_list)}, mat)
        all_genes.update(g_list)

    if genes is None:
        genes = sorted(all_genes)

    aligned: dict[str, np.ndarray] = {}
    for name, (idx_map, mat) in raw_loaded.items():
        out = np.zeros((len(genes), mat.shape[1]), dtype=np.float32)
        for i, g in enumerate(genes):
            j = idx_map.get(g)
            if j is not None:
                out[i] = mat[j]
        aligned[name] = out
    return genes, aligned


def load_gene_sets(species: str, kind: str = "go") -> dict[str, set[str]]:
    """Load sparse clean term sets per gene (`go`, `go_prop`, `complexes`, `reactome`, `kegg`, `loc`, etc.)."""
    ensure_data_links()
    mapping = {
        "go": "go_clean.parquet",
        "go_prop": "go_prop_clean.parquet",
        "complexes": "complexes.parquet",
        "reactome": "reactome.parquet",
        "kegg": "kegg.parquet",
        "wikipathways": "wikipathways.parquet",
        "interpro": "interpro.parquet",
        "pfam": "pfam.parquet",
        "loc": "loc_clean.parquet",
        "loc_hpa": "loc_hpa.parquet",
        "loc_scer_gfp": "loc_scer_gfp.parquet",
        "uniprot_kw": "uniprot_kw.parquet",
        "ec": "ec.parquet",
        "rhea": "rhea.parquet",
        "ortho_groups": "ortho_groups.parquet",
    }
    p = DATA_DIR / "features" / mapping[kind]
    if not p.exists():
        return {}
    df = pl.scan_parquet(p).filter(pl.col("species") == species).select(["gene_id", "term"]).collect()
    sets: dict[str, set[str]] = {}
    for g, t in zip(df["gene_id"].to_list(), df["term"].to_list()):
        if g is not None and t is not None:
            sets.setdefault(g, set()).add(t)
    return sets


def load_pair_edges(species: str, kind: str = "ppi") -> dict[tuple[str, str], float]:
    """Load undirected biological pairwise evidence (`ppi`, `string`, `paralog`, `diamond`)."""
    ensure_data_links()
    feat_dir = DATA_DIR / "features"
    edges: dict[tuple[str, str], float] = {}
    if kind == "ppi":
        df = pl.scan_parquet(feat_dir / "ppi_physical_union_v3.parquet").filter(pl.col("species") == species).collect()
        for a, b in zip(df["gene_a"].to_list(), df["gene_b"].to_list()):
            if a != b:
                k = (a, b) if a < b else (b, a)
                edges[k] = 1.0
    elif kind == "string":
        df = pl.scan_parquet(feat_dir / "string_safe_v3.parquet").filter(pl.col("species") == species).collect()
        score_cols = [c for c in ("combined_score", "coexpression", "database", "neighborhood", "fusion", "cooccurrence") if c in df.columns]
        if not score_cols:
            score_cols = [c for c in df.columns if c not in ("species", "gene_a", "gene_b")]
        vals = df.select(pl.max_horizontal(score_cols)).to_series().to_numpy().astype(np.float32)
        vmax = float(np.nanmax(vals)) if len(vals) else 1.0
        scale = 1000.0 if vmax > 1.5 else 1.0
        for a, b, v in zip(df["gene_a"].to_list(), df["gene_b"].to_list(), vals):
            if a != b and np.isfinite(v) and v > 0:
                k = (a, b) if a < b else (b, a)
                edges[k] = max(edges.get(k, 0.0), float(v / scale))
    elif kind == "paralog":
        df = pl.scan_parquet(feat_dir / "paralog_ensembl.parquet").filter(pl.col("species") == species).collect()
        ia = df["identity_a"].fill_null(0.0).to_numpy()
        ib = df["identity_b"].fill_null(0.0).to_numpy()
        ident = np.maximum(ia, ib)
        scale = 100.0 if (len(ident) and float(np.nanmax(ident)) > 1.5) else 1.0
        ident = ident / scale
        for a, b, v in zip(df["gene_a"].to_list(), df["gene_b"].to_list(), ident):
            if a != b and v > 0:
                k = (a, b) if a < b else (b, a)
                edges[k] = max(edges.get(k, 0.0), float(v))
    elif kind == "diamond":
        df = pl.scan_parquet(feat_dir / "paralog_diamond.parquet").filter(pl.col("species") == species).collect()
        pid = df["pident"].fill_null(0.0).to_numpy()
        scale = 100.0 if (len(pid) and float(np.nanmax(pid)) > 1.5) else 1.0
        pid = pid / scale
        for a, b, v in zip(df["gene_a"].to_list(), df["gene_b"].to_list(), pid):
            if a != b and v > 0:
                k = (a, b) if a < b else (b, a)
                edges[k] = max(edges.get(k, 0.0), float(v))
    else:
        raise KeyError(f"Unknown edge kind '{kind}'")
    return edges


def load_perturb_matrices(
    names: Iterable[str],
) -> dict[str, dict[str, object]]:
    """Load single-gene / multi-context perturbation response matrices from `data/outcomes/`."""
    ensure_data_links()
    out_dir = DATA_DIR / "outcomes"
    loaded: dict[str, dict[str, object]] = {}
    for name in names:
        dp = out_dir / name
        if not dp.exists() or not (dp / "X.npy").exists():
            continue
        loaded[name] = {
            "X": np.load(dp / "X.npy", mmap_mode="r"),
            "obs": pl.read_parquet(dp / "obs.parquet") if (dp / "obs.parquet").exists() else None,
            "var": pl.read_parquet(dp / "var.parquet") if (dp / "var.parquet").exists() else None,
            "dir": dp,
        }
    return loaded
