"""Unified biological feature and thick perturbation loaders (strictly ID-free and CV3-safe)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import numpy as np
import polars as pl
from scipy import sparse

from sl.data import DATA_DIR, ensure_data_links, load_families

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
    # Frontier virtual-cell text/KG/perturbation FM (out-of-protocol reference)
    "cellgemma_gene": ("cellgemma_e4b_tokens.parquet", "gene"),
    "cellgemma_plus": ("cellgemma_e4b_tokens.parquet", "plus"),
    "cellgemma_minus": ("cellgemma_e4b_tokens.parquet", "minus"),
    "cellgemma_ple": ("cellgemma_e4b_tokens.parquet", "ple"),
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
    fit_genes: Iterable[str] | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load unit-normalized embedding matrices aligned to `genes` for one species.

    When `pca_dim` is set, `TruncatedSVD` is fit strictly on `fit_genes` (or split-0 / `"train"`
    orthogroup genes from `load_families()` for `species` when `fit_genes is None`), falling back
    to all rows only if families are unavailable or fewer than `pca_dim + 1` fit genes exist.
    """
    ensure_data_links()
    feat_dir = DATA_DIR / "features"
    raw_loaded: dict[str, tuple[dict[str, int], np.ndarray]] = {}
    all_genes: set[str] = set()

    fit_gene_set: set[str] | None = None
    if pca_dim is not None:
        if fit_genes is not None:
            fit_gene_set = set(fit_genes)
        else:
            try:
                fam = load_families()
                fit_gene_set = set(
                    fam.filter((pl.col("species") == species) & (pl.col("split") == "train"))["gene"].to_list()
                )
            except FileNotFoundError:
                fit_gene_set = None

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

            fit_idx = [i for i, g in enumerate(g_list) if g in fit_gene_set] if fit_gene_set else []
            fit_mat = mat[fit_idx] if len(fit_idx) >= pca_dim + 1 else mat
            svd = TruncatedSVD(n_components=pca_dim, random_state=0).fit(fit_mat)
            mat = svd.transform(mat).astype(np.float32)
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


class HumanCellContext:
    """Leak-free human cancer cell-line multi-omics context (basal expression, CN, somatic mutations).

    Standardization and cell-state SVD projections are fitted strictly on non-holdout (`train`)
    orthogroup genes so test/val orthogroup genes never leak into global statistics.
    """

    PAIR_DIM = 14
    STATE_DIM = 64

    def __init__(
        self,
        ex_z: np.ndarray,
        ex_pan: np.ndarray,
        ex_g2i: dict[str, int],
        cn_z: np.ndarray,
        cn_pan: np.ndarray,
        cn_g2i: dict[str, int],
        inact: sparse.csr_matrix | None,
        mut: sparse.csr_matrix | None,
        som_g2i: dict[str, int],
        cell_state: np.ndarray,
        alias_to_row: dict[str, int],
    ) -> None:
        self.ex_z = ex_z
        self.ex_pan = ex_pan
        self.ex_g2i = ex_g2i
        self.cn_z = cn_z
        self.cn_pan = cn_pan
        self.cn_g2i = cn_g2i
        self.inact = inact
        self.mut = mut
        self.som_g2i = som_g2i
        self.cell_state = cell_state  # (n_cells + 1, STATE_DIM), row 0 = pan-cancer zero
        self.alias_to_row = alias_to_row
        self._ctx_cache: dict[str, int] = {}

    def resolve_rows(self, contexts: Iterable[str]) -> np.ndarray:
        """Map context strings to cell-bank row indices (0 = unmapped/pan-cancer, 1..N = cell line)."""
        out = np.zeros(len(contexts) if hasattr(contexts, "__len__") else 0, dtype=np.int32)
        ctx_list = list(contexts)
        if len(out) != len(ctx_list):
            out = np.zeros(len(ctx_list), dtype=np.int32)
        for i, c in enumerate(ctx_list):
            if c not in self._ctx_cache:
                ci = 0
                if isinstance(c, str) and "|ACH-" in c:
                    ci = self.alias_to_row.get(c.split("|")[1].strip(), 0)
                if ci == 0 and isinstance(c, str):
                    k = re.sub(r"[^A-Z0-9]", "", c.split("|")[0].upper())
                    ci = self.alias_to_row.get(k, 0)
                    if ci == 0 and k.startswith("NCI") and len(k) > 4:
                        ci = self.alias_to_row.get(k[3:], 0)
                self._ctx_cache[c] = ci
            out[i] = self._ctx_cache[c]
        return out

    def extract_pair_features(
        self,
        contexts: list[str],
        genes_a: list[str],
        genes_b: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly symmetric `(N, 14)` pair cell-omics scalars and `(N, 64)` cell-state vectors.

        Pair scalars:
          0: min(expr_z), 1: mean(expr_z), 2: |expr_z_a - expr_z_b|, 3: expr_z_a * expr_z_b,
          4: min(expr_delta_vs_pan), 5: mean(expr_delta_vs_pan),
          6: min(cn_z), 7: mean(cn_z), 8: |cn_z_a - cn_z_b|,
          9: max(inact), 10: inact_a + inact_b, 11: max(mut), 12: mut_a + mut_b, 13: has_cell.
        """
        n = len(genes_a)
        feats = np.zeros((n, self.PAIR_DIM), dtype=np.float32)
        c_rows = self.resolve_rows(contexts)
        has_c = c_rows > 0
        feats[:, 13] = has_c.astype(np.float32)
        x0_rows = c_rows - 1

        # Expression (cell-specific z + cell-vs-pan-cancer deviation for context switching!)
        ea_i = np.array([self.ex_g2i.get(g, -1) for g in genes_a], dtype=np.int32)
        eb_i = np.array([self.ex_g2i.get(g, -1) for g in genes_b], dtype=np.int32)
        ve = (ea_i >= 0) & (eb_i >= 0)
        if ve.any():
            vi = np.flatnonzero(ve)
            vai, vbi = ea_i[vi], eb_i[vi]
            pa, pb = self.ex_pan[vai], self.ex_pan[vbi]
            va, vb = pa.copy(), pb.copy()
            hc = x0_rows[vi] >= 0
            if hc.any():
                hi = np.flatnonzero(hc)
                cr = x0_rows[vi[hi]]
                ca = self.ex_z[cr, vai[hi]]
                cb = self.ex_z[cr, vbi[hi]]
                oka, okb = np.isfinite(ca), np.isfinite(cb)
                va[hi[oka]] = ca[oka]
                vb[hi[okb]] = cb[okb]
            da, db = va - pa, vb - pb
            feats[vi, 0] = np.minimum(va, vb)
            feats[vi, 1] = 0.5 * (va + vb)
            feats[vi, 2] = np.abs(va - vb)
            feats[vi, 3] = np.clip(va * vb, -8.0, 8.0)
            feats[vi, 4] = np.minimum(da, db)
            feats[vi, 5] = 0.5 * (da + db)

        # Copy number
        ca_i = np.array([self.cn_g2i.get(g, -1) for g in genes_a], dtype=np.int32)
        cb_i = np.array([self.cn_g2i.get(g, -1) for g in genes_b], dtype=np.int32)
        vc = (ca_i >= 0) & (cb_i >= 0)
        if vc.any():
            vi = np.flatnonzero(vc)
            vai, vbi = ca_i[vi], cb_i[vi]
            va, vb = self.cn_pan[vai].copy(), self.cn_pan[vbi].copy()
            hc = x0_rows[vi] >= 0
            if hc.any():
                hi = np.flatnonzero(hc)
                cr = x0_rows[vi[hi]]
                ca = self.cn_z[cr, vai[hi]]
                cb = self.cn_z[cr, vbi[hi]]
                oka, okb = np.isfinite(ca), np.isfinite(cb)
                va[hi[oka]] = ca[oka]
                vb[hi[okb]] = cb[okb]
            feats[vi, 6] = np.minimum(va, vb)
            feats[vi, 7] = 0.5 * (va + vb)
            feats[vi, 8] = np.abs(va - vb)

        # Somatic inactivation & damaging mutations in the exact cell line
        if self.inact is not None and has_c.any():
            hi = np.flatnonzero(has_c)
            cr = x0_rows[hi]
            sa = np.array([self.som_g2i.get(genes_a[i], -1) for i in hi], dtype=np.int32)
            sb = np.array([self.som_g2i.get(genes_b[i], -1) for i in hi], dtype=np.int32)
            ia_v = np.zeros(len(hi), dtype=np.float32)
            ib_v = np.zeros(len(hi), dtype=np.float32)
            ma = sa >= 0
            mb = sb >= 0
            if ma.any():
                ia_v[ma] = np.asarray(self.inact[cr[ma], sa[ma]]).ravel() > 0
            if mb.any():
                ib_v[mb] = np.asarray(self.inact[cr[mb], sb[mb]]).ravel() > 0
            feats[hi, 9] = np.maximum(ia_v, ib_v)
            feats[hi, 10] = ia_v + ib_v
            if self.mut is not None:
                mua = np.zeros(len(hi), dtype=np.float32)
                mub = np.zeros(len(hi), dtype=np.float32)
                if ma.any():
                    mua[ma] = np.asarray(self.mut[cr[ma], sa[ma]]).ravel() > 0
                if mb.any():
                    mub[mb] = np.asarray(self.mut[cr[mb], sb[mb]]).ravel() > 0
                feats[hi, 11] = np.maximum(mua, mub)
                feats[hi, 12] = mua + mub

        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        return feats, self.cell_state[c_rows]

    def extract_gene_features(self, context: str, gene: str) -> dict[str, float | bool | None]:
        """Return leak-free single-gene multi-omics observations for one `(context, gene)`."""
        c_row = int(self.resolve_rows([context])[0])
        has_cell = c_row > 0
        x0_row = c_row - 1

        expr_z: float | None = None
        expr_delta: float | None = None
        ei = self.ex_g2i.get(gene, -1)
        if ei >= 0:
            pan = float(self.ex_pan[ei])
            val = pan
            if has_cell:
                cv = float(self.ex_z[x0_row, ei])
                if np.isfinite(cv):
                    val = cv
            if np.isfinite(val):
                expr_z = val
                expr_delta = val - pan if np.isfinite(pan) else 0.0

        cn_z: float | None = None
        ci = self.cn_g2i.get(gene, -1)
        if ci >= 0:
            val = float(self.cn_pan[ci])
            if has_cell:
                cv = float(self.cn_z[x0_row, ci])
                if np.isfinite(cv):
                    val = cv
            if np.isfinite(val):
                cn_z = val

        somatic_inact: float | None = None
        somatic_mut: float | None = None
        if has_cell and self.inact is not None:
            si = self.som_g2i.get(gene, -1)
            if si >= 0:
                somatic_inact = float(self.inact[x0_row, si] > 0)
                if self.mut is not None:
                    somatic_mut = float(self.mut[x0_row, si] > 0)

        return {
            "has_cell_context": has_cell,
            "expr_z": expr_z,
            "expr_delta": expr_delta,
            "cn_z": cn_z,
            "somatic_inact": somatic_inact,
            "somatic_mut": somatic_mut,
        }


def load_human_cell_context(train_genes: set[str] | None = None) -> HumanCellContext:
    """Load leak-free human cell-line expression, copy-number, and somatic mutation context."""
    from sklearn.decomposition import TruncatedSVD

    ensure_data_links()
    if train_genes is None:
        fam = load_families()
        train_genes = set(
            fam.filter((pl.col("species") == "human") & (pl.col("split") == "train"))["gene"].to_list()
        )

    z = np.load(DATA_DIR / "x0_human.npz", allow_pickle=True)
    x0_ids = [str(x) for x in z["ids"]]
    n_x0 = len(x0_ids)
    id_to_row = {mid: i + 1 for i, mid in enumerate(x0_ids)}
    alias_to_row: dict[str, int] = dict(id_to_row)

    for vname in ("depmap_26q1", "demeter2", "projectscore"):
        op = DATA_DIR / "outcomes" / vname / "obs.parquet"
        if not op.exists():
            continue
        od = pl.read_parquet(op)
        for r in od.iter_rows(named=True):
            mid = str(r.get("ModelID") or "").strip()
            ri = id_to_row.get(mid)
            if ri is None:
                continue
            for col in ("CellLineName", "StrippedCellLineName", "cell"):
                v = r.get(col)
                if v:
                    k = re.sub(r"[^A-Z0-9]", "", str(v).upper())
                    if k:
                        alias_to_row.setdefault(k, ri)
                        if k.startswith("NCI") and len(k) > 4:
                            alias_to_row.setdefault(k[3:], ri)

    ex_genes = [str(g) for g in z["expression_genes"]]
    ex_g2i = {g: i for i, g in enumerate(ex_genes)}
    ex_raw = np.asarray(z["expression_values"], dtype=np.float32)
    ex_tr = [i for i, g in enumerate(ex_genes) if g in train_genes]
    if len(ex_tr) < 16:
        ex_tr = list(range(len(ex_genes)))
    ex_tr_v = ex_raw[:, ex_tr]
    ex_fin_v = ex_tr_v[np.isfinite(ex_tr_v)]
    ex_mu = float(ex_fin_v.mean()) if len(ex_fin_v) else 0.0
    ex_sd = max(float(ex_fin_v.std()), 1e-4) if len(ex_fin_v) else 1.0
    ex_z = np.where(np.isfinite(ex_raw), np.clip((ex_raw - ex_mu) / ex_sd, -4.0, 4.0), np.nan).astype(np.float32)
    ex_pan = np.nan_to_num(np.nanmean(ex_z, axis=0), nan=0.0).astype(np.float32)

    ex_sub = np.nan_to_num(ex_z[:, ex_tr], nan=0.0)
    ex_sub -= ex_sub.mean(axis=0, keepdims=True)
    k_ex = min(32, ex_sub.shape[0] - 1, ex_sub.shape[1] - 1)
    st_ex = np.zeros((n_x0 + 1, 32), dtype=np.float32)
    if k_ex >= 4:
        p = TruncatedSVD(n_components=k_ex, random_state=0).fit_transform(ex_sub).astype(np.float32)
        p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
        st_ex[1:, :k_ex] = p

    cn_genes = [str(g) for g in z["copy_number_genes"]]
    cn_g2i = {g: i for i, g in enumerate(cn_genes)}
    cn_raw = np.asarray(z["copy_number_values"], dtype=np.float32)
    cn_tr = [i for i, g in enumerate(cn_genes) if g in train_genes]
    if len(cn_tr) < 16:
        cn_tr = list(range(len(cn_genes)))
    cn_tr_v = cn_raw[:, cn_tr]
    cn_fin_v = cn_tr_v[np.isfinite(cn_tr_v)]
    cn_mu = float(cn_fin_v.mean()) if len(cn_fin_v) else 1.0
    cn_sd = max(float(cn_fin_v.std()), 1e-4) if len(cn_fin_v) else 1.0
    cn_z = np.where(np.isfinite(cn_raw), np.clip((cn_raw - cn_mu) / cn_sd, -4.0, 4.0), np.nan).astype(np.float32)
    cn_pan = np.nan_to_num(np.nanmean(cn_z, axis=0), nan=0.0).astype(np.float32)

    cn_sub = np.nan_to_num(cn_z[:, cn_tr], nan=0.0)
    cn_sub -= cn_sub.mean(axis=0, keepdims=True)
    k_cn = min(16, cn_sub.shape[0] - 1, cn_sub.shape[1] - 1)
    st_cn = np.zeros((n_x0 + 1, 16), dtype=np.float32)
    if k_cn >= 4:
        p = TruncatedSVD(n_components=k_cn, random_state=0).fit_transform(cn_sub).astype(np.float32)
        p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
        st_cn[1:, :k_cn] = p

    # Somatic inactivation + damaging mutations aligned to x0_ids
    inact_aligned: sparse.csr_matrix | None = None
    mut_aligned: sparse.csr_matrix | None = None
    som_g2i: dict[str, int] = {}
    st_som = np.zeros((n_x0 + 1, 16), dtype=np.float32)
    ccle_dir = DATA_DIR / "evo" / "ccle_depmap"
    if (ccle_dir / "units.parquet").exists() and (ccle_dir / "inact.npz").exists():
        cu = pl.read_parquet(ccle_dir / "units.parquet")["unit"].to_list()
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        som_g2i = {g: i for i, g in enumerate(cg)}
        inact_raw = sparse.load_npz(ccle_dir / "inact.npz").tocsr()
        mut_raw = sparse.load_npz(ccle_dir / "mut_dam.npz").tocsr() if (ccle_dir / "mut_dam.npz").exists() else None
        u2r = {str(u): i for i, u in enumerate(cu)}
        # Build (n_x0, n_som_genes) aligned matrices
        src_rows, dst_rows = [], []
        for idx, mid in enumerate(x0_ids):
            ri = u2r.get(mid)
            if ri is not None:
                src_rows.append(ri)
                dst_rows.append(idx)
        if src_rows:
            sel_mat = sparse.csr_matrix(
                (np.ones(len(src_rows), dtype=np.float32), (dst_rows, src_rows)),
                shape=(n_x0, inact_raw.shape[0]),
            )
            inact_aligned = (sel_mat @ inact_raw).tocsr()
            if mut_raw is not None:
                mut_aligned = (sel_mat @ mut_raw).tocsr()
            som_tr = [i for i, g in enumerate(cg) if g in train_genes]
            if len(som_tr) >= 16:
                comb = inact_aligned[:, som_tr].astype(np.float32)
                if mut_aligned is not None:
                    comb = comb + 0.5 * mut_aligned[:, som_tr].astype(np.float32)
                k_s = min(16, comb.shape[0] - 1, comb.shape[1] - 1)
                if k_s >= 4:
                    p = TruncatedSVD(n_components=k_s, random_state=0).fit_transform(comb).astype(np.float32)
                    p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
                    st_som[1:, :k_s] = p

    cell_state = np.concatenate([st_ex, st_cn, st_som], axis=1).astype(np.float32)
    cell_state[0] = 0.0
    return HumanCellContext(
        ex_z=ex_z,
        ex_pan=ex_pan,
        ex_g2i=ex_g2i,
        cn_z=cn_z,
        cn_pan=cn_pan,
        cn_g2i=cn_g2i,
        inact=inact_aligned,
        mut=mut_aligned,
        som_g2i=som_g2i,
        cell_state=cell_state,
        alias_to_row=alias_to_row,
    )
