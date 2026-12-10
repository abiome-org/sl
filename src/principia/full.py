"""Full-data sidecar: every remaining leak-free pure-biology source for Principia v2.

The full sidecar is a superset of the physical-interactome sidecar. Beside its modalities
and split-0 binding edges it adds annotation, expression, phylogenetic, and population
gene features; Hours, double-perturbation, viability, and monotherapy cohorts; tumor and
population co-inactivation cohorts; paralog, genomic-context, and conserved-adjacency
relations; curated mutant phenotypes; and a Dollo-loss clade set in ``evo/``. Every
supervised target, edge endpoint, and fitted transform uses frozen SLB split 0 and legacy
effective split 0 genes only, and every source file is allowlisted and hashed.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from .blocklist import assert_path_allowed
from .corpus import (
    _DATA, _FORMAT, _PHYS_FILES, _SIDECAR_EVO_CLADES, _SOURCES, DATA_V2_DIR, PureBioStore, _arrays, _Builder,
    _cell_key, _expr_block, _localization_block, _numeric_block, _phys_parts, _save, _select_readouts,
    _write_json,
)

FULL_SIDECAR_DIR = Path(__file__).resolve().parents[2] / "data" / "principia_v2_full_sidecar"

# Raw expression atlases beyond the phys sidecar's 14; the *_svd tables are upstream
# all-gene fits of these same atlases and stay unread. dmel_fca_full is the cell-type
# resolution of the tissue-level dmel_fca atlas in the phys set.
_EXPR_FULL = (
    "cele_packer2019", "dmel_embryo_sc", "dmel_fca_full", "dmel_flyatlas2", "dmel_modencode",
    "fantom", "fantom_mouse", "hpa_brain", "hpa_immune", "hpa_mouse_brain", "hsap_blueprint",
    "hsap_dev", "hsap_hdbr", "mmus_dev", "scer_diauxic", "scer_isolates", "scer_meiosis",
    "scer_translation", "spom_abundance", "tms",
)
# Per-gene numeric tables: feature file -> modality group.
_NUMERIC_FULL = {
    "gene_stability": "abundance", "ortho_stats": "ortho",
    "paralog_age": "paralog", "paralog_family_stats": "paralog",
}
# Curated membership vocabularies: modality name -> (feature file, row filter or None).
# GO keeps biological process and molecular function from the IGI-scrubbed propagated
# table; cellular component comes from the consensus localization block instead.
_TERMS = {
    "ann_go": ("go_prop_clean", pl.col("aspect").is_in(["P", "F"])),
    "ann_complexes": ("complexes", None), "ann_cofactor": ("cofactor", None),
    "ann_ec": ("ec", None), "ann_rhea": ("rhea", None), "ann_kegg": ("kegg", None),
    "ann_reactome": ("reactome", None), "ann_wikipathways": ("wikipathways", None),
    "ann_uniprot_kw": ("uniprot_kw", None), "ann_uniprot_pathway": ("uniprot_pathway", None),
    "ann_orthogroups": ("ortho_groups", None),
}
# Phylogenetic absence profiles per focal species: the broadest tree of each orthology
# source (the narrower nested trees of one source are column subsets of its broadest).
_PHYLO = {
    "human": ("phylo_human_odb_eukaryota", "phylo_human_eukaryota", "phylo_human_ensembl"),
    "scer": ("phylo_scer_odb_eukaryota", "phylo_scer_eukaryota", "fungi_scer", "y1000_scer"),
    "spom": ("phylo_spom_odb_eukaryota", "phylo_spom_eukaryota", "fungi_spom"),
    "cele": ("phylo_cele_odb_eukaryota", "phylo_cele_eukaryota"),
    "dmel": ("phylo_dmel_metazoa",),
    "mmus": ("phylo_mmus_mammalia",),
    "bsub": ("phylo_bsub_bacteria",),
}
_SYNTENY = ("broken", "lowwga", "multi", "weak")
_GNOMAD = ("sv_lof_ac", "sv_lof_het", "sv_lof_homalt", "cnv_del_carriers")
# Dense blocks wider than this are standardized on split 0 and randomly projected.
_MAX_EXACT, _RP_DIMS = 512, 256
# Pair relations of the seconds primitive; physical binding stays relation 0.
RELATIONS = ("physical", "paralog", "context", "synteny")

# Single-gene (and split-0 double) transcriptome or proteome perturbation cohorts. Mode
# IDs follow the base store: 0 knockout, 1 knockdown, 2 activation; "modality" reads the
# per-row CREEDS modality.
_HOURS_FULL = {
    "kemmeren2014_deleteome": 0, "hu2007_tf_deletions": 0, "hughes2000_rosetta": 0,
    "mnaimneh2004_tet": 1, "oeztuerk2022_pombe_proteome": 0, "spom_kinase_deletions_nitrogen": 0,
    "holstege_doubles": 0, "invivo_brain_gene": 0, "creeds_human": "modality", "creeds_mouse": "modality",
}
_CREEDS_MODES = {"ko": 0, "kd": 1, "oe": 2}
# Base Hours screens whose double-perturbation rows the base store drops.
_DOUBLES = ("norman2019", "wessels2023", "adamson2016")
_HOURS_MIN_ROWS, _MIN_GENES = 8, 64

_ORCS = {"orcs_human": "human", "orcs_mouse": "mmus", "orcs_yeast": "scer"}
_GEMS = {"human_gem": "human", "yeast_gem": "scer", "pombe_gem": "spom", "worm_gem": "cele",
         "fruitfly_gem": "dmel", "mouse_gem": "mmus"}
# Monotherapy screens: value column and its neutral (no-effect) value.
_PHARM = {
    "prism_primary_19q4": ("lfc", 0.0), "prism_secondary_19q4": ("auc", 1.0),
    "gdsc1": ("auc", 1.0), "gdsc2": ("auc", 1.0), "ctrpv2": ("auc", 1.0),
    "gcsi": ("auc", 1.0), "ccle_pharm": ("auc", 1.0),
}
_DRUG_MODE = 3
# Curated loss-of-function mutant phenotypes: species, term column, row filter.
_PHENO = {
    "sgd_phenotypes": ("scer", "phenotype", pl.col("mutant_type") == "null"),
    "pombase_phenotypes": ("spom", "fypo_id",
                           pl.col("is_deletion").fill_null(False) & (pl.col("allele_type") == "deletion")),
    "wormbase_phenotypes": ("cele", "phenotype_id",
                            pl.col("observed").fill_null(False) & pl.col("perturbation").is_in(["rnai", "variation"])),
    "impc_phenotypes": ("mmus", "mp_id", pl.col("zygosity") == "homozygote"),
}
_PHENO_MIN_POS, _PHENO_MAX_PREVALENCE, _PHENO_MAX_TERMS = 10, 0.5, 512
# Co-inactivation cohorts: species, binary unit-by-gene event matrix, stratum columns.
_TRANS = {
    "pcawg_wgs": ("human", "inact", ("cancer", "wgd")),
    "metabric": ("human", "inact", ("cancer", "wgd")),
    "msk_impact": ("human", "inact", ("cancer", "panel")),
    "ccle_depmap": ("human", "inact", ("lineage",)),
    "kg_human": ("human", "lofall_any", ("super_pop",)),
    "cendr_cele": ("cele", "lof", ("cluster",)),
    "jeffares2015_spom": ("spom", "lof", ("cluster",)),
    "peter2018_scer": ("scer", "lof_any", ("clade",)),
}
# Dollo-loss clades for evo/: the evo sidecar set plus the broadest tree of each further
# orthology source with at most 3,000 branches, which bounds the shared (clade x branch)
# embedding table at the base store's widest clade.
EVO_CLADES = {
    **_SIDECAR_EVO_CLADES,
    "human_eukaryota": ("human", "loss_human_eukaryota"),
    "human_ensembl": ("human", "loss_human_ensembl"),
    "mmus_mammalia": ("mmus", "loss_mmus_mammalia"),
    "scer_eukaryota": ("scer", "loss_scer_eukaryota"),
    "scer_fungi_myr": ("scer", "fungi_scer_loss"),
    "scer_wgd": ("scer", "wgd_scer_loss"),
    "spom_eukaryota": ("spom", "loss_spom_eukaryota"),
    "spom_fungi_myr": ("spom", "fungi_spom_loss"),
    "cele_eukaryota": ("cele", "loss_cele_eukaryota"),
}


def full_sources() -> frozenset[Path]:
    """Every file the full builder may read beyond the base store's own sources."""
    def feat(name):
        return _DATA / f"features/{name}.parquet"

    def out(name, *files):
        return {_DATA / f"outcomes/{name}/{f}" for f in files}

    def evo(name, *files):
        return {_DATA / f"evo/{name}/{f}" for f in files}

    paths = {feat(f) for f in (
        *_PHYS_FILES, "loc_clean", "paralog_ensembl", "paralog_diamond", "string_safe_v3", "ortho_pairs",
        *(f"expr_{a}" for a in _EXPR_FULL), *_NUMERIC_FULL, *(f for f, _ in _TERMS.values()),
    )}
    for name in (*_HOURS_FULL, *_DOUBLES, *_ORCS, "horlbeck2016_k562", "depmap_26q1"):
        paths |= out(name, "obs.parquet", "var.parquet", "X.npy")
    paths |= out("costanzo2016_smf", "table.parquet") | out("essentiality_calls", "table.parquet")
    for name in _GEMS:
        paths |= out(name, "ko.parquet")
    for name in (*_PHARM, *_PHENO):
        paths |= out(name, "table.parquet")
    for sources in _PHYLO.values():
        for name in sources:
            paths |= evo(name, "genes.parquet", "absent.npz")
    paths |= evo("synteny_human", "genes.parquet", *(f"{m}.npz" for m in _SYNTENY))
    paths |= evo("gnomad_human", "genes.parquet", *(f"{m}.npz" for m in _GNOMAD))
    paths |= evo("synteny_pairs_human", "pairs_adjacency.parquet")
    for name, (_, matrix, _) in _TRANS.items():
        paths |= evo(name, "genes.parquet", "units.parquet", f"{matrix}.npz")
    for _, source in EVO_CLADES.values():
        paths |= evo(source, "genes.parquet", "units.parquet", "loss.npz", "atrisk.npz", "loss_ml.npz")
    return frozenset(paths)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 23):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_digest(meta: dict) -> str:
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


class _FullBuilder(_Builder):
    """The base builder with the full allowlist, the rebuilt-source allowance, and hashing."""

    def __init__(self, out: Path, base: PureBioStore):
        super().__init__(out)
        self.allowed = full_sources()
        self.hashes: dict[str, str] = {}
        # New cohorts take IDs after the base store's; base names keep their IDs.
        self.cohorts = dict(base.manifest["cohorts"])
        self.base_cohorts = frozenset(self.cohorts)
        self.cell_idx = base.manifest["cells"]["aliases"]
        self.base_hours = base.manifest["hours"]
        self.skipped: dict[str, str] = {}

    def source(self, path: Path) -> Path:
        path = Path(path)
        assert_path_allowed(path, allow_rebuilt=True)
        if path not in self.allowed and path not in _SOURCES:
            raise ValueError(f"Full-data source is not explicitly allowlisted: {path}")
        resolved = path.resolve()
        key = str(path.relative_to(_DATA))
        if key not in self.hashes:
            self.hashes[key] = _sha256(resolved)
        self.sources[path] = resolved
        return resolved

    def new_cohort(self, name: str) -> int:
        if name in self.base_cohorts:
            raise ValueError(f"Full-data cohort {name!r} would reuse a base cohort name")
        return self.cohort(name)

    def cell(self, value) -> int:
        return self.cell_idx.get(_cell_key(value), -1)

    def skip(self, name: str, reason: str) -> None:
        print(f"  skipped {name}: {reason}")
        self.skipped[name] = reason


def _projected_block(builder: _FullBuilder, name: str, group: str, parts) -> None:
    """A dense gene block from one or more (gene IDs, values) sources.

    Blocks up to _MAX_EXACT columns are concatenated and standardized by the modality
    fit. Wider ones are standardized per column on split-0 genes and projected with a
    name-seeded Gaussian matrix to _RP_DIMS, one source at a time so no full-width
    matrix is held; a gene absent from a source sits at that source's split-0 mean."""
    gids = np.unique(np.concatenate([g[g >= 0] for g, _ in parts]))
    pos = np.full(builder.gene_split.shape[0], -1, dtype=np.int64)
    pos[gids] = np.arange(len(gids))
    width = sum(v.shape[1] for _, v in parts)
    exact = width <= _MAX_EXACT
    out = np.full((len(gids), width if exact else _RP_DIMS), np.nan if exact else 0.0, dtype=np.float32)
    measured = np.zeros(len(gids), dtype=bool)
    col = 0
    for k, (g, v) in enumerate(parts):
        ok = g >= 0
        _, first = np.unique(g[ok], return_index=True)
        rows = np.flatnonzero(ok)[first]
        rows = rows[np.isfinite(v[rows]).any(1)]
        target = pos[g[rows]]
        measured[target] = True
        if exact:
            out[target, col:col + v.shape[1]] = v[rows]
        else:
            x = v[rows].astype(np.float32)
            fit = builder.train(g[rows])
            builder.check_targets(f"fit/{name}_rp{k}", g[rows][fit])
            sample = x[fit]
            valid = np.isfinite(sample)
            n = valid.sum(0).clip(1)
            mu = np.where(valid, sample, 0).sum(0) / n
            sd = np.sqrt(np.where(valid, (sample - mu) ** 2, 0).sum(0) / n)
            sd[sd < 1e-6] = 1
            z = np.nan_to_num((x - mu) / sd, nan=0.0)
            proj = np.random.default_rng(zlib.crc32(f"{name}:{k}".encode())).standard_normal(
                (v.shape[1], _RP_DIMS)).astype(np.float32) / np.sqrt(width)
            out[target] += z @ proj
        col += v.shape[1]
    out[~measured] = np.nan
    builder.modality(name, group, gids, out)
    if not exact:
        builder.meta["modalities"][name]["projected_from"] = int(width)


def _term_block(builder: _FullBuilder, name: str, t: pl.DataFrame) -> None:
    """Membership vocabulary weighted by split-0 IDF, exact or randomly projected.

    Each term's projection vector is seeded by its own name, so a term's embedding does
    not depend on which other terms exist; genes absent from the table stay missing."""
    gids = builder.map(t["species"].to_list(), t["gene_id"].to_list())
    keep = gids >= 0
    terms, term = np.unique(np.asarray(t["term"].to_list(), dtype=object)[keep].astype(str),
                            return_inverse=True)
    uniq, gi = np.unique(gids[keep], return_inverse=True)
    mat = sparse.csr_matrix((np.ones(len(gi), dtype=np.float32), (gi, term)), shape=(len(uniq), len(terms)))
    mat.data[:] = 1
    fit = builder.train(uniq)
    builder.check_targets(f"fit/{name}_idf", uniq[fit])
    idf = (np.log((fit.sum() + 1) / (np.asarray(mat[fit].sum(0)).ravel() + 1)) + 1).astype(np.float32)
    mat = sparse.csr_matrix(mat.multiply(idf[None, :]))
    if len(terms) <= _MAX_EXACT:
        builder.modality(name, "annotation", uniq, mat.toarray(), columns=terms.tolist())
    else:
        vec = np.stack([np.random.default_rng(zlib.crc32(x.encode())).standard_normal(_RP_DIMS)
                        for x in terms]).astype(np.float32)
        proj = np.asarray(mat @ vec, dtype=np.float32)
        proj /= np.linalg.norm(proj, axis=1, keepdims=True).clip(1e-6)
        builder.modality(name, "annotation", uniq, proj)
    builder.meta["modalities"][name]["terms"] = int(len(terms))


def _features(builder: _FullBuilder) -> None:
    for atlas in _EXPR_FULL:
        _expr_block(builder, f"expr_{atlas}")
    for file, group in _NUMERIC_FULL.items():
        _numeric_block(builder, file, file, group)
    for name, (file, row_filter) in _TERMS.items():
        columns = ["species", "gene_id", "term", *(["aspect"] if row_filter is not None else [])]
        t = builder.read(_DATA / f"features/{file}.parquet", columns)
        _term_block(builder, name, t if row_filter is None else t.filter(row_filter))
    loc = builder.read(_DATA / "features/loc_clean.parquet", ["species", "gene_id", "term", "value"])
    _localization_block(builder, "loc_consensus", loc, loc["value"].to_numpy())

    def matrix(name: str, species: str, file: str = "absent"):
        genes = builder.read(_DATA / f"evo/{name}/genes.parquet", ["gene"])["gene"].to_list()
        m = sparse.load_npz(builder.source(_DATA / f"evo/{name}/{file}.npz"))
        if m.shape[1] != len(genes):
            raise ValueError(f"{name}: {file} axes do not match their gene annotation")
        return builder.map([species] * len(genes), genes), m.T.toarray().astype(np.float32)

    for species, sources in _PHYLO.items():
        _projected_block(builder, f"phylo_{species}", "phylo", [matrix(s, species) for s in sources])
        builder.meta["modalities"][f"phylo_{species}"]["sources"] = list(sources)
    _projected_block(builder, "synteny_human", "phylo", [matrix("synteny_human", "human", m) for m in _SYNTENY])
    # gnomAD SV loss-of-function and deletion carrier counts per population (log scale).
    parts = [matrix("gnomad_human", "human", m) for m in _GNOMAD]
    _projected_block(builder, "popgen_gnomad_sv", "popgen", [(g, np.log1p(np.clip(v, 0, None))) for g, v in parts])


def _relation_edges(builder: _FullBuilder, n_genes: int):
    """Split-0 paralog, genomic-context, and conserved-adjacency edges, strength 1-4."""
    def edges(t: pl.DataFrame, strength: np.ndarray, relation: int):
        a = builder.map(t["species"].to_list(), t["gene_a"].to_list())
        b = builder.map(t["species"].to_list(), t["gene_b"].to_list())
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keep = (lo >= 0) & (lo != hi) & builder.train(lo) & builder.train(hi)
        # Strongest evidence first, so deduplication keeps each pair's best strength.
        order = np.flatnonzero(keep)[np.argsort(-strength[keep], kind="stable")]
        _, first = np.unique(lo[order].astype(np.int64) * n_genes + hi[order], return_index=True)
        sel = np.sort(order[first])
        builder.check_targets(f"relation/{RELATIONS[relation]}", lo[sel], hi[sel])
        return lo[sel], hi[sel], strength[sel], np.full(len(sel), relation, dtype=np.int8)

    def bins(x: np.ndarray, cuts) -> np.ndarray:
        return (1 + np.searchsorted(np.asarray(cuts), np.nan_to_num(x, nan=-np.inf), side="right")).astype(np.int8)

    # Paralogs: Ensembl Compara trees plus reciprocal DIAMOND hits for B. subtilis, which
    # Compara lacks. Compara's gene_split rows are fragments of one gene, not paralogs.
    # Both identity columns are fractions.
    t = builder.read(_DATA / "features/paralog_ensembl.parquet",
                     ["species", "gene_a", "gene_b", "homology_type", "identity_max"])
    t = t.filter(pl.col("homology_type").is_in(["within_species_paralog", "other_paralog"]))
    d = builder.read(_DATA / "features/paralog_diamond.parquet",
                     ["species", "gene_a", "gene_b", "pident", "evalue", "cov_a", "cov_b", "both_dirs"])
    d = d.filter((pl.col("species") == "bsub") & (pl.col("evalue") <= 1e-10) & pl.col("both_dirs")
                 & (pl.col("cov_a") >= 0.5) & (pl.col("cov_b") >= 0.5))
    para = pl.concat([
        t.select("species", "gene_a", "gene_b", pl.col("identity_max").cast(pl.Float64).alias("ident")),
        d.select("species", "gene_a", "gene_b", pl.col("pident").cast(pl.Float64).alias("ident")),
    ])
    out = [edges(para, bins(para["ident"].to_numpy(), (0.3, 0.5, 0.7)), 1)]
    # Genomic context: STRING neighborhood, fusion, and co-occurrence channels only (no text
    # mining, curated databases, or experiments), at medium confidence or better.
    s = builder.read(_DATA / "features/string_safe_v3.parquet", ["species", "gene_a", "gene_b", "safe"])
    s = s.filter(pl.col("safe") >= 400)
    out.append(edges(s, bins(s["safe"].to_numpy().astype(float), (550, 700, 900)), 2))
    # Conserved adjacency: human neighbor pairs kept adjacent in >= 90% of the >= 20
    # mammalian genomes that carry both genes.
    a = builder.read(_DATA / "evo/synteny_pairs_human/pairs_adjacency.parquet",
                     ["species", "gene_a", "gene_b", "n_both_mammalia", "n_adj_mammalia"])
    a = a.with_columns((pl.col("n_adj_mammalia") / pl.col("n_both_mammalia").clip(1)).alias("frac"))
    a = a.filter((pl.col("n_both_mammalia") >= 20) & (pl.col("frac") >= 0.9))
    out.append(edges(a, bins(a["frac"].to_numpy(), (0.95, 0.98, 0.995)), 3))
    return out


def _hours(builder: _FullBuilder) -> dict:
    meta = {}

    def shard(name, cohort, mode, x, rows, cols, gids, target, target_b, row_modes, obs):
        """Write one Hours shard; cohort is a new cohort name or a base cohort ID."""
        if len(rows) < _HOURS_MIN_ROWS or len(cols) < _MIN_GENES:
            builder.skip(f"hours/{name}", f"{len(rows)} split-0 perturbation rows and {len(cols)} split-0 "
                                          f"readout genes (minimum {_HOURS_MIN_ROWS} and {_MIN_GENES})")
            return
        rows, order, values, summary, ntop, width = _select_readouts(x, rows, cols, gids)
        second = target_b[rows]
        builder.check_targets(f"hours/{name}", target[rows], second[second >= 0], order[order >= 0])
        arrays = {"target": target[rows], "readout_genes": order, "values": values,
                  "cell": np.asarray([builder.cell(obs["cell"][int(r)]) for r in rows], dtype=np.int32),
                  "source_rows": rows.astype(np.int32), "summary": summary}
        if (second >= 0).any():
            arrays["target_b"] = second
        if row_modes is not None:
            arrays["mode"] = row_modes[rows]
        _save(builder.out / f"hours_{name}.pt", **arrays)
        meta[name] = {"cohort_id": builder.new_cohort(cohort) if isinstance(cohort, str) else cohort,
                      "mode": mode, "rows": len(rows), "genes": len(gids), "top": ntop,
                      "negative_pool": width - ntop, "measured_readouts": int((order >= 0).sum()),
                      "double_rows": int((second >= 0).sum())}

    for name in (*_HOURS_FULL, *_DOUBLES):
        x, obs, cols, gids = builder.source_matrix(name)
        target = builder.map(obs["species"], obs["gene_a"].fill_null(""))
        target_b = builder.map(obs["species"], obs["gene_b"].fill_null(""))
        single = ((obs["pert_type"] == "gene") & obs["gene_b"].is_null()).to_numpy()
        double = ((obs["pert_type"] == "double") & obs["gene_b"].is_not_null()).to_numpy()
        # A double enters only when both perturbed genes are split 0.
        double &= builder.train(target) & builder.train(target_b)
        target_b = np.where(double, target_b, -1)
        if name in _DOUBLES:
            # Only the double rows: the base store already holds this screen's singles.
            base = builder.base_hours[name]
            shard(f"{name}_doubles", base["cohort_id"], base["mode"], x, np.flatnonzero(double),
                  cols, gids, target, target_b, None, obs)
            continue
        mode, row_modes = _HOURS_FULL[name], None
        if mode == "modality":
            row_modes = np.asarray([_CREEDS_MODES.get(m, -1) for m in obs["modality"]], dtype=np.int64)
            single &= row_modes >= 0
            mode = int(np.bincount(row_modes[row_modes >= 0]).argmax())
        rows = np.flatnonzero((single & builder.train(target)) | double)
        shard(name, name, mode, x, rows, cols, gids, target, target_b, row_modes, obs)
    return meta


def _viab_entry(builder: _FullBuilder, name: str, arrays: dict, *, layout: str, genes: np.ndarray,
                transform: dict, mode: int = -1) -> dict:
    valid = np.isfinite(arrays["values"].astype(np.float32))
    builder.check_targets(f"viability/{name}", np.unique(genes))
    extra = {"mode": np.asarray(mode, dtype=np.int64)} if mode >= 0 else {}
    _save(builder.out / f"viab_{name}.pt", **arrays, **extra)
    return {"cohort_id": builder.new_cohort(name), "rows": int(arrays["values"].shape[0]),
            "genes": int(len(np.unique(genes))), "measurements": int(valid.sum()), "layout": layout,
            "transform": transform, **({"mode": mode} if mode >= 0 else {})}


def _orcs_reference(builder: _FullBuilder, species: str) -> dict[int, float]:
    """Split-0 per-gene fitness, used only to orient heterogeneous screen scores."""
    if species == "scer":
        t = builder.read(_DATA / "outcomes/costanzo2016_smf/table.parquet")
        t = t.filter(pl.col("allele_type") == "deletion").group_by("species", "gene_a").agg(pl.col("fitness_30").mean())
        g, v = builder.map(t["species"], t["gene_a"]), t["fitness_30"].to_numpy()
    else:
        x, _, cols, gids = builder.source_matrix("depmap_26q1")
        g, v = gids, np.nanmean(np.asarray(x[:, cols], dtype=np.float32), axis=0)
        if species == "mmus":
            # Mouse screens borrow the human reference through one-to-one orthologs.
            o = builder.read(_DATA / "features/ortho_pairs.parquet",
                             ["species_a", "gene_a", "species_b", "gene_b", "relation"])
            o = o.filter((pl.col("relation") == "one2one") & (pl.col("species_a") == "human")
                         & (pl.col("species_b") == "mmus"))
            human = dict(zip(g.tolist(), v.tolist()))
            hg = builder.map(o["species_a"], o["gene_a"])
            g = builder.map(o["species_b"], o["gene_b"])
            v = np.asarray([human.get(int(h), np.nan) for h in hg], dtype=np.float64)
    keep = builder.train(g) & np.isfinite(v)
    return dict(zip(g[keep].tolist(), v[keep].tolist()))


def _viability(builder: _FullBuilder) -> dict:
    meta = {}
    # BioGRID ORCS: unconditioned proliferation or viability negative-selection screens not
    # flagged as genetic-interaction screens. Each screen is standardized over its split-0
    # genes and oriented to the split-0 fitness reference (negative = loss of fitness);
    # screens whose orientation is ambiguous (|r| < 0.05) are dropped rather than guessed.
    for name, species in _ORCS.items():
        x, obs, cols, gids = builder.source_matrix(name)
        base = (~obs["is_gi"].fill_null(True)).to_numpy()
        base &= (obs["condition"].fill_null("-") == "-").to_numpy()
        base &= obs["phenotype"].fill_null("").is_in(["cell proliferation", "viability"]).to_numpy()
        base &= obs["screen_type"].is_in(["Negative Selection", "Positive and Negative Selection"]).to_numpy()
        ref = _orcs_reference(builder, species)
        ref_v = np.asarray([ref.get(int(g), np.nan) for g in gids], dtype=np.float64)
        kept, values, dropped = [], [], 0
        for r in np.flatnonzero(base):
            v = np.asarray(x[r, cols], dtype=np.float64)
            ok = np.isfinite(v)
            if ok.sum() < _MIN_GENES or v[ok].std() < 1e-6:
                dropped += 1
                continue
            z = (v - v[ok].mean()) / v[ok].std()
            both = ok & np.isfinite(ref_v)
            corr = np.corrcoef(z[both], ref_v[both])[0, 1] if both.sum() >= 100 else np.nan
            if not np.isfinite(corr) or abs(corr) < 0.05:
                dropped += 1
                continue
            kept.append(r)
            values.append(np.clip(np.sign(corr) * z, -8, 8))
        if len(kept) < 2:
            builder.skip(f"viability/{name}", f"{len(kept)} orientable baseline screens")
            continue
        vals = np.asarray(values, dtype=np.float32)
        cells = np.asarray([builder.cell(obs["cell"][int(r)]) for r in kept], dtype=np.int32)
        meta[name] = _viab_entry(builder, name, {"genes": gids, "values": vals.astype(np.float16), "cells": cells},
                                 layout="matrix", genes=gids[np.isfinite(vals).any(0)],
                                 transform={"sign": 1.0, "center": 0.0, "scale": 1.0})
        meta[name].update(screens_dropped=dropped,
                          reference="costanzo2016_smf" if species == "scer" else "depmap_26q1")

    # Horlbeck 2016 K562 growth phenotypes: replicate CRISPRi and CRISPRa screens (the
    # replicate-average rows are derived and skipped); activation enters in mode 2.
    x, obs, cols, gids = builder.source_matrix("horlbeck2016_k562")
    for modality, mode in (("CRISPRi", -1), ("CRISPRa", 2)):
        rows = np.flatnonzero(((obs["modality"] == modality) & (obs["replicate"] != "ave")).to_numpy())
        vals = np.asarray(x[np.ix_(rows, cols)], dtype=np.float32)
        name = f"horlbeck2016_k562_{modality.lower()}"
        meta[name] = _viab_entry(
            builder, name, {"genes": gids, "values": np.clip(vals, -65504, 65504).astype(np.float16),
                            "cells": np.asarray([builder.cell(obs["cell"][int(r)]) for r in rows], dtype=np.int32)},
            layout="matrix", genes=gids[np.isfinite(vals).any(0)],
            transform={"sign": 1.0, "center": 0.0, "scale": None}, mode=mode)

    # Organism-level essentiality calls: viable = 1, lethal = 0; conflicting and partial
    # calls are dropped.
    t = builder.read(_DATA / "outcomes/essentiality_calls/table.parquet").filter(
        pl.col("call").is_in(["essential", "non_essential"]))
    g = builder.map(t["species"], t["gene_a"])
    keep = builder.train(g)
    y = (t["call"] == "non_essential").to_numpy().astype(np.float16)
    meta["essentiality_calls"] = _viab_entry(
        builder, "essentiality_calls", {"genes": g[keep], "values": y[keep]}, layout="table", genes=g[keep],
        transform={"sign": 1.0, "center": 1.0, "scale": 1.0})

    # Genome-scale metabolic models: in-silico single-knockout growth ratio per medium.
    gem_g, gem_y = [], []
    for name, species in _GEMS.items():
        k = builder.read(_DATA / f"outcomes/{name}/ko.parquet", ["gene_id", "ratio", "status"])
        k = k.filter(pl.col("status") == "optimal")
        gem_g.append(builder.map([species] * k.height, k["gene_id"]))
        gem_y.append(k["ratio"].to_numpy().astype(np.float32))
    g, y = np.concatenate(gem_g), np.concatenate(gem_y)
    keep = builder.train(g) & np.isfinite(y)
    meta["gem_knockouts"] = _viab_entry(
        builder, "gem_knockouts", {"genes": g[keep], "values": np.clip(y[keep], 0, 1).astype(np.float16)},
        layout="table", genes=g[keep], transform={"sign": 1.0, "center": 1.0, "scale": 1.0})

    # Monotherapy pharmacology: drugs with exactly one annotated split-0 target, as cell x
    # drug matrices in drug mode; replicate measurements are averaged.
    for name, (column, neutral) in _PHARM.items():
        t = builder.read(_DATA / f"outcomes/{name}/table.parquet")
        t = t.filter((pl.col("n_targets_a") == 1) & pl.col("gene_a").is_not_null()
                     & pl.col("depmap_id").is_not_null() & pl.col(column).is_finite())
        if "str_ok" in t.columns:
            t = t.filter(pl.col("str_ok").fill_null(False))
        t = t.with_columns(pl.Series("gid", builder.map(["human"] * t.height, t["gene_a"])))
        t = t.filter(pl.Series(builder.train(t["gid"].to_numpy())))
        t = t.group_by("depmap_id", "drug_id", "gid").agg(pl.col(column).mean())
        if t["drug_id"].n_unique() != t.select("drug_id", "gid").n_unique():
            raise ValueError(f"{name}: a single-target drug maps to several genes")
        cells, ci = np.unique(t["depmap_id"].to_numpy().astype(str), return_inverse=True)
        drugs, di = np.unique(t["drug_id"].to_numpy().astype(str), return_inverse=True)
        target = np.zeros(len(drugs), dtype=np.int32)
        target[di] = t["gid"].to_numpy()
        vals = np.full((len(cells), len(drugs)), np.nan, dtype=np.float32)
        vals[ci, di] = t[column].to_numpy()
        meta[name] = _viab_entry(
            builder, name, {"genes": target, "values": np.clip(vals, -65504, 65504).astype(np.float16),
                            "cells": np.asarray([builder.cell(c) for c in cells], dtype=np.int32)},
            layout="matrix", genes=target, transform={"sign": 1.0, "center": neutral, "scale": None},
            mode=_DRUG_MODE)
        meta[name].update(drugs=int(len(drugs)), cells=int(len(cells)), value=column)
    return meta


def _phenotypes(builder: _FullBuilder) -> dict:
    """Multi-label mutant phenotypes of phenotyped split-0 genes, per-species vocabularies."""
    labels: dict[int, set[int]] = {}
    vocab, term_species, sources = [], [], {}
    for name, (species, column, row_filter) in _PHENO.items():
        t = builder.read(_DATA / f"outcomes/{name}/table.parquet").filter(row_filter & pl.col(column).is_not_null())
        g = builder.map([species] * t.height, t["gene_a"].fill_null(""))
        keep = builder.train(g)
        per_gene: dict[int, set[str]] = defaultdict(set)
        for gid, term in zip(g[keep].tolist(), t[column].filter(pl.Series(keep)).to_list()):
            per_gene[gid].add(str(term))
        n = len(per_gene)
        counts = Counter(x for terms in per_gene.values() for x in terms)
        terms = [x for x, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                 if _PHENO_MIN_POS <= c <= _PHENO_MAX_PREVALENCE * n][:_PHENO_MAX_TERMS]
        if n < _MIN_GENES or not terms:
            builder.skip(f"phenotypes/{name}", f"{n} phenotyped split-0 genes and {len(terms)} terms with "
                                               f">= {_PHENO_MIN_POS} split-0 positives (minimum {_MIN_GENES} genes)")
            continue
        index = {x: len(vocab) + i for i, x in enumerate(terms)}
        vocab += [f"{name}:{x}" for x in terms]
        term_species += [builder.meta["species_names"].index(species)] * len(terms)
        # Every phenotyped gene is a closed-world row for its species' vocabulary.
        for gid, terms_g in per_gene.items():
            labels.setdefault(gid, set()).update(index[x] for x in terms_g if x in index)
        sources[name] = {"species": species, "genes": n, "terms": len(terms)}
    if not vocab:
        raise ValueError("No curated phenotype source passed the vocabulary thresholds")
    genes = np.asarray(sorted(labels), dtype=np.int32)
    label = np.zeros((len(genes), len(vocab)), dtype=np.uint8)
    for i, gid in enumerate(genes.tolist()):
        label[i, sorted(labels[gid])] = 1
    builder.check_targets("phenotypes", genes)
    _save(builder.out / "pheno.pt", genes=genes, label=label, term_species=np.asarray(term_species, dtype=np.int8))
    return {"terms": vocab, "genes": int(len(genes)), "positives": int(label.sum()), "sources": sources}


def _trans(builder: _FullBuilder) -> dict:
    """Tumor and population co-inactivation cohorts for the somatic trans tiles."""
    meta = {}
    for name, (species, matrix, strata) in _TRANS.items():
        root = _DATA / "evo" / name
        genes = builder.read(root / "genes.parquet", ["gene", "chrom"])
        units = builder.read(root / "units.parquet")
        m = sparse.load_npz(builder.source(root / f"{matrix}.npz")).tocsc()
        if m.shape != (units.height, genes.height):
            raise ValueError(f"{name}: {matrix} axes do not match their annotations")
        gids = builder.map([species] * genes.height, genes["gene"])
        # Only chromosome identity matters (trans pairs span two chromosomes), so codes
        # are per-cohort indices of the annotated chromosome names; 0 = unplaced.
        names = genes["chrom"].cast(pl.Utf8).fill_null("").str.replace("^chr", "").str.to_uppercase()
        placed = ((names != "") & (names != "NA")).to_numpy()
        _, code = np.unique(names.to_numpy().astype(str), return_inverse=True)
        chrom = np.where(placed, code + 1, 0).astype(np.uint8)
        sel = builder.train(gids) & (chrom > 0) & (np.asarray(m.getnnz(axis=0)) > 0)
        sel &= builder.inverse(gids)[gids.clip(min=0)] == np.arange(len(gids))
        if sel.sum() < _MIN_GENES or len(np.unique(chrom[sel])) < 2:
            builder.skip(f"trans/{name}", f"{int(sel.sum())} split-0 genes with an inactivation event")
            continue
        group_names = units.select(pl.concat_str([pl.col(c).cast(pl.Utf8).fill_null("NA") for c in strata],
                                                 separator="|")).to_series().to_numpy().astype(str)
        levels, group = np.unique(group_names, return_inverse=True)
        builder.check_targets(f"trans/{name}", gids[sel])
        _save(builder.out / f"trans_{name}.pt", genes=gids[sel], chrom=chrom[sel],
              inact=(m[:, sel].T.toarray() > 0).astype(np.uint8), group=group.astype(np.int16))
        meta[name] = {"cohort_id": builder.new_cohort(f"trans_{name}"), "species": species, "matrix": matrix,
                      "shape": [int(units.height), int(sel.sum())], "strata": list(strata),
                      "stratum_levels": int(len(levels)), "events": int((m[:, sel] > 0).sum())}
    return meta


def build_full_sidecar(out_dir: Path = FULL_SIDECAR_DIR, data_dir: Path = DATA_V2_DIR) -> Path:
    """Write the full-data sidecar on CPU next to, never inside, the base store."""
    base = PureBioStore.load(data_dir)
    out = Path(out_dir).resolve()
    if out.is_relative_to(Path(data_dir).resolve()):
        raise ValueError("The full-data sidecar must not be written inside the base store")
    out.mkdir(parents=True, exist_ok=True)
    for stale in (*out.glob("*.pt"), *out.glob("evo/*.pt")):
        stale.unlink()
    builder = _FullBuilder(out, base)
    builder.registry()
    (out / "genes.pt").unlink()  # the sidecar ships no registry of its own
    if not np.array_equal(builder.train_mask, (base._split == 0) & (base._eff_split == 0)):
        raise ValueError("The rebuilt split-0 mask differs from the base store's")

    print("physical-interactome modalities and edges")
    lo, hi, _, n_sources = _phys_parts(builder, base)
    print("annotation, expression, phylogenetic, and population features")
    _features(builder)
    # A supervised gene that no modality measures would train only the encoder's null
    # token, so targets are restricted to represented split-0 genes; the fits above are
    # already done and keep every split-0 gene of their table.
    represented = np.zeros(base.n_genes, dtype=bool)
    for table in base.modalities.values():
        represented |= table.gene_to_row.numpy() >= 0
    for name in builder.meta["modalities"]:
        represented |= _arrays(out / f"mod_{name}.pt")["gene_to_row"] >= 0
    builder.audit["unrepresented_split0_genes_excluded"] = int((builder.train_mask & ~represented).sum())
    builder.train_mask = builder.train_mask & represented
    print("pair relations")
    keep = represented[lo] & represented[hi]
    lo, hi, n_sources = lo[keep], hi[keep], n_sources[keep]
    parts = [(lo, hi, n_sources.clip(1, 4).astype(np.int8), np.zeros(len(lo), dtype=np.int8)),
             *_relation_edges(builder, base.n_genes)]
    a, b = (np.concatenate([p[k] for p in parts]).astype(np.int32) for k in (0, 1))
    relation = np.concatenate([p[3] for p in parts])
    species = base._species[a].astype(np.int8)
    _save(out / "ppi_edges.pt", a=a, b=b, species=species,
          n_sources=np.concatenate([p[2] for p in parts]).astype(np.int8), relation=relation)
    by_relation = {rel: {sp: int(((relation == r) & (species == j)).sum())
                         for j, sp in enumerate(base.species_names) if ((relation == r) & (species == j)).any()}
                   for r, rel in enumerate(RELATIONS)}
    print("Hours cohorts")
    hours = _hours(builder)
    print("viability cohorts")
    viability = _viability(builder)
    print("mutant phenotypes")
    phenotypes = _phenotypes(builder)
    print("co-inactivation cohorts")
    trans = _trans(builder)
    print("Dollo-loss clades")
    for _, source in EVO_CLADES.values():
        for file in ("genes.parquet", "units.parquet", "loss.npz", "atrisk.npz", "loss_ml.npz"):
            if (_DATA / "evo" / source / file).exists():
                builder.source(_DATA / "evo" / source / file)
    PureBioStore.build_evo_sidecar(out / "evo", data_dir, clades=EVO_CLADES)

    builder.audit.update({
        "source_sha256": dict(sorted(builder.hashes.items())),
        "supervision_policy": "frozen SLB split == 0 and legacy effective split == 0",
        "fit_policy": "frozen SLB split == 0 and legacy effective split == 0",
        "held_out_supervision_gene_ids": 0,
        "read_slb_pair_files_at_build": False,
    })
    _write_json(out / "leakage_audit.json", builder.audit)
    _write_json(out / "manifest.json", {
        "format": _FORMAT, "kind": "full", "base_manifest_sha256": manifest_digest(base.manifest),
        "modalities": builder.meta["modalities"], "scaling": builder.audit["scaling"],
        "relations": list(RELATIONS), "ppi": {"edges": int(len(a)), "by_relation": by_relation},
        "cohorts": {k: v for k, v in builder.cohorts.items() if k not in builder.base_cohorts},
        "hours": hours, "viability": viability, "phenotypes": phenotypes, "trans": trans,
        "skipped": builder.skipped, "evo_sidecar": "evo",
        "fit_policy": "frozen SLB split == 0 and legacy effective split == 0, same as the base store",
    })
    return out
