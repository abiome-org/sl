"""Uncompressed, split-guarded sources and CPU samplers for Principia v2."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy import sparse

from sl.data import DATA_DIR as _DATA

from .blocklist import assert_path_allowed, assert_train_orthogroups_only
from .cell import CellProfiles


def fitness_rows(name: str, obs: pl.DataFrame) -> np.ndarray:
    if name in ("yeastphenome_haphom", "yeastphenome_het"):
        # Do not count the same chemical screen twice, mix growth with
        # morphology, or include the conditional genetic-interaction study.
        selected = (pl.col("phenotype").str.starts_with("growth")
                    & ~pl.col("study").is_in(["Costanzo 2021", "Hillenmeyer 2008"])
                    & ~pl.col("conditionset").str.contains("(?i)expression of"))
    elif name == "hillenmeyer2008_chemgen":
        selected = pl.col("pool") == "hom"
    else:
        return np.arange(len(obs))
    return obs.with_row_index().filter(selected)["index"].to_numpy()


_CORPUS_ROOT = _DATA / "principia_v2_canonical"
DATA_V2_DIR = _CORPUS_ROOT / "base"
_PROJECTS = Path(os.environ.get("UR_PROJECT", _DATA.parent)).resolve().parent
_EVO = _PROJECTS / "evoatlas/data"
_MIRROR = _PROJECTS / "slp/data"
_SPECIES = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")
_SPLIT = {"train": 0, "val": 1, "test": 2}
_FORMAT = 2
_FIT_POLICY = "canonical SLB split 0 and effective split 0 across all explicit gene aliases"
_TOP = 256
_NEG_POOL = 512
_CLADES = ("toga2_mammals", "toga2_birds", "toga2_pondturtle", "y1000")
# Additive sidecar clades: Dollo loss events and at-risk exposures per focal species,
# read from the on-disk ODB/Ensembl clade fits. No per-branch substitution-rate matrix
# exists for these clades, so their tiles supervise only onset co-loss; the pair tables
# and null models shipped beside the matrices stay unread.
_SIDECAR_EVO_CLADES = {
    "spom_odb_fungi": ("spom", "loss_spom_odb_fungi"),
    "scer_odb_fungi": ("scer", "loss_scer_odb_fungi"),
    "bsub_firmicutes": ("bsub", "loss_bsub_firmicutes"),
    "cele_odb_nematoda": ("cele", "loss_cele_odb_nematoda"),
    "dmel_metazoa": ("dmel", "loss_dmel_metazoa"),
    "human_odb_vertebrata": ("human", "loss_human_odb_vertebrata"),
}
# The trainer draws fixed-shape 64-gene tiles, so a sidecar clade must fill one.
_SIDECAR_MIN_POOL = 64
EVO_SIDECAR_DIR = _CORPUS_ROOT / "evo"
PHYS_SIDECAR_DIR = _CORPUS_ROOT / "physical"
# Physical-interactome node embeddings (node2vec + spectral) from raw experimental PPI.
_PHYS_EMB = {"ppi_phys": "ppi_phys_emb_v3", "string_safe": "string_safe_emb_v3"}
# Pan-species raw expression atlases; the fixed-size profile column carries per-condition
# measurements and the remaining numeric columns are per-gene summary statistics.
_PHYS_EXPR = ("gtex", "ts", "hpa_tissue", "hpa_celltype", "scer_ymc", "scer_cellcycle",
              "scer_chemostat", "spom_cellcycle", "spom_segregants", "bsub_growth",
              "cele_modencode", "cele_cengen", "dmel_fca", "mmus_tissue")
# Raw experimental sources for the physical-interactome sidecar: PPI embeddings and
# statistics, the physical-binding edge list, raw expression atlases, localization,
# abundance, and haploinsufficiency. No genetic-interaction, SL, or text-derived data.
_PHYS_FILES = (
    "ppi_phys_emb_v3", "string_safe_emb_v3", "ppi_stats_v3", "ppi_physical_union_v3",
    "loc_hpa", "loc_scer_gfp", "protein_abundance_paxdb", "haploinsufficiency",
    *(f"expr_{atlas}" for atlas in _PHYS_EXPR),
)
_SOMATIC_CHANNELS = (
    "dw_dmg", "w_neg_dmg", "dw_trn", "w_neg_trn", "e_neu_neg_d", "e_noepi_neg_d", "fdr_dw",
)
_FEATURES = {
    **{f"plm_{name}": ("plm", "mean") for name in (
        "esm2_3b", "esmc_6b", "ankh3_large", "esm2_650m", "saprot_1b", "esmc_600m", "prott5",
    )},
    **{f"dna_{name}_{axis}": ("dna", "mean")
       for name in ("generator_euk", "evo2_1b", "nt2_500m") for axis in ("tss", "tx")},
    **{f"scfm_{name}": ("scfm", "emb") for name in (
        "bmfm_llama_32m_mlm", "bmfm_llama_47m_wced", "geneformer_v1_10m",
        "geneformer_v2_104m", "geneformer_v2_316m", "nicheformer", "scconcept_30m",
        "scgpt_brain", "scgpt_human", "scgpt_pan_cancer", "transcriptformer_exemplar",
        "transcriptformer_exemplar_ood", "transcriptformer_metazoa", "transcriptformer_sapiens", "uce",
    )},
    "structure_af": ("struct", None), "gene_props": ("struct", None),
    "conservation_phastcons": ("struct", None), "constraint_gnomad": ("struct", None),
}

# Mode IDs match the intervention semantics in the existing Principia corpus.
_HOURS = {
    0: ("xatlas_orion", "viperturb_gw", "feng2026_ipsc_gw", "feng2026_ipsc_targeted",
        "ipsc_kolf_pan", "ipsc_kolf_chromatin", "ipsc_kolf_metabolic", "frangieh2021", "jiang2025",
        "datlinger2017", "datlinger2021", "dixit2016", "papalexi2021", "shifrut2018", "vcc2025_h1",
        "lincs_xpr_cell", "lincs_xpr_gene"),
    1: ("replogle2022_k562_gwps", "replogle2022_k562_essential", "replogle2022_rpe1",
        "replogle_nadig", "adamson2016", "wessels2023", "tian2021_crispri", "lincs_sh_cgs", "lincs_sh_gene"),
    2: ("lincs_oe_cell", "lincs_oe_gene", "norman2019", "tian2021_crispra"),
    3: ("tahoe100m",),
}
_VIAB_MATRICES = ("depmap_26q1", "depmap_24q4_screens", "depmap_post26q1", "projectscore", "hart_tko",
                  "demeter2", "costanzo2021_fitness", "hillenmeyer2008_chemgen", "han2010_barseq",
                  "malecki2016_respiration", "rodriguezlopez2023_phenomics",
                  "yeastphenome_haphom", "yeastphenome_het")
_VIAB_TABLES = {
    "costanzo2016_smf": ("table", "fitness_30"),
    "bsub_iyo844": ("ko", "ratio"),
}

_STATIC = (
    "slb/families.parquet", "features/genes.parquet", "principia_corpus/genes.parquet",
    "principia_corpus/eff_splits.npy", "x0_human.npz", "outcomes/drug_targets/table.parquet",
    "features/interpro.parquet", "features/pfam.parquet",
    "evo/_raw/y1000_rbh/hits.tsv", "evo/_raw/y1000_tree/ALL_NAMES_FILE.xlsx",
)
_ANNOTATIONS = {
    "evo_gene_selection": (
        "gene_selection/timescale=macro/kingdom=metazoa",
        "gene_selection/timescale=macro/kingdom=bacteria",
        "gene_selection/timescale=macro/kingdom=fungi",
        "gene_selection/timescale=popgen/kingdom=metazoa",
        "gene_selection/timescale=popgen/kingdom=fungi",
        "gene_selection/timescale=somatic/kingdom=metazoa",
    ),
    "evo_site_selection": tuple(f"site_selection/cohort_id={clade}" for clade in _CLADES[:3]),
    "evo_variant_effects": tuple(f"variant_effects/timescale={scale}" for scale in ("popgen", "somatic")),
    "evo_trait_associations": ("trait_associations/kingdom=metazoa", "trait_associations/kingdom=fungi"),
}
_ANNOTATION_COHORTS = {
    "toga2_mammals", "toga2_birds", "toga2_pondturtle", "y1000_yeasts", "odb_spom_fungi",
    "odb_cele_nematoda", "odb_dmel_metazoa", "odb_human_metazoa", "prok_bsub_bacteria",
    "wgd_scer_postwgd", "ext_primate_mammal_phylop447", "synteny_vertebrate", "cele_cendr",
    "ext_dmel_dgrp2", "ext_dmel_popfly_mkt", "ext_human_clinvar_selection", "human_1kg",
    "human_gnomad_sv", "human_gnomad_v4_1", "ext_human_selection_constraint",
    "normal_tissue_aging_atlas", "somatic_cancer_hotspots", "ccle_depmap", "tcga_pancan",
}
_TRAIT_SPECIES = {
    "toga2_mammals": "human", "toga2_birds": "human", "toga2_pondturtle": "human",
    "ext_phylog2p_mammals": "human", "ext_phylog2p_birds": "human",
    "y1000_yeasts": "scer", "ext_phylog2p_yeasts_ecology": "scer",
}
_SOURCES = (
    {_DATA / x for x in _STATIC}
    | {_DATA / f"features/{name}.parquet" for name in (*_FEATURES, *_PHYS_FILES)}
    | {_DATA / f"outcomes/{name}/{file}" for name in (
        *(n for group in _HOURS.values() for n in group), *_VIAB_MATRICES,
    ) for file in ("obs.parquet", "var.parquet", "X.npy")}
    | {_DATA / f"outcomes/{name}/{file}.parquet" for name, (file, _) in _VIAB_TABLES.items()}
    | {_DATA / f"evo/{cohort}/{file}" for cohort in ("ccle_depmap", "tcga_pancan")
       for file in ("genes.parquet", "units.parquet", "inact.npz")}
    | {_EVO / f"work/{clade}/{file}" for clade in _CLADES[:3]
       for file in ("eco_state.npz", "meta_v2.json", "branch_dnds_v2.npz")}
    | {_EVO / f"release/macro/{clade}/{file}" for clade in _CLADES[:3]
       for file in ("branches.parquet", "branch_gene_selection.parquet")}
    | {_EVO / "work/y1000/y1000_matrices.npz", _EVO / "work/y1000/y1000_meta.json",
       _EVO / "work/somatic/pancan_omega_state.npz"}
    | {_DATA / f"evo/y1000_scer_loss/{file}"
       for file in ("genes.parquet", "units.parquet", "loss.npz", "atrisk.npz")}
    | {_EVO / f"release/unified/facts/{part}/part.parquet" for parts in _ANNOTATIONS.values() for part in parts}
)


@dataclass
class ModalityTable:
    name: str
    group: str
    clade: str | None
    gene_to_row: torch.Tensor
    values: torch.Tensor


@dataclass
class HoursBatch:
    cell_idx: torch.Tensor
    species_id: torch.Tensor
    pert_gene: torch.Tensor
    pert_mode: torch.Tensor
    readout_genes: torch.Tensor
    delta_x: torch.Tensor
    readout_mask: torch.Tensor
    cohort_id: torch.Tensor
    # Second perturbed gene of a split-0 double perturbation; -1 marks single perturbations.
    pert_gene_b: torch.Tensor


@dataclass
class ViabBatch:
    cell_idx: torch.Tensor
    species_id: torch.Tensor
    gene_a: torch.Tensor
    gene_b: torch.Tensor
    target: torch.Tensor
    is_pair: torch.Tensor
    cohort_id: torch.Tensor
    # Intervention mode per entry (3 = drug for monotherapy screens); -1 adds no mode token.
    pert_mode: torch.Tensor
    block_shape: tuple[int, int] | None = None


@dataclass
class PpiTileBatch:
    """Per-species pair-relation tiles: genes, related pairs, and labels.

    pair_i/pair_j are tile-local gene positions; label marks a split-0 edge of the tile's
    relation (physical binding, paralogy, genomic context, or conserved adjacency) (1) or a
    sampled tile-internal non-edge (0), and pair_weight scales each positive by its
    evidence strength so weakly supported edges count less."""
    genes: torch.Tensor
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    label: torch.Tensor
    pair_weight: torch.Tensor
    tile_idx: torch.Tensor
    species_id: torch.Tensor
    relation: torch.Tensor


@dataclass
class PhenoBatch:
    """Single-species gene tiles with split-0 mutant-phenotype multi-labels.

    label/mask are (tiles, genes, terms); mask admits only the terms of the tile's species
    and only genes with at least one curated phenotype in that species' source."""
    genes: torch.Tensor
    species_id: torch.Tensor
    label: torch.Tensor
    mask: torch.Tensor


@dataclass
class SomaticTileBatch:
    cohort_id: torch.Tensor
    genes: torch.Tensor
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    tile_idx: torch.Tensor
    target_logodds: torch.Tensor
    pair_weight: torch.Tensor


@dataclass
class EvoTileBatch:
    clade: str
    clade_id: int
    branch_idx: torch.Tensor
    genes: torch.Tensor
    branch_omega: torch.Tensor
    omega_mask: torch.Tensor
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    cond_dw_target: torch.Tensor
    cond_dw_support: torch.Tensor
    onset_coloss_target: torch.Tensor
    onset_coloss_mask: torch.Tensor
    masked_clade: str
    masked_branch_idx: torch.Tensor

    @property
    def cond_dw_mask(self) -> torch.Tensor:
        return self.cond_dw_support.sum(-1) > 0


def _key(species, gene):
    return f"{species}:{gene}"


def _cell_key(cell) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(cell or "").upper())


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _save(path: Path, **arrays: np.ndarray) -> None:
    torch.save({key: torch.from_numpy(np.ascontiguousarray(a)) for key, a in arrays.items()}, path)


def _load(path: Path) -> dict[str, torch.Tensor]:
    assert_path_allowed(path)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _arrays(path: Path) -> dict[str, np.ndarray]:
    return {key: value.numpy() for key, value in _load(path).items()}


def _column_units(x: np.ndarray, fit: np.ndarray):
    sample = x[fit].astype(np.float32, copy=False)
    if not len(sample):
        raise ValueError("No split-0 genes for standardization")
    valid = np.isfinite(sample)
    n = valid.sum(0)
    sample[~valid] = 0
    mu = sample.sum(0, dtype=np.float64) / n.clip(1)
    var = (np.square(sample - mu, where=valid, out=np.zeros_like(sample))).sum(0, dtype=np.float64) / n.clip(1)
    sd = np.sqrt(var)
    sd[sd < 1e-6] = 1
    return mu.astype(np.float32), sd.astype(np.float32), n.astype(np.int32)


def _standardize(x: np.ndarray, fit: np.ndarray, *, missing: float = 0.0):
    """Fit per column from the supplied split-zero rows and mask unsupported columns."""
    mu, sd, n = _column_units(x, fit)
    out = x.astype(np.float32, copy=True)
    invalid = ~np.isfinite(out)
    out -= mu
    out /= sd
    np.clip(out, -65504, 65504, out=out)
    out[invalid] = missing
    out[:, n == 0] = missing
    return out, mu, sd, n


def _select_readouts(x, rows: np.ndarray, cols: np.ndarray, gids: np.ndarray):
    """Per-row top-|response| readouts plus measured low-response negatives.

    Returns the rows with at least one measured readout, their readout gene IDs (-1 for
    unmeasured slots), values, summaries (count, mean, mean |x|, max |x|), and widths."""
    width = min(len(cols), _TOP + _NEG_POOL)
    ntop = min(len(cols), _TOP)
    order = np.empty((len(rows), width), dtype=np.int32)
    values = np.empty((len(rows), width), dtype=np.float16)
    summary = np.empty((len(rows), 4), dtype=np.float32)
    for start in range(0, len(rows), 512):
        rs = rows[start:start + 512]
        v = x[np.ix_(rs, cols)].astype(np.float32)
        valid = np.isfinite(v)
        score = np.where(valid, np.abs(v), -np.inf)
        rank = np.argsort(-score, axis=1, kind="stable")
        # Negatives are measured, low-response genes, never synthetic or duplicates.
        top = rank[:, :ntop]
        score[np.arange(len(rs))[:, None], top] = np.inf
        low = np.argsort(np.where(valid, score, np.inf), axis=1, kind="stable")[:, :width - ntop]
        idx = np.concatenate([top, low], axis=1)
        sl = slice(start, start + len(rs))
        raw = np.take_along_axis(v, idx, axis=1)
        ok = np.isfinite(raw)
        if low.shape[1]:
            ok[:, ntop:] &= np.isfinite(np.take_along_axis(score, low, axis=1))
        order[sl] = np.where(ok, gids[idx], -1)
        values[sl] = np.where(ok, np.clip(raw, -65504, 65504), 0)
        v = np.where(valid, v, 0)
        count = valid.sum(1)
        summary[sl] = np.column_stack([count, v.sum(1) / count.clip(1),
                                        np.abs(v).sum(1) / count.clip(1), np.abs(v).max(1)])
    valid = summary[:, 0] > 0
    return rows[valid], order[valid], values[valid], summary[valid], ntop, width


class _Builder:
    def __init__(self, out: Path):
        self.out = out
        self.sources: dict[Path, Path] = {}
        self.meta: dict[str, Any] = {"format": _FORMAT, "species_names": list(_SPECIES), "modalities": {},
                                     "hours": {}, "viability": {}, "somatic": {}, "evo": {}}
        self.audit: dict[str, Any] = {"scaling": {}, "supervision_gene_ids": {}}
        self.cohorts: dict[str, int] = {}

    def source(self, path: Path) -> Path:
        assert_path_allowed(path)
        resolved = path.resolve()
        allowed = {path}
        if path.is_relative_to(_DATA):
            relative = path.relative_to(_DATA)
            allowed.add(_MIRROR / ("bench/x0_human.npz" if relative == Path("x0_human.npz") else relative))
        if path not in _SOURCES or resolved not in allowed:
            raise ValueError(f"Principia v2 source is not explicitly allowlisted: {path}")
        self.sources[path] = resolved
        return resolved

    def read(self, path: Path, columns=None) -> pl.DataFrame:
        return pl.read_parquet(self.source(path), columns=columns)

    def cohort(self, name: str) -> int:
        return self.cohorts.setdefault(name, len(self.cohorts))

    def check_targets(self, name: str, *ids: np.ndarray) -> None:
        for g in ids:
            assert_train_orthogroups_only(g, self.gene_split)
            assert_train_orthogroups_only(g, self.eff_split)
        self.audit["supervision_gene_ids"][name] = sum(g.size for g in ids)

    def gene(self, species, gene) -> int:
        key = _key(species, gene)
        return self.gid.get(key, self.alias.get(key, -1))

    def map(self, species, genes) -> np.ndarray:
        return np.fromiter((self.gene(s, g) for s, g in zip(species, genes)), dtype=np.int32, count=len(genes))

    def train(self, gids: np.ndarray) -> np.ndarray:
        return (gids >= 0) & self.train_mask[gids.clip(min=0)]

    def registry(self) -> None:
        fam = self.read(_DATA / "slb/families.parquet")
        if (fam.group_by("orthogroup").agg(pl.col("split").n_unique().alias("n"))["n"] != 1).any():
            raise ValueError("Frozen SLB orthogroups are not split-disjoint")
        old = self.read(_DATA / "principia_corpus/genes.parquet").sort("gene_idx")
        eff = np.load(self.source(_DATA / "principia_corpus/eff_splits.npy"))
        if not np.array_equal(old["gene_idx"], np.arange(len(old))) or not np.array_equal(eff, old["eff_split"]):
            raise ValueError("The legacy effective-split vector does not match its gene registry")
        keys = [_key(s, g) for s, g in old.select("species", "gene_id").iter_rows()]
        self.gid = {key: i for i, key in enumerate(keys)}
        if len(self.gid) != len(keys):
            raise ValueError("Duplicate v2 gene keys")
        self.gene_species = np.asarray([_SPECIES.index(s) for s in old["species"]], dtype=np.int64)
        self.gene_split = np.where(eff == 0, -1, eff).astype(np.int8)
        expected = np.full(len(old), -1, dtype=np.int8)
        for s, g, split in fam.select("species", "gene", "split").iter_rows():
            idx = self.gid[_key(s, g)]
            if expected[idx] >= 0 or old["split"][idx] != _SPLIT[split]:
                raise ValueError(f"Frozen gene split mismatch for {s}:{g}")
            expected[idx] = self.gene_split[idx] = _SPLIT[split]
        self.eff_split = np.maximum(eff, expected)
        self.annotations = self.read(_DATA / "features/genes.parquet", ["species", "gene_id", "symbol", "ens_id",
                                                                          "alias_of", "chrom", "start", "end"])
        # A registered alias can have its own orthogroup. Collapse explicit
        # identities before any fit or graph construction. Symbols alone are
        # ambiguous and cannot override an existing identifier.
        redirects = {}
        for s, name, target in self.annotations.select("species", "gene_id", "alias_of").drop_nulls().iter_rows():
            alias, canonical = _key(s, name), _key(s, target)
            if alias != canonical and redirects.setdefault(alias, canonical) != canonical:
                raise ValueError(f"Ambiguous canonical gene for {alias}")
        if redirects.keys() & set(redirects.values()):
            raise ValueError("Expected a direct canonical target for every gene alias")
        eligible = (self.gene_split == 0) & (self.eff_split == 0)
        for alias, canonical in redirects.items():
            i, j = self.gid[alias], self.gid[canonical]
            self.gene_split[j] = max(self.gene_split[i], self.gene_split[j])
            self.eff_split[j] = max(self.eff_split[i], self.eff_split[j])
        keep = np.array([key not in redirects for key in keys])
        keys = [key for key in keys if key not in redirects]
        self.gid = {key: i for i, key in enumerate(keys)}
        self.gene_species = self.gene_species[keep]
        self.gene_split = self.gene_split[keep]
        self.eff_split = self.eff_split[keep]
        self.train_mask = (self.gene_split == 0) & (self.eff_split == 0)
        self.audit["canonical_aliases"] = len(redirects)
        self.audit["held_out_by_alias"] = int((eligible[keep] & ~self.train_mask).sum())
        self.alias = {k: self.gid[v] for k, v in redirects.items()}
        candidates: dict[str, set[int]] = defaultdict(set)
        for s, name, symbol, ens, canonical in self.annotations.select(
            "species", "gene_id", "symbol", "ens_id", "alias_of",
        ).iter_rows():
            idx = self.gid.get(_key(s, canonical or name), -1)
            if idx >= 0:
                for alias in (name, symbol, ens):
                    if alias:
                        candidates[_key(s, alias)].add(idx)
        for alias, idxs in candidates.items():
            if len(idxs) == 1:
                self.alias.setdefault(alias, next(iter(idxs)))
        _save(self.out / "genes.pt", gene_split=self.gene_split, gene_species=self.gene_species,
              eff_split=self.eff_split)
        self.meta["gene_keys"] = keys
        self.meta["gene_aliases"] = self.alias
        self.audit["split_counts"] = {str(k): int((self.gene_split == k).sum()) for k in (-1, 0, 1, 2)}
        self.audit["train_eligible_genes"] = int(self.train_mask.sum())
        self.audit["frozen_orthogroups"] = fam["orthogroup"].n_unique()

    def modality(self, name, group, gids, values, clade=None, columns=None) -> None:
        i = np.flatnonzero((gids >= 0) & np.isfinite(values).any(1))
        if not len(i):
            raise ValueError(f"Empty modality: {name}")
        _, first = np.unique(gids[i], return_index=True)
        i = i[np.sort(first)]
        gids = gids[i]
        fit = self.train(gids)
        self.check_targets(f"fit/{name}", gids[fit])
        x, mu, sd, n = _standardize(values[i], fit)
        mapping = np.full(len(self.gid), -1, dtype=np.int32)
        mapping[gids] = np.arange(len(gids), dtype=np.int32)
        _save(self.out / f"mod_{name}.pt", gene_to_row=mapping, values=x.astype(np.float16), mean=mu, scale=sd,
              fit_counts=n)
        self.meta["modalities"][name] = {
            "group": group, "clade": clade, "shape": list(x.shape), "columns": columns,
            "coverage_by_species": {
                sp: int((self.gene_species[gids] == j).sum()) for j, sp in enumerate(_SPECIES)
            },
        }
        self.audit["scaling"][name] = {"genes": int(fit.sum()), "fitted_dims": int((n > 0).sum()),
                                       "dimensions": len(n)}

    def build_features(self) -> None:
        for name, (group, field) in _FEATURES.items():
            reader = pq.ParquetFile(self.source(_DATA / f"features/{name}.parquet"))
            keys = ["species", "gene_id"]
            if field:
                tbl = reader.read(columns=[*keys, field])
                col = tbl[field].combine_chunks()
                if pa.types.is_fixed_size_list(col.type):
                    x = col.values.to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size)
                else:
                    x = np.asarray(col.to_pylist(), dtype=np.float32)
                columns = None
            else:
                columns = [f.name for f in reader.schema_arrow if f.name not in keys and
                           (pa.types.is_floating(f.type) or pa.types.is_integer(f.type) or pa.types.is_boolean(f.type))]
                tbl = reader.read(columns=[*keys, *columns])
                x = pl.from_arrow(tbl).select(pl.col(columns).cast(pl.Float32)).to_numpy()
            self.modality(name, group, self.map(tbl["species"].to_pylist(), tbl["gene_id"].to_pylist()), x, columns=columns)

        ipr = self.read(_DATA / "features/interpro.parquet", ["species", "gene_id", "term", "type"])
        ipr = ipr.filter(pl.col("type").is_in(["Domain", "Repeat", "Family", "Homologous_superfamily"])).drop("type")
        pfam = self.read(_DATA / "features/pfam.parquet", ["species", "gene_id", "term"])
        domains = pl.concat([ipr, pfam]).unique().sort("species", "gene_id", "term")
        idx = self.map(domains["species"], domains["gene_id"])
        keep = idx >= 0
        terms, term = np.unique(domains["term"].to_numpy()[keep], return_inverse=True)
        gids, gi = np.unique(idx[keep], return_inverse=True)
        mat = sparse.csr_matrix((np.ones(len(gi), dtype=np.float32), (gi, term)), shape=(len(gids), len(terms)))
        mat.data[:] = 1
        fit = self.train(gids)
        self.check_targets("fit/domain_idf", gids[fit])
        idf = (np.log((fit.sum() + 1) / (np.asarray(mat[fit].sum(0)).ravel() + 1)) + 1).astype(np.float32)
        mat = mat.multiply(idf)
        vec = np.stack([np.random.default_rng(zlib.crc32(t.encode())).standard_normal(64) for t in terms]).astype(np.float32)
        proj = np.asarray(mat @ vec, dtype=np.float32)
        proj /= np.linalg.norm(proj, axis=1, keepdims=True).clip(1e-6)
        self.modality("domain_rp", "struct", gids, proj)
        _save(self.out / "domain_fit.pt", idf=idf)
        self.meta["domain_terms"] = terms.tolist()

    def build_evo_gene(self) -> None:
        for name, partitions in _ANNOTATIONS.items():
            parts = []
            for part in partitions:
                f = pl.scan_parquet(self.source(_EVO / f"release/unified/facts/{part}/part.parquet"),
                                    hive_partitioning=False)
                if name == "evo_trait_associations":
                    f = f.filter(pl.col("cohort_id").is_in(list(_TRAIT_SPECIES))).with_columns(
                        pl.col("cohort_id").replace_strict(_TRAIT_SPECIES).alias("species"),
                        pl.col("entity_uid").alias("symbol"),
                        pl.col("t_stat").abs().alias("value"),
                    )
                    columns = ("mean_abs_t", "min_fdr")
                    agg = (pl.col("value").mean(), pl.col("fdr").min())
                elif name == "evo_gene_selection":
                    f = f.filter(pl.col("cohort_id").is_in(_ANNOTATION_COHORTS)).with_columns(
                        pl.when(pl.col("cohort_id").is_in(_CLADES[:3])).then(pl.lit("human"))
                        .otherwise(pl.col("species")).alias("species"),
                    )
                    cols = ("dnds_or_omega", "somatic_log_dnds", "constraint_score", "event_count", "n_observations")
                    columns = (*cols, "n_records")
                    agg = tuple(pl.col(c).mean() for c in cols)
                else:
                    if name == "evo_variant_effects":
                        f = f.filter(pl.col("cohort_id").is_in(_ANNOTATION_COHORTS))
                    val = "selection_value" if name == "evo_site_selection" else "effect_value"
                    f = f.filter(pl.col(val).is_finite())
                    columns = ("mean_effect", "sd_effect", "n_records")
                    agg = (pl.col(val).mean(), pl.col(val).std(ddof=0))
                f = f.filter(pl.col("species").is_in(_SPECIES))
                labels = tuple(c for c in columns if c != "n_records")
                part_df = f.group_by("species", "symbol").agg(
                    *[expr.alias(c) for c, expr in zip(labels, agg)], pl.len().alias("n_records")
                ).collect()
                parts.append(part_df)
            f = pl.concat(parts).group_by("species", "symbol").agg(
                *[pl.col(c).sum() if c == "n_records" else pl.col(c).mean() for c in columns]
            ).sort("species", "symbol")
            self.modality(name, "evo_gene", self.map(f["species"], f["symbol"]), f.select(
                pl.col(columns).cast(pl.Float32)
            ).to_numpy(), columns=columns)

    def build_cells(self) -> None:
        with np.load(self.source(_DATA / "x0_human.npz")) as z:
            ids = z["ids"].tolist()
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate cell IDs in x0_human")
        self.cell_idx = {_cell_key(cell): i for i, cell in enumerate(ids)}
        obs = self.read(_DATA / "outcomes/depmap_26q1/obs.parquet")
        aliases: dict[str, set[int]] = defaultdict(set)
        for model, name, stripped, cell in obs.select("ModelID", "CellLineName", "StrippedCellLineName", "cell").iter_rows():
            ri = self.cell_idx.get(_cell_key(model))
            if ri is not None:
                for alias in (name, stripped, cell):
                    if alias:
                        aliases[_cell_key(alias)].add(ri)
        for alias, idxs in aliases.items():
            if len(idxs) == 1:
                self.cell_idx.setdefault(alias, next(iter(idxs)))
        self.meta["cells"] = {"ids": ids, "aliases": self.cell_idx}

    def inverse(self, gids: np.ndarray) -> np.ndarray:
        out = np.full(len(self.gid), -1, dtype=np.int32)
        pos = np.flatnonzero(gids >= 0)
        _, first = np.unique(gids[pos], return_index=True)
        out[gids[pos[first]]] = pos[first]
        return out

    def drug_map(self) -> dict[str, int]:
        target = self.read(_DATA / "outcomes/drug_targets/table.parquet",
                           ["species", "drug_name", "gene_a", "gene_b"])
        groups: dict[str, set[str]] = defaultdict(set)
        for _, drug, g, h in target.filter(pl.col("species") == "human").iter_rows():
            if drug:
                groups[_cell_key(drug)].update(x for x in (g, h) if x)
        # A one-gene public batch cannot represent a drug with another known target.
        return {drug: self.gene("human", next(iter(genes))) for drug, genes in groups.items() if len(genes) == 1}

    def source_matrix(self, name):
        path = _DATA / "outcomes" / name
        var = self.read(path / "var.parquet", ["species", "gene"])
        obs = self.read(path / "obs.parquet")
        x = np.load(self.source(path / "X.npy"), mmap_mode="r")
        if x.shape != (len(obs), len(var)):
            raise ValueError(f"{name}: outcome axes do not match source indices")
        gids = self.map(var["species"], var["gene"])
        cols = np.flatnonzero(self.train(gids))
        _, indices = np.unique(gids[cols], return_index=True)
        cols = cols[np.sort(indices)]
        return x, obs, cols, gids[cols]

    def build_hours(self) -> None:
        drugs = self.drug_map()
        for mode, names in _HOURS.items():
            for name in names:
                x, obs, cols, gids = self.source_matrix(name)
                if mode == 3:
                    target = np.asarray([drugs.get(_cell_key(drug), -1) for drug in obs["drug"]], dtype=np.int32)
                    keep = (obs["pert_type"] == "drug").to_numpy()
                else:
                    target = self.map(obs["species"], obs["gene_a"])
                    keep = ((obs["pert_type"] == "gene") & obs["gene_b"].is_null()).to_numpy()
                rows = np.flatnonzero(keep & self.train(target))
                if not len(rows) or not len(cols):
                    raise ValueError(f"{name}: no eligible Hours data")
                rows, order, values, summary, ntop, width = _select_readouts(x, rows, cols, gids)
                self.check_targets(f"hours/{name}", target[rows], order[order >= 0])
                _save(self.out / f"hours_{name}.pt", target=target[rows], readout_genes=order, values=values,
                      cell=np.asarray([self.cell_idx.get(_cell_key(obs["cell"][int(r)]), -1) for r in rows], dtype=np.int32),
                      source_rows=rows.astype(np.int32), summary=summary)
                self.meta["hours"][name] = {"cohort_id": self.cohort(name), "mode": mode, "rows": len(rows),
                                            "genes": len(gids), "top": ntop, "negative_pool": width - ntop,
                                            "measured_readouts": int((order >= 0).sum())}

    def build_viability(self) -> None:
        for name in _VIAB_MATRICES:
            x, obs, cols, gids = self.source_matrix(name)
            if "is_gi" in obs.columns and obs["is_gi"].fill_null(True).any():
                raise ValueError(f"{name}: mixed genetic interaction screens")
            if "is_reference" in obs.columns:
                # The Costanzo conditional panels also contain derived interaction scores.
                rows = np.flatnonzero(obs["is_reference"].fill_null(False).to_numpy())
            else:
                rows = fitness_rows(name, obs)
            self.audit.setdefault("viability_excluded_rows", {})[name] = len(obs) - len(rows)
            values = x[np.ix_(rows, cols)]
            valid = np.isfinite(values)
            cells = (obs["ModelID"] if "ModelID" in obs.columns else obs["cell"]).to_list()
            self.check_targets(f"viability/{name}", gids[valid.any(0)])
            _save(self.out / f"viab_{name}.pt", genes=gids,
                  values=np.where(valid, np.clip(values, -65504, 65504), np.nan).astype(np.float16),
                  cells=np.asarray([self.cell_idx.get(_cell_key(cells[r]), -1) for r in rows], dtype=np.int32))
            self.meta["viability"][name] = {"cohort_id": self.cohort(name), "rows": len(rows), "genes": len(gids),
                                            "measurements": int(valid.sum()), "layout": "matrix"}
        for name, (file, score) in _VIAB_TABLES.items():
            f = self.read(_DATA / f"outcomes/{name}/{file}.parquet")
            if "gene_b" in f.columns and f["gene_b"].is_not_null().any():
                raise ValueError(f"{name}: single-gene source unexpectedly contains pairs")
            if name == "bsub_iyo844":
                gene, species = f["gene_id"], ["bsub"] * len(f)
            else:
                gene, species = f["gene_a"], f["species"]
            gids = self.map(species, gene)
            y = f[score].to_numpy()
            keep = self.train(gids) & np.isfinite(y)
            self.check_targets(f"viability/{name}", gids[keep])
            _save(self.out / f"viab_{name}.pt", genes=gids[keep], values=y[keep].astype(np.float16))
            self.meta["viability"][name] = {"cohort_id": self.cohort(name), "rows": int(keep.sum()),
                                            "genes": len(np.unique(gids[keep])), "measurements": int(keep.sum()),
                                            "layout": "table"}

    def build_branches(self) -> None:
        for i, clade in enumerate(_CLADES):
            src = _EVO / "work" / clade
            if clade == "y1000":
                meta = json.loads(self.source(src / "y1000_meta.json").read_text())
                names = meta["genes"]
                with np.load(self.source(src / "y1000_matrices.npz")) as z:
                    dense = {"absent": z["absent"].astype(np.uint8), "comp": z["comp"]}
                loss = _DATA / "evo/y1000_scer_loss"
                dollo_genes = self.read(loss / "genes.parquet", ["gene"])["gene"].to_list()
                ids = {g: col for col, g in enumerate(dollo_genes)}
                cols = [ids[g] for g in names]
                nodes = self.read(loss / "units.parquet", ["length_myr", "parent"])
                rows = np.flatnonzero(nodes["parent"].to_numpy() >= 0)
                for key, file in (("onset_b", "loss.npz"), ("atrisk_b", "atrisk.npz")):
                    data = sparse.load_npz(self.source(loss / file)).tocsr()
                    if data.shape != (len(nodes), len(dollo_genes)):
                        raise ValueError("Y1000 Dollo axes do not match their annotations")
                    dense[key] = data[rows][:, cols].toarray().astype(np.uint8)
                dense["br_len"] = nodes["length_myr"].to_numpy()[rows].astype(np.float32)
                source_rate = self.y1000_rates(meta["tips"], names, dense["absent"])
                dense["post_b"] = dense["absent"]
                dense["present"] = (dense["absent"] == 0) & (dense["comp"][:, None] >= 0.8)
                species = "scer"
            else:
                names = json.loads(self.source(src / "meta_v2.json").read_text())["syms"]
                with np.load(self.source(src / "eco_state.npz")) as z:
                    dense = {k: z[k] for k in ("onset_b", "atrisk_b", "br_len")}
                rel = _EVO / "release/macro" / clade
                b = self.read(rel / "branches.parquet", ["branch_id", "length"])
                branch_ids = b["branch_id"].to_numpy()
                if not np.array_equal(b["length"].to_numpy(), dense["br_len"]):
                    raise ValueError(f"{clade}: release and work branch orders differ")
                f = pl.scan_parquet(self.source(rel / "branch_gene_selection.parquet")).filter(
                    pl.col("loss_state") == 2
                ).select("branch_id", "gene_idx").collect()
                lookup = {int(k): j for j, k in enumerate(branch_ids)}
                ids = np.asarray([lookup[k] for k in f["branch_id"]])
                post = np.zeros_like(dense["onset_b"])
                post[ids, f["gene_idx"].to_numpy()] = 1
                with np.load(self.source(src / "branch_dnds_v2.npz")) as z:
                    n, s, ns, ss = [z[k][branch_ids].astype(np.float32) for k in ("n_N", "n_S", "N_st", "S_st")]
                rate = np.log((n + 0.5) / (s + 0.5)) + np.log((ss + 1) / (ns + 1))
                source_rate = np.where((ns >= 60) & (ss > 0) & (post == 0), rate, np.nan).astype(np.float16)
                dense.update(post_b=post, present=post == 0, n_N=n.astype(np.float16), n_S=s.astype(np.float16),
                             N_st=(ns / 16).astype(np.float16), S_st=(ss / 16).astype(np.float16))
                species = "human"
            if source_rate.shape[1] != len(names):
                raise ValueError(f"{clade}: dense branch genes do not match source index")
            gids = self.map([species] * len(names), names)
            valid = np.isfinite(source_rate)
            train = self.train(gids) & valid.any(0)
            train &= self.inverse(gids)[gids.clip(min=0)] == np.arange(len(gids))
            train_cols = np.flatnonzero(train).astype(np.int32)
            self.check_targets(f"branch/{clade}", gids[train])
            probs = np.zeros_like(dense["onset_b"], dtype=np.float16)
            probs[:, train] = _coloss_null(dense["onset_b"][:, train], dense["atrisk_b"][:, train], dense["br_len"])
            _save(self.out / f"evo_{clade}.pt", **dense, rate=source_rate,
                  genes=gids, train_cols=train_cols, coloss_prob=probs)
            self.modality(f"evo_branch_{clade}", "evo_branch", gids, source_rate.T, clade=clade)
            self.meta["evo"][clade] = {
                "clade_id": i, "shape": list(source_rate.shape), "dollo_shape": list(dense["onset_b"].shape),
                "eligible_genes": len(train_cols), "mapped_genes": int((gids >= 0).sum()),
                "observed_train_rates": int(valid[:, train].sum()), "cohort_id": self.cohort(clade),
                "site_count_multiplier": 16 if clade != "y1000" else None,
            }

    def y1000_rates(self, tips, names, absent) -> np.ndarray:
        raw = _DATA / "evo/_raw"
        names_path = self.source(raw / "y1000_tree/ALL_NAMES_FILE.xlsx")
        source = pl.read_excel(names_path, engine="openpyxl", columns=["assembly_fullID_updated", "FINAL_Tip_ID"])
        names_map = dict(source.iter_rows())
        hits = pl.scan_csv(self.source(raw / "y1000_rbh/hits.tsv"), separator="\t", has_header=False,
                           new_columns=["q", "gene", "bits", "pident", "qcov", "scov", "evalue"],
                           schema_overrides={"bits": pl.Float32, "pident": pl.Float32, "qcov": pl.Float32})
        best = hits.filter((pl.col("qcov") >= 50) & (pl.col("bits") >= 50)).with_columns(
            pl.col("q").str.split("|").list.first().alias("assembly"),
        ).group_by("assembly", "gene").agg(pl.col("pident").max()).collect(engine="streaming")
        ti, gi = {x: i for i, x in enumerate(tips)}, {x: i for i, x in enumerate(names)}
        r = best["assembly"].replace_strict({a: ti[t] for a, t in names_map.items() if t in ti},
                                             default=-1, return_dtype=pl.Int32).to_numpy()
        c = best["gene"].replace_strict(gi, default=-1, return_dtype=pl.Int32).to_numpy()
        keep = (r >= 0) & (c >= 0)
        out = np.full(absent.shape, np.nan, dtype=np.float32)
        p = np.clip(1 - best["pident"].to_numpy()[keep] / 100, 0.002, 0.8)
        out[r[keep], c[keep]] = np.log(-np.log(np.clip(1 - p - 0.2 * p * p, 0.05, 1)))
        out[absent != 0] = np.nan
        return out.astype(np.float16)

    def build_somatic(self) -> None:
        src = _DATA / "evo/tcga_pancan"
        coords = self.read(src / "genes.parquet", ["gene", "chrom", "pos"])
        chrom = np.zeros(len(self.gid), dtype=np.uint8)
        pos = np.full(len(self.gid), np.nan, dtype=np.float32)
        chr_names = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
        fallback = self.annotations.filter(pl.col("species") == "human").select(
            pl.col("gene_id").alias("gene"), "chrom", ((pl.col("start") + pl.col("end")) / 2).alias("pos"),
        )
        # Prefer the TCGA coordinate annotation so the pan-cancer cis mask is reproduced.
        for g, c, p in (*fallback.iter_rows(), *coords.iter_rows()):
            gi = self.gene("human", g)
            c = str(c).removeprefix("chr").upper()
            if gi >= 0 and c in chr_names and p is not None and np.isfinite(p):
                chrom[gi] = chr_names.index(c) + 1
                pos[gi] = p / 1e6

        with np.load(self.source(_EVO / "work/somatic/pancan_omega_state.npz"), allow_pickle=True) as z:
            q = z["q_genes"].tolist()
            g = z["all_genes"].tolist()
            meta = {"inact_modes": z["inact_modes"].tolist()}
            dense = {k: z[k].astype(np.float16) for k in _SOMATIC_CHANNELS}
            dense.update({k: z[k] for k in ("is_drv", "is_onco")})
        qids, gids = self.map(["human"] * len(q), q), self.map(["human"] * len(g), g)
        q_idx, g_idx = self.inverse(qids), self.inverse(gids)
        focal = np.flatnonzero((q_idx >= 0) & (g_idx >= 0) & self.train_mask & (chrom > 0)).astype(np.int32)
        background = np.flatnonzero((q_idx < 0) & (g_idx >= 0) & self.train_mask & (chrom > 0)).astype(np.int32)
        self.check_targets("somatic/pancan", focal, background)
        expected = dense["e_noepi_neg_d"]
        usable = (expected[np.ix_(q_idx[focal], g_idx[np.concatenate([focal, background])])] > 0)
        usable &= chrom[focal, None] != chrom[np.concatenate([focal, background])][None, :]
        _save(self.out / "somatic_pancan.pt", **dense, q_index=q_idx, gene_index=g_idx, chrom=chrom, pos=pos,
              focal=focal, background=background)
        self.meta["somatic"]["pancan"] = {
            "cohort_id": self.cohort("pancan_omega"), "shape": [len(q), len(g)], "focal_genes": len(focal),
            "other_genes": len(background), "directed_train_targets": int(usable.sum()), **meta,
        }

        # The stored TCGA shard is named for its source. Both samplers
        # restrict training pairs to genes on different chromosomes.
        units = self.read(src / "units.parquet", ["cohort"])["cohort"].to_list()
        inact = sparse.load_npz(self.source(src / "inact.npz")).tocsc()
        if inact.shape != (len(units), len(coords)):
            raise ValueError("TCGA inactivation axes do not match their annotations")
        gids = self.map(["human"] * len(coords), coords["gene"])
        sel = self.train(gids) & (chrom[gids.clip(min=0)] > 0)
        sel &= self.inverse(gids)[gids.clip(min=0)] == np.arange(len(gids))
        sel &= np.asarray(inact.getnnz(axis=0)) > 0
        gids = gids[sel]
        self.check_targets("somatic/tcga_cis", gids)
        group_names = sorted(set(units))
        group = np.asarray([group_names.index(name) for name in units], dtype=np.int16)
        _save(self.out / "somatic_cis.pt", genes=gids, inact=inact[:, sel].toarray().T.astype(np.uint8), group=group)
        cc = np.unique(chrom[gids], return_counts=True)[1].astype(np.int64)
        self.meta["somatic"]["tcga_cis"] = {
            "cohort_id": self.cohort("tcga_cis_inactivation"), "shape": [len(units), len(gids)],
            "within_chromosome_train_pairs": int((cc * (cc - 1) // 2).sum()), "tumor_types": len(group_names),
        }

    def run(self) -> None:
        self.registry()
        self.build_features()
        self.build_evo_gene()
        self.build_cells()
        self.build_hours()
        self.build_viability()
        self.build_branches()
        self.build_somatic()
        self.meta["cohorts"] = self.cohorts
        self.meta["shards"] = {p.name: p.stat().st_size for p in sorted(self.out.glob("*.pt"))}
        self.audit["source_paths"] = sorted(map(str, self.sources))
        self.audit["source_mirrors"] = {str(p): str(r) for p, r in sorted(self.sources.items()) if p != r}
        self.audit["supervision_policy"] = _FIT_POLICY
        self.audit["fit_policy"] = _FIT_POLICY
        self.audit["held_out_supervision_gene_ids"] = 0
        self.audit["read_slb_pair_files_at_build"] = False
        self.audit["excluded_sources"] = {
            "domain_svd": "upstream fit uses all genes; v2 does not use SVD",
            "domain_rp": "upstream IDF uses all genes; rebuilt from memberships using split-zero IDF",
            "upstream_evolutionary_rates": "TOGA2 and Y1000 rates use globally fitted inputs; rebuilt from raw counts or RBH",
            "drug_combination_outcomes": "all local direct combination exports are quarantined; no disjoint source was verified",
        }
        _write_json(self.out / "leakage_audit.json", self.audit)
        _write_json(self.out / "manifest.json", self.meta)


def _evo_train_views(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    cols = d["train_cols"]
    return {k: np.ascontiguousarray(d[k][:, cols].T)
            for k in ("rate", "post_b", "present", "onset_b", "atrisk_b", "coloss_prob")}


def _conditional_rate(lost, present, observed, rates):
    """Rows index the lost gene, columns the gene whose rate was measured."""
    n_lost, n_present = lost @ observed.T, present @ observed.T
    effect = (lost @ rates.T) / n_lost.clip(1) - (present @ rates.T) / n_present.clip(1)
    valid = (n_lost >= 2) & (n_present >= 2)
    support = n_lost * n_present / (n_lost + n_present).clip(1)
    return effect, np.where(valid, support, 0)


def _directional_rates(effect, support, i, j):
    weights = np.stack((support[i, j], support[j, i]), axis=1)
    target = np.stack((effect[i, j], effect[j, i]), axis=1)
    return np.where(weights > 0, target, 0), weights


def _coloss_null(onset, at_risk, length) -> np.ndarray:
    """Fit the branch-burden null for the supplied pool, including each supervision partition."""
    o, a = onset.astype(np.float32), at_risk.astype(np.float32)
    length = np.maximum(length, 1e-6)
    br_count, gene_count = o.sum(1), o.sum(0)
    br_rate = (br_count + 0.25) / (a.sum(1).clip(1) + 0.25)
    w = (0.5 * (length / length.mean() + br_rate / br_rate.mean())).clip(1e-4)
    gene_rate = gene_count / (a * w[:, None]).sum(0).clip(1e-6)
    p = (w[:, None] * gene_rate).clip(0, 0.95) * a
    for _ in range(4):
        p = (p * (br_count.clip(1e-4) / p.sum(1).clip(1e-6))[:, None]).clip(0, 0.95) * a
        p = (p * (gene_count.clip(1e-4) / p.sum(0).clip(1e-6))).clip(0, 0.95) * a
    return p.astype(np.float16)


def _rng(value, fallback: np.random.Generator) -> np.random.Generator:
    if value is None:
        return fallback
    if isinstance(value, np.random.Generator):
        return value
    if isinstance(value, torch.Generator):
        value = int(torch.empty((), dtype=torch.int64, device=value.device).random_(generator=value).item())
    return np.random.default_rng(value)


def _positive(**sizes) -> None:
    for name, value in sizes.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")


def _batch(cls, device, **arrays):
    return cls(**{
        k: torch.from_numpy(np.ascontiguousarray(a)).to(device) if isinstance(a, np.ndarray) else a
        for k, a in arrays.items()
    })


def _sqrt_prob(counts):
    weights = np.sqrt(counts)
    return weights / weights.sum()


def _pair_uniform(a, b, seed):
    """Order-independent SplitMix64 hash, shared by observed edges and sampled nonedges."""
    lo = np.minimum(a, b).astype(np.uint64)
    hi = np.maximum(a, b).astype(np.uint64)
    x = ((lo << 32) | hi) + np.uint64(seed % (1 << 64)) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((x ^ (x >> 31)) >> 11).astype(np.float64) * 2.0 ** -53


class PureBioStore:
    """Memory-mapped CPU shards. Only materialized modalities and returned batches move to device."""

    @classmethod
    def build(cls, out_dir: Path = DATA_V2_DIR, force: bool = False) -> Path:
        out = Path(out_dir).resolve()
        manifest = out / "manifest.json"
        assert_path_allowed(out)
        previous = None
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if not force:
                if previous["format"] != _FORMAT:
                    raise ValueError("Principia v2 store format changed; rebuild with force=True")
                return out
        out.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="generation-", dir=out))
        try:
            builder = _Builder(stage)
            builder.run()
            cls.load(stage)
            builder.meta["shard_directory"] = stage.name
            _write_json(stage / "manifest.json", builder.meta)
            (stage / "leakage_audit.json").replace(out / "leakage_audit.json")
            (stage / "manifest.json").replace(manifest)
        except BaseException:
            shutil.rmtree(stage)
            raise
        if previous:
            old = previous.get("shard_directory", "")
            if re.fullmatch(r"generation-[a-z0-9_]+", old):
                shutil.rmtree(out / old)
        return out

    @classmethod
    def load(cls, data_dir: Path = DATA_V2_DIR, device: str | torch.device = "cpu",
             sidecar_dir: Path | None = None, phys_dir: Path | None = None,
             exclude_species: tuple[str, ...] | list[str] = (), use_scfm: bool = True,
             evaluation: bool = False) -> PureBioStore:
        self = cls()
        root = Path(data_dir)
        manifest_path = root / "manifest.json"
        assert_path_allowed(manifest_path)
        self.manifest = meta = json.loads(manifest_path.read_text())
        if meta["format"] != _FORMAT:
            raise ValueError(f"Unsupported Principia v2 format {meta['format']}")
        directory = meta.get("shard_directory", "")
        if directory and not re.fullmatch(r"generation-[a-z0-9_]+", directory):
            raise ValueError("Invalid Principia v2 shard directory")
        root = root / directory
        self.shard_root = root
        self.device = torch.device(device)
        self._random = np.random.default_rng()
        self._pair_partition = None
        self.held_out = False
        z = _load(root / "genes.pt")
        self.gene_keys = meta["gene_keys"]
        self.gene_to_idx = {key: i for i, key in enumerate(self.gene_keys)}
        self._gene_alias = meta["gene_aliases"]
        self.n_genes = len(self.gene_keys)
        self.species_names = meta["species_names"]
        self._species = z["gene_species"].numpy()
        self._split = z["gene_split"].numpy()
        self._eff_split = z["eff_split"].numpy()
        self.gene_species = z["gene_species"].to(self.device)
        self.gene_split = z["gene_split"].to(self.device)
        self.n_cohorts = len(meta["cohorts"])
        self.excluded_species = tuple(sorted(set(exclude_species)))
        self.evaluation = evaluation
        unknown = set(self.excluded_species) - set(self.species_names)
        if unknown:
            raise ValueError(f"Unknown species in exclusion: {unknown}")
        self._allowed = ~np.isin(self._species, [self.species_names.index(s) for s in self.excluded_species])
        self._fit = self._allowed & (self._split == 0) & (self._eff_split == 0)
        self.modalities = {}
        self._evo_rate = {}
        self._dropped = []
        self._raw_fits = {}
        self._load_modalities(root, meta["modalities"], use_scfm)
        self._hours = []
        self._viab = []
        self._load_cohorts(root, meta)
        self._evo = {}
        self._branch_audit = {}
        for clade, m in meta["evo"].items():
            if self._clade_allowed(clade, m):
                self._evo[clade] = _arrays(root / f"evo_{clade}.pt")
        self._evo_train = {clade: _evo_train_views(d) for clade, d in self._evo.items()}
        self.n_branches_by_clade = {clade: m["shape"][0] for clade, m in meta["evo"].items()}
        self.sidecar_clades = frozenset()
        self._sidecar_meta = {}
        self.sidecar_digest = None
        self.sidecar_dir = None
        self._ppi_pools = None
        self._ppi_edges = None
        self._ppi_neighbors = None
        self._paralog_pairs = np.empty(0, dtype=np.int64)
        self._pool_relation: dict[str, int] = {}
        self.relation_names = ("physical",)
        self.phys_sidecar_digest = None
        self.phys_sidecar_dir = None
        self._pheno = None
        self._extra_trans: list[tuple[str, int, dict[str, np.ndarray]]] = []
        if sidecar_dir is not None:
            # Additive merge: sidecar clades extend the tile pools without touching the
            # base manifest, so base checkpoints stay loadable with or without them.
            sidecar_dir = Path(sidecar_dir)
            sidecar = json.loads((sidecar_dir / "manifest.json").read_text())
            for clade, m in sidecar["clades"].items():
                if clade in self._evo:
                    raise ValueError(f"Sidecar clade {clade!r} collides with the base store")
                self.n_branches_by_clade[clade] = m["shape"][0]
                self._sidecar_meta[clade] = m
                if not self._clade_allowed(clade, m):
                    continue
                self._evo[clade] = shard = _arrays(sidecar_dir / f"evo_{clade}.pt")
                self._evo_train[clade] = _evo_train_views(shard)
            self.sidecar_clades = frozenset(sidecar["clades"])
            self.sidecar_digest = hashlib.sha256(json.dumps(sidecar, sort_keys=True).encode()).hexdigest()
            self.sidecar_dir = str(sidecar_dir.resolve())
        if phys_dir is not None:
            # Additive merge of the physical-interactome sidecar: modalities extend the
            # encoder tables and the split-0 pair-relation edges add per-species tile pools,
            # all without touching the base manifest. A full-data sidecar additionally
            # carries Hours, viability, phenotype, and co-inactivation cohorts.
            phys_dir = Path(phys_dir)
            assert_path_allowed(phys_dir / "manifest.json")
            phys = json.loads((phys_dir / "manifest.json").read_text())
            if phys.get("kind") == "full":
                base_digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
                if phys["base_manifest_sha256"] != base_digest:
                    raise ValueError("The full-data sidecar was built against a different base store")
            self._load_modalities(phys_dir, phys["modalities"], use_scfm)
            e = _arrays(phys_dir / "ppi_edges.pt")
            self.relation_names = tuple(phys.get("relations", ("physical",)))
            if self.excluded_species:
                keep = ~np.isin(e["species"], [self.species_names.index(s) for s in self.excluded_species])
                e = {key: value[keep] for key, value in e.items()}
                if not (self._fit[e["a"]].all() and self._fit[e["b"]].all()):
                    raise ValueError("Invalid species or split in relation endpoints")
            relation = e.get("relation", np.zeros(len(e["a"]), dtype=np.int8))
            paralog = relation == 1
            a, b = e["a"][paralog].astype(np.int64), e["b"][paralog].astype(np.int64)
            self._paralog_pairs = np.unique(np.minimum(a, b) * self.n_genes + np.maximum(a, b))
            pools: dict[str, np.ndarray] = {}
            edges: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for r, rel in enumerate(self.relation_names):
                for j, sp in enumerate(self.species_names):
                    m = (e["species"] == j) & (relation == r)
                    if not m.any():
                        continue
                    key = f"ppi_{sp}" if r == 0 else f"{rel}_{sp}"
                    genes = np.unique(np.concatenate((e["a"][m], e["b"][m]))).astype(np.int64)
                    pools[key] = genes
                    self._pool_relation[key] = r
                    # Pool-local edge endpoints and evidence counts, for tile adjacency.
                    local = np.full(self.n_genes, -1, dtype=np.int64)
                    local[genes] = np.arange(len(genes))
                    edges[key] = (local[e["a"][m]].astype(np.int32),
                                  local[e["b"][m]].astype(np.int32),
                                  e["n_sources"][m].astype(np.float32))
            self._ppi_pools = pools
            self._ppi_edges = edges
            if phys.get("kind") == "full":
                self._merge_full(phys_dir, phys)
            self.phys_sidecar_digest = hashlib.sha256(json.dumps(phys, sort_keys=True).encode()).hexdigest()
            self.phys_sidecar_dir = str(phys_dir.resolve())
        self.n_relations = len(self.relation_names)
        self._pancan_excluded = "human" in self.excluded_species
        self._trans = []
        if not self._pancan_excluded:
            self._pancan = _arrays(root / "somatic_pancan.pt")
            tcga = _arrays(root / "somatic_cis.pt")
            self._trans.append(("somatic_trans", self.manifest["somatic"]["tcga_cis"]["cohort_id"],
                                tcga["genes"], self._pancan["chrom"][tcga["genes"]], self._tcga_strata(tcga)))
        for name, cid, shard in self._extra_trans:
            self._trans.append((f"trans_{name}", cid, shard["genes"], shard["chrom"],
                                _group_strata(shard["inact"], shard["group"])))
        self._neighbors = None
        self._functional = None
        self._pools = None
        for clade, shard in self._evo.items():
            if not self._fit[shard["genes"][shard["train_cols"]]].all():
                raise ValueError(f"Invalid focal gene in {clade}")
        self._active_evo_clades = tuple(sorted(self._evo))
        self.cells = CellProfiles(self, _DATA, evaluation, phys["modalities"] if phys_dir is not None else {})
        self.species_exclusion_audit = None
        if self.excluded_species:
            self.species_exclusion_audit = {
                "excluded_species": list(self.excluded_species),
                "fit_gene_counts": {sp: int((self._fit & (self._species == j)).sum())
                                    for j, sp in enumerate(self.species_names)},
                "dropped_modalities": self._dropped, "raw_split0_refits": self._raw_fits,
                "kept_modalities": list(self.modalities), "branch_sources": self._branch_audit,
                "remaining_hours": [m["cohort_id"] for m, _ in self._hours],
                "remaining_viability": [cid for cid, _, _ in self._viab],
                "remaining_trans": [entry[0] for entry in self._trans],
                "remaining_ppi_pools": sorted(self._ppi_pools or {}),
                "remaining_pheno_genes": len(self._pheno["genes"]) if self._pheno else 0,
                "basal_profiles": len(self.cells.profiles), "human_basal_enabled": self.cells.allow_human,
            }
        return self

    def pretraining_view(self, data_fraction: float = 1.0, data_fraction_seed: int = 0,
                         *, held_out: bool = False, tile_size: int = 64) -> PureBioStore:
        """Share all encoder inputs and partition split-0 supervision within each source.

        Reserve five percent before taking a nested prefix of the remaining observations.
        Training and validation use separate views of the same unpartitioned store.
        """
        if not 0 < data_fraction <= 1 or data_fraction_seed < 0:
            raise ValueError("Expected data_fraction in (0, 1] and a nonnegative seed")
        if self._pair_partition is not None:
            raise ValueError("Build supervision views from the unpartitioned store")
        view = copy.copy(self)
        view.held_out = held_out
        view._neighbors = view._functional = view._ppi_neighbors = view._pools = None
        reserve = 0.05

        def select(size, source, minimum=1, validation=held_out):
            rng = np.random.default_rng([data_fraction_seed, zlib.crc32(source.encode())])
            order = rng.permutation(size)
            n_eval = min(max(1, int(np.ceil(reserve * size))), max(0, size - 1))
            count = max(minimum, int(np.ceil((size - n_eval) * data_fraction)))
            return np.sort(order[:n_eval] if validation else order[n_eval:n_eval + count])

        view._hours = []
        for i, (meta, table) in enumerate(self._hours):
            rows = select(len(table["target"]), f"hours/{i}")
            if len(rows):
                # Study probabilities depend on this partition, not on the sampled batch.
                count = int((table["readout_genes"][rows] >= 0).sum())
                view._hours.append((dict(meta, measured_readouts=count), dict(table, sample_rows=rows)))

        view._viab = []
        for cid, table, _ in self._viab:
            # Selecting measured gene columns also constrains rectangular block sampling,
            # co-essentiality neighborhoods, and the fitted cohort transform.
            values = table["values"]
            present = np.flatnonzero(np.isfinite(values.reshape(-1, len(table["genes"]))).any(axis=0))
            gene_ids = np.unique(table["genes"][present])
            chosen = gene_ids[select(len(gene_ids), f"viability/{cid}")]
            cols = present[np.isin(table["genes"][present], chosen)]
            if len(cols):
                values = np.ascontiguousarray(values[..., cols])
                measured = np.flatnonzero(np.isfinite(values).ravel()).astype(np.int32)
                view._viab.append((cid, dict(table, genes=table["genes"][cols], values=values), measured))

        if not self._pancan_excluded:
            view._pancan = dict(self._pancan)
            for key in ("focal", "background"):
                pool = self._pancan[key]
                view._pancan[key] = pool[select(len(pool), f"pancan/{key}", tile_size if key == "background" else 1)]
        view._trans = []
        for name, cid, pool, chrom, strata in self._trans:
            rows = select(len(pool), name, tile_size)
            view._trans.append((name, cid, pool[rows], chrom[rows], [v[rows] for v in strata]))

        view._evo = self._evo.copy()
        view._evo_train = self._evo_train.copy()
        for clade in self.active_evo_clades:
            d = self._evo[clade]
            cols = select(len(d["train_cols"]), f"evo/{clade}", tile_size)
            view._evo[clade] = dict(d, train_cols=d["train_cols"][cols], sample_cols=cols)
            et = dict(self._evo_train[clade])
            cp = et["coloss_prob"].copy()
            cp[cols] = _coloss_null(et["onset_b"][cols].T, et["atrisk_b"][cols].T,
                                    d["br_len"].astype(np.float32)).T
            et["coloss_prob"] = cp
            if clade in self._evo_rate and len(cols) >= tile_size:
                fit = select(len(d["train_cols"]), f"evo/{clade}", tile_size, validation=False)
                # Cached input tables were standardized before the within-source holdout.
                # Single-rate supervision needs units estimated only from fitting columns.
                et["rate_units"] = _column_units(et["rate"], fit)
            view._evo_train[clade] = et

        # Use the same partition of unordered pairs for positives and negatives. Thus
        # discarded or held-out positives can never be sampled as training negatives.
        low, high = (0., reserve) if held_out else (reserve, reserve + (1. - reserve) * data_fraction)
        view._pair_partition = {}
        if self._ppi_edges is not None:
            view._ppi_edges, view._ppi_pools = {}, {}
            for key, (a, b, weights) in self._ppi_edges.items():
                pool = self._ppi_pools[key]
                u = _pair_uniform(pool[a], pool[b], data_fraction_seed)
                cutoff = high
                if not held_out and (u >= low).any():
                    # Keep a positive anchor for tiny nonzero fractions in a sparse relation.
                    cutoff = max(cutoff, np.nextafter(u[u >= low].min(), 1.))
                keep = (low <= u) & (u < cutoff)
                if keep.any():
                    view._pair_partition[key] = (low, cutoff, data_fraction_seed)
                    view._ppi_edges[key] = (a[keep], b[keep], weights[keep])
                    view._ppi_pools[key] = pool
        if self._pheno is not None:
            p = self._pheno
            species = self._species[p["genes"]]
            rows = []
            for sp in np.unique(species):
                pool = np.flatnonzero(species == sp)
                rows.extend(pool[select(len(pool), f"phenotype/{sp}", tile_size)])
            rows = np.asarray(rows, dtype=np.int64)
            view._pheno = dict(p, genes=p["genes"][rows], label=p["label"][rows])
        return view

    @property
    def branches_by_clade_id(self) -> tuple[int, ...]:
        ordered = sorted((self._evo_meta(c)["clade_id"], self.n_branches_by_clade[c]) for c in self.n_branches_by_clade)
        return tuple(count for _, count in ordered)

    @property
    def active_evo_clades(self) -> tuple[str, ...]:
        return self._active_evo_clades

    @property
    def hours_available(self) -> bool:
        return bool(self._hours)

    @property
    def viability_available(self) -> bool:
        return bool(self._viab)

    @property
    def somatic_available(self) -> bool:
        return (not self._pancan_excluded) or any(len(pool) >= 2 for _, _, pool, _, _ in self._trans)

    @property
    def evo_available(self) -> bool:
        return bool(self._active_evo_clades)

    def _clade_allowed(self, clade, meta):
        sp = meta.get("species", "scer" if clade == "y1000" else "human")
        if sp in self.excluded_species:
            return False
        if "human" not in self.excluded_species:
            return True
        if clade in {"y1000", "scer_wgd"}:
            self._branch_audit[clade] = "yeast-only tree"
            return True
        source = meta.get("source")
        if not source:
            return False
        path = _DATA / source / "units.parquet"
        assert_path_allowed(path)
        units = pl.read_parquet(path, columns=["taxid"])
        if len(units) != meta["shape"][0] or units["taxid"].null_count():
            raise ValueError(f"Unverified branch taxonomy in {clade}")
        count = int((units["taxid"] == 9606).sum())
        self._branch_audit[clade] = {"rows": len(units), "human_rows": count, "retained": count == 0}
        # Derived ancestral states and null rates can depend on all tips in the source.
        return count == 0

    def _raw_modality(self, name, meta):
        field = _FEATURES[name][1]
        path = _DATA / f"features/{name}.parquet"
        assert_path_allowed(path)
        cols = [field] if field else meta["columns"]
        species = [s for s in self.species_names if self.evaluation or s not in self.excluded_species]
        t = pq.read_table(path, columns=["species", "gene_id", *cols], filters=[("species", "in", species)])
        gids = np.fromiter((self.gene_to_idx.get(key, self._gene_alias.get(key, -1)) for key in
                           (_key(s, g) for s, g in zip(t["species"].to_pylist(), t["gene_id"].to_pylist()))),
                           np.int64, len(t))
        keep = np.flatnonzero((gids >= 0) & (self.evaluation | self._fit[gids.clip(0)]))
        gids, first = np.unique(gids[keep], return_index=True)
        if field:
            col = t[field].combine_chunks()
            raw = col.values.to_numpy(zero_copy_only=False).reshape(len(t), -1)
        else:
            raw = pl.from_arrow(t.select(cols)).cast(pl.Float32).to_numpy()
        raw = raw[keep[first]].astype(np.float32)
        observed = np.isfinite(raw).any(1)
        gids, raw = gids[observed], raw[observed]
        fit = self._fit[gids]
        self._raw_fits[name] = int(fit.sum())
        if not fit.any():
            return None
        values = _standardize(raw, fit)[0].astype(np.float16)
        rows = np.full(self.n_genes, -1, np.int32)
        rows[gids] = np.arange(len(gids))
        return {"gene_to_row": torch.from_numpy(rows), "values": torch.from_numpy(values)}

    def _load_modalities(self, root, modalities, use_scfm):
        for name, m in modalities.items():
            group = m["group"]
            has_excluded = any(m["coverage_by_species"].get(s, 0) for s in self.excluded_species)
            if (not use_scfm and group == "scfm") or (
                self.excluded_species and (group == "phylo" or name == "conservation_phastcons")
            ):
                self._dropped.append(name)
                continue
            if has_excluded:
                # IDF/RP, graph embeddings and derived evolutionary summaries have no
                # reversible species-specific fit. Only refit directly measured descriptors.
                if name not in _FEATURES or group not in {"plm", "dna", "struct"} or not any(
                    n for sp, n in m["coverage_by_species"].items() if sp not in self.excluded_species
                ):
                    self._dropped.append(name)
                    continue
                t = self._raw_modality(name, m)
                if t is None:
                    self._dropped.append(name)
                    continue
            else:
                t = _load(root / f"mod_{name}.pt")
                if self.excluded_species and not self.evaluation:
                    rows = t["gene_to_row"].numpy()
                    ids = np.flatnonzero(self._fit & (rows >= 0))
                    values = t["values"][rows[ids].astype(np.int64)]
                    mapping = torch.full_like(t["gene_to_row"], -1)
                    mapping[ids] = torch.arange(len(ids), dtype=mapping.dtype)
                    t = {"gene_to_row": mapping, "values": values}
            if group == "evo_branch":
                self._evo_rate[m["clade"]] = (t["gene_to_row"].numpy(), t["values"].numpy())
            self.modalities[name] = ModalityTable(name, group, m["clade"], t["gene_to_row"].to(self.device),
                                                  t["values"].to(self.device))

    def _load_cohorts(self, root, meta):
        human_excluded = "human" in self.excluded_species
        # The base Hours catalog is human. Full-data cohort origins are explicit in
        # full.py. Reject unrecognized sources before opening a supervision shard.
        nonhuman_hours = {"kemmeren2014_deleteome", "hu2007_tf_deletions", "hughes2000_rosetta",
                          "mnaimneh2004_tet", "oeztuerk2022_pombe_proteome",
                          "spom_kinase_deletions_nitrogen", "holstege_doubles", "creeds_mouse", "invivo_brain_gene"}
        nonhuman_viability = {"costanzo2021_fitness", "hillenmeyer2008_chemgen", "han2010_barseq",
                              "malecki2016_respiration", "rodriguezlopez2023_phenomics", "yeastphenome_haphom",
                              "yeastphenome_het", "costanzo2016_smf", "bsub_iyo844", "orcs_yeast"}
        for name, m in meta["hours"].items():
            if human_excluded and name not in nonhuman_hours:
                continue
            t = _arrays(root / f"hours_{name}.pt")
            if self.excluded_species:
                # Registry IDs are the only fields inspected before accepting a shard.
                ok = self._fit[t["target"]]
                if "target_b" in t:
                    b = t["target_b"]
                    ok &= (b < 0) | self._fit[b.clip(0)]
                if not ok.any():
                    continue
                t = {k: v[ok] for k, v in t.items()}
                g = t["readout_genes"]
                if not self._fit[g[g >= 0]].all():
                    raise ValueError(f"Excluded readout in {name}")
                m = dict(m, measured_readouts=int((g >= 0).sum()))
            self._hours.append((m, t))
        for name, m in meta["viability"].items():
            if human_excluded and name not in nonhuman_viability:
                continue
            t = _arrays(root / f"viab_{name}.pt")
            if self.excluded_species:
                ok = self._fit[t["genes"]]
                if not ok.any():
                    continue
                if not ok.all():
                    t = dict(t, genes=t["genes"][ok], values=t["values"][..., ok])
            valid = np.flatnonzero(np.isfinite(t["values"]).ravel()).astype(np.int32)
            if valid.size:
                self._viab.append((m["cohort_id"], t, valid))

    def _merge_full(self, root: Path, full: dict) -> None:
        """Merge the full-data sidecar cohorts into an in-memory copy of the manifest.

        New cohorts carry IDs after the base ones; Hours doubles of a base screen reuse its
        cohort ID. The merged manifest feeds the store digest, so a full-data checkpoint
        reloads only against the same base store and sidecar."""
        meta = json.loads(json.dumps(self.manifest))
        cohorts = meta["cohorts"]
        for name, cid in full["cohorts"].items():
            if cohorts.get(name, cid) != cid or (name not in cohorts and cid in cohorts.values()):
                raise ValueError(f"Full-data cohort {name!r} collides with the base store")
            cohorts[name] = cid
        if sorted(cohorts.values()) != list(range(len(cohorts))):
            raise ValueError("Full-data cohort IDs must extend the base IDs contiguously")
        for name, m in full["hours"].items():
            if name in meta["hours"]:
                raise ValueError(f"Full-data Hours cohort {name!r} collides with the base store")
            meta["hours"][name] = m
        for name, m in full["viability"].items():
            if name in meta["viability"]:
                raise ValueError(f"Full-data viability cohort {name!r} collides with the base store")
            meta["viability"][name] = m
        self._load_cohorts(root, full)
        if full.get("phenotypes"):
            meta["phenotypes"] = full["phenotypes"]
            p = _arrays(root / "pheno.pt")
            sel = self._fit[p["genes"]]
            if sel.any():
                self._pheno = dict(p, genes=p["genes"][sel], label=p["label"][sel])
        for name, m in full.get("trans", {}).items():
            meta["somatic"][f"trans_{name}"] = m
            if m["species"] in self.excluded_species:
                continue
            self._extra_trans.append((name, m["cohort_id"], _arrays(root / f"trans_{name}.pt")))
        self.manifest = meta
        self.n_cohorts = len(cohorts)

    @classmethod
    def build_evo_sidecar(cls, out_dir: Path = EVO_SIDECAR_DIR, data_dir: Path = DATA_V2_DIR,
                          clades: dict[str, tuple[str, str]] | None = None) -> Path:
        """Write the additive Dollo sidecar shards for non-base focal-species clades.

        Each shard mirrors the base `evo_<clade>.pt` layout: binary onset events, at-risk
        exposures, branch lengths, and the ML-supported loss events, restricted to store
        genes in split 0. These clades have no measured per-branch substitution-rate
        matrix, so `rate` stays unmeasured everywhere (all NaN) and their tiles supervise
        only onset co-loss. The `pairs_*` co-loss and null-model tables shipped beside
        the matrices are pair-level data and stay unread. Sources without a maximum-
        likelihood loss matrix (loss_ml.npz) use their Dollo onset events as the lost state."""
        base = cls.load(data_dir)
        split = base.gene_split.numpy()
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        for stale in out.glob("evo_*.pt"):
            stale.unlink()
        meta: dict[str, dict] = {}
        clade_id = len(_CLADES)
        for clade, (species, source) in (_SIDECAR_EVO_CLADES if clades is None else clades).items():
            src = _DATA / "evo" / source
            has_ml = (src / "loss_ml.npz").exists()
            for file in ("genes.parquet", "units.parquet", "loss.npz", "atrisk.npz",
                         *(("loss_ml.npz",) if has_ml else ())):
                assert_path_allowed(src / file)
            genes = pl.read_parquet(src / "genes.parquet", columns=["gene"])["gene"].to_list()
            units = pl.read_parquet(src / "units.parquet")
            # ODB/Ensembl fits carry branch lengths in Ma; the fungal and WGD fits in Myr.
            br_len = units["length_ma" if "length_ma" in units.columns else "length_myr"].to_numpy()
            br_len = np.nan_to_num(br_len.astype(np.float32), nan=0.0)
            onset = sparse.load_npz(src / "loss.npz").toarray()
            atrisk = sparse.load_npz(src / "atrisk.npz").toarray()
            lost = sparse.load_npz(src / ("loss_ml.npz" if has_ml else "loss.npz")).toarray()
            if not (onset.shape == atrisk.shape == lost.shape == (len(br_len), len(genes))
                    and np.isfinite(br_len).all()):
                raise ValueError(f"{clade}: loss matrices do not match their annotations")
            onset, atrisk, lost = (a.astype(np.uint8) for a in (onset, atrisk, lost))
            idx = np.asarray([
                base.gene_to_idx.get(key, base._gene_alias.get(key, -1))
                for key in (f"{species}:{g}" for g in genes)
            ], dtype=np.int64)
            mapped = idx >= 0
            # One column per store gene: keep the first occurrence of a repeated symbol.
            keep = np.zeros(len(genes), dtype=bool)
            seen: set[int] = set()
            for j in np.flatnonzero(mapped):
                gene = int(idx[j])
                if gene not in seen:
                    seen.add(gene)
                    keep[j] = True
            train = keep & (split[idx.clip(min=0)] == 0) & (base._eff_split[idx.clip(min=0)] == 0) & atrisk.any(0)
            cols = np.flatnonzero(train).astype(np.int32)
            if len(cols) < _SIDECAR_MIN_POOL:
                # dmel is the one candidate below the trainer's fixed tile width.
                print(f"skipping {clade}: {len(cols)} eligible genes below the "
                      f"{_SIDECAR_MIN_POOL}-gene tile floor")
                continue
            assert_train_orthogroups_only(idx[cols], base.gene_split)
            probs = np.zeros_like(onset, dtype=np.float16)
            probs[:, cols] = _coloss_null(onset[:, cols], atrisk[:, cols], br_len.astype(np.float32))
            _save(out / f"evo_{clade}.pt", genes=idx, train_cols=cols,
                  rate=np.full(onset.shape, np.nan, dtype=np.float16), post_b=lost,
                  present=((atrisk > 0) & (lost == 0)).astype(np.uint8), onset_b=onset,
                  atrisk_b=atrisk, coloss_prob=probs, br_len=br_len.astype(np.float32))
            meta[clade] = {
                "clade_id": clade_id, "species": species, "source": f"evo/{source}",
                "shape": [int(onset.shape[0]), len(cols)],
                "dollo_shape": [int(onset.shape[0]), int(onset.shape[1])],
                "eligible_genes": len(cols), "mapped_genes": int(mapped.sum()),
                "duplicate_symbols_dropped": int(mapped.sum() - keep.sum()),
                "rate_source": None, "lost_state": "loss_ml" if has_ml else "loss",
            }
            clade_id += 1
        _write_json(out / "manifest.json", {"format": _FORMAT, "clades": meta})
        return out

    @classmethod
    def build_phys_sidecar(cls, out_dir: Path = PHYS_SIDECAR_DIR, data_dir: Path = DATA_V2_DIR) -> Path:
        """Write the additive physical-interactome sidecar on CPU.

        Pure experimental sources only: PPI node embeddings (node2vec and spectral) and
        graph statistics, pan-species raw expression atlases, localization, abundance,
        and haploinsufficiency, standardized on split-zero genes, plus the split-0
        physical-binding edge table that supervises the seconds primitive. The base
        store manifest is never modified, so base checkpoints stay loadable without it."""
        base = cls.load(data_dir)
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        for stale in out.glob("*.pt"):
            stale.unlink()
        builder = _Builder(out)
        builder.registry()
        (out / "genes.pt").unlink()  # the sidecar ships no registry of its own
        lo, hi, edge_species, n_sources = _phys_parts(builder, base)
        _save(out / "ppi_edges.pt", a=lo, b=hi, species=edge_species, n_sources=n_sources)
        by_species = {sp: int((edge_species == j).sum()) for j, sp in enumerate(base.species_names)}
        _write_json(out / "manifest.json", {
            "format": _FORMAT,
            "modalities": builder.meta["modalities"],
            "scaling": builder.audit["scaling"],
            "fit_policy": _FIT_POLICY,
            "ppi": {"source": "features/ppi_physical_union_v3.parquet",
                    "edges": len(lo), "by_species": by_species},
        })
        return out

    @staticmethod
    def _tcga_strata(shard):
        path = _DATA / "evo/tcga_pancan/units.parquet"
        assert_path_allowed(path)
        units = pl.read_parquet(path, columns=["cohort", "nonsilent"])
        cohort, burden = units["cohort"].to_numpy(), units["nonsilent"].to_numpy()
        _, group = np.unique(cohort, return_inverse=True)
        if not np.array_equal(group, shard["group"]):
            raise ValueError("TCGA burden annotations are not aligned with the inactivation shard")
        inact = sparse.csr_matrix(shard["inact"], dtype=np.float32)
        result = []
        for g in np.unique(group):
            rows = np.flatnonzero((group == g) & np.isfinite(burden))
            if not len(rows):
                continue
            quartile = np.searchsorted(np.quantile(burden[rows], [0.25, 0.5, 0.75]), burden[rows], side="left")
            for q in range(4):
                sel = rows[quartile == q]
                if len(sel) > 1:
                    result.append(inact[:, sel].tocsr())
        if not result:
            raise ValueError("No usable TCGA tumor/TMB strata")
        return result

    @property
    def seconds_available(self) -> bool:
        """True when the physical-interactome sidecar supplies the seconds primitive."""
        return bool(self.physical_pools(2))

    def physical_pools(self, tile_size):
        return [k for k, genes in (self._ppi_pools or {}).items()
                if self._pool_relation[k] == 0 and len(genes) >= tile_size]

    def trans_pools(self, tile_size):
        return [i for i, (key, _, genes, _, _) in enumerate(self._trans)
                if len(genes) >= tile_size and (self._pancan_excluded or key in ("somatic_trans", "trans_pcawg_wgs"))]

    def pancan_available(self, tile_size):
        return (not self._pancan_excluded and len(self._pancan["focal"]) > 0
                and len(self._pancan["background"]) >= tile_size)

    @property
    def phenotypes_available(self) -> bool:
        """True when the full-data sidecar supplies the mutant-phenotype primitive."""
        return self._pheno is not None

    @property
    def n_pheno_terms(self) -> int:
        return 0 if self._pheno is None else int(self._pheno["label"].shape[1])

    def prepare_neighborhoods(self):
        if self._neighbors is not None:
            return
        pools = {k: self._evo[k]["genes"][self._evo[k]["train_cols"]] for k in self._active_evo_clades}
        for key, _, genes, _, _ in self._trans:
            pools[key] = genes
        if not self._pancan_excluded:
            pools["somatic_pancan"] = np.concatenate((self._pancan["focal"], self._pancan["background"]))
        if self._ppi_pools is not None:
            # Physical-interactome tile pools: split-0 genes with at least one binding edge.
            pools.update(self._ppi_pools)
        neighbors = {}
        proteins = ("plm_esm2_650m", "plm_esm2_3b", "plm_prott5")
        tables = [self.modalities[n] for n in proteins if n in self.modalities]
        if not tables:
            tables = list(self.modalities.values())[:3]
        for key, genes in pools.items():
            assert_train_orthogroups_only(genes, self._split)
            best = max(tables, key=lambda t: int((t.gene_to_row[genes] >= 0).sum()))
            rows = best.gene_to_row[genes].cpu().numpy()
            measured = np.flatnonzero(rows >= 0)
            # Similarities are exact cosine comparisons, computed in chunks to bound memory.
            view = torch.nn.functional.normalize(best.values[rows[measured]].cpu().float(), dim=-1)
            slots = np.full((len(genes), 16), -1, dtype=np.int32)
            if len(view) > 1:
                for start in range(0, len(view), 256):
                    scores = view[start:start + 256] @ view.T
                    i = torch.arange(len(scores))
                    scores[i, start + i] = -torch.inf
                    near = scores.topk(min(16, len(view) - 1), dim=-1).indices.numpy()
                    slots[measured[start:start + len(scores)], :near.shape[1]] = measured[near]
            neighbors[key] = slots
        self._neighbors = neighbors
        self._pools = pools

    # Co-essentiality and evolutionary-rate sources for pathway-aware tile seeding.
    # Single-KO viability profiles and branch-rate matrices only: zero genetic-interaction
    # and zero SL data, split-0 genes only.
    FUNCTIONAL_VIAB_COHORTS = ("depmap_26q1", "costanzo2021_fitness", "rodriguezlopez2023_phenomics")

    def enable_pathway_tiles(self):
        """Build split-0 co-essentiality/ERC neighbor tables beside the PLM ones.

        Each split-0 gene gets a profile of condition-standardized single-KO viability
        effects and, when allowed, standardized branch-rate rows. Neighbors
        use cosine similarity with zero contribution from missing measurements."""
        if self._functional is not None:
            return
        self.prepare_neighborhoods()
        split0 = np.flatnonzero(self._fit)
        pos = np.full(self.n_genes, -1, dtype=np.int64)
        pos[split0] = np.arange(len(split0))
        blocks = []
        wanted = {m["cohort_id"] for name in self.FUNCTIONAL_VIAB_COHORTS
                  if (m := self.manifest["viability"].get(name)) is not None}
        for cid, t, _ in self._viab:
            if cid not in wanted:
                continue
            values = np.asarray(t["values"], dtype=np.float32)
            if values.ndim == 1:
                values = values[None]
            finite = np.isfinite(values)
            count = finite.sum(axis=1, keepdims=True)
            mean = np.where(count > 0, np.nansum(values, axis=1, keepdims=True) / count.clip(1), 0.0)
            spread = np.sqrt(np.where(count > 1,
                                       np.nansum((values - mean) ** 2, axis=1, keepdims=True)
                                       / count.clip(1), 1.0))
            z = np.where(finite & (spread > 1e-6), (values - mean) / np.maximum(spread, 1e-6), 0.0).astype(np.float32)
            genes = np.asarray(t["genes"], dtype=np.int64)
            keep = pos[genes] >= 0
            block = np.zeros((len(split0), z.shape[0]), dtype=np.float32)
            block[pos[genes[keep]]] = z[:, keep].T
            blocks.append(block)
        for mapping, rates in self._evo_rate.values():
            rows = mapping[split0]
            has = rows >= 0
            rate = np.nan_to_num(rates[rows[has]].astype(np.float32), nan=0.0)
            block = np.zeros((len(split0), rates.shape[1]), dtype=np.float32)
            block[has] = rate
            blocks.append(block)
        profiles = np.concatenate(blocks, axis=1) if blocks else np.empty((len(split0), 0), np.float32)
        functional = {}
        for key, genes in self._pools.items():
            table = np.full((len(genes), 16), -1, dtype=np.int32)
            rows = pos[genes]
            measured = np.flatnonzero((rows >= 0)
                                      & (np.linalg.norm(profiles[rows.clip(min=0)], axis=1) > 0))
            if len(measured) > 1:
                view = torch.nn.functional.normalize(
                    torch.from_numpy(profiles[rows[measured]]).float(), dim=-1)
                for start in range(0, len(view), 256):
                    scores = view[start:start + 256] @ view.T
                    i = torch.arange(len(scores))
                    scores[i, start + i] = -torch.inf
                    near = scores.topk(min(16, len(view) - 1), dim=-1).indices.numpy()
                    table[measured[start:start + len(scores)], :near.shape[1]] = measured[near]
            functional[key] = table
        self._functional = functional
        # Physical-PPI neighbor tables, ranked by supporting sources: complexes and
        # interactomes seed tiles with connected binding partners.
        if self._ppi_edges is not None:
            ppi: dict[str, np.ndarray] = {}
            for key, (ea, eb, sources) in self._ppi_edges.items():
                size = len(self._pools[key])
                table = np.full((size, 16), -1, dtype=np.int32)
                order = np.lexsort((-sources, ea))
                ea_s, eb_s = ea[order], eb[order]
                degree = np.bincount(ea_s, minlength=size)
                starts = np.concatenate(([0], np.cumsum(degree)[:-1]))
                take = np.minimum(degree, 16)
                rows = np.repeat(np.arange(size), take)
                # Slot positions index the capped output; starts index the sorted edges.
                slot = np.arange(int(take.sum())) - np.repeat(
                    np.concatenate(([0], np.cumsum(take)[:-1])), take)
                table[rows, slot] = eb_s[np.repeat(starts, take) + slot]
                ppi[key] = table
            self._ppi_neighbors = ppi

    @staticmethod
    def _neighbor_tile(table, count, size, gen, seeds):
        seeds = np.arange(count) if seeds is None else seeds
        populated = seeds[table[seeds, 0] >= 0]
        if not len(populated):
            return gen.choice(count, size, replace=False)
        sampled = gen.choice(populated, min(len(populated), (size + 7) // 8), replace=False)
        chosen = dict.fromkeys(sampled.tolist())
        for row in sampled:
            added = 0
            for candidate in table[row]:
                if candidate < 0 or len(chosen) >= size:
                    break
                if candidate not in chosen:
                    chosen[int(candidate)] = None
                    added += 1
                if added == 7:
                    break
        if len(chosen) < size:
            available = np.setdiff1d(np.arange(count), np.fromiter(chosen, dtype=np.int64))
            chosen.update(dict.fromkeys(gen.choice(available, size - len(chosen), replace=False).tolist()))
        return np.fromiter(chosen, dtype=np.int64)

    def _tile_indices(self, key, count, size, gen, seeds=None):
        if self.held_out:
            return gen.choice(count, size, replace=False)
        if self._neighbors is None:
            self.prepare_neighborhoods()
        table = self._neighbors[key]
        if self._functional is None:
            if gen.random() >= 0.5:
                return gen.choice(count, size, replace=False)
            return self._neighbor_tile(table, count, size, gen, seeds)
        # Balanced thirds: 1/3 uniform, 1/3 functional (co-essentiality/ERC), 1/3 PLM;
        # pools with a physical-PPI table draw balanced quarters (adding physical-PPI).
        draw = gen.random()
        ppi_table = None if self._ppi_neighbors is None else self._ppi_neighbors.get(key)
        if ppi_table is not None:
            if draw < 0.25:
                return gen.choice(count, size, replace=False)
            table = (self._functional[key] if draw < 0.50
                     else ppi_table if draw < 0.75 else table)
        else:
            if draw < 1.0 / 3.0:
                return gen.choice(count, size, replace=False)
            table = self._functional[key] if draw < 2.0 / 3.0 else table
        return self._neighbor_tile(table, count, size, gen, seeds)

    def sample_hours_batch(
        self, batch_size: int, n_top: int = 256, n_neg: int = 256, rng=None, device=None,
    ) -> HoursBatch:
        _positive(batch_size=batch_size)
        if not 0 <= n_top <= _TOP or not 0 <= n_neg <= _NEG_POOL or n_top + n_neg == 0:
            raise ValueError(f"Hours requires 0 <= n_top <= {_TOP}, 0 <= n_neg <= {_NEG_POOL}, and nonzero width")
        gen = _rng(rng, self._random)
        weights = _sqrt_prob([m["measured_readouts"] for m, _ in self._hours])
        choose = gen.choice(len(self._hours), size=batch_size, p=weights)
        gids = np.full((batch_size, n_top + n_neg), -1, dtype=np.int64)
        delta = np.zeros(gids.shape, dtype=np.float32)
        target = np.empty(batch_size, dtype=np.int64)
        cells = np.empty_like(target)
        modes = np.empty_like(target)
        cohorts = np.empty_like(target)
        target_b = np.full_like(target, -1)
        for j in np.unique(choose):
            pos = np.flatnonzero(choose == j)
            m, t = self._hours[j]
            rows = (gen.choice(t["sample_rows"], size=len(pos)) if "sample_rows" in t
                    else gen.integers(len(t["target"]), size=len(pos)))
            target[pos], cells[pos], modes[pos], cohorts[pos] = t["target"][rows], t["cell"][rows], m["mode"], m["cohort_id"]
            if "mode" in t:
                # Curated signature collections mix knockout, knockdown, and overexpression.
                modes[pos] = t["mode"][rows]
            if "target_b" in t:
                target_b[pos] = t["target_b"][rows]
            top = min(n_top, m["top"])
            gids[pos, :top] = t["readout_genes"][rows, :top]
            delta[pos, :top] = t["values"][rows, :top]
            neg = min(n_neg, m["negative_pool"])
            if neg:
                ix = gen.permuted(np.broadcast_to(np.arange(m["negative_pool"]), (len(pos), m["negative_pool"])),
                                  axis=1)[:, :neg] + m["top"]
                gids[pos, n_top:n_top + neg] = t["readout_genes"][rows[:, None], ix]
                delta[pos, n_top:n_top + neg] = t["values"][rows[:, None], ix]
        return _batch(HoursBatch, device or self.device, cell_idx=self.cells.resolve(cells, self._species[target]), species_id=self._species[target],
                      pert_gene=target, pert_mode=modes, readout_genes=gids, delta_x=delta, readout_mask=gids >= 0,
                      cohort_id=cohorts, pert_gene_b=target_b)

    def sample_viab_batch(self, batch_size: int, rng=None, device=None) -> ViabBatch:
        _positive(batch_size=batch_size)
        gen = _rng(rng, self._random)
        weights = _sqrt_prob([len(valid) for _, _, valid in self._viab])
        cid, t, valid = self._viab[gen.choice(len(self._viab), p=weights)]
        mode = int(np.asarray(t["mode"]).item()) if "mode" in t else -1
        data = t["values"]
        block = None
        if data.ndim == 2 and batch_size == 512 and data.shape[0] >= 16 and data.shape[1] >= 32:
            row_ids = np.unique(t["cells"], return_index=True)[1]
            mapped = row_ids[t["cells"][row_ids] >= 0]
            rows = gen.choice(mapped if len(mapped) >= 16 else data.shape[0], 16, replace=False)
            measured = np.flatnonzero(np.isfinite(data[rows]).any(0))
            cols = gen.choice(measured if len(measured) >= 32 else data.shape[1], 32, replace=False)
            cells = np.repeat(t["cells"][rows], 32)
            gids = np.tile(t["genes"][cols], 16)
            target = data[np.ix_(rows, cols)].astype(np.float32).ravel()
            block = (16, 32)
        else:
            ix = valid[gen.integers(len(valid), size=batch_size)]
            if data.ndim == 2:
                ri, ci = np.divmod(ix, data.shape[1])
                cells, gids, target = t["cells"][ri], t["genes"][ci], data[ri, ci].astype(np.float32)
            else:
                gids, target = t["genes"][ix], data[ix].astype(np.float32)
                cells = np.full(batch_size, -1, dtype=np.int64)
        cohorts = np.full(batch_size, cid, dtype=np.int64)
        return _batch(ViabBatch, device or self.device, cell_idx=self.cells.resolve(cells, self._species[gids]), species_id=self._species[gids], gene_a=gids,
                      gene_b=np.full_like(gids, -1), target=target, is_pair=np.zeros(batch_size, dtype=bool),
                      cohort_id=cohorts, pert_mode=np.full(batch_size, mode, dtype=np.int64), block_shape=block)

    def _pancan_tile(self, size, gen):
        d = self._pancan
        pool = np.concatenate((d["focal"], d["background"]))
        ix = self._tile_indices("somatic_pancan", len(pool), size, gen, np.arange(len(d["focal"])))
        if not np.any(ix < len(d["focal"])):
            ix[0] = gen.integers(len(d["focal"]))
        genes = pool[ix].astype(np.int64)
        i, j = np.triu_indices(size, 1)
        swap = (d["q_index"][genes[i]] < 0) & (d["q_index"][genes[j]] >= 0)
        i, j = np.where(swap, j, i), np.where(swap, i, j)
        use = (d["q_index"][genes[i]] >= 0) & (d["chrom"][genes[i]] != d["chrom"][genes[j]])
        i, j = i[use], j[use]
        row, col = d["q_index"][genes[i]], d["gene_index"][genes[j]]
        val = d["dw_dmg"][row, col].astype(np.float32)
        weight = d["e_noepi_neg_d"][row, col].astype(np.float32)
        use = np.isfinite(val) & np.isfinite(weight) & (weight > 0)
        return genes, i[use], j[use], val[use], weight[use]

    def _trans_tile(self, size, gen, cohort: int = 0):
        key, _, pool, pool_chr, strata = self._trans[cohort]
        cols = self._tile_indices(key, len(pool), size, gen)
        genes = pool[cols].astype(np.int64)
        i, j = np.triu_indices(size, 1)
        numerator = np.zeros((size, size), dtype=np.float32)
        denom = np.zeros_like(numerator)
        weight = np.zeros_like(numerator)
        for inact in strata:
            v = inact[cols]
            n = v.shape[1]
            a = (v @ v.T).toarray()
            count = np.asarray(v.sum(1)).ravel()
            b, c = count[:, None] - a, count[None, :] - a
            d = n - a - b - c
            valid = (count > 0) & (count < n)
            use = valid[:, None] & valid[None, :]
            numerator += (a * d / n) * use
            denom += (b * c / n) * use
            weight += (count[:, None] * count[None, :] / n) * use
        use = (weight[i, j] > 0) & (pool_chr[cols[i]] != pool_chr[cols[j]])
        i, j = i[use], j[use]
        return genes, i, j, np.log((numerator[i, j] + 0.5) / (denom[i, j] + 0.5)), weight[i, j]

    def sample_somatic_tile(self, tile_size: int = 64, n_tiles: int = 8, rng=None, device=None) -> SomaticTileBatch:
        _positive(n_tiles=n_tiles)
        gen = _rng(rng, self._random)
        if tile_size < 2:
            raise ValueError("Somatic tiles need at least two genes")
        eligible_trans = self.trans_pools(tile_size)
        pancan = self.pancan_available(tile_size)
        if not (pancan or eligible_trans):
            raise ValueError("No eligible co-inactivation cohort fills one somatic tile")
        pools: list[tuple[str, int, int]] = []
        if pancan:
            pools.append(("pancan", -1, len(self._pancan["focal"]) + len(self._pancan["background"])))
        for idx in eligible_trans:
            pools.append(("trans", idx, len(self._trans[idx][2])))
        pool_weights = _sqrt_prob([sz for _, _, sz in pools])
        choices = gen.choice(len(pools), size=n_tiles, p=pool_weights)
        cohort, genes, i, j, tile, target, weight = [], [], [], [], [], [], []
        for t, choice in enumerate(choices):
            kind, k, _ = pools[choice]
            if kind == "trans":
                g, a, b, y, w = self._trans_tile(tile_size, gen, k)
                cid = self._trans[k][1]
            else:
                g, a, b, y, w = self._pancan_tile(tile_size, gen)
                cid = self.manifest["somatic"]["pancan"]["cohort_id"]
            cohort.append(cid)
            genes.append(g)
            i.append(a)
            j.append(b)
            tile.append(np.full(len(a), t, dtype=np.int64))
            target.append(y)
            weight.append(w)
        return _batch(SomaticTileBatch, device or self.device, cohort_id=np.asarray(cohort, dtype=np.int64),
                      genes=np.stack(genes), pair_i=np.concatenate(i), pair_j=np.concatenate(j),
                      tile_idx=np.concatenate(tile), target_logodds=np.concatenate(target),
                      pair_weight=np.concatenate(weight))

    def sample_seconds_tile(self, tile_size: int = 64, n_tiles: int = 4, pairs_per_tile: int = 256,
                            rng=None, device=None) -> PpiTileBatch:
        """Physical-interactome tiles for the seconds primitive.

        Tiles seed from the same neighbor mixture as the other pathway pools. Labels
        are the split-0 binding edges inside the tile plus tile-internal non-edges up
        to a fixed width, so every batch carries explicit positives and negatives."""
        _positive(n_tiles=n_tiles, pairs_per_tile=pairs_per_tile)
        if self._ppi_pools is None:
            raise ValueError("The seconds primitive requires the physical-interactome sidecar")
        gen = _rng(rng, self._random)
        eligible = self.physical_pools(tile_size)
        if not eligible:
            raise ValueError("No species pool fills one physical-interactome tile")
        iu, ju = np.triu_indices(tile_size, 1)
        all_pairs = iu * tile_size + ju
        genes_all, pi, pj, y, w, ti, sp_all, rel = [], [], [], [], [], [], [], []
        weights = _sqrt_prob([len(self._ppi_edges[key][0]) for key in eligible])
        for tile, key in enumerate(gen.choice(eligible, size=n_tiles, p=weights)):
            pool = self._ppi_pools[key]
            ix = self._tile_indices(key, len(pool), tile_size, gen)
            ea, eb, sources = self._ppi_edges[key]
            if self._pair_partition is not None:
                # Anchor one retained binding edge even in sparse fractional pools.
                edge = gen.integers(len(ea))
                endpoints = np.array([ea[edge], eb[edge]])
                ix = np.concatenate((endpoints, ix[~np.isin(ix, endpoints)][:tile_size - 2]))
            genes = pool[ix].astype(np.int64)
            local = np.full(len(pool), -1, dtype=np.int64)
            local[ix] = np.arange(tile_size)
            chosen = np.zeros(len(pool), dtype=bool)
            chosen[ix] = True
            all_hit = np.flatnonzero(chosen[ea] & chosen[eb])
            if all_hit.size:
                # Exclude every true split-0 binding edge in the tile from the negative pool,
                # even when positives are capped to pairs_per_tile // 2.
                all_lo = np.minimum(local[ea[all_hit]], local[eb[all_hit]])
                all_hi = np.maximum(local[ea[all_hit]], local[eb[all_hit]])
                taken = np.unique(all_lo * tile_size + all_hi)
            else:
                taken = np.empty(0, dtype=np.int64)
            hit = (gen.choice(all_hit, pairs_per_tile // 2, replace=False)
                   if all_hit.size > pairs_per_tile // 2 else all_hit)
            if hit.size:
                # Map pool-local endpoints to tile-local positions, low index first.
                lo = local[ea[hit]]
                hi = local[eb[hit]]
                pos_i, pos_j = np.minimum(lo, hi), np.maximum(lo, hi)
                pos_w = 0.5 + 0.5 * np.clip(sources[hit], 1, 4) / 4
            else:
                pos_i = pos_j = np.empty(0, dtype=np.int64)
                pos_w = np.empty(0, dtype=np.float32)
            n_neg = pairs_per_tile - len(pos_i)
            available = ~np.isin(all_pairs, taken)
            if self._pair_partition is not None:
                low, high, seed = self._pair_partition[key]
                u = _pair_uniform(genes[iu], genes[ju], seed)
                available &= (low <= u) & (u < high)
            free = np.flatnonzero(available)
            neg = gen.choice(free, min(len(free), n_neg), replace=False)
            neg_i, neg_j = iu[neg], ju[neg]
            pad = pairs_per_tile - len(pos_i) - len(neg)
            block_i = np.concatenate((pos_i, neg_i, np.zeros(pad, dtype=np.int64)))
            block_j = np.concatenate((pos_j, neg_j, np.ones(pad, dtype=np.int64)))
            label = np.concatenate((np.ones(len(pos_i), dtype=np.float32),
                                    np.zeros(len(neg) + pad, dtype=np.float32)))
            weight = np.concatenate((pos_w, np.ones(len(neg), dtype=np.float32),
                                     np.zeros(pad, dtype=np.float32)))
            genes_all.append(genes)
            pi.append(block_i)
            pj.append(block_j)
            y.append(label)
            w.append(weight)
            ti.append(np.full(pairs_per_tile, tile, dtype=np.int64))
            sp_all.append(self._species[genes[0]])
            rel.append(self._pool_relation[key])
        return _batch(PpiTileBatch, device or self.device, genes=np.stack(genes_all),
                      pair_i=np.concatenate(pi), pair_j=np.concatenate(pj), label=np.concatenate(y),
                      pair_weight=np.concatenate(w), tile_idx=np.concatenate(ti),
                      species_id=np.asarray(sp_all, dtype=np.int64),
                      relation=np.asarray(rel, dtype=np.int64))

    def sample_pheno_tile(self, tile_size: int = 64, n_tiles: int = 4, rng=None, device=None) -> PhenoBatch:
        """Single-species tiles of split-0 genes with curated mutant phenotypes.

        Each tile draws one species with at least tile_size phenotyped genes; its mask
        admits that species' phenotype vocabulary only (closed world within the
        phenotyped genes of one curated source)."""
        _positive(n_tiles=n_tiles)
        if self._pheno is None:
            raise ValueError("The phenotype primitive requires the full-data sidecar")
        gen = _rng(rng, self._random)
        p = self._pheno
        row_species = self._species[p["genes"]]
        eligible = [j for j in np.unique(row_species) if (row_species == j).sum() >= tile_size]
        if not eligible:
            raise ValueError("No species fills one phenotype tile")
        genes, species, label, mask = [], [], [], []
        for _ in range(n_tiles):
            sp = eligible[gen.integers(len(eligible))]
            rows = gen.choice(np.flatnonzero(row_species == sp), tile_size, replace=False)
            genes.append(p["genes"][rows].astype(np.int64))
            species.append(sp)
            label.append(p["label"][rows].astype(np.float32))
            mask.append(np.broadcast_to(p["term_species"] == sp, label[-1].shape))
        return _batch(PhenoBatch, device or self.device, genes=np.stack(genes),
                      species_id=np.asarray(species, dtype=np.int64), label=np.stack(label),
                      mask=np.stack(mask))

    def _evo_meta(self, clade: str) -> dict:
        return self.manifest["evo"].get(clade) or self._sidecar_meta[clade]

    def sample_evo_tile(
        self, clade: str, tile_size: int = 64, n_branches: int = 16, rng=None, device=None,
    ) -> EvoTileBatch:
        clade = clade if clade in self._evo else f"toga2_{clade}"
        if clade not in self._evo:
            raise ValueError(f"Unknown clade {clade!r}; expected one of {tuple(self._evo)}")
        d = self._evo[clade]
        if not 2 <= tile_size <= len(d["train_cols"]):
            raise ValueError("Evolutionary tile size exceeds the distinct-gene pool or is below two")
        if not 1 <= n_branches <= self.n_branches_by_clade[clade]:
            raise ValueError("Evolutionary branch count exceeds the fitted clade or is below one")
        gen = _rng(rng, self._random)
        cols = self._tile_indices(clade, len(d["train_cols"]), tile_size, gen)
        genes = d["genes"][d["train_cols"][cols]].astype(np.int64)
        branches = gen.choice(self.n_branches_by_clade[clade], n_branches, replace=False)
        i, j = np.triu_indices(tile_size, 1)
        train = self._evo_train[clade]
        if "sample_cols" in d:
            cols = d["sample_cols"][cols]
        raw = train["rate"][cols].T.astype(np.float32)
        measured = np.isfinite(raw)
        lost, present = train["post_b"][cols].T.astype(bool), train["present"][cols].T
        if clade == "y1000":
            lost &= d["comp"][:, None] >= 0.8
        rate = np.where(measured.T, raw.T, 0)
        dw, support = _conditional_rate(
            lost.T.astype(np.float32), present.T.astype(np.float32), measured.T.astype(np.float32), rate)
        pair_dw, pair_support = _directional_rates(dw, support, i, j)

        o = train["onset_b"][cols].T
        a = train["atrisk_b"][cols].T
        p = train["coloss_prob"][cols].T.astype(np.float32)
        exp = _cross(p, p)[i, j]
        var = (exp - _cross(p ** 2, p ** 2)[i, j]).clip(1e-4)
        coloss = (_cross(o, o)[i, j] - exp) / np.sqrt(var)
        coloss_ok = (_cross(a, a)[i, j] >= 10) & (exp > 1e-5)
        # Family-wide losses share ancestry and are not independent evidence of functional co-loss.
        if self._paralog_pairs.size:
            keys = np.minimum(genes[i], genes[j]) * self.n_genes + np.maximum(genes[i], genes[j])
            pos = self._paralog_pairs.searchsorted(keys).clip(max=self._paralog_pairs.size - 1)
            coloss_ok &= self._paralog_pairs[pos] != keys
        mapping = self._evo_rate.get(clade)
        if "rate_units" in train:
            mu, sd, counts = train["rate_units"]
            omega_mask = measured[branches] & (counts[branches, None] > 0)
            omega = (raw[branches] - mu[branches, None]) / sd[branches, None]
        elif mapping is not None:
            mapping, rates = mapping
            omega_mask = measured[branches]
            omega = rates[np.ix_(mapping[genes], branches)].T.astype(np.float32)
        else:
            # Sidecar clades carry no measured rates: the omega readout stays masked off.
            omega_mask = np.zeros((len(branches), tile_size), dtype=bool)
            omega = np.zeros((len(branches), tile_size), dtype=np.float32)
        return _batch(EvoTileBatch, device or self.device, clade=clade,
                      clade_id=self._evo_meta(clade)["clade_id"], branch_idx=branches, genes=genes,
                      branch_omega=np.where(omega_mask, omega, 0), omega_mask=omega_mask, pair_i=i, pair_j=j,
                      cond_dw_target=pair_dw, cond_dw_support=pair_support,
                      onset_coloss_target=np.where(coloss_ok, coloss, 0), onset_coloss_mask=coloss_ok,
                      masked_clade=clade, masked_branch_idx=branches)

    def load_slb_eval_arrays(self, split: str = "val", track: str = "main") -> dict[str, Any]:
        """Read SLB labels only when requested; return row-aligned NumPy arrays."""
        if split not in {"val", "test"}:
            raise ValueError("SLB eval split must be 'val' or 'test'")
        if track in {"main", "human"}:
            stem = split
        elif track in {"xspecies", "xmech", "xkingdom"} or re.fullmatch(r"loao_(afr|eas|eur)", track):
            stem = f"{track}_target_val" if split == "val" else f"{track}_test"
        else:
            raise ValueError(f"Unknown SLB eval track: {track!r}")
        from sl.data import SLB_DIR, load_split

        if SLB_DIR.resolve() != (_DATA / "slb").resolve():
            raise ValueError("SLB evaluation and the Principia corpus must share their split registry")
        assert_path_allowed(SLB_DIR)
        if not stem.endswith("_target_val"):
            assert_path_allowed(SLB_DIR / f"pairs_{stem}.parquet")
        f = load_split(stem)
        if track == "human":
            f = f.filter(pl.col("species") == "human")
        out = {name: f[name].to_numpy() for name in f.columns}
        for col in ("gene_a", "gene_b"):
            out[f"{col}_name"] = out[col]
            out[col] = np.asarray([
                self.gene_to_idx.get(key, self._gene_alias.get(key, -1))
                for key in (_key(s, g) for s, g in zip(out["species"], out[col]))
            ], dtype=np.int64)
        out["cell_idx"] = np.asarray([
            self.cells.human_id(cell) if sp == "human" else -1
            for sp, cell in zip(out["species"], out["context"])
        ], dtype=np.int64)
        out["species_id"] = np.asarray([self.species_names.index(s) for s in out["species"]], dtype=np.int64)
        return out


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Direct contraction avoids BLAS thread-pool overhead on narrow tiles.
    return np.einsum("ni,nj->ij", a.astype(np.float32, copy=False), b.astype(np.float32, copy=False), optimize=False)


def _numeric_block(builder: _Builder, file: str, name: str, group: str) -> None:
    """Every numeric column of a per-gene feature table, standardized on split-0 genes."""
    reader = pq.ParquetFile(builder.source(_DATA / f"features/{file}.parquet"))
    columns = [f.name for f in reader.schema_arrow if f.name not in ("species", "gene_id")
               and (pa.types.is_floating(f.type) or pa.types.is_integer(f.type)
                    or pa.types.is_boolean(f.type))]
    tbl = reader.read(columns=["species", "gene_id", *columns])
    x = pl.from_arrow(tbl).select(pl.col(columns).cast(pl.Float32)).to_numpy()
    builder.modality(name, group, builder.map(tbl["species"].to_pylist(),
                                              tbl["gene_id"].to_pylist()), x, columns=columns)


def _expr_block(builder: _Builder, file: str) -> None:
    """A raw expression atlas: row-centered condition profile plus per-gene statistics.

    The fixed-width condition profile is row-centered per gene so the modality carries
    response shape, not the absolute condition levels shared by every gene; the per-gene
    summary stats follow. Summary-only atlases (no per-condition vector) carry their
    stats alone."""
    reader = pq.ParquetFile(builder.source(_DATA / f"features/{file}.parquet"))
    vectors = [f.name for f in reader.schema_arrow if pa.types.is_fixed_size_list(f.type)]
    profile_field = vectors[0] if vectors else None
    tbl = reader.read()
    stats = [f.name for f in reader.schema_arrow
             if f.name not in ("species", "gene_id", "top") and f.name not in vectors
             and (pa.types.is_floating(f.type) or pa.types.is_integer(f.type))]
    stat_x = (pl.from_arrow(tbl.select(stats)).select(pl.col(stats).cast(pl.Float32)).to_numpy()
              if stats else np.zeros((len(tbl), 0), dtype=np.float32))
    if profile_field is None:
        x, columns = stat_x, stats
    else:
        col = tbl[profile_field].combine_chunks()
        p = col.values.to_numpy(zero_copy_only=False).reshape(
            len(col), col.type.list_size).astype(np.float32)
        missing = ~np.isfinite(p)
        count = (~missing).sum(1, keepdims=True)
        mean = np.where(missing, 0.0, p).sum(1, keepdims=True) / count.clip(1)
        spread = np.sqrt(np.where(missing, 0.0, (p - mean) ** 2).sum(1, keepdims=True)
                        / count.clip(1))
        spread = np.where(count > 0, np.maximum(spread, 1e-3), 1.0)
        centered = np.nan_to_num((p - mean) / spread, nan=0.0, posinf=0.0, neginf=0.0)
        x = np.concatenate((centered, stat_x), axis=1)
        columns = [f"cond_{i}" for i in range(p.shape[1])] + stats
    builder.modality(file, "expr", builder.map(tbl["species"].to_pylist(),
                                               tbl["gene_id"].to_pylist()), x, columns=columns)


def _localization_block(builder: _Builder, name: str, t: pl.DataFrame, values: np.ndarray) -> None:
    """Gene-by-term matrix: repeated annotations keep their strongest score per term and
    unannotated cells stay missing."""
    gids = builder.map(t["species"].to_list(), t["gene_id"].to_list())
    keep = gids >= 0
    terms, term_col = np.unique(np.asarray(t["term"].to_list(), dtype=object).astype(str),
                                return_inverse=True)
    uniq, inverse = np.unique(gids[keep], return_inverse=True)
    x = np.full((len(uniq), len(terms)), -np.inf, dtype=np.float32)
    np.maximum.at(x, (inverse, term_col[keep]), values[keep].astype(np.float32))
    x[~np.isfinite(x)] = np.nan
    builder.modality(name, "loc", uniq, x, columns=terms.tolist())


def _phys_parts(builder: _Builder, base: PureBioStore):
    """Write the physical-interactome modalities; return the split-0 binding edges.

    Pure experimental sources only: PPI node embeddings (node2vec and spectral) and graph
    statistics, pan-species raw expression atlases, localization, abundance, and
    haploinsufficiency, standardized on split-zero genes. The edges are undirected,
    deduplicated, and restricted to split-0 endpoints."""
    train = (base._split == 0) & (base._eff_split == 0)
    # PPI node embeddings: one modality per embedding axis, named after its network.
    for prefix, file in _PHYS_EMB.items():
        reader = pq.ParquetFile(builder.source(_DATA / f"features/{file}.parquet"))
        tbl = reader.read()
        gids = builder.map(tbl["species"].to_pylist(), tbl["gene_id"].to_pylist())
        for axis in ("spectral", "n2v"):
            col = tbl[axis].combine_chunks()
            x = col.values.to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size)
            builder.modality(f"{prefix}_{axis}", "ppi", gids, x.astype(np.float32))
    for atlas in _PHYS_EXPR:
        _expr_block(builder, f"expr_{atlas}")
    _numeric_block(builder, "ppi_stats_v3", "ppi_stats", "ppi")
    _numeric_block(builder, "protein_abundance_paxdb", "protein_abundance_paxdb", "abundance")
    _numeric_block(builder, "haploinsufficiency", "haploinsufficiency", "abundance")
    loc = builder.read(_DATA / "features/loc_hpa.parquet")
    # HPA: main localization weighted by its reliability score (1 = strongest).
    _localization_block(builder, "loc_hpa", loc,
                        loc["main"].to_numpy() * (5.0 - loc["rel"].to_numpy().clip(1, 4)) / 4.0)
    loc = builder.read(_DATA / "features/loc_scer_gfp.parquet")
    _localization_block(builder, "loc_scer_gfp", loc, loc["value"].to_numpy())
    t = builder.read(_DATA / "features/ppi_physical_union_v3.parquet",
                     columns=["species", "gene_a", "gene_b", "n_sources"])
    a = builder.map(t["species"].to_list(), t["gene_a"].to_list())
    b = builder.map(t["species"].to_list(), t["gene_b"].to_list())
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = (lo >= 0) & (lo != hi) & train[lo.clip(min=0)] & train[hi.clip(min=0)]
    _, first = np.unique(lo[keep].astype(np.int64) * base.n_genes + hi[keep], return_index=True)
    sel = np.flatnonzero(keep)[first]
    lo, hi = lo[sel], hi[sel]
    builder.check_targets("ppi_edges", lo, hi)
    if not len(lo):
        raise ValueError("No split-0 physical-binding edges")
    return (lo.astype(np.int32), hi.astype(np.int32), base._species[lo].astype(np.int8),
            t["n_sources"].to_numpy()[sel].astype(np.int8))


def _group_strata(inact: np.ndarray, group: np.ndarray) -> list[sparse.csr_matrix]:
    """Gene-by-unit inactivation columns split by stratum, for Mantel-Haenszel pooling."""
    matrix = sparse.csr_matrix(inact, dtype=np.float32)
    strata = [matrix[:, group == g].tocsr() for g in np.unique(group) if (group == g).sum() > 1]
    if not strata:
        raise ValueError("A co-inactivation cohort has no stratum with two or more units")
    return strata
