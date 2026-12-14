"""Gene-indexed basal profiles from unperturbed samples and species reference atlases."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

from .blocklist import assert_path_allowed

# A reference is a species-level covariate when the assay has no matched control.
# Vector atlases contribute median abundance across their measured conditions.
_REFERENCES = {
    "scer": ("scer_translation", "log2_rna_rpkm"), "spom": ("spom_abundance", "log10_mrna_cpc"),
    "bsub": ("bsub_growth", "signal"), "cele": ("cele_cengen", "log1p_cpm"),
    "dmel": ("dmel_flyatlas2", "log1p_tpm"), "mmus": ("mmus_tissue", "log1p_tpm"),
}
# Only unperturbed measurements enter a matched profile. The perturbation target,
# response, and post-perturbation expression never enter the basal state.
_CONTROLS = {
    "kemmeren2014_deleteome": ("layer_a", "cell", False),
    "spom_kinase_deletions_nitrogen": ("layer_vs_ref", "condition", True),
    "oeztuerk2022_pombe_proteome": ("layer_log2int", "cell", False),
}
_PANEL = 256


def _z(x, reference):
    return (x - reference.mean(dtype=np.float64)) / max(reference.std(dtype=np.float64), 1e-6)


def _median(matrix, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmedian(matrix, axis=axis)


@dataclass
class Profile:
    genes: np.ndarray
    dosage: np.ndarray
    panel: np.ndarray
    panel_dosage: np.ndarray

    @classmethod
    def measured(cls, genes, values, *, landmarks, delta=None, relative=False, logged=False):
        valid = np.isfinite(values) & (genes >= 0)
        genes, first = np.unique(genes[valid], return_index=True)
        values = values[valid][first].astype(np.float32)
        # Inference includes query genes that were absent when we encoded
        # this same cell during fitting. Keep its reference population fixed.
        ref = landmarks[genes]
        indices = np.flatnonzero(ref)
        if len(indices) < 2:
            return None
        dosage = np.zeros((len(genes), 4), np.float32)
        dosage[:, 0] = _z(values, values[ref]).clip(-6, 6)
        ordered = np.sort(values[ref])
        # Average rank for ties, midpoint between neighbors for an unseen value.
        left = np.searchsorted(ordered, values, side="left")
        right = np.searchsorted(ordered, values, side="right")
        dosage[:, 1] = ((left + right - 1) / (2 * (len(ordered) - 1))).clip(0, 1)
        dosage[:, 2] = 1 if (relative or logged) else values > 0
        if delta is not None:
            x = delta[valid][first]
            good = np.isfinite(x)
            if (good & ref).any():
                dosage[good, 3] = _z(x[good], x[good & ref]).clip(-6, 6)
        elif relative:
            dosage[:, 3] = values.clip(-6, 6)
        # Permute only the reference genes, so adding queries cannot break ties differently.
        perm = np.random.default_rng(0).permutation(indices)
        ordered = perm[np.argsort(values[perm], kind="stable")]
        k = min(_PANEL // 2, len(ordered) // 2)
        selected = np.r_[ordered[:k], ordered[-k:]]
        panel = np.full(_PANEL, -1, np.int64)
        panel_dosage = np.zeros((_PANEL, 4), np.float32)
        panel[:2 * k], panel_dosage[:2 * k] = genes[selected], dosage[selected]
        return cls(genes, dosage, panel, panel_dosage)


class CellProfiles:
    def __init__(self, store, data: Path, evaluation: bool, atlases):
        self.data, self.store = data, store
        self.evaluation = evaluation
        self.human_count = len(store.manifest["cells"]["ids"])
        self.profiles = {}
        self.references = np.full(len(store.species_names), -1, np.int64)
        self.human_arrays = None
        self.allow_human = evaluation or "human" not in store.excluded_species
        self.fit = (store._split == 0) & (store._eff_split == 0)
        self.next_id = self.human_count
        training_reference = False
        for sp, (atlas, field) in _REFERENCES.items():
            if (sp in store.excluded_species and not evaluation) or f"expr_{atlas}" not in atlases:
                continue
            path = data / f"features/expr_{atlas}.parquet"
            assert_path_allowed(path)
            t = pl.read_parquet(path, columns=["species", "gene_id", field])
            if t["species"].unique().to_list() != [sp]:
                raise ValueError(f"Unexpected species in reference {atlas}")
            genes = self.map_genes(sp, t["gene_id"])
            x = t[field].to_numpy()
            if x.ndim == 2:
                x = _median(x, axis=1)
            profile = Profile.measured(genes, x, landmarks=self.fit, logged=field.startswith(("log2_", "log10_")))
            if profile:
                training_reference |= sp not in store.excluded_species
                self.references[store.species_names.index(sp)] = self.register(profile)
        first_control = self.next_id
        for name, (layer, key, relative) in _CONTROLS.items():
            meta = store.manifest["hours"].get(name)
            if meta is None:
                continue
            table = next((t for m, t in store._hours if m is meta or m["cohort_id"] == meta["cohort_id"]), None)
            if table is None:
                continue
            root = data / f"outcomes/{name}"
            for file in ("obs.parquet", "var.parquet", f"{layer}.npy"):
                assert_path_allowed(root / file)
            obs = pl.read_parquet(root / "obs.parquet", columns=["species", "pert_type", key])
            var = pl.read_parquet(root / "var.parquet", columns=["species", "gene"])
            sp = obs["species"].unique().item()
            if sp in store.excluded_species or var["species"].unique().item() != sp:
                raise ValueError(f"Invalid control species for {name}")
            genes = self.map_genes(sp, var["gene"])
            cols = np.flatnonzero(genes >= 0)
            matrix = np.load(root / f"{layer}.npy", mmap_mode="r")
            keys = obs[key].to_numpy()
            cells = np.full(len(keys), -1, np.int64)
            control = obs["pert_type"].to_numpy() == "control"
            for condition in np.unique(keys[control]):
                rows = np.flatnonzero(control & (keys == condition))
                profile = Profile.measured(genes[cols], _median(matrix[np.ix_(rows, cols)], 0), landmarks=self.fit,
                                           relative=relative, logged=not relative)
                if profile:
                    cells[keys == condition] = self.register(profile)
            table["cell"] = cells[table["source_rows"]]
        # Compute support before lazily loading any target cells at inference.
        self.has_training_profiles = training_reference or self.next_id > first_control or (
            self.human_count > 0 and "human" not in store.excluded_species
        )

    @cached_property
    def human_aliases(self):
        if not self.allow_human:
            raise ValueError("Human cell registry requested during species-excluded training")
        candidates = {alias: {idx} for alias, idx in self.store.manifest["cells"]["aliases"].items()}
        ids = {name: i for i, name in enumerate(self.store.manifest["cells"]["ids"])}
        path = self.data / "outcomes/demeter2/obs.parquet"
        assert_path_allowed(path)
        aliases = pl.read_parquet(path, columns=["ModelID", "CellLineName", "StrippedCellLineName"])
        rows = list(aliases.iter_rows())
        path = self.data / "evo/_raw/cmp/model_list_20250630.csv"
        if path.exists():
            assert_path_allowed(path)
            rows.extend(pl.read_csv(path, columns=["BROAD_ID", "model_name"],
                                    infer_schema=False).select("BROAD_ID", "model_name").iter_rows())
        for stable_id, *names in rows:
            if stable_id in ids:
                for name in names:
                    if name:
                        key = re.sub(r"[^A-Z0-9]", "", name.upper())
                        candidates.setdefault(key, set()).add(ids[stable_id])
        return {alias: next(iter(indices)) for alias, indices in candidates.items() if len(indices) == 1}

    def human_id(self, label):
        name, _, accession = str(label or "").partition("|")
        key = accession if accession.upper().startswith("ACH-") else name
        return self.human_aliases.get(re.sub(r"[^A-Z0-9]", "", key.upper()), -1)

    def map_genes(self, species, names):
        idx = self.store.gene_to_idx
        aliases = self.store._gene_alias
        keys = (f"{species}:{str(name).strip()}" for name in names)
        g = np.fromiter((idx.get(k, aliases.get(k, -1)) for k in keys), np.int64, len(names))
        if not self.evaluation:
            g = np.where((g >= 0) & self.fit[g.clip(0)], g, -1)
        return g

    def register(self, profile):
        idx = self.next_id
        self.profiles[idx] = profile
        self.next_id += 1
        return idx

    def resolve(self, cells, species):
        if not self.has_training_profiles:
            # An unseen cell cannot distinguish two otherwise identical
            # interventions if no source profile ever trained the cell maps.
            return np.full_like(cells, -1, dtype=np.int64)
        return np.where(cells >= 0, cells, self.references[species])

    def get(self, idx):
        if not self.has_training_profiles or idx < 0 or idx >= self.next_id:
            return None
        if idx < self.human_count and not self.allow_human:
            raise ValueError("Human basal profile requested by an excluded-species training store")
        if idx not in self.profiles:
            if self.human_arrays is None:
                path = self.data / "x0_human.npz"
                assert_path_allowed(path)
                with np.load(path) as raw:
                    if raw["ids"].tolist() != self.store.manifest["cells"]["ids"]:
                        raise ValueError("Human basal profile cell order differs from registry")
                    genes = self.map_genes("human", raw["expression_genes"])
                    cn = self.map_genes("human", raw["copy_number_genes"])
                    lookup = np.full(self.store.n_genes, -1, np.int64)
                    present, first = np.unique(cn[cn >= 0], return_index=True)
                    lookup[present] = np.flatnonzero(cn >= 0)[first]
                    self.human_arrays = genes, lookup[genes.clip(0)], raw["expression_values"], raw["copy_number_values"]
            genes, cn, values, copies = self.human_arrays
            delta = np.where(cn >= 0, copies[idx, cn.clip(0)], np.nan)
            self.profiles[idx] = Profile.measured(genes, values[idx], landmarks=self.fit, delta=delta)
        return self.profiles[idx]

    def panels(self, cells):
        unique, inverse = np.unique(cells, return_inverse=True)
        ids = np.full((len(unique), _PANEL), -1, np.int64)
        dosage = np.zeros((*ids.shape, 4), np.float32)
        for i, key in enumerate(unique):
            p = self.get(key)
            if p is not None:
                ids[i], dosage[i] = p.panel, p.panel_dosage
        return ids, dosage[..., 0], inverse, dosage

    def dosages(self, cells, genes):
        cells, genes = np.broadcast_arrays(cells, genes)
        dosage = np.zeros((*genes.shape, 4), np.float32)
        present = np.zeros(genes.shape, bool)
        for cell in np.unique(cells):
            p = self.get(cell)
            if p is None:
                continue
            loc = cells == cell
            g = genes[loc]
            pos = np.searchsorted(p.genes, g).clip(max=len(p.genes) - 1)
            mask = p.genes[pos] == g
            dosage[loc] = np.where(mask[:, None], p.dosage[pos], 0)
            present[loc] = mask
        return dosage, present
