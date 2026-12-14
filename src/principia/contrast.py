"""Within-assay contrast fine-tuning of the recurrent survival potential with EMA weight averaging."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.nn import functional as F

from sl.data import HUMAN_EXPR_MIN_THRESHOLD
from sl.eval import matched_2d_groups

from .blocklist import assert_path_allowed
from .config import RandomInit
from .cores import basal_set, pair_set, rollout_groups, single_set
from .corpus import PureBioStore, fitness_rows
from .eval import PairInputs, SLInputs, simultaneous_effects
from .kernel import extract_quads_i64
from .objectives import WorldModel
from .train import (
    control_model,
    mirror_to_ur_artifacts,
    mixed_precision,
    param_breakdown,
    run_meta,
    save_checkpoint,
    seed_torch,
    store_meta,
    write_json,
    write_ur_metrics,
)

_FITNESS_PANELS = (
    ("human", "depmap_26q1"),
    ("scer", "yeastphenome_haphom"),
    ("spom", "rodriguezlopez2023_phenomics"),
)


def _gene_ids(frame: pl.DataFrame):
    ids = pl.concat([frame["gene_a"], frame["gene_b"]]).cast(pl.Categorical).to_physical().to_numpy()
    return np.split(ids, 2)


def _negative_edges(a, b, rows):
    edges = np.column_stack((np.minimum(a, b), np.maximum(a, b), rows))
    return np.ascontiguousarray(edges[np.lexsort((edges[:, 1], edges[:, 0]))], dtype=np.int64)


def _fitness_assay(store: PureBioStore, species: str, name: str):
    if not store.evaluation and species in store.excluded_species:
        raise ValueError("Excluded training assay")
    root = store.cells.data / "outcomes" / name
    for fname in ("X.npy", "obs.parquet", "var.parquet"):
        assert_path_allowed(root / fname)
    obs, var = (pl.read_parquet(root / f"{f}.parquet") for f in ("obs", "var"))
    ids = store.cells.map_genes(species, var["gene"])
    matrix = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
    return obs, ids, matrix


def fitness_support(store: PureBioStore, pairs: np.ndarray) -> np.ndarray:
    """Count endpoints with a usable single-deletion fitness profile."""
    if store.evaluation or (pairs < 0).any() or not store._fit[pairs].all():
        raise ValueError("Fitness matching requires training genes")
    measured = np.zeros(store.n_genes, np.int8)
    genes = np.unique(pairs)
    panels = dict(_FITNESS_PANELS)
    for code in np.unique(store._species[genes]):
        sp = store.species_names[code]
        if sp not in panels:
            continue
        name = panels[sp]
        obs, ids, raw = _fitness_assay(store, sp, name)
        _, qi, cols = np.intersect1d(genes, ids, return_indices=True)
        x = raw[np.ix_(fitness_rows(name, obs), cols)]
        finite = np.isfinite(x)
        delta = x.max(0, where=finite, initial=-np.inf) - x.min(0, where=finite, initial=-np.inf)
        measured[genes[qi]] = delta > 0
    return measured[pairs].sum(1, dtype=np.int8)


@dataclass(frozen=True, slots=True)
class ContrastConfig:
    steps: int = 640
    batch_size: int = 256
    depth: int = 4
    slots: int | None = None
    core_lr: float = 2e-5
    encoder_lr: float = 5e-5
    modality_lr: float | None = None
    potential_lr: float | None = None
    context_lr: float | None = None
    l2sp_weight: float = 0.5
    ema_decay: float = 0.985
    modality_dropout: float = 0.35
    cross_clade_dropout: float = 0.5
    op_dropout: float = 0.15
    cell_panel_dropout: float = 0.25
    dosage_noise: float = 0.10
    random_init: RandomInit | None = None
    crossed_context: bool = False
    balance_repeats: bool = False
    balance_cells: bool = False
    trajectory_loss: bool = True
    adapt_encoder: bool = True
    adapt_modalities: bool = False
    grad_checkpoint: bool = True
    accumulation: int = 1

    def __post_init__(self):
        if self.adapt_modalities and not self.adapt_encoder:
            raise ValueError("Modality adaptation requires a trainable encoder")
        if self.modality_lr is not None and not self.adapt_modalities:
            raise ValueError("Modality learning rate requires --adapt-modalities")
        if self.context_lr is not None and not self.adapt_encoder:
            raise ValueError("Context learning rate requires a trainable encoder")
        for opt_lr in (self.modality_lr, self.potential_lr, self.context_lr):
            if opt_lr is not None and opt_lr <= 0:
                raise ValueError("Optional contrast learning rates must be positive")
        if not (0 <= self.modality_dropout < 1 and 0 <= self.cross_clade_dropout <= 1 and 0 <= self.op_dropout < 1
                and 0 <= self.cell_panel_dropout < 1):
            raise ValueError("Dropout probabilities must lie in [0, 1)")
        if not math.isfinite(self.dosage_noise) or self.dosage_noise < 0:
            raise ValueError("Dosage noise must be finite and nonnegative")
        if not (0 <= self.ema_decay < 1):
            raise ValueError("ema_decay must lie in [0, 1)")
        if self.l2sp_weight < 0 or (self.slots is not None and self.slots < 1):
            raise ValueError("L2-SP must be nonnegative and slots must be positive")
        if not 1 <= self.accumulation <= self.batch_size:
            raise ValueError("Gradient accumulation cannot exceed batch_size")
        if min(self.steps, self.depth, self.core_lr, self.encoder_lr) <= 0 or self.batch_size < 32:
            raise ValueError("Invalid contrast training budget")


@dataclass
class _Pool:
    study: tuple[str, str]
    mass: float
    rows: np.ndarray
    others: np.ndarray | None = None
    matched: bool = False
    cells: tuple[int | str, ...] = ()


def _matched(pools, study, cells, idx, gi, fit, cov, support, *, buffering=False):
    pos = gi[idx] == (-1 if buffering else 1)
    n = int(pos.sum())
    if min(n, len(idx) - n) < 2:
        return
    groups = matched_2d_groups(pos, fit[idx], cov[idx])
    matched = groups is not None
    if groups is None:
        groups = [np.arange(len(idx))]
    coverage = support[idx]
    groups = [g[coverage[g] == level] for g in groups for level in np.unique(coverage[g])]
    counts = np.array([pos[g].sum() * (~pos[g]).sum() for g in groups], dtype=np.float64)
    if not counts.sum():
        return
    for g, w in zip(groups, counts / counts.sum()):
        if not w:
            continue
        higher = ~pos[g] if buffering else pos[g]
        pools.append(_Pool(study, min(n, len(idx) - n) * w, idx[g[higher]], idx[g[~higher]], matched, cells))


def _cell_weights(store: PureBioStore, data: SLInputs) -> dict[int, float]:
    """Inverse kernel density among unique measured training cells."""
    human = (data.df["species"] == "human").to_numpy()
    ids = np.unique(data.contexts[human, 0])
    profiles = {i: z for i in ids if i >= 0 and (z := store.cells.fit_expression_z(i)) is not None}
    if not profiles:
        return {}
    z = np.stack(list(profiles.values()))
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    density = np.exp((z @ z.T) / 0.25).sum(axis=1)
    weights = 1. / density
    return dict(zip(profiles, (weights / weights.mean()).clip(0.25, 6.).tolist()))


def _measured_cells(store: PureBioStore, data: SLInputs) -> np.ndarray:
    """Cell identifiers with both endpoint dosages measured in that cell."""
    ids = np.full(len(data.df), -1, np.int64)
    cells = data.contexts[:, 0]
    human = np.flatnonzero((data.df["species"] == "human").to_numpy() & (cells >= 0))
    if len(human):
        _, present = store.cells.dosages(cells[human, None], data.pairs[human])
        keep = human[present.all(axis=1)]
        ids[keep] = cells[keep]
    return ids


def _crossed_cells(pools, frame, cells, gi, score, rng):
    """Within a study, cross two unrelated pairs with the same two cells."""
    eligible = (frame.select("source", "gene_a", "gene_b", "og_a", "og_b", "is_paralog")
                .with_row_index().with_columns(pl.Series("cell", cells)).filter(pl.col("cell") >= 0))
    for (source, _), group in eligible.group_by("source", "is_paralog", maintain_order=True):
        if group["cell"].n_unique() < 4:
            continue
        pair = ["gene_a", "gene_b"]
        group = (group.filter(pl.len().over(*pair, "cell") == 1)
                 .filter(pl.len().over(*pair) >= 4))
        if group.is_empty():
            continue
        ii = group["index"].to_numpy()
        rows = group.select(pl.struct(pair).rank("dense").alias("pair"))["pair"].to_numpy() - 1
        cell_ids, col = np.unique(group["cell"].to_numpy(), return_inverse=True)
        matrix = np.full((int(rows.max()) + 1, int(col.max()) + 1), -1, np.int64)
        matrix[rows, col] = ii
        _, og = np.unique(group.select("og_a", "og_b").to_numpy(), return_inverse=True)
        groups = np.empty((len(matrix), 2), np.int64)
        groups[rows] = og.reshape(-1, 2)
        switching = ((matrix >= 0) & (gi[matrix] == 1)).any(1) & ((matrix >= 0) & (gi[matrix] == 0)).any(1)
        study = ("human", source)
        for i, j in zip(*np.triu_indices(matrix.shape[1], 1)):
            left, right = matrix[:, i], matrix[:, j]
            paired = (left >= 0) & (right >= 0)
            if not (paired & switching).any():
                continue
            pos = np.flatnonzero(paired & (gi[left] == 1) & (gi[right] == 0))
            rev = np.flatnonzero(paired & (gi[left] == 0) & (gi[right] == 1))
            neutral = np.flatnonzero(paired & (gi[left] == 0) & (gi[right] == 0))
            specs = [("switch_swap", pos, rev if len(rev) else neutral, left, right)]
            if not len(pos):
                specs.append(("switch_swap", rev, neutral, right, left))
            change = score[right] - score[left]
            ranked = np.flatnonzero(paired & np.isfinite(change))
            if len(ranked) >= 4:
                lo, hi = np.quantile(change[ranked], [.25, .75])
                high = ranked[change[ranked] >= hi]
                low = ranked[change[ranked] <= lo]
                specs.extend([("context_swap", high[switching[high]], low, left, right),
                              ("context_swap", low[switching[low]], high, right, left)])
            for name, a, b, l, r in specs:
                if not len(a) or not len(b):
                    continue
                partners = rng.choice(b, size=(len(a), 8))
                valid = ~(groups[a, None, :, None] == groups[partners, None, :]).any(axis=(2, 3))
                if name == "context_swap":
                    valid &= change[a, None] != change[partners]
                ix, k = np.nonzero(valid)
                if len(ix):
                    first, second = a[ix], partners[ix, k]
                    quads = np.column_stack((l[first], r[second], r[first], l[second]))
                    pools[name].append(_Pool(study, math.sqrt(valid.any(1).sum()), quads,
                                             cells=(cell_ids[i], cell_ids[j])))


def _pools(data: SLInputs, support: np.ndarray, rng: np.random.Generator, measured_cells=None):
    frame = data.df
    pools = defaultdict(list)
    a, b = _gene_ids(frame)
    gi, score, fa, fb, expr, para = (frame[k].to_numpy() for k in
                                     ("gi_class", "score", "fit_a", "fit_b", "expr_min", "is_paralog"))
    lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
    index = frame.select("species", "source", "context", "gene_a", "gene_b").with_row_index("row")
    for (sp, src, context), group in index.group_by("species", "source", "context", maintain_order=True):
        study = (sp, src)
        rows = group["row"].to_numpy()
        if len(rows) < 10:
            continue
        cell = data.contexts[rows[0], 0]
        cells = (cell if cell >= 0 else context,) if sp == "human" else ()
        has_expr = sp == "human" and np.isfinite(expr[rows]).mean() > .5
        selected = rows[expr[rows] >= HUMAN_EXPR_MIN_THRESHOLD] if has_expr else rows
        cov = expr if has_expr else hi
        pathway = selected[~para[selected] & (gi[selected] >= 0)]
        _matched(pools["pathway"], study, cells, pathway, gi, lo, cov, support)
        _matched(pools["paralog"], study, cells, selected[para[selected] & (gi[selected] >= 0)], gi, lo, cov, support)
        _matched(pools["polarity"], study, cells, selected[gi[selected] != 0], gi, lo, cov, support)
        _matched(pools["buffer"], study, cells, selected[gi[selected] <= 0], gi, lo, cov, support, buffering=True)

        valid = rows[np.isfinite(score[rows])]
        for level in np.unique(support[valid]):
            finite = valid[support[valid] == level]
            if len(finite) < 10:
                continue
            i, j = rng.permutation(finite), rng.permutation(finite)
            diff = score[j] - score[i]
            keep = np.abs(diff) >= max(1e-8, np.median(np.abs(diff)))
            pairs = np.where((diff > 0)[:, None], np.column_stack((i, j)), np.column_stack((j, i)))
            if keep.any():
                pools["signed"].append(_Pool(study, len(finite), pairs[keep], cells=cells))

        neg = pathway[gi[pathway] == 0]
        if len(neg) < 2:
            continue
        neutral = _negative_edges(a[neg], b[neg], neg)
        for label, name in ((1, "swap"), (-1, "buffer_swap")):
            pos = selected[~para[selected] & (gi[selected] == label)]
            if len(pos) < 2:
                continue
            chunks = []
            for q in np.array_split(rng.permutation(pos), math.ceil(len(pos) / 256)):
                q = extract_quads_i64(np.column_stack((a[q], b[q], q)), neutral, len(q) * (len(q) - 1) // 2,
                                      first_only=True)
                if len(q):
                    sample = q[rng.choice(len(q), min(2048, len(q)), replace=False)]
                    chunks.append(sample if label == 1 else sample[:, [2, 3, 0, 1]])
            if chunks:
                quads = np.concatenate(chunks)
                pools[name].append(_Pool(study, min(len(pos), len(quads)), quads, cells=cells))

    if measured_cells is not None:
        _crossed_cells(pools, frame, measured_cells, gi, score, rng)
        return {key: v for key, v in pools.items() if v}

    human = index.filter(pl.col("species") == "human")
    groups = (human.group_by("source", "gene_a", "gene_b")
              .agg(pl.col("context").n_unique().alias("n"), pl.col("row").sort())
              .filter(pl.col("n") >= 4).sort("source", "gene_a", "gene_b"))
    for src, ids in groups.select("source", "row").iter_rows():
        rows = np.asarray(ids)
        p, n = rows[gi[rows] == 1], rows[gi[rows] == 0]
        if len(p) and len(n):
            weight = math.sqrt(len(p) * len(n))
            pools["switch"].append(_Pool(("human", src), weight, p, n))
            i, j = np.triu_indices(len(rows), 1)
            i, j = rows[i], rows[j]
            valid = np.isfinite(score[i] - score[j]) & (score[i] != score[j])
            if valid.any():
                pairs = np.where((score[i] < score[j])[:, None], np.column_stack((i, j)), np.column_stack((j, i)))
                pools["context"].append(_Pool(("human", src), weight, pairs[valid]))
    return {key: v for key, v in pools.items() if v}


def _draw(pool: list[_Pool], n: int, rng: np.random.Generator, cell_weights=None):
    studies = defaultdict(float)
    totals = defaultdict(float)
    for p in pool:
        studies[p.study] += p.mass
    for (species, _), mass in studies.items():
        totals[species] += math.sqrt(mass)
    species_weight = {"human": 2., "scer": 1., "spom": 1.}
    prob = np.array([p.mass / math.sqrt(studies[p.study]) * species_weight.get(p.study[0], .15)
                     / max(totals[p.study[0]], math.sqrt(512)) for p in pool])
    if cell_weights is not None:
        # Keep the species mixture fixed. Aggregate across studies and matching
        # strata before damping the contribution of a large single-cell screen.
        mass = defaultdict(float)
        for p in pool:
            if len(p.cells) == 1:
                mass[p.cells[0]] += p.mass
        human = np.array([bool(p.cells) for p in pool])
        total = prob[human].sum()
        for i, p in enumerate(pool):
            if len(p.cells) == 1:
                cell, = p.cells
                prob[i] *= cell_weights.get(cell, 1.) / math.sqrt(mass[cell])
            elif len(p.cells) == 2:
                a, b = p.cells
                prob[i] *= math.sqrt(cell_weights.get(a, 1.) * cell_weights.get(b, 1.))
        if total:
            prob[human] *= total / prob[human].sum()
    counts = rng.multinomial(n, prob / prob.sum())
    samples = []
    for p, count in zip(pool, counts):
        if not count:
            continue
        x = p.rows[rng.integers(len(p.rows), size=count)]
        if p.others is not None:
            x = np.column_stack([x, p.others[rng.integers(len(p.others), size=count)]])
        samples.append(x)
    return rng.permutation(np.concatenate(samples)).astype(np.int64)


@dataclass
class ContrastSchedule:
    rows: np.ndarray
    counts: dict[str, int]
    n_unique: int

    @classmethod
    def build(cls, store: PureBioStore, data: SLInputs, support, cfg: ContrastConfig, rng):
        measured = _measured_cells(store, data) if cfg.crossed_context else None
        cell_weights = _cell_weights(store, data) if cfg.balance_cells else None
        pools = _pools(data, support, rng, measured)
        weights = {"pathway": 2, "polarity": 2, "paralog": 2, "signed": 2, "buffer": 1,
                   "switch": 1, "context": 1, "switch_swap": 1, "context_swap": 1, "swap": 1, "buffer_swap": 1}
        total = sum(w for k, w in weights.items() if k in pools)
        if not total:
            raise ValueError("No eligible contrasts")
        counts = {k: cfg.batch_size * w // total for k, w in weights.items() if k in pools}
        counts[next(iter(counts))] += cfg.batch_size - sum(counts.values())
        sampled = {k: _draw(pools[k], n * cfg.steps, rng, cell_weights) for k, n in counts.items()}
        rows = np.concatenate([x.reshape(cfg.steps, -1) for x in sampled.values()], axis=1)
        return cls(rows, counts, len(np.unique(rows)))

    def repeat_weights(self) -> np.ndarray:
        """Downweight comparisons that reuse the same rows within one optimizer update."""
        widths = [4 if name.endswith("swap") else 2 for name, n in self.counts.items() for _ in range(n)]
        starts = np.cumsum([0, *widths[:-1]])
        weights = np.empty((len(self.rows), len(widths)), np.float64)
        for step, rows in enumerate(self.rows):
            _, inverse, count = np.unique(rows, return_inverse=True, return_counts=True)
            weights[step] = 1. / np.maximum.reduceat(count[inverse], starts)
        weights /= weights.mean(axis=1, keepdims=True)
        return weights.astype(np.float32)

    def microbatches(self, count: int):
        """Split the update only between comparisons, never inside a four-cycle."""
        bounds = np.cumsum([0, *self.counts.values()])
        row = 0
        for part in np.array_split(np.arange(bounds[-1]), count):
            sizes = np.diff(np.clip(bounds, part[0], part[-1] + 1))
            subset = {name: int(n) for name, n in zip(self.counts, sizes) if n}
            end = row + sum(n * (4 if name.endswith("swap") else 2) for name, n in subset.items())
            yield slice(row, end), slice(part[0], part[-1] + 1), subset
            row = end

    def loss(self, score: Tensor, counts: dict[str, int], weights: Tensor | None) -> Tensor:
        start = 0
        terms = []
        for name, n in counts.items():
            width = 4 if name.endswith("swap") else 2
            rows = slice(start, start + n * width)
            v = score[..., rows].unflatten(-1, (n, width))
            start += n * width
            if width == 4:
                margin = (v[..., 0] + v[..., 1] - v[..., 2] - v[..., 3]) * .5
            else:
                margin = v[..., 0] - v[..., 1]
            axis = name.removesuffix("_swap")
            temp = .15 if axis in ("context", "switch") else .5
            smoothing = .2 if axis in ("context", "signed") else .04
            logit = margin / temp
            loss = F.softplus(-logit) + smoothing * logit
            if weights is not None:
                loss = loss * weights[:n]
                weights = weights[n:]
            terms.append(loss.sum(-1))
        return torch.stack(terms).sum(0).mean() / sum(self.counts.values())


def pack_singles(endpoints: np.ndarray, device: torch.device) -> tuple[Tensor, Tensor]:
    """Index repeated (cell, gene) interventions once per update before GPU training."""
    ids = []
    inverse = np.empty_like(endpoints)
    for step, pairs in enumerate(endpoints):
        single, locations = np.unique(pairs, return_inverse=True)
        ids.append(single)
        inverse[step] = locations.reshape(pairs.shape)
    width = max(map(len, ids))
    selected = np.empty((len(ids), width), dtype=endpoints.dtype)
    for row, single in zip(selected, ids):
        row[:len(single)] = single
        row[len(single):] = single[0]
    return torch.as_tensor(selected, device=device), torch.as_tensor(inverse, device=device)


def _contrast_modality_keep(model: WorldModel, cfg: ContrastConfig) -> Tensor | None:
    if not cfg.modality_dropout and not cfg.cross_clade_dropout:
        return None
    enc = model.encoder
    n = len(enc.modalities)
    device = enc.prototypes.device
    keep = torch.ones(n, dtype=torch.bool, device=device)
    if cfg.cross_clade_dropout > 0 and torch.rand((), device=device) < cfg.cross_clade_dropout:
        keep = keep & ~enc.is_evo
    if cfg.modality_dropout > 0:
        keep = keep & (torch.rand(n, device=device) >= cfg.modality_dropout)
    return keep


def contrast_effects(
    model: WorldModel, bank: PairInputs, selected: Tensor, endpoints: Tensor, *,
    trajectory: bool = False, keep: Tensor | None = None, op_dropout: float = 0.0,
    cell_panel_dropout: float = 0.0, dosage_noise: float = 0.0,
) -> Tensor:
    """Share each recurring singleton and basal state within this microbatch."""
    slots, u, ctx = bank.encode(model, model.cfg.eval_batch_size, selected, keep=keep, op_dropout=op_dropout,
                                cell_panel_dropout=cell_panel_dropout, dosage_noise=dosage_noise)
    a, b = endpoints.T
    # Reuse the double rollout too. Recomputing identical pairs in different
    # batch positions can round differently, even with shared operators.
    pairs, rows = torch.unique(torch.minimum(a, b) * len(u) + torch.maximum(a, b), return_inverse=True)
    a, b = pairs // len(u), pairs % len(u)
    states = slots, slots[ctx], slots[ctx[a]]
    sets = basal_set(slots), single_set(u), pair_set(u[a], u[b], a != b)
    depth = model.cfg.k_eval
    outputs = rollout_groups(model.core, states, sets, depth, depth, trajectory)
    base, single, double = (out.phi_traj if trajectory else out.phi_final for out in outputs)
    delta, _, _ = simultaneous_effects(base, single, double, ctx[a], a, b)
    return -delta[..., rows]


def train_contrast(model: WorldModel, store: PureBioStore, parent: dict, cfg: ContrastConfig, *,
                   exp_id: str, output: Path, track: str) -> tuple[WorldModel, dict]:
    if store.evaluation or parent.get("stage", "pretrain") != "pretrain":
        raise ValueError("Contrast fine-tuning requires a training store and a pretrained checkpoint")
    if output.exists():
        raise FileExistsError(output)
    device = model.device
    if cfg.random_init:
        model.load_state_dict(control_model(model, store, cfg.random_init).state_dict())
    model.eval().requires_grad_(False)
    model.core.requires_grad_(True)
    l2sp_active = bool(cfg.l2sp_weight and not cfg.random_init)
    anchored_wd = 0.0 if l2sp_active else 0.05
    potential_names = {"survival", "quad_sl", "quad_buf", "pool_sl", "pool_buf", "ctx_gate"}
    context_names = {"dosage_film", "cell_q", "cell_kv", "cell_out"}
    groups: list[dict] = []
    anchored_flags: list[bool] = []
    if cfg.potential_lr is not None:
        backbone_params, pot_params = [], []
        for name, p in model.core.named_parameters():
            (pot_params if name.split(".", 1)[0] in potential_names else backbone_params).append(p)
        if backbone_params:
            groups.append({"params": backbone_params, "lr": cfg.core_lr, "weight_decay": anchored_wd})
            anchored_flags.append(l2sp_active)
        groups.append({"params": pot_params, "lr": cfg.potential_lr, "weight_decay": 0.02})
        anchored_flags.append(False)
    else:
        groups.append({"params": list(model.core.parameters()), "lr": cfg.core_lr, "weight_decay": anchored_wd})
        anchored_flags.append(l2sp_active)
    if cfg.adapt_encoder:
        maps = {"pool_query", "pool_kv", "pool_out", "pool_norm", "dosage_film", "cell_q", "cell_kv",
                "cell_out", "prototypes", "context_film", "context_norm", "species", "cohort"}
        if track in ("xspecies", "xkingdom"):
            # Target species receive no gradient on cross-species/kingdom tracks; keep species frames aligned.
            maps.discard("species")
        if track.startswith("loao_"):
            maps.discard("cohort")
        if cfg.context_lr is not None:
            shared = [p.requires_grad_(True) for name, p in model.encoder.named_parameters()
                      if name.split(".", 1)[0] in (maps - context_names)]
            ctx_params = [p.requires_grad_(True) for name, p in model.encoder.named_parameters()
                          if name.split(".", 1)[0] in context_names]
            if shared:
                groups.append({"params": shared, "lr": cfg.encoder_lr, "weight_decay": anchored_wd})
                anchored_flags.append(l2sp_active)
            if ctx_params:
                groups.append({"params": ctx_params, "lr": cfg.context_lr, "weight_decay": 0.02})
                anchored_flags.append(False)
        else:
            shared = [p.requires_grad_(True) for name, p in model.encoder.named_parameters()
                      if name.split(".", 1)[0] in maps]
            groups.append({"params": shared, "lr": cfg.encoder_lr, "weight_decay": anchored_wd})
            anchored_flags.append(l2sp_active)
        if cfg.adapt_modalities:
            mod_params = [p.requires_grad_(True) for name, p in model.encoder.named_parameters()
                          if name.split(".", 1)[0] == "modalities"]
            if mod_params:
                groups.append({"params": mod_params, "lr": cfg.modality_lr or cfg.encoder_lr,
                               "weight_decay": anchored_wd})
                anchored_flags.append(l2sp_active)
    params = [p for group in groups for p in group["params"]]
    # Decoupled L2-SP anchors pretrained parameters toward their pretrained values instead of zero.
    anchor_groups = None
    if any(anchored_flags):
        anchor_groups = [[p.detach().clone() for p in g["params"]] if flag else None
                         for g, flag in zip(groups, anchored_flags, strict=True)]
    ema_params: list[Tensor] | None = None
    ema_start = int(cfg.steps * 0.35)
    seed = model.cfg.seed + 777
    seed_torch(seed, device)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    data = SLInputs.train_split(store, track)
    support = fitness_support(store, data.pairs)
    schedule = ContrastSchedule.build(store, data, support, cfg, np.random.default_rng(seed))
    print(f"{track} | {len(data.df):,} eligible, {schedule.n_unique:,} sampled rows, {schedule.counts} per update",
          flush=True)
    rows, compact = np.unique(schedule.rows, return_inverse=True)
    compact = compact.reshape(schedule.rows.shape)
    model.cfg = replace(model.cfg, parent_exp_id=None if cfg.random_init == "both" else model.cfg.exp_id,
                        exp_id=exp_id, rollout_slots=cfg.slots, k_eval=cfg.depth, grad_checkpoint=cfg.grad_checkpoint)
    model.encoder.cfg = model.cfg
    model.core.grad_checkpoint = cfg.grad_checkpoint
    bank = PairInputs.build(model, store, data.take(rows))
    loss_weights = model.tensor(schedule.repeat_weights(), torch.float32) if cfg.balance_repeats else None
    optim = torch.optim.AdamW(groups, fused=device.type == "cuda")
    capacity = param_breakdown(model)
    meta = {**run_meta(model.cfg), **capacity, **store_meta(store),
            "stage": "contrast", "track": track, "train_species": data.train_species(),
            "contrast_seed": seed, "contrast_config": asdict(cfg),
            "comparisons_per_step": schedule.counts, "training_rows_sampled": schedule.n_unique}
    if cfg.random_init != "both" and "pretrain_eval_loss" in parent:
        meta["pretrain_eval_loss"] = parent["pretrain_eval_loss"]
    write_ur_metrics({**capacity, "peak_vram_gb": 0., "training_rows_sampled": schedule.n_unique})
    history = []
    row_singles = bank.row_singles[compact]
    parts = [(sel, cols, counts, *pack_singles(row_singles[:, sel], device))
             for sel, cols, counts in schedule.microbatches(cfg.accumulation)]
    initial = [group["lr"] for group in groups]
    print(f"Indexed {len(bank.singles):,} distinct cell-gene inputs in {time.perf_counter() - start:.1f}s", flush=True)
    peak = 0.0
    for step in range(1, cfg.steps + 1):
        frac = (step - 1) / cfg.steps
        scale = min(1., step / (cfg.steps * .05)) * (.5 + .5 * math.cos(math.pi * max(0., (frac - .4) / .6)))
        for group, lr in zip(optim.param_groups, initial):
            group["lr"] = lr * scale
        optim.zero_grad(set_to_none=True)
        losses, scores = [], []
        for _, comparisons, counts, ids, endpoints in parts:
            with mixed_precision(model.cfg, device):
                keep = _contrast_modality_keep(model, cfg)
                result = contrast_effects(model, bank, ids[step - 1], endpoints[step - 1],
                                          trajectory=cfg.trajectory_loss,
                                          keep=keep, op_dropout=cfg.op_dropout,
                                          cell_panel_dropout=cfg.cell_panel_dropout, dosage_noise=cfg.dosage_noise)
                weights = None if loss_weights is None else loss_weights[step - 1, comparisons]
                loss = schedule.loss(result, counts, weights)
            loss.backward()
            losses.append(loss.detach())
            scores.append((result[-1] if cfg.trajectory_loss else result).detach())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        optim.step()
        if anchor_groups is not None:
            with torch.no_grad():
                for group, ref_list in zip(optim.param_groups, anchor_groups, strict=True):
                    if ref_list is None:
                        continue
                    alpha = min(1.0, group["lr"] * cfg.l2sp_weight)
                    for p, p0 in zip(group["params"], ref_list, strict=True):
                        p.lerp_(p0, alpha)
        if cfg.ema_decay > 0 and step >= ema_start:
            with torch.no_grad():
                if ema_params is None:
                    ema_params = [p.detach().clone() for p in params]
                else:
                    torch._foreach_lerp_(ema_params, params, 1.0 - cfg.ema_decay)
        history.append(torch.stack((torch.stack(losses).sum(), norm.detach(), torch.cat(scores).std())))
        if step % 50 == 0 or step == cfg.steps or step == 1:
            stats = torch.stack(history[-50:])
            if not torch.isfinite(stats).all():
                raise FloatingPointError(f"Non-finite contrast training statistics at step {step}")
            peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.
            print(f"step {step} | loss, grad, score std {stats.mean(0).tolist()} | "
                  f"{peak:.2f} GiB | {time.perf_counter() - start:.1f}s", flush=True)
            write_ur_metrics({"contrast_steps": step, "peak_vram_gb": round(peak, 3),
                              "contrast_loss": float(stats[:, 0].mean())})
    if ema_params is not None:
        with torch.no_grad():
            for p, ema_p in zip(params, ema_params, strict=True):
                p.copy_(ema_p)
    elapsed = time.perf_counter() - start
    meta.update(peak_vram_gb=round(peak, 3), contrast_wall_seconds=elapsed,
                contrast_trace=torch.stack(history).cpu().tolist())
    model.eval().requires_grad_(False)
    save_checkpoint(output, model, meta)
    write_json(output.with_suffix(".json"), meta)
    for file in (output, output.with_suffix(".json")):
        mirror_to_ur_artifacts(file, f"{exp_id}/{file.name}")
    write_ur_metrics({"contrast_wall_seconds": round(elapsed, 2)})
    return model, meta
