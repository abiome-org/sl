"""Cached, uncalibrated zero-SL evaluation against the official SLB scorer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl
import torch
from torch import Tensor

from .cores import CoreOutput, epistasis
from .objectives import WorldModel
from .train import mixed_precision, write_json

if TYPE_CHECKING:
    from .corpus import PureBioStore


class SLInputs(NamedTuple):
    df: pl.DataFrame
    contexts: np.ndarray
    pairs: np.ndarray

    @classmethod
    def from_arrays(cls, arrays: dict, store: PureBioStore) -> SLInputs:
        fields = ("row_id", "species", "source", "context", "label", "gi_class", "score", "fit_a", "fit_b",
                  "is_paralog", "expr_min", "og_a", "og_b", "fam_a", "fam_b")
        df = pl.DataFrame({k: arrays[k] for k in fields if k in arrays} |
                          {k: arrays[f"{k}_name"] for k in ("gene_a", "gene_b")})
        n = len(df)
        if not n:
            raise ValueError("The selected SLB split and track have no evaluable rows")
        cohorts = store.manifest["cohorts"]
        cohort_ids = [cohorts.get(s, store.n_cohorts) for s in arrays["source"]]
        contexts = np.column_stack((arrays["cell_idx"], arrays["species_id"], cohort_ids)).astype(np.int64)
        pairs = np.column_stack([arrays[k] for k in ("gene_a", "gene_b")]).astype(np.int64)
        if contexts.shape != (n, 3) or pairs.shape != (n, 2) or (pairs < -1).any():
            raise ValueError("SLB evaluation arrays must align with the benchmark frame")
        return cls(df, contexts, pairs)

    @classmethod
    def train_split(cls, store: PureBioStore, track: str) -> SLInputs:
        from sl.data import load_split
        from .blocklist import assert_train_orthogroups_only

        if track in ("main", "human"):
            split_name = "train"
        elif track in ("xspecies", "xmech", "xkingdom"):
            split_name = f"{track}_train"
        elif re.fullmatch(r"loao_(afr|eas|eur)", track):
            split_name = f"loao_no_{track[-3:]}_train"
        else:
            raise ValueError(f"Unknown SLB reward track: {track}")
        frame = load_split(split_name)
        if track == "human":
            frame = frame.filter(pl.col("species") == "human")
        arrays = {k: frame[k].to_numpy() for k in frame.columns}
        aliases, cells = store.manifest["gene_aliases"], store.manifest["cells"]["aliases"]
        species = arrays["species"]
        arrays["species_id"] = np.fromiter((store.species_names.index(s) for s in species), dtype=np.int64, count=len(frame))
        arrays["cell_idx"] = np.fromiter(
            (cells.get(re.sub(r"[^A-Z0-9]", "", str(c or "").upper()), -1) if s == "human" else -1
             for c, s in zip(arrays["context"], species)), dtype=np.int64, count=len(frame))
        for column in ("gene_a", "gene_b"):
            arrays[f"{column}_name"] = arrays[column]
            keys = (f"{s}:{g}" for s, g in zip(species, arrays[column]))
            arrays[column] = np.fromiter((store.gene_to_idx.get(k, aliases.get(k, -1)) for k in keys),
                                         dtype=np.int64, count=len(frame))
        inputs = cls.from_arrays(arrays, store)
        split = store.gene_split.cpu().numpy()
        valid = ((inputs.pairs >= 0) & (split[inputs.pairs.clip(min=0)] == 0)).all(axis=1)
        selected = inputs.take(np.flatnonzero(valid))
        assert_train_orthogroups_only(selected.pairs, split)
        return selected

    def take(self, indices: np.ndarray) -> SLInputs:
        return SLInputs(self.df[indices], self.contexts[indices], self.pairs[indices])


class Predictions(NamedTuple):
    delta2: Tensor
    residual: Tensor
    basal_rollouts: int
    single_rollouts: int
    double_rollouts: int
    delta_phi_a: Tensor


def predict_pairs(
    model: WorldModel, store: PureBioStore, inputs: SLInputs, k_steps: int,
    *, batch_size: int | None = None, tilt: Callable[[CoreOutput, Tensor, Tensor], Tensor] | None = None,
    pair_tilt: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor] | None = None,
) -> Predictions:
    """Encode each gene once and run each unique (context, gene) single KO once.

    `pair_tilt` reads the frozen basal/single/double rollout states per pair
    (z0, Za, Zb, Zab, the depth trajectory of the reference epistasis, and the two
    single-KO potential trajectories) and adds its score to the double potential, so
    the tilted epistasis is the reference epistasis plus the head output."""
    if tilt is not None and pair_tilt is not None:
        raise ValueError("Only one Tier 2 head can tilt a rollout at a time")
    model.eval()
    batch_size = batch_size or model.cfg.eval_batch_size
    n = len(inputs.df)
    contexts, row_ctx = np.unique(inputs.contexts, axis=0, return_inverse=True)
    row_ctx = row_ctx.reshape(-1)
    contextual_genes = np.column_stack((row_ctx.repeat(2), inputs.pairs.reshape(-1)))
    singles, row_singles = np.unique(contextual_genes, axis=0, return_inverse=True)
    row_singles = row_singles.reshape(-1, 2)
    ordered_pairs = np.sort(row_singles, axis=1)
    doubles, row_double = np.unique(ordered_pairs, axis=0, return_inverse=True)
    op_genes, op_idx = np.unique(singles[:, 1], return_inverse=True)
    row_double, op_idx = row_double.reshape(-1), op_idx.reshape(-1)
    enc, to = model.encoder, model.tensor

    def run(z0: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
        if tilt is None:
            with torch.no_grad():
                out = model.core(z0, u, k_steps, 0)
            phi = out.phi_final[None, None]
        else:
            with torch.no_grad():
                out = model.core(z0, u, k_steps, 0, True)
            phi = torch.stack((out.phi_traj, out.phi_traj + tilt(out, u.detach(), z0.detach())))
        return phi, out.residual_traj

    @torch.no_grad()
    def traced(z0: Tensor, u: Tensor) -> CoreOutput:
        return model.core(z0, u, k_steps, 0, True)

    with mixed_precision(model.cfg, model.device):
        slots = torch.cat([enc.slots(model.cell_context(store, *part.T)) for part in
                           (contexts[i:i + batch_size] for i in range(0, len(contexts), batch_size))])
        raw = torch.cat([enc.gene_ops(to(op_genes[i:i + batch_size], torch.long))
                         for i in range(0, len(op_genes), batch_size)])
        parts = []
        for i in range(0, len(singles), batch_size):
            part = singles[i:i + batch_size]
            a = raw[to(op_idx[i:i + batch_size], torch.long)]
            parts.append(model.dosage_ops(store, contexts[part[:, 0], 0], part[:, 1], a))
        u = torch.cat(parts)
        if pair_tilt is None:
            base = torch.cat([run(s, u.new_zeros(len(s), u.shape[-1]))[0]
                              for s in slots.split(batch_size)], dim=-1)
            one = torch.cat([run(slots[to(singles[i:i + batch_size, 0], torch.long)],
                                 u[i:i + batch_size])[0] for i in range(0, len(singles), batch_size)], dim=-1)
        else:
            basal = [traced(s, u.new_zeros(len(s), u.shape[-1])) for s in slots.split(batch_size)]
            base = torch.cat([o.phi_traj for o in basal], dim=-1)
            ones = [traced(slots[to(singles[i:i + batch_size, 0], torch.long)], u[i:i + batch_size])
                    for i in range(0, len(singles), batch_size)]
            one = torch.cat([o.phi_traj for o in ones], dim=-1)
            one_states = torch.cat([o.Z_traj for o in ones], dim=1)
        both, residual = [], []
        for i in range(0, len(doubles), batch_size):
            a, b = doubles[i:i + batch_size].T
            aidx, bidx = to(a, torch.long), to(b, torch.long)
            op = u[aidx] + torch.where((aidx != bidx)[:, None], u[bidx], 0)
            ctx = to(singles[a, 0], torch.long)
            if pair_tilt is None:
                phi, res = run(slots[ctx], op)
            else:
                out = traced(slots[ctx], op)
                dphi_a = one[:, aidx] - base[:, ctx]
                dphi_b = one[:, bidx] - base[:, ctx]
                d2 = out.phi_traj + base[:, ctx] - one[:, aidx] - one[:, bidx]
                delta = pair_tilt(slots[ctx], one_states[:, aidx], one_states[:, bidx], out.Z_traj,
                                  d2, dphi_a, dphi_b)
                phi = torch.stack((out.phi_traj, out.phi_traj + delta))
                res = out.residual_traj
            both.append(phi)
            residual.append(res.sum(-1))
        sa, sb = to(row_singles.T, torch.long)
        result = epistasis(torch.cat(both, dim=-1)[..., to(row_double, torch.long)],
                           one[..., sa], one[..., sb], base[..., to(row_ctx, torch.long)])
        result = torch.where(to((inputs.pairs >= 0).all(axis=1), torch.bool), result, 0)
    delta_a = one[..., sa] - base[..., to(row_ctx, torch.long)]
    return Predictions(result, torch.stack(residual).sum(0) / len(doubles),
                       len(contexts), len(singles), len(doubles), delta_a)


@torch.no_grad()
def evaluate_zero_sl(
    model: WorldModel, store: PureBioStore, evidence: dict, *,
    split: str = "val", track: str = "main", boot: int = 200, output: Path | None = None,
) -> dict:
    from scipy.stats import spearmanr
    from sl.eval import evaluate_df

    if split not in ("val", "test"):
        raise ValueError("Tier 1 evaluation accepts val or test, never train")
    inputs = SLInputs.from_arrays(store.load_slb_eval_arrays(split=split, track=track), store)
    start = time.perf_counter()
    depths = sorted({1, 2, 4, 8, 12, 16, model.cfg.k_eval})
    sweep = {}
    for k in depths:
        result = predict_pairs(model, store, inputs, k)
        pred = -result.delta2[0, 0].float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"Non-finite epistasis at depth {k}")
        metrics = evaluate_df(inputs.df, pred, split_name=split, boot=boot, seed=model.cfg.seed)
        fitness = inputs.df["fit_a"].to_numpy()
        valid = np.isfinite(fitness) & (inputs.pairs[:, 0] >= 0)
        delta = result.delta_phi_a[0, 0].float().cpu().numpy()
        rho = float(spearmanr(delta[valid], fitness[valid]).statistic) if valid.sum() > 2 else float("nan")
        sweep[str(k)] = {"metrics": metrics, "residual_traj": result.residual.cpu().tolist(),
                         "single_a_fitness_spearman": rho, "single_a_fitness_rows": int(valid.sum()),
                         "basal_rollouts": result.basal_rollouts, "single_rollouts": result.single_rollouts,
                         "double_rollouts": result.double_rollouts, "rows": len(pred),
                         "rows_with_missing_gene": int((inputs.pairs < 0).any(axis=1).sum())}
    main = sweep[str(model.cfg.k_eval)]["metrics"]
    headline = main["headline"]
    rec = {**evidence, "tier": 1, "track": track, "split": split, split: main,
           "sl_score_ci95": headline.get("sl_score_ci95"), "depths": sweep,
           "delta_sl_score_k8_k1": sweep["8"]["metrics"]["headline"]["sl_score"] -
           sweep["1"]["metrics"]["headline"]["sl_score"], "eval_wall_seconds": time.perf_counter() - start}
    if output is not None:
        write_json(output, rec)
    return rec
