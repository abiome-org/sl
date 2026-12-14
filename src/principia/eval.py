"""Single-model zero-SL and SLB clinical evaluation."""

from __future__ import annotations

import os
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.nn import functional as F

from .cores import basal_set, epistasis, pair_set, single_set
from .objectives import WorldModel
from .train import (
    load_checkpoint,
    mirror_to_ur_artifacts,
    mixed_precision,
    param_breakdown,
    write_json,
    write_ur_metrics,
)

if TYPE_CHECKING:
    from .corpus import PureBioStore


class SLInputs(NamedTuple):
    df: pl.DataFrame
    contexts: np.ndarray
    pairs: np.ndarray

    @classmethod
    def from_arrays(cls, arrays: dict, store: PureBioStore) -> SLInputs:
        fields = ("row_id", "species", "source", "context", "mechanism", "label", "gi_class", "score", "fit_a", "fit_b",
                  "is_paralog", "expr_min", "og_a", "og_b", "fam_a", "fam_b")
        df = pl.DataFrame({k: arrays[k] for k in fields if k in arrays} |
                          {k: arrays[f"{k}_name"] for k in ("gene_a", "gene_b")})
        n = len(df)
        if not n:
            raise ValueError("Selected SLB split and track have no evaluable rows")
        cohorts = store.manifest["cohorts"]
        cohort_ids = [cohorts.get(s, store.n_cohorts) for s in arrays["source"]]
        contexts = np.column_stack((store.cells.resolve(arrays["cell_idx"], arrays["species_id"]),
                                    arrays["species_id"], cohort_ids)).astype(np.int64)
        pairs = np.column_stack([arrays[k] for k in ("gene_a", "gene_b")]).astype(np.int64)
        if contexts.shape != (n, 3) or pairs.shape != (n, 2) or (pairs < -1).any():
            raise ValueError("SLB evaluation arrays must align with the benchmark frame")
        return cls(df, contexts, pairs)

    @classmethod
    def train_split(cls, store: PureBioStore, track: str) -> SLInputs:
        from sl.data import load_split, training_interaction_mask

        from .blocklist import assert_train_orthogroups_only

        if track in ("main", "human"):
            split_name = "train"
        elif track in ("xspecies", "xmech", "xkingdom"):
            split_name = f"{track}_train"
        elif re.fullmatch(r"loao_(afr|eas|eur)", track):
            split_name = f"loao_no_{track[-3:]}_train"
        else:
            raise ValueError(f"Unknown SLB track: {track}")
        frame = load_split(split_name)
        if track == "human":
            frame = frame.filter(pl.col("species") == "human")
        if store.evaluation:
            raise ValueError("Fine-tuning requires a training store (evaluation=False)")
        if store.excluded_species and frame["species"].is_in(store.excluded_species).any():
            raise ValueError(f"Excluded species present in {split_name} training data")
        arrays = {k: frame[k].to_numpy() for k in frame.columns}
        aliases = store.manifest["gene_aliases"]
        species = arrays["species"]
        arrays["species_id"] = np.fromiter((store.species_names.index(s) for s in species), dtype=np.int64, count=len(frame))
        arrays["cell_idx"] = np.fromiter(
            (store.cells.human_id(c) if s == "human" else -1
             for c, s in zip(arrays["context"], species)), dtype=np.int64, count=len(frame))
        for column in ("gene_a", "gene_b"):
            arrays[f"{column}_name"] = arrays[column]
            keys = (f"{s}:{g}" for s, g in zip(species, arrays[column]))
            arrays[column] = np.fromiter((store.gene_to_idx.get(k, aliases.get(k, -1)) for k in keys),
                                         dtype=np.int64, count=len(frame))
        inputs = cls.from_arrays(arrays, store)
        split = store.gene_split.cpu().numpy()
        valid = ((inputs.pairs >= 0) & store._fit[inputs.pairs.clip(min=0)]).all(axis=1)
        selected = inputs.take(np.flatnonzero(valid))
        assert_train_orthogroups_only(selected.pairs, split)
        return selected.take(np.flatnonzero(training_interaction_mask(selected.df)))

    def train_species(self) -> dict[str, int]:
        return dict(self.df.group_by("species").len().iter_rows())

    def take(self, indices: np.ndarray) -> SLInputs:
        return SLInputs(self.df[indices], self.contexts[indices], self.pairs[indices])


class Predictions(NamedTuple):
    delta2: Tensor
    residual: Tensor
    basal_rollouts: int
    single_rollouts: int
    double_rollouts: int
    delta_phi_a: Tensor


def _check_track_allowed(meta: dict, requested_tracks: tuple[str, ...]) -> None:
    """Prevent evaluating a fine-tuned model on held-out tracks whose labels appeared in its training split."""
    ft_track = meta.get("track")
    if not ft_track:
        if meta.get("stage") == "contrast":
            raise ValueError("Fine-tuned checkpoint is missing its training track")
        return
    allowed: dict[str, set[str]] = {
        "main": {"main", "human"},
        "human": {"human"},
        "xspecies": {"xspecies"},
        "xmech": {"xmech"},
        "xkingdom": {"xkingdom"},
        "loao_afr": {"loao_afr"},
        "loao_eas": {"loao_eas"},
        "loao_eur": {"loao_eur"},
    }
    ok = allowed.get(ft_track, {ft_track})
    train_species = meta.get("train_species")
    if ft_track == "xspecies" and train_species and "human" not in train_species:
        ok = ok | {"human", "loao"}
    disallowed = [t for t in requested_tracks if t not in ok]
    if disallowed:
        raise ValueError(
            f"Checkpoint fine-tuned on track={ft_track!r} cannot be evaluated on OOD track(s) {disallowed}"
        )


class PairInputs(NamedTuple):
    """Index raw measurements so trainable encoder maps stay inside autograd."""

    cells: tuple[Tensor, ...]
    singles: Tensor
    row_singles: np.ndarray
    genes: Tensor
    dosage: Tensor
    measured: Tensor

    @classmethod
    def build(cls, model: WorldModel, store: PureBioStore, inputs: SLInputs) -> PairInputs:
        contexts = inputs.contexts.copy()
        # Missing profiles share a single cell identity even under operator dropout.
        ids, index = np.unique(contexts[:, 0], return_inverse=True)
        contexts[:, 0] = np.array([i if store.cells.get(i) is not None else -1 for i in ids])[index]
        contexts, row_ctx = np.unique(contexts, axis=0, return_inverse=True)
        n = store.n_genes + 1
        codes = row_ctx.reshape(-1, 1) * n + inputs.pairs + 1
        sg, rows = np.unique(codes, return_inverse=True)
        # A cell can appear in multiple cohorts. Its gene operators share the same
        # noise and dropout even when their basal rollout contexts differ.
        cells = contexts[sg // n, 0]
        operators, op_idx = np.unique(cells * n + sg % n, return_inverse=True)
        genes = operators % n - 1
        singles = np.column_stack((sg // n, op_idx))
        dosage, measured = store.cells.dosages(operators // n, genes)
        return cls(model.cell_inputs(store, *contexts.T), model.tensor(singles, torch.long), rows.reshape(-1, 2),
                   model.tensor(genes, torch.long), model.tensor(dosage), model.tensor(measured, torch.bool))

    def encode(self, model: WorldModel, batch_size: int, selected: Tensor | slice = slice(None),
               *, keep: Tensor | None = None, cell_panel_dropout: float = 0.0, dosage_noise: float = 0.0,
               op_dropout: float = 0.0):
        enc = model.encoder
        ctx, operators = self.singles[selected].T
        ids, op_idx = torch.unique(operators, return_inverse=True)
        unique, index = torch.unique(self.genes[ids], return_inverse=True)
        raw = torch.cat([enc.gene_ops(g, keep=keep) for g in unique.split(batch_size)])
        ops = enc.with_dosage(raw[index], self.dosage[ids], self.measured[ids], dosage_noise=dosage_noise)
        if op_dropout > 0:
            ops = F.dropout(ops, p=op_dropout, training=True)
        species, cohort, panel, dosage, inverse = self.cells
        contexts, ctx = torch.unique(ctx, return_inverse=True)
        cells, remap = torch.unique(inverse[contexts], return_inverse=True)
        slots = enc.cell_slots(species[contexts], cohort[contexts], panel[cells], dosage[cells], remap,
                               keep=keep, cell_panel_dropout=cell_panel_dropout)
        return slots, ops[op_idx], ctx


def simultaneous_effects(base: Tensor, singles: Tensor, double: Tensor, ctx: Tensor, a: Tensor, b: Tensor):
    basal, first, second = base[..., ctx], singles[..., a], singles[..., b]
    delta = torch.where(a != b, epistasis(double, first, second, basal), 0)
    return delta, first - basal, second - basal


def predict_pairs(
    model: WorldModel, store: PureBioStore, inputs: SLInputs, k_steps: int,
    *, batch_size: int | None = None, k_grad: int = 0, return_trajectory: bool = False, amp: bool = True,
) -> Predictions:
    """Share every basal, singleton and pair rollout across equivalent rows."""
    grad_active = k_grad > 0 and torch.is_grad_enabled()
    if not grad_active:
        model.eval()
    batch_size = batch_size or (min(model.cfg.eval_batch_size, 96) if grad_active else model.cfg.eval_batch_size)
    traj = return_trajectory or grad_active

    def run(z, active):
        u, mask = active
        out = model.core(z, u, k_steps, k_grad if grad_active else 0, traj, mask=mask)
        return (out.phi_traj if traj else out.phi_final[None]), out.residual_traj

    use_amp = amp and model.device.type == "cuda"
    with torch.set_grad_enabled(grad_active), (mixed_precision(model.cfg, model.device) if use_amp else nullcontext()):
        bank = PairInputs.build(model, store, inputs)
        slots, u, ctx = bank.encode(model, batch_size)
        rows = bank.row_singles
        pair = np.sort(rows, axis=1)
        keys, index = np.unique(pair[:, 0] * len(u) + pair[:, 1], return_inverse=True)
        doubles = model.tensor(np.column_stack((keys // len(u), keys % len(u))), torch.long)
        base = torch.cat([run(z, basal_set(z))[0] for z in slots.split(batch_size)], dim=-1)
        one = torch.cat([run(slots[c], single_set(op))[0]
                         for c, op in zip(ctx.split(batch_size), u.split(batch_size), strict=True)], dim=-1)
        both, residual = [], []
        for block in doubles.split(batch_size):
            a, b = block.T
            phi, res = run(slots[ctx[a]], pair_set(u[a], u[b], a != b))
            both.append(phi)
            residual.append(res.sum(-1))
        a, b = doubles.T
        delta, _, _ = simultaneous_effects(base, one, torch.cat(both, dim=-1), ctx[a], a, b)
        valid = model.tensor((inputs.pairs >= 0).all(axis=1), torch.bool)
        result = torch.where(valid, delta[..., model.tensor(index, torch.long)], 0)
        sa = model.tensor(rows[:, 0], torch.long)
        delta_a = one[..., sa] - base[..., ctx[sa]]
    return Predictions(result, torch.stack(residual).sum(0) / len(doubles), len(slots), len(u), len(doubles), delta_a)


def _eval_stats(model: WorldModel) -> dict[str, Any]:
    peak = torch.cuda.max_memory_allocated(model.device) / 1024**3 if model.device.type == "cuda" else 0.
    return {**param_breakdown(model), "peak_vram_gb": round(peak, 3)}


@torch.no_grad()
def evaluate_zero_sl(
    model: WorldModel, store: PureBioStore, meta: dict, *,
    split: str = "val", track: str = "main", boot: int = 200, output: Path | None = None,
    depths: tuple[int, ...] | None = None,
) -> dict:
    from scipy.stats import spearmanr

    from sl.eval import evaluate_df

    if split not in ("val", "test"):
        raise ValueError("Evaluation accepts val or test, never train")
    if split == "test":
        if depths is not None and depths != (model.cfg.k_eval,):
            raise ValueError("Test evaluation uses only the checkpoint depth")
        depths = (model.cfg.k_eval,)
    _check_track_allowed(meta, (track,))
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    inputs = SLInputs.from_arrays(store.load_slb_eval_arrays(split=split, track=track), store)
    start = time.perf_counter()
    depth_list = sorted(set(depths)) if depths is not None else sorted({1, 2, 4, 8, 12, 16, model.cfg.k_eval})
    primary_depth = model.cfg.k_eval if model.cfg.k_eval in depth_list else depth_list[-1]
    sweep = {}
    for k in depth_list:
        result = predict_pairs(model, store, inputs, k)
        pred = -result.delta2[-1].float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"Non-finite epistasis at depth {k}")
        metrics = evaluate_df(inputs.df, pred, split_name=split, boot=boot, seed=0)
        fitness = inputs.df["fit_a"].to_numpy()
        valid = np.isfinite(fitness) & (inputs.pairs[:, 0] >= 0)
        delta = result.delta_phi_a[-1].float().cpu().numpy()
        rho = float(spearmanr(delta[valid], fitness[valid]).statistic) if valid.sum() > 2 else float("nan")
        sweep[str(k)] = {"metrics": metrics, "residual_traj": result.residual.cpu().tolist(),
                         "single_a_fitness_spearman": rho, "single_a_fitness_rows": int(valid.sum()),
                         "basal_rollouts": result.basal_rollouts, "single_rollouts": result.single_rollouts,
                         "double_rollouts": result.double_rollouts, "rows": len(pred)}
    main = sweep[str(primary_depth)]["metrics"]
    headline = main["headline"]
    k8_k1 = (
        sweep["8"]["metrics"]["headline"]["sl_score"] - sweep["1"]["metrics"]["headline"]["sl_score"]
        if "8" in sweep and "1" in sweep else None
    )
    stats = _eval_stats(model)
    rec = {**meta, **stats, "track": track, "split": split, split: main,
           "primary_depth": primary_depth, "sl_score_ci95": headline.get("sl_score_ci95"),
           "depths": sweep, "delta_sl_score_k8_k1": k8_k1, "eval_wall_seconds": time.perf_counter() - start}
    if output is not None:
        write_json(output, rec)
        mirror_to_ur_artifacts(output, f"{model.cfg.exp_id}/{output.name}")
    phase = meta.get("track", "pretrain")
    write_ur_metrics({**stats, f"{track}_{split}_sl": headline["sl_score"], "inference_depth": primary_depth},
                     evaluation=f"{phase}_depth_{track}")
    return rec


@torch.no_grad()
def evaluate_clinical(
    model: WorldModel, store: PureBioStore, meta: dict, *,
    split: str = "val",
    tracks: tuple[str, ...] = ("main", "human", "xspecies", "loao"),
    boot: int = 200,
    output: Path | None = None,
    save_preds_dir: Path | None = None,
    write_metrics: bool = True,
    loao_checkpoints: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Evaluate a single Principia model across main, human, xspecies, xmech, xkingdom, and loao."""
    from sl.ancestry import (
        LOAO_ANCESTRIES,
        aggregate_loao_bootstrap,
        combine_loao_folds,
        evaluate_loao_fold,
    )
    from sl.eval import evaluate_df

    if not tracks or set(tracks) - {"main", "human", "loao", "xspecies", "xmech", "xkingdom"}:
        raise ValueError(f"Invalid clinical tracks: {tracks!r}")
    if split not in ("val", "test"):
        raise ValueError("Clinical evaluation accepts val or test, never train")
    if loao_checkpoints is None:
        _check_track_allowed(meta, tracks)
    elif tracks != ("loao",) or set(loao_checkpoints) != set(LOAO_ANCESTRIES):
        raise ValueError("LOAO evaluation requires one checkpoint each for AFR, EAS, and EUR")

    start = time.perf_counter()
    eval_id = model.cfg.exp_id + ("-loao" if loao_checkpoints else "")
    if save_preds_dir is None and os.environ.get("UR_ARTIFACTS"):
        save_preds_dir = Path(os.environ["UR_ARTIFACTS"]) / eval_id / "predictions"
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)

    def _score_inputs(inputs: SLInputs, predictor: WorldModel) -> np.ndarray:
        res = predict_pairs(predictor, store, inputs, predictor.cfg.k_eval)
        pred = -res.delta2[-1].float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError("Non-finite epistasis prediction during evaluation")
        return pred

    def _save_preds(track_name: str, df: pl.DataFrame, pred: np.ndarray) -> np.ndarray:
        if save_preds_dir is not None:
            save_preds_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({"row_id": df["row_id"], "pred": pred}).write_parquet(
                save_preds_dir / f"{track_name}_{split}_preds.parquet"
            )
        return pred

    track_results: dict[str, Any] = {}
    if "main" in tracks or "human" in tracks:
        data_track = "main" if "main" in tracks else "human"
        main_inputs = SLInputs.from_arrays(store.load_slb_eval_arrays(split=split, track=data_track), store)
        main_pred = _score_inputs(main_inputs, model)
        if "main" in tracks:
            _save_preds("main", main_inputs.df, main_pred)
            track_results["main"] = evaluate_df(main_inputs.df, main_pred, split_name=split, boot=boot, seed=0,
                                                 return_bootstrap=boot > 0)
        if "human" in tracks:
            h_mask = (main_inputs.df["species"] == "human").to_numpy()
            h_df = main_inputs.df.filter(pl.col("species") == "human")
            h_pred = _save_preds("human", h_df, main_pred[h_mask])
            track_results["human"] = evaluate_df(h_df, h_pred, split_name=f"human_{split}", boot=boot, seed=0,
                                                  return_bootstrap=boot > 0)

    for trk in ("xspecies", "xmech", "xkingdom"):
        if trk not in tracks:
            continue
        inp = SLInputs.from_arrays(store.load_slb_eval_arrays(split=split, track=trk), store)
        pred = h_pred if (trk == "xspecies" and "human" in tracks) else _score_inputs(inp, model)
        _save_preds(trk, inp.df, pred)
        key = f"{trk}_target_val" if split == "val" else f"{trk}_test"
        track_results[trk] = evaluate_df(inp.df, pred, split_name=key, boot=boot, seed=0,
                                          return_bootstrap=boot > 0)

    if "loao" in tracks:
        fold_res: dict[str, dict[str, Any]] = {}
        fold_inputs = {
            anc: SLInputs.from_arrays(store.load_slb_eval_arrays(split=split, track=f"loao_{anc.lower()}"), store)
            for anc in LOAO_ANCESTRIES
        }
        group_cols = ("og_a", "og_b") if "og_a" in next(iter(fold_inputs.values())).df.columns else ("fam_a", "fam_b")
        groups = np.unique(np.concatenate([
            inp.df[c].to_numpy() for inp in fold_inputs.values() for c in group_cols
        ]))
        for anc in LOAO_ANCESTRIES:
            trk_name = f"loao_{anc.lower()}"
            split_key = f"{trk_name}_target_val" if split == "val" else f"{trk_name}_test"
            inp = fold_inputs[anc]
            if loao_checkpoints is not None:
                fold_model, fold_meta = load_checkpoint(loao_checkpoints[anc], store, model.device)
                if fold_meta.get("track") != trk_name:
                    raise ValueError(f"{anc} fold requires a checkpoint fine-tuned on {trk_name}")
                pred = _score_inputs(inp, fold_model)
                del fold_model
            else:
                pred = _score_inputs(inp, model)
            _save_preds(trk_name, inp.df, pred)
            fold_res[anc] = evaluate_loao_fold(pred, split=split_key, boot=boot, seed=0,
                                               bootstrap_groups=groups, return_bootstrap=True)
        track_results["loao"] = combine_loao_folds(fold_res)
        if boot:
            aggregate_loao_bootstrap(track_results["loao"], fold_res.values(), return_bootstrap=True)
            for fr in fold_res.values():
                fr.pop("bootstrap_sl_scores")
                fr.pop("bootstrap_axes")

    pstats = _eval_stats(model)
    flat_metrics: dict[str, Any] = {
        **pstats,
        "eval_wall_seconds": round(time.perf_counter() - start, 2),
        "split": split,
        "bootstrap_replicates": boot,
    }
    for trk, res in track_results.items():
        hl = res["headline"]
        flat_metrics[f"{trk}_{split}_sl"] = round(float(hl["sl_score"]), 5) if np.isfinite(hl.get("sl_score", float("nan"))) else None
        if "sl_score_ci95" in hl:
            flat_metrics[f"{trk}_{split}_sl_ci95_low"], flat_metrics[f"{trk}_{split}_sl_ci95_high"] = hl["sl_score_ci95"]
        for axis in ("pathway", "polarity", "context", "paralog", "auroc"):
            v = hl.get(axis, float("nan"))
            if isinstance(v, (int, float)) and np.isfinite(v):
                key = f"{trk}_{split}_{axis[:4]}"
                flat_metrics[key] = round(float(v), 5)
                if f"{axis}_ci95" in hl:
                    flat_metrics[f"{key}_ci95_low"], flat_metrics[f"{key}_ci95_high"] = hl[f"{axis}_ci95"]

    record = {
        **meta,
        **pstats,
        "split": split,
        "tracks": track_results,
        "inference_depth": model.cfg.k_eval,
        "inference_slots": model.cfg.rollout_slots or model.cfg.n_slots,
        "summary": flat_metrics,
        "eval_wall_seconds": time.perf_counter() - start,
    }
    if output is not None:
        write_json(output, record)
        mirror_to_ur_artifacts(output, f"{eval_id}/{output.name}")
    if write_metrics:
        phase = "loao" if loao_checkpoints else meta.get("track", "pretrain")
        write_ur_metrics(flat_metrics, evaluation=phase)
    return record


def save_clinical_results(name: str, record: dict) -> list[Path]:
    """Write single-model SLB leaderboard entries for each scored track."""
    from sl.eval import RESULTS_DIR, save_result

    cfg = record["config"]
    fit = {
        "stage": record.get("stage", "pretrain"),
        "size": cfg["size"],
        "seed": record["seed"],
        "exclude_species": cfg["exclude_species"],
        "encoder_params": record["encoder_params"],
        "core_params": record["core_params"],
        "head_params": record["head_params"],
        "peak_vram_gb": record["peak_vram_gb"],
        "inference_depth": record["inference_depth"],
        "inference_slots": record["inference_slots"],
    }
    for key in ("track", "contrast_config"):
        if key in record:
            fit[key] = record[key]
    paths = []
    for key, result in record["tracks"].items():
        if key == "human" and "main" in record["tracks"]:
            continue
        score = {k: v for k, v in result.items() if k not in ("bootstrap_sl_scores", "bootstrap_axes")}
        path = save_result(name, {**score, "fit": fit}, track=key, family="Principia")
        saved = mirror_to_ur_artifacts(path, str(Path("results") / path.relative_to(RESULTS_DIR)))
        paths.append(saved or path)
    return paths
