"""Shared full-data training utilities and multi-track evaluation for SL models."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from sl.data import HEADLINE_SPECIES, load_split
from sl.eval import (
    RESULT_SPLITS,
    _fmt_num,
    aligned_predictions,
    evaluate_df,
    save_result,
)

ALL_TRACKS = ("main", "xspecies", "xmech")


class CalibratedPrediction(NamedTuple):
    scores: np.ndarray
    raw: np.ndarray
    calibration_ids: np.ndarray


def get_device(prefer_gpu: bool = True):
    """Return the active torch.device (defaults to CUDA when available; override via SL_DEVICE)."""
    import torch

    override = os.environ.get("SL_DEVICE", "").strip()
    if override:
        return torch.device(override)
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _species_shares(sp_pos_counts: dict[str, int]) -> dict[str, float]:
    """Allocate species loss shares: equal weight across headline species, proportional to positive
    count (capped at 12% total) for minor non-headline species so tiny species cannot explode weights."""
    sps = sorted(sp_pos_counts)
    hl_in = [s for s in sps if s in HEADLINE_SPECIES]
    other_in = [s for s in sps if s not in HEADLINE_SPECIES]
    if not sps:
        return {}
    if not hl_in or not other_in:
        tot = sum(max(sp_pos_counts[s], 1) for s in sps)
        if hl_in:
            return {s: 1.0 / len(sps) for s in sps}
        return {s: max(sp_pos_counts[s], 1) / tot for s in sps}

    tot_pos = sum(max(sp_pos_counts[s], 1) for s in sps)
    other_pos = sum(max(sp_pos_counts[s], 1) for s in other_in)
    other_total_share = min(0.12, 2.0 * other_pos / max(tot_pos, 1))
    hl_share = (1.0 - other_total_share) / len(hl_in)
    shares: dict[str, float] = {}
    for s in hl_in:
        shares[s] = hl_share
    for s in other_in:
        shares[s] = other_total_share * (max(sp_pos_counts[s], 1) / max(other_pos, 1))
    return shares


def standardize_screen_epistasis(df: pl.DataFrame) -> np.ndarray:
    """Within-screen robust z-score with larger values for more negative interactions."""
    out = np.zeros(len(df), dtype=np.float32)
    sc_all = df["score"].to_numpy().astype(np.float64)
    idx_df = df.select(["species", "source", "context"]).with_row_index("idx")
    for _, grp in idx_df.group_by(["species", "source", "context"]):
        idx = grp["idx"].to_numpy()
        s = sc_all[idx]
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med))) * 1.4826
        scale = mad if mad > 1e-4 else max(float(np.std(s)), 1e-4)
        out[idx] = np.clip(-(s - med) / scale, -6.0, 6.0).astype(np.float32)
    return out


def compute_signed_weights(
    df: pl.DataFrame,
    *,
    max_pos_mult: float = 30.0,
    max_buf_mult: float = 15.0,
) -> np.ndarray:
    """Species- and class-balanced per-row weights over 100% of rows in `df` (mean weight = 1.0)."""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    sp_arr = df["species"].to_numpy()
    y_arr = df["label"].to_numpy()
    g_arr = df["gi_class"].to_numpy() if "gi_class" in df.columns else y_arr

    present_sps = sorted({str(s) for s in df["species"].unique().to_list()})
    sp_pos_counts = {sp: int(((sp_arr == sp) & (y_arr == 1)).sum()) for sp in present_sps}
    shares = _species_shares(sp_pos_counts)
    w = np.ones(n, dtype=np.float64)

    for sp in present_sps:
        m = sp_arr == sp
        n_sp = int(m.sum())
        if n_sp == 0:
            continue
        y_sp = y_arr[m]
        g_sp = g_arr[m]
        n_pos = int((y_sp == 1).sum())
        n_buf = int((g_sp == -1).sum())
        n_neu = int(((y_sp == 0) & (g_sp == 0)).sum())

        pos_w = min(max_pos_mult, max(2.5, 0.5 * (n_neu + n_buf) / max(n_pos, 1))) if n_pos > 0 else 1.0
        buf_w = min(max_buf_mult, pos_w, max(1.5, 0.25 * n_neu / max(n_buf, 1))) if n_buf > 0 else 1.0
        w_sp = np.where(y_sp == 1, pos_w, np.where(g_sp == -1, buf_w, 1.0)).astype(np.float64)
        w_sp *= (shares[sp] * n) / max(float(w_sp.sum()), 1e-8)
        w[m] = w_sp

    w /= max(float(w.mean()), 1e-8)
    return w.astype(np.float32)


def prepare_signed_training_data(tr_df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Return full `tr_df` (zero rows dropped) with balanced weights and within-screen epistasis z-scores."""
    epi = standardize_screen_epistasis(tr_df)
    w = compute_signed_weights(tr_df)
    return tr_df, w, epi


class SignedPairEpochSampler:
    """Zero-discard epoch sampler: keeps 100% of SL positives and buffering pairs every epoch and
    cycles through 100% of neutral negatives across epochs without replacement."""

    def __init__(
        self,
        tr_df: pl.DataFrame,
        *,
        neg_per_pos: float = 8.0,
        seed: int = 42,
        pos_weight: float = 2.5,
        buf_weight: float = 1.4,
    ) -> None:
        self.n_total = len(tr_df)
        self.neg_per_pos = float(neg_per_pos)
        self.pos_weight = float(pos_weight)
        self.buf_weight = float(buf_weight)
        self.rng = np.random.default_rng(seed)

        sp_arr = tr_df["species"].to_numpy()
        y_arr = tr_df["label"].to_numpy()
        g_arr = tr_df["gi_class"].to_numpy() if "gi_class" in tr_df.columns else y_arr

        self.species: list[str] = []
        self._pos: dict[str, np.ndarray] = {}
        self._buf: dict[str, np.ndarray] = {}
        self._neu: dict[str, np.ndarray] = {}
        self._neu_perm: dict[str, np.ndarray] = {}
        self._neu_cursor: dict[str, int] = {}

        for sp in sorted({str(s) for s in tr_df["species"].unique().to_list()}):
            m = sp_arr == sp
            pos_i = np.flatnonzero(m & (y_arr == 1)).astype(np.int64)
            buf_i = np.flatnonzero(m & (g_arr == -1)).astype(np.int64)
            neu_i = np.flatnonzero(m & (y_arr == 0) & (g_arr == 0)).astype(np.int64)
            if len(pos_i) == 0 and len(buf_i) == 0:
                continue
            self.species.append(sp)
            self._pos[sp] = pos_i
            self._buf[sp] = buf_i
            self._neu[sp] = neu_i
            self._neu_perm[sp] = self.rng.permutation(neu_i) if len(neu_i) > 0 else neu_i
            self._neu_cursor[sp] = 0

        self.shares = _species_shares({sp: len(self._pos[sp]) for sp in self.species})

    def _draw_neutrals(self, sp: str, count: int) -> np.ndarray:
        pool = self._neu[sp]
        if count <= 0 or len(pool) == 0:
            return np.empty(0, dtype=np.int64)
        if count >= len(pool):
            return self.rng.permutation(pool)
        out: list[np.ndarray] = []
        rem = count
        while rem > 0:
            perm = self._neu_perm[sp]
            cur = self._neu_cursor[sp]
            avail = len(perm) - cur
            if avail == 0:
                perm = self.rng.permutation(pool)
                self._neu_perm[sp] = perm
                cur = 0
                avail = len(perm)
            take = min(rem, avail)
            out.append(perm[cur : cur + take])
            self._neu_cursor[sp] = cur + take
            rem -= take
        return np.concatenate(out) if len(out) > 1 else out[0]

    def sample_epoch(self) -> tuple[np.ndarray, np.ndarray]:
        """Return shuffled `(row_indices, sample_weights)` for one training epoch."""
        idx_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []

        for sp in self.species:
            pos_i = self._pos[sp]
            buf_i = self._buf[sp]
            target_neu = min(len(self._neu[sp]), max(1, round(max(len(pos_i), 1) * self.neg_per_pos)))
            neu_i = self._draw_neutrals(sp, target_neu)

            sp_idx = np.concatenate([pos_i, buf_i, neu_i])
            sp_w = np.concatenate([
                np.full(len(pos_i), self.pos_weight, dtype=np.float64),
                np.full(len(buf_i), self.buf_weight, dtype=np.float64),
                np.ones(len(neu_i), dtype=np.float64),
            ])
            sp_w *= self.shares[sp] / max(float(sp_w.sum()), 1e-8)
            idx_parts.append(sp_idx)
            w_parts.append(sp_w)

        idx_all = np.concatenate(idx_parts)
        w_all = np.concatenate(w_parts)
        w_all *= len(idx_all) / max(float(w_all.sum()), 1e-8)

        perm = self.rng.permutation(len(idx_all))
        return idx_all[perm], w_all[perm].astype(np.float32)


def fmt_track_line(tag: str, res: dict[str, Any]) -> str:
    hl = res["headline"]
    return (
        f"[{tag}] SL={_fmt_num(hl.get('sl_score'), '.4f')} | "
        f"Path={_fmt_num(hl.get('pathway'), '.4f')} Pol={_fmt_num(hl.get('polarity'), '.4f')} "
        f"Ctx={_fmt_num(hl.get('context'), '.4f')} Para={_fmt_num(hl.get('paralog'), '.4f')} | "
        f"RawAUC={_fmt_num(hl.get('auroc'), '.4f')} Lift1%={_fmt_num(hl.get('lift_1pct'), '.2f')}x"
    )


def reference_args(*, controls: bool = False):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tracks", default=",".join(ALL_TRACKS))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--save-preds-dir", type=Path)
    if not controls:
        parser.add_argument("--seeds", default="42,101")
    # CellGemma's extraction and scoring modes have their own arguments.
    args, _ = parser.parse_known_args()
    args.tracks = [k.strip().lower() for k in args.tracks.split(",")]
    if set(args.tracks) - set(ALL_TRACKS) or len(set(args.tracks)) != len(args.tracks):
        parser.error("Expected distinct tracks from " + ", ".join(ALL_TRACKS))
    if not controls:
        args.seeds = [int(s) for s in args.seeds.split(",")]
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Seeds must be distinct")
    if args.save_preds_dir:
        args.save_preds_dir.mkdir(parents=True, exist_ok=True)
    return args


def reference_folds(args, human_only=False):
    """Use held-out domains within validation, with empty calibration data during selection."""
    for track in args.tracks:
        if human_only and track != "main":
            print(f"Skipping {track} for a human-only model.", flush=True)
            continue
        key = "human" if track == "main" and human_only else track
        prefix = "" if track == "main" else f"{track}_"
        tr_key, va_key, te_key = prefix + "train", prefix + "val", RESULT_SPLITS["test"][key]
        train = load_split(tr_key)
        if human_only:
            train = train.filter(pl.col("species") == "human")
        if args.split == "val":
            target = RESULT_SPLITS["val"][key]
            calibration = train.head(0)
        else:
            target = te_key
            calibration = load_split(va_key, species="human" if human_only else None)
            if "gi_class" in calibration.columns:
                calibration = calibration.filter(pl.col("gi_class") >= -1)
        population = load_split(target)
        if human_only and not (population["species"] == "human").all():
            raise ValueError(f"{target} contains nonhuman rows that this model cannot score")
        yield key, target, train, calibration, population


def _ensemble_frame(rows: pl.Series, columns: dict[str, np.ndarray]) -> pl.DataFrame:
    mean = np.mean(list(columns.values()), axis=0, dtype=np.float64)
    return pl.DataFrame({"row_id": rows, "pred": mean, **columns})


def run_standard_tracks(
    *,
    name: str,
    family: str,
    year: str,
    paper: str,
    notes: str,
    fit_predict_fn: Callable[
        [pl.DataFrame, pl.DataFrame, pl.DataFrame, bool, int, str], np.ndarray | CalibratedPrediction
    ],
    human_only: bool = False,
    uses_text_fm: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fit each seed independently. Score the mean prediction per row, never the mean metric.

    Arguments are parsed here, so callers should build feature stores inside `fit_predict_fn`
    rather than before this call; otherwise `--help` and argument errors wait for the features.
    """
    args = reference_args()
    results, records = {}, {}
    def _save_track(track: str, res: dict[str, Any]) -> None:
        populations = {k: v for k, v in records.items() if k == track}
        aggregations = {v["prediction_aggregation"] for v in populations.values()}
        res["fit"] = {
            "seeds": args.seeds, "prediction_aggregation": aggregations.pop() if len(aggregations) == 1 else "by_fold",
            "population": populations,
        }
        save_result(name, res, family=family, year=year, paper=paper, notes=notes, track=track,
                    uses_text_fm=uses_text_fm)

    for key, split, train, calibration, population in reference_folds(args, human_only):
        t0 = time.perf_counter()
        query = population.select("gene_a", "gene_b", "species", "context", "row_id")
        parts, raw_parts = {}, {}
        calibration_ids = None
        for seed in args.seeds:
            pred = fit_predict_fn(train, calibration, query, key == "xspecies", seed, key)
            field = f"pred_seed_{seed}"
            if isinstance(pred, CalibratedPrediction):
                ids = np.asarray(pred.calibration_ids, dtype="<u8")
                if not ids.size or not np.isin(ids, calibration["row_id"].to_numpy()).all():
                    raise ValueError(f"{name} used rows outside the {key} calibration pool")
                if calibration_ids is not None and not np.array_equal(ids, calibration_ids):
                    raise ValueError(f"{name} changed {key} calibration rows between seeds")
                calibration_ids = ids
                raw_parts[field] = aligned_predictions(query, pred.raw)
                pred = pred.scores
            parts[field] = aligned_predictions(query, pred)
        if raw_parts and raw_parts.keys() != parts.keys():
            raise ValueError(f"{name} calibrated only some {key} seeds")

        frame = _ensemble_frame(query["row_id"], parts)
        if args.save_preds_dir:
            frame.write_parquet(args.save_preds_dir / f"{name}_{key}_{args.split}_preds.parquet")
            if raw_parts:
                raw = _ensemble_frame(query["row_id"], raw_parts)
                raw.write_parquet(args.save_preds_dir / f"{name}_{key}_{args.split}_raw_preds.parquet")
        res = evaluate_df(population, frame, split_name=split)
        records[key] = {
            "fit_rows": len(train), "rows": len(query), "calibration_pool_rows": len(calibration),
            "calibration_rows": len(calibration_ids) if calibration_ids is not None else 0,
            "calibration_rows_sha256": hashlib.sha256(calibration_ids.tobytes()).hexdigest()
            if calibration_ids is not None else None,
            "prediction_aggregation": "mean_calibrated_float64" if raw_parts else "mean_raw_float64",
            "fit_rows_sha256": hashlib.sha256(train["row_id"].to_numpy().astype("<u8").tobytes()).hexdigest(),
        }
        results[key] = res
        _save_track(key, res)
        print(f"  {fmt_track_line(f'{name}:{key}', res)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return results
