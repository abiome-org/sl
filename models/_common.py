"""Shared training-pool sampling and multi-track evaluation for SL models."""

from __future__ import annotations

import argparse
import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from sl.ancestry import LOAO_FOLDS, combine_loao_folds, evaluate_loao_fold
from sl.data import HEADLINE_SPECIES, load_split
from sl.eval import (
    RESULT_SPLITS,
    _fmt_num,
    aligned_predictions,
    evaluate_df,
    save_result,
)

ALL_TRACKS = ("main", "xspecies", "xmech", "xkingdom", "loao")


class CalibratedPrediction(NamedTuple):
    scores: np.ndarray
    raw: np.ndarray
    calibration_ids: np.ndarray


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


def sample_signed_training_pairs(
    tr_df: pl.DataFrame,
    max_pairs: int = 180_000,
    neg_per_pos: float = 5.0,
    pos_gi_share: float = 0.28,
    seed: int = 42,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Balanced multi-species training pool keeping SL positives, positive buffering GIs, and neutral negatives.

    Buffering pairs have a binary label of zero. The continuous target comes from
    the original score after centering and scaling within each training screen.
    """
    rng = np.random.default_rng(seed)
    epi_all = standardize_screen_epistasis(tr_df)
    tr_with_e = tr_df.with_columns(pl.Series("_epi_z", epi_all))

    sps = sorted(tr_df["species"].unique().to_list())
    hl_in = [s for s in sps if s in HEADLINE_SPECIES]
    n_hl = len(hl_in)
    n_other = len(sps) - n_hl

    parts: list[pl.DataFrame] = []
    weights: list[np.ndarray] = []

    for sp in sps:
        sub = tr_with_e.filter(pl.col("species") == sp)
        pos_df = sub.filter(pl.col("label") == 1)
        if pos_df.height == 0:
            continue
        pgi_df = sub.filter(pl.col("gi_class") == -1) if "gi_class" in sub.columns else sub.head(0)
        neu_df = sub.filter((pl.col("label") == 0) & (pl.col("gi_class") == 0)) if "gi_class" in sub.columns else sub.filter(pl.col("label") == 0)

        # Allocate species budget cleanly (headline species share 88% when non-headline present)
        if n_hl == 0 or n_other == 0:
            sp_share = 1.0 / max(1, len(sps))
        elif sp in HEADLINE_SPECIES:
            sp_share = 0.88 / n_hl
        else:
            sp_share = 0.12 / n_other
        sp_cap = max(2_000, round(max_pairs * sp_share))

        max_p = max(1, int(sp_cap / (1.0 + neg_per_pos)))
        if pos_df.height > max_p:
            # The cap applies within species. Source frequencies follow the observed positives.
            p_idx = rng.choice(pos_df.height, size=max_p, replace=False)
            pos_sel = pos_df[p_idx]
        else:
            pos_sel = pos_df

        n_neg_tot = min(sp_cap - pos_sel.height, round(pos_sel.height * neg_per_pos))
        n_pgi = min(pgi_df.height, round(n_neg_tot * pos_gi_share))
        n_neu = min(neu_df.height, n_neg_tot - n_pgi)

        sp_parts = [pos_sel]
        if n_pgi > 0:
            sp_parts.append(pgi_df[rng.choice(pgi_df.height, size=n_pgi, replace=False)])
        if n_neu > 0:
            sp_parts.append(neu_df[rng.choice(neu_df.height, size=n_neu, replace=False)])
        sp_comb = pl.concat(sp_parts)

        # Up-weight positives slightly and balance species total weight
        y_sp = sp_comb["label"].to_numpy()
        g_sp = sp_comb["gi_class"].to_numpy() if "gi_class" in sp_comb.columns else y_sp
        w_sp = np.where(y_sp == 1, 2.5, np.where(g_sp == -1, 1.4, 1.0)).astype(np.float32)
        w_sp *= float(sp_share * len(sps) / max(w_sp.mean(), 1e-6))
        parts.append(sp_comb)
        weights.append(w_sp)

    comb = pl.concat(parts)
    w_all = np.concatenate(weights).astype(np.float32)
    perm = rng.permutation(len(comb))
    comb = comb[perm]
    w_all = w_all[perm]
    epi_out = comb["_epi_z"].to_numpy().astype(np.float32)
    return comb.drop("_epi_z"), w_all, epi_out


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
    parser.add_argument("--match-principia", action="store_true",
                        help="Restrict fitting to the same eligible training rows as Principia.")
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
    if args.match_principia:
        from principia.corpus import PureBioStore
        from principia.eval import SLInputs
        from principia.full import FULL_SIDECAR_DIR

        store = PureBioStore.load(phys_dir=FULL_SIDECAR_DIR, sidecar_dir=FULL_SIDECAR_DIR / "evo")

    for track in args.tracks:
        if human_only and track not in ("main", "loao"):
            print(f"Skipping {track} for a human-only model.", flush=True)
            continue
        if track == "loao":
            folds = [(f"loao_{anc.lower()}", tr, va, te) for anc, tr, va, te in LOAO_FOLDS]
        else:
            key = "human" if track == "main" and human_only else track
            prefix = "" if track == "main" else f"{track}_"
            folds = [(key, prefix + "train", prefix + "val", RESULT_SPLITS["test"][key])]
        for key, tr_key, va_key, te_key in folds:
            if args.match_principia:
                train = SLInputs.train_split(store, key).df
            else:
                train = load_split(tr_key)
            if human_only:
                train = train.filter(pl.col("species") == "human")
            if args.split == "val":
                target = f"{key}_target_val" if track == "loao" else RESULT_SPLITS["val"][key]
                calibration = train.head(0)
            else:
                target = te_key
                calibration = load_split(va_key, species="human" if human_only else None)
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
    """Fit each seed independently. Score the mean prediction per row, never the mean metric."""
    args = reference_args()
    results, folds, records = {}, {}, {}
    for key, split, train, calibration, population in reference_folds(args, human_only):
        t0 = time.perf_counter()
        query = population.select("gene_a", "gene_b", "species", "context", "row_id")
        parts, raw_parts = {}, {}
        calibration_ids = None
        for seed in args.seeds:
            pred = fit_predict_fn(train, calibration, query, key in ("xspecies", "xkingdom"), seed, key)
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
        is_fold = key.startswith("loao_")
        res = (evaluate_loao_fold(frame, split) if is_fold else
               evaluate_df(population, frame, split_name=split))
        records[key] = {
            "fit_rows": len(train), "rows": len(query), "calibration_pool_rows": len(calibration),
            "calibration_rows": len(calibration_ids) if calibration_ids is not None else 0,
            "calibration_rows_sha256": hashlib.sha256(calibration_ids.tobytes()).hexdigest()
            if calibration_ids is not None else None,
            "prediction_aggregation": "mean_calibrated_float64" if raw_parts else "mean_raw_float64",
            "fit_rows_sha256": hashlib.sha256(train["row_id"].to_numpy().astype("<u8").tobytes()).hexdigest(),
        }
        if is_fold:
            folds[key[-3:].upper()] = res
        else:
            results[key] = res
        print(f"  {fmt_track_line(f'{name}:{key}', res)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if folds:
        results["loao"] = combine_loao_folds(folds)
        print(fmt_track_line(f"{name}:loao", results["loao"]), flush=True)
    for track, res in results.items():
        populations = {k: v for k, v in records.items() if k == track or k.startswith(track + "_")}
        aggregations = {v["prediction_aggregation"] for v in populations.values()}
        res["fit"] = {
            "seeds": args.seeds, "prediction_aggregation": aggregations.pop() if len(aggregations) == 1 else "by_fold",
            "matched_principia": args.match_principia,
            "population": populations,
        }
        save_result(name, res, family=family, year=year, paper=paper, notes=notes, track=track,
                    uses_text_fm=uses_text_fm)
    return results
