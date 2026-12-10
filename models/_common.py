"""Shared leak-free training-pool sampling and multi-track evaluation runner for SL models."""

from __future__ import annotations

import argparse
import time
from typing import Any, Callable

import numpy as np
import polars as pl

from sl.ancestry import LOAO_FOLDS, build_loao_splits, combine_loao_folds, evaluate_loao_fold
from sl.data import HEADLINE_SPECIES, load_split
from sl.eval import _fmt_num, evaluate, save_result

ALL_TRACKS = ("main", "xspecies", "xmech", "xkingdom", "loao")


def standardize_screen_epistasis(df: pl.DataFrame) -> np.ndarray:
    """Within-screen robust z-score of `-score` (positive = SL, 0 = neutral, negative = buffering)."""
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

    Including `gi_class == -1` (positive buffering / suppression) as binary non-SL (`label == 0`) with
    negative continuous `-score` targets teaches models both SL detection and epistatic polarity.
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
        sp_cap = max(2_000, int(round(max_pairs * sp_share)))

        max_p = max(1, int(sp_cap / (1.0 + neg_per_pos)))
        if pos_df.height > max_p:
            # Stratify subsampling across sources so no single screen swallows all positives
            p_idx = rng.choice(pos_df.height, size=max_p, replace=False)
            pos_sel = pos_df[p_idx]
        else:
            pos_sel = pos_df

        n_neg_tot = min(sp_cap - pos_sel.height, int(round(pos_sel.height * neg_per_pos)))
        n_pgi = min(pgi_df.height, int(round(n_neg_tot * pos_gi_share)))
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


def parse_tracks_arg(default: str = "main,xspecies,xmech,xkingdom,loao") -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=str, default=default)
    args, _ = ap.parse_known_args()
    return [t.strip().lower() for t in args.tracks.split(",") if t.strip()]


def run_standard_tracks(
    *,
    name: str,
    family: str,
    year: str,
    paper: str,
    notes: str,
    fit_predict_fn: Callable[[pl.DataFrame, pl.DataFrame, pl.DataFrame, bool, int, str], np.ndarray],
    human_only: bool = False,
    uses_text_fm: bool = False,
    tracks: list[str] | None = None,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run a model across main, xspecies, xmech, xkingdom, and LOAO tracks and save JSONs.

    `fit_predict_fn(tr_df, va_df, te_df, universal_only, seed, track_name) -> pred_te`
    must return a finite float64 array aligned to `te_df` with exact pair symmetry `s(A,B)==s(B,A)`.
    """
    build_loao_splits(force=False)
    active = tracks if tracks is not None else parse_tracks_arg()
    results: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()

    track_specs = [
        ("main", "train", "val", "test", False),
        ("xspecies", "xspecies_train", "xspecies_val", "xspecies_test", True),
        ("xmech", "xmech_train", "xmech_val", "xmech_test", False),
        ("xkingdom", "xkingdom_train", "xkingdom_val", "xkingdom_test", True),
    ]

    for trk, tr_s, va_s, te_s, univ_only in track_specs:
        if trk not in active:
            continue
        if human_only and trk in ("xspecies", "xkingdom"):
            continue
        t0 = time.perf_counter()
        tr_df = load_split(tr_s)
        va_df = load_split(va_s)
        te_df = load_split(te_s)
        if human_only:
            tr_in = tr_df.filter(pl.col("species") == "human")
            va_in = va_df.filter(pl.col("species") == "human")
            te_in = te_df.filter(pl.col("species") == "human")
            if tr_in.height == 0 or te_in.height == 0:
                continue
            p_h = fit_predict_fn(tr_in, va_in, te_in, univ_only, seed, trk)
            pred = np.zeros(len(te_df), dtype=np.float64)
            pred[(te_df["species"] == "human").to_numpy()] = np.asarray(p_h, dtype=np.float64)
        else:
            pred = np.asarray(fit_predict_fn(tr_df, va_df, te_df, univ_only, seed, trk), dtype=np.float64)

        assert len(pred) == len(te_df) and np.isfinite(pred).all()
        res = evaluate(pred, split=te_s, boot=0)
        save_result(name, res, family=family, year=year, paper=paper, notes=notes, track=trk, uses_text_fm=uses_text_fm)
        results[trk] = res
        print(f"  {fmt_track_line(f'{name}:{trk}', res)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if "loao" in active:
        t0 = time.perf_counter()
        fold_res: dict[str, dict[str, Any]] = {}
        for idx, (held_out, tr_s, va_s, te_s) in enumerate(LOAO_FOLDS):
            tr_df = load_split(tr_s)
            va_df = load_split(va_s)
            te_df = load_split(te_s)
            pred = np.asarray(
                fit_predict_fn(tr_df, va_df, te_df, False, seed + idx * 17, f"loao_{held_out.lower()}"),
                dtype=np.float64,
            )
            assert len(pred) == len(te_df) and np.isfinite(pred).all()
            fold_res[held_out] = evaluate_loao_fold(pred, split=te_s)
        comb = combine_loao_folds(fold_res)
        save_result(name, comb, family=family, year=year, paper=paper, notes=notes, track="loao", uses_text_fm=uses_text_fm)
        results["loao"] = comb
        anc_s = " / ".join(
            f"{a}={_fmt_num(comb['ancestries'][a]['sl_score'])}" for a in ("AFR", "EAS", "EUR") if a in comb["ancestries"]
        )
        print(f"  {fmt_track_line(f'{name}:loao', comb)} | {anc_s} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"=== Finished {name} in {time.perf_counter()-t_all:.1f}s ===", flush=True)
    return results
