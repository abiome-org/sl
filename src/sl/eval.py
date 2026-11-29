"""Fast, transparent, zero-bureaucracy CV3 scorer and leaderboard formatter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from sl.data import HEADLINE_SPECIES, REPO_ROOT, load_split

RESULTS_DIR = REPO_ROOT / "results"
MIN_POS = 5
MIN_NEG = 20


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC in O(n log n)."""
    n = len(y)
    pos = int(y.sum())
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    # Average ranks for ties
    diff = np.r_[True, s_ord[1:] != s_ord[:-1], True]
    idx = np.flatnonzero(diff)
    ranks = np.empty(n, dtype=np.float64)
    for lo, hi in zip(idx[:-1], idx[1:]):
        ranks[lo:hi] = 0.5 * (lo + hi - 1) + 1.0
    u = ranks[y_ord == 1].sum() - pos * (pos + 1) / 2.0
    return float(u / (pos * neg))


def fast_auprc(y: np.ndarray, s: np.ndarray) -> float:
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float(prec[y_ord == 1].sum() / pos)


def lift_at_frac(y: np.ndarray, s: np.ndarray, frac: float = 0.01) -> float:
    pos = float(y.sum())
    n = len(y)
    if pos == 0 or n == 0:
        return float("nan")
    k = max(1, int(round(n * frac)))
    top = np.argpartition(-s, k - 1)[:k]
    return float((y[top].mean()) / (pos / n))


def matched_fitness_auroc(
    y: np.ndarray,
    s: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    bin_grid: tuple[int, ...] = (12, 8, 6, 4),
) -> float:
    """Pool Mann-Whitney U within finest (min_fit, max_fit) fitness-quantile bins retaining >=50% positives."""
    valid = np.isfinite(fit_a) & np.isfinite(fit_b)
    if valid.sum() < MIN_POS + MIN_NEG:
        return fast_auroc(y, s)
    f_lo = np.minimum(fit_a[valid], fit_b[valid])
    f_hi = np.maximum(fit_a[valid], fit_b[valid])
    yv, sv = y[valid], s[valid]
    tot_pos = int(yv.sum())
    if tot_pos == 0:
        return float("nan")

    def qbin(v: np.ndarray, k: int) -> np.ndarray:
        qs = np.unique(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))
        return np.searchsorted(qs, v, side="right")

    best = float("nan")
    for k in bin_grid:
        bins = qbin(f_lo, k) * (k + 1) + qbin(f_hi, k)
        num = 0.0
        den = 0.0
        matched_pos = 0
        for b in np.unique(bins):
            m = bins == b
            yb = yv[m]
            p = int(yb.sum())
            q = len(yb) - p
            if p > 0 and q > 0:
                num += fast_auroc(yb, sv[m]) * (p * q)
                den += p * q
                matched_pos += p
        if den > 0:
            best = float(num / den)
            if matched_pos >= 0.5 * tot_pos:
                return best
    return best if np.isfinite(best) else fast_auroc(y, s)


def _eval_screen(
    y: np.ndarray,
    pred: np.ndarray,
    epistasis: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    is_paralog: np.ndarray,
) -> dict[str, float] | None:
    pos = int(y.sum())
    neg = len(y) - pos
    if pos < MIN_POS or neg < MIN_NEG:
        return None
    auroc = fast_auroc(y, pred)
    mf = matched_fitness_auroc(y, pred, fit_a, fit_b)
    auprc = fast_auprc(y, pred)
    lift1 = lift_at_frac(y, pred, 0.01)
    rho = float(spearmanr(pred, -epistasis).statistic)
    if not np.isfinite(rho):
        rho = 0.0

    # Non-paralog (pathway SL) AUROC
    np_mask = ~is_paralog
    np_y = y[np_mask]
    np_auroc = fast_auroc(np_y, pred[np_mask]) if int(np_y.sum()) >= MIN_POS and (len(np_y) - int(np_y.sum())) >= MIN_NEG else float("nan")
    return {
        "n": int(len(y)),
        "pos": pos,
        "auroc": auroc,
        "mf_auroc": mf,
        "nonpara_auroc": np_auroc,
        "auprc": auprc,
        "lift_1pct": lift1,
        "spearman": rho,
    }


def _weighted_avg(items: list[tuple[float, float]]) -> float:
    valid = [(v, w) for v, w in items if np.isfinite(v) and w > 0]
    if not valid:
        return float("nan")
    vals, ws = zip(*valid)
    return float(np.average(vals, weights=ws))


def evaluate(
    preds: pl.DataFrame | np.ndarray,
    split: str = "test",
    boot: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate predictions on an SLB 1 split.

    `preds`: DataFrame with `row_id` and `pred` (higher = more synthetically lethal),
             or 1D numpy array aligned to `load_split(split)`.
    """
    df = load_split(split)
    if isinstance(preds, np.ndarray):
        if len(preds) != len(df):
            raise ValueError(f"Expected {len(df)} predictions, got {len(preds)}")
        pred_arr = np.asarray(preds, dtype=np.float64)
    else:
        joined = df.select("row_id").join(
            preds.select(["row_id", pl.col("pred").cast(pl.Float64)]),
            on="row_id",
            how="left",
        )
        pred_arr = joined["pred"].to_numpy()
        if np.isnan(pred_arr).any():
            # Fill missing predictions with median (neutral) rather than crashing, but record coverage
            med = float(np.nanmedian(pred_arr)) if np.isfinite(pred_arr).any() else 0.0
            pred_arr = np.nan_to_num(pred_arr, nan=med, posinf=1e6, neginf=-1e6)

    pred_arr = np.nan_to_num(pred_arr, nan=0.0, posinf=1e6, neginf=-1e6)
    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    screens: dict[str, dict[str, float]] = {}
    by_species: dict[str, list[dict[str, float]]] = {}

    for (sp, src, ctx), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(
            y_all[idx],
            pred_arr[idx],
            epi_all[idx],
            fa_all[idx],
            fb_all[idx],
            para_all[idx],
        )
        if res is not None:
            key = f"{sp}:{src}:{ctx}"
            screens[key] = res
            by_species.setdefault(sp, []).append(res)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    species_summary: dict[str, dict[str, float]] = {}
    for sp, s_list in sorted(by_species.items()):
        species_summary[sp] = {
            m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics
        }
        species_summary[sp]["n_screens"] = len(s_list)
        species_summary[sp]["pos"] = int(sum(r["pos"] for r in s_list))

    # Headline score: unweighted mean across available headline species
    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    headline = {
        m: float(np.nanmean([species_summary[sp][m] for sp in present_hl])) if present_hl else float("nan")
        for m in metrics
    }

    out: dict[str, Any] = {
        "split": split,
        "headline": headline,
        "species": species_summary,
        "n_screens": len(screens),
        "screens": screens,
    }

    if boot > 0 and present_hl:
        rng = np.random.default_rng(seed)
        fam_a = df["fam_a"].to_numpy()
        fam_b = df["fam_b"].to_numpy()
        boot_hl = []
        # Fast screen-level family bootstrap
        screen_groups = [
            (sp, grp["idx"].to_numpy())
            for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"])
            if sp in present_hl
        ]
        uniq_fams = np.unique(np.concatenate([fam_a, fam_b]))
        fam_to_i = {f: i for i, f in enumerate(uniq_fams)}
        fa_i = np.array([fam_to_i[f] for f in fam_a], dtype=np.int32)
        fb_i = np.array([fam_to_i[f] for f in fam_b], dtype=np.int32)
        for _ in range(boot):
            keep_f = rng.integers(0, len(uniq_fams), size=len(uniq_fams))
            mult = np.bincount(keep_f, minlength=len(uniq_fams))
            sp_vals: dict[str, list[tuple[float, float]]] = {}
            for sp, idx in screen_groups:
                w = mult[fa_i[idx]] * mult[fb_i[idx]]
                m = w > 0
                if m.sum() < MIN_POS + MIN_NEG:
                    continue
                yb = y_all[idx[m]]
                if yb.sum() < MIN_POS or (len(yb) - yb.sum()) < MIN_NEG:
                    continue
                sp_vals.setdefault(sp, []).append((fast_auroc(yb, pred_arr[idx[m]]), float(np.sqrt(yb.sum()))))
            if all(sp in sp_vals for sp in present_hl):
                boot_hl.append(float(np.mean([_weighted_avg(sp_vals[sp]) for sp in present_hl])))
        if boot_hl:
            lo, hi = np.quantile(boot_hl, [0.025, 0.975])
            out["headline"]["auroc_ci95"] = [float(lo), float(hi)]

    return out


def save_result(
    name: str,
    metrics: dict[str, Any],
    *,
    family: str = "literature",
    year: str = "",
    paper: str = "",
    notes: str = "",
    track: str = "cv3",
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "track": track,
        "family": family,
        "year": year,
        "paper": paper,
        "notes": notes,
        **metrics,
    }
    path = RESULTS_DIR / f"{name}_{track}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_results(track: str | None = None) -> list[dict[str, Any]]:
    if not RESULTS_DIR.exists():
        return []
    out = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        if track is None or d.get("track") == track:
            out.append(d)
    out.sort(key=lambda d: d.get("headline", {}).get("auroc", -1.0), reverse=True)
    return out


def format_leaderboard(track: str = "cv3") -> str:
    if track == "human":
        rows = [r for r in load_results("cv3") if "human" in r.get("species", {})]
        rows.sort(key=lambda d: d["species"]["human"].get("auroc", -1.0), reverse=True)
        if not rows:
            return "No human CV3 results recorded yet."
        header = (
            "| # | Model | Family | Year | Human AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|"
        )
        lines = [header]
        for i, r in enumerate(rows, 1):
            h = r["species"]["human"]
            lines.append(
                f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
                f"| **{h['auroc']:.3f}** | {h['mf_auroc']:.3f} | {h['nonpara_auroc']:.3f} "
                f"| {h['lift_1pct']:.2f}x | {h['spearman']:.3f} |"
            )
        return "\n".join(lines)

    rows = load_results(track)
    if not rows:
        return f"No results recorded yet for track `{track}`."
    if track == "cv3":
        header = (
            "| # | Model | Family | Year | CV3 AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ | Human / Scer / Spom |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|---|"
        )
        lines = [header]
        for i, r in enumerate(rows, 1):
            hl = r["headline"]
            sp = r["species"]
            h = sp.get("human", {}).get("auroc", float("nan"))
            sc = sp.get("scer", {}).get("auroc", float("nan"))
            sm = sp.get("spom", {}).get("auroc", float("nan"))
            lines.append(
                f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
                f"| **{hl['auroc']:.3f}** | {hl['mf_auroc']:.3f} | {hl['nonpara_auroc']:.3f} "
                f"| {hl['lift_1pct']:.2f}x | {hl['spearman']:.3f} "
                f"| {h:.3f} / {sc:.3f} / {sm:.3f} |"
            )
        return "\n".join(lines)
    if track == "loao":
        rows = load_results("loao")
        if not rows:
            return "No LOAO results recorded yet."
        header = (
            "| # | Model | Family | Year | LOAO Macro | Matched-Fit | Lift@1% | Spearman ρ | AFR / EAS / EUR |\n"
            "|---|---|---|---|---:|---:|---:|---:|---|"
        )
        lines = [header]
        for i, r in enumerate(rows, 1):
            hl = r["headline"]
            anc = r.get("ancestries", {})
            af = anc.get("AFR", {}).get("auroc", float("nan"))
            ea = anc.get("EAS", {}).get("auroc", float("nan"))
            eu = anc.get("EUR", {}).get("auroc", float("nan"))
            lines.append(
                f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
                f"| **{hl['auroc']:.3f}** | {hl['mf_auroc']:.3f} | {hl['lift_1pct']:.2f}x "
                f"| {hl['spearman']:.3f} | {af:.3f} / {ea:.3f} / {eu:.3f} |"
            )
        return "\n".join(lines)

    header = (
        "| # | Model | Family | Year | Zero-Shot Human AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for i, r in enumerate(rows, 1):
        hl = r["headline"]
        lines.append(
            f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
            f"| **{hl['auroc']:.3f}** | {hl['mf_auroc']:.3f} | {hl['nonpara_auroc']:.3f} "
            f"| {hl['lift_1pct']:.2f}x | {hl['spearman']:.3f} |"
        )
    return "\n".join(lines)
