"""Shortcut-resistant multi-axis scorer and unified leaderboard formatter."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr

from sl.data import HEADLINE_SPECIES, HUMAN_EXPR_MIN_THRESHOLD, REPO_ROOT, load_split

RESULTS_DIR = Path(os.environ.get("SLB_RESULTS_DIR", REPO_ROOT / "results")).expanduser().resolve()
MIN_POS = 5
MIN_NEG = 20
# Non-human species carry far fewer annotated paralog SL pairs than human; 15 positives silently
# dropped the Paralog axis for spom, whose largest qualifying screen has 14.
MIN_PARA_POS_NONHUMAN = 10
CAP_STUDY_SHARE = 0.35
AXES = ("pathway", "polarity", "context", "paralog")
RESULT_SPLITS = {
    "val": {"main": "val", "human": "human_val", "loao": "loao_target_val"},
    "test": {"main": "test", "human": "human_test", "loao": "loao_3fold"},
}
for _track in ("xspecies", "xmech", "xkingdom"):
    RESULT_SPLITS["val"][_track] = f"{_track}_target_val"
    RESULT_SPLITS["test"][_track] = f"{_track}_test"


def active_axes(block: dict[str, Any]) -> list[str]:
    """Names of the SLB axes that produced a finite score for this block."""
    return [k for k in AXES if isinstance(block.get(k), (int, float)) and math.isfinite(float(block[k]))]


def axis_summary(block: dict[str, Any]) -> dict[str, Any]:
    """Attach the participating axes so a dropped axis can never be mistaken for a passed one."""
    names = active_axes(block)
    return {"active_axes": names, "n_active_axes": f"{len(names)}/{len(AXES)}"}


def auroc_rows(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Exact tie-aware Mann-Whitney AUROC of every row of S (G, n) against shared labels y (n,)."""
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    pos_m = np.asarray(y) == 1
    pos = int(pos_m.sum())
    neg = S.shape[1] - pos
    if pos == 0 or neg == 0:
        return np.full(S.shape[0], np.nan)
    # Average ranks are half-integers, so in float64 the rank sums (and hence U) are exact; scipy's
    # rankdata keeps float32 inputs in float32, which is why S is promoted first.
    u = rankdata(S, axis=1)[:, pos_m].sum(axis=1) - pos * (pos + 1) / 2.0
    return u / (pos * neg)


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC in O(n log n)."""
    return float(auroc_rows(y, s)[0])


def _presort_auroc_state(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-sort scores and locate tie-group starts for O(n) repeated weighted AUROC queries."""
    s_arr = np.asarray(s, dtype=np.float64)
    order = np.argsort(s_arr, kind="mergesort")
    ss = s_arr[order]
    is_pos = np.asarray(y)[order] == 1
    diff = np.empty(len(ss), dtype=bool)
    if len(ss) > 0:
        diff[0] = True
        diff[1:] = ss[1:] != ss[:-1]
    starts = np.flatnonzero(diff)
    return order, is_pos, starts


def _weighted_auroc_presorted(is_pos: np.ndarray, starts: np.ndarray, w_ord: np.ndarray) -> float:
    """Exact tie-aware frequency-weighted Mann-Whitney AUROC using pre-sorted order."""
    if len(w_ord) == 0:
        return float("nan")
    wp = np.where(is_pos, w_ord, 0.0)
    wn = np.where(is_pos, 0.0, w_ord)
    w_pos = float(wp.sum())
    w_neg = float(wn.sum())
    if w_pos <= 0.0 or w_neg <= 0.0:
        return float("nan")
    if len(starts) == len(w_ord):
        cum_neg_before = np.cumsum(wn) - wn
        return float(np.dot(wp, cum_neg_before) / (w_pos * w_neg))
    gp = np.add.reduceat(wp, starts)
    gn = np.add.reduceat(wn, starts)
    cum_neg_before = np.cumsum(gn) - gn
    return float(np.dot(gp, cum_neg_before + 0.5 * gn) / (w_pos * w_neg))


def weighted_auroc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """Exact tie-aware frequency-weighted Mann-Whitney AUROC in O(n log n)."""
    w_arr = np.asarray(w, dtype=np.float64)
    m = w_arr > 0
    if not m.any():
        return float("nan")
    order, is_pos, starts = _presort_auroc_state(np.asarray(y)[m], np.asarray(s, dtype=np.float64)[m])
    return _weighted_auroc_presorted(is_pos, starts, w_arr[m][order])


def matched_2d_groups(y, c1, c2, bin_grid=(10, 6, 4, 3, 2)):
    """Return row indices for within-bin comparisons, or None for the scorer's unmatched fallback."""
    valid = np.flatnonzero(np.isfinite(c1) & np.isfinite(c2))
    if len(valid) < 2 * MIN_POS:
        return None
    labels = y[valid].astype(bool)
    pos = labels.sum()
    if pos == 0 or pos == len(valid):
        return []

    def qbin(values, k):
        edges = np.unique(np.quantile(values[valid], np.linspace(0, 1, k + 1)[1:-1]))
        return np.searchsorted(edges, values[valid], side="right")

    best = None
    for k in tuple(k for k in bin_grid if k <= (4 if pos < 15 else 10)) or (2,):
        bins = qbin(c1, k) * (k + 1) + qbin(c2, k)
        order = np.argsort(bins, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(bins[order])) + 1)
        matched = [idx for idx in groups if labels[idx].any() and not labels[idx].all()]
        if matched:
            best = [valid[idx] for idx in matched]
            if sum(labels[idx].sum() for idx in matched) >= 0.5 * pos:
                break
    return best


def _paralog_sensitivity(y, pred, fit, covariate, family):
    """Restrict the existing matching bins to contrasts inside one orthogroup."""
    groups = matched_2d_groups(y, fit, covariate)
    total, within, positives, wins = 0, 0, 0, 0.
    represented = set()
    # The ordinary scorer may fall back to unmatched AUROC. Such screens
    # cannot establish a family effect conditional on matched covariates.
    for idx in groups or ():
        pos = y[idx] == 1
        total += int(pos.sum() * (~pos).sum())
        f = family[idx]
        for group in np.intersect1d(f[pos], f[~pos]):
            sub = idx[f == group]
            n = int(y[sub].sum())
            pairs = n * (len(sub) - n)
            wins += fast_auroc(y[sub], pred[sub]) * pairs
            positives += n
            within += pairs
            represented.add(group)
    return {"within_auc": wins / within if within else float("nan"),
            "within_pos": positives, "within_comparisons": within, "matched_comparisons": total}, represented


def _prepare_matched_2d_bins(y, s, c1, c2, oa, ob, bin_grid=(10, 6, 4, 3, 2)):
    """Cache per-bin score order for weighted bootstrap AUROC."""
    groups = matched_2d_groups(y, c1, c2, bin_grid)
    result = []
    for idx in ([np.arange(len(y))] if groups is None else groups):
        order, is_pos, starts = _presort_auroc_state(y[idx], s[idx])
        result.append((oa[idx][order], ob[idx][order], is_pos, starts))
    return result


def _group_weights(mult, a, b, *, distinct):
    # The benchmark weights each endpoint. For the distinct-cluster
    # sensitivity analysis, a paralog pair in one group is sampled once.
    weights = mult[a] * (np.where(a == b, 1, mult[b]) if distinct else mult[b])
    return weights.astype(np.float64)


def _eval_weighted_matched_bins(
    bins_state: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    mult: np.ndarray,
    distinct: bool = False,
) -> float:
    """Evaluate weighted stratified 2D-matched AUROC from pre-sorted bin state."""
    num = 0.0
    den = 0.0
    for oa_b, ob_b, is_pos_b, starts_b in bins_state:
        w_b = _group_weights(mult, oa_b, ob_b, distinct=distinct)
        w_pos = float(w_b[is_pos_b].sum())
        w_neg = float(w_b.sum()) - w_pos
        if w_pos > 0.0 and w_neg > 0.0:
            auc = _weighted_auroc_presorted(is_pos_b, starts_b, w_b)
            if np.isfinite(auc):
                pq = w_pos * w_neg
                num += auc * pq
                den += pq
    return float(num / den) if den > 0.0 else float("nan")


def spearman_rows(S: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Spearman rho of every row of S (G, n) against x (n,); NaN where either side is constant, like scipy."""
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64)
    if S.shape[1] < 2:
        return np.full(S.shape[0], np.nan)
    rs = rankdata(S, axis=1)
    rx = rankdata(x)
    rs -= rs.mean(axis=1, keepdims=True)
    rx -= rx.mean()
    den = np.sqrt((rs * rs).sum(axis=1) * float((rx * rx).sum()))
    const = np.all(S == S[:, :1], axis=1) | bool(np.all(x == x[0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (rs @ rx) / den
    rho[const] = np.nan
    return np.clip(rho, -1.0, 1.0)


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
    k = max(1, round(n * frac))
    top = np.argpartition(-s, k - 1)[:k]
    return float((y[top].mean()) / (pos / n))


def matched_2d_auroc_rows(
    y: np.ndarray,
    S: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    bin_grid: tuple[int, ...] = (10, 6, 4, 3, 2),
) -> np.ndarray:
    """Pool Mann-Whitney U within finest (c1, c2) quantile bins retaining >=50% positives, for every row of S.

    The bin grid is chosen from labels and covariates only, so all rows share one binning.
    """
    S = np.atleast_2d(S)
    groups = matched_2d_groups(y, c1, c2, bin_grid)
    if groups is None:
        return auroc_rows(y, S)
    if not groups:
        return np.full(S.shape[0], np.nan)
    pos = [int(y[idx].sum()) for idx in groups]
    weights = [p * (len(idx) - p) for p, idx in zip(pos, groups)]
    return np.average([auroc_rows(y[idx], S[:, idx]) for idx in groups], axis=0, weights=weights)


def matched_2d_auroc(
    y: np.ndarray,
    s: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    bin_grid: tuple[int, ...] = (10, 6, 4, 3, 2),
) -> float:
    """Pool Mann-Whitney U within finest (c1, c2) quantile bins retaining >=50% positives."""
    return float(matched_2d_auroc_rows(y, s, c1, c2, bin_grid=bin_grid)[0])


def matched_fitness_auroc_rows(
    y: np.ndarray,
    S: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    bin_grid: tuple[int, ...] = (10, 6, 4, 3, 2),
) -> np.ndarray:
    """Row-wise `matched_fitness_auroc` for score matrix S (G, n) sharing labels and fitness covariates."""
    valid = np.isfinite(fit_a) & np.isfinite(fit_b)
    if valid.sum() < MIN_POS + MIN_POS:
        return auroc_rows(y, S)
    return matched_2d_auroc_rows(y, S, np.minimum(fit_a, fit_b), np.maximum(fit_a, fit_b), bin_grid=bin_grid)


def matched_fitness_auroc(
    y: np.ndarray,
    s: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    bin_grid: tuple[int, ...] = (10, 6, 4, 3, 2),
) -> float:
    """Pool Mann-Whitney U within finest (min_fit, max_fit) fitness-quantile bins retaining >=50% positives."""
    return float(matched_fitness_auroc_rows(y, s, fit_a, fit_b, bin_grid=bin_grid)[0])


def _extract_four_cycle_quads(
    ga: np.ndarray,
    gb: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    oa: np.ndarray | None = None,
    ob: np.ndarray | None = None,
    max_pos: int = 180,
    max_quads: int = 2000,
    seed: int = 0,
) -> tuple[float, int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Extract 4-cycles and optionally their per-quad hits & orthogroup indices for weighted bootstrap."""
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return float("nan"), 0, None

    neg_map: dict[tuple[str, str], float] = {}
    for i in neg_idx:
        a, b = str(ga[i]), str(gb[i])
        neg_map[(a, b) if a < b else (b, a)] = float(pred[i])

    rng = np.random.default_rng(seed)
    if len(pos_idx) > max_pos:
        pos_idx = np.sort(rng.choice(pos_idx, size=max_pos, replace=False))
    track_og = oa is not None and ob is not None
    if track_og:
        pos_edges = [(str(ga[i]), str(gb[i]), float(pred[i]), int(oa[i]), int(ob[i])) for i in pos_idx]
    else:
        pos_edges = [(str(ga[i]), str(gb[i]), float(pred[i]), 0, 0) for i in pos_idx]

    hits = 0.0
    n_quads = 0
    q_hits: list[float] = []
    q_oa: list[int] = []
    q_ob: list[int] = []
    q_oc: list[int] = []
    q_od: list[int] = []

    def _finish() -> tuple[float, int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
        if n_quads < 20:
            return float("nan"), n_quads, None
        quads = (
            (
                np.asarray(q_hits, dtype=np.float64),
                np.asarray(q_oa, dtype=np.int32),
                np.asarray(q_ob, dtype=np.int32),
                np.asarray(q_oc, dtype=np.int32),
                np.asarray(q_od, dtype=np.int32),
            )
            if track_og
            else None
        )
        return float(hits / n_quads), n_quads, quads

    for i in range(len(pos_edges)):
        a, b, sab, o_a, o_b = pos_edges[i]
        for j in range(i + 1, len(pos_edges)):
            c, d, scd, o_c, o_d = pos_edges[j]
            if a == c or a == d or b == c or b == d:
                continue
            k1 = (a, d) if a < d else (d, a)
            k2 = (c, b) if c < b else (b, c)
            v1 = neg_map.get(k1)
            if v1 is not None:
                v2 = neg_map.get(k2)
                if v2 is not None:
                    diff = (sab + scd) - (v1 + v2)
                    h = 1.0 if diff > 1e-12 else (0.5 if abs(diff) <= 1e-12 else 0.0)
                    hits += h
                    n_quads += 1
                    if track_og:
                        q_hits.append(h)
                        q_oa.append(o_a)
                        q_ob.append(o_b)
                        q_oc.append(o_c)
                        q_od.append(o_d)
                    if n_quads >= max_quads:
                        return _finish()
            k3 = (a, c) if a < c else (c, a)
            k4 = (b, d) if b < d else (d, b)
            v3 = neg_map.get(k3)
            if v3 is not None:
                v4 = neg_map.get(k4)
                if v4 is not None:
                    diff = (sab + scd) - (v3 + v4)
                    h = 1.0 if diff > 1e-12 else (0.5 if abs(diff) <= 1e-12 else 0.0)
                    hits += h
                    n_quads += 1
                    if track_og:
                        q_hits.append(h)
                        q_oa.append(o_a)
                        q_ob.append(o_b)
                        q_oc.append(o_c)
                        q_od.append(o_d)
                    if n_quads >= max_quads:
                        return _finish()
    return _finish()


def _four_cycle_swap_accuracy(
    ga: np.ndarray,
    gb: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    max_pos: int = 180,
    max_quads: int = 2000,
    seed: int = 0,
) -> tuple[float, int]:
    """Fraction of 4-cycles where s(A,B)+s(C,D) > s(A,D)+s(C,B) for SL (A,B),(C,D) vs neutral (A,D),(C,B).

    Exact 0.5000 for any additive single-gene function f(A)+f(B) regardless of what single-gene
    property f measures (fitness, expression, degree, GO count, study bias).
    """
    acc, n_quads, _ = _extract_four_cycle_quads(
        ga, gb, y, pred, max_pos=max_pos, max_quads=max_quads, seed=seed
    )
    return acc, n_quads


def _within_anchor_auroc(
    ga: np.ndarray,
    gb: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    min_neg_anchor: int = 5,
) -> tuple[float, int]:
    """Mean AUROC ranking partner genes B for a fixed anchor gene A within the same screen."""
    pos_idx = np.flatnonzero(y == 1)
    if len(pos_idx) == 0:
        return float("nan"), 0
    pos_genes = set(ga[pos_idx].tolist()) | set(gb[pos_idx].tolist())

    by_gene_y: dict[str, list[int]] = {g: [] for g in pos_genes}
    by_gene_s: dict[str, list[float]] = {g: [] for g in pos_genes}
    for a, b, yi, si in zip(ga.tolist(), gb.tolist(), y.tolist(), pred.tolist()):
        if a in by_gene_y:
            by_gene_y[a].append(yi)
            by_gene_s[a].append(si)
        if b in by_gene_y:
            by_gene_y[b].append(yi)
            by_gene_s[b].append(si)

    vals: list[float] = []
    ws: list[float] = []
    for g, yl in by_gene_y.items():
        ya = np.asarray(yl, dtype=np.int8)
        p = int(ya.sum())
        n = len(ya) - p
        if p >= 1 and n >= min_neg_anchor:
            auc = fast_auroc(ya, np.asarray(by_gene_s[g], dtype=np.float64))
            if np.isfinite(auc):
                vals.append(auc)
                ws.append(float(np.sqrt(p)))
    if len(vals) < 3:
        return float("nan"), len(vals)
    return float(np.average(vals, weights=ws)), len(vals)


def _weighted_avg(items: list[tuple[float, float]]) -> float:
    valid = [(v, w) for v, w in items if np.isfinite(v) and w > 0]
    if not valid:
        return float("nan")
    vals, ws = zip(*valid)
    return float(np.average(vals, weights=ws))


def _study_weighted_avg(study_items: list[tuple[float, float]], cap_share: float = CAP_STUDY_SHARE) -> float:
    """Aggregate study-level metrics with log-positive weights and a per-study share cap."""
    valid = [(v, w) for v, w in study_items if np.isfinite(v) and w > 0]
    if not valid:
        return float("nan")
    vals = np.array([v for v, _ in valid], dtype=np.float64)
    ws = np.array([w for _, w in valid], dtype=np.float64)
    ws = ws / ws.sum()
    if len(ws) >= 3 and cap_share < 1.0:
        for _ in range(5):
            over = ws > cap_share
            if not over.any():
                break
            ws = np.minimum(ws, cap_share)
            ws = ws / ws.sum()
    return float(np.sum(vals * ws))


def _aggregate_by_study(
    screen_rows: list[dict[str, Any]],
    metric_key: str,
    pos_key: str = "pos",
) -> float:
    """Collapse repeated cell lines within each source first, then weight studies by log2(1 + pos)."""
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in screen_rows:
        v = r.get(metric_key, float("nan"))
        if np.isfinite(v):
            by_src.setdefault(r["source"], []).append(r)
    if not by_src:
        return float("nan")
    study_items: list[tuple[float, float]] = []
    for src_rows in by_src.values():
        mean_v = float(np.mean([r[metric_key] for r in src_rows]))
        # Use max positive count across contexts of the same library (not sum across 27 repeats!)
        eff_pos = float(max(r.get(pos_key, 1) for r in src_rows))
        study_items.append((mean_v, float(np.log2(1.0 + eff_pos))))
    return _study_weighted_avg(study_items)


def _eval_context_switching(
    df: pl.DataFrame,
    pred_arr: np.ndarray,
    oa_i: np.ndarray | None = None,
    ob_i: np.ndarray | None = None,
) -> dict[str, Any]:
    """Hold (source, gene_a, gene_b) fixed and rank cell lines. Context-blind models score 0.5000 exact."""
    y_all = df["label"].to_numpy().astype(np.int8)
    sc_all = df["score"].to_numpy().astype(np.float64)
    gi_all = df["gi_class"].to_numpy().astype(np.int8) if "gi_class" in df.columns else y_all
    pa_all = df["is_paralog"].to_numpy().astype(bool) if "is_paralog" in df.columns else np.zeros(len(df), dtype=bool)
    empty = {
        "context": float("nan"),
        "sw_auroc": float("nan"),
        "sw_rho": float("nan"),
        "n_switch_pairs": 0,
        "context_diag": {
            "sw_auroc_para": float("nan"),
            "sw_auroc_nonpara": float("nan"),
            "sw_rho_para": float("nan"),
            "sw_rho_nonpara": float("nan"),
            "n_switch_para": 0,
            "n_switch_nonpara": 0,
        },
    }

    # Skip single-context studies (scer, spom, billmann2026, etc.) before pair grouping
    multi_src = (
        df.select(["species", "source", "context"])
        .group_by(["species", "source"])
        .agg(pl.col("context").n_unique().alias("nc"))
        .filter(pl.col("nc") >= 4)
        .select(["species", "source"])
    )
    if multi_src.height == 0:
        return empty

    base = (
        df.select(["species", "source", "context", "gene_a", "gene_b"])
        .with_row_index("idx")
        .join(multi_src, on=["species", "source"], how="semi", maintain_order="left")
    )
    keys = ["species", "source", "gene_a", "gene_b"]
    pair_cnt = base.group_by(keys).agg(
        pl.col("context").n_unique().alias("n_ctx")
    ).filter(pl.col("n_ctx") >= 4)
    if pair_cnt.height == 0:
        return empty

    # Paired draws must sum weights in the same order for both prediction sets.
    sub = base.join(pair_cnt, on=keys, how="semi", maintain_order="left")

    track_og = oa_i is not None and ob_i is not None
    aucs_by_src: dict[str, list[tuple[float, float]]] = {}
    rhos_by_src: dict[str, list[tuple[float, float]]] = {}
    auc_pairs_by_src: dict[str, list[tuple[int, int, float, float]]] = {}
    rho_pairs_by_src: dict[str, list[tuple[int, int, float, float]]] = {}
    diag: dict[str, list[tuple[float, float]]] = {"auc_para": [], "auc_nonpara": [], "rho_para": [], "rho_nonpara": []}
    n_sw = 0
    n_sw_para = 0
    for (sp, src, ga, gb), grp in sub.group_by(keys, maintain_order=True):
        idx = grp["idx"].to_numpy()
        # Use non-positive-GI rows for binary SL switching, all rows for continuous -score Spearman
        y = y_all[idx]
        p = pred_arr[idx]
        s = sc_all[idx]
        pos = int(y.sum())
        neg = int((gi_all[idx] == 0).sum())
        if pos < 1 or neg < 1:
            continue
        o0 = int(oa_i[idx[0]]) if track_og else 0
        o1 = int(ob_i[idx[0]]) if track_og else 0
        bw = float(np.sqrt(pos * neg))
        is_para = bool(pa_all[idx[0]])
        m_bin = (y == 1) | (gi_all[idx] == 0)
        yb, pb = y[m_bin], p[m_bin]
        auc = 0.5 if float(np.std(pb)) <= 1e-12 else fast_auroc(yb, pb)
        if not np.isfinite(auc):
            continue
        # Spearman runs on the same switching pair set, so assay-noise `never_sl` pairs cannot dilute
        # the ranking signal, and it carries the same sqrt(pos * neg) weight as the AUROC.
        if float(np.std(p)) <= 1e-12 or float(np.std(s)) <= 1e-12:
            rho = 0.0
        else:
            rho = float(spearmanr(p, -s).statistic)
            if not np.isfinite(rho):
                rho = 0.0
        aucs_by_src.setdefault(src, []).append((auc, bw))
        rhos_by_src.setdefault(src, []).append((rho, bw))
        diag["auc_para" if is_para else "auc_nonpara"].append((auc, bw))
        diag["rho_para" if is_para else "rho_nonpara"].append((rho, bw))
        n_sw += 1
        n_sw_para += int(is_para)
        if track_og:
            auc_pairs_by_src.setdefault(src, []).append((o0, o1, auc, bw))
            rho_pairs_by_src.setdefault(src, []).append((o0, o1, rho, bw))

    src_auc_items = [(_weighted_avg(v), float(np.log2(1.0 + len(v)))) for v in aucs_by_src.values() if v]
    src_rho_items = [(_weighted_avg(v), float(np.log2(1.0 + len(v)))) for v in rhos_by_src.values() if v]
    sw_auroc = _study_weighted_avg(src_auc_items)
    sw_rho = _study_weighted_avg(src_rho_items)
    rho_scaled = 0.5 + 0.5 * sw_rho if np.isfinite(sw_rho) else float("nan")
    parts = [v for v in (sw_auroc, rho_scaled) if np.isfinite(v)]
    ctx_score = float(np.mean(parts)) if parts else float("nan")
    res: dict[str, Any] = {
        "context": ctx_score,
        "sw_auroc": sw_auroc,
        "sw_rho": sw_rho,
        "n_switch_pairs": n_sw,
        "context_diag": {
            "sw_auroc_para": _weighted_avg(diag["auc_para"]),
            "sw_auroc_nonpara": _weighted_avg(diag["auc_nonpara"]),
            "sw_rho_para": _weighted_avg(diag["rho_para"]),
            "sw_rho_nonpara": _weighted_avg(diag["rho_nonpara"]),
            "n_switch_para": n_sw_para,
            "n_switch_nonpara": n_sw - n_sw_para,
        },
    }
    if track_og:
        res["_boot_auc_pairs"] = {
            src: (
                np.asarray([t[0] for t in rows], dtype=np.int32),
                np.asarray([t[1] for t in rows], dtype=np.int32),
                np.asarray([t[2] for t in rows], dtype=np.float64),
                np.asarray([t[3] for t in rows], dtype=np.float64),
            )
            for src, rows in auc_pairs_by_src.items()
            if rows
        }
        res["_boot_rho_pairs"] = {
            src: (
                np.asarray([t[0] for t in rows], dtype=np.int32),
                np.asarray([t[1] for t in rows], dtype=np.int32),
                np.asarray([t[2] for t in rows], dtype=np.float64),
                np.asarray([t[3] for t in rows], dtype=np.float64),
            )
            for src, rows in rho_pairs_by_src.items()
            if rows
        }
    return res


def aligned_predictions(df: pl.DataFrame, preds: pl.DataFrame | np.ndarray) -> np.ndarray:
    """Require one finite prediction for every row in the stated population."""
    if isinstance(preds, pl.DataFrame):
        if len(preds) != len(df) or preds["row_id"].n_unique() != len(df):
            raise ValueError("Prediction row IDs must match the split one-to-one")
        preds = df.select("row_id").join(
            preds.select("row_id", pl.col("pred").cast(pl.Float64)),
            on="row_id", how="left", maintain_order="left", validate="1:1",
        )["pred"].to_numpy()
    values = np.asarray(preds, dtype=np.float64)
    if values.shape != (len(df),) or not np.isfinite(values).all():
        raise ValueError(f"Expected one finite prediction for each of {len(df)} rows")
    return values


def evaluate_df(
    df: pl.DataFrame,
    preds: pl.DataFrame | np.ndarray,
    split_name: str = "custom",
    boot: int = 0,
    seed: int = 0,
    *,
    bootstrap_groups: np.ndarray | None = None,
    return_bootstrap: bool = False,
    distinct_groups: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions with the four-axis scorer and orthogroup bootstrap.

    A shared sorted group universe and seed pair draws across models or ancestry
    subsets. Returned bootstrap samples keep missing replicates as NaN so paired
    differences retain their draw alignment.
    Set distinct_groups to count repeated orthogroups once within a pair or
    swap in a sensitivity analysis. The SLB endpoint weights remain the default.
    """
    pred_arr = aligned_predictions(df, preds)

    y_all = df["label"].to_numpy().astype(np.int8)
    gi_all = df["gi_class"].to_numpy().astype(np.int8) if "gi_class" in df.columns else y_all
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)
    expr_all = df["expr_min"].to_numpy().astype(np.float64) if "expr_min" in df.columns else np.full(len(df), np.nan)
    ga_all = df["gene_a"].to_numpy()
    gb_all = df["gene_b"].to_numpy()

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    screens: dict[str, dict[str, Any]] = {}
    by_species: dict[str, list[dict[str, Any]]] = {}
    family = df["og_a"].to_numpy() if "og_a" in df.columns else None
    within: dict[str, list[dict[str, Any]]] = {}
    represented: dict[str, set] = {}

    for (sp, src, ctx), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        gi = gi_all[idx]
        y = y_all[idx]
        p = pred_arr[idx]
        ep = epi_all[idx]
        fa = fa_all[idx]
        fb = fb_all[idx]
        pa = para_all[idx]
        ex = expr_all[idx]
        ga = ga_all[idx]
        gb = gb_all[idx]

        # Standard SL vs neutral mask (gi_class >= 0) for diagnostics
        m_bin = gi >= 0
        yb, pb, fab, fbb = y[m_bin], p[m_bin], fa[m_bin], fb[m_bin]
        pos_b = int(yb.sum())
        neg_b = len(yb) - pos_b
        if pos_b < MIN_POS or neg_b < MIN_NEG:
            continue

        raw_auroc = fast_auroc(yb, pb)
        mf_auroc = matched_fitness_auroc(yb, pb, fab, fbb)
        auprc = fast_auprc(yb, pb)
        lift1 = lift_at_frac(yb, pb, 0.01)
        rho = float(spearmanr(p, -ep).statistic) if float(np.std(p)) > 1e-12 else 0.0
        if not np.isfinite(rho):
            rho = 0.0

        # Expressed-both mask for human screens (strict whenever cell-line expression is mapped)
        has_expr = sp == "human" and float(np.isfinite(ex).mean()) > 0.5
        if has_expr:
            ex_ok = np.isfinite(ex) & (ex >= HUMAN_EXPR_MIN_THRESHOLD)
        else:
            ex_ok = np.ones(len(idx), dtype=bool)

        def _matched(ym: np.ndarray, pm: np.ndarray, fam: np.ndarray, fbm: np.ndarray, exm: np.ndarray,
                     has_expr: bool = has_expr) -> float:
            if has_expr and np.isfinite(exm).sum() >= MIN_POS + MIN_POS:
                return matched_2d_auroc(ym, pm, np.minimum(fam, fbm), exm)
            return matched_fitness_auroc(ym, pm, fam, fbm)

        # Axis 1: Non-Paralog Pathway Epistasis (4-cycle swap accuracy primary; exact 0.50 for any f(A)+f(B))
        m_path = m_bin & (~pa) & ex_ok
        path_pos = int(y[m_path].sum())
        path_neg = int(m_path.sum()) - path_pos
        if path_pos >= MIN_POS and path_neg >= MIN_NEG:
            q_acc, n_quads = _four_cycle_swap_accuracy(ga[m_path], gb[m_path], y[m_path], p[m_path], seed=0)
            a_auc, n_anch = _within_anchor_auroc(ga[m_path], gb[m_path], y[m_path], p[m_path])
            if np.isfinite(q_acc) and n_quads >= 30:
                pathway = q_acc
            else:
                pathway = _matched(y[m_path], p[m_path], fa[m_path], fb[m_path], ex[m_path])
        else:
            q_acc = a_auc = pathway = float("nan")
            n_quads = n_anch = 0

        # Axis 2: Epistatic Polarity (SL gi_class==1 vs Positive Buffering gi_class==-1, fit+expr matched)
        m_pol = (gi != 0) & ex_ok
        pol_sl = int((gi[m_pol] == 1).sum())
        pol_pos = int((gi[m_pol] == -1).sum())
        if pol_sl >= MIN_POS and pol_pos >= MIN_POS:
            y_pol = (gi[m_pol] == 1).astype(np.int8)
            polarity = _matched(y_pol, p[m_pol], fa[m_pol], fb[m_pol], ex[m_pol])
        else:
            polarity = float("nan")

        # Axis 4: Within-Paralog Divergence (is_paralog==True only, fit+expr matched)
        m_para = m_bin & pa & ex_ok
        para_pos = int(y[m_para].sum())
        para_neg = int(m_para.sum()) - para_pos
        min_para_pos = MIN_POS if sp == "human" else MIN_PARA_POS_NONHUMAN
        if para_pos >= min_para_pos and para_neg >= MIN_NEG:
            paralog = _matched(y[m_para], p[m_para], fa[m_para], fb[m_para], ex[m_para])
            if family is not None:
                control = ex if has_expr else np.maximum(fa, fb)
                item, groups = _paralog_sensitivity(y[m_para], p[m_para], np.minimum(fa, fb)[m_para],
                                                    control[m_para], family[idx[m_para]])
                within.setdefault(sp, []).append({"source": src, **item})
                represented.setdefault(sp, set()).update(groups)
        else:
            paralog = float("nan")

        rec = {
            "species": sp,
            "source": src,
            "context": ctx,
            "n": len(yb),
            "pos": pos_b,
            "pathway": pathway,
            "quad_acc": q_acc,
            "anchor_auroc": a_auc,
            "n_quads": n_quads,
            "n_anchors": n_anch,
            "path_pos": path_pos,
            "polarity": polarity,
            "pol_pos": min(pol_sl, pol_pos),
            "paralog": paralog,
            "para_pos": para_pos,
            "auroc": raw_auroc,
            "mf_auroc": mf_auroc,
            "auprc": auprc,
            "lift_1pct": lift1,
            "spearman": rho,
        }
        screens[f"{sp}:{src}:{ctx}"] = rec
        by_species.setdefault(sp, []).append(rec)

    oa_i_all: np.ndarray | None = None
    ob_i_all: np.ndarray | None = None
    n_uniq_ogs = 0
    if boot > 0:
        og_col = "og_a" if "og_a" in df.columns else "fam_a"
        og_col_b = "og_b" if "og_b" in df.columns else "fam_b"
        oga = df[og_col].to_numpy()
        ogb = df[og_col_b].to_numpy()
        uniq_ogs = np.unique(np.concatenate([oga, ogb]) if bootstrap_groups is None else bootstrap_groups)
        n_uniq_ogs = len(uniq_ogs)
        og_to_i = {f: i for i, f in enumerate(uniq_ogs)}
        oa_i_all = np.array([og_to_i[f] for f in oga], dtype=np.int32)
        ob_i_all = np.array([og_to_i[f] for f in ogb], dtype=np.int32)

    # Axis 3: Context Switching across multi-line studies
    ctx_stats_full = _eval_context_switching(df, pred_arr, oa_i=oa_i_all, ob_i=ob_i_all)
    boot_ctx_auc_pairs = ctx_stats_full.pop("_boot_auc_pairs", {})
    boot_ctx_rho_pairs = ctx_stats_full.pop("_boot_rho_pairs", {})
    ctx_stats = ctx_stats_full

    species_summary: dict[str, dict[str, Any]] = {}
    for sp, s_list in sorted(by_species.items()):
        sp_path = _aggregate_by_study(s_list, "pathway", pos_key="path_pos")
        sp_pol = _aggregate_by_study(s_list, "polarity", pos_key="pol_pos")
        sp_para = _aggregate_by_study(s_list, "paralog", pos_key="para_pos")
        sp_ctx = ctx_stats["context"] if sp == "human" else float("nan")
        sp_axes = [v for v in (sp_path, sp_pol, sp_ctx, sp_para) if np.isfinite(v)]
        sp_block: dict[str, Any] = {
            "sl_score": float(np.mean(sp_axes)) if sp_axes else float("nan"),
            "pathway": sp_path,
            "quad_acc": _aggregate_by_study(s_list, "quad_acc", pos_key="path_pos"),
            "anchor_auroc": _aggregate_by_study(s_list, "anchor_auroc", pos_key="path_pos"),
            "polarity": sp_pol,
            "context": sp_ctx,
            "paralog": sp_para,
            "auroc": _aggregate_by_study(s_list, "auroc", pos_key="pos"),
            "mf_auroc": _aggregate_by_study(s_list, "mf_auroc", pos_key="pos"),
            "auprc": _aggregate_by_study(s_list, "auprc", pos_key="pos"),
            "lift_1pct": _aggregate_by_study(s_list, "lift_1pct", pos_key="pos"),
            "spearman": _aggregate_by_study(s_list, "spearman", pos_key="pos"),
            "n_screens": len(s_list),
            "n_studies": len({r["source"] for r in s_list}),
            "pos": int(sum(r["pos"] for r in s_list)),
        }
        sp_block.update(axis_summary(sp_block))
        species_summary[sp] = sp_block

    # Headline species: use HEADLINE_SPECIES when present, else all evaluated species (e.g. bsub on xkingdom)
    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    if not present_hl:
        present_hl = sorted(species_summary.keys())

    def _hl_mean(key: str) -> float:
        vals = [species_summary[sp][key] for sp in present_hl if np.isfinite(species_summary[sp].get(key, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    hl_path = _hl_mean("pathway")
    hl_pol = _hl_mean("polarity")
    hl_ctx = ctx_stats["context"]
    hl_para = _hl_mean("paralog")
    hl_axes = [v for v in (hl_path, hl_pol, hl_ctx, hl_para) if np.isfinite(v)]

    headline: dict[str, Any] = {
        "sl_score": float(np.mean(hl_axes)) if hl_axes else float("nan"),
        "pathway": hl_path,
        "polarity": hl_pol,
        "context": hl_ctx,
        "paralog": hl_para,
        "sw_auroc": ctx_stats["sw_auroc"],
        "sw_rho": ctx_stats["sw_rho"],
        "auroc": _hl_mean("auroc"),
        "mf_auroc": _hl_mean("mf_auroc"),
        "auprc": _hl_mean("auprc"),
        "lift_1pct": _hl_mean("lift_1pct"),
        "spearman": _hl_mean("spearman"),
    }
    headline.update(axis_summary(headline))

    out: dict[str, Any] = {
        "split": split_name,
        "headline": headline,
        "species": species_summary,
        "context_switching": ctx_stats,
        "n_screens": len(screens),
        "screens": screens,
    }
    if family is not None:
        out["paralog_sensitivity"] = {
            sp: {
                "within_auc": _aggregate_by_study(rows, "within_auc", pos_key="within_pos"),
                "within_comparisons": sum(r["within_comparisons"] for r in rows),
                "matched_comparisons": sum(r["matched_comparisons"] for r in rows),
                "orthogroups": len(represented[sp]),
                "within_screens": sum(r["within_comparisons"] > 0 for r in rows),
                "eligible_screens": len(rows),
                "within_studies": len({r["source"] for r in rows if r["within_comparisons"]}),
            } for sp, rows in within.items()
        }

    if boot > 0 and return_bootstrap and not present_hl:
        # Preserve draw positions when a restricted ancestry subset has no eligible screens.
        out["bootstrap_sl_scores"] = [float("nan")] * boot
        out["bootstrap_axes"] = {k: [float("nan")] * boot for k in AXES}

    if boot > 0 and present_hl and oa_i_all is not None and ob_i_all is not None and n_uniq_ogs > 0:
        rng = np.random.default_rng(seed)

        # Pre-sort per-screen states once so each bootstrap replicate runs in O(n) with true frequency weights
        boot_screens: list[dict[str, Any]] = []
        for (sp, src, ctx), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
            if sp not in present_hl or f"{sp}:{src}:{ctx}" not in screens:
                continue
            idx = grp["idx"].to_numpy()
            gi = gi_all[idx]
            y = y_all[idx]
            p = pred_arr[idx]
            fa = fa_all[idx]
            fb = fb_all[idx]
            pa = para_all[idx]
            ex = expr_all[idx]
            ga = ga_all[idx]
            gb = gb_all[idx]
            oa = oa_i_all[idx]
            ob = ob_i_all[idx]

            m_bin = gi >= 0
            order_b, is_pos_b, starts_b = _presort_auroc_state(y[m_bin], p[m_bin])
            bin_state = (oa[m_bin][order_b], ob[m_bin][order_b], is_pos_b, starts_b)

            has_expr = sp == "human" and float(np.isfinite(ex).mean()) > 0.5
            ex_ok = (np.isfinite(ex) & (ex >= HUMAN_EXPR_MIN_THRESHOLD)) if has_expr else np.ones(len(idx), dtype=bool)

            def _prep_matched(
                ym: np.ndarray, pm: np.ndarray, fam: np.ndarray, fbm: np.ndarray, exm: np.ndarray, oam: np.ndarray,
                obm: np.ndarray, has_expr: bool = has_expr,
            ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
                if has_expr and np.isfinite(exm).sum() >= MIN_POS + MIN_POS:
                    return _prepare_matched_2d_bins(ym, pm, np.minimum(fam, fbm), exm, oam, obm)
                valid_f = np.isfinite(fam) & np.isfinite(fbm)
                if valid_f.sum() < MIN_POS + MIN_POS:
                    ord_f, ip_f, st_f = _presort_auroc_state(ym, pm)
                    return [(oam[ord_f], obm[ord_f], ip_f, st_f)]
                return _prepare_matched_2d_bins(ym, pm, np.minimum(fam, fbm), np.maximum(fam, fbm), oam, obm)

            # Axis 1: Pathway
            m_path = m_bin & (~pa) & ex_ok
            path_pos = int(y[m_path].sum())
            path_neg = int(m_path.sum()) - path_pos
            path_quads = None
            path_bins = None
            path_meta = None
            if path_pos >= MIN_POS and path_neg >= MIN_NEG:
                path_meta = (oa[m_path], ob[m_path], y[m_path] == 1)
                q_acc, n_quads, quads = _extract_four_cycle_quads(
                    ga[m_path], gb[m_path], y[m_path], p[m_path], oa=oa[m_path], ob=ob[m_path], seed=0
                )
                if np.isfinite(q_acc) and n_quads >= 30 and quads is not None:
                    path_quads = quads
                else:
                    path_bins = _prep_matched(y[m_path], p[m_path], fa[m_path], fb[m_path], ex[m_path], oa[m_path], ob[m_path])

            # Axis 2: Polarity
            m_pol = (gi != 0) & ex_ok
            pol_sl = int((gi[m_pol] == 1).sum())
            pol_pos = int((gi[m_pol] == -1).sum())
            pol_bins = None
            pol_meta = None
            if pol_sl >= MIN_POS and pol_pos >= MIN_POS:
                y_pol = (gi[m_pol] == 1).astype(np.int8)
                pol_meta = (oa[m_pol], ob[m_pol], y_pol == 1)
                pol_bins = _prep_matched(y_pol, p[m_pol], fa[m_pol], fb[m_pol], ex[m_pol], oa[m_pol], ob[m_pol])

            # Axis 4: Paralog
            m_para = m_bin & pa & ex_ok
            para_pos = int(y[m_para].sum())
            para_neg = int(m_para.sum()) - para_pos
            min_para_pos = MIN_POS if sp == "human" else MIN_PARA_POS_NONHUMAN
            para_bins = None
            para_meta = None
            if para_pos >= min_para_pos and para_neg >= MIN_NEG:
                para_meta = (oa[m_para], ob[m_para], y[m_para] == 1, min_para_pos)
                para_bins = _prep_matched(y[m_para], p[m_para], fa[m_para], fb[m_para], ex[m_para], oa[m_para], ob[m_para])

            boot_screens.append({
                "species": sp,
                "source": src,
                "bin_state": bin_state,
                "path_quads": path_quads,
                "path_bins": path_bins,
                "path_meta": path_meta,
                "pol_bins": pol_bins,
                "pol_meta": pol_meta,
                "para_bins": para_bins,
                "para_meta": para_meta,
            })

        boot_aurocs: list[float] = []
        boot_sl_scores: list[float] = []
        axis_draws = {key: np.full(boot, np.nan) for key in AXES}
        paired_sl_scores = np.full(boot, np.nan)
        for draw in range(boot):
            keep = rng.integers(0, n_uniq_ogs, size=n_uniq_ogs)
            mult = np.bincount(keep, minlength=n_uniq_ogs)

            sp_rows: dict[str, list[dict[str, Any]]] = {}
            for bs in boot_screens:
                oa_b, ob_b, is_pos_b, starts_b = bs["bin_state"]
                w_b = _group_weights(mult, oa_b, ob_b, distinct=distinct_groups)
                w_pos = float(w_b[is_pos_b].sum())
                w_neg = float(w_b.sum()) - w_pos
                if w_pos < MIN_POS or w_neg < MIN_NEG:
                    continue
                b_auroc = _weighted_auroc_presorted(is_pos_b, starts_b, w_b)

                b_path = float("nan")
                b_path_pos = 0.0
                if bs["path_meta"] is not None:
                    oa_p, ob_p, ip_p = bs["path_meta"]
                    w_p = _group_weights(mult, oa_p, ob_p, distinct=distinct_groups)
                    wp_pos = float(w_p[ip_p].sum())
                    wp_neg = float(w_p.sum()) - wp_pos
                    if wp_pos >= MIN_POS and wp_neg >= MIN_NEG:
                        b_path_pos = wp_pos
                        if bs["path_quads"] is not None:
                            qh, qa, qb, qc, qd = bs["path_quads"]
                            if distinct_groups:
                                wq = _group_weights(mult, qa, qb, distinct=True)
                                wq *= np.where((qc == qa) | (qc == qb), 1, mult[qc])
                                wq *= np.where((qd == qa) | (qd == qb) | (qd == qc), 1, mult[qd])
                            else:
                                wq = (mult[qa] * mult[qb] * mult[qc] * mult[qd]).astype(np.float64)
                            wqs = float(wq.sum())
                            if wqs > 0.0:
                                b_path = float(np.dot(wq, qh) / wqs)
                        elif bs["path_bins"] is not None:
                            b_path = _eval_weighted_matched_bins(bs["path_bins"], mult, distinct_groups)

                b_pol = float("nan")
                b_pol_pos = 0.0
                if bs["pol_meta"] is not None and bs["pol_bins"] is not None:
                    oa_l, ob_l, ip_l = bs["pol_meta"]
                    w_l = _group_weights(mult, oa_l, ob_l, distinct=distinct_groups)
                    wl_sl = float(w_l[ip_l].sum())
                    wl_buf = float(w_l.sum()) - wl_sl
                    if wl_sl >= MIN_POS and wl_buf >= MIN_POS:
                        b_pol_pos = min(wl_sl, wl_buf)
                        b_pol = _eval_weighted_matched_bins(bs["pol_bins"], mult, distinct_groups)

                b_para = float("nan")
                b_para_pos = 0.0
                if bs["para_meta"] is not None and bs["para_bins"] is not None:
                    oa_r, ob_r, ip_r, min_pp = bs["para_meta"]
                    w_r = _group_weights(mult, oa_r, ob_r, distinct=distinct_groups)
                    wr_pos = float(w_r[ip_r].sum())
                    wr_neg = float(w_r.sum()) - wr_pos
                    if wr_pos >= min_pp and wr_neg >= MIN_NEG:
                        b_para_pos = wr_pos
                        b_para = _eval_weighted_matched_bins(bs["para_bins"], mult, distinct_groups)

                sp_rows.setdefault(bs["species"], []).append({
                    "source": bs["source"],
                    "auroc": b_auroc,
                    "pos": w_pos,
                    "pathway": b_path,
                    "path_pos": b_path_pos,
                    "polarity": b_pol,
                    "pol_pos": b_pol_pos,
                    "paralog": b_para,
                    "para_pos": b_para_pos,
                })

            # Axis 3: Weighted context switching
            b_src_auc: list[tuple[float, float]] = []
            for oa_c, ob_c, auc_c, bw_c in boot_ctx_auc_pairs.values():
                wc = _group_weights(mult, oa_c, ob_c, distinct=distinct_groups)
                wcs = float(wc.sum())
                if wcs > 0.0:
                    we = wc * bw_c
                    wes = float(we.sum())
                    if wes > 0.0:
                        b_src_auc.append((float(np.dot(we, auc_c) / wes), float(np.log2(1.0 + wcs))))
            b_src_rho: list[tuple[float, float]] = []
            for oa_c, ob_c, rho_c, bw_c in boot_ctx_rho_pairs.values():
                wc = _group_weights(mult, oa_c, ob_c, distinct=distinct_groups)
                wcs = float(wc.sum())
                if wcs > 0.0:
                    we = wc * bw_c
                    wes = float(we.sum())
                    if wes > 0.0:
                        b_src_rho.append((float(np.dot(we, rho_c) / wes), float(np.log2(1.0 + wcs))))
            b_sw_auc = _study_weighted_avg(b_src_auc)
            b_sw_rho = _study_weighted_avg(b_src_rho)
            b_rho_sc = 0.5 + 0.5 * b_sw_rho if np.isfinite(b_sw_rho) else float("nan")
            b_ctx_parts = [v for v in (b_sw_auc, b_rho_sc) if np.isfinite(v)]
            b_ctx = float(np.mean(b_ctx_parts)) if b_ctx_parts else float("nan")

            if all(sp in sp_rows for sp in present_hl):
                sp_aucs = [_aggregate_by_study(sp_rows[sp], "auroc", pos_key="pos") for sp in present_hl]
                if all(np.isfinite(v) for v in sp_aucs):
                    boot_aurocs.append(float(np.mean(sp_aucs)))

                def _b_hl(key: str, pkey: str, sp_rows=sp_rows) -> float:
                    vals = [
                        _aggregate_by_study(sp_rows[sp], key, pos_key=pkey)
                        for sp in present_hl
                    ]
                    vals = [v for v in vals if np.isfinite(v)]
                    return float(np.mean(vals)) if vals else float("nan")

                values = (_b_hl("pathway", "path_pos"), _b_hl("polarity", "pol_pos"),
                          b_ctx, _b_hl("paralog", "para_pos"))
                for axis, value in zip(AXES, values):
                    axis_draws[axis][draw] = value
                b_axes = [v for v in values if np.isfinite(v)]
                if b_axes:
                    paired_sl_scores[draw] = float(np.mean(b_axes))
                    boot_sl_scores.append(paired_sl_scores[draw])

        if boot_aurocs:
            lo, hi = np.quantile(boot_aurocs, [0.025, 0.975])
            out["headline"]["auroc_ci95"] = [float(lo), float(hi)]
        if boot_sl_scores:
            lo, hi = np.quantile(boot_sl_scores, [0.025, 0.975])
            out["headline"]["sl_score_ci95"] = [float(lo), float(hi)]
        for axis, draws in axis_draws.items():
            finite = draws[np.isfinite(draws)]
            if finite.size:
                out["headline"][f"{axis}_ci95"] = np.quantile(finite, [0.025, 0.975]).tolist()
        out["bootstrap_weighting"] = "distinct_orthogroups" if distinct_groups else "endpoints"
        out["bootstrap_axis_counts"] = {k: int(np.isfinite(v).sum()) for k, v in axis_draws.items()}
        if return_bootstrap:
            out["bootstrap_axes"] = {k: v.tolist() for k, v in axis_draws.items()}
            out["bootstrap_sl_scores"] = paired_sl_scores.tolist()

    return out


def evaluate(
    preds: pl.DataFrame | np.ndarray,
    split: str = "val",
    boot: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate predictions on a named benchmark split."""
    df = load_split(split)
    return evaluate_df(df, preds, split_name=split, boot=boot, seed=seed)


def compare(
    candidate: list[pl.DataFrame], reference: list[pl.DataFrame], *,
    split: str = "val", boot: int = 1000, seed: int = 0, distinct_groups: bool = False,
) -> dict[str, Any]:
    """Compare fixed predictions using paired orthogroup draws, preserving missing axes and folds."""
    from sl.ancestry import (
        LOAO_ANCESTRIES,
        aggregate_loao_bootstrap,
        combine_loao_folds,
        evaluate_loao_fold,
    )

    if boot < 1:
        raise ValueError("Paired inference needs at least one bootstrap draw")
    options = {"boot": boot, "seed": seed, "return_bootstrap": True, "distinct_groups": distinct_groups}
    if split in (RESULT_SPLITS["val"]["loao"], RESULT_SPLITS["test"]["loao"]):
        if len(candidate) != len(reference) or len(candidate) != len(LOAO_ANCESTRIES):
            raise ValueError("LOAO requires predictions for AFR, EAS and EUR, in that order, for both models")
        suffix = "target_val" if split == RESULT_SPLITS["val"]["loao"] else "test"
        folds = {a: f"loao_{a.lower()}_{suffix}" for a in LOAO_ANCESTRIES}
        # Orthogroups shared between ancestries must keep the same draw multiplicity.
        groups = np.unique(np.concatenate([load_split(name).select("og_a", "og_b").to_numpy().ravel()
                                           for name in folds.values()]))

        def score(predictions):
            parts = {a: evaluate_loao_fold(p, name, bootstrap_groups=groups, **options)
                     for (a, name), p in zip(folds.items(), predictions, strict=True)}
            result = combine_loao_folds(parts)
            aggregate_loao_bootstrap(result, parts.values(), return_bootstrap=True)
            return result, parts

    else:
        if len(candidate) != 1 or len(reference) != 1:
            raise ValueError("Provide one prediction file per model")
        df = load_split(split)

        def score(predictions):
            result = evaluate_df(df, predictions[0], split_name=split, **options)
            return result, {split: result}

    left, parts = score(candidate)
    right, controls = score(reference)
    # A finite macro score can hide the loss of an entire ancestry or axis.
    complete = np.ones(boot, dtype=bool)
    support = {}
    for key, part in parts.items():
        support[key] = {}
        active = active_axes(part["headline"])
        if active != active_axes(controls[key]["headline"]):
            raise ValueError(f"Model scores have different axis support in {key}")
        for axis in active:
            finite = np.isfinite(part["bootstrap_axes"][axis]) & np.isfinite(controls[key]["bootstrap_axes"][axis])
            complete &= finite
            support[key][axis] = int(finite.sum())

    def interval(values):
        valid = values[np.isfinite(values)]
        return {"draws": len(valid), "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None}

    metrics = {}
    for key in ("sl_score", *AXES):
        a, b = left["headline"][key], right["headline"][key]
        if key == "sl_score":
            delta = np.subtract(left["bootstrap_sl_scores"], right["bootstrap_sl_scores"])
        else:
            delta = np.subtract(left["bootstrap_axes"][key], right["bootstrap_axes"][key])
        metrics[key] = {"candidate": a, "reference": b, "difference": a - b, **interval(delta)}
        if key == "sl_score":
            metrics[key]["complete_support"] = interval(delta[complete])
    return {"split": split, "bootstrap_replicates": boot, "seed": seed, "axis_draws": support,
            "weighting": "distinct_orthogroups" if distinct_groups else "endpoints", "metrics": metrics}


def sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and numpy types to Python natives for strict JSON."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def _sort_key_score(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else -1.0


def _results_dir(split: str) -> Path:
    if split not in RESULT_SPLITS:
        raise ValueError(f"Unknown leaderboard split {split!r}")
    return RESULTS_DIR / "val" if split == "val" else RESULTS_DIR


def save_result(
    name: str,
    metrics: dict[str, Any],
    *,
    family: str = "literature",
    year: str = "",
    paper: str = "",
    notes: str = "",
    track: str = "main",
    uses_text_fm: bool = False,
) -> Path:
    if not name or Path(name).name != name:
        raise ValueError("Result name must be a single filename component")
    split = next((s for s, tracks in RESULT_SPLITS.items()
                  if track in tracks and tracks[track] == metrics.get("split")), None)
    if split is None:
        raise ValueError(f"Invalid result split {metrics.get('split')!r} for track {track!r}")
    directory = _results_dir(split)
    directory.mkdir(parents=True, exist_ok=True)
    if track in ("human", "main"):
        other = "main" if track == "human" else "human"
        if (directory / f"{name}_{other}.json").exists():
            raise ValueError(f"{name} already has a human leaderboard entry via {other}")
    payload = {
        **metrics,
        "name": name,
        "track": track,
        "uses_text_fm": bool(uses_text_fm),
        "family": family,
        "year": year,
        "paper": paper,
        "notes": notes,
    }
    path = directory / f"{name}_{track}.json"
    path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False))
    return path


def load_results(track: str | None = None, *, split: str = "test") -> list[dict[str, Any]]:
    out = []
    for p in sorted(_results_dir(split).glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("track") not in RESULT_SPLITS[split] or d.get("split") != RESULT_SPLITS[split][d["track"]]:
            raise ValueError(f"Incorrect track or split in {p}")
        if track is None or d.get("track") == track:
            out.append(d)
    out.sort(key=lambda d: _sort_key_score(d.get("headline", {}).get("sl_score")), reverse=True)
    return out


def _fmt_axes(block: dict[str, Any]) -> str:
    return str(block.get("n_active_axes") or "n/a")


def _fmt_textfm(row: dict[str, Any]) -> str:
    return "yes" if row.get("uses_text_fm") else "no"


def _fmt_num(v: Any, fmt: str = ".3f") -> str:
    try:
        fv = float(v)
        return format(fv, fmt) if np.isfinite(fv) else "n/a"
    except (TypeError, ValueError):
        return "n/a"


def leaderboard_rows(track: str, *, split: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair each saved entry with the metrics that determine its rank on this track."""
    if track == "human":
        rows = [(r, r["species"]["human"]) for r in load_results(split=split)
                if r["track"] in ("main", "human") and "human" in r.get("species", {})]
        rows.sort(key=lambda item: _sort_key_score(item[1].get("sl_score")), reverse=True)
        return rows
    return [(r, r["headline"]) for r in load_results(track, split=split)]


def format_leaderboard(track: str = "main", *, split: str = "test") -> str:
    rows = leaderboard_rows(track, split=split)
    if not rows:
        return f"No results recorded yet for track `{track}`."

    loao = track == "loao"
    title = "LOAO SL-Score" if loao else "SL-Score"
    axes = "Axes by fold" if loao else "Axes"
    detail = "AFR / EAS / EUR" if loao else "Lift@1%"
    header = (
        f"| # | Model | Family | Year | {title} | Pathway | Polarity | Context | Paralog | {axes} | TextFM | Raw AUROC | {detail} |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|"
    )
    lines = [header]
    for i, (r, hl) in enumerate(rows, 1):
        if loao:
            from sl.ancestry import LOAO_ANCESTRIES

            folds = [r["ancestries"][a] for a in LOAO_ANCESTRIES]
            support = " · ".join(_fmt_axes(fold) for fold in folds)
            values = " / ".join(_fmt_num(fold["sl_score"]) for fold in folds)
        else:
            support = _fmt_axes(hl)
            values = _fmt_num(hl.get("lift_1pct"), ".2f") + "x"
        lines.append(
            f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
            f"| **{_fmt_num(hl['sl_score'])}** | {_fmt_num(hl.get('pathway'))} | {_fmt_num(hl.get('polarity'))} "
            f"| {_fmt_num(hl.get('context'))} | {_fmt_num(hl.get('paralog'))} "
            f"| {support} | {_fmt_textfm(r)} | {_fmt_num(hl.get('auroc'))} | {values} |"
        )
    return "\n".join(lines)
