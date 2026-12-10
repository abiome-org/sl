"""Shortcut-resistant multi-axis scorer and unified leaderboard formatter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr

from sl.data import HEADLINE_SPECIES, HUMAN_EXPR_MIN_THRESHOLD, REPO_ROOT, load_split

RESULTS_DIR = REPO_ROOT / "results"
MIN_POS = 5
MIN_NEG = 20
# Non-human species carry far fewer annotated paralog SL pairs than human; 15 positives silently
# dropped the Paralog axis for spom, whose largest qualifying screen has 14.
MIN_PARA_POS_NONHUMAN = 10
CAP_STUDY_SHARE = 0.35
AXES = ("pathway", "polarity", "context", "paralog")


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


def _prepare_matched_2d_bins(
    y: np.ndarray,
    s: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    oa: np.ndarray,
    ob: np.ndarray,
    bin_grid: tuple[int, ...] = (10, 6, 4, 3, 2),
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute 2D quantile bins and per-bin sorted state matching `matched_2d_auroc`."""
    valid = np.isfinite(c1) & np.isfinite(c2)
    if valid.sum() < MIN_POS + MIN_POS:
        order, is_pos, starts = _presort_auroc_state(y, s)
        return [(oa[order], ob[order], is_pos, starts)]
    a = c1[valid]
    b = c2[valid]
    yv = y[valid]
    sv = s[valid]
    oav = oa[valid]
    obv = ob[valid]
    tot_pos = int(yv.sum())
    if tot_pos == 0 or tot_pos == len(yv):
        return []

    def qbin(v: np.ndarray, k: int) -> np.ndarray:
        qs = np.unique(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))
        return np.searchsorted(qs, v, side="right")

    grid = tuple(k for k in bin_grid if k <= (4 if tot_pos < 15 else 10)) or (2,)
    best_bins: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
    for k in grid:
        bins = qbin(a, k) * (k + 1) + qbin(b, k)
        cur_bins: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        matched_pos = 0
        for bv in np.unique(bins):
            m = bins == bv
            yb = yv[m]
            p = int(yb.sum())
            q = len(yb) - p
            if p > 0 and q > 0:
                order, is_pos, starts = _presort_auroc_state(yb, sv[m])
                cur_bins.append((oav[m][order], obv[m][order], is_pos, starts))
                matched_pos += p
        if cur_bins:
            best_bins = cur_bins
            if matched_pos >= 0.5 * tot_pos:
                return best_bins
    if best_bins is not None:
        return best_bins
    order, is_pos, starts = _presort_auroc_state(y, s)
    return [(oa[order], ob[order], is_pos, starts)]


def _eval_weighted_matched_bins(
    bins_state: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    mult: np.ndarray,
) -> float:
    """Evaluate weighted stratified 2D-matched AUROC from pre-sorted bin state."""
    num = 0.0
    den = 0.0
    for oa_b, ob_b, is_pos_b, starts_b in bins_state:
        w_b = (mult[oa_b] * mult[ob_b]).astype(np.float64)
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
    k = max(1, int(round(n * frac)))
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
    valid = np.isfinite(c1) & np.isfinite(c2)
    if valid.sum() < MIN_POS + MIN_POS:
        return auroc_rows(y, S)
    a = c1[valid]
    b = c2[valid]
    yv, sv = y[valid], S[:, valid]
    tot_pos = int(yv.sum())
    if tot_pos == 0 or tot_pos == len(yv):
        return np.full(S.shape[0], np.nan)

    def qbin(v: np.ndarray, k: int) -> np.ndarray:
        qs = np.unique(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))
        return np.searchsorted(qs, v, side="right")

    grid = tuple(k for k in bin_grid if k <= (4 if tot_pos < 15 else 10)) or (2,)
    best: np.ndarray | None = None
    for k in grid:
        bins = qbin(a, k) * (k + 1) + qbin(b, k)
        num = np.zeros(S.shape[0])
        den = 0.0
        matched_pos = 0
        for bv in np.unique(bins):
            m = bins == bv
            yb = yv[m]
            p = int(yb.sum())
            q = len(yb) - p
            if p > 0 and q > 0:
                num += auroc_rows(yb, sv[:, m]) * (p * q)
                den += p * q
                matched_pos += p
        if den > 0:
            best = num / den
            if matched_pos >= 0.5 * tot_pos:
                return best
    return best if best is not None else auroc_rows(y, S)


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
        .join(multi_src, on=["species", "source"], how="inner")
    )
    pair_cnt = base.group_by(["species", "source", "gene_a", "gene_b"]).agg(
        pl.col("context").n_unique().alias("n_ctx")
    ).filter(pl.col("n_ctx") >= 4)
    if pair_cnt.height == 0:
        return empty

    sub = base.join(pair_cnt.select(["species", "source", "gene_a", "gene_b"]), on=["species", "source", "gene_a", "gene_b"], how="inner")

    track_og = oa_i is not None and ob_i is not None
    aucs_by_src: dict[str, list[tuple[float, float]]] = {}
    rhos_by_src: dict[str, list[tuple[float, float]]] = {}
    auc_pairs_by_src: dict[str, list[tuple[int, int, float, float]]] = {}
    rho_pairs_by_src: dict[str, list[tuple[int, int, float, float]]] = {}
    diag: dict[str, list[tuple[float, float]]] = {"auc_para": [], "auc_nonpara": [], "rho_para": [], "rho_nonpara": []}
    n_sw = 0
    n_sw_para = 0
    for (sp, src, ga, gb), grp in sub.group_by(["species", "source", "gene_a", "gene_b"]):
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


def evaluate_df(
    df: pl.DataFrame,
    preds: pl.DataFrame | np.ndarray,
    split_name: str = "test",
    boot: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate predictions on any benchmark DataFrame with the 4-axis shortcut-resistant scorer."""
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
            med = float(np.nanmedian(pred_arr)) if np.isfinite(pred_arr).any() else 0.0
            pred_arr = np.nan_to_num(pred_arr, nan=med, posinf=1e6, neginf=-1e6)
    pred_arr = np.nan_to_num(pred_arr, nan=0.0, posinf=1e6, neginf=-1e6)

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

        def _matched(ym: np.ndarray, pm: np.ndarray, fam: np.ndarray, fbm: np.ndarray, exm: np.ndarray) -> float:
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
        else:
            paralog = float("nan")

        rec = {
            "species": sp,
            "source": src,
            "context": ctx,
            "n": int(len(yb)),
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
        uniq_ogs = np.unique(np.concatenate([oga, ogb]))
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
                ym: np.ndarray, pm: np.ndarray, fam: np.ndarray, fbm: np.ndarray, exm: np.ndarray, oam: np.ndarray, obm: np.ndarray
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
        for _ in range(boot):
            keep = rng.integers(0, n_uniq_ogs, size=n_uniq_ogs)
            mult = np.bincount(keep, minlength=n_uniq_ogs)

            sp_rows: dict[str, list[dict[str, Any]]] = {}
            for bs in boot_screens:
                oa_b, ob_b, is_pos_b, starts_b = bs["bin_state"]
                w_b = (mult[oa_b] * mult[ob_b]).astype(np.float64)
                w_pos = float(w_b[is_pos_b].sum())
                w_neg = float(w_b.sum()) - w_pos
                if w_pos < MIN_POS or w_neg < MIN_NEG:
                    continue
                b_auroc = _weighted_auroc_presorted(is_pos_b, starts_b, w_b)

                b_path = float("nan")
                b_path_pos = 0.0
                if bs["path_meta"] is not None:
                    oa_p, ob_p, ip_p = bs["path_meta"]
                    w_p = (mult[oa_p] * mult[ob_p]).astype(np.float64)
                    wp_pos = float(w_p[ip_p].sum())
                    wp_neg = float(w_p.sum()) - wp_pos
                    if wp_pos >= MIN_POS and wp_neg >= MIN_NEG:
                        b_path_pos = wp_pos
                        if bs["path_quads"] is not None:
                            qh, qa, qb, qc, qd = bs["path_quads"]
                            wq = (mult[qa] * mult[qb] * mult[qc] * mult[qd]).astype(np.float64)
                            wqs = float(wq.sum())
                            if wqs > 0.0:
                                b_path = float(np.dot(wq, qh) / wqs)
                        elif bs["path_bins"] is not None:
                            b_path = _eval_weighted_matched_bins(bs["path_bins"], mult)

                b_pol = float("nan")
                b_pol_pos = 0.0
                if bs["pol_meta"] is not None and bs["pol_bins"] is not None:
                    oa_l, ob_l, ip_l = bs["pol_meta"]
                    w_l = (mult[oa_l] * mult[ob_l]).astype(np.float64)
                    wl_sl = float(w_l[ip_l].sum())
                    wl_buf = float(w_l.sum()) - wl_sl
                    if wl_sl >= MIN_POS and wl_buf >= MIN_POS:
                        b_pol_pos = min(wl_sl, wl_buf)
                        b_pol = _eval_weighted_matched_bins(bs["pol_bins"], mult)

                b_para = float("nan")
                b_para_pos = 0.0
                if bs["para_meta"] is not None and bs["para_bins"] is not None:
                    oa_r, ob_r, ip_r, min_pp = bs["para_meta"]
                    w_r = (mult[oa_r] * mult[ob_r]).astype(np.float64)
                    wr_pos = float(w_r[ip_r].sum())
                    wr_neg = float(w_r.sum()) - wr_pos
                    if wr_pos >= min_pp and wr_neg >= MIN_NEG:
                        b_para_pos = wr_pos
                        b_para = _eval_weighted_matched_bins(bs["para_bins"], mult)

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
                wc = (mult[oa_c] * mult[ob_c]).astype(np.float64)
                wcs = float(wc.sum())
                if wcs > 0.0:
                    we = wc * bw_c
                    wes = float(we.sum())
                    if wes > 0.0:
                        b_src_auc.append((float(np.dot(we, auc_c) / wes), float(np.log2(1.0 + wcs))))
            b_src_rho: list[tuple[float, float]] = []
            for oa_c, ob_c, rho_c, bw_c in boot_ctx_rho_pairs.values():
                wc = (mult[oa_c] * mult[ob_c]).astype(np.float64)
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

                def _b_hl(key: str, pkey: str) -> float:
                    vals = [
                        _aggregate_by_study(sp_rows[sp], key, pos_key=pkey)
                        for sp in present_hl
                    ]
                    vals = [v for v in vals if np.isfinite(v)]
                    return float(np.mean(vals)) if vals else float("nan")

                b_axes = [
                    v
                    for v in (
                        _b_hl("pathway", "path_pos"),
                        _b_hl("polarity", "pol_pos"),
                        b_ctx,
                        _b_hl("paralog", "para_pos"),
                    )
                    if np.isfinite(v)
                ]
                if b_axes:
                    boot_sl_scores.append(float(np.mean(b_axes)))

        if boot_aurocs:
            lo, hi = np.quantile(boot_aurocs, [0.025, 0.975])
            out["headline"]["auroc_ci95"] = [float(lo), float(hi)]
        if boot_sl_scores:
            lo, hi = np.quantile(boot_sl_scores, [0.025, 0.975])
            out["headline"]["sl_score_ci95"] = [float(lo), float(hi)]

    return out


def evaluate(
    preds: pl.DataFrame | np.ndarray,
    split: str = "test",
    boot: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate predictions on a named benchmark split."""
    df = load_split(split)
    return evaluate_df(df, preds, split_name=split, boot=boot, seed=seed)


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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "track": track,
        "uses_text_fm": bool(uses_text_fm),
        "family": family,
        "year": year,
        "paper": paper,
        "notes": notes,
        **metrics,
    }
    path = RESULTS_DIR / f"{name}_{track}.json"
    path.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False))
    return path


def load_results(track: str | None = None) -> list[dict[str, Any]]:
    if not RESULTS_DIR.exists():
        return []
    out = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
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


def format_leaderboard(track: str = "main") -> str:
    if track == "human":
        rows = [r for r in load_results("main") if "human" in r.get("species", {})]
        rows.sort(key=lambda d: _sort_key_score(d["species"]["human"].get("sl_score")), reverse=True)
        if not rows:
            return "No human results recorded yet."
        header = (
            "| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|"
        )
        lines = [header]
        for i, r in enumerate(rows, 1):
            h = r["species"]["human"]
            lines.append(
                f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
                f"| **{_fmt_num(h['sl_score'])}** | {_fmt_num(h['pathway'])} | {_fmt_num(h['polarity'])} "
                f"| {_fmt_num(h['context'])} | {_fmt_num(h['paralog'])} "
                f"| {_fmt_axes(h)} | {_fmt_textfm(r)} "
                f"| {_fmt_num(h['auroc'])} | {_fmt_num(h['lift_1pct'], '.2f')}x |"
            )
        return "\n".join(lines)

    rows = load_results(track)
    if not rows:
        return f"No results recorded yet for track `{track}`."

    if track == "loao":
        header = (
            "| # | Model | Family | Year | LOAO SL-Score | Pathway | Polarity | Paralog | Axes | TextFM | Raw AUROC | AFR / EAS / EUR |\n"
            "|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|"
        )
        lines = [header]
        for i, r in enumerate(rows, 1):
            hl = r["headline"]
            anc = r.get("ancestries", {})
            af = _fmt_num(anc.get("AFR", {}).get("sl_score"))
            ea = _fmt_num(anc.get("EAS", {}).get("sl_score"))
            eu = _fmt_num(anc.get("EUR", {}).get("sl_score"))
            lines.append(
                f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
                f"| **{_fmt_num(hl['sl_score'])}** | {_fmt_num(hl.get('pathway'))} | {_fmt_num(hl.get('polarity'))} "
                f"| {_fmt_num(hl.get('paralog'))} | {_fmt_axes(hl)} | {_fmt_textfm(r)} "
                f"| {_fmt_num(hl.get('auroc'))} | {af} / {ea} / {eu} |"
            )
        return "\n".join(lines)

    header = (
        "| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|"
    )
    lines = [header]
    for i, r in enumerate(rows, 1):
        hl = r["headline"]
        lines.append(
            f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
            f"| **{_fmt_num(hl['sl_score'])}** | {_fmt_num(hl.get('pathway'))} | {_fmt_num(hl.get('polarity'))} "
            f"| {_fmt_num(hl.get('context'))} | {_fmt_num(hl.get('paralog'))} "
            f"| {_fmt_axes(hl)} | {_fmt_textfm(r)} "
            f"| {_fmt_num(hl.get('auroc'))} | {_fmt_num(hl.get('lift_1pct'), '.2f')}x |"
        )
    return "\n".join(lines)
