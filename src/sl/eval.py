"""Shortcut-resistant multi-axis scorer and unified leaderboard formatter."""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy

from sl.data import (
    HEADLINE_SPECIES,
    HUMAN_EXPR_MIN_THRESHOLD,
    REPO_ROOT,
    SLB_VERSION,
    load_split,
)

RESULTS_DIR = Path(os.environ.get("SLB_RESULTS_DIR", REPO_ROOT / "results")).expanduser().resolve()
MIN_POS = 5
MIN_NEG = 20
MIN_CALIPER_COMPS = 10
MIN_PARA_SPECIES_OGS = 5
MIN_PARA_SPECIES_COMPS = 25
CALIPER_FIT_TOL = 0.35
CALIPER_EXPR_TOL = 0.75
CALIPER_PARA_FIT_TOL = 0.50
CALIPER_PARA_EXPR_TOL = 1.00
QUAD_FIT_BALANCE_TOL = 0.10
CTX_EXPR_TOL = 0.75
CTX_FIT_TOL = 0.20
CAP_STUDY_SHARE = 0.35
# Orthogroup draws weighted together; caps bootstrap memory whatever the number of draws.
BOOT_BATCH = 64
AXES = ("pathway", "polarity", "context", "paralog")
HEADLINE_TRACKS = ("main", "human", "xspecies", "xmech")
RESULT_SPLITS = {
    "val": {
        "main": "val",
        "human": "human_val",
        "xspecies": "xspecies_target_val",
        "xmech": "xmech_target_val",
    },
    "test": {
        "main": "test",
        "human": "human_test",
        "xspecies": "xspecies_test",
        "xmech": "xmech_test",
    },
}


FINGERPRINT_COLUMNS = ("row_id", "species", "source", "context", "gene_a", "gene_b", "gi_class")


def population_fingerprint(df: pl.DataFrame) -> str:
    """Stable SHA-256 fingerprint of an evaluation split's rows and resolved labels."""
    cols = [c for c in FINGERPRINT_COLUMNS if c in df.columns]
    h = hashlib.sha256()
    h.update(f"slb:{SLB_VERSION}|n={len(df)}|cols={','.join(cols)}|".encode())
    row_hashes = df.select(cols).hash_rows(seed=0).to_numpy()
    h.update(row_hashes.tobytes())
    return h.hexdigest()


_SPLIT_FINGERPRINTS: dict[str, str] = {}


def _expected_split_fingerprint(split_name: str) -> str | None:
    if split_name not in _SPLIT_FINGERPRINTS:
        try:
            # `mechanism` only selects the xmech population; the fingerprint ignores it.
            population = load_split(split_name, columns=[*FINGERPRINT_COLUMNS, "mechanism"])
            _SPLIT_FINGERPRINTS[split_name] = population_fingerprint(population)
        except FileNotFoundError:
            return None
    return _SPLIT_FINGERPRINTS[split_name]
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
    u = scipy.stats.rankdata(S, axis=1)[:, pos_m].sum(axis=1) - pos * (pos + 1) / 2.0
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
    # Not np.dot: on vectors this long OpenBLAS wakes every core for each call, which is far slower.
    if len(starts) == len(w_ord):
        cum_neg_before = np.cumsum(wn) - wn
        return float((wp * cum_neg_before).sum() / (w_pos * w_neg))
    gp = np.add.reduceat(wp, starts)
    gn = np.add.reduceat(wn, starts)
    cum_neg_before = np.cumsum(gn) - gn
    return float((gp * (cum_neg_before + 0.5 * gn)).sum() / (w_pos * w_neg))


def weighted_auroc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """Exact tie-aware frequency-weighted Mann-Whitney AUROC in O(n log n)."""
    w_arr = np.asarray(w, dtype=np.float64)
    m = w_arr > 0
    if not m.any():
        return float("nan")
    order, is_pos, starts = _presort_auroc_state(np.asarray(y)[m], np.asarray(s, dtype=np.float64)[m])
    return _weighted_auroc_presorted(is_pos, starts, w_arr[m][order])


def caliper_matched_pairs(
    y: np.ndarray,
    covs: list[np.ndarray],
    tols: tuple[float, ...],
    *,
    group_id: np.ndarray | None = None,
    min_pos: int = MIN_POS,
    min_neg: int = MIN_POS,
    min_comp: int = MIN_CALIPER_COMPS,
    max_pos: int = 0,
    max_neg: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pos_idx, neg_idx)` pairs within Chebyshev caliper `tols` (in screen SD units).

    When `group_id` is supplied, positives are matched only against negatives sharing the same
    group (e.g., same orthogroup for within-family Paralog divergence). Never falls back to
    unmatched comparisons.
    """
    valid = np.ones(len(y), dtype=bool)
    for c in covs:
        valid &= np.isfinite(c)
    if int(valid.sum()) < min_pos + min_neg:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    vi = np.flatnonzero(valid)
    yv = y[vi]
    pos_l = np.flatnonzero(yv == 1)
    neg_l = np.flatnonzero(yv == 0)
    if len(pos_l) < min_pos or len(neg_l) < min_neg:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if max_pos > 0 and len(pos_l) > max_pos:
        rng = np.random.default_rng(0)
        pos_l = np.sort(rng.choice(pos_l, size=max_pos, replace=False))
    if max_neg > 0 and len(neg_l) > max_neg:
        rng = np.random.default_rng(1)
        neg_l = np.sort(rng.choice(neg_l, size=max_neg, replace=False))

    X = np.column_stack([c[vi] for c in covs]).astype(np.float64)
    sd = np.std(X, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Xs = X / (sd * np.asarray(tols, dtype=np.float64))

    pi_list: list[np.ndarray] = []
    ni_list: list[np.ndarray] = []
    if group_id is not None:
        gv = group_id[vi]
        pos_g = gv[pos_l]
        neg_g = gv[neg_l]
        groups = [
            (pos_l[pos_g == g], neg_l[neg_g == g])
            for g in np.intersect1d(pos_g, neg_g)
        ]
    else:
        groups = [(pos_l, neg_l)]

    for pl_g, nl_g in groups:
        if len(pl_g) == 0 or len(nl_g) == 0:
            continue
        hits = scipy.spatial.cKDTree(Xs[pl_g]).query_ball_tree(scipy.spatial.cKDTree(Xs[nl_g]), r=1.0, p=np.inf)
        for ai, bs in enumerate(hits):
            if bs:
                pi_list.append(np.full(len(bs), vi[pl_g[ai]], dtype=np.int32))
                ni_list.append(vi[nl_g[bs]].astype(np.int32))

    if not pi_list:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    pi = np.concatenate(pi_list)
    ni = np.concatenate(ni_list)
    if len(pi) < min_comp:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return pi, ni


def _score_caliper_pairs(s: np.ndarray, pi: np.ndarray, ni: np.ndarray) -> float:
    """Tie-aware AUROC over caliper-matched `(pos, neg)` comparison pairs."""
    if len(pi) == 0:
        return float("nan")
    sp = s[pi]
    sn = s[ni]
    diff = sp - sn
    tol = 1e-9 * np.maximum(1.0, np.abs(sp) + np.abs(sn))
    wins = float((diff > tol).sum()) + 0.5 * float((np.abs(diff) <= tol).sum())
    return float(wins / len(pi))


def _prepare_caliper_boot_state(
    s: np.ndarray,
    pi: np.ndarray,
    ni: np.ndarray,
    oa: np.ndarray,
    ob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, scipy.sparse.csr_matrix, scipy.sparse.csr_matrix] | None:
    """Build sparse comparison matrices for O(nnz) weighted orthogroup bootstrap AUROC."""
    if len(pi) == 0:
        return None
    u_pos, inv_p = np.unique(pi, return_inverse=True)
    u_neg, inv_n = np.unique(ni, return_inverse=True)
    sp = s[pi]
    sn = s[ni]
    diff = sp - sn
    tol = 1e-9 * np.maximum(1.0, np.abs(sp) + np.abs(sn))
    win = np.where(diff > tol, 1.0, np.where(np.abs(diff) <= tol, 0.5, 0.0))
    shape = (len(u_pos), len(u_neg))
    w_win = scipy.sparse.csr_matrix((win, (inv_p, inv_n)), shape=shape)
    m_all = scipy.sparse.csr_matrix((np.ones(len(pi), dtype=np.float64), (inv_p, inv_n)), shape=shape)
    return oa[u_pos], ob[u_pos], oa[u_neg], ob[u_neg], w_win, m_all


def _eval_caliper_boot(
    state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, scipy.sparse.csr_matrix, scipy.sparse.csr_matrix],
    mult: np.ndarray,
    *,
    within_group: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted caliper AUROC and active matched positive/negative/comparison weights per draw (row of `mult`).

    When `within_group=True` (within-orthogroup Paralog), every comparison `(i, j)` lies inside
    one orthogroup `g`, so weighting by `mult[g]` (linear cluster bootstrap) avoids `mult[g]^4`
    inflation from multiplying endpoint weights across the same cluster.
    """
    poa, pob, noa, nob, w_win, m_all = state
    if within_group:
        wp = mult[:, poa]
        wn = (mult[:, noa] > 0.0).astype(np.float64)
    else:
        wp = mult[:, poa] * mult[:, pob]
        wn = mult[:, noa] * mult[:, nob]
    m_wn = (m_all @ wn.T).T
    den = (wp * m_wn).sum(axis=1)
    num = (wp * (w_win @ wn.T).T).sum(axis=1)
    alive_p = (wp * (m_wn > 0.0)).sum(axis=1)
    alive_n = (wn * ((m_all.T @ wp.T).T > 0.0)).sum(axis=1)
    auc = np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0.0)
    return auc, alive_p, alive_n, den


def _group_pair_counts(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, scipy.sparse.csr_matrix]:
    """Row counts per orthogroup pair, so a draw's total row weight does not have to visit every row."""
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    return ua, ub, scipy.sparse.csr_matrix((np.ones(len(a)), (ia, ib)), shape=(len(ua), len(ub)))


def _total_weight(pair_counts: tuple[np.ndarray, np.ndarray, scipy.sparse.csr_matrix], mult: np.ndarray) -> np.ndarray:
    """Sum of `mult[a] * mult[b]` over the counted rows, per draw (row of `mult`)."""
    ua, ub, counts = pair_counts
    return (mult[:, ua] * (counts @ mult[:, ub].T).T).sum(axis=1)


def _boot_screen(bs: dict[str, Any], mult: np.ndarray, *, auroc: bool) -> dict[str, list[float]]:
    """One screen's metrics, and the weights that aggregate them, per orthogroup draw (row of `mult`).

    Draw weights are whole numbers and comparison outcomes are 0, 0.5 or 1, so these sums are exact in
    float64 and cannot depend on how draws are batched.
    """
    unscored = np.full(len(mult), np.nan)
    draws = dict.fromkeys(
        ("auroc", "pathway", "path_pos", "polarity", "pol_pos", "paralog", "para_comps"), unscored
    )
    draws["pos"], draws["neg"] = (_total_weight(c, mult) for c in bs["bin_counts"])
    if bs["path_quads"] is not None:
        draws["path_pos"], path_neg = (_total_weight(c, mult) for c in bs["path_counts"])
        qh, qa, qb, qc, qd = bs["path_quads"]
        wq = mult[:, qa] * mult[:, qb] * mult[:, qc] * mult[:, qd]
        wqs = wq.sum(axis=1)
        supported = (draws["path_pos"] >= MIN_POS) & (path_neg >= MIN_NEG) & (wqs > 0.0)
        draws["pathway"] = np.divide((wq * qh).sum(axis=1), wqs, out=unscored.copy(), where=supported)
    elif bs["path_caliper"] is not None:
        draws["pathway"], draws["path_pos"], _, _ = _eval_caliper_boot(bs["path_caliper"], mult)
    if bs["pol_caliper"] is not None:
        draws["polarity"], pol_sl, pol_buf, _ = _eval_caliper_boot(bs["pol_caliper"], mult)
        draws["pol_pos"] = np.minimum(pol_sl, pol_buf)
    if bs["para_caliper"] is not None:
        draws["paralog"], _, _, draws["para_comps"] = _eval_caliper_boot(bs["para_caliper"], mult, within_group=True)
    if auroc:
        oa, ob, is_pos, starts = bs["bin_state"]
        draws["auroc"] = np.array([_weighted_auroc_presorted(is_pos, starts, m[oa] * m[ob]) for m in mult])
    return {k: v.tolist() for k, v in draws.items()}


def spearman_rows(S: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Spearman rho of every row of S (G, n) against x (n,); NaN where either side is constant, like scipy."""
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64)
    if S.shape[1] < 2:
        return np.full(S.shape[0], np.nan)
    rs = scipy.stats.rankdata(S, axis=1)
    rx = scipy.stats.rankdata(x)
    rs -= rs.mean(axis=1, keepdims=True)
    rx -= rx.mean()
    den = np.sqrt((rs * rs).sum(axis=1) * float((rx * rx).sum()))
    const = np.all(S == S[:, :1], axis=1) | bool(np.all(x == x[0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (rs @ rx) / den
    rho[const] = np.nan
    return np.clip(rho, -1.0, 1.0)


def fast_auprc(y: np.ndarray, s: np.ndarray) -> float:
    """Tie-aware average precision (matches sklearn; constant scores yield exact prevalence)."""
    y_arr = np.asarray(y) == 1
    pos = int(y_arr.sum())
    n = len(y_arr)
    if pos == 0 or pos == n:
        return float("nan")
    s_arr = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s_arr, kind="mergesort")
    ss = s_arr[order]
    y_ord = y_arr[order].astype(np.float64)
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = ss[1:] != ss[:-1]
    starts = np.flatnonzero(diff)
    gp = np.add.reduceat(y_ord, starts)
    gt = np.diff(np.append(starts, n)).astype(np.float64)
    cum_p = np.cumsum(gp)
    cum_n = np.cumsum(gt)
    return float(np.dot(gp, cum_p / cum_n) / pos)


def lift_at_frac(y: np.ndarray, s: np.ndarray, frac: float = 0.01) -> float:
    """Tie-aware top-fraction lift (constant scores yield exact 1.000)."""
    y_arr = np.asarray(y) == 1
    pos = float(y_arr.sum())
    n = len(y_arr)
    if pos == 0 or n == 0:
        return float("nan")
    k = max(1, round(n * frac))
    s_arr = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s_arr, kind="mergesort")
    ss = s_arr[order]
    y_ord = y_arr[order].astype(np.float64)
    cutoff = ss[k - 1]
    above = ss > cutoff
    eq = ss == cutoff
    n_above = int(above.sum())
    tp_top = float(y_ord[above].sum())
    rem = k - n_above
    if rem > 0:
        n_eq = int(eq.sum())
        tp_top += rem * (float(y_ord[eq].sum()) / max(n_eq, 1))
    return float((tp_top / k) / (pos / n))


def _partial_rank_corr(pred: np.ndarray, target: np.ndarray, covs: list[np.ndarray]) -> float:
    """Partial Spearman correlation between `pred` and `target` controlling for rank-transformed `covs`."""
    n = len(pred)
    if n < 5 or float(np.std(pred)) <= 1e-12 or float(np.std(target)) <= 1e-12:
        return 0.0
    cols = [np.ones(n, dtype=np.float64)]
    for c in covs:
        if np.isfinite(c).all() and float(np.std(c)) > 1e-12:
            cols.append(scipy.stats.rankdata(c))
    # Require at least 2 residual degrees of freedom so partial correlation cannot collapse to +/-1.
    if n - len(cols) < 2:
        return float("nan")
    Z = np.column_stack(cols)
    rp = scipy.stats.rankdata(pred)
    rt = scipy.stats.rankdata(target)
    rp_res = rp - Z @ np.linalg.lstsq(Z, rp, rcond=None)[0]
    rt_res = rt - Z @ np.linalg.lstsq(Z, rt, rcond=None)[0]
    np_r = float(np.linalg.norm(rp_res))
    nt_r = float(np.linalg.norm(rt_res))
    if np_r <= 1e-9 or nt_r <= 1e-9:
        return 0.0
    return float(np.clip(np.dot(rp_res, rt_res) / (np_r * nt_r), -1.0, 1.0))


def _extract_four_cycle_quads(
    ga: np.ndarray,
    gb: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    fa: np.ndarray | None = None,
    fb: np.ndarray | None = None,
    oa: np.ndarray | None = None,
    ob: np.ndarray | None = None,
    fit_balance_tol: float = QUAD_FIT_BALANCE_TOL,
    max_pos: int = 250,
    max_quads: int = 2000,
    seed: int = 0,
) -> tuple[float, int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Extract fitness-balanced 4-cycles and optional orthogroup indices for weighted bootstrap.

    In addition to exact cancellation of additive single-gene effects f(A)+f(B), requiring
    `(|f_A-f_B|+|f_C-f_D|) ≈ (|f_A-f_D|+|f_C-f_B|)` neutralizes non-additive single-gene
    functions such as `max(fit_a, fit_b)`, `min(fit_a, fit_b)`, and `|fit_a - fit_b|`.
    """
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return float("nan"), 0, None

    has_fit = False
    f_sd = 1.0
    if fa is not None and fb is not None:
        fin = np.concatenate([fa[np.isfinite(fa)], fb[np.isfinite(fb)]])
        if len(fin) >= 10:
            sd = float(np.std(fin))
            if sd > 1e-6:
                has_fit = True
                f_sd = sd

    neg_map: dict[tuple[str, str], float] = {}
    for i in neg_idx:
        a, b = str(ga[i]), str(gb[i])
        neg_map[(a, b) if a < b else (b, a)] = float(pred[i])

    rng = np.random.default_rng(seed)
    if len(pos_idx) > max_pos:
        pos_idx = np.sort(rng.choice(pos_idx, size=max_pos, replace=False))
    track_og = oa is not None and ob is not None
    pos_edges = [
        (
            str(ga[i]),
            str(gb[i]),
            float(pred[i]),
            float(fa[i]) if fa is not None else float("nan"),
            float(fb[i]) if fb is not None else float("nan"),
            int(oa[i]) if track_og else 0,
            int(ob[i]) if track_og else 0,
        )
        for i in pos_idx
    ]

    hits = 0.0
    n_quads = 0
    q_hits: list[float] = []
    q_oa: list[int] = []
    q_ob: list[int] = []
    q_oc: list[int] = []
    q_od: list[int] = []
    f_lim = fit_balance_tol * f_sd + 1e-9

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
        a, b, sab, f_a, f_b, o_a, o_b = pos_edges[i]
        ab_fin = math.isfinite(f_a) and math.isfinite(f_b)
        if has_fit and not ab_fin:
            continue
        for j in range(i + 1, len(pos_edges)):
            c, d, scd, f_c, f_d, o_c, o_d = pos_edges[j]
            if a == c or a == d or b == c or b == d:
                continue
            if has_fit and not (math.isfinite(f_c) and math.isfinite(f_d)):
                continue
            d_pos = abs(f_a - f_b) + abs(f_c - f_d) if has_fit else 0.0

            for k1, k2, f1, f2, f3, f4 in (
                ((a, d) if a < d else (d, a), (c, b) if c < b else (b, c), f_a, f_d, f_c, f_b),
                ((a, c) if a < c else (c, a), (b, d) if b < d else (d, b), f_a, f_c, f_b, f_d),
            ):
                v1 = neg_map.get(k1)
                if v1 is None:
                    continue
                v2 = neg_map.get(k2)
                if v2 is None:
                    continue
                if has_fit and abs(d_pos - (abs(f1 - f2) + abs(f3 - f4))) > f_lim:
                    continue
                diff = (sab + scd) - (v1 + v2)
                tol = 1e-9 * max(1.0, abs(sab) + abs(scd) + abs(v1) + abs(v2))
                h = 1.0 if diff > tol else (0.5 if abs(diff) <= tol else 0.0)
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


def _study_pred_matrices(
    base: pl.DataFrame, pred_arr: np.ndarray
) -> dict[tuple[str, str], tuple[dict[str, int], np.ndarray]]:
    """Build dense (n_pairs, n_contexts) prediction matrices per multi-context study."""
    out: dict[tuple[str, str], tuple[dict[str, int], np.ndarray]] = {}
    for (sp, src), sgrp in base.group_by(["species", "source"]):
        ctxs = sgrp["context"].unique(maintain_order=True).to_list()
        c2i = {c: i for i, c in enumerate(ctxs)}
        pairs = list(zip(sgrp["gene_a"].to_list(), sgrp["gene_b"].to_list()))
        p2i: dict[tuple[str, str], int] = {}
        p_idx = np.empty(len(pairs), dtype=np.int32)
        for k, pair in enumerate(pairs):
            pi = p2i.get(pair)
            if pi is None:
                pi = len(p2i)
                p2i[pair] = pi
            p_idx[k] = pi
        c_idx = np.fromiter((c2i[c] for c in sgrp["context"].to_list()), dtype=np.int32, count=len(pairs))
        mat = np.full((len(p2i), len(ctxs)), np.nan, dtype=np.float64)
        mat[p_idx, c_idx] = pred_arr[sgrp["idx"].to_numpy()]
        out[(str(sp), str(src))] = (c2i, mat)
    return out


def _common_set_percentile_ranks(
    mat: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
) -> np.ndarray:
    """Midrank percentile of `vals` within the exact set of pairs assayed across all `col_idx`.

    Because the reference pair set is identical across all compared contexts, any predictor
    of the form `h_c(f(pair))` (context-blind models, screen-wide prevalence shifts, or any
    strictly monotone per-screen recalibration of a context-blind model) produces constant
    ranks across contexts and scores 0.5000 exact on Context.
    """
    sub = mat[:, col_idx]
    M = sub[np.all(np.isfinite(sub), axis=1)]
    if len(M) <= 1:
        return np.full(len(col_idx), 0.5, dtype=np.float64)
    col_std = np.std(M, axis=0)
    const = col_std <= 1e-12 * np.maximum(1.0, np.abs(vals))
    diff = vals[None, :] - M
    tol = 1e-9 * np.maximum(col_std[None, :], 1e-12) + 1e-12 * (np.abs(vals[None, :]) + np.abs(M))
    ranks = (np.sum(diff > tol, axis=0) + 0.5 * np.sum(np.abs(diff) <= tol, axis=0)) / len(M)
    ranks[const] = 0.5
    return ranks


def _eval_context_switching(
    df: pl.DataFrame,
    pred_arr: np.ndarray,
    oa_i: np.ndarray | None = None,
    ob_i: np.ndarray | None = None,
) -> dict[str, Any]:
    """Hold (source, gene_a, gene_b) fixed and rank expressed contexts, conditioning on screen & cell marginals.

    Within each pair, predictions are converted to percentile ranks within the exact set of
    pairs assayed in common across that pair's expressed contexts so context-blind predictors
    and arbitrary monotone screen-wide shifts `h_c(f(pair))` score 0.5000 exact. `sw_auroc`
    restricts comparisons to cell-line pairs matched on `(expr_min, min_fit, max_fit)` and
    `sw_rho` computes partial Spearman controlling for `(expr_min, fit_a + fit_b)` when `n_ctx >= 5`.
    """
    y_all = df["label"].to_numpy().astype(np.int8)
    sc_all = df["score"].to_numpy().astype(np.float64)
    gi_all = df["gi_class"].to_numpy().astype(np.int8) if "gi_class" in df.columns else y_all
    pa_all = df["is_paralog"].to_numpy().astype(bool) if "is_paralog" in df.columns else np.zeros(len(df), dtype=bool)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    ex_all = df["expr_min"].to_numpy().astype(np.float64) if "expr_min" in df.columns else np.full(len(df), np.nan)
    ctx_all = df["context"].to_numpy()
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

    # Skip single-context studies before pair grouping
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
    # Paired draws must sum weights in the same order for both prediction sets.
    pairs = base.group_by(keys, maintain_order=True).agg(
        "idx", pl.col("context").n_unique().alias("n_ctx")
    ).filter(pl.col("n_ctx") >= 4)
    if pairs.height == 0:
        return empty

    study_mats = _study_pred_matrices(base, pred_arr)

    track_og = oa_i is not None and ob_i is not None
    aucs_by_src: dict[str, list[tuple[float, float]]] = {}
    rhos_by_src: dict[str, list[tuple[float, float]]] = {}
    auc_pairs_by_src: dict[str, list[tuple[int, int, float, float]]] = {}
    rho_pairs_by_src: dict[str, list[tuple[int, int, float, float]]] = {}
    diag: dict[str, list[tuple[float, float]]] = {"auc_para": [], "auc_nonpara": [], "rho_para": [], "rho_nonpara": []}
    n_sw = 0
    n_sw_para = 0
    for sp, src, pair_idx in zip(pairs["species"], pairs["source"], pairs["idx"]):
        idx = pair_idx.to_numpy()
        if sp == "human":
            m_ex = np.isfinite(ex_all[idx]) & (ex_all[idx] >= HUMAN_EXPR_MIN_THRESHOLD)
            idx = idx[m_ex]
        if len(idx) < 4:
            continue
        gi = gi_all[idx]
        m_bin = (gi == 1) | (gi == 0)
        bi = idx[m_bin]
        yb = (gi_all[bi] == 1).astype(np.int8)
        pos_l = np.flatnonzero(yb == 1)
        neg_l = np.flatnonzero(yb == 0)
        if len(pos_l) < 1 or len(neg_l) < 1:
            continue

        # Within-pair caliper matching on cell-line expression and single-gene fitness
        ok_m = np.ones((len(pos_l), len(neg_l)), dtype=bool)
        if sp == "human":
            eb = ex_all[bi]
            ok_m &= np.abs(eb[pos_l, None] - eb[None, neg_l]) <= CTX_EXPR_TOL
        f1b = np.minimum(fa_all[bi], fb_all[bi])
        f2b = np.maximum(fa_all[bi], fb_all[bi])
        df1 = np.abs(f1b[pos_l, None] - f1b[None, neg_l])
        df2 = np.abs(f2b[pos_l, None] - f2b[None, neg_l])
        ok_m &= np.isnan(df1) | (df1 <= CTX_FIT_TOL)
        ok_m &= np.isnan(df2) | (df2 <= CTX_FIT_TOL)
        nc = int(ok_m.sum())
        if nc == 0:
            continue

        o0 = int(oa_i[idx[0]]) if track_og else 0
        o1 = int(ob_i[idx[0]]) if track_og else 0
        bw = float(np.sqrt(nc))
        is_para = bool(pa_all[idx[0]])

        c2i, mat = study_mats[(str(sp), str(src))]
        col_idx = np.fromiter((c2i[c] for c in ctx_all[idx]), dtype=np.int32, count=len(idx))
        p = _common_set_percentile_ranks(mat, col_idx, pred_arr[idx])

        pb = p[m_bin]
        if float(np.std(pb)) <= 1e-12:
            auc = 0.5
        else:
            diff = pb[pos_l, None] - pb[None, neg_l]
            tol = 1e-9 * np.maximum(1.0, np.abs(pb[pos_l, None]) + np.abs(pb[None, neg_l]))
            wins = float(((diff > tol) & ok_m).sum()) + 0.5 * float(((np.abs(diff) <= tol) & ok_m).sum())
            auc = float(wins / nc)

        s = sc_all[idx]
        covs = []
        if sp == "human":
            covs.append(ex_all[idx])
        f_sum = fa_all[idx] + fb_all[idx]
        if np.isfinite(f_sum).all():
            covs.append(f_sum)
        rho = _partial_rank_corr(p, -s, covs)

        aucs_by_src.setdefault(src, []).append((auc, bw))
        diag["auc_para" if is_para else "auc_nonpara"].append((auc, bw))
        if track_og:
            auc_pairs_by_src.setdefault(src, []).append((o0, o1, auc, bw))
        if np.isfinite(rho):
            rhos_by_src.setdefault(src, []).append((rho, bw))
            diag["rho_para" if is_para else "rho_nonpara"].append((rho, bw))
            if track_og:
                rho_pairs_by_src.setdefault(src, []).append((o0, o1, rho, bw))
        n_sw += 1
        n_sw_para += int(is_para)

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
    axes_only: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions with the four-axis nuisance-conditioned scorer and orthogroup bootstrap.

    A shared sorted group universe and seed pair draws across models. Returned bootstrap samples
    keep missing replicates as NaN so paired differences retain their draw alignment. `axes_only=True`
    skips what does not enter the SL-Score: per-screen diagnostics are NaN and raw AUROC has no interval.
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
    og_col = "og_a" if "og_a" in df.columns else ("fam_a" if "fam_a" in df.columns else None)
    og_col_b = "og_b" if "og_b" in df.columns else ("fam_b" if "fam_b" in df.columns else None)
    family_all = df[og_col].to_numpy() if og_col is not None else None

    oa_i_all: np.ndarray | None = None
    ob_i_all: np.ndarray | None = None
    n_uniq_ogs = 0
    if boot > 0 and og_col is not None and og_col_b is not None:
        groups = pl.concat([df[og_col], df[og_col_b]]) if bootstrap_groups is None else pl.Series(bootstrap_groups)
        universe = pl.Enum(groups.unique().sort())
        n_uniq_ogs = len(universe.categories)
        oa_i_all, ob_i_all = (df[c].cast(universe).to_physical().to_numpy() for c in (og_col, og_col_b))
        if distinct_groups:
            # The benchmark weights each endpoint. For the distinct-cluster sensitivity analysis, a group
            # already in the comparison is replaced by index n_uniq_ogs, whose multiplicity is always 1.
            ob_i_all = np.where(ob_i_all == oa_i_all, n_uniq_ogs, ob_i_all)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    screens: dict[str, dict[str, Any]] = {}
    by_species: dict[str, list[dict[str, Any]]] = {}
    para_ogs_by_sp: dict[str, set[object]] = {}
    para_comps_by_sp: dict[str, int] = {}
    boot_screens: list[dict[str, Any]] = []

    for (sp, src, ctx), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        gi = gi_all[idx]
        p = pred_arr[idx]
        ep = epi_all[idx]
        fa = fa_all[idx]
        fb = fb_all[idx]
        pa = para_all[idx]
        ex = expr_all[idx]
        ga = ga_all[idx]
        gb = gb_all[idx]
        fam = family_all[idx] if family_all is not None else None
        oa = oa_i_all[idx] if oa_i_all is not None else None
        ob = ob_i_all[idx] if ob_i_all is not None else None

        # Standard SL vs strict neutral mask (gi_class in {0, 1}; ignores buffering -1 and unresolved -2)
        m_bin = (gi == 1) | (gi == 0)
        yb, pb, fab, fbb = (gi[m_bin] == 1).astype(np.int8), p[m_bin], fa[m_bin], fb[m_bin]
        pos_b = int(yb.sum())
        neg_b = len(yb) - pos_b
        if pos_b < MIN_POS or neg_b < MIN_NEG:
            continue

        raw_auroc = mf_auroc = auprc = lift1 = rho = a_auc = float("nan")
        n_anch = 0
        if not axes_only:
            raw_auroc = fast_auroc(yb, pb)
            mf_pi, mf_ni = caliper_matched_pairs(
                yb,
                [np.minimum(fab, fbb), np.maximum(fab, fbb)],
                (CALIPER_FIT_TOL, CALIPER_FIT_TOL),
                max_pos=1000,
                max_neg=3000,
            )
            mf_auroc = _score_caliper_pairs(pb, mf_pi, mf_ni)
            auprc = fast_auprc(yb, pb)
            lift1 = lift_at_frac(yb, pb, 0.01)
            rho = float(scipy.stats.spearmanr(p, -ep).statistic) if float(np.std(p)) > 1e-12 else 0.0
            if not np.isfinite(rho):
                rho = 0.0

        # Expressed-both mask for human screens (strict whenever cell-line expression is mapped)
        has_expr = sp == "human" and float(np.isfinite(ex).mean()) > 0.5
        if has_expr:
            ex_ok = np.isfinite(ex) & (ex >= HUMAN_EXPR_MIN_THRESHOLD)
        else:
            ex_ok = np.ones(len(idx), dtype=bool)

        def _covs_tols(
            fam_s: np.ndarray,
            fbm_s: np.ndarray,
            exm_s: np.ndarray,
            *,
            fit_tol: float,
            expr_tol: float,
            has_expr: bool = has_expr,
        ) -> tuple[list[np.ndarray], tuple[float, ...]]:
            covs = [np.minimum(fam_s, fbm_s), np.maximum(fam_s, fbm_s)]
            if has_expr and np.isfinite(exm_s).sum() >= 2 * MIN_POS:
                covs.append(exm_s)
                return covs, (fit_tol, fit_tol, expr_tol)
            return covs, (fit_tol, fit_tol)

        # Axis 1: Non-Paralog Pathway Epistasis (fitness-balanced 4-cycle swaps; caliper fallback)
        m_path = m_bin & (~pa) & ex_ok
        y_path = (gi[m_path] == 1).astype(np.int8)
        path_pos = int(y_path.sum())
        path_neg = len(y_path) - path_pos
        path_quads = None
        path_caliper = None
        if path_pos >= MIN_POS and path_neg >= MIN_NEG:
            q_acc, n_quads, quads = _extract_four_cycle_quads(
                ga[m_path],
                gb[m_path],
                y_path,
                p[m_path],
                fa=fa[m_path],
                fb=fb[m_path],
                oa=oa[m_path] if oa is not None else None,
                ob=ob[m_path] if ob is not None else None,
                seed=0,
            )
            if not axes_only:
                a_auc, n_anch = _within_anchor_auroc(ga[m_path], gb[m_path], y_path, p[m_path])
            if np.isfinite(q_acc) and n_quads >= 30:
                pathway = q_acc
                path_quads = quads
                if quads is not None and distinct_groups:
                    qh, qa, qb, qc, qd = quads
                    path_quads = (
                        qh, qa, qb,
                        np.where((qc == qa) | (qc == qb), n_uniq_ogs, qc),
                        np.where((qd == qa) | (qd == qb), n_uniq_ogs, qd),
                    )
            else:
                covs_p, tols_p = _covs_tols(
                    fa[m_path], fb[m_path], ex[m_path], fit_tol=CALIPER_FIT_TOL, expr_tol=CALIPER_EXPR_TOL
                )
                pi_p, ni_p = caliper_matched_pairs(y_path, covs_p, tols_p)
                pathway = _score_caliper_pairs(p[m_path], pi_p, ni_p)
                if len(pi_p) > 0:
                    path_pos = len(np.unique(pi_p))
                    if oa is not None and ob is not None:
                        path_caliper = _prepare_caliper_boot_state(p[m_path], pi_p, ni_p, oa[m_path], ob[m_path])
        else:
            q_acc = pathway = float("nan")
            n_quads = 0

        # Axis 2: Epistatic Polarity (SL gi_class==1 vs Positive Buffering gi_class==-1, caliper-matched)
        m_pol = ((gi == 1) | (gi == -1)) & ex_ok
        pol_sl = int((gi[m_pol] == 1).sum())
        pol_buf = int((gi[m_pol] == -1).sum())
        pol_caliper = None
        pol_pos = 0
        pol_comps = 0
        if pol_sl >= MIN_POS and pol_buf >= MIN_POS:
            y_pol = (gi[m_pol] == 1).astype(np.int8)
            covs_l, tols_l = _covs_tols(
                fa[m_pol], fb[m_pol], ex[m_pol], fit_tol=CALIPER_FIT_TOL, expr_tol=CALIPER_EXPR_TOL
            )
            pi_l, ni_l = caliper_matched_pairs(y_pol, covs_l, tols_l)
            polarity = _score_caliper_pairs(p[m_pol], pi_l, ni_l)
            pol_comps = len(pi_l)
            if pol_comps > 0:
                pol_pos = min(len(np.unique(pi_l)), len(np.unique(ni_l)))
                if oa is not None and ob is not None:
                    pol_caliper = _prepare_caliper_boot_state(p[m_pol], pi_l, ni_l, oa[m_pol], ob[m_pol])
        else:
            polarity = float("nan")

        # Axis 4: Within-Orthogroup Paralog Divergence (same orthogroup + caliper-matched)
        m_para = m_bin & pa & ex_ok
        y_para = (gi[m_para] == 1).astype(np.int8)
        para_caliper = None
        para_pos = 0
        para_comps = 0
        if fam is not None and int(y_para.sum()) >= 1 and int((y_para == 0).sum()) >= 1:
            covs_r, tols_r = _covs_tols(
                fa[m_para], fb[m_para], ex[m_para], fit_tol=CALIPER_PARA_FIT_TOL, expr_tol=CALIPER_PARA_EXPR_TOL
            )
            pi_r, ni_r = caliper_matched_pairs(
                y_para, covs_r, tols_r, group_id=fam[m_para], min_pos=1, min_neg=1, min_comp=1
            )
            paralog = _score_caliper_pairs(p[m_para], pi_r, ni_r)
            para_comps = len(pi_r)
            if para_comps > 0:
                para_pos = len(np.unique(pi_r))
                para_ogs_by_sp.setdefault(sp, set()).update(fam[m_para][np.unique(pi_r)].tolist())
                para_comps_by_sp[sp] = para_comps_by_sp.get(sp, 0) + para_comps
                if oa is not None and ob is not None:
                    para_caliper = _prepare_caliper_boot_state(p[m_para], pi_r, ni_r, oa[m_para], ob[m_para])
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
            "pol_pos": pol_pos,
            "pol_comps": pol_comps,
            "paralog": paralog,
            "para_pos": para_pos,
            "para_comps": para_comps,
            "auroc": raw_auroc,
            "mf_auroc": mf_auroc,
            "auprc": auprc,
            "lift_1pct": lift1,
            "spearman": rho,
        }
        screens[f"{sp}:{src}:{ctx}"] = rec
        by_species.setdefault(sp, []).append(rec)

        if boot > 0 and oa is not None and ob is not None:
            order_b, is_pos_b, starts_b = _presort_auroc_state(yb, pb)
            boot_screens.append({
                "species": sp,
                "source": src,
                "bin_state": (oa[m_bin][order_b], ob[m_bin][order_b], is_pos_b, starts_b),
                "bin_counts": [_group_pair_counts(oa[m], ob[m]) for m in (gi == 1, gi == 0)],
                "path_quads": path_quads,
                "path_counts": [_group_pair_counts(oa[m], ob[m]) for m in (m_path & (gi == 1), m_path & (gi == 0))],
                "path_caliper": path_caliper,
                "pol_caliper": pol_caliper,
                "para_caliper": para_caliper,
            })

    # Axis 3: Context Switching across multi-line studies
    ctx_stats_full = _eval_context_switching(df, pred_arr, oa_i=oa_i_all, ob_i=ob_i_all)
    boot_ctx_auc_pairs = ctx_stats_full.pop("_boot_auc_pairs", {})
    boot_ctx_rho_pairs = ctx_stats_full.pop("_boot_rho_pairs", {})
    ctx_stats = ctx_stats_full

    species_summary: dict[str, dict[str, Any]] = {}
    para_supported_species: set[str] = set()
    for sp, s_list in sorted(by_species.items()):
        sp_path = _aggregate_by_study(s_list, "pathway", pos_key="path_pos")
        sp_pol = _aggregate_by_study(s_list, "polarity", pos_key="pol_pos")
        # Weight paralog screens by matched comparison count so tiny screens do not get inflated share.
        sp_para = _weighted_avg([(r["paralog"], float(r.get("para_comps", 0))) for r in s_list])
        sp_para_ogs = len(para_ogs_by_sp.get(sp, ()))
        sp_para_comps = para_comps_by_sp.get(sp, 0)
        if np.isfinite(sp_para) and sp_para_ogs >= MIN_PARA_SPECIES_OGS and sp_para_comps >= MIN_PARA_SPECIES_COMPS:
            para_supported_species.add(sp)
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
            "para_orthogroups": sp_para_ogs,
            "para_comparisons": sp_para_comps,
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

    # Headline species: use HEADLINE_SPECIES when present, else all evaluated species
    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    if not present_hl:
        present_hl = sorted(species_summary.keys())

    def _hl_mean(key: str, species_subset: list[str] | None = None) -> float:
        sps = present_hl if species_subset is None else species_subset
        vals = [species_summary[sp][key] for sp in sps if np.isfinite(species_summary[sp].get(key, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    hl_para_sps = [sp for sp in present_hl if sp in para_supported_species]
    hl_path = _hl_mean("pathway")
    hl_pol = _hl_mean("polarity")
    hl_ctx = ctx_stats["context"]
    hl_para = _hl_mean("paralog", hl_para_sps) if hl_para_sps else float("nan")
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
        "benchmark_version": SLB_VERSION,
        "population_sha256": population_fingerprint(df),
        "split": split_name,
        "headline": headline,
        "species": species_summary,
        "context_switching": ctx_stats,
        "n_screens": len(screens),
        "screens": screens,
    }

    if boot > 0 and return_bootstrap and not present_hl:
        out["bootstrap_sl_scores"] = [float("nan")] * boot
        out["bootstrap_axes"] = {k: [float("nan")] * boot for k in AXES}

    if boot > 0 and present_hl and oa_i_all is not None and ob_i_all is not None and n_uniq_ogs > 0:
        rng = np.random.default_rng(seed)
        hl_boot_screens = [bs for bs in boot_screens if bs["species"] in present_hl]
        boot_aurocs: list[float] = []
        boot_sl_scores: list[float] = []
        axis_draws = {key: np.full(boot, np.nan) for key in AXES}
        paired_sl_scores = np.full(boot, np.nan)

        for draw in range(boot):
            at = draw % BOOT_BATCH
            if at == 0:
                # The extra last column is the always-once group of `distinct_groups`.
                mults = np.ones((min(BOOT_BATCH, boot - draw), n_uniq_ogs + 1))
                for m in mults:
                    keep = rng.integers(0, n_uniq_ogs, size=n_uniq_ogs)
                    m[:-1] = np.bincount(keep, minlength=n_uniq_ogs)
                screen_draws = [_boot_screen(bs, mults, auroc=not axes_only) for bs in hl_boot_screens]
            mult = mults[at]

            sp_rows: dict[str, list[dict[str, Any]]] = {}
            for bs, draws in zip(hl_boot_screens, screen_draws):
                if draws["pos"][at] < MIN_POS or draws["neg"][at] < MIN_NEG:
                    continue
                row = {k: v[at] for k, v in draws.items()}
                sp_rows.setdefault(bs["species"], []).append({"source": bs["source"], **row})

            # Axis 3: Weighted context switching
            b_src_auc: list[tuple[float, float]] = []
            for oa_c, ob_c, auc_c, bw_c in boot_ctx_auc_pairs.values():
                wc = mult[oa_c] * mult[ob_c]
                wcs = float(wc.sum())
                if wcs > 0.0:
                    we = wc * bw_c
                    wes = float(we.sum())
                    if wes > 0.0:
                        b_src_auc.append((float(np.dot(we, auc_c) / wes), float(np.log2(1.0 + wcs))))
            b_src_rho: list[tuple[float, float]] = []
            for oa_c, ob_c, rho_c, bw_c in boot_ctx_rho_pairs.values():
                wc = mult[oa_c] * mult[ob_c]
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

                def _b_hl(key: str, pkey: str, sps: list[str] = present_hl, sp_rows=sp_rows) -> float:
                    vals = [
                        _aggregate_by_study(sp_rows[sp], key, pos_key=pkey)
                        for sp in sps
                        if sp in sp_rows
                    ]
                    vals = [v for v in vals if np.isfinite(v)]
                    return float(np.mean(vals)) if vals else float("nan")

                def _b_hl_para(sps: list[str] = hl_para_sps, sp_rows=sp_rows) -> float:
                    vals = [
                        _weighted_avg([(r["paralog"], r["para_comps"]) for r in sp_rows[sp]])
                        for sp in sps
                        if sp in sp_rows
                    ]
                    vals = [v for v in vals if np.isfinite(v)]
                    return float(np.mean(vals)) if vals else float("nan")

                values = (
                    _b_hl("pathway", "path_pos"),
                    _b_hl("polarity", "pol_pos"),
                    b_ctx,
                    _b_hl_para() if hl_para_sps else float("nan"),
                )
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
    """Compare fixed predictions using paired orthogroup draws, preserving missing axes."""
    if boot < 1:
        raise ValueError("Paired inference needs at least one bootstrap draw")
    if len(candidate) != 1 or len(reference) != 1:
        raise ValueError("Provide one prediction file per model")
    options = {"boot": boot, "seed": seed, "return_bootstrap": True, "distinct_groups": distinct_groups,
               "axes_only": True}
    df = load_split(split)

    def score(predictions):
        result = evaluate_df(df, predictions[0], split_name=split, **options)
        return result, {split: result}

    left, parts = score(candidate)
    right, controls = score(reference)
    # A finite macro score can hide the loss of an entire axis.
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
    skipped = 0
    for p in sorted(_results_dir(split).glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("track") not in RESULT_SPLITS[split] or d.get("split") != RESULT_SPLITS[split][d["track"]]:
            raise ValueError(f"Incorrect track or split in {p}")
        if track is not None and d.get("track") != track:
            continue
        if d.get("benchmark_version") != SLB_VERSION:
            skipped += 1
            continue
        expected_sha = _expected_split_fingerprint(d["split"])
        if expected_sha is not None and d.get("population_sha256") != expected_sha:
            raise ValueError(
                f"Population fingerprint mismatch in {p}: expected {expected_sha[:12]}, got {str(d.get('population_sha256'))[:12]}"
            )
        out.append(d)
    if skipped:
        warnings.warn(
            f"Skipped {skipped} saved result file(s) from an older SLB version (current: {SLB_VERSION}).",
            stacklevel=2,
        )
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

    header = (
        "| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|"
    )
    lines = [header]
    for i, (r, hl) in enumerate(rows, 1):
        lines.append(
            f"| {i} | `{r['name']}` | {r.get('family', '')} | {r.get('year', '')} "
            f"| **{_fmt_num(hl['sl_score'])}** | {_fmt_num(hl.get('pathway'))} | {_fmt_num(hl.get('polarity'))} "
            f"| {_fmt_num(hl.get('context'))} | {_fmt_num(hl.get('paralog'))} "
            f"| {_fmt_axes(hl)} | {_fmt_textfm(r)} | {_fmt_num(hl.get('auroc'))} | {_fmt_num(hl.get('lift_1pct'), '.2f')}x |"
        )
    return "\n".join(lines)
