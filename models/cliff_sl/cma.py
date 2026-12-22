"""Precompiled multi-axis SLB scorer and pure-NumPy (mu/mu_w, lambda)-CMA-ES for symbolic fitting."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import rankdata

from sl.data import HEADLINE_SPECIES, HUMAN_EXPR_MIN_THRESHOLD
from sl.eval import (
    CALIPER_EXPR_TOL,
    CALIPER_FIT_TOL,
    CALIPER_PARA_EXPR_TOL,
    CALIPER_PARA_FIT_TOL,
    CAP_STUDY_SHARE,
    CTX_EXPR_TOL,
    CTX_FIT_TOL,
    MIN_NEG,
    MIN_PARA_SPECIES_COMPS,
    MIN_PARA_SPECIES_OGS,
    MIN_POS,
    QUAD_FIT_BALANCE_TOL,
    caliper_matched_pairs,
)


def _study_weights(items: list[tuple[str, float]], cap_share: float = CAP_STUDY_SHARE) -> dict[str, float]:
    if not items:
        return {}
    srcs = [s for s, _ in items]
    ws = np.array([w for _, w in items], dtype=np.float64)
    ws /= ws.sum()
    if len(ws) >= 3 and cap_share < 1.0:
        for _ in range(5):
            if not (ws > cap_share).any():
                break
            ws = np.minimum(ws, cap_share)
            ws /= ws.sum()
    return dict(zip(srcs, ws.tolist()))


def _extract_quad_indices(
    idx: np.ndarray,
    ga: np.ndarray,
    gb: np.ndarray,
    y: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    fit_balance_tol: float = QUAD_FIT_BALANCE_TOL,
    max_pos: int = 250,
    max_quads: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    empty = np.empty(0, dtype=np.int32)
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return empty, empty, empty, empty
    fin = np.concatenate([fa[np.isfinite(fa)], fb[np.isfinite(fb)]])
    has_fit = len(fin) >= 10 and float(np.std(fin)) > 1e-6
    f_sd = float(np.std(fin)) if has_fit else 1.0
    neg_map = {((a := str(ga[li])), (b := str(gb[li]))) if str(ga[li]) < str(gb[li]) else (str(gb[li]), str(ga[li])): int(idx[li]) for li in neg_idx}
    if len(pos_idx) > max_pos:
        pos_idx = np.sort(np.random.default_rng(seed).choice(pos_idx, size=max_pos, replace=False))
    pos_edges = [(str(ga[li]), str(gb[li]), int(idx[li]), float(fa[li]), float(fb[li])) for li in pos_idx]
    p1, p2, n1, n2 = [], [], [], []
    f_lim = fit_balance_tol * f_sd + 1e-9
    for i, (a, b, gi_ab, f_a, f_b) in enumerate(pos_edges):
        if has_fit and not (math.isfinite(f_a) and math.isfinite(f_b)):
            continue
        for j in range(i + 1, len(pos_edges)):
            c, d, gi_cd, f_c, f_d = pos_edges[j]
            if a in (c, d) or b in (c, d) or (has_fit and not (math.isfinite(f_c) and math.isfinite(f_d))):
                continue
            d_pos = abs(f_a - f_b) + abs(f_c - f_d) if has_fit else 0.0
            for k1, k2, f1, f2, f3, f4 in (
                ((a, d) if a < d else (d, a), (c, b) if c < b else (b, c), f_a, f_d, f_c, f_b),
                ((a, c) if a < c else (c, a), (b, d) if b < d else (d, b), f_a, f_c, f_b, f_d),
            ):
                if (gn1 := neg_map.get(k1)) is None or (gn2 := neg_map.get(k2)) is None:
                    continue
                if has_fit and abs(d_pos - (abs(f1 - f2) + abs(f3 - f4))) > f_lim:
                    continue
                p1.append(gi_ab)
                p2.append(gi_cd)
                n1.append(gn1)
                n2.append(gn2)
                if len(p1) >= max_quads:
                    return np.asarray(p1, np.int32), np.asarray(p2, np.int32), np.asarray(n1, np.int32), np.asarray(n2, np.int32)
    if len(p1) < 30:
        return empty, empty, empty, empty
    return np.asarray(p1, np.int32), np.asarray(p2, np.int32), np.asarray(n1, np.int32), np.asarray(n2, np.int32)


class CompiledSLBEvaluator:
    """Precompiles 4-cycle quartets, caliper pairs, and context-switching rank structures on a split."""

    def __init__(self, df: pl.DataFrame, *, cap_share: float = CAP_STUDY_SHARE) -> None:
        self.cap_share = float(cap_share)
        y_all = df["label"].to_numpy().astype(np.int8)
        gi_all = df["gi_class"].to_numpy().astype(np.int8) if "gi_class" in df.columns else y_all
        sc_all = df["score"].to_numpy().astype(np.float64)
        fa_all, fb_all = df["fit_a"].to_numpy().astype(np.float64), df["fit_b"].to_numpy().astype(np.float64)
        pa_all = df["is_paralog"].to_numpy().astype(bool)
        ex_all = df["expr_min"].to_numpy().astype(np.float64) if "expr_min" in df.columns else np.full(len(df), np.nan)
        ga_all, gb_all = df["gene_a"].to_numpy(), df["gene_b"].to_numpy()
        og_col = "og_a" if "og_a" in df.columns else ("fam_a" if "fam_a" in df.columns else None)
        fam_all = df[og_col].to_numpy() if og_col is not None else None

        by_sp_screens: dict[str, list[dict[str, Any]]] = {}
        para_ogs_by_sp: dict[str, set[object]] = {}
        para_comps_by_sp: dict[str, int] = {}

        for (sp, src, _ctx), grp in df.select(["species", "source", "context"]).with_row_index("idx").group_by(["species", "source", "context"], maintain_order=True):
            idx = grp["idx"].to_numpy().astype(np.int32)
            gi = gi_all[idx]
            m_bin = (gi == 1) | (gi == 0)
            yb = (gi[m_bin] == 1).astype(np.int8)
            pos_b = int(yb.sum())
            if pos_b < MIN_POS or (len(yb) - pos_b) < MIN_NEG:
                continue
            fa, fb, pa, ex, ga, gb = fa_all[idx], fb_all[idx], pa_all[idx], ex_all[idx], ga_all[idx], gb_all[idx]
            fam = fam_all[idx] if fam_all is not None else None
            has_expr = sp == "human" and float(np.isfinite(ex).mean()) > 0.5
            ex_ok = (np.isfinite(ex) & (ex >= HUMAN_EXPR_MIN_THRESHOLD)) if has_expr else np.ones(len(idx), dtype=bool)

            def _ct(fam_s: np.ndarray, fbm_s: np.ndarray, exm_s: np.ndarray, ft: float, et: float, he: bool = has_expr) -> tuple[list[np.ndarray], tuple[float, ...]]:
                covs = [np.minimum(fam_s, fbm_s), np.maximum(fam_s, fbm_s)]
                if he and np.isfinite(exm_s).sum() >= 2 * MIN_POS:
                    return [*covs, exm_s], (ft, ft, et)
                return covs, (ft, ft)

            rec: dict[str, Any] = {"source": str(src)}
            m_path = m_bin & (~pa) & ex_ok
            y_path = (gi[m_path] == 1).astype(np.int8)
            p_pos = int(y_path.sum())
            if p_pos >= MIN_POS and (len(y_path) - p_pos) >= MIN_NEG:
                idx_p = idx[m_path]
                q1, q2, n1, n2 = _extract_quad_indices(idx_p, ga[m_path], gb[m_path], y_path, fa[m_path], fb[m_path], seed=0)
                if len(q1) >= 30:
                    rec["path_quad"], rec["path_pos"] = (q1, q2, n1, n2), p_pos
                else:
                    cp, tp = _ct(fa[m_path], fb[m_path], ex[m_path], CALIPER_FIT_TOL, CALIPER_EXPR_TOL)
                    pi_p, ni_p = caliper_matched_pairs(y_path, cp, tp)
                    if len(pi_p) > 0:
                        rec["path_cal"], rec["path_pos"] = (idx_p[pi_p], idx_p[ni_p]), len(np.unique(pi_p))

            m_pol = ((gi == 1) | (gi == -1)) & ex_ok
            if int((gi[m_pol] == 1).sum()) >= MIN_POS and int((gi[m_pol] == -1).sum()) >= MIN_POS:
                idx_l, y_pol = idx[m_pol], (gi[m_pol] == 1).astype(np.int8)
                cl, tl = _ct(fa[m_pol], fb[m_pol], ex[m_pol], CALIPER_FIT_TOL, CALIPER_EXPR_TOL)
                pi_l, ni_l = caliper_matched_pairs(y_pol, cl, tl)
                if len(pi_l) > 0:
                    rec["pol_cal"], rec["pol_pos"] = (idx_l[pi_l], idx_l[ni_l]), min(len(np.unique(pi_l)), len(np.unique(ni_l)))

            m_para = m_bin & pa & ex_ok
            y_para = (gi[m_para] == 1).astype(np.int8)
            if fam is not None and int(y_para.sum()) >= 1 and int((y_para == 0).sum()) >= 1:
                idx_r = idx[m_para]
                cr, tr = _ct(fa[m_para], fb[m_para], ex[m_para], CALIPER_PARA_FIT_TOL, CALIPER_PARA_EXPR_TOL)
                pi_r, ni_r = caliper_matched_pairs(y_para, cr, tr, group_id=fam[m_para], min_pos=1, min_neg=1, min_comp=1)
                if len(pi_r) > 0:
                    rec["para_cal"] = (idx_r[pi_r], idx_r[ni_r])
                    para_ogs_by_sp.setdefault(str(sp), set()).update(fam[m_para][np.unique(pi_r)].tolist())
                    para_comps_by_sp[str(sp)] = para_comps_by_sp.get(str(sp), 0) + len(pi_r)

            by_sp_screens.setdefault(str(sp), []).append(rec)

        self.sp_eval: dict[str, dict[str, Any]] = {}
        self.para_supported: set[str] = set()
        for sp, s_list in sorted(by_sp_screens.items()):
            if len(para_ogs_by_sp.get(sp, ())) >= MIN_PARA_SPECIES_OGS and para_comps_by_sp.get(sp, 0) >= MIN_PARA_SPECIES_COMPS:
                self.para_supported.add(sp)
            sp_blk: dict[str, Any] = {}
            by_src_p: dict[str, list[dict]] = {}
            for r in s_list:
                if "path_quad" in r or "path_cal" in r:
                    by_src_p.setdefault(r["source"], []).append(r)
            if by_src_p:
                sw = _study_weights([(src, float(np.log2(1.0 + max(r["path_pos"] for r in rl)))) for src, rl in by_src_p.items()], cap_share=self.cap_share)
                q1l, q2l, n1l, n2l, qwl, cpl, cnl, cwl = [], [], [], [], [], [], [], []
                for src, rl in by_src_p.items():
                    w_scr = sw[src] / len(rl)
                    for r in rl:
                        if "path_quad" in r:
                            a1, a2, b1, b2 = r["path_quad"]
                            q1l.append(a1)
                            q2l.append(a2)
                            n1l.append(b1)
                            n2l.append(b2)
                            qwl.append(np.full(len(a1), w_scr / len(a1), dtype=np.float64))
                        else:
                            ap, an = r["path_cal"]
                            cpl.append(ap)
                            cnl.append(an)
                            cwl.append(np.full(len(ap), w_scr / len(ap), dtype=np.float64))
                sp_blk["path_q"] = (np.concatenate(q1l), np.concatenate(q2l), np.concatenate(n1l), np.concatenate(n2l), np.concatenate(qwl)) if q1l else None
                sp_blk["path_c"] = (np.concatenate(cpl), np.concatenate(cnl), np.concatenate(cwl)) if cpl else None

            by_src_pol: dict[str, list[dict]] = {}
            for r in s_list:
                if "pol_cal" in r:
                    by_src_pol.setdefault(r["source"], []).append(r)
            if by_src_pol:
                sw = _study_weights([(src, float(np.log2(1.0 + max(r["pol_pos"] for r in rl)))) for src, rl in by_src_pol.items()], cap_share=self.cap_share)
                pl_i, nl_i, wl_i = [], [], []
                for src, rl in by_src_pol.items():
                    w_scr = sw[src] / len(rl)
                    for r in rl:
                        ap, an = r["pol_cal"]
                        pl_i.append(ap)
                        nl_i.append(an)
                        wl_i.append(np.full(len(ap), w_scr / len(ap), dtype=np.float64))
                sp_blk["pol"] = (np.concatenate(pl_i), np.concatenate(nl_i), np.concatenate(wl_i))

            para_rows = [r["para_cal"] for r in s_list if "para_cal" in r]
            if para_rows:
                total_para_comps = float(sum(len(ap) for ap, _ in para_rows))
                pl_i = [ap for ap, _ in para_rows]
                nl_i = [an for _, an in para_rows]
                wl_i = [np.full(len(ap), 1.0 / total_para_comps, dtype=np.float64) for ap, _ in para_rows]
                sp_blk["para"] = (np.concatenate(pl_i), np.concatenate(nl_i), np.concatenate(wl_i))
            self.sp_eval[sp] = sp_blk

        self.present_hl = [sp for sp in HEADLINE_SPECIES if sp in self.sp_eval] or sorted(self.sp_eval.keys())
        self.hl_para_sps = [sp for sp in self.present_hl if sp in self.para_supported]
        self.ctx_src_map: dict[str, list[dict[str, Any]]] = {}
        self._compile_context(df, gi_all, sc_all, fa_all, fb_all, ex_all)

    def _compile_context(self, df: pl.DataFrame, gi_all: np.ndarray, sc_all: np.ndarray, fa_all: np.ndarray, fb_all: np.ndarray, ex_all: np.ndarray) -> None:
        ctx_all = df["context"].to_numpy()
        multi_src = df.select(["species", "source", "context"]).group_by(["species", "source"]).agg(pl.col("context").n_unique().alias("nc")).filter(pl.col("nc") >= 4).select(["species", "source"])
        if multi_src.height == 0:
            return
        base = df.select(["species", "source", "context", "gene_a", "gene_b"]).with_row_index("idx").join(multi_src, on=["species", "source"], how="semi", maintain_order="left")
        keys = ["species", "source", "gene_a", "gene_b"]
        pair_cnt = base.group_by(keys).agg(pl.col("context").n_unique().alias("n_ctx")).filter(pl.col("n_ctx") >= 4)
        if pair_cnt.height == 0:
            return
        sub = base.join(pair_cnt, on=keys, how="semi", maintain_order="left")

        study_meta: dict[tuple[str, str], dict[str, Any]] = {}
        for (sp, src), sgrp in base.group_by(["species", "source"], maintain_order=True):
            ctxs = sgrp["context"].unique(maintain_order=True).to_list()
            c2i = {c: i for i, c in enumerate(ctxs)}
            pairs = list(zip(sgrp["gene_a"].to_list(), sgrp["gene_b"].to_list()))
            p2i: dict[tuple[str, str], int] = {}
            p_idx = np.empty(len(pairs), dtype=np.int32)
            for k, pair in enumerate(pairs):
                if (pi := p2i.get(pair)) is None:
                    pi = p2i[pair] = len(p2i)
                p_idx[k] = pi
            c_idx = np.fromiter((c2i[c] for c in sgrp["context"].to_list()), dtype=np.int32, count=len(pairs))
            obs_mat = np.zeros((len(p2i), len(ctxs)), dtype=bool)
            obs_mat[p_idx, c_idx] = True
            study_meta[(str(sp), str(src))] = {
                "c2i": c2i, "n_p": len(p2i), "n_c": len(ctxs), "p_idx": p_idx, "c_idx": c_idx,
                "g_idx": sgrp["idx"].to_numpy().astype(np.int32), "obs_mat": obs_mat, "col_patterns": {}, "pairs": [],
            }

        for (sp, src, _ga, _gb), grp in sub.group_by(keys, maintain_order=True):
            idx = grp["idx"].to_numpy().astype(np.int32)
            if sp == "human":
                idx = idx[np.isfinite(ex_all[idx]) & (ex_all[idx] >= HUMAN_EXPR_MIN_THRESHOLD)]
            if len(idx) < 4:
                continue
            gi = gi_all[idx]
            m_bin = (gi == 1) | (gi == 0)
            bi = idx[m_bin]
            yb = (gi_all[bi] == 1).astype(np.int8)
            pos_l, neg_l = np.flatnonzero(yb == 1), np.flatnonzero(yb == 0)
            if len(pos_l) < 1 or len(neg_l) < 1:
                continue
            ok_m = np.ones((len(pos_l), len(neg_l)), dtype=bool)
            if sp == "human":
                eb = ex_all[bi]
                ok_m &= np.abs(eb[pos_l, None] - eb[None, neg_l]) <= CTX_EXPR_TOL
            f1b, f2b = np.minimum(fa_all[bi], fb_all[bi]), np.maximum(fa_all[bi], fb_all[bi])
            df1, df2 = np.abs(f1b[pos_l, None] - f1b[None, neg_l]), np.abs(f2b[pos_l, None] - f2b[None, neg_l])
            ok_m &= (np.isnan(df1) | (df1 <= CTX_FIT_TOL)) & (np.isnan(df2) | (df2 <= CTX_FIT_TOL))
            if (nc := int(ok_m.sum())) == 0:
                continue

            smeta = study_meta[(str(sp), str(src))]
            col_idx = np.fromiter((smeta["c2i"][c] for c in ctx_all[idx]), dtype=np.int32, count=len(idx))
            pat_key = col_idx.tobytes()
            if pat_key not in smeta["col_patterns"]:
                smeta["col_patterns"][pat_key] = (col_idx, np.flatnonzero(np.all(smeta["obs_mat"][:, col_idx], axis=1)).astype(np.int32))

            target, n_i = -sc_all[idx], len(idx)
            has_rho, zero_rho, q_mat, rt_unit = True, False, None, None
            if n_i < 5 or float(np.std(target)) <= 1e-12:
                zero_rho = True
            else:
                cols = [np.ones(n_i, dtype=np.float64)]
                covs = [ex_all[idx]] if sp == "human" else []
                if np.isfinite(f_sum := fa_all[idx] + fb_all[idx]).all():
                    covs.append(f_sum)
                for c in covs:
                    if np.isfinite(c).all() and float(np.std(c)) > 1e-12:
                        cols.append(rankdata(c))
                if n_i - len(cols) < 2:
                    has_rho = False
                else:
                    q_mat, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")
                    rt = rankdata(target)
                    rt_res = rt - q_mat @ (q_mat.T @ rt)
                    if (nt_r := float(np.linalg.norm(rt_res))) > 1e-9:
                        rt_unit = rt_res / nt_r

            mp_i, mn_i = np.nonzero(ok_m)
            bin_loc = np.flatnonzero(m_bin)
            smeta["pairs"].append({
                "idx": idx, "pat_key": pat_key, "m_bin": m_bin,
                "bp": bin_loc[pos_l[mp_i]].astype(np.int32), "bn": bin_loc[neg_l[mn_i]].astype(np.int32),
                "nc": nc, "bw": float(np.sqrt(nc)), "has_rho": has_rho, "zero_rho": zero_rho, "Q": q_mat, "rt_unit": rt_unit,
            })

        for (_sp, src), smeta in study_meta.items():
            if smeta["pairs"]:
                self.ctx_src_map.setdefault(src, []).append(smeta)

    def evaluate(self, pred: np.ndarray, smooth_tau: float = 0.0) -> dict[str, Any]:
        p = np.asarray(pred, dtype=np.float64)
        sp_scores: dict[str, dict[str, float]] = {}

        def _wins(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
            diff = a - b
            if smooth_tau > 0.0:
                return float(np.dot(1.0 / (1.0 + np.exp(-np.clip(diff / smooth_tau, -30.0, 30.0))), w))
            tol = 1e-9 * np.maximum(1.0, np.abs(a) + np.abs(b))
            return float(np.dot(np.where(diff > tol, 1.0, np.where(np.abs(diff) <= tol, 0.5, 0.0)), w))

        for sp, blk in self.sp_eval.items():
            sd: dict[str, float] = {}
            if blk.get("path_q") is not None or blk.get("path_c") is not None:
                pv = 0.0
                if blk.get("path_q") is not None:
                    q1, q2, n1, n2, qw = blk["path_q"]
                    diff = (p[q1] + p[q2]) - (p[n1] + p[n2])
                    if smooth_tau > 0.0:
                        pv += float(np.dot(1.0 / (1.0 + np.exp(-np.clip(diff / (1.414 * smooth_tau), -30.0, 30.0))), qw))
                    else:
                        tol = 1e-9 * np.maximum(1.0, np.abs(p[q1]) + np.abs(p[q2]) + np.abs(p[n1]) + np.abs(p[n2]))
                        pv += float(np.dot(np.where(diff > tol, 1.0, np.where(np.abs(diff) <= tol, 0.5, 0.0)), qw))
                if blk.get("path_c") is not None:
                    cp, cn, cw = blk["path_c"]
                    pv += _wins(p[cp], p[cn], cw)
                sd["pathway"] = pv
            else:
                sd["pathway"] = float("nan")
            for k_out, k_in in (("polarity", "pol"), ("paralog", "para")):
                sd[k_out] = _wins(p[blk[k_in][0]], p[blk[k_in][1]], blk[k_in][2]) if k_in in blk else float("nan")
            sp_scores[sp] = sd

        ctx_val = self._eval_ctx_fast(p, smooth_tau) if self.ctx_src_map else float("nan")
        for sp, sd in sp_scores.items():
            sd["context"] = ctx_val if sp == "human" else float("nan")
            axs = [v for v in (sd["pathway"], sd["polarity"], sd["context"], sd["paralog"]) if math.isfinite(v)]
            sd["sl_score"] = float(np.mean(axs)) if axs else float("nan")

        def _hm(key: str, sps: list[str]) -> float:
            vs = [sp_scores[s][key] for s in sps if math.isfinite(sp_scores[s].get(key, float("nan")))]
            return float(np.mean(vs)) if vs else float("nan")

        hl_path, hl_pol = _hm("pathway", self.present_hl), _hm("polarity", self.present_hl)
        hl_para = _hm("paralog", self.hl_para_sps) if self.hl_para_sps else float("nan")
        hl_axs = [v for v in (hl_path, hl_pol, ctx_val, hl_para) if math.isfinite(v)]
        return {"sl_score": float(np.mean(hl_axs)) if hl_axs else float("nan"), "pathway": hl_path, "polarity": hl_pol, "context": ctx_val, "paralog": hl_para, "species": sp_scores}

    def _eval_ctx_fast(self, p: np.ndarray, smooth_tau: float) -> float:
        src_auc_items: list[tuple[str, float, float]] = []
        src_rho_items: list[tuple[str, float, float]] = []
        for src, smetas in self.ctx_src_map.items():
            aucs_w, auc_ws, rhos_w, rho_ws = [], [], [], []
            for smeta in smetas:
                mat = np.full((smeta["n_p"], smeta["n_c"]), np.nan, dtype=np.float64)
                mat[smeta["p_idx"], smeta["c_idx"]] = p[smeta["g_idx"]]
                pat_cache: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                for pat_key, (col_idx, common_rows) in smeta["col_patterns"].items():
                    if len(common_rows) <= 1:
                        pat_cache[pat_key] = (np.empty((0, len(col_idx))), np.zeros(len(col_idx)), np.ones(len(col_idx), dtype=bool))
                    else:
                        M = mat[common_rows][:, col_idx]
                        c_std = np.std(M, axis=0)
                        pat_cache[pat_key] = (np.sort(M, axis=0), c_std, c_std <= 1e-12)

                for pr in smeta["pairs"]:
                    vals = p[pr["idx"]]
                    M_sorted, c_std, c_const = pat_cache[pr["pat_key"]]
                    m_len = len(M_sorted)
                    if m_len <= 1:
                        pr_ranks = np.full(len(vals), 0.5, dtype=np.float64)
                    else:
                        tol_col = 1e-9 * np.maximum(c_std, 1e-12) + 2e-12 * np.abs(vals)
                        pr_ranks = np.empty(len(vals), dtype=np.float64)
                        for j, vj in enumerate(vals):
                            if c_const[j] and c_std[j] <= 1e-12 * max(1.0, abs(vj)):
                                pr_ranks[j] = 0.5
                            else:
                                col_s, tj = M_sorted[:, j], tol_col[j]
                                lo = int(np.searchsorted(col_s, vj - tj, side="left"))
                                hi = int(np.searchsorted(col_s, vj + tj, side="right"))
                                pr_ranks[j] = (lo + 0.5 * (hi - lo)) / m_len

                    if float(np.std(pr_ranks[pr["m_bin"]])) <= 1e-12:
                        auc = 0.5
                    else:
                        sp_v, sn_v = pr_ranks[pr["bp"]], pr_ranks[pr["bn"]]
                        diff = sp_v - sn_v
                        if smooth_tau > 0.0:
                            auc = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(diff / (0.1 * smooth_tau + 1e-4), -30.0, 30.0)))))
                        else:
                            tol = 1e-9 * np.maximum(1.0, np.abs(sp_v) + np.abs(sn_v))
                            auc = float(((diff > tol).sum() + 0.5 * (np.abs(diff) <= tol).sum()) / pr["nc"])
                    aucs_w.append(auc)
                    auc_ws.append(pr["bw"])

                    if pr["has_rho"]:
                        if pr["zero_rho"] or float(np.std(pr_ranks)) <= 1e-12 or pr["rt_unit"] is None:
                            rho = 0.0
                        else:
                            rp = rankdata(pr_ranks)
                            rp_res = rp - pr["Q"] @ (pr["Q"].T @ rp)
                            rho = float(np.clip(np.dot(rp_res, pr["rt_unit"]) / np_r, -1.0, 1.0)) if (np_r := float(np.linalg.norm(rp_res))) > 1e-9 else 0.0
                        rhos_w.append(rho)
                        rho_ws.append(pr["bw"])

            if aucs_w:
                src_auc_items.append((src, float(np.average(aucs_w, weights=auc_ws)), float(np.log2(1.0 + len(aucs_w)))))
            if rhos_w:
                src_rho_items.append((src, float(np.average(rhos_w, weights=rho_ws)), float(np.log2(1.0 + len(rhos_w)))))

        parts = []
        if src_auc_items:
            sw_a = _study_weights([(s, w) for s, _, w in src_auc_items], cap_share=self.cap_share)
            parts.append(sum(sw_a[s] * v for s, v, _ in src_auc_items))
        if src_rho_items:
            sw_r = _study_weights([(s, w) for s, _, w in src_rho_items], cap_share=self.cap_share)
            parts.append(0.5 + 0.5 * sum(sw_r[s] * v for s, v, _ in src_rho_items))
        return float(np.mean(parts)) if parts else float("nan")


def cma_es(
    loss_fn: Callable[[np.ndarray, int], float],
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    sigma0: float = 0.28,
    max_gens: int = 24,
    popsize: int | None = None,
    seed: int = 42,
    l2_prior: float = 3e-3,
) -> np.ndarray:
    """Canonical (mu/mu_w, lambda)-CMA-ES in logit-bounded physical parameter coordinates."""
    x0_c = np.clip(np.asarray(x0, dtype=np.float64), lo + 1e-5 * (hi - lo), hi - 1e-5 * (hi - lo))
    p0 = (x0_c - lo) / (hi - lo)
    u0 = np.log(p0 / (1.0 - p0))
    n = len(u0)
    lam = popsize or (4 + int(3 * math.log(n)))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
    weights /= weights.sum()
    mueff = 1.0 / float(np.sum(weights**2))

    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    def _to_x(u: np.ndarray) -> np.ndarray:
        return lo + (hi - lo) / (1.0 + np.exp(-np.clip(u, -12.0, 12.0)))

    rng = np.random.default_rng(seed)
    mean, sigma = u0.copy(), float(sigma0)
    pc, ps = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    C, B, D = np.eye(n, dtype=np.float64), np.eye(n, dtype=np.float64), np.ones(n, dtype=np.float64)
    best_x, best_loss = x0_c.copy(), float(loss_fn(x0_c, 0))

    for gen in range(1, max_gens + 1):
        z = rng.standard_normal((lam, n))
        if gen > max_gens - 4:
            z[0] = 0.0
        arz = mean[None, :] + sigma * (z @ (B * D[None, :]).T)
        losses = np.empty(lam, dtype=np.float64)
        for k in range(lam):
            xk = _to_x(arz[k])
            raw_l = float(loss_fn(xk, gen))
            losses[k] = raw_l + l2_prior * float(np.mean((arz[k] - u0) ** 2))
            if raw_l < best_loss:
                best_loss, best_x = raw_l, xk.copy()

        u_sel = arz[np.argsort(losses)[:mu]]
        old_mean = mean
        mean = np.sum(u_sel * weights[:, None], axis=0)
        y_w = (mean - old_mean) / max(sigma, 1e-12)
        inv_sqrt_C = (B * (1.0 / np.maximum(D, 1e-8))[None, :]) @ B.T
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (inv_sqrt_C @ y_w)
        hsig = float(np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) / chi_n < 1.4 + 2.0 / (n + 1.0))
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w
        artmp = (u_sel - old_mean[None, :]) / max(sigma, 1e-12)
        C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) + cmu * (artmp.T @ (weights[:, None] * artmp))
        C = 0.5 * (C + C.T)
        sigma *= math.exp(min(1.0, (cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)))
        ev, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(ev, 1e-10))
        if sigma * float(np.max(D)) < 1e-4:
            break

    xm = _to_x(mean)
    return xm if float(loss_fn(xm, max_gens)) < best_loss else best_x
