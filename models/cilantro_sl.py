#!/usr/bin/env python3
"""CILANTRO-SL (Hua, Haber & Sun, bioRxiv Feb 2026) — Graph-Free Two-Stage Viability-Aware SL Predictor.

Faithful to CILANTRO-SL (bioRxiv Feb 2026, human-only, strictly zero biological graphs):
  - Zero PPI, STRING, GO, protein complexes, or curated paralog edges.
  - Inputs: Geneformer v2 (316M single-cell FM), Replogle K562 & RPE1 single-gene Perturb-seq
    KO delta profiles + directional transcriptional compensation `X[A,B]`, DepMap 26Q1 Chronos
    viability profiles + co-essentiality, GTEx expression, and cell-line bulk RNA-seq/multi-omics
    (`HumanCellContext`).
  - Stage 1 (Viability-Aware Single-Gene KO Pretraining): Strictly on train-orthogroup human genes,
    pretrains the shared gene encoder to predict single-gene Chronos dependency profiles and
    Replogle perturbation response magnitudes before seeing any pair labels.
  - Stage 2 (Pairwise SL + Signed Epistasis + Mondrian Split-Conformal Calibration): Fine-tunes
    a strictly symmetric residual MLP + low-rank bilinear pair head with BCE + signed `-epistasis`
    Huber loss, then applies rank-preserving split-conformal calibration on validation negatives.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import run_standard_tracks, sample_signed_training_pairs
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_human_cell_context,
    load_perturb_matrices,
)

torch.set_num_threads(8)


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _load_replogle(entry: dict, g2i: dict[str, int], n_all: int) -> dict:
    obs, var, X = entry["obs"], entry["var"], entry["X"]
    m_expr = (pl.col("pert_type") == "gene") & pl.col("gene_a").is_not_null()
    if "gene_b" in obs.columns:
        m_expr = m_expr & pl.col("gene_b").is_null()
    vrows = np.flatnonzero(obs.select(m_expr).to_series().to_numpy())
    ga = obs["gene_a"].to_list()
    rows, gs = [], []
    for r in vrows:
        g = ga[int(r)]
        if g in g2i:
            rows.append(int(r))
            gs.append(g)
    x_sub = np.clip(np.nan_to_num(np.asarray(X[np.asarray(rows, dtype=np.int64)], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -15.0, 15.0)
    uniq_g = sorted(set(gs))
    pmap = {g: i for i, g in enumerate(uniq_g)}
    grp = np.array([pmap[g] for g in gs], dtype=np.int32)
    m_pert = np.zeros((len(uniq_g), x_sub.shape[1]), dtype=np.float32)
    cnt = np.bincount(grp, minlength=len(uniq_g)).astype(np.float32)
    np.add.at(m_pert, grp, x_sub)
    m_pert /= np.maximum(cnt[:, None], 1.0)

    vgenes = var["gene"].to_list()
    vc, vcg = [], []
    seen_c: set[str] = set()
    for ci, vg in enumerate(vgenes):
        if vg in g2i and vg not in seen_c:
            seen_c.add(vg)
            vc.append(ci)
            vcg.append(vg)
    m_clean = m_pert[:, np.asarray(vc, dtype=np.int64)]
    u_raw, _ = _unit_rows(m_clean)
    p_norm = np.linalg.norm(m_clean, axis=1).astype(np.float32)

    p_gidx = np.array([g2i[g] for g in uniq_g], dtype=np.int32)
    r_gidx = np.array([g2i[g] for g in vcg], dtype=np.int32)
    u_full = np.zeros((n_all, m_clean.shape[1]), dtype=np.float32)
    u_full[p_gidx] = u_raw
    cov_p = np.zeros(n_all, dtype=bool)
    cov_p[p_gidx] = True
    pert_row = np.full(n_all, -1, dtype=np.int32)
    pert_row[p_gidx] = np.arange(len(uniq_g), dtype=np.int32)
    read_col = np.full(n_all, -1, dtype=np.int32)
    read_col[r_gidx] = np.arange(len(vcg), dtype=np.int32)
    norm_full = np.zeros(n_all, dtype=np.float32)
    norm_full[p_gidx] = p_norm
    return {
        "m_clean": m_clean, "p_gidx": p_gidx, "u_full": u_full, "cov_p": cov_p,
        "pert_row": pert_row, "read_col": read_col, "norm": norm_full,
    }


class CilantroStore:
    def __init__(self) -> None:
        emb_genes, raw_embs = load_gene_embeddings("human", ["geneformer_v2", "expr_gtex"])
        pm = load_perturb_matrices(["replogle2022_k562_gwps", "replogle2022_rpe1", "depmap_26q1"])
        univ: set[str] = set(emb_genes)
        for k in ("replogle2022_k562_gwps", "replogle2022_rpe1", "depmap_26q1"):
            e = pm.get(k)
            if e is None:
                continue
            if e["obs"] is not None and "gene_a" in e["obs"].columns:
                univ.update(g for g in e["obs"]["gene_a"].to_list() if g)
            if e["var"] is not None and "gene" in e["var"].columns:
                univ.update(g for g in e["var"]["gene"].to_list() if g)
        self.genes = sorted(univ)
        self.g2i = {g: i for i, g in enumerate(self.genes)}
        n = len(self.genes)

        e_g2i = {g: i for i, g in enumerate(emb_genes)}
        er = np.array([e_g2i.get(g, -1) for g in self.genes], dtype=np.int32)
        ok = er >= 0
        gf = np.zeros((n, raw_embs["geneformer_v2"].shape[1]), dtype=np.float32)
        gf[ok] = raw_embs["geneformer_v2"][er[ok]]
        self.gf, self.has_gf = _unit_rows(gf)

        gx = np.zeros((n, raw_embs["expr_gtex"].shape[1]), dtype=np.float32)
        gx[ok] = raw_embs["expr_gtex"][er[ok]]
        self.gx, self.has_gx = _unit_rows(gx)

        self.k562 = _load_replogle(pm["replogle2022_k562_gwps"], self.g2i, n)
        self.rpe1 = _load_replogle(pm["replogle2022_rpe1"], self.g2i, n)

        # DepMap 26Q1 gene x cell_line Chronos viability matrix
        dm_e = pm["depmap_26q1"]
        X_dm = np.asarray(dm_e["X"], dtype=np.float32)
        vg = dm_e["var"]["gene"].to_list()
        M_dm = X_dm.T.copy() if X_dm.shape[1] == len(vg) else X_dm.copy()
        M_dm[~np.isfinite(M_dm)] = np.nan
        n_lines = M_dm.shape[1]
        self.dm_imp = np.zeros((n, n_lines), dtype=np.float32)
        self.dm_u_pear = np.zeros((n, n_lines), dtype=np.float32)
        self.dm_stats = np.zeros((n, 3), dtype=np.float32)
        self.has_dm = np.zeros(n, dtype=bool)
        seen_dm: set[int] = set()
        for r_i, g in enumerate(vg):
            gi = self.g2i.get(g)
            if gi is None or gi in seen_dm:
                continue
            row = M_dm[r_i]
            if np.isfinite(row).sum() >= 10:
                seen_dm.add(gi)
                mu = float(np.nanmean(row))
                sd = float(np.nanstd(row))
                mn = float(np.nanmin(row))
                imp = np.where(np.isfinite(row), row, mu).astype(np.float32)
                self.dm_imp[gi] = imp
                self.dm_stats[gi] = (mu, sd, mn)
                rc = imp - imp.mean()
                rn = float(np.linalg.norm(rc))
                if rn > 1e-6:
                    self.dm_u_pear[gi] = rc / rn
                self.has_dm[gi] = True


def _fit_leakfree_svd(mat: np.ndarray, has: np.ndarray, fit_mask: np.ndarray, dim: int, seed: int) -> np.ndarray:
    valid = fit_mask & has
    if valid.sum() < 16 or mat.shape[1] < 2:
        return np.zeros((mat.shape[0], dim), dtype=np.float32)
    k = min(dim, int(valid.sum()) - 1, mat.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, n_iter=3, random_state=seed).fit(mat[valid])
    out = np.zeros((mat.shape[0], dim), dtype=np.float32)
    out[has, :k] = svd.transform(mat[has]).astype(np.float32)
    sd = np.maximum(out[valid].std(axis=0, keepdims=True), 1e-5)
    return np.clip((out / sd) * has[:, None], -6.0, 6.0).astype(np.float32)


class CilantroNet(nn.Module):
    """Two-stage viability-aware single-gene KO encoder + symmetric pair SL/epistasis head."""

    def __init__(self, d_gene: int = 236, d_viab: int = 20, d_pair: int = 22, d_ctx: int = 38) -> None:
        super().__init__()
        self.gene_enc = nn.Sequential(
            nn.LayerNorm(d_gene),
            nn.Linear(d_gene, 192),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        # Stage-1 viability-aware single-gene KO head (DepMap viability summary/PCs + Replogle KO magnitude)
        self.viab_head = nn.Linear(128, d_viab)
        self.ctx_film = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 256))
        self.bilin_p = nn.Linear(128, 16 * 12, bias=False)
        self.bilin_q = nn.Linear(128, 16 * 12, bias=False)

        in_d = 3 * 128 + 16 + d_pair + d_ctx
        self.pair_head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(224, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.gene_enc(x)

    def forward_pair(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor, cf: torch.Tensor) -> torch.Tensor:
        za = self.encode(xa)
        zb = self.encode(xb)
        sc, sh = self.ctx_film(cf).chunk(2, dim=-1)
        g = 1.0 + 0.25 * torch.tanh(sc)
        za = za * g + 0.25 * sh
        zb = zb * g + 0.25 * sh

        bsz = za.shape[0]
        pa = self.bilin_p(za).view(bsz, 16, 12)
        qa = self.bilin_q(za).view(bsz, 16, 12)
        pb = self.bilin_p(zb).view(bsz, 16, 12)
        qb = self.bilin_q(zb).view(bsz, 16, 12)
        bil = (0.5 / np.sqrt(12.0)) * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1))

        sym = torch.cat([0.5 * (za + zb), torch.abs(za - zb), za * zb, bil, pf, cf], dim=-1)
        return self.pair_head(sym)


def _pair_scalars(store: CilantroStore, dm_u_gls: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    n = len(ia)
    out = np.zeros((n, 22), dtype=np.float32)
    if n == 0:
        return out
    both_gf = (store.has_gf[ia] & store.has_gf[ib]).astype(np.float32)
    cos_gf = both_gf * (store.gf[ia] * store.gf[ib]).sum(axis=1)
    both_gx = (store.has_gx[ia] & store.has_gx[ib]).astype(np.float32)
    cos_gx = both_gx * (store.gx[ia] * store.gx[ib]).sum(axis=1)
    both_dm = (store.has_dm[ia] & store.has_dm[ib]).astype(np.float32)
    pear_dm = both_dm * (store.dm_u_pear[ia] * store.dm_u_pear[ib]).sum(axis=1)
    gls_dm = both_dm * (dm_u_gls[ia] * dm_u_gls[ib]).sum(axis=1)

    def _rep_feats(rep: dict) -> list[np.ndarray]:
        bp = (rep["cov_p"][ia] & rep["cov_p"][ib]).astype(np.float32)
        cos_r = bp * (rep["u_full"][ia] * rep["u_full"][ib]).sum(axis=1)
        ra, cb = rep["pert_row"][ia], rep["read_col"][ib]
        rb, ca = rep["pert_row"][ib], rep["read_col"][ia]
        mab = (ra >= 0) & (cb >= 0)
        mba = (rb >= 0) & (ca >= 0)
        dm = rep["m_clean"]
        vab = np.where(mab, dm[np.maximum(ra, 0), np.maximum(cb, 0)], 0.0)
        vba = np.where(mba, dm[np.maximum(rb, 0), np.maximum(ca, 0)], 0.0)
        den = np.maximum(mab.astype(np.float32) + mba.astype(np.float32), 1.0)
        c_mean = (vab + vba) / den
        c_abs = (np.abs(vab) + np.abs(vba)) / den
        c_max = np.where(mab | mba, np.maximum(np.where(mab, vab, -1e9), np.where(mba, vba, -1e9)), 0.0)
        return [bp, cos_r, (mab | mba).astype(np.float32), c_mean, c_max, c_abs]

    rk = _rep_feats(store.k562)
    rr = _rep_feats(store.rpe1)
    out = np.column_stack([
        both_gf, cos_gf, both_gx, cos_gx, both_dm, pear_dm, gls_dm,
        np.maximum(gls_dm, 0.0) ** 2, gls_dm * cos_gx, gls_dm * cos_gf,
        *rk, *rr,
    ]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)


def _fit_predict_cilantro(
    store: CilantroStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    fit_mask = np.array([g in tr_genes for g in store.genes], dtype=bool)
    h_ctx = load_human_cell_context(tr_genes if len(tr_genes) >= 32 else None)

    # Leak-free SVDs strictly on train-orthogroup genes
    gf64 = _fit_leakfree_svd(store.gf, store.has_gf, fit_mask, 64, seed)
    gx32 = _fit_leakfree_svd(store.gx, store.has_gx, fit_mask, 32, seed + 1)
    k48 = _fit_leakfree_svd(store.k562["u_full"], store.k562["cov_p"], fit_mask, 48, seed + 2)
    r40 = _fit_leakfree_svd(store.rpe1["u_full"], store.rpe1["cov_p"], fit_mask, 40, seed + 3)

    fit_dm = fit_mask & store.has_dm
    line_mu = store.dm_imp[fit_dm].mean(axis=0, keepdims=True) if fit_dm.sum() > 8 else np.zeros((1, store.dm_imp.shape[1]), dtype=np.float32)
    dm_deb = store.dm_imp - line_mu
    dm_deb -= dm_deb.mean(axis=1, keepdims=True)
    dm_u_gls, _ = _unit_rows(dm_deb)
    dm_u_gls[~store.has_dm] = 0.0
    dm44 = _fit_leakfree_svd(dm_u_gls, store.has_dm, fit_mask, 44, seed + 4)

    st_mu = store.dm_stats[fit_dm].mean(axis=0, keepdims=True) if fit_dm.sum() > 8 else np.zeros((1, 3), dtype=np.float32)
    st_sd = np.maximum(store.dm_stats[fit_dm].std(axis=0, keepdims=True), 1e-5) if fit_dm.sum() > 8 else np.ones((1, 3), dtype=np.float32)
    dm_st = np.clip(((store.dm_stats - st_mu) / st_sd) * store.has_dm[:, None], -6.0, 6.0).astype(np.float32)

    cov_flags = np.column_stack([
        store.has_gf, store.has_gx, store.k562["cov_p"], store.rpe1["cov_p"], store.has_dm,
    ]).astype(np.float32)
    # Gene features: 64 + 32 + 48 + 40 + 44 + 3 + 5 = 236d
    G_feat = np.hstack([gf64, gx32, k48, r40, dm44, dm_st, cov_flags]).astype(np.float32)

    # Stage 1 target: viability-aware single-gene KO target (DepMap stats + top-15 DepMap PCs + Replogle KO norms)
    dm15 = dm44[:, :15]
    kn = np.log1p(store.k562["norm"])
    rn = np.log1p(store.rpe1["norm"])
    viab_tgt = np.column_stack([dm_st, dm15, kn, rn]).astype(np.float32)  # 20d

    d_ctx = HumanCellContext.PAIR_DIM + 24
    net = CilantroNet(d_gene=G_feat.shape[1], d_viab=viab_tgt.shape[1], d_pair=22, d_ctx=d_ctx)

    # Stage 1: Viability-aware single-gene KO pretraining strictly on train-orthogroup genes!
    tr_gidx = np.flatnonzero(fit_mask & (store.has_dm | store.k562["cov_p"] | store.has_gf))
    opt1 = torch.optim.AdamW(list(net.gene_enc.parameters()) + list(net.viab_head.parameters()), lr=2e-3, weight_decay=1e-2)
    net.train()
    for _ in range(15):
        perm = rng.permutation(tr_gidx)
        for s0 in range(0, len(perm), 256):
            bi = perm[s0:s0 + 256]
            pred_v = net.viab_head(net.encode(torch.from_numpy(G_feat[bi])))
            loss1 = F.smooth_l1_loss(pred_v, torch.from_numpy(viab_tgt[bi]))
            opt1.zero_grad(set_to_none=True)
            loss1.backward()
            opt1.step()

    def _extract_pairs(df_in: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ga, gb, ctxs = df_in["gene_a"].to_list(), df_in["gene_b"].to_list(), df_in["context"].to_list()
        ia = np.array([store.g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([store.g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        ia_s, ib_s = np.maximum(ia, 0), np.maximum(ib, 0)
        xa = np.where(ok[:, None], G_feat[ia_s], 0.0).astype(np.float32)
        xb = np.where(ok[:, None], G_feat[ib_s], 0.0).astype(np.float32)
        pf = np.where(ok[:, None], _pair_scalars(store, dm_u_gls, ia_s, ib_s), 0.0).astype(np.float32)
        pfc, stc = h_ctx.extract_pair_features(ctxs, ga, gb)
        cf = np.column_stack([pfc, stc[:, :24]]).astype(np.float32)
        return xa, xb, pf, cf

    # Stage 2: Pairwise SL + signed epistasis fine-tuning
    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=110_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf, cf = _extract_pairs(tr_sub)

    opt2 = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=12, eta_min=8e-5)
    net.train()
    for _ in range(12):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net.forward_pair(
                torch.from_numpy(xa[idx]), torch.from_numpy(xb[idx]),
                torch.from_numpy(pf[idx]), torch.from_numpy(cf[idx]),
            )
            wb = torch.from_numpy(w_tr[idx])
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], torch.from_numpy(y_tr[idx]), reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
            loss = lbce + 0.45 * lepi
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt2.step()
        sched2.step()

    def _predict_raw(df_in: pl.DataFrame) -> np.ndarray:
        net.eval()
        out_p = np.empty(len(df_in), dtype=np.float64)
        with torch.no_grad():
            for s0 in range(0, len(df_in), 16384):
                sub = df_in.slice(s0, min(16384, len(df_in) - s0))
                ea = _extract_pairs(sub)
                o = net.forward_pair(*[torch.from_numpy(a) for a in ea])
                out_p[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
        return out_p

    raw_te = _predict_raw(te_df)
    # Mondrian split-conformal calibration on human val negatives (rank-preserving smooth conformal confidence)
    if va_df.height >= 50:
        raw_va = _predict_raw(va_df)
        y_va = va_df["label"].to_numpy()
        cal_neg = np.sort(raw_va[y_va == 0])
        if len(cal_neg) >= 20:
            n_ge = len(cal_neg) - np.searchsorted(cal_neg, raw_te, side="left")
            p_conf = (1.0 + n_ge) / (len(cal_neg) + 1.0)
            # Blend conformal confidence 1 - p_conf with sigmoid(raw_te) to break tail ties monotonically
            return (1.0 - p_conf) + 1e-3 * (1.0 / (1.0 + np.exp(-np.clip(raw_te, -20.0, 20.0))))
    return raw_te


def main() -> None:
    store = CilantroStore()
    run_standard_tracks(
        name="cilantro_sl",
        family="Graph-Free Perturbation + Conformal",
        year="2026",
        paper="Hua, Haber & Sun, CILANTRO-SL (bioRxiv Feb 2026)",
        notes="Strictly graph-free two-stage CILANTRO-SL: Stage-1 viability-aware single-gene KO pretraining on train DepMap+Replogle+Geneformer v2 -> Stage-2 symmetric pair + cell-line RNA-seq classifier with signed epistasis and Mondrian split-conformal calibration.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_cilantro(store, tr, va, te, u, s, t),
        human_only=True,
    )


if __name__ == "__main__":
    main()
