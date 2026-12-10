#!/usr/bin/env python3
"""Arc Virtual Cell Foundation Models (State SE-600M + Stack Large, 2025-2026).

Strictly graph-free human virtual-cell / single-cell perturbation FM baseline:
  - Zero PPI, STRING, GO, complexes, or curated paralog edges.
  - Combines Arc Institute State SE-600M (`state_se600m`, 2048d) + Stack Large (`stack_large`,
    1600d) with cell-state FiLM conditioning from cancer cell-line multi-omics (`HumanCellContext`).
  - Strictly symmetric gene pair interaction layer (`[0.5*(u_a+u_b), |u_a-u_b|, u_a*u_b]` +
    indefinite within/cross-modality low-rank bilinear forms + exact full-dim raw & centered
    cosines/L2s) trained with BCE + signed `-epistasis` Huber loss.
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
from sl.features import HumanCellContext, load_gene_embeddings, load_human_cell_context

torch.set_num_threads(8)


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


class ArcStore:
    def __init__(self) -> None:
        genes, embs = load_gene_embeddings("human", ["state_se600m", "stack_large"])
        self.genes = genes
        self.g2i = {g: i for i, g in enumerate(genes)}
        self.state, self.has_state = _unit_rows(embs["state_se600m"])
        self.stack, self.has_stack = _unit_rows(embs["stack_large"])


class ArcVCNet(nn.Module):
    def __init__(self, d_in: int = 130, d_pair: int = 12, d_ctx: int = 38) -> None:
        super().__init__()
        self.enc_s = nn.Sequential(nn.LayerNorm(65), nn.Linear(65, 96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 80), nn.LayerNorm(80))
        self.enc_k = nn.Sequential(nn.LayerNorm(65), nn.Linear(65, 96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 80), nn.LayerNorm(80))
        self.ctx_film = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 320))
        self.bp_s = nn.Linear(80, 12 * 10, bias=False)
        self.bq_s = nn.Linear(80, 12 * 10, bias=False)
        self.bp_k = nn.Linear(80, 12 * 10, bias=False)
        self.bq_k = nn.Linear(80, 12 * 10, bias=False)
        self.bp_x = nn.Linear(80, 12 * 10, bias=False)
        self.bq_x = nn.Linear(80, 12 * 10, bias=False)

        in_d = 3 * 160 + 36 + d_pair + d_ctx
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(224, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor, cf: torch.Tensor) -> torch.Tensor:
        sa, ka = self.enc_s(xa[:, :65]) * xa[:, 64:65], self.enc_k(xa[:, 65:]) * xa[:, 129:130]
        sb, kb = self.enc_s(xb[:, :65]) * xb[:, 64:65], self.enc_k(xb[:, 65:]) * xb[:, 129:130]
        ua = torch.cat([sa, ka], dim=-1)
        ub = torch.cat([sb, kb], dim=-1)
        sc, sh = self.ctx_film(cf).chunk(2, dim=-1)
        g = 1.0 + 0.25 * torch.tanh(sc)
        ua = ua * g + 0.25 * sh
        ub = ub * g + 0.25 * sh

        sa, ka = ua[:, :80], ua[:, 80:]
        sb, kb = ub[:, :80], ub[:, 80:]
        bsz = ua.shape[0]
        c = 0.5 / np.sqrt(10.0)
        bil_s = c * ((self.bp_s(sa).view(bsz, 12, 10) * self.bq_s(sb).view(bsz, 12, 10)).sum(-1) + (self.bp_s(sb).view(bsz, 12, 10) * self.bq_s(sa).view(bsz, 12, 10)).sum(-1))
        bil_k = c * ((self.bp_k(ka).view(bsz, 12, 10) * self.bq_k(kb).view(bsz, 12, 10)).sum(-1) + (self.bp_k(kb).view(bsz, 12, 10) * self.bq_k(ka).view(bsz, 12, 10)).sum(-1))
        bil_x = c * ((self.bp_x(sa).view(bsz, 12, 10) * self.bq_x(kb).view(bsz, 12, 10)).sum(-1) + (self.bp_x(sb).view(bsz, 12, 10) * self.bq_x(ka).view(bsz, 12, 10)).sum(-1))

        sym = torch.cat([0.5 * (ua + ub), torch.abs(ua - ub), ua * ub, bil_s, bil_k, bil_x, pf, cf], dim=-1)
        return self.head(sym)


def _fit_predict_arc(
    store: ArcStore,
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

    def _prep_view(raw: np.ndarray, has: np.ndarray, sd_seed: int) -> tuple[np.ndarray, np.ndarray]:
        vf = fit_mask & has
        mu = raw[vf].mean(axis=0, keepdims=True) if vf.sum() > 8 else np.zeros((1, raw.shape[1]), dtype=np.float32)
        cent, _ = _unit_rows(np.where(has[:, None], raw - mu, 0.0))
        k = min(64, int(vf.sum()) - 1, raw.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, n_iter=3, random_state=sd_seed).fit(raw[vf])
        z = np.zeros((len(store.genes), 64), dtype=np.float32)
        z[has, :k] = svd.transform(raw[has]).astype(np.float32)
        sd = np.maximum(z[vf].std(axis=0, keepdims=True), 1e-5)
        z = np.clip((z / sd) * has[:, None], -6.0, 6.0).astype(np.float32)
        return cent, np.column_stack([z, has.astype(np.float32)])

    st_cent, st_tok = _prep_view(store.state, store.has_state, seed)
    sk_cent, sk_tok = _prep_view(store.stack, store.has_stack, seed + 1)
    G_tok = np.hstack([st_tok, sk_tok]).astype(np.float32)  # 130d

    def _extract(df_in: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ga, gb, ctxs = df_in["gene_a"].to_list(), df_in["gene_b"].to_list(), df_in["context"].to_list()
        ia = np.array([store.g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([store.g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        ia_s, ib_s = np.maximum(ia, 0), np.maximum(ib, 0)
        xa = np.where(ok[:, None], G_tok[ia_s], 0.0).astype(np.float32)
        xb = np.where(ok[:, None], G_tok[ib_s], 0.0).astype(np.float32)

        bs = (ok & store.has_state[ia_s] & store.has_state[ib_s]).astype(np.float32)
        bk = (ok & store.has_stack[ia_s] & store.has_stack[ib_s]).astype(np.float32)
        cs_r = bs * (store.state[ia_s] * store.state[ib_s]).sum(axis=1)
        cs_c = bs * (st_cent[ia_s] * st_cent[ib_s]).sum(axis=1)
        l2_s = bs * np.sqrt(np.maximum(2.0 - 2.0 * cs_r, 0.0))
        ck_r = bk * (store.stack[ia_s] * store.stack[ib_s]).sum(axis=1)
        ck_c = bk * (sk_cent[ia_s] * sk_cent[ib_s]).sum(axis=1)
        l2_k = bk * np.sqrt(np.maximum(2.0 - 2.0 * ck_r, 0.0))
        pf = np.column_stack([
            bs, 0.5 * (store.has_state[ia_s].astype(np.float32) + store.has_state[ib_s].astype(np.float32)), cs_r, cs_c, l2_s,
            bk, 0.5 * (store.has_stack[ia_s].astype(np.float32) + store.has_stack[ib_s].astype(np.float32)), ck_r, ck_c, l2_k,
            bs * bk, cs_c * ck_c,
        ]).astype(np.float32)
        pfc, stc = h_ctx.extract_pair_features(ctxs, ga, gb)
        cf = np.column_stack([pfc, stc[:, :24]]).astype(np.float32)
        return xa, xb, pf, cf

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=110_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf, cf = _extract(tr_sub)

    net = ArcVCNet(d_in=130, d_pair=pf.shape[1], d_ctx=cf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=8e-5)
    net.train()
    for _ in range(12):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net(
                torch.from_numpy(xa[idx]), torch.from_numpy(xb[idx]),
                torch.from_numpy(pf[idx]), torch.from_numpy(cf[idx]),
            )
            wb = torch.from_numpy(w_tr[idx])
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], torch.from_numpy(y_tr[idx]), reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
            loss = lbce + 0.45 * lepi
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(te_df), 16384):
            sub = te_df.slice(s0, min(16384, len(te_df) - s0))
            ea = _extract(sub)
            o = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    return preds


def main() -> None:
    store = ArcStore()
    run_standard_tracks(
        name="arc_virtual_cell",
        family="Virtual Cell FM (Graph-Free)",
        year="2025-26",
        paper="Arc Institute State SE-600M + Stack Large (2025-2026)",
        notes="Strictly graph-free Arc State SE-600M + Stack Large with cell-state multi-omics FiLM conditioning, indefinite bilinear interactions, and signed epistasis supervision.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_arc(store, tr, va, te, u, s, t),
        human_only=True,
    )


if __name__ == "__main__":
    main()
