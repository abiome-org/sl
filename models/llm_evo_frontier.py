#!/usr/bin/env python3
"""Open-Weight LLM + Genomic DNA FM Frontier (2026) — Strictly Graph-Free & Ontology-Free.

Evaluates 4 universal foundation models with ZERO biological graphs or ontologies
(no PPI, STRING, GO, complexes, or curated paralog edges):
  - `qwen3_4b`     (2560d masked functional text LLM)
  - `harrier_0p6b` (1024d cross-species masked text encoder)
  - `evo2_1b_tss`  (1920d Evo 2 1B genomic promoter/TSS DNA FM)
  - `generator_tx` (2048d GENERator eukaryotic coding/transcript DNA FM)

Fits leak-free per-species centering + ONE shared cross-species 64d SVD strictly on training
genes, combines exact full-dim raw & centered cosines/L2s with symmetric bilinear LLM<->DNA
interactions, and trains jointly on binary SL BCE + signed continuous `-epistasis` Huber loss.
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
from sl.data import ALL_SPECIES
from sl.features import load_gene_embeddings

torch.set_num_threads(8)

FM_VIEWS = ("qwen3_4b", "harrier_0p6b", "evo2_1b_tss", "generator_tx")


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if m.ndim != 2 or m.shape[1] == 0:
        n = m.shape[0] if m.ndim >= 1 else 0
        return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool)
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


class LLMEvoStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            genes, embs = load_gene_embeddings(sp, list(FM_VIEWS))
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            raw, has = {}, {}
            for v in FM_VIEWS:
                mat, h = _unit_rows(embs.get(v, np.zeros((n, 1), dtype=np.float32)))
                raw[v] = mat
                has[v] = h
            self.sp[sp] = {"genes": genes, "g2i": g2i, "n": n, "raw": raw, "has": has}


def _fit_universal_space(store: LLMEvoStore, tr_df: pl.DataFrame, seed: int) -> dict[str, dict]:
    tr_sps = sorted(tr_df["species"].unique().to_list())
    fit_idx: dict[str, np.ndarray] = {}
    for sp in tr_sps:
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        fit_idx[sp] = np.array([sd["g2i"][g] for g in gs if g in sd["g2i"]], dtype=np.int32)

    cent_sp: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in store.sp}
    svd_sp: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in store.sp}

    for vi, v in enumerate(FM_VIEWS):
        # Compute species-level train mean where available, else global train mean
        glob_blocks = []
        sp_mu: dict[str, np.ndarray] = {}
        dim_v = max(sd["raw"][v].shape[1] for sd in store.sp.values())
        for sp, idx in fit_idx.items():
            sd = store.sp[sp]
            if sd["raw"][v].shape[1] != dim_v:
                continue
            iv = idx[sd["has"][v][idx]]
            if len(iv) >= 8:
                mu = sd["raw"][v][iv].mean(axis=0, keepdims=True)
                sp_mu[sp] = mu
                c_sub, _ = _unit_rows(sd["raw"][v][iv[:2500]] - mu)
                glob_blocks.append(c_sub)
        if not glob_blocks:
            for sp, sd in store.sp.items():
                cent_sp[sp][v] = sd["raw"][v]
                svd_sp[sp][v] = np.zeros((sd["n"], 64), dtype=np.float32)
            continue
        g_mu = np.mean(list(sp_mu.values()), axis=0)
        X_fit = np.vstack(glob_blocks)
        k = min(64, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, n_iter=3, random_state=seed + vi).fit(X_fit)
        for sp, sd in store.sp.items():
            n = sd["n"]
            if sd["raw"][v].shape[1] != dim_v or not sd["has"][v].any():
                cent_sp[sp][v] = np.zeros((n, 1), dtype=np.float32)
                svd_sp[sp][v] = np.zeros((n, 64), dtype=np.float32)
                continue
            mu = sp_mu.get(sp, g_mu)
            c_mat, _ = _unit_rows(np.where(sd["has"][v][:, None], sd["raw"][v] - mu, 0.0))
            cent_sp[sp][v] = c_mat
            z = np.zeros((n, 64), dtype=np.float32)
            z[sd["has"][v], :k] = svd.transform(c_mat[sd["has"][v]]).astype(np.float32)
            z, _ = _unit_rows(z)
            svd_sp[sp][v] = z

    out: dict[str, dict] = {}
    for sp, sd in store.sp.items():
        g_stack = np.hstack([
            np.column_stack([svd_sp[sp][v], sd["has"][v].astype(np.float32)]) for v in FM_VIEWS
        ]).astype(np.float32)  # 4 * 65 = 260d
        out[sp] = {"g_feat": g_stack, "cent": cent_sp[sp]}
    return out


class LLMEvoNet(nn.Module):
    def __init__(self, d_scal: int = 24) -> None:
        super().__init__()
        self.v_encs = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(65), nn.Linear(65, 80), nn.GELU(), nn.Dropout(0.15), nn.Linear(80, 64), nn.LayerNorm(64))
            for _ in FM_VIEWS
        ])
        self.bp = nn.ModuleList([nn.Linear(64, 8 * 8, bias=False) for _ in FM_VIEWS])
        self.bq = nn.ModuleList([nn.Linear(64, 8 * 8, bias=False) for _ in FM_VIEWS])
        self.llm_p = nn.Linear(128, 16, bias=False)
        self.dna_q = nn.Linear(128, 16, bias=False)

        in_d = 4 * (3 * 64 + 8) + 16 + d_scal
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor) -> torch.Tensor:
        bsz = xa.shape[0]
        parts = []
        ua_l, ub_l = [], []
        for vi in range(4):
            sl = slice(vi * 65, (vi + 1) * 65)
            va_cov = xa[:, vi * 65 + 64 : vi * 65 + 65]
            vb_cov = xb[:, vi * 65 + 64 : vi * 65 + 65]
            ua = self.v_encs[vi](xa[:, sl]) * va_cov
            ub = self.v_encs[vi](xb[:, sl]) * vb_cov
            ua_l.append(ua)
            ub_l.append(ub)
            both = va_cov * vb_cov
            pa = self.bp[vi](ua).view(bsz, 8, 8)
            qa = self.bq[vi](ua).view(bsz, 8, 8)
            pb = self.bp[vi](ub).view(bsz, 8, 8)
            qb = self.bq[vi](ub).view(bsz, 8, 8)
            bil = both * (0.5 / np.sqrt(8.0)) * ((pa * qb).sum(-1) + (pb * qa).sum(-1))
            parts.extend([0.5 * (ua + ub), both * torch.abs(ua - ub), both * (ua * ub), bil])

        # Cross-domain LLM <-> DNA symmetric bilinear interaction
        llm_a, llm_b = torch.cat(ua_l[:2], dim=-1), torch.cat(ub_l[:2], dim=-1)
        dna_a, dna_b = torch.cat(ua_l[2:], dim=-1), torch.cat(ub_l[2:], dim=-1)
        x_bil = 0.5 * (self.llm_p(llm_a) * self.dna_q(dna_b) + self.llm_p(llm_b) * self.dna_q(dna_a))
        parts.extend([x_bil, pf])
        return self.head(torch.cat(parts, dim=-1))


def _extract_llmevo(df: pl.DataFrame, store: LLMEvoStore, spc: dict[str, dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    xa = np.zeros((n, 260), dtype=np.float32)
    xb = np.zeros((n, 260), dtype=np.float32)
    pf = np.zeros((n, 24), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sv = spc[sp]
        rows = grp["idx"].to_numpy()
        g2i = sd["g2i"]
        ia = np.array([g2i.get(g, -1) for g in grp["gene_a"].to_list()], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in grp["gene_b"].to_list()], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        if not ok.any():
            continue
        vi = np.flatnonzero(ok)
        r_ok = rows[vi]
        ia_v, ib_v = ia[vi], ib[vi]
        xa[r_ok], xb[r_ok] = sv["g_feat"][ia_v], sv["g_feat"][ib_v]

        cols = []
        cc_list = []
        b_list = []
        for v in FM_VIEWS:
            b = (sd["has"][v][ia_v] & sd["has"][v][ib_v]).astype(np.float32)
            cr = b * (sd["raw"][v][ia_v] * sd["raw"][v][ib_v]).sum(axis=1)
            l2r = b * np.sqrt(np.maximum(2.0 - 2.0 * cr, 0.0))
            cc = b * (sv["cent"][v][ia_v] * sv["cent"][v][ib_v]).sum(axis=1)
            l2c = b * np.sqrt(np.maximum(2.0 - 2.0 * cc, 0.0))
            cols.extend([b, cr, l2r, cc, l2c])
            cc_list.append(cc)
            b_list.append(b)
        b_mat = np.column_stack(b_list)
        c_mat = np.column_stack(cc_list)
        mean_c = (c_mat * b_mat).sum(axis=1) / np.maximum(b_mat.sum(axis=1), 1.0)
        max_c = np.where(b_mat.sum(axis=1) > 0.5, np.max(np.where(b_mat > 0.5, c_mat, -2.0), axis=1), 0.0)
        llm_c = (c_mat[:, 0] * b_mat[:, 0] + c_mat[:, 1] * b_mat[:, 1]) / np.maximum(b_mat[:, 0] + b_mat[:, 1], 1.0)
        dna_c = (c_mat[:, 2] * b_mat[:, 2] + c_mat[:, 3] * b_mat[:, 3]) / np.maximum(b_mat[:, 2] + b_mat[:, 3], 1.0)
        cols.extend([mean_c, max_c, llm_c, dna_c])
        pf[r_ok] = np.column_stack(cols).astype(np.float32)
    return xa, xb, pf


def _fit_predict_llmevo(
    store: LLMEvoStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    spc = _fit_universal_space(store, tr_df, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=130_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf = _extract_llmevo(tr_sub, store, spc)

    net = LLMEvoNet(d_scal=pf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-4)
    net.train()
    for _ in range(10):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net(torch.from_numpy(xa[idx]), torch.from_numpy(xb[idx]), torch.from_numpy(pf[idx]))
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
            ea = _extract_llmevo(sub, store, spc)
            o = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    return preds


def main() -> None:
    store = LLMEvoStore()
    run_standard_tracks(
        name="llm_evo_frontier",
        family="LLM + Genomic DNA FM (Graph-Free)",
        year="2026",
        paper="Qwen3-4B + Harrier + Evo2-1B + GENERator (2026)",
        notes="Strictly graph-free and ontology-free open-weight LLM + genomic DNA FM baseline (Qwen3-4B, Harrier-0.6B, Evo2-1B, GENERator) with shared cross-species space and signed epistasis loss.",
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_llmevo(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
