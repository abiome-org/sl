#!/usr/bin/env python3
"""SLxGO+ (Baskar et al., bioRxiv 2026): Network-Independent GO Semantics + Cell-Line Transcriptomics.

Faithful to the latest SLxGO+ paper:
  - Strictly network-independent (ZERO PPI, ZERO STRING, ZERO curated paralog tables).
  - Exact sparse CSR ontology Information Content (IC) similarities across GO (BP/MF/CC), InterPro,
    Reactome, and KEGG (Resnik, Lin, IC-Jaccard, overlap, term counts).
  - Universal BioText embeddings (`medcpt`) + per-species `go_svd` (zero-masked on universal tracks).
  - SLxGO+ extension: cell-line-specific transcriptomic profiles (`HumanCellContext` basal expr,
    cell-vs-pan expression deviation, and transcriptomic cell-state SVD).
  - Dual semantic architecture (symmetric Residual MLP + LightGBM binary & signed epistasis heads).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np
import polars as pl
import scipy.sparse as sp_mat
from scipy.special import logit as sp_logit
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import run_standard_tracks, sample_signed_training_pairs
from sl.data import ALL_SPECIES
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_human_cell_context,
)

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
torch.set_num_threads(8)


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.divide(m, np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def _build_ic_csr(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray, np.ndarray]:
    n = len(genes)
    t2i: dict[str, int] = {}
    r, c = [], []
    for gi, g in enumerate(genes):
        for t in gsets.get(g, ()):
            ti = t2i.get(t)
            if ti is None:
                ti = len(t2i)
                t2i[t] = ti
            r.append(gi)
            c.append(ti)
    if not r:
        z = sp_mat.csr_matrix((n, 1), dtype=np.float32)
        return z, np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    m = sp_mat.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, len(t2i)))
    cnt = np.asarray(m.sum(axis=0)).ravel()
    ic = -np.log((cnt + 1.0) / (n + 1.0)).astype(np.float32)
    w = m.multiply(ic).tocsr()
    return w, np.asarray(w.sum(axis=1)).ravel().astype(np.float32), np.asarray(m.sum(axis=1)).ravel().astype(np.float32)


def _ic_feats(w: sp_mat.csr_matrix, rsum: np.ndarray, rcnt: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    n = len(ia)
    if w.nnz == 0:
        return np.zeros((n, 4), dtype=np.float32)
    wa, wb = w[ia], w[ib]
    inter_m = wa.minimum(wb)
    inter_ic = np.asarray(inter_m.sum(axis=1)).ravel().astype(np.float32)
    resnik = np.asarray(inter_m.max(axis=1).toarray()).ravel().astype(np.float32)
    ic_jac = inter_ic / np.maximum(rsum[ia] + rsum[ib] - inter_ic, 1e-6)
    lin = (2.0 * inter_ic) / np.maximum(rsum[ia] + rsum[ib], 1e-6)
    ovl = np.asarray((inter_m > 0).sum(axis=1)).ravel().astype(np.float32) / np.maximum(np.minimum(rcnt[ia], rcnt[ib]), 1.0)
    return np.column_stack([resnik, ic_jac, lin, ovl]).astype(np.float32)


class SLxGOStore:
    def __init__(self) -> None:
        self.sp_data: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            genes, embs = load_gene_embeddings(sp, ["medcpt", "go_svd"])
            if not genes:
                continue
            self.sp_data[sp] = {
                "genes": genes,
                "g2i": {g: i for i, g in enumerate(genes)},
                "medcpt": embs.get("medcpt", np.zeros((len(genes), 1), dtype=np.float32)),
                "go_svd": embs.get("go_svd", np.zeros((len(genes), 1), dtype=np.float32)),
                "go": _build_ic_csr(genes, load_gene_sets(sp, "go_prop")),
                "go_d": _build_ic_csr(genes, load_gene_sets(sp, "go")),
                "ipr": _build_ic_csr(genes, load_gene_sets(sp, "interpro")),
                "rea": _build_ic_csr(genes, load_gene_sets(sp, "reactome")),
                "kegg": _build_ic_csr(genes, load_gene_sets(sp, "kegg")),
            }


def _fit_medcpt_svd(store: SLxGOStore, tr_df: pl.DataFrame, seed: int) -> dict[str, np.ndarray]:
    rows = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp_data:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        sd = store.sp_data[sp]
        idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
        if idx:
            rows.append(sd["medcpt"][idx])
    X = np.vstack(rows)
    k = min(48, X.shape[0] - 1, X.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(X)
    return {
        sp: (_unit_rows(svd.transform(sd["medcpt"]).astype(np.float32)) if sd["medcpt"].shape[1] == X.shape[1] else np.zeros((len(sd["genes"]), k), dtype=np.float32))
        for sp, sd in store.sp_data.items()
    }


def _extract_slxgo_feats(
    df: pl.DataFrame,
    store: SLxGOStore,
    med_svd: dict[str, np.ndarray],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> np.ndarray:
    n = len(df)
    # 5 ontologies * 4 IC feats = 20 + medcpt (cos, l2, 16*prod, 16*diff = 34) + go_svd (cos, l2, 16*prod, 16*diff if not univ) + SLxGO+ transcriptomics (6 expr scalars + 16 expr cell state + has_cell = 23)
    d_base = 20 + 2 + 32
    d_extra = 0 if universal_only else (2 + 32 + 23)
    X = np.zeros((n, d_base + d_extra), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp_data:
            continue
        sd = store.sp_data[sp]
        rows = grp["idx"].to_numpy()
        ga, gb, ctxs = grp["gene_a"].to_list(), grp["gene_b"].to_list(), grp["context"].to_list()
        g2i = sd["g2i"]
        ia = np.array([g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        if not ok.any():
            continue
        vi = np.flatnonzero(ok)
        r_ok = rows[vi]
        ia_v, ib_v = ia[vi], ib[vi]

        onts = [
            _ic_feats(*sd[k], ia_v, ib_v) for k in ("go", "go_d", "ipr", "rea", "kegg")
        ]
        mc = sd["medcpt"]
        c_mc = (mc[ia_v] * mc[ib_v]).sum(axis=1) if mc.shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
        d_mc = np.sqrt(np.maximum(0.0, ((mc[ia_v] - mc[ib_v]) ** 2).sum(axis=1))) if mc.shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
        ms = med_svd[sp]
        m16_a, m16_b = ms[ia_v, :16], ms[ib_v, :16]
        parts = onts + [c_mc[:, None], d_mc[:, None], m16_a * m16_b, np.abs(m16_a - m16_b)]

        if not universal_only:
            gs = sd["go_svd"]
            c_go = (gs[ia_v] * gs[ib_v]).sum(axis=1) if gs.shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
            d_go = np.sqrt(np.maximum(0.0, ((gs[ia_v] - gs[ib_v]) ** 2).sum(axis=1))) if gs.shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
            g16_a = gs[ia_v, :16] if gs.shape[1] >= 16 else np.zeros((len(vi), 16), dtype=np.float32)
            g16_b = gs[ib_v, :16] if gs.shape[1] >= 16 else np.zeros((len(vi), 16), dtype=np.float32)
            tx = np.zeros((len(vi), 23), dtype=np.float32)
            if sp == "human" and h_ctx is not None:
                pf_c, st_c = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
                # Strictly transcriptomic SLxGO+ features: expr scalars [0..5] + has_cell [13] + expr cell-state [0..15]
                tx[:, :6] = pf_c[:, :6]
                tx[:, 6] = pf_c[:, 13]
                tx[:, 7:] = st_c[:, :16]
            parts.extend([c_go[:, None], d_go[:, None], g16_a * g16_b, np.abs(g16_a - g16_b), tx])

        X[r_ok] = np.hstack(parts)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


class SLxGONet(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 160), nn.GELU(), nn.Dropout(0.2))
        self.res = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 160), nn.GELU(), nn.Dropout(0.2), nn.Linear(160, 160))
        self.out = nn.Linear(160, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + 0.5 * self.res(h)
        return self.out(h)


def _fit_and_predict_slxgo(
    store: SLxGOStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    tr_h = set(tr_df.filter(pl.col("species") == "human")["gene_a"].to_list()) | set(
        tr_df.filter(pl.col("species") == "human")["gene_b"].to_list()
    )
    h_ctx = None if universal_only else load_human_cell_context(tr_h if len(tr_h) >= 32 else None)
    med_svd = _fit_medcpt_svd(store, tr_df, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=160_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)

    X_tr = _extract_slxgo_feats(tr_sub, store, med_svd, h_ctx, universal_only)
    X_te = _extract_slxgo_feats(te_df, store, med_svd, h_ctx, universal_only)

    # 1. LightGBM binary + signed epistasis branch
    clf = LGBMClassifier(n_estimators=320, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=40, n_jobs=8, random_state=seed, verbose=-1)
    reg = LGBMRegressor(n_estimators=260, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=40, objective="huber", n_jobs=8, random_state=seed, verbose=-1)
    clf.fit(X_tr, y_tr.astype(np.int32), sample_weight=w_tr)
    reg.fit(X_tr, epi_tr, sample_weight=w_tr)
    p_lgb_c = sp_logit(np.clip(clf.predict_proba(X_te)[:, 1], 1e-5, 1.0 - 1e-5))
    p_lgb_r = reg.predict(X_te)
    p_lgb = p_lgb_c / max(float(p_lgb_c.std()), 1e-6) + 0.45 * p_lgb_r / max(float(p_lgb_r.std()), 1e-6)

    # 2. Symmetric Neural Cross-Encoder branch
    mu, sd = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-5
    Xn_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    Xn_te = np.clip((X_te - mu) / sd, -6.0, 6.0)
    net = SLxGONet(Xn_tr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
    bs = 1024
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(10):
        perm = rng.permutation(len(Xn_tr))
        for s0 in range(0, len(Xn_tr), bs):
            idx = perm[s0:s0 + bs]
            xb = torch.from_numpy(Xn_tr[idx])
            yb = torch.from_numpy(y_tr[idx])
            eb = torch.from_numpy(epi_tr[idx])
            wb = torch.from_numpy(w_tr[idx])
            out = net(xb)
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], yb, reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], eb, reduction="none") * wb).mean()
            loss = lbce + 0.35 * lepi
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    net.eval()
    p_nn = np.empty(len(Xn_te), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(Xn_te), 16384):
            o = net(torch.from_numpy(Xn_te[s0:s0 + 16384]))
            p_nn[s0:s0 + 16384] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    p_nn = (p_nn - p_nn.mean()) / max(float(p_nn.std()), 1e-6)
    p_lgb = (p_lgb - p_lgb.mean()) / max(float(p_lgb.std()), 1e-6)
    return 0.55 * p_lgb + 0.45 * p_nn


def main() -> None:
    store = SLxGOStore()
    run_standard_tracks(
        name="slxgo",
        family="GO Semantic + BioText + Expr",
        year="2026",
        paper="SLxGO+ (Baskar et al., bioRxiv 2026)",
        notes="Network-independent SLxGO+ combining sparse CSR ontology IC similarities (GO/InterPro/Reactome/KEGG), MedCPT BioText, and cell-line basal transcriptomics via dual LightGBM + Residual MLP with signed epistasis supervision.",
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_and_predict_slxgo(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
