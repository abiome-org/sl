#!/usr/bin/env python3
"""MiT4SL (bioRxiv Apr 2025): Multi-Omics Triplet Representation Learning for Cell-Line-Adapted SL.

Faithful to MiT4SL (Apr 2025):
  - Multi-omics node encoder combining ESM2-3B + GO/Domain SVD + 1-hop PPI/STRING neighborhood.
  - Cell-line adaptation via cancer cell-line expression, copy number, somatic mutation, and cell-state
    FiLM modulation (`HumanCellContext`).
  - Trained jointly with semi-hard Triplet Margin Loss (`||z_a - z_b||_2 < ||z_a - z_c||_2 - m`),
    binary SL BCE, and signed continuous `-epistasis` Huber loss.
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
import scipy.sparse as sp_mat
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
    load_pair_edges,
)

torch.set_num_threads(8)


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.divide(m, np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def _sym_adj(n: int, g2i: dict[str, int], edges: dict[tuple[str, str], float]) -> sp_mat.csr_matrix:
    r, c, v = [], [], []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([float(w), float(w)])
    if not r:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    a = sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)
    inv_s = 1.0 / np.maximum(np.sqrt(np.asarray(a.sum(axis=1)).ravel()), 1e-6)
    return (sp_mat.diags(inv_s) @ a @ sp_mat.diags(inv_s)).tocsr().astype(np.float32)


def _set_ic(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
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
        return sp_mat.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
    m = sp_mat.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, len(t2i)))
    ic = -np.log((np.asarray(m.sum(axis=0)).ravel() + 1.0) / (n + 1.0)).astype(np.float32)
    w = m.multiply(ic).tocsr()
    return w, np.asarray(w.sum(axis=1)).ravel().astype(np.float32)


def _ic_jac(w: sp_mat.csr_matrix, rsum: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    if w.nnz == 0:
        return np.zeros(len(ia), dtype=np.float32)
    inter = np.asarray(w[ia].minimum(w[ib]).sum(axis=1)).ravel().astype(np.float32)
    return (inter / np.maximum(rsum[ia] + rsum[ib] - inter, 1e-6)).astype(np.float32)


class MiT4SLStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            genes, embs = load_gene_embeddings(sp, ["esm2_3b", "go_svd", "domain_svd"])
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            self.sp[sp] = {
                "genes": genes, "g2i": g2i,
                "esm": embs.get("esm2_3b", np.zeros((n, 1), dtype=np.float32)),
                "go_svd": embs.get("go_svd", np.zeros((n, 1), dtype=np.float32)),
                "dom_svd": embs.get("domain_svd", np.zeros((n, 1), dtype=np.float32)),
                "ppi": ppi, "str_e": str_e, "para": para,
                "a_ppi": _sym_adj(n, g2i, ppi),
                "a_str": _sym_adj(n, g2i, str_e),
                "w_go": _set_ic(genes, load_gene_sets(sp, "go_prop")),
                "w_cpx": _set_ic(genes, load_gene_sets(sp, "complexes")),
            }


def _build_node_feats(store: MiT4SLStore, tr_df: pl.DataFrame, universal_only: bool, seed: int) -> dict[str, np.ndarray]:
    fit_r = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        sd = store.sp[sp]
        idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
        if idx and sd["esm"].shape[1] > 1:
            fit_r.append(sd["esm"][idx])
    X_fit = np.vstack(fit_r)
    k = min(64, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(X_fit)
    out: dict[str, np.ndarray] = {}
    for sp, sd in store.sp.items():
        n = len(sd["genes"])
        e64 = np.zeros((n, 64), dtype=np.float32)
        if sd["esm"].shape[1] == X_fit.shape[1]:
            e64[:, :k] = _unit_rows(svd.transform(sd["esm"]).astype(np.float32))
        g48 = np.zeros((n, 48), dtype=np.float32)
        d32 = np.zeros((n, 32), dtype=np.float32)
        if not universal_only:
            if sd["go_svd"].shape[1] > 1:
                g48[:, :min(48, sd["go_svd"].shape[1])] = _unit_rows(sd["go_svd"][:, :48])
            if sd["dom_svd"].shape[1] > 1:
                d32[:, :min(32, sd["dom_svd"].shape[1])] = _unit_rows(sd["dom_svd"][:, :32])
        p_e = sd["a_ppi"] @ e64
        s_e = sd["a_str"] @ e64
        out[sp] = np.hstack([e64, g48, d32, p_e, s_e]).astype(np.float32)  # 272d
    return out


class MiT4SLNet(nn.Module):
    def __init__(self, d_node: int = 272, d_pair: int = 6, d_ctx: int = 38) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.LayerNorm(d_node), nn.Linear(d_node, 160), nn.GELU(), nn.Dropout(0.15), nn.Linear(160, 128)
        )
        self.ctx_film = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 256))
        in_d = 3 * 128 + 2 + d_pair + d_ctx
        self.head = nn.Sequential(
            nn.LayerNorm(in_d), nn.Linear(in_d, 192), nn.GELU(), nn.Dropout(0.2), nn.Linear(192, 2)
        )

    def encode(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        sc, sh = self.ctx_film(ctx).chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(sc)) + 0.25 * sh
        return F.normalize(h, dim=-1)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor, cf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        za = self.encode(xa, cf)
        zb = self.encode(xb, cf)
        dot = (za * zb).sum(dim=-1, keepdim=True)
        dist = ((za - zb).pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        sym = torch.cat([0.5 * (za + zb), torch.abs(za - zb), za * zb, dot, dist, pf, cf], dim=-1)
        return self.head(sym), za, zb


def _extract_mit(
    df: pl.DataFrame,
    store: MiT4SLStore,
    nf: dict[str, np.ndarray],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    xa = np.zeros((n, 272), dtype=np.float32)
    xb = np.zeros((n, 272), dtype=np.float32)
    pf = np.zeros((n, 6), dtype=np.float32)
    cf = np.zeros((n, 1 if universal_only else (HumanCellContext.PAIR_DIM + 24)), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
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
        xa[r_ok], xb[r_ok] = nf[sp][ia_v], nf[sp][ib_v]
        esm_c = (sd["esm"][ia_v] * sd["esm"][ib_v]).sum(axis=1) if sd["esm"].shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
        ppi1 = np.array([sd["ppi"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        str1 = np.array([sd["str_e"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        par1 = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        goj = _ic_jac(*sd["w_go"], ia_v, ib_v)
        cpxj = _ic_jac(*sd["w_cpx"], ia_v, ib_v)
        pf[r_ok] = np.column_stack([esm_c, ppi1, str1, par1, goj, cpxj])
        if not universal_only and sp == "human" and h_ctx is not None:
            pfc, stc = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
            cf[r_ok] = np.column_stack([pfc, stc[:, :24]])
    return xa, xb, pf, cf


def _fit_and_predict_mit4sl(
    store: MiT4SLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_h = set(tr_df.filter(pl.col("species") == "human")["gene_a"].to_list()) | set(
        tr_df.filter(pl.col("species") == "human")["gene_b"].to_list()
    )
    h_ctx = None if universal_only else load_human_cell_context(tr_h if len(tr_h) >= 32 else None)
    nf = _build_node_feats(store, tr_df, universal_only=universal_only, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=150_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf, cf = _extract_mit(tr_sub, store, nf, h_ctx, universal_only)

    net = MiT4SLNet(d_node=272, d_pair=pf.shape[1], d_ctx=cf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-4)
    net.train()
    for _ in range(12):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out, za, zb = net(
                torch.from_numpy(xa[idx]), torch.from_numpy(xb[idx]),
                torch.from_numpy(pf[idx]), torch.from_numpy(cf[idx]),
            )
            yb = torch.from_numpy(y_tr[idx])
            wb = torch.from_numpy(w_tr[idx])
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], yb, reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
            # In-batch semi-hard triplet margin loss on positive SL pairs vs non-SL partners
            pos_m = yb > 0.5
            neg_m = ~pos_m
            if pos_m.sum() >= 4 and neg_m.sum() >= 8:
                d_pos = ((za[pos_m] - zb[pos_m]).pow(2).sum(dim=-1) + 1e-6).sqrt()
                # Nearest non-SL embedding in batch for each positive anchor
                neg_pool = zb[neg_m]
                dist_mat = torch.cdist(za[pos_m], neg_pool)
                d_neg_hard = dist_mat.min(dim=1).values
                ltrip = F.relu(d_pos - d_neg_hard + 0.30).mean()
            else:
                ltrip = torch.zeros(())
            loss = lbce + 0.40 * lepi + 0.35 * ltrip
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(te_df), 32768):
            sub_te = te_df.slice(s0, min(32768, len(te_df) - s0))
            ea = _extract_mit(sub_te, store, nf, h_ctx, universal_only)
            out, _, _ = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub_te)] = (out[:, 0] + 0.45 * out[:, 1]).numpy()
    return preds


def main() -> None:
    store = MiT4SLStore()
    run_standard_tracks(
        name="mit4sl",
        family="Multi-Omics Triplet Metric",
        year="2025",
        paper="MiT4SL (bioRxiv Apr 2025)",
        notes="Cell-line-adapted MiT4SL combining ESM2-3B + GO/Domain + 1-hop PPI/STRING + cancer cell-line multi-omics FiLM trained with semi-hard triplet margin loss, BCE, and signed epistasis Huber loss.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_and_predict_mit4sl(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
