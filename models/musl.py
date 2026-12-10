#!/usr/bin/env python3
"""MuSL (2025): Tri-Branch 2D-CNN + Tabular Bio/Omics MLP + ESM-2 Inductive GNN.

Faithful to MuSL (2025):
  - Branch 1 (2D-CNN): Exact-symmetric 2-channel 16x16 outer interaction maps of canonical
    expression profiles (`expr_gtex`/`expr_ts` on human, `expr_scer_ymc` on scer, `expr_spom_cc`
    on spom), modulated on human by cancer cell-line basal expression deltas (`HumanCellContext`).
  - Branch 2 (Tabular Functional + Multi-Omics MLP): `go_svd` + `domain_svd` + GO/complex/paralog/
    PPI/STRING scalars + cancer cell-line expression/CN/mutation context (`HumanCellContext`).
  - Branch 3 (ESM-2 3B Inductive GNN): 2-layer GraphSAGE over combined symmetric-normalized
    PPI + STRING graph initialized with leak-free 64d ESM-2 3B features.
  - Gated Cross-Branch MultiheadAttention Fusion -> binary SL BCE + signed `-epistasis` Huber loss.
"""

from __future__ import annotations

import math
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


def _pad_or_trunc(m: np.ndarray, dim: int) -> np.ndarray:
    n, d = m.shape
    if d >= dim:
        return m[:, :dim].astype(np.float32, copy=True)
    out = np.zeros((n, dim), dtype=np.float32)
    out[:, :d] = m
    return out


def _set_csr(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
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
    return m, np.asarray(m.sum(axis=1)).ravel().astype(np.float32)


def _combined_sym_adj(n: int, g2i: dict[str, int], ppi: dict, str_e: dict) -> sp_mat.csr_matrix:
    comb: dict[tuple[int, int], float] = {}
    for ed in (ppi, str_e):
        for (a, b), w in ed.items():
            ia, ib = g2i.get(a), g2i.get(b)
            if ia is not None and ib is not None and ia != ib and w > 0:
                lo, hi = (ia, ib) if ia < ib else (ib, ia)
                comb[(lo, hi)] = comb.get((lo, hi), 0.0) + float(w)
    if not comb:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    r, c, v = [], [], []
    for (lo, hi), w in comb.items():
        r.extend([lo, hi])
        c.extend([hi, lo])
        v.extend([w, w])
    adj = sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_s = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv_s) @ adj @ sp_mat.diags(inv_s)).tocsr()


def _l2_adj(n: int, g2i: dict[str, int], ed: dict) -> sp_mat.csr_matrix:
    r, c, v = [], [], []
    for (a, b), w in ed.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([float(w), float(w)])
    if not r:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    adj = sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)
    rs = np.asarray(adj.multiply(adj).sum(axis=1)).ravel()
    inv = np.where(rs > 1e-12, 1.0 / np.sqrt(np.maximum(rs, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv) @ adj).tocsr()


class MuSLStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            views = ["esm2_3b", "go_svd", "domain_svd"]
            if sp == "human":
                views.extend(["expr_gtex", "expr_ts"])
            elif sp == "scer":
                views.append("expr_scer_ymc")
            elif sp == "spom":
                views.append("expr_spom_cc")
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            esm, has_esm = _unit_rows(embs.get("esm2_3b", np.zeros((n, 1), dtype=np.float32)))
            go32, _ = _unit_rows(_pad_or_trunc(embs.get("go_svd", np.zeros((n, 32), dtype=np.float32)), 32))
            dom32, _ = _unit_rows(_pad_or_trunc(embs.get("domain_svd", np.zeros((n, 32), dtype=np.float32)), 32))
            f_tab = np.hstack([go32, dom32]).astype(np.float32)

            ep = embs.get("expr_gtex") if sp == "human" else (embs.get("expr_scer_ymc") if sp == "scer" else embs.get("expr_spom_cc"))
            es = embs.get("expr_ts") if sp == "human" else None
            expr16 = np.zeros((n, 16), dtype=np.float32)
            has_expr = np.zeros(n, dtype=bool)
            if ep is not None and ep.shape[1] > 0:
                if sp == "human" and es is not None and es.shape[1] >= 6:
                    p10, _ = _unit_rows(_pad_or_trunc(ep, 10))
                    s6, _ = _unit_rows(_pad_or_trunc(es, 6))
                    u16, has_expr = _unit_rows(np.hstack([p10 * math.sqrt(10.0), s6 * math.sqrt(6.0)]))
                else:
                    u16, has_expr = _unit_rows(_pad_or_trunc(ep, 16))
                expr16 = (u16 * 4.0).astype(np.float32)
            ep_u, has_ep = _unit_rows(ep) if ep is not None else (np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool))

            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            self.sp[sp] = {
                "genes": genes, "g2i": g2i, "n": n,
                "esm": esm, "has_esm": has_esm,
                "f_tab": f_tab, "expr16": expr16, "has_expr": has_expr,
                "ep_u": ep_u, "has_ep": has_ep,
                "ppi": ppi, "str_e": str_e, "para": para,
                "adj_comb": _combined_sym_adj(n, g2i, ppi, str_e),
                "ppi_l2": _l2_adj(n, g2i, ppi),
                "str_l2": _l2_adj(n, g2i, str_e),
                "go_csr": _set_csr(genes, load_gene_sets(sp, "go")),
                "cx_csr": _set_csr(genes, load_gene_sets(sp, "complexes")),
            }


def _build_views(store: MuSLStore, tr_df: pl.DataFrame, universal_only: bool, seed: int) -> dict[str, dict[str, np.ndarray]]:
    esm_b = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        idx = np.array([sd["g2i"][g] for g in gs if g in sd["g2i"]], dtype=np.int32)
        ie = idx[sd["has_esm"][idx]]
        if len(ie) > 0 and sd["esm"].shape[1] > 1:
            esm_b.append(sd["esm"][ie[:2500]])
    Xe = np.vstack(esm_b)
    k = min(64, Xe.shape[0] - 1, Xe.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, n_iter=3, random_state=seed).fit(Xe)

    out: dict[str, dict[str, np.ndarray]] = {}
    for sp, sd in store.sp.items():
        n = sd["n"]
        e64 = np.zeros((n, 64), dtype=np.float32)
        if sd["esm"].shape[1] == Xe.shape[1] and sd["has_esm"].any():
            e64[sd["has_esm"], :k] = svd.transform(sd["esm"][sd["has_esm"]]).astype(np.float32)
            e64, _ = _unit_rows(e64)
        a1 = sd["adj_comb"] @ e64
        a2 = sd["adj_comb"] @ a1
        # Precomputed 2-hop inductive GraphSAGE neighborhood features: [h0, A h0, A^2 h0] (192d)
        gnn_in = np.hstack([e64, a1, a2]).astype(np.float32)
        f_tab = np.zeros_like(sd["f_tab"]) if universal_only else sd["f_tab"]
        expr16 = np.zeros_like(sd["expr16"]) if universal_only else sd["expr16"]
        out[sp] = {"gnn_in": gnn_in, "f_tab": f_tab, "expr16": expr16}
    return out


class MuSLNet(nn.Module):
    """Tri-branch 2D-CNN + Tabular/Omics MLP + 2-hop ESM-2 GNN with Gated Cross-Branch Attention."""

    def __init__(self, d_tab: int = 64, d_scal: int = 12, d_ctx: int = 38, d_b: int = 64) -> None:
        super().__init__()
        # Branch 1: 2D-CNN on exact-symmetric 2-channel 16x16 expression interaction maps
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(4, 32)
        self.cnn_proj = nn.Sequential(nn.Linear(32, d_b), nn.LayerNorm(d_b))

        # Branch 2: Tabular GO/Domain + Biological Scalars + Cell-Line Omics MLP
        self.tab_mlp = nn.Sequential(
            nn.LayerNorm(3 * d_tab + d_scal + d_ctx),
            nn.Linear(3 * d_tab + d_scal + d_ctx, 160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, d_b),
            nn.LayerNorm(d_b),
        )

        # Branch 3: 2-layer Inductive GraphSAGE over ESM-2 3B + PPI/STRING
        self.gnn_node = nn.Sequential(
            nn.LayerNorm(192),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
        )
        self.gnn_pair = nn.Sequential(
            nn.Linear(3 * 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, d_b),
            nn.LayerNorm(d_b),
        )

        # Gated Cross-Branch MultiheadAttention Fusion
        self.b_type = nn.Parameter(torch.randn(1, 3, d_b) * 0.02)
        self.attn = nn.MultiheadAttention(d_b, num_heads=4, dropout=0.1, batch_first=True)
        self.an1 = nn.LayerNorm(d_b)
        self.gate = nn.Sequential(nn.Linear(3 * d_b, d_b), nn.GELU(), nn.Linear(d_b, 3))
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d_b + d_ctx),
            nn.Linear(4 * d_b + d_ctx, 160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, 2),
        )

    def forward(
        self,
        ea: torch.Tensor, eb: torch.Tensor,
        fa: torch.Tensor, fb: torch.Tensor,
        ga: torch.Tensor, gb: torch.Tensor,
        sc: torch.Tensor, cf: torch.Tensor,
    ) -> torch.Tensor:
        # Branch 1: Exact-symmetric 2-channel 16x16 expression map
        outer = ea.unsqueeze(2) * eb.unsqueeze(1)
        ch0 = 0.5 * (outer + outer.transpose(1, 2))
        diff = torch.abs(ea.unsqueeze(2) - eb.unsqueeze(1))
        ch1 = -0.5 * (diff + diff.transpose(1, 2))
        img = torch.stack([ch0, ch1], dim=1)
        h = F.max_pool2d(F.relu(self.gn1(self.conv1(img))), 2)
        h = F.adaptive_avg_pool2d(F.relu(self.gn2(self.conv2(h))), 1).flatten(1)
        b_cnn = self.cnn_proj(h)

        # Branch 2: Tabular + Omics MLP
        b_tab = self.tab_mlp(torch.cat([0.5 * (fa + fb), torch.abs(fa - fb), fa * fb, sc, cf], dim=-1))

        # Branch 3: Inductive ESM-2 GNN
        ha = self.gnn_node(ga)
        hb = self.gnn_node(gb)
        b_gnn = self.gnn_pair(torch.cat([0.5 * (ha + hb), torch.abs(ha - hb), ha * hb], dim=-1))

        # Gated Cross-Branch Attention Fusion
        toks = torch.stack([b_cnn, b_tab, b_gnn], dim=1) + self.b_type
        ao, _ = self.attn(toks, toks, toks, need_weights=False)
        toks = self.an1(toks + ao)
        flat = toks.flatten(1)
        g = F.softmax(self.gate(flat), dim=-1)
        pooled = (toks * g.unsqueeze(-1)).sum(dim=1)
        return self.head(torch.cat([pooled, flat, cf], dim=-1))


def _extract_musl(
    df: pl.DataFrame,
    store: MuSLStore,
    views: dict[str, dict[str, np.ndarray]],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> tuple[np.ndarray, ...]:
    n = len(df)
    ea = np.zeros((n, 16), dtype=np.float32)
    eb = np.zeros((n, 16), dtype=np.float32)
    fa = np.zeros((n, 64), dtype=np.float32)
    fb = np.zeros((n, 64), dtype=np.float32)
    ga_n = np.zeros((n, 192), dtype=np.float32)
    gb_n = np.zeros((n, 192), dtype=np.float32)
    sc = np.zeros((n, 12), dtype=np.float32)
    d_ctx = 1 if universal_only else (HumanCellContext.PAIR_DIM + 24)
    cf = np.zeros((n, d_ctx), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        vw = views[sp]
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

        ea[r_ok], eb[r_ok] = vw["expr16"][ia_v], vw["expr16"][ib_v]
        fa[r_ok], fb[r_ok] = vw["f_tab"][ia_v], vw["f_tab"][ib_v]
        ga_n[r_ok], gb_n[r_ok] = vw["gnn_in"][ia_v], vw["gnn_in"][ib_v]

        esm_c = (sd["esm"][ia_v] * sd["esm"][ib_v]).sum(axis=1) * (sd["has_esm"][ia_v] & sd["has_esm"][ib_v])
        ep_c = (sd["ep_u"][ia_v] * sd["ep_u"][ib_v]).sum(axis=1) * (sd["has_ep"][ia_v] & sd["has_ep"][ib_v])
        go_csr, go_cnt = sd["go_csr"]
        gi = np.asarray(go_csr[ia_v].multiply(go_csr[ib_v]).sum(axis=1)).ravel().astype(np.float32)
        go_jac = gi / np.maximum(go_cnt[ia_v] + go_cnt[ib_v] - gi, 1.0)
        go_ovl = gi / np.maximum(np.minimum(go_cnt[ia_v], go_cnt[ib_v]), 1.0)
        cx_csr, cx_cnt = sd["cx_csr"]
        ci = np.asarray(cx_csr[ia_v].multiply(cx_csr[ib_v]).sum(axis=1)).ravel().astype(np.float32)
        sh_cx = (ci > 0).astype(np.float32)
        ppi1 = np.array([sd["ppi"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        str1 = np.array([sd["str_e"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        par1 = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        ppi2 = np.asarray(sd["ppi_l2"][ia_v].multiply(sd["ppi_l2"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        str2 = np.asarray(sd["str_l2"][ia_v].multiply(sd["str_l2"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        f_cos = (sd["f_tab"][ia_v] * sd["f_tab"][ib_v]).sum(axis=1)
        b_ex = (sd["has_expr"][ia_v] & sd["has_expr"][ib_v]).astype(np.float32)

        sc[r_ok] = np.column_stack([
            go_jac, go_ovl, sh_cx, esm_c, ep_c, b_ex, f_cos, par1, ppi1, str1, ppi2, str2,
        ])
        if not universal_only and sp == "human" and h_ctx is not None:
            pfc, stc = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
            cf[r_ok] = np.column_stack([pfc, stc[:, :24]])
            # Modulate human 16d expression profile gently by cell-line expression presence
            e_gate = np.clip(0.5 + 0.15 * pfc[:, 1:2], 0.2, 1.5).astype(np.float32)
            ea[r_ok] *= e_gate
            eb[r_ok] *= e_gate
    return ea, eb, fa, fb, ga_n, gb_n, sc, cf


def _fit_predict_musl(
    store: MuSLStore,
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
    views = _build_views(store, tr_df, universal_only=universal_only, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=130_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    arrays = _extract_musl(tr_sub, store, views, h_ctx, universal_only)

    net = MuSLNet(d_tab=64, d_scal=12, d_ctx=arrays[-1].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-4)
    net.train()
    for _ in range(10):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net(*[torch.from_numpy(a[idx]) for a in arrays])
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
            ea = _extract_musl(sub, store, views, h_ctx, universal_only)
            o = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    return preds


def main() -> None:
    store = MuSLStore()
    run_standard_tracks(
        name="musl",
        family="Tri-Branch CNN+MLP+GNN",
        year="2025",
        paper="MuSL (2025)",
        notes="Tri-branch 2D expression-map CNN + tabular GO/domain/cell-line multi-omics MLP + 2-layer ESM-2 3B GraphSAGE with gated cross-branch attention and signed epistasis loss.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_musl(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
