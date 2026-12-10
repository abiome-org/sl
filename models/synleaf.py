#!/usr/bin/env python3
"""SynLeaF (arXiv:2603.22369, Mar 2026): Dual-Stage PoE-VAE + Inductive R-GCN + Cancer Context.

Faithful to arXiv:2603.22369 across pan- and single-cancer contexts:
  - Stage 1 (Gaussian Product-of-Experts Multimodal VAE + Unimodal Distillation):
      Encodes gene modalities (`esmc_6b`, `harrier_0p6b`, `go_svd`, `domain_svd`, `expr`) with
      modality-specific encoders `(mu_m, logvar_m)`, exact Gaussian Product-of-Experts fusion,
      modality dropout, and unimodal-to-PoE distillation to prevent modality laziness.
  - Stage 2 (2-Layer Inductive R-GCN + Cancer Cell-Line Multi-Omics Fusion):
      2-layer relation-specific message passing (`R_ppi`, `R_string`) over PoE gene latents,
      combined with symmetric cross-attention, structural pair topology, and single-cancer
      cell-line multi-omics (`HumanCellContext`: expression, copy number, somatic mutations,
      and cell-state SVD) predicting `(SL logit, signed -epistasis)`.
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

EXPR_MAP = {
    "human": "expr_gtex",
    "scer": "expr_scer_ymc",
    "spom": "expr_spom_cc",
    "bsub": "expr_bsub_growth",
    "cele": "expr_cele_modencode",
    "dmel": "expr_dmel_fca",
    "mmus": "expr_mmus_tissue",
}


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.divide(m, np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def _norm_adj(n: int, g2i: dict[str, int], edges: dict[tuple[str, str], float]) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix]:
    r, c, v = [], [], []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([float(w), float(w)])
    if not r:
        z = sp_mat.csr_matrix((n, n), dtype=np.float32)
        return z, z
    a = sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv_s = 1.0 / np.maximum(np.sqrt(deg), 1e-6)
    a_sym = (sp_mat.diags(inv_s) @ a @ sp_mat.diags(inv_s)).tocsr()
    row_n = 1.0 / np.maximum(np.sqrt(np.asarray(a.power(2).sum(axis=1)).ravel()), 1e-6)
    u = (sp_mat.diags(row_n) @ a).tocsr()
    return a_sym.astype(np.float32), u.astype(np.float32)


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


class SynLeaFStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            views = ["esmc_6b", "harrier_0p6b", "go_svd", "domain_svd"]
            if sp in EXPR_MAP:
                views.append(EXPR_MAP[sp])
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            g2i = {g: i for i, g in enumerate(genes)}
            n = len(genes)
            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            dia = load_pair_edges(sp, "diamond")
            a_ppi, u_ppi = _norm_adj(n, g2i, ppi)
            a_str, u_str = _norm_adj(n, g2i, str_e)
            self.sp[sp] = {
                "genes": genes,
                "g2i": g2i,
                "esmc": embs.get("esmc_6b", np.zeros((n, 1), dtype=np.float32)),
                "harrier": embs.get("harrier_0p6b", np.zeros((n, 1), dtype=np.float32)),
                "go_svd": embs.get("go_svd", np.zeros((n, 1), dtype=np.float32)),
                "dom_svd": embs.get("domain_svd", np.zeros((n, 1), dtype=np.float32)),
                "expr": embs.get(EXPR_MAP.get(sp, ""), np.zeros((n, 1), dtype=np.float32)),
                "ppi": ppi,
                "str_e": str_e,
                "para": para,
                "dia": dia,
                "a_ppi": a_ppi,
                "u_ppi": u_ppi,
                "a_str": a_str,
                "u_str": u_str,
                "w_go": _set_ic(genes, load_gene_sets(sp, "go_prop")),
                "w_cpx": _set_ic(genes, load_gene_sets(sp, "complexes")),
                "w_rea": _set_ic(genes, load_gene_sets(sp, "reactome")),
            }


def _project_modalities(store: SynLeaFStore, tr_df: pl.DataFrame, universal_only: bool, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return per-species `(X_mods: (N, 5, 64), mask: (N, 5))` with SVDs fit strictly on train genes."""
    tr_by_sp: dict[str, set[str]] = {}
    for sp in tr_df["species"].unique().to_list():
        sub = tr_df.filter(pl.col("species") == sp)
        tr_by_sp[sp] = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())

    # Fit shared cross-species SVDs for esmc & harrier strictly on train genes
    shared_proj: dict[str, dict[str, np.ndarray]] = {}
    for key in ("esmc", "harrier"):
        fit_r = []
        for sp, gs in tr_by_sp.items():
            if sp not in store.sp:
                continue
            sd = store.sp[sp]
            idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
            if idx and sd[key].shape[1] > 1:
                fit_r.append(sd[key][idx])
        X_fit = np.vstack(fit_r)
        k = min(64, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, random_state=seed).fit(X_fit)
        shared_proj[key] = {}
        for sp, sd in store.sp.items():
            out = np.zeros((len(sd["genes"]), 64), dtype=np.float32)
            if sd[key].shape[1] == X_fit.shape[1]:
                out[:, :k] = _unit_rows(svd.transform(sd[key]).astype(np.float32))
            shared_proj[key][sp] = out

    out_all: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sp, sd in store.sp.items():
        n = len(sd["genes"])
        X = np.zeros((n, 5, 64), dtype=np.float32)
        M = np.zeros((n, 5), dtype=np.float32)
        X[:, 0] = shared_proj["esmc"][sp]
        X[:, 1] = shared_proj["harrier"][sp]
        if not universal_only:
            for mi, kname in ((2, "go_svd"), (3, "dom_svd"), (4, "expr")):
                arr = sd[kname]
                if arr.shape[1] > 1:
                    d = min(64, arr.shape[1])
                    X[:, mi, :d] = _unit_rows(arr[:, :d])
        for mi in range(5):
            M[:, mi] = (np.linalg.norm(X[:, mi], axis=1) > 1e-4).astype(np.float32)
        out_all[sp] = (X, M)
    return out_all


class PoEVAE(nn.Module):
    """Gaussian Product-of-Experts Multimodal VAE with unimodal distillation (SynLeaF Stage 1)."""

    def __init__(self, n_mods: int = 5, in_dim: int = 64, lat_dim: int = 64) -> None:
        super().__init__()
        self.n_mods = n_mods
        self.lat_dim = lat_dim
        self.encs = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 2 * lat_dim))
            for _ in range(n_mods)
        ])
        self.decs = nn.ModuleList([
            nn.Sequential(nn.Linear(lat_dim, 96), nn.GELU(), nn.Linear(96, in_dim))
            for _ in range(n_mods)
        ])

    def encode_poe(self, x: torch.Tensor, mask: torch.Tensor, drop_p: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        b = x.shape[0]
        m_eff = mask
        if self.training and drop_p > 0.0:
            keep = (torch.rand_like(mask) > drop_p).float() * mask
            # Keep at least one present modality per gene
            empty = keep.sum(dim=1, keepdim=True) < 0.5
            m_eff = torch.where(empty, mask, keep)

        prec = torch.ones((b, self.lat_dim), device=x.device)
        wmu = torch.zeros((b, self.lat_dim), device=x.device)
        uni_mus = []
        for i in range(self.n_mods):
            mu_i, lv_i = self.encs[i](x[:, i]).chunk(2, dim=-1)
            lv_i = lv_i.clamp(-4.0, 2.0)
            pr_i = torch.exp(-lv_i) * m_eff[:, i:i + 1]
            prec = prec + pr_i
            wmu = wmu + pr_i * mu_i
            uni_mus.append(mu_i)
        mu_poe = wmu / prec
        lv_poe = -torch.log(prec)
        return mu_poe, lv_poe, uni_mus

    def loss(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mu, lv, uni_mus = self.encode_poe(x, mask, drop_p=0.25)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        rec = torch.zeros((), device=x.device)
        distill = torch.zeros((), device=x.device)
        for i in range(self.n_mods):
            mi = mask[:, i:i + 1]
            denom = mi.sum().clamp(min=1.0)
            rec = rec + ((self.decs[i](z) - x[:, i]).pow(2).mean(dim=-1, keepdim=True) * mi).sum() / denom
            distill = distill + ((uni_mus[i] - mu.detach()).pow(2).mean(dim=-1, keepdim=True) * mi).sum() / denom
        kl = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean()
        return rec + 0.15 * distill + 0.02 * kl


class SynLeaFPairHead(nn.Module):
    """Inductive 2-layer R-GCN feature fusion + symmetric cross-attention + cell-line multi-omics."""

    def __init__(self, d_lat: int, d_pair: int, d_ctx: int) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.proj0 = nn.Sequential(nn.LayerNorm(d_lat), nn.Linear(d_lat, 64), nn.GELU())
        self.proj1 = nn.Sequential(nn.LayerNorm(2 * d_lat), nn.Linear(2 * d_lat, 64), nn.GELU())
        self.proj2 = nn.Sequential(nn.LayerNorm(2 * d_lat), nn.Linear(2 * d_lat, 64), nn.GELU())
        self.attn = nn.MultiheadAttention(64, num_heads=4, dropout=0.1, batch_first=True)
        self.pair_in = 3 * 192 + 64 + d_pair + d_ctx
        self.trunk = nn.Sequential(
            nn.LayerNorm(self.pair_in),
            nn.Linear(self.pair_in, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.out = nn.Linear(128, 2)

    def forward(
        self,
        z0a: torch.Tensor, z1a: torch.Tensor, z2a: torch.Tensor,
        z0b: torch.Tensor, z1b: torch.Tensor, z2b: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        a0, a1, a2 = self.proj0(z0a), self.proj1(z1a), self.proj2(z2a)
        b0, b1, b2 = self.proj0(z0b), self.proj1(z1b), self.proj2(z2b)
        ta = torch.stack([a0, a1, a2], dim=1)
        tb = torch.stack([b0, b1, b2], dim=1)
        ca, _ = self.attn(ta, tb, tb, need_weights=False)
        cb, _ = self.attn(tb, ta, ta, need_weights=False)
        xattn = 0.5 * (ca.mean(dim=1) + cb.mean(dim=1))

        ua = torch.cat([a0, a1, a2], dim=-1)
        ub = torch.cat([b0, b1, b2], dim=-1)
        sym = torch.cat([0.5 * (ua + ub), torch.abs(ua - ub), ua * ub, xattn, pf, cf], dim=-1)
        return self.out(self.trunk(sym))


def _build_rgcn_node_features(
    store: SynLeaFStore,
    mods: dict[str, tuple[np.ndarray, np.ndarray]],
    vae: PoEVAE,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute PoE latent `z0` and 1-hop / 2-hop R-GCN propagations `(z1, z2)` per species."""
    vae.eval()
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for sp, (X, M) in mods.items():
            n = len(X)
            z0 = np.empty((n, vae.lat_dim), dtype=np.float32)
            for s0 in range(0, n, 4096):
                mu, _, _ = vae.encode_poe(torch.from_numpy(X[s0:s0 + 4096]), torch.from_numpy(M[s0:s0 + 4096]), drop_p=0.0)
                z0[s0:s0 + 4096] = mu.numpy()
            sd = store.sp[sp]
            p1 = sd["a_ppi"] @ z0
            s1 = sd["a_str"] @ z0
            z1 = np.hstack([p1, s1]).astype(np.float32)
            p2 = sd["a_ppi"] @ (0.5 * p1 + 0.5 * s1)
            s2 = sd["a_str"] @ (0.5 * p1 + 0.5 * s1)
            z2 = np.hstack([p2, s2]).astype(np.float32)
            out[sp] = (z0, z1, z2)
    return out


def _extract_pair_arrays(
    df: pl.DataFrame,
    store: SynLeaFStore,
    rgcn: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    d = 64
    z0a = np.zeros((n, d), dtype=np.float32)
    z1a = np.zeros((n, 2 * d), dtype=np.float32)
    z2a = np.zeros((n, 2 * d), dtype=np.float32)
    z0b = np.zeros((n, d), dtype=np.float32)
    z1b = np.zeros((n, 2 * d), dtype=np.float32)
    z2b = np.zeros((n, 2 * d), dtype=np.float32)
    pf = np.zeros((n, 11), dtype=np.float32)
    cf_dim = 1 if universal_only else (HumanCellContext.PAIR_DIM + 24)
    cf = np.zeros((n, cf_dim), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        g0, g1, g2 = rgcn[sp]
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
        z0a[r_ok], z1a[r_ok], z2a[r_ok] = g0[ia_v], g1[ia_v], g2[ia_v]
        z0b[r_ok], z1b[r_ok], z2b[r_ok] = g0[ib_v], g1[ib_v], g2[ib_v]

        esm_c = (sd["esmc"][ia_v] * sd["esmc"][ib_v]).sum(axis=1) if sd["esmc"].shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
        har_c = (sd["harrier"][ia_v] * sd["harrier"][ib_v]).sum(axis=1) if sd["harrier"].shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
        ppi1 = np.array([sd["ppi"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        str1 = np.array([sd["str_e"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        ppi2 = np.asarray(sd["u_ppi"][ia_v].multiply(sd["u_ppi"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        str2 = np.asarray(sd["u_str"][ia_v].multiply(sd["u_str"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        para = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        dia = np.array([sd["dia"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        goj = _ic_jac(*sd["w_go"], ia_v, ib_v)
        cpxj = _ic_jac(*sd["w_cpx"], ia_v, ib_v)
        reaj = _ic_jac(*sd["w_rea"], ia_v, ib_v)
        pf[r_ok] = np.column_stack([esm_c, har_c, ppi1, str1, ppi2, str2, para, dia, goj, cpxj, reaj])

        if not universal_only and sp == "human" and h_ctx is not None:
            pf_c, st_c = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
            cf[r_ok] = np.column_stack([pf_c, st_c[:, :24]])

    return z0a, z1a, z2a, z0b, z1b, z2b, pf, cf


def _fit_and_predict_synleaf(
    store: SynLeaFStore,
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
    mods = _project_modalities(store, tr_df, universal_only=universal_only, seed=seed)

    # Stage 1: Train PoE-VAE strictly on training genes across active species
    tr_x_list, tr_m_list = [], []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        g2i = store.sp[sp]["g2i"]
        idx = [g2i[g] for g in gs if g in g2i]
        if idx:
            X_sp, M_sp = mods[sp]
            tr_x_list.append(X_sp[idx])
            tr_m_list.append(M_sp[idx])
    X_vae = np.vstack(tr_x_list)
    M_vae = np.vstack(tr_m_list)

    vae = PoEVAE(n_mods=5, in_dim=64, lat_dim=64)
    opt_v = torch.optim.AdamW(vae.parameters(), lr=2e-3, weight_decay=1e-4)
    vae.train()
    for _ in range(18):
        perm = rng.permutation(len(X_vae))
        for s0 in range(0, len(X_vae), 512):
            idx = perm[s0:s0 + 512]
            loss = vae.loss(torch.from_numpy(X_vae[idx]), torch.from_numpy(M_vae[idx]))
            opt_v.zero_grad(set_to_none=True)
            loss.backward()
            opt_v.step()

    rgcn = _build_rgcn_node_features(store, mods, vae)

    # Stage 2: Train pair cross-encoder with signed epistasis + cell-line multi-omics
    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=150_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    tr_arrs = _extract_pair_arrays(tr_sub, store, rgcn, h_ctx, universal_only)

    head = SynLeaFPairHead(d_lat=64, d_pair=tr_arrs[6].shape[1], d_ctx=tr_arrs[7].shape[1])
    opt_h = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=12, eta_min=1e-4)
    head.train()
    n_tr = len(y_tr)
    for _ in range(12):
        perm = rng.permutation(n_tr)
        for s0 in range(0, n_tr, 1024):
            idx = perm[s0:s0 + 1024]
            out = head(
                torch.from_numpy(tr_arrs[0][idx]), torch.from_numpy(tr_arrs[1][idx]), torch.from_numpy(tr_arrs[2][idx]),
                torch.from_numpy(tr_arrs[3][idx]), torch.from_numpy(tr_arrs[4][idx]), torch.from_numpy(tr_arrs[5][idx]),
                torch.from_numpy(tr_arrs[6][idx]), torch.from_numpy(tr_arrs[7][idx]),
            )
            wb = torch.from_numpy(w_tr[idx])
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], torch.from_numpy(y_tr[idx]), reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
            loss = lbce + 0.40 * lepi
            opt_h.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt_h.step()
        sched.step()

    # Predict on test in chunks (strictly symmetric)
    head.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(te_df), 32768):
            sub_te = te_df.slice(s0, min(32768, len(te_df) - s0))
            ta = _extract_pair_arrays(sub_te, store, rgcn, h_ctx, universal_only)
            out = head(
                torch.from_numpy(ta[0]), torch.from_numpy(ta[1]), torch.from_numpy(ta[2]),
                torch.from_numpy(ta[3]), torch.from_numpy(ta[4]), torch.from_numpy(ta[5]),
                torch.from_numpy(ta[6]), torch.from_numpy(ta[7]),
            )
            preds[s0:s0 + len(sub_te)] = (out[:, 0] + 0.45 * out[:, 1]).numpy()
    return preds


def main() -> None:
    store = SynLeaFStore()
    run_standard_tracks(
        name="synleaf",
        family="PoE-VAE + RGCN + Omics",
        year="2026",
        paper="SynLeaF (arXiv:2603.22369, Mar 2026)",
        notes="Dual-stage SynLeaF: Stage-1 Gaussian PoE-VAE with unimodal distillation + Stage-2 2-layer inductive R-GCN over PPI/STRING + cancer cell-line multi-omics (expression, CN, somatic mutations, cell state) with signed epistasis supervision.",
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_and_predict_synleaf(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
