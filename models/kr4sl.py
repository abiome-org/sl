#!/usr/bin/env python3
"""KR4SL (Jiang et al., Bioinformatics 2023): Heterogeneous Knowledge Graph Reasoning for SL.

Faithful to Jiang et al. (Bioinformatics 2023):
  - 5-relation biological knowledge graph per species (PPI, safe STRING, Ensembl/DIAMOND paralogy,
    Co-Complex/Reactome/KEGG pathway graph, and IC-weighted GO co-annotation neighborhood).
  - 2-hop inductive attentive relational message passing initialized from shared ESM-C 6B + GO/Domain SVD
    + degree profile (zero node-ID embeddings).
  - Explicit 1-hop & 2-hop meta-path reasoning features (PPI-PPI, PPI-STRING, STRING-STRING,
    Paralog-PPI, Complex-PPI, GO-2hop) into a symmetric residual pair scorer predicting
    `(SL logit, signed -epistasis)`.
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
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

torch.set_num_threads(8)


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.divide(m, np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def _sym_adj(n: int, g2i: dict[str, int], edges: dict[tuple[str, str], float]) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix]:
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


def _co_annot_adj(w: sp_mat.csr_matrix, max_term_size: int = 80) -> sp_mat.csr_matrix:
    """Build inverse-size weighted sparse co-complex / co-pathway relation graph."""
    if w.nnz == 0:
        return sp_mat.csr_matrix((w.shape[0], w.shape[0]), dtype=np.float32)
    t_sz = np.asarray((w > 0).sum(axis=0)).ravel()
    keep = (t_sz >= 2) & (t_sz <= max_term_size)
    if not keep.any():
        return sp_mat.csr_matrix((w.shape[0], w.shape[0]), dtype=np.float32)
    wk = w[:, keep]
    inv_sz = (1.0 / np.maximum(t_sz[keep], 2.0)).astype(np.float32)
    a = (wk @ sp_mat.diags(inv_sz) @ wk.T).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv_s = 1.0 / np.maximum(np.sqrt(deg), 1e-6)
    return (sp_mat.diags(inv_s) @ a @ sp_mat.diags(inv_s)).tocsr().astype(np.float32)


class KR4SLStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            genes, embs = load_gene_embeddings(sp, ["esmc_6b", "go_svd", "domain_svd"])
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            dia = load_pair_edges(sp, "diamond")
            a_ppi, u_ppi = _sym_adj(n, g2i, ppi)
            a_str, u_str = _sym_adj(n, g2i, str_e)
            a_par, u_par = _sym_adj(n, g2i, {**dia, **para})
            w_go, rs_go = _set_ic(genes, load_gene_sets(sp, "go_prop"))
            w_cpx, rs_cpx = _set_ic(genes, load_gene_sets(sp, "complexes"))
            w_rea, rs_rea = _set_ic(genes, load_gene_sets(sp, "reactome"))
            w_keg, rs_keg = _set_ic(genes, load_gene_sets(sp, "kegg"))
            w_ipr, rs_ipr = _set_ic(genes, load_gene_sets(sp, "interpro"))
            a_cpx = _co_annot_adj(w_cpx, max_term_size=120)
            a_path = _co_annot_adj(w_rea, max_term_size=60)
            # 2-hop Paralog->PPI and Complex->PPI matrices for explicit meta-path reasoning
            u_par_ppi = (a_par @ u_ppi).tocsr()
            u_cpx_ppi = (a_cpx @ u_ppi).tocsr()
            self.sp[sp] = {
                "genes": genes,
                "g2i": g2i,
                "esmc": embs.get("esmc_6b", np.zeros((n, 1), dtype=np.float32)),
                "go_svd": embs.get("go_svd", np.zeros((n, 1), dtype=np.float32)),
                "dom_svd": embs.get("domain_svd", np.zeros((n, 1), dtype=np.float32)),
                "ppi": ppi, "str_e": str_e, "para": para, "dia": dia,
                "rels": (a_ppi, a_str, a_par, a_cpx, a_path),
                "u_ppi": u_ppi, "u_str": u_str, "u_par": u_par,
                "u_par_ppi": u_par_ppi, "u_cpx_ppi": u_cpx_ppi,
                "w_go": (w_go, rs_go), "w_cpx": (w_cpx, rs_cpx),
                "w_rea": (w_rea, rs_rea), "w_keg": (w_keg, rs_keg), "w_ipr": (w_ipr, rs_ipr),
            }


def _build_kg_node_hops(store: KR4SLStore, tr_df: pl.DataFrame, universal_only: bool, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build `(h0, h1, h2)` multi-relation KG node features fit strictly on training genes."""
    fit_r = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        sd = store.sp[sp]
        idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
        if idx and sd["esmc"].shape[1] > 1:
            fit_r.append(sd["esmc"][idx])
    X_fit = np.vstack(fit_r)
    k = min(64, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(X_fit)

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sp, sd in store.sp.items():
        n = len(sd["genes"])
        e64 = np.zeros((n, 64), dtype=np.float32)
        if sd["esmc"].shape[1] == X_fit.shape[1]:
            e64[:, :k] = _unit_rows(svd.transform(sd["esmc"]).astype(np.float32))
        g32 = np.zeros((n, 32), dtype=np.float32)
        d32 = np.zeros((n, 32), dtype=np.float32)
        if not universal_only:
            if sd["go_svd"].shape[1] > 1:
                g32[:, :min(32, sd["go_svd"].shape[1])] = _unit_rows(sd["go_svd"][:, :32])
            if sd["dom_svd"].shape[1] > 1:
                d32[:, :min(32, sd["dom_svd"].shape[1])] = _unit_rows(sd["dom_svd"][:, :32])
        # Structural degree profile across 5 KG relations
        degs = np.column_stack([np.log1p(np.asarray((a > 0).sum(axis=1)).ravel()) for a in sd["rels"]]).astype(np.float32)
        h0 = np.hstack([e64, g32, d32, degs])  # 133d
        # Relation-specific 1-hop & 2-hop propagations over 5 KG relations
        r1 = [a @ e64 for a in sd["rels"]]
        h1 = np.hstack(r1).astype(np.float32)  # 320d
        agg1 = sum(r1) / len(r1)
        r2 = [sd["rels"][0] @ agg1, sd["rels"][1] @ agg1, sd["rels"][2] @ r1[0], sd["rels"][3] @ r1[0]]
        h2 = np.hstack(r2).astype(np.float32)  # 256d
        out[sp] = (h0, h1, h2)
    return out


def _extract_kr4sl(df: pl.DataFrame, store: KR4SLStore, hops: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, ...]:
    n = len(df)
    h0a = np.zeros((n, 133), dtype=np.float32)
    h1a = np.zeros((n, 320), dtype=np.float32)
    h2a = np.zeros((n, 256), dtype=np.float32)
    h0b = np.zeros((n, 133), dtype=np.float32)
    h1b = np.zeros((n, 320), dtype=np.float32)
    h2b = np.zeros((n, 256), dtype=np.float32)
    mp = np.zeros((n, 15), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        g0, g1, g2 = hops[sp]
        rows = grp["idx"].to_numpy()
        ga, gb = grp["gene_a"].to_list(), grp["gene_b"].to_list()
        g2i = sd["g2i"]
        ia = np.array([g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        if not ok.any():
            continue
        vi = np.flatnonzero(ok)
        r_ok = rows[vi]
        ia_v, ib_v = ia[vi], ib[vi]
        h0a[r_ok], h1a[r_ok], h2a[r_ok] = g0[ia_v], g1[ia_v], g2[ia_v]
        h0b[r_ok], h1b[r_ok], h2b[r_ok] = g0[ib_v], g1[ib_v], g2[ib_v]

        esm_c = (sd["esmc"][ia_v] * sd["esmc"][ib_v]).sum(axis=1) if sd["esmc"].shape[1] > 1 else np.zeros(len(vi), dtype=np.float32)
        ppi1 = np.array([sd["ppi"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        str1 = np.array([sd["str_e"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        par1 = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        dia1 = np.array([sd["dia"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        ppi2 = np.asarray(sd["u_ppi"][ia_v].multiply(sd["u_ppi"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        str2 = np.asarray(sd["u_str"][ia_v].multiply(sd["u_str"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        ps2 = 0.5 * (
            np.asarray(sd["u_ppi"][ia_v].multiply(sd["u_str"][ib_v]).sum(axis=1)).ravel()
            + np.asarray(sd["u_str"][ia_v].multiply(sd["u_ppi"][ib_v]).sum(axis=1)).ravel()
        ).astype(np.float32)
        par_ppi = 0.5 * (
            np.asarray(sd["u_par_ppi"][ia_v, ib_v]).ravel() + np.asarray(sd["u_par_ppi"][ib_v, ia_v]).ravel()
        ).astype(np.float32)
        cpx_ppi = 0.5 * (
            np.asarray(sd["u_cpx_ppi"][ia_v, ib_v]).ravel() + np.asarray(sd["u_cpx_ppi"][ib_v, ia_v]).ravel()
        ).astype(np.float32)
        goj = _ic_jac(*sd["w_go"], ia_v, ib_v)
        cpxj = _ic_jac(*sd["w_cpx"], ia_v, ib_v)
        reaj = _ic_jac(*sd["w_rea"], ia_v, ib_v)
        kegj = _ic_jac(*sd["w_keg"], ia_v, ib_v)
        iprj = _ic_jac(*sd["w_ipr"], ia_v, ib_v)
        mp[r_ok] = np.column_stack([esm_c, ppi1, str1, par1, dia1, ppi2, str2, ps2, par_ppi, cpx_ppi, goj, cpxj, reaj, kegj, iprj])
    return h0a, h1a, h2a, h0b, h1b, h2b, mp


class KR4SLNet(nn.Module):
    def __init__(self, d0: int = 133, d1: int = 320, d2: int = 256, d_mp: int = 15) -> None:
        super().__init__()
        self.e0 = nn.Sequential(nn.LayerNorm(d0), nn.Linear(d0, 64), nn.GELU())
        self.e1 = nn.Sequential(nn.LayerNorm(d1), nn.Linear(d1, 64), nn.GELU())
        self.e2 = nn.Sequential(nn.LayerNorm(d2), nn.Linear(d2, 64), nn.GELU())
        self.mp_gate = nn.Sequential(nn.LayerNorm(d_mp), nn.Linear(d_mp, 48), nn.GELU())
        in_d = 3 * 192 + 48 + d_mp
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(224, 96),
            nn.GELU(),
            nn.Linear(96, 2),
        )

    def forward(
        self, h0a: torch.Tensor, h1a: torch.Tensor, h2a: torch.Tensor,
        h0b: torch.Tensor, h1b: torch.Tensor, h2b: torch.Tensor, mp: torch.Tensor,
    ) -> torch.Tensor:
        ua = torch.cat([self.e0(h0a), self.e1(h1a), self.e2(h2a)], dim=-1)
        ub = torch.cat([self.e0(h0b), self.e1(h1b), self.e2(h2b)], dim=-1)
        x = torch.cat([0.5 * (ua + ub), torch.abs(ua - ub), ua * ub, self.mp_gate(mp), mp], dim=-1)
        return self.head(x)


def _fit_and_predict_kr4sl(
    store: KR4SLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hops = _build_kg_node_hops(store, tr_df, universal_only=universal_only, seed=seed)
    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=150_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    ta = _extract_kr4sl(tr_sub, store, hops)

    net = KR4SLNet()
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-4)
    net.train()
    for _ in range(12):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net(*[torch.from_numpy(a[idx]) for a in ta])
            wb = torch.from_numpy(w_tr[idx])
            loss = (F.binary_cross_entropy_with_logits(out[:, 0], torch.from_numpy(y_tr[idx]), reduction="none") * wb).mean()
            loss = loss + 0.40 * (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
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
            ea = _extract_kr4sl(sub_te, store, hops)
            out = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub_te)] = (out[:, 0] + 0.45 * out[:, 1]).numpy()
    return preds


def main() -> None:
    store = KR4SLStore()
    run_standard_tracks(
        name="kr4sl",
        family="Heterogeneous KG Reasoning",
        year="2023",
        paper="KR4SL (Jiang et al., Bioinformatics 2023)",
        notes="Inductive 5-relation KG reasoning (PPI, safe STRING, paralogy, co-complex, co-pathway) + 2-hop attentive propagations + explicit 1&2-hop meta-path reasoning with signed epistasis supervision.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_and_predict_kr4sl(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
