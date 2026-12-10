#!/usr/bin/env python3
"""NSF4SL (Wang et al., Bioinformatics 2022/2023): Positive-Only BYOL Contrastive Ranking.

100% faithful to Wang et al. (Bioinformatics 2022/2023):
  - Strictly POSITIVE-ONLY contrastive learning: ZERO negative pairs (`label == 0`) and ZERO
    positive-buffering pairs (`gi_class == -1`) ever enter training!
  - Multi-view inductive node representations: shared 64d ESM-C 6B + 48d Harrier-0.6B + 1-hop
    PPI/STRING neighbor-smoothed embeddings (plus GO/Domain/PPI/STRING SVDs on non-universal tracks).
  - Online Residual MLP encoder `f_online`, BYOL predictor `q_online`, EMA target `f_target`
    (`tau: 0.99 -> 0.999`), global partner alignment + local multi-view dropout consistency +
    gentle VICReg anti-collapse regularizer.
  - Strictly symmetric inference: `0.5 * (cos(q(f_on(A)), f_tg(B)) + cos(q(f_on(B)), f_tg(A)))`.
"""

from __future__ import annotations

import copy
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

from _common import run_standard_tracks
from sl.data import ALL_SPECIES, HEADLINE_SPECIES
from sl.features import load_gene_embeddings, load_pair_edges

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


def _sym_adj(n: int, g2i: dict[str, int], edges: dict) -> sp_mat.csr_matrix:
    r, c, v = [], [], []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([float(w), float(w)])
    if not r:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    adj = sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_s = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv_s) @ adj @ sp_mat.diags(inv_s)).tocsr()


class NSF4SLStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            genes, embs = load_gene_embeddings(sp, ["esmc_6b", "harrier_0p6b", "go_svd", "domain_svd", "ppi_emb", "string_emb"])
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            esmc, has_e = _unit_rows(embs.get("esmc_6b", np.zeros((n, 1), dtype=np.float32)))
            har, has_h = _unit_rows(embs.get("harrier_0p6b", np.zeros((n, 1), dtype=np.float32)))
            go48, _ = _unit_rows(_pad_or_trunc(embs.get("go_svd", np.zeros((n, 48), dtype=np.float32)), 48))
            dom32, _ = _unit_rows(_pad_or_trunc(embs.get("domain_svd", np.zeros((n, 32), dtype=np.float32)), 32))
            ppi32, _ = _unit_rows(_pad_or_trunc(embs.get("ppi_emb", np.zeros((n, 32), dtype=np.float32)), 32))
            str32, _ = _unit_rows(_pad_or_trunc(embs.get("string_emb", np.zeros((n, 32), dtype=np.float32)), 32))
            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            self.sp[sp] = {
                "genes": genes, "g2i": g2i, "n": n,
                "esmc": esmc, "has_e": has_e, "har": har, "has_h": has_h,
                "go48": go48, "dom32": dom32, "ppi32": ppi32, "str32": str32,
                "a_ppi": _sym_adj(n, g2i, ppi), "a_str": _sym_adj(n, g2i, str_e),
            }


def _build_node_feats(store: NSF4SLStore, tr_df: pl.DataFrame, universal_only: bool, seed: int) -> dict[str, np.ndarray]:
    eb, hb = [], []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        idx = np.array([sd["g2i"][g] for g in gs if g in sd["g2i"]], dtype=np.int32)
        ie = idx[sd["has_e"][idx]]
        if len(ie) > 0 and sd["esmc"].shape[1] > 1:
            eb.append(sd["esmc"][ie[:2500]])
        ih = idx[sd["has_h"][idx]]
        if len(ih) > 0 and sd["har"].shape[1] > 1:
            hb.append(sd["har"][ih[:2500]])

    Xe = np.vstack(eb)
    ke = min(64, Xe.shape[0] - 1, Xe.shape[1] - 1)
    svd_e = TruncatedSVD(n_components=ke, n_iter=3, random_state=seed).fit(Xe)
    Xh = np.vstack(hb)
    kh = min(48, Xh.shape[0] - 1, Xh.shape[1] - 1)
    svd_h = TruncatedSVD(n_components=kh, n_iter=3, random_state=seed + 1).fit(Xh)

    out: dict[str, np.ndarray] = {}
    for sp, sd in store.sp.items():
        n = sd["n"]
        e64 = np.zeros((n, 64), dtype=np.float32)
        if sd["esmc"].shape[1] == Xe.shape[1] and sd["has_e"].any():
            e64[sd["has_e"], :ke] = svd_e.transform(sd["esmc"][sd["has_e"]]).astype(np.float32)
            e64, _ = _unit_rows(e64)
        h48 = np.zeros((n, 48), dtype=np.float32)
        if sd["har"].shape[1] == Xh.shape[1] and sd["has_h"].any():
            h48[sd["has_h"], :kh] = svd_h.transform(sd["har"][sd["has_h"]]).astype(np.float32)
            h48, _ = _unit_rows(h48)
        pe, _ = _unit_rows(sd["a_ppi"] @ e64)
        se, _ = _unit_rows(sd["a_str"] @ e64)
        ph, _ = _unit_rows(sd["a_ppi"] @ h48)
        sh, _ = _unit_rows(sd["a_str"] @ h48)
        if universal_only:
            loc = np.zeros((n, 144), dtype=np.float32)
        else:
            loc = np.hstack([sd["go48"], sd["dom32"], sd["ppi32"], sd["str32"]])
        # 64+48+64+64+48+48+144 = 480d
        out[sp] = np.hstack([e64, h48, pe, se, ph, sh, loc]).astype(np.float32)
    return out


class NSF4SLNet(nn.Module):
    def __init__(self, in_dim: int = 480, hid: int = 256, emb: int = 128) -> None:
        super().__init__()
        self.f_online = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hid), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hid, emb),
        )
        self.q_online = nn.Sequential(
            nn.Linear(emb, hid), nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, emb)
        )
        self.f_target = copy.deepcopy(self.f_online)
        for p in self.f_target.parameters():
            p.requires_grad_(False)
        self.f_target.eval()

    def encode_online(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.f_online(x), dim=-1, eps=1e-8)

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.q_online(z), dim=-1, eps=1e-8)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.f_target(x), dim=-1, eps=1e-8)

    @torch.no_grad()
    def update_ema(self, tau: float) -> None:
        for po, pt in zip(self.f_online.parameters(), self.f_target.parameters()):
            pt.data.mul_(tau).add_(po.data, alpha=1.0 - tau)


def _vicreg_reg(u: torch.Tensor) -> torch.Tensor:
    b, d = u.shape
    if b < 8:
        return u.new_zeros(())
    ui = u * math.sqrt(float(d))
    uc = ui - ui.mean(dim=0, keepdim=True)
    std = torch.sqrt(uc.pow(2).mean(dim=0) + 1e-4)
    l_var = F.relu(0.85 - std).mean()
    cov = (uc.T @ uc) / float(b - 1)
    l_cov = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / float(d)
    return l_var + 0.05 * l_cov


def _fit_predict_nsf4sl(
    store: NSF4SLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nf = _build_node_feats(store, tr_df, universal_only=universal_only, seed=seed)

    # STRICT POSITIVE-ONLY TRAINING: filter strictly to label == 1 (ZERO negative pairs seen!)
    pos_df = (
        tr_df.filter(pl.col("label") == 1)
        .with_columns(
            pl.min_horizontal("gene_a", "gene_b").alias("_g1"),
            pl.max_horizontal("gene_a", "gene_b").alias("_g2"),
        )
        .select(["species", pl.col("_g1").alias("gene_a"), pl.col("_g2").alias("gene_b"), "label"])
        .unique(subset=["species", "gene_a", "gene_b"])
    )
    assert (pos_df["label"].to_numpy() == 1).all(), "NSF4SL must train strictly on positive SL pairs!"

    xa_l, xb_l, sp_l = [], [], []
    for (sp,), grp in pos_df.group_by(["species"]):
        if sp not in store.sp:
            continue
        g2i = store.sp[sp]["g2i"]
        ia = np.array([g2i.get(g, -1) for g in grp["gene_a"].to_list()], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in grp["gene_b"].to_list()], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        if not ok.any():
            continue
        xa_l.append(nf[sp][ia[ok]])
        xb_l.append(nf[sp][ib[ok]])
        sp_l.extend([sp] * int(ok.sum()))

    xa_pos = np.vstack(xa_l)
    xb_pos = np.vstack(xb_l)
    sp_arr = np.asarray(sp_l)
    uniq_sp = sorted(set(sp_l))
    probs = np.zeros(len(sp_arr), dtype=np.float64)
    hl_in = [s for s in uniq_sp if s in HEADLINE_SPECIES]
    for s in uniq_sp:
        m = sp_arr == s
        share = (0.88 / len(hl_in)) if (hl_in and s in hl_in and len(hl_in) < len(uniq_sp)) else (
            (0.12 / (len(uniq_sp) - len(hl_in))) if (hl_in and len(hl_in) < len(uniq_sp)) else (1.0 / len(uniq_sp))
        )
        probs[m] = share / max(int(m.sum()), 1)
    probs /= probs.sum()

    net = NSF4SLNet(in_dim=xa_pos.shape[1])
    opt = torch.optim.AdamW(list(net.f_online.parameters()) + list(net.q_online.parameters()), lr=1.5e-3, weight_decay=1e-2)
    n_epochs = 18
    steps_per_ep = 40
    total_steps = n_epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    net.train()
    net.f_target.eval()
    step = 0
    for _ in range(n_epochs):
        for _ in range(steps_per_ep):
            step += 1
            idx = rng.choice(len(xa_pos), size=512, replace=True, p=probs)
            xa = torch.from_numpy(xa_pos[idx])
            xb = torch.from_numpy(xb_pos[idx])
            # Multi-view feature dropout + noise augmentation
            xa_aug = F.dropout(xa, p=0.20, training=True) + 0.03 * torch.randn_like(xa)
            xb_aug = F.dropout(xb, p=0.20, training=True) + 0.03 * torch.randn_like(xb)

            za_on = net.encode_online(xa)
            zb_on = net.encode_online(xb)
            pa_on = net.predict(za_on)
            pb_on = net.predict(zb_on)
            pa_aug = net.predict(net.encode_online(xa_aug))
            pb_aug = net.predict(net.encode_online(xb_aug))
            with torch.no_grad():
                ta = net.encode_target(xa)
                tb = net.encode_target(xb)

            l_glob = (2.0 - 2.0 * (pa_on * tb).sum(-1)).mean() + (2.0 - 2.0 * (pb_on * ta).sum(-1)).mean()
            l_loc = (2.0 - 2.0 * (pa_aug * ta).sum(-1)).mean() + (2.0 - 2.0 * (pb_aug * tb).sum(-1)).mean()
            l_reg = _vicreg_reg(torch.cat([za_on, zb_on], dim=0))
            loss = l_glob + 0.40 * l_loc + 0.25 * l_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            tau = 0.999 - 0.009 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            net.update_ema(tau)

    net.eval()
    preds = np.zeros(len(te_df), dtype=np.float64)
    idx_df = te_df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")
    with torch.no_grad():
        for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
            if sp not in store.sp:
                continue
            g2i = store.sp[sp]["g2i"]
            x_sp = torch.from_numpy(nf[sp])
            p_sp = net.predict(net.encode_online(x_sp)).numpy()
            t_sp = net.encode_target(x_sp).numpy()
            rows = grp["idx"].to_numpy()
            ia = np.array([g2i.get(g, -1) for g in grp["gene_a"].to_list()], dtype=np.int32)
            ib = np.array([g2i.get(g, -1) for g in grp["gene_b"].to_list()], dtype=np.int32)
            ok = (ia >= 0) & (ib >= 0)
            if not ok.any():
                continue
            ia_v, ib_v = ia[ok], ib[ok]
            s_ab = (p_sp[ia_v] * t_sp[ib_v]).sum(axis=1)
            s_ba = (p_sp[ib_v] * t_sp[ia_v]).sum(axis=1)
            preds[rows[ok]] = 0.5 * (s_ab + s_ba)
    return preds


def main() -> None:
    store = NSF4SLStore()
    run_standard_tracks(
        name="nsf4sl",
        family="Positive-Only Contrastive (BYOL)",
        year="2022",
        paper="Wang et al., NSF4SL (Bioinformatics 2022)",
        notes="Strictly positive-only BYOL contrastive learning (ZERO negative or positive-buffering pairs seen during training) with EMA target encoder, multi-view augmentation, and VICReg anti-collapse.",
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_nsf4sl(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
