#!/usr/bin/env python3
"""ESM4SL (Yang et al., 2025) + Struct2SL — PLM + 3D Structure + Cancer Cell-Line Omics Cross-Attention.

Faithful to ESM4SL (2025) + Struct2SL (2025-2026):
  - Strictly excludes PPI, STRING, GO, and protein complexes.
  - Modalities: ESM-C 6B sequence embeddings, SaProt-1B 3D-structure-aware PLM embeddings,
    AlphaFold 3D geometry/confidence descriptors (`structure_af.parquet`, 17 features),
    sequence homology (Ensembl paralog & DIAMOND), plus cancer cell-line multi-omics
    (`HumanCellContext` expression, copy number, somatic mutation, cell state) fused with
    PLM + 3D-structure gene tokens via symmetric self/cross-attention (masked on `universal_only`).
  - Jointly predicts binary SL logit (BCE) and continuous signed `-epistasis` (Huber).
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
from sl.data import ALL_SPECIES, DATA_DIR
from sl.features import HumanCellContext, load_gene_embeddings, load_human_cell_context, load_pair_edges

torch.set_num_threads(8)

AF_COLS = [
    "n_res", "plddt_mean", "plddt_median", "frac_lt50", "frac_50_70", "frac_70_90",
    "frac_ge90", "longest_disordered", "n_conf_segments", "rg", "rg_norm",
    "asphericity", "mean_neighbors", "rel_contact_order", "frac_helix", "frac_strand", "frac_coil",
]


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


class ESM4SLStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        af_by_sp: dict[str, dict[str, np.ndarray]] = {}
        af_path = DATA_DIR / "features" / "structure_af.parquet"
        if af_path.exists():
            af_df = (
                pl.read_parquet(af_path)
                .select(["species", "gene_id", *AF_COLS])
                .group_by(["species", "gene_id"])
                .agg([pl.col(c).mean() for c in AF_COLS])
            )
            vals = af_df.select(AF_COLS).to_numpy().astype(np.float32)
            for i, (sp, gid) in enumerate(zip(af_df["species"].to_list(), af_df["gene_id"].to_list())):
                af_by_sp.setdefault(sp, {})[gid] = vals[i]

        for sp in ALL_SPECIES:
            genes, embs = load_gene_embeddings(sp, ["esmc_6b", "saprot_1b"])
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            esm, has_esm = _unit_rows(embs.get("esmc_6b", np.zeros((n, 1), dtype=np.float32)))
            sa, has_sa = _unit_rows(embs.get("saprot_1b", np.zeros((n, 1), dtype=np.float32)))
            af_raw = np.full((n, len(AF_COLS)), np.nan, dtype=np.float32)
            has_af = np.zeros(n, dtype=bool)
            sp_af = af_by_sp.get(sp, {})
            for i, g in enumerate(genes):
                v = sp_af.get(g)
                if v is not None:
                    af_raw[i] = v
                    has_af[i] = True
            self.sp[sp] = {
                "genes": genes, "g2i": g2i, "n": n,
                "esm": esm, "has_esm": has_esm,
                "sa": sa, "has_sa": has_sa,
                "af_raw": af_raw, "has_af": has_af,
                "para": load_pair_edges(sp, "paralog"),
                "dia": load_pair_edges(sp, "diamond"),
            }


def _fit_node_repr(store: ESM4SLStore, tr_df: pl.DataFrame, seed: int) -> dict[str, dict[str, np.ndarray]]:
    tr_sps = sorted(tr_df["species"].unique().to_list())
    esm_b, sa_b, af_b = [], [], []
    for sp in tr_sps:
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        idx = np.array([sd["g2i"][g] for g in gs if g in sd["g2i"]], dtype=np.int32)
        if len(idx) == 0:
            continue
        ie = idx[sd["has_esm"][idx]]
        if len(ie) > 0 and sd["esm"].shape[1] > 1:
            esm_b.append(sd["esm"][ie[:2500]])
        isa = idx[sd["has_sa"][idx]]
        if len(isa) > 0 and sd["sa"].shape[1] > 1:
            sa_b.append(sd["sa"][isa[:2500]])
        iaf = idx[sd["has_af"][idx]]
        if len(iaf) > 0:
            af_b.append(sd["af_raw"][iaf])

    Xe = np.vstack(esm_b)
    ke = min(64, Xe.shape[0] - 1, Xe.shape[1] - 1)
    svd_e = TruncatedSVD(n_components=ke, n_iter=3, random_state=seed).fit(Xe)

    Xs = np.vstack(sa_b)
    ks = min(64, Xs.shape[0] - 1, Xs.shape[1] - 1)
    svd_s = TruncatedSVD(n_components=ks, n_iter=3, random_state=seed + 1).fit(Xs)

    Xaf = np.vstack(af_b)
    af_mu = np.where(np.isfinite(np.nanmean(Xaf, axis=0)), np.nanmean(Xaf, axis=0), 0.0).astype(np.float32)
    af_sd = np.where(np.isfinite(np.nanstd(Xaf, axis=0)) & (np.nanstd(Xaf, axis=0) > 1e-5), np.nanstd(Xaf, axis=0), 1.0).astype(np.float32)

    out: dict[str, dict[str, np.ndarray]] = {}
    for sp, sd in store.sp.items():
        n = sd["n"]
        e64 = np.zeros((n, 64), dtype=np.float32)
        if sd["esm"].shape[1] == Xe.shape[1] and sd["has_esm"].any():
            e64[sd["has_esm"], :ke] = svd_e.transform(sd["esm"][sd["has_esm"]]).astype(np.float32)
            e64, _ = _unit_rows(e64)
        s64 = np.zeros((n, 64), dtype=np.float32)
        if sd["sa"].shape[1] == Xs.shape[1] and sd["has_sa"].any():
            s64[sd["has_sa"], :ks] = svd_s.transform(sd["sa"][sd["has_sa"]]).astype(np.float32)
            s64, _ = _unit_rows(s64)
        af_z = np.clip(np.nan_to_num((sd["af_raw"] - af_mu) / af_sd, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0) * sd["has_af"][:, None]
        g_feat = np.hstack([e64, sd["has_esm"][:, None], s64, sd["has_sa"][:, None], af_z, sd["has_af"][:, None]]).astype(np.float32)  # 148d
        out[sp] = {"g_feat": g_feat, "af_z": af_z.astype(np.float32)}
    return out


class ESM4SLCrossAttnNet(nn.Module):
    """ESM4SL sequence/3D-structure encoder with cancer cell-line omics cross-attention."""

    def __init__(self, d_gene: int = 148, d_pair: int = 13, d_ctx: int = 38) -> None:
        super().__init__()
        self.e_proj = nn.Sequential(nn.LayerNorm(65), nn.Linear(65, 64), nn.GELU())
        self.s_proj = nn.Sequential(nn.LayerNorm(65), nn.Linear(65, 64), nn.GELU())
        self.a_proj = nn.Sequential(nn.LayerNorm(18), nn.Linear(18, 64), nn.GELU())
        self.c_proj = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 64), nn.GELU())
        self.attn = nn.MultiheadAttention(64, num_heads=4, dropout=0.1, batch_first=True)
        self.anorm = nn.LayerNorm(64)
        self.gene_out = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU())

        self.bilin = nn.Linear(128, 32, bias=False)
        in_d = 3 * 128 + 32 + d_pair + d_ctx
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(224, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def _encode_one(self, x: torch.Tensor, c_tok: torch.Tensor) -> torch.Tensor:
        t_e = self.e_proj(x[:, :65])
        t_s = self.s_proj(x[:, 65:130])
        t_a = self.a_proj(x[:, 130:])
        toks = torch.stack([t_e, t_s, t_a, c_tok], dim=1)  # (B, 4, 64)
        ao, _ = self.attn(toks, toks, toks, need_weights=False)
        h = self.anorm(toks + ao)
        return self.gene_out(h.flatten(1))

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor, cf: torch.Tensor) -> torch.Tensor:
        ct = self.c_proj(cf)
        za = self._encode_one(xa, ct)
        zb = self._encode_one(xb, ct)
        bil = self.bilin(za) * self.bilin(zb)
        sym = torch.cat([0.5 * (za + zb), torch.abs(za - zb), za * zb, bil, pf, cf], dim=-1)
        return self.head(sym)


def _extract_esm4sl(
    df: pl.DataFrame,
    store: ESM4SLStore,
    nf: dict[str, dict[str, np.ndarray]],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    xa = np.zeros((n, 148), dtype=np.float32)
    xb = np.zeros((n, 148), dtype=np.float32)
    pf = np.zeros((n, 13), dtype=np.float32)
    d_ctx = 1 if universal_only else (HumanCellContext.PAIR_DIM + 24)
    cf = np.zeros((n, d_ctx), dtype=np.float32)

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

        gf = nf[sp]["g_feat"]
        afz = nf[sp]["af_z"]
        xa[r_ok], xb[r_ok] = gf[ia_v], gf[ib_v]

        be = (sd["has_esm"][ia_v] & sd["has_esm"][ib_v]).astype(np.float32)
        bs = (sd["has_sa"][ia_v] & sd["has_sa"][ib_v]).astype(np.float32)
        ba = (sd["has_af"][ia_v] & sd["has_af"][ib_v]).astype(np.float32)
        ce = be * (sd["esm"][ia_v] * sd["esm"][ib_v]).sum(axis=1)
        cs = bs * (sd["sa"][ia_v] * sd["sa"][ib_v]).sum(axis=1)
        afa, afb = afz[ia_v], afz[ib_v]
        af_n = np.maximum(np.linalg.norm(afa, axis=1) * np.linalg.norm(afb, axis=1), 1e-6)
        ca = ba * np.clip((afa * afb).sum(axis=1) / af_n, -1.0, 1.0)
        ss_l1 = np.where(ba > 0.5, np.abs(afa[:, 14:17] - afb[:, 14:17]).mean(axis=1), 1.0)
        len_d = np.where(ba > 0.5, np.abs(afa[:, 0] - afb[:, 0]), 1.0)
        par1 = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        dia1 = np.array([sd["dia"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        mseq = np.maximum(par1, dia1)

        pf[r_ok] = np.column_stack([
            be, ce, bs, cs, cs - ce, ba, ca, ss_l1, len_d,
            par1, (par1 > 0).astype(np.float32), dia1, mseq,
        ])
        if not universal_only and sp == "human" and h_ctx is not None:
            pfc, stc = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
            cf[r_ok] = np.column_stack([pfc, stc[:, :24]])
    return xa, xb, pf, cf


def _fit_predict_esm4sl(
    store: ESM4SLStore,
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
    nf = _fit_node_repr(store, tr_df, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=140_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf, cf = _extract_esm4sl(tr_sub, store, nf, h_ctx, universal_only)

    net = ESM4SLCrossAttnNet(d_gene=148, d_pair=pf.shape[1], d_ctx=cf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-4)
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
        for s0 in range(0, len(te_df), 32768):
            sub = te_df.slice(s0, min(32768, len(te_df) - s0))
            ea = _extract_esm4sl(sub, store, nf, h_ctx, universal_only)
            o = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    return preds


def main() -> None:
    store = ESM4SLStore()
    run_standard_tracks(
        name="esm4sl_struct",
        family="PLM + 3D Structure + Omics",
        year="2025",
        paper="ESM4SL (Yang et al., 2025) + Struct2SL",
        notes="Graph-free PLM + 3D structure (ESM-C 6B, SaProt-1B, AlphaFold geometry, homology) fused via cross-attention with cancer cell-line multi-omics and signed epistasis loss.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_esm4sl(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
