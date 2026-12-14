"""Tahoe-x1 3B + Arc PIE Perceiver-IO (2025-2026) on the SL benchmark.

Faithful multimodal Perceiver-IO gene latent bottleneck + perturbation FM architecture:
  - Per-gene modality token bank (`d=64`) with learned modality embeddings & presence masks:
      `tahoe_x1_3b` (human 3B perturbation FM), `esmc_6b`, `qwen3_4b_256`, `go_svd`,
      `domain_svd`, `ppi_emb`, `string_emb`, plus DepMap 26Q1 co-essentiality SVD (human).
  - Perceiver-IO latent bottleneck (`L=4` learned latents cross-attending over present
    modality tokens -> self-attention + SwiGLU FFN -> `z_g in R^96`) modulated via FiLM
    by cancer cell-line multi-omics & cell-state (`HumanCellContext`, PIE cell context).
  - Strictly symmetric pair interaction head predicting SL logit (BCE) + signed `-epistasis`
    (Huber), with human-only & species-local SVDs masked on `universal_only` tracks.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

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
import torch
import torch.nn.functional as F
from _common import run_standard_tracks, sample_signed_training_pairs
from sklearn.decomposition import TruncatedSVD
from torch import nn

from sl.data import ALL_SPECIES
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_human_cell_context,
    load_pair_edges,
    load_perturb_matrices,
)

torch.set_num_threads(8)

TOKEN_DIM = 64
NUM_LATENTS = 4
GENE_DIM = 96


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
    if d == dim:
        return m.astype(np.float32, copy=False)
    if d > dim:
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


def _edge_l2_csr(n: int, g2i: dict[str, int], edges: dict[tuple[str, str], float]) -> sp_mat.csr_matrix:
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
    rs = np.asarray(adj.multiply(adj).sum(axis=1)).ravel()
    inv = np.where(rs > 1e-12, 1.0 / np.sqrt(np.maximum(rs, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv) @ adj).tocsr()


class TahoePIEStore:
    def __init__(self) -> None:
        self.sp: dict[str, dict] = {}
        dm_mat_by_gene: dict[str, np.ndarray] = {}
        dm = load_perturb_matrices(["depmap_26q1"])["depmap_26q1"]
        dm_genes = dm["var"]["gene"].to_list()
        # The observation-by-gene matrix is memory mapped read-only.
        profiles = np.asarray(dm["X"], dtype=np.float32).T
        if profiles.ndim != 2 or profiles.shape[0] != len(dm_genes):
            raise ValueError("DepMap columns must match the gene registry")
        for gene, row in zip(dm_genes, profiles, strict=True):
            if gene is None or gene in dm_mat_by_gene:
                continue
            valid = np.isfinite(row)
            if valid.sum() < 10:
                continue
            centered = np.zeros_like(row)
            values = row[valid]
            centered[valid] = values - values.mean()
            norm = np.linalg.norm(centered)
            if norm > 1e-6:
                dm_mat_by_gene[gene] = centered / norm

        for sp in ALL_SPECIES:
            views = ["esmc_6b", "qwen3_4b_256", "go_svd", "domain_svd", "ppi_emb", "string_emb"]
            if sp == "human":
                views.insert(0, "tahoe_x1_3b")
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}
            tahoe, has_tahoe = _unit_rows(embs["tahoe_x1_3b"]) if ("tahoe_x1_3b" in embs) else (np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool))
            esmc, has_esmc = _unit_rows(embs.get("esmc_6b", np.zeros((n, 1), dtype=np.float32)))
            qwen, has_qwen = _unit_rows(_pad_or_trunc(embs.get("qwen3_4b_256", np.zeros((n, 256), dtype=np.float32)), 256))
            go_r, has_go = _unit_rows(_pad_or_trunc(embs.get("go_svd", np.zeros((n, 64), dtype=np.float32)), 64))
            dom_r, has_dom = _unit_rows(_pad_or_trunc(embs.get("domain_svd", np.zeros((n, 64), dtype=np.float32)), 64))
            ppi_r, has_ppi = _unit_rows(_pad_or_trunc(embs.get("ppi_emb", np.zeros((n, 64), dtype=np.float32)), 64))
            str_r, has_str = _unit_rows(_pad_or_trunc(embs.get("string_emb", np.zeros((n, 64), dtype=np.float32)), 64))

            if sp == "human":
                d_dm = profiles.shape[1]
                dm_raw = np.zeros((n, d_dm), dtype=np.float32)
                has_dm = np.zeros(n, dtype=bool)
                for i, g in enumerate(genes):
                    v = dm_mat_by_gene.get(g)
                    if v is not None:
                        dm_raw[i] = v
                        has_dm[i] = True
                if not has_dm.any():
                    raise ValueError("No usable DepMap profiles matched human gene identifiers")
            else:
                dm_raw = np.zeros((n, 1), dtype=np.float32)
                has_dm = np.zeros(n, dtype=bool)

            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            dia = load_pair_edges(sp, "diamond")
            self.sp[sp] = {
                "genes": genes, "g2i": g2i, "n": n,
                "tahoe": tahoe, "has_tahoe": has_tahoe,
                "esmc": esmc, "has_esmc": has_esmc,
                "qwen": qwen, "has_qwen": has_qwen,
                "go_r": go_r, "has_go": has_go,
                "dom_r": dom_r, "has_dom": has_dom,
                "ppi_r": ppi_r, "has_ppi": has_ppi,
                "str_r": str_r, "has_str": has_str,
                "dm_raw": dm_raw, "has_dm": has_dm,
                "ppi": ppi, "str_e": str_e, "para": para, "dia": dia,
                "ppi_l2": _edge_l2_csr(n, g2i, ppi),
                "str_l2": _edge_l2_csr(n, g2i, str_e),
                "go_csr": _set_csr(genes, load_gene_sets(sp, "go")),
                "cx_csr": _set_csr(genes, load_gene_sets(sp, "complexes")),
            }


def _fit_track_tokens(
    store: TahoePIEStore,
    tr_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Build leak-free `(N, 8, 64)` modality token inputs + `(N, 8)` presence masks per species."""
    tr_sps = sorted(tr_df["species"].unique().to_list())
    fit_idx_by_sp: dict[str, np.ndarray] = {}
    esmc_blocks: list[np.ndarray] = []
    for sp in tr_sps:
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        idx = np.array([sd["g2i"][g] for g in gs if g in sd["g2i"]], dtype=np.int32)
        fit_idx_by_sp[sp] = idx
        idx_e = idx[sd["has_esmc"][idx]]
        if len(idx_e) > 0 and sd["esmc"].shape[1] > 1:
            esmc_blocks.append(sd["esmc"][idx_e[:2500]])

    X_e = np.vstack(esmc_blocks)
    ke = min(64, X_e.shape[0] - 1, X_e.shape[1] - 1)
    svd_e = TruncatedSVD(n_components=ke, n_iter=3, random_state=seed).fit(X_e)

    # Human Tahoe-x1 3B 64d SVD + DepMap 64d SVD strictly on human train genes
    svd_tahoe = None
    svd_dm = None
    if not universal_only and "human" in fit_idx_by_sp and "human" in store.sp:
        sh = store.sp["human"]
        ih = fit_idx_by_sp["human"]
        ih_t = ih[sh["has_tahoe"][ih]]
        if len(ih_t) > 64 and sh["tahoe"].shape[1] > 64:
            svd_tahoe = TruncatedSVD(n_components=64, n_iter=3, random_state=seed + 1).fit(sh["tahoe"][ih_t])
        ih_d = ih[sh["has_dm"][ih]]
        if len(ih_d) > 64 and sh["dm_raw"].shape[1] > 64:
            svd_dm = TruncatedSVD(n_components=64, n_iter=3, random_state=seed + 2).fit(sh["dm_raw"][ih_d])

    # Shared 64d SVD on Qwen3-4B-256 strictly on train genes
    q_blocks = []
    for sp, idx in fit_idx_by_sp.items():
        sd = store.sp[sp]
        iq = idx[sd["has_qwen"][idx]]
        if len(iq) > 0:
            q_blocks.append(sd["qwen"][iq[:2500]])
    X_q = np.vstack(q_blocks)
    kq = min(64, X_q.shape[0] - 1, X_q.shape[1] - 1)
    svd_q = TruncatedSVD(n_components=kq, n_iter=3, random_state=seed + 3).fit(X_q)

    out: dict[str, dict[str, np.ndarray]] = {}
    for sp, sd in store.sp.items():
        n = sd["n"]
        toks = np.zeros((n, 8, 64), dtype=np.float32)
        pres = np.zeros((n, 8), dtype=bool)

        # Mod 0: Tahoe-x1 3B (human only, non-universal)
        if not universal_only and sp == "human" and svd_tahoe is not None:
            t64 = np.zeros((n, 64), dtype=np.float32)
            t64[sd["has_tahoe"]] = svd_tahoe.transform(sd["tahoe"][sd["has_tahoe"]]).astype(np.float32)
            t64, _ = _unit_rows(t64)
            toks[:, 0, :] = t64
            pres[:, 0] = sd["has_tahoe"]

        # Mod 1: ESM-C 6B (universal)
        if sd["esmc"].shape[1] == X_e.shape[1] and sd["has_esmc"].any():
            e64 = np.zeros((n, 64), dtype=np.float32)
            e64[sd["has_esmc"], :ke] = svd_e.transform(sd["esmc"][sd["has_esmc"]]).astype(np.float32)
            e64, _ = _unit_rows(e64)
            toks[:, 1, :] = e64
            pres[:, 1] = sd["has_esmc"]

        # Mod 2: Qwen3-4B-256 (universal)
        if sd["has_qwen"].any():
            q64 = np.zeros((n, 64), dtype=np.float32)
            q64[sd["has_qwen"], :kq] = svd_q.transform(sd["qwen"][sd["has_qwen"]]).astype(np.float32)
            q64, _ = _unit_rows(q64)
            toks[:, 2, :] = q64
            pres[:, 2] = sd["has_qwen"]

        # Mods 3..6: GO / Domain / PPI / STRING embeddings (masked in universal_only)
        if not universal_only:
            toks[:, 3, :] = sd["go_r"]
            pres[:, 3] = sd["has_go"]
            toks[:, 4, :] = sd["dom_r"]
            pres[:, 4] = sd["has_dom"]
            toks[:, 5, :] = sd["ppi_r"]
            pres[:, 5] = sd["has_ppi"]
            toks[:, 6, :] = sd["str_r"]
            pres[:, 6] = sd["has_str"]

        # Mod 7: DepMap 26Q1 co-essentiality profile (PIE human profile token)
        if not universal_only and sp == "human" and svd_dm is not None:
            d64 = np.zeros((n, 64), dtype=np.float32)
            d64[sd["has_dm"]] = svd_dm.transform(sd["dm_raw"][sd["has_dm"]]).astype(np.float32)
            d64, _ = _unit_rows(d64)
            toks[:, 7, :] = d64
            pres[:, 7] = sd["has_dm"]

        out[sp] = {"toks": toks, "pres": pres}
    return out


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int, drop: float = 0.15) -> None:
        super().__init__()
        self.gv = nn.Linear(d, 2 * d_ff)
        self.out = nn.Linear(d_ff, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.gv(x).chunk(2, dim=-1)
        return self.out(self.drop(F.silu(g) * v))


class TahoePIENet(nn.Module):
    """Perceiver-IO Gene Bottleneck + Cell-State FiLM + Symmetric Pair Head."""

    def __init__(self, n_mods: int = 8, d_tok: int = TOKEN_DIM, d_gene: int = GENE_DIM, d_pair: int = 16, d_ctx: int = 38) -> None:
        super().__init__()
        self.mod_projs = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_tok), nn.Linear(d_tok, d_tok), nn.GELU(), nn.Linear(d_tok, d_tok))
            for _ in range(n_mods)
        ])
        self.mod_type = nn.Parameter(torch.randn(1, n_mods, d_tok) * 0.02)
        self.latents = nn.Parameter(torch.randn(1, NUM_LATENTS, d_tok) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_tok, num_heads=4, dropout=0.1, batch_first=True)
        self.cn1 = nn.LayerNorm(d_tok)
        self.self_attn = nn.MultiheadAttention(d_tok, num_heads=4, dropout=0.1, batch_first=True)
        self.sn1 = nn.LayerNorm(d_tok)
        self.ffn = SwiGLU(d_tok, d_tok * 2, drop=0.15)
        self.sn2 = nn.LayerNorm(d_tok)
        self.gene_out = nn.Sequential(nn.Linear(NUM_LATENTS * d_tok, d_gene), nn.LayerNorm(d_gene))
        self.ctx_film = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 2 * d_gene))

        in_d = 3 * d_gene + d_pair + d_ctx
        self.pair_head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(224, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def encode_gene(self, toks: torch.Tensor, pres: torch.Tensor) -> torch.Tensor:
        # toks: (B, 8, 64), pres: (B, 8) bool
        bsz = toks.shape[0]
        proj = torch.stack([self.mod_projs[m](toks[:, m, :]) for m in range(toks.shape[1])], dim=1)
        kv = proj + self.mod_type
        # Safe key_padding_mask: if a gene has zero present modalities, unmask col 0 to avoid NaN softmax
        any_pres = pres.any(dim=1)
        safe_pres = pres.clone()
        if not any_pres.all():
            safe_pres[~any_pres, 0] = True
        kpm = ~safe_pres
        q = self.latents.expand(bsz, -1, -1)
        ca, _ = self.cross_attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        h = self.cn1(q + ca)
        sa, _ = self.self_attn(h, h, h, need_weights=False)
        h = self.sn1(h + sa)
        h = self.sn2(h + self.ffn(h))
        z = self.gene_out(h.flatten(1))
        return z * any_pres.float().unsqueeze(-1)

    def forward(
        self,
        ta: torch.Tensor,
        pa: torch.Tensor,
        tb: torch.Tensor,
        pb: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        za = self.encode_gene(ta, pa)
        zb = self.encode_gene(tb, pb)
        sc, sh = self.ctx_film(cf).chunk(2, dim=-1)
        g_sc = 1.0 + 0.25 * torch.tanh(sc)
        za = za * g_sc + 0.25 * sh
        zb = zb * g_sc + 0.25 * sh
        sym = torch.cat([0.5 * (za + zb), torch.abs(za - zb), za * zb, pf, cf], dim=-1)
        return self.pair_head(sym)


def _extract_batch(
    df: pl.DataFrame,
    store: TahoePIEStore,
    tok_pack: dict[str, dict[str, np.ndarray]],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    ta = np.zeros((n, 8, 64), dtype=np.float32)
    tb = np.zeros((n, 8, 64), dtype=np.float32)
    pa = np.zeros((n, 8), dtype=bool)
    pb = np.zeros((n, 8), dtype=bool)
    pf = np.zeros((n, 16), dtype=np.float32)
    d_ctx = 1 if universal_only else (HumanCellContext.PAIR_DIM + 24)
    cf = np.zeros((n, d_ctx), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        tp = tok_pack[sp]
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

        ta[r_ok], tb[r_ok] = tp["toks"][ia_v], tp["toks"][ib_v]
        pa[r_ok], pb[r_ok] = tp["pres"][ia_v], tp["pres"][ib_v]

        cos_t = ((sd["tahoe"][ia_v] * sd["tahoe"][ib_v]).sum(axis=1) * (sd["has_tahoe"][ia_v] & sd["has_tahoe"][ib_v])) if (not universal_only and sp == "human") else np.zeros(len(vi), dtype=np.float32)
        cos_e = (sd["esmc"][ia_v] * sd["esmc"][ib_v]).sum(axis=1) * (sd["has_esmc"][ia_v] & sd["has_esmc"][ib_v])
        cos_q = (sd["qwen"][ia_v] * sd["qwen"][ib_v]).sum(axis=1) * (sd["has_qwen"][ia_v] & sd["has_qwen"][ib_v])
        cos_g = (sd["go_r"][ia_v] * sd["go_r"][ib_v]).sum(axis=1) * (sd["has_go"][ia_v] & sd["has_go"][ib_v])
        cos_d = (sd["dom_r"][ia_v] * sd["dom_r"][ib_v]).sum(axis=1) * (sd["has_dom"][ia_v] & sd["has_dom"][ib_v])
        cos_pe = (sd["ppi_r"][ia_v] * sd["ppi_r"][ib_v]).sum(axis=1) * (sd["has_ppi"][ia_v] & sd["has_ppi"][ib_v])
        cos_se = (sd["str_r"][ia_v] * sd["str_r"][ib_v]).sum(axis=1) * (sd["has_str"][ia_v] & sd["has_str"][ib_v])
        cos_dm = ((sd["dm_raw"][ia_v] * sd["dm_raw"][ib_v]).sum(axis=1) * (sd["has_dm"][ia_v] & sd["has_dm"][ib_v])) if (not universal_only and sp == "human") else np.zeros(len(vi), dtype=np.float32)

        ppi1 = np.array([sd["ppi"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        str1 = np.array([sd["str_e"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        par1 = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        dia1 = np.array([sd["dia"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        ppi2 = np.asarray(sd["ppi_l2"][ia_v].multiply(sd["ppi_l2"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        str2 = np.asarray(sd["str_l2"][ia_v].multiply(sd["str_l2"][ib_v]).sum(axis=1)).ravel().astype(np.float32)

        go_csr, go_cnt = sd["go_csr"]
        gi = np.asarray(go_csr[ia_v].multiply(go_csr[ib_v]).sum(axis=1)).ravel().astype(np.float32)
        go_jac = gi / np.maximum(go_cnt[ia_v] + go_cnt[ib_v] - gi, 1.0)
        cx_csr, _ = sd["cx_csr"]
        sh_cx = (np.asarray(cx_csr[ia_v].multiply(cx_csr[ib_v]).sum(axis=1)).ravel() > 0).astype(np.float32)

        pf[r_ok] = np.column_stack([
            cos_t, cos_e, cos_q, cos_g, cos_d, cos_pe, cos_se, cos_dm,
            ppi1, ppi2, str1, str2, par1, dia1, go_jac, sh_cx,
        ])
        if not universal_only and sp == "human" and h_ctx is not None:
            pfc, stc = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
            cf[r_ok] = np.column_stack([pfc, stc[:, :24]])
    return ta, pa, tb, pb, pf, cf


def _fit_predict_tahoe_pie(
    store: TahoePIEStore,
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
    tok_pack = _fit_track_tokens(store, tr_df, universal_only=universal_only, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=130_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    ta, pa, tb, pb, pf, cf = _extract_batch(tr_sub, store, tok_pack, h_ctx, universal_only)

    net = TahoePIENet(d_pair=pf.shape[1], d_ctx=cf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-4)
    net.train()
    for _ in range(10):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            pa_b = torch.from_numpy(pa[idx])
            pb_b = torch.from_numpy(pb[idx])
            # Training-time modality dropout (keep >=1 active modality)
            drop_a = (torch.rand_like(pa_b.float()) > 0.15)
            drop_b = (torch.rand_like(pb_b.float()) > 0.15)
            pa_d = pa_b & drop_a
            pb_d = pb_b & drop_b
            pa_b = torch.where(pa_d.any(dim=1, keepdim=True), pa_d, pa_b)
            pb_b = torch.where(pb_d.any(dim=1, keepdim=True), pb_d, pb_b)

            out = net(
                torch.from_numpy(ta[idx]), pa_b,
                torch.from_numpy(tb[idx]), pb_b,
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
            sub_te = te_df.slice(s0, min(16384, len(te_df) - s0))
            ea = _extract_batch(sub_te, store, tok_pack, h_ctx, universal_only)
            out = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub_te)] = (out[:, 0] + 0.45 * out[:, 1]).numpy()
    return preds


def main() -> None:
    store = TahoePIEStore()
    run_standard_tracks(
        name="tahoe_pie",
        family="Perturbation FM + Perceiver-IO",
        year="2025-26",
        paper="Tahoe-x1 3B + Arc PIE (bioRxiv 2025-2026)",
        notes="Multimodal Perceiver-IO gene latent bottleneck over Tahoe-x1 3B, ESM-C 6B, Qwen3-4B, GO/Domain/PPI/STRING, DepMap co-essentiality, and cancer cell-line multi-omics FiLM with signed epistasis loss.",
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_tahoe_pie(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
