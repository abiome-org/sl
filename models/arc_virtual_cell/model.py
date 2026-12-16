"""Strictly graph-free Arc Virtual Cell (State SE-600M + Stack Large) data store and network.

Combines frozen precomputed Arc Institute State SE-600M (2048d) and Stack Large (1600d)
perturbation gene embeddings with leak-free cancer cell-line multi-omics (`HumanCellContext`):
  - Zero PPI, STRING, GO, complex, Reactome, or curated paralog edges.
  - Full-dimensional standardized gene embeddings fed directly into learned per-view
    `Linear -> LayerNorm -> SiLU` + residual `SkipBlock` encoders (no lossy SVD bottleneck).
  - Cell-state and per-gene multi-omics FiLM conditioning applied identically to both genes.
  - Strictly symmetric pair interaction layer combining `[0.5*(u_a+u_b), |u_a-u_b|, u_a*u_b]`,
    indefinite within-view and cross-view low-rank bilinear forms, and full-dimensional
    raw/centered cosine and L2 scalars.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import nn

from sl.features import HumanCellContext, load_gene_embeddings, load_human_cell_context

PAIR_SCALAR_DIM = 16
GENE_OMICS_DIM = 8
CELL_STATE_DIM = HumanCellContext.STATE_DIM
CELL_PAIR_DIM = HumanCellContext.PAIR_DIM


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(arr, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _standardize_view(
    raw: np.ndarray,
    has: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on training genes; return (standardized, centered_unit)."""
    vf = fit_mask & has
    if int(vf.sum()) > 8:
        ref = raw[vf]
        mu = ref.mean(axis=0, keepdims=True).astype(np.float32)
        sd = ref.std(axis=0, keepdims=True).astype(np.float32)
        active = sd > 1e-6
        med_sd = float(np.median(sd[active])) if np.any(active) else 1.0
        # Damp near-constant embedding coordinates so tiny noise dims do not explode.
        sd_floor = max(1e-4, 0.25 * med_sd)
        z = np.where(has[:, None] & active, (raw - mu) / np.maximum(sd, sd_floor), 0.0)
        z = np.clip(z, -6.0, 6.0).astype(np.float32)
    else:
        mu = np.zeros((1, raw.shape[1]), dtype=np.float32)
        z = np.where(has[:, None], raw, 0.0).astype(np.float32)

    cent, _ = _unit_rows(np.where(has[:, None], raw - mu, 0.0))
    return z, cent


@dataclass(frozen=True)
class ArcFoldViews:
    """Fold-specific standardized gene lookup tables (row 0 = missing-gene sentinel)."""

    g2i: dict[str, int]
    state_raw: np.ndarray
    state_cent: np.ndarray
    state_z: np.ndarray
    has_state: np.ndarray
    stack_raw: np.ndarray
    stack_cent: np.ndarray
    stack_z: np.ndarray
    has_stack: np.ndarray
    h_ctx: HumanCellContext


@dataclass(frozen=True)
class PairInputs:
    """Strictly feature-only pair tensors (never reads labels, epistasis, or fitness)."""

    ia: np.ndarray
    ib: np.ndarray
    c_row: np.ndarray
    pf: np.ndarray
    pfc: np.ndarray
    ga_omics: np.ndarray
    gb_omics: np.ndarray


class ArcStore:
    """Frozen human State SE-600M and Stack Large gene embedding store."""

    def __init__(self) -> None:
        genes, embs = load_gene_embeddings("human", ["state_se600m", "stack_large"])
        self.genes = genes
        self.g2i = {g: i + 1 for i, g in enumerate(genes)}

        state_unit, has_state = _unit_rows(embs["state_se600m"])
        stack_unit, has_stack = _unit_rows(embs["stack_large"])
        self.state_dim = int(state_unit.shape[1])
        self.stack_dim = int(stack_unit.shape[1])

        n_rows = len(genes) + 1
        self.state = np.zeros((n_rows, self.state_dim), dtype=np.float32)
        self.has_state = np.zeros(n_rows, dtype=bool)
        self.state[1:] = state_unit
        self.has_state[1:] = has_state

        self.stack = np.zeros((n_rows, self.stack_dim), dtype=np.float32)
        self.has_stack = np.zeros(n_rows, dtype=bool)
        self.stack[1:] = stack_unit
        self.has_stack[1:] = has_stack

    def prepare_fold_views(self, tr_genes: set[str]) -> ArcFoldViews:
        """Fit embedding standardization and cell-context projections strictly on `tr_genes`."""
        fit_mask = np.zeros(len(self.genes) + 1, dtype=bool)
        for i, g in enumerate(self.genes, start=1):
            if g in tr_genes:
                fit_mask[i] = True

        state_z, state_cent = _standardize_view(self.state, self.has_state, fit_mask)
        stack_z, stack_cent = _standardize_view(self.stack, self.has_stack, fit_mask)
        h_ctx = load_human_cell_context(tr_genes if len(tr_genes) >= 32 else None)

        return ArcFoldViews(
            g2i=self.g2i,
            state_raw=self.state,
            state_cent=state_cent,
            state_z=state_z,
            has_state=self.has_state.astype(np.float32),
            stack_raw=self.stack,
            stack_cent=stack_cent,
            stack_z=stack_z,
            has_stack=self.has_stack.astype(np.float32),
            h_ctx=h_ctx,
        )


def _extract_gene_omics(
    h_ctx: HumanCellContext,
    c_rows: np.ndarray,
    genes: list[str],
) -> np.ndarray:
    """Vectorized per-gene cell-line omics `(N, 8)` from `HumanCellContext`."""
    n = len(genes)
    out = np.zeros((n, GENE_OMICS_DIM), dtype=np.float32)
    if n == 0:
        return out

    has_c = c_rows > 0
    x0_rows = c_rows - 1
    out[:, 6] = has_c.astype(np.float32)

    ei = np.array([h_ctx.ex_g2i.get(g, -1) for g in genes], dtype=np.int32)
    ve = ei >= 0
    if ve.any():
        vi = np.flatnonzero(ve)
        pan = h_ctx.ex_pan[ei[vi]]
        val = pan.copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cv = h_ctx.ex_z[x0_rows[vi[hi]], ei[vi[hi]]]
            ok = np.isfinite(cv)
            val[hi[ok]] = cv[ok]
        out[vi, 0] = val
        out[vi, 1] = val - pan

    ci = np.array([h_ctx.cn_g2i.get(g, -1) for g in genes], dtype=np.int32)
    vc = ci >= 0
    if vc.any():
        vi = np.flatnonzero(vc)
        pan = h_ctx.cn_pan[ci[vi]]
        val = pan.copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cv = h_ctx.cn_z[x0_rows[vi[hi]], ci[vi[hi]]]
            ok = np.isfinite(cv)
            val[hi[ok]] = cv[ok]
        out[vi, 2] = val
        out[vi, 3] = val - pan

    if h_ctx.inact is not None and has_c.any():
        hi = np.flatnonzero(has_c)
        si = np.array([h_ctx.som_g2i.get(genes[i], -1) for i in hi], dtype=np.int32)
        ms = si >= 0
        if ms.any():
            sel = hi[ms]
            cr = x0_rows[sel]
            sc = si[ms]
            out[sel, 4] = (np.asarray(h_ctx.inact[cr, sc]).ravel() > 0).astype(np.float32)
            if h_ctx.mut is not None:
                out[sel, 5] = (np.asarray(h_ctx.mut[cr, sc]).ravel() > 0).astype(np.float32)

    out[:, 7] = (ve | vc).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _compute_pair_scalars(
    views: ArcFoldViews,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Compute strictly symmetric full-dim cosine/L2/availability pair scalars in chunks."""
    n = len(ia)
    pf = np.zeros((n, PAIR_SCALAR_DIM), dtype=np.float32)
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        a = ia[s0:s1]
        b = ib[s0:s1]

        hs_a = views.has_state[a]
        hs_b = views.has_state[b]
        hk_a = views.has_stack[a]
        hk_b = views.has_stack[b]
        bs = hs_a * hs_b
        bk = hk_a * hk_b

        cs_r = bs * np.einsum("ij,ij->i", views.state_raw[a], views.state_raw[b])
        cs_c = bs * np.einsum("ij,ij->i", views.state_cent[a], views.state_cent[b])
        l2_s_r = bs * np.sqrt(np.maximum(2.0 - 2.0 * cs_r, 0.0))
        l2_s_c = bs * np.sqrt(np.maximum(2.0 - 2.0 * cs_c, 0.0))

        ck_r = bk * np.einsum("ij,ij->i", views.stack_raw[a], views.stack_raw[b])
        ck_c = bk * np.einsum("ij,ij->i", views.stack_cent[a], views.stack_cent[b])
        l2_k_r = bk * np.sqrt(np.maximum(2.0 - 2.0 * ck_r, 0.0))
        l2_k_c = bk * np.sqrt(np.maximum(2.0 - 2.0 * ck_c, 0.0))

        both = bs * bk
        avail = bs + bk
        mean_c = np.where(avail > 0.0, (cs_c + ck_c) / np.maximum(avail, 1.0), 0.0)

        pf[s0:s1] = np.column_stack([
            bs,
            0.5 * (hs_a + hs_b),
            cs_r,
            cs_c,
            l2_s_r,
            l2_s_c,
            bk,
            0.5 * (hk_a + hk_b),
            ck_r,
            ck_c,
            l2_k_r,
            l2_k_c,
            both,
            both * (cs_c * ck_c),
            both * np.abs(cs_c - ck_c),
            mean_c,
        ])
    return np.nan_to_num(pf, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_pair_inputs(views: ArcFoldViews, df: pl.DataFrame) -> PairInputs:
    """Extract pair indices, full-dim similarity scalars, and cell-line multi-omics features."""
    ga = df["gene_a"].to_list()
    gb = df["gene_b"].to_list()
    ctxs = df["context"].to_list()

    ia = np.array([views.g2i.get(g, 0) for g in ga], dtype=np.int64)
    ib = np.array([views.g2i.get(g, 0) for g in gb], dtype=np.int64)
    pf = _compute_pair_scalars(views, ia, ib)
    pfc, _ = views.h_ctx.extract_pair_features(ctxs, ga, gb)
    c_row = views.h_ctx.resolve_rows(ctxs).astype(np.int64)
    ga_omics = _extract_gene_omics(views.h_ctx, c_row, ga)
    gb_omics = _extract_gene_omics(views.h_ctx, c_row, gb)
    return PairInputs(
        ia=ia,
        ib=ib,
        c_row=c_row,
        pf=pf,
        pfc=pfc.astype(np.float32, copy=False),
        ga_omics=ga_omics,
        gb_omics=gb_omics,
    )


class ViewEncoder(nn.Module):
    """Per-view encoder mapping full raw virtual-cell embeddings into latent gene space."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        out_dim: int = 128,
        in_dropout: float = 0.25,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(in_dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.skip = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.norm(h + self.skip(h))
        return h * mask


class SymmetricBilinear(nn.Module):
    """Strictly symmetric indefinite low-rank bilinear interaction bank."""

    def __init__(self, d_a: int, d_b: int, n_heads: int = 16, rank: int = 12) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.rank = rank
        self.scale = 0.5 / math.sqrt(rank)
        self.proj_p = nn.Linear(d_a, n_heads * rank, bias=False)
        self.proj_q = nn.Linear(d_b, n_heads * rank, bias=False)

    def forward(
        self,
        ua_1: torch.Tensor,
        ub_1: torch.Tensor,
        ua_2: torch.Tensor,
        ub_2: torch.Tensor,
    ) -> torch.Tensor:
        bsz = ua_1.shape[0]
        p_a = self.proj_p(ua_1).view(bsz, self.n_heads, self.rank)
        q_b = self.proj_q(ub_2).view(bsz, self.n_heads, self.rank)
        p_b = self.proj_p(ub_1).view(bsz, self.n_heads, self.rank)
        q_a = self.proj_q(ua_2).view(bsz, self.n_heads, self.rank)
        return self.scale * ((p_a * q_b).sum(dim=-1) + (p_b * q_a).sum(dim=-1))


class ArcVCNet(nn.Module):
    """Dual-FM virtual-cell interaction network with cell-state FiLM and indefinite bilinears."""

    def __init__(
        self,
        state_dim: int = 2048,
        stack_dim: int = 1600,
        d_pair: int = PAIR_SCALAR_DIM,
        d_pair_ctx: int = CELL_PAIR_DIM,
        d_cell_state: int = CELL_STATE_DIM,
        d_gene_omics: int = GENE_OMICS_DIM,
        d_view: int = 128,
        n_bil_heads: int = 16,
        bil_rank: int = 12,
    ) -> None:
        super().__init__()
        self.d_view = d_view
        self.enc_state = ViewEncoder(state_dim, hidden_dim=256, out_dim=d_view)
        self.enc_stack = ViewEncoder(stack_dim, hidden_dim=256, out_dim=d_view)

        film_in = d_cell_state + d_gene_omics
        self.ctx_film = nn.Sequential(
            nn.LayerNorm(film_in),
            nn.Linear(film_in, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 4 * d_view),
        )

        self.bil_s = SymmetricBilinear(d_view, d_view, n_heads=n_bil_heads, rank=bil_rank)
        self.bil_k = SymmetricBilinear(d_view, d_view, n_heads=n_bil_heads, rank=bil_rank)
        self.bil_x = SymmetricBilinear(d_view, d_view, n_heads=n_bil_heads, rank=bil_rank)

        u_dim = 2 * d_view
        in_d = 3 * u_dim + 3 * n_bil_heads + d_pair + d_pair_ctx + d_cell_state
        self.head_in = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 384),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.head_res = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(384, 384),
            nn.Dropout(0.15),
        )
        # Outputs: [sl_logit, signed_neg_epistasis, aux_polarity_logit]
        self.head_out = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 3),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        # Start FiLM modulation near identity for stable early optimization.
        film_last = self.ctx_film[-1]
        if isinstance(film_last, nn.Linear):
            film_last.weight.data.mul_(0.1)

    def encode_gene(
        self,
        s_raw: torch.Tensor,
        k_raw: torch.Tensor,
        has_s: torch.Tensor,
        has_k: torch.Tensor,
        g_omics: torch.Tensor,
        cell_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.enc_state(s_raw, has_s)
        k = self.enc_stack(k_raw, has_k)
        u = torch.cat([s, k], dim=-1)

        c_in = torch.cat([cell_state, g_omics], dim=-1)
        scale, shift = self.ctx_film(c_in).chunk(2, dim=-1)
        gamma = 1.0 + 0.5 * torch.tanh(scale)
        beta = 0.25 * shift

        view_mask = torch.cat([has_s.expand_as(s), has_k.expand_as(k)], dim=-1)
        u = (u * gamma + beta) * view_mask
        s_mod, k_mod = u.chunk(2, dim=-1)
        return s_mod, k_mod, u

    def forward(
        self,
        sa_raw: torch.Tensor,
        sb_raw: torch.Tensor,
        ka_raw: torch.Tensor,
        kb_raw: torch.Tensor,
        has_sa: torch.Tensor,
        has_sb: torch.Tensor,
        has_ka: torch.Tensor,
        has_kb: torch.Tensor,
        ga_omics: torch.Tensor,
        gb_omics: torch.Tensor,
        cell_state: torch.Tensor,
        pf: torch.Tensor,
        pfc: torch.Tensor,
    ) -> torch.Tensor:
        sa, ka, ua = self.encode_gene(sa_raw, ka_raw, has_sa, has_ka, ga_omics, cell_state)
        sb, kb, ub = self.encode_gene(sb_raw, kb_raw, has_sb, has_kb, gb_omics, cell_state)

        bil_s = self.bil_s(sa, sb, sa, sb)
        bil_k = self.bil_k(ka, kb, ka, kb)
        bil_x = self.bil_x(sa, sb, ka, kb)

        sym = torch.cat(
            [
                0.5 * (ua + ub),
                torch.abs(ua - ub),
                ua * ub,
                bil_s,
                bil_k,
                bil_x,
                pf,
                pfc,
                cell_state,
            ],
            dim=-1,
        )
        h = self.head_in(sym)
        h = h + self.head_res(h)
        return self.head_out(h)
