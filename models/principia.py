"""Principia: Scalable Non-Token Continuous Cell-State Perturbation World Model for SLB 1."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.ancestry import (
    build_loao_splits,
    build_msk_paralog_clinical_pairs,
    evaluate_loao,
    evaluate_msk_clinical_paralog,
)
from sl.corpus import (
    MODE_KO,
    NUM_MODES,
    PAIR_FEAT_DIM,
    SP_TO_ID,
    SPECIES_LIST,
    PrincipiaUniverse,
    build_principia_cache,
)
from sl.data import HEADLINE_SPECIES, REPO_ROOT, load_split
from sl.env import LatentEpistasisEnv
from sl.eval import evaluate, save_result

RESULTS_DIR = REPO_ROOT / "results"
LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class PrincipiaConfig:
    size: str
    n_slots: int
    d_model: int
    n_layers: int
    n_steps: int
    n_heads: int
    d_ff: int
    dropout: float = 0.10
    batch_size: int = 1024
    lr: float = 8e-4
    weight_decay: float = 0.05
    input_noise: float = 0.05
    sl_backbone_lr: float = 4e-5
    sl_sp_wd: float = 0.10


CONFIGS: dict[str, PrincipiaConfig] = {
    "xs": PrincipiaConfig(
        size="xs", n_slots=16, d_model=128, n_layers=1, n_steps=4, n_heads=4, d_ff=384,
        dropout=0.08, batch_size=1024, lr=1.6e-3, weight_decay=0.04, input_noise=0.04,
        sl_backbone_lr=1.0e-4, sl_sp_wd=0.02,
    ),
    "s": PrincipiaConfig(
        size="s", n_slots=32, d_model=320, n_layers=2, n_steps=6, n_heads=8, d_ff=960,
        dropout=0.10, batch_size=1024, lr=8e-4, weight_decay=0.05, input_noise=0.05,
        sl_backbone_lr=1.0e-4, sl_sp_wd=0.02,
    ),
    "m": PrincipiaConfig(
        size="m", n_slots=48, d_model=640, n_layers=4, n_steps=4, n_heads=10, d_ff=1920,
        dropout=0.10, batch_size=512, lr=4e-4, weight_decay=0.05, input_noise=0.06,
        sl_backbone_lr=1.0e-4, sl_sp_wd=0.02,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d = d
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.d,), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CellStateBlock(nn.Module):
    """Continuous cell-state block: FiLM intervention + fused p_diff attention + triangular mixing + SwiGLU."""

    def __init__(self, d: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = RMSNorm(d)
        self.film = nn.Linear(d, 3 * d)
        # Single fused Q1,Q2,K1,K2,V projection; p_diff halves V-matmuls and avoids FlashAttn overhead on M=16..48
        self.qkv = nn.Linear(d, 5 * d, bias=False)
        self.diff_lambda = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.15))
        self.o_proj = nn.Linear(d, d, bias=False)

        r = max(32, d // 4)
        self.norm_tri = RMSNorm(d)
        self.tri_lr = nn.Linear(d, 2 * r, bias=False)
        self.tri_g = nn.Linear(d, d, bias=False)
        self.tri_o = nn.Linear(r, d, bias=False)

        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor, u_cond: torch.Tensor) -> torch.Tensor:
        b, m, d = z.shape
        scale, shift, gate = self.film(u_cond).chunk(3, dim=-1)
        h = self.norm1(z) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        q1, q2, k1, k2, v = self.qkv(h).chunk(5, dim=-1)
        q = torch.cat([q1, q2], dim=-1).view(b, m, 2 * self.n_heads, self.hd).transpose(1, 2)
        k = torch.cat([k1, k2], dim=-1).view(b, m, 2 * self.n_heads, self.hd).transpose(1, 2)
        vv = v.view(b, m, self.n_heads, self.hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        p1, p2 = torch.softmax(scores, dim=-1).chunk(2, dim=1)
        p_diff = p1 - torch.sigmoid(self.diff_lambda) * p2
        attn = torch.matmul(p_diff, vv).transpose(1, 2).reshape(b, m, d)
        z = z + torch.tanh(gate).unsqueeze(1) * self.drop(self.o_proj(attn))

        ht = self.norm_tri(z)
        lt, rt = self.tri_lr(ht).chunk(2, dim=-1)
        aff = torch.softmax(torch.bmm(lt, rt.transpose(1, 2)) * (lt.shape[-1] ** -0.5), dim=-1)
        z = z + torch.sigmoid(self.tri_g(ht)) * self.drop(self.tri_o(torch.bmm(aff, lt) * torch.sigmoid(rt)))

        return z + self.drop(self.ffn(self.norm2(z)))


class PrincipiaModel(nn.Module):
    """Unified continuous cell-state perturbation world model and compositional SL predictor."""

    def __init__(
        self,
        cfg: PrincipiaConfig,
        d_univ: int,
        d_spec: int,
        n_contexts: int,
        n_corpora: int,
        n_viab: int,
        d_pair: int = PAIR_FEAT_DIM,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        m = cfg.n_slots

        self.univ_enc = nn.Sequential(
            nn.Linear(d_univ, d),
            RMSNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )
        self.spec_enc = nn.Sequential(
            nn.Linear(d_spec, d),
            RMSNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )
        self.op_proj = nn.Sequential(RMSNorm(d), nn.Linear(d, d))
        self.readout_proj = nn.Sequential(RMSNorm(d), nn.Linear(d, d))

        self.z0_slots = nn.Parameter(torch.randn(1, m, d) * 0.02)
        self.species_emb = nn.Embedding(len(SPECIES_LIST), d)
        self.corpus_emb = nn.Embedding(max(64, n_corpora + 4), d)
        self.ctx_emb = nn.Embedding(max(128, n_contexts + 4), d)
        self.mode_emb = nn.Embedding(NUM_MODES, d)
        self.dose_proj = nn.Linear(1, d)
        self.ctx_to_z0 = nn.Linear(d, 2 * d)

        self.step_emb = nn.Parameter(torch.randn(cfg.n_steps, d) * 0.02)
        self.blocks = nn.ModuleList([
            CellStateBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)
        ])
        self.z_final_norm = RMSNorm(d)

        # Multi-slot attentive pooling + factorized Tensor-Core GEMM full-transcriptome readout decoder
        self.slot_reduce = nn.Linear(2 * d, d, bias=False)
        self.pool_logits = nn.Linear(d, 4)
        self.cell_norm = RMSNorm(4 * d)
        self.cell_proj = nn.Linear(4 * d, d, bias=False)
        self.cell_to_mu = nn.Linear(d, d, bias=False)
        self.cell_to_lv = nn.Linear(d, d, bias=False)
        self.cell_mu_bias = nn.Linear(d, 1)
        self.cell_lv_bias = nn.Linear(d, 1)
        self.q_to_mu = nn.Linear(d, d, bias=False)
        self.q_to_lv = nn.Linear(d, d, bias=False)
        self.q_mu_bias = nn.Linear(d, 1)
        self.q_lv_bias = nn.Linear(d, 1)

        self.viab_corpus_emb = nn.Embedding(max(16, n_viab + 2), d)
        self.viab_ctx_emb = nn.Embedding(256, d)
        self.viab_head = nn.Sequential(
            RMSNorm(2 * d),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )
        self.energy_head = nn.Sequential(
            RMSNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Coordinate-free rotation-invariant head (16 world-model geometry scalars + 20 pair features)
        # Prevents high-d yeast coordinate overfitting on cross-species zero-shot transfer
        inv_in = 16 + d_pair
        self.inv_skip = nn.Linear(inv_in, 2)
        self.inv_sl_head = nn.Sequential(
            nn.Linear(inv_in, 128),
            RMSNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            RMSNorm(64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 2),
        )
        # Compact low-rank latent residual added only for supervised multi-species CV3
        self.latent_sl_proj = nn.Sequential(
            nn.Linear(7 * d, 64),
            RMSNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.cv3_sl_head = nn.Sequential(
            nn.Linear(64 + inv_in, 128),
            RMSNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            RMSNorm(64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 2),
        )

    def sl_head_parameters(self, universal_only: bool = False) -> list[nn.Parameter]:
        params = list(self.inv_skip.parameters()) + list(self.inv_sl_head.parameters())
        if not universal_only:
            params += list(self.latent_sl_proj.parameters()) + list(self.cv3_sl_head.parameters())
        return params

    def encode_genes(
        self,
        x_u: torch.Tensor,
        x_s: torch.Tensor,
        universal_only: bool = False,
        noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and noise_std > 0.0:
            x_u = x_u + torch.randn_like(x_u) * noise_std
            if not universal_only:
                x_s = x_s + torch.randn_like(x_s) * noise_std
        h = self.univ_enc(x_u)
        if not universal_only:
            h = h + self.spec_enc(x_s)
        return self.op_proj(h), self.readout_proj(h)

    def basal_state(
        self,
        species_id: torch.Tensor,
        corpus_id: torch.Tensor | None = None,
        ctx_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.species_emb(species_id)
        if corpus_id is not None:
            c = c + self.corpus_emb(corpus_id)
        if ctx_id is not None:
            c = c + self.ctx_emb(ctx_id)
        sc, sh = self.ctx_to_z0(c).chunk(2, dim=-1)
        z0 = self.z0_slots.expand(species_id.shape[0], -1, -1)
        return z0 * (1.0 + 0.1 * torch.tanh(sc).unsqueeze(1)) + 0.1 * sh.unsqueeze(1)

    def equilibrate(self, z0: torch.Tensor, u_op: torch.Tensor) -> torch.Tensor:
        z = z0
        for t in range(self.cfg.n_steps):
            u_t = u_op + self.step_emb[t]
            for blk in self.blocks:
                z = blk(z, u_t)
        return self.z_final_norm(z)

    def _cell_readout_factors(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sr = self.slot_reduce(torch.cat([z_post, z_post - z0], dim=-1))  # (B, M, d)
        w = torch.softmax(self.pool_logits(sr), dim=1)  # (B, M, 4)
        pooled = torch.bmm(w.transpose(1, 2), sr).reshape(sr.shape[0], -1)  # (B, 4*d)
        cell_h = F.silu(self.cell_proj(self.cell_norm(pooled)))  # (B, d)
        return (
            self.cell_to_mu(cell_h),
            self.cell_to_lv(cell_h),
            self.cell_mu_bias(cell_h),
            self.cell_lv_bias(cell_h),
        )

    def decode_readouts(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        q_read: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score shared readout panel `q_read: (R, d)` across batch via 2 Tensor-Core GEMMs -> `(B, R)`."""
        h_mu, h_lv, b_mu, b_lv = self._cell_readout_factors(z_post, z0)
        q_mu = self.q_to_mu(q_read)
        q_lv = self.q_to_lv(q_read)
        scale = self.cfg.d_model ** -0.5
        mu = (h_mu @ q_mu.T) * scale + b_mu + self.q_mu_bias(q_read).squeeze(-1)
        lv = ((h_lv @ q_lv.T) * scale + b_lv + self.q_lv_bias(q_read).squeeze(-1)).clamp(-4.0, 4.0)
        return mu, lv

    def fused_readout_nll(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        q_read: torch.Tensor,
        y_f16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-panel GEMM decode + GPU NaN-masked heteroscedastic Gaussian NLL."""
        mu, lv = self.decode_readouts(z_post, z0, q_read)
        y_f = y_f16.float()
        mask = torch.isfinite(y_f)
        y_clean = torch.where(mask, y_f, torch.zeros_like(y_f))
        mu_f = mu.float()
        lv_f = lv.float()
        nll = 0.5 * (LOG_2PI + lv_f + (y_clean - mu_f).pow(2) * torch.exp(-lv_f))
        cnt = mask.sum()
        return (nll * mask).sum() / cnt.clamp(min=1.0), cnt

    def decode_pair_compensation(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        q_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact single-gene causal readout `A_KO -> B` consistent with `decode_readouts`."""
        h_mu, h_lv, b_mu, b_lv = self._cell_readout_factors(z_post, z0)
        q_mu = self.q_to_mu(q_target)
        q_lv = self.q_to_lv(q_target)
        scale = self.cfg.d_model ** -0.5
        mu = (h_mu * q_mu).sum(dim=-1) * scale + b_mu.squeeze(-1) + self.q_mu_bias(q_target).squeeze(-1)
        lv = ((h_lv * q_lv).sum(dim=-1) * scale + b_lv.squeeze(-1) + self.q_lv_bias(q_target).squeeze(-1)).clamp(-4.0, 4.0)
        return mu, lv

    def predict_viability(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        viab_id: torch.Tensor,
        ctx_hash: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta_pool = (z_post - z0).mean(dim=1)
        c = self.viab_corpus_emb(viab_id) + self.viab_ctx_emb(ctx_hash)
        out = self.viab_head(torch.cat([delta_pool, c], dim=-1))
        return out[..., 0], out[..., 1].clamp(-4.0, 4.0)

    def intrinsic_energy(self, z: torch.Tensor) -> torch.Tensor:
        return self.energy_head(z.mean(dim=1)).squeeze(-1)

    def score_from_pair_repr(
        self,
        inv_in: torch.Tensor,
        lat: torch.Tensor | None = None,
        universal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.inv_skip(inv_in) + self.inv_sl_head(inv_in)
        if not universal_only and lat is not None:
            out = out + self.cv3_sl_head(torch.cat([self.latent_sl_proj(lat), inv_in], dim=-1))
        return out[..., 0], out[..., 1]

    def extract_sl_pair_repr(
        self,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        q_a: torch.Tensor,
        q_b: torch.Tensor,
        species_id: torch.Tensor,
        pair_feats: torch.Tensor,
        z0: torch.Tensor | None = None,
        z_a: torch.Tensor | None = None,
        z_b: torch.Tensor | None = None,
        eq_fn: Any | None = None,
        universal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Extract strictly symmetric coordinate-free invariants and optional latent pair tensor."""
        equil = eq_fn if eq_fn is not None else self.equilibrate
        if z0 is None:
            z0 = self.basal_state(species_id)
        mode_ko = self.mode_emb.weight[MODE_KO].unsqueeze(0)
        if z_a is None:
            z_a = equil(z0, u_a + mode_ko)
        if z_b is None:
            z_b = equil(z0, u_b + mode_ko)
        u_ab = (u_a + u_b) / math.sqrt(2.0) + self.mode_emb.weight[4].unsqueeze(0)
        z_ab = equil(z0, u_ab)

        z0_f, za_f, zb_f, zab_f = z0.float(), z_a.float(), z_b.float(), z_ab.float()
        dz_epi_f = zab_f - (za_f + zb_f) + z0_f
        da_f = za_f - z0_f
        db_f = zb_f - z0_f
        dab_f = zab_f - z0_f
        dsum_f = da_f + db_f

        e0 = self.intrinsic_energy(z0).float()
        ea = self.intrinsic_energy(z_a).float()
        eb = self.intrinsic_energy(z_b).float()
        eab = self.intrinsic_energy(z_ab).float()
        de_epi = eab - (ea + eb) + e0

        mu_ab, lv_ab = self.decode_pair_compensation(z_a, z0, q_b)
        mu_ba, lv_ba = self.decode_pair_compensation(z_b, z0, q_a)
        mu_ab, mu_ba = mu_ab.float(), mu_ba.float()
        lv_ab, lv_ba = lv_ab.float(), lv_ba.float()

        dz_norm = dz_epi_f.pow(2).mean(dim=(1, 2)).sqrt()
        na = da_f.pow(2).mean(dim=(1, 2)).sqrt()
        nb = db_f.pow(2).mean(dim=(1, 2)).sqrt()
        nab = dab_f.pow(2).mean(dim=(1, 2)).sqrt()
        cos_dz = (da_f * db_f).sum(dim=(1, 2)) / (da_f.flatten(1).norm(dim=1) * db_f.flatten(1).norm(dim=1) + 1e-4)
        cos_add = (dab_f * dsum_f).sum(dim=(1, 2)) / (dab_f.flatten(1).norm(dim=1) * dsum_f.flatten(1).norm(dim=1) + 1e-4)
        max_slot_epi = dz_epi_f.pow(2).mean(dim=2).sqrt().max(dim=1).values
        u_af, u_bf = u_a.float(), u_b.float()
        cos_u = F.cosine_similarity(u_af, u_bf, dim=-1)
        u_dist = (u_af - u_bf).pow(2).mean(dim=-1).sqrt()

        inv_dyn = torch.stack([
            de_epi,
            dz_norm,
            0.5 * (ea + eb),
            torch.abs(ea - eb),
            0.5 * (mu_ab + mu_ba),
            torch.maximum(mu_ab, mu_ba),
            torch.abs(mu_ab - mu_ba),
            0.5 * (lv_ab + lv_ba),
            na + nb,
            torch.abs(na - nb),
            nab / (na + nb + 1e-4),
            cos_dz,
            cos_add,
            max_slot_epi,
            cos_u,
            u_dist,
        ], dim=-1)
        inv_in = torch.cat([inv_dyn, pair_feats.float()], dim=-1).to(z_ab.dtype)

        lat: torch.Tensor | None = None
        if not universal_only:
            p_ab = zab_f.mean(dim=1)
            p_dz = dz_epi_f.mean(dim=1)
            p_a = za_f.mean(dim=1)
            p_b = zb_f.mean(dim=1)
            lat = torch.cat([
                p_ab,
                p_dz,
                torch.abs(p_a - p_b),
                p_a * p_b,
                0.5 * (u_af + u_bf),
                torch.abs(u_af - u_bf),
                u_af * u_bf,
            ], dim=-1).to(z_ab.dtype)
        return inv_in, lat, de_epi

    def score_sl_pairs(
        self,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        q_a: torch.Tensor,
        q_b: torch.Tensor,
        species_id: torch.Tensor,
        pair_feats: torch.Tensor,
        z0: torch.Tensor | None = None,
        z_a: torch.Tensor | None = None,
        z_b: torch.Tensor | None = None,
        eq_fn: Any | None = None,
        universal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly symmetric compositional epistasis + coordinate-free world-model scorer."""
        inv_in, lat, de_epi = self.extract_sl_pair_repr(
            u_a, u_b, q_a, q_b, species_id, pair_feats,
            z0=z0, z_a=z_a, z_b=z_b, eq_fn=eq_fn, universal_only=universal_only,
        )
        logit, epi = self.score_from_pair_repr(inv_in, lat, universal_only=universal_only)
        return logit, epi, de_epi


def _make_adamw(param_groups: Any, device: torch.device, **kwargs: Any) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(param_groups, fused=True, **kwargs)
        except (RuntimeError, ValueError):
            return torch.optim.AdamW(param_groups, foreach=True, **kwargs)
    return torch.optim.AdamW(param_groups, **kwargs)


def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    nll = 0.5 * (LOG_2PI + log_var + (y - mu).pow(2) * torch.exp(-log_var))
    return (nll * mask).sum() / mask.sum().clamp(min=1.0)


def estimate_step_flops(cfg: PrincipiaConfig, r_panel: int, d_univ: int, d_spec: int, extra_eq: float = 0.0) -> float:
    """Analytical matmul FLOPs (fwd + bwd = 6x multiply-adds) for one full-panel step."""
    b = cfg.batch_size
    m = cfg.n_slots
    d = cfg.d_model
    r_tri = max(32, d // 4)
    eq_one = 6.0 * b * cfg.n_steps * cfg.n_layers * (
        m * (7.0 * d * d + 3.0 * d * r_tri + 3.0 * d * cfg.d_ff) + m * m * (3.0 * d + 2.0 * r_tri)
    )
    dec_flops = 6.0 * (2.0 * b * r_panel * d + b * 10.0 * d * d)
    enc_flops = 6.0 * (b * 2 + r_panel) * (d * (d_univ + d_spec) + 4.0 * d * d)
    return float(eq_one * (1.0 + extra_eq) + dec_flops + enc_flops)


@torch.no_grad()
def evaluate_world_model(
    model: PrincipiaModel,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    val_pert_batches: list[dict[str, np.ndarray]],
    val_viab_batches: list[dict[str, np.ndarray]],
    device: torch.device,
) -> dict[str, float]:
    """Compute exact held-out unseen-gene perturbation NLL (nats/gene), MSE, cosine, and viability NLL."""
    model.eval()
    tot_nll = 0.0
    tot_mse = 0.0
    tot_y2 = 0.0
    tot_cnt = 0.0
    cos_vals = []

    for b in val_pert_batches:
        targets = torch.from_numpy(b["targets"]).to(device)
        rgids = torch.from_numpy(b["readout_gids"]).to(device)
        sp_id = torch.from_numpy(b["species_id"]).to(device)
        corp_id = torch.from_numpy(b["corpus_id"]).to(device)
        ctx_id = torch.from_numpy(b["ctx_id"]).to(device)
        mode = torch.from_numpy(b["mode"]).to(device)
        dose = torch.from_numpy(b["dose"]).to(device).unsqueeze(-1)
        y = torch.from_numpy(b["y"]).to(device)
        mask = torch.from_numpy(b["mask"]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            valid_t = targets >= 0
            safe_t = targets.clamp(min=0)
            u_t, _ = model.encode_genes(X_u_gpu[safe_t], X_s_gpu[safe_t])
            t_cnt = valid_t.sum(dim=1, keepdim=True).clamp(min=1).to(u_t.dtype)
            u_op = (u_t * valid_t.unsqueeze(-1)).sum(dim=1) / torch.sqrt(t_cnt)
            u_op = u_op + model.mode_emb(mode) + model.dose_proj(dose)

            _, q_read = model.encode_genes(X_u_gpu[rgids], X_s_gpu[rgids])
            z0 = model.basal_state(sp_id, corp_id, ctx_id)
            z_post = model.equilibrate(z0, u_op)
            mu, lv = model.decode_readouts(z_post, z0, q_read)

        mu_f, lv_f = mu.float(), lv.float()
        nll = 0.5 * (LOG_2PI + lv_f + (y - mu_f).pow(2) * torch.exp(-lv_f))
        tot_nll += float((nll * mask).sum().item())
        tot_mse += float(((y - mu_f).pow(2) * mask).sum().item())
        tot_y2 += float((y.pow(2) * mask).sum().item())
        tot_cnt += float(mask.sum().item())

        num = ((mu_f * y) * mask).sum(dim=1)
        den = ((mu_f.pow(2) * mask).sum(dim=1).sqrt() * (y.pow(2) * mask).sum(dim=1).sqrt()).clamp(min=1e-6)
        cos_vals.append(float((num / den).mean().item()))

    v_nll, v_cnt = 0.0, 0.0
    for vb in val_viab_batches:
        gid = torch.from_numpy(vb["gene_id"]).to(device)
        vid = torch.from_numpy(vb["viab_id"]).to(device)
        sp_id = torch.from_numpy(vb["species_id"]).to(device)
        ch = torch.from_numpy(vb["ctx_hash"]).to(device)
        y = torch.from_numpy(vb["y"]).to(device)
        mask = torch.from_numpy(vb["mask"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_g, _ = model.encode_genes(X_u_gpu[gid], X_s_gpu[gid])
            z0 = model.basal_state(sp_id)
            z_post = model.equilibrate(z0, u_g + model.mode_emb.weight[MODE_KO].unsqueeze(0))
            mu, lv = model.predict_viability(z_post, z0, vid, ch)
        mu_f, lv_f = mu.float(), lv.float()
        nll = 0.5 * (LOG_2PI + lv_f + (y - mu_f).pow(2) * torch.exp(-lv_f))
        v_nll += float((nll * mask).sum().item())
        v_cnt += float(mask.sum().item())

    model.train()
    mse = tot_mse / max(tot_cnt, 1.0)
    var_y = tot_y2 / max(tot_cnt, 1.0)
    return {
        "val_pert_nll": tot_nll / max(tot_cnt, 1.0),
        "val_pert_mse": mse,
        "val_pert_r2": 1.0 - mse / max(var_y, 1e-6),
        "val_pert_cos": float(np.mean(cos_vals)) if cos_vals else 0.0,
        "val_viab_nll": v_nll / max(v_cnt, 1.0),
    }


@torch.no_grad()
def predict_zero_sl_bridge(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    df: pl.DataFrame,
    pair_feats_by_sp: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Zero-SL-label score combining world-model viability curvature, predicted causal compensation, and bio priors."""
    model.eval()
    preds = np.zeros(len(df), dtype=np.float64)
    idx_df = df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")

    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in SP_TO_ID:
            continue
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        sp_id = SP_TO_ID[sp]

        ia = np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64)
        ib = np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64)
        pf = pair_feats_by_sp[sp]

        uniq = np.unique(np.concatenate([ia, ib]))
        u2l = {int(g): i for i, g in enumerate(uniq)}
        la = np.array([u2l[int(g)] for g in ia], dtype=np.int64)
        lb = np.array([u2l[int(g)] for g in ib], dtype=np.int64)

        U_all, Q_all, Z_all = [], [], []
        mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
        for s0 in range(0, len(uniq), 512):
            ug = torch.from_numpy(uniq[s0:s0 + 512]).to(device)
            sp_t = torch.full((len(ug),), sp_id, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_g, q_g = model.encode_genes(X_u_gpu[ug], X_s_gpu[ug])
                z0 = model.basal_state(sp_t)
                z_g = model.equilibrate(z0, u_g + mode_ko)
            U_all.append(u_g)
            Q_all.append(q_g)
            Z_all.append(z_g)
        U_u = torch.cat(U_all, dim=0)
        Q_u = torch.cat(Q_all, dim=0)
        Z_u = torch.cat(Z_all, dim=0)
        z0_one = model.basal_state(torch.tensor([sp_id], device=device, dtype=torch.long))
        e0 = model.intrinsic_energy(z0_one).float()
        E_u = model.intrinsic_energy(Z_u).float()

        sc_out = np.zeros(len(rows), dtype=np.float64)
        mode_dbl = model.mode_emb.weight[4].unsqueeze(0)
        bs = 2048 if model.cfg.d_model <= 320 else 1024
        for s0 in range(0, len(rows), bs):
            s1 = min(len(rows), s0 + bs)
            ta = torch.from_numpy(la[s0:s1]).to(device)
            tb = torch.from_numpy(lb[s0:s1]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0_b = z0_one.expand(s1 - s0, -1, -1)
                u_ab = (U_u[ta] + U_u[tb]) / math.sqrt(2.0) + mode_dbl
                z_ab = model.equilibrate(z0_b, u_ab)
                mu_ab, _ = model.decode_pair_compensation(Z_u[ta], z0_b, Q_u[tb])
                mu_ba, _ = model.decode_pair_compensation(Z_u[tb], z0_b, Q_u[ta])
                comp = 0.5 * (mu_ab.float().abs() + mu_ba.float().abs())
                de_epi = -(model.intrinsic_energy(z_ab).float() - (E_u[ta] + E_u[tb]) + e0)
                dz_norm = (z_ab.float() - (Z_u[ta].float() + Z_u[tb].float()) + z0_b.float()).pow(2).mean(dim=(1, 2)).sqrt()
            raw = (0.4 * dz_norm + 0.3 * comp + 0.3 * de_epi).cpu().numpy()
            prior = pf[s0:s1, 0] + pf[s0:s1, 8] + pf[s0:s1, 11] + pf[s0:s1, 14] + pf[s0:s1, 19]
            sc_out[s0:s1] = raw + prior
        preds[rows] = sc_out
    return preds


def _pin_batch(b: dict[str, np.ndarray], pin: bool) -> dict[str, torch.Tensor]:
    out = {k: torch.from_numpy(v) for k, v in b.items()}
    if pin:
        out = {k: t.pin_memory() for k, t in out.items()}
    return out


def pretrain_world_model(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    val_pert_batches: list[dict[str, np.ndarray]],
    val_viab_batches: list[dict[str, np.ndarray]],
    val_sl_df: pl.DataFrame,
    val_sl_pf: dict[str, np.ndarray],
    device: torch.device,
    max_minutes: float,
    log_path: Path,
    ckpt_path: Path,
    compile_model: bool = True,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Pretrain Principia across full genome-wide readout panels with compiled fused kernels."""
    cfg = model.cfg
    n_params = sum(p.numel() for p in model.parameters())
    max_sec = max_minutes * 60.0

    # Compile static-shape equilibration and dynamic-R readout GEMM separately to avoid shape recompiles
    eq_fn = torch.compile(model.equilibrate) if (compile_model and device.type == "cuda") else model.equilibrate
    dec_fn = (
        torch.compile(model.fused_readout_nll, dynamic=True)
        if (compile_model and device.type == "cuda")
        else model.fused_readout_nll
    )

    est_total_steps = max(2000, int(max_sec * (20.0 if cfg.size == "xs" else 5.0 if cfg.size == "s" else 2.5)))
    opt = _make_adamw(model.parameters(), device, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)

    eval_steps = {
        0, 50, 100, 200, 400, 800, 1200, 1600, 2400, 3200, 4800, 6400,
        9600, 12800, 16000, 24000, 32000, 48000, 64000, 96000,
    }
    sl_eval_steps = {0, 400, 1600, 4800, 12800, 24000, 48000}
    records: list[dict[str, Any]] = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    use_pin = device.type == "cuda"
    viab_every = 8
    idem_every = 16

    def _fetch_pert(seed_i: int) -> dict[str, torch.Tensor]:
        lrng = np.random.default_rng(seed_i)
        return _pin_batch(uni.sample_pert_batch(lrng, batch_size=cfg.batch_size, n_readouts=None, split="train"), use_pin)

    def _fetch_viab(seed_i: int) -> dict[str, torch.Tensor]:
        lrng = np.random.default_rng(seed_i)
        return _pin_batch(uni.sample_viab_batch(lrng, batch_size=cfg.batch_size, split="train"), use_pin)

    t_start = time.perf_counter()
    last_eval_t = t_start
    best_val_nll = float("inf")
    cum_flops = 0.0
    samples_seen = 0
    readouts_seen = 0
    obs_acc = torch.zeros((), device=device, dtype=torch.float64)
    pert_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    viab_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    pert_loss_n = 0
    viab_loss_n = 0
    tr_pert_last = float("nan")
    tr_viab_last = float("nan")

    def flush_gpu_stats() -> None:
        nonlocal readouts_seen, pert_loss_n, viab_loss_n, tr_pert_last, tr_viab_last
        if pert_loss_n > 0:
            readouts_seen += int(obs_acc.item())
            tr_pert_last = float(pert_loss_acc.item()) / pert_loss_n
            obs_acc.zero_()
            pert_loss_acc.zero_()
            pert_loss_n = 0
        if viab_loss_n > 0:
            tr_viab_last = float(viab_loss_acc.item()) / viab_loss_n
            viab_loss_acc.zero_()
            viab_loss_n = 0

    def record_eval(step: int, run_sl: bool = False) -> None:
        nonlocal best_val_nll, last_eval_t
        flush_gpu_stats()
        wall = time.perf_counter() - t_start
        vm = evaluate_world_model(model, X_u_gpu, X_s_gpu, val_pert_batches, val_viab_batches, device)
        z_auroc = float("nan")
        z_mf = float("nan")
        if run_sl:
            zs = predict_zero_sl_bridge(model, uni, X_u_gpu, X_s_gpu, val_sl_df, val_sl_pf, device)
            zres = evaluate(zs, split="val")["headline"]
            z_auroc = float(zres["auroc"])
            z_mf = float(zres["mf_auroc"])
        rec = {
            "size": cfg.size,
            "params": int(n_params),
            "step": int(step),
            "wall_s": round(wall, 1),
            "cum_flops": float(cum_flops),
            "samples_seen": int(samples_seen),
            "readouts_seen": int(readouts_seen),
            "train_pert_nll": tr_pert_last,
            "train_viab_nll": tr_viab_last,
            "val_pert_nll": round(vm["val_pert_nll"], 5),
            "val_pert_mse": round(vm["val_pert_mse"], 5),
            "val_pert_r2": round(vm["val_pert_r2"], 5),
            "val_pert_cos": round(vm["val_pert_cos"], 5),
            "val_viab_nll": round(vm["val_viab_nll"], 5),
            "val_zero_sl_auroc": round(z_auroc, 4) if math.isfinite(z_auroc) else None,
            "val_zero_sl_mf": round(z_mf, 4) if math.isfinite(z_mf) else None,
        }
        records.append(rec)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        rps = readouts_seen / max(wall, 1e-3) / 1e6
        sl_str = f" | 0-SL AUROC={z_auroc:.4f} MF={z_mf:.4f}" if math.isfinite(z_auroc) else ""
        print(
            f"[Principia-{cfg.size.upper()} step={step:6d} t={wall:6.1f}s FLOPs={cum_flops:.2e} "
            f"obs={readouts_seen/1e9:5.2f}B ({rps:5.1f}M/s)] "
            f"val_pert_nll={vm['val_pert_nll']:.4f} mse={vm['val_pert_mse']:.4f} R2={vm['val_pert_r2']:.4f} "
            f"cos={vm['val_pert_cos']:.4f} | viab_nll={vm['val_viab_nll']:.4f}{sl_str}"
        )
        if vm["val_pert_nll"] < best_val_nll:
            best_val_nll = vm["val_pert_nll"]
            torch.save(model.state_dict(), ckpt_path)
        last_eval_t = time.perf_counter()

    record_eval(0, run_sl=True)
    model.train()

    step = 0
    warmup = 400
    pert_q: deque = deque()
    viab_q: deque = deque()
    next_seed = seed * 10_000_000 + 1
    t_train_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(8):
            pert_q.append(pool.submit(_fetch_pert, next_seed))
            next_seed += 1
        for _ in range(4):
            viab_q.append(pool.submit(_fetch_viab, next_seed))
            next_seed += 1

        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= max_sec and step >= 500:
                break
            step += 1

            # Recalibrate cosine horizon after compilation warmup settles
            if step == 150:
                t_train_start = time.perf_counter()
            elif step == 350:
                sps = 200.0 / max(time.perf_counter() - t_train_start, 1e-3)
                rem_sec = max(10.0, max_sec - (time.perf_counter() - t_start))
                est_total_steps = max(step + 500, step + int(rem_sec * sps * 0.96))

            if step <= warmup:
                lr_now = cfg.lr * (step / warmup)
            else:
                prog = min(1.0, (step - warmup) / max(1, est_total_steps - warmup))
                lr_now = cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            pb = pert_q.popleft().result()
            pert_q.append(pool.submit(_fetch_pert, next_seed))
            next_seed += 1

            targets = pb["targets"].to(device, non_blocking=True)
            rgids = pb["readout_gids"].to(device, non_blocking=True)
            sp_id = pb["species_id"].to(device, non_blocking=True)
            corp_id = pb["corpus_id"].to(device, non_blocking=True)
            ctx_id = pb["ctx_id"].to(device, non_blocking=True)
            mode = pb["mode"].to(device, non_blocking=True)
            dose = pb["dose"].to(device, non_blocking=True).unsqueeze(-1)
            y_f16 = pb["y_f16"].to(device, non_blocking=True)
            r_panel = int(rgids.shape[0])

            do_viab = (step % viab_every == 0)
            do_idem = (step % idem_every == 4)
            extra_eq = (1.0 if do_viab else 0.0) + (1.0 if do_idem else 0.0)

            opt.zero_grad(set_to_none=True)
            drop_spec = bool(rng.random() < 0.25)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                valid_t = targets >= 0
                safe_t = targets.clamp(min=0)
                u_t, _ = model.encode_genes(
                    X_u_gpu[safe_t], X_s_gpu[safe_t], universal_only=drop_spec, noise_std=cfg.input_noise
                )
                t_cnt = valid_t.sum(dim=1, keepdim=True).clamp(min=1).to(u_t.dtype)
                u_op = (u_t * valid_t.unsqueeze(-1)).sum(dim=1) / torch.sqrt(t_cnt)
                u_op = u_op + model.mode_emb(mode) + model.dose_proj(dose)

                _, q_read = model.encode_genes(
                    X_u_gpu[rgids], X_s_gpu[rgids], universal_only=drop_spec, noise_std=cfg.input_noise
                )

                z0 = model.basal_state(sp_id, corp_id, ctx_id)
                z_post = eq_fn(z0, u_op)
                loss_pert, cnt_p = dec_fn(z_post, z0, q_read, y_f16)
            # Separate backward passes keep peak VRAM to a single equilibration graph
            z_post_det = z_post.detach() if do_idem else None
            u_op_det = u_op.detach() if do_idem else None
            loss_pert.backward()
            del z_post, z0, u_op, q_read

            if do_viab:
                vb = viab_q.popleft().result()
                viab_q.append(pool.submit(_fetch_viab, next_seed))
                next_seed += 1
                vgid = vb["gene_id"].to(device, non_blocking=True)
                vid = vb["viab_id"].to(device, non_blocking=True)
                vsp = vb["species_id"].to(device, non_blocking=True)
                vch = vb["ctx_hash"].to(device, non_blocking=True)
                y_v = vb["y"].to(device, non_blocking=True)
                m_v = vb["mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    u_v, _ = model.encode_genes(
                        X_u_gpu[vgid], X_s_gpu[vgid], universal_only=drop_spec, noise_std=cfg.input_noise
                    )
                    z0_v = model.basal_state(vsp)
                    z_v = eq_fn(z0_v, u_v + model.mode_emb.weight[MODE_KO].unsqueeze(0))
                    mu_v, lv_v = model.predict_viability(z_v, z0_v, vid, vch)
                    loss_viab = gaussian_nll(y_v, mu_v.float(), lv_v.float(), m_v)
                    e_v = model.intrinsic_energy(z_v)
                    loss_energy = ((e_v.float() - y_v).pow(2) * m_v).sum() / m_v.sum().clamp(min=1.0)
                    loss_v_tot = 1.0 * loss_viab + 0.2 * loss_energy
                loss_v_tot.backward()
                viab_loss_acc += loss_viab.detach().double()
                viab_loss_n += 1
                del z_v, z0_v, u_v

            if do_idem and z_post_det is not None and u_op_det is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_idem = eq_fn(z_post_det, u_op_det)
                    loss_idem = 0.15 * F.mse_loss(z_idem.float(), z_post_det.float())
                loss_idem.backward()
                del z_idem, z_post_det, u_op_det

            nn.utils.clip_grad_norm_(model.parameters(), 1.5, foreach=True)
            opt.step()

            cum_flops += estimate_step_flops(cfg, r_panel, uni.d_univ, uni.d_spec, extra_eq=extra_eq)
            samples_seen += cfg.batch_size
            obs_acc += cnt_p.detach().double()
            pert_loss_acc += loss_pert.detach().double()
            pert_loss_n += 1

            if step % 50 == 0:
                flush_gpu_stats()

            if step in eval_steps or (time.perf_counter() - last_eval_t) >= 300.0:
                record_eval(step, run_sl=(step in sl_eval_steps))

    if not records or records[-1]["step"] != step:
        record_eval(step, run_sl=True)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return records


def _precompute_split_pair_feats(
    uni: PrincipiaUniverse,
    df: pl.DataFrame,
    universal_only: bool = False,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    has_ctx = "context" in df.columns
    for sp in SPECIES_LIST:
        sub = df.filter(pl.col("species") == sp)
        if sub.height > 0:
            ctxs = sub["context"].to_list() if has_ctx else None
            out[sp] = uni.extract_pair_features(
                sp, sub["gene_a"].to_list(), sub["gene_b"].to_list(),
                universal_only=universal_only, contexts=ctxs,
            )
    return out


@torch.no_grad()
def predict_sl_df(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    df: pl.DataFrame,
    pair_feats_by_sp: dict[str, np.ndarray],
    device: torch.device,
    universal_only: bool = False,
    eq_fn: Any | None = None,
) -> np.ndarray:
    model.eval()
    equil = eq_fn if eq_fn is not None else model.equilibrate
    preds = np.zeros(len(df), dtype=np.float64)
    idx_df = df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")

    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in SP_TO_ID or sp not in pair_feats_by_sp:
            continue
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        sp_id = SP_TO_ID[sp]
        pf = pair_feats_by_sp[sp]

        ia = np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64)
        ib = np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64)
        uniq = np.unique(np.concatenate([ia, ib]))
        u2l = {int(g): i for i, g in enumerate(uniq)}
        la = np.array([u2l[int(g)] for g in ia], dtype=np.int64)
        lb = np.array([u2l[int(g)] for g in ib], dtype=np.int64)

        U_all, Q_all, Z_all = [], [], []
        mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
        for s0 in range(0, len(uniq), 512):
            ug = torch.from_numpy(uniq[s0:s0 + 512]).to(device)
            sp_t = torch.full((len(ug),), sp_id, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_g, q_g = model.encode_genes(X_u_gpu[ug], X_s_gpu[ug], universal_only=universal_only)
                z0 = model.basal_state(sp_t)
                z_g = equil(z0, u_g + mode_ko)
            U_all.append(u_g)
            Q_all.append(q_g)
            Z_all.append(z_g)
        U_u = torch.cat(U_all, dim=0)
        Q_u = torch.cat(Q_all, dim=0)
        Z_u = torch.cat(Z_all, dim=0)
        z0_one = model.basal_state(torch.tensor([sp_id], device=device, dtype=torch.long))

        out_sp = np.zeros(len(rows), dtype=np.float64)
        bs = 2048 if model.cfg.d_model <= 320 else 1024
        for s0 in range(0, len(rows), bs):
            s1 = min(len(rows), s0 + bs)
            ta = torch.from_numpy(la[s0:s1]).to(device)
            tb = torch.from_numpy(lb[s0:s1]).to(device)
            tpf = torch.from_numpy(pf[s0:s1]).to(device)
            sp_t = torch.full((s1 - s0,), sp_id, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logit, epi_p, _ = model.score_sl_pairs(
                    U_u[ta], U_u[tb], Q_u[ta], Q_u[tb], sp_t, tpf,
                    z0=z0_one.expand(s1 - s0, -1, -1), z_a=Z_u[ta], z_b=Z_u[tb],
                    eq_fn=equil, universal_only=universal_only,
                )
            out_sp[s0:s1] = (logit.float() + 0.30 * epi_p.float()).cpu().numpy()
        preds[rows] = out_sp
    return preds


def _eval_subset(vp: np.ndarray, val_df: pl.DataFrame, val_split_name: str = "val") -> dict[str, float]:
    if val_split_name.startswith("loao_"):
        return evaluate_loao(vp, split=val_split_name)["headline"]
    full_val = load_split(val_split_name)
    if len(vp) == len(full_val):
        return evaluate(vp, split=val_split_name)["headline"]
    pred_df = pl.DataFrame({"row_id": val_df["row_id"], "pred": np.asarray(vp, dtype=np.float64)})
    res = evaluate(pred_df, split=val_split_name)
    sps = sorted(set(val_df["species"].to_list()) & set(res["species"].keys()) & set(HEADLINE_SPECIES))
    if not sps:
        return res["headline"]
    return {
        m: float(np.nanmean([res["species"][sp][m] for sp in sps]))
        for m in ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    }


def _fitness_matched_probs(y: np.ndarray, fa: np.ndarray, fb: np.ndarray, n_bins: int = 6) -> np.ndarray:
    """Distribution-matched negative sampling weights aligned to positive (min_fit, max_fit) quantiles."""
    neg_i = np.flatnonzero(y == 0)
    pos_i = np.flatnonzero(y == 1)
    if len(neg_i) == 0:
        return np.empty(0, dtype=np.float64)
    if len(pos_i) < 10:
        return np.full(len(neg_i), 1.0 / len(neg_i), dtype=np.float64)
    f_lo = np.minimum(fa, fb)
    f_hi = np.maximum(fa, fb)
    fin = np.isfinite(f_lo) & np.isfinite(f_hi)
    if fin[pos_i].sum() < 10 or fin[neg_i].sum() < 10:
        return np.full(len(neg_i), 1.0 / len(neg_i), dtype=np.float64)
    q_lo = np.unique(np.quantile(f_lo[fin], np.linspace(0, 1, n_bins + 1)[1:-1]))
    q_hi = np.unique(np.quantile(f_hi[fin], np.linspace(0, 1, n_bins + 1)[1:-1]))
    b_all = np.where(
        fin,
        np.searchsorted(q_lo, f_lo, side="right") * (len(q_hi) + 1) + np.searchsorted(q_hi, f_hi, side="right"),
        -1,
    )
    pos_cnt: dict[int, int] = {}
    for b in b_all[pos_i]:
        pos_cnt[int(b)] = pos_cnt.get(int(b), 0) + 1
    neg_cnt: dict[int, int] = {}
    for b in b_all[neg_i]:
        neg_cnt[int(b)] = neg_cnt.get(int(b), 0) + 1
    w = np.empty(len(neg_i), dtype=np.float64)
    for k, idx in enumerate(neg_i):
        b = int(b_all[idx])
        pc = pos_cnt.get(b, 0)
        nc = max(1, neg_cnt.get(b, 1))
        w[k] = (pc + 0.05) / nc
    w /= w.sum()
    return w


@torch.no_grad()
def _precompute_pool_inv(
    model: PrincipiaModel,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    pool: dict[str, Any],
    device: torch.device,
    universal_only: bool = True,
) -> torch.Tensor:
    """Precompute frozen coordinate-free `inv_in` tensor for all pairs in one species pool."""
    model.eval()
    sp_id = int(pool["sp_id"])
    ia = pool["ia"]
    ib = pool["ib"]
    pf = pool["pf"]
    uniq = np.unique(np.concatenate([ia, ib]))
    u2l = {int(g): i for i, g in enumerate(uniq)}
    la = np.array([u2l[int(g)] for g in ia], dtype=np.int64)
    lb = np.array([u2l[int(g)] for g in ib], dtype=np.int64)

    U_all, Q_all, Z_all = [], [], []
    mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
    for s0 in range(0, len(uniq), 512):
        ug = torch.from_numpy(uniq[s0:s0 + 512]).to(device)
        sp_t = torch.full((len(ug),), sp_id, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_g, q_g = model.encode_genes(X_u_gpu[ug], X_s_gpu[ug], universal_only=universal_only)
            z0 = model.basal_state(sp_t)
            z_g = model.equilibrate(z0, u_g + mode_ko)
        U_all.append(u_g)
        Q_all.append(q_g)
        Z_all.append(z_g)
    U_u = torch.cat(U_all, dim=0)
    Q_u = torch.cat(Q_all, dim=0)
    Z_u = torch.cat(Z_all, dim=0)
    z0_one = model.basal_state(torch.tensor([sp_id], device=device, dtype=torch.long))

    n = len(ia)
    inv_out = torch.empty((n, 16 + pf.shape[1]), device=device, dtype=torch.float32)
    bs = 2048 if model.cfg.d_model <= 320 else 1024
    for s0 in range(0, n, bs):
        s1 = min(n, s0 + bs)
        ta = torch.from_numpy(la[s0:s1]).to(device)
        tb = torch.from_numpy(lb[s0:s1]).to(device)
        tpf = torch.from_numpy(pf[s0:s1]).to(device)
        sp_t = torch.full((s1 - s0,), sp_id, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inv_b, _, _ = model.extract_sl_pair_repr(
                U_u[ta], U_u[tb], Q_u[ta], Q_u[tb], sp_t, tpf,
                z0=z0_one.expand(s1 - s0, -1, -1), z_a=Z_u[ta], z_b=Z_u[tb],
                universal_only=universal_only,
            )
        inv_out[s0:s1] = inv_b.float()
    return inv_out


def _stratified_rank_loss(
    lf: torch.Tensor,
    ty: torch.Tensor,
    tpara: torch.Tensor,
    tscr: torch.Tensor,
) -> torch.Tensor:
    """Global + non-paralog + within-paralog + within-screen pairwise ranking loss."""
    pos_m = ty > 0.5
    neg_m = ~pos_m
    if not pos_m.any() or not neg_m.any():
        return torch.zeros((), device=lf.device)
    loss_all = F.softplus(-(lf[pos_m].unsqueeze(1) - lf[neg_m].unsqueeze(0))).mean()

    np_p, np_n = pos_m & (~tpara), neg_m & (~tpara)
    loss_np = F.softplus(-(lf[np_p].unsqueeze(1) - lf[np_n].unsqueeze(0))).mean() if np_p.any() and np_n.any() else torch.zeros((), device=lf.device)

    pa_p, pa_n = pos_m & tpara, neg_m & tpara
    loss_pa = F.softplus(-(lf[pa_p].unsqueeze(1) - lf[pa_n].unsqueeze(0))).mean() if pa_p.any() and pa_n.any() else torch.zeros((), device=lf.device)

    # Exact within-screen ranking prevents cross-screen paralog/fitness shortcuts
    same_scr = (tscr[pos_m].unsqueeze(1) == tscr[neg_m].unsqueeze(0))
    if same_scr.any():
        diff_scr = lf[pos_m].unsqueeze(1) - lf[neg_m].unsqueeze(0)
        loss_scr = F.softplus(-diff_scr[same_scr]).mean()
    else:
        loss_scr = torch.zeros((), device=lf.device)

    return 0.35 * loss_all + 0.55 * loss_np + 0.45 * loss_pa + 0.50 * loss_scr


def finetune_sl(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    tr_df: pl.DataFrame,
    val_df: pl.DataFrame,
    val_pf: dict[str, np.ndarray],
    device: torch.device,
    steps: int = 800,
    batch_size: int = 384,
    universal_only: bool = False,
    compile_model: bool = True,
    seed: int = 0,
    val_split_name: str = "val",
    bb_lr_override: float | None = None,
    sp_wd_override: float | None = None,
) -> dict[str, torch.Tensor]:
    """L2-SP anchored SL fine-tuning with fitness-matched + within-screen/subtype stratified ranking.

    On `universal_only=True` (cross-species zero-shot), the pretrained world-model backbone is frozen
    so yeast updates cannot drift high-dimensional representations away from cross-species geometry.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cfg = model.cfg

    pools: dict[str, dict[str, Any]] = {}
    for sp in SPECIES_LIST:
        sub = tr_df.filter(pl.col("species") == sp)
        if sub.height < 64:
            continue
        y = sub["label"].to_numpy().astype(np.int8)
        pos_i = np.flatnonzero(y == 1)
        neg_i = np.flatnonzero(y == 0)
        if len(pos_i) < 10 or len(neg_i) < 50:
            continue

        is_para_all = sub["is_paralog"].fill_null(False).to_numpy().astype(bool)
        pos_para_rate = float(is_para_all[pos_i].mean()) if len(pos_i) else 0.0
        fa_all = sub["fit_a"].to_numpy().astype(np.float64)
        fb_all = sub["fit_b"].to_numpy().astype(np.float64)

        max_neg = min(len(neg_i), max(50_000, len(pos_i) * 10))
        if len(neg_i) > max_neg:
            # 1) Match assayed paralog-negative share to species positive paralog rate (prevents 30x yeast inversion!)
            para_neg = neg_i[is_para_all[neg_i]]
            para_frac = min(0.25, pos_para_rate) if pos_para_rate >= 0.05 else min(0.01, pos_para_rate * 2.0)
            n_para_cap = min(len(para_neg), int(max_neg * para_frac))
            para_sel = rng.choice(para_neg, size=n_para_cap, replace=False) if len(para_neg) > n_para_cap else para_neg
            used = set(para_sel.tolist())
            rem_mask = np.array([int(idx) not in used for idx in neg_i], dtype=bool)
            rem_neg = neg_i[rem_mask]
            rem_budget = max_neg - len(para_sel)
            # 2) Fitness-matched negatives matching positive fitness distribution (prevents fitness sign inversion!)
            n_fm = int(0.45 * rem_budget)
            if len(rem_neg) > rem_budget:
                fm_p_full = _fitness_matched_probs(y, fa_all, fb_all)
                fm_p = fm_p_full[rem_mask]
                fm_p = fm_p / max(fm_p.sum(), 1e-12)
                fm_sel = rng.choice(rem_neg, size=n_fm, replace=False, p=fm_p)
                used.update(fm_sel.tolist())
                rem2 = np.array([int(idx) for idx in rem_neg if int(idx) not in used], dtype=np.int64)
                n_unif = rem_budget - len(fm_sel)
                unif_sel = rng.choice(rem2, size=min(n_unif, len(rem2)), replace=False) if len(rem2) > n_unif else rem2
                keep_neg = np.concatenate([para_sel, fm_sel, unif_sel])
            else:
                keep_neg = np.concatenate([para_sel, rem_neg])
        else:
            keep_neg = neg_i

        keep = np.concatenate([pos_i, keep_neg])
        sub_k = sub[keep]
        ga = sub_k["gene_a"].to_list()
        gb = sub_k["gene_b"].to_list()
        ctxs = sub_k["context"].to_list() if "context" in sub_k.columns else None
        srcs = sub_k["source"].to_list() if "source" in sub_k.columns else [""] * len(ga)
        scr_keys = [f"{s}:{c}" for s, c in zip(srcs, ctxs or [""] * len(ga))]
        uniq_scr = {k: i for i, k in enumerate(sorted(set(scr_keys)))}
        scr_ids = np.array([uniq_scr[k] for k in scr_keys], dtype=np.int32)

        pf = uni.extract_pair_features(sp, ga, gb, universal_only=universal_only, contexts=ctxs)
        epi = np.nan_to_num(-sub_k["score"].to_numpy().astype(np.float32), nan=0.0)
        epi = np.clip(epi / max(float(np.std(epi)), 1e-4), -5.0, 5.0)
        n_pos = len(pos_i)
        n_tot = len(keep)

        # Screen-balanced positive sampling weights (prevents giant screens from drowning small screens)
        pos_scrs = scr_ids[:n_pos]
        scr_pos_cnt = np.bincount(pos_scrs, minlength=len(uniq_scr))
        pos_w = np.array([1.0 / math.sqrt(max(1, int(scr_pos_cnt[s]))) for s in pos_scrs], dtype=np.float64)
        pos_w /= pos_w.sum()

        # Index negative positions per screen for fast same-screen hard-negative pairing
        neg_by_scr: dict[int, np.ndarray] = {}
        neg_scrs = scr_ids[n_pos:]
        for sid in range(len(uniq_scr)):
            loc = np.flatnonzero(neg_scrs == sid)
            if len(loc) > 0:
                neg_by_scr[sid] = loc + n_pos

        # Index paralog & non-paralog negatives for subtype stratification
        kp_para = sub_k["is_paralog"].fill_null(False).to_numpy().astype(bool)
        neg_para_idx = np.flatnonzero(kp_para[n_pos:]) + n_pos
        neg_np_idx = np.flatnonzero(~kp_para[n_pos:]) + n_pos

        pools[sp] = {
            "sp_id": SP_TO_ID[sp],
            "ia": np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64),
            "ib": np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64),
            "y": sub_k["label"].to_numpy().astype(np.float32),
            "epi": epi,
            "pf": pf,
            "is_para": kp_para,
            "scr_id": scr_ids,
            "pos_w": pos_w,
            "neg_by_scr": neg_by_scr,
            "neg_para_idx": neg_para_idx,
            "neg_np_idx": neg_np_idx,
            "pos_para_rate": pos_para_rate,
            "n_pos": n_pos,
            "n_tot": n_tot,
        }

    sp_names = list(pools.keys())
    if not universal_only:
        hl_present = [s for s in sp_names if s in HEADLINE_SPECIES]
        minor = [s for s in sp_names if s not in HEADLINE_SPECIES]
        sp_w = np.zeros(len(sp_names), dtype=np.float64)
        hl_share = 0.84 if minor else 1.0
        for i, s in enumerate(sp_names):
            if s in HEADLINE_SPECIES:
                sp_w[i] = hl_share / max(1, len(hl_present))
        if minor:
            mw = np.array([math.sqrt(pools[s]["n_pos"]) for s in minor], dtype=np.float64)
            mw = (1.0 - hl_share) * (mw / mw.sum())
            for s, wv in zip(minor, mw):
                sp_w[sp_names.index(s)] = wv
        if sp_w.sum() <= 0:
            sp_w[:] = 1.0 / len(sp_names)
    else:
        sp_w = np.array([math.sqrt(pools[s]["n_pos"]) for s in sp_names], dtype=np.float64)
        for i, s in enumerate(sp_names):
            if s in HEADLINE_SPECIES:
                sp_w[i] *= 2.0
        sp_w /= sp_w.sum()

    def _sample_batch(p: dict[str, Any]) -> np.ndarray:
        n_p = batch_size // 4
        n_n = batch_size - n_p
        sel_p = rng.choice(p["n_pos"], size=n_p, replace=True, p=p["pos_w"])
        # 1) Same-screen negatives (35% of negs)
        n_same = int(0.35 * n_n)
        same_scrs = p["scr_id"][rng.choice(sel_p, size=n_same, replace=True)]
        sel_same = np.empty(n_same, dtype=np.int64)
        nbs = p["neg_by_scr"]
        for i_k, sid in enumerate(same_scrs):
            arr = nbs.get(int(sid))
            if arr is not None and len(arr) > 0:
                sel_same[i_k] = arr[int(rng.integers(0, len(arr)))]
            else:
                sel_same[i_k] = int(rng.integers(p["n_pos"], p["n_tot"]))
        # 2) Subtype-matched negatives proportional to species positive paralog rate (zero yeast paralog distortion!)
        n_sub = int(0.30 * n_n)
        n_pa_n = int(round(n_sub * min(0.50, p["pos_para_rate"]))) if len(p["neg_para_idx"]) > 0 else 0
        n_np_n = n_sub - n_pa_n
        parts = [sel_p, sel_same]
        if n_pa_n > 0:
            parts.append(rng.choice(p["neg_para_idx"], size=n_pa_n, replace=True))
        if n_np_n > 0 and len(p["neg_np_idx"]) > 0:
            parts.append(rng.choice(p["neg_np_idx"], size=n_np_n, replace=True))
        else:
            parts.append(rng.integers(p["n_pos"], p["n_tot"], size=n_np_n))
        # 3) Uniform pool negatives (remaining 35%)
        n_rem = n_n - n_same - n_sub
        parts.append(rng.integers(p["n_pos"], p["n_tot"], size=n_rem))
        return np.concatenate(parts)

    head_params = model.sl_head_parameters(universal_only=universal_only)
    all_sl_ids = {id(p) for p in model.sl_head_parameters(universal_only=False)}

    # Fast frozen-backbone path for X-Species (`universal_only=True`): zero yeast drift on high-d backbones!
    if universal_only:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in head_params:
            p.requires_grad_(True)
        inv_gpu = {sp: _precompute_pool_inv(model, X_u_gpu, X_s_gpu, pools[sp], device, universal_only=True) for sp in sp_names}
        y_gpu = {sp: torch.from_numpy(pools[sp]["y"]).to(device) for sp in sp_names}
        epi_gpu = {sp: torch.from_numpy(pools[sp]["epi"]).to(device) for sp in sp_names}
        para_gpu = {sp: torch.from_numpy(pools[sp]["is_para"]).to(device) for sp in sp_names}
        scr_gpu = {sp: torch.from_numpy(pools[sp]["scr_id"]).to(device) for sp in sp_names}

        opt = _make_adamw([{"params": head_params, "lr": 1.2e-3, "weight_decay": 0.08}], device)
        n_steps_xs = min(steps, 800)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps_xs, eta_min=1e-5)
        best_obj = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val_every = max(200, n_steps_xs // 4)

        for step in range(1, n_steps_xs + 1):
            model.train()
            sp = sp_names[int(rng.choice(len(sp_names), p=sp_w))]
            sel = _sample_batch(pools[sp])
            sel_t = torch.from_numpy(sel).to(device)
            inv_b = inv_gpu[sp][sel_t]
            ty = y_gpu[sp][sel_t]
            tepi = epi_gpu[sp][sel_t]
            tpara = para_gpu[sp][sel_t]
            tscr = scr_gpu[sp][sel_t]

            opt.zero_grad(set_to_none=True)
            logit, epi_pred = model.score_from_pair_repr(inv_b, None, universal_only=True)
            lf, ef = logit.float(), epi_pred.float()
            loss_bce = F.binary_cross_entropy_with_logits(lf, ty, pos_weight=torch.tensor(2.0, device=device))
            loss_rank = _stratified_rank_loss(lf, ty, tpara, tscr)
            loss_epi = F.smooth_l1_loss(ef, tepi)
            loss = loss_bce + loss_rank + 0.35 * loss_epi
            loss.backward()
            nn.utils.clip_grad_norm_(head_params, 2.0, foreach=True)
            opt.step()
            sched.step()

            if step % val_every == 0 or step == n_steps_xs:
                vp = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, val_df, val_pf, device, universal_only=True)
                hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
                obj = 0.4 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.25 * hl["nonpara_auroc"]
                print(
                    f"  [SL-FT-FROZEN {step:4d}/{n_steps_xs}] loss={loss.item():.4f} | "
                    f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x"
                )
                if obj > best_obj:
                    best_obj = obj
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        for p in model.parameters():
            p.requires_grad_(True)
        model.load_state_dict(best_state)
        print(f"  [SL-FT-FROZEN] done in {time.perf_counter()-t0:.1f}s (best val composite={best_obj:.4f})")
        return best_state

    # End-to-end L2-SP fine-tuning for CV3 and LOAO
    backbone_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in all_sl_ids]
    theta0 = {n: p.detach().clone() for n, p in backbone_named}
    bb_lr = bb_lr_override if bb_lr_override is not None else cfg.sl_backbone_lr
    sp_wd = sp_wd_override if sp_wd_override is not None else cfg.sl_sp_wd
    head_lr = 1.0e-3

    opt = _make_adamw([
        {"params": [p for _, p in backbone_named], "lr": bb_lr, "weight_decay": 0.0},
        {"params": head_params, "lr": head_lr, "weight_decay": 0.02},
    ], device)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)
    eq_sl = model.equilibrate

    best_obj = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_every = max(250, steps // 3)
    mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)

    for step in range(1, steps + 1):
        model.train()
        sp = sp_names[int(rng.choice(len(sp_names), p=sp_w))]
        p = pools[sp]
        sel = _sample_batch(p)

        ia_np, ib_np = p["ia"][sel], p["ib"][sel]
        sw = rng.random(len(sel)) < 0.5
        a_in = np.where(sw, ib_np, ia_np)
        b_in = np.where(sw, ia_np, ib_np)

        uniq_np, inv_np = np.unique(np.concatenate([a_in, b_in]), return_inverse=True)
        uniq = torch.from_numpy(uniq_np).to(device)
        inv = torch.from_numpy(inv_np).to(device)
        inv_a, inv_b = inv[:len(a_in)], inv[len(a_in):]
        ty = torch.from_numpy(p["y"][sel]).to(device)
        tepi = torch.from_numpy(p["epi"][sel]).to(device)
        tpf = torch.from_numpy(p["pf"][sel]).to(device)
        tpara = torch.from_numpy(p["is_para"][sel]).to(device)
        tscr = torch.from_numpy(p["scr_id"][sel]).to(device)
        sp_t = torch.full((len(sel),), p["sp_id"], device=device, dtype=torch.long)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_u, q_u = model.encode_genes(X_u_gpu[uniq], X_s_gpu[uniq], universal_only=False)
            z0_u = model.basal_state(torch.full((len(uniq),), p["sp_id"], device=device, dtype=torch.long))
            z_u = eq_sl(z0_u, u_u + mode_ko)
            z0_b = model.basal_state(sp_t)

            logit, epi_pred, de_epi = model.score_sl_pairs(
                u_u[inv_a], u_u[inv_b], q_u[inv_a], q_u[inv_b], sp_t, tpf,
                z0=z0_b, z_a=z_u[inv_a], z_b=z_u[inv_b], eq_fn=eq_sl, universal_only=False,
            )
            lf = logit.float()
            ef = epi_pred.float()
            loss_bce = F.binary_cross_entropy_with_logits(lf, ty, pos_weight=torch.tensor(2.0, device=device))
            loss_rank = _stratified_rank_loss(lf, ty, tpara, tscr)
            loss_epi = F.smooth_l1_loss(ef, tepi) + 0.1 * F.smooth_l1_loss(-de_epi.float(), tepi)
            loss = loss_bce + loss_rank + 0.35 * loss_epi

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
        opt.step()

        lr_bb_now = opt.param_groups[0]["lr"]
        with torch.no_grad():
            for n, param in backbone_named:
                param.add_(theta0[n] - param, alpha=lr_bb_now * sp_wd)

        sched.step()

        if step % val_every == 0 or step == steps:
            vp = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, val_df, val_pf, device, universal_only=False, eq_fn=eq_sl)
            hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
            obj = 0.4 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.25 * hl["nonpara_auroc"]
            print(
                f"  [SL-FT {step:4d}/{steps}] loss={loss.item():.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x"
            )
            if obj > best_obj:
                best_obj = obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"  [SL-FT] done in {time.perf_counter()-t0:.1f}s (best val composite={best_obj:.4f})")
    return best_state


def grpo_rl_posttrain(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    val_df: pl.DataFrame,
    val_pf: dict[str, np.ndarray],
    device: torch.device,
    steps: int = 120,
    batch_episodes: int = 16,
    group_size: int = 8,
    universal_only: bool = False,
    seed: int = 0,
    val_split_name: str = "val",
    allowed_species: set[str] | None = None,
    allowed_contexts: set[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Verifiable-reward GRPO post-training on LatentEpistasisEnv targeting AUROC, NDCG@10, and Spearman."""
    if steps <= 0:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()
    env = LatentEpistasisEnv(split="train", pool_size=64, min_pos=2, seed=seed)
    if universal_only:
        env._pools = [ep for ep in env._pools if ep.species != "human"]
    if allowed_species is not None:
        env._pools = [ep for ep in env._pools if ep.species in allowed_species]
    if allowed_contexts is not None:
        env._pools = [ep for ep in env._pools if ep.context in allowed_contexts]
    if not env._pools:
        print("  [GRPO] skipped (no eligible episodes for split constraints)")
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    pool_w = np.ones(len(env._pools), dtype=np.float64)
    if not universal_only and allowed_species is None:
        sp_counts: dict[str, int] = {}
        for ep in env._pools:
            sp_counts[ep.species] = sp_counts.get(ep.species, 0) + 1
        for i, ep in enumerate(env._pools):
            base_w = 1.0 if ep.species in HEADLINE_SPECIES else 0.15
            pool_w[i] = base_w / max(1, sp_counts[ep.species])
        pool_w /= pool_w.sum()
    else:
        pool_w /= pool_w.sum()
    rng = np.random.default_rng(seed + 777)

    head_params = model.sl_head_parameters(universal_only=universal_only)
    ref_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ref_model = PrincipiaModel(
        model.cfg, uni.d_univ, uni.d_spec, uni.n_contexts, len(uni.pert_corpora), len(uni.viab_corpora)
    ).to(device)
    ref_model.load_state_dict(ref_state)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = _make_adamw(head_params, device, lr=2e-4, weight_decay=0.01)
    vp0 = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, val_df, val_pf, device, universal_only=universal_only)
    hl0 = _eval_subset(vp0, val_df, val_split_name=val_split_name)
    best_obj = 0.4 * hl0["auroc"] + 0.35 * hl0["mf_auroc"] + 0.25 * hl0["nonpara_auroc"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"  [GRPO    0/{steps}] init VAL AUROC={hl0['auroc']:.4f} MF={hl0['mf_auroc']:.4f} "
        f"NonPara={hl0['nonpara_auroc']:.4f} Lift1%={hl0['lift_1pct']:.2f}x rho={hl0['spearman']:.4f}"
    )

    val_every = max(40, steps // 3)
    mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
    rew_hist: list[float] = []

    for step in range(1, steps + 1):
        sel_idx = rng.choice(len(env._pools), size=batch_episodes, p=pool_w)
        episodes = []
        for idx in sel_idx:
            ep = env._pools[int(idx)]
            pos_i = np.flatnonzero(ep.labels == 1)
            neg_i = np.flatnonzero(ep.labels == 0)
            n_pos = min(len(pos_i), max(env.min_pos, env.pool_size // 8))
            n_neg = min(len(neg_i), env.pool_size - n_pos)
            sel = np.concatenate([rng.choice(pos_i, n_pos, replace=False), rng.choice(neg_i, n_neg, replace=False)])
            rng.shuffle(sel)
            episodes.append(type(ep)(
                species=ep.species, source=ep.source, context=ep.context,
                query_gene=ep.query_gene, candidates=ep.candidates[sel],
                labels=ep.labels[sel], epistasis=ep.epistasis[sel],
            ))
        env._active = episodes

        inv_parts, lat_parts, ep_lens = [], [], []
        model.eval()
        with torch.no_grad():
            for ep in episodes:
                sp = ep.species
                sp_id = SP_TO_ID[sp]
                k = len(ep.candidates)
                ep_lens.append(k)
                ga = [ep.query_gene] * k
                gb = [str(c) for c in ep.candidates]
                pf = torch.from_numpy(
                    uni.extract_pair_features(sp, ga, gb, universal_only=universal_only, contexts=[ep.context] * k)
                ).to(device)
                ia = np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64)
                ib = np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64)
                uniq_np = np.unique(np.concatenate([ia, ib]))
                u2l = {int(g): i for i, g in enumerate(uniq_np)}
                ta = torch.tensor([u2l[int(g)] for g in ia], device=device, dtype=torch.long)
                tb = torch.tensor([u2l[int(g)] for g in ib], device=device, dtype=torch.long)
                ug = torch.from_numpy(uniq_np).to(device)
                sp_u = torch.full((len(ug),), sp_id, device=device, dtype=torch.long)
                sp_k = torch.full((k,), sp_id, device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    u_u, q_u = model.encode_genes(X_u_gpu[ug], X_s_gpu[ug], universal_only=universal_only)
                    z0_u = model.basal_state(sp_u)
                    z_u = model.equilibrate(z0_u, u_u + mode_ko)
                    z0_k = model.basal_state(sp_k)
                    inv_i, lat_i, _ = model.extract_sl_pair_repr(
                        u_u[ta], u_u[tb], q_u[ta], q_u[tb], sp_k, pf,
                        z0=z0_k, z_a=z_u[ta], z_b=z_u[tb], universal_only=universal_only,
                    )
                inv_parts.append(inv_i.float())
                if lat_i is not None:
                    lat_parts.append(lat_i.float())

            inv_all = torch.cat(inv_parts, dim=0)
            lat_all = torch.cat(lat_parts, dim=0) if lat_parts else None
            ref_l, ref_e = ref_model.score_from_pair_repr(inv_all, lat_all, universal_only=universal_only)
            mu_ref = (ref_l.float() + 0.30 * ref_e.float()).detach()
            old_l, old_e = model.score_from_pair_repr(inv_all, lat_all, universal_only=universal_only)
            mu_old = (old_l.float() + 0.30 * old_e.float()).detach()

        sigma = 0.30 - 0.15 * (step / steps)
        eps = torch.randn(group_size, len(mu_old), device=device)
        actions = mu_old.unsqueeze(0) + sigma * eps
        rewards = np.zeros((batch_episodes, group_size), dtype=np.float32)
        offsets = np.cumsum([0] + ep_lens)
        for g in range(group_size):
            act_np = actions[g].cpu().numpy()
            slices = [act_np[offsets[i]:offsets[i + 1]] for i in range(batch_episodes)]
            r_g, _ = env.score_batch(slices)
            rewards[:, g] = r_g
        rew_hist.append(float(rewards.mean()))

        r_t = torch.from_numpy(rewards).to(device)
        adv = (r_t - r_t.mean(dim=1, keepdim=True)) / (r_t.std(dim=1, keepdim=True) + 1e-4)

        model.train()
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            cur_l, cur_e = model.score_from_pair_repr(inv_all, lat_all, universal_only=universal_only)
            mu_cur = cur_l.float() + 0.30 * cur_e.float()
            loss_pg = torch.zeros((), device=device)
            loss_kl = torch.zeros((), device=device)
            inv_2var = 0.5 / (sigma * sigma)
            for i in range(batch_episodes):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                m_c = mu_cur[s0:s1]
                m_o = mu_old[s0:s1]
                m_r = mu_ref[s0:s1]
                a_i = actions[:, s0:s1]
                inv_k = 1.0 / max(1, s1 - s0)
                lp_cur = -((a_i - m_c.unsqueeze(0)).pow(2).sum(dim=1) * inv_2var) * inv_k
                lp_old = -((a_i - m_o.unsqueeze(0)).pow(2).sum(dim=1) * inv_2var) * inv_k
                ratio = torch.exp((lp_cur - lp_old).clamp(-5.0, 5.0))
                ai = adv[i]
                surr1 = ratio * ai
                surr2 = ratio.clamp(0.8, 1.2) * ai
                loss_pg = loss_pg - torch.minimum(surr1, surr2).mean()
                loss_kl = loss_kl + ((m_c - m_r).pow(2).mean() * inv_2var)
            loss = (loss_pg + 0.05 * loss_kl) / batch_episodes
            loss.backward()
            nn.utils.clip_grad_norm_(head_params, 1.5, foreach=True)
            opt.step()

        if step % val_every == 0 or step == steps:
            vp = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, val_df, val_pf, device, universal_only=universal_only)
            hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
            obj = 0.4 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.25 * hl["nonpara_auroc"]
            print(
                f"  [GRPO {step:4d}/{steps}] rew={np.mean(rew_hist[-20:]):.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} "
                f"Lift1%={hl['lift_1pct']:.2f}x rho={hl['spearman']:.4f}"
            )
            if obj > best_obj:
                best_obj = obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    del ref_model
    model.load_state_dict(best_state)
    print(f"  [GRPO] done in {time.perf_counter()-t0:.1f}s (best val composite={best_obj:.4f})")
    return best_state


def _load_pretrained_backbone(model: PrincipiaModel, ckpt_path: Path, device: torch.device) -> None:
    """Load pretrained world-model weights (ignoring uninitialized/legacy SL head keys)."""
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    cur = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape and not k.startswith("sl_head.")}
    missing, _ = model.load_state_dict(filtered, strict=False)
    bad_missing = [k for k in missing if not k.startswith(("inv_skip.", "inv_sl_head.", "latent_sl_proj.", "cv3_sl_head."))]
    assert not bad_missing, f"Missing pretrained world-model keys: {bad_missing}"


def verify_symmetry(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    df: pl.DataFrame,
    device: torch.device,
    universal_only: bool = False,
) -> float:
    sub = df.filter(pl.col("species") == "human").head(256)
    if sub.height == 0:
        sub = df.head(256)
    swapped = sub.with_columns([pl.col("gene_b").alias("gene_a"), pl.col("gene_a").alias("gene_b")])
    pf1 = _precompute_split_pair_feats(uni, sub, universal_only=universal_only)
    pf2 = _precompute_split_pair_feats(uni, swapped, universal_only=universal_only)
    p1 = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, sub, pf1, device, universal_only=universal_only)
    p2 = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, swapped, pf2, device, universal_only=universal_only)
    return float(np.max(np.abs(p1 - p2)))


def main() -> None:
    torch.set_float32_matmul_precision("high")
    ap = argparse.ArgumentParser(description="Principia: Scalable Perturbation World Model for SLB 1")
    ap.add_argument("--size", choices=list(CONFIGS.keys()), default="m")
    ap.add_argument("--pretrain-minutes", type=float, default=45.0)
    ap.add_argument("--sl-steps", type=int, default=900)
    ap.add_argument("--rl-steps", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tracks", type=str, default="cv3,xspecies,loao")
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--skip-pretrain", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    if args.build_cache_only:
        build_principia_cache(force=False)
        return

    tracks = {t.strip().lower() for t in args.tracks.split(",") if t.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CONFIGS[args.size]
    uni = PrincipiaUniverse()
    use_compile = not args.no_compile

    X_u_gpu = torch.from_numpy(uni.X_univ).to(device)
    X_s_gpu = torch.from_numpy(uni.X_spec).to(device)

    model = PrincipiaModel(
        cfg=cfg,
        d_univ=uni.d_univ,
        d_spec=uni.d_spec,
        n_contexts=uni.n_contexts,
        n_corpora=len(uni.pert_corpora),
        n_viab=len(uni.viab_corpora),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"=== Principia-{cfg.size.upper()} ({n_params:,d} params) on {dev_name} (compile={use_compile}, tracks={sorted(tracks)}) ===")

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xte_df = load_split("xspecies_test")

    val_pf = _precompute_split_pair_feats(uni, va_df, universal_only=False)
    test_pf = _precompute_split_pair_feats(uni, te_df, universal_only=False)

    val_pert_batches = uni.build_fixed_val_pert_batches(n_batches=24, batch_size=128, n_readouts=256)
    val_viab_batches = uni.build_fixed_val_viab_batches(n_batches=12, batch_size=256)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"principia_{cfg.size}_scaling.jsonl"
    ckpt_path = RESULTS_DIR / f"principia_{cfg.size}_pretrained.pt"

    if args.skip_pretrain and ckpt_path.exists():
        _load_pretrained_backbone(model, ckpt_path, device)
        scaling_records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.exists() else []
    else:
        scaling_records = pretrain_world_model(
            model, uni, X_u_gpu, X_s_gpu,
            val_pert_batches, val_viab_batches,
            va_df, val_pf, device,
            max_minutes=args.pretrain_minutes,
            log_path=log_path,
            ckpt_path=ckpt_path,
            compile_model=use_compile,
        )

    pretrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_vm = evaluate_world_model(model, X_u_gpu, X_s_gpu, val_pert_batches, val_viab_batches, device)
    zs_test = predict_zero_sl_bridge(model, uni, X_u_gpu, X_s_gpu, te_df, test_pf, device)
    zs_res = evaluate(zs_test, split="test", boot=50)
    final_obs = scaling_records[-1]["readouts_seen"] if scaling_records else 0
    print(
        f"[Principia-{cfg.size.upper()} Pretrained Zero-SL Test] "
        f"AUROC={zs_res['headline']['auroc']:.4f} MF={zs_res['headline']['mf_auroc']:.4f} "
        f"Human={zs_res['species']['human']['auroc']:.4f} | val_pert_nll={final_vm['val_pert_nll']:.4f} "
        f"(obs={final_obs/1e9:.2f}B)"
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sl_bs = 384 if cfg.d_model <= 320 else 128
    summary_path = RESULTS_DIR / f"principia_{cfg.size}_scaling_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({
        "size": cfg.size,
        "params": int(n_params),
        "device": dev_name,
        "final_world_model": final_vm,
        "zero_sl_test": {"headline": zs_res["headline"], "human": zs_res["species"]["human"]},
        "trajectory": scaling_records,
    })

    # Track 1: SLB 1 Strict CV3 + Clinical Multi-Ancestry MSK-IMPACT 50K Paralog Validation
    if "cv3" in tracks:
        cv3_preds = []
        msk_df = build_msk_paralog_clinical_pairs()
        msk_pair_df: pl.DataFrame | None = None
        msk_pf: dict[str, np.ndarray] | None = None
        if msk_df is not None and msk_df.height > 0:
            uniq_p = msk_df.select(["gene_a", "gene_b"]).unique().sort(["gene_a", "gene_b"])
            msk_pair_df = uniq_p.with_columns([pl.lit("human").alias("species"), pl.lit("pan_cancer").alias("context")])
            msk_pf = _precompute_split_pair_feats(uni, msk_pair_df, universal_only=False)
        msk_preds_list = []

        for seed in range(args.seeds):
            print(f"\n--- Principia-{cfg.size.upper()} CV3 Seed {seed} ---")
            torch.manual_seed(seed)
            m = PrincipiaModel(cfg, uni.d_univ, uni.d_spec, uni.n_contexts, len(uni.pert_corpora), len(uni.viab_corpora)).to(device)
            m.load_state_dict(pretrained_state)
            finetune_sl(
                m, uni, X_u_gpu, X_s_gpu, tr_df, va_df, val_pf, device,
                steps=args.sl_steps, batch_size=sl_bs, universal_only=False, compile_model=use_compile, seed=seed,
            )
            grpo_rl_posttrain(
                m, uni, X_u_gpu, X_s_gpu, va_df, val_pf, device,
                steps=args.rl_steps, universal_only=False, seed=seed,
            )
            if seed == 0:
                asym = verify_symmetry(m, uni, X_u_gpu, X_s_gpu, te_df, device, universal_only=False)
                print(f"  [CV3 Symmetry] max |s(A,B)-s(B,A)| = {asym:.2e}")
                assert asym < 1e-3, f"Symmetry violation: {asym}"
                torch.save(m.state_dict(), RESULTS_DIR / f"principia_{cfg.size}_cv3.pt")
            cv3_preds.append(predict_sl_df(m, uni, X_u_gpu, X_s_gpu, te_df, test_pf, device, universal_only=False))
            if msk_pair_df is not None and msk_pf is not None:
                msk_preds_list.append(predict_sl_df(m, uni, X_u_gpu, X_s_gpu, msk_pair_df, msk_pf, device, universal_only=False))
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        cv3_pred = np.mean(cv3_preds, axis=0)
        assert np.isfinite(cv3_pred).all() and cv3_pred.std() > 1e-6
        cv3_res = evaluate(cv3_pred, split="test", boot=100)
        save_result(
            f"principia_{cfg.size}",
            cv3_res,
            family="Principia World Model",
            year="2026",
            paper=f"Principia-{cfg.size.upper()} ({n_params/1e6:.1f}M params, ours)",
            notes=(
                f"{n_params:,d} params | M={cfg.n_slots}, d={cfg.d_model}, L={cfg.n_layers}, K={cfg.n_steps} | "
                f"Pretrained on {final_obs/1e9:.1f}B full-panel readouts ({uni.meta['tot_train_trajectories']:,d} trajectories) | "
                f"Cell-line x0(c) + PaxDB + stratified within-screen/subtype ranking + GRPO RL | "
                f"Held-out pert NLL={final_vm['val_pert_nll']:.4f} nats"
            ),
            track="cv3",
        )
        hl = cv3_res["headline"]
        print(
            f"\n=== Principia-{cfg.size.upper()} CV3 TEST ===\n"
            f"HEADLINE  AUROC={hl['auroc']:.4f}  MF={hl['mf_auroc']:.4f}  NonPara={hl['nonpara_auroc']:.4f}  "
            f"AUPRC={hl['auprc']:.4f}  Lift@1%={hl['lift_1pct']:.2f}x  Spearman={hl['spearman']:.4f}"
        )
        for sp, d in cv3_res["species"].items():
            print(f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF={d['mf_auroc']:.4f}  NonPara={d['nonpara_auroc']:.4f}  Lift@1%={d['lift_1pct']:.2f}x")
        summary["cv3_test"] = cv3_res["headline"]

        if msk_pair_df is not None and msk_preds_list:
            msk_mean = np.mean(msk_preds_list, axis=0)
            p_scores = {
                (a, b): float(s)
                for a, b, s in zip(msk_pair_df["gene_a"].to_list(), msk_pair_df["gene_b"].to_list(), msk_mean)
            }
            msk_res = evaluate_msk_clinical_paralog(p_scores, msk_df=msk_df)
            summary["msk_clinical_paralog"] = msk_res
            print(f"\n=== Principia-{cfg.size.upper()} MSK-IMPACT 50K Clinical Paralog Depletion by Ancestry ===")
            for anc, d in sorted(msk_res.items()):
                print(
                    f"  {anc:12s} (n={d['n_pairs']:3d}, dep={d['n_depleted']:2d}): "
                    f"AUROC={d['depletion_auroc']:.4f}  Spearman={d['depletion_spearman']:+.4f}"
                )

    # Track 2: Cross-Species Zero-Shot Human (Frozen Pretrained World-Model Backbone)
    if "xspecies" in tracks:
        print(f"\n=== Principia-{cfg.size.upper()} Cross-Species Zero-Shot Human (Frozen Backbone) ===")
        x_tr_clean = tr_df.filter(pl.col("species") != "human")
        x_va_clean = va_df.filter(pl.col("species") != "human")
        x_va_pf = _precompute_split_pair_feats(uni, x_va_clean, universal_only=True)
        x_te_pf = _precompute_split_pair_feats(uni, xte_df, universal_only=True)

        xs_preds = []
        for seed in range(args.seeds):
            torch.manual_seed(100 + seed)
            mx = PrincipiaModel(cfg, uni.d_univ, uni.d_spec, uni.n_contexts, len(uni.pert_corpora), len(uni.viab_corpora)).to(device)
            mx.load_state_dict(pretrained_state)
            finetune_sl(
                mx, uni, X_u_gpu, X_s_gpu, x_tr_clean, x_va_clean, x_va_pf, device,
                steps=1200, batch_size=sl_bs, universal_only=True, compile_model=use_compile, seed=100 + seed,
            )
            grpo_rl_posttrain(
                mx, uni, X_u_gpu, X_s_gpu, x_va_clean, x_va_pf, device,
                steps=args.rl_steps, universal_only=True, seed=100 + seed,
            )
            if seed == 0:
                asym = verify_symmetry(mx, uni, X_u_gpu, X_s_gpu, xte_df, device, universal_only=True)
                print(f"  [XSpecies Symmetry] max |s(A,B)-s(B,A)| = {asym:.2e}")
                assert asym < 1e-3, f"Symmetry violation: {asym}"
            xs_preds.append(predict_sl_df(mx, uni, X_u_gpu, X_s_gpu, xte_df, x_te_pf, device, universal_only=True))
            del mx
            if device.type == "cuda":
                torch.cuda.empty_cache()

        xs_pred = np.mean(xs_preds, axis=0)
        assert np.isfinite(xs_pred).all() and xs_pred.std() > 1e-6
        xs_res = evaluate(xs_pred, split="xspecies_test", boot=100)
        save_result(
            f"principia_{cfg.size}",
            xs_res,
            family="Principia World Model",
            year="2026",
            paper=f"Principia-{cfg.size.upper()} ({n_params/1e6:.1f}M params, ours)",
            notes=(
                f"Zero human SL pairs | Frozen {n_params:,d}-param world model ({final_obs/1e9:.1f}B readouts) | "
                f"Coordinate-free invariant head + PaxDB + stratified ranking + GRPO RL"
            ),
            track="xspecies",
        )
        xhl = xs_res["headline"]
        print(
            f"\n=== Principia-{cfg.size.upper()} X-SPECIES ZERO-SHOT HUMAN TEST ===\n"
            f"HUMAN ZERO-SHOT  AUROC={xhl['auroc']:.4f}  MF={xhl['mf_auroc']:.4f}  NonPara={xhl['nonpara_auroc']:.4f}  "
            f"AUPRC={xhl['auprc']:.4f}  Lift@1%={xhl['lift_1pct']:.2f}x  Spearman={xhl['spearman']:.4f}"
        )
        summary["xspecies_test"] = xs_res["headline"]

    # Track 3: Leave-One-Ancestry-Out (Strict CV3 x Ancestry-Disjoint Human Transfer)
    if "loao" in tracks:
        build_loao_splits(force=False)
        loao_summary: dict[str, Any] = {}
        for loao_track, tr_sp, va_sp, te_sp, n_st, bb_lr_lo, sp_wd_lo, base_seed in (
            ("loao_eur_to_noneur", "loao_eur_train", "loao_eur_val", "loao_noneur_test", 700, 8e-5, 0.03, 200),
            ("loao_eas_to_other", "loao_eas_train", "loao_eas_val", "loao_other_test", 400, 4e-5, 0.08, 300),
        ):
            print(f"\n=== Principia-{cfg.size.upper()} LOAO: {loao_track} ===")
            l_tr = load_split(tr_sp)
            l_va = load_split(va_sp)
            l_te = load_split(te_sp)
            l_va_pf = _precompute_split_pair_feats(uni, l_va, universal_only=False)
            l_te_pf = _precompute_split_pair_feats(uni, l_te, universal_only=False)
            allowed_ctxs = set(l_tr["context"].unique().to_list())

            l_preds = []
            asym_l = 0.0
            for seed in range(args.seeds):
                torch.manual_seed(base_seed + seed)
                ml = PrincipiaModel(cfg, uni.d_univ, uni.d_spec, uni.n_contexts, len(uni.pert_corpora), len(uni.viab_corpora)).to(device)
                ml.load_state_dict(pretrained_state)
                finetune_sl(
                    ml, uni, X_u_gpu, X_s_gpu, l_tr, l_va, l_va_pf, device,
                    steps=n_st, batch_size=sl_bs, universal_only=False, compile_model=use_compile,
                    seed=base_seed + seed, val_split_name=va_sp,
                    bb_lr_override=bb_lr_lo, sp_wd_override=sp_wd_lo,
                )
                grpo_rl_posttrain(
                    ml, uni, X_u_gpu, X_s_gpu, l_va, l_va_pf, device,
                    steps=max(60, args.rl_steps // 2), universal_only=False, seed=base_seed + seed,
                    val_split_name=va_sp, allowed_species={"human"}, allowed_contexts=allowed_ctxs,
                )
                if seed == 0:
                    asym_l = verify_symmetry(ml, uni, X_u_gpu, X_s_gpu, l_te, device, universal_only=False)
                    print(f"  [{loao_track} Symmetry] max |s(A,B)-s(B,A)| = {asym_l:.2e}")
                    assert asym_l < 1e-3, f"Symmetry violation: {asym_l}"
                l_preds.append(predict_sl_df(ml, uni, X_u_gpu, X_s_gpu, l_te, l_te_pf, device, universal_only=False))
                del ml
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            l_pred = np.mean(l_preds, axis=0)
            assert np.isfinite(l_pred).all() and l_pred.std() > 1e-6
            l_res = evaluate_loao(l_pred, split=te_sp)
            l_res["symmetry_max_diff"] = float(asym_l)
            out_obj = {
                "name": f"principia_{cfg.size}",
                "track": loao_track,
                "family": "Principia World Model",
                "notes": f"Trained strictly on {tr_sp}, validated on {va_sp}, zero-shot tested on unseen-gene {te_sp}.",
                **l_res,
            }
            (RESULTS_DIR / f"principia_{cfg.size}_{loao_track}.json").write_text(json.dumps(out_obj, indent=2))
            lhl = l_res["headline"]
            ancs_str = " | ".join(
                f"{a}={d['auroc']:.4f}(MF={d['mf_auroc']:.4f},L1={d['lift_1pct']:.2f}x)"
                for a, d in sorted(l_res["ancestries"].items())
            )
            print(
                f"=== Principia-{cfg.size.upper()} {loao_track.upper()} ===\n"
                f"  MACRO  AUROC={lhl['auroc']:.4f}  MF={lhl['mf_auroc']:.4f}  NonPara={lhl['nonpara_auroc']:.4f}  "
                f"Lift@1%={lhl['lift_1pct']:.2f}x | {ancs_str}"
            )
            loao_summary[loao_track] = {"headline": lhl, "ancestries": l_res["ancestries"]}
        summary["loao_test"] = loao_summary

    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
