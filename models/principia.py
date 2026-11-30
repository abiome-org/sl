"""Principia: Cell-State & Evolutionary-Knockout Conditioned Perturbation World Model for SLB 1."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.ancestry import (
    LOAO_FOLDS,
    build_loao_splits,
    combine_loao_folds,
    evaluate_loao_fold,
)
from sl.corpus import (
    CANONICAL_EVO_PHYLO_IDS,
    CANONICAL_EVO_TUMOR_IDS,
    CELL_X0_DIM,
    COMBO_CORPORA,
    DOSAGE_DIM,
    DOSAGE_SCALE,
    EVO_KO_CORPORA,
    MODE_DOUBLE,
    MODE_DRUG,
    MODE_KO,
    MONO_CORPORA,
    N_PHENO_TERMS,
    NUM_MODES,
    PAIR_FEAT_DIM,
    PERT_EPI_CORPORA,
    PHENO_CORPORA,
    SP_TO_ID,
    SPECIES_LIST,
    PrincipiaUniverse,
    _load_phenotype_sets,
    _resolve_cell_str,
    build_principia_cache,
)
from sl.data import DATA_DIR, HEADLINE_SPECIES, REPO_ROOT, load_split
from sl.eval import evaluate, fast_auroc, matched_fitness_auroc, save_result

RESULTS_DIR = REPO_ROOT / "results"
LOG_2PI = math.log(2.0 * math.pi)
INV_DYN_DIM = 36
LAT_BLOCKS = 10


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
    sl_backbone_lr: float = 3.0e-5
    sl_sp_wd: float = 0.12


CONFIGS: dict[str, PrincipiaConfig] = {
    "xs": PrincipiaConfig(
        size="xs", n_slots=16, d_model=128, n_layers=1, n_steps=4, n_heads=4, d_ff=384,
        dropout=0.08, batch_size=1024, lr=1.6e-3, weight_decay=0.04, input_noise=0.04,
        sl_backbone_lr=4.0e-5, sl_sp_wd=0.12,
    ),
    "s": PrincipiaConfig(
        size="s", n_slots=32, d_model=320, n_layers=2, n_steps=6, n_heads=8, d_ff=960,
        dropout=0.10, batch_size=1024, lr=8e-4, weight_decay=0.05, input_noise=0.05,
        sl_backbone_lr=2.5e-5, sl_sp_wd=0.12,
    ),
    "m": PrincipiaConfig(
        size="m", n_slots=48, d_model=640, n_layers=4, n_steps=4, n_heads=10, d_ff=1920,
        dropout=0.10, batch_size=512, lr=4e-4, weight_decay=0.05, input_noise=0.06,
        sl_backbone_lr=2.0e-5, sl_sp_wd=0.12,
    ),
}


class CellBankGPU:
    """Compact GPU-resident basal cell-state embeddings, lineage IDs, and quantized per-gene dosage table."""

    def __init__(self, uni: PrincipiaUniverse, device: torch.device) -> None:
        self.cell_x0 = torch.from_numpy(uni.cell_x0).to(device)
        self.cell_lin = torch.from_numpy(uni.cell_lineage_id.astype(np.int64)).to(device)
        self.gene_to_hslot = torch.from_numpy(uni.gene_to_hslot.astype(np.int64)).to(device)
        self.cell_dosage_i8 = torch.from_numpy(uni.cell_dosage_i8).to(device)

    def lookup_dosage(self, cell_idx: torch.Tensor, gene_ids: torch.Tensor) -> torch.Tensor:
        """Return `(..., 5)` float32 `[expr_z, cn_z, is_inact, is_mut_dam, has_cell]` directly on GPU."""
        safe_g = gene_ids.clamp(min=0)
        hslots = self.gene_to_hslot[safe_g]
        c_in = cell_idx if gene_ids.ndim == 1 else cell_idx.unsqueeze(-1).expand_as(safe_g)
        raw = self.cell_dosage_i8[c_in, hslots].float()
        expr_z = raw[..., 0] * DOSAGE_SCALE
        cn_z = raw[..., 1] * DOSAGE_SCALE
        inact = (raw[..., 2] > 0).float()
        mut = (raw[..., 3] > 0).float()
        has_c = ((c_in > 0) & (hslots > 0) & (gene_ids >= 0)).float()
        return torch.stack([expr_z, cn_z, inact, mut, has_c], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d = d
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.d,), self.weight.to(x.dtype), self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CellStateEncoder(nn.Module):
    """Encodes basal cell state `X_0(c)` + lineage into global FiLM + low-rank per-slot modulation."""

    def __init__(self, d_x0: int, n_slots: int, d_model: int, n_lineages: int) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.d_model = d_model
        self.r_slot = min(32, max(8, d_model // 4))
        self.lin_emb = nn.Embedding(max(64, n_lineages + 4), d_model)
        self.x0_mlp = nn.Sequential(
            nn.Linear(d_x0, d_model),
            RMSNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.to_film = nn.Linear(d_model, 2 * d_model)
        self.to_slot_lr = nn.Linear(d_model, n_slots * self.r_slot)
        self.slot_up = nn.Linear(self.r_slot, d_model, bias=False)
        nn.init.normal_(self.lin_emb.weight, std=0.05)
        nn.init.normal_(self.to_film.weight, std=0.02)
        nn.init.zeros_(self.to_film.bias)
        nn.init.normal_(self.slot_up.weight, std=0.02)

    def forward(
        self,
        z_base: torch.Tensor,
        x0_vec: torch.Tensor | None,
        lin_id: torch.Tensor,
        has_cell: torch.Tensor,
    ) -> torch.Tensor:
        h = self.lin_emb(lin_id)
        if x0_vec is not None:
            h = h + self.x0_mlp(x0_vec) * has_cell.to(h.dtype)
            gate = has_cell.to(z_base.dtype).unsqueeze(-1)
        else:
            gate = (lin_id > 0).to(z_base.dtype).view(-1, 1, 1)
        sc, sh = self.to_film(h).chunk(2, dim=-1)
        slot_lr = F.silu(self.to_slot_lr(h)).view(h.shape[0], self.n_slots, self.r_slot)
        slot_delta = self.slot_up(slot_lr)
        mod = z_base * (1.0 + 0.15 * torch.tanh(sc).unsqueeze(1)) + 0.15 * sh.unsqueeze(1) + 0.15 * slot_delta
        return z_base + gate * (mod - z_base)


class CellStateBlock(nn.Module):
    """Continuous cell-state block: FiLM intervention + fused p_diff attention + triangular mixing + SwiGLU."""

    def __init__(self, d: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = RMSNorm(d)
        self.film = nn.Linear(d, 3 * d)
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
        h = self.norm1(z) * (1.0 + 0.5 * torch.tanh(scale).unsqueeze(1)) + 0.5 * torch.tanh(shift).unsqueeze(1)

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


class UnivResDCNHead(nn.Module):
    """Coordinate-free zero-init residual DCN-v2 + SwiGLU head for cross-species zero-shot SL transfer."""

    def __init__(self, in_dim: int, drop: float = 0.20, rank: int = 24, hid: int = 96) -> None:
        super().__init__()
        self.skip = nn.Linear(in_dim, 2)
        self.norm_in = RMSNorm(in_dim)
        self.cross_u = nn.Linear(in_dim, rank, bias=False)
        self.cross_v = nn.Linear(rank, in_dim, bias=True)
        self.fc1 = nn.Linear(in_dim, 2 * hid)
        self.norm1 = RMSNorm(hid)
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, 2)
        nn.init.zeros_(self.cross_v.weight)
        nn.init.zeros_(self.cross_v.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float().clamp(-8.0, 8.0)
            xn = self.norm_in(xf)
            xc = xn + 0.25 * xn * torch.tanh(self.cross_v(self.cross_u(xn)))
            a, b = self.fc1(xc).chunk(2, dim=-1)
            h = self.drop1(self.norm1(F.silu(a) * b))
            return self.skip(xf) + self.fc2(h)


class FactorizedLatentProj(nn.Module):
    """Scale-invariant shared low-rank bottleneck across 10 symmetric epistasis-attention latent blocks."""

    def __init__(
        self,
        d_model: int,
        n_blocks: int = LAT_BLOCKS,
        out_dim: int = 48,
        rank: int = 20,
        drop: float = 0.35,
        branch_drop: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.branch_drop = branch_drop
        self.in_norm = RMSNorm(d_model)
        self.in_drop = nn.Dropout(drop)
        self.z_proj = nn.Linear(d_model, rank, bias=False)
        self.u_proj = nn.Linear(d_model, rank, bias=False)
        self.q_proj = nn.Linear(d_model, rank, bias=False)
        self.mix = nn.Sequential(
            RMSNorm(n_blocks * rank),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(n_blocks * rank, out_dim),
            RMSNorm(out_dim),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
        )

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        b = lat.shape[0]
        blocks = self.in_drop(self.in_norm(lat.float().view(b, self.n_blocks, self.d_model)))
        z_r = self.z_proj(blocks[:, :6])
        u_r = self.u_proj(blocks[:, 6:9])
        q_r = self.q_proj(blocks[:, 9:10])
        cat = torch.cat([z_r, u_r, q_r], dim=1).reshape(b, -1)
        out = self.mix(cat)
        if self.training and self.branch_drop > 0.0:
            keep = (torch.rand((b, 1), device=out.device, dtype=out.dtype) > self.branch_drop).to(out.dtype)
            out = out * keep / (1.0 - self.branch_drop)
        return out


class RegularizedSpeciesFiLMHead(nn.Module):
    """Species-conditioned FiLM + factorized latent bottleneck + regularized per-species residual adapter."""

    def __init__(
        self,
        inv_dim: int,
        d_model: int,
        n_lat_blocks: int = LAT_BLOCKS,
        n_species: int = len(SPECIES_LIST),
    ) -> None:
        super().__init__()
        lat_out = 48
        hid = 160
        self.sp_emb = nn.Embedding(n_species, 24)
        self.lat_proj = FactorizedLatentProj(d_model, n_lat_blocks, out_dim=lat_out, rank=20, drop=0.35, branch_drop=0.20)
        cat_dim = inv_dim + lat_out
        self.in_norm = RMSNorm(cat_dim)
        self.in_film = nn.Linear(24, 2 * cat_dim)
        nn.init.zeros_(self.in_film.weight)
        nn.init.zeros_(self.in_film.bias)

        self.shared_skip = nn.Linear(inv_dim, 2)
        self.sp_skip = nn.Embedding(n_species, inv_dim * 2)
        nn.init.zeros_(self.sp_skip.weight)
        self.sp_bias = nn.Embedding(n_species, 2)
        nn.init.zeros_(self.sp_bias.weight)

        self.trunk = nn.Sequential(
            nn.Linear(cat_dim + 24, hid),
            RMSNorm(hid),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hid, 64),
            RMSNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.shared_out = nn.Linear(64, 2)
        self.sp_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(64, 32),
                RMSNorm(32),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(32, 2),
            )
            for _ in range(n_species)
        ])
        for ad in self.sp_adapters:
            nn.init.zeros_(ad[-1].weight)
            nn.init.zeros_(ad[-1].bias)

    def forward(self, inv_in: torch.Tensor, lat: torch.Tensor, sp_id: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            inv_n = inv_in.float().clamp(-8.0, 8.0)
            lp = self.lat_proj(lat.float())
            sp_v = self.sp_emb(sp_id).float()
            x = self.in_norm(torch.cat([inv_n, lp], dim=-1))
            sc, sh = self.in_film(sp_v).chunk(2, dim=-1)
            x = x * (1.0 + 0.5 * torch.tanh(sc)) + 0.5 * sh

            w_sp = self.sp_skip(sp_id).float().view(-1, inv_n.shape[-1], 2)
            skip_out = self.shared_skip(inv_n) + torch.bmm(inv_n.unsqueeze(1), w_sp).squeeze(1) + self.sp_bias(sp_id).float()

            h = self.trunk(torch.cat([x, sp_v], dim=-1))
            shared_res = self.shared_out(h)
            sp_res = torch.zeros_like(skip_out)
            for sid in torch.unique(sp_id):
                s_int = int(sid.item())
                m = sp_id == sid
                sp_res[m] = self.sp_adapters[s_int](h[m]).to(sp_res.dtype)
            return skip_out + shared_res + sp_res


class PrincipiaModel(nn.Module):
    """Cell-state & evolutionary-knockout conditioned continuous perturbation world model."""

    def __init__(
        self,
        cfg: PrincipiaConfig,
        d_univ: int,
        d_spec: int,
        n_contexts: int,
        n_corpora: int,
        n_viab: int,
        n_lineages: int = 36,
        d_cell_x0: int = CELL_X0_DIM,
        d_pair: int = PAIR_FEAT_DIM,
        n_evo_cohorts: int = len(EVO_KO_CORPORA),
        n_pheno_terms: int = N_PHENO_TERMS,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_viab = n_viab
        self.n_evo_cohorts = max(1, n_evo_cohorts)
        self.n_pheno_terms = max(1, n_pheno_terms)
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

        # Local per-gene dosage & somatic alteration FiLM modulation (zero-init -> identity at step 0)
        self.dosage_film = nn.Sequential(
            nn.Linear(DOSAGE_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 2 * d),
        )
        nn.init.zeros_(self.dosage_film[-1].weight)
        nn.init.zeros_(self.dosage_film[-1].bias)

        self.z0_slots = nn.Parameter(torch.randn(1, m, d) * 0.02)
        self.species_emb = nn.Embedding(len(SPECIES_LIST), d)
        self.corpus_emb = nn.Embedding(max(64, n_corpora + 4), d)
        self.ctx_emb = nn.Embedding(max(128, n_contexts + 4), d)
        self.mode_emb = nn.Embedding(NUM_MODES, d)
        self.dose_proj = nn.Linear(1, d)
        self.ctx_to_z0 = nn.Linear(d, 2 * d)

        # Basal cell-state encoder E_theta(X_0(c)) + stop-grad EMA target encoder for latent JEPA
        self.cell_enc = CellStateEncoder(d_cell_x0, m, d, n_lineages)
        self.cell_enc_ema = copy.deepcopy(self.cell_enc)
        for p in self.cell_enc_ema.parameters():
            p.requires_grad_(False)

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

        self.viab_corpus_emb = nn.Embedding(max(48, n_viab + len(MONO_CORPORA) + 8), d)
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

        # Pretraining compositional synergy / conditional epistasis head
        self.combo_corpus_emb = nn.Embedding(max(16, len(COMBO_CORPORA) + 4), 16)
        self.combo_epi_head = nn.Sequential(
            nn.Linear(9 + 16, 64),
            RMSNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Pretraining evolutionary & somatic tumor double-LOF knockout selection head (34 cohorts)
        # Combines 14 coordinate-free dynamics scalars + 32d symmetric latent pathway bottleneck + 24d cohort emb
        self.evo_lat_proj = nn.Sequential(
            nn.Linear(4 * d, 32),
            RMSNorm(32),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.evo_cohort_emb = nn.Embedding(max(48, self.n_evo_cohorts + 8), 24)
        self.evo_ko_head = nn.Sequential(
            nn.Linear(14 + 32 + 24, 128),
            RMSNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            RMSNorm(64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        # Pretraining multi-species single-gene mutant phenotype ontology head
        self.pheno_head = nn.Sequential(
            RMSNorm(2 * d),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, self.n_pheno_terms),
        )

        # Coordinate-free universal head (36 world-model dynamics scalars + 96 lossless pair features)
        inv_in = INV_DYN_DIM + d_pair
        self.univ_sl_head = UnivResDCNHead(inv_in, drop=0.20, rank=24, hid=96)
        # Species-conditioned FiLM + factorized epistasis-attention latent head for supervised CV3 & LOAO
        self.cv3_sl_head = RegularizedSpeciesFiLMHead(inv_in, d, n_lat_blocks=LAT_BLOCKS, n_species=len(SPECIES_LIST))
        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, std=0.05)
        nn.init.zeros_(self.cv3_sl_head.sp_skip.weight)
        nn.init.zeros_(self.cv3_sl_head.sp_bias.weight)
        self.cell_enc_ema.load_state_dict(self.cell_enc.state_dict())

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996) -> None:
        for p_ema, p_on in zip(self.cell_enc_ema.parameters(), self.cell_enc.parameters()):
            p_ema.data.lerp_(p_on.data, 1.0 - momentum)

    def sl_head_parameters(self, universal_only: bool = False) -> list[nn.Parameter]:
        if universal_only:
            return list(self.univ_sl_head.parameters())
        return list(self.cv3_sl_head.parameters())

    def encode_genes(
        self,
        x_u: torch.Tensor,
        x_s: torch.Tensor,
        universal_only: bool = False,
        noise_std: float = 0.0,
        dosage: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and noise_std > 0.0:
            x_u = x_u + torch.randn_like(x_u) * noise_std
            if not universal_only:
                x_s = x_s + torch.randn_like(x_s) * noise_std
        h = self.univ_enc(x_u)
        if not universal_only:
            h = h + self.spec_enc(x_s)
        u = self.op_proj(h)
        q = self.readout_proj(h)
        if not universal_only and dosage is not None:
            d_in = dosage.to(u.dtype)
            d_sc, d_sh = self.dosage_film(d_in).chunk(2, dim=-1)
            gate = d_in[..., -1:]
            u = u * (1.0 + 0.25 * torch.tanh(d_sc) * gate) + 0.25 * d_sh * gate
        return u, q

    def basal_state(
        self,
        species_id: torch.Tensor,
        corpus_id: torch.Tensor | None = None,
        ctx_id: torch.Tensor | None = None,
        cell_idx: torch.Tensor | None = None,
        cell_bank: CellBankGPU | None = None,
        universal_only: bool = False,
        use_x0: bool = True,
        use_ema: bool = False,
    ) -> torch.Tensor:
        c = self.species_emb(species_id)
        if corpus_id is not None:
            c = c + self.corpus_emb(corpus_id)
        if ctx_id is not None:
            c = c + self.ctx_emb(ctx_id)
        sc, sh = self.ctx_to_z0(c).chunk(2, dim=-1)
        z0 = self.z0_slots.expand(species_id.shape[0], -1, -1)
        z0 = z0 * (1.0 + 0.1 * torch.tanh(sc).unsqueeze(1)) + 0.1 * sh.unsqueeze(1)
        if not universal_only and cell_idx is not None and cell_bank is not None:
            enc = self.cell_enc_ema if use_ema else self.cell_enc
            lin_id = cell_bank.cell_lin[cell_idx]
            has_c = (cell_idx > 0).float().unsqueeze(-1)
            x0_vec = cell_bank.cell_x0[cell_idx] if use_x0 else None
            z0 = enc(z0, x0_vec, lin_id, has_c)
        return z0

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
        sr = self.slot_reduce(torch.cat([z_post, z_post - z0], dim=-1))
        w = torch.softmax(self.pool_logits(sr), dim=1)
        pooled = torch.bmm(w.transpose(1, 2), sr).reshape(sr.shape[0], -1)
        cell_h = F.silu(self.cell_proj(self.cell_norm(pooled)))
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
        h_mu, h_lv, b_mu, b_lv = self._cell_readout_factors(z_post, z0)
        q_mu = self.q_to_mu(q_read)
        q_lv = self.q_to_lv(q_read)
        scale = self.cfg.d_model ** -0.5
        mu = (h_mu @ q_mu.T) * scale + b_mu + self.q_mu_bias(q_read).squeeze(-1)
        lv = ((h_lv @ q_lv.T) * scale + b_lv + self.q_lv_bias(q_read).squeeze(-1)).clamp(-2.5, 4.0)
        return mu, lv

    def fused_readout_nll(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        q_read: torch.Tensor,
        y_f16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        h_mu, h_lv, b_mu, b_lv = self._cell_readout_factors(z_post, z0)
        q_mu = self.q_to_mu(q_target)
        q_lv = self.q_to_lv(q_target)
        scale = self.cfg.d_model ** -0.5
        mu = (h_mu * q_mu).sum(dim=-1) * scale + b_mu.squeeze(-1) + self.q_mu_bias(q_target).squeeze(-1)
        lv = ((h_lv * q_lv).sum(dim=-1) * scale + b_lv.squeeze(-1) + self.q_lv_bias(q_target).squeeze(-1)).clamp(-2.5, 4.0)
        return mu, lv

    def predict_viability(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        viab_id: torch.Tensor,
        ctx_hash: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta_pool = (z_post - z0).mean(dim=1)
        c = self.viab_corpus_emb(viab_id)
        if ctx_hash is not None:
            c = c + self.viab_ctx_emb(ctx_hash)
        out = self.viab_head(torch.cat([delta_pool, c], dim=-1))
        return out[..., 0], out[..., 1].clamp(-2.5, 4.0)

    def predict_phenotypes(
        self,
        z_post: torch.Tensor,
        z0: torch.Tensor,
        species_id: torch.Tensor,
    ) -> torch.Tensor:
        delta_pool = (z_post - z0).mean(dim=1)
        sp_c = self.species_emb(species_id)
        return self.pheno_head(torch.cat([delta_pool, sp_c], dim=-1))

    def intrinsic_energy(self, z: torch.Tensor) -> torch.Tensor:
        return self.energy_head(z.mean(dim=1)).squeeze(-1)

    def _pair_dynamics_bundle(
        self,
        z0: torch.Tensor,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_ab: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z0_f, za_f, zb_f, zab_f = z0.float(), z_a.float(), z_b.float(), z_ab.float()
        dz_epi = zab_f - (za_f + zb_f) + z0_f
        da = za_f - z0_f
        db = zb_f - z0_f
        dab = zab_f - z0_f
        dsum = da + db

        ea = self.intrinsic_energy(z_a).float()
        eb = self.intrinsic_energy(z_b).float()
        eab = self.intrinsic_energy(z_ab).float()
        de_epi = eab - (ea + eb)

        dz_norm = (dz_epi.pow(2).mean(dim=(1, 2)) + 1e-6).sqrt()
        na = (da.pow(2).mean(dim=(1, 2)) + 1e-6).sqrt()
        nb = (db.pow(2).mean(dim=(1, 2)) + 1e-6).sqrt()
        nab = (dab.pow(2).mean(dim=(1, 2)) + 1e-6).sqrt()
        da_n = (da.pow(2).sum(dim=(1, 2)) + 1e-6).sqrt()
        db_n = (db.pow(2).sum(dim=(1, 2)) + 1e-6).sqrt()
        dab_n = (dab.pow(2).sum(dim=(1, 2)) + 1e-6).sqrt()
        dsum_n = (dsum.pow(2).sum(dim=(1, 2)) + 1e-6).sqrt()
        cos_dz = (da * db).sum(dim=(1, 2)) / (da_n * db_n + 1e-4)
        cos_add = (dab * dsum).sum(dim=(1, 2)) / (dab_n * dsum_n + 1e-4)
        dz_slot = (dz_epi.pow(2).mean(dim=2) + 1e-6).sqrt()
        max_slot_epi = dz_slot.max(dim=1).values
        return {
            "za_f": za_f, "zb_f": zb_f, "zab_f": zab_f, "dz_epi": dz_epi,
            "da": da, "db": db, "dab": dab, "dz_slot": dz_slot,
            "ea": ea, "eb": eb, "eab": eab, "de_epi": de_epi,
            "dz_norm": dz_norm, "na": na, "nb": nb, "nab": nab,
            "cos_dz": cos_dz, "cos_add": cos_add, "max_slot_epi": max_slot_epi,
        }

    def _combo_feats_from_bundle(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([
            b["de_epi"], b["dz_norm"], b["eab"], torch.minimum(b["ea"], b["eb"]),
            b["na"] + b["nb"], b["nab"] / (b["na"] + b["nb"] + 1e-4),
            b["cos_dz"], b["cos_add"], b["max_slot_epi"],
        ], dim=-1)

    def predict_combo_epistasis(
        self,
        z0: torch.Tensor,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_ab: torch.Tensor,
        corpus_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = self._pair_dynamics_bundle(z0, z_a, z_b, z_ab)
        feats = self._combo_feats_from_bundle(b)
        cemb = self.combo_corpus_emb(corpus_id).float()
        pred = self.combo_epi_head(torch.cat([feats, cemb], dim=-1).to(z_ab.dtype)).squeeze(-1).float()
        return pred, b["de_epi"]

    def _evo_feats_from_bundle(
        self,
        b: dict[str, torch.Tensor],
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        mu_ab: torch.Tensor,
        mu_ba: torch.Tensor,
    ) -> torch.Tensor:
        u_af, u_bf = u_a.float(), u_b.float()
        cos_u = F.cosine_similarity(u_af, u_bf, dim=-1, eps=1e-6)
        u_dist = ((u_af - u_bf).pow(2).mean(dim=-1) + 1e-6).sqrt()
        scalars = torch.stack([
            b["de_epi"], b["dz_norm"], b["eab"],
            torch.minimum(b["ea"], b["eb"]), 0.5 * (b["ea"] + b["eb"]),
            b["na"] + b["nb"], b["nab"] / (b["na"] + b["nb"] + 1e-4),
            b["cos_dz"], b["cos_add"], b["max_slot_epi"],
            cos_u, u_dist, 0.5 * (mu_ab + mu_ba), torch.maximum(mu_ab, mu_ba),
        ], dim=-1)
        p_ab = b["zab_f"].mean(dim=1)
        p_dz = b["dz_epi"].mean(dim=1)
        p_a = b["za_f"].mean(dim=1)
        p_b = b["zb_f"].mean(dim=1)
        lat_sym = torch.cat([p_ab, p_dz, torch.abs(p_a - p_b), p_a * p_b], dim=-1).to(u_a.dtype)
        lat_32 = self.evo_lat_proj(lat_sym).float()
        return torch.cat([scalars, lat_32], dim=-1)

    def predict_evo_ko(
        self,
        z0: torch.Tensor,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_ab: torch.Tensor,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        q_a: torch.Tensor,
        q_b: torch.Tensor,
        cohort_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict covariate-adjusted evolutionary/tumor double-LOF (z_pred, depleted_logit)."""
        b = self._pair_dynamics_bundle(z0, z_a, z_b, z_ab)
        mu_ab, _ = self.decode_pair_compensation(z_a, z0, q_b)
        mu_ba, _ = self.decode_pair_compensation(z_b, z0, q_a)
        feats = self._evo_feats_from_bundle(b, u_a, u_b, mu_ab.float(), mu_ba.float())
        cemb = self.evo_cohort_emb(cohort_id).float()
        out = self.evo_ko_head(torch.cat([feats, cemb], dim=-1).to(z_ab.dtype)).float()
        return out[..., 0], out[..., 1]

    def score_from_pair_repr(
        self,
        inv_in: torch.Tensor,
        lat: torch.Tensor | None = None,
        species_id: torch.Tensor | None = None,
        universal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if universal_only or lat is None:
            out = self.univ_sl_head(inv_in)
            return out[..., 0], out[..., 1]
        sp_in = species_id if species_id is not None else torch.zeros((inv_in.shape[0],), device=inv_in.device, dtype=torch.long)
        out = self.cv3_sl_head(inv_in, lat, sp_in)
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
        cell_idx: torch.Tensor | None = None,
        cell_bank: CellBankGPU | None = None,
        eq_fn: Any | None = None,
        universal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Extract strictly symmetric coordinate-free invariants (36+96) and epistasis-attention latent tensor."""
        equil = eq_fn if eq_fn is not None else self.equilibrate
        if z0 is None:
            z0 = self.basal_state(species_id, cell_idx=cell_idx, cell_bank=cell_bank, universal_only=universal_only)
        mode_ko = self.mode_emb.weight[MODE_KO].unsqueeze(0)
        if z_a is None:
            z_a = equil(z0, u_a + mode_ko)
        if z_b is None:
            z_b = equil(z0, u_b + mode_ko)
        u_ab = (u_a + u_b) / math.sqrt(2.0) + self.mode_emb.weight[MODE_DOUBLE].unsqueeze(0)
        z_ab = equil(z0, u_ab)

        b = self._pair_dynamics_bundle(z0, z_a, z_b, z_ab)
        mu_ab, lv_ab = self.decode_pair_compensation(z_a, z0, q_b)
        mu_ba, lv_ba = self.decode_pair_compensation(z_b, z0, q_a)
        mu_ab, mu_ba = mu_ab.float(), mu_ba.float()
        lv_ab, lv_ba = lv_ab.float(), lv_ba.float()

        u_af, u_bf = u_a.float(), u_b.float()
        q_af, q_bf = q_a.float(), q_b.float()
        cos_u = F.cosine_similarity(u_af, u_bf, dim=-1, eps=1e-6)
        u_dist = ((u_af - u_bf).pow(2).mean(dim=-1) + 1e-6).sqrt()
        cos_q = F.cosine_similarity(q_af, q_bf, dim=-1, eps=1e-6)
        q_dist = ((q_af - q_bf).pow(2).mean(dim=-1) + 1e-6).sqrt()

        # Query pretrained evolutionary-knockout & combo-synergy world-model heads at canonical cohorts
        evo_feats = self._evo_feats_from_bundle(b, u_a, u_b, mu_ab, mu_ba)
        n_b = evo_feats.shape[0]
        dt = z_ab.dtype

        tum_w = self.evo_cohort_emb.weight[list(CANONICAL_EVO_TUMOR_IDS)].float().mean(dim=0, keepdim=True).expand(n_b, -1)
        tum_out = self.evo_ko_head(torch.cat([evo_feats, tum_w], dim=-1).to(dt)).float()
        evo_tumor_z = tum_out[..., 0]
        evo_tumor_dep = tum_out[..., 1]

        phy_w = self.evo_cohort_emb.weight[list(CANONICAL_EVO_PHYLO_IDS)].float().mean(dim=0, keepdim=True).expand(n_b, -1)
        phy_out = self.evo_ko_head(torch.cat([evo_feats, phy_w], dim=-1).to(dt)).float()
        evo_phylo_z = phy_out[..., 0]

        cmb_feats = self._combo_feats_from_bundle(b)
        cmb_w = self.combo_corpus_emb.weight[[0, 1, 3]].float().mean(dim=0, keepdim=True).expand(n_b, -1)
        combo_syn = self.combo_epi_head(torch.cat([cmb_feats, cmb_w], dim=-1).to(dt)).squeeze(-1).float()

        dz_slot = b["dz_slot"]
        da_f, db_f, dab_f = b["da"], b["db"], b["dab"]
        top3_slot_epi = dz_slot.topk(min(3, dz_slot.shape[1]), dim=1).values.mean(dim=1)
        std_slot_epi = (dz_slot.var(dim=1, unbiased=False) + 1e-6).sqrt()
        slot_epi_conc = b["max_slot_epi"] / (b["dz_norm"] + 1e-4)
        slot_cos = F.cosine_similarity(da_f, db_f, dim=-1, eps=1e-6)
        max_slot_cos = slot_cos.max(dim=1).values
        min_slot_cos = slot_cos.min(dim=1).values
        std_slot_cos = (slot_cos.var(dim=1, unbiased=False) + 1e-6).sqrt()
        slot_prod = (da_f * db_f).mean(dim=-1)
        max_slot_prod = slot_prod.max(dim=1).values
        min_slot_prod = slot_prod.min(dim=1).values
        mu_abs_mean = 0.5 * (mu_ab.abs() + mu_ba.abs())
        mu_min = torch.minimum(mu_ab, mu_ba)
        mu_prod = (mu_ab * mu_ba).clamp(-10.0, 10.0)
        de_epi_rel = b["de_epi"] / (b["ea"].abs() + b["eb"].abs() + 0.25)

        inv_dyn = torch.stack([
            b["de_epi"],
            b["dz_norm"],
            0.5 * (b["ea"] + b["eb"]),
            torch.abs(b["ea"] - b["eb"]),
            b["eab"],
            torch.minimum(b["ea"], b["eb"]),
            0.5 * (mu_ab + mu_ba),
            torch.maximum(mu_ab, mu_ba),
            torch.abs(mu_ab - mu_ba),
            0.5 * (lv_ab + lv_ba),
            b["na"] + b["nb"],
            torch.abs(b["na"] - b["nb"]),
            b["nab"] / (b["na"] + b["nb"] + 1e-4),
            b["cos_dz"],
            b["cos_add"],
            b["max_slot_epi"],
            cos_u,
            u_dist,
            evo_tumor_dep,
            evo_tumor_z,
            evo_phylo_z,
            combo_syn,
            top3_slot_epi,
            std_slot_epi,
            slot_epi_conc,
            max_slot_cos,
            min_slot_cos,
            std_slot_cos,
            max_slot_prod,
            min_slot_prod,
            cos_q,
            q_dist,
            mu_abs_mean,
            mu_min,
            mu_prod,
            de_epi_rel,
        ], dim=-1)
        inv_in = torch.cat([inv_dyn, pair_feats.float()], dim=-1).to(dt)

        lat: torch.Tensor | None = None
        if not universal_only:
            w_epi = torch.softmax(dz_slot / (std_slot_epi.unsqueeze(1) + 1e-4), dim=1).unsqueeze(-1)
            p_ab_att = (w_epi * dab_f).sum(dim=1)
            p_dz_att = (w_epi * b["dz_epi"]).sum(dim=1)
            p_prod_att = (w_epi * (da_f * db_f)).sum(dim=1)
            p_dz = b["dz_epi"].mean(dim=1)
            da_m = da_f.mean(dim=1)
            db_m = db_f.mean(dim=1)
            lat = torch.cat([
                p_ab_att, p_dz_att, p_prod_att, p_dz,
                torch.abs(da_m - db_m), da_m * db_m,
                0.5 * (u_af + u_bf), torch.abs(u_af - u_bf), u_af * u_bf,
                q_af * q_bf,
            ], dim=-1).to(dt)
        return inv_in, lat, b["de_epi"]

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
        cell_idx: torch.Tensor | None = None,
        cell_bank: CellBankGPU | None = None,
        eq_fn: Any | None = None,
        universal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_in, lat, de_epi = self.extract_sl_pair_repr(
            u_a, u_b, q_a, q_b, species_id, pair_feats,
            z0=z0, z_a=z_a, z_b=z_b, cell_idx=cell_idx, cell_bank=cell_bank,
            eq_fn=eq_fn, universal_only=universal_only,
        )
        logit, epi = self.score_from_pair_repr(inv_in, lat, species_id=species_id, universal_only=universal_only)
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


def vicreg_loss(h: torch.Tensor, target_std: float = 0.6) -> torch.Tensor:
    """Variance-hinge + off-diagonal covariance penalty to eliminate latent dimensional collapse."""
    x = h.float()
    if x.shape[0] < 8:
        return torch.zeros((), device=x.device)
    std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(target_std - std).mean()
    xc = x - x.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    cov_loss = off_diag / x.shape[1]
    return var_loss + 0.15 * cov_loss


def effective_rank(h: torch.Tensor) -> float:
    x = h.detach().float().cpu()
    if x.shape[0] < 4 or not torch.isfinite(x).all():
        return 0.0
    xc = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(xc)
    p = sv.pow(2)
    s = p.sum()
    if float(s) <= 1e-12:
        return 0.0
    p = (p / s).clamp(min=1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def estimate_step_flops(cfg: PrincipiaConfig, r_panel: int, d_univ: int, d_spec: int, extra_eq: float = 0.0) -> float:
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


def _encode_target_set(
    model: PrincipiaModel,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    targets: torch.Tensor,
    cell_idx: torch.Tensor | None = None,
    cell_bank: CellBankGPU | None = None,
    universal_only: bool = False,
    noise_std: float = 0.0,
) -> torch.Tensor:
    valid_t = targets >= 0
    safe_t = targets.clamp(min=0)
    dosage = (
        cell_bank.lookup_dosage(cell_idx, targets)
        if (not universal_only and cell_idx is not None and cell_bank is not None)
        else None
    )
    u_t, _ = model.encode_genes(
        X_u_gpu[safe_t], X_s_gpu[safe_t], universal_only=universal_only, noise_std=noise_std, dosage=dosage
    )
    t_cnt = valid_t.sum(dim=1, keepdim=True).clamp(min=1).to(u_t.dtype)
    return (u_t * valid_t.unsqueeze(-1)).sum(dim=1) / torch.sqrt(t_cnt)


@torch.no_grad()
def evaluate_world_model(
    model: PrincipiaModel,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    val_pert_batches: list[dict[str, np.ndarray]],
    val_viab_batches: list[dict[str, np.ndarray]],
    val_combo_batches: list[dict[str, np.ndarray]],
    val_evo_batches: list[dict[str, np.ndarray]],
    uni: PrincipiaUniverse,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate held-out unseen-gene perturbation, viability, combo, evolutionary-KO, and phenotype metrics."""
    model.eval()
    tot_nll = tot_mse = tot_y2 = tot_cnt = 0.0
    cos_vals, z_samples = [], []

    for b in val_pert_batches:
        targets = torch.from_numpy(b["targets"]).to(device)
        rgids = torch.from_numpy(b["readout_gids"]).to(device)
        sp_id = torch.from_numpy(b["species_id"]).to(device)
        corp_id = torch.from_numpy(b["corpus_id"]).to(device)
        ctx_id = torch.from_numpy(b["ctx_id"]).to(device)
        c_idx = torch.from_numpy(b["cell_idx"]).to(device)
        mode = torch.from_numpy(b["mode"]).to(device)
        dose = torch.from_numpy(b["dose"]).to(device).unsqueeze(-1)
        y = torch.from_numpy(b["y"]).to(device)
        mask = torch.from_numpy(b["mask"]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_op = _encode_target_set(model, X_u_gpu, X_s_gpu, targets, cell_idx=c_idx, cell_bank=cell_bank)
            u_op = u_op + model.mode_emb(mode) + model.dose_proj(dose)
            _, q_read = model.encode_genes(X_u_gpu[rgids], X_s_gpu[rgids])
            z0 = model.basal_state(sp_id, corp_id, ctx_id, cell_idx=c_idx, cell_bank=cell_bank)
            z_post = model.equilibrate(z0, u_op)
            mu, lv = model.decode_readouts(z_post, z0, q_read)

        z_samples.append(z_post.float().mean(dim=1))
        mu_f, lv_f = mu.float(), lv.float()
        nll = 0.5 * (LOG_2PI + lv_f + (y - mu_f).pow(2) * torch.exp(-lv_f))
        tot_nll += float((nll * mask).sum().item())
        tot_mse += float(((y - mu_f).pow(2) * mask).sum().item())
        tot_y2 += float((y.pow(2) * mask).sum().item())
        tot_cnt += float(mask.sum().item())
        num = ((mu_f * y) * mask).sum(dim=1)
        den = ((mu_f.pow(2) * mask).sum(dim=1).sqrt() * (y.pow(2) * mask).sum(dim=1).sqrt()).clamp(min=1e-6)
        cos_vals.append(float((num / den).mean().item()))

    v_nll = v_cnt = 0.0
    mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
    mode_dbl = model.mode_emb.weight[MODE_DOUBLE].unsqueeze(0)
    for vb in val_viab_batches:
        gid = torch.from_numpy(vb["gene_id"]).to(device)
        vid = torch.from_numpy(vb["viab_id"]).to(device)
        sp_id = torch.from_numpy(vb["species_id"]).to(device)
        ch = torch.from_numpy(vb["ctx_hash"]).to(device)
        c_idx = torch.from_numpy(vb["cell_idx"]).to(device)
        y = torch.from_numpy(vb["y"]).to(device)
        mask = torch.from_numpy(vb["mask"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dos = cell_bank.lookup_dosage(c_idx, gid)
            u_g, _ = model.encode_genes(X_u_gpu[gid], X_s_gpu[gid], dosage=dos)
            z0 = model.basal_state(sp_id, cell_idx=c_idx, cell_bank=cell_bank)
            z_post = model.equilibrate(z0, u_g + mode_ko)
            mu, lv = model.predict_viability(z_post, z0, vid, ch)
        mu_f, lv_f = mu.float(), lv.float()
        nll = 0.5 * (LOG_2PI + lv_f + (y - mu_f).pow(2) * torch.exp(-lv_f))
        v_nll += float((nll * mask).sum().item())
        v_cnt += float(mask.sum().item())

    c_l1 = c_cnt = 0.0
    for cb in val_combo_batches:
        ta = torch.from_numpy(cb["targets_a"]).to(device)
        tb = torch.from_numpy(cb["targets_b"]).to(device)
        c_idx = torch.from_numpy(cb["cell_idx"]).to(device)
        sp_id = torch.from_numpy(cb["species_id"]).to(device)
        cid = torch.from_numpy(cb["corpus_id"]).to(device)
        mode = torch.from_numpy(cb["mode"]).to(device)
        y = torch.from_numpy(cb["y"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ua = _encode_target_set(model, X_u_gpu, X_s_gpu, ta, cell_idx=c_idx, cell_bank=cell_bank)
            ub = _encode_target_set(model, X_u_gpu, X_s_gpu, tb, cell_idx=c_idx, cell_bank=cell_bank)
            m_emb = model.mode_emb(mode)
            z0 = model.basal_state(sp_id, cell_idx=c_idx, cell_bank=cell_bank)
            za = model.equilibrate(z0, ua + m_emb)
            zb = model.equilibrate(z0, ub + m_emb)
            zab = model.equilibrate(z0, (ua + ub) / math.sqrt(2.0) + mode_dbl)
            pred, _ = model.predict_combo_epistasis(z0, za, zb, zab, cid)
        c_l1 += float(F.smooth_l1_loss(pred, y, reduction="sum").item())
        c_cnt += float(len(y))

    e_loss = e_cnt = 0.0
    e_aucs = []
    for eb in val_evo_batches:
        ga = torch.from_numpy(eb["gene_a"]).to(device)
        gb = torch.from_numpy(eb["gene_b"]).to(device)
        sp_id = torch.from_numpy(eb["species_id"]).to(device)
        cid = torch.from_numpy(eb["cohort_id"]).to(device)
        yz = torch.from_numpy(eb["y_z"]).to(device)
        ydep = torch.from_numpy(eb["is_dep"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ua, qa = model.encode_genes(X_u_gpu[ga], X_s_gpu[ga])
            ub, qb = model.encode_genes(X_u_gpu[gb], X_s_gpu[gb])
            z0 = model.basal_state(sp_id)
            za = model.equilibrate(z0, ua + mode_ko)
            zb = model.equilibrate(z0, ub + mode_ko)
            zab = model.equilibrate(z0, (ua + ub) / math.sqrt(2.0) + mode_dbl)
            pz, plog = model.predict_evo_ko(z0, za, zb, zab, ua, ub, qa, qb, cid)
        el = F.smooth_l1_loss(pz, yz, reduction="sum") + 0.5 * F.binary_cross_entropy_with_logits(plog, ydep, reduction="sum")
        e_loss += float(el.item())
        e_cnt += float(len(yz))
        dep_np = ydep.cpu().numpy().astype(np.int8)
        if 0 < dep_np.sum() < len(dep_np):
            e_aucs.append(fast_auroc(dep_np, plog.cpu().numpy()))

    ph_bce = 0.0
    if uni.pheno_data is not None and len(uni.pheno_va_idx) >= 16:
        pb = uni.sample_pheno_batch(np.random.default_rng(777), batch_size=256, split="val")
        gid = torch.from_numpy(pb["gene_id"]).to(device)
        sp_id = torch.from_numpy(pb["species_id"]).to(device)
        y = torch.from_numpy(pb["y"]).to(device)
        mask = torch.from_numpy(pb["mask"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ug, _ = model.encode_genes(X_u_gpu[gid], X_s_gpu[gid])
            z0 = model.basal_state(sp_id)
            zp = model.equilibrate(z0, ug + mode_ko)
            logits = model.predict_phenotypes(zp, z0, sp_id)
        raw_bce = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
        ph_bce = float((raw_bce * mask).sum().item() / max(float(mask.sum().item()), 1.0))

    z_erank = effective_rank(torch.cat(z_samples, dim=0)) if z_samples else 0.0
    model.train()
    mse = tot_mse / max(tot_cnt, 1.0)
    var_y = tot_y2 / max(tot_cnt, 1.0)
    return {
        "val_pert_nll": tot_nll / max(tot_cnt, 1.0),
        "val_pert_mse": mse,
        "val_pert_r2": 1.0 - mse / max(var_y, 1e-6),
        "val_pert_cos": float(np.mean(cos_vals)) if cos_vals else 0.0,
        "val_viab_nll": v_nll / max(v_cnt, 1.0),
        "val_combo_l1": c_l1 / max(c_cnt, 1.0),
        "val_evo_loss": e_loss / max(e_cnt, 1.0),
        "val_evo_auroc": float(np.mean(e_aucs)) if e_aucs else 0.5,
        "val_pheno_bce": ph_bce,
        "val_z_erank": z_erank,
    }


@torch.no_grad()
def predict_zero_sl_bridge(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    df: pl.DataFrame,
    pair_feats_by_sp: dict[str, np.ndarray],
    device: torch.device,
    neural_only: bool = False,
) -> np.ndarray:
    """Zero-SL-label score combining world-model curvature, compensation, evolutionary-KO prediction & priors."""
    model.eval()
    preds = np.zeros(len(df), dtype=np.float64)
    has_ctx = "context" in df.columns
    cols = ["species", "gene_a", "gene_b"] + (["context"] if has_ctx else [])
    idx_df = df.select(cols).with_row_index("idx")

    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in SP_TO_ID or sp not in pair_feats_by_sp:
            continue
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list() if has_ctx else None
        sp_id = SP_TO_ID[sp]
        pf = pair_feats_by_sp[sp]
        cidxs = uni.resolve_context_cell_idx(ctxs, sp) if (sp == "human" and ctxs is not None) else np.zeros(len(rows), dtype=np.int64)

        ia = np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64)
        ib = np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64)
        sc_out = np.zeros(len(rows), dtype=np.float64)
        D_sp = np.zeros((len(rows), INV_DYN_DIM), dtype=np.float64)
        mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
        bs = 2048 if model.cfg.d_model <= 320 else 1024

        for c_val in np.unique(cidxs):
            loc = np.flatnonzero(cidxs == c_val)
            ia_c, ib_c = ia[loc], ib[loc]
            uniq = np.unique(np.concatenate([ia_c, ib_c]))
            u2l = {int(g): i for i, g in enumerate(uniq)}
            la = np.array([u2l[int(g)] for g in ia_c], dtype=np.int64)
            lb = np.array([u2l[int(g)] for g in ib_c], dtype=np.int64)

            c_one = torch.tensor([int(c_val)], device=device, dtype=torch.long)
            sp_one = torch.tensor([sp_id], device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0_one = model.basal_state(sp_one, cell_idx=c_one, cell_bank=cell_bank)

            U_all, Q_all, Z_all = [], [], []
            for s0 in range(0, len(uniq), 512):
                ug = torch.from_numpy(uniq[s0:s0 + 512]).to(device)
                c_u = c_one.expand(len(ug))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dos = cell_bank.lookup_dosage(c_u, ug) if c_val > 0 else None
                    u_g, q_g = model.encode_genes(X_u_gpu[ug], X_s_gpu[ug], dosage=dos)
                    z_g = model.equilibrate(z0_one.expand(len(ug), -1, -1), u_g + mode_ko)
                U_all.append(u_g)
                Q_all.append(q_g)
                Z_all.append(z_g)
            U_u = torch.cat(U_all, dim=0)
            Q_u = torch.cat(Q_all, dim=0)
            Z_u = torch.cat(Z_all, dim=0)

            for s0 in range(0, len(loc), bs):
                s1 = min(len(loc), s0 + bs)
                ta = torch.from_numpy(la[s0:s1]).to(device)
                tb = torch.from_numpy(lb[s0:s1]).to(device)
                tpf = torch.from_numpy(pf[loc[s0:s1]]).to(device)
                sp_t = torch.full((s1 - s0,), sp_id, device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    inv_b, _, _ = model.extract_sl_pair_repr(
                        U_u[ta], U_u[tb], Q_u[ta], Q_u[tb], sp_t, tpf,
                        z0=z0_one.expand(s1 - s0, -1, -1), z_a=Z_u[ta], z_b=Z_u[tb],
                        universal_only=False,
                    )
                D_sp[loc[s0:s1]] = inv_b[:, :INV_DYN_DIM].float().cpu().numpy()
                if not neural_only:
                    pf_sub = pf[loc[s0:s1]]
                    # Clean zero-SL biological priors (uncompressed PLM/FM + KG + GO + phenotype + co-loss)
                    prior = (
                        pf_sub[:, 0] + pf_sub[:, 1] + pf_sub[:, 8] + pf_sub[:, 13] + pf_sub[:, 17]
                        + pf_sub[:, 23] + pf_sub[:, 25] + pf_sub[:, 28] + pf_sub[:, 46]
                        + pf_sub[:, 61] + pf_sub[:, 83] + 0.5 * pf_sub[:, 86]
                    )
                    sc_out[loc[s0:s1]] = prior

        def _zs(v: np.ndarray) -> np.ndarray:
            return (v - v.mean()) / max(float(v.std()), 1e-6)

        # Pure neural zero-SL biophysical observables (unsupervised per-species z-score):
        # -E(Z_AB) double-KO viability energy, -combo_syn, operator similarity (cos_u, -u_dist),
        # evo co-loss (evo_phy_z, evo_tum_z), latent epistasis (dz_norm, de_epi)
        raw_sp = (
            -1.00 * _zs(D_sp[:, 4])
            - 0.80 * _zs(D_sp[:, 21])
            + 0.45 * _zs(D_sp[:, 16])
            - 0.45 * _zs(D_sp[:, 17])
            + 0.40 * _zs(D_sp[:, 20])
            + 0.35 * _zs(D_sp[:, 19])
            + 0.30 * _zs(D_sp[:, 1])
            + 0.25 * _zs(D_sp[:, 0])
        )
        sc_out = raw_sp if neural_only else (raw_sp + sc_out)
        preds[rows] = sc_out
    return preds


@torch.no_grad()
def evaluate_base_emergent(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    device: torch.device,
    te_df: pl.DataFrame | None = None,
    te_pf: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate pretrained Principia Base OUTSIDE SL on strictly held-out split==2 genes & pairs."""
    model.eval()
    mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
    mode_dbl = model.mode_emb.weight[MODE_DOUBLE].unsqueeze(0)
    out_dir = DATA_DIR / "outcomes"
    evo_dir = DATA_DIR / "evo"
    report: dict[str, Any] = {}

    # 1. Held-out split==2 Unseen-Gene Perturbation Transcriptomics
    pert_res: dict[str, Any] = {}
    for cname, sp, mode_id in (
        ("replogle2022_k562_gwps", "human", 1),
        ("lincs_xpr_gene", "human", 0),
        ("kemmeren2014_deleteome", "scer", 0),
        ("oeztuerk2022_pombe_proteome", "spom", 0),
    ):
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        X_raw = np.load(cp / "X.npy", mmap_mode="r")
        cmeta = next((c for c in uni.pert_corpora if c["name"] == cname), None)
        if cmeta is None or "gene_a" not in obs.columns:
            continue
        cid = cmeta["corpus_id"]
        c_mu, c_sd = float(cmeta["mu"]), float(cmeta["sd"])

        col_keep, col_gids = [], []
        seen_c: set[int] = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = uni.key_to_i.get((sp, g)) if g else None
            if gi is not None and gi not in seen_c:
                seen_c.add(gi); col_keep.append(ci); col_gids.append(gi)
        col_keep_a = np.asarray(col_keep[:1024], dtype=np.int32)
        col_gids_t = torch.tensor(col_gids[:1024], device=device, dtype=torch.long)

        test_rows, test_gids, test_cidxs = [], [], []
        ga_col = obs["gene_a"].to_list()
        cells = obs["cell"].to_list() if "cell" in obs.columns else [None] * obs.height
        pt_col = obs["pert_type"].to_list() if "pert_type" in obs.columns else [""] * obs.height
        for ri, (g, cell, pt) in enumerate(zip(ga_col, cells, pt_col)):
            if not g or str(pt or "").lower() == "control":
                continue
            gi = uni.key_to_i.get((sp, g))
            if gi is not None and int(uni.gene_splits[gi]) == 2:
                test_rows.append(ri)
                test_gids.append(gi)
                test_cidxs.append(_resolve_cell_str(cell, uni.alias_to_cidx) if sp == "human" else 0)
        if len(test_rows) < 16:
            continue
        rng = np.random.default_rng(0)
        sel = rng.choice(len(test_rows), size=min(512, len(test_rows)), replace=False)
        r_sel = np.asarray([test_rows[i] for i in sel], dtype=np.int32)
        g_t = torch.tensor([test_gids[i] for i in sel], device=device, dtype=torch.long)
        c_t = torch.tensor([test_cidxs[i] for i in sel], device=device, dtype=torch.long)
        sp_t = torch.full((len(sel),), SP_TO_ID[sp], device=device, dtype=torch.long)
        corp_t = torch.full((len(sel),), cid, device=device, dtype=torch.long)
        m_t = torch.full((len(sel),), mode_id, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dos = cell_bank.lookup_dosage(c_t, g_t) if sp == "human" else None
            ug, _ = model.encode_genes(X_u_gpu[g_t], X_s_gpu[g_t], dosage=dos)
            _, qr = model.encode_genes(X_u_gpu[col_gids_t], X_s_gpu[col_gids_t])
            z0 = model.basal_state(sp_t, corpus_id=corp_t, cell_idx=c_t, cell_bank=cell_bank)
            zp = model.equilibrate(z0, ug + model.mode_emb(m_t))
            mu, _ = model.decode_readouts(zp, z0, qr)
        pred = mu.float().cpu().numpy()
        y_true = (np.asarray(X_raw[r_sel][:, col_keep_a], dtype=np.float32) - c_mu) / max(c_sd, 1e-4)
        fin = np.isfinite(y_true)
        y_c = np.where(fin, np.clip(y_true, -8.0, 8.0), 0.0)
        mse = float((((pred - y_c) ** 2) * fin).sum() / max(fin.sum(), 1))
        var_y = float(((y_c ** 2) * fin).sum() / max(fin.sum(), 1))
        num = ((pred * y_c) * fin).sum(axis=1)
        den = np.sqrt(((pred ** 2) * fin).sum(axis=1) * ((y_c ** 2) * fin).sum(axis=1)) + 1e-6
        pert_res[cname] = {"n_test_genes": int(len(sel)), "r2": round(1.0 - mse / max(var_y, 1e-6), 4), "mean_cos": round(float(np.mean(num / den)), 4)}
    report["unseen_gene_perturbation"] = pert_res

    # 2. Held-out split==2 Unseen-Gene Essentiality / Fitness
    ess_res: dict[str, Any] = {}
    for vname, sp, ess_thr in (
        ("depmap_26q1", "human", -0.5),
        ("yeastphenome_haphom", "scer", -1.5),
        ("rodriguezlopez2023_phenomics", "spom", -1.0),
    ):
        vp = out_dir / vname
        vmeta = next((v for v in uni.viab_corpora if v["name"] == vname), None)
        if vmeta is None or not (vp / "X.npy").exists():
            continue
        X_raw = np.asarray(np.load(vp / "X.npy"), dtype=np.float32)
        vg = pl.read_parquet(vp / "var.parquet")["gene"].to_list()
        gm = np.nanmean(X_raw, axis=0)
        t_gids, t_vals = [], []
        for g, val in zip(vg, gm):
            gi = uni.key_to_i.get((sp, g)) if g else None
            if gi is not None and int(uni.gene_splits[gi]) == 2 and math.isfinite(val):
                t_gids.append(gi); t_vals.append(float(val))
        if len(t_gids) < 50:
            continue
        gt = torch.tensor(t_gids, device=device, dtype=torch.long)
        sp_t = torch.full((len(t_gids),), SP_TO_ID[sp], device=device, dtype=torch.long)
        vid_t = torch.full((len(t_gids),), vmeta["viab_id"], device=device, dtype=torch.long)
        preds = []
        for s0 in range(0, len(t_gids), 512):
            s1 = min(len(t_gids), s0 + 512)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ug, _ = model.encode_genes(X_u_gpu[gt[s0:s1]], X_s_gpu[gt[s0:s1]])
                z0 = model.basal_state(sp_t[s0:s1])
                zp = model.equilibrate(z0, ug + mode_ko)
                mu, _ = model.predict_viability(zp, z0, vid_t[s0:s1], None)
            preds.append(mu.float().cpu().numpy())
        p_arr = np.concatenate(preds)
        y_arr = np.asarray(t_vals, dtype=np.float64)
        y_bin = (y_arr < ess_thr).astype(np.int8)
        auc = fast_auroc(y_bin, -p_arr) if 10 <= y_bin.sum() <= len(y_bin) - 10 else float("nan")
        rho = float(spearmanr(p_arr, y_arr).statistic)
        ess_res[vname] = {"n_test_genes": int(len(t_gids)), "spearman": round(rho, 4), "essential_auroc": round(auc, 4)}
    report["unseen_gene_essentiality"] = ess_res

    # 3. Held-out split==2 Unseen-Target Monotherapy Pharmacology
    mono_res: dict[str, Any] = {}
    for did, (mname, scol, sign_mult) in enumerate(MONO_CORPORA):
        if mname not in ("prism_primary_19q4", "gdsc1", "gdsc2", "drugcomb_mono"):
            continue
        tp = out_dir / mname / "table.parquet"
        if not tp.exists():
            continue
        df = pl.read_parquet(tp, columns=["depmap_id", "targets_a", "n_targets_a", scol]).filter(
            pl.col("depmap_id").is_not_null() & (pl.col("n_targets_a") >= 1) & (pl.col("n_targets_a") <= 6) & pl.col(scol).is_finite()
        )
        t_rows, c_rows, y_rows = [], [], []
        for mid, tlist, yv in zip(df["depmap_id"].to_list(), df["targets_a"].to_list(), df[scol].to_list()):
            ci = uni.alias_to_cidx.get(str(mid))
            if ci is None or not tlist:
                continue
            gids = [uni.key_to_i[("human", tg)] for tg in tlist if ("human", tg) in uni.key_to_i]
            if not gids or not any(int(uni.gene_splits[g]) == 2 for g in gids):
                continue
            gids = gids[:6]
            t_rows.append(gids + [-1] * (6 - len(gids)))
            c_rows.append(ci)
            y_rows.append(float(yv) * sign_mult)
        if len(t_rows) < 200:
            continue
        rng = np.random.default_rng(did)
        sel = rng.choice(len(t_rows), size=min(8192, len(t_rows)), replace=False)
        tg_t = torch.tensor([t_rows[i] for i in sel], device=device, dtype=torch.long)
        ci_t = torch.tensor([c_rows[i] for i in sel], device=device, dtype=torch.long)
        y_np = np.asarray([y_rows[i] for i in sel], dtype=np.float64)
        preds = []
        for s0 in range(0, len(sel), 512):
            s1 = min(len(sel), s0 + 512)
            sp_t = torch.full((s1 - s0,), SP_TO_ID["human"], device=device, dtype=torch.long)
            ds_t = torch.full((s1 - s0,), model.n_viab + did, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                um = _encode_target_set(model, X_u_gpu, X_s_gpu, tg_t[s0:s1], cell_idx=ci_t[s0:s1], cell_bank=cell_bank)
                z0 = model.basal_state(sp_t, cell_idx=ci_t[s0:s1], cell_bank=cell_bank)
                zm = model.equilibrate(z0, um + model.mode_emb.weight[MODE_DRUG].unsqueeze(0))
                mu, _ = model.predict_viability(zm, z0, ds_t, None)
            preds.append(mu.float().cpu().numpy())
        p_arr = np.concatenate(preds)
        mono_res[mname] = {"n_test_rows": int(len(sel)), "spearman": round(float(spearmanr(p_arr, y_np).statistic), 4)}
    report["unseen_target_monotherapy"] = mono_res

    # 4. Held-out split==2 Unseen-Pair Double-KO Transcriptional Epistasis (Norman / Wessels / Holstege)
    epi_res: dict[str, Any] = {}
    for cname, sp, base_mode in PERT_EPI_CORPORA:
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        X_raw = np.asarray(np.load(cp / "X.npy"), dtype=np.float32)
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        col_keep, col_gids = [], []
        seen_c: set[int] = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = uni.key_to_i.get((sp, g)) if g else None
            if gi is not None and gi not in seen_c:
                seen_c.add(gi); col_keep.append(ci); col_gids.append(gi)
        col_keep_a = np.asarray(col_keep[:1024], dtype=np.int32)
        col_gids_t = torch.tensor(col_gids[:1024], device=device, dtype=torch.long)
        singles: dict[tuple[str, str], list[int]] = {}
        doubles = []
        for ri, r in enumerate(obs.iter_rows(named=True)):
            if str(r.get("pert_type") or "").lower() == "control":
                continue
            ga, gb = r.get("gene_a"), r.get("gene_b")
            cell = str(r.get("cell") or "")
            cond = str(r.get("condition") or r.get("study") or "")
            ctx = f"{cell}|{cond}"
            if ga and not gb:
                singles.setdefault((ctx, ga), []).append(ri)
                singles.setdefault(("", ga), []).append(ri)
            elif ga and gb and ga != gb:
                doubles.append((ri, ctx, cell, ga, gb))
        ga_l, gb_l, ci_l, y_epi_l = [], [], [], []
        for ri_ab, ctx, cell, ga, gb in doubles:
            ia, ib = uni.key_to_i.get((sp, ga)), uni.key_to_i.get((sp, gb))
            if ia is None or ib is None:
                continue
            if int(uni.gene_splits[ia]) != 2 and int(uni.gene_splits[ib]) != 2:
                continue
            rsa = singles.get((ctx, ga)) or singles.get(("", ga))
            rsb = singles.get((ctx, gb)) or singles.get(("", gb))
            if not rsa or not rsb:
                continue
            ga_l.append(ia); gb_l.append(ib)
            ci_l.append(_resolve_cell_str(cell, uni.alias_to_cidx) if sp == "human" else 0)
            y_epi_l.append(X_raw[ri_ab, col_keep_a] - np.nanmean(X_raw[rsa][:, col_keep_a], axis=0) - np.nanmean(X_raw[rsb][:, col_keep_a], axis=0))
        if len(ga_l) < 6:
            continue
        ga_t = torch.tensor(ga_l, device=device, dtype=torch.long)
        gb_t = torch.tensor(gb_l, device=device, dtype=torch.long)
        ci_t = torch.tensor(ci_l, device=device, dtype=torch.long)
        sp_t = torch.full((len(ga_l),), SP_TO_ID[sp], device=device, dtype=torch.long)
        mb_e = model.mode_emb.weight[base_mode].unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            da = cell_bank.lookup_dosage(ci_t, ga_t) if sp == "human" else None
            db = cell_bank.lookup_dosage(ci_t, gb_t) if sp == "human" else None
            ua, _ = model.encode_genes(X_u_gpu[ga_t], X_s_gpu[ga_t], dosage=da)
            ub, _ = model.encode_genes(X_u_gpu[gb_t], X_s_gpu[gb_t], dosage=db)
            _, qr = model.encode_genes(X_u_gpu[col_gids_t], X_s_gpu[col_gids_t])
            z0 = model.basal_state(sp_t, cell_idx=ci_t, cell_bank=cell_bank)
            za = model.equilibrate(z0, ua + mb_e)
            zb = model.equilibrate(z0, ub + mb_e)
            zab = model.equilibrate(z0, (ua + ub) / math.sqrt(2.0) + mode_dbl)
            mu_a, _ = model.decode_readouts(za, z0, qr)
            mu_b, _ = model.decode_readouts(zb, z0, qr)
            mu_ab, _ = model.decode_readouts(zab, z0, qr)
            pred_epi = (mu_ab - mu_a - mu_b).float().cpu().numpy()
            dz_norm = (zab.float() - za.float() - zb.float() + z0.float()).pow(2).mean(dim=(1, 2)).sqrt().cpu().numpy()
        y_true = np.nan_to_num(np.asarray(y_epi_l, dtype=np.float32), nan=0.0)
        cos_v = (pred_epi * y_true).sum(axis=1) / (np.linalg.norm(pred_epi, axis=1) * np.linalg.norm(y_true, axis=1) + 1e-6)
        mag_true = np.linalg.norm(y_true, axis=1)
        mag_rho = float(spearmanr(dz_norm, mag_true).statistic)
        epi_res[cname] = {"n_test_pairs": int(len(ga_l)), "epi_vec_cos": round(float(np.mean(cos_v)), 4), "epi_mag_spearman": round(mag_rho, 4)}
    report["unseen_pair_double_ko_epistasis"] = epi_res

    # 5. Held-out split==2 Unseen-Gene Organismal Mutant Phenotypes
    pheno_res: dict[str, Any] = {}
    vp_path = uni.cache_dir / "pheno_vocab.json"
    if vp_path.exists():
        vocab = json.loads(vp_path.read_text())
        t2i = {t: i for i, t in enumerate(vocab)}
        for _, sp, _ in PHENO_CORPORA:
            sets = _load_phenotype_sets(sp)
            t_gids, t_terms = [], []
            for g, ts in sets.items():
                gi = uni.key_to_i.get((sp, g))
                if gi is not None and int(uni.gene_splits[gi]) == 2:
                    tids = [t2i[f"{sp}:{t}"] for t in ts if f"{sp}:{t}" in t2i]
                    if tids:
                        t_gids.append(gi); t_terms.append(tids)
            if len(t_gids) < 30:
                continue
            gt = torch.tensor(t_gids, device=device, dtype=torch.long)
            sp_t = torch.full((len(t_gids),), SP_TO_ID[sp], device=device, dtype=torch.long)
            logits_l = []
            for s0 in range(0, len(t_gids), 256):
                s1 = min(len(t_gids), s0 + 256)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ug, _ = model.encode_genes(X_u_gpu[gt[s0:s1]], X_s_gpu[gt[s0:s1]])
                    z0 = model.basal_state(sp_t[s0:s1])
                    zp = model.equilibrate(z0, ug + mode_ko)
                    lg = model.predict_phenotypes(zp, z0, sp_t[s0:s1])
                logits_l.append(lg.float().cpu().numpy())
            L = np.concatenate(logits_l, axis=0)
            Y = np.zeros_like(L, dtype=np.int8)
            for ri, tids in enumerate(t_terms):
                Y[ri, tids] = 1
            aucs = []
            for ci, tname in enumerate(vocab):
                if tname.startswith(f"{sp}:") and 5 <= Y[:, ci].sum() <= len(t_gids) - 5:
                    aucs.append(fast_auroc(Y[:, ci], L[:, ci]))
            if aucs:
                pheno_res[sp] = {"n_test_genes": int(len(t_gids)), "n_terms_eval": len(aucs), "macro_auroc": round(float(np.mean(aucs)), 4)}
    report["unseen_gene_mutant_phenotypes"] = pheno_res

    # 6. Held-out split==2 Unseen-Pair Tumor & Evolutionary Double-LOF Selection
    evo_res: dict[str, Any] = {}
    probe_cids = [0, 1, 2, 4, 7, 14, 15, 16, 20, 22, 25]
    for cid in probe_cids:
        if cid >= len(EVO_KO_CORPORA):
            continue
        dname, fname, sp, kind = EVO_KO_CORPORA[cid]
        fp = evo_dir / dname / fname
        if not fp.exists():
            continue
        df = pl.read_parquet(fp)
        zcol = "z_loc" if "z_loc" in df.columns else "z"
        if zcol not in df.columns:
            continue
        ga_ids, gb_ids, zs, deps = [], [], [], []
        has_dir = "direction" in df.columns
        d_col = df["direction"].to_list() if has_dir else [None] * df.height
        for a, b, zv, dv in zip(df["gene_a"].to_list(), df["gene_b"].to_list(), df[zcol].to_list(), d_col):
            ia, ib = uni.key_to_i.get((sp, a)), uni.key_to_i.get((sp, b))
            if ia is None or ib is None or zv is None or not math.isfinite(zv):
                continue
            if int(uni.gene_splits[ia]) == 2 and int(uni.gene_splits[ib]) == 2:
                ga_ids.append(ia); gb_ids.append(ib); zs.append(float(zv))
                deps.append(1 if (dv == "depleted" if has_dir else zv < 0) else 0)
        if len(ga_ids) < 100:
            continue
        rng = np.random.default_rng(cid)
        sel = rng.choice(len(ga_ids), size=min(4096, len(ga_ids)), replace=False)
        ga_s = np.asarray([ga_ids[i] for i in sel], dtype=np.int64)
        gb_s = np.asarray([gb_ids[i] for i in sel], dtype=np.int64)
        z_s = np.asarray([zs[i] for i in sel], dtype=np.float64)
        dep_s = np.asarray([deps[i] for i in sel], dtype=np.int8)
        pz_l, pd_l = [], []
        for s0 in range(0, len(sel), 512):
            s1 = min(len(sel), s0 + 512)
            ta = torch.from_numpy(ga_s[s0:s1]).to(device)
            tb = torch.from_numpy(gb_s[s0:s1]).to(device)
            sp_t = torch.full((s1 - s0,), SP_TO_ID[sp], device=device, dtype=torch.long)
            c_t = torch.full((s1 - s0,), cid, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ua, qa = model.encode_genes(X_u_gpu[ta], X_s_gpu[ta])
                ub, qb = model.encode_genes(X_u_gpu[tb], X_s_gpu[tb])
                z0 = model.basal_state(sp_t)
                za = model.equilibrate(z0, ua + mode_ko)
                zb = model.equilibrate(z0, ub + mode_ko)
                zab = model.equilibrate(z0, (ua + ub) / math.sqrt(2.0) + mode_dbl)
                pz, pd = model.predict_evo_ko(z0, za, zb, zab, ua, ub, qa, qb, c_t)
            pz_l.append(pz.float().cpu().numpy())
            pd_l.append(pd.float().cpu().numpy())
        pz_a = np.concatenate(pz_l)
        pd_a = np.concatenate(pd_l)
        auc = fast_auroc(dep_s, pd_a) if 10 <= dep_s.sum() <= len(dep_s) - 10 else float("nan")
        rho = float(spearmanr(pz_a, z_s).statistic)
        evo_res[f"{dname}:{fname.split('.')[0]}"] = {"n_test_pairs": int(len(sel)), "dep_auroc": round(auc, 4), "z_spearman": round(rho, 4)}
    report["unseen_pair_evolutionary_knockout"] = evo_res

    # 7. Zero-SL Synthetic Lethality (BOTH Pure-Neural World Model & Full Bridged)
    if te_df is None:
        te_df = load_split("test")
    if te_pf is None:
        te_pf = _precompute_split_pair_feats(uni, te_df, universal_only=False)
    zs_neural = predict_zero_sl_bridge(model, uni, X_u_gpu, X_s_gpu, cell_bank, te_df, te_pf, device, neural_only=True)
    zs_bridge = predict_zero_sl_bridge(model, uni, X_u_gpu, X_s_gpu, cell_bank, te_df, te_pf, device, neural_only=False)
    rn = evaluate(zs_neural, split="test", boot=0)
    rb = evaluate(zs_bridge, split="test", boot=0)
    report["zero_sl_pure_neural"] = {
        "headline": {k: round(v, 4) for k, v in rn["headline"].items()},
        "human": {k: round(v, 4) for k, v in rn["species"]["human"].items() if isinstance(v, float)},
    }
    report["zero_sl_bridged"] = {
        "headline": {k: round(v, 4) for k, v in rb["headline"].items()},
        "human": {k: round(v, 4) for k, v in rb["species"]["human"].items() if isinstance(v, float)},
    }

    # 8. Emergent Zero-Shot Protein Complex Co-Membership (never trained on complexes; split==2 genes only)
    cpx_path = DATA_DIR / "features" / "complexes.parquet"
    cpx_res: dict[str, Any] = {}
    if cpx_path.exists():
        cdf = pl.read_parquet(cpx_path, columns=["species", "gene_id", "term"])
        for sp in ("human", "scer", "spom"):
            sub = cdf.filter(pl.col("species") == sp)
            by_term: dict[str, list[int]] = {}
            t_genes: set[int] = set()
            for g, t in zip(sub["gene_id"].to_list(), sub["term"].to_list()):
                gi = uni.key_to_i.get((sp, g))
                if gi is not None and int(uni.gene_splits[gi]) == 2:
                    by_term.setdefault(t, []).append(gi)
                    t_genes.add(gi)
            pos_pairs: set[tuple[int, int]] = set()
            for gs in by_term.values():
                ug = sorted(set(gs))
                if 2 <= len(ug) <= 50:
                    for i in range(len(ug)):
                        for j in range(i + 1, len(ug)):
                            pos_pairs.add((ug[i], ug[j]))
            if len(pos_pairs) < 30 or len(t_genes) < 40:
                continue
            glist = sorted(t_genes)
            g2l = {g: i for i, g in enumerate(glist)}
            gt = torch.tensor(glist, device=device, dtype=torch.long)
            sp_t = torch.full((len(glist),), SP_TO_ID[sp], device=device, dtype=torch.long)
            u_l, dz_l = [], []
            for s0 in range(0, len(glist), 512):
                s1 = min(len(glist), s0 + 512)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ug, _ = model.encode_genes(X_u_gpu[gt[s0:s1]], X_s_gpu[gt[s0:s1]])
                    z0 = model.basal_state(sp_t[s0:s1])
                    zp = model.equilibrate(z0, ug + mode_ko)
                u_l.append(F.normalize(ug.float(), dim=-1).cpu().numpy())
                dz_l.append(F.normalize((zp.float() - z0.float()).mean(dim=1), dim=-1).cpu().numpy())
            U_m = np.concatenate(u_l, axis=0)
            DZ_m = np.concatenate(dz_l, axis=0)
            rng = np.random.default_rng(11)
            pos_list = sorted(pos_pairs)
            if len(pos_list) > 5000:
                sel = rng.choice(len(pos_list), size=5000, replace=False)
                pos_list = [pos_list[i] for i in sel]
            neg_list = []
            while len(neg_list) < min(20000, len(pos_list) * 5):
                a = glist[int(rng.integers(0, len(glist)))]
                b = glist[int(rng.integers(0, len(glist)))]
                if a != b:
                    pair = (a, b) if a < b else (b, a)
                    if pair not in pos_pairs:
                        neg_list.append(pair)
            pairs = pos_list + neg_list
            y_c = np.concatenate([np.ones(len(pos_list), dtype=np.int8), np.zeros(len(neg_list), dtype=np.int8)])
            la = np.array([g2l[a] for a, _ in pairs], dtype=np.int64)
            lb = np.array([g2l[b] for _, b in pairs], dtype=np.int64)
            su = (U_m[la] * U_m[lb]).sum(axis=1)
            sdz = (DZ_m[la] * DZ_m[lb]).sum(axis=1)
            cpx_res[sp] = {
                "n_pos_pairs": len(pos_list),
                "op_cos_auroc": round(fast_auroc(y_c, su), 4),
                "state_delta_cos_auroc": round(fast_auroc(y_c, sdz), 4),
            }
    report["emergent_protein_complexes"] = cpx_res

    # 9. Emergent Zero-Shot Cross-Species Functional Ortholog Alignment (universal_only=True, split==2 only)
    ort_path = DATA_DIR / "features" / "ortho_pairs.parquet"
    ort_res: dict[str, Any] = {}
    if ort_path.exists():
        odf = pl.read_parquet(ort_path, columns=["species_a", "gene_a", "species_b", "gene_b", "n_methods"])
        for spa, spb in (("human", "scer"), ("human", "spom"), ("scer", "spom")):
            sub = odf.filter(
                ((pl.col("species_a") == spa) & (pl.col("species_b") == spb))
                | ((pl.col("species_a") == spb) & (pl.col("species_b") == spa))
            ).filter(pl.col("n_methods") >= 3)
            pairs_ab = []
            for sa, ga, sb, gb in zip(sub["species_a"].to_list(), sub["gene_a"].to_list(), sub["species_b"].to_list(), sub["gene_b"].to_list()):
                if sa != spa:
                    ga, gb = gb, ga
                ia, ib = uni.key_to_i.get((spa, ga)), uni.key_to_i.get((spb, gb))
                if ia is not None and ib is not None and int(uni.gene_splits[ia]) == 2 and int(uni.gene_splits[ib]) == 2:
                    pairs_ab.append((ia, ib))
            pairs_ab = sorted(set(pairs_ab))
            if len(pairs_ab) < 25:
                continue
            ga_u = sorted({a for a, _ in pairs_ab})
            gb_u = sorted({b for _, b in pairs_ab})
            a2l = {g: i for i, g in enumerate(ga_u)}
            b2l = {g: i for i, g in enumerate(gb_u)}
            def _enc_univ(gids_l: list[int], sp_name: str) -> tuple[np.ndarray, np.ndarray]:
                gt_l = torch.tensor(gids_l, device=device, dtype=torch.long)
                sp_l = torch.full((len(gids_l),), SP_TO_ID[sp_name], device=device, dtype=torch.long)
                ul, dzl = [], []
                for s0 in range(0, len(gids_l), 512):
                    s1 = min(len(gids_l), s0 + 512)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ug, _ = model.encode_genes(X_u_gpu[gt_l[s0:s1]], X_s_gpu[gt_l[s0:s1]], universal_only=True)
                        z0 = model.basal_state(sp_l[s0:s1], universal_only=True)
                        zp = model.equilibrate(z0, ug + mode_ko)
                    ul.append(F.normalize(ug.float(), dim=-1).cpu().numpy())
                    dzl.append(F.normalize((zp.float() - z0.float()).mean(dim=1), dim=-1).cpu().numpy())
                return np.concatenate(ul, axis=0), np.concatenate(dzl, axis=0)
            Ua, DZa = _enc_univ(ga_u, spa)
            Ub, DZb = _enc_univ(gb_u, spb)
            sim_u = Ua @ Ub.T
            sim_dz = DZa @ DZb.T
            pos_mat = np.zeros((len(ga_u), len(gb_u)), dtype=np.int8)
            for a, b in pairs_ab:
                pos_mat[a2l[a], b2l[b]] = 1
            top10_u = np.mean([
                1.0 if any(pos_mat[a2l[a], idx] == 1 for idx in np.argsort(-sim_u[a2l[a]])[:10]) else 0.0
                for a in ga_u
            ])
            top10_dz = np.mean([
                1.0 if any(pos_mat[a2l[a], idx] == 1 for idx in np.argsort(-sim_dz[a2l[a]])[:10]) else 0.0
                for a in ga_u
            ])
            ort_res[f"{spa}_to_{spb}"] = {
                "n_test_ortholog_pairs": len(pairs_ab),
                "n_src_genes": len(ga_u),
                "n_tgt_genes": len(gb_u),
                "op_auroc": round(fast_auroc(pos_mat.ravel(), sim_u.ravel()), 4),
                "op_top10_recall": round(float(top10_u), 4),
                "state_delta_auroc": round(fast_auroc(pos_mat.ravel(), sim_dz.ravel()), 4),
                "state_delta_top10_recall": round(float(top10_dz), 4),
            }
    report["emergent_cross_species_orthologs"] = ort_res

    # 10. Conditional Cancer Dependency Selectivity (within-gene cell-line Spearman on unseen split==2 genes)
    dep_p = out_dir / "depmap_26q1"
    vmeta_dep = next((v for v in uni.viab_corpora if v["name"] == "depmap_26q1"), None)
    if vmeta_dep is not None and (dep_p / "X.npy").exists():
        X_dep = np.asarray(np.load(dep_p / "X.npy"), dtype=np.float32)
        obs_dep = pl.read_parquet(dep_p / "obs.parquet")
        var_dep = pl.read_parquet(dep_p / "var.parquet")["gene"].to_list()
        c_col = "depmap_id" if "depmap_id" in obs_dep.columns else ("cell" if "cell" in obs_dep.columns else obs_dep.columns[0])
        row_cidxs = [uni.alias_to_cidx.get(str(c), 0) for c in obs_dep[c_col].to_list()]
        valid_rows = [ri for ri, ci in enumerate(row_cidxs) if ci > 0]
        if len(valid_rows) >= 100:
            rng = np.random.default_rng(19)
            sel_r = sorted(rng.choice(valid_rows, size=min(256, len(valid_rows)), replace=False).tolist())
            sel_cidxs = np.asarray([row_cidxs[ri] for ri in sel_r], dtype=np.int64)
            sel_genes = []
            for ci, g in enumerate(var_dep):
                gi = uni.key_to_i.get(("human", g)) if g else None
                if gi is not None and int(uni.gene_splits[gi]) == 2:
                    col_v = X_dep[sel_r, ci]
                    if np.isfinite(col_v).sum() >= 100 and float(np.nanstd(col_v)) >= 0.25:
                        sel_genes.append((ci, gi))
            if len(sel_genes) >= 10:
                if len(sel_genes) > 120:
                    idx_g = rng.choice(len(sel_genes), size=120, replace=False)
                    sel_genes = [sel_genes[i] for i in idx_g]
                c_t = torch.from_numpy(sel_cidxs).to(device)
                sp_t = torch.full((len(sel_cidxs),), SP_TO_ID["human"], device=device, dtype=torch.long)
                vid_t = torch.full((len(sel_cidxs),), vmeta_dep["viab_id"], device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0_cells = model.basal_state(sp_t, cell_idx=c_t, cell_bank=cell_bank)
                rhos = []
                for col_i, gi in sel_genes:
                    g_t = torch.full((len(sel_cidxs),), gi, device=device, dtype=torch.long)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        dos = cell_bank.lookup_dosage(c_t, g_t)
                        ug, _ = model.encode_genes(X_u_gpu[g_t], X_s_gpu[g_t], dosage=dos)
                        zp = model.equilibrate(z0_cells, ug + mode_ko)
                        mu, _ = model.predict_viability(zp, z0_cells, vid_t, None)
                    p_g = mu.float().cpu().numpy()
                    y_g = X_dep[sel_r, col_i]
                    fin = np.isfinite(y_g)
                    if fin.sum() >= 50:
                        r = float(spearmanr(p_g[fin], y_g[fin]).statistic)
                        if math.isfinite(r):
                            rhos.append(r)
                if rhos:
                    report["emergent_conditional_cancer_dependency"] = {
                        "n_selective_test_genes": len(rhos),
                        "n_cell_lines": len(sel_cidxs),
                        "mean_within_gene_spearman": round(float(np.mean(rhos)), 4),
                        "median_within_gene_spearman": round(float(np.median(rhos)), 4),
                        "frac_positive_spearman": round(float(np.mean(np.asarray(rhos) > 0.0)), 4),
                    }
    return report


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
    cell_bank: CellBankGPU,
    val_pert_batches: list[dict[str, np.ndarray]],
    val_viab_batches: list[dict[str, np.ndarray]],
    val_combo_batches: list[dict[str, np.ndarray]],
    val_evo_batches: list[dict[str, np.ndarray]],
    val_sl_df: pl.DataFrame,
    val_sl_pf: dict[str, np.ndarray],
    device: torch.device,
    max_minutes: float,
    log_path: Path,
    ckpt_path: Path,
    compile_model: bool = True,
    seed: int = 0,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Pretrain Principia across perturbations, double-KO epistasis, viability, pharmacology, evo-KO & phenotypes."""
    cfg = model.cfg
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    max_sec = max_minutes * 60.0
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / 1e9) if device.type == "cuda" else 64.0
    bs = 384 if (cfg.d_model > 320 and vram_gb < 28.0) else cfg.batch_size
    aux_bs = 96 if (cfg.d_model > 320 and vram_gb < 28.0) else (128 if cfg.d_model > 320 else 256)

    eq_fn = torch.compile(model.equilibrate) if (compile_model and device.type == "cuda") else model.equilibrate
    dec_fn = (
        torch.compile(model.fused_readout_nll, dynamic=True)
        if (compile_model and device.type == "cuda")
        else model.fused_readout_nll
    )

    est_total_steps = max(2000, int(max_sec * (14.0 if cfg.size == "xs" else 4.0 if cfg.size == "s" else 2.0)))
    lr_peak = cfg.lr * (0.6 if resume else 1.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = _make_adamw(trainable_params, device, lr=lr_peak, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + (1000 if resume else 0))

    eval_steps = {
        0, 50, 100, 200, 400, 800, 1200, 1600, 2400, 3200, 4800, 6400,
        9600, 12800, 16000, 24000, 32000, 48000, 64000, 96000,
    }
    sl_eval_steps = {0, 400, 1600, 4800, 12800, 24000, 48000}
    records: list[dict[str, Any]] = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    step_offset = 0
    wall_offset = 0.0
    cum_flops = 0.0
    samples_seen = 0
    readouts_seen = 0
    if resume and ckpt_path.exists():
        _load_pretrained_backbone(model, ckpt_path, device)
        if log_path.exists():
            records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            if records:
                last = records[-1]
                step_offset = int(last.get("step", 0))
                wall_offset = float(last.get("wall_s", 0.0))
                cum_flops = float(last.get("cum_flops", 0.0))
                samples_seen = int(last.get("samples_seen", 0))
                readouts_seen = int(last.get("readouts_seen", 0))
    elif log_path.exists():
        log_path.unlink()

    use_pin = device.type == "cuda"
    has_mono = uni.mono_data is not None and len(uni.mono_tr_by_ds) > 0
    has_combo = uni.combo_data is not None and len(uni.combo_tr_by_c) > 0
    has_evo = uni.evo_ko_data is not None and len(uni.evo_tr_by_c) > 0
    has_pheno = uni.pheno_data is not None and len(uni.pheno_tr_idx) >= 32
    has_pert_epi = len(uni.pert_epi_corpora) > 0
    has_lesion = len(uni.lesion_cells) >= 32

    def _fetch_pert(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_pert_batch(np.random.default_rng(seed_i), batch_size=bs, split="train"), use_pin)

    def _fetch_viab(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_viab_batch(np.random.default_rng(seed_i), batch_size=bs, split="train"), use_pin)

    def _fetch_mono(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_mono_batch(np.random.default_rng(seed_i), batch_size=bs, split="train"), use_pin)

    def _fetch_combo(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_combo_batch(np.random.default_rng(seed_i), batch_size=aux_bs, split="train"), use_pin)

    def _fetch_evo(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_evo_ko_batch(np.random.default_rng(seed_i), batch_size=aux_bs, split="train"), use_pin)

    def _fetch_pheno(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_pheno_batch(np.random.default_rng(seed_i), batch_size=aux_bs, split="train"), use_pin)

    def _fetch_pert_epi(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_pert_epi_batch(np.random.default_rng(seed_i), batch_size=min(32, aux_bs), n_readouts=1024, split="train"), use_pin)

    def _fetch_lesion(seed_i: int) -> dict[str, torch.Tensor]:
        return _pin_batch(uni.sample_lesion_batch(np.random.default_rng(seed_i), batch_size=aux_bs, max_lesions=8), use_pin)

    t_start = time.perf_counter()
    last_eval_t = t_start
    best_val_obj = float("inf")
    obs_acc = torch.zeros((), device=device, dtype=torch.float64)
    pert_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    viab_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    combo_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    evo_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    jepa_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    pert_loss_n = viab_loss_n = combo_loss_n = evo_loss_n = jepa_loss_n = 0
    tr_pert_last = tr_viab_last = tr_combo_last = tr_evo_last = tr_jepa_last = float("nan")

    def flush_gpu_stats() -> None:
        nonlocal readouts_seen, pert_loss_n, viab_loss_n, combo_loss_n, evo_loss_n, jepa_loss_n
        nonlocal tr_pert_last, tr_viab_last, tr_combo_last, tr_evo_last, tr_jepa_last
        if pert_loss_n > 0:
            readouts_seen += int(obs_acc.item())
            tr_pert_last = float(pert_loss_acc.item()) / pert_loss_n
            obs_acc.zero_(); pert_loss_acc.zero_(); pert_loss_n = 0
        if viab_loss_n > 0:
            tr_viab_last = float(viab_loss_acc.item()) / viab_loss_n
            viab_loss_acc.zero_(); viab_loss_n = 0
        if combo_loss_n > 0:
            tr_combo_last = float(combo_loss_acc.item()) / combo_loss_n
            combo_loss_acc.zero_(); combo_loss_n = 0
        if evo_loss_n > 0:
            tr_evo_last = float(evo_loss_acc.item()) / evo_loss_n
            evo_loss_acc.zero_(); evo_loss_n = 0
        if jepa_loss_n > 0:
            tr_jepa_last = float(jepa_loss_acc.item()) / jepa_loss_n
            jepa_loss_acc.zero_(); jepa_loss_n = 0

    def record_eval(step: int, run_sl: bool = False) -> None:
        nonlocal best_val_obj, last_eval_t
        flush_gpu_stats()
        wall = time.perf_counter() - t_start
        vm = evaluate_world_model(
            model, X_u_gpu, X_s_gpu, cell_bank,
            val_pert_batches, val_viab_batches, val_combo_batches, val_evo_batches, uni, device,
        )
        z_auroc = z_mf = float("nan")
        if run_sl:
            zs = predict_zero_sl_bridge(model, uni, X_u_gpu, X_s_gpu, cell_bank, val_sl_df, val_sl_pf, device)
            zres = evaluate(zs, split="val")["headline"]
            z_auroc = float(zres["auroc"])
            z_mf = float(zres["mf_auroc"])
        rec = {
            "size": cfg.size,
            "params": int(n_params),
            "step": int(step + step_offset),
            "wall_s": round(wall + wall_offset, 1),
            "cum_flops": float(cum_flops),
            "samples_seen": int(samples_seen),
            "readouts_seen": int(readouts_seen),
            "train_pert_nll": tr_pert_last,
            "train_viab_nll": tr_viab_last,
            "train_combo_l1": tr_combo_last,
            "train_evo_loss": tr_evo_last,
            "train_jepa_mse": tr_jepa_last,
            "val_pert_nll": round(vm["val_pert_nll"], 5),
            "val_pert_mse": round(vm["val_pert_mse"], 5),
            "val_pert_r2": round(vm["val_pert_r2"], 5),
            "val_pert_cos": round(vm["val_pert_cos"], 5),
            "val_viab_nll": round(vm["val_viab_nll"], 5),
            "val_combo_l1": round(vm["val_combo_l1"], 5),
            "val_evo_loss": round(vm["val_evo_loss"], 5),
            "val_evo_auroc": round(vm["val_evo_auroc"], 4),
            "val_pheno_bce": round(vm["val_pheno_bce"], 5),
            "val_z_erank": round(vm["val_z_erank"], 2),
            "val_zero_sl_auroc": round(z_auroc, 4) if math.isfinite(z_auroc) else None,
            "val_zero_sl_mf": round(z_mf, 4) if math.isfinite(z_mf) else None,
        }
        records.append(rec)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        rps = readouts_seen / max(wall + wall_offset, 1e-3) / 1e6
        sl_str = f" | 0-SL={z_auroc:.4f}(MF={z_mf:.4f})" if math.isfinite(z_auroc) else ""
        print(
            f"[Principia-{cfg.size.upper()} step={step + step_offset:6d} t={wall + wall_offset:6.1f}s obs={readouts_seen/1e9:5.2f}B ({rps:5.1f}M/s)] "
            f"pert={vm['val_pert_nll']:.4f}(R2={vm['val_pert_r2']:.4f}) viab={vm['val_viab_nll']:.4f} "
            f"evo={vm['val_evo_loss']:.4f}(auc={vm['val_evo_auroc']:.3f}) ph={vm['val_pheno_bce']:.3f} "
            f"erank={vm['val_z_erank']:5.1f}{sl_str}",
            flush=True,
        )
        val_obj = (
            vm["val_pert_nll"]
            + 0.15 * vm["val_viab_nll"]
            + 0.10 * vm["val_combo_l1"]
            + 0.12 * vm["val_evo_loss"]
            + 0.08 * vm["val_pheno_bce"]
        )
        if val_obj < best_val_obj:
            best_val_obj = val_obj
            torch.save(model.state_dict(), ckpt_path)
        last_eval_t = time.perf_counter()

    record_eval(0, run_sl=(cfg.d_model <= 320))
    model.train()

    step = 0
    warmup = 100 if resume else 400
    pert_q: deque = deque()
    viab_q: deque = deque()
    mono_q: deque = deque()
    combo_q: deque = deque()
    evo_q: deque = deque()
    pheno_q: deque = deque()
    pert_epi_q: deque = deque()
    lesion_q: deque = deque()
    next_seed = seed * 10_000_000 + step_offset * 100 + 1
    t_train_start = time.perf_counter()
    pos_w_pheno = torch.tensor(8.0, device=device)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in range(8):
            pert_q.append(pool.submit(_fetch_pert, next_seed)); next_seed += 1
        for _ in range(4):
            viab_q.append(pool.submit(_fetch_viab, next_seed)); next_seed += 1
        if has_mono:
            for _ in range(4):
                mono_q.append(pool.submit(_fetch_mono, next_seed)); next_seed += 1
        if has_combo:
            for _ in range(4):
                combo_q.append(pool.submit(_fetch_combo, next_seed)); next_seed += 1
        if has_evo:
            for _ in range(4):
                evo_q.append(pool.submit(_fetch_evo, next_seed)); next_seed += 1
        if has_pheno:
            for _ in range(3):
                pheno_q.append(pool.submit(_fetch_pheno, next_seed)); next_seed += 1
        if has_pert_epi:
            for _ in range(2):
                pert_epi_q.append(pool.submit(_fetch_pert_epi, next_seed)); next_seed += 1
        if has_lesion:
            for _ in range(3):
                lesion_q.append(pool.submit(_fetch_lesion, next_seed)); next_seed += 1

        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= max_sec and step >= 200:
                break
            step += 1

            if step == 150:
                t_train_start = time.perf_counter()
            elif step == 350:
                sps = 200.0 / max(time.perf_counter() - t_train_start, 1e-3)
                rem_sec = max(10.0, max_sec - (time.perf_counter() - t_start))
                est_total_steps = max(step + 500, step + int(rem_sec * sps * 0.96))

            if step <= warmup:
                lr_now = lr_peak * (step / warmup)
            else:
                prog = min(1.0, (step - warmup) / max(1, est_total_steps - warmup))
                lr_now = lr_peak * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            pb = pert_q.popleft().result()
            pert_q.append(pool.submit(_fetch_pert, next_seed)); next_seed += 1

            targets = pb["targets"].to(device, non_blocking=True)
            rgids = pb["readout_gids"].to(device, non_blocking=True)
            sp_id = pb["species_id"].to(device, non_blocking=True)
            corp_id = pb["corpus_id"].to(device, non_blocking=True)
            ctx_id = pb["ctx_id"].to(device, non_blocking=True)
            c_idx = pb["cell_idx"].to(device, non_blocking=True)
            mode = pb["mode"].to(device, non_blocking=True)
            dose = pb["dose"].to(device, non_blocking=True).unsqueeze(-1)
            y_f16 = pb["y_f16"].to(device, non_blocking=True)
            r_panel = int(rgids.shape[0])

            if rng.random() < 0.15:
                c_idx = torch.zeros_like(c_idx)

            # Interleaved mod-16 auxiliary schedule so peak VRAM stays flat and every modality gets steady gradients
            m16 = step % 16
            do_viab_or_mono = (step % 4 == 0)
            do_mono = do_viab_or_mono and has_mono and (m16 in (4, 12) or (m16 == 8 and rng.random() < 0.35))
            do_viab = do_viab_or_mono and (not do_mono)
            do_evo = has_evo and (step % 4 == 2 or m16 in (7, 15))
            do_pheno = has_pheno and (m16 in (1, 9))
            do_combo = has_combo and (m16 in (5, 13))
            do_comm = do_combo and (m16 == 5)
            do_pert_epi = has_pert_epi and (m16 == 3)
            do_jepa = (m16 == 11)
            extra_eq = (
                (1.0 if do_viab_or_mono else 0.0)
                + (3.0 * (aux_bs / bs) if do_evo else 0.0)
                + (1.0 * (aux_bs / bs) if do_pheno else 0.0)
                + (3.0 * (aux_bs / bs) if do_combo else 0.0)
                + (2.0 * (aux_bs / bs) if do_comm else 0.0)
                + (3.0 * (min(32, aux_bs) / bs) if do_pert_epi else 0.0)
                + (2.0 * (aux_bs / bs) if do_jepa else 0.0)
            )

            opt.zero_grad(set_to_none=True)
            drop_spec = bool(rng.random() < 0.25)

            # 1) Full-panel transcriptional perturbation NLL + gentle VICReg
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_op = _encode_target_set(
                    model, X_u_gpu, X_s_gpu, targets,
                    cell_idx=c_idx, cell_bank=cell_bank,
                    universal_only=drop_spec, noise_std=cfg.input_noise,
                )
                u_op = u_op + model.mode_emb(mode) + model.dose_proj(dose)
                _, q_read = model.encode_genes(
                    X_u_gpu[rgids], X_s_gpu[rgids], universal_only=drop_spec, noise_std=cfg.input_noise
                )
                z0 = model.basal_state(
                    sp_id, corp_id, ctx_id, cell_idx=c_idx, cell_bank=cell_bank, universal_only=drop_spec
                )
                z_post = eq_fn(z0, u_op)
                loss_pert, cnt_p = dec_fn(z_post, z0, q_read, y_f16)
                loss_vic = 0.03 * (
                    vicreg_loss((z_post - z0).mean(dim=1), target_std=0.35)
                    + 0.5 * vicreg_loss(z_post.mean(dim=1), target_std=0.35)
                    + 0.5 * vicreg_loss(u_op, target_std=0.45)
                )
                loss_main = loss_pert + loss_vic

            z_post_det = z_post[:aux_bs].detach() if do_jepa else None
            u_op_det = u_op[:aux_bs].detach() if do_jepa else None
            loss_main.backward()
            del z_post, z0, u_op, q_read

            # 2) Single-gene genetic viability OR context-specific monotherapy pharmacology
            if do_viab:
                vb = viab_q.popleft().result()
                viab_q.append(pool.submit(_fetch_viab, next_seed)); next_seed += 1
                vgid = vb["gene_id"].to(device, non_blocking=True)
                vid = vb["viab_id"].to(device, non_blocking=True)
                vsp = vb["species_id"].to(device, non_blocking=True)
                vch = vb["ctx_hash"].to(device, non_blocking=True)
                vc = vb["cell_idx"].to(device, non_blocking=True)
                y_v = vb["y"].to(device, non_blocking=True)
                m_v = vb["mask"].to(device, non_blocking=True)
                if rng.random() < 0.15:
                    vc = torch.zeros_like(vc)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dos_v = cell_bank.lookup_dosage(vc, vgid) if not drop_spec else None
                    u_v, _ = model.encode_genes(
                        X_u_gpu[vgid], X_s_gpu[vgid], universal_only=drop_spec, noise_std=cfg.input_noise, dosage=dos_v
                    )
                    z0_v = model.basal_state(vsp, cell_idx=vc, cell_bank=cell_bank, universal_only=drop_spec)
                    z_v = eq_fn(z0_v, u_v + model.mode_emb.weight[MODE_KO].unsqueeze(0))
                    mu_v, lv_v = model.predict_viability(z_v, z0_v, vid, vch)
                    loss_viab = gaussian_nll(y_v, mu_v.float(), lv_v.float(), m_v)
                    e_v = model.intrinsic_energy(z_v)
                    e0_v = model.intrinsic_energy(z0_v)
                    loss_energy = ((e_v.float() - y_v).pow(2) * m_v).sum() / m_v.sum().clamp(min=1.0)
                    loss_e0 = e0_v.float().pow(2).mean()
                    loss_v_tot = 1.0 * loss_viab + 0.25 * loss_energy + 0.05 * loss_e0
                loss_v_tot.backward()
                viab_loss_acc += loss_viab.detach().double()
                viab_loss_n += 1
                del z_v, z0_v, u_v

            elif do_mono:
                mb = mono_q.popleft().result()
                mono_q.append(pool.submit(_fetch_mono, next_seed)); next_seed += 1
                mtgs = mb["targets"].to(device, non_blocking=True)
                mc = mb["cell_idx"].to(device, non_blocking=True)
                mds = mb["dataset_id"].to(device, non_blocking=True) + model.n_viab
                msp = mb["species_id"].to(device, non_blocking=True)
                y_m = mb["y"].to(device, non_blocking=True)
                m_m = mb["mask"].to(device, non_blocking=True)
                if rng.random() < 0.10:
                    mc = torch.zeros_like(mc)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    u_m = _encode_target_set(
                        model, X_u_gpu, X_s_gpu, mtgs,
                        cell_idx=mc, cell_bank=cell_bank,
                        universal_only=drop_spec, noise_std=cfg.input_noise,
                    )
                    z0_m = model.basal_state(msp, cell_idx=mc, cell_bank=cell_bank, universal_only=drop_spec)
                    z_m = eq_fn(z0_m, u_m + model.mode_emb.weight[MODE_DRUG].unsqueeze(0))
                    mu_m, lv_m = model.predict_viability(z_m, z0_m, mds, None)
                    loss_mono = gaussian_nll(y_m, mu_m.float(), lv_m.float(), m_m)
                    loss_m_tot = 0.65 * loss_mono
                loss_m_tot.backward()
                viab_loss_acc += loss_mono.detach().double()
                viab_loss_n += 1
                del z_m, z0_m, u_m

            # 3) Evolutionary & Somatic Tumor Double-Knockout Selection (7.21M pairs across 34 cohorts!)
            if do_evo:
                eb = evo_q.popleft().result()
                evo_q.append(pool.submit(_fetch_evo, next_seed)); next_seed += 1
                ea_g = eb["gene_a"].to(device, non_blocking=True)
                eb_g = eb["gene_b"].to(device, non_blocking=True)
                esp = eb["species_id"].to(device, non_blocking=True)
                ecid = eb["cohort_id"].to(device, non_blocking=True)
                eyz = eb["y_z"].to(device, non_blocking=True)
                edep = eb["is_dep"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ua, qa = model.encode_genes(X_u_gpu[ea_g], X_s_gpu[ea_g], universal_only=drop_spec, noise_std=cfg.input_noise)
                    ub, qb = model.encode_genes(X_u_gpu[eb_g], X_s_gpu[eb_g], universal_only=drop_spec, noise_std=cfg.input_noise)
                    z0_e = model.basal_state(esp, universal_only=drop_spec)
                    m_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
                    za_e = eq_fn(z0_e, ua + m_ko)
                    zb_e = eq_fn(z0_e, ub + m_ko)
                    zab_e = eq_fn(z0_e, (ua + ub) / math.sqrt(2.0) + model.mode_emb.weight[MODE_DOUBLE].unsqueeze(0))
                    pz_e, plog_e = model.predict_evo_ko(z0_e, za_e, zb_e, zab_e, ua, ub, qa, qb, ecid)
                    loss_e_raw = F.smooth_l1_loss(pz_e, eyz) + 0.5 * F.binary_cross_entropy_with_logits(plog_e, edep)
                    loss_e = 0.45 * loss_e_raw
                loss_e.backward()
                evo_loss_acc += loss_e_raw.detach().double()
                evo_loss_n += 1
                del ua, ub, qa, qb, z0_e, za_e, zb_e, zab_e

            # 4) Single-gene mutant phenotype ontology prediction (SGD / PomBase / WormBase / IMPC)
            if do_pheno:
                phb = pheno_q.popleft().result()
                pheno_q.append(pool.submit(_fetch_pheno, next_seed)); next_seed += 1
                pg = phb["gene_id"].to(device, non_blocking=True)
                psp = phb["species_id"].to(device, non_blocking=True)
                py = phb["y"].to(device, non_blocking=True)
                pmask = phb["mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    up, _ = model.encode_genes(X_u_gpu[pg], X_s_gpu[pg], universal_only=drop_spec, noise_std=cfg.input_noise)
                    z0_p = model.basal_state(psp, universal_only=drop_spec)
                    zp_p = eq_fn(z0_p, up + model.mode_emb.weight[MODE_KO].unsqueeze(0))
                    plog = model.predict_phenotypes(zp_p, z0_p, psp)
                    bce = F.binary_cross_entropy_with_logits(plog.float(), py, pos_weight=pos_w_pheno, reduction="none")
                    loss_ph = 0.25 * (bce * pmask).sum() / pmask.sum().clamp(min=1.0)
                loss_ph.backward()
                del up, z0_p, zp_p, plog

            # 5) Compositional double-perturbation synergy / conditional epistasis + Commutativity JEPA
            if do_combo:
                cb = combo_q.popleft().result()
                combo_q.append(pool.submit(_fetch_combo, next_seed)); next_seed += 1
                ta = cb["targets_a"].to(device, non_blocking=True)
                tb = cb["targets_b"].to(device, non_blocking=True)
                cc = cb["cell_idx"].to(device, non_blocking=True)
                csp = cb["species_id"].to(device, non_blocking=True)
                ccid = cb["corpus_id"].to(device, non_blocking=True)
                cmode = cb["mode"].to(device, non_blocking=True)
                cy = cb["y"].to(device, non_blocking=True)
                if rng.random() < 0.15:
                    cc = torch.zeros_like(cc)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ua = _encode_target_set(
                        model, X_u_gpu, X_s_gpu, ta, cell_idx=cc, cell_bank=cell_bank,
                        universal_only=drop_spec, noise_std=cfg.input_noise,
                    )
                    ub = _encode_target_set(
                        model, X_u_gpu, X_s_gpu, tb, cell_idx=cc, cell_bank=cell_bank,
                        universal_only=drop_spec, noise_std=cfg.input_noise,
                    )
                    me = model.mode_emb(cmode)
                    ua_m, ub_m = ua + me, ub + me
                    z0_c = model.basal_state(csp, cell_idx=cc, cell_bank=cell_bank, universal_only=drop_spec)
                    za_c = eq_fn(z0_c, ua_m)
                    zb_c = eq_fn(z0_c, ub_m)
                    zab_c = eq_fn(z0_c, (ua + ub) / math.sqrt(2.0) + model.mode_emb.weight[MODE_DOUBLE].unsqueeze(0))
                    c_pred, _ = model.predict_combo_epistasis(z0_c, za_c, zb_c, zab_c, ccid)
                    loss_c = 0.30 * F.smooth_l1_loss(c_pred, cy)
                za_det = za_c.detach() if do_comm else None
                zb_det = zb_c.detach() if do_comm else None
                ua_det = ua_m.detach() if do_comm else None
                ub_det = ub_m.detach() if do_comm else None
                loss_c.backward()
                combo_loss_acc += F.smooth_l1_loss(c_pred.detach(), cy).double()
                combo_loss_n += 1
                del z0_c, za_c, zb_c, zab_c, ua, ub, ua_m, ub_m

                if do_comm and za_det is not None and zb_det is not None:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_ab_seq = eq_fn(za_det, ub_det)
                        z_ba_seq = eq_fn(zb_det, ua_det)
                        n_ab = F.normalize(z_ab_seq.float(), dim=-1)
                        n_ba = F.normalize(z_ba_seq.float(), dim=-1)
                        loss_comm = 0.08 * (
                            0.5 * F.mse_loss(n_ab, n_ba.detach())
                            + 0.5 * F.mse_loss(n_ba, n_ab.detach())
                        )
                    loss_comm.backward()
                    jepa_loss_acc += loss_comm.detach().double()
                    jepa_loss_n += 1
                    del z_ab_seq, z_ba_seq, za_det, zb_det, ua_det, ub_det

            # 6) Explicit double-KO transcriptional epistasis (decode(Z_AB) - decode(Z_A) - decode(Z_B) vs Y_epi)
            if do_pert_epi:
                peb = pert_epi_q.popleft().result()
                pert_epi_q.append(pool.submit(_fetch_pert_epi, next_seed)); next_seed += 1
                pa_g = peb["gene_a"].to(device, non_blocking=True)
                pb_g = peb["gene_b"].to(device, non_blocking=True)
                pc_idx = peb["cell_idx"].to(device, non_blocking=True)
                psp = peb["species_id"].to(device, non_blocking=True)
                pmode = peb["base_mode"].to(device, non_blocking=True)
                prg = peb["readout_gids"].to(device, non_blocking=True)
                py_f16 = peb["y_f16"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    da = cell_bank.lookup_dosage(pc_idx, pa_g) if not drop_spec else None
                    db = cell_bank.lookup_dosage(pc_idx, pb_g) if not drop_spec else None
                    ua_p, _ = model.encode_genes(X_u_gpu[pa_g], X_s_gpu[pa_g], universal_only=drop_spec, noise_std=cfg.input_noise, dosage=da)
                    ub_p, _ = model.encode_genes(X_u_gpu[pb_g], X_s_gpu[pb_g], universal_only=drop_spec, noise_std=cfg.input_noise, dosage=db)
                    _, qr_p = model.encode_genes(X_u_gpu[prg], X_s_gpu[prg], universal_only=drop_spec, noise_std=cfg.input_noise)
                    z0_pe = model.basal_state(psp, cell_idx=pc_idx, cell_bank=cell_bank, universal_only=drop_spec)
                    me_p = model.mode_emb(pmode)
                    za_p = eq_fn(z0_pe, ua_p + me_p)
                    zb_p = eq_fn(z0_pe, ub_p + me_p)
                    zab_p = eq_fn(z0_pe, (ua_p + ub_p) / math.sqrt(2.0) + model.mode_emb.weight[MODE_DOUBLE].unsqueeze(0))
                    mu_a, _ = model.decode_readouts(za_p, z0_pe, qr_p)
                    mu_b, _ = model.decode_readouts(zb_p, z0_pe, qr_p)
                    mu_ab, _ = model.decode_readouts(zab_p, z0_pe, qr_p)
                    pred_epi = (mu_ab - mu_a - mu_b).float()
                    yf = py_f16.float()
                    fm = torch.isfinite(yf)
                    yc = torch.where(fm, yf, torch.zeros_like(yf))
                    loss_pe = 0.20 * (F.smooth_l1_loss(pred_epi, yc, reduction="none") * fm).sum() / fm.sum().clamp(min=1.0)
                loss_pe.backward()
                del ua_p, ub_p, qr_p, z0_pe, za_p, zb_p, zab_p

            # 7) Latent-space JEPA: natural somatic lesion consistency + operator idempotence
            if do_jepa:
                if has_lesion:
                    lb = lesion_q.popleft().result()
                    lesion_q.append(pool.submit(_fetch_lesion, next_seed)); next_seed += 1
                    lc = lb["cell_idx"].to(device, non_blocking=True)
                    lsp = lb["species_id"].to(device, non_blocking=True)
                    lles = lb["lesions"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_lin = model.basal_state(lsp, cell_idx=lc, cell_bank=cell_bank, universal_only=False, use_x0=False)
                        u_les = _encode_target_set(
                            model, X_u_gpu, X_s_gpu, lles,
                            cell_idx=None, cell_bank=None,
                            universal_only=drop_spec, noise_std=cfg.input_noise,
                        )
                        z_les_pred = eq_fn(z_lin, u_les + model.mode_emb.weight[MODE_KO].unsqueeze(0))
                        with torch.no_grad():
                            z_les_tgt = model.basal_state(
                                lsp, cell_idx=lc, cell_bank=cell_bank, universal_only=False, use_x0=True, use_ema=True
                            )
                        loss_les = 0.15 * F.mse_loss(
                            F.normalize(z_les_pred.float(), dim=-1),
                            F.normalize(z_les_tgt.float(), dim=-1),
                        )
                    loss_les.backward()
                    jepa_loss_acc += loss_les.detach().double()
                    jepa_loss_n += 1
                    del z_lin, u_les, z_les_pred, z_les_tgt

                if z_post_det is not None and u_op_det is not None:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_idem = eq_fn(z_post_det, u_op_det)
                        loss_idem = 0.10 * F.mse_loss(
                            F.normalize(z_idem.float(), dim=-1),
                            F.normalize(z_post_det.float(), dim=-1),
                        )
                    loss_idem.backward()
                    del z_idem, z_post_det, u_op_det

            gn = nn.utils.clip_grad_norm_(trainable_params, 1.5, foreach=True)
            if torch.isfinite(gn):
                opt.step()
            else:
                opt.zero_grad(set_to_none=True)
                print(f"[WARN] Non-finite grad norm at step={step}; skipped optimizer step", flush=True)
            if do_jepa:
                model.update_ema(0.996)

            cum_flops += estimate_step_flops(cfg, r_panel, uni.d_univ, uni.d_spec, extra_eq=extra_eq) * (bs / cfg.batch_size)
            samples_seen += bs
            obs_acc += cnt_p.detach().double()
            pert_loss_acc += loss_pert.detach().double()
            pert_loss_n += 1

            if step % 50 == 0:
                flush_gpu_stats()

            if step in eval_steps or (time.perf_counter() - last_eval_t) >= 300.0:
                record_eval(step, run_sl=(step in sl_eval_steps))

    if not records or records[-1]["step"] != step + step_offset:
        record_eval(step, run_sl=True)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return records


# 74 cross-species semantically aligned non-SL columns in `pair_feats`:
# 0..51 (full-res FMs, PPI/STRING/2-hop, paralogs, GO/IC, complexes, Reactome, Loc, UniProtKW, KEGG,
#        InterPro, Orthologs, Enzymes, PaxDb, PhastCons, stability, OrthoDB Eukaryota phylo/loss, FBA),
# 60..68 (GO SVD cos, co-fitness cosines, single-gene perturbation compensation & cosines),
# 83..95 (mutant phenotype IC-Jaccard & SVD cos, extra physical PPI, evolutionary/somatic double-KO co-loss).
# Species-private columns 52..59 and 69..82 are masked to 0 during cross-species zero-shot transfer.
XSP_ALIGNED_EXTRA_COLS: tuple[int, ...] = tuple(range(60, 69)) + tuple(range(83, 96))
XSP_PRIVATE_PF_COLS: tuple[int, ...] = tuple(
    i for i in range(PAIR_FEAT_DIM) if not (i < 52 or i in XSP_ALIGNED_EXTRA_COLS)
)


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
            ctxs = None if universal_only else (sub["context"].to_list() if has_ctx else None)
            arr = uni.extract_pair_features(
                sp, sub["gene_a"].to_list(), sub["gene_b"].to_list(),
                universal_only=False, contexts=ctxs,
            )
            if universal_only:
                arr[:, XSP_PRIVATE_PF_COLS] = 0.0
            out[sp] = arr
    return out


def _norm_by_sp(pred: np.ndarray, sp_list: list[str] | np.ndarray) -> np.ndarray:
    out = np.asarray(pred, dtype=np.float64).copy()
    sp_arr = np.asarray(sp_list)
    for sp in np.unique(sp_arr):
        m = sp_arr == sp
        if m.sum() > 1:
            out[m] = (out[m] - out[m].mean()) / max(float(out[m].std()), 1e-6)
    return out


def _normalize_universal_inv(inv_sp: torch.Tensor) -> torch.Tensor:
    """Hybrid cross-species normalization: soft-z dynamics (`0.60x`), global-RMS universal `0..51`, soft-z aligned `60..68,83..95`."""
    out = inv_sp.clone()
    d = out[:, :INV_DYN_DIM]
    dc = d - d.mean(dim=0, keepdim=True)
    sd_d = (dc.var(dim=0, unbiased=False, keepdim=True) + 1e-6).sqrt()
    out[:, :INV_DYN_DIM] = (0.60 * dc / (sd_d.pow(2) + 0.25).sqrt()).clamp(-5.0, 5.0)
    p = out[:, INV_DYN_DIM:].clone()
    p[:, XSP_PRIVATE_PF_COLS] = 0.0
    p0 = p[:, :52]
    nz0 = p0.std(dim=0) > 1e-4
    if nz0.any():
        rms0 = (p0[:, nz0].pow(2).mean() + 1e-6).sqrt().clamp(min=1e-3)
        p[:, :52] = (p0 / rms0).clamp(-6.0, 6.0)
    for c in XSP_ALIGNED_EXTRA_COLS:
        col = p[:, c]
        s = col.std()
        if s > 1e-4:
            p[:, c] = (0.80 * (col - col.mean()) / (s * s + 0.09).sqrt()).clamp(-5.0, 5.0)
    out[:, INV_DYN_DIM:] = p
    return out


def _zero_sl_neural_from_inv(inv_sp: torch.Tensor) -> np.ndarray:
    """Pure-neural zero-SL world-model biophysics prior from 8 symmetric dynamical observables."""
    d = inv_sp[:, :INV_DYN_DIM].float().cpu().numpy().astype(np.float64)

    def _zs(v: np.ndarray) -> np.ndarray:
        return (v - v.mean()) / max(float(v.std()), 1e-6)

    return (
        -1.00 * _zs(d[:, 4])
        - 0.80 * _zs(d[:, 21])
        + 0.45 * _zs(d[:, 16])
        - 0.45 * _zs(d[:, 17])
        + 0.40 * _zs(d[:, 20])
        + 0.35 * _zs(d[:, 19])
        + 0.30 * _zs(d[:, 1])
        + 0.25 * _zs(d[:, 0])
    )


@torch.no_grad()
def predict_sl_df(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    df: pl.DataFrame,
    pair_feats_by_sp: dict[str, np.ndarray],
    device: torch.device,
    universal_only: bool = False,
    eq_fn: Any | None = None,
    force_pan_c0: bool = False,
) -> np.ndarray:
    model.eval()
    if universal_only:
        inv_c, lat_c, sp_c = _precompute_df_repr(
            model, uni, X_u_gpu, X_s_gpu, cell_bank, df, pair_feats_by_sp, device,
            universal_only=True, eq_fn=eq_fn, force_pan_c0=True,
        )
        return _predict_from_precomputed(model, inv_c, lat_c, sp_c, device, universal_only=True)
    equil = eq_fn if eq_fn is not None else model.equilibrate
    preds = np.zeros(len(df), dtype=np.float64)
    has_ctx = "context" in df.columns
    cols = ["species", "gene_a", "gene_b"] + (["context"] if has_ctx else [])
    idx_df = df.select(cols).with_row_index("idx")

    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in SP_TO_ID or sp not in pair_feats_by_sp:
            continue
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list() if has_ctx else None
        sp_id = SP_TO_ID[sp]
        pf = pair_feats_by_sp[sp]
        cidxs = (
            uni.resolve_context_cell_idx(ctxs, sp)
            if (not universal_only and not force_pan_c0 and sp == "human" and ctxs is not None)
            else np.zeros(len(rows), dtype=np.int64)
        )

        ia = np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64)
        ib = np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64)
        out_sp = np.zeros(len(rows), dtype=np.float64)
        mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
        bs = 2048 if model.cfg.d_model <= 320 else 1024

        for c_val in np.unique(cidxs):
            loc = np.flatnonzero(cidxs == c_val)
            ia_c, ib_c = ia[loc], ib[loc]
            uniq = np.unique(np.concatenate([ia_c, ib_c]))
            u2l = {int(g): i for i, g in enumerate(uniq)}
            la = np.array([u2l[int(g)] for g in ia_c], dtype=np.int64)
            lb = np.array([u2l[int(g)] for g in ib_c], dtype=np.int64)

            c_one = torch.tensor([int(c_val)], device=device, dtype=torch.long) if (not universal_only and c_val > 0) else None
            sp_one = torch.tensor([sp_id], device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0_one = model.basal_state(
                    sp_one, cell_idx=c_one, cell_bank=cell_bank, universal_only=universal_only
                )

            U_all, Q_all, Z_all = [], [], []
            for s0 in range(0, len(uniq), 512):
                ug = torch.from_numpy(uniq[s0:s0 + 512]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dos = cell_bank.lookup_dosage(c_one.expand(len(ug)), ug) if c_one is not None else None
                    u_g, q_g = model.encode_genes(
                        X_u_gpu[ug], X_s_gpu[ug], universal_only=universal_only, dosage=dos
                    )
                    z_g = equil(z0_one.expand(len(ug), -1, -1), u_g + mode_ko)
                U_all.append(u_g)
                Q_all.append(q_g)
                Z_all.append(z_g)
            U_u = torch.cat(U_all, dim=0)
            Q_u = torch.cat(Q_all, dim=0)
            Z_u = torch.cat(Z_all, dim=0)

            for s0 in range(0, len(loc), bs):
                s1 = min(len(loc), s0 + bs)
                ta = torch.from_numpy(la[s0:s1]).to(device)
                tb = torch.from_numpy(lb[s0:s1]).to(device)
                tpf = torch.from_numpy(pf[loc[s0:s1]]).to(device)
                sp_t = torch.full((s1 - s0,), sp_id, device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logit, epi_p, _ = model.score_sl_pairs(
                        U_u[ta], U_u[tb], Q_u[ta], Q_u[tb], sp_t, tpf,
                        z0=z0_one.expand(s1 - s0, -1, -1), z_a=Z_u[ta], z_b=Z_u[tb],
                        eq_fn=equil, universal_only=universal_only,
                    )
                out_sp[loc[s0:s1]] = (logit.float() + 0.30 * epi_p.float()).cpu().numpy()
        preds[rows] = out_sp
    return preds


@torch.no_grad()
def _precompute_df_repr(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    df: pl.DataFrame,
    pair_feats_by_sp: dict[str, np.ndarray],
    device: torch.device,
    universal_only: bool = False,
    eq_fn: Any | None = None,
    force_pan_c0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    model.eval()
    equil = eq_fn if eq_fn is not None else model.equilibrate
    n = len(df)
    inv_cpu = torch.zeros((n, INV_DYN_DIM + PAIR_FEAT_DIM), dtype=torch.float32)
    lat_cpu = None if universal_only else torch.zeros((n, LAT_BLOCKS * model.cfg.d_model), dtype=torch.bfloat16)
    sp_cpu = torch.zeros((n,), dtype=torch.long)
    has_ctx = "context" in df.columns
    cols = ["species", "gene_a", "gene_b"] + (["context"] if has_ctx else [])
    idx_df = df.select(cols).with_row_index("idx")

    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in SP_TO_ID or sp not in pair_feats_by_sp:
            continue
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list() if has_ctx else None
        sp_id = SP_TO_ID[sp]
        pf = pair_feats_by_sp[sp]
        cidxs = (
            uni.resolve_context_cell_idx(ctxs, sp)
            if (not universal_only and not force_pan_c0 and sp == "human" and ctxs is not None)
            else np.zeros(len(rows), dtype=np.int64)
        )
        ia = np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64)
        ib = np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64)
        mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
        bs = 2048 if model.cfg.d_model <= 320 else 1024

        for c_val in np.unique(cidxs):
            loc = np.flatnonzero(cidxs == c_val)
            ia_c, ib_c = ia[loc], ib[loc]
            uniq = np.unique(np.concatenate([ia_c, ib_c]))
            u2l = {int(g): i for i, g in enumerate(uniq)}
            la = np.array([u2l[int(g)] for g in ia_c], dtype=np.int64)
            lb = np.array([u2l[int(g)] for g in ib_c], dtype=np.int64)

            c_one = torch.tensor([int(c_val)], device=device, dtype=torch.long) if (not universal_only and c_val > 0) else None
            sp_one = torch.tensor([sp_id], device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Frozen pretrained world model always runs with full unsupervised non-SL biology (`universal_only=False`);
                # cross-species transfer stays 100% zero human SL because the backbone is frozen and the head is species-agnostic.
                z0_one = model.basal_state(sp_one, cell_idx=c_one, cell_bank=cell_bank, universal_only=False)

            U_all, Q_all, Z_all = [], [], []
            for s0 in range(0, len(uniq), 512):
                ug = torch.from_numpy(uniq[s0:s0 + 512]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dos = cell_bank.lookup_dosage(c_one.expand(len(ug)), ug) if c_one is not None else None
                    u_g, q_g = model.encode_genes(X_u_gpu[ug], X_s_gpu[ug], universal_only=False, dosage=dos)
                    z_g = equil(z0_one.expand(len(ug), -1, -1), u_g + mode_ko)
                U_all.append(u_g)
                Q_all.append(q_g)
                Z_all.append(z_g)
            U_u = torch.cat(U_all, dim=0)
            Q_u = torch.cat(Q_all, dim=0)
            Z_u = torch.cat(Z_all, dim=0)

            for s0 in range(0, len(loc), bs):
                s1 = min(len(loc), s0 + bs)
                ta = torch.from_numpy(la[s0:s1]).to(device)
                tb = torch.from_numpy(lb[s0:s1]).to(device)
                tpf = torch.from_numpy(pf[loc[s0:s1]]).to(device)
                sp_t = torch.full((s1 - s0,), sp_id, device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    inv_b, lat_b, _ = model.extract_sl_pair_repr(
                        U_u[ta], U_u[tb], Q_u[ta], Q_u[tb], sp_t, tpf,
                        z0=z0_one.expand(s1 - s0, -1, -1), z_a=Z_u[ta], z_b=Z_u[tb],
                        eq_fn=equil, universal_only=False,
                    )
                r_idx = torch.from_numpy(rows[loc[s0:s1]].astype(np.int64))
                inv_cpu[r_idx] = inv_b.float().cpu()
                if lat_cpu is not None and lat_b is not None:
                    lat_cpu[r_idx] = lat_b.to(torch.bfloat16).cpu()
                sp_cpu[r_idx] = sp_id
        if universal_only and len(rows) > 0:
            r_sp = torch.from_numpy(rows.astype(np.int64))
            inv_cpu[r_sp] = _normalize_universal_inv(inv_cpu[r_sp])
    return inv_cpu, lat_cpu, sp_cpu


@torch.no_grad()
def _predict_from_precomputed(
    model: PrincipiaModel,
    inv_cpu: torch.Tensor,
    lat_cpu: torch.Tensor | None,
    sp_cpu: torch.Tensor,
    device: torch.device,
    universal_only: bool = False,
) -> np.ndarray:
    model.eval()
    n = inv_cpu.shape[0]
    out = np.empty(n, dtype=np.float64)
    bs = 8192
    for s0 in range(0, n, bs):
        s1 = min(n, s0 + bs)
        inv_b = inv_cpu[s0:s1].to(device, non_blocking=True)
        lat_b = lat_cpu[s0:s1].to(device, non_blocking=True) if lat_cpu is not None else None
        sp_b = sp_cpu[s0:s1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logit, epi_p = model.score_from_pair_repr(inv_b, lat_b, species_id=sp_b, universal_only=universal_only)
        out[s0:s1] = (logit.float() + 0.30 * epi_p.float()).cpu().numpy()
    if universal_only and n > 0:
        # Anchor cross-species head predictions with pure-neural zero-SL world-model biophysics prior (validated on non-human LOSO)
        sp_np = sp_cpu.numpy()
        for sp_id in np.unique(sp_np):
            m = sp_np == sp_id
            if m.sum() > 1:
                sh = out[m]
                sh = (sh - sh.mean()) / max(float(sh.std()), 1e-6)
                sp_phys = _zero_sl_neural_from_inv(inv_cpu[torch.from_numpy(np.flatnonzero(m))])
                sp_phys = (sp_phys - sp_phys.mean()) / max(float(sp_phys.std()), 1e-6)
                out[m] = 0.65 * sh + 0.35 * sp_phys
    return out


def _eval_subset(vp: np.ndarray, val_df: pl.DataFrame, val_split_name: str = "val") -> dict[str, float]:
    if val_split_name.startswith("loao_"):
        return evaluate_loao_fold(vp, split=val_split_name)["headline"]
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
    neg_i = np.flatnonzero(y == 0)
    pos_i = np.flatnonzero(y == 1)
    if len(neg_i) == 0:
        return np.empty(0, dtype=np.float64)
    if len(pos_i) < 10:
        return np.full(len(neg_i), 1.0 / len(neg_i), dtype=np.float64)
    f_lo, f_hi = np.minimum(fa, fb), np.maximum(fa, fb)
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
        w[k] = (pos_cnt.get(b, 0) + 0.05) / max(1, neg_cnt.get(b, 1))
    w /= w.sum()
    return w


def _composite_val_obj(hl: dict[str, float]) -> float:
    auc = hl["auroc"]
    mf = hl["mf_auroc"] if math.isfinite(hl["mf_auroc"]) else auc
    np_a = hl["nonpara_auroc"] if math.isfinite(hl["nonpara_auroc"]) else auc
    return 0.40 * auc + 0.35 * mf + 0.25 * np_a


def _compute_screen_fit_bins(scr_ids: np.ndarray, fa: np.ndarray, fb: np.ndarray, n_bins: int = 4) -> np.ndarray:
    fbin = np.full(len(scr_ids), -1, dtype=np.int32)
    f_lo, f_hi = np.minimum(fa, fb), np.maximum(fa, fb)
    fin = np.isfinite(f_lo) & np.isfinite(f_hi)
    for sid in np.unique(scr_ids):
        m = (scr_ids == sid) & fin
        if m.sum() < 40:
            continue
        q_lo = np.unique(np.quantile(f_lo[m], np.linspace(0, 1, n_bins + 1)[1:-1]))
        q_hi = np.unique(np.quantile(f_hi[m], np.linspace(0, 1, n_bins + 1)[1:-1]))
        fbin[m] = np.searchsorted(q_lo, f_lo[m], side="right") * (len(q_hi) + 1) + np.searchsorted(q_hi, f_hi[m], side="right")
    return fbin


def _build_sl_pools(
    uni: PrincipiaUniverse,
    tr_df: pl.DataFrame,
    universal_only: bool,
    rng: np.random.Generator,
) -> dict[str, dict[str, Any]]:
    """Build stratified per-species SL pools preserving all positives, human paralog negs, and small screens."""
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

        max_neg = 180_000 if sp in ("human", "scer", "spom") else len(neg_i)
        if len(neg_i) > max_neg:
            srcs_all = sub["source"].to_list() if "source" in sub.columns else [""] * sub.height
            ctxs_all = sub["context"].to_list() if "context" in sub.columns else [""] * sub.height
            scr_keys_all = [f"{s}:{c}" for s, c in zip(srcs_all, ctxs_all)]
            scr_neg_map: dict[str, list[int]] = {}
            for idx in neg_i:
                scr_neg_map.setdefault(scr_keys_all[idx], []).append(int(idx))

            must_keep: set[int] = set()
            if sp == "human":
                for idx in neg_i[is_para_all[neg_i]]:
                    must_keep.add(int(idx))
            for idxs in scr_neg_map.values():
                if len(idxs) <= 2000:
                    must_keep.update(idxs)
                else:
                    must_keep.update(int(x) for x in rng.choice(idxs, size=2000, replace=False))

            rem_budget = max(0, max_neg - len(must_keep))
            if rem_budget > 0:
                rem_mask = np.array([int(idx) not in must_keep for idx in neg_i], dtype=bool)
                rem_neg = neg_i[rem_mask]
                if len(rem_neg) > rem_budget:
                    fm_p_full = _fitness_matched_probs(y, fa_all, fb_all)
                    fm_p = fm_p_full[rem_mask]
                    fm_p = fm_p / max(fm_p.sum(), 1e-12)
                    n_fm = int(0.50 * rem_budget)
                    fm_sel = rng.choice(rem_neg, size=min(n_fm, len(rem_neg)), replace=False, p=fm_p)
                    must_keep.update(int(x) for x in fm_sel)
                    rem2 = np.array([int(idx) for idx in rem_neg if int(idx) not in must_keep], dtype=np.int64)
                    n_unif = max_neg - len(must_keep)
                    if n_unif > 0 and len(rem2) > 0:
                        must_keep.update(int(x) for x in rng.choice(rem2, size=min(n_unif, len(rem2)), replace=False))
                else:
                    must_keep.update(int(x) for x in rem_neg)
            keep_neg = np.array(sorted(must_keep), dtype=np.int64)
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
        cidxs = (
            uni.resolve_context_cell_idx(ctxs, sp)
            if (not universal_only and sp == "human" and ctxs is not None)
            else np.zeros(len(ga), dtype=np.int64)
        )

        pf = uni.extract_pair_features(
            sp, ga, gb, universal_only=False, contexts=None if universal_only else ctxs
        )
        if universal_only:
            pf[:, XSP_PRIVATE_PF_COLS] = 0.0
        fa_k = sub_k["fit_a"].to_numpy().astype(np.float64)
        fb_k = sub_k["fit_b"].to_numpy().astype(np.float64)
        fbin = _compute_screen_fit_bins(scr_ids, fa_k, fb_k, n_bins=4)
        epi = np.nan_to_num(-sub_k["score"].to_numpy().astype(np.float32), nan=0.0)
        epi = np.clip(epi / max(float(np.std(epi)), 1e-4), -5.0, 5.0)
        n_pos = len(pos_i)
        n_tot = len(keep)

        pos_scrs = scr_ids[:n_pos]
        scr_pos_cnt = np.bincount(pos_scrs, minlength=len(uniq_scr))
        pos_w = np.array([1.0 / math.sqrt(max(1, int(scr_pos_cnt[s]))) for s in pos_scrs], dtype=np.float64)
        pos_w /= pos_w.sum()

        neg_by_scr: dict[int, np.ndarray] = {}
        neg_scrs = scr_ids[n_pos:]
        screens_meta: list[dict[str, Any]] = []
        for sid in range(len(uniq_scr)):
            loc_n = np.flatnonzero(neg_scrs == sid)
            loc_p = np.flatnonzero(pos_scrs == sid)
            if len(loc_n) > 0:
                neg_by_scr[sid] = loc_n + n_pos
            if len(loc_p) >= 3 and len(loc_n) >= 20:
                s_pos = loc_p
                s_neg = loc_n + n_pos
                s_idx = np.concatenate([s_pos, s_neg])
                s_y = np.concatenate([np.ones(len(s_pos), dtype=np.int8), np.zeros(len(s_neg), dtype=np.int8)])
                fm_p = _fitness_matched_probs(s_y, fa_k[s_idx], fb_k[s_idx], n_bins=4)
                fm_cdf = np.cumsum(fm_p) if len(fm_p) == len(s_neg) else None
                screens_meta.append({
                    "sid": sid, "pos": s_pos, "neg": s_neg,
                    "w": float(math.sqrt(len(s_pos))), "fm_neg_cdf": fm_cdf,
                })

        kp_para = sub_k["is_paralog"].fill_null(False).to_numpy().astype(bool)
        pools[sp] = {
            "sp_id": SP_TO_ID[sp],
            "df": sub_k,
            "ia": np.array([uni.key_to_i.get((sp, g), 0) for g in ga], dtype=np.int64),
            "ib": np.array([uni.key_to_i.get((sp, g), 0) for g in gb], dtype=np.int64),
            "cell_idx": cidxs,
            "y": sub_k["label"].to_numpy().astype(np.float32),
            "epi": epi,
            "fa": fa_k,
            "fb": fb_k,
            "fbin": fbin,
            "pf": pf,
            "is_para": kp_para,
            "scr_id": scr_ids,
            "pos_w": pos_w,
            "pos_cdf": np.cumsum(pos_w),
            "neg_by_scr": neg_by_scr,
            "neg_para_idx": np.flatnonzero(kp_para[n_pos:]) + n_pos,
            "neg_np_idx": np.flatnonzero(~kp_para[n_pos:]) + n_pos,
            "pos_para_rate": pos_para_rate,
            "screens": screens_meta,
            "n_pos": n_pos,
            "n_tot": n_tot,
        }
    return pools


def _precompute_pools_repr(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    pools: dict[str, dict[str, Any]],
    device: torch.device,
    universal_only: bool,
) -> None:
    for sp, p in pools.items():
        inv_c, lat_c, _ = _precompute_df_repr(
            model, uni, X_u_gpu, X_s_gpu, cell_bank, p["df"], {sp: p["pf"]}, device,
            universal_only=universal_only,
        )
        p["inv_cpu"] = inv_c
        p["lat_cpu"] = lat_c


def _masked_softplus_mean(diff: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.float()
    return (F.softplus(-diff) * mf).sum() / mf.sum().clamp(min=1.0)


def _balanced_slb_loss(
    lf: torch.Tensor,
    ef: torch.Tensor,
    ty: torch.Tensor,
    tepi: torch.Tensor,
    tpara: torch.Tensor,
    tscr: torch.Tensor,
    tfbin: torch.Tensor,
    pw_t: torch.Tensor,
    mf_weight: float = 0.30,
) -> torch.Tensor:
    """SLB-aligned loss: clean within-subtype/screen ranking + MF-bin ranking + top-heavy Lift@1% + epistasis rank."""
    loss_bce = F.binary_cross_entropy_with_logits(lf, ty, pos_weight=pw_t)
    loss_epi = F.smooth_l1_loss(ef, tepi)

    pos_m = ty > 0.5
    neg_m = ~pos_m
    if not pos_m.any() or not neg_m.any():
        return loss_bce + 0.35 * loss_epi
    lp, ln = lf[pos_m], lf[neg_m]
    pp, pn = tpara[pos_m], tpara[neg_m]
    sp_p, sp_n = tscr[pos_m], tscr[neg_m]
    diff = lp.unsqueeze(1) - ln.unsqueeze(0)
    same_scr = sp_p.unsqueeze(1) == sp_n.unsqueeze(0)
    np_pair = (~pp).unsqueeze(1) & (~pn).unsqueeze(0)
    pa_pair = pp.unsqueeze(1) & pn.unsqueeze(0)

    clean_global = same_scr | np_pair | pa_pair
    loss_glob = _masked_softplus_mean(diff, clean_global)
    loss_np = _masked_softplus_mean(diff, np_pair)
    loss_pa = _masked_softplus_mean(diff, pa_pair)
    loss_scr = _masked_softplus_mean(diff, same_scr)

    fp, fn = tfbin[pos_m], tfbin[neg_m]
    same_fb = same_scr & (fp.unsqueeze(1) == fn.unsqueeze(0)) & (fp.unsqueeze(1) >= 0)
    loss_mf = _masked_softplus_mean(diff, same_fb)

    neg_det = ln.detach().unsqueeze(0).expand_as(diff)
    masked_neg = torch.where(clean_global, neg_det * 1.2, torch.full_like(neg_det, -1e4))
    w_top = torch.softmax(masked_neg, dim=1) * clean_global.float()
    loss_top = (F.softplus(-diff) * w_top).sum() / clean_global.any(dim=1).float().sum().clamp(min=1.0)

    n_sub = min(len(lf), 192)
    sc_s = lf[:n_sub] + 0.30 * ef[:n_sub]
    ep_s = tepi[:n_sub]
    sr_s = tscr[:n_sub]
    valid_c = (sr_s.unsqueeze(1) == sr_s.unsqueeze(0)) & ((ep_s.unsqueeze(1) - ep_s.unsqueeze(0)) > 0.35)
    loss_rho = _masked_softplus_mean(sc_s.unsqueeze(1) - sc_s.unsqueeze(0), valid_c)

    return (
        0.90 * loss_bce
        + 0.35 * loss_glob
        + 0.50 * loss_np
        + 0.45 * loss_pa
        + 0.50 * loss_scr
        + mf_weight * loss_mf
        + 0.25 * loss_top
        + 0.15 * loss_rho
        + 0.35 * loss_epi
    )


def _sample_sl_batch(p: dict[str, Any], rng: np.random.Generator, batch_size: int) -> np.ndarray:
    n_p = batch_size // 4
    n_n = batch_size - n_p
    sel_p = np.searchsorted(p["pos_cdf"], rng.random(n_p)).clip(0, p["n_pos"] - 1)
    n_same = int(0.35 * n_n)
    same_scrs = p["scr_id"][rng.choice(sel_p, size=n_same, replace=True)]
    sel_same = np.empty(n_same, dtype=np.int64)
    nbs = p["neg_by_scr"]
    for i_k, sid in enumerate(same_scrs):
        arr = nbs.get(int(sid))
        sel_same[i_k] = arr[int(rng.integers(0, len(arr)))] if (arr is not None and len(arr) > 0) else int(rng.integers(p["n_pos"], p["n_tot"]))
    n_sub = int(0.30 * n_n)
    n_pa_n = int(round(n_sub * min(0.50, p["pos_para_rate"]))) if len(p["neg_para_idx"]) > 0 else 0
    n_np_n = n_sub - n_pa_n
    parts = [sel_p, sel_same]
    if n_pa_n > 0:
        parts.append(p["neg_para_idx"][rng.integers(0, len(p["neg_para_idx"]), size=n_pa_n)])
    if n_np_n > 0 and len(p["neg_np_idx"]) > 0:
        parts.append(p["neg_np_idx"][rng.integers(0, len(p["neg_np_idx"]), size=n_np_n)])
    else:
        parts.append(rng.integers(p["n_pos"], p["n_tot"], size=n_np_n))
    n_rem = n_n - n_same - n_sub
    if n_rem > 0:
        parts.append(rng.integers(p["n_pos"], p["n_tot"], size=n_rem))
    return np.concatenate(parts)


def _build_layerwise_backbone_groups(
    model: PrincipiaModel,
    bb_lr: float,
) -> tuple[list[dict[str, Any]], list[tuple[str, nn.Parameter]]]:
    """Group unfrozen backbone parameters with layerwise LR decay (protects CV3 gene encoders)."""
    all_sl_ids = {id(p) for p in model.sl_head_parameters(True)} | {id(p) for p in model.sl_head_parameters(False)}
    enc_params, low_blk_params, top_params = [], [], []
    backbone_named: list[tuple[str, nn.Parameter]] = []
    n_blocks = len(model.blocks)

    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in all_sl_ids:
            continue
        if n.startswith(("cell_enc.", "cell_enc_ema.", "dosage_film.")):
            continue
        backbone_named.append((n, p))
        if n.startswith(("univ_enc.", "spec_enc.", "species_emb.", "corpus_emb.", "ctx_emb.", "mode_emb.", "dose_proj.", "ctx_to_z0.", "z0_slots")):
            enc_params.append(p)
        elif n.startswith("blocks.") and n_blocks > 1:
            blk_idx = int(n.split(".")[1])
            if blk_idx < n_blocks - 1:
                low_blk_params.append(p)
            else:
                top_params.append(p)
        else:
            top_params.append(p)

    groups: list[dict[str, Any]] = []
    if enc_params:
        groups.append({"params": enc_params, "lr": bb_lr * 0.25, "weight_decay": 0.0})
    if low_blk_params:
        groups.append({"params": low_blk_params, "lr": bb_lr * 0.55, "weight_decay": 0.0})
    if top_params:
        groups.append({"params": top_params, "lr": bb_lr, "weight_decay": 0.0})
    return groups, backbone_named


def finetune_sl(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    tr_df: pl.DataFrame,
    val_df: pl.DataFrame,
    val_pf: dict[str, np.ndarray],
    device: torch.device,
    steps: int = 800,
    stage2_steps: int = 360,
    batch_size: int = 384,
    universal_only: bool = False,
    compile_model: bool = True,
    seed: int = 0,
    val_split_name: str = "val",
    bb_lr_override: float | None = None,
    sp_wd_override: float | None = None,
    pools_in: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Two-stage LP-FT SL fine-tuning: frozen head warmup + EMA -> gentle layerwise-decayed L2-SP adaptation."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cfg = model.cfg
    pools = pools_in if pools_in is not None else _build_sl_pools(uni, tr_df, universal_only=universal_only, rng=rng)
    sp_names = [s for s in SPECIES_LIST if s in pools]

    if not universal_only:
        if len(sp_names) == 1:
            sp_w = np.array([1.0], dtype=np.float64)
        else:
            minor = [s for s in sp_names if s not in HEADLINE_SPECIES]
            sp_w = np.zeros(len(sp_names), dtype=np.float64)
            for i, s in enumerate(sp_names):
                if s == "human":
                    sp_w[i] = 0.34
                elif s == "scer":
                    sp_w[i] = 0.28
                elif s == "spom":
                    sp_w[i] = 0.24
            if minor:
                mw = np.array([math.sqrt(pools[s]["n_pos"]) for s in minor], dtype=np.float64)
                mw = max(0.05, 1.0 - sp_w.sum()) * (mw / mw.sum())
                for s, wv in zip(minor, mw):
                    sp_w[sp_names.index(s)] = wv
            sp_w /= sp_w.sum()
    else:
        sp_w = np.array([math.sqrt(pools[s]["n_pos"]) for s in sp_names], dtype=np.float64)
        for i, s in enumerate(sp_names):
            if s in HEADLINE_SPECIES:
                sp_w[i] *= 2.0
        sp_w /= sp_w.sum()

    pw_t = torch.tensor(2.0, device=device)

    # Precompute frozen Stage-1 representations once (if not already populated for this pretrained backbone)
    if any("inv_cpu" not in pools[s] for s in sp_names):
        _precompute_pools_repr(model, uni, X_u_gpu, X_s_gpu, cell_bank, pools, device, universal_only=universal_only)
    val_inv_c, val_lat_c, val_sp_c = _precompute_df_repr(
        model, uni, X_u_gpu, X_s_gpu, cell_bank, val_df, val_pf, device, universal_only=universal_only
    )

    if universal_only:
        head_params = model.sl_head_parameters(universal_only=True)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in head_params:
            p.requires_grad_(True)
        opt = _make_adamw([{"params": head_params, "lr": 1.2e-3, "weight_decay": 0.35}], device)
        n_steps_xs = min(steps, 500)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps_xs, eta_min=1e-5)
        ema_sd = {k: v.detach().clone() for k, v in model.univ_sl_head.state_dict().items()}
        best_obj = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val_every = max(125, n_steps_xs // 4)

        for step in range(1, n_steps_xs + 1):
            model.train()
            sp = sp_names[int(rng.choice(len(sp_names), p=sp_w))]
            p = pools[sp]
            sel = _sample_sl_batch(p, rng, 384)
            inv_b = p["inv_cpu"][sel].to(device, non_blocking=True)
            fmask = (torch.rand((1, inv_b.shape[1]), device=device) > 0.14).float() / 0.86
            inv_b = inv_b * fmask + torch.randn_like(inv_b) * 0.03
            ty = torch.from_numpy(p["y"][sel]).to(device, non_blocking=True)
            tepi = torch.from_numpy(p["epi"][sel]).to(device, non_blocking=True)
            tpara = torch.from_numpy(p["is_para"][sel]).to(device, non_blocking=True)
            tscr = torch.from_numpy(p["scr_id"][sel]).to(device, non_blocking=True)
            tfbin = torch.from_numpy(p["fbin"][sel]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logit, epi_pred = model.score_from_pair_repr(inv_b, None, universal_only=True)
            loss = _balanced_slb_loss(logit.float(), epi_pred.float(), ty, tepi, tpara, tscr, tfbin, pw_t, mf_weight=0.55)
            loss.backward()
            nn.utils.clip_grad_norm_(head_params, 2.0, foreach=True)
            opt.step()
            sched.step()
            with torch.no_grad():
                for k, v in model.univ_sl_head.state_dict().items():
                    ema_sd[k].lerp_(v.detach(), 0.025)

            if step % val_every == 0 or step == n_steps_xs:
                cur_h = {k: v.detach().clone() for k, v in model.univ_sl_head.state_dict().items()}
                model.univ_sl_head.load_state_dict(ema_sd)
                vp = _predict_from_precomputed(model, val_inv_c, val_lat_c, val_sp_c, device, universal_only=True)
                hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
                obj = _composite_val_obj(hl)
                print(
                    f"  [SL-FT-UNIV {step:4d}/{n_steps_xs}] loss={loss.item():.4f} | "
                    f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x",
                    flush=True,
                )
                if obj > best_obj:
                    best_obj = obj
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.univ_sl_head.load_state_dict(cur_h)

        for name_p, p in model.named_parameters():
            if not name_p.startswith("cell_enc_ema."):
                p.requires_grad_(True)
        model.load_state_dict(best_state)
        print(f"  [SL-FT-UNIV] done in {time.perf_counter()-t0:.1f}s (best val composite={best_obj:.4f})", flush=True)
        return best_state, pools

    # ---- STAGE 1: Frozen-backbone head warmup with differential weight decay + EMA ----
    is_loao = val_split_name.startswith("loao_")
    p_lat, p_sp, p_main = [], [], []
    for n, param in model.cv3_sl_head.named_parameters():
        if "lat_proj" in n:
            p_lat.append(param)
        elif n.startswith(("sp_adapters", "sp_skip", "sp_bias")):
            p_sp.append(param)
        else:
            p_main.append(param)

    wd_main = 0.12 if is_loao else 0.04
    wd_lat = 0.28 if is_loao else (0.14 if cfg.d_model <= 128 else 0.20 if cfg.d_model <= 320 else 0.26)
    wd_sp = 0.35 if is_loao else 0.18
    fdrop_s1 = 0.10 if is_loao else 0.05

    opt1 = _make_adamw([
        {"params": p_main, "lr": 1.0e-3 if is_loao else 1.2e-3, "weight_decay": wd_main},
        {"params": p_lat,  "lr": 8.0e-4 if is_loao else 1.0e-3, "weight_decay": wd_lat},
        {"params": p_sp,   "lr": 8.0e-4 if is_loao else 1.0e-3, "weight_decay": wd_sp},
    ], device)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps, eta_min=2e-5)
    ema1 = {k: v.detach().clone() for k, v in model.cv3_sl_head.state_dict().items()}
    best_obj = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_every1 = 50 if is_loao else max(200, steps // 4)

    for step in range(1, steps + 1):
        model.cv3_sl_head.train()
        sp = sp_names[int(rng.choice(len(sp_names), p=sp_w))]
        p = pools[sp]
        sel = _sample_sl_batch(p, rng, 384)
        ib = p["inv_cpu"][sel].to(device, non_blocking=True)
        if fdrop_s1 > 0.0:
            fm = (torch.rand((1, ib.shape[1]), device=device) > fdrop_s1).float() / (1.0 - fdrop_s1)
            ib = ib * fm
        lb = p["lat_cpu"][sel].to(device, non_blocking=True).float()
        sb = torch.full((len(sel),), p["sp_id"], device=device, dtype=torch.long)
        ty = torch.from_numpy(p["y"][sel]).to(device, non_blocking=True)
        tepi = torch.from_numpy(p["epi"][sel]).to(device, non_blocking=True)
        tpara = torch.from_numpy(p["is_para"][sel]).to(device, non_blocking=True)
        tscr = torch.from_numpy(p["scr_id"][sel]).to(device, non_blocking=True)
        tfbin = torch.from_numpy(p["fbin"][sel]).to(device, non_blocking=True)

        opt1.zero_grad(set_to_none=True)
        logit, epi_pred = model.score_from_pair_repr(ib, lb, species_id=sb, universal_only=False)
        loss = _balanced_slb_loss(logit.float(), epi_pred.float(), ty, tepi, tpara, tscr, tfbin, pw_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.cv3_sl_head.parameters(), 2.0, foreach=True)
        opt1.step()
        sched1.step()
        with torch.no_grad():
            for k, v in model.cv3_sl_head.state_dict().items():
                ema1[k].lerp_(v.detach(), 0.02)

        if step % val_every1 == 0 or step == steps:
            cur_h = {k: v.detach().clone() for k, v in model.cv3_sl_head.state_dict().items()}
            model.cv3_sl_head.load_state_dict(ema1)
            vp = _predict_from_precomputed(model, val_inv_c, val_lat_c, val_sp_c, device, universal_only=False)
            hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
            obj = _composite_val_obj(hl)
            print(
                f"  [LP-FT S1 {step:4d}/{steps}] loss={loss.item():.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x",
                flush=True,
            )
            if obj > best_obj:
                best_obj = obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.cv3_sl_head.load_state_dict(cur_h)

    model.load_state_dict(best_state)

    # ---- STAGE 2: Gentle Layerwise-Decayed L2-SP Backbone Adaptation + EMA ----
    bb_lr = bb_lr_override if bb_lr_override is not None else cfg.sl_backbone_lr
    sp_wd = sp_wd_override if sp_wd_override is not None else cfg.sl_sp_wd
    if stage2_steps > 0 and bb_lr > 0.0:
        frozen_cell_params: list[nn.Parameter] = []
        for n, param in model.named_parameters():
            if n.startswith(("cell_enc.", "dosage_film.")) and param.requires_grad:
                param.requires_grad_(False)
                frozen_cell_params.append(param)

        bb_groups, backbone_named = _build_layerwise_backbone_groups(model, bb_lr)
        theta0 = {n: param.detach().clone() for n, param in backbone_named}
        opt2 = _make_adamw(
            bb_groups + [
                {"params": p_main, "lr": 3.0e-4, "weight_decay": wd_main},
                {"params": p_lat,  "lr": 2.5e-4, "weight_decay": wd_lat},
                {"params": p_sp,   "lr": 2.5e-4, "weight_decay": wd_sp},
            ],
            device,
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_steps, eta_min=2e-6)
        ema_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
        val_every2 = 50 if is_loao else max(120, stage2_steps // 3)
        mode_ko = model.mode_emb.weight[MODE_KO].unsqueeze(0)
        cell_stride = max(2048, uni.n_cells + 16)
        eq_sl = model.equilibrate

        for step in range(1, stage2_steps + 1):
            model.train()
            sp = sp_names[int(rng.choice(len(sp_names), p=sp_w))]
            p = pools[sp]
            sel = _sample_sl_batch(p, rng, batch_size)

            ia_np, ib_np = p["ia"][sel], p["ib"][sel]
            sw = rng.random(len(sel)) < 0.5
            a_in = np.where(sw, ib_np, ia_np)
            b_in = np.where(sw, ia_np, ib_np)
            c_np = p["cell_idx"][sel].copy()
            if sp == "human":
                c_np[rng.random(len(sel)) < 0.15] = 0

            keys_ab = np.concatenate([a_in * cell_stride + c_np, b_in * cell_stride + c_np])
            uniq_keys, inv_np = np.unique(keys_ab, return_inverse=True)
            uniq_g = torch.from_numpy((uniq_keys // cell_stride).astype(np.int64)).to(device)
            uniq_c = torch.from_numpy((uniq_keys % cell_stride).astype(np.int64)).to(device)
            inv_i = torch.from_numpy(inv_np).to(device)
            inv_a, inv_b = inv_i[:len(a_in)], inv_i[len(a_in):]
            c_t = torch.from_numpy(c_np).to(device)
            ty = torch.from_numpy(p["y"][sel]).to(device)
            tepi = torch.from_numpy(p["epi"][sel]).to(device)
            tpf = torch.from_numpy(p["pf"][sel]).to(device)
            tpara = torch.from_numpy(p["is_para"][sel]).to(device)
            tscr = torch.from_numpy(p["scr_id"][sel]).to(device)
            tfbin = torch.from_numpy(p["fbin"][sel]).to(device)
            sp_t = torch.full((len(sel),), p["sp_id"], device=device, dtype=torch.long)
            sp_u = torch.full((len(uniq_g),), p["sp_id"], device=device, dtype=torch.long)

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dos_u = cell_bank.lookup_dosage(uniq_c, uniq_g) if sp == "human" else None
                u_u, q_u = model.encode_genes(X_u_gpu[uniq_g], X_s_gpu[uniq_g], universal_only=False, dosage=dos_u)
                z0_u = model.basal_state(sp_u, cell_idx=uniq_c if sp == "human" else None, cell_bank=cell_bank, universal_only=False)
                z_u = eq_sl(z0_u, u_u + mode_ko)
                z0_b = model.basal_state(sp_t, cell_idx=c_t if sp == "human" else None, cell_bank=cell_bank, universal_only=False)
                logit, epi_pred, de_epi = model.score_sl_pairs(
                    u_u[inv_a], u_u[inv_b], q_u[inv_a], q_u[inv_b], sp_t, tpf,
                    z0=z0_b, z_a=z_u[inv_a], z_b=z_u[inv_b], eq_fn=eq_sl, universal_only=False,
                )
            loss = _balanced_slb_loss(logit.float(), epi_pred.float(), ty, tepi, tpara, tscr, tfbin, pw_t)
            loss = loss + 0.04 * F.smooth_l1_loss(-de_epi.float(), tepi)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), 1.5, foreach=True)
            if torch.isfinite(gn):
                opt2.step()
                lr_top = opt2.param_groups[len(bb_groups) - 1]["lr"]
                with torch.no_grad():
                    for n, param in backbone_named:
                        param.add_(theta0[n] - param, alpha=lr_top * sp_wd)
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_m[k].lerp_(v.detach(), 0.03)
            else:
                opt2.zero_grad(set_to_none=True)
            sched2.step()

            if step % val_every2 == 0 or step == stage2_steps:
                cur_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_m)
                vp = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, cell_bank, val_df, val_pf, device, universal_only=False, eq_fn=eq_sl)
                hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
                obj = _composite_val_obj(hl)
                print(
                    f"  [LP-FT S2 {step:4d}/{stage2_steps}] loss={loss.item():.4f} | "
                    f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x",
                    flush=True,
                )
                if obj > best_obj:
                    best_obj = obj
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(cur_m)

        for param in frozen_cell_params:
            param.requires_grad_(True)
        model.load_state_dict(best_state)

    print(f"  [LP-FT] done in {time.perf_counter()-t0:.1f}s (best val composite={best_obj:.4f})", flush=True)
    return best_state, pools


def _ndcg_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    k = min(k, len(y))
    order = np.argsort(-s)[:k]
    gains = y[order].astype(np.float64)
    disc = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float((gains * disc).sum())
    ideal = np.sort(y)[::-1][:k].astype(np.float64)
    idcg = float((ideal * disc).sum())
    return dcg / idcg if idcg > 0 else 0.0


def grpo_rl_posttrain(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
    pools: dict[str, dict[str, Any]],
    val_df: pl.DataFrame,
    val_pf: dict[str, np.ndarray],
    device: torch.device,
    steps: int = 100,
    batch_episodes: int = 16,
    group_size: int = 16,
    pool_size: int = 160,
    universal_only: bool = False,
    seed: int = 0,
    val_split_name: str = "val",
) -> dict[str, torch.Tensor]:
    """Screen-level verifiable GRPO RL targeting AUROC + MF-AUROC + Lift@1% (NDCG@2%/10) + Spearman."""
    if steps <= 0:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 777)

    # Recompute representations on the fine-tuned backbone (if backbone adapted in Stage 2)
    if not universal_only:
        _precompute_pools_repr(model, uni, X_u_gpu, X_s_gpu, cell_bank, pools, device, universal_only=False)
    val_inv_cpu, val_lat_cpu, val_sp_cpu = _precompute_df_repr(
        model, uni, X_u_gpu, X_s_gpu, cell_bank, val_df, val_pf, device, universal_only=universal_only
    )

    sp_present = [s for s in SPECIES_LIST if s in pools]
    hl_present = [s for s in sp_present if s in HEADLINE_SPECIES]
    ep_list: list[tuple[str, dict[str, Any]]] = []
    ep_w: list[float] = []
    for sp in sp_present:
        p = pools[sp]
        if len(sp_present) <= len(hl_present):
            sp_share = 1.0 / max(1, len(sp_present))
        elif sp in HEADLINE_SPECIES:
            sp_share = 0.88 / max(1, len(hl_present))
        else:
            sp_share = 0.12 / max(1, len(sp_present) - len(hl_present))
        valid_scrs = p.get("screens", [])
        if not valid_scrs:
            continue
        sw_tot = sum(s["w"] for s in valid_scrs)
        for s in valid_scrs:
            ep_list.append((sp, s))
            ep_w.append(sp_share * (s["w"] / max(sw_tot, 1e-6)))
    if not ep_list:
        print("  [GRPO] skipped (no eligible screens)", flush=True)
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ep_w_arr = np.asarray(ep_w, dtype=np.float64)
    ep_w_arr /= ep_w_arr.sum()

    head_mod = model.univ_sl_head if universal_only else model.cv3_sl_head
    head_params = list(head_mod.parameters())
    ref_head = copy.deepcopy(head_mod).to(device)
    ref_head.eval()
    for p in ref_head.parameters():
        p.requires_grad_(False)

    opt = _make_adamw([{"params": head_params, "lr": 1.5e-4, "weight_decay": 0.02}], device)
    ema_h = {k: v.detach().clone() for k, v in head_mod.state_dict().items()}

    vp0 = _predict_from_precomputed(model, val_inv_cpu, val_lat_cpu, val_sp_cpu, device, universal_only=universal_only)
    hl0 = _eval_subset(vp0, val_df, val_split_name=val_split_name)
    best_obj = _composite_val_obj(hl0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"  [GRPO    0/{steps}] init VAL AUROC={hl0['auroc']:.4f} MF={hl0['mf_auroc']:.4f} "
        f"NonPara={hl0['nonpara_auroc']:.4f} Lift1%={hl0['lift_1pct']:.2f}x rho={hl0['spearman']:.4f}",
        flush=True,
    )

    val_every = max(25, steps // 4)
    rew_hist: list[float] = []

    def _head_score(hmod: nn.Module, inv_t: torch.Tensor, lat_t: torch.Tensor | None, sp_t: torch.Tensor) -> torch.Tensor:
        out = hmod(inv_t) if universal_only else hmod(inv_t, lat_t, sp_t)
        return out[..., 0].float() + 0.30 * out[..., 1].float()

    for step in range(1, steps + 1):
        chosen_eps = rng.choice(len(ep_list), size=batch_episodes, p=ep_w_arr)
        inv_l, lat_l, sp_l, ep_meta, ep_lens = [], [], [], [], []
        for ei in chosen_eps:
            sp, sc = ep_list[int(ei)]
            p = pools[sp]
            n_pos = min(len(sc["pos"]), max(4, min(14, pool_size // 12)))
            n_neg = min(len(sc["neg"]), pool_size - n_pos)
            sp_pos = rng.choice(sc["pos"], size=n_pos, replace=False)
            if sc["fm_neg_cdf"] is not None and len(sc["neg"]) > n_neg:
                n_fm = int(0.40 * n_neg)
                fi = np.searchsorted(sc["fm_neg_cdf"], rng.random(n_fm)).clip(0, len(sc["neg"]) - 1)
                sp_neg = np.concatenate([sc["neg"][fi], rng.choice(sc["neg"], size=n_neg - n_fm, replace=False)])
            else:
                sp_neg = rng.choice(sc["neg"], size=n_neg, replace=False)
            sel = np.concatenate([sp_pos, sp_neg])
            inv_l.append(p["inv_cpu"][sel])
            if not universal_only and p["lat_cpu"] is not None:
                lat_l.append(p["lat_cpu"][sel])
            sp_l.append(torch.full((len(sel),), p["sp_id"], dtype=torch.long))
            ep_lens.append(len(sel))
            ep_meta.append((p["y"][sel].astype(np.int8), p["epi"][sel].astype(np.float64), p["fa"][sel], p["fb"][sel]))

        inv_all = torch.cat(inv_l, dim=0).to(device)
        lat_all = torch.cat(lat_l, dim=0).to(device).float() if lat_l else None
        sp_all = torch.cat(sp_l, dim=0).to(device)
        offsets = np.cumsum([0] + ep_lens)

        head_mod.eval()
        with torch.no_grad():
            mu_ref = _head_score(ref_head, inv_all, lat_all, sp_all).detach()
            mu_old = _head_score(head_mod, inv_all, lat_all, sp_all).detach()

        frac = 0.25 - 0.13 * (step / steps)
        sigmas = torch.empty(batch_episodes, device=device)
        actions = torch.empty((group_size, len(mu_old)), device=device)
        for i in range(batch_episodes):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            sig = frac * mu_old[s0:s1].std().clamp(min=0.25)
            sigmas[i] = sig
            actions[:, s0:s1] = mu_old[s0:s1].unsqueeze(0) + sig * torch.randn((group_size, s1 - s0), device=device)

        rewards = np.zeros((batch_episodes, group_size), dtype=np.float32)
        act_np = actions.cpu().numpy()
        for i in range(batch_episodes):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            y_e, epi_e, fa_e, fb_e = ep_meta[i]
            k_top = max(2, int(round((s1 - s0) * 0.02)))
            for g in range(group_size):
                sc_g = act_np[g, s0:s1]
                auc = fast_auroc(y_e, sc_g)
                mf = matched_fitness_auroc(y_e, sc_g, fa_e, fb_e, bin_grid=(6, 4))
                if not np.isfinite(mf):
                    mf = auc
                nd_top = 0.5 * _ndcg_at_k(y_e, sc_g, k_top) + 0.5 * _ndcg_at_k(y_e, sc_g, 10)
                rho = float(spearmanr(sc_g, epi_e).statistic)
                if not np.isfinite(rho):
                    rho = 0.0
                rewards[i, g] = 0.35 * (2.0 * (auc - 0.5)) + 0.25 * (2.0 * (mf - 0.5)) + 0.25 * nd_top + 0.15 * max(-1.0, rho)
        rew_hist.append(float(rewards.mean()))

        r_t = torch.from_numpy(rewards).to(device)
        adv = (r_t - r_t.mean(dim=1, keepdim=True)) / (r_t.std(dim=1, keepdim=True) + 1e-4)

        head_mod.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            mu_cur = _head_score(head_mod, inv_all, lat_all, sp_all)
            loss_pg = torch.zeros((), device=device)
            loss_kl = torch.zeros((), device=device)
            for i in range(batch_episodes):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                sig = sigmas[i]
                inv_2v = 0.5 / (sig * sig)
                inv_k = 1.0 / max(1, s1 - s0)
                a_i = actions[:, s0:s1]
                lp_cur = -((a_i - mu_cur[s0:s1].unsqueeze(0)).pow(2).sum(dim=1) * inv_2v) * inv_k
                lp_old = -((a_i - mu_old[s0:s1].unsqueeze(0)).pow(2).sum(dim=1) * inv_2v) * inv_k
                ratio = torch.exp((lp_cur - lp_old).clamp(-5.0, 5.0))
                ai = adv[i]
                loss_pg = loss_pg - torch.minimum(ratio * ai, ratio.clamp(0.8, 1.2) * ai).mean()
                loss_kl = loss_kl + ((mu_cur[s0:s1] - mu_ref[s0:s1]).pow(2).mean() * inv_2v)
            ((loss_pg + 0.08 * loss_kl) / batch_episodes).backward()
            nn.utils.clip_grad_norm_(head_params, 1.5, foreach=True)
            opt.step()

        with torch.no_grad():
            for k, v in head_mod.state_dict().items():
                ema_h[k].lerp_(v.detach(), 0.05)

        if step % val_every == 0 or step == steps:
            cur_h = {k: v.detach().clone() for k, v in head_mod.state_dict().items()}
            head_mod.load_state_dict(ema_h)
            vp = _predict_from_precomputed(model, val_inv_cpu, val_lat_cpu, val_sp_cpu, device, universal_only=universal_only)
            hl = _eval_subset(vp, val_df, val_split_name=val_split_name)
            obj = _composite_val_obj(hl)
            print(
                f"  [GRPO {step:4d}/{steps}] rew={np.mean(rew_hist[-20:]):.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} "
                f"Lift1%={hl['lift_1pct']:.2f}x rho={hl['spearman']:.4f}",
                flush=True,
            )
            if obj > best_obj:
                best_obj = obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            head_mod.load_state_dict(cur_h)

    del ref_head, val_inv_cpu, val_lat_cpu, val_sp_cpu
    model.load_state_dict(best_state)
    print(f"  [GRPO] done in {time.perf_counter()-t0:.1f}s (best val composite={best_obj:.4f})", flush=True)
    return best_state


def _load_pretrained_backbone(model: PrincipiaModel, ckpt_path: Path, device: torch.device) -> None:
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    cur = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
    missing, _ = model.load_state_dict(filtered, strict=False)
    head_prefixes = ("univ_sl_head.", "cv3_sl_head.")
    bad_missing = [k for k in missing if not k.startswith(head_prefixes)]
    assert not bad_missing, f"Missing pretrained world-model keys: {bad_missing}"


def verify_symmetry(
    model: PrincipiaModel,
    uni: PrincipiaUniverse,
    X_u_gpu: torch.Tensor,
    X_s_gpu: torch.Tensor,
    cell_bank: CellBankGPU,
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
    p1 = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, cell_bank, sub, pf1, device, universal_only=universal_only)
    p2 = predict_sl_df(model, uni, X_u_gpu, X_s_gpu, cell_bank, swapped, pf2, device, universal_only=universal_only)
    return float(np.max(np.abs(p1 - p2)))


def _make_model(cfg: PrincipiaConfig, uni: PrincipiaUniverse, device: torch.device) -> PrincipiaModel:
    return PrincipiaModel(
        cfg=cfg,
        d_univ=uni.d_univ,
        d_spec=uni.d_spec,
        n_contexts=uni.n_contexts,
        n_corpora=len(uni.pert_corpora),
        n_viab=len(uni.viab_corpora),
        n_lineages=uni.n_lineages,
        d_cell_x0=uni.d_cell_x0,
        n_evo_cohorts=max(len(EVO_KO_CORPORA), uni.n_evo_ko_cohorts),
        n_pheno_terms=max(1, uni.n_pheno_terms),
    ).to(device)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    ap = argparse.ArgumentParser(description="Principia: Cell-State & Evolutionary-Knockout World Model for SLB 1")
    ap.add_argument("--size", choices=list(CONFIGS.keys()), default="m")
    ap.add_argument("--pretrain-minutes", type=float, default=60.0)
    ap.add_argument("--sl-steps", type=int, default=800)
    ap.add_argument("--rl-steps", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tracks", type=str, default="cv3,xspecies,loao")
    ap.add_argument("--ckpt-dir", type=str, default=str(RESULTS_DIR))
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--skip-pretrain", action="store_true")
    ap.add_argument("--resume-pretrain", action="store_true")
    ap.add_argument("--eval-base", action="store_true")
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
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_u_gpu = torch.from_numpy(uni.X_univ).to(device)
    X_s_gpu = torch.from_numpy(uni.X_spec).to(device)
    cell_bank = CellBankGPU(uni, device)

    model = _make_model(cfg, uni, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"=== Principia-{cfg.size.upper()} ({n_params:,d} trainable params) on {dev_name} (compile={use_compile}, tracks={sorted(tracks)}) ===", flush=True)

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xte_df = load_split("xspecies_test")

    val_pf = _precompute_split_pair_feats(uni, va_df, universal_only=False)
    test_pf = _precompute_split_pair_feats(uni, te_df, universal_only=False)

    val_pert_batches = uni.build_fixed_val_pert_batches(n_batches=None, batch_size=128, n_readouts=256)
    val_viab_batches = uni.build_fixed_val_viab_batches(n_batches=16, batch_size=256)
    val_combo_batches = uni.build_fixed_val_combo_batches(n_batches=10, batch_size=256)
    val_evo_batches = uni.build_fixed_val_evo_ko_batches(n_batches=12, batch_size=256)

    log_path = ckpt_dir / f"principia_{cfg.size}_scaling.jsonl"
    ckpt_path = ckpt_dir / f"principia_{cfg.size}_pretrained.pt"

    if args.skip_pretrain and ckpt_path.exists():
        _load_pretrained_backbone(model, ckpt_path, device)
        scaling_records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.exists() else []
    else:
        scaling_records = pretrain_world_model(
            model, uni, X_u_gpu, X_s_gpu, cell_bank,
            val_pert_batches, val_viab_batches, val_combo_batches, val_evo_batches,
            va_df, val_pf, device,
            max_minutes=args.pretrain_minutes,
            log_path=log_path,
            ckpt_path=ckpt_path,
            compile_model=use_compile,
            resume=args.resume_pretrain,
        )

    pretrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_vm = evaluate_world_model(
        model, X_u_gpu, X_s_gpu, cell_bank,
        val_pert_batches, val_viab_batches, val_combo_batches, val_evo_batches, uni, device,
    )
    zs_test = predict_zero_sl_bridge(model, uni, X_u_gpu, X_s_gpu, cell_bank, te_df, test_pf, device)
    zs_res = evaluate(zs_test, split="test", boot=50)
    final_obs = scaling_records[-1]["readouts_seen"] if scaling_records else 0
    print(
        f"[Principia-{cfg.size.upper()} Pretrained Zero-SL Test] "
        f"AUROC={zs_res['headline']['auroc']:.4f} MF={zs_res['headline']['mf_auroc']:.4f} "
        f"Human={zs_res['species']['human']['auroc']:.4f} | val_pert_nll={final_vm['val_pert_nll']:.4f} "
        f"val_evo_auc={final_vm['val_evo_auroc']:.4f} erank={final_vm['val_z_erank']:.1f} (obs={final_obs/1e9:.2f}B)",
        flush=True,
    )

    if args.eval_base:
        base_rep = evaluate_base_emergent(model, uni, X_u_gpu, X_s_gpu, cell_bank, device, te_df=te_df, te_pf=test_pf)
        base_out = ckpt_dir / f"principia_{cfg.size}_base_eval.json"
        base_out.write_text(json.dumps(base_rep, indent=2))
        print(f"\n=== Principia-{cfg.size.upper()} Base Emergent Capabilities (split==2 held-out, ZERO SL labels) ===")
        print(json.dumps(base_rep, indent=2), flush=True)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sl_bs = 384 if cfg.d_model <= 320 else 128
    summary_path = ckpt_dir / f"principia_{cfg.size}_scaling_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({
        "size": cfg.size,
        "params": int(n_params),
        "device": dev_name,
        "final_world_model": final_vm,
        "zero_sl_test": {"headline": zs_res["headline"], "human": zs_res["species"]["human"]},
        "trajectory": scaling_records,
    })

    # Track 1: SLB 1 Strict CV3
    if "cv3" in tracks:
        m_pre = _make_model(cfg, uni, device)
        m_pre.load_state_dict(pretrained_state)
        base_pools = _build_sl_pools(uni, tr_df, universal_only=False, rng=np.random.default_rng(0))
        _precompute_pools_repr(m_pre, uni, X_u_gpu, X_s_gpu, cell_bank, base_pools, device, universal_only=False)
        del m_pre
        if device.type == "cuda":
            torch.cuda.empty_cache()

        te_sp_arr = np.asarray(te_df["species"].to_list())
        hm_te = te_sp_arr == "human"
        te_h_sub = te_df.filter(pl.col("species") == "human")
        test_pf_c0 = dict(test_pf)
        if te_h_sub.height > 0:
            test_pf_c0["human"] = uni.extract_pair_features(
                "human", te_h_sub["gene_a"].to_list(), te_h_sub["gene_b"].to_list(), universal_only=False, contexts=None
            )

        cv3_preds = []
        for seed in range(args.seeds):
            print(f"\n--- Principia-{cfg.size.upper()} CV3 Seed {seed} ---", flush=True)
            torch.manual_seed(seed)
            m = _make_model(cfg, uni, device)
            m.load_state_dict(pretrained_state)
            seed_pools = {sp: dict(p) for sp, p in base_pools.items()}
            _, seed_pools = finetune_sl(
                m, uni, X_u_gpu, X_s_gpu, cell_bank, tr_df, va_df, val_pf, device,
                steps=args.sl_steps, stage2_steps=360, batch_size=sl_bs,
                universal_only=False, compile_model=use_compile, seed=seed, pools_in=seed_pools,
            )
            grpo_rl_posttrain(
                m, uni, X_u_gpu, X_s_gpu, cell_bank, seed_pools, va_df, val_pf, device,
                steps=args.rl_steps, universal_only=False, seed=seed,
            )
            if seed == 0:
                asym = verify_symmetry(m, uni, X_u_gpu, X_s_gpu, cell_bank, te_df, device, universal_only=False)
                print(f"  [CV3 Symmetry] max |s(A,B)-s(B,A)| = {asym:.2e}", flush=True)
                assert asym < 1e-3, f"Symmetry violation: {asym}"
                torch.save(m.state_dict(), ckpt_dir / f"principia_{cfg.size}_cv3.pt")
            p_cell = _norm_by_sp(
                predict_sl_df(m, uni, X_u_gpu, X_s_gpu, cell_bank, te_df, test_pf, device, universal_only=False),
                te_sp_arr,
            )
            if hm_te.any():
                p_c0_h = predict_sl_df(
                    m, uni, X_u_gpu, X_s_gpu, cell_bank, te_h_sub, {"human": test_pf_c0["human"]},
                    device, universal_only=False, force_pan_c0=True,
                )
                p_c0_h = (p_c0_h - p_c0_h.mean()) / max(float(p_c0_h.std()), 1e-6)
                p_cell[hm_te] = 0.72 * p_cell[hm_te] + 0.28 * p_c0_h
            cv3_preds.append(p_cell)
            del m, seed_pools
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del base_pools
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
                f"Cell-state x0(c) + evolutionary/tumor double-KO ({uni.meta.get('tot_evo_ko_train', 0):,d} pairs) + "
                f"mutant phenotypes + lossless full-res FMs + LP-FT Species-FiLM + Screen-GRPO | "
                f"Pretrained on {final_obs/1e9:.1f}B readouts | val_pert_nll={final_vm['val_pert_nll']:.4f}, "
                f"val_evo_auc={final_vm['val_evo_auroc']:.3f}, erank={final_vm['val_z_erank']:.1f}"
            ),
            track="cv3",
        )
        hl = cv3_res["headline"]
        print(
            f"\n=== Principia-{cfg.size.upper()} CV3 TEST ===\n"
            f"HEADLINE  AUROC={hl['auroc']:.4f}  MF={hl['mf_auroc']:.4f}  NonPara={hl['nonpara_auroc']:.4f}  "
            f"AUPRC={hl['auprc']:.4f}  Lift@1%={hl['lift_1pct']:.2f}x  Spearman={hl['spearman']:.4f}",
            flush=True,
        )
        for sp, d in cv3_res["species"].items():
            print(f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF={d['mf_auroc']:.4f}  NonPara={d['nonpara_auroc']:.4f}  Lift@1%={d['lift_1pct']:.2f}x", flush=True)
        summary["cv3_test"] = cv3_res["headline"]

    # Track 2: Cross-Species Zero-Shot Human
    if "xspecies" in tracks:
        print(f"\n=== Principia-{cfg.size.upper()} Cross-Species Zero-Shot Human (Frozen Backbone) ===", flush=True)
        x_tr_clean = tr_df.filter(pl.col("species") != "human")
        x_va_clean = va_df.filter(pl.col("species") != "human")
        x_va_pf = _precompute_split_pair_feats(uni, x_va_clean, universal_only=True)
        x_te_pf = _precompute_split_pair_feats(uni, xte_df, universal_only=True)

        mx_pre = _make_model(cfg, uni, device)
        mx_pre.load_state_dict(pretrained_state)
        x_pools = _build_sl_pools(uni, x_tr_clean, universal_only=True, rng=np.random.default_rng(100))
        _precompute_pools_repr(mx_pre, uni, X_u_gpu, X_s_gpu, cell_bank, x_pools, device, universal_only=True)
        del mx_pre
        if device.type == "cuda":
            torch.cuda.empty_cache()

        xs_preds = []
        for seed in range(args.seeds):
            torch.manual_seed(100 + seed)
            mx = _make_model(cfg, uni, device)
            mx.load_state_dict(pretrained_state)
            seed_xp = {sp: dict(p) for sp, p in x_pools.items()}
            finetune_sl(
                mx, uni, X_u_gpu, X_s_gpu, cell_bank, x_tr_clean, x_va_clean, x_va_pf, device,
                steps=700, stage2_steps=0, batch_size=384, universal_only=True,
                compile_model=use_compile, seed=100 + seed, pools_in=seed_xp,
            )
            grpo_rl_posttrain(
                mx, uni, X_u_gpu, X_s_gpu, cell_bank, seed_xp, x_va_clean, x_va_pf, device,
                steps=args.rl_steps, universal_only=True, seed=100 + seed,
            )
            if seed == 0:
                asym = verify_symmetry(mx, uni, X_u_gpu, X_s_gpu, cell_bank, xte_df, device, universal_only=True)
                print(f"  [XSpecies Symmetry] max |s(A,B)-s(B,A)| = {asym:.2e}", flush=True)
                assert asym < 1e-3, f"Symmetry violation: {asym}"
            p_x = predict_sl_df(mx, uni, X_u_gpu, X_s_gpu, cell_bank, xte_df, x_te_pf, device, universal_only=True)
            xs_preds.append((p_x - p_x.mean()) / max(float(p_x.std()), 1e-6))
            del mx, seed_xp
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del x_pools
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
                f"Zero human SL pairs | Frozen {n_params:,d}-param world model ({final_obs/1e9:.1f}B readouts, "
                f"evo_auc={final_vm['val_evo_auroc']:.3f}, erank={final_vm['val_z_erank']:.1f}) | "
                f"Species-agnostic ResDCN head over 36d frozen non-SL dynamics + 74 cross-species aligned non-SL features "
                f"+ pure-neural zero-SL biophysics anchor + Screen-GRPO"
            ),
            track="xspecies",
        )
        xhl = xs_res["headline"]
        print(
            f"\n=== Principia-{cfg.size.upper()} X-SPECIES ZERO-SHOT HUMAN TEST ===\n"
            f"HUMAN ZERO-SHOT  AUROC={xhl['auroc']:.4f}  MF={xhl['mf_auroc']:.4f}  NonPara={xhl['nonpara_auroc']:.4f}  "
            f"AUPRC={xhl['auprc']:.4f}  Lift@1%={xhl['lift_1pct']:.2f}x  Spearman={xhl['spearman']:.4f}",
            flush=True,
        )
        summary["xspecies_test"] = xs_res["headline"]

    # Track 3: 3-Fold Leave-One-Ancestry-Out
    if "loao" in tracks:
        build_loao_splits(force=False)
        fold_results: dict[str, Any] = {}
        max_asym = 0.0
        for fold_idx, (held_out, tr_sp, va_sp, te_sp) in enumerate(LOAO_FOLDS):
            low_data = held_out == "EUR"
            n_s1 = 250
            n_s2 = 100
            bb_lr_lo = cfg.sl_backbone_lr * (0.5 if low_data else 0.7)
            sp_wd_lo = 0.25
            base_seed = 200 + fold_idx * 100
            print(f"\n=== Principia-{cfg.size.upper()} LOAO Fold (hold out {held_out}): {tr_sp} -> {te_sp} ===", flush=True)
            l_tr = load_split(tr_sp)
            l_va = load_split(va_sp)
            l_te = load_split(te_sp)
            l_va_pf = _precompute_split_pair_feats(uni, l_va, universal_only=False)
            l_te_pf = _precompute_split_pair_feats(uni, l_te, universal_only=False)
            l_te_pf_c0 = {
                "human": uni.extract_pair_features(
                    "human", l_te["gene_a"].to_list(), l_te["gene_b"].to_list(), universal_only=False, contexts=None
                )
            }

            ml_pre = _make_model(cfg, uni, device)
            ml_pre.load_state_dict(pretrained_state)
            l_pools = _build_sl_pools(uni, l_tr, universal_only=False, rng=np.random.default_rng(base_seed))
            _precompute_pools_repr(ml_pre, uni, X_u_gpu, X_s_gpu, cell_bank, l_pools, device, universal_only=False)
            del ml_pre
            if device.type == "cuda":
                torch.cuda.empty_cache()

            l_preds = []
            for seed in range(args.seeds):
                torch.manual_seed(base_seed + seed)
                ml = _make_model(cfg, uni, device)
                ml.load_state_dict(pretrained_state)
                seed_lp = {sp: dict(p) for sp, p in l_pools.items()}
                _, seed_lp = finetune_sl(
                    ml, uni, X_u_gpu, X_s_gpu, cell_bank, l_tr, l_va, l_va_pf, device,
                    steps=n_s1, stage2_steps=n_s2, batch_size=sl_bs, universal_only=False,
                    compile_model=use_compile, seed=base_seed + seed, val_split_name=va_sp,
                    bb_lr_override=bb_lr_lo, sp_wd_override=sp_wd_lo, pools_in=seed_lp,
                )
                grpo_rl_posttrain(
                    ml, uni, X_u_gpu, X_s_gpu, cell_bank, seed_lp, l_va, l_va_pf, device,
                    steps=max(60, args.rl_steps // 2), universal_only=False, seed=base_seed + seed,
                    val_split_name=va_sp,
                )
                if seed == 0:
                    asym_l = verify_symmetry(ml, uni, X_u_gpu, X_s_gpu, cell_bank, l_te, device, universal_only=False)
                    max_asym = max(max_asym, asym_l)
                    print(f"  [LOAO-{held_out} Symmetry] max |s(A,B)-s(B,A)| = {asym_l:.2e}", flush=True)
                    assert asym_l < 1e-3, f"Symmetry violation: {asym_l}"
                p_cell = predict_sl_df(ml, uni, X_u_gpu, X_s_gpu, cell_bank, l_te, l_te_pf, device, universal_only=False)
                p_cell = (p_cell - p_cell.mean()) / max(float(p_cell.std()), 1e-6)
                p_c0 = predict_sl_df(
                    ml, uni, X_u_gpu, X_s_gpu, cell_bank, l_te, l_te_pf_c0,
                    device, universal_only=False, force_pan_c0=True,
                )
                p_c0 = (p_c0 - p_c0.mean()) / max(float(p_c0.std()), 1e-6)
                l_preds.append(0.75 * p_cell + 0.25 * p_c0)
                del ml, seed_lp
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del l_pools
            l_pred = np.mean(l_preds, axis=0)
            assert np.isfinite(l_pred).all() and l_pred.std() > 1e-6
            fold_res = evaluate_loao_fold(l_pred, split=te_sp)
            fold_results[held_out] = fold_res
            a_d = fold_res["ancestries"][held_out]
            print(
                f"  [LOAO Held-out {held_out}] AUROC={a_d['auroc']:.4f} MF={a_d['mf_auroc']:.4f} "
                f"Lift@1%={a_d['lift_1pct']:.2f}x Spearman={a_d['spearman']:.4f}",
                flush=True,
            )

        loao_res = combine_loao_folds(fold_results)
        loao_res["symmetry_max_diff"] = float(max_asym)
        save_result(
            f"principia_{cfg.size}",
            loao_res,
            family="Principia World Model",
            year="2026",
            paper=f"Principia-{cfg.size.upper()} ({n_params/1e6:.1f}M params, ours)",
            notes="3-fold CV3 x Ancestry-Disjoint LOAO (hold out AFR, EAS, EUR in turn).",
            track="loao",
        )
        lhl = loao_res["headline"]
        ancs_str = " | ".join(
            f"{a}={d['auroc']:.4f}(MF={d['mf_auroc']:.4f})"
            for a, d in sorted(loao_res["ancestries"].items())
        )
        print(
            f"\n=== Principia-{cfg.size.upper()} 3-FOLD LOAO ===\n"
            f"  MACRO  AUROC={lhl['auroc']:.4f}  MF={lhl['mf_auroc']:.4f}  "
            f"Lift@1%={lhl['lift_1pct']:.2f}x  Spearman={lhl['spearman']:.4f} | {ancs_str}",
            flush=True,
        )
        summary["loao_test"] = {"headline": lhl, "ancestries": loao_res["ancestries"]}

    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
