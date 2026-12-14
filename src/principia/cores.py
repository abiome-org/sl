"""Weight-tied Mori-Zwanzig latent dynamics core and exact intervention finite differences."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn

from .config import PrincipiaConfig
from .kernel import (
    fused_mz_memory,
    fused_rms,
    fused_rmsnorm_film,
    fused_swiglu,
    supports_core_kernels,
)

MEMORY_SPAN = 3


class CoreOutput(NamedTuple):
    Z_final: Tensor
    phi_final: Tensor
    phi_traj: Tensor | None
    residual_traj: Tensor
    extra_reg: Tensor
    Z_traj: Tensor | None


def _acc(x: Tensor) -> Tensor:
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


class SlotAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.heads = n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, z: Tensor) -> Tensor:
        q, k, v = self.qkv(z).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind()
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(z))


def _slot_norm(norm: nn.RMSNorm, z: Tensor) -> Tensor:
    if supports_core_kernels(z) and z.dtype in (torch.float32, torch.bfloat16) and norm.weight.dtype == torch.float32:
        return fused_rms(z, norm.weight)
    return norm(z).to(z.dtype)


def _swiglu(packed: Tensor) -> Tensor:
    if supports_core_kernels(packed) and packed.dtype in (torch.float32, torch.bfloat16):
        return fused_swiglu(packed)
    gate, value = packed.chunk(2, dim=-1)
    return F.silu(gate) * value


def _slot_feedforward(block: SlotBlock, z: Tensor) -> Tensor:
    normalized = _slot_norm(block.norm_ff, z)

    def project(rows: Tensor) -> Tensor:
        return block.ff_out(_swiglu(block.ff_in(rows)))

    # Tile large double rollouts so packed SwiGLU gates stay bounded in VRAM.
    packed_row_bytes = block.ff_in.out_features * normalized.element_size()
    tile_rows = max(1, (128 << 20) // packed_row_bytes)
    if not z.is_cuda or normalized.numel() // z.shape[-1] <= tile_rows:
        return project(normalized)
    flat = normalized.reshape(-1, z.shape[-1])
    return torch.cat([project(rows) for rows in flat.split(tile_rows)]).view_as(z)


class SlotBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, *, ff_mult: int = 3, res_scale: float = 0.5):
        super().__init__()
        self.attn = SlotAttention(d, n_heads)
        self.norm_attn = nn.RMSNorm(d)
        self.norm_ff = nn.RMSNorm(d)
        self.film = nn.Linear(d, 2 * d)
        hidden = ff_mult * d
        self.ff_in = nn.Linear(d, 2 * hidden, bias=False)
        self.ff_out = nn.Linear(hidden, d, bias=False)
        self.res_scale = res_scale
        with torch.no_grad():
            self.attn.out.weight.mul_(res_scale)
            self.ff_out.weight.mul_(res_scale)

    def conditioned_step(self, z: Tensor, film: Tensor) -> Tensor:
        if (supports_core_kernels(z) and z.dtype in (torch.float32, torch.bfloat16) and film.dtype == z.dtype
                and self.norm_attn.weight.dtype == torch.float32):
            conditioned = fused_rmsnorm_film(z, self.norm_attn.weight, film)
        else:
            scale, shift = film.unsqueeze(-2).chunk(2, dim=-1)
            conditioned = self.norm_attn(z).to(z.dtype) * (1 + scale.tanh()) + shift
        z = z + self.res_scale * self.attn(conditioned)
        return z + self.res_scale * _slot_feedforward(self, z)


def relative_residual(z: Tensor, old: Tensor) -> Tensor:
    z, old = _acc(z), _acc(old)
    return (z - old).flatten(1).norm(dim=-1) / z.flatten(1).norm(dim=-1).clamp_min(1e-8)


class MoriZwanzigCore(nn.Module):
    """Weight-tied Mori-Zwanzig recurrent core with cell-conditioned quadratic survival potential."""

    def __init__(self, cfg: PrincipiaConfig):
        super().__init__()
        d = cfg.d_model
        r = max(1, d // 2)
        self.grad_checkpoint = cfg.grad_checkpoint
        res_scale = 1.0 / math.sqrt(2.0 * cfg.core_layers)
        self.blocks = nn.ModuleList([
            SlotBlock(d, cfg.n_heads, ff_mult=cfg.ff_mult, res_scale=res_scale)
            for _ in range(cfg.core_layers)
        ])
        self.norm = nn.RMSNorm(d)
        self.survival = nn.Linear(d, 1, bias=False)
        self.memory = nn.Linear(d, d, bias=False)
        self.memory_decay = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("lag", torch.arange(1, MEMORY_SPAN + 1, dtype=torch.float32), persistent=False)
        self.quad_sl = nn.Linear(d, r, bias=False)
        self.quad_buf = nn.Linear(d, r, bias=False)
        self.pool_sl = nn.Linear(d, r, bias=False)
        self.pool_buf = nn.Linear(d, r, bias=False)
        self.ctx_gate = nn.Linear(d, 1)
        with torch.no_grad():
            self.memory.weight.mul_(0.5)
            nn.init.normal_(self.quad_sl.weight, std=1.0 / math.sqrt(d))
            nn.init.normal_(self.quad_buf.weight, std=0.5 / math.sqrt(d))
            nn.init.normal_(self.pool_sl.weight, std=1.0 / math.sqrt(d))
            nn.init.normal_(self.pool_buf.weight, std=0.5 / math.sqrt(d))
            nn.init.zeros_(self.ctx_gate.weight)
            nn.init.constant_(self.ctx_gate.bias, 0.54132485)  # softplus(bias) = 1.0

    def prepare(self, u: Tensor, mask: Tensor | None = None) -> tuple[Tensor, ...]:
        if u.ndim == 2:
            u = u[:, None]
        if mask is not None:
            u = u * mask[..., None]
        summed = u.sum(dim=1)
        return tuple(block.film(summed) for block in self.blocks)

    def step(self, z: Tensor, z0: Tensor, prepared: tuple[Tensor, ...], history: tuple[Tensor, ...]) -> Tensor:
        h = z
        for block, film in zip(self.blocks, prepared):
            h = block.conditioned_step(h, film)
        alpha = (-F.softplus(self.memory_decay) * self.lag).softmax(dim=0)
        beta = z.new_zeros(1)
        if (supports_core_kernels(z) and h.dtype == z.dtype and z.dtype in (torch.float32, torch.bfloat16)
                and self.norm.weight.dtype == torch.float32 and history[0].dtype == z.dtype
                and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == z.dtype)):
            return fused_mz_memory(h, z0, z, history, alpha, beta, self.memory, self.norm)
        past = (alpha.view(-1, 1, 1, 1).to(z.dtype) * (torch.stack(history) - z)).sum(dim=0)
        return self.norm(h + 0.25 * self.memory(past)).to(z.dtype)

    def scalar(self, z: Tensor, z0: Tensor) -> Tensor:
        # Compute potential in FP32 so second differences preserve small epistasis signals.
        with torch.autocast(device_type=z.device.type, enabled=False):
            zf = _acc(z)
            z0f = _acc(z0)
            dz = zf - z0f
            dz_mean = dz.mean(dim=-2)
            lin = F.linear(zf.mean(dim=-2), _acc(self.survival.weight)).squeeze(-1)
            slot_w = F.softplus(F.linear(z0f, _acc(self.ctx_gate.weight), _acc(self.ctx_gate.bias)).squeeze(-1))
            p_sl = F.linear(dz, _acc(self.quad_sl.weight)).square().mean(dim=-1)
            p_buf = F.linear(dz, _acc(self.quad_buf.weight)).square().mean(dim=-1)
            slot_energy = 0.5 * (slot_w * (p_buf - p_sl)).mean(dim=-1)
            q_sl = F.linear(dz_mean, _acc(self.pool_sl.weight)).square().mean(dim=-1)
            q_buf = F.linear(dz_mean, _acc(self.pool_buf.weight)).square().mean(dim=-1)
            pool_energy = 0.5 * (q_buf - q_sl)
            return lin + slot_energy + pool_energy

    def _rollout_batch(
        self, Z_0: Tensor, u_S: Tensor, k_steps: int, k_grad: int, return_trajectory: bool = False,
        *, mask: Tensor | None = None,
    ) -> CoreOutput:
        k_grad = min(k_grad, k_steps)
        z = Z_0
        memory = (z,) * MEMORY_SPAN
        potentials, states, residuals = [], [], []
        detached = k_steps - k_grad
        prepared = self.prepare(u_S, mask)
        for k in range(k_steps):
            with torch.no_grad() if k < detached else nullcontext():
                new = self.step(z, Z_0, prepared, memory)
                residuals.append(relative_residual(new.detach(), z.detach()))
                if return_trajectory or k == k_steps - 1:
                    phi = self.scalar(new, Z_0)
                if return_trajectory:
                    states.append(new)
                    potentials.append(phi)
                memory = (z, *memory[:-1])
                if k < detached:
                    memory = tuple(past.detach() for past in memory)
                z = new
        return CoreOutput(z, phi, torch.stack(potentials) if return_trajectory else None,
                          torch.stack(residuals), _acc(z).new_zeros(()),
                          torch.stack(states) if return_trajectory else None)

    def rollout(
        self, Z_0: Tensor, u_S: Tensor, k_steps: int, k_grad: int, return_trajectory: bool = False,
        *, mask: Tensor | None = None,
    ) -> CoreOutput:
        if k_steps < 1 or k_grad < 0:
            raise ValueError("Expected positive k_steps and non-negative k_grad")
        if u_S.ndim not in (2, 3) or len(u_S) != len(Z_0) or u_S.shape[-1] != Z_0.shape[-1]:
            raise ValueError("Perturbations must have shape (B, d) or (B, M, d)")
        if mask is not None and (mask.dtype != torch.bool or mask.shape != (len(u_S), 1 if u_S.ndim == 2 else u_S.size(1))):
            raise ValueError("Expected a boolean perturbation mask of shape (B, M)")

        checkpoint = self.grad_checkpoint and torch.is_grad_enabled() and k_grad > 0

        def run(z: Tensor, u: Tensor, active: Tensor | None) -> CoreOutput:
            if checkpoint:
                return grad_checkpoint_fn(self._rollout_batch, z, u, k_steps, k_grad, return_trajectory,
                                          mask=active, use_reentrant=False, preserve_rng_state=False)
            return self._rollout_batch(z, u, k_steps, k_grad, return_trajectory, mask=active)

        elements = 8 << 20
        if checkpoint:
            blocks = min(k_steps, k_grad) * len(self.blocks)
            elements = min(elements, (640 << 20) // (blocks * Z_0.element_size()))
        limit = elements // (Z_0.shape[-2] * Z_0.shape[-1])
        chunk_rows = 1 << (max(1, limit).bit_length() - 1)
        if len(Z_0) <= chunk_rows or (not Z_0.is_cuda and not checkpoint):
            return run(Z_0, u_S, mask)

        chunks = []
        for i in range(0, len(Z_0), chunk_rows):
            part = slice(i, i + chunk_rows)
            chunks.append(run(Z_0[part], u_S[part], None if mask is None else mask[part]))
        return CoreOutput(
            torch.cat([c.Z_final for c in chunks]),
            torch.cat([c.phi_final for c in chunks]),
            torch.cat([c.phi_traj for c in chunks], dim=1) if return_trajectory else None,
            torch.cat([c.residual_traj for c in chunks], dim=1),
            sum(len(c.Z_final) * c.extra_reg for c in chunks) / len(Z_0),
            torch.cat([c.Z_traj for c in chunks], dim=1) if return_trajectory else None,
        )

    def forward(self, Z_0: Tensor, u_S: Tensor, k_steps: int, k_grad: int,
                return_trajectory: bool = False, *, mask: Tensor | None = None) -> CoreOutput:
        return self.rollout(Z_0, u_S, k_steps, k_grad, return_trajectory, mask=mask)


def epistasis(double: Tensor, single_a: Tensor, single_b: Tensor, basal: Tensor) -> Tensor:
    return (double + basal) - (single_a + single_b)


class TileOutput(NamedTuple):
    delta_phi: Tensor
    delta2_phi: Tensor
    basal: CoreOutput
    singles: CoreOutput
    doubles: CoreOutput


class SinglesOutput(NamedTuple):
    """Basal and single-gene rollouts with per-gene scalar and slot impacts."""
    delta_phi: Tensor
    delta_z: Tensor
    basal: CoreOutput
    singles: CoreOutput


def basal_set(z: Tensor) -> tuple[Tensor, Tensor]:
    return z.new_zeros(len(z), 2, z.size(-1)), torch.zeros(len(z), 2, dtype=torch.bool, device=z.device)


def single_set(u: Tensor, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
    if valid is None:
        valid = torch.ones(len(u), dtype=torch.bool, device=u.device)
    return pair_set(u, torch.zeros_like(u), torch.zeros_like(valid), valid)


def pair_set(a: Tensor, b: Tensor, distinct: Tensor, valid_a: Tensor | None = None) -> tuple[Tensor, Tensor]:
    if valid_a is None:
        valid_a = torch.ones_like(distinct)
    return torch.stack((a, b), dim=1), torch.stack((valid_a, distinct), dim=1)


def rollout_groups(core: MoriZwanzigCore, states, sets, k_steps: int, k_grad: int, return_trajectory: bool = False):
    if not states[0].is_cuda:
        return tuple(core(z, u, k_steps, k_grad, return_trajectory, mask=mask)
                     for z, (u, mask) in zip(states, sets, strict=True))
    sizes = [len(z) for z in states]
    operators, masks = zip(*sets)
    out = core(torch.cat(states), torch.cat(operators), k_steps, k_grad, return_trajectory, mask=torch.cat(masks))
    fields = (out.Z_final.split(sizes), out.phi_final.split(sizes),
              out.phi_traj.split(sizes, 1) if return_trajectory else [None] * len(sizes),
              out.residual_traj.split(sizes, 1), [out.extra_reg] * len(sizes),
              out.Z_traj.split(sizes, 1) if return_trajectory else [None] * len(sizes))
    return tuple(CoreOutput(*group) for group in zip(*fields))


def rollout_slot_impacts(
    core: MoriZwanzigCore, z0: Tensor, u: Tensor, k_steps: int, k_grad: int,
) -> SinglesOutput:
    n, genes, _ = u.shape
    basal, singles = rollout_groups(core, (z0, z0.repeat_interleave(genes, dim=0)),
                                    (basal_set(z0), single_set(u.flatten(0, 1))), k_steps, k_grad)
    delta_z = singles.Z_final.reshape(n, genes, *basal.Z_final.shape[-2:]) - basal.Z_final[:, None]
    return SinglesOutput(singles.phi_final.reshape(n, genes) - basal.phi_final[:, None],
                         delta_z, basal, singles)


def rollout_tile_epistasis(
    core: MoriZwanzigCore, z0: Tensor, u: Tensor, pair_i: Tensor, pair_j: Tensor,
    k_steps: int, k_grad: int, *, tile_idx: Tensor | None = None,
    return_trajectory: bool = False,
) -> TileOutput:
    n, genes, _ = u.shape
    if tile_idx is None:
        double_ops = pair_set(u[:, pair_i].flatten(0, 1), u[:, pair_j].flatten(0, 1), (pair_i != pair_j).repeat(n))
        double_z0 = z0.repeat_interleave(pair_i.numel(), dim=0)
    else:
        double_ops = pair_set(u[tile_idx, pair_i], u[tile_idx, pair_j], pair_i != pair_j)
        double_z0 = z0[tile_idx]
    basal, singles, doubles = rollout_groups(
        core, (z0, z0.repeat_interleave(genes, dim=0), double_z0),
        (basal_set(z0), single_set(u.flatten(0, 1)), double_ops), k_steps, k_grad, return_trajectory,
    )
    phi_s = singles.phi_final.reshape(n, genes)
    if tile_idx is None:
        sa, sb, basal_for_pair = phi_s[:, pair_i], phi_s[:, pair_j], basal.phi_final[:, None]
    else:
        sa, sb, basal_for_pair = phi_s[tile_idx, pair_i], phi_s[tile_idx, pair_j], basal.phi_final[tile_idx]
    delta2 = epistasis(doubles.phi_final.reshape_as(sa), sa, sb, basal_for_pair)
    return TileOutput(phi_s - basal.phi_final[:, None], torch.where(pair_i != pair_j, delta2, 0),
                      basal, singles, doubles)
