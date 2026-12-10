"""Weight-tied latent inference cores and exact intervention finite differences."""

from __future__ import annotations

from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PrincipiaV2Config


class CoreOutput(NamedTuple):
    Z_final: Tensor
    phi_final: Tensor
    phi_traj: Tensor | None
    residual_traj: Tensor
    extra_reg: Tensor
    Z_traj: Tensor | None


def _acc(x: Tensor) -> Tensor:
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


class AnalyticalFreeEnergy(nn.Module):
    """Intrinsic cell potential plus a linear external intervention field."""

    def __init__(self, d_model: int, n_heads: int, n_keys: int = 8, gamma: float = 1.0):
        super().__init__()
        self.heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_keys = n_keys
        self.gamma = gamma
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.keys = nn.Parameter(torch.randn(n_heads, n_keys, self.head_dim) * 0.25)
        self.external = nn.Linear(d_model, d_model, bias=False)
        self.hidden = nn.Linear(d_model, d_model)
        self.log_homeo = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.hidden.weight.mul_(0.25)
            self.external.weight.mul_(0.5)

    def prepare(self, u: Tensor) -> Tensor:
        return self.external(u).unsqueeze(-2)

    def homeostatic_strength(self) -> Tensor:
        return self.log_homeo.clamp(-4, 2).exp()

    def evaluate(
        self, z: Tensor, field: Tensor | None, z0: Tensor, *, value: bool, force: bool,
    ) -> tuple[Tensor | None, Tensor | None]:
        homeo = self.homeostatic_strength()
        dz = _acc(z) - _acc(z0)
        q = self.query(z).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        keys = self.keys.to(q.dtype).unsqueeze(0).expand(q.shape[0], -1, -1, -1)
        hidden = self.hidden(z)
        normalizer = z.shape[-2] * z.shape[-1]
        energy = neg_grad = None
        if value:
            logits = _acc((q * self.gamma) @ keys.transpose(-1, -2))
            energy = (
                0.5 * homeo * dz.square().sum((-1, -2))
                - logits.logsumexp(dim=-1).sum((-1, -2)) / self.gamma
                - F.softplus(_acc(hidden)).sum((-1, -2))
            )
            if field is not None:
                energy = energy + (_acc(z) * _acc(field)).sum((-1, -2))
            energy = energy / normalizer
        if force:
            weighted = F.scaled_dot_product_attention(q, keys, keys, scale=self.gamma)
            weighted = weighted.transpose(1, 2).reshape_as(z)
            hopfield = F.linear(weighted, self.query.weight.T)
            mlp = F.linear(hidden.sigmoid(), self.hidden.weight.T)
            neg_grad = -homeo * dz + hopfield + mlp
            if field is not None:
                neg_grad = neg_grad - field
            neg_grad = neg_grad / normalizer
        return energy, neg_grad

    def forward(self, z: Tensor, u: Tensor, z0: Tensor) -> tuple[Tensor, Tensor]:
        return self.evaluate(z, self.prepare(u), z0, value=True, force=True)


def orthogonal_drift(drift: Tensor, force: Tensor) -> Tensor:
    r, g = _acc(drift), _acc(force)
    sq = g.square().sum((-1, -2), keepdim=True)
    parallel = (r * g).sum((-1, -2), keepdim=True) / sq.clamp_min(1e-20)
    return r - parallel * g


class SlotAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.heads = n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, z: Tensor) -> Tensor:
        q, k, v = self.qkv(z).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind()
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(z))


class SlotBlock(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.attn = SlotAttention(d, n_heads)
        self.norm_attn = nn.RMSNorm(d)
        self.norm_ff = nn.RMSNorm(d)
        self.film = nn.Linear(d, 2 * d)
        self.ff_in = nn.Linear(d, 4 * d, bias=False)
        self.ff_out = nn.Linear(2 * d, d, bias=False)

    def forward(self, z: Tensor, u: Tensor) -> Tensor:
        scale, shift = self.film(u).unsqueeze(-2).chunk(2, dim=-1)
        conditioned = self.norm_attn(z).to(z.dtype) * (1 + scale.tanh()) + shift
        z = z + 0.5 * self.attn(conditioned)
        gate, value = self.ff_in(self.norm_ff(z).to(z.dtype)).chunk(2, dim=-1)
        return z + 0.5 * self.ff_out(F.silu(gate) * value)


def relative_residual(z: Tensor, old: Tensor) -> Tensor:
    z, old = _acc(z), _acc(old)
    return (z - old).flatten(1).norm(dim=-1) / z.flatten(1).norm(dim=-1).clamp_min(1e-8)


class LatentCore(nn.Module):
    # Cores that read a fixed-span ring of past states set this; rollout sizes the ring once.
    uses_memory: bool = False

    def prepare(self, u: Tensor) -> Tensor:
        return u

    def step(self, z: Tensor, z0: Tensor, prepared: Tensor, history: Tensor | tuple[Tensor, ...],
             k: int, n: int) -> Tensor:
        raise NotImplementedError

    def scalar(self, z: Tensor, z0: Tensor, prepared: Tensor, k: int, n: int) -> Tensor:
        raise NotImplementedError

    def regularizer(self, z: Tensor, old: Tensor) -> Tensor:
        return _acc(z).new_zeros(())

    def rollout(
        self, Z_0: Tensor, u_S: Tensor, k_steps: int, k_grad: int, return_trajectory: bool = False,
        *, initial: Tensor | None = None,
    ) -> CoreOutput:
        if k_steps < 1 or not 0 <= k_grad <= k_steps:
            raise ValueError("Expected positive k_steps and 0 <= k_grad <= k_steps")
        z = Z_0 if initial is None else initial
        # MoriZwanzig reads a fixed-span ring of past states instead of a variable-length
        # tuple, so the compiled step keeps one graph instead of guarding on the buffer length.
        memory = z.unsqueeze(0).expand(MEMORY_SPAN, *z.shape) if self.uses_memory else None
        potentials, states, residuals, regs = [], [], [], []
        detached = k_steps - k_grad
        prepared = self.prepare(u_S)
        if isinstance(self, RGFlowCore):
            depth = torch.arange(k_steps, device=z.device, dtype=torch.float32)
            total = depth.new_tensor(k_steps)
        else:
            depth = (None,) * k_steps
            total = None
        for k in range(k_steps):
            with torch.no_grad() if k < detached else nullcontext():
                new = self.step(z, Z_0, prepared, memory if memory is not None else (), depth[k], total)
                residuals.append(relative_residual(new.detach(), z.detach()))
                if k >= detached and self.training:
                    regs.append(self.regularizer(new, z))
                if return_trajectory or k == k_steps - 1:
                    phi = self.scalar(new, Z_0, prepared, k + 1, k_steps)
                if return_trajectory:
                    states.append(new)
                    potentials.append(phi)
                if memory is not None:
                    memory = torch.cat((z.unsqueeze(0), memory[:-1]))
                z = new
        reg = torch.stack(regs).mean() if regs else _acc(z).new_zeros(())
        return CoreOutput(z, phi, torch.stack(potentials) if return_trajectory else None,
                          torch.stack(residuals), reg, torch.stack(states) if return_trajectory else None)

    def forward(self, Z_0: Tensor, u_S: Tensor, k_steps: int, k_grad: int,
                return_trajectory: bool = False, *, initial: Tensor | None = None) -> CoreOutput:
        return self.rollout(Z_0, u_S, k_steps, k_grad, return_trajectory, initial=initial)


class FreeEnergyCore(LatentCore):
    def __init__(self, cfg: PrincipiaV2Config, *, active: bool, learned_scalar: bool = False):
        super().__init__()
        d = cfg.d_model
        self.energy = AnalyticalFreeEnergy(d, cfg.n_heads)
        self.active = active
        # A learned survival readout keeps the physical dynamics while freeing the training
        # signal from the quadratic homeostatic term, whose -energy readout inverted Human
        # Polarity in every Wave 5B.1 core that scored phi as a raw potential.
        self.learned_scalar = learned_scalar
        if learned_scalar:
            self.survival = nn.Linear(d, 1, bias=False)
        if active:
            self.drift = SlotAttention(d, cfg.n_heads)
            self.drift_clamp = nn.Linear(d, d, bias=False)
            self.norm = nn.RMSNorm(d)
            self.log_active = nn.Parameter(torch.tensor(-1.0))
        self.log_step = nn.Parameter(torch.tensor(-1.8))

    def prepare(self, u: Tensor) -> tuple[Tensor, Tensor | None]:
        return self.energy.prepare(u), self.drift_clamp(u) if self.active else None

    def step(self, z, z0, prepared, history, k, n):
        field, clamp = prepared
        _, force = self.energy.evaluate(z, field, z0, value=False, force=True)
        # A fixed diagonal preconditioner cancels the mean-energy units in the solver.
        force = force * (z.shape[-2] * z.shape[-1])
        if self.active:
            drift = self.drift(self.norm(z).to(z.dtype) + clamp[:, None])
            force = force + self.log_active.sigmoid() * orthogonal_drift(drift, force)
        eta = self.log_step.sigmoid() / self.energy.homeostatic_strength().clamp_min(1)
        new = (z + eta * force).to(z.dtype)
        return self.norm(new).to(z.dtype) if self.active else new

    def scalar(self, z, z0, prepared, k, n):
        if self.learned_scalar:
            return _acc(self.survival(z.mean(dim=-2)).squeeze(-1))
        energy, _ = self.energy.evaluate(z, None, z0, value=True, force=False)
        return -energy


class HuginnCore(LatentCore):
    def __init__(self, cfg: PrincipiaV2Config):
        super().__init__()
        self.block = SlotBlock(cfg.d_model, cfg.n_heads)
        self.norm = nn.RMSNorm(cfg.d_model)
        self.survival = nn.Linear(cfg.d_model, 1, bias=False)

    def step(self, z, z0, prepared, history, k, n):
        return self.norm(self.block(z, prepared)).to(z.dtype)

    def scalar(self, z, z0, prepared, k, n):
        return _acc(self.survival(z.mean(dim=-2)).squeeze(-1))


MEMORY_SPAN = 3


class MoriZwanzigCore(HuginnCore):
    uses_memory = True

    def __init__(self, cfg: PrincipiaV2Config):
        super().__init__(cfg)
        self.memory = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.memory_decay = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("lag", torch.arange(1, MEMORY_SPAN + 1, dtype=torch.float32), persistent=False)

    def step(self, z, z0, prepared, history, k, n):
        # history: ring of the last MEMORY_SPAN pre-step states, most recent first; missing
        # entries repeat the pre-rollout state and cancel in past. Only the third rollout
        # step deviates from the variable-length history this replaces: there the lag
        # weights normalize over the full span, mildly damping the newest state.
        markov = self.block(z, prepared)
        alpha = (-F.softplus(self.memory_decay) * self.lag).softmax(dim=0)
        past = (alpha.reshape(-1, *([1] * z.dim())).to(z.dtype) * (history - z)).sum(dim=0)
        markov = markov + 0.25 * self.memory(past)
        return self.norm(markov).to(z.dtype)


class RoutedSlotBlock(nn.Module):
    """SlotBlock whose perturbation conditioning routes across slots: a learned per-slot
    affinity gate modulates the operator FiLM, beside an ungated residual FiLM so no slot
    is starved of conditioning at init. The gate reads only the summed operator, so pair
    rollouts stay exactly swap-symmetric."""

    def __init__(self, d: int, n_heads: int, n_slots: int):
        super().__init__()
        self.attn = SlotAttention(d, n_heads)
        self.norm_attn = nn.RMSNorm(d)
        self.norm_ff = nn.RMSNorm(d)
        self.film_route = nn.Linear(d, 2 * d)
        self.film_global = nn.Linear(d, 2 * d)
        self.q_route = nn.Linear(d, d, bias=False)
        self.k_route = nn.Linear(d, d, bias=False)
        self.slot_bias = nn.Parameter(torch.zeros(n_slots, 1))
        self.d_model = d
        self.ff_in = nn.Linear(d, 4 * d, bias=False)
        self.ff_out = nn.Linear(2 * d, d, bias=False)

    def forward(self, z: Tensor, u: Tensor) -> Tensor:
        zr = self.norm_attn(z).to(z.dtype)
        affinity = ((self.q_route(u).unsqueeze(-2) * self.k_route(zr)).sum(-1, keepdim=True)
                    / self.d_model ** 0.5 + self.slot_bias).to(z.dtype)
        gate = torch.sigmoid(affinity)
        r_scale, r_shift = self.film_route(u).unsqueeze(-2).chunk(2, dim=-1)
        g_scale, g_shift = self.film_global(u).unsqueeze(-2).chunk(2, dim=-1)
        conditioned = zr * (1 + g_scale.tanh() + gate * r_scale.tanh()) + g_shift + gate * r_shift
        z = z + 0.5 * self.attn(conditioned)
        ff_gate, ff_value = self.ff_in(self.norm_ff(z).to(z.dtype)).chunk(2, dim=-1)
        return z + 0.5 * self.ff_out(F.silu(ff_gate) * ff_value)


class MoriZwanzigLiebigCore(LatentCore):
    """Mori-Zwanzig core with slot-selective routing, two stacked routed blocks per
    recurrent step, and a Liebig bottleneck survival potential: the weakest slot's
    saturation dominates the readout instead of the slot mean."""

    uses_memory = True

    def __init__(self, cfg: PrincipiaV2Config):
        super().__init__()
        d = cfg.d_model
        self.block = RoutedSlotBlock(d, cfg.n_heads, cfg.n_slots)
        self.block2 = RoutedSlotBlock(d, cfg.n_heads, cfg.n_slots)
        self.memory = nn.Linear(d, d, bias=False)
        self.memory_decay = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("lag", torch.arange(1, MEMORY_SPAN + 1, dtype=torch.float32), persistent=False)
        self.norm = nn.RMSNorm(d)
        self.bottleneck_norm = nn.RMSNorm(d)
        self.bottleneck_in = nn.Linear(d, d // 2, bias=False)
        self.bottleneck_out = nn.Linear(d // 2, 1, bias=False)
        self.mean_head = nn.Linear(d, 1, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(0.0))

    def step(self, z, z0, prepared, history, k, n):
        h = self.block(z, prepared)
        h = self.block2(h, prepared)
        alpha = (-F.softplus(self.memory_decay) * self.lag).softmax(dim=0)
        past = (alpha.reshape(-1, *([1] * z.dim())).to(z.dtype) * (history - z)).sum(dim=0)
        return self.norm(h + 0.25 * self.memory(past)).to(z.dtype)

    def scalar(self, z, z0, prepared, k, n):
        # Liebig bottleneck: -LSE_s(-tau*h_s)/tau is a smooth min over slot survival, so
        # the most saturated slot caps the potential; the slot-mean head keeps the
        # pooled level. tau ~ 0.7 at init and learned thereafter.
        h = self.bottleneck_out(F.silu(self.bottleneck_in(self.bottleneck_norm(z)))).squeeze(-1)
        tau = F.softplus(self.log_tau)
        weakest = -torch.logsumexp(-tau * h, dim=-1) / tau
        pooled = self.mean_head(z.mean(dim=-2)).squeeze(-1)
        return _acc(weakest + pooled)


class RGFlowCore(LatentCore):
    def __init__(self, cfg: PrincipiaV2Config, *, learned_scalar: bool = False):
        super().__init__()
        self.potential = AnalyticalFreeEnergy(cfg.d_model, cfg.n_heads)
        self.scale = nn.Linear(3, cfg.d_model, bias=False)
        self.learned_scalar = learned_scalar
        if learned_scalar:
            self.survival = nn.Linear(cfg.d_model, 1, bias=False)

    def step(self, z, z0, prepared, history, k, n):
        tau = (k + 0.5) / n
        basis = torch.stack((tau, tau.square(), tau.pow(3))).to(prepared)
        field = self.potential.prepare(prepared * (1 + self.scale(basis).tanh()))
        _, force = self.potential.evaluate(z, field, z0, value=False, force=True)
        eta = z.shape[-2] * z.shape[-1] / (n * self.potential.homeostatic_strength().clamp_min(1))
        return (z + eta * force).to(z.dtype)

    def scalar(self, z, z0, prepared, k, n):
        if self.learned_scalar:
            return _acc(self.survival(z.mean(dim=-2)).squeeze(-1))
        energy, _ = self.potential.evaluate(z, None, z0, value=True, force=False)
        return -energy

    @staticmethod
    def _rank(z: Tensor) -> Tensor:
        x = _acc(z)
        x = x - x.mean(dim=1, keepdim=True)
        gram = _acc(x @ x.transpose(-1, -2))
        return gram.diagonal(dim1=-1, dim2=-2).sum(-1).square() / gram.square().sum((-1, -2)).clamp_min(1e-10)

    def regularizer(self, z, old):
        return (self._rank(z) - self._rank(old)).relu().mean()


class DEQCore(FreeEnergyCore):
    def __init__(self, cfg: PrincipiaV2Config, *, learned_scalar: bool = False):
        super().__init__(cfg, active=False, learned_scalar=learned_scalar)

    def rollout(self, Z_0, u_S, k_steps, k_grad, return_trajectory=False, *, initial=None):
        if k_steps < 1 or not 0 <= k_grad <= k_steps:
            raise ValueError("Expected positive k_steps and 0 <= k_grad <= k_steps")
        z = Z_0 if initial is None else initial
        prepared = self.prepare(u_S)
        states, potentials, residuals = [], [], []
        with torch.no_grad():
            residual = z.new_full((z.shape[0],), float("inf"), dtype=torch.float32)
            for k in range(k_steps):
                candidate = self.step(z, Z_0, prepared, (), k, k_steps)
                active = residual > 1e-3
                residual = torch.where(active, relative_residual(candidate, z), residual)
                z = torch.where(active[:, None, None], candidate, z)
                residuals.append(residual)
                if return_trajectory:
                    states.append(z)
                    potentials.append(self.scalar(z, Z_0, prepared, k + 1, k_steps))
        reg = _acc(z).new_zeros(())
        if k_grad and torch.is_grad_enabled():
            mapped = self.step(z, Z_0, prepared, (), k_steps, k_steps)
            if self.training:
                # Directional finite difference of the map avoids differentiating an attention backward.
                state = _acc(z)
                direction = torch.empty_like(state).bernoulli_(0.5).mul_(2).sub_(1)
                base = self.step(state, Z_0, prepared, (), k_steps, k_steps)
                probe = self.step(state + 0.02 * direction, Z_0, prepared, (), k_steps, k_steps)
                reg = ((probe - base) / 0.02).flatten(1).square().sum(-1).mean()
            z = z + (mapped - mapped.detach())
        phi = self.scalar(z, Z_0, prepared, k_steps, k_steps)
        if return_trajectory:
            states[-1], potentials[-1] = z, phi
        return CoreOutput(z, phi, torch.stack(potentials) if return_trajectory else None,
                          torch.stack(residuals), reg, torch.stack(states) if return_trajectory else None)


def build_core(cfg: PrincipiaV2Config) -> LatentCore:
    if cfg.core_type in ("mt_fe_gr_ortho", "mt_fe_gr_cons"):
        return FreeEnergyCore(cfg, active=cfg.core_type == "mt_fe_gr_ortho")
    if cfg.core_type == "deq_learned_phi":
        return DEQCore(cfg, learned_scalar=True)
    if cfg.core_type == "rg_learned_phi":
        return RGFlowCore(cfg, learned_scalar=True)
    return {
        "mt_fe_gr_unconstrained": HuginnCore,
        "mz_koopman_jepa": MoriZwanzigCore,
        "mz_liebig": MoriZwanzigLiebigCore,
        "rg_ot_flow": RGFlowCore,
        "deq_vfe": DEQCore,
    }[cfg.core_type](cfg)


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


def rollout_slot_impacts(
    core: nn.Module, z0: Tensor, u: Tensor, k_steps: int, k_grad: int,
) -> SinglesOutput:
    """One single-gene rollout per tile gene; impacts are singles minus basal.

    The returned delta_z carries each gene's full slot-state response, so pair
    objectives can compare slot impacts without a second double rollout per pair."""
    n, genes, d = u.shape
    basal = core(z0, u.new_zeros(n, d), k_steps, k_grad)
    singles = core(z0.repeat_interleave(genes, dim=0), u.flatten(0, 1), k_steps, k_grad)
    delta_z = singles.Z_final.reshape(n, genes, *basal.Z_final.shape[-2:]) - basal.Z_final[:, None]
    return SinglesOutput(singles.phi_final.reshape(n, genes) - basal.phi_final[:, None],
                          delta_z, basal, singles)


def rollout_tile_epistasis(
    core: nn.Module, z0: Tensor, u: Tensor, pair_i: Tensor, pair_j: Tensor,
    k_steps: int, k_grad: int, *, tile_idx: Tensor | None = None,
    return_trajectory: bool = False,
) -> TileOutput:
    """G shared singles per context; P doubles per context or across indexed tiles."""
    n, genes, d = u.shape
    basal = core(z0, u.new_zeros(n, d), k_steps, k_grad, return_trajectory)
    singles = core(z0.repeat_interleave(genes, dim=0), u.flatten(0, 1), k_steps, k_grad, return_trajectory)
    phi_s = singles.phi_final.reshape(n, genes)
    if tile_idx is None:
        double_ops = (u[:, pair_i] + u[:, pair_j]).flatten(0, 1)
        double_z0 = z0.repeat_interleave(pair_i.numel(), dim=0)
        sa, sb, basal_for_pair = phi_s[:, pair_i], phi_s[:, pair_j], basal.phi_final[:, None]
    else:
        double_ops = u[tile_idx, pair_i] + u[tile_idx, pair_j]
        double_z0 = z0[tile_idx]
        sa, sb, basal_for_pair = phi_s[tile_idx, pair_i], phi_s[tile_idx, pair_j], basal.phi_final[tile_idx]
    doubles = core(double_z0, double_ops, k_steps, k_grad, return_trajectory)
    return TileOutput(phi_s - basal.phi_final[:, None],
                      epistasis(doubles.phi_final.reshape_as(sa), sa, sb, basal_for_pair),
                      basal, singles, doubles)
