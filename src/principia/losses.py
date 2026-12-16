"""Loss functions for Principia Stage 1 (EMA-JEPA, Semigroup, Scalar, SIGReg) and Stage 2 (Ordinal, Cycle OE, Polarity, Context)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from principia.corpus import N_BGS, N_GENES
from principia.model import N_INTR_TOKENS, N_SCENE_TOKENS, PrincipiaModel


def sigreg_loss(z: torch.Tensor, n_slices: int = 64) -> torch.Tensor:
    """LeJEPA SIGReg: O(d) sketched isotropic Gaussian Epps-Pulley test over (N, D) vectors."""
    zf = z.float()
    if zf.ndim > 2:
        zf = zf.reshape(-1, zf.shape[-1])
    n, d = zf.shape
    if n < 8:
        return zf.new_zeros(())
    # Project onto random unit directions
    dirs = torch.randn(d, n_slices, device=zf.device, dtype=torch.float32)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = zf @ dirs  # (N, S)

    # Characteristic function E[exp(i t X)] evaluated on fixed quadrature grid vs exp(-t^2 / 2)
    t = torch.linspace(0.25, 3.0, 12, device=zf.device, dtype=torch.float32)  # (T,)
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N, S, T)
    cf_re = angles.cos().mean(dim=0)  # (S, T)
    cf_im = angles.sin().mean(dim=0)  # (S, T)
    target_re = torch.exp(-0.5 * t * t).view(1, -1)
    weights = torch.exp(-0.5 * t * t).view(1, -1)
    ep = ((cf_re - target_re).pow(2) + cf_im.pow(2)) * weights
    return ep.mean() * 10.0


def stage1_loss(
    student: PrincipiaModel,
    teacher: PrincipiaModel,
    batch: dict[str, torch.Tensor],
    *,
    n_passes: int | None = None,
    use_jepa: bool = True,
    use_sigreg: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Stage 1 monomodal loss: EMA-JEPA NLL + Semigroup rollout + grounded scalar + SIGReg."""
    k_max = n_passes if n_passes is not None else student.cfg.max_passes
    intr = batch["intr"]
    val_s, dev_s, obs_s = batch["val_s"], batch["dev_s"], batch["obs_s"]
    val_t, dev_t, obs_t = batch["val_t"], batch["dev_t"], batch["obs_t"]
    mask_r = batch["mask_r"]  # (B, 8, 32, 13) bool

    st = student.run_core(intr, val_s, dev_s, obs_s, n_passes=k_max, return_all_passes=True)
    with torch.no_grad():
        te = teacher.run_core(intr, val_t, dev_t, obs_t, n_passes=k_max, return_all_passes=True)
        # Project teacher token states to z-dim using frozen orthonormal projection
        te_z = student.teacher_proj(te["h_passes"].float())  # (B, K, 281, Z)

    bsz = intr.shape[0]
    pass_w = torch.arange(1, k_max + 1, device=intr.device, dtype=torch.float32)
    pass_w = pass_w / pass_w.sum()

    # Token-level mask for observation tokens [8..263]: True if any reading on that (g, c) was hidden
    tok_mask_obs = mask_r.any(dim=-1).view(bsz, N_GENES * N_BGS)  # (B, 256)
    tok_mask_all = torch.zeros((bsz, student.cfg.seq_len), device=intr.device, dtype=torch.bool)
    tok_mask_all[:, N_INTR_TOKENS:N_SCENE_TOKENS] = tok_mask_obs

    # 1. Heteroscedastic EMA-JEPA masked latent NLL (indexed strictly on masked tokens to save VRAM)
    l_jepa = intr.new_zeros((), dtype=torch.float32)
    l_semi = intr.new_zeros((), dtype=torch.float32)
    m_idx = tok_mask_all.nonzero(as_tuple=False)  # (N_tok_m, 2): [b, tok]
    if use_jepa and student.cfg.use_jffn:
        if m_idx.numel() > 0:
            mb_t, mp_t = m_idx[:, 0], m_idx[:, 1]
            mu_m = st["mu_passes"][mb_t, :, mp_t, :].float()             # (N_m, K, Z)
            ls_m = st["log_sigma_passes"][mb_t, :, mp_t, :].float()      # (N_m, K, Z)
            tz_m = te_z[mb_t, :, mp_t, :]                                # (N_m, K, Z)
            nll_m = 0.5 * ((mu_m - tz_m).pow(2) * torch.exp(-2.0 * ls_m) + 2.0 * ls_m)
            jepa_per_k = nll_m.mean(dim=(0, 2))  # (K,)
            l_jepa = (jepa_per_k * pass_w).sum()

        # 2. Semigroup-JEPA rollout consistency: align pass k to future teacher pass min(k+1, K-1)
        # Compute on unmasked registers + query + sampled scene tokens to keep memory lean
        if k_max >= 2:
            future_idx = torch.clamp(torch.arange(k_max, device=intr.device) + 1, max=k_max - 1)
            for k in range(k_max):
                mu_k = st["mu_passes"][:, k].float()
                te_fk = te_z[:, int(future_idx[k])]
                unm = (~tok_mask_all).float()
                err_k = F.smooth_l1_loss(mu_k, te_fk, reduction="none").mean(dim=-1)
                l_semi = l_semi + pass_w[k] * (err_k * unm).sum() / unm.sum().clamp_min(1.0)
    else:
        if m_idx.numel() > 0:
            mb_t, mp_t = m_idx[:, 0], m_idx[:, 1]
            st_zm = student.teacher_proj(st["h_passes"][mb_t, :, mp_t, :].float())
            tz_m = te_z[mb_t, :, mp_t, :]
            err_k = F.smooth_l1_loss(st_zm, tz_m, reduction="none").mean(dim=(0, 2))
            l_jepa = (err_k * pass_w).sum()

    # 3. Grounded numerical scalar prediction over masked readings (b, g, c, slot)
    l_scalar = intr.new_zeros((), dtype=torch.float32)
    scalar_by_k = []
    nz = mask_r.nonzero(as_tuple=False)  # (N_m, 4): [b, g, c, slot]
    if nz.numel() > 0:
        # Cap to 4096 masked readings per batch for steady memory
        if nz.shape[0] > 4096:
            sel = torch.randperm(nz.shape[0], device=nz.device)[:4096]
            nz = nz[sel]
        mb, mg, mc, ms = nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3]
        tok_pos = N_INTR_TOKENS + mg * N_BGS + mc
        target_y = val_t[mb, mg, mc, ms].float()
        meta_m = student.slot_meta[ms].to(st["h_passes"].dtype)  # (N_m, 10)
        for k in range(k_max):
            hk_m = st["h_passes"][mb, k, tok_pos]  # (N_m, D)
            pred_y = student.scalar_head(torch.cat([hk_m, meta_m], dim=-1)).squeeze(-1).float()
            lk = F.huber_loss(pred_y, target_y, delta=1.0)
            scalar_by_k.append(lk)
        l_scalar = sum(w * lk for w, lk in zip(pass_w, scalar_by_k))

    # 4. SIGReg isotropic Gaussian regularization on working-memory registers [16 REG]
    l_sigreg = intr.new_zeros((), dtype=torch.float32)
    if use_sigreg:
        check_ks = sorted({min(1, k_max - 1), min(3, k_max - 1), k_max - 1})
        regs = [st["h_passes"][:, k, N_SCENE_TOKENS : N_SCENE_TOKENS + student.cfg.n_registers, :] for k in check_ks]
        l_sigreg = sum(sigreg_loss(r) for r in regs) / float(len(regs))

    total = l_jepa + 0.5 * l_semi + 0.5 * l_scalar + 0.1 * l_sigreg
    metrics = {
        "loss": float(total.detach()),
        "jepa": float(l_jepa.detach()),
        "semi": float(l_semi.detach()),
        "scalar": float(l_scalar.detach()),
        "sigreg": float(l_sigreg.detach()),
    }
    if scalar_by_k:
        metrics["scalar_k1"] = float(scalar_by_k[0].detach())
        metrics["scalar_kmax"] = float(scalar_by_k[-1].detach())
    return total, metrics


def cumulative_link_nll(
    scores: torch.Tensor,   # (N,)
    gi_class: torch.Tensor, # (N,) in {-1, 0, +1}
    tau_buf: torch.Tensor,
    tau_sl: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample cumulative-link ordinal NLL enforcing SL (+1) > Neutral (0) > Buffering (-1)."""
    s = scores.float()
    tb, ts = tau_buf.float(), tau_sl.float()
    # P(SL) = sigmoid(s - ts), P(Buf) = sigmoid(tb - s), P(Neu) = sigmoid(ts - s) - sigmoid(tb - s)
    p_sl = torch.sigmoid(s - ts).clamp(1e-6, 1.0 - 1e-6)
    p_buf = torch.sigmoid(tb - s).clamp(1e-6, 1.0 - 1e-6)
    p_neu = (torch.sigmoid(ts - s) - torch.sigmoid(tb - s)).clamp(1e-6, 1.0 - 1e-6)

    loss = torch.where(
        gi_class > 0,
        -torch.log(p_sl),
        torch.where(gi_class < 0, -torch.log(p_buf), -torch.log(p_neu)),
    )
    if weights is not None:
        return (loss * weights.float()).sum() / weights.float().sum().clamp_min(1e-6)
    return loss.mean()


def cumulative_link_per_sample(
    scores: torch.Tensor,
    gi_class: torch.Tensor,
    tau_buf: torch.Tensor,
    tau_sl: torch.Tensor,
) -> torch.Tensor:
    """Unreduced per-sample ordinal NLL used for Deep Optimal Stopping backward induction."""
    s = scores.float()
    tb, ts = tau_buf.float(), tau_sl.float()
    p_sl = torch.sigmoid(s - ts).clamp(1e-6, 1.0 - 1e-6)
    p_buf = torch.sigmoid(tb - s).clamp(1e-6, 1.0 - 1e-6)
    p_neu = (torch.sigmoid(ts - s) - torch.sigmoid(tb - s)).clamp(1e-6, 1.0 - 1e-6)
    return torch.where(
        gi_class > 0,
        -torch.log(p_sl),
        torch.where(gi_class < 0, -torch.log(p_buf), -torch.log(p_neu)),
    )


def matched_polarity_loss(
    scores: torch.Tensor,   # (N,)
    gi_class: torch.Tensor, # (N,)
    species_id: torch.Tensor,
) -> torch.Tensor:
    """Within-species pairwise logistic ranking loss pushing SL (+1) above Buffering (-1)."""
    losses = []
    for sp in torch.unique(species_id):
        m = species_id == sp
        pos = scores[m & (gi_class > 0)].float()
        buf = scores[m & (gi_class < 0)].float()
        if pos.numel() > 0 and buf.numel() > 0:
            # All pairs up to 64x64
            diff = pos[:64, None] - buf[None, :64]
            losses.append(F.softplus(-diff + 0.5).mean())
    if not losses:
        return scores.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def context_switch_loss(
    scores: torch.Tensor,   # (N,)
    gi_class: torch.Tensor, # (N,)
    pair_hash: torch.Tensor,# (N,) canonical hash of (species, min(a,b), max(a,b))
) -> torch.Tensor:
    """Within-pair cross-context ranking loss when the same (A, B) has different outcomes across contexts."""
    if scores.numel() < 2:
        return scores.new_zeros((), dtype=torch.float32)
    same_pair = pair_hash[:, None] == pair_hash[None, :]
    higher = gi_class[:, None] > gi_class[None, :]
    valid = same_pair & higher
    if not valid.any():
        return scores.new_zeros((), dtype=torch.float32)
    diff = scores.float()[:, None] - scores.float()[None, :]
    return F.softplus(-diff[valid] + 0.3).mean()


def cycle_oe_loss(
    scores: torch.Tensor,     # (4*M,) ordered as [ab, cd, ad, cb] blocks of size M
    z_epistasis: torch.Tensor,# (4*M,) standardized empirical epistasis (larger = more SL)
) -> torch.Tensor:
    """4-cycle marginal cancellation loss: (s_ab + s_cd) - (s_ad + s_cb) vs empirical contrast."""
    n = scores.shape[0]
    m = n // 4
    if m == 0:
        return scores.new_zeros((), dtype=torch.float32)
    s = scores[: 4 * m].float().view(m, 4)
    z = z_epistasis[: 4 * m].float().view(m, 4)
    pred_cyc = (s[:, 0] + s[:, 1]) - (s[:, 2] + s[:, 3])
    true_cyc = (z[:, 0] + z[:, 1]) - (z[:, 2] + z[:, 3])
    return F.huber_loss(pred_cyc, true_cyc, delta=1.5)


@torch.no_grad()
def update_ema(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)


def cosine_ema_decay(step: int, total_steps: int, base: float = 0.996, end: float = 0.9995) -> float:
    frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return end - (end - base) * 0.5 * (1.0 + math.cos(math.pi * frac))
