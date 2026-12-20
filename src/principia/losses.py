"""Loss functions for Principia Stage 1 (EMA-JEPA, Semigroup, Scalar, SIGReg) and Stage 2 (Ordinal, Cycle OE, Polarity, Context)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from principia.corpus import N_BGS, N_GENES
from principia.model import N_EDGE_TOKENS, N_INTR_TOKENS, N_SCENE_TOKENS, PrincipiaModel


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
    """Compute Stage 1 monomodal loss: EMA-JEPA NLL + Semigroup rollout + grounded scalar/edge + SIGReg."""
    k_max = n_passes if n_passes is not None else student.cfg.max_passes
    intr = batch["intr"]
    edge_s, edge_t, edge_mask = batch["edge_s"], batch["edge_t"], batch["edge_mask"]
    val_s, dev_s, obs_s = batch["val_s"], batch["dev_s"], batch["obs_s"]
    val_t, dev_t, obs_t = batch["val_t"], batch["dev_t"], batch["obs_t"]
    mask_r = batch["mask_r"]  # (B, 4, 64, 13) bool

    st = student.run_core(intr, edge_s, val_s, dev_s, obs_s, n_passes=k_max, return_all_passes=True)
    with torch.no_grad():
        te = teacher.run_core(intr, edge_t, val_t, dev_t, obs_t, n_passes=k_max, return_all_passes=True)
        # Project teacher token states to z-dim using frozen orthonormal projection
        te_z = student.teacher_proj(te["h_passes"].float())  # (B, K, 283, Z)

    bsz = intr.shape[0]
    pass_w = torch.arange(1, k_max + 1, device=intr.device, dtype=torch.float32)
    pass_w = pass_w / pass_w.sum()

    # Token-level mask for edge tokens [4..9] AND observation tokens [10..265]
    obs_start = N_INTR_TOKENS + N_EDGE_TOKENS
    tok_mask_edge = edge_mask.any(dim=-1)  # (B, 6)
    tok_mask_obs = mask_r.any(dim=-1).view(bsz, N_GENES * N_BGS)  # (B, 256)
    tok_mask_all = torch.zeros((bsz, student.cfg.seq_len), device=intr.device, dtype=torch.bool)
    tok_mask_all[:, N_INTR_TOKENS:obs_start] = tok_mask_edge
    tok_mask_all[:, obs_start:N_SCENE_TOKENS] = tok_mask_obs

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
        tok_pos = obs_start + mg * N_BGS + mc
        target_y = val_t[mb, mg, mc, ms].float()
        meta_m = student.slot_meta[ms].to(st["h_passes"].dtype)  # (N_m, 10)
        for k in range(k_max):
            hk_m = st["h_passes"][mb, k, tok_pos]  # (N_m, D)
            pred_y = student.scalar_head(torch.cat([hk_m, meta_m], dim=-1)).squeeze(-1).float()
            lk = F.huber_loss(pred_y, target_y, delta=1.0)
            scalar_by_k.append(lk)
        l_scalar = sum(w * lk for w, lk in zip(pass_w, scalar_by_k))

    # 3b. Grounded masked pair-edge physics prediction over hidden cross-modal cliffs & co-variations
    l_edge = intr.new_zeros((), dtype=torch.float32)
    if edge_mask.any():
        em_f = edge_mask.float()
        em_cnt = em_f.sum().clamp_min(1.0)
        et_f = edge_t.float()
        for k in range(k_max):
            h_ek = st["h_passes"][:, k, N_INTR_TOKENS:obs_start, :]  # (B, 6, D)
            pred_e = student.edge_head(h_ek).float()                 # (B, 6, D_EDGE)
            err_e = F.huber_loss(pred_e, et_f, delta=1.0, reduction="none")
            l_edge = l_edge + pass_w[k] * (err_e * em_f).sum() / em_cnt

    # 3c. Stage-1 SummaryCoda pretraining: align student Coda summary tokens to EMA teacher Coda AND predict masked
    # EDGE(A, B) from the exact [qk, eab_k, eab_0] vector that read_head consumes in Stage 2 (zero untrained 3M Coda!).
    l_coda = intr.new_zeros((), dtype=torch.float32)
    h0_st = st["h0"]
    s0_st = h0_st[:, N_SCENE_TOKENS:, :]
    eab0_st = h0_st[:, N_INTR_TOKENS, :]
    s0_te = te["h0"][:, N_SCENE_TOKENS:, :]
    em_ab = edge_mask[:, 0, :].float()  # (B, D_EDGE)
    has_ab_mask = bool(em_ab.sum() > 0)
    et_ab = edge_t[:, 0, :].float()
    for k in range(k_max):
        hk_st = st["h_passes"][:, k]
        sk_st = student.coda(
            hk_st,
            s0_st,
            student.coda_target_mask,
            student.coda_edge_mask,
            student.coda_qab_mask,
            student.coda_intr_mask,
            student.coda_cliff_mask,
        )
        with torch.no_grad():
            sk_te = teacher.coda(
                te["h_passes"][:, k],
                s0_te,
                teacher.coda_target_mask,
                teacher.coda_edge_mask,
                teacher.coda_qab_mask,
                teacher.coda_intr_mask,
                teacher.coda_cliff_mask,
            )
            sk_te_z = student.teacher_proj(sk_te.float())
        sk_st_z = student.teacher_proj(sk_st.float())
        lk_c = F.smooth_l1_loss(sk_st_z, sk_te_z)
        if has_ab_mask:
            qk_st = sk_st[:, -1, :]
            eabk_st = hk_st[:, N_INTR_TOKENS, :]
            pred_ab = student.coda_edge_head(torch.cat([qk_st, eabk_st, eab0_st], dim=-1)).float()
            err_ab = F.huber_loss(pred_ab, et_ab, delta=1.0, reduction="none")
            lk_c = lk_c + (err_ab * em_ab).sum() / em_ab.sum().clamp_min(1.0)
        l_coda = l_coda + pass_w[k] * lk_c

    # 4. SIGReg isotropic Gaussian regularization on working-memory registers [16 REG]
    l_sigreg = intr.new_zeros((), dtype=torch.float32)
    if use_sigreg:
        check_ks = sorted({min(1, k_max - 1), min(3, k_max - 1), k_max - 1})
        regs = [st["h_passes"][:, k, N_SCENE_TOKENS : N_SCENE_TOKENS + student.cfg.n_registers, :] for k in check_ks]
        l_sigreg = sum(sigreg_loss(r) for r in regs) / float(len(regs))

    total = l_jepa + 0.5 * l_semi + 0.5 * l_scalar + 0.5 * l_edge + 0.5 * l_coda + 0.1 * l_sigreg
    metrics = {
        "loss": float(total.detach()),
        "jepa": float(l_jepa.detach()),
        "semi": float(l_semi.detach()),
        "scalar": float(l_scalar.detach()),
        "edge": float(l_edge.detach()),
        "coda": float(l_coda.detach()),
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


def _caliper_weights(
    cov_a: torch.Tensor,   # (N, 3) standardized [fit_min, fit_max, expr_min]
    mask_a: torch.Tensor,  # (N, 3) bool valid covariates
    cov_b: torch.Tensor,   # (M, 3)
    mask_b: torch.Tensor,  # (M, 3)
    sigma: float = 0.65,
) -> torch.Tensor:
    """Soft Gaussian caliper weight matrix (N, M) matching SLB's (min_fit, max_fit, expr_min) controls."""
    both = mask_a[:, None, :] & mask_b[None, :, :]  # (N, M, 3)
    diff = torch.where(both, cov_a[:, None, :] - cov_b[None, :, :], torch.zeros(1, device=cov_a.device, dtype=cov_a.dtype))
    cnt = both.float().sum(dim=-1)  # (N, M)
    d2 = (diff * diff).sum(dim=-1) / cnt.clamp_min(1.0)
    return torch.where(cnt > 0, torch.exp(-0.5 * d2 / (sigma * sigma)), torch.ones_like(d2))


def caliper_pathway_loss(
    scores: torch.Tensor,      # (N,)
    gi_class: torch.Tensor,    # (N,)
    species_id: torch.Tensor,  # (N,)
    is_paralog: torch.Tensor,  # (N,) bool
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-species caliper-matched ranking loss on non-paralog (SL vs Neutral) pairs, canceling marginal shortcuts."""
    losses = []
    non_para = ~is_paralog
    for sp in torch.unique(species_id):
        m = (species_id == sp) & non_para
        pos_idx = torch.nonzero(m & (gi_class == 1), as_tuple=False).squeeze(-1)[:48]
        neg_idx = torch.nonzero(m & (gi_class == 0), as_tuple=False).squeeze(-1)[:48]
        if pos_idx.numel() > 0 and neg_idx.numel() > 0:
            diff = scores[pos_idx].float()[:, None] - scores[neg_idx].float()[None, :]
            pair_loss = F.softplus(-diff + 0.5)
            if cov is not None and cov_mask is not None:
                w = _caliper_weights(
                    cov[pos_idx].float(), cov_mask[pos_idx], cov[neg_idx].float(), cov_mask[neg_idx], sigma=0.50
                )
                losses.append((pair_loss * w).sum() / w.sum().clamp_min(1e-6))
            else:
                losses.append(pair_loss.mean())
    if not losses:
        return scores.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def matched_polarity_loss(
    scores: torch.Tensor,     # (N,)
    gi_class: torch.Tensor,   # (N,)
    species_id: torch.Tensor, # (N,)
    cov: torch.Tensor | None = None,       # (N, 3) standardized [fit_min, fit_max, expr_min]
    cov_mask: torch.Tensor | None = None,  # (N, 3) bool
) -> torch.Tensor:
    """Within-species caliper-matched logistic ranking loss pushing SL (+1) above Buffering (-1)."""
    losses = []
    for sp in torch.unique(species_id):
        m = species_id == sp
        pos_idx = torch.nonzero(m & (gi_class > 0), as_tuple=False).squeeze(-1)[:64]
        buf_idx = torch.nonzero(m & (gi_class < 0), as_tuple=False).squeeze(-1)[:64]
        if pos_idx.numel() > 0 and buf_idx.numel() > 0:
            diff = scores[pos_idx].float()[:, None] - scores[buf_idx].float()[None, :]
            pair_loss = F.softplus(-diff + 0.5)
            if cov is not None and cov_mask is not None:
                w = _caliper_weights(cov[pos_idx].float(), cov_mask[pos_idx], cov[buf_idx].float(), cov_mask[buf_idx])
                losses.append((pair_loss * w).sum() / w.sum().clamp_min(1e-6))
            else:
                losses.append(pair_loss.mean())
    if not losses:
        return scores.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def context_switch_loss(
    scores: torch.Tensor,    # (N,)
    gi_class: torch.Tensor,  # (N,)
    ctx_group: torch.Tensor, # (N,) canonical hash of (source, species, min(a,b), max(a,b))
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-(source, pair) caliper-weighted cross-context ranking loss."""
    if scores.numel() < 2:
        return scores.new_zeros((), dtype=torch.float32)
    same_pair = ctx_group[:, None] == ctx_group[None, :]
    higher = gi_class[:, None] > gi_class[None, :]
    valid = same_pair & higher
    if not valid.any():
        return scores.new_zeros((), dtype=torch.float32)
    diff = scores.float()[:, None] - scores.float()[None, :]
    pair_loss = F.softplus(-diff + 0.35)
    if cov is not None and cov_mask is not None:
        w = _caliper_weights(cov.float(), cov_mask, cov.float(), cov_mask, sigma=0.75) * valid.float()
        return (pair_loss * w).sum() / w.sum().clamp_min(1e-6)
    return pair_loss[valid].mean()


def paralog_contrast_loss(
    scores: torch.Tensor,    # (N,)
    gi_class: torch.Tensor,  # (N,)
    og_group: torch.Tensor,  # (N,) >0 for within-OG paralog rows, 0 otherwise
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-orthogroup caliper-matched ranking loss pushing SL paralog pairs above neutral paralog pairs."""
    if scores.numel() < 2:
        return scores.new_zeros((), dtype=torch.float32)
    in_og = og_group > 0
    same_og = (og_group[:, None] == og_group[None, :]) & in_og[:, None]
    valid = same_og & (gi_class[:, None] == 1) & (gi_class[None, :] == 0)
    if not valid.any():
        return scores.new_zeros((), dtype=torch.float32)
    diff = scores.float()[:, None] - scores.float()[None, :]
    pair_loss = F.softplus(-diff + 0.5)
    if cov is not None and cov_mask is not None:
        w = _caliper_weights(cov.float(), cov_mask, cov.float(), cov_mask, sigma=0.75) * valid.float()
        return (pair_loss * w).sum() / w.sum().clamp_min(1e-6)
    return pair_loss[valid].mean()


def cycle_oe_loss(
    scores: torch.Tensor,     # (4*M,) ordered as [ab, cd, ad, cb] blocks of size M
    z_epistasis: torch.Tensor,# (4*M,) standardized empirical epistasis (larger = more SL)
    gi_class: torch.Tensor | None = None,  # (4*M,) in {-1, 0, +1}
) -> torch.Tensor:
    """4-cycle marginal cancellation: signed swap margin + continuous contrast Huber loss."""
    n = scores.shape[0]
    m = n // 4
    if m == 0:
        return scores.new_zeros((), dtype=torch.float32)
    s = scores[: 4 * m].float().view(m, 4)
    z = z_epistasis[: 4 * m].float().view(m, 4)
    pred_cyc = (s[:, 0] + s[:, 1]) - (s[:, 2] + s[:, 3])
    true_cyc = 2.0 * torch.tanh(((z[:, 0] + z[:, 1]) - (z[:, 2] + z[:, 3])) / 3.0)
    loss = 0.15 * F.huber_loss(pred_cyc, true_cyc, delta=1.0)
    if gi_class is not None:
        g = gi_class[: 4 * m].view(m, 4)
        # Signed swap direction: +1 when (ab, cd) is strictly more SL than (ad, cb), -1 when buffering
        delta_g = (g[:, 0] + g[:, 1]) - (g[:, 2] + g[:, 3])
        nz = delta_g != 0
        if nz.any():
            sgn = delta_g[nz].sign().float()
            loss = loss + F.softplus(-pred_cyc[nz] * sgn + 0.5).mean()
    return loss


@torch.no_grad()
def update_ema(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)


def cosine_ema_decay(step: int, total_steps: int, base: float = 0.996, end: float = 0.9995) -> float:
    frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return end - (end - base) * 0.5 * (1.0 + math.cos(math.pi * frac))
