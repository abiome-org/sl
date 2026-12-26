"""Loss functions for Principia (`Principia-Evo`, `Principia-Base`, and `Principia`).

Zero reward hacking, zero linear bypasses, zero quadratic residual crushing.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from principia.model import PrincipiaModel


def sigreg_loss(z: torch.Tensor, n_slices: int = 64) -> torch.Tensor:
    """Lightweight sketched isotropic Gaussian Epps-Pulley variance regularizer over `(N, D)`."""
    zf = z.float()
    if zf.ndim > 2:
        zf = zf.reshape(-1, zf.shape[-1])
    n, d = zf.shape
    if n < 8:
        return zf.new_zeros(())
    dirs = torch.randn(d, n_slices, device=zf.device, dtype=torch.float32)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = zf @ dirs  # (N, S)

    t = torch.linspace(0.25, 3.0, 12, device=zf.device, dtype=torch.float32)
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    cf_re = angles.cos().mean(dim=0)
    cf_im = angles.sin().mean(dim=0)
    target_re = torch.exp(-0.5 * t * t).view(1, -1)
    weights = torch.exp(-0.5 * t * t).view(1, -1)
    ep = ((cf_re - target_re).pow(2) + cf_im.pow(2)) * weights
    return ep.mean() * 10.0


# ---------------------------------------------------------------------------
# Stage 1: Principia-Evo (Masked-Clade Shared Latent Bottleneck)
# ---------------------------------------------------------------------------


def evo_masked_clade_loss(
    model: PrincipiaModel,
    batch: dict[str, torch.Tensor],
    *,
    lambda_aux: float = 0.25,
    lambda_sigreg: float = 0.05,
    lambda_nuis_l2: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Shared signed evolutionary epistasis bottleneck `eta_evo` with TWFE single-gene nuisance absorption."""
    enc = model.encode(batch, mask_live_cell=True)
    h_cls = enc["h_cls"]
    eta_evo = model.predict_eta_evo(h_cls).float()

    # Training-only TWFE single-gene additive marginal absorber `m_evo(A) + m_evo(B)` (discarded at inference!)
    m_a, m_b = model.predict_gene_nuisance(batch, include_cell=False)
    m_evo_a = m_a[:, 0].float()
    m_evo_b = m_b[:, 0].float()
    m_evo_sum = m_evo_a + m_evo_b
    l_nuis = lambda_nuis_l2 * (m_evo_a.pow(2).mean() + m_evo_b.pow(2).mean())

    tgt_b = batch["evo_tgt_b"]
    l_clade = h_cls.new_zeros((), dtype=torch.float32)
    l_aux_evo = h_cls.new_zeros((), dtype=torch.float32)

    if tgt_b.numel() > 0:
        tgt_sid = batch["evo_tgt_sid"]
        tgt_ts = batch["evo_tgt_ts"]
        tgt_y = batch["evo_tgt_y"].float()
        tgt_w = batch["evo_tgt_w"].float()
        is_clade = batch.get("evo_tgt_is_clade")
        has_vec = batch.get("evo_tgt_has_vec")

        if is_clade is None:
            cl_b, cl_sid, cl_y, cl_w = tgt_b, tgt_sid, tgt_y, tgt_w
        else:
            cl_b = tgt_b[is_clade]
            cl_sid = tgt_sid[is_clade]
            cl_y = tgt_y[is_clade]
            cl_w = tgt_w[is_clade]

        if cl_b.numel() > 0:
            pred_y, sig, log_sig = model.predict_evo_clade(eta_evo[cl_b], cl_sid)
            pred_y_adj = pred_y + m_evo_sum[cl_b]
            scaled_err = (pred_y_adj - cl_y) / sig
            per_t = F.huber_loss(scaled_err, torch.zeros_like(scaled_err), delta=1.5, reduction="none") + 0.5 * log_sig
            l_clade = (per_t * cl_w).sum() / cl_w.sum().clamp_min(1.0)

        tgt_vec = batch["evo_tgt_vec"].float()
        tgt_obs = batch["evo_tgt_obs"]
        if has_vec is not None:
            vec_b = tgt_b[has_vec]
            vec_sid = tgt_sid[has_vec]
            vec_ts = tgt_ts[has_vec]
            tgt_vec = tgt_vec[has_vec]
            tgt_obs = tgt_obs[has_vec]
        else:
            vec_b, vec_sid, vec_ts = tgt_b, tgt_sid, tgt_ts
        if vec_b.numel() > 0 and tgt_obs.any():
            pred_vec = model.reconstruct_evo_vec(h_cls[vec_b], vec_sid, vec_ts).float()
            err_v = F.huber_loss(pred_vec, tgt_vec, delta=1.0, reduction="none")
            obs_f = tgt_obs.float()
            l_aux_evo = (err_v * obs_f).sum() / obs_f.sum().clamp_min(1.0)

    l_aux_bio = h_cls.new_zeros((), dtype=torch.float32)
    bio_b = batch.get("bio_tgt_b")
    if bio_b is not None and bio_b.numel() > 0:
        bio_fam = batch["bio_tgt_fam"]
        bio_val = batch["bio_tgt_val"].float()
        bio_obs = batch["bio_tgt_obs"]
        if bio_obs.any():
            pred_bio = model.reconstruct_biophys_vec(h_cls[bio_b], bio_fam).float()
            err_b = F.huber_loss(pred_bio, bio_val, delta=1.0, reduction="none")
            b_obs_f = bio_obs.float()
            l_aux_bio = (err_b * b_obs_f).sum() / b_obs_f.sum().clamp_min(1.0)

    l_sig = sigreg_loss(h_cls)
    l_scale = h_cls.new_zeros((), dtype=torch.float32)
    eta_std_val = 0.0
    if eta_evo.numel() >= 8:
        # Smooth sqrt(var + eps) avoids infinite gradient when batch variance is near zero
        eta_sd = torch.sqrt(eta_evo.var(unbiased=False) + 1e-6)
        eta_std_val = float(eta_sd.detach())
        l_scale = 0.01 * (eta_evo.mean().pow(2) + (eta_sd - 1.0).pow(2))

    l_aux = l_aux_evo + 0.5 * l_aux_bio
    total = l_clade + lambda_aux * l_aux + lambda_sigreg * l_sig + l_scale + l_nuis
    metrics = {
        "loss": float(total.detach()),
        "clade": float(l_clade.detach()),
        "aux_evo": float(l_aux_evo.detach()),
        "aux_bio": float(l_aux_bio.detach()),
        "sigreg": float(l_sig.detach()),
        "eta_std": eta_std_val,
        "nuis": float(l_nuis.detach()),
    }
    return total, metrics


def route_het_thermo_loss(
    model: PrincipiaModel,
    rh_batch: dict[str, torch.Tensor],
    *,
    lambda_sigreg: float = 0.02,
    lambda_nuis_l2: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Disentangled `eta_route_head` (3 route thermos) + `eta_het_head` (4 het/complex thermos) loss (0 pert, 0 SL)."""
    enc = model.encode(rh_batch, mask_live_cell=True)
    h_cls = enc["h_cls"]
    eta_route = model.predict_eta_route(h_cls).float()
    eta_het = model.predict_eta_het(h_cls).float()

    m_a, m_b = model.predict_gene_nuisance(rh_batch, include_cell=False)
    m_rt_a, m_rt_b = m_a[:, 1].float(), m_b[:, 1].float()
    m_ht_a, m_ht_b = m_a[:, 2].float(), m_b[:, 2].float()
    m_rt_sum = m_rt_a + m_rt_b
    m_ht_sum = m_ht_a + m_ht_b

    z0 = h_cls.new_zeros((), dtype=torch.float32)
    l_route = z0
    rt_b = rh_batch["route_tgt_b"]
    if rt_b.numel() > 0:
        pred_r, sig_r, lsig_r = model.predict_route_thermo(eta_route[rt_b], rh_batch["route_tgt_tid"])
        err_r = (pred_r + m_rt_sum[rt_b] - rh_batch["route_tgt_y"].float()) / sig_r
        per_r = F.huber_loss(err_r, torch.zeros_like(err_r), delta=1.5, reduction="none") + 0.5 * lsig_r
        rw = rh_batch["route_tgt_w"].float()
        l_route = (per_r * rw).sum() / rw.sum().clamp_min(1.0)

    l_het = z0
    ht_b = rh_batch["het_tgt_b"]
    if ht_b.numel() > 0:
        pred_h, sig_h, lsig_h = model.predict_het_thermo(eta_het[ht_b], rh_batch["het_tgt_tid"])
        err_h = (pred_h + m_ht_sum[ht_b] - rh_batch["het_tgt_y"].float()) / sig_h
        per_h = F.huber_loss(err_h, torch.zeros_like(err_h), delta=1.5, reduction="none") + 0.5 * lsig_h
        hw = rh_batch["het_tgt_w"].float()
        l_het = (per_h * hw).sum() / hw.sum().clamp_min(1.0)

    l_scale = z0
    if eta_route.numel() >= 8:
        rsd = torch.sqrt(eta_route.var(unbiased=False) + 1e-6)
        l_scale = l_scale + 0.01 * (eta_route.mean().pow(2) + (rsd - 1.0).pow(2))
    if eta_het.numel() >= 8:
        hsd = torch.sqrt(eta_het.var(unbiased=False) + 1e-6)
        l_scale = l_scale + 0.01 * (eta_het.mean().pow(2) + (hsd - 1.0).pow(2))

    l_nuis = lambda_nuis_l2 * (
        m_rt_a.pow(2).mean() + m_rt_b.pow(2).mean() + m_ht_a.pow(2).mean() + m_ht_b.pow(2).mean()
    )
    l_sig = sigreg_loss(h_cls) if lambda_sigreg > 0.0 else z0
    total = l_route + 0.35 * l_het + lambda_sigreg * l_sig + l_scale + l_nuis
    return total, {"route": float(l_route.detach()), "het": float(l_het.detach())}


def para_struct_thermo_loss(
    model: PrincipiaModel,
    para_batch: dict[str, torch.Tensor],
    *,
    lambda_sigreg: float = 0.02,
    lambda_nuis_l2: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Cross-modal masked structural backup redundancy loss onto `eta_para_head` (5 thermos, TWFE slot 3, 0 pert, 0 SL)."""
    enc = model.encode(para_batch, mask_live_cell=True)
    h_cls = enc["h_cls"]
    eta_para = model.predict_eta_para(h_cls).float()

    m_a, m_b = model.predict_gene_nuisance(para_batch, include_cell=False)
    m_pa_a, m_pa_b = m_a[:, 3].float(), m_b[:, 3].float()
    m_pa_sum = m_pa_a + m_pa_b
    l_nuis = lambda_nuis_l2 * (m_pa_a.pow(2).mean() + m_pa_b.pow(2).mean())

    tgt_b = para_batch["para_tgt_b"]
    l_para = h_cls.new_zeros((), dtype=torch.float32)
    if tgt_b.numel() > 0:
        tgt_tid = para_batch["para_tgt_tid"]
        tgt_y = para_batch["para_tgt_y"].float()
        tgt_w = para_batch["para_tgt_w"].float()
        pred_y, sig, log_sig = model.predict_para_thermo(eta_para[tgt_b], tgt_tid)
        scaled_err = (pred_y + m_pa_sum[tgt_b] - tgt_y) / sig
        per_t = F.huber_loss(scaled_err, torch.zeros_like(scaled_err), delta=1.5, reduction="none") + 0.5 * log_sig
        l_para = (per_t * tgt_w).sum() / tgt_w.sum().clamp_min(1.0)

    l_sig = sigreg_loss(h_cls) if lambda_sigreg > 0.0 else h_cls.new_zeros((), dtype=torch.float32)
    l_scale = h_cls.new_zeros((), dtype=torch.float32)
    para_std_val = 0.0
    if eta_para.numel() >= 8:
        p_sd = torch.sqrt(eta_para.var(unbiased=False) + 1e-6)
        para_std_val = float(p_sd.detach())
        l_scale = 0.01 * (eta_para.mean().pow(2) + (p_sd - 1.0).pow(2))

    total = l_para + lambda_sigreg * l_sig + l_scale + l_nuis
    return total, {"para_thermo": float(l_para.detach()), "eta_para_std": para_std_val}


# ---------------------------------------------------------------------------
# Stage 2: Principia-Base (3 Disentangled Pert Heads + Cis-Clean Viability + Recoil + Stage-1 Replay)
# ---------------------------------------------------------------------------


def base_pert_thermo_loss(
    model: PrincipiaModel,
    pert_batch: dict[str, torch.Tensor],
    *,
    pert_assay_drop_p: float = 0.50,
    lambda_sigreg: float = 0.02,
    lambda_nuis_l2: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Routed 24-thermometer masked single-perturbation loss across `eta_cliff`, `eta_coess`, & `eta_recoil` (0 SL)."""
    enc = model.encode(pert_batch, pert_assay_drop_p=pert_assay_drop_p, zero_lineage_emb=True, mask_live_cell=True)
    h_cls = enc["h_cls"]
    eta_cliff = model.predict_eta_cliff(h_cls).float()
    eta_coess = model.predict_eta_coess(h_cls).float()
    eta_recoil = model.predict_eta_recoil(h_cls).float()

    # Training-only TWFE single-gene additive marginal absorbers (slots 4, 5, 6; discarded at inference!)
    m_a, m_b = model.predict_gene_nuisance(pert_batch, include_cell=False)
    m_sum_by_h = (
        m_a[:, 4].float() + m_b[:, 4].float(),
        m_a[:, 5].float() + m_b[:, 5].float(),
        m_a[:, 6].float() + m_b[:, 6].float(),
    )
    l_nuis = lambda_nuis_l2 * (
        m_a[:, 4:7].float().pow(2).mean() + m_b[:, 4:7].float().pow(2).mean()
    )

    z0 = h_cls.new_zeros((), dtype=torch.float32)
    tgt_b = pert_batch["pert_tgt_b"]
    head_losses = [z0, z0, z0]
    if tgt_b.numel() > 0:
        tgt_hid = pert_batch["pert_tgt_hid"]
        tgt_tid = pert_batch["pert_tgt_tid"]
        tgt_y = pert_batch["pert_tgt_y"].float()
        tgt_w = pert_batch["pert_tgt_w"].float()
        etas = (eta_cliff, eta_coess, eta_recoil)
        for hid in (0, 1, 2):
            hm = tgt_hid == hid
            if not hm.any():
                continue
            hb = tgt_b[hm]
            pred_y, sig, log_sig = model.predict_pert_thermo(etas[hid][hb], tgt_tid[hm])
            pred_y_adj = pred_y + m_sum_by_h[hid][hb]
            scaled_err = (pred_y_adj - tgt_y[hm]) / sig
            per_t = F.huber_loss(scaled_err, torch.zeros_like(scaled_err), delta=1.5, reduction="none") + 0.5 * log_sig
            hw = tgt_w[hm]
            head_losses[hid] = (per_t * hw).sum() / hw.sum().clamp_min(1.0)

    l_scale = z0
    for ev in (eta_cliff, eta_coess, eta_recoil):
        if ev.numel() >= 8:
            esd = torch.sqrt(ev.var(unbiased=False) + 1e-6)
            l_scale = l_scale + 0.01 * (ev.mean().pow(2) + (esd - 1.0).pow(2))

    l_thermo = head_losses[0] + head_losses[1] + head_losses[2]
    l_sig = sigreg_loss(h_cls) if lambda_sigreg > 0.0 else z0
    total = l_thermo + lambda_sigreg * l_sig + l_scale + l_nuis
    return total, {
        "pert_thermo": float(l_thermo.detach()),
        "cliff": float(head_losses[0].detach()),
        "coess": float(head_losses[1].detach()),
        "recoil_t": float(head_losses[2].detach()),
    }


def base_counterfactual_loss(
    model: PrincipiaModel,
    viab_batch: dict[str, torch.Tensor],
    recoil_batch: dict[str, torch.Tensor] | None = None,
    evo_batch: dict[str, torch.Tensor] | None = None,
    pert_batch: dict[str, torch.Tensor] | None = None,
    para_batch: dict[str, torch.Tensor] | None = None,
    rh_batch: dict[str, torch.Tensor] | None = None,
    *,
    lambda_viab: float = 0.75,
    lambda_contrast: float = 2.5,
    lambda_recoil: float = 0.30,
    lambda_evo: float = 0.40,
    lambda_rh: float = 0.30,
    lambda_para: float = 0.35,
    lambda_pert: float = 1.0,
    pert_assay_drop_p: float = 0.50,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-perturbation 3-head thermometers + viability/within-lineage contrast + recoil + Stage-1 replay (0 SL)."""
    n_c = int(viab_batch["n_contrast_pairs"].item()) if "n_contrast_pairs" in viab_batch else 0
    dd_v = n_c > 0
    enc_v = model.encode(viab_batch, disable_dropout=dd_v)
    v_a, v_b = model.predict_viability(enc_v, disable_dropout=dd_v)
    v_a_f = v_a.float()
    v_b_f = v_b.float()

    tgt_a = viab_batch["viab_tgt_a"].float()
    obs_a = viab_batch["viab_obs_a"]
    tgt_b = viab_batch["viab_tgt_b"].float()
    obs_b = viab_batch["viab_obs_b"]

    l_viab = v_a_f.new_zeros(())
    num_v = v_a_f.new_zeros(())
    den_v = v_a_f.new_zeros(())
    if obs_a.any():
        num_v = num_v + F.huber_loss(v_a_f[obs_a], tgt_a[obs_a], delta=1.0, reduction="sum")
        den_v = den_v + obs_a.float().sum()
    if obs_b.any():
        num_v = num_v + F.huber_loss(v_b_f[obs_b], tgt_b[obs_b], delta=1.0, reduction="sum")
        den_v = den_v + obs_b.float().sum()
    if den_v > 0:
        l_viab = num_v / den_v

    l_contrast = v_a_f.new_zeros(())
    if n_c > 0:
        pred_diff = v_b_f[0 : 2 * n_c : 2] - v_b_f[1 : 2 * n_c : 2]
        true_diff = tgt_b[0 : 2 * n_c : 2] - tgt_b[1 : 2 * n_c : 2]
        l_contrast = F.huber_loss(pred_diff, true_diff, delta=1.0)

    l_recoil = v_a_f.new_zeros(())
    if recoil_batch is not None and lambda_recoil > 0.0:
        enc_r = model.encode(recoil_batch, pert_assay_drop_p=pert_assay_drop_p)
        r_ab, r_ba = model.predict_recoil(enc_r)
        rab_obs = recoil_batch["recoil_obs_ab"]
        rba_obs = recoil_batch["recoil_obs_ba"]
        r_num = v_a_f.new_zeros(())
        r_den = v_a_f.new_zeros(())
        if rab_obs.any():
            r_num = r_num + F.huber_loss(
                r_ab.float()[rab_obs], recoil_batch["recoil_tgt_ab"].float()[rab_obs], delta=1.0, reduction="sum"
            )
            r_den = r_den + rab_obs.float().sum()
        if rba_obs.any():
            r_num = r_num + F.huber_loss(
                r_ba.float()[rba_obs], recoil_batch["recoil_tgt_ba"].float()[rba_obs], delta=1.0, reduction="sum"
            )
            r_den = r_den + rba_obs.float().sum()
        if r_den > 0:
            l_recoil = r_num / r_den

    l_pert = v_a_f.new_zeros(())
    pert_m = {"pert_thermo": 0.0, "cliff": 0.0, "coess": 0.0, "recoil_t": 0.0}
    if pert_batch is not None and lambda_pert > 0.0:
        l_pert, pert_m = base_pert_thermo_loss(
            model, pert_batch, pert_assay_drop_p=pert_assay_drop_p
        )

    l_evo = v_a_f.new_zeros(())
    if evo_batch is not None and lambda_evo > 0.0:
        l_evo, _ = evo_masked_clade_loss(model, evo_batch, lambda_aux=0.15, lambda_sigreg=0.02)

    l_rh = v_a_f.new_zeros(())
    if rh_batch is not None and lambda_rh > 0.0:
        l_rh, _ = route_het_thermo_loss(model, rh_batch, lambda_sigreg=0.02)

    l_para = v_a_f.new_zeros(())
    if para_batch is not None and lambda_para > 0.0:
        l_para, _ = para_struct_thermo_loss(model, para_batch, lambda_sigreg=0.02)

    total = (
        lambda_pert * l_pert
        + lambda_viab * (l_viab + lambda_contrast * l_contrast)
        + lambda_recoil * l_recoil
        + lambda_evo * l_evo
        + lambda_rh * l_rh
        + lambda_para * l_para
    )
    metrics = {
        "loss": float(total.detach()),
        "cliff": float(pert_m["cliff"]),
        "coess": float(pert_m["coess"]),
        "rec_t": float(pert_m["recoil_t"]),
        "viab": float(l_viab.detach()),
        "contrast": float(l_contrast.detach()),
        "recoil": float(l_recoil.detach()),
        "evo": float(l_evo.detach()),
        "rh": float(l_rh.detach()),
        "para": float(l_para.detach()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Stage 3: Principia (Combinatorial Debiased Ordinal + Contrastive Losses)
# ---------------------------------------------------------------------------


def cumulative_link_nll(
    scores: torch.Tensor,
    gi_class: torch.Tensor,
    tau_buf: torch.Tensor,
    tau_sl: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact log-space 3-class cumulative-link ordinal NLL (`SL > Neutral > Buffering`).

    Uses exact algebraic log-probabilities with zero clamping so strongly misclassified examples
    retain clean non-vanishing gradients:
      - SL (+1):        -log sigmoid(s - tau_sl)
      - Buffering (-1): -log sigmoid(tau_buf - s)
      - Neutral (0):    -[log sigmoid(tau_sl - s) + log sigmoid(s - tau_buf) + log(1 - exp(-(tau_sl - tau_buf)))]
    """
    s = scores.float()
    if s.numel() == 0:
        return s.new_zeros((), dtype=torch.float32)
    tb, ts = tau_buf.float(), tau_sl.float()
    gap = (ts - tb).clamp_min(1e-4)

    loss_sl = -F.logsigmoid(s - ts)
    loss_buf = -F.logsigmoid(tb - s)
    log_gap_term = torch.log((-torch.expm1(-gap)).clamp_min(1e-12))
    loss_neu = -(F.logsigmoid(ts - s) + F.logsigmoid(s - tb) + log_gap_term)

    loss = torch.where(gi_class > 0, loss_sl, torch.where(gi_class < 0, loss_buf, loss_neu))
    if weights is not None:
        return (loss * weights.float()).sum() / weights.float().sum().clamp_min(1e-6)
    return loss.mean()


def _caliper_weights(
    cov_a: torch.Tensor,
    mask_a: torch.Tensor,
    cov_b: torch.Tensor,
    mask_b: torch.Tensor,
    sigma: float = 0.65,
) -> torch.Tensor:
    """Soft Gaussian caliper weights matching SLB's `(fit_min, fit_max, expr_min)` controls."""
    both = mask_a[:, None, :] & mask_b[None, :, :]
    diff = torch.where(
        both,
        cov_a[:, None, :] - cov_b[None, :, :],
        torch.zeros(1, device=cov_a.device, dtype=cov_a.dtype),
    )
    cnt = both.float().sum(dim=-1)
    d2 = (diff * diff).sum(dim=-1) / cnt.clamp_min(1.0)
    return torch.where(cnt > 0, torch.exp(-0.5 * d2 / (sigma * sigma)), torch.ones_like(d2))


def caliper_pathway_loss(
    scores: torch.Tensor,
    gi_class: torch.Tensor,
    species_id: torch.Tensor,
    is_paralog: torch.Tensor,
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
    screen: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-species (preferring same-screen `(source, context)`) caliper-matched SL vs Neutral ranking loss."""
    losses = []
    non_para = ~is_paralog
    for sp in torch.unique(species_id):
        m = (species_id == sp) & non_para
        pos_idx = torch.nonzero(m & (gi_class == 1), as_tuple=False).squeeze(-1)[:48]
        neg_idx = torch.nonzero(m & (gi_class == 0), as_tuple=False).squeeze(-1)[:48]
        if pos_idx.numel() > 0 and neg_idx.numel() > 0:
            diff = scores[pos_idx].float()[:, None] - scores[neg_idx].float()[None, :]
            pair_loss = F.softplus(-diff + 0.5)
            same_screen = screen[pos_idx][:, None] == screen[neg_idx][None, :] if screen is not None else None
            use_screen = same_screen is not None and bool(same_screen.any().item())
            if cov is not None and cov_mask is not None:
                w = _caliper_weights(
                    cov[pos_idx].float(), cov_mask[pos_idx], cov[neg_idx].float(), cov_mask[neg_idx], sigma=0.50
                )
                if use_screen:
                    w = w * same_screen.to(w.dtype)
                w_sum = w.sum()
                if bool(w_sum > 0):
                    losses.append((pair_loss * w).sum() / w_sum)
                else:
                    losses.append(pair_loss[same_screen].mean() if use_screen else pair_loss.mean())
            elif use_screen:
                losses.append(pair_loss[same_screen].mean())
            else:
                losses.append(pair_loss.mean())
    if not losses:
        return scores.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def matched_polarity_loss(
    scores: torch.Tensor,
    gi_class: torch.Tensor,
    species_id: torch.Tensor,
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
    screen: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-species (preferring same-screen) caliper-matched logistic ranking of SL (+1) over Buffering (-1)."""
    losses = []
    for sp in torch.unique(species_id):
        m = species_id == sp
        pos_idx = torch.nonzero(m & (gi_class > 0), as_tuple=False).squeeze(-1)[:64]
        buf_idx = torch.nonzero(m & (gi_class < 0), as_tuple=False).squeeze(-1)[:64]
        if pos_idx.numel() > 0 and buf_idx.numel() > 0:
            diff = scores[pos_idx].float()[:, None] - scores[buf_idx].float()[None, :]
            pair_loss = F.softplus(-diff + 0.5)
            same_screen = screen[pos_idx][:, None] == screen[buf_idx][None, :] if screen is not None else None
            use_screen = same_screen is not None and bool(same_screen.any().item())
            if cov is not None and cov_mask is not None:
                w = _caliper_weights(
                    cov[pos_idx].float(), cov_mask[pos_idx], cov[buf_idx].float(), cov_mask[buf_idx]
                )
                if use_screen:
                    w = w * same_screen.to(w.dtype)
                w_sum = w.sum()
                if bool(w_sum > 0):
                    losses.append((pair_loss * w).sum() / w_sum)
                else:
                    losses.append(pair_loss[same_screen].mean() if use_screen else pair_loss.mean())
            elif use_screen:
                losses.append(pair_loss[same_screen].mean())
            else:
                losses.append(pair_loss.mean())
    if not losses:
        return scores.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def context_switch_loss(
    scores: torch.Tensor,
    gi_class: torch.Tensor | None = None,
    ctx_group: torch.Tensor | None = None,
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact 2x2 Pair x Context double-difference contrast loss on quartets reshaped as `(M, 4)`.

    Quartet slots: `0=(p1, c1)` (`gi_hi`), `1=(p1, c2)` (`gi_lo`), `2=(p2, c1)` (control), `3=(p2, c2)`.
    `diff_2x2 = (s0 - s1) - (s2 - s3)` cancels BOTH additive pair constants `g(p)` and additive
    cell-line prevalence shifts `h(c)` identically.
    """
    m = scores.shape[0] // 4
    if m == 0:
        return scores.new_zeros((), dtype=torch.float32)
    s = scores[: 4 * m].float().view(m, 4)
    diff_2x2 = (s[:, 0] - s[:, 1]) - (s[:, 2] - s[:, 3])
    pair_loss = F.softplus(-diff_2x2 + 0.35)

    w = torch.ones(m, device=s.device, dtype=torch.float32)
    if gi_class is not None and gi_class.numel() >= 4 * m:
        g = gi_class[: 4 * m].view(m, 4)
        valid = g[:, 0] > g[:, 1]
        w = w * valid.float()

    if cov is not None and cov_mask is not None:
        cq = cov[: 4 * m].float().view(m, 4, -1)
        mq = cov_mask[: 4 * m].bool().view(m, 4, -1)
        sigma = 0.75

        def _pw(i: int, j: int) -> torch.Tensor:
            both = mq[:, i] & mq[:, j]
            diff = torch.where(both, cq[:, i] - cq[:, j], torch.zeros_like(cq[:, i]))
            cnt = both.float().sum(dim=-1)
            d2 = (diff * diff).sum(dim=-1) / cnt.clamp_min(1.0)
            return torch.where(cnt > 0, torch.exp(-0.5 * d2 / (sigma * sigma)), torch.ones_like(d2))

        w = w * _pw(0, 1) * _pw(2, 3)

    l_rank = (pair_loss * w).sum() / w.sum().clamp_min(1e-6)
    # Center within context pairs `{0, 2}` and `{1, 3}` so `s_ctx` stays anchored without penalizing `h(c)` offsets
    c1_mean = 0.5 * (s[:, 0] + s[:, 2])
    c2_mean = 0.5 * (s[:, 1] + s[:, 3])
    s_centered = torch.stack(
        [s[:, 0] - c1_mean, s[:, 1] - c2_mean, s[:, 2] - c1_mean, s[:, 3] - c2_mean], dim=-1
    )
    l_center = 1e-3 * s_centered.pow(2).mean()
    return l_rank + l_center


def l2_sp_loss(
    named_params,
    ref_params: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Parameter-count-normalized L2-SP penalty `mean(||p - ref_p||^2)` over parameters in `ref_params`."""
    items = named_params.items() if isinstance(named_params, dict) else named_params
    total: torch.Tensor | None = None
    total_elems = 0
    for name, p in items:
        ref = ref_params.get(name)
        if ref is None:
            continue
        term = (p.float() - ref.to(device=p.device, dtype=torch.float32)).pow(2).sum()
        total = term if total is None else total + term
        total_elems += p.numel()
    if total is not None:
        return total / float(max(total_elems, 1))
    for ref in ref_params.values():
        return ref.float().new_zeros(())
    return torch.zeros((), dtype=torch.float32)


def paralog_contrast_loss(
    scores: torch.Tensor,
    gi_class: torch.Tensor,
    og_group: torch.Tensor,
    cov: torch.Tensor | None = None,
    cov_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-orthogroup caliper-matched ranking loss pushing SL paralogs above neutral paralogs."""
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
    scores: torch.Tensor,
    z_epistasis: torch.Tensor,
    gi_class: torch.Tensor | None = None,
) -> torch.Tensor:
    """4-cycle marginal cancellation: `(ab + cd) - (ad + cb)` cancels all single-gene shortcuts."""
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
        delta_g = (g[:, 0] + g[:, 1]) - (g[:, 2] + g[:, 3])
        nz = delta_g != 0
        if nz.any():
            sgn = delta_g[nz].sign().float()
            loss = loss + F.softplus(-pred_cyc[nz] * sgn + 0.5).mean()
    return loss


def anchor_pathway_loss(
    scores_anc: torch.Tensor,
    gi_anc: torch.Tensor,
    cov_anc: torch.Tensor | None = None,
    cov_mask_anc: torch.Tensor | None = None,
    sigma: float = 0.60,
) -> torch.Tensor:
    """Direct caliper-weighted pairwise ranking on shared-anchor non-paralog `(A, B_SL) vs (A, B_Neu)` pairs.

    Because both rows share the exact same anchor gene `A`, screen, and context, `g(A)` cancels
    identically and caliper weights match `B_SL` vs `B_Neu` on fitness/expression!
    """
    m = scores_anc.shape[0] // 2
    if m == 0:
        return scores_anc.new_zeros((), dtype=torch.float32)
    s_hi = scores_anc[0 : 2 * m : 2].float()
    s_lo = scores_anc[1 : 2 * m : 2].float()
    g_hi = gi_anc[0 : 2 * m : 2]
    g_lo = gi_anc[1 : 2 * m : 2]
    valid = (g_hi == 1) & (g_lo == 0)
    if not valid.any():
        return scores_anc.new_zeros((), dtype=torch.float32)
    pair_loss = F.softplus(-(s_hi - s_lo) + 0.5)
    if cov_anc is not None and cov_mask_anc is not None:
        c_hi = cov_anc[0 : 2 * m : 2].float()
        c_lo = cov_anc[1 : 2 * m : 2].float()
        m_hi = cov_mask_anc[0 : 2 * m : 2]
        m_lo = cov_mask_anc[1 : 2 * m : 2]
        both = m_hi & m_lo
        diff = torch.where(both, c_hi - c_lo, torch.zeros_like(c_hi))
        cnt = both.float().sum(dim=-1)
        d2 = (diff * diff).sum(dim=-1) / cnt.clamp_min(1.0)
        w = torch.where(cnt > 0, torch.exp(-0.5 * d2 / (sigma * sigma)), torch.ones_like(d2)) * valid.float()
        return (pair_loss * w).sum() / w.sum().clamp_min(1e-6)
    return pair_loss[valid].mean()


def full_combinatorial_loss(
    scores_main: torch.Tensor,
    gi_main: torch.Tensor,
    sp_main: torch.Tensor,
    is_para_main: torch.Tensor,
    w_main: torch.Tensor,
    cov_main: torch.Tensor,
    cov_mask_main: torch.Tensor,
    tau_buf: torch.Tensor,
    tau_sl: torch.Tensor,
    *,
    nuisance_main: torch.Tensor | None = None,
    nuisance_reg: torch.Tensor | None = None,
    screen_main: torch.Tensor | None = None,
    scores_pol: torch.Tensor | None = None,
    gi_pol: torch.Tensor | None = None,
    sp_pol: torch.Tensor | None = None,
    cov_pol: torch.Tensor | None = None,
    cov_mask_pol: torch.Tensor | None = None,
    screen_pol: torch.Tensor | None = None,
    scores_anc_pth: torch.Tensor | None = None,
    gi_anc_pth: torch.Tensor | None = None,
    cov_anc_pth: torch.Tensor | None = None,
    cov_mask_anc_pth: torch.Tensor | None = None,
    scores_cyc: torch.Tensor | None = None,
    z_epi_cyc: torch.Tensor | None = None,
    gi_cyc: torch.Tensor | None = None,
    scores_ctx: torch.Tensor | None = None,
    gi_ctx: torch.Tensor | None = None,
    ctx_group: torch.Tensor | None = None,
    cov_ctx: torch.Tensor | None = None,
    cov_mask_ctx: torch.Tensor | None = None,
    scores_para: torch.Tensor | None = None,
    gi_para: torch.Tensor | None = None,
    og_group: torch.Tensor | None = None,
    cov_para: torch.Tensor | None = None,
    cov_mask_para: torch.Tensor | None = None,
    lambda_ord: float = 0.20,
    lambda_cyc: float = 1.00,
    lambda_pth: float = 1.20,
    lambda_pol: float = 1.00,
    lambda_ctx: float = 2.00,
    lambda_par: float = 0.80,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified TWFE-debiased combinatorial objective for `Principia` (ZERO linear bypasses or residual crushing).

    - Raw unmatched `ord` NLL receives `scores_main + m_sl(A) + m_sl(B)` so single-gene marginal shortcuts
      are absorbed by the discarded TWFE head.
    - All five debiased contrastive losses (`cyc`, `anchor_pth`, `pol`, `ctx`, `par`) supervise `scores` directly!
    """
    logits_ord = scores_main.float() + nuisance_main.float() if nuisance_main is not None else scores_main.float()
    l_ord = cumulative_link_nll(logits_ord, gi_main, tau_buf, tau_sl, weights=w_main)

    l_pth_main = caliper_pathway_loss(
        scores_main, gi_main, sp_main, is_para_main, cov_main, cov_mask_main, screen_main
    )
    if scores_anc_pth is not None and gi_anc_pth is not None and scores_anc_pth.numel() >= 2:
        l_pth_anc = anchor_pathway_loss(scores_anc_pth, gi_anc_pth, cov_anc_pth, cov_mask_anc_pth)
        l_pth = 0.70 * l_pth_anc + 0.30 * l_pth_main
    else:
        l_pth = l_pth_main

    if (
        scores_pol is not None
        and gi_pol is not None
        and sp_pol is not None
        and cov_pol is not None
        and cov_mask_pol is not None
        and scores_pol.numel() > 0
    ):
        screen_all = (
            torch.cat([screen_main, screen_pol], dim=0)
            if screen_main is not None and screen_pol is not None
            else None
        )
        l_pol = matched_polarity_loss(
            torch.cat([scores_main, scores_pol], dim=0),
            torch.cat([gi_main, gi_pol], dim=0),
            torch.cat([sp_main, sp_pol], dim=0),
            torch.cat([cov_main, cov_pol], dim=0),
            torch.cat([cov_mask_main, cov_mask_pol], dim=0),
            screen_all,
        )
    else:
        l_pol = matched_polarity_loss(scores_main, gi_main, sp_main, cov_main, cov_mask_main, screen_main)

    z0 = scores_main.new_zeros((), dtype=torch.float32)
    l_cyc = cycle_oe_loss(scores_cyc, z_epi_cyc, gi_cyc) if (scores_cyc is not None and z_epi_cyc is not None) else z0
    l_ctx = (
        context_switch_loss(scores_ctx, gi_ctx, ctx_group, cov_ctx, cov_mask_ctx)
        if (scores_ctx is not None and scores_ctx.numel() >= 4)
        else z0
    )
    l_par = (
        paralog_contrast_loss(scores_para, gi_para, og_group, cov_para, cov_mask_para)
        if (scores_para is not None and gi_para is not None and og_group is not None)
        else z0
    )
    l_nuis = nuisance_reg.float() if nuisance_reg is not None else z0

    total = (
        lambda_ord * l_ord
        + lambda_cyc * l_cyc
        + lambda_pth * l_pth
        + lambda_pol * l_pol
        + lambda_ctx * l_ctx
        + lambda_par * l_par
        + l_nuis
    )
    metrics = {
        "loss": float(total.detach()),
        "ord": float(l_ord.detach()),
        "cyc": float(l_cyc.detach()),
        "pth": float(l_pth.detach()),
        "pol": float(l_pol.detach()),
        "ctx": float(l_ctx.detach()),
        "par": float(l_par.detach()),
        "nuis": float(l_nuis.detach()),
    }
    return total, metrics
