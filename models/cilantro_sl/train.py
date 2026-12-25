"""Training, split-conformal calibration, and CLI runner for CILANTRO-SL."""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from _common import (
    CalibratedPrediction,
    SignedPairEpochSampler,
    get_device,
    run_standard_tracks,
    standardize_screen_epistasis,
)
from cilantro_sl.model import CilantroSLNet, CilantroStore, FoldFeaturePack


class _Stage1ViabilityDataset:
    """Strictly training-orthogroup `(cell_line, gene)` Chronos viability targets for Stage 1."""

    def __init__(self, pack: FoldFeaturePack) -> None:
        store = pack.store
        self.tr_dm_gidx = np.flatnonzero(pack.fit_mask & store.has_dm).astype(np.int32)
        self.dm_cols = pack.dm_to_hc_cols
        self.hc_rows = pack.dm_to_hc_rows
        self.n_genes = len(self.tr_dm_gidx)
        self.n_cells = len(self.dm_cols)

        if self.n_genes == 0 or self.n_cells == 0:
            self.fin_mask = np.zeros((0, 0), dtype=bool)
            self.y_viab = np.zeros((0, 0), dtype=np.float32)
            self.y_delta = np.zeros((0, 0), dtype=np.float32)
            return

        y_raw = store.dm_raw[self.tr_dm_gidx][:, self.dm_cols]
        fin = np.isfinite(y_raw)
        if not fin.any():
            self.n_genes = 0
            self.fin_mask = np.zeros((0, 0), dtype=bool)
            self.y_viab = np.zeros((0, 0), dtype=np.float32)
            self.y_delta = np.zeros((0, 0), dtype=np.float32)
            return

        y_mu = float(y_raw[fin].mean(dtype=np.float64))
        y_sd = max(float(y_raw[fin].std(dtype=np.float64)), 1e-4)
        gene_mu = store.dm_stats[self.tr_dm_gidx, 0:1]
        delta_raw = y_raw - gene_mu
        d_sd = max(float(delta_raw[fin].std(dtype=np.float64)), 1e-4)

        self.fin_mask = fin
        self.y_viab = np.where(fin, np.clip((y_raw - y_mu) / y_sd, -6.0, 6.0), 0.0).astype(np.float32)
        self.y_delta = np.where(fin, np.clip(delta_raw / d_sd, -6.0, 6.0), 0.0).astype(np.float32)

    @property
    def ready(self) -> bool:
        return self.n_genes >= 2 and self.n_cells >= 2

    def batch_loss(
        self,
        net: CilantroSLNet,
        pack: FoldFeaturePack,
        loc_g: np.ndarray,
        rng: np.random.Generator,
        cells_per_batch: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Compute leave-cells-out Stage 1 viability + cross-modal auxiliary loss."""
        bc = min(cells_per_batch, self.n_cells)
        loc_c = rng.choice(self.n_cells, size=bc, replace=False)
        dm_cols_b = self.dm_cols[loc_c]
        hc_rows_b = self.hc_rows[loc_c]
        g_slots = self.tr_dm_gidx[loc_g]

        mask_np = self.fin_mask[loc_g][:, loc_c]
        if not mask_np.any():
            return None

        bg = len(g_slots)
        omics_np = pack.extract_gene_cell_omics_grid(hc_rows_b, g_slots).reshape(bg * bc, -1)

        bank = pack.bank
        g_t = torch.from_numpy(g_slots.astype(np.int64)).to(device)
        dm_cols_t = torch.from_numpy(dm_cols_b.astype(np.int64)).to(device)
        hc_rows_t = torch.from_numpy(hc_rows_b.astype(np.int64)).to(device)
        omics_t = torch.from_numpy(omics_np).to(device)

        yt_v = torch.from_numpy(self.y_viab[loc_g][:, loc_c].reshape(-1)).to(device)
        yt_d = torch.from_numpy(self.y_delta[loc_g][:, loc_c].reshape(-1)).to(device)
        yt_m = torch.from_numpy(mask_np.reshape(-1)).to(device)

        # Strict leave-cells-out DepMap masking + random 20% cell dropout + 50% full-branch drop
        dm_in = bank.dm[g_t].clone()
        dm_in[:, dm_cols_t] = 0.0
        dm_in = dm_in * (torch.rand_like(dm_in) >= 0.20).float()

        embs, masks = net.viab_enc.encode_gene_modalities(
            bank,
            g_t,
            dm_override=dm_in,
            drop_dm_prob=0.50,
            modality_dropout=0.15,
        )
        e_gf, e_gx, e_k5, e_rp, _, _ = embs

        exp_embs = tuple(e.repeat_interleave(bc, dim=0) for e in embs)
        exp_masks = masks.repeat_interleave(bc, dim=0)
        exp_cstate = bank.cell_state[hc_rows_t].repeat(bg, 1)

        _, viab_pred = net.viab_enc.modulate_viability(exp_embs, exp_masks, exp_cstate, omics_t)
        loss_v = F.smooth_l1_loss(viab_pred[yt_m, 0], yt_v[yt_m])
        loss_d = F.smooth_l1_loss(viab_pred[yt_m, 1], yt_d[yt_m])
        loss = loss_v + 0.65 * loss_d

        # Cross-modal auxiliary targets without target-modality leakage
        pred_dm_st = net.viab_enc.aux_dm_stats_head(torch.cat([e_gf, e_gx, e_k5, e_rp], dim=-1))
        loss_dm_st = F.smooth_l1_loss(pred_dm_st, bank.meta[g_t, :3])
        loss = loss + 0.25 * loss_dm_st

        pred_rep = net.viab_enc.aux_rep_norm_head(torch.cat([e_gf, e_gx], dim=-1))
        flags_g = bank.has_flags[g_t]
        k_has = flags_g[:, 2] > 0.5
        r_has = flags_g[:, 3] > 0.5
        if k_has.any():
            loss = loss + 0.10 * F.smooth_l1_loss(pred_rep[k_has, 0], bank.meta[g_t[k_has], 3])
        if r_has.any():
            loss = loss + 0.05 * F.smooth_l1_loss(pred_rep[r_has, 1], bank.meta[g_t[r_has], 4])
        return loss


def _pretrain_viability(
    net: CilantroSLNet,
    pack: FoldFeaturePack,
    s1_data: _Stage1ViabilityDataset,
    rng: np.random.Generator,
    device: torch.device,
    *,
    epochs: int,
    gene_batch_size: int,
    cells_per_batch: int,
) -> None:
    if not s1_data.ready or epochs <= 0:
        return
    opt = torch.optim.AdamW(net.viab_enc.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    net.train()
    for _ in range(epochs):
        perm = rng.permutation(s1_data.n_genes)
        for s0 in range(0, s1_data.n_genes, gene_batch_size):
            loc_g = perm[s0 : s0 + gene_batch_size]
            if len(loc_g) < 2:
                continue
            loss = s1_data.batch_loss(net, pack, loc_g, rng, cells_per_batch, device)
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.viab_enc.parameters(), 2.0)
            opt.step()
        sched.step()


def _predict_raw(
    net: CilantroSLNet,
    pack: FoldFeaturePack,
    df_in: pl.DataFrame,
    device: torch.device,
) -> np.ndarray:
    """Chunked inference reading only `(gene_a, gene_b, context)`."""
    net.eval()
    bank = pack.bank
    n_rows = len(df_in)
    out_p = np.empty(n_rows, dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, n_rows, 8192):
            sub = df_in.slice(s0, min(8192, n_rows - s0))
            ia_s, ib_s, hc_s, pf_s, cf_s, oa_s, ob_s = pack.extract_pair_arrays(sub, fit_scaler=False)
            o = net.forward_pair(
                bank,
                torch.from_numpy(ia_s.astype(np.int64)).to(device),
                torch.from_numpy(ib_s.astype(np.int64)).to(device),
                torch.from_numpy(hc_s.astype(np.int64)).to(device),
                torch.from_numpy(oa_s).to(device),
                torch.from_numpy(ob_s).to(device),
                torch.from_numpy(pf_s).to(device),
                torch.from_numpy(cf_s).to(device),
                modality_dropout=0.0,
            )
            raw_b = (o[:, 0] + 0.45 * o[:, 1] + 0.25 * o[:, 2]).detach().cpu().numpy()
            out_p[s0 : s0 + len(sub)] = raw_b.astype(np.float64)
    return out_p


def _fit_predict_inner(
    store: CilantroStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    seed: int,
    device: torch.device,
    *,
    stage1_epochs: int,
    stage1_gene_batch: int,
    stage1_cells_per_batch: int,
    stage2_epochs: int,
    warmup_epochs: int,
    neg_per_pos: float,
    batch_size: int,
) -> np.ndarray | CalibratedPrediction:
    rng = np.random.default_rng(seed)

    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    pack = FoldFeaturePack(store, tr_genes, device)
    s1_data = _Stage1ViabilityDataset(pack)

    bank = pack.bank
    net = CilantroSLNet(
        d_gf=bank.gf.shape[1],
        d_gx=bank.gx.shape[1],
        d_k562=bank.k562.shape[1],
        d_rpe1=bank.rpe1.shape[1],
        d_dm=bank.dm.shape[1],
    ).to(device)

    # Stage 1: Viability-aware single-gene KO FiLM pretraining strictly on train-orthogroup genes
    _pretrain_viability(
        net,
        pack,
        s1_data,
        rng,
        device,
        epochs=stage1_epochs,
        gene_batch_size=stage1_gene_batch,
        cells_per_batch=stage1_cells_per_batch,
    )

    # Stage 2: Zero-discard pairwise SL + signed epistasis + polarity fine-tuning
    epi_tr = standardize_screen_epistasis(tr_df)
    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    gi_tr = tr_df["gi_class"].to_numpy().astype(np.int8) if "gi_class" in tr_df.columns else y_tr.astype(np.int8)
    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.6,
        buf_weight=1.6,
    )

    tr_ia, tr_ib, tr_hc, tr_pf, tr_cf_pair, tr_oa, tr_ob = pack.extract_pair_arrays(
        tr_df, fit_scaler=True
    )
    t_ia = torch.from_numpy(tr_ia.astype(np.int64)).to(device)
    t_ib = torch.from_numpy(tr_ib.astype(np.int64)).to(device)
    t_hc = torch.from_numpy(tr_hc.astype(np.int64)).to(device)
    t_pf = torch.from_numpy(tr_pf).to(device)
    t_cf = torch.from_numpy(tr_cf_pair).to(device)
    t_oa = torch.from_numpy(tr_oa).to(device)
    t_ob = torch.from_numpy(tr_ob).to(device)
    t_y = torch.from_numpy(y_tr).to(device)
    t_epi = torch.from_numpy(epi_tr).to(device)
    t_gi = torch.from_numpy(gi_tr).to(device)

    eff_warmup = min(warmup_epochs, max(0, stage2_epochs - 1))
    opt_warm = torch.optim.AdamW(net.pair_head_parameters(), lr=1.2e-3, weight_decay=2e-2)

    raw_proj_params = net.viab_enc.raw_projection_parameters()
    raw_proj_ids = {id(p) for p in raw_proj_params}
    enc_other_params = [p for p in net.viab_enc.parameters() if id(p) not in raw_proj_ids]
    pair_params = net.pair_head_parameters()
    opt_joint = torch.optim.AdamW(
        [
            {"params": raw_proj_params, "lr": 2.5e-4, "weight_decay": 5e-2},
            {"params": enc_other_params, "lr": 3.5e-4, "weight_decay": 2e-2},
            {"params": pair_params, "lr": 1.0e-3, "weight_decay": 2e-2},
        ]
    )
    joint_epochs = max(1, stage2_epochs - eff_warmup)
    sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=joint_epochs, eta_min=5e-5)

    step_count = 0
    for epoch in range(stage2_epochs):
        in_warmup = epoch < eff_warmup
        for p in net.viab_enc.parameters():
            p.requires_grad_(not in_warmup)
        opt = opt_warm if in_warmup else opt_joint

        ep_idx, ep_w = sampler.sample_epoch()
        ep_idx_t = torch.from_numpy(ep_idx).to(device)
        ep_w_t = torch.from_numpy(ep_w).to(device)

        net.train()
        for s0 in range(0, len(ep_idx), batch_size):
            bi = ep_idx_t[s0 : s0 + batch_size]
            wb = ep_w_t[s0 : s0 + batch_size]
            out = net.forward_pair(
                bank,
                t_ia[bi],
                t_ib[bi],
                t_hc[bi],
                t_oa[bi],
                t_ob[bi],
                t_pf[bi],
                t_cf[bi],
                modality_dropout=0.10,
            )
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], t_y[bi], reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], t_epi[bi], reduction="none") * wb).mean()
            loss = lbce + 0.45 * lepi

            gi_b = t_gi[bi]
            pol_m = gi_b != 0
            if pol_m.any():
                y_pol = (gi_b[pol_m] == 1).float()
                n_p = y_pol.sum().clamp_min(1.0)
                n_n = (1.0 - y_pol).sum().clamp_min(1.0)
                w_pol = torch.where(y_pol > 0.5, 0.5 * (n_p + n_n) / n_p, 0.5 * (n_p + n_n) / n_n)
                lpol = (F.binary_cross_entropy_with_logits(out[pol_m, 2], y_pol, reduction="none") * w_pol).mean()
                loss = loss + 0.30 * lpol

            # Periodic Stage 1 viability replay anchors the FiLM encoder during joint fine-tuning
            if not in_warmup and s1_data.ready and (step_count % 8 == 0):
                rg = rng.choice(s1_data.n_genes, size=min(128, s1_data.n_genes), replace=False)
                l_s1 = s1_data.batch_loss(net, pack, rg, rng, min(8, stage1_cells_per_batch), device)
                if l_s1 is not None:
                    loss = loss + 0.15 * l_s1

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            step_count += 1

        if not in_warmup:
            sched_joint.step()

    raw_te = _predict_raw(net, pack, te_df, device)
    if va_df.height < 50:
        return raw_te
    negatives = va_df["label"].to_numpy() == 0
    if int(negatives.sum()) < 20:
        return raw_te

    cal_neg = np.sort(_predict_raw(net, pack, va_df, device)[negatives])
    n_ge = len(cal_neg) - np.searchsorted(cal_neg, raw_te, side="left")
    p_conf = (1.0 + n_ge) / (len(cal_neg) + 1.0)
    scores = (1.0 - p_conf) + 1e-3 * (1.0 / (1.0 + np.exp(-np.clip(raw_te, -20.0, 20.0))))
    return CalibratedPrediction(scores, raw_te, va_df["row_id"].to_numpy()[negatives])


def fit_predict_cilantro(
    store: CilantroStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    stage1_epochs: int = 25,
    stage1_gene_batch: int = 256,
    stage1_cells_per_batch: int = 16,
    stage2_epochs: int = 36,
    warmup_epochs: int = 2,
    neg_per_pos: float = 10.0,
    batch_size: int = 1024,
) -> np.ndarray | CalibratedPrediction:
    """Two-stage CILANTRO-SL fit and split-conformal calibrated prediction."""
    del universal_only, track_name
    device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    try:
        return _fit_predict_inner(
            store,
            tr_df,
            va_df,
            te_df,
            seed,
            device,
            stage1_epochs=stage1_epochs,
            stage1_gene_batch=stage1_gene_batch,
            stage1_cells_per_batch=stage1_cells_per_batch,
            stage2_epochs=stage2_epochs,
            warmup_epochs=warmup_epochs,
            neg_per_pos=neg_per_pos,
            batch_size=batch_size,
        )
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    store = cache(CilantroStore)
    run_standard_tracks(
        name="cilantro_sl",
        family="Graph-Free Perturbation + Conformal",
        year="2026",
        paper="Hua, Haber & Jian Ma, CILANTRO-SL (bioRxiv Feb 2026)",
        notes=(
            "Graph-free two-stage viability-aware FiLM KO pretraining and symmetric "
            "context-dependent SL/epistasis classifier with split-conformal calibration."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_cilantro(store(), tr, va, te, u, s, t),
        human_only=True,
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
