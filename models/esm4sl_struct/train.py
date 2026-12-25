"""GPU training and multi-track evaluation entrypoint for ESM4SL + Struct2SL."""

from __future__ import annotations

import copy
import math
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
    SignedPairEpochSampler,
    get_device,
    run_standard_tracks,
    standardize_screen_epistasis,
)
from esm4sl_struct.model import (
    CellOmicsArrays,
    ESM4SLStructConfig,
    ESM4SLStructNet,
    ESM4SLStructStore,
    extract_cell_omics,
    fit_feature_stats,
)

from sl.features import HumanCellContext, load_human_cell_context


def _cosine_warmup_lambda(total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.02):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def _update_ema(ema_model: ESM4SLStructNet, model: ESM4SLStructNet, step: int, decay: float = 0.995) -> None:
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(eff_decay).add_(p_src, alpha=1.0 - eff_decay)


def _slice_cell_batch(
    omics: CellOmicsArrays | None,
    cell_state_table: torch.Tensor | None,
    idx: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if omics is None or cell_state_table is None:
        return None, None, None, None, None
    c_rows = torch.from_numpy(omics.cell_row[idx]).to(device=device, dtype=torch.long)
    return (
        torch.from_numpy(omics.o_a[idx]).to(device=device),
        torch.from_numpy(omics.o_b[idx]).to(device=device),
        torch.from_numpy(omics.pair_ctx[idx]).to(device=device),
        cell_state_table[c_rows],
        torch.from_numpy(omics.has_human_omics[idx]).to(device=device),
    )


def fit_predict_esm4sl_struct(
    store: ESM4SLStructStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = 36,
    batch_size: int = 1024,
    neg_per_pos: float = 8.0,
    lr: float = 1.0e-3,
    weight_decay: float = 2.0e-2,
) -> np.ndarray:
    """Train ESM4SL + Struct2SL with zero data discarding and return float64 predictions for `te_df`."""
    del va_df, track_name
    if len(te_df) == 0:
        return np.empty(0, dtype=np.float64)

    device = get_device(prefer_gpu=True)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Fit human cell-line context strictly on training-split human genes (masked when universal_only=True).
    h_ctx: HumanCellContext | None = None
    if not universal_only:
        tr_h_df = tr_df.filter(pl.col("species") == "human")
        if tr_h_df.height > 0:
            tr_h = set(tr_h_df["gene_a"].to_list()) | set(tr_h_df["gene_b"].to_list())
            h_ctx = load_human_cell_context(tr_h)

    use_cell = (not universal_only) and (h_ctx is not None)
    stats = fit_feature_stats(store, tr_df)
    bank = store.get_device_bank(device)

    plm_a_tr, plm_b_tr, af_a_tr, af_b_tr = store.index_pairs(tr_df)
    omics_tr = extract_cell_omics(tr_df, h_ctx, universal_only=not use_cell)
    cell_state_table = (
        torch.from_numpy(h_ctx.cell_state).to(device=device) if (use_cell and h_ctx is not None) else None
    )

    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    gi_tr = (tr_df["gi_class"].to_numpy() if "gi_class" in tr_df.columns else tr_df["label"].to_numpy()).astype(np.int8)
    epi_tr = np.nan_to_num(standardize_screen_epistasis(tr_df), nan=0.0, posinf=6.0, neginf=-6.0).astype(np.float32)

    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.4,
    )

    cfg = ESM4SLStructConfig(use_cell=use_cell)
    net = ESM4SLStructNet(stats=stats, cfg=cfg).to(device)
    ema_net = copy.deepcopy(net).eval()

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    # Pre-sample the first epoch to determine exact total optimizer steps for warmup + cosine decay.
    first_idx, first_w = sampler.sample_epoch()
    steps_per_epoch = max(1, (len(first_idx) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(total_steps // 10, 2 * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_warmup_lambda(total_steps, warmup_steps))

    use_amp = device.type == "cuda"
    global_step = 0

    net.train()
    for ep in range(epochs):
        ep_idx, ep_w = (first_idx, first_w) if ep == 0 else sampler.sample_epoch()
        n_ep = len(ep_idx)
        for s0 in range(0, n_ep, batch_size):
            b_rows = ep_idx[s0 : s0 + batch_size]
            wb = torch.from_numpy(ep_w[s0 : s0 + batch_size]).to(device=device)
            yb = torch.from_numpy(y_tr[b_rows]).to(device=device)
            gb = torch.from_numpy(gi_tr[b_rows]).to(device=device)
            epib = torch.from_numpy(epi_tr[b_rows]).to(device=device)

            pa = torch.from_numpy(plm_a_tr[b_rows]).to(device=device, dtype=torch.long)
            pb = torch.from_numpy(plm_b_tr[b_rows]).to(device=device, dtype=torch.long)
            aa = torch.from_numpy(af_a_tr[b_rows]).to(device=device, dtype=torch.long)
            ab = torch.from_numpy(af_b_tr[b_rows]).to(device=device, dtype=torch.long)
            o_a, o_b, p_ctx, c_st, h_om = _slice_cell_batch(omics_tr, cell_state_table, b_rows, device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = net(bank, pa, pb, aa, ab, o_a, o_b, p_ctx, c_st, h_om)

            out_f = out.float()
            l_bce = (F.binary_cross_entropy_with_logits(out_f[:, 0], yb, reduction="none") * wb).mean()
            l_epi = (F.smooth_l1_loss(out_f[:, 1], epib, reduction="none") * wb).mean()

            signed_m = gb != 0
            if signed_m.any():
                y_pol = (gb[signed_m] == 1).to(torch.float32)
                w_pol = wb[signed_m]
                l_pol = (
                    F.binary_cross_entropy_with_logits(out_f[signed_m, 2], y_pol, reduction="none") * w_pol
                ).sum() / w_pol.sum().clamp_min(1e-6)
                loss = l_bce + 0.45 * l_epi + 0.20 * l_pol
            else:
                loss = l_bce + 0.45 * l_epi

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            _update_ema(ema_net, net, global_step)

    # Strictly CV3-safe inference: read only (species, gene_a, gene_b, context) from te_df.
    query_df = te_df.select(["species", "gene_a", "gene_b", "context"])
    ema_net.eval()
    preds = np.empty(len(query_df), dtype=np.float64)
    infer_chunk = 16384
    with torch.no_grad():
        for s0 in range(0, len(query_df), infer_chunk):
            sub = query_df.slice(s0, min(infer_chunk, len(query_df) - s0))
            pa_np, pb_np, aa_np, ab_np = store.index_pairs(sub)
            omics_te = extract_cell_omics(sub, h_ctx, universal_only=not use_cell)
            all_sub = np.arange(len(sub), dtype=np.int64)

            pa = torch.from_numpy(pa_np).to(device=device, dtype=torch.long)
            pb = torch.from_numpy(pb_np).to(device=device, dtype=torch.long)
            aa = torch.from_numpy(aa_np).to(device=device, dtype=torch.long)
            ab = torch.from_numpy(ab_np).to(device=device, dtype=torch.long)
            o_a, o_b, p_ctx, c_st, h_om = _slice_cell_batch(omics_te, cell_state_table, all_sub, device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = ema_net(bank, pa, pb, aa, ab, o_a, o_b, p_ctx, c_st, h_om)
            scores = (out[:, 0].float() + 0.45 * out[:, 1].float()).cpu().numpy().astype(np.float64)
            preds[s0 : s0 + len(sub)] = scores

    del net, ema_net, opt, sched, cell_state_table
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return preds


def main() -> None:
    store = cache(ESM4SLStructStore)
    run_standard_tracks(
        name="esm4sl_struct",
        family="PLM + 3D Structure + Omics",
        year="2025",
        paper="ESM4SL (Yang et al., 2025) + Struct2SL",
        notes=(
            "Strictly graph-free full-dimensional PLM + 3D structure (ESM-C 6B, ESM-2 3B, SaProt-1B, "
            "AlphaFold geometry) fused via ESM4SL cell-line cross-attention, intra-gene self-attention, "
            "inter-gene cross-attention, and attention pooling with Struct2SL MLP head and signed epistasis loss."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_esm4sl_struct(store(), tr, va, te, u, s, t),
        human_only=False,
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
