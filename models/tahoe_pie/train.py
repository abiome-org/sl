"""GPU training and multi-track SLB entrypoint for Tahoe-x1 3B + Arc PIE Perceiver-IO."""

from __future__ import annotations

import math
import sys
from contextlib import nullcontext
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
from tahoe_pie.model import (
    TahoePIEConfig,
    TahoePIENet,
    TahoePIEStore,
    build_track_gene_bank,
    extract_pair_arrays,
)
from torch import Tensor

from sl.features import HumanCellContext, load_human_cell_context


def _apply_modality_dropout(pres: Tensor, p_drop: float, *, training: bool) -> Tensor:
    if not training or p_drop <= 0.0:
        return pres
    keep = torch.rand(pres.shape, device=pres.device) >= p_drop
    dropped = pres & keep
    return torch.where(dropped.any(dim=1, keepdim=True), dropped, pres)


def _signed_multitask_loss(
    out: Tensor,
    y: Tensor,
    epi: Tensor,
    gi: Tensor,
    w: Tensor,
    *,
    huber_delta: float = 1.0,
    dir_tau: float = 0.25,
) -> Tensor:
    """Weighted SL BCE + epistasis Huber + PIE direction hinge + SL-vs-buffering polarity BCE."""
    logits = out.float()
    sl_logit = logits[:, 0]
    epi_pred = logits[:, 1]
    pol_logit = logits[:, 2]

    w_f = w.float()
    w_sum = w_f.sum().clamp_min(1e-6)
    lbce = (F.binary_cross_entropy_with_logits(sl_logit, y, reduction="none") * w_f).sum() / w_sum
    lhuber = (F.huber_loss(epi_pred, epi, reduction="none", delta=huber_delta) * w_f).sum() / w_sum

    signed = gi != 0
    if bool(signed.any()):
        sw = w_f[signed]
        sw_sum = sw.sum().clamp_min(1e-6)
        epi_s = epi[signed]
        ldir = (
            F.relu(-torch.sign(epi_s) * epi_pred[signed] / dir_tau) * sw
        ).sum() / sw_sum
        pol_y = (gi[signed] == 1).float()
        lpol = (
            F.binary_cross_entropy_with_logits(pol_logit[signed], pol_y, reduction="none") * sw
        ).sum() / sw_sum
    else:
        zero = logits.new_zeros(())
        ldir, lpol = zero, zero

    return lbce + 0.45 * lhuber + 0.15 * ldir + 0.20 * lpol


def _build_optimizer_and_scheduler(
    net: TahoePIENet,
    *,
    total_steps: int,
    lr: float,
    weight_decay: float,
    warmup_frac: float,
    eta_min: float,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LRScheduler]:
    no_decay_tokens = ("norm", "bias", "latents", "gene_queries", "slot_emb", "attn_scale", "embedding")
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(tok in name for tok in no_decay_tokens):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
    )
    total_steps = max(1, total_steps)
    warmup_steps = max(1, int(total_steps * warmup_frac)) if total_steps > 1 else 0
    min_ratio = eta_min / max(lr, 1e-12)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-3, float(step + 1) / float(warmup_steps))
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    return opt, sched


def fit_predict_tahoe_pie(
    store: TahoePIEStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = 32,
    neg_per_pos: float = 8.0,
    batch_size: int = 2048,
    eval_batch_size: int = 32768,
    lr: float = 8e-4,
    weight_decay: float = 2e-2,
    mod_drop: float = 0.15,
    cfg: TahoePIEConfig | None = None,
) -> np.ndarray:
    """Fit Tahoe-x1 + Arc PIE Perceiver-IO with zero-discard sampling and score `te_df`."""
    del va_df, track_name
    if len(te_df) == 0:
        return np.empty(0, dtype=np.float64)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")

    tr_sps = set(tr_df["species"].unique().to_list())
    h_ctx: HumanCellContext | None = None
    if not universal_only and "human" in tr_sps:
        tr_h_df = tr_df.filter(pl.col("species") == "human")
        tr_h = set(tr_h_df["gene_a"].to_list()) | set(tr_h_df["gene_b"].to_list())
        h_ctx = load_human_cell_context(tr_h if len(tr_h) >= 32 else None)

    te_query = te_df.select(["species", "gene_a", "gene_b", "context"])
    bank = build_track_gene_bank(store, tr_df, te_query, universal_only=universal_only)
    bank_dtype = torch.bfloat16 if use_bf16 else torch.float32
    dev_bank = bank.to_device(device=device, dtype=bank_dtype)

    tr_arr = extract_pair_arrays(
        tr_df, store, bank.key_to_gid, h_ctx, universal_only=universal_only
    )
    y_all = tr_df["label"].to_numpy().astype(np.float32)
    gi_all = (
        tr_df["gi_class"].to_numpy().astype(np.int8)
        if "gi_class" in tr_df.columns
        else tr_df["label"].to_numpy().astype(np.int8)
    )
    epi_all = standardize_screen_epistasis(tr_df)

    use_ctx = (not universal_only) and (h_ctx is not None)
    d_ctx = (HumanCellContext.PAIR_DIM + HumanCellContext.STATE_DIM) if use_ctx else 1
    cell_state_t = (
        torch.from_numpy(h_ctx.cell_state).to(device=device, dtype=torch.float32)
        if (use_ctx and h_ctx is not None)
        else None
    )

    net = TahoePIENet(
        modality_dims=bank.modality_dims,
        d_pair=tr_arr.pf.shape[1],
        d_ctx=d_ctx,
        use_ctx=use_ctx,
        cfg=cfg,
    ).to(device)

    sampler = SignedPairEpochSampler(tr_df, neg_per_pos=neg_per_pos, seed=seed)
    first_idx, first_w = sampler.sample_epoch()
    steps_per_epoch = max(1, math.ceil(len(first_idx) / batch_size))
    opt, sched = _build_optimizer_and_scheduler(
        net,
        total_steps=epochs * steps_per_epoch,
        lr=lr,
        weight_decay=weight_decay,
        warmup_frac=0.05,
        eta_min=1e-5,
    )

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    net.train()
    for ep in range(epochs):
        ep_idx, ep_w = (first_idx, first_w) if ep == 0 else sampler.sample_epoch()
        n_ep = len(ep_idx)
        for s0 in range(0, n_ep, batch_size):
            sl = ep_idx[s0 : s0 + batch_size]
            bsz = len(sl)
            ga_b = torch.from_numpy(tr_arr.gid_a[sl]).to(device=device, dtype=torch.long)
            gb_b = torch.from_numpy(tr_arr.gid_b[sl]).to(device=device, dtype=torch.long)
            pf_b = torch.from_numpy(tr_arr.pf[sl]).to(device=device)
            y_b = torch.from_numpy(y_all[sl]).to(device=device)
            epi_b = torch.from_numpy(epi_all[sl]).to(device=device)
            gi_b = torch.from_numpy(gi_all[sl]).to(device=device)
            w_b = torch.from_numpy(ep_w[s0 : s0 + bsz]).to(device=device)

            if use_ctx and cell_state_t is not None:
                pfc_b = torch.from_numpy(tr_arr.pfc[sl]).to(device=device)
                cr_b = torch.from_numpy(tr_arr.c_row[sl]).to(device=device, dtype=torch.long)
                cf_b: Tensor | None = torch.cat([pfc_b, cell_state_t[cr_b]], dim=-1)
            else:
                cf_b = None

            both = torch.cat([ga_b, gb_b], dim=0)
            uniq_g, inv = torch.unique(both, return_inverse=True)
            inv_a, inv_b = inv[:bsz], inv[bsz:]
            feats_u, pres_u = dev_bank.gather(uniq_g)
            pres_u = _apply_modality_dropout(pres_u, mod_drop, training=True)

            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                z_u = net.encode_genes(feats_u, pres_u)
                out = net.score_pairs(z_u[inv_a], z_u[inv_b], pf_b, cf_b)
                loss = _signed_multitask_loss(out, y_b, epi_b, gi_b, w_b)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

    net.eval()
    te_arr = extract_pair_arrays(
        te_query, store, bank.key_to_gid, h_ctx, universal_only=universal_only
    )
    n_genes = dev_bank.pres.shape[0]
    uniq_te = np.unique(np.concatenate([te_arr.gid_a, te_arr.gid_b]))
    z_all = torch.zeros(n_genes, net.d_gene, device=device, dtype=torch.float32)

    with torch.no_grad():
        for s0 in range(0, len(uniq_te), 2048):
            ug = torch.from_numpy(uniq_te[s0 : s0 + 2048]).to(device=device, dtype=torch.long)
            feats_u, pres_u = dev_bank.gather(ug)
            with amp_ctx:
                z_all[ug] = net.encode_genes(feats_u, pres_u).float()

        preds = np.empty(len(te_query), dtype=np.float64)
        for s0 in range(0, len(te_query), eval_batch_size):
            s1 = min(s0 + eval_batch_size, len(te_query))
            ga_b = torch.from_numpy(te_arr.gid_a[s0:s1]).to(device=device, dtype=torch.long)
            gb_b = torch.from_numpy(te_arr.gid_b[s0:s1]).to(device=device, dtype=torch.long)
            pf_b = torch.from_numpy(te_arr.pf[s0:s1]).to(device=device)
            if use_ctx and cell_state_t is not None:
                pfc_b = torch.from_numpy(te_arr.pfc[s0:s1]).to(device=device)
                cr_b = torch.from_numpy(te_arr.c_row[s0:s1]).to(device=device, dtype=torch.long)
                cf_b = torch.cat([pfc_b, cell_state_t[cr_b]], dim=-1)
            else:
                cf_b = None
            with amp_ctx:
                out = net.score_pairs(z_all[ga_b], z_all[gb_b], pf_b, cf_b).float()
            score = out[:, 0] + 0.45 * out[:, 1] + 0.20 * out[:, 2]
            preds[s0:s1] = score.cpu().numpy().astype(np.float64)

    return preds


def main() -> None:
    store = cache(TahoePIEStore)
    run_standard_tracks(
        name="tahoe_pie",
        family="Perturbation FM + Perceiver-IO",
        year="2025-26",
        paper="Tahoe-x1 3B + Arc PIE (bioRxiv 2025-2026)",
        notes=(
            "Full-dimensional multimodal Perceiver-IO gene bottleneck (Arc PIE encoder-processor-decoder "
            "with QK-RMSNorm attention and zero-initialized context adapters) over frozen precomputed "
            "Tahoe-x1 3B, ESM-C 6B, Qwen3-4B, DepMap 26Q1, and GO/Domain/PPI/STRING embeddings with "
            "full HumanCellContext FiLM and zero-discard SignedPairEpochSampler training. Disclaimer: "
            "pretrained large foundation models (Tahoe-x1 3B, ESM-C 6B, Qwen3-4B) may have pretraining "
            "data leakage against SLB."
        ),
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_tahoe_pie(
            store(), tr, va, te, u, s, t
        ),
    )


if __name__ == "__main__":
    main()
