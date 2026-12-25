"""GPU training and multi-track CLI entrypoint for the strictly graph-free 4-FM baseline."""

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
from llm_evo_frontier.model import (
    LLMEvoFrontierNet,
    LLMEvoStore,
    build_gene_bank,
    fit_standardizer,
    map_pair_indices,
)

DEFAULT_EPOCHS = 32
DEFAULT_NEG_PER_POS = 8.0
DEFAULT_BATCH_SIZE = 2048
DEFAULT_LR = 1.0e-3


class ModelEMA:
    """Exponential moving average of model weights with automatic warmup decay."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.steps = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for ema_p, src_p in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_p.lerp_(src_p.detach(), 1.0 - d)
        for ema_b, src_b in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_b.copy_(src_b)


def _build_optimizer(net: LLMEvoFrontierNet, lr: float) -> torch.optim.AdamW:
    proj_decay: list[torch.nn.Parameter] = []
    other_decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []

    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name or name == "view_emb":
            no_decay.append(p)
        elif name.startswith("in_proj."):
            proj_decay.append(p)
        else:
            other_decay.append(p)

    return torch.optim.AdamW(
        [
            {"params": proj_decay, "weight_decay": 5.0e-2},
            {"params": other_decay, "weight_decay": 2.0e-2},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _signed_polarity_loss(
    out: torch.Tensor,
    y_sl: torch.Tensor,
    gi: torch.Tensor,
    epi: torch.Tensor,
    wb: torch.Tensor,
    buf_pos_weight: float,
) -> torch.Tensor:
    """Joint SL BCE + balanced Buffering BCE + SL-vs-Buffering Polarity BCE + epistasis Huber."""
    o = out.float()
    z_sl, z_buf, pred_epi = o[:, 0], o[:, 1], o[:, 2]

    # Mild label smoothing improves orthogroup-disjoint ranking calibration.
    y_sl_s = y_sl * 0.98 + 0.01
    l_sl = (F.binary_cross_entropy_with_logits(z_sl, y_sl_s, reduction="none") * wb).mean()

    is_buf = (gi == -1).to(dtype=torch.float32)
    is_buf_s = is_buf * 0.98 + 0.01
    w_buf = wb * torch.where(gi == -1, torch.full_like(wb, buf_pos_weight), torch.ones_like(wb))
    l_buf = (F.binary_cross_entropy_with_logits(z_buf, is_buf_s, reduction="none") * w_buf).sum() / w_buf.sum().clamp(min=1e-6)

    l_epi = (F.smooth_l1_loss(pred_epi, epi, reduction="none") * wb).mean()

    pol_mask = gi != 0
    if pol_mask.any():
        gi_p = gi[pol_mask]
        n_sl = (gi_p == 1).sum()
        n_bf = (gi_p == -1).sum()
        if n_sl > 0 and n_bf > 0:
            y_pol = (gi_p == 1).to(dtype=torch.float32)
            y_pol_s = y_pol * 0.98 + 0.01
            bf_mult = torch.clamp(n_sl.float() / n_bf.float().clamp(min=1.0), 1.0, 5.0)
            w_pol = wb[pol_mask] * torch.where(gi_p == -1, bf_mult, torch.ones_like(y_pol))
            l_pol = (
                F.binary_cross_entropy_with_logits(
                    z_sl[pol_mask] - z_buf[pol_mask],
                    y_pol_s,
                    reduction="none",
                )
                * w_pol
            ).sum() / w_pol.sum().clamp(min=1e-6)
        else:
            l_pol = z_sl.new_tensor(0.0)
    else:
        l_pol = z_sl.new_tensor(0.0)

    return l_sl + 0.35 * l_buf + 0.40 * l_pol + 0.40 * l_epi


def fit_predict_llm_evo(
    store: LLMEvoStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = DEFAULT_EPOCHS,
    neg_per_pos: float = DEFAULT_NEG_PER_POS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> np.ndarray:
    """Train on 100% of `tr_df` via zero-discard epoch cycling and return float64 scores for `te_df`."""
    del va_df, track_name  # Kept strictly universal and identical between val and test splits.
    if len(te_df) == 0:
        return np.empty(0, dtype=np.float64)

    device = get_device(prefer_gpu=True)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    # Fit gene-level standardization strictly on training genes (never reads te_df).
    std = fit_standardizer(store, tr_df, universal_only=universal_only)
    te_query = te_df.select(["species", "gene_a", "gene_b"])
    bank = build_gene_bank(store, std, [tr_df.select(["species", "gene_a", "gene_b"]), te_query], device=device)

    tr_ia_np, tr_ib_np = map_pair_indices(bank, tr_df)
    te_ia_np, te_ib_np = map_pair_indices(bank, te_query)

    y_all_np = tr_df["label"].to_numpy().astype(np.float32, copy=False)
    gi_all_np = (
        tr_df["gi_class"].to_numpy().astype(np.int8, copy=False)
        if "gi_class" in tr_df.columns
        else y_all_np.astype(np.int8)
    )
    epi_all_np = standardize_screen_epistasis(tr_df)

    # Keep lightweight training arrays on device for zero-bottleneck minibatch indexing.
    tr_ia_t = torch.from_numpy(tr_ia_np).to(device)
    tr_ib_t = torch.from_numpy(tr_ib_np).to(device)
    y_all_t = torch.from_numpy(y_all_np).to(device)
    gi_all_t = torch.from_numpy(gi_all_np).to(device)
    epi_all_t = torch.from_numpy(epi_all_np).to(device)

    sampler = SignedPairEpochSampler(tr_df, neg_per_pos=neg_per_pos, seed=seed)
    n_buf_total = int((gi_all_np == -1).sum())
    n_pos_total = int((gi_all_np == 1).sum())
    epoch_est_size = max(1, n_pos_total + n_buf_total + round(max(n_pos_total, 1) * neg_per_pos))
    buf_pos_weight = float(min(15.0, max(1.0, (epoch_est_size - n_buf_total) / max(n_buf_total, 1)))) if n_buf_total > 0 else 1.0

    net = LLMEvoFrontierNet(store.dims_tuple).to(device)
    ema = ModelEMA(net, decay=0.995)
    opt = _build_optimizer(net, lr=lr)

    steps_per_epoch = max(1, math.ceil(epoch_est_size / batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, min(2 * steps_per_epoch, total_steps // 5))
    min_lr_ratio = 0.03

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    net.train()
    for _ in range(epochs):
        ep_idx_np, ep_w_np = sampler.sample_epoch()
        ep_idx = torch.from_numpy(ep_idx_np).to(device, dtype=torch.long)
        ep_w = torch.from_numpy(ep_w_np).to(device, dtype=torch.float32)
        n_ep = int(ep_idx.shape[0])

        for s0 in range(0, n_ep, batch_size):
            b_rows = ep_idx[s0 : s0 + batch_size]
            wb = ep_w[s0 : s0 + batch_size]
            ia = tr_ia_t[b_rows]
            ib = tr_ib_t[b_rows]
            # Exact full-dim pair scalars stay in float32 outside BF16 autocast.
            pf = bank.compute_pair_scalars(ia, ib)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = net.forward_batch(bank, ia, ib, pf)
            loss = _signed_polarity_loss(out, y_all_t[b_rows], gi_all_t[b_rows], epi_all_t[b_rows], wb, buf_pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            sched.step()
            ema.update(net)

    eval_net = ema.module
    eval_net.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    infer_chunk = 32768 if use_amp else 8192

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            encoded_bank = eval_net.encode_bank(bank, chunk_size=4096)
        for s0 in range(0, len(te_df), infer_chunk):
            s1 = min(s0 + infer_chunk, len(te_df))
            ia = torch.from_numpy(te_ia_np[s0:s1]).to(device, dtype=torch.long)
            ib = torch.from_numpy(te_ib_np[s0:s1]).to(device, dtype=torch.long)
            pf = bank.compute_pair_scalars(ia, ib)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = eval_net.score_encoded_pairs(encoded_bank, ia, ib, pf)
            preds[s0:s1] = eval_net.combine_outputs(out).cpu().numpy()

    return preds


def main() -> None:
    store = cache(LLMEvoStore)
    run_standard_tracks(
        name="llm_evo_frontier",
        family="LLM + Genomic DNA FM (Graph-Free)",
        year="2026",
        paper="Qwen3-4B + Harrier + Evo2-1B + GENERator (2026)",
        notes=(
            "Strictly graph-free and ontology-free open-weight LLM + genomic DNA FM baseline "
            "using frozen precomputed embeddings (Qwen3-4B, Harrier-0.6B, Evo2-1B TSS, "
            "GENERator transcript & TSS) with full-dim learned projections, gated multimodal "
            "fusion, shift-invariant symmetric pair interactions, and zero-discard signed "
            "epistasis + polarity supervision. Disclaimer: pretrained text and genomic foundation "
            "models likely carry pretraining data leakage against published SLB screens."
        ),
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_llm_evo(store(), tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
