"""GPU training and benchmark runner for the graph-free Arc Virtual Cell baseline."""

from __future__ import annotations

import contextlib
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
from arc_virtual_cell.model import (
    ArcStore,
    ArcVCNet,
    extract_pair_inputs,
)


def _amp_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _build_optimizer(net: ArcVCNet, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def fit_predict_arc(
    store: ArcStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = 38,
    batch_size: int = 1024,
    infer_batch_size: int = 8192,
    neg_per_pos: float = 10.0,
    lr: float = 1.0e-3,
    min_lr: float = 5.0e-5,
    weight_decay: float = 3.0e-2,
) -> np.ndarray:
    """Train `ArcVCNet` on 100% of human training pairs via zero-discard epoch cycling."""
    del va_df, universal_only, track_name

    if len(te_df) == 0:
        return np.empty(0, dtype=np.float64)

    device = get_device()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.5,
    )
    if not sampler.species:
        return np.zeros(len(te_df), dtype=np.float64)

    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    views = store.prepare_fold_views(tr_genes)
    tr_inp = extract_pair_inputs(views, tr_df)

    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    gi_tr = (
        tr_df["gi_class"].to_numpy().astype(np.int8)
        if "gi_class" in tr_df.columns
        else y_tr.astype(np.int8)
    )
    epi_tr = standardize_screen_epistasis(tr_df)

    non_blocking = device.type == "cuda"
    state_z_t = torch.from_numpy(views.state_z).to(device, non_blocking=non_blocking)
    stack_z_t = torch.from_numpy(views.stack_z).to(device, non_blocking=non_blocking)
    has_s_t = torch.from_numpy(views.has_state).unsqueeze(-1).to(device, non_blocking=non_blocking)
    has_k_t = torch.from_numpy(views.has_stack).unsqueeze(-1).to(device, non_blocking=non_blocking)
    cell_state_t = torch.from_numpy(views.h_ctx.cell_state).to(device, non_blocking=non_blocking)

    tr_ia_t = torch.from_numpy(tr_inp.ia).to(device, non_blocking=non_blocking)
    tr_ib_t = torch.from_numpy(tr_inp.ib).to(device, non_blocking=non_blocking)
    tr_c_t = torch.from_numpy(tr_inp.c_row).to(device, non_blocking=non_blocking)
    tr_pf_t = torch.from_numpy(tr_inp.pf).to(device, non_blocking=non_blocking)
    tr_pfc_t = torch.from_numpy(tr_inp.pfc).to(device, non_blocking=non_blocking)
    tr_ga_t = torch.from_numpy(tr_inp.ga_omics).to(device, non_blocking=non_blocking)
    tr_gb_t = torch.from_numpy(tr_inp.gb_omics).to(device, non_blocking=non_blocking)
    tr_y_t = torch.from_numpy(y_tr).to(device, non_blocking=non_blocking)
    tr_epi_t = torch.from_numpy(epi_tr).to(device, non_blocking=non_blocking)
    tr_signed_t = torch.from_numpy(gi_tr != 0).to(device, non_blocking=non_blocking)

    net = ArcVCNet(
        state_dim=store.state_dim,
        stack_dim=store.stack_dim,
        d_pair=tr_inp.pf.shape[1],
        d_pair_ctx=tr_inp.pfc.shape[1],
        d_cell_state=views.h_ctx.cell_state.shape[1],
        d_gene_omics=tr_inp.ga_omics.shape[1],
    ).to(device)

    opt = _build_optimizer(net, lr=lr, weight_decay=weight_decay)
    warmup_epochs = min(3, max(0, epochs - 1))
    min_ratio = min_lr / lr

    def _lr_lambda(ep: int) -> float:
        if warmup_epochs > 0 and ep < warmup_epochs:
            return 0.1 + 0.9 * (ep + 1) / warmup_epochs
        denom = max(1, epochs - warmup_epochs)
        prog = min(1.0, max(0.0, (ep - warmup_epochs) / denom))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    net.train()
    for _ in range(epochs):
        ep_idx, ep_w = sampler.sample_epoch()
        ep_idx_t = torch.from_numpy(ep_idx).to(device, non_blocking=non_blocking)
        ep_w_t = torch.from_numpy(ep_w).to(device, non_blocking=non_blocking)

        n_ep = len(ep_idx)
        for s0 in range(0, n_ep, batch_size):
            b_idx = ep_idx_t[s0 : s0 + batch_size]
            wb = ep_w_t[s0 : s0 + batch_size]

            ia_b = tr_ia_t[b_idx]
            ib_b = tr_ib_t[b_idx]
            c_b = tr_c_t[b_idx]

            with _amp_context(device):
                out = net(
                    state_z_t[ia_b],
                    state_z_t[ib_b],
                    stack_z_t[ia_b],
                    stack_z_t[ib_b],
                    has_s_t[ia_b],
                    has_s_t[ib_b],
                    has_k_t[ia_b],
                    has_k_t[ib_b],
                    tr_ga_t[b_idx],
                    tr_gb_t[b_idx],
                    cell_state_t[c_b],
                    tr_pf_t[b_idx],
                    tr_pfc_t[b_idx],
                )

            out_f = out.float()
            yb = tr_y_t[b_idx]
            lbce = (F.binary_cross_entropy_with_logits(out_f[:, 0], yb, reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out_f[:, 1], tr_epi_t[b_idx], reduction="none") * wb).mean()
            loss = lbce + 0.45 * lepi

            signed_b = tr_signed_t[b_idx]
            if bool(signed_b.any()):
                lpol = F.binary_cross_entropy_with_logits(out_f[signed_b, 2], yb[signed_b])
                loss = loss + 0.25 * lpol

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

        sched.step()

    net.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(te_df), infer_batch_size):
            sub = te_df.slice(s0, min(infer_batch_size, len(te_df) - s0))
            te_inp = extract_pair_inputs(views, sub)
            ia_b = torch.from_numpy(te_inp.ia).to(device, non_blocking=non_blocking)
            ib_b = torch.from_numpy(te_inp.ib).to(device, non_blocking=non_blocking)
            c_b = torch.from_numpy(te_inp.c_row).to(device, non_blocking=non_blocking)
            pf_b = torch.from_numpy(te_inp.pf).to(device, non_blocking=non_blocking)
            pfc_b = torch.from_numpy(te_inp.pfc).to(device, non_blocking=non_blocking)
            ga_b = torch.from_numpy(te_inp.ga_omics).to(device, non_blocking=non_blocking)
            gb_b = torch.from_numpy(te_inp.gb_omics).to(device, non_blocking=non_blocking)

            with _amp_context(device):
                out = net(
                    state_z_t[ia_b],
                    state_z_t[ib_b],
                    stack_z_t[ia_b],
                    stack_z_t[ib_b],
                    has_s_t[ia_b],
                    has_s_t[ib_b],
                    has_k_t[ia_b],
                    has_k_t[ib_b],
                    ga_b,
                    gb_b,
                    cell_state_t[c_b],
                    pf_b,
                    pfc_b,
                )

            out_f = out.float()
            preds[s0 : s0 + len(sub)] = (out_f[:, 0] + 0.45 * out_f[:, 1]).cpu().numpy()

    del net, state_z_t, stack_z_t, has_s_t, has_k_t, cell_state_t
    del tr_ia_t, tr_ib_t, tr_c_t, tr_pf_t, tr_pfc_t, tr_ga_t, tr_gb_t, tr_y_t, tr_epi_t, tr_signed_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return preds


def main() -> None:
    store = cache(ArcStore)
    run_standard_tracks(
        name="arc_virtual_cell",
        family="Virtual Cell FM (Graph-Free)",
        year="2025-26",
        paper="Arc Institute State SE-600M + Stack Large (2025-2026)",
        notes=(
            "Strictly graph-free frozen Arc State SE-600M (2048d) + Stack Large (1600d) "
            "perturbation embeddings with full-dim learned view encoders, HumanCellContext "
            "multi-omics FiLM conditioning, symmetric indefinite bilinear interactions, and "
            "zero-discard signed epistasis training. Caveat: pretrained virtual-cell foundation "
            "models may have data leakage against SLB human screens."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_arc(store(), tr, va, te, u, s, t),
        human_only=True,
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
