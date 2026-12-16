"""CellGemma-E4B frontier reference training loops and multi-mode CLI entrypoint for SLB v1.1.

Modes:
  (default)           Train and score `cellgemma_e4b_tokens` on SLB v1.1 human tracks (GPU).
  --extract-tokens    Rebuild `data/features/cellgemma_e4b_tokens.parquet` from safetensors on CPU.
  --extract-pert      GPU extraction of contextualized `Gene knockdown:` hidden states and logits.
  --score-pert        Train and score `cellgemma_e4b_pert` over extracted hidden states (GPU).
  --score-zero-sl     Native zero-SL evaluation (`cellgemma_e4b_zero_sl`) from signed logit profiles.
  --benchmark N       Measure `--extract-pert` throughput on N prompts and exit without saving.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "models"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from _common import (
    ALL_TRACKS,
    SignedPairEpochSampler,
    get_device,
    run_standard_tracks,
    standardize_screen_epistasis,
)
from cellgemma.model import (
    FAMILY,
    NOTES_PERT,
    NOTES_TOKENS,
    PAPER,
    PERT_DIR,
    TOKENS_PARQUET,
    YEAR,
    CellGemmaPertNet,
    CellGemmaPertStore,
    CellGemmaTokensNet,
    CellGemmaTokenStore,
    extract_pert,
    extract_token_features,
    score_zero_sl,
)
from torch import nn

from sl.features import HumanCellContext, load_human_cell_context

torch.set_num_threads(8)

DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 1024
DEFAULT_NEG_PER_POS = 10.0
DEFAULT_LR = 1.0e-3
DEFAULT_WEIGHT_DECAY = 3.0e-2
EPI_LOSS_WEIGHT = 0.45


def _extract_context_features(h_ctx: HumanCellContext, df: pl.DataFrame) -> np.ndarray:
    """Symmetric cell-line multi-omics features (14 pair scalars + 64 cell-state dims); CV3-safe."""
    pfc, stc = h_ctx.extract_pair_features(
        df["context"].to_list(),
        df["gene_a"].to_list(),
        df["gene_b"].to_list(),
    )
    return np.column_stack([pfc, stc]).astype(np.float32)


def _build_optimizer(net: nn.Module, *, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for p in net.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _build_scheduler(
    opt: torch.optim.Optimizer,
    *,
    epochs: int,
    warmup_epochs: int = 2,
    min_lr_ratio: float = 0.03,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = min(warmup_epochs, max(0, epochs - 2))

    def _lr_factor(ep: int) -> float:
        if epochs <= 1:
            return 1.0
        if warmup > 0 and ep < warmup:
            return float(ep + 1) / float(warmup + 1)
        prog = float(ep - warmup) / float(max(epochs - warmup - 1, 1))
        prog = min(max(prog, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_factor)


def _signed_pair_loss(
    out: torch.Tensor,
    yb: torch.Tensor,
    eb: torch.Tensor,
    wb: torch.Tensor,
) -> torch.Tensor:
    out_f = out.float()
    wb_sum = wb.sum().clamp_min(1e-6)
    lbce = (F.binary_cross_entropy_with_logits(out_f[:, 0], yb, reduction="none") * wb).sum() / wb_sum
    lepi = (F.smooth_l1_loss(out_f[:, 1], eb, beta=0.5, reduction="none") * wb).sum() / wb_sum
    return lbce + EPI_LOSS_WEIGHT * lepi


def _fit_predict_tokens(
    store: CellGemmaTokenStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    neg_per_pos: float = DEFAULT_NEG_PER_POS,
) -> np.ndarray:
    del va_df, universal_only, track_name
    device = get_device()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    h_ctx = load_human_cell_context(tr_genes if len(tr_genes) >= 32 else None)
    std = store.fit_standardizer(tr_genes)

    ia_tr, ib_tr = store.map_pairs(tr_df)
    pf_tr = std.compute_pair_features(ia_tr, ib_tr, device=device)
    cf_tr = _extract_context_features(h_ctx, tr_df)
    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    epi_tr = standardize_screen_epistasis(tr_df)

    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.4,
    )

    gene_tbl = torch.from_numpy(std.gene_std).to(device)
    ple_tbl = torch.from_numpy(std.ple_std).to(device)
    has_tbl = torch.from_numpy(store.has.astype(np.float32)).to(device)

    net = CellGemmaTokensNet(d_ctx=cf_tr.shape[1], d_pair=pf_tr.shape[1]).to(device)
    opt = _build_optimizer(net, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
    sched = _build_scheduler(opt, epochs=epochs)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    net.train()
    for _ in range(epochs):
        ep_idx, ep_w = sampler.sample_epoch()
        n_ep = len(ep_idx)
        for s0 in range(0, n_ep, batch_size):
            b_idx = ep_idx[s0 : s0 + batch_size]
            ia_b = torch.from_numpy(ia_tr[b_idx]).to(device, dtype=torch.long)
            ib_b = torch.from_numpy(ib_tr[b_idx]).to(device, dtype=torch.long)
            pf_b = torch.from_numpy(pf_tr[b_idx]).to(device)
            cf_b = torch.from_numpy(cf_tr[b_idx]).to(device)
            yb = torch.from_numpy(y_tr[b_idx]).to(device)
            eb = torch.from_numpy(epi_tr[b_idx]).to(device)
            wb = torch.from_numpy(ep_w[s0 : s0 + batch_size]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = net.forward_indexed(gene_tbl, ple_tbl, has_tbl, ia_b, ib_b, pf_b, cf_b)
                loss = _signed_pair_loss(out, yb, eb, wb)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        sched.step()

    n_te = len(te_df)
    preds = np.empty(n_te, dtype=np.float64)
    if n_te == 0:
        del gene_tbl, ple_tbl, has_tbl, net, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return preds

    net.eval()
    ia_te, ib_te = store.map_pairs(te_df)
    uniq_te = np.unique(np.concatenate([ia_te, ib_te]))
    n_tbl = len(store.has)
    h_in_all = torch.zeros((n_tbl, net.d_branch), dtype=torch.float32, device=device)
    h_ple_all = torch.zeros((n_tbl, net.d_branch), dtype=torch.float32, device=device)
    z_l_all = torch.zeros((n_tbl, net.num_ple_layers, net.d_ple_layer_out), dtype=torch.float32, device=device)

    with torch.no_grad():
        for s0 in range(0, len(uniq_te), 1024):
            u_idx = torch.from_numpy(uniq_te[s0 : s0 + 1024]).to(device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                u_in, u_ple, u_l = net.encode_gene(gene_tbl[u_idx], ple_tbl[u_idx], has_tbl[u_idx])
            h_in_all[u_idx] = u_in.float()
            h_ple_all[u_idx] = u_ple.float()
            z_l_all[u_idx] = u_l.float()

    del gene_tbl, ple_tbl, has_tbl, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.no_grad():
        for s0 in range(0, n_te, 16384):
            s1 = min(n_te, s0 + 16384)
            sub = te_df.slice(s0, s1 - s0)
            ia_c = ia_te[s0:s1]
            ib_c = ib_te[s0:s1]
            pf_c = torch.from_numpy(std.compute_pair_features(ia_c, ib_c, device=device)).to(device)
            cf_c = torch.from_numpy(_extract_context_features(h_ctx, sub)).to(device)
            a_t = torch.from_numpy(ia_c).to(device, dtype=torch.long)
            b_t = torch.from_numpy(ib_c).to(device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                o = net.score_encoded(
                    h_in_all[a_t],
                    h_ple_all[a_t],
                    z_l_all[a_t],
                    h_in_all[b_t],
                    h_ple_all[b_t],
                    z_l_all[b_t],
                    pf_c,
                    cf_c,
                )
            o_f = o.float()
            preds[s0:s1] = (o_f[:, 0] + EPI_LOSS_WEIGHT * o_f[:, 1]).cpu().numpy()

    del h_in_all, h_ple_all, z_l_all, net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds


def _fit_predict_pert(
    store: CellGemmaPertStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    neg_per_pos: float = DEFAULT_NEG_PER_POS,
) -> np.ndarray:
    del va_df, universal_only, track_name
    device = get_device()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    h_ctx = load_human_cell_context(tr_genes if len(tr_genes) >= 32 else None)
    std = store.fit_standardizer(tr_genes)

    ra_tr, rb_tr, exa_tr, exb_tr = store.map_pairs(tr_df)
    pf_tr = std.compute_pair_features(ra_tr, rb_tr, exa_tr, exb_tr, device=device)
    cf_tr = _extract_context_features(h_ctx, tr_df)
    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    epi_tr = standardize_screen_epistasis(tr_df)

    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.4,
    )

    h_tbl = torch.from_numpy(std.hidden_std).to(device)
    has_tbl = torch.from_numpy(store.has.astype(np.float32)).to(device)

    net = CellGemmaPertNet(
        d_ctx=cf_tr.shape[1],
        d_pair=pf_tr.shape[1],
        hidden_dim=store.hidden_dim,
    ).to(device)
    opt = _build_optimizer(net, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
    sched = _build_scheduler(opt, epochs=epochs)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    net.train()
    for _ in range(epochs):
        ep_idx, ep_w = sampler.sample_epoch()
        n_ep = len(ep_idx)
        for s0 in range(0, n_ep, batch_size):
            b_idx = ep_idx[s0 : s0 + batch_size]
            ra_b = torch.from_numpy(ra_tr[b_idx]).to(device, dtype=torch.long)
            rb_b = torch.from_numpy(rb_tr[b_idx]).to(device, dtype=torch.long)
            pf_b = torch.from_numpy(pf_tr[b_idx]).to(device)
            cf_b = torch.from_numpy(cf_tr[b_idx]).to(device)
            yb = torch.from_numpy(y_tr[b_idx]).to(device)
            eb = torch.from_numpy(epi_tr[b_idx]).to(device)
            wb = torch.from_numpy(ep_w[s0 : s0 + batch_size]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = net.forward_indexed(h_tbl, has_tbl, ra_b, rb_b, pf_b, cf_b)
                loss = _signed_pair_loss(out, yb, eb, wb)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        sched.step()

    n_te = len(te_df)
    preds = np.empty(n_te, dtype=np.float64)
    if n_te == 0:
        del h_tbl, has_tbl, net, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return preds

    net.eval()
    ra_te, rb_te, exa_te, exb_te = store.map_pairs(te_df)
    uniq_te = np.unique(np.concatenate([ra_te, rb_te]))
    h_enc_all = torch.zeros((len(store.has), net.d_enc), dtype=torch.float32, device=device)

    with torch.no_grad():
        for s0 in range(0, len(uniq_te), 1024):
            u_idx = torch.from_numpy(uniq_te[s0 : s0 + 1024]).to(device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                u_h = net.encode_hidden(h_tbl[u_idx], has_tbl[u_idx])
            h_enc_all[u_idx] = u_h.float()

    del h_tbl, has_tbl, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.no_grad():
        for s0 in range(0, n_te, 16384):
            s1 = min(n_te, s0 + 16384)
            sub = te_df.slice(s0, s1 - s0)
            ra_c, rb_c = ra_te[s0:s1], rb_te[s0:s1]
            pf_c = torch.from_numpy(
                std.compute_pair_features(ra_c, rb_c, exa_te[s0:s1], exb_te[s0:s1], device=device)
            ).to(device)
            cf_c = torch.from_numpy(_extract_context_features(h_ctx, sub)).to(device)
            a_t = torch.from_numpy(ra_c).to(device, dtype=torch.long)
            b_t = torch.from_numpy(rb_c).to(device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                o = net.score_encoded(h_enc_all[a_t], h_enc_all[b_t], pf_c, cf_c)
            o_f = o.float()
            preds[s0:s1] = (o_f[:, 0] + EPI_LOSS_WEIGHT * o_f[:, 1]).cpu().numpy()

    del h_enc_all, net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds


def score_tokens(
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    neg_per_pos: float = DEFAULT_NEG_PER_POS,
) -> None:
    if not TOKENS_PARQUET.exists():
        extract_token_features()
    store = CellGemmaTokenStore()
    run_standard_tracks(
        name="cellgemma_e4b_tokens",
        family=FAMILY,
        year=YEAR,
        paper=PAPER,
        notes=NOTES_TOKENS,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_tokens(
            store, tr, va, te, u, s, t, epochs=epochs, batch_size=batch_size, neg_per_pos=neg_per_pos
        ),
        human_only=True,
        uses_text_fm=True,
    )


def score_pert(
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    neg_per_pos: float = DEFAULT_NEG_PER_POS,
) -> None:
    if not PERT_DIR.exists():
        raise SystemExit(f"{PERT_DIR} missing; run --extract-pert on the GPU first")
    store = CellGemmaPertStore()
    run_standard_tracks(
        name="cellgemma_e4b_pert",
        family=FAMILY,
        year=YEAR,
        paper=PAPER,
        notes=NOTES_PERT,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_pert(
            store, tr, va, te, u, s, t, epochs=epochs, batch_size=batch_size, neg_per_pos=neg_per_pos
        ),
        human_only=True,
        uses_text_fm=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CellGemma-E4B frontier reference for SLB v1.1", allow_abbrev=False)
    ap.add_argument("--extract-tokens", action="store_true", help="rebuild the static token parquet on CPU")
    ap.add_argument("--extract-pert", action="store_true", help="GPU: contextualized Gene knockdown extraction")
    ap.add_argument("--score-pert", action="store_true", help="supervised probe over extracted hidden states")
    ap.add_argument("--score-zero-sl", action="store_true", help="native zero-SL from signed logit profiles")
    ap.add_argument("--tracks", default=",".join(ALL_TRACKS), help="comma-separated SLB tracks")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--seeds", default="42,101", help="comma-separated random seeds")
    ap.add_argument("--save-preds-dir", type=Path, help="optional directory to save per-track predictions")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="supervised probe training epochs")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="supervised probe minibatch size")
    ap.add_argument("--neg-per-pos", type=float, default=DEFAULT_NEG_PER_POS, help="neutrals per positive per epoch")
    ap.add_argument("--splits", type=str, default="train,val", help="splits to include in --extract-pert plan")
    ap.add_argument("--max-prompts", type=int, default=6000, help="budget for single-KD prompts")
    ap.add_argument("--max-doubles", type=int, default=1500, help="budget for double-KO prompts")
    ap.add_argument("--batch", type=int, default=4, help="4 fits the 3090 at ~20GB peak")
    ap.add_argument("--benchmark", type=int, default=0, help="measure --extract-pert throughput on N prompts and exit")
    ap.add_argument("--ckpt", type=int, default=1000, help="checkpoint extraction every N prompts")
    ap.add_argument("--append", action="store_true", help="skip already-extracted rows and append")
    return ap


def main() -> None:
    args, _ = build_arg_parser().parse_known_args()
    if args.extract_tokens:
        extract_token_features()
        return
    if args.extract_pert or args.benchmark > 0:
        extract_pert(args)
        return
    if args.score_pert:
        score_pert(epochs=args.epochs, batch_size=args.batch_size, neg_per_pos=args.neg_per_pos)
        return
    if args.score_zero_sl:
        score_zero_sl(args.split)
        return
    score_tokens(epochs=args.epochs, batch_size=args.batch_size, neg_per_pos=args.neg_per_pos)


if __name__ == "__main__":
    main()
