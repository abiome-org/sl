"""GPU training and multi-track SLB evaluation entrypoint for MiT4SL."""

from __future__ import annotations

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
from _common import (
    SignedPairEpochSampler,
    get_device,
    run_standard_tracks,
    standardize_screen_epistasis,
)
from mit4sl.model import (
    MiT4SLNet,
    MiT4SLStore,
    build_cell_graph_bank,
    build_graph_bank,
    compute_mit4sl_loss,
    extract_raw_pair_arrays,
    fit_fold_scalers,
    fit_pair_scaler,
    predict_score_from_outputs,
    standardize_pair_feats,
)

from sl.features import load_human_cell_context


def _resolve_batch_size(epoch_size: int) -> int:
    if epoch_size <= 16_000:
        return 512
    if epoch_size <= 64_000:
        return 1024
    if epoch_size <= 160_000:
        return 2048
    return 4096


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def fit_and_predict_mit4sl(
    store: MiT4SLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    epochs: int = 36,
    neg_per_pos: float = 8.0,
    base_lr: float = 1.2e-3,
    min_lr: float = 5e-5,
    weight_decay: float = 1e-2,
    d_emb: int = 128,
    batch_size_override: int | None = None,
) -> np.ndarray:
    """Fit MiT4SL end-to-end on 100% of `tr_df` via zero-discard epoch sampling and score `te_df`."""
    del va_df, track_name
    if len(te_df) == 0:
        return np.empty(0, dtype=np.float64)

    _set_seeds(seed)
    device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tr_human_df = tr_df.filter(pl.col("species") == "human")
    tr_human_genes = (
        set(tr_human_df["gene_a"].to_list()) | set(tr_human_df["gene_b"].to_list())
        if len(tr_human_df) > 0
        else set()
    )
    h_ctx = (
        None
        if (universal_only or len(tr_human_genes) == 0)
        else load_human_cell_context(tr_human_genes if len(tr_human_genes) >= 32 else None)
    )

    scalers = fit_fold_scalers(store, tr_df, universal_only=universal_only)
    tr_species = sorted(tr_df["species"].unique().to_list())
    tr_graph_bank = build_graph_bank(store, tr_species, scalers, universal_only=universal_only, device=device)

    tr_human_contexts = tr_human_df["context"].unique().to_list() if (h_ctx is not None and len(tr_human_df) > 0) else []
    tr_cell_bank = build_cell_graph_bank(
        store,
        h_ctx,
        tr_human_contexts,
        tr_human_genes,
        tr_graph_bank.gid_map,
        device=device,
    )

    tr_pairs = extract_raw_pair_arrays(
        tr_df,
        store,
        tr_graph_bank.gid_map,
        h_ctx,
        tr_cell_bank.cell_row_to_bank,
        universal_only=universal_only,
    )
    pair_mean, pair_std = fit_pair_scaler(tr_pairs.pair_feats)
    tr_pair_feats = standardize_pair_feats(tr_pairs.pair_feats, pair_mean, pair_std)

    y_all = tr_df["label"].to_numpy().astype(np.float32)
    gi_all = (
        tr_df["gi_class"].to_numpy().astype(np.int8)
        if "gi_class" in tr_df.columns
        else y_all.astype(np.int8)
    )
    epi_all = standardize_screen_epistasis(tr_df)

    # Zero-discard sampler: retains 100% of positives & buffering pairs every epoch and cycles
    # through 100% of neutral negatives across epochs without replacement.
    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.4,
    )

    net = MiT4SLNet(d_emb=d_emb, kg_heads=4, kg_layers=3, cell_layers=4, dropout=0.20).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=base_lr, weight_decay=weight_decay)

    # Estimate total steps for smooth warmup + cosine schedule.
    est_epoch_size = sum(
        len(sampler._pos[sp]) + len(sampler._buf[sp]) + min(len(sampler._neu[sp]), max(1, round(max(len(sampler._pos[sp]), 1) * neg_per_pos)))
        for sp in sampler.species
    )
    batch_size = batch_size_override if batch_size_override is not None else _resolve_batch_size(est_epoch_size)
    steps_per_epoch = max(1, math.ceil(est_epoch_size / batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(2 * steps_per_epoch, max(1, total_steps // 10))
    global_step = 0

    try:
        net.train()
        for _ in range(epochs):
            ep_idx, ep_w = sampler.sample_epoch()
            n_ep = len(ep_idx)
            for s0 in range(0, n_ep, batch_size):
                s1 = min(n_ep, s0 + batch_size)
                b_rows = ep_idx[s0:s1]
                lr = _cosine_warmup_lr(global_step, total_steps, warmup_steps, base_lr, min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                kg_nodes, seq_nodes, cell_emb_bank = net.encode_banks(
                    tr_graph_bank,
                    tr_cell_bank,
                    universal_only=universal_only,
                )

                ia_b = torch.from_numpy(tr_pairs.ia[b_rows]).to(device, non_blocking=True)
                ib_b = torch.from_numpy(tr_pairs.ib[b_rows]).to(device, non_blocking=True)
                cid_b = torch.from_numpy(tr_pairs.cid[b_rows]).to(device, non_blocking=True)
                ga_b = torch.from_numpy(tr_pairs.ga_ctx[b_rows]).to(device, non_blocking=True)
                gb_b = torch.from_numpy(tr_pairs.gb_ctx[b_rows]).to(device, non_blocking=True)
                pf_b = torch.from_numpy(tr_pair_feats[b_rows]).to(device, non_blocking=True)
                pc_b = torch.from_numpy(tr_pairs.pair_ctx[b_rows]).to(device, non_blocking=True)

                y_b = torch.from_numpy(y_all[b_rows]).to(device, non_blocking=True)
                w_b = torch.from_numpy(ep_w[s0:s1]).to(device, non_blocking=True)
                epi_b = torch.from_numpy(epi_all[b_rows]).to(device, non_blocking=True)
                gi_b = torch.from_numpy(gi_all[b_rows]).to(device, non_blocking=True)

                outputs = net.score_pairs(
                    kg_nodes,
                    seq_nodes,
                    cell_emb_bank,
                    ia_b,
                    ib_b,
                    cid_b,
                    ga_b,
                    gb_b,
                    pf_b,
                    pc_b,
                    compute_contrastive=True,
                )
                loss, _ = compute_mit4sl_loss(outputs, y_b, w_b, epi_b, gi_b)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
                global_step += 1

        # Inference: encode active test species and cell-line subgraphs once, then score in chunks.
        net.eval()
        te_species = sorted(te_df["species"].unique().to_list())
        eval_graph_bank = build_graph_bank(store, te_species, scalers, universal_only=universal_only, device=device)

        te_human_contexts = (
            te_df.filter(pl.col("species") == "human")["context"].unique().to_list()
            if (h_ctx is not None and "human" in te_species)
            else []
        )
        eval_cell_bank = build_cell_graph_bank(
            store,
            h_ctx,
            te_human_contexts,
            tr_human_genes,
            eval_graph_bank.gid_map,
            device=device,
        )

        preds = np.empty(len(te_df), dtype=np.float64)
        with torch.no_grad():
            kg_nodes, seq_nodes, cell_emb_bank = net.encode_banks(
                eval_graph_bank,
                eval_cell_bank,
                universal_only=universal_only,
            )
            chunk_size = 32_768
            for s0 in range(0, len(te_df), chunk_size):
                sub_te = te_df.slice(s0, min(chunk_size, len(te_df) - s0))
                te_pairs = extract_raw_pair_arrays(
                    sub_te,
                    store,
                    eval_graph_bank.gid_map,
                    h_ctx,
                    eval_cell_bank.cell_row_to_bank,
                    universal_only=universal_only,
                )
                te_pf = standardize_pair_feats(te_pairs.pair_feats, pair_mean, pair_std)

                outputs = net.score_pairs(
                    kg_nodes,
                    seq_nodes,
                    cell_emb_bank,
                    torch.from_numpy(te_pairs.ia).to(device),
                    torch.from_numpy(te_pairs.ib).to(device),
                    torch.from_numpy(te_pairs.cid).to(device),
                    torch.from_numpy(te_pairs.ga_ctx).to(device),
                    torch.from_numpy(te_pairs.gb_ctx).to(device),
                    torch.from_numpy(te_pf).to(device),
                    torch.from_numpy(te_pairs.pair_ctx).to(device),
                    compute_contrastive=False,
                )
                scores = predict_score_from_outputs(outputs).detach().cpu().numpy().astype(np.float64)
                preds[s0 : s0 + len(sub_te)] = scores

        return preds
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    store = cache(MiT4SLStore)
    run_standard_tracks(
        name="mit4sl",
        family="Multi-Omics Triplet GNN",
        year="2025",
        paper="MiT4SL (bioRxiv Apr 2025)",
        notes=(
            "Pure-PyTorch multi-species MiT4SL with full-dimensional ESM2-3B + ESMC-6B + GO/Domain/PPI/STRING/expression "
            "encoders, 3-layer multi-relational HGT KG encoder, 4-layer residual DeepGCN/GENConv contextualized cell-line "
            "PPI subgraph encoder, and cell-line FiLM adaptation trained with zero-discard SignedPairEpochSampler using "
            "weighted SL BCE, signed epistasis Huber, cross-modal triplet InfoNCE, single-view auxiliary loss, and signed triplet margin loss."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_and_predict_mit4sl(store(), tr, va, te, u, s, t),
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
