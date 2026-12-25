"""Full-data GPU training and multi-track evaluation entrypoint for MuSL."""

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
    SignedPairEpochSampler,
    get_device,
    run_standard_tracks,
    standardize_screen_epistasis,
)
from musl.model import (
    MuSLNet,
    MuSLStore,
    SpeciesDeviceContext,
    assemble_batch_inputs,
    extract_static_pair_table,
    fit_esm_standardizer,
    fit_stat_standardizer,
    lr_warmup_cosine,
    make_epoch_batches,
    prepare_human_context,
)


def _weighted_head_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    epi: torch.Tensor,
    weights: torch.Tensor,
    epi_weight: float = 0.45,
) -> torch.Tensor:
    w_sum = weights.sum()
    if float(w_sum.item()) <= 1e-8:
        return pred.new_tensor(0.0)
    w_norm = weights / w_sum
    bce = (F.binary_cross_entropy_with_logits(pred[:, 0].float(), y, reduction="none") * w_norm).sum()
    huber = (F.smooth_l1_loss(pred[:, 1].float(), epi, reduction="none") * w_norm).sum()
    return bce + epi_weight * huber


def fit_predict_musl(
    store: MuSLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    *,
    universal_only: bool,
    seed: int,
    track_name: str,
    epochs: int = 32,
    batch_size: int = 2048,
    eval_batch_size: int = 8192,
    neg_per_pos: float = 8.0,
    lr: float = 8e-4,
    weight_decay: float = 1e-2,
    aux_weight: float = 0.5,
    contrastive_weight: float = 0.1,
    epi_weight: float = 0.45,
) -> np.ndarray:
    """Train MuSL on 100% of `tr_df` via `SignedPairEpochSampler` and score `te_df`."""
    del va_df, track_name  # Fixed cosine schedule keeps val and test training recipes identical
    device = get_device(prefer_gpu=True)
    use_amp = device.type == "cuda"

    torch.manual_seed(seed)
    if use_amp:
        torch.cuda.manual_seed_all(seed)

    # Fit leak-free gene-level and cell-context normalizers strictly on `tr_df`
    h_ctx = prepare_human_context(tr_df, universal_only=universal_only)
    esm_mean, esm_std = fit_esm_standardizer(store, tr_df)
    cell_state_t = (
        torch.from_numpy(h_ctx.cell_state).to(device)
        if (not universal_only and h_ctx is not None)
        else None
    )

    tr_species = sorted(sp for sp in tr_df["species"].unique().to_list() if sp in store.sp)
    te_species = sorted(sp for sp in te_df["species"].unique().to_list() if sp in store.sp)
    all_active = sorted(set(tr_species) | set(te_species))
    sp_to_id = {sp: i for i, sp in enumerate(all_active)}

    # Extract static pair indices, biological scalars, and human cell context once for `tr_df`
    tr_table = extract_static_pair_table(tr_df, store, sp_to_id, h_ctx, universal_only=universal_only)
    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    gi_tr = (
        tr_df["gi_class"].to_numpy().astype(np.int64)
        if "gi_class" in tr_df.columns
        else y_tr.astype(np.int64)
    )
    epi_tr = standardize_screen_epistasis(tr_df)

    # Build per-species GPU contexts for training (pruned to exact 2-hop ego-subgraph of `tr_df` genes)
    tr_sp_contexts: dict[int, SpeciesDeviceContext] = {}
    for sp in tr_species:
        sid = sp_to_id[sp]
        m_sp = tr_table["sp_id"] == sid
        seed_nodes = np.concatenate([tr_table["ia"][m_sp], tr_table["ib"][m_sp]])
        tr_sp_contexts[sid] = SpeciesDeviceContext(
            store.sp[sp],
            esm_mean=esm_mean,
            esm_std=esm_std,
            universal_only=universal_only,
            device=device,
            active_nodes=seed_nodes,
        )

    stat_mean, stat_std = fit_stat_standardizer(tr_table, tr_sp_contexts, device=device, seed=seed)

    # Zero-discard sampler: 100% of SL positives and buffering pairs every epoch;
    # cycles through 100% of neutral negatives across epochs without replacement.
    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.4,
    )

    model = MuSLNet(unified_dim=256, gnn_hidden_dim=256, contrastive_temp=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for ep in range(epochs):
        lr_scale = lr_warmup_cosine(ep, epochs, warmup_epochs=min(2, max(1, epochs // 8)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * lr_scale

        ep_idx, ep_w = sampler.sample_epoch()
        batches = make_epoch_batches(len(ep_idx), batch_size)
        for s0, s1 in batches:
            b_idx = ep_idx[s0:s1]
            wb = torch.from_numpy(ep_w[s0:s1]).to(device)
            yb = torch.from_numpy(y_tr[b_idx]).to(device)
            gib = torch.from_numpy(gi_tr[b_idx]).to(device)
            epib = torch.from_numpy(epi_tr[b_idx]).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                batch_in = assemble_batch_inputs(
                    tr_table["sp_id"][b_idx],
                    tr_table["ia"][b_idx],
                    tr_table["ib"][b_idx],
                    tr_table["bio_static"][b_idx],
                    tr_table["ctx_pair"][b_idx],
                    tr_table["ctx_row"][b_idx],
                    sp_contexts=tr_sp_contexts,
                    stat_mean=stat_mean,
                    stat_std=stat_std,
                    cell_state_t=cell_state_t,
                    universal_only=universal_only,
                    device=device,
                    gnn_node_cache=None,
                    model=model,
                )
                out = model.forward_from_nodes(
                    batch_in["images"],
                    batch_in["stats"],
                    batch_in["has_expr"],
                    batch_in["bio"],
                    batch_in["fa"],
                    batch_in["fb"],
                    batch_in["ctx"],
                    batch_in["ha_gnn"],
                    batch_in["hb_gnn"],
                )

                loss_final = _weighted_head_loss(out["final_pred"], yb, epib, wb, epi_weight=epi_weight)
                loss_cnn = _weighted_head_loss(
                    out["cnn_pred"], yb, epib, wb * batch_in["has_expr"], epi_weight=epi_weight
                )
                loss_gnn = _weighted_head_loss(out["gnn_pred"], yb, epib, wb, epi_weight=epi_weight)
                loss_stat = _weighted_head_loss(out["stat_pred"], yb, epib, wb, epi_weight=epi_weight)
                loss_con = model.contrastive_loss(out["features"], gib, batch_in["has_expr"])
                loss = loss_final + aux_weight * (loss_cnn + loss_gnn + loss_stat) + contrastive_weight * loss_con

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    # Release training subgraph contexts before building full-graph evaluation contexts
    tr_sp_contexts.clear()
    if use_amp:
        torch.cuda.empty_cache()

    # Evaluation: strictly query-only columns from `te_df`, full-graph GNN computed once per species
    te_sp_contexts: dict[int, SpeciesDeviceContext] = {}
    gnn_node_cache: dict[int, torch.Tensor] = {}
    model.eval()
    with torch.no_grad():
        for sp in te_species:
            sid = sp_to_id[sp]
            sctx = SpeciesDeviceContext(
                store.sp[sp],
                esm_mean=esm_mean,
                esm_std=esm_std,
                universal_only=universal_only,
                device=device,
                active_nodes=None,
            )
            te_sp_contexts[sid] = sctx
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                gnn_node_cache[sid] = model.encode_graph_nodes(sctx.esm_gnn, sctx.adj_csr, sctx.adj_t_csr).float()

        preds = np.empty(len(te_df), dtype=np.float64)
        for s0 in range(0, len(te_df), eval_batch_size):
            sub_te = te_df.slice(s0, min(eval_batch_size, len(te_df) - s0))
            te_tab = extract_static_pair_table(sub_te, store, sp_to_id, h_ctx, universal_only=universal_only)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                batch_in = assemble_batch_inputs(
                    te_tab["sp_id"],
                    te_tab["ia"],
                    te_tab["ib"],
                    te_tab["bio_static"],
                    te_tab["ctx_pair"],
                    te_tab["ctx_row"],
                    sp_contexts=te_sp_contexts,
                    stat_mean=stat_mean,
                    stat_std=stat_std,
                    cell_state_t=cell_state_t,
                    universal_only=universal_only,
                    device=device,
                    gnn_node_cache=gnn_node_cache,
                    model=model,
                )
                out = model.forward_from_nodes(
                    batch_in["images"],
                    batch_in["stats"],
                    batch_in["has_expr"],
                    batch_in["bio"],
                    batch_in["fa"],
                    batch_in["fb"],
                    batch_in["ctx"],
                    batch_in["ha_gnn"],
                    batch_in["hb_gnn"],
                )
                fin = out["final_pred"].float()
                score = (fin[:, 0] + epi_weight * fin[:, 1]).cpu().numpy().astype(np.float64)
            preds[s0 : s0 + len(sub_te)] = score

    te_sp_contexts.clear()
    gnn_node_cache.clear()
    if use_amp:
        torch.cuda.empty_cache()
    return preds


def main() -> None:
    store = cache(MuSLStore)
    run_standard_tracks(
        name="musl",
        family="Tri-Branch CNN+Stat+GNN",
        year="2025",
        paper="MuSL (2025)",
        notes=(
            "Faithful tri-branch MuSL: 3-channel 32x32 2D expression density CNN + "
            "35-feature statistical expression & multi-omics residual MLP + "
            "2-layer pure-PyTorch ESM-2 3B PPI/STRING GraphSAGE with cross-modal attention, "
            "bounded adaptive modality gating, cross-modal contrastive alignment, and signed epistasis loss."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_musl(
            store(), tr, va, te, universal_only=u, seed=s, track_name=t
        ),
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
