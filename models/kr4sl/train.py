"""GPU training and multi-track evaluation entrypoint for KR4SL."""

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
import torch.nn.functional as F
from _common import (
    SignedPairEpochSampler,
    get_device,
    run_standard_tracks,
    standardize_screen_epistasis,
)
from kr4sl.model import (
    KR4SLGraphStore,
    KR4SLModel,
    apply_pair_standardizer,
    build_species_tensor_graph,
    extract_pair_arrays,
    fit_node_standardizer,
    fit_pair_standardizer,
)


def _cosine_warmup_lambda(total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.03):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def fit_and_predict_kr4sl(
    store: KR4SLGraphStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    *,
    universal_only: bool,
    seed: int,
    track_name: str,
    epochs: int = 36,
    steps_per_epoch: int = 16,
    neg_per_pos: float = 8.0,
    hidden_dim: int = 128,
    attn_dim: int = 32,
    n_layers: int = 3,
    dropout: float = 0.20,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    eval_batch_size: int = 65_536,
) -> np.ndarray:
    """Train KR4SL end-to-end on GPU with zero-discard signed epoch sampling and score `te_df`."""
    del va_df, track_name  # Selection splits leave va_df empty; keep schedule identical across splits.

    device = get_device()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    std_nodes = fit_node_standardizer(store, tr_df, universal_only=universal_only)

    all_species = sorted(store.sp.keys())
    tr_sp_ids, tr_ia, tr_ib, tr_mp_raw = extract_pair_arrays(tr_df, store, all_species)
    mp_mu, mp_sd = fit_pair_standardizer(tr_mp_raw)
    tr_mp = apply_pair_standardizer(tr_mp_raw, mp_mu, mp_sd)

    y_all = tr_df["label"].to_numpy().astype(np.float32)
    gi_all = (
        tr_df["gi_class"].to_numpy().astype(np.int8)
        if "gi_class" in tr_df.columns
        else y_all.astype(np.int8)
    )
    epi_all = standardize_screen_epistasis(tr_df)

    # Zero-discard sampler: 100% positives & buffering pairs every epoch, cycling 100% of neutrals.
    sampler = SignedPairEpochSampler(
        tr_df,
        neg_per_pos=neg_per_pos,
        seed=seed,
        pos_weight=2.5,
        buf_weight=1.4,
    )

    train_sp_indices = sorted({int(i) for i in np.unique(tr_sp_ids) if i >= 0})
    train_graphs = {
        sp_idx: build_species_tensor_graph(store.sp[all_species[sp_idx]], std_nodes[all_species[sp_idx]], device)
        for sp_idx in train_sp_indices
    }

    model = KR4SLModel(
        esmc_dim=store.esmc_dim,
        use_local_views=not universal_only,
        func_dim=store.func_dim,
        topo_dim=store.topo_dim,
        hidden_dim=hidden_dim,
        attn_dim=attn_dim,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)

    n_pos = int((y_all == 1.0).sum())
    n_buf = int((gi_all == -1).sum())
    n_neu = int(((y_all == 0.0) & (gi_all == 0)).sum())
    est_epoch_pairs = n_pos + n_buf + min(n_neu, max(1, round(max(n_pos, 1) * neg_per_pos)))
    eff_steps_per_epoch = min(steps_per_epoch, max(1, (est_epoch_pairs + 255) // 256))
    total_steps = max(1, epochs * eff_steps_per_epoch)
    warmup_steps = min(2 * eff_steps_per_epoch, max(1, total_steps // 10))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_warmup_lambda(total_steps, warmup_steps))

    model.train()
    for _ in range(epochs):
        ep_idx, ep_w = sampler.sample_epoch()
        if len(ep_idx) == 0:
            continue
        idx_chunks = np.array_split(ep_idx, eff_steps_per_epoch)
        w_chunks = np.array_split(ep_w, eff_steps_per_epoch)

        for step_idx, step_w in zip(idx_chunks, w_chunks):
            if len(step_idx) == 0:
                continue
            valid_sp = tr_sp_ids[step_idx] >= 0
            if not valid_sp.any():
                continue
            step_idx = step_idx[valid_sp]
            step_w = step_w[valid_sp]

            total_w = float(step_w.sum())
            if total_w <= 0.0:
                continue
            step_gi = gi_all[step_idx]
            pol_w_sum = float(step_w[step_gi != 0].sum())

            opt.zero_grad(set_to_none=True)
            step_sp_ids = tr_sp_ids[step_idx]
            # Stream one species's full-graph autograd pass per step so gradients match a
            # simultaneous multi-species super-batch while bounding VRAM to a single species.
            for sp_idx in np.unique(step_sp_ids):
                m_sp = step_sp_ids == sp_idx
                rows = step_idx[m_sp]
                w_sp = torch.from_numpy(step_w[m_sp]).to(device=device)
                ia_t = torch.from_numpy(tr_ia[rows]).to(device=device, dtype=torch.long)
                ib_t = torch.from_numpy(tr_ib[rows]).to(device=device, dtype=torch.long)
                mp_t = torch.from_numpy(tr_mp[rows]).to(device=device)
                y_t = torch.from_numpy(y_all[rows]).to(device=device)
                epi_t = torch.from_numpy(epi_all[rows]).to(device=device)
                gi_t = torch.from_numpy(gi_all[rows]).to(device=device)

                encoded = model.encode_graph(train_graphs[int(sp_idx)])
                logits = model.score_pairs(encoded, ia_t, ib_t, mp_t)

                bce = (F.binary_cross_entropy_with_logits(logits[:, 0], y_t, reduction="none") * w_sp).sum() / total_w
                reg = (F.smooth_l1_loss(logits[:, 1], epi_t, reduction="none") * w_sp).sum() / total_w
                loss_sp = bce + 0.35 * reg

                if pol_w_sum > 0.0:
                    pm = gi_t != 0
                    if pm.any():
                        y_pol = (gi_t[pm] == 1).float()
                        pol = (
                            F.binary_cross_entropy_with_logits(logits[pm, 2], y_pol, reduction="none") * w_sp[pm]
                        ).sum() / pol_w_sum
                        loss_sp = loss_sp + 0.25 * pol

                loss_sp.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

    model.eval()
    preds = np.zeros(len(te_df), dtype=np.float64)
    if len(te_df) > 0:
        te_sp_ids, te_ia, te_ib, te_mp_raw = extract_pair_arrays(te_df, store, all_species)
        te_mp = apply_pair_standardizer(te_mp_raw, mp_mu, mp_sd)

        with torch.no_grad():
            for sp_idx in np.unique(te_sp_ids):
                sp_i = int(sp_idx)
                if sp_i < 0:
                    continue
                sp_name = all_species[sp_i]
                graph = train_graphs.get(sp_i)
                if graph is None:
                    graph = build_species_tensor_graph(store.sp[sp_name], std_nodes[sp_name], device)
                encoded = model.encode_graph(graph)

                rows = np.flatnonzero(te_sp_ids == sp_i)
                ia_sp = te_ia[rows]
                ib_sp = te_ib[rows]
                n_stride = np.int64(len(store.sp[sp_name].genes) + 1)
                lo = np.minimum(ia_sp, ib_sp).astype(np.int64)
                hi = np.maximum(ia_sp, ib_sp).astype(np.int64)
                uniq_keys, first_idx, inv = np.unique(
                    lo * n_stride + hi,
                    return_index=True,
                    return_inverse=True,
                )
                del uniq_keys

                uniq_rows = rows[first_idx]
                uniq_scores = np.empty(len(uniq_rows), dtype=np.float64)
                for s0 in range(0, len(uniq_rows), eval_batch_size):
                    s1 = min(len(uniq_rows), s0 + eval_batch_size)
                    r_chunk = uniq_rows[s0:s1]
                    ia_t = torch.from_numpy(te_ia[r_chunk]).to(device=device, dtype=torch.long)
                    ib_t = torch.from_numpy(te_ib[r_chunk]).to(device=device, dtype=torch.long)
                    mp_t = torch.from_numpy(te_mp[r_chunk]).to(device=device)
                    out = model.score_pairs(encoded, ia_t, ib_t, mp_t)
                    sc = (out[:, 0] + 0.35 * out[:, 1] + 0.20 * out[:, 2]).detach().cpu().numpy().astype(np.float64)
                    uniq_scores[s0:s1] = sc

                preds[rows] = uniq_scores[inv]
                if sp_i not in train_graphs:
                    del graph
                del encoded

    del train_graphs, model, opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64, copy=False)


def main() -> None:
    store = cache(KR4SLGraphStore)
    run_standard_tracks(
        name="kr4sl",
        family="Heterogeneous KG Reasoning",
        year="2023",
        paper="KR4SL (Jiang et al., Bioinformatics 2023)",
        notes=(
            "Full-data GPU KR4SL: clean SL-free heterogeneous 9-relation biological KG "
            "(PPI, safe STRING, Ensembl paralogy, DIAMOND homology, co-complex, Reactome/KEGG pathway, "
            "GO, InterPro, idd) with full raw ESM-C 6B + local view projections, 3-hop relational "
            "attentive GNN + GRU state gate, and symmetric multi-hop path scoring under signed supervision."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_and_predict_kr4sl(
            store(), tr, va, te, universal_only=u, seed=s, track_name=t
        ),
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
