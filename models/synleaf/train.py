"""GPU training and multi-track evaluation entrypoint for dual-stage SynLeaF.

Trains faithful dual-stage SynLeaF (arXiv:2603.22369) on 100% of training pairs without discarding
any positives, buffering pairs, or neutral negatives via `SignedPairEpochSampler`:
  1. Stage 1a: Unsupervised Gaussian PoE-VAE pretraining strictly on training-orthogroup genes.
  2. Stage 1b: Independent unimodal teachers (`only_omics` PoE-VAE + cell-line context;
               `only_kg` 2-layer pure-PyTorch inductive R-GCN over 5 SL-free relations).
  3. Stage 2:  Frozen-teacher feature-level knowledge distillation (`UMT`) into freshly initialized
               multimodal students with symmetric cross-modal fusion and adaptive `UMT`/`UME`
               scoring.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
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
from synleaf.model import (
    PairPack,
    SpeciesDeviceBundle,
    SpeciesGeneBundle,
    SynLeaFModel,
    SynLeaFStore,
    bundle_to_device,
    extract_pair_pack,
    prepare_fold_gene_views,
)
from torch import nn

from sl.features import load_human_cell_context


@dataclass
class SynLeaFConfig:
    """Hyperparameters for dual-stage SynLeaF training."""

    stage1a_epochs: int = 20
    stage1a_batch_size: int = 512
    stage1a_lr: float = 1.5e-3

    omics_teacher_epochs: int = 18
    kg_teacher_epochs: int = 18
    umt_epochs: int = 32
    neg_per_pos: float = 8.0
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-3
    grad_clip: float = 2.0

    self_kl_weight: float = 0.05
    cross_kl_weight: float = 0.25
    lambda_distill: float = 1.0
    epi_loss_weight: float = 0.35
    epi_score_blend: float = 0.40

    hid_dim: int = 128
    stem_dim: int = 256
    kg_hidden_dim: int = 256
    vae_dropout: float = 0.2
    graph_dropout: float = 0.4
    mlp_dropout: float = 0.35
    mod_drop_p: float = 0.15


def _make_optimizer(modules: list[nn.Module], lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW optimizer excluding biases and LayerNorm parameters from L2 decay."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for mod in modules:
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "bias" in name or "norm" in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 2,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warm = min(warmup_epochs, max(1, total_epochs // 5))

    def lr_lambda(epoch: int) -> float:
        if epoch < warm:
            return float(epoch + 1) / float(max(warm, 1))
        progress = float(epoch - warm) / float(max(total_epochs - warm, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _build_epoch_steps(
    idx_ep: np.ndarray,
    w_ep: np.ndarray,
    sp_id: np.ndarray,
    species_names: tuple[str, ...],
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[list[list[tuple[str, np.ndarray, np.ndarray]]], float]:
    """Partition an epoch's sampled rows into species-grouped macro-steps with zero rows dropped.

    Headline/large species are split evenly across every step so each optimizer step receives a
    balanced multi-species gradient, while rare species run their full species R-GCN only 1-2 times
    per epoch instead of on every step.
    """
    ep_sp = sp_id[idx_ep]
    valid = ep_sp >= 0
    idx_ep = idx_ep[valid]
    w_ep = w_ep[valid]
    ep_sp = ep_sp[valid]

    by_sp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sid in np.unique(ep_sp):
        m = ep_sp == sid
        sp = species_names[int(sid)]
        s_idx = idx_ep[m]
        s_w = w_ep[m]
        perm = rng.permutation(len(s_idx))
        by_sp[sp] = (s_idx[perm], s_w[perm])

    if not by_sp:
        return [], 1.0

    total_w = max(float(w_ep.sum()), 1e-8)
    n_steps = max(1, max(math.ceil(len(v[0]) / batch_size) for v in by_sp.values()))
    steps: list[list[tuple[str, np.ndarray, np.ndarray]]] = [[] for _ in range(n_steps)]

    for sp, (s_idx, s_w) in by_sp.items():
        m = len(s_idx)
        if m >= batch_size:
            k = n_steps
            target_steps = np.arange(n_steps)
        else:
            k = min(n_steps, 2 if m >= 1024 else 1)
            target_steps = rng.choice(n_steps, size=k, replace=False)

        idx_splits = np.array_split(s_idx, k)
        w_splits = np.array_split(s_w, k)
        for st, c_idx, c_w in zip(target_steps, idx_splits, w_splits):
            if len(c_idx) > 0:
                steps[int(st)].append((sp, c_idx, c_w))

    non_empty = [st for st in steps if st]
    return non_empty, total_w


def _train_stage1a_poe_vae(
    model: SynLeaFModel,
    tr_bundles: dict[str, SpeciesGeneBundle],
    cfg: SynLeaFConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> None:
    """Stage 1a: Unsupervised Gaussian PoE-VAE pretraining strictly on training-orthogroup genes."""
    mod_lists: list[list[np.ndarray]] = [[] for _ in range(model.pretrain_omics_encoder.n_mods)]
    mask_list: list[np.ndarray] = []

    for sp in sorted(tr_bundles):
        b = tr_bundles[sp]
        if len(b.train_idx) == 0:
            continue
        for mi in range(len(mod_lists)):
            mod_lists[mi].append(b.mods[mi][b.train_idx])
        mask_list.append(b.mask[b.train_idx])

    if not mask_list:
        return

    x_mods = tuple(np.vstack(parts) for parts in mod_lists)
    m_all = np.vstack(mask_list)
    n_genes = len(m_all)

    opt = _make_optimizer([model.pretrain_omics_encoder], lr=cfg.stage1a_lr, weight_decay=1e-4)
    sched = _make_warmup_cosine_scheduler(opt, total_epochs=cfg.stage1a_epochs, warmup_epochs=2)
    model.pretrain_omics_encoder.train()

    for _ in range(cfg.stage1a_epochs):
        perm = rng.permutation(n_genes)
        for s0 in range(0, n_genes, cfg.stage1a_batch_size):
            idx = perm[s0 : s0 + cfg.stage1a_batch_size]
            if len(idx) == 0:
                continue
            b_mods = tuple(torch.from_numpy(x[idx]).to(device=device) for x in x_mods)
            b_mask = torch.from_numpy(m_all[idx]).to(device=device)
            loss = model.pretrain_omics_encoder.pretrain_loss(b_mods, b_mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.pretrain_omics_encoder.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()


def _weighted_pair_task_loss(
    out: torch.Tensor,
    y: torch.Tensor,
    epi: torch.Tensor,
    wb: torch.Tensor,
    epi_weight: float,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(out[:, 0], y, reduction="none")
    huber = F.smooth_l1_loss(out[:, 1], epi, reduction="none")
    return ((bce + epi_weight * huber) * wb).sum()


def _slice_pair_tensors(
    pack: PairPack,
    c_idx: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ia = torch.from_numpy(pack.ia[c_idx]).to(device=device, dtype=torch.long)
    ib = torch.from_numpy(pack.ib[c_idx]).to(device=device, dtype=torch.long)
    p_kg = torch.from_numpy(pack.pair_kg[c_idx]).to(device=device)
    c_pair = torch.from_numpy(pack.cell_pair[c_idx]).to(device=device)
    c_row = torch.from_numpy(pack.cell_row[c_idx]).to(device=device, dtype=torch.long)
    return ia, ib, p_kg, c_pair, c_row


def _train_omics_teacher(
    model: SynLeaFModel,
    tr_pack: PairPack,
    y_tr: np.ndarray,
    epi_tr: np.ndarray,
    dev_bundles: dict[str, SpeciesDeviceBundle],
    cell_state_t: torch.Tensor | None,
    sampler: SignedPairEpochSampler,
    cfg: SynLeaFConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> None:
    """Stage 1b-1: Train unimodal PoE-VAE Omics teacher (`only_omics`) on 100% of training pairs."""
    modules = [model.pretrain_omics_encoder, model.omics_ctx_enc, model.omics_classifier]
    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    opt = _make_optimizer(modules, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = _make_warmup_cosine_scheduler(opt, total_epochs=cfg.omics_teacher_epochs)

    for m in modules:
        m.train()

    for _ in range(cfg.omics_teacher_epochs):
        idx_ep, w_ep = sampler.sample_epoch()
        steps, total_w = _build_epoch_steps(idx_ep, w_ep, tr_pack.sp_id, tr_pack.species_names, cfg.batch_size, rng)
        if not steps:
            continue
        scale = float(len(steps)) / total_w

        for step_chunks in steps:
            opt.zero_grad(set_to_none=True)
            for sp, c_idx, c_w in step_chunks:
                ia, ib, p_kg, c_pair, c_row = _slice_pair_tensors(tr_pack, c_idx, device)
                yb = torch.from_numpy(y_tr[c_idx]).to(device=device)
                eb = torch.from_numpy(epi_tr[c_idx]).to(device=device)
                wb = torch.from_numpy(c_w).to(device=device)

                out, self_kl, cross_kl = model.forward_only_omics(
                    dev_bundles[sp], ia, ib, p_kg, c_pair, c_row, cell_state_t, sample=True
                )
                task_loss = _weighted_pair_task_loss(out, yb, eb, wb, cfg.epi_loss_weight) * scale
                kl_loss = (cfg.self_kl_weight * self_kl + cfg.cross_kl_weight * cross_kl) * (wb.sum() * scale)
                (task_loss + kl_loss).backward()

            nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
        sched.step()


def _train_kg_teacher(
    model: SynLeaFModel,
    tr_pack: PairPack,
    y_tr: np.ndarray,
    epi_tr: np.ndarray,
    dev_bundles: dict[str, SpeciesDeviceBundle],
    kg_x0_dev: dict[str, torch.Tensor],
    sampler: SignedPairEpochSampler,
    cfg: SynLeaFConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> None:
    """Stage 1b-2: Train unimodal 2-layer inductive R-GCN KG teacher (`only_kg`)."""
    modules = [model.pretrain_kg_encoder, model.kg_classifier]
    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    opt = _make_optimizer(modules, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = _make_warmup_cosine_scheduler(opt, total_epochs=cfg.kg_teacher_epochs)

    for m in modules:
        m.train()

    for _ in range(cfg.kg_teacher_epochs):
        idx_ep, w_ep = sampler.sample_epoch()
        steps, total_w = _build_epoch_steps(idx_ep, w_ep, tr_pack.sp_id, tr_pack.species_names, cfg.batch_size, rng)
        if not steps:
            continue
        scale = float(len(steps)) / total_w

        for step_chunks in steps:
            opt.zero_grad(set_to_none=True)
            for sp, c_idx, c_w in step_chunks:
                ia, ib, p_kg, _, _ = _slice_pair_tensors(tr_pack, c_idx, device)
                yb = torch.from_numpy(y_tr[c_idx]).to(device=device)
                eb = torch.from_numpy(epi_tr[c_idx]).to(device=device)
                wb = torch.from_numpy(c_w).to(device=device)

                out = model.forward_only_kg(kg_x0_dev[sp], dev_bundles[sp].adjs, ia, ib, p_kg)
                loss = _weighted_pair_task_loss(out, yb, eb, wb, cfg.epi_loss_weight) * scale
                loss.backward()

            nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
        sched.step()


def _train_stage2_umt(
    model: SynLeaFModel,
    tr_pack: PairPack,
    y_tr: np.ndarray,
    epi_tr: np.ndarray,
    dev_bundles: dict[str, SpeciesDeviceBundle],
    kg_x0_dev: dict[str, torch.Tensor],
    teacher_omics_dev: dict[str, torch.Tensor],
    teacher_kg_dev: dict[str, torch.Tensor],
    cell_state_t: torch.Tensor | None,
    sampler: SignedPairEpochSampler,
    cfg: SynLeaFConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> None:
    """Stage 2: Train multimodal UMT students with frozen-teacher feature-level distillation."""
    modules = [model.distill_omics_encoder, model.distill_kg_encoder, model.umt_ctx_enc, model.umt_classifier]
    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    opt = _make_optimizer(modules, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = _make_warmup_cosine_scheduler(opt, total_epochs=cfg.umt_epochs)

    for m in modules:
        m.train()

    for _ in range(cfg.umt_epochs):
        idx_ep, w_ep = sampler.sample_epoch()
        steps, total_w = _build_epoch_steps(idx_ep, w_ep, tr_pack.sp_id, tr_pack.species_names, cfg.batch_size, rng)
        if not steps:
            continue
        scale = float(len(steps)) / total_w

        for step_chunks in steps:
            opt.zero_grad(set_to_none=True)
            for sp, c_idx, c_w in step_chunks:
                ia, ib, p_kg, c_pair, c_row = _slice_pair_tensors(tr_pack, c_idx, device)
                yb = torch.from_numpy(y_tr[c_idx]).to(device=device)
                eb = torch.from_numpy(epi_tr[c_idx]).to(device=device)
                wb = torch.from_numpy(c_w).to(device=device)

                out, distill_loss, self_kl, cross_kl = model.forward_umt(
                    dev_bundles[sp],
                    kg_x0_dev[sp],
                    ia,
                    ib,
                    p_kg,
                    c_pair,
                    c_row,
                    cell_state_t,
                    teacher_omics_all=teacher_omics_dev[sp],
                    teacher_kg_all=teacher_kg_dev[sp],
                    sample=True,
                )
                task_loss = _weighted_pair_task_loss(out, yb, eb, wb, cfg.epi_loss_weight) * scale
                reg_loss = (
                    cfg.lambda_distill * distill_loss
                    + cfg.self_kl_weight * self_kl
                    + cfg.cross_kl_weight * cross_kl
                ) * (wb.sum() * scale)
                (task_loss + reg_loss).backward()

            nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
        sched.step()


@torch.no_grad()
def _predict_test(
    model: SynLeaFModel,
    store: SynLeaFStore,
    te_pack: PairPack,
    all_bundles: dict[str, SpeciesGeneBundle],
    dev_bundles: dict[str, SpeciesDeviceBundle],
    kg_x0_cpu: dict[str, np.ndarray],
    cell_state_t: torch.Tensor | None,
    cfg: SynLeaFConfig,
    device: torch.device,
    chunk_size: int = 65_536,
) -> np.ndarray:
    """Run deterministic gene encoding once per test species and score pairs via UMT-UME fusion."""
    model.eval()
    preds = np.zeros(te_pack.n, dtype=np.float64)
    if te_pack.n == 0:
        return preds

    for sid in np.unique(te_pack.sp_id):
        if int(sid) < 0:
            continue
        sp = te_pack.species_names[int(sid)]
        if sp not in all_bundles:
            continue

        rows = np.flatnonzero(te_pack.sp_id == sid)
        sp_dev = dev_bundles.get(sp)
        ephemeral = sp_dev is None
        if sp_dev is None:
            sp_dev = bundle_to_device(sp, store, all_bundles[sp], device)

        kg_x0 = torch.from_numpy(kg_x0_cpu[sp]).to(device=device)
        h_o_t = model.encode_species_omics_all(model.pretrain_omics_encoder, sp_dev)
        h_k_t = model.pretrain_kg_encoder(kg_x0, sp_dev.adjs)
        h_o_s = model.encode_species_omics_all(model.distill_omics_encoder, sp_dev)
        h_k_s = model.distill_kg_encoder(kg_x0, sp_dev.adjs)

        for s0 in range(0, len(rows), chunk_size):
            sl = rows[s0 : s0 + chunk_size]
            ia, ib, p_kg, c_pair, c_row = _slice_pair_tensors(te_pack, sl, device)
            sc = model.score_pairs_adaptive(
                h_o_t,
                h_k_t,
                h_o_s,
                h_k_s,
                sp_dev.mask,
                sp_dev.kg_has_nbr,
                ia,
                ib,
                p_kg,
                c_pair,
                c_row,
                cell_state_t,
                epi_blend=cfg.epi_score_blend,
            )
            preds[sl] = sc.detach().cpu().numpy().astype(np.float64)

        del kg_x0, h_o_t, h_k_t, h_o_s, h_k_s
        if ephemeral:
            del sp_dev

    return preds


def fit_and_predict_synleaf(
    store: SynLeaFStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    cfg: SynLeaFConfig | None = None,
) -> np.ndarray:
    """Fit dual-stage SynLeaF on 100% of `tr_df` and return finite float64 predictions for `te_df`."""
    del va_df, track_name
    cfg = cfg or SynLeaFConfig()
    device = get_device()

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    tr_species = sorted(sp for sp in tr_df["species"].unique().to_list() if sp in store.sp)
    te_species = sorted(sp for sp in te_df["species"].unique().to_list() if sp in store.sp)
    active_species = sorted(set(tr_species) | set(te_species))

    # Human cancer cell-line multi-omics fitted strictly on human training orthogroup genes
    tr_h_df = tr_df.filter(pl.col("species") == "human")
    tr_h_genes = set(tr_h_df["gene_a"].to_list()) | set(tr_h_df["gene_b"].to_list())
    h_ctx = None if universal_only else load_human_cell_context(tr_h_genes if len(tr_h_genes) >= 32 else None)
    cell_state_t = (
        torch.from_numpy(h_ctx.cell_state).to(device=device)
        if (not universal_only and h_ctx is not None)
        else None
    )

    all_bundles = prepare_fold_gene_views(store, tr_df, active_species, universal_only=universal_only)
    tr_bundles = {sp: all_bundles[sp] for sp in tr_species if sp in all_bundles}

    tr_pack = extract_pair_pack(tr_df, store, h_ctx, universal_only=universal_only)
    te_pack = extract_pair_pack(te_df, store, h_ctx, universal_only=universal_only)
    y_tr = tr_df["label"].to_numpy().astype(np.float32)
    epi_tr = standardize_screen_epistasis(tr_df)

    model = SynLeaFModel(
        universal_only=universal_only,
        hid_dim=cfg.hid_dim,
        stem_dim=cfg.stem_dim,
        kg_hidden_dim=cfg.kg_hidden_dim,
        vae_dropout=cfg.vae_dropout,
        graph_dropout=cfg.graph_dropout,
        mlp_dropout=cfg.mlp_dropout,
        mod_drop_p=cfg.mod_drop_p,
    ).to(device)

    # Stage 1a: Unsupervised PoE-VAE pretraining strictly on training-orthogroup genes
    _train_stage1a_poe_vae(model, tr_bundles, cfg, device, rng)

    # Snapshot Stage-1a PoE latents across active species BEFORE supervised fine-tuning so
    # zero-shot test species share the exact same inductive KG node input space as train species
    dev_bundles: dict[str, SpeciesDeviceBundle] = {}
    kg_x0_cpu: dict[str, np.ndarray] = {}
    kg_x0_dev: dict[str, torch.Tensor] = {}
    for sp in active_species:
        if sp not in all_bundles:
            continue
        sp_dev = bundle_to_device(sp, store, all_bundles[sp], device)
        z0 = model.encode_species_omics_all(model.pretrain_omics_encoder, sp_dev)
        x0 = torch.cat((sp_dev.kg_struct, z0), dim=-1)
        kg_x0_cpu[sp] = x0.detach().cpu().numpy()
        if sp in tr_bundles:
            dev_bundles[sp] = sp_dev
            kg_x0_dev[sp] = x0
        else:
            del sp_dev, x0
        del z0

    # Stage 1b: Train independent unimodal teachers on 100% of training pairs (zero discarding)
    omics_sampler = SignedPairEpochSampler(tr_df, neg_per_pos=cfg.neg_per_pos, seed=seed)
    _train_omics_teacher(
        model, tr_pack, y_tr, epi_tr, dev_bundles, cell_state_t, omics_sampler, cfg, device, rng
    )

    kg_sampler = SignedPairEpochSampler(tr_df, neg_per_pos=cfg.neg_per_pos, seed=seed + 1009)
    _train_kg_teacher(
        model, tr_pack, y_tr, epi_tr, dev_bundles, kg_x0_dev, kg_sampler, cfg, device, rng
    )

    # Freeze teachers and cache deterministic teacher node embeddings for Stage-2 distillation
    model.freeze_teachers()
    teacher_omics_dev: dict[str, torch.Tensor] = {}
    teacher_kg_dev: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for sp, sp_dev in dev_bundles.items():
            teacher_omics_dev[sp] = model.encode_species_omics_all(model.pretrain_omics_encoder, sp_dev)
            teacher_kg_dev[sp] = model.pretrain_kg_encoder(kg_x0_dev[sp], sp_dev.adjs)

    # Stage 2: Cross-modal knowledge distillation (UMT)
    umt_sampler = SignedPairEpochSampler(tr_df, neg_per_pos=cfg.neg_per_pos, seed=seed + 2027)
    _train_stage2_umt(
        model,
        tr_pack,
        y_tr,
        epi_tr,
        dev_bundles,
        kg_x0_dev,
        teacher_omics_dev,
        teacher_kg_dev,
        cell_state_t,
        umt_sampler,
        cfg,
        device,
        rng,
    )

    preds = _predict_test(
        model, store, te_pack, all_bundles, dev_bundles, kg_x0_cpu, cell_state_t, cfg, device
    )

    del model, dev_bundles, kg_x0_dev, teacher_omics_dev, teacher_kg_dev, cell_state_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not np.isfinite(preds).all():
        raise ValueError("SynLeaF produced non-finite predictions")
    return preds


def main() -> None:
    store = cache(SynLeaFStore)
    run_standard_tracks(
        name="synleaf",
        family="PoE-VAE + RGCN + Distillation",
        year="2026",
        paper="SynLeaF (arXiv:2603.22369, Mar 2026)",
        notes=(
            "Dual-stage SynLeaF: Stage-1a unsupervised full-resolution Gaussian PoE-VAE on training "
            "genes + Stage-1b unimodal teachers (full-dim M x M cross-modal PoE-VAE with human "
            "cell-line multi-omics; 2-layer pure-PyTorch inductive R-GCN over 5 SL-free relations: "
            "PPI, STRING, paralog, DIAMOND, shared functional annotations) + Stage-2 frozen-teacher "
            "feature-level distillation (UMT) and modality-gated UMT/UME adaptive fusion trained "
            "with zero-discard SignedPairEpochSampler."
        ),
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_and_predict_synleaf(store(), tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
