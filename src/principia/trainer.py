"""Modular training, inference, checkpointing, and clinical holdout evaluation for Principia."""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from models._common import compute_signed_weights, standardize_screen_epistasis
from sl.data import HUMAN_EXPR_MIN_THRESHOLD
from principia.corpus import (
    CorpusState,
    FlatCorpus,
    MAX_PERT_TOKENS,
    MECH_KD_ID,
    MECH_KO_ID,
    N_HET_THERMOS,
    N_PARA_THERMOS,
    N_PERT_ROLES,
    N_PERT_THERMOS,
    N_ROUTE_THERMOS,
    SPECIES_LIST,
    SPECIES_TO_ID,
    SPLIT_TO_ID,
)
from principia.losses import (
    base_counterfactual_loss,
    base_pert_thermo_loss,
    evo_masked_clade_loss,
    full_combinatorial_loss,
    l2_sp_loss,
    para_struct_thermo_loss,
    route_het_thermo_loss,
)
from principia.model import (
    BASE_HEAD_WEIGHTS,
    MECH_HEAD_NAMES,
    N_SPECIES,
    PAN_HEAD_NAMES,
    PrincipiaConfig,
    PrincipiaModel,
)
from sl.eval import fast_auroc


# ---------------------------------------------------------------------------
# Device, Autocast, Schedule, and Checkpointing Helpers
# ---------------------------------------------------------------------------


def _autocast(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    nb = device.type == "cuda"
    return {k: v.to(device, non_blocking=nb) for k, v in batch.items()}


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def sync_config_with_corpus(cfg: PrincipiaConfig, corpus: FlatCorpus) -> PrincipiaConfig:
    """Ensure embedding table sizes accommodate all vocabularies present in `corpus`."""
    return PrincipiaConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ffn_mult=cfg.ffn_mult,
        dropout=cfg.dropout,
        attn_dropout=cfg.attn_dropout,
        n_evo_sources=max(cfg.n_evo_sources, len(corpus.state.evo_source_to_id) + 8),
        n_evo_timescales=max(cfg.n_evo_timescales, 6),
        n_route_thermos=max(cfg.n_route_thermos, N_ROUTE_THERMOS),
        n_het_thermos=max(cfg.n_het_thermos, N_HET_THERMOS),
        n_para_thermos=max(cfg.n_para_thermos, N_PARA_THERMOS),
        n_pert_assays=max(cfg.n_pert_assays, len(corpus.state.pert_assay_to_id) + 8),
        n_pert_roles=max(cfg.n_pert_roles, N_PERT_ROLES),
        n_pert_thermos=max(cfg.n_pert_thermos, N_PERT_THERMOS),
        n_lineages=max(cfg.n_lineages, len(corpus.state.lineage_to_id) + 8),
        n_mechanisms=max(cfg.n_mechanisms, 4),
        max_evo_tokens=cfg.max_evo_tokens,
        max_backup_tokens=cfg.max_backup_tokens,
        max_pert_tokens=max(cfg.max_pert_tokens, MAX_PERT_TOKENS),
    )


def expand_model_for_corpus(model: PrincipiaModel, corpus: FlatCorpus, device: torch.device) -> PrincipiaModel:
    """Expand vocab-sized embedding/head rows cleanly if `corpus` grew beyond `model.cfg`."""
    new_cfg = sync_config_with_corpus(model.cfg, corpus)
    if (
        new_cfg.n_evo_sources == model.cfg.n_evo_sources
        and new_cfg.n_route_thermos == model.cfg.n_route_thermos
        and new_cfg.n_het_thermos == model.cfg.n_het_thermos
        and new_cfg.n_para_thermos == model.cfg.n_para_thermos
        and new_cfg.n_pert_assays == model.cfg.n_pert_assays
        and new_cfg.n_pert_thermos == model.cfg.n_pert_thermos
        and new_cfg.n_lineages == model.cfg.n_lineages
    ):
        return model
    expanded = PrincipiaModel(new_cfg).to(device)
    old_sd = model.state_dict()
    new_sd = expanded.state_dict()
    for k, old_t in old_sd.items():
        if old_t.shape == new_sd[k].shape:
            new_sd[k].copy_(old_t)
        elif old_t.ndim == new_sd[k].ndim and all(o <= n for o, n in zip(old_t.shape, new_sd[k].shape)):
            slices = tuple(slice(0, s) for s in old_t.shape)
            new_sd[k][slices].copy_(old_t)
        else:
            raise ValueError(f"Incompatible checkpoint shape for {k}: {old_t.shape} vs {new_sd[k].shape}")
    expanded.load_state_dict(new_sd, strict=True)
    return expanded


def save_checkpoint(
    path: Path,
    model: PrincipiaModel,
    corpus: FlatCorpus,
    *,
    stage: str,
    step: int,
    seed: int,
    metrics: dict[str, Any] | None = None,
    track: str = "",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    payload = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "cfg": model.cfg.to_dict(),
        "corpus_state": corpus.state.to_dict(),
        "stage": stage,
        "step": int(step),
        "seed": int(seed),
        "track": track,
        "metrics": metrics or {},
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: Path | str,
    device: torch.device,
) -> tuple[PrincipiaModel, PrincipiaConfig, CorpusState, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    blob = torch.load(p, map_location=device, weights_only=False)
    cfg = PrincipiaConfig.from_dict(blob["cfg"])
    c_state = CorpusState.from_dict(blob["corpus_state"])
    model = PrincipiaModel(cfg).to(device)
    model.load_state_dict(blob["model"], strict=True)
    meta = {k: v for k, v in blob.items() if k not in ("model", "cfg", "corpus_state")}
    return model, cfg, c_state, meta


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 1: Train `Principia-Evo` (0 Lab Perturbations, 0 SL Labels)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_evo_calibration_unlabeled(
    model: PrincipiaModel,
    corpus: FlatCorpus,
    *,
    splits: tuple[str, ...] = ("train",),
    n_per_species: int = 1024,
    batch_size: int = 128,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fit per-species + global fallback unlabeled `(mean, std)` buffers for Stage-1 heads (`para, evo, route, het`)."""
    device = device or next(model.parameters()).device
    rng = np.random.default_rng(seed + 4099)
    allow = np.zeros(len(corpus.pu_keys), dtype=bool)
    for s in splits:
        allow |= corpus.pu_split_id == SPLIT_TO_ID[s]

    was_training = model.training
    model.eval()
    # Stage-1 calibrates pan slots 3:para, 4:evo, 5:route, 6:het
    slot_map = ((3, "para"), (4, "evo"), (5, "route"), (6, "het"))
    all_raw: list[np.ndarray] = []
    sp_stats: dict[str, dict[str, float]] = {}

    model.pan_sp_valid.zero_()
    for sp_i in range(N_SPECIES):
        cand = np.flatnonzero(allow & (corpus.pu_sp_id == sp_i))
        if cand.size < 32:
            continue
        take = rng.choice(cand, size=min(n_per_species, cand.size), replace=False)
        chunks: list[np.ndarray] = []
        for s in range(0, len(take), batch_size):
            sub = take[s : s + batch_size]
            b_evo = _to_device(
                corpus.assemble_batch(corpus.pu_sp_id[sub], corpus.pu_ga[sub], corpus.pu_gb[sub], regime="evo"),
                device,
            )
            enc = model.encode(b_evo, disable_dropout=True, mask_live_cell=True)
            h_cls = enc["h_cls"]
            vals = np.stack(
                [
                    model.predict_eta_para(h_cls).float().cpu().numpy(),
                    model.predict_eta_evo(h_cls).float().cpu().numpy(),
                    model.predict_eta_route(h_cls).float().cpu().numpy(),
                    model.predict_eta_het(h_cls).float().cpu().numpy(),
                ],
                axis=1,
            )
            chunks.append(vals)
        arr = np.concatenate(chunks, axis=0)
        all_raw.append(arr)
        mu = arr.mean(axis=0).astype(np.float32)
        sd = np.maximum(arr.std(axis=0), 1e-3).astype(np.float32)
        for j, (slot, nm) in enumerate(slot_map):
            model.pan_sp_mean[sp_i, slot] = float(mu[j])
            model.pan_sp_std[sp_i, slot] = float(sd[j])
        model.pan_sp_valid[sp_i] = True
        sp_stats[SPECIES_LIST[sp_i]] = {
            f"{nm}_mean": float(mu[j]) for j, (_, nm) in enumerate(slot_map)
        } | {f"{nm}_std": float(sd[j]) for j, (_, nm) in enumerate(slot_map)}

    if all_raw:
        pooled = np.concatenate(all_raw, axis=0)
        g_mu = pooled.mean(axis=0).astype(np.float32)
        g_sd = np.maximum(pooled.std(axis=0), 1e-3).astype(np.float32)
        for j, (slot, _) in enumerate(slot_map):
            model.pan_global_mean[slot] = float(g_mu[j])
            model.pan_global_std[slot] = float(g_sd[j])

    model.evo_calibrated.fill_(True)
    if was_training:
        model.train()
    return {"per_species": sp_stats, "n_calibrated_species": int(model.pan_sp_valid.sum().item())}


def train_principia_evo(
    corpus: FlatCorpus,
    cfg: PrincipiaConfig,
    *,
    steps: int = 6000,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    lambda_rh: float = 0.50,
    lambda_para: float = 0.75,
    seed: int = 42,
    pretrain_splits: tuple[str, ...] = ("train",),
    out_dir: Path | None = None,
    device: torch.device | None = None,
    log_every: int = 200,
) -> tuple[PrincipiaModel, dict[str, Any]]:
    """Train `Principia-Evo` 4 disentangled unsupervised heads (`evo`, `route`, `het`, `para`, 0 pert, 0 SL)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(seed)
    cfg = sync_config_with_corpus(cfg, corpus)
    model = PrincipiaModel(cfg).to(device)
    rng = np.random.default_rng(seed)

    pool_idx, pool_cdf = corpus.get_evo_pool(splits=pretrain_splits, min_evo_tokens=1)
    has_rh = bool(corpus.pu_has_route.any() or corpus.pu_has_het_cpx.any())
    route_idx, route_cdf, het_idx, het_cdf = (
        corpus.get_route_het_pools(splits=pretrain_splits)
        if has_rh
        else (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    )
    has_rh = bool(route_idx.size > 0 or het_idx.size > 0)
    has_para = bool(corpus.pu_has_para_struct.any())
    para_pool_idx, para_pool_cdf = (
        corpus.get_para_struct_pool(splits=pretrain_splits)
        if has_para
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warmup = max(20, min(300, steps // 10))

    model.train()
    t0 = time.perf_counter()
    running: dict[str, float] = {}
    n_acc = 0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = _to_device(corpus.sample_evo_batch(pool_idx, pool_cdf, batch_size, rng), device)
        rh_b = (
            _to_device(
                corpus.sample_route_het_batch(
                    route_idx, route_cdf, het_idx, het_cdf, max(16, batch_size // 2), rng
                ),
                device,
            )
            if has_rh
            else None
        )
        para_b = (
            _to_device(
                corpus.sample_para_struct_batch(para_pool_idx, para_pool_cdf, max(16, batch_size // 2), rng),
                device,
            )
            if has_para
            else None
        )
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            loss, m = evo_masked_clade_loss(model, batch)
            if rh_b is not None and lambda_rh > 0.0:
                loss_rh, mrh = route_het_thermo_loss(model, rh_b)
                loss = loss + lambda_rh * loss_rh
                m["route"] = mrh["route"]
                m["het"] = mrh["het"]
            else:
                m["route"] = 0.0
                m["het"] = 0.0
            if para_b is not None and lambda_para > 0.0:
                loss_p, mp = para_struct_thermo_loss(model, para_b)
                loss = loss + lambda_para * loss_p
                m["para_thermo"] = mp["para_thermo"]
                m["eta_para_std"] = mp["eta_para_std"]
            else:
                m["para_thermo"] = 0.0
                m["eta_para_std"] = 0.0
            m["loss"] = float(loss.detach())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite Principia-Evo loss at step {step}: {m}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        for k, v in m.items():
            running[k] = running.get(k, 0.0) + v
        n_acc += 1

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            avg = {k: v / max(n_acc, 1) for k, v in running.items()}
            print(
                f"  [Principia-Evo s={seed} {step+1:5d}/{steps}] "
                f"loss={avg['loss']:.4f} clade={avg['clade']:.4f} route={avg['route']:.4f} "
                f"het={avg['het']:.4f} para={avg['para_thermo']:.4f} "
                f"aux_e={avg['aux_evo']:.4f} aux_b={avg['aux_bio']:.4f} "
                f"sig={avg['sigreg']:.4f} eta_sd={avg['eta_std']:.2f} p_sd={avg['eta_para_std']:.2f} "
                f"lr={cur_lr:.2e} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            running.clear()
            n_acc = 0

    cal_stats = fit_evo_calibration_unlabeled(
        model, corpus, splits=pretrain_splits, n_per_species=1024, seed=seed, device=device
    )
    summary = {
        "stage": "evo",
        "steps": steps,
        "seed": seed,
        "params": model.param_count(),
        "calibration": cal_stats,
        "elapsed_s": time.perf_counter() - t0,
    }
    if out_dir is not None:
        ckpt_p = save_checkpoint(
            Path(out_dir) / f"principia_evo_s{seed}.pt",
            model,
            corpus,
            stage="evo",
            step=steps,
            seed=seed,
            metrics=summary,
        )
        summary["ckpt"] = str(ckpt_p)
    return model, summary


# ---------------------------------------------------------------------------
# Stage 2: Train `Principia-Base` (Initialized from Evo + 3 Pert Heads + Viab/Recoil, 0 SL)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_base_calibration_unlabeled(
    model: PrincipiaModel,
    corpus: FlatCorpus,
    *,
    splits: tuple[str, ...] = ("train",),
    n_per_species: int = 1024,
    batch_size: int = 128,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute per-species + global fallback unlabeled standardization buffers for all 7 pan heads + human ctx scalers (0 SL)."""
    device = device or next(model.parameters()).device
    rng = np.random.default_rng(seed + 7919)
    allow = np.zeros(len(corpus.pu_keys), dtype=bool)
    for s in splits:
        allow |= corpus.pu_split_id == SPLIT_TO_ID[s]
    h_sp = SPECIES_TO_ID["human"]
    h_scs = corpus.cell_states.get(h_sp)
    h_exact_ctxs = [c for c in h_scs.ctx_to_idx.keys() if c != "__pan__"] if h_scs is not None else []
    if not h_exact_ctxs:
        h_exact_ctxs = ["__pan__"]

    was_training = model.training
    model.eval()
    all_raw: list[np.ndarray] = []
    er_h_parts: list[np.ndarray] = []
    mn_h_parts: list[np.ndarray] = []
    sp_stats: dict[str, dict[str, float]] = {}

    model.pan_sp_valid.zero_()
    for sp_i in range(N_SPECIES):
        cand = np.flatnonzero(allow & (corpus.pu_sp_id == sp_i))
        if cand.size < 32:
            continue
        take = rng.choice(cand, size=min(n_per_species, cand.size), replace=False)
        chunks: list[np.ndarray] = []
        is_h = sp_i == h_sp
        for s in range(0, len(take), batch_size):
            sub = take[s : s + batch_size]
            sp_ids = corpus.pu_sp_id[sub]
            ga = corpus.pu_ga[sub]
            gb = corpus.pu_gb[sub]
            doses = np.full(len(sub), 0.0 if sp_i in (0, 1, 2) else 0.2, dtype=np.float32)
            mechs = np.full(len(sub), MECH_KO_ID if sp_i in (0, 1, 2) else MECH_KD_ID, dtype=np.int64)
            if is_h:
                ctxs = [h_exact_ctxs[int(rng.integers(0, len(h_exact_ctxs)))] for _ in range(len(sub))]
                b_obs_c = corpus.assemble_batch(
                    sp_ids, ga, gb, contexts=ctxs, mech_ids=mechs, doses=doses, regime="base"
                )
            else:
                b_obs_c = corpus.assemble_batch(
                    sp_ids, ga, gb, contexts=["__pan__"] * len(sub), mech_ids=mechs, doses=doses, regime="base"
                )
            out = model.predict_base_counterfactual(_to_device(b_obs_c, device), disable_dropout=True)
            if is_h:
                er_m = (b_obs_c["ctx_obs"][:, 11] & b_obs_c["is_human_exact_ctx"]).numpy()
                if er_m.any():
                    er_h_parts.append(b_obs_c["ctx_val"][:, 11].numpy()[er_m])
                mn_m = (b_obs_c["ctx_obs"][:, 2] & b_obs_c["is_human_exact_ctx"]).numpy()
                if mn_m.any():
                    mn_h_parts.append(b_obs_c["ctx_val"][:, 2].numpy()[mn_m])
            vals = np.stack([out[f"eta_{nm}"].float().cpu().numpy() for nm in PAN_HEAD_NAMES], axis=1)
            chunks.append(vals)
        arr = np.concatenate(chunks, axis=0)
        all_raw.append(arr)
        mu = arr.mean(axis=0).astype(np.float32)
        sd = np.maximum(arr.std(axis=0), 1e-3).astype(np.float32)
        model.pan_sp_mean[sp_i].copy_(torch.from_numpy(mu).to(device))
        model.pan_sp_std[sp_i].copy_(torch.from_numpy(sd).to(device))
        model.pan_sp_valid[sp_i] = True
        sp_stats[SPECIES_LIST[sp_i]] = {
            f"{nm}_mean": float(mu[j]) for j, nm in enumerate(PAN_HEAD_NAMES)
        } | {f"{nm}_std": float(sd[j]) for j, nm in enumerate(PAN_HEAD_NAMES)}

    if all_raw:
        pooled = np.concatenate(all_raw, axis=0)
        g_mu = pooled.mean(axis=0).astype(np.float32)
        g_sd = np.maximum(pooled.std(axis=0), 1e-3).astype(np.float32)
        model.pan_global_mean.copy_(torch.from_numpy(g_mu).to(device))
        model.pan_global_std.copy_(torch.from_numpy(g_sd).to(device))

    if er_h_parts:
        er = np.concatenate(er_h_parts)
        er_m, er_s = float(np.mean(er)), max(float(np.std(er)), 1e-3)
    else:
        er_m, er_s = 0.5, 0.25
    model.er_mean.fill_(er_m)
    model.er_std.fill_(er_s)

    if mn_h_parts:
        mn = np.concatenate(mn_h_parts)
        mn_m, mn_s = float(np.mean(mn)), max(float(np.std(mn)), 1e-3)
    else:
        mn_m, mn_s = 0.0, 1.5
    model.mn_mean.fill_(mn_m)
    model.mn_std.fill_(mn_s)

    model.base_calibrated.fill_(True)
    if was_training:
        model.train()
    return {
        "er_mean": er_m,
        "er_std": er_s,
        "mn_mean": mn_m,
        "mn_std": mn_s,
        "per_species": sp_stats,
        "n_calibrated_species": int(model.pan_sp_valid.sum().item()),
    }


def train_principia_base(
    corpus: FlatCorpus,
    cfg: PrincipiaConfig,
    *,
    init_model: PrincipiaModel | None = None,
    evo_ckpt: Path | str | None = None,
    steps: int = 4000,
    batch_size: int = 64,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    seed: int = 42,
    pretrain_splits: tuple[str, ...] = ("train",),
    out_dir: Path | None = None,
    device: torch.device | None = None,
    log_every: int = 200,
) -> tuple[PrincipiaModel, dict[str, Any]]:
    """Train `Principia-Base` from `Principia-Evo` on 3 disentangled pert heads, cis-clean viab & recoil (0 SL)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(seed)
    cfg = sync_config_with_corpus(cfg, corpus)

    if init_model is not None:
        model = PrincipiaModel(init_model.cfg).to(device)
        model.load_state_dict(init_model.state_dict(), strict=True)
        model = expand_model_for_corpus(model, corpus, device)
    elif evo_ckpt is not None:
        model, _, _, _ = load_checkpoint(evo_ckpt, device)
        model = expand_model_for_corpus(model, corpus, device)
    else:
        model = PrincipiaModel(cfg).to(device)

    # Initialize the 3 Stage-2 perturbation heads from `Principia-Evo`'s `eta_evo_head`
    model.copy_evo_to_pert_heads()

    rng = np.random.default_rng(seed + 1009)
    corpus.ensure_base_pert_loaded(splits=pretrain_splits)
    evo_pool_idx, evo_pool_cdf = corpus.get_evo_pool(splits=pretrain_splits, min_evo_tokens=1)
    has_rh = bool(corpus.pu_has_route.any() or corpus.pu_has_het_cpx.any())
    route_idx, route_cdf, het_idx, het_cdf = (
        corpus.get_route_het_pools(splits=pretrain_splits)
        if has_rh
        else (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    )
    has_rh = bool(route_idx.size > 0 or het_idx.size > 0)
    has_para = bool(corpus.pu_has_para_struct.any())
    para_pool_idx, para_pool_cdf = (
        corpus.get_para_struct_pool(splits=pretrain_splits)
        if has_para
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    )
    has_pert_thermo = len(corpus.pert_surfaces.keys) > 0
    pert_pool_idx, pert_pool_cdf = (
        corpus.get_base_pert_pool(splits=pretrain_splits, min_pert_tokens=1)
        if has_pert_thermo
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warmup = max(20, min(200, steps // 10))
    model.train()
    t0 = time.perf_counter()
    running: dict[str, float] = {}
    n_acc = 0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        viab_b = _to_device(
            corpus.sample_base_viab_batch(batch_size, rng, splits=pretrain_splits), device
        )
        recoil_b = _to_device(
            corpus.sample_base_recoil_batch(max(16, batch_size // 2), rng, splits=pretrain_splits), device
        )
        evo_b = _to_device(
            corpus.sample_evo_batch(evo_pool_idx, evo_pool_cdf, max(16, batch_size // 2), rng), device
        )
        rh_b = (
            _to_device(
                corpus.sample_route_het_batch(
                    route_idx, route_cdf, het_idx, het_cdf, max(16, batch_size // 2), rng
                ),
                device,
            )
            if has_rh
            else None
        )
        pert_b = (
            _to_device(corpus.sample_base_pert_batch(pert_pool_idx, pert_pool_cdf, batch_size, rng), device)
            if has_pert_thermo
            else None
        )
        para_b = (
            _to_device(
                corpus.sample_para_struct_batch(para_pool_idx, para_pool_cdf, max(16, batch_size // 2), rng),
                device,
            )
            if has_para
            else None
        )

        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            loss, m = base_counterfactual_loss(model, viab_b, recoil_b, evo_b, pert_b, para_b, rh_b)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite Principia-Base loss at step {step}: {m}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        for k, v in m.items():
            running[k] = running.get(k, 0.0) + v
        n_acc += 1

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            avg = {k: v / max(n_acc, 1) for k, v in running.items()}
            print(
                f"  [Principia-Base s={seed} {step+1:5d}/{steps}] "
                f"loss={avg['loss']:.4f} cliff={avg['cliff']:.4f} coess={avg['coess']:.4f} "
                f"rec_t={avg['rec_t']:.4f} viab={avg['viab']:.4f} ctr={avg['contrast']:.4f} "
                f"rec={avg['recoil']:.4f} evo={avg['evo']:.4f} rh={avg['rh']:.4f} "
                f"para={avg['para']:.4f} lr={cur_lr:.2e} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            running.clear()
            n_acc = 0

    # Keep Stage-3 adapter initialized strictly to exact `Principia-Base` on saved Base checkpoints
    model.reset_stage3_adapter_to_base()
    cal_stats = fit_base_calibration_unlabeled(
        model, corpus, splits=pretrain_splits, n_per_species=1024, seed=seed, device=device
    )
    summary = {
        "stage": "base",
        "steps": steps,
        "seed": seed,
        "params": model.param_count(),
        "calibration": cal_stats,
        "elapsed_s": time.perf_counter() - t0,
    }
    if out_dir is not None:
        ckpt_p = save_checkpoint(
            Path(out_dir) / f"principia_base_s{seed}.pt",
            model,
            corpus,
            stage="base",
            step=steps,
            seed=seed,
            metrics=summary,
        )
        summary["ckpt"] = str(ckpt_p)
    return model, summary


# ---------------------------------------------------------------------------
# Stage 3: Train `Principia` (Debiased Combinatorial Fine-Tuning from Base)
# ---------------------------------------------------------------------------


def _ctx_group_hash_array(df: pl.DataFrame) -> np.ndarray:
    lo = pl.min_horizontal("gene_a", "gene_b")
    hi = pl.max_horizontal("gene_a", "gene_b")
    src = pl.col("source").fill_null("") if "source" in df.columns else pl.lit("")
    return (
        df.select(pl.concat_str([src, pl.col("species"), lo, hi], separator="|").hash(seed=42).reinterpret(signed=True))
        .to_series()
        .to_numpy()
    )


def _screen_group_hash_array(df: pl.DataFrame) -> np.ndarray:
    src = pl.col("source").fill_null("") if "source" in df.columns else pl.lit("")
    ctx = pl.col("context").fill_null("") if "context" in df.columns else pl.lit("")
    return (
        df.select(pl.concat_str([pl.col("species"), src, ctx], separator="|").hash(seed=137).reinterpret(signed=True))
        .to_series()
        .to_numpy()
        .astype(np.int64)
    )


def _paralog_og_group_array(df: pl.DataFrame) -> np.ndarray:
    """Strictly positive int64 OG hash (avoids int64 abs(-2**63) overflow) for paralog rows; 0 otherwise."""
    if "is_paralog" not in df.columns or "og_a" not in df.columns:
        return np.zeros(len(df), dtype=np.int64)
    is_p = df["is_paralog"].fill_null(False).to_numpy().astype(bool)
    og_h = (
        df.select(
            pl.concat_str(["species", pl.col("og_a").fill_null("")], separator="|")
            .hash(seed=101)
            .reinterpret(signed=True)
        )
        .to_series()
        .to_numpy()
    )
    og_pos = np.bitwise_and(og_h, np.int64(0x7FFFFFFFFFFFFFFF))
    og_pos = np.where(og_pos == 0, 1, og_pos)
    return np.where(is_p, og_pos, 0).astype(np.int64)


def _standardized_caliper_covariates(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    cov = np.zeros((n, 3), dtype=np.float32)
    mask = np.zeros((n, 3), dtype=bool)
    fa = df["fit_a"].to_numpy().astype(np.float32) if "fit_a" in df.columns else np.full(n, np.nan, dtype=np.float32)
    fb = df["fit_b"].to_numpy().astype(np.float32) if "fit_b" in df.columns else np.full(n, np.nan, dtype=np.float32)
    em = df["expr_min"].to_numpy().astype(np.float32) if "expr_min" in df.columns else np.full(n, np.nan, dtype=np.float32)
    f_ok = np.isfinite(fa) & np.isfinite(fb)
    raw = np.stack([np.where(f_ok, np.minimum(fa, fb), np.nan), np.where(f_ok, np.maximum(fa, fb), np.nan), em], axis=1)
    sp_arr = df["species"].to_numpy()
    for sp in np.unique(sp_arr):
        m_sp = sp_arr == sp
        for c in range(3):
            vals = raw[m_sp, c]
            fin = np.isfinite(vals)
            if fin.sum() >= 10:
                sd = float(np.std(vals[fin]))
                if sd > 1e-4:
                    mu = float(np.mean(vals[fin]))
                    z = np.clip((vals - mu) / sd, -5.0, 5.0)
                    cov[m_sp, c] = np.where(fin, z, 0.0)
                    mask[m_sp, c] = fin
    return cov, mask


class SLBFullSampler:
    """Multi-signal combinatorial sampler: study-capped rows, 4-cycles, context switches, within-OG paralogs."""

    def __init__(self, df: pl.DataFrame, corpus: FlatCorpus, *, track: str = "main", seed: int = 42) -> None:
        if "gi_class" in df.columns:
            df = df.filter(pl.col("gi_class") >= -1)
        # Match SLB human expressed-gene evaluation eligibility (`src/sl/eval.py`: `expr_min >= 1.0`).
        if "expr_min" in df.columns:
            df = df.filter(
                (pl.col("species") != "human")
                | (
                    pl.col("expr_min").is_not_null()
                    & pl.col("expr_min").is_finite()
                    & (pl.col("expr_min") >= HUMAN_EXPR_MIN_THRESHOLD)
                )
            )
        self.n = len(df)
        self.species_str = df["species"].to_list()
        self.source_str = df["source"].fill_null("").to_list() if "source" in df.columns else [""] * self.n
        self.context_str = df["context"].fill_null("").to_list()
        self.mech_str = df["mechanism"].fill_null("").to_list() if "mechanism" in df.columns else [""] * self.n
        self.sp_id, self.gid_a, self.gid_b = corpus.resolve_gids(
            self.species_str, df["gene_a"].to_list(), df["gene_b"].to_list()
        )
        self.gi_class = df["gi_class"].to_numpy().astype(np.int64)
        self.z_epi = standardize_screen_epistasis(df).astype(np.float32)
        self.is_paralog = (
            df["is_paralog"].fill_null(False).to_numpy().astype(bool)
            if "is_paralog" in df.columns
            else np.zeros(self.n, dtype=bool)
        )
        self.ctx_group = _ctx_group_hash_array(df)
        self.screen_group = _screen_group_hash_array(df)
        self.og_group = _paralog_og_group_array(df)
        self.cov, self.cov_mask = _standardized_caliper_covariates(df)
        self.expr_min_raw = (
            df["expr_min"].to_numpy().astype(np.float32)
            if "expr_min" in df.columns
            else np.full(self.n, np.nan, dtype=np.float32)
        )

        ctx_cache: dict[tuple[int, str], tuple[int, int, bool]] = {}
        self.ctx_idx = np.empty(self.n, dtype=np.int32)
        self.lin_id = np.empty(self.n, dtype=np.int32)
        self.exact_ctx = np.empty(self.n, dtype=bool)
        self.mech_id = np.empty(self.n, dtype=np.int64)
        self.dose = np.empty(self.n, dtype=np.float32)

        for i in range(self.n):
            sp_i = int(self.sp_id[i])
            ck = (sp_i, self.context_str[i])
            if ck not in ctx_cache:
                ctx_cache[ck] = corpus.resolve_context(sp_i, self.context_str[i])
            ci, li, ef = ctx_cache[ck]
            self.ctx_idx[i], self.lin_id[i], self.exact_ctx[i] = ci, li, ef
            mi, u = corpus.resolve_mechanism(self.species_str[i], self.mech_str[i] or None, track=track)
            self.mech_id[i], self.dose[i] = mi, u

        w = np.maximum(compute_signed_weights(df).astype(np.float64), 1e-6)
        sp_arr = np.asarray(self.species_str, dtype=object)
        src_arr = np.asarray(self.source_str, dtype=object)
        for sp in np.unique(sp_arr):
            m_sp = sp_arr == sp
            srcs = np.unique(src_arr[m_sp])
            if len(srcs) < 3:
                continue
            sp_tot = float(w[m_sp].sum())
            cap_frac = 0.30 if len(srcs) >= 4 else 0.40
            for _ in range(4):
                capped = False
                for s_name in srcs:
                    m_s = m_sp & (src_arr == s_name)
                    s_tot = float(w[m_s].sum())
                    if s_tot > cap_frac * sp_tot and sp_tot > s_tot:
                        w[m_s] *= (cap_frac * sp_tot) / s_tot
                        capped = True
                cur_tot = float(w[m_sp].sum())
                if cur_tot > 0:
                    w[m_sp] *= sp_tot / cur_tot
                if not capped:
                    break
        self.sample_probs = w / w.sum()
        self.sample_cdf = np.cumsum(self.sample_probs, dtype=np.float64)
        self.sample_cdf[-1] = 1.0
        self.row_weights = np.clip(w, 0.25, 8.0).astype(np.float32)

        # Exact same-study 2x2 context-switch quartets `(r_p1_c1, r_p1_c2, r_p2_c1, r_p2_c2)`:
        # `p1` switches `gi(p1,c1) > gi(p1,c2)` across distinct exact human contexts `c1 != c2` in the SAME study,
        # while control pair `p2` (distinct from `p1` by construction since `gi(p2,c1) <= gi(p2,c2)`) is assayed in
        # both contexts. Subtracting the `p2` context contrast cancels cell-line SL prevalence shifts `h(c1) - h(c2)`.
        self.ctx_quartets: list[tuple[int, int, int, int]] = []
        h_sp_id = int(SPECIES_TO_ID["human"])
        pair_ctx_map: dict[str, dict[int, dict[int, list[int]]]] = {}
        for r in np.flatnonzero((self.sp_id == h_sp_id) & self.exact_ctx & (self.ctx_idx >= 0)):
            ri = int(r)
            src = self.source_str[ri]
            ci = int(self.ctx_idx[ri])
            cg = int(self.ctx_group[ri])
            pair_ctx_map.setdefault(src, {}).setdefault(ci, {}).setdefault(cg, []).append(ri)

        q_rng = np.random.default_rng(seed + 7717)
        for src in sorted(pair_ctx_map.keys()):
            by_ci = pair_ctx_map[src]
            ctx_ids = sorted(by_ci.keys())
            if len(ctx_ids) < 2:
                continue
            for ci1 in ctx_ids:
                pairs1 = by_ci[ci1]
                for ci2 in ctx_ids:
                    if ci1 == ci2:
                        continue
                    pairs2 = by_ci[ci2]
                    common_cg = sorted(set(pairs1.keys()) & set(pairs2.keys()))
                    if len(common_cg) < 2:
                        continue
                    sw_pairs: list[tuple[int, int]] = []
                    opp_ctrl: list[tuple[int, int]] = []
                    neu_ctrl: list[tuple[int, int]] = []
                    for cg in common_cg:
                        r1 = pairs1[cg][0]
                        r2 = pairs2[cg][0]
                        # Match SLB Context evaluation caliper (`|expr_min(c1) - expr_min(c2)| <= 0.5`).
                        e1, e2 = float(self.expr_min_raw[r1]), float(self.expr_min_raw[r2])
                        if math.isfinite(e1) and math.isfinite(e2) and abs(e1 - e2) > 0.5:
                            continue
                        g1 = int(self.gi_class[r1])
                        g2 = int(self.gi_class[r2])
                        if g1 > g2:
                            sw_pairs.append((r1, r2))
                        elif g1 < g2:
                            opp_ctrl.append((r1, r2))
                        else:
                            neu_ctrl.append((r1, r2))
                    if not sw_pairs or not (opp_ctrl or neu_ctrl):
                        continue
                    n_group = min(512, max(64, 4 * len(sw_pairs)))
                    for _ in range(n_group):
                        rp1_1, rp1_2 = sw_pairs[int(q_rng.integers(0, len(sw_pairs)))]
                        # Prefer strictly opposite-switching controls (`gi(p2,c1) < gi(p2,c2)`), else neutral
                        pool_c = opp_ctrl if (opp_ctrl and q_rng.random() < 0.85) else (opp_ctrl + neu_ctrl)
                        rp2_1, rp2_2 = pool_c[int(q_rng.integers(0, len(pool_c)))]
                        if rp1_1 != rp2_1 and rp1_2 != rp2_2:
                            self.ctx_quartets.append((rp1_1, rp1_2, rp2_1, rp2_2))

        self.paralog_og_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        og_sps: list[int] = []
        pg_df = (
            pl.DataFrame(
                {
                    "idx": np.arange(self.n, dtype=np.int64),
                    "sp": self.sp_id,
                    "og": self.og_group,
                    "gi": self.gi_class,
                }
            )
            .filter((pl.col("og") > 0) & pl.col("gi").is_in([0, 1]))
            .group_by("og")
            .agg(
                [
                    pl.col("sp").first().alias("sp"),
                    pl.col("idx").filter(pl.col("gi") == 1).alias("pos_idx"),
                    pl.col("idx").filter(pl.col("gi") == 0).alias("neg_idx"),
                ]
            )
            .filter((pl.col("pos_idx").list.len() >= 1) & (pl.col("neg_idx").list.len() >= 1))
            .sort("og")
        )
        for sp_v, pos_l, neg_l in pg_df.select("sp", "pos_idx", "neg_idx").iter_rows():
            self.paralog_og_pairs.append((np.array(pos_l, dtype=np.int64), np.array(neg_l, dtype=np.int64)))
            og_sps.append(int(sp_v))
        if og_sps:
            sp_c: dict[int, int] = {}
            for s in og_sps:
                sp_c[s] = sp_c.get(s, 0) + 1
            pw = np.array([1.0 / math.sqrt(max(sp_c[s], 10)) for s in og_sps], dtype=np.float64)
            self.paralog_og_probs = pw / pw.sum()
        else:
            self.paralog_og_probs = np.zeros(0, dtype=np.float64)

        # Dedicated per-species (SL, Buffering) candidate index for caliper-matched polarity contrasts
        self.pol_species: list[tuple[np.ndarray, np.ndarray]] = []
        for sp_v in sorted(int(s) for s in np.unique(self.sp_id)):
            m_sp = self.sp_id == sp_v
            pos_sp = np.flatnonzero(m_sp & (self.gi_class == 1)).astype(np.int64)
            buf_sp = np.flatnonzero(m_sp & (self.gi_class == -1)).astype(np.int64)
            if pos_sp.size > 0 and buf_sp.size > 0:
                self.pol_species.append((pos_sp, buf_sp))

        # Dedicated SHARED-ANCHOR caliper-matched non-paralog `(A, B_SL) vs (A, B_Neu)` index!
        # Groups by `(species, source, context, anchor_gid)` indexing BOTH endpoints `gid_a` and `gid_b`.
        self.anchor_pth_by_sp: list[list[tuple[np.ndarray, np.ndarray]]] = []
        sp_to_anc_map: dict[int, dict[tuple[str, str, int], tuple[list[int], list[int]]]] = {}
        non_para = ~self.is_paralog
        valid_anc_rows = np.flatnonzero(non_para & ((self.gi_class == 0) | (self.gi_class == 1)))
        for r_i in valid_anc_rows:
            ri = int(r_i)
            ga_i = int(self.gid_a[ri])
            gb_i = int(self.gid_b[ri])
            if ga_i < 0 or gb_i < 0 or ga_i == gb_i:
                continue
            sp_i = int(self.sp_id[ri])
            src_i = self.source_str[ri]
            ctx_i = self.context_str[ri]
            is_pos = int(self.gi_class[ri]) == 1
            s_map = sp_to_anc_map.setdefault(sp_i, {})
            for anc_g in (ga_i, gb_i):
                key = (src_i, ctx_i, anc_g)
                entry = s_map.get(key)
                if entry is None:
                    entry = ([], [])
                    s_map[key] = entry
                if is_pos:
                    entry[0].append(ri)
                else:
                    entry[1].append(ri)
        anc_sp_weights: list[float] = []
        for sp_v in sorted(sp_to_anc_map.keys()):
            grp_list: list[tuple[np.ndarray, np.ndarray]] = []
            for pos_l, neg_l in sp_to_anc_map[sp_v].values():
                if pos_l and neg_l:
                    grp_list.append((np.asarray(pos_l, dtype=np.int64), np.asarray(neg_l, dtype=np.int64)))
            if grp_list:
                self.anchor_pth_by_sp.append(grp_list)
                # Smooth species weighting (`min(n_grp, 100)^0.25`) so human/scer/spom/bsub all get rich coverage
                anc_sp_weights.append(math.pow(min(len(grp_list), 100), 0.25))
        if anc_sp_weights:
            w_arr = np.asarray(anc_sp_weights, dtype=np.float64)
            self.anchor_pth_sp_probs = w_arr / w_arr.sum()
        else:
            self.anchor_pth_sp_probs = np.zeros(0, dtype=np.float64)

        self.cycles = self._mine_four_cycles(df, seed=seed)

    def _mine_four_cycles(self, df: pl.DataFrame, *, seed: int = 42, max_cycles: int = 30_000) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cycles: list[tuple[int, int, int, int]] = []
        cols = ["species", "source", "context", "gene_a", "gene_b", "gi_class"]
        for opt in ("is_paralog", "fit_a", "fit_b"):
            if opt in df.columns:
                cols.append(opt)
        idx_df = df.select(cols).with_row_index("idx")
        if "is_paralog" in idx_df.columns:
            idx_df = idx_df.filter(~pl.col("is_paralog").fill_null(False))
        groups = idx_df.partition_by(["species", "source", "context"], maintain_order=True)
        per_grp = max(250, max_cycles // max(len(groups), 1))

        for grp in groups:
            if len(grp) < 40:
                continue
            idxs = grp["idx"].to_numpy()
            ga = grp["gene_a"].to_list()
            gb = grp["gene_b"].to_list()
            gc = grp["gi_class"].to_numpy()
            if "fit_a" in grp.columns and "fit_b" in grp.columns:
                fa = grp["fit_a"].to_numpy().astype(np.float32)
                fb = grp["fit_b"].to_numpy().astype(np.float32)
                spread = np.where(np.isfinite(fa) & np.isfinite(fb), np.abs(fa - fb), np.nan)
                fin = spread[np.isfinite(spread)]
                sp_tol = 0.35 * max(float(np.std(fin)), 1e-3) if fin.size >= 10 else 1e9
            else:
                spread = np.full(len(grp), np.nan, dtype=np.float32)
                sp_tol = 1e9

            adj: dict[str, dict[str, tuple[int, int, float]]] = {}
            anchors: list[tuple[str, str, int, int, float]] = []
            for r_i, a, b, gv, sv in zip(idxs, ga, gb, gc, spread):
                ri, gvi, svi = int(r_i), int(gv), float(sv)
                adj.setdefault(a, {})[b] = (ri, gvi, svi)
                adj.setdefault(b, {})[a] = (ri, gvi, svi)
                if gvi != 0:
                    anchors.append((a, b, ri, gvi, svi))
            if not anchors:
                continue
            rng.shuffle(anchors)
            found = 0
            for a, b, r_ab, gv_ab, sv_ab in anchors:
                if found >= per_grp or len(cycles) >= max_cycles:
                    break
                nb_a = [d for d, (_, g, _) in adj[a].items() if d != b and g == 0]
                nb_b = [c for c, (_, g, _) in adj[b].items() if c != a and g == 0]
                if not nb_a or not nb_b:
                    continue
                if len(nb_a) > 14:
                    nb_a = [nb_a[int(i)] for i in rng.choice(len(nb_a), 14, replace=False)]
                if len(nb_b) > 14:
                    nb_b = [nb_b[int(i)] for i in rng.choice(len(nb_b), 14, replace=False)]
                for d in nb_a:
                    adj_d = adj[d]
                    r_ad, _, sv_ad = adj[a][d]
                    hit = False
                    for c in nb_b:
                        if c != d and c in adj_d:
                            r_cd, g_cd, sv_cd = adj_d[c]
                            if (gv_ab + g_cd) * gv_ab > 0:
                                r_cb, _, sv_cb = adj[b][c]
                                if (
                                    np.isfinite(sv_ab)
                                    and np.isfinite(sv_cd)
                                    and np.isfinite(sv_ad)
                                    and np.isfinite(sv_cb)
                                    and abs((sv_ab + sv_cd) - (sv_ad + sv_cb)) > sp_tol
                                ):
                                    continue
                                cycles.append((r_ab, r_cd, r_ad, r_cb))
                                found += 1
                                hit = True
                                break
                    if hit:
                        break
        if not cycles:
            return np.zeros((0, 4), dtype=np.int64)
        return np.asarray(cycles, dtype=np.int64)

    def _pick_caliper_partner(
        self, r_pos: int, cand_pool: np.ndarray, rng: np.random.Generator, k_cand: int = 16, top_k: int = 1
    ) -> int:
        if len(cand_pool) <= k_cand:
            cands = cand_pool
        else:
            cands = cand_pool[rng.integers(0, len(cand_pool), size=k_cand)]
        m_p = self.cov_mask[r_pos]
        if m_p.any():
            both = m_p[None, :] & self.cov_mask[cands]
            cnt = both.sum(axis=1)
            diff = np.where(both, self.cov[cands] - self.cov[r_pos][None, :], 0.0)
            d2 = np.where(cnt > 0, (diff * diff).sum(axis=1) / np.maximum(cnt, 1), 1e6)
            if top_k > 1 and len(cands) > 1:
                tk = min(top_k, len(cands))
                best_idx = np.argpartition(d2, tk - 1)[:tk]
                return int(cands[int(best_idx[int(rng.integers(0, tk))])])
            return int(cands[int(np.argmin(d2))])
        return int(cands[int(rng.integers(0, len(cands)))])

    def sample_indices(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(main, pol, para, anc_pth, cyc, ctx)` aligned to Block A (`main/pol/para`) & Block B (`anc_pth/cyc/ctx`)."""
        pos = np.searchsorted(self.sample_cdf, rng.random(batch_size), side="right")
        main_idx = np.minimum(pos, self.n - 1).astype(np.int64)

        # Dedicated caliper-matched within-species polarity (SL, Buffering) pairs balanced across species
        n_pol = max(16, batch_size // 5)
        if self.pol_species:
            pol_parts: list[int] = []
            n_sp = len(self.pol_species)
            for k in range(n_pol):
                pos_arr, buf_arr = self.pol_species[k % n_sp]
                r_pos = int(pos_arr[int(rng.integers(0, len(pos_arr)))])
                buf_same = buf_arr[self.screen_group[buf_arr] == self.screen_group[r_pos]]
                pool = buf_same if buf_same.size > 0 else buf_arr
                r_buf = self._pick_caliper_partner(r_pos, pool, rng)
                pol_parts.extend((r_pos, r_buf))
            pol_idx = np.asarray(pol_parts, dtype=np.int64)
        else:
            pol_idx = np.empty(0, dtype=np.int64)

        n_para = max(12, batch_size // 7)
        if self.paralog_og_pairs:
            p_parts: list[int] = []
            g_picks = rng.choice(len(self.paralog_og_pairs), size=n_para, replace=True, p=self.paralog_og_probs)
            for gi in g_picks:
                pos_a, neg_a = self.paralog_og_pairs[int(gi)]
                p_parts.append(int(pos_a[int(rng.integers(0, len(pos_a)))]))
                p_parts.append(int(neg_a[int(rng.integers(0, len(neg_a)))]))
            para_idx = np.asarray(p_parts, dtype=np.int64)
        else:
            para_idx = np.empty(0, dtype=np.int64)

        # Dedicated SHARED-ANCHOR caliper-matched non-paralog `(A, B_SL) vs (A, B_Neu)` pairs (Block B!)
        n_anc = max(20, batch_size // 4)
        if self.anchor_pth_by_sp:
            anc_parts: list[int] = []
            sp_picks = rng.choice(len(self.anchor_pth_by_sp), size=n_anc, replace=True, p=self.anchor_pth_sp_probs)
            for sp_k in sp_picks:
                grp_list = self.anchor_pth_by_sp[int(sp_k)]
                pos_arr, neg_arr = grp_list[int(rng.integers(0, len(grp_list)))]
                r_pos = int(pos_arr[int(rng.integers(0, len(pos_arr)))])
                r_neg = self._pick_caliper_partner(r_pos, neg_arr, rng, k_cand=32, top_k=3)
                anc_parts.extend((r_pos, r_neg))
            anc_pth_idx = np.asarray(anc_parts, dtype=np.int64)
        else:
            anc_pth_idx = np.empty(0, dtype=np.int64)

        n_cyc = max(10, batch_size // 10)
        if len(self.cycles) > 0:
            c_pick = rng.integers(0, len(self.cycles), size=n_cyc)
            cyc_idx = self.cycles[c_pick].reshape(-1)
        else:
            cyc_idx = np.empty(0, dtype=np.int64)

        n_ctx = max(24, batch_size // 4)
        if self.ctx_quartets:
            q_pick = rng.integers(0, len(self.ctx_quartets), size=n_ctx)
            ctx_idx = np.asarray(
                [self.ctx_quartets[int(q)] for q in q_pick], dtype=np.int64
            ).reshape(-1)
        else:
            ctx_idx = np.empty(0, dtype=np.int64)

        return main_idx, pol_idx, para_idx, anc_pth_idx, cyc_idx, ctx_idx


def _slice_batch(batch: dict[str, torch.Tensor], start: int, end: int) -> dict[str, torch.Tensor]:
    return {k: v[start:end] for k, v in batch.items()}


_STAGE3_BACKBONE_PREFIXES: tuple[str, ...] = ("blocks.3.", "final_norm.")
_STAGE3_ADAPTER_PREFIXES: tuple[str, ...] = (
    "gene_nuisance_head.",
    "tau_",
)
_STAGE3_TRAINABLE_EXACT: frozenset[str] = frozenset({"meta_lat_w", "meta_log_temp", "meta_ctx_log_scale"})


def _is_stage3_backbone_param(name: str) -> bool:
    return name.startswith(_STAGE3_BACKBONE_PREFIXES) or (
        name.startswith("eta_") and "_head." in name
    )


def _freeze_backbone_for_stage3(model: PrincipiaModel) -> tuple[list[torch.nn.Parameter], int, int, int]:
    """Unfreeze top Transformer block (`blocks.3`), `final_norm`, 7 pan `eta_*_head` + Stage-3 heads.

    Early token projectors, embeddings, `blocks.0`..`blocks.2`, and `viab_fc*`/`recoil_fc*` remain frozen so
    input token representations and cross-species molecular geometry stay stable throughout Stage 3.
    """
    trainable: list[torch.nn.Parameter] = []
    backbone_params = 0
    adapter_params = 0
    nuisance_params = 0
    for name, p in model.named_parameters():
        is_train = (
            _is_stage3_backbone_param(name)
            or name.startswith(_STAGE3_ADAPTER_PREFIXES)
            or name in _STAGE3_TRAINABLE_EXACT
        )
        p.requires_grad_(is_train)
        if is_train:
            trainable.append(p)
            if name.startswith("gene_nuisance_head."):
                nuisance_params += p.numel()
            elif _is_stage3_backbone_param(name):
                backbone_params += p.numel()
            else:
                adapter_params += p.numel()
    return trainable, backbone_params, adapter_params, nuisance_params


def _build_stage3_param_groups(
    model: PrincipiaModel,
    *,
    lr: float,
    lr_ctx: float,
    lr_backbone: float,
    lr_meta: float = 1.0e-3,
) -> list[dict[str, Any]]:
    """Multi-rate AdamW groups for backbone L2-SP, meta weights, context gain, and TWFE nuisance."""
    backbone_p: list[torch.nn.Parameter] = []
    meta_p: list[torch.nn.Parameter] = []
    pan_no_decay: list[torch.nn.Parameter] = []
    ctx_p: list[torch.nn.Parameter] = []
    wd_nuis: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_stage3_backbone_param(name):
            backbone_p.append(p)
        elif name == "meta_lat_w":
            meta_p.append(p)
        elif name == "meta_ctx_log_scale":
            ctx_p.append(p)
        elif name.startswith("gene_nuisance_head."):
            wd_nuis.append(p)
        else:
            pan_no_decay.append(p)

    groups: list[dict[str, Any]] = []
    if backbone_p:
        groups.append({"params": backbone_p, "lr": lr_backbone, "base_lr": lr_backbone, "weight_decay": 0.0})
    if meta_p:
        groups.append({"params": meta_p, "lr": lr_meta, "base_lr": lr_meta, "weight_decay": 0.0})
    if pan_no_decay:
        groups.append({"params": pan_no_decay, "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    if ctx_p:
        groups.append({"params": ctx_p, "lr": lr_ctx, "base_lr": lr_ctx, "weight_decay": 0.0})
    if wd_nuis:
        groups.append({"params": wd_nuis, "lr": lr, "base_lr": lr, "weight_decay": 1e-2})
    return groups


def train_principia_full(
    corpus: FlatCorpus,
    train_df: pl.DataFrame,
    cfg: PrincipiaConfig,
    *,
    init_model: PrincipiaModel | None = None,
    base_ckpt: Path | str | None = None,
    steps: int = 300,
    batch_size: int = 96,
    lr: float = 8.0e-4,
    lr_ctx: float = 1.0e-3,
    lr_backbone: float = 3.0e-6,
    lr_meta: float = 1.0e-3,
    ema_decay: float = 0.99,
    lambda_sp: float = 200000.0,
    lambda_replay: float = 0.15,
    seed: int = 42,
    track: str = "main",
    out_dir: Path | None = None,
    device: torch.device | None = None,
    log_every: int = 100,
) -> tuple[PrincipiaModel, dict[str, Any]]:
    """Stage-3 neural fine-tuning from `Principia-Base` with L2-SP + multi-modal unlabeled replay.

    - Unfreezes the top Transformer block (`blocks.3`), `final_norm`, and the 7 pan `eta_*_head`s
      (multi-rate `lr_backbone`, parameter-count-normalized L2-SP `lambda_sp`), together with the
      13-scalar Stage-3 readout (`meta_lat_w`, `meta_log_temp`, `meta_ctx_log_scale`, `tau_buf_raw`,
      `tau_delta_raw`) and training-only TWFE `gene_nuisance_head`.
    - Early token projectors, embeddings, `blocks.0..2`, and `viab_head`/`recoil_head` stay frozen.
    - Alternating steps add `lambda_replay`-weighted unlabeled replay on strictly `split="train"` pools:
      perturbation thermometers on even steps and paralog structural thermometers on odd steps
      (0 SL labels) so the unfrozen upper block and `eta_*_head`s preserve pan geometry.
    - Exact `0.000e+00` Step-0 equivalence with `Principia-Base` via `reset_stage3_adapter_to_base()`.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(seed)
    cfg = sync_config_with_corpus(cfg, corpus)

    if init_model is not None:
        model = PrincipiaModel(init_model.cfg).to(device)
        model.load_state_dict(init_model.state_dict(), strict=True)
        model = expand_model_for_corpus(model, corpus, device)
    elif base_ckpt is not None:
        model, _, _, _ = load_checkpoint(base_ckpt, device)
        model = expand_model_for_corpus(model, corpus, device)
    else:
        model = PrincipiaModel(cfg).to(device)

    model.reset_stage3_adapter_to_base()
    trainable_params, n_backbone_p, n_adapter_p, n_nuis_p = _freeze_backbone_for_stage3(model)
    base_w_ref = torch.tensor(BASE_HEAD_WEIGHTS, dtype=torch.float32, device=device)
    ref_backbone_params = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and _is_stage3_backbone_param(name)
    }
    backbone_named_params = [
        (name, p) for name, p in model.named_parameters() if name in ref_backbone_params
    ]

    rng = np.random.default_rng(seed + 2027)
    sampler = SLBFullSampler(train_df, corpus, track=track, seed=seed)

    has_pert_replay = lambda_replay > 0.0 and len(corpus.pert_surfaces.keys) > 0
    pert_pool_idx, pert_pool_cdf = (
        corpus.get_base_pert_pool(splits=("train",), min_pert_tokens=1)
        if has_pert_replay
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    )
    has_pert_replay = has_pert_replay and pert_pool_idx.size > 0 and pert_pool_cdf.size > 0

    has_para_replay = lambda_replay > 0.0 and bool(corpus.pu_has_para_struct.any())
    para_pool_idx, para_pool_cdf = (
        corpus.get_para_struct_pool(splits=("train",))
        if has_para_replay
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    )
    has_para_replay = has_para_replay and para_pool_idx.size > 0 and para_pool_cdf.size > 0

    param_groups = _build_stage3_param_groups(
        model, lr=lr, lr_ctx=lr_ctx, lr_backbone=lr_backbone, lr_meta=lr_meta
    )
    opt = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))
    warmup = max(15, min(80, steps // 10))

    ema_start = steps // 2
    use_ema = (ema_decay > 0.0) and (steps >= 4)
    ema_params: dict[str, torch.Tensor] | None = None

    model.train()
    t0 = time.perf_counter()
    running: dict[str, float] = {}
    n_acc = 0

    for step in range(steps):
        lr_scale = _cosine_lr(step, steps, 1.0, warmup)
        cur_lr = lr * lr_scale
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_scale

        main_i, pol_i, para_i, anc_pth_i, cyc_i, ctx_i = sampler.sample_indices(batch_size, rng)
        all_i = np.concatenate([main_i, pol_i, para_i, anc_pth_i, cyc_i, ctx_i])
        n_m, n_po, n_pa, n_ap, n_cy, n_ct = (
            len(main_i),
            len(pol_i),
            len(para_i),
            len(anc_pth_i),
            len(cyc_i),
            len(ctx_i),
        )
        n_drop = n_m + n_po + n_pa
        n_tot = len(all_i)

        sp_all = sampler.sp_id[all_i]
        ga_all = sampler.gid_a[all_i].copy()
        gb_all = sampler.gid_b[all_i].copy()
        sw = rng.random(n_tot) < 0.5
        ga_in = np.where(sw, gb_all, ga_all)
        gb_in = np.where(sw, ga_all, gb_all)
        cidx_all = sampler.ctx_idx[all_i]
        lin_all = sampler.lin_id[all_i]
        ex_all = sampler.exact_ctx[all_i]
        mech_all = sampler.mech_id[all_i]
        dose_all = sampler.dose[all_i]

        b_obs = _to_device(
            corpus.assemble_batch(
                sp_all,
                ga_in,
                gb_in,
                ctx_indices=cidx_all,
                lineage_ids=lin_all,
                exact_ctx_flags=ex_all,
                mech_ids=mech_all,
                doses=dose_all,
                regime="full",
            ),
            device,
        )

        opt.zero_grad(set_to_none=True)
        # Differentiable latent extraction: Block A with dropout for regularized SL readout; Block B with
        # `disable_dropout=True` so 4-cycle / shared-anchor / 2x2 context contrasts are noise-free deterministic!
        b_obs_a = _slice_batch(b_obs, 0, n_drop)
        b_obs_b = _slice_batch(b_obs, n_drop, n_tot)
        with _autocast(device):
            lat_a = model.extract_base_latents(b_obs_a, disable_dropout=False)
            lat_b = model.extract_base_latents(b_obs_b, disable_dropout=True)

        # Stage-3 compact readout runs in exact FP32!
        out_a = model.predict_stage3_from_latents(
            lat_a["z_9"],
            lat_a["base_den"],
            lat_a["z_para"],
            b_obs_a["ctx_val"],
            b_obs_a["ctx_obs"],
            b_obs_a["is_human_exact_ctx"],
            s_ctx_base=lat_a["s_ctx_base"],
            disable_dropout=False,
        )
        s_pan_a = out_a["s_pan"]
        tau_buf, tau_sl = out_a["tau_buf"], out_a["tau_sl"]

        o1 = n_m
        o2 = o1 + n_po
        s_main = s_pan_a[0:o1]
        s_pol = s_pan_a[o1:o2] if n_po > 0 else None
        s_para = s_pan_a[o2:n_drop] if n_pa > 0 else None

        # Training-only TWFE single-gene nuisance `m_sl(A) + m_sl(B)` (slot 7) ONLY for unmatched `ord` logits!
        if n_m > 0:
            m_a_sl, m_b_sl = model.predict_gene_nuisance(_slice_batch(b_obs, 0, n_m), include_cell=True)
            nuis_a = m_a_sl[:, 7].float()
            nuis_b = m_b_sl[:, 7].float()
            nuisance_main = nuis_a + nuis_b
            nuisance_reg = 1e-3 * (nuis_a.pow(2).mean() + nuis_b.pow(2).mean())
        else:
            nuisance_main = None
            nuisance_reg = None

        if n_tot > n_drop:
            out_b = model.predict_stage3_from_latents(
                lat_b["z_9"],
                lat_b["base_den"],
                lat_b["z_para"],
                b_obs_b["ctx_val"],
                b_obs_b["ctx_obs"],
                b_obs_b["is_human_exact_ctx"],
                s_ctx_base=lat_b["s_ctx_base"],
                disable_dropout=True,
            )
            s_pan_b = out_b["s_pan"]
            s_ctx_b = out_b["s_ctx"]
            s_anc_pth = s_pan_b[0:n_ap] if n_ap > 0 else None
            s_cyc = s_pan_b[n_ap : n_ap + n_cy] if n_cy > 0 else None
            s_ctx = s_ctx_b[n_ap + n_cy : n_ap + n_cy + n_ct] if n_ct > 0 else None
        else:
            s_anc_pth = None
            s_cyc = None
            s_ctx = None

        loss_comb, m = full_combinatorial_loss(
            scores_main=s_main,
            gi_main=torch.from_numpy(sampler.gi_class[main_i]).to(device),
            sp_main=torch.from_numpy(sampler.sp_id[main_i].astype(np.int64)).to(device),
            is_para_main=torch.from_numpy(sampler.is_paralog[main_i]).to(device),
            w_main=torch.from_numpy(sampler.row_weights[main_i]).to(device),
            cov_main=torch.from_numpy(sampler.cov[main_i]).to(device),
            cov_mask_main=torch.from_numpy(sampler.cov_mask[main_i]).to(device),
            tau_buf=tau_buf,
            tau_sl=tau_sl,
            nuisance_main=nuisance_main,
            nuisance_reg=nuisance_reg,
            screen_main=torch.from_numpy(sampler.screen_group[main_i]).to(device),
            scores_pol=s_pol,
            gi_pol=torch.from_numpy(sampler.gi_class[pol_i]).to(device) if n_po > 0 else None,
            sp_pol=torch.from_numpy(sampler.sp_id[pol_i].astype(np.int64)).to(device) if n_po > 0 else None,
            cov_pol=torch.from_numpy(sampler.cov[pol_i]).to(device) if n_po > 0 else None,
            cov_mask_pol=torch.from_numpy(sampler.cov_mask[pol_i]).to(device) if n_po > 0 else None,
            screen_pol=torch.from_numpy(sampler.screen_group[pol_i]).to(device) if n_po > 0 else None,
            scores_anc_pth=s_anc_pth,
            gi_anc_pth=torch.from_numpy(sampler.gi_class[anc_pth_i]).to(device) if n_ap > 0 else None,
            cov_anc_pth=torch.from_numpy(sampler.cov[anc_pth_i]).to(device) if n_ap > 0 else None,
            cov_mask_anc_pth=torch.from_numpy(sampler.cov_mask[anc_pth_i]).to(device) if n_ap > 0 else None,
            scores_cyc=s_cyc,
            z_epi_cyc=torch.from_numpy(sampler.z_epi[cyc_i]).to(device) if n_cy > 0 else None,
            gi_cyc=torch.from_numpy(sampler.gi_class[cyc_i]).to(device) if n_cy > 0 else None,
            scores_ctx=s_ctx,
            gi_ctx=torch.from_numpy(sampler.gi_class[ctx_i]).to(device) if n_ct > 0 else None,
            ctx_group=torch.from_numpy(sampler.ctx_group[ctx_i]).to(device) if n_ct > 0 else None,
            cov_ctx=torch.from_numpy(sampler.cov[ctx_i]).to(device) if n_ct > 0 else None,
            cov_mask_ctx=torch.from_numpy(sampler.cov_mask[ctx_i]).to(device) if n_ct > 0 else None,
            scores_para=s_para,
            gi_para=torch.from_numpy(sampler.gi_class[para_i]).to(device) if n_pa > 0 else None,
            og_group=torch.from_numpy(sampler.og_group[para_i]).to(device) if n_pa > 0 else None,
            cov_para=torch.from_numpy(sampler.cov[para_i]).to(device) if n_pa > 0 else None,
            cov_mask_para=torch.from_numpy(sampler.cov_mask[para_i]).to(device) if n_pa > 0 else None,
            lambda_ord=0.05,
            lambda_cyc=0.80,
            lambda_pth=1.00,
            lambda_pol=2.50,
            lambda_ctx=2.50,
            lambda_par=1.00,
        )
        l_w_anchor = (
            0.25 * (model.meta_lat_w.float() - base_w_ref).pow(2).sum()
            + 0.10 * model.meta_log_temp.float().pow(2)
            + 0.10 * model.meta_ctx_log_scale.float().pow(2)
        )
        l_sp_raw = l2_sp_loss(backbone_named_params, ref_backbone_params)
        l_sp = lambda_sp * l_sp_raw
        l_replay_val = 0.0
        loss = loss_comb + l_w_anchor + l_sp

        if lambda_replay > 0.0:
            rep_bs = max(32, batch_size // 2)
            with _autocast(device):
                if step % 2 == 0:
                    if has_pert_replay:
                        pert_b = _to_device(
                            corpus.sample_base_pert_batch(pert_pool_idx, pert_pool_cdf, rep_bs, rng),
                            device,
                        )
                        l_pert_rep = base_pert_thermo_loss(model, pert_b)[0]
                        loss = loss + lambda_replay * l_pert_rep
                        l_replay_val = float((lambda_replay * l_pert_rep).detach())
                elif has_para_replay:
                    para_b = _to_device(
                        corpus.sample_para_struct_batch(para_pool_idx, para_pool_cdf, rep_bs, rng),
                        device,
                    )
                    l_para_rep = para_struct_thermo_loss(model, para_b, lambda_sigreg=0.0)[0]
                    loss = loss + lambda_replay * l_para_rep
                    l_replay_val = float((lambda_replay * l_para_rep).detach())

        m["w_anc"] = float(l_w_anchor.detach())
        m["l2sp"] = float(l_sp.detach())
        m["replay"] = l_replay_val
        m["loss"] = float(loss.detach())

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite Principia loss at step {step}: {m}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        with torch.no_grad():
            model.meta_lat_w.clamp_min_(0.0)

        # Polyak / EMA over all trainable Stage-3 parameters during the second half of training
        if use_ema and step >= ema_start:
            with torch.no_grad():
                if ema_params is None:
                    ema_params = {
                        k: p.detach().float().clone()
                        for k, p in model.named_parameters()
                        if p.requires_grad and p.is_floating_point()
                    }
                else:
                    for k, p in model.named_parameters():
                        if k in ema_params:
                            ema_params[k].add_(p.detach().float() - ema_params[k], alpha=1.0 - ema_decay)

        for k, v in m.items():
            running[k] = running.get(k, 0.0) + v
        n_acc += 1

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            avg = {k: v / max(n_acc, 1) for k, v in running.items()}
            mw = model.meta_lat_w.detach().float().cpu().numpy()
            w_str = ",".join(f"{v:.2f}" for v in mw)
            temp_v = float(torch.exp(model.meta_log_temp.detach().float().clamp(-0.5, 0.5)))
            print(
                f"  [Principia:{track} s={seed} {step+1:5d}/{steps}] "
                f"loss={avg['loss']:.4f} ord={avg['ord']:.3f} cyc={avg['cyc']:.3f} "
                f"pth={avg['pth']:.3f} pol={avg['pol']:.3f} ctx={avg['ctx']:.3f} "
                f"par={avg['par']:.3f} l2sp={avg['l2sp']:.4f} rep={avg['replay']:.3f} "
                f"temp={temp_v:.2f} w9=[{w_str}] lr={cur_lr:.2e} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            running.clear()
            n_acc = 0

    if ema_params is not None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in ema_params:
                    p.copy_(ema_params[k].to(p.dtype))
            model.meta_lat_w.clamp_min_(0.0)

    meta_w_dict = {
        nm: float(v)
        for nm, v in zip(MECH_HEAD_NAMES, model.meta_lat_w.detach().float().cpu().tolist())
    }
    summary = {
        "stage": "full",
        "track": track,
        "steps": steps,
        "seed": seed,
        "params": model.param_count(),
        "trainable_backbone_params": int(n_backbone_p),
        "trainable_adapter_params": int(n_adapter_p),
        "trainable_nuisance_params": int(n_nuis_p),
        "meta_lat_w": meta_w_dict,
        "meta_temp": float(torch.exp(model.meta_log_temp.detach().float().clamp(-0.5, 0.5))),
        "used_ema": ema_params is not None,
        "elapsed_s": time.perf_counter() - t0,
    }
    if out_dir is not None:
        ckpt_p = save_checkpoint(
            Path(out_dir) / f"principia_full_{track}_s{seed}.pt",
            model,
            corpus,
            stage="full",
            step=steps,
            seed=seed,
            metrics=summary,
            track=track,
        )
        summary["ckpt"] = str(ckpt_p)
    return model, summary


# ---------------------------------------------------------------------------
# Batched FP32 Inference (`mode in {"evo", "base", "full"}`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_slb_detailed(
    model: PrincipiaModel | Sequence[PrincipiaModel],
    corpus: FlatCorpus,
    df: pl.DataFrame,
    *,
    mode: str = "full",
    track: str = "main",
    batch_size: int = 512,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Batched fp32 row-aligned inference supporting single models or multi-seed ensembles."""
    if mode not in ("evo", "base", "full"):
        raise ValueError(f"Unknown inference mode: {mode!r}")
    models = [model] if isinstance(model, PrincipiaModel) else list(model)
    if not models:
        raise ValueError("predict_slb_detailed requires at least one model")
    device = device or next(models[0].parameters()).device
    was_training = [m.training for m in models]
    for m in models:
        m.eval()

    n = len(df)
    if n == 0:
        for m, wt in zip(models, was_training):
            if wt:
                m.train()
        empty = np.zeros(0, dtype=np.float64)
        return {"scores": empty, "s_ctx": empty, "eta_evo": empty, "eta_para": empty}

    species_l = df["species"].to_list() if "species" in df.columns else ["human"] * n
    ga_l = df["gene_a"].to_list()
    gb_l = df["gene_b"].to_list()
    ctx_l = df["context"].fill_null("").to_list() if "context" in df.columns else ["__pan__"] * n
    mech_l = df["mechanism"].fill_null("").to_list() if "mechanism" in df.columns else [None] * n
    dose_l = df["dose_remaining"].to_list() if "dose_remaining" in df.columns else [None] * n

    sp_ids, gids_a, gids_b = corpus.resolve_gids(species_l, ga_l, gb_l)

    if mode != "evo":
        ctx_cache: dict[tuple[int, str], tuple[int, int, bool]] = {}
        c_idx = np.empty(n, dtype=np.int32)
        lin_id = np.empty(n, dtype=np.int32)
        ex_flag = np.empty(n, dtype=bool)
        m_id = np.empty(n, dtype=np.int64)
        u_arr = np.empty(n, dtype=np.float32)
        for i in range(n):
            sp_i = int(sp_ids[i])
            ck = (sp_i, str(ctx_l[i]))
            if ck not in ctx_cache:
                ctx_cache[ck] = corpus.resolve_context(sp_i, str(ctx_l[i]) if ctx_l[i] else None)
            ci, li, ef = ctx_cache[ck]
            c_idx[i], lin_id[i], ex_flag[i] = ci, li, ef
            mi, u = corpus.resolve_mechanism(
                str(species_l[i]),
                None if mech_l[i] in (None, "") else str(mech_l[i]),
                dose_l[i],
                track=track,
            )
            m_id[i], u_arr[i] = mi, u
    else:
        c_idx = lin_id = ex_flag = m_id = u_arr = None

    scores = np.empty(n, dtype=np.float64)
    s_ctx_out = np.zeros(n, dtype=np.float64)
    eta_evo_out = np.zeros(n, dtype=np.float64)
    eta_para_out = np.zeros(n, dtype=np.float64)

    inv_m = 1.0 / float(len(models))
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        if mode == "evo":
            b_evo = _to_device(
                corpus.assemble_batch(sp_ids[s:e], gids_a[s:e], gids_b[s:e], regime="evo"),
                device,
            )
            acc_sc = np.zeros(e - s, dtype=np.float64)
            acc_evo = np.zeros(e - s, dtype=np.float64)
            acc_para = np.zeros(e - s, dtype=np.float64)
            for m in models:
                enc = m.encode(b_evo, disable_dropout=True, mask_live_cell=True)
                out_e = m.predict_evo_score(enc["h_cls"], b_evo["sp_id"])
                acc_sc += out_e["s_evo"].float().cpu().numpy().astype(np.float64)
                acc_evo += out_e["eta_evo"].float().cpu().numpy().astype(np.float64)
                acc_para += out_e["eta_para"].float().cpu().numpy().astype(np.float64)
            scores[s:e] = acc_sc * inv_m
            eta_evo_out[s:e] = acc_evo * inv_m
            eta_para_out[s:e] = acc_para * inv_m
        elif mode == "base":
            b_obs = _to_device(
                corpus.assemble_batch(
                    sp_ids[s:e],
                    gids_a[s:e],
                    gids_b[s:e],
                    ctx_indices=c_idx[s:e],
                    lineage_ids=lin_id[s:e],
                    exact_ctx_flags=ex_flag[s:e],
                    mech_ids=m_id[s:e],
                    doses=u_arr[s:e],
                    regime="base",
                ),
                device,
            )
            acc_sc = np.zeros(e - s, dtype=np.float64)
            acc_ctx = np.zeros(e - s, dtype=np.float64)
            acc_evo = np.zeros(e - s, dtype=np.float64)
            acc_para = np.zeros(e - s, dtype=np.float64)
            for m in models:
                out = m.predict_base_counterfactual(b_obs, disable_dropout=True)
                acc_sc += out["s_base"].float().cpu().numpy().astype(np.float64)
                acc_ctx += out["s_ctx_base"].float().cpu().numpy().astype(np.float64)
                acc_evo += out["eta_evo"].float().cpu().numpy().astype(np.float64)
                acc_para += out["eta_para"].float().cpu().numpy().astype(np.float64)
            scores[s:e] = acc_sc * inv_m
            s_ctx_out[s:e] = acc_ctx * inv_m
            eta_evo_out[s:e] = acc_evo * inv_m
            eta_para_out[s:e] = acc_para * inv_m
        else:
            b_obs = _to_device(
                corpus.assemble_batch(
                    sp_ids[s:e],
                    gids_a[s:e],
                    gids_b[s:e],
                    ctx_indices=c_idx[s:e],
                    lineage_ids=lin_id[s:e],
                    exact_ctx_flags=ex_flag[s:e],
                    mech_ids=m_id[s:e],
                    doses=u_arr[s:e],
                    regime="full",
                ),
                device,
            )
            acc_sc = np.zeros(e - s, dtype=np.float64)
            acc_ctx = np.zeros(e - s, dtype=np.float64)
            acc_evo = np.zeros(e - s, dtype=np.float64)
            acc_para = np.zeros(e - s, dtype=np.float64)
            for m in models:
                out = m.predict_full(b_obs, disable_dropout_sl=True)
                acc_sc += out["score"].float().cpu().numpy().astype(np.float64)
                acc_ctx += out["s_ctx"].float().cpu().numpy().astype(np.float64)
                acc_evo += out["eta_evo"].float().cpu().numpy().astype(np.float64)
                acc_para += out["eta_para"].float().cpu().numpy().astype(np.float64)
            scores[s:e] = acc_sc * inv_m
            s_ctx_out[s:e] = acc_ctx * inv_m
            eta_evo_out[s:e] = acc_evo * inv_m
            eta_para_out[s:e] = acc_para * inv_m

    for m, wt in zip(models, was_training):
        if wt:
            m.train()
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Non-finite predictions produced in predict_slb_df(mode={mode!r})")
    return {"scores": scores, "s_ctx": s_ctx_out, "eta_evo": eta_evo_out, "eta_para": eta_para_out}


def predict_slb_df(
    model: PrincipiaModel | Sequence[PrincipiaModel],
    corpus: FlatCorpus,
    df: pl.DataFrame,
    *,
    mode: str = "full",
    track: str = "main",
    batch_size: int = 512,
    device: torch.device | None = None,
) -> np.ndarray:
    """Return 1-D float64 prediction array aligned row-for-row with `df`."""
    return predict_slb_detailed(
        model, corpus, df, mode=mode, track=track, batch_size=batch_size, device=device
    )["scores"]


# ---------------------------------------------------------------------------
# Strictly Held-Out Clinical & Pharmacogenetic Validation Suite
# ---------------------------------------------------------------------------


def _ensemble_predict_df(
    models: PrincipiaModel | Sequence[PrincipiaModel],
    corpus: FlatCorpus,
    df: pl.DataFrame,
    *,
    mode: str,
    track: str,
    batch_size: int,
    device: torch.device | None,
) -> np.ndarray:
    return predict_slb_df(
        models, corpus, df, mode=mode, track=track, batch_size=batch_size, device=device
    )


def eval_clinical_holdout(
    models: PrincipiaModel | Sequence[PrincipiaModel],
    corpus: FlatCorpus,
    *,
    mode: str = "full",
    batch_size: int = 512,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot on sealed `clinical_holdout_somatic.parquet` & `clinical_holdout_drugs.parquet`.

    Supports multi-seed ensemble mean predictions, deduplicates `curated_clinical_sl` to unique
    unordered `(gene_a, gene_b)` pairs, and reports `test_og` (`pair_split == "test"`), `non_train_og`
    (`pair_split` in `{"val", "test"}`, zero training gene endpoints), and `all_exploratory` (pooled full table), matching curated backgrounds
    to the same `pair_split` slice excluding curated SL positives. ONLY invoke when explicitly requested (`--eval-clinical`).
    """
    n_models = 1 if isinstance(models, PrincipiaModel) else len(models)
    results: dict[str, Any] = {"mode": mode, "n_seeds": n_models, "somatic": {}, "drugs": {}}

    # 1. Held-out clinical somatic cohorts (`msk_impact`, `metabric`)
    som_path = corpus.corpus_dir / "clinical_holdout_somatic.parquet"
    if som_path.exists():
        som = pl.read_parquet(som_path)
        uniq = som.select("gene_a", "gene_b").unique().with_columns(
            pl.lit("human").alias("species"),
            pl.lit("__pan__").alias("context"),
            pl.lit("KO").alias("mechanism"),
        )
        uniq_scores = _ensemble_predict_df(
            models, corpus, uniq, mode=mode, track="main", batch_size=batch_size, device=device
        )
        scored = som.join(
            uniq.select("gene_a", "gene_b").with_columns(pl.Series("_pred", uniq_scores)),
            on=["gene_a", "gene_b"],
            how="left",
        )
        for cohort in sorted({str(c) for c in scored["cohort"].unique().to_list()}):
            c_res: dict[str, Any] = {}
            for subset_name, sub in (
                ("test_og", scored.filter((pl.col("cohort") == cohort) & (pl.col("pair_split") == "test"))),
                ("non_train_og", scored.filter((pl.col("cohort") == cohort) & (pl.col("pair_split").is_in(["val", "test"])))),
                ("all_exploratory", scored.filter(pl.col("cohort") == cohort)),
            ):
                if sub.height < 20:
                    continue
                pred = sub["_pred"].to_numpy()
                zr = sub["z_resid"].to_numpy()
                lor = sub["log_odds_resid"].to_numpy()
                qf = sub["q_fdr"].to_numpy()
                ok_z = np.isfinite(pred) & np.isfinite(zr)
                rho_z = float(spearmanr(pred[ok_z], -zr[ok_z]).statistic) if ok_z.sum() >= 20 else float("nan")
                ok_l = np.isfinite(pred) & np.isfinite(lor)
                rho_lo = float(spearmanr(pred[ok_l], -lor[ok_l]).statistic) if ok_l.sum() >= 20 else float("nan")

                dep_m = ok_z & np.isfinite(qf) & (qf < 0.10) & (zr < -2.0)
                neu_m = ok_z & (np.abs(zr) < 0.5)
                enr_m = ok_z & np.isfinite(qf) & (qf < 0.10) & (zr > 2.0)
                auc_dep_neu = float("nan")
                if dep_m.sum() >= 5 and neu_m.sum() >= 20:
                    y_dn = np.concatenate([np.ones(int(dep_m.sum())), np.zeros(int(neu_m.sum()))])
                    s_dn = np.concatenate([pred[dep_m], pred[neu_m]])
                    auc_dep_neu = fast_auroc(y_dn, s_dn)
                auc_dep_enr = float("nan")
                if dep_m.sum() >= 5 and enr_m.sum() >= 5:
                    y_de = np.concatenate([np.ones(int(dep_m.sum())), np.zeros(int(enr_m.sum()))])
                    s_de = np.concatenate([pred[dep_m], pred[enr_m]])
                    auc_dep_enr = fast_auroc(y_de, s_de)

                rmst_delta_top5 = float("nan")
                n_os = 0
                if "rmst60_diff_months" in sub.columns:
                    rm = sub["rmst60_diff_months"].to_numpy()
                    ok_os = np.isfinite(pred) & np.isfinite(rm)
                    n_os = int(ok_os.sum())
                    if n_os >= 20:
                        p_os, r_os = pred[ok_os], rm[ok_os]
                        q95 = float(np.quantile(p_os, 0.95))
                        q50 = float(np.quantile(p_os, 0.50))
                        top_m = p_os >= q95
                        bot_m = p_os <= q50
                        if top_m.any() and bot_m.any():
                            rmst_delta_top5 = float(np.mean(r_os[top_m]) - np.mean(r_os[bot_m]))

                c_res[subset_name] = {
                    "n_pairs": int(sub.height),
                    "spearman_neg_z_resid": rho_z,
                    "spearman_neg_log_odds_resid": rho_lo,
                    "auroc_depleted_vs_neutral": auc_dep_neu,
                    "auroc_depleted_vs_enriched": auc_dep_enr,
                    "n_depleted": int(dep_m.sum()),
                    "n_os_pairs": n_os,
                    "rmst60_top5_minus_bot50_months": rmst_delta_top5,
                }
            results["somatic"][cohort] = c_res

    # 2. Held-out pharmacogenetic & curated clinical SL benchmarks
    drug_path = corpus.corpus_dir / "clinical_holdout_drugs.parquet"
    if drug_path.exists():
        dr = pl.read_parquet(drug_path).with_columns(
            pl.min_horizontal("gene_a", "gene_b").alias("_ga"),
            pl.max_horizontal("gene_a", "gene_b").alias("_gb"),
        )
        uniq = dr.select(pl.col("_ga").alias("gene_a"), pl.col("_gb").alias("gene_b")).unique().with_columns(
            pl.lit("human").alias("species"),
            pl.lit("__pan__").alias("context"),
            pl.lit("KO").alias("mechanism"),
        )
        uniq_scores = _ensemble_predict_df(
            models, corpus, uniq, mode=mode, track="main", batch_size=batch_size, device=device
        )
        scored = dr.join(
            uniq.select(pl.col("gene_a").alias("_ga"), pl.col("gene_b").alias("_gb")).with_columns(
                pl.Series("_pred", uniq_scores)
            ),
            on=["_ga", "_gb"],
            how="left",
        )

        cur_rows = scored.filter(pl.col("source") == "curated_clinical_sl")
        cur_keys = cur_rows.select(["_ga", "_gb"]).unique()
        bg_rows = (
            scored.filter(pl.col("source") != "curated_clinical_sl")
            .join(cur_keys, on=["_ga", "_gb"], how="anti")
        )

        for src in sorted({str(s) for s in scored["source"].unique().to_list()}):
            if src == "curated_clinical_sl":
                cur_res: dict[str, Any] = {}
                for subset_name, split_pred in (
                    ("test_og", pl.col("pair_split") == "test"),
                    ("non_train_og", pl.col("pair_split").is_in(["val", "test"])),
                    ("all_exploratory", pl.lit(True)),
                ):
                    cur_sub = cur_rows.filter(split_pred).unique(subset=["_ga", "_gb"], keep="first")
                    bg_sub = bg_rows.filter(split_pred).unique(subset=["_ga", "_gb"], keep="first")
                    ps = cur_sub["_pred"].to_numpy()
                    ps = ps[np.isfinite(ps)]
                    bgs = bg_sub["_pred"].to_numpy()
                    bgs = bgs[np.isfinite(bgs)]
                    if ps.size == 0 or bgs.size < 50:
                        continue
                    pct_ranks = np.array(
                        [float(((bgs < v).sum() + 0.5 * (bgs == v).sum()) / bgs.size) for v in ps]
                    )
                    y_c = np.concatenate([np.ones(ps.size), np.zeros(bgs.size)])
                    s_c = np.concatenate([ps, bgs])
                    cur_res[subset_name] = {
                        "n_pairs": int(ps.size),
                        "n_bg_pairs": int(bgs.size),
                        "median_percentile": float(np.median(pct_ranks)),
                        "mean_percentile": float(np.mean(pct_ranks)),
                        "auroc_vs_bg": fast_auroc(y_c, s_c),
                    }
                results["drugs"][src] = cur_res
                continue

            sub_all = scored.filter(pl.col("source") == src)
            s_res: dict[str, Any] = {}
            for subset_name, sub in (
                ("test_og", sub_all.filter(pl.col("pair_split") == "test")),
                ("non_train_og", sub_all.filter(pl.col("pair_split").is_in(["val", "test"]))),
                ("all_exploratory", sub_all),
            ):
                if sub.height < 20:
                    continue
                pred = sub["_pred"].to_numpy()
                eff = sub["sl_effect"].to_numpy()
                qf = sub["q_fdr"].to_numpy()
                ok = np.isfinite(pred) & np.isfinite(eff)
                rho = float(spearmanr(pred[ok], eff[ok]).statistic) if ok.sum() >= 20 else float("nan")
                hit_m = ok & np.isfinite(qf) & (qf < 0.10) & (eff > 0.5)
                bg_m = ok & (~hit_m) & (np.abs(eff) < 0.25)
                auc_hit = float("nan")
                if hit_m.sum() >= 5 and bg_m.sum() >= 20:
                    y_h = np.concatenate([np.ones(int(hit_m.sum())), np.zeros(int(bg_m.sum()))])
                    s_h = np.concatenate([pred[hit_m], pred[bg_m]])
                    auc_hit = fast_auroc(y_h, s_h)
                s_res[subset_name] = {
                    "n_pairs": int(sub.height),
                    "spearman_sl_effect": rho,
                    "auroc_hits_vs_bg": auc_hit,
                    "n_hits": int(hit_m.sum()),
                }
            results["drugs"][src] = s_res

    return results
