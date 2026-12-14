"""Multi-objective pretraining and checkpoint I/O."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .config import DATA_TIER_OBJECTIVES, PrincipiaConfig, RandomInit
from .kernel import pack_somatic_pairs
from .objectives import LossOutput, UnifiedObjective, WorldModel

if TYPE_CHECKING:
    from .corpus import PureBioStore

_CONFIG_FIELDS = frozenset(f.name for f in fields(PrincipiaConfig))


def config_from_dict(raw: dict[str, Any]) -> PrincipiaConfig:
    return PrincipiaConfig(**{k: v for k, v in raw.items() if k in _CONFIG_FIELDS})


def seed_torch(seed: int, device: torch.device) -> None:
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def control_model(model: WorldModel, store: PureBioStore, random_init: RandomInit) -> WorldModel:
    """Reproduce the initial weights for the requested parts of the model."""
    seed_torch(model.cfg.seed, model.device)
    fresh = WorldModel(model.cfg, store)
    if random_init == "core":
        fresh.encoder.load_state_dict(model.encoder.state_dict())
    elif random_init == "encoder":
        fresh.core.load_state_dict(model.core.state_dict())
    elif random_init != "both":
        raise ValueError(f"Unknown random_init mode: {random_init}")
    return fresh


def mixed_precision(cfg: PrincipiaConfig, device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.amp_bf16 and device.type == "cuda")


def git_revision() -> str | None:
    repo = Path(__file__).resolve().parents[2]
    run = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return run.stdout.strip() if run.returncode == 0 else None


def run_meta(cfg: PrincipiaConfig) -> dict[str, Any]:
    return {"exp_id": cfg.exp_id, "parent_exp_id": cfg.parent_exp_id, "git_rev": git_revision(),
            "config": asdict(cfg), "seed": cfg.seed}


def store_digest(store: PureBioStore) -> str:
    return hashlib.sha256(json.dumps(store.manifest, sort_keys=True).encode()).hexdigest()


def store_meta(store: PureBioStore) -> dict[str, Any]:
    info: dict[str, Any] = {"store_manifest_sha256": store_digest(store)}
    if store.sidecar_digest:
        info.update(evo_sidecar_sha256=store.sidecar_digest, evo_sidecar_dir=store.sidecar_dir)
    if store.phys_sidecar_digest:
        info.update(phys_sidecar_sha256=store.phys_sidecar_digest, phys_sidecar_dir=store.phys_sidecar_dir)
    return info


def param_breakdown(model: WorldModel, objective: UnifiedObjective | None = None) -> dict[str, Any]:
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    core_params = sum(p.numel() for p in model.core.parameters())
    head_params = 0
    if objective is not None:
        head_params = sum(
            p.numel() for name, p in objective.named_parameters()
            if p.requires_grad and not name.startswith("model.")
        )
    model_params = encoder_params + core_params
    total_params = model_params + head_params
    return {
        "encoder_params": int(encoder_params),
        "core_params": int(core_params),
        "head_params": int(head_params),
        "total_params": int(total_params),
        "core_pct": round(100.0 * core_params / max(1, total_params), 2),
        "core_pct_model": round(100.0 * core_params / max(1, model_params), 2),
    }


def write_json(path: Path, value: dict) -> None:
    from sl.eval import sanitize_json

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(sanitize_json(value), f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def write_ur_metrics(updates: dict[str, Any], *, evaluation: str | None = None) -> None:
    """Merge flat scalar metrics into $UR_METRICS when running inside a ur job."""
    target = os.environ.get("UR_METRICS")
    if not target:
        return
    path = Path(target)
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text())
        except json.JSONDecodeError:
            existing = {}
    if evaluation is not None:
        for key in ("encoder_params", "core_params", "head_params", "total_params", "peak_vram_gb"):
            existing.setdefault(key, updates[key])
        updates = {f"{evaluation}__{k}": v for k, v in updates.items()}
    existing.update(updates)
    write_json(path, existing)


def mirror_to_ur_artifacts(src: Path, rel_name: str | None = None) -> Path | None:
    art = os.environ.get("UR_ARTIFACTS")
    if not art or not src.exists():
        return None
    dst = Path(art) / (rel_name or src.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


def checkpoint_path(cfg: PrincipiaConfig) -> Path:
    return Path(cfg.log_dir) / cfg.exp_id / "pretrain.pt"


def save_checkpoint(path: Path, model: WorldModel, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save({"model": model.state_dict(), "meta": meta,
                "modalities": [m.name for m in model.encoder.modalities]}, tmp)
    tmp.replace(path)


def read_checkpoint(path: Path, store: PureBioStore) -> dict:
    """Load checkpoint weights and check corpus/sidecar/species compatibility."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    if meta["store_manifest_sha256"] != store_digest(store):
        raise ValueError("Checkpoint and store use different corpus manifests")
    if (meta.get("evo_sidecar_sha256") != store.sidecar_digest
            or meta.get("phys_sidecar_sha256") != store.phys_sidecar_digest):
        raise ValueError("Checkpoint and store use different biological sidecars")
    cfg = config_from_dict(meta["config"])
    if cfg.exclude_species and tuple(store.excluded_species) != tuple(sorted(set(cfg.exclude_species))):
        raise ValueError("Load the corpus with the checkpoint species exclusion before constructing the model")
    return saved


def restore_model(saved: dict, store: PureBioStore, device: torch.device) -> WorldModel:
    model = WorldModel(config_from_dict(saved["meta"]["config"]), store)
    if saved["modalities"] != [m.name for m in model.encoder.modalities]:
        raise ValueError("Checkpoint and store use different modality schemas")
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def load_checkpoint(path: Path, store: PureBioStore, device: torch.device) -> tuple[WorldModel, dict]:
    saved = read_checkpoint(path, store)
    return restore_model(saved, store, device), saved["meta"]


def wsd(step: int, cfg: PrincipiaConfig) -> float:
    warmup, decay = int(cfg.steps * cfg.warmup_frac), int(cfg.steps * cfg.decay_frac)
    if warmup and step < warmup:
        return (step + 1) / warmup
    start = cfg.steps - decay
    if decay and step >= start:
        return 1 - (1 - 0.1) * math.sqrt((step - start + 1) / decay)
    return 1.0


def make_optimizers(objective: UnifiedObjective, cfg: PrincipiaConfig, device: torch.device):
    adam_base, adam_core_2d, muon = [], [], []
    for name, p in objective.named_parameters():
        if not p.requires_grad:
            continue
        is_core_2d = name.startswith("model.core.") and p.ndim == 2 and min(p.shape) > 1
        if cfg.optimizer == "muon" and is_core_2d:
            muon.append(p)
        elif cfg.optimizer == "adamw" and is_core_2d:
            adam_core_2d.append(p)
        else:
            adam_base.append(p)
    groups = [{"params": adam_base, "lr": cfg.lr}]
    if adam_core_2d:
        groups.append({"params": adam_core_2d, "lr": cfg.lr * (256.0 / cfg.d_model)})
    opts: list[torch.optim.Optimizer] = [
        torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=device.type == "cuda")
    ]
    if muon:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("Muon requires a PyTorch build with torch.optim.Muon; use adamw otherwise")
        opts.append(torch.optim.Muon(
            muon, lr=cfg.muon_lr, weight_decay=cfg.weight_decay, adjust_lr_fn="original",
        ))
    return opts


def _assert_no_excluded_species(batch, store: PureBioStore, excl_arr: np.ndarray, objective_name: str) -> None:
    for field in ("pert_gene", "pert_gene_b", "readout_genes", "gene_a", "gene_b", "genes"):
        if not hasattr(batch, field):
            continue
        val = getattr(batch, field)
        if val is None:
            continue
        arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
        pos = arr[arr >= 0]
        if pos.size and np.isin(store._species[pos], excl_arr).any():
            raise RuntimeError(
                f"Excluded species {store.excluded_species} appeared in {objective_name}.{field}"
            )


def _loaders(store: PureBioStore, cfg: PrincipiaConfig, objective: UnifiedObjective, rng: np.random.Generator):
    allowed = DATA_TIER_OBJECTIVES[cfg.data_tier]
    hours_rng, viab_rng, somatic_rng, evo_rng, ppi_rng, pheno_rng = rng.spawn(6)

    def somatic():
        for _ in range(16):
            batch = store.sample_somatic_tile(tile_size=cfg.tile_genes, n_tiles=cfg.somatic_tiles, rng=somatic_rng)
            pick = pack_somatic_pairs(batch.tile_idx, batch.target_logodds, batch.pair_weight,
                                      cfg.somatic_tiles, cfg.tile_pairs, somatic_rng)
            if pick.numel():
                fields_keep = ("pair_i", "pair_j", "tile_idx", "target_logodds", "pair_weight")
                return replace(batch, **{f: getattr(batch, f)[pick] for f in fields_keep})
        raise ValueError("No finite positive-weight somatic pair in 16 tile batches")

    clades = tuple(
        c for c in store.active_evo_clades
        if c != "scer_wgd" and len(store._evo[c]["train_cols"]) >= cfg.tile_genes
        and store.n_branches_by_clade[c] >= cfg.evo_branches
    )
    side = tuple(c for c in clades if c in store.sidecar_clades)
    base = tuple(c for c in clades if c not in store.sidecar_clades) or clades

    def evolutionary():
        pool = side if side and evo_rng.random() < cfg.evo_sidecar_share else base
        clade = pool[evo_rng.integers(len(pool))]
        batch = store.sample_evo_tile(clade, tile_size=cfg.tile_genes, n_branches=cfg.evo_branches, rng=evo_rng)
        take = evo_rng.choice(len(batch.pair_i), min(cfg.evo_tile_pairs, len(batch.pair_i)), replace=False)
        fields_keep = ("pair_i", "pair_j", "cond_dw_target", "cond_dw_support", "onset_coloss_target", "onset_coloss_mask")
        return replace(batch, **{f: getattr(batch, f)[take] for f in fields_keep})

    somatic_ok = store.pancan_available(cfg.tile_genes) or bool(store.trans_pools(cfg.tile_genes))
    seconds_ok = cfg.use_seconds_loss and bool(store.physical_pools(cfg.tile_genes))
    pheno_ok = store.phenotypes_available and cfg.use_phenotype_loss
    if pheno_ok:
        sp_p = store._species[store._pheno["genes"]]
        pheno_ok = any((sp_p == j).sum() >= cfg.tile_genes for j in np.unique(sp_p))

    candidates = [
        ("hours", store.hours_available,
         lambda: store.sample_hours_batch(cfg.hours_batch_size, n_top=cfg.top_readout,
                                          n_neg=cfg.random_readout, rng=hours_rng),
         objective.hours, True),
        ("viability", store.viability_available,
         lambda: store.sample_viab_batch(cfg.viab_batch_size, rng=viab_rng),
         objective.viability, True),
        ("somatic", somatic_ok, somatic, objective.somatic, False),
        ("evolutionary", cfg.use_evolutionary_loss and bool(clades), evolutionary, objective.evolutionary, False),
        ("seconds", seconds_ok,
         lambda: store.sample_seconds_tile(tile_size=cfg.tile_genes, n_tiles=cfg.ppi_tiles,
                                           pairs_per_tile=cfg.ppi_tile_pairs, rng=ppi_rng),
         objective.seconds, False),
        ("phenotype", pheno_ok,
         lambda: store.sample_pheno_tile(tile_size=cfg.tile_genes, n_tiles=cfg.pheno_tiles, rng=pheno_rng),
         objective.phenotype, False),
    ]
    loaders = tuple(
        (name, sampler, loss_fn, needs_store)
        for name, available, sampler, loss_fn, needs_store in candidates
        if available and (allowed is None or name in allowed)
    )
    if not loaders:
        raise ValueError(f"No supervision objectives available for data_tier={cfg.data_tier!r}")
    return loaders


@torch.no_grad()
def eval_pretrain_loss(store: PureBioStore, cfg: PrincipiaConfig, objective: UnifiedObjective,
                       device: torch.device, active: tuple[str, ...], draws_per_objective: int = 16) -> dict:
    """Measure held-out split-0 pretraining loss across all active objectives."""
    rng = np.random.default_rng(0)
    loaders = _loaders(store, cfg, objective, rng)
    if {name for name, *_ in loaders} != set(active) or draws_per_objective < 1:
        raise ValueError("Held-out evaluation must cover every active pretraining objective")
    values = defaultdict(list)
    training = objective.training
    objective.eval()
    try:
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), mixed_precision(cfg, device):
            torch.random.default_generator.manual_seed(0)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(0)
            for i in range(draws_per_objective * len(loaders)):
                name, sample, loss, needs_store = loaders[i % len(loaders)]
                batch = sample()
                args = (store, batch) if needs_store else (batch,)
                result = loss(*args, cfg.k_eval, 0)
                value = result.loss.float().item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Non-finite held-out {name} loss")
                values[name].append(value)
    finally:
        objective.train(training)
    means = {name: float(np.mean(v)) for name, v in values.items()}
    return {"mean": float(np.mean(list(means.values()))), "by_objective": means,
            "draws": {name: len(v) for name, v in values.items()}}


def pretrain(store: PureBioStore, cfg: PrincipiaConfig, device: torch.device) -> tuple[WorldModel, dict]:
    if cfg.exclude_species:
        excl_target = tuple(sorted(set(cfg.exclude_species)))
        if tuple(store.excluded_species) != excl_target:
            raise ValueError("Load the corpus with the training species exclusion before pretraining")
    if store.evaluation:
        raise ValueError("Pretraining requires a training store (evaluation=False)")
    path = checkpoint_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = path.with_name("pretrain-steps.jsonl")
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}")
    seed_torch(cfg.seed, device)
    rng = np.random.default_rng(cfg.seed)
    depth_rng = np.random.default_rng(cfg.seed + 1)
    base_store = store
    store = base_store.pretraining_view(cfg.data_fraction, cfg.data_fraction_seed, tile_size=cfg.tile_genes)
    model = WorldModel(cfg, store).to(device)
    objective = UnifiedObjective(model, store).to(device)
    pstats = param_breakdown(model, objective)
    if cfg.pathway_tile_sampling:
        store.enable_pathway_tiles()
    optimizers = make_optimizers(objective, cfg, device)
    loaders = _loaders(store, cfg, objective, rng)
    params = [p for p in objective.parameters() if p.requires_grad]
    initial_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    excl_arr = (np.array([store.species_names.index(s) for s in cfg.exclude_species], dtype=store._species.dtype)
                if cfg.exclude_species else None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    write_ur_metrics({**pstats, "peak_vram_gb": 0., "steps": 0, "steps_configured": cfg.steps, "size": cfg.size,
                      "seed": cfg.seed, "n_modalities": len(model.encoder.modalities)})
    history: dict[str, list[dict]] = defaultdict(list)

    def backward(run: Callable[[], LossOutput]) -> LossOutput:
        with mixed_precision(cfg, device):
            result = run()
        result.loss.backward()
        return result

    pending = []
    clock = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    if clock is not None:
        clock.record(torch.cuda.current_stream(device))

    def flush():
        if not pending:
            return
        values = torch.cat([stats for _, _, stats, _ in pending]).cpu().tolist()
        offset = 0
        for record, names, _, end in pending:
            if end is not None:
                record["elapsed_seconds"] = clock.elapsed_time(end) / 1000
            row = values[offset:offset + len(names)]
            offset += len(names)
            if not all(math.isfinite(v) for v in row):
                raise FloatingPointError(f"Non-finite {record['objective']} step {record['step']}: {row}")
            metrics = dict(zip(names, row))
            history[record["objective"]].append(metrics)
            trace_file.write(json.dumps({**record, **metrics}, allow_nan=False) + "\n")
        trace_file.flush()
        done = pending[-1][0]["step"]
        if done == 20 or done % 200 == 0 or done == cfg.steps:
            peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.
            elapsed = time.perf_counter() - start
            print(f"{cfg.exp_id} | {done}/{cfg.steps} steps | {elapsed:.1f}s | {peak:.3f} GiB", flush=True)
            write_ur_metrics({"steps": done, "peak_vram_gb": round(peak, 3), "wall_seconds": round(elapsed, 2)})
        pending.clear()

    with trace.open("x") as trace_file:
        for step in range(cfg.steps):
            name, sample, loss, needs_store = loaders[step % len(loaders)]
            batch = sample()
            if excl_arr is not None:
                _assert_no_excluded_species(batch, store, excl_arr, name)
            k_steps = int(depth_rng.integers(cfg.k_train_min, cfg.k_train_max + 1))
            k_grad = min(cfg.k_grad, k_steps)
            args = (store, batch) if needs_store else (batch,)
            result = backward(lambda loss=loss, args=args, k_steps=k_steps, k_grad=k_grad: loss(*args, k_steps, k_grad))
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            stats = torch.stack([v.detach().float() for v in
                                 (result.loss, result.data_loss, result.residual, norm, *result.measures.values())])
            scale = wsd(step, cfg)
            for opt, base_lrs in zip(optimizers, initial_lrs):
                for group, base_lr in zip(opt.param_groups, base_lrs):
                    group["lr"] = base_lr * scale
                opt.step()
                opt.zero_grad(set_to_none=True)
            objective.update_teacher()
            end = None
            if clock is not None:
                end = torch.cuda.Event(enable_timing=True)
                end.record(torch.cuda.current_stream(device))
            pending.append(({"step": step + 1, "objective": name, "k_steps": k_steps,
                             "elapsed_seconds": time.perf_counter() - start},
                            ("loss", "data_loss", "residual", "grad_norm", *result.measures), stats, end))
            if len(pending) == 20:
                flush()
        flush()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    peak_vram_gb = round(peak_vram_bytes / (1024 ** 3), 3) if peak_vram_bytes is not None else 0.0
    steps_completed = sum(len(records) for records in history.values())
    meta = {**run_meta(cfg), **pstats, **store_meta(store),
            "stage": "pretrain",
            "torch_version": str(torch.__version__),
            "objectives": [name for name, *_ in loaders],
            "n_modalities": len(model.encoder.modalities),
            "steps_completed": steps_completed,
            "device": str(device),
            "wall_seconds": elapsed,
            "gpu_minutes": elapsed / 60 if device.type == "cuda" else 0.0,
            "peak_vram_gb": peak_vram_gb,
            "steps": {name: {"count": len(records), "first": records[0], "last": records[-1]}
                      for name, records in history.items()}}
    holdout = base_store.pretraining_view(cfg.data_fraction, cfg.data_fraction_seed, held_out=True,
                                          tile_size=cfg.tile_genes)
    loss_record = eval_pretrain_loss(holdout, cfg, objective, device, tuple(meta["objectives"]),
                                     draws_per_objective=cfg.pretrain_eval_draws)
    meta["pretrain_eval_loss"] = loss_record["mean"]
    meta["pretrain_eval_by_objective"] = loss_record["by_objective"]
    save_checkpoint(path, model, meta)
    meta_path = path.with_name("pretrain.json")
    write_json(meta_path, meta)
    mirror_to_ur_artifacts(path, f"{cfg.exp_id}/pretrain.pt")
    mirror_to_ur_artifacts(meta_path, f"{cfg.exp_id}/pretrain.json")
    write_ur_metrics({
        **pstats,
        "peak_vram_gb": peak_vram_gb,
        "wall_seconds": round(elapsed, 2),
        "n_modalities": len(model.encoder.modalities),
        "steps": steps_completed,
        "steps_configured": cfg.steps,
        "size": cfg.size,
        "data_tier": cfg.data_tier,
        "data_fraction": cfg.data_fraction,
        "pretrain_loss": meta["pretrain_eval_loss"],
        "exclude_species": ",".join(cfg.exclude_species),
    })
    return model.eval(), meta
