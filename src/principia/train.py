"""Interleaved pretraining and reproducible checkpoint/evidence I/O."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from .config import PrincipiaV2Config
from .objectives import LossOutput, UnifiedObjective, WorldModel

if TYPE_CHECKING:
    from .corpus import PureBioStore


def seed_torch(seed: int, device: torch.device) -> None:
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def mixed_precision(cfg: PrincipiaV2Config, device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.amp_bf16 and device.type == "cuda")


def git_revision() -> str | None:
    repo = Path(__file__).resolve().parents[2]
    run = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else None


def evidence_meta(cfg: PrincipiaV2Config) -> dict:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return {"exp_id": cfg.exp_id, "parent_exp_id": cfg.parent_exp_id, "git_rev": git_revision(),
            "code_sha256": digest.hexdigest(), "config": asdict(cfg), "seed": cfg.seed}


def store_digest(store: PureBioStore) -> str:
    return hashlib.sha256(json.dumps(store.manifest, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    from sl.eval import sanitize_json

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(sanitize_json(value), f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def checkpoint_path(cfg: PrincipiaV2Config) -> Path:
    return Path(cfg.log_dir) / cfg.exp_id / "pretrain.pt"


def save_checkpoint(path: Path, model: WorldModel, evidence: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save({"model": model.state_dict(), "evidence": evidence,
                "modalities": [m.name for m in model.encoder.modalities]}, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, store: PureBioStore, device: torch.device) -> tuple[WorldModel, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["evidence"]["store_manifest_sha256"] != store_digest(store):
        raise ValueError("The checkpoint and store use different corpus manifests")
    model = WorldModel(PrincipiaV2Config(**saved["evidence"]["config"]), store)
    if saved["modalities"] != [m.name for m in model.encoder.modalities]:
        raise ValueError("The checkpoint and store use different modality schemas")
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved["evidence"]


def wsd(step: int, cfg: PrincipiaV2Config) -> float:
    warmup, decay = int(cfg.steps * cfg.warmup_frac), int(cfg.steps * cfg.decay_frac)
    if step < warmup:
        return (step + 1) / warmup
    start = cfg.steps - decay
    if decay and step >= start:
        return 1 - (1 - 0.1) * math.sqrt((step - start + 1) / decay)
    return 1.0


def _budget_wsd(used_flops: int, cfg: PrincipiaV2Config) -> float:
    frac = used_flops / cfg.max_operator_flops
    if frac < cfg.warmup_frac:
        return frac / cfg.warmup_frac
    if cfg.decay_frac and frac > 1 - cfg.decay_frac:
        return 1 - 0.9 * math.sqrt((frac - 1 + cfg.decay_frac) / cfg.decay_frac)
    return 1.0


def make_optimizers(objective: UnifiedObjective, cfg: PrincipiaV2Config, device: torch.device):
    adam, muon = [], []
    for name, p in objective.named_parameters():
        if not p.requires_grad:
            continue
        # Muon updates hidden matrices; embeddings, output links and affine vectors use AdamW.
        if cfg.optimizer == "muon" and name.startswith("model.core.") and p.ndim == 2 and min(p.shape) > 1:
            muon.append(p)
        else:
            adam.append(p)
    opts = [torch.optim.AdamW(adam, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=device.type == "cuda")]
    if muon:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("Muon requires a Torch release exposing torch.optim.Muon; select AdamW otherwise")
        opts.append(torch.optim.Muon(muon, lr=cfg.muon_lr, weight_decay=cfg.weight_decay))
    return opts


def _loaders(store: PureBioStore, cfg: PrincipiaV2Config, objective: UnifiedObjective, rng: np.random.Generator):
    def somatic():
        batch = store.sample_somatic_tile(tile_size=cfg.tile_genes, n_tiles=cfg.somatic_tiles, rng=rng)
        chunks = []
        for tile in range(cfg.somatic_tiles):
            real = np.flatnonzero(batch.tile_idx.numpy() == tile)
            n = min(cfg.tile_pairs, len(real))
            pick = rng.choice(real, n, replace=False)
            pad = cfg.tile_pairs - n
            chunks.append({
                "pair_i": torch.nn.functional.pad(batch.pair_i[pick], (0, pad)),
                "pair_j": torch.nn.functional.pad(batch.pair_j[pick], (0, pad), value=1),
                "tile_idx": torch.full((cfg.tile_pairs,), tile, dtype=torch.long),
                "target_logodds": torch.nn.functional.pad(batch.target_logodds[pick], (0, pad)),
                "pair_weight": torch.nn.functional.pad(batch.pair_weight[pick], (0, pad)),
                "cis_dist_mb": torch.nn.functional.pad(batch.cis_dist_mb[pick], (0, pad), value=float("inf")),
            })
        return replace(batch, **{k: torch.cat([c[k] for c in chunks]) for k in chunks[0]})

    clades = tuple(sorted(store.n_branches_by_clade))
    # Sidecar clades draw a fixed share of evolutionary tiles; base clades keep the rest.
    side = tuple(c for c in clades if c in store.sidecar_clades)
    base = tuple(c for c in clades if c not in store.sidecar_clades) or clades

    def evolutionary():
        pool = side if side and rng.random() < cfg.evo_sidecar_share else base
        clade = pool[rng.integers(len(pool))]
        batch = store.sample_evo_tile(clade, tile_size=cfg.tile_genes, n_branches=cfg.evo_branches, rng=rng)
        take = rng.choice(len(batch.pair_i), min(cfg.evo_tile_pairs, len(batch.pair_i)), replace=False)
        fields = ("pair_i", "pair_j", "cond_dw_target", "cond_dw_mask", "onset_coloss_target", "onset_coloss_mask")
        return replace(batch, **{f: getattr(batch, f)[take] for f in fields})

    loaders = (
        ("hours", lambda: store.sample_hours_batch(cfg.hours_batch_size, n_top=cfg.top_readout,
                                                   n_neg=cfg.random_readout, rng=rng), objective.hours, True),
        ("viability", lambda: store.sample_viab_batch(cfg.viab_batch_size, rng=rng), objective.viability, True),
        ("somatic", somatic, objective.somatic, False),
        ("evolutionary", evolutionary, objective.evolutionary, False),
    )
    if store.seconds_available and cfg.use_seconds_loss:
        loaders += (("seconds", lambda: store.sample_seconds_tile(
            tile_size=cfg.tile_genes, n_tiles=cfg.ppi_tiles, pairs_per_tile=cfg.ppi_tile_pairs,
            rng=rng), objective.seconds, False),)
    if store.phenotypes_available and cfg.use_phenotype_loss:
        loaders += (("phenotype", lambda: store.sample_pheno_tile(
            tile_size=cfg.tile_genes, n_tiles=cfg.pheno_tiles, rng=rng), objective.phenotype, False),)
    return loaders


def timed_metrics(seconds: float, flops: int, device: torch.device) -> dict:
    tflops = flops / max(seconds, 1e-12) / 1e12
    # Dense BF16 peak. This denominator must not be reused for a different GPU or precision.
    peak = 71.0 if device.type == "cuda" and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 3090" else None
    return {"wall_seconds": seconds, "gpu_minutes": seconds / 60 if device.type == "cuda" else 0.0,
            "operator_flops": flops, "mfu_tflops": tflops, "mfu_peak_bf16_tflops": peak,
            "mfu_fraction": tflops / peak if peak else None}


def _compile_runner(core: nn.Module) -> Callable:
    # Compile one transition; the eager loop owns its depth and detachment schedule.
    dynamo = torch._dynamo.config
    attr = "recompile_limit" if hasattr(dynamo, "recompile_limit") else "cache_size_limit"
    setattr(dynamo, attr, max(getattr(dynamo, attr), 96))
    return torch.compile(core.step, dynamic=True, fullgraph=True)


def pretrain(store: PureBioStore, cfg: PrincipiaV2Config, device: torch.device) -> tuple[WorldModel, dict]:
    path = checkpoint_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = path.with_name("pretrain-steps.jsonl")
    if path.exists():
        raise FileExistsError(f"Experiment checkpoint already exists: {path}")
    with trace.open("x"):
        pass
    seed_torch(cfg.seed, device)
    rng = np.random.default_rng(cfg.seed)
    depth_rng = np.random.default_rng(cfg.seed + 1)
    model = WorldModel(cfg, store).to(device)
    objective = UnifiedObjective(model, store).to(device)
    if cfg.pathway_tile_sampling:
        store.enable_pathway_tiles()
    optimizers = make_optimizers(objective, cfg, device)
    loaders = _loaders(store, cfg, objective, rng)
    params = [p for p in objective.parameters() if p.requires_grad]
    initial_lrs = [opt.param_groups[0]["lr"] for opt in optimizers]
    eager = model.core.step
    compiled = _compile_runner(model.core) if cfg.compile_model else eager
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    from torch._dynamo.utils import compilation_time_metrics
    def compile_seconds():
        return sum(compilation_time_metrics.get("_compile.compile_inner", ()))
    compile_start = compile_seconds()
    start = time.perf_counter()
    flops_total = 0
    seen: dict[tuple, int] = {}
    history: dict[str, list[dict]] = defaultdict(list)
    consecutive_shapes: dict[str, tuple] = {}
    stopped = "step_budget"

    def snapshot(step: int) -> dict:
        """Evidence for an intermediate checkpoint: enough to rebuild and score it."""
        return {**evidence_meta(cfg), "store_manifest_sha256": store_digest(store),
                "torch_version": str(torch.__version__), "intermediate_step": step,
                **({"evo_sidecar_sha256": store.sidecar_digest, "evo_sidecar_dir": store.sidecar_dir}
                   if store.sidecar_digest else {}),
                **({"phys_sidecar_sha256": store.phys_sidecar_digest,
                    "phys_sidecar_dir": store.phys_sidecar_dir} if store.phys_sidecar_digest else {}),
                "steps_so_far": {name: {"count": len(records), "last": records[-1]}
                                 for name, records in history.items()}}

    def backward(run: Callable[[], LossOutput]) -> LossOutput:
        with mixed_precision(cfg, device):
            result = run()
        result.loss.backward()
        return result

    for step in range(cfg.steps):
        name, sample, loss, needs_store = loaders[step % len(loaders)]
        batch = sample()
        sizes = tuple((field, value.shape) for field in batch.__dataclass_fields__
                      if hasattr(value := getattr(batch, field), "shape"))
        if name in consecutive_shapes and sizes != consecutive_shapes[name]:
            raise ValueError(f"{name} sampler changed its micro-step shapes: {consecutive_shapes[name]} vs {sizes}")
        consecutive_shapes[name] = sizes
        k_steps = int(depth_rng.integers(cfg.k_train_min, cfg.k_train_max + 1)) + cfg.k_grad
        def run():
            args = (store, batch) if needs_store else (batch,)
            return loss(*args, k_steps, cfg.k_grad)

        key = name, k_steps, getattr(batch, "block_shape", None)
        if name == "viability":
            key += (bool(batch.is_pair.any()),)
        model.core.step = eager
        calibrate = key not in seen
        if calibrate:
            # Count supported math operators on the unfused execution of the same workload.
            # Replay uses forked RNG and discarded grads, so it cannot change the training trajectory.
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            replay = cfg.compile_model or cfg.max_operator_flops is not None
            fork = torch.random.fork_rng(devices=devices) if replay else nullcontext()
            with fork, FlopCounterMode(display=False) as counter:
                result = backward(run)
            seen[key] = counter.get_total_flops()
            if replay:
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
        if cfg.max_operator_flops is not None and flops_total + seen[key] > cfg.max_operator_flops:
            stopped = "operator_flop_budget"
            break
        if cfg.compile_model or cfg.max_operator_flops is not None or not calibrate:
            model.core.step = compiled
            result = backward(run)
        flops_total += seen[key]
        norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        stats = torch.stack([result.loss.detach().float(), result.data_loss.detach().float(), result.residual.float(),
                             norm.detach().float(), *[v.detach().float() for v in result.measures.values()]]).cpu().tolist()
        if not all(math.isfinite(v) for v in stats):
            raise FloatingPointError(f"Non-finite {name} micro-step {step}: {stats}")
        scale = wsd(step, cfg) if cfg.max_operator_flops is None else _budget_wsd(flops_total, cfg)
        for opt, lr in zip(optimizers, initial_lrs):
            opt.param_groups[0]["lr"] = lr * scale
            opt.step()
            opt.zero_grad(set_to_none=True)
        objective.update_teacher()
        history[name].append(dict(zip(("loss", "data_loss", "residual", "grad_norm", *result.measures), stats)))
        with trace.open("a") as f:
            f.write(json.dumps({"step": step + 1, "primitive": name, "k_steps": k_steps,
                                "step_flops": seen[key], "elapsed_seconds": time.perf_counter() - start,
                                "compile_seconds": compile_seconds() - compile_start,
                                **history[name][-1]}, allow_nan=False) + "\n")
        if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0 and step + 1 < cfg.steps:
            # Intermediate snapshot: same store and config digests, evaluable in place.
            save_checkpoint(path.with_name(f"pretrain-step{step + 1}.pt"), model, snapshot(step + 1))

    model.core.step = eager
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if not flops_total:
        raise ValueError("The experiment budget does not permit a single micro-step")
    evidence = {**evidence_meta(cfg), **timed_metrics(elapsed, flops_total, device),
                "store_manifest_sha256": store_digest(store), "torch_version": str(torch.__version__),
                **({"evo_sidecar_sha256": store.sidecar_digest, "evo_sidecar_dir": store.sidecar_dir}
                   if store.sidecar_digest else {}),
                **({"phys_sidecar_sha256": store.phys_sidecar_digest,
                    "phys_sidecar_dir": store.phys_sidecar_dir} if store.phys_sidecar_digest else {}),
                "device": str(device), "stopped_by": stopped,
                "compile_seconds": compile_seconds() - compile_start,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "viability_transforms": {name: objective.viab_transform[m["cohort_id"]].detach().cpu().tolist()
                                         for name, m in store.manifest.get("viability", {}).items()},
                "flop_scope": "Torch FlopCounterMode registered math operators, forward and backward, excluding optimizer",
                "wall_scope": "includes loading, compilation, eager FLOP calibration, and optimization",
                "steps": {name: {"count": len(records), "first": records[0], "last": records[-1]}
                          for name, records in history.items()}}
    save_checkpoint(path, model, evidence)
    write_json(path.with_name("pretrain.json"), evidence)
    return model.eval(), evidence
