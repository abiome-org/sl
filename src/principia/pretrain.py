"""Stage 1 monomodal EMA-JEPA + Semigroup + Grounded Scalar + SIGReg pretraining for Principia."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from principia.corpus import MonomodalCorpus
from principia.losses import cosine_ema_decay, stage1_loss, update_ema
from principia.model import PrincipiaConfig, PrincipiaModel


def pretrain_stage1(
    corpus: MonomodalCorpus,
    cfg: PrincipiaConfig,
    *,
    steps: int = 10_000,
    batch_size: int = 64,
    lr: float = 3e-4,
    min_lr: float = 1e-5,
    weight_decay: float = 0.05,
    warmup_steps: int = 500,
    seed: int = 42,
    use_jepa: bool = True,
    use_sigreg: bool = True,
    use_cliff_sampling: bool = True,
    out_dir: Path | None = None,
    log_every: int = 200,
    device: torch.device | None = None,
) -> tuple[PrincipiaModel, list[dict[str, float]]]:
    """Run Stage 1 monomodal pretraining with zero SL labels."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    student = PrincipiaModel(cfg).to(device)
    teacher = PrincipiaModel(cfg).to(device).eval()
    teacher.load_state_dict(student.state_dict(), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    if device.type == "cuda":
        student._run_one_pass = torch.compile(student._run_one_pass, dynamic=True)
        teacher._run_one_pass = torch.compile(teacher._run_one_pass, dynamic=True)

    # AdamW with no weight decay on norms/biases/embeddings; exclude Stage-2-only readout/DOS heads
    decay_p, nodecay_p = [], []
    for name, p in student.named_parameters():
        if not p.requires_grad or name.startswith(("read_head.", "dos_head.", "phys_log_w", "native_phys_log_w", "orth_phys_logit", "tau_")):
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(max(warmup_steps, 1))
        frac = min(max((step - warmup_steps) / float(max(steps - warmup_steps, 1)), 0.0), 1.0)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * frac))

    rng = np.random.default_rng(seed)
    use_amp = device.type == "cuda"
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    def _next_batch(seed_i: int) -> dict[str, torch.Tensor]:
        return corpus.sample_pretrain_batch(
            batch_size, np.random.default_rng(seed_i), use_cliff_sampling=use_cliff_sampling
        )

    student.train()
    with ThreadPoolExecutor(max_workers=2) as pool:
        seeds = rng.integers(0, 2**31 - 1, size=steps, dtype=np.int64)
        fut = pool.submit(_next_batch, int(seeds[0]))
        acc: dict[str, float] = {}
        acc_n = 0

        for step in range(steps):
            batch_cpu = fut.result()
            if step + 1 < steps:
                fut = pool.submit(_next_batch, int(seeds[step + 1]))
            batch = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            cur_lr = _lr_for_step(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, metrics = stage1_loss(
                    student, teacher, batch, use_jepa=use_jepa, use_sigreg=use_sigreg
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            decay = cosine_ema_decay(step, steps)
            update_ema(teacher, student, decay)

            for k, v in metrics.items():
                acc[k] = acc.get(k, 0.0) + v
            acc_n += 1

            if (step + 1) % log_every == 0 or step == steps - 1:
                avg = {k: v / max(acc_n, 1) for k, v in acc.items()}
                elapsed = time.perf_counter() - t0
                avg["step"] = float(step + 1)
                avg["ms_per_step"] = 1000.0 * elapsed / float(step + 1)
                history.append(avg)
                print(
                    f"  [S1 {step + 1:5d}/{steps}] loss={avg['loss']:.4f} "
                    f"jepa={avg['jepa']:.4f} semi={avg['semi']:.4f} "
                    f"sc={avg['scalar']:.4f} (k1={avg.get('scalar_k1', 0):.3f}->k{cfg.max_passes}={avg.get('scalar_kmax', 0):.3f}) "
                    f"edge={avg.get('edge', 0):.4f} coda={avg.get('coda', 0):.4f} sig={avg['sigreg']:.4f} ({avg['ms_per_step']:.0f}ms/st)",
                    flush=True,
                )
                acc, acc_n = {}, 0

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"cfg": asdict(cfg), "model": student.state_dict(), "teacher": teacher.state_dict(), "history": history},
            out_dir / "stage1.pt",
        )
        (out_dir / "stage1_history.json").write_text(json.dumps(history, indent=2))
    return student, history


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--max-passes", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-jffn", action="store_true")
    p.add_argument("--stochastic-jffn", action="store_true")
    p.add_argument("--no-attnres", action="store_true")
    p.add_argument("--rld-clip", type=float, default=2.0)
    p.add_argument("--no-sigreg", action="store_true")
    p.add_argument("--no-cliff-sampling", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/principia/stage1_default"))
    args = p.parse_args()

    cfg = PrincipiaConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        max_passes=args.max_passes,
        jepa_z_dim=args.d_model // 2,
        use_jffn=not args.no_jffn,
        stochastic_jffn=args.stochastic_jffn,
        use_attnres=not args.no_attnres,
        rld_clip=args.rld_clip,
        dropout=args.dropout,
    )
    corpus = MonomodalCorpus()
    pretrain_stage1(
        corpus,
        cfg,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        use_sigreg=not args.no_sigreg,
        use_cliff_sampling=not args.no_cliff_sampling,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
