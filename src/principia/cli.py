"""Train and evaluate Principia world models."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import torch

from .config import (
    CONFIGS,
    DATA_TIERS,
    HOURS_READOUTS,
    RANDOM_INITS,
    PrincipiaConfig,
)
from .contrast import ContrastConfig, train_contrast
from .eval import evaluate_clinical, evaluate_zero_sl, save_clinical_results
from .train import checkpoint_path, load_checkpoint, pretrain


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m principia.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, description: str):
        p = sub.add_parser(name, help=description)
        p.add_argument("--store", type=Path, help="Prepared PureBioStore directory")
        p.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda:0")
        return p

    train = command("pretrain", "Pretrain the world model on split-0 biological supervision")
    train.add_argument("--size", choices=CONFIGS, help="Model preset (default xs)")
    train.add_argument("--config", type=Path, help="JSON configuration overrides")
    train.add_argument("--hours-readout", choices=HOURS_READOUTS)
    train.add_argument("--data-fraction", type=float, help="Nested fraction of split-0 training supervision")
    train.add_argument("--data-fraction-seed", type=int)
    train.add_argument("--data-tier", choices=DATA_TIERS)
    train.add_argument("--exclude-species", action="append", default=None,
                       help="Exclude species from pretraining supervision and species-only modalities (e.g. human)")
    train.add_argument("--core-layers", type=int)
    train.add_argument("--ff-mult", type=int)
    train.add_argument("--enc-dim", type=int)
    train.add_argument("--branch-rank", type=int)
    train.add_argument("--k-grad", type=int)
    train.add_argument("--grad-checkpoint", dest="grad_checkpoint", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--scfm", dest="use_scfm", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--commutativity-loss", dest="use_commutativity_loss",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--sigreg-u", dest="use_sigreg_u", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--pathway-tile-sampling", dest="pathway_tile_sampling",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--within-cell-ranking", dest="within_cell_ranking",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--phys-sidecar", dest="phys_sidecar",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--seconds-loss", dest="use_seconds_loss",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--allow-domain-rp", dest="allow_domain_rp",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--full-data", dest="full_data", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--phenotype-loss", dest="use_phenotype_loss",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--full-sidecar-dir", type=Path)
    train.add_argument("--sidecar-dir", type=Path)
    train.add_argument("--evo-sidecar-share", type=float)
    train.add_argument("--evolutionary-loss", dest="use_evolutionary_loss",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--optimizer", choices=("adamw", "muon"))
    train.add_argument("--seed", type=int)
    train.add_argument("--lr", type=float)
    train.add_argument("--muon-lr", type=float)
    train.add_argument("--steps", type=int)
    train.add_argument("--pretrain-eval-draws", type=int)
    train.add_argument("--exp-id")
    train.add_argument("--parent-exp-id")
    train.add_argument("--log-dir")
    train.add_argument("--eval-clinical-val", action="store_true")
    train.add_argument("--val-tracks", default="main,human,xspecies,loao")
    train.add_argument("--bootstrap", type=int, default=200)

    score = command("eval-zero-sl", "Score raw second potential differences across rollout depths")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--output", type=Path)
    score.add_argument("--split", choices=("val", "test"), default="val")
    score.add_argument("--track", choices=("main", "human", "xspecies", "xmech", "xkingdom",
                                           "loao_afr", "loao_eas", "loao_eur"), default="main")
    score.add_argument("--bootstrap", type=int, default=200)

    clinical = command("eval-clinical", "Evaluate a single checkpoint across SLB tracks")
    clinical.add_argument("--checkpoint", type=Path, required=True)
    clinical.add_argument("--split", choices=("val", "test"), default="val")
    clinical.add_argument("--tracks", default="main,human,xspecies,loao",
                          help="Comma-separated tracks: main,human,xspecies,loao,xmech,xkingdom")
    clinical.add_argument("--bootstrap", type=int, default=200)
    clinical.add_argument("--output", type=Path)
    clinical.add_argument("--save-preds-dir", type=Path)

    loao = command("eval-loao", "Score fold-specific checkpoints on their corresponding LOAO splits")
    for anc in ("afr", "eas", "eur"):
        loao.add_argument(f"--{anc}", type=Path, required=True)
    loao.add_argument("--split", choices=("val", "test"), default="val")
    loao.add_argument("--bootstrap", type=int, default=200)
    loao.add_argument("--output", type=Path, required=True)
    loao.add_argument("--save-preds-dir", type=Path)
    for evaluator in (clinical, loao):
        evaluator.add_argument("--name", help="Register scores under this model name in SLB")

    dense = command("contrast", "Fine-tune the recurrent potential on within-assay contrasts")
    dense.add_argument("--checkpoint", type=Path, required=True)
    dense.add_argument("--exp-id", required=True)
    dense.add_argument("--output", type=Path, required=True)
    dense.add_argument("--track", choices=("main", "human", "xspecies", "xmech", "xkingdom",
                                           "loao_afr", "loao_eas", "loao_eur"), default="main")
    contrast = ContrastConfig()
    for name in ("steps", "batch_size", "depth", "slots", "core_lr", "encoder_lr", "modality_lr",
                 "potential_lr", "context_lr", "l2sp_weight", "ema_decay",
                 "modality_dropout", "cross_clade_dropout", "op_dropout", "cell_panel_dropout", "dosage_noise"):
        value = getattr(contrast, name)
        arg_type = int if name == "slots" else (float if name.endswith("_lr") else type(value))
        dense.add_argument("--" + name.replace("_", "-"), type=arg_type, default=value)
    dense.add_argument("--crossed-context", action="store_true")
    dense.add_argument("--balance-repeats", action="store_true")
    dense.add_argument("--balance-cells", action="store_true")
    dense.add_argument("--trajectory-loss", action=argparse.BooleanOptionalAction, default=contrast.trajectory_loss)
    encoder = dense.add_mutually_exclusive_group()
    encoder.add_argument("--adapt-encoder", action="store_true", default=contrast.adapt_encoder)
    encoder.add_argument("--freeze-encoder", dest="adapt_encoder", action="store_false")
    dense.add_argument("--adapt-modalities", action="store_true")
    dense.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=contrast.grad_checkpoint)
    dense.add_argument("--accumulation", type=int, default=contrast.accumulation)
    dense.add_argument("--random-init", nargs="?", choices=RANDOM_INITS, const="both")

    base = command("build-corpus", "Prepare the base biological corpus")
    base.add_argument("--force", action="store_true")
    builder = command("build-evo-sidecar", "Write the additive Dollo evo sidecar shards")
    builder.add_argument("--out", type=Path)
    phys = command("build-phys-sidecar", "Write the additive physical-interactome sidecar shards")
    phys.add_argument("--out", type=Path)
    full = command("build-full-sidecar", "Write the full-data sidecar")
    full.add_argument("--out", type=Path)
    return parser


def _parse_exclude_species(raw: list[str] | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    out = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(tok)
    return tuple(sorted(set(out)))


def main(argv: list[str] | None = None) -> None:
    p = _parser()
    args = p.parse_args(argv)
    if getattr(args, "bootstrap", 0) < 0:
        p.error("--bootstrap must be nonnegative")
    from .corpus import DATA_V2_DIR, EVO_SIDECAR_DIR, PHYS_SIDECAR_DIR, PureBioStore
    from .full import FULL_SIDECAR_DIR, build_full_sidecar

    if args.command == "build-corpus":
        out = PureBioStore.build(args.store or DATA_V2_DIR, force=args.force)
        print(f"{out} | base corpus ready")
        return

    if args.command == "build-evo-sidecar":
        out = PureBioStore.build_evo_sidecar(
            args.out if args.out is not None else EVO_SIDECAR_DIR,
            data_dir=args.store if args.store is not None else DATA_V2_DIR)
        print(f"{out} | sidecar shards written")
        return

    if args.command == "build-phys-sidecar":
        out = PureBioStore.build_phys_sidecar(
            args.out if args.out is not None else PHYS_SIDECAR_DIR,
            data_dir=args.store if args.store is not None else DATA_V2_DIR)
        print(f"{out} | sidecar shards written")
        return

    if args.command == "build-full-sidecar":
        out = build_full_sidecar(args.out if args.out is not None else FULL_SIDECAR_DIR,
                                 data_dir=args.store if args.store is not None else DATA_V2_DIR)
        print(f"{out} | full-data sidecar shards written")
        return

    loao_checkpoints = None
    if args.command == "eval-loao":
        loao_checkpoints = {a.upper(): getattr(args, a) for a in ("afr", "eas", "eur")}
        args.checkpoint = args.afr
        args.tracks = "loao"
    device = torch.device(args.device)
    sidecar = getattr(args, "sidecar_dir", None)
    effective = json.loads(args.config.read_text()) if getattr(args, "config", None) else {}
    full_data = getattr(args, "full_data", None)
    if full_data is None:
        full_data = effective.get("full_data", False)
    if full_data:
        args.phys_sidecar = args.allow_domain_rp = True
        phys = args.full_sidecar_dir or FULL_SIDECAR_DIR
        sidecar = sidecar if sidecar is not None else phys / "evo"
    else:
        use_phys = getattr(args, "phys_sidecar", None)
        if use_phys is None:
            use_phys = effective.get("phys_sidecar", False)
        phys = PHYS_SIDECAR_DIR if use_phys else None
    saved_meta = None
    if args.command != "pretrain" and args.checkpoint is not None:
        saved_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["meta"]
        if saved_meta.get("evo_sidecar_sha256") and sidecar is None:
            sidecar = Path(saved_meta["evo_sidecar_dir"])
        if saved_meta.get("phys_sidecar_sha256") and phys is None:
            phys = Path(saved_meta["phys_sidecar_dir"])

    exclude_sp = _parse_exclude_species(getattr(args, "exclude_species", None))
    cfg_source = saved_meta["config"] if saved_meta else effective
    if exclude_sp is None:
        exclude_sp = tuple(cfg_source.get("exclude_species", ()))
    use_scfm = getattr(args, "use_scfm", None)
    store_args = {"data_dir": args.store if args.store is not None else DATA_V2_DIR,
                  "sidecar_dir": sidecar, "phys_dir": phys, "exclude_species": exclude_sp,
                  "use_scfm": cfg_source.get("use_scfm", True) if use_scfm is None else use_scfm}
    store = PureBioStore.load(**store_args, evaluation=args.command.startswith("eval-"))

    if args.command == "pretrain":
        for f in fields(PrincipiaConfig):
            if f.name in ("size", "exclude_species"):
                continue
            val = getattr(args, f.name, None)
            if val is not None:
                effective[f.name] = val
        if exclude_sp is not None:
            effective["exclude_species"] = exclude_sp
        configured_size = effective.pop("size", "xs")
        size = args.size or configured_size
        if size not in CONFIGS:
            p.error(f"Unknown model size {size!r}")
        cfg = replace(CONFIGS[size], **effective)
        if cfg.phys_sidecar and not store.seconds_available and not cfg.exclude_species:
            p.error("phys_sidecar is set in the config but the store was loaded without the sidecar")
        if cfg.full_data and not store.phenotypes_available and not cfg.exclude_species:
            p.error("full_data is set in the config but the store was loaded without the full-data sidecar")
        model, meta = pretrain(store, cfg, device)
        print(
            f"{checkpoint_path(cfg)} | {meta['wall_seconds']:.2f}s | "
            f"enc={meta['encoder_params']:,} core={meta['core_params']:,} ({meta['core_pct']:.1f}%) "
            f"head={meta['head_params']:,} vram={meta['peak_vram_gb']:.2f}GiB"
        )
        if args.eval_clinical_val:
            tracks = tuple(t.strip() for t in args.val_tracks.split(",") if t.strip())
            out = checkpoint_path(cfg).with_name("clinical-val.json")
            del model, store
            store = PureBioStore.load(**store_args, evaluation=True)
            model, meta = load_checkpoint(checkpoint_path(cfg), store, device)
            rec = evaluate_clinical(model, store, meta, split="val", tracks=tracks, boot=args.bootstrap, output=out)
            s = rec["summary"]
            print(
                f"clinical/val | main={s.get('main_val_sl')} human={s.get('human_val_sl')} "
                f"xspecies={s.get('xspecies_val_sl')} loao={s.get('loao_val_sl')}"
            )
        return

    model, meta = load_checkpoint(args.checkpoint, store, device)
    if args.command == "contrast":
        if args.output.suffix != ".pt":
            p.error("--output must name a .pt checkpoint")
        cfg = ContrastConfig(**{f.name: getattr(args, f.name) for f in fields(ContrastConfig)})
        train_contrast(model, store, meta, cfg, exp_id=args.exp_id, output=args.output, track=args.track)
        return
    if args.command in ("eval-clinical", "eval-loao"):
        tracks = tuple(t.strip() for t in args.tracks.split(",") if t.strip())
        output = args.output or args.checkpoint.with_name(f"clinical-{args.checkpoint.stem}-{args.split}.json")
        rec = evaluate_clinical(
            model, store, meta, split=args.split, tracks=tracks, boot=args.bootstrap,
            output=output, save_preds_dir=args.save_preds_dir, loao_checkpoints=loao_checkpoints,
        )
        if args.name:
            for path in save_clinical_results(args.name, rec):
                print(f"Saved {path}")
        print(json.dumps(rec["summary"], indent=2))
        return
    stem = "" if args.checkpoint.stem == "pretrain" else f"-{args.checkpoint.stem}"
    output = args.output or args.checkpoint.with_name(f"zero-sl{stem}-{args.track}-{args.split}.json")
    rec = evaluate_zero_sl(model, store, meta, split=args.split, track=args.track, boot=args.bootstrap, output=output)
    headline = rec[args.split]["headline"]
    print(f"{output} | sl_score={headline['sl_score']:.5f} "
          f"pathway={headline['pathway']:.5f} polarity={headline['polarity']:.5f} "
          f"context={headline['context']:.5f} paralog={headline['paralog']:.5f}")


if __name__ == "__main__":
    main()
