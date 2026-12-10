"""Run and score Principia world-model experiments."""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
from pathlib import Path
import sys

import torch

from .config import CONFIGS, CORE_TYPES, HOURS_READOUTS, PrincipiaV2Config
from .eval import evaluate_zero_sl
from .rl import RLConfig, evaluate_tilt, train_rl
from .train import checkpoint_path, load_checkpoint, pretrain


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m principia.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, description: str):
        p = sub.add_parser(name, help=description)
        p.add_argument("--store", type=Path, help="Prepared PureBioStore directory")
        p.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda:0")
        return p

    train = command("pretrain", "Fit the world model on split-0 pure-biology supervision")
    train.add_argument("--size", choices=CONFIGS, default="xs")
    train.add_argument("--config", type=Path, help="JSON configuration overrides")
    train.add_argument("--core-type", choices=CORE_TYPES)
    train.add_argument("--hours-readout", choices=HOURS_READOUTS)
    train.add_argument("--scfm", dest="use_scfm", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--commutativity-loss", dest="use_commutativity_loss",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--sigreg-u", dest="use_sigreg_u", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--pathway-tile-sampling", dest="pathway_tile_sampling",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--within-cell-ranking", dest="within_cell_ranking",
                       action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--phys-sidecar", dest="phys_sidecar",
                       action=argparse.BooleanOptionalAction, default=None,
                       help="Load the physical-interactome sidecar (see build-phys-sidecar)")
    train.add_argument("--seconds-loss", dest="use_seconds_loss",
                       action=argparse.BooleanOptionalAction, default=None,
                       help="Enable the seconds physical-binding objective when --phys-sidecar is set")
    train.add_argument("--allow-domain-rp", dest="allow_domain_rp",
                       action=argparse.BooleanOptionalAction, default=None,
                       help="Enable the rebuilt split-0 domain_rp modality in the encoder")
    train.add_argument("--full-data", dest="full_data", action=argparse.BooleanOptionalAction, default=None,
                       help="Load the full-data sidecar (see build-full-sidecar); implies "
                            "--phys-sidecar --allow-domain-rp and its Dollo-loss clades")
    train.add_argument("--phenotype-loss", dest="use_phenotype_loss",
                       action=argparse.BooleanOptionalAction, default=None,
                       help="Enable the mutant-phenotype objective when --full-data is set")
    train.add_argument("--full-sidecar-dir", type=Path,
                       help="Full-data sidecar directory (default: data/principia_v2_full_sidecar)")
    train.add_argument("--sidecar-dir", type=Path,
                       help="Additive evo sidecar directory (see build-evo-sidecar)")
    train.add_argument("--evo-sidecar-share", type=float)
    train.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--optimizer", choices=("adamw", "muon"))
    train.add_argument("--seed", type=int)
    train.add_argument("--lr", type=float)
    train.add_argument("--steps", type=int)
    train.add_argument("--checkpoint-every", type=int,
                       help="Save an intermediate checkpoint every N micro-steps")
    train.add_argument("--max-operator-flops", type=int)
    train.add_argument("--exp-id")
    train.add_argument("--parent-exp-id")
    train.add_argument("--log-dir")

    def evaluation(p):
        p.add_argument("--split", choices=("val", "test"), default="val")
        p.add_argument("--track", choices=("main", "human", "xspecies", "xmech", "xkingdom",
                                           "loao_afr", "loao_eas", "loao_eur"), default="main")
        p.add_argument("--bootstrap", type=int, default=200)

    score = command("eval-zero-sl", "Score raw second potential differences at K=1, 4, and 8")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--output", type=Path)
    evaluation(score)

    rl = command("rl-tier2", "Fit a residual energy tilt on split-0 SLB reward episodes")
    rl.add_argument("--checkpoint", type=Path, required=True)
    rl.add_argument("--exp-id", required=True)
    rl.add_argument("--output", type=Path, required=True, help="Tilt checkpoint (.pt)")
    defaults = RLConfig()
    rl.add_argument("--steps", type=int, default=defaults.steps)
    rl.add_argument("--lr", type=float, default=defaults.lr)
    rl.add_argument("--rank", type=int, default=defaults.rank)
    rl.add_argument("--screen-rows", type=int, default=defaults.screen_rows)
    rl.add_argument("--temperature", type=float, default=defaults.temperature)
    rl.add_argument("--anchor-weight", type=float, default=defaults.anchor_weight)
    rl.add_argument("--paralog-anchor-weight", type=float, default=defaults.paralog_anchor_weight)
    rl.add_argument("--axes", default=",".join(defaults.axes),
                    help="Comma-separated SLB reward axes to fit")
    rl.add_argument("--tier2-head", choices=("scalar_tilt", "rollout_sym", "rollout_rich"),
                    default=defaults.head)
    evaluation(rl)

    tilt = command("eval-tier2", "Score a fitted Tier 2 tilt without training")
    tilt.add_argument("--checkpoint", type=Path, required=True)
    tilt.add_argument("--tilt", type=Path, required=True)
    tilt.add_argument("--output", type=Path)
    evaluation(tilt)

    builder = command("build-evo-sidecar", "Write the additive Dollo evo sidecar shards")
    builder.add_argument("--out", type=Path)
    phys = command("build-phys-sidecar",
                   "Write the additive physical-interactome sidecar shards")
    phys.add_argument("--out", type=Path)
    full = command("build-full-sidecar",
                   "Write the full-data sidecar: phys sidecar, every remaining leak-free source, evo clades")
    full.add_argument("--out", type=Path)
    verify = command("verify-full-data",
                     "CPU audit: inventory, split-0 leakage, data sanity, and a training smoke test")
    verify.add_argument("--full-sidecar-dir", type=Path)
    verify.add_argument("--report", type=Path, help="Write the verification record as JSON")
    return parser


def main(argv: list[str] | None = None) -> None:
    p = _parser()
    args = p.parse_args(argv)
    if getattr(args, "bootstrap", 0) < 0:
        p.error("--bootstrap must be nonnegative")
    from .corpus import DATA_V2_DIR, EVO_SIDECAR_DIR, PHYS_SIDECAR_DIR, PureBioStore
    from .full import FULL_SIDECAR_DIR, build_full_sidecar
    from .rl import HEADS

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

    if args.command == "verify-full-data":
        from .verify import verify_full_data
        record = verify_full_data(args.full_sidecar_dir or FULL_SIDECAR_DIR,
                                  data_dir=args.store if args.store is not None else DATA_V2_DIR,
                                  report=args.report)
        print(f"verify-full-data | {record['status']} | {len(record['checks'])} checks")
        if record["status"] != "pass":
            sys.exit(1)
        return

    device = torch.device(args.device)
    sidecar = getattr(args, "sidecar_dir", None)
    full_data = bool(getattr(args, "full_data", False))
    if full_data:
        # One switch for every sidecar: the full sidecar is a phys-sidecar superset and
        # carries its Dollo-loss clades in evo/.
        args.phys_sidecar = args.allow_domain_rp = True
        phys = args.full_sidecar_dir or FULL_SIDECAR_DIR
        sidecar = sidecar if sidecar is not None else phys / "evo"
    else:
        phys = PHYS_SIDECAR_DIR if getattr(args, "phys_sidecar", False) else None
    if args.command != "pretrain" and args.checkpoint is not None:
        # A checkpoint fitted with a sidecar carries a larger clade/branch table; rebuild
        # the store with the same sidecar so its weights load, and verify the digest.
        saved_evidence = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["evidence"]
        if saved_evidence.get("evo_sidecar_sha256") and sidecar is None:
            sidecar = Path(saved_evidence["evo_sidecar_dir"])
        if saved_evidence.get("phys_sidecar_sha256") and phys is None:
            phys = Path(saved_evidence["phys_sidecar_dir"])
    store = PureBioStore.load(args.store if args.store is not None else DATA_V2_DIR, device="cpu",
                              sidecar_dir=sidecar, phys_dir=phys)
    if sidecar is not None and args.command != "pretrain" and args.checkpoint is not None:
        if store.sidecar_digest != saved_evidence.get("evo_sidecar_sha256"):
            p.error("The checkpoint's evo sidecar manifest changed; rebuild it or retrain")
    if phys is not None and args.command != "pretrain" and args.checkpoint is not None:
        if store.phys_sidecar_digest != saved_evidence.get("phys_sidecar_sha256"):
            p.error("The checkpoint's phys sidecar manifest changed; rebuild it or retrain")
    if args.command == "pretrain":
        effective = json.loads(args.config.read_text()) if args.config is not None else {}
        effective.update({f.name: getattr(args, f.name) for f in fields(PrincipiaV2Config)
                          if f.name != "size" and getattr(args, f.name, None) is not None})
        cfg = replace(CONFIGS[args.size], **effective)
        if cfg.phys_sidecar and not store.seconds_available:
            p.error("phys_sidecar is set in the config but the store was loaded without "
                    "the sidecar; pass --phys-sidecar")
        if cfg.full_data and not store.phenotypes_available:
            p.error("full_data is set in the config but the store was loaded without "
                    "the full-data sidecar; pass --full-data")
        _, meta = pretrain(store, cfg, device)
        print(f"{checkpoint_path(cfg)} | {meta['wall_seconds']:.3f}s | {meta['mfu_tflops']:.3f} TFLOP/s")
        return

    model, meta = load_checkpoint(args.checkpoint, store, device)
    if args.command == "eval-zero-sl":
        stem = "" if args.checkpoint.stem == "pretrain" else f"-{args.checkpoint.stem}"
        output = args.output or args.checkpoint.with_name(f"zero-sl{stem}-{args.track}-{args.split}.json")
        rec = evaluate_zero_sl(model, store, meta, split=args.split, track=args.track, boot=args.bootstrap, output=output)
    elif args.command == "rl-tier2":
        if args.output.suffix != ".pt":
            p.error("--output must name a .pt checkpoint")
        cfg = RLConfig(steps=args.steps, lr=args.lr, rank=args.rank, screen_rows=args.screen_rows,
                       temperature=args.temperature, anchor_weight=args.anchor_weight,
                       paralog_anchor_weight=args.paralog_anchor_weight,
                       axes=tuple(args.axes.split(",")), head=args.tier2_head)
        tilt, meta = train_rl(model, store, meta, cfg, exp_id=args.exp_id, output=args.output, track=args.track)
        output = args.output.with_name(f"{args.output.stem}-{args.track}-{args.split}.json")
        rec = evaluate_tilt(model, store, tilt, meta, split=args.split, track=args.track, boot=args.bootstrap, output=output)
    else:
        saved = torch.load(args.tilt, map_location=device, weights_only=True)
        evidence = saved["evidence"]
        if evidence["parent_exp_id"] != model.cfg.exp_id:
            p.error("Tilt parent experiment does not match the base checkpoint")
        rl_cfg = evidence["rl_config"]
        tilt = HEADS[rl_cfg["head"]](model.cfg.d_model, rl_cfg["rank"]).to(device).eval()
        tilt.load_state_dict(saved["tilt"])
        output = args.output or args.tilt.with_name(f"{args.tilt.stem}-{args.track}-{args.split}.json")
        rec = evaluate_tilt(model, store, tilt, evidence, split=args.split, track=args.track, boot=args.bootstrap, output=output)
    score = rec[args.split]["headline"]["sl_score"]
    print(f"{output} | {args.track}/{args.split} SL-Score {score:.6f}")


if __name__ == "__main__":
    main(sys.argv[1:])
