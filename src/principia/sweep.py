"""Fast comparative small-run architecture sweep harness for Principia on --split val."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from models._common import fmt_track_line
from principia.corpus import MonomodalCorpus
from principia.finetune import calibrate_dos_head, finetune_stage2, predict_df
from principia.model import PrincipiaConfig, PrincipiaModel
from principia.pretrain import pretrain_stage1
from sl.data import load_split, orthogroup_kfold_splits
from sl.eval import RESULT_SPLITS, evaluate_df


def _predict_sweep_exact(
    model: PrincipiaModel,
    corpus: MonomodalCorpus,
    val_df: pl.DataFrame,
    *,
    batch_size: int = 256,
    use_dos: bool = False,
    return_all_passes: bool = False,
    use_cliff_sampling: bool = True,
    use_ortholog_bgs: bool = True,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Score all human rows (for exact Context common-set ranking) + all resolved nonhuman rows (gi_class >= -1).

    Unresolved nonhuman rows (gi_class == -2) are ignored by evaluate_df; skipping them cuts val sweep time in half
    with bit-identical SLB v1.2 scores. Official submission entrypoint models/principia/train.py always scores 100% of rows.
    """
    n = len(val_df)
    if "gi_class" in val_df.columns:
        mask = ((val_df["species"] == "human") | (val_df["gi_class"] >= -1)).to_numpy()
    else:
        mask = np.ones(n, dtype=bool)
    if mask.all():
        return predict_df(
            model, corpus, val_df, batch_size=batch_size, use_dos=use_dos,
            return_all_passes=return_all_passes, use_cliff_sampling=use_cliff_sampling,
            use_ortholog_bgs=use_ortholog_bgs, device=device,
        )
    idx = np.flatnonzero(mask)
    sub_out = predict_df(
        model, corpus, val_df[idx.tolist()], batch_size=batch_size, use_dos=use_dos,
        return_all_passes=return_all_passes, use_cliff_sampling=use_cliff_sampling,
        use_ortholog_bgs=use_ortholog_bgs, device=device,
    )
    scores = np.zeros(n, dtype=np.float64)
    scores[idx] = sub_out["scores"]
    exits = np.full(n, model.cfg.max_passes, dtype=np.int32)
    exits[idx] = sub_out["exits"]
    out: dict[str, np.ndarray] = {"scores": scores, "exits": exits}
    if "all_scores" in sub_out:
        all_sc = np.zeros((n, sub_out["all_scores"].shape[1]), dtype=np.float32)
        all_sc[idx] = sub_out["all_scores"]
        out["all_scores"] = all_sc
    return out


def _eval_slice(df: pl.DataFrame, scores: np.ndarray, split_name: str) -> dict[str, object]:
    pred_df = pl.DataFrame({"row_id": df["row_id"], "pred": scores.astype(np.float64)})
    return evaluate_df(df, pred_df, split_name=split_name)


def _compact_summary(res: dict[str, object]) -> dict[str, object]:
    hl = res.get("headline", {})
    out = {
        "sl_score": hl.get("sl_score"),
        "pathway": hl.get("pathway"),
        "polarity": hl.get("polarity"),
        "context": hl.get("context"),
        "paralog": hl.get("paralog"),
        "lift_1pct": hl.get("lift_1pct"),
    }
    by_sp = res.get("species", {})
    if by_sp:
        out["by_species"] = {
            sp: {
                "sl_score": v.get("sl_score"),
                "pathway": v.get("pathway"),
                "polarity": v.get("polarity"),
                "context": v.get("context"),
                "paralog": v.get("paralog"),
            }
            for sp, v in by_sp.items()
        }
    return out


def print_comparison_table(out_dir: Path) -> None:
    files = sorted(out_dir.glob("*.json"))
    if not files:
        print(f"No sweep JSONs found in {out_dir}")
        return
    hdr = f"{'Variant':24s} {'Params':>6s} {'Main':>6s} {'Human':>6s} {'Xsp':>6s} {'Xmech':>6s} {'Spom':>6s} {'Depth(main)':>20s} {'DOS':>11s}"
    print(hdr)
    print("-" * len(hdr))
    for fp in files:
        d = json.loads(fp.read_text())
        name = str(d.get("name", fp.stem))[:24]
        p_m = d.get("params", {}).get("total", 0) / 1e6
        tr = d.get("tracks", {})
        main_s = tr.get("main", {}).get("full", {}).get("sl_score")
        hum_s = tr.get("main", {}).get("human", {}).get("sl_score")
        xsp_s = tr.get("xspecies", {}).get("full", {}).get("sl_score")
        xm_s = tr.get("xmech", {}).get("full", {}).get("sl_score")
        spom_s = tr.get("main", {}).get("full", {}).get("by_species", {}).get("spom", {}).get("sl_score")
        bp = tr.get("main", {}).get("by_pass", {})
        depth_str = "->".join(f"{bp[k]['sl_score']:.3f}" for k in bp if bp[k].get("sl_score") is not None) if bp else "-"
        dos_info = tr.get("main", {}).get("dos")
        dos_str = (
            f"{dos_info['result']['sl_score']:.3f}@{dos_info['val_mean_exit']:.1f}"
            if dos_info and dos_info.get("result", {}).get("sl_score") is not None
            else "-"
        )
        def _fmt(v: object) -> str:
            return f"{v:.3f}" if isinstance(v, (int, float)) else "  -  "

        print(
            f"{name:24s} {p_m:5.1f}M {_fmt(main_s):>6s} {_fmt(hum_s):>6s} {_fmt(xsp_s):>6s} "
            f"{_fmt(xm_s):>6s} {_fmt(spom_s):>6s} {depth_str:>20s} {dos_str:>11s}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Run one compact Principia architecture sweep variant on --split val.")
    p.add_argument("--name", default="")
    p.add_argument("--compare", action="store_true", help="Print comparison table of completed sweep JSONs and exit.")
    p.add_argument("--tracks", default="main,xspecies,xmech")
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-core-layers", type=int, default=2)
    p.add_argument("--max-passes", type=int, default=4)
    p.add_argument("--pretrain-steps", type=int, default=2000)
    p.add_argument("--pretrain-ckpt", type=Path, default=None)
    p.add_argument("--ft-steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-s1", type=float, default=3e-4)
    p.add_argument("--lr-s2", type=float, default=2.0e-4)
    p.add_argument("--tether-weight", type=float, default=0.08)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--stage1-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-jffn", action="store_true")
    p.add_argument("--stochastic-jffn", action="store_true")
    p.add_argument("--no-attnres", action="store_true")
    p.add_argument("--rld-clip", type=float, default=2.0)
    p.add_argument("--no-sigreg", action="store_true")
    p.add_argument("--no-cliff-sampling", action="store_true")
    p.add_argument("--no-orth-bgs", action="store_true")
    p.add_argument("--no-cycle-oe", action="store_true")
    p.add_argument("--calibrate-dos", action="store_true")
    p.add_argument("--dos-lambda", type=float, default=0.005)
    p.add_argument("--out-dir", type=Path, default=Path("runs/principia/sweeps"))
    args = p.parse_args()
    if args.compare:
        print_comparison_table(args.out_dir)
        return
    if not args.name:
        p.error("--name is required unless --compare is set")

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracks = [t.strip().lower() for t in args.tracks.split(",") if t.strip()]

    cfg = PrincipiaConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_core_layers=args.n_core_layers,
        max_passes=args.max_passes,
        jepa_z_dim=args.d_model // 2,
        use_jffn=not args.no_jffn,
        stochastic_jffn=args.stochastic_jffn,
        use_attnres=not args.no_attnres,
        rld_clip=args.rld_clip,
        dropout=args.dropout,
    )
    corpus = MonomodalCorpus()
    run_dir = args.out_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1 pretraining (optional or loaded from shared checkpoint)
    s1_model: PrincipiaModel | None = None
    s1_history: list[dict[str, float]] = []
    if args.pretrain_ckpt and args.pretrain_ckpt.exists():
        print(f"Loading Stage 1 checkpoint from {args.pretrain_ckpt}", flush=True)
        blob = torch.load(args.pretrain_ckpt, map_location=device, weights_only=False)
        s1_model = PrincipiaModel(cfg).to(device)
        s1_model.load_pretrained_trunk(blob["model"])
    elif args.pretrain_steps > 0:
        print(f"=== [{args.name}] Stage 1 pretraining ({args.pretrain_steps} steps, d={cfg.d_model}, K={cfg.max_passes}) ===", flush=True)
        s1_model, s1_history = pretrain_stage1(
            corpus,
            cfg,
            steps=args.pretrain_steps,
            batch_size=args.batch_size,
            lr=args.lr_s1,
            seed=args.seed,
            use_jepa=cfg.use_jffn,
            use_sigreg=not args.no_sigreg,
            use_cliff_sampling=not args.no_cliff_sampling,
            out_dir=run_dir,
            device=device,
        )

    out_json = args.out_dir / f"{args.name}.json"
    if out_json.exists():
        report = json.loads(out_json.read_text())
        if s1_history:
            report["stage1_tail"] = s1_history[-1]
    else:
        report: dict[str, object] = {
            "name": args.name,
            "cfg": asdict(cfg),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "params": PrincipiaModel(cfg).count_inference_params(),
            "stage1_tail": s1_history[-1] if s1_history else None,
            "tracks": {},
        }

    if args.stage1_only:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 1)
        out_json.write_text(json.dumps(report, indent=2))
        print(f"\nStage 1 complete; saved {out_json} ({report['elapsed_s']}s)", flush=True)
        return

    use_cliff = not args.no_cliff_sampling
    use_orth = not args.no_orth_bgs

    for track in tracks:
        print(f"\n=== [{args.name}] Stage 2 track={track} ({args.ft_steps} steps) ===", flush=True)
        tr_key = "train" if track == "main" else f"{track}_train"
        val_key = RESULT_SPLITS["val"][track]
        train_df = load_split(tr_key)
        val_df = load_split(val_key)

        dos_info = None
        if args.calibrate_dos and cfg.max_passes > 1:
            # Hold out 1 orthogroup fold strictly for OOF DOS calibration, train core on remaining 4 folds
            folds = orthogroup_kfold_splits(train_df, k=5, seed=args.seed)
            fit_df, oof_df = folds[0]
        else:
            fit_df, oof_df = train_df, None

        model = finetune_stage2(
            corpus,
            fit_df,
            cfg,
            init_model=s1_model,
            steps=args.ft_steps,
            batch_size=args.batch_size,
            lr=args.lr_s2,
            seed=args.seed,
            use_cliff_sampling=use_cliff,
            use_ortholog_bgs=use_orth,
            tether_weight=args.tether_weight if args.pretrain_steps > 0 or args.pretrain_ckpt else 0.0,
            use_cycle_oe=not args.no_cycle_oe,
            device=device,
        )

        # Evaluate all passes on val_df to see exact depth scaling k = 1..K
        preds = _predict_sweep_exact(
            model,
            corpus,
            val_df,
            batch_size=256,
            return_all_passes=True,
            use_cliff_sampling=use_cliff,
            use_ortholog_bgs=use_orth,
            device=device,
        )
        res_full = _eval_slice(val_df, preds["scores"], val_key)
        print("  " + fmt_track_line(f"{args.name}:{track}(K={cfg.max_passes})", res_full), flush=True)

        # Per-pass depth progression on representative passes
        all_sc = preds["all_scores"]  # (N, K)
        check_ks = sorted({1, min(2, cfg.max_passes), min(4, cfg.max_passes), cfg.max_passes})
        by_pass = {}
        for k in check_ks:
            rk = _eval_slice(val_df, all_sc[:, k - 1], val_key)["headline"]
            by_pass[f"k{k}"] = {
                "sl_score": rk.get("sl_score"),
                "pathway": rk.get("pathway"),
                "polarity": rk.get("polarity"),
                "context": rk.get("context"),
                "paralog": rk.get("paralog"),
            }
        print(
            "  depth curve: "
            + "  ".join(
                f"k={k}:{by_pass[f'k{k}']['sl_score']:.3f}"
                for k in check_ks
                if by_pass[f"k{k}"]["sl_score"] is not None
            ),
            flush=True,
        )
        # Also evaluate trajectory-averaged readout across all K passes (zero extra GPU cost!)
        avg_sc = all_sc.mean(axis=1)
        res_avg = _eval_slice(val_df, avg_sc, val_key)
        print("  " + fmt_track_line(f"{args.name}:{track}(avg1..{cfg.max_passes})", res_avg), flush=True)

        track_entry: dict[str, object] = {
            "full": _compact_summary(res_full),
            "pass_avg": _compact_summary(res_avg),
            "by_pass": by_pass,
        }

        # On main, extract human_val slice directly from already-computed val_df predictions (zero duplicate inference!)
        if track == "main":
            h_df = load_split("human_val")
            h_mask = (val_df["species"] == "human").to_numpy()
            if int(h_mask.sum()) == len(h_df) and (val_df.filter(pl.col("species") == "human")["row_id"] == h_df["row_id"]).all():
                h_scores = preds["scores"][h_mask]
                h_all = preds["all_scores"][h_mask]
            else:
                h_preds = predict_df(
                    model, corpus, h_df, batch_size=256, return_all_passes=True,
                    use_cliff_sampling=use_cliff, use_ortholog_bgs=use_orth, device=device,
                )
                h_scores, h_all = h_preds["scores"], h_preds["all_scores"]
            res_h = _eval_slice(h_df, h_scores, "human_val")
            print("  " + fmt_track_line(f"{args.name}:human", res_h), flush=True)
            track_entry["human"] = _compact_summary(res_h)
            track_entry["human_by_pass"] = {
                f"k{k}": _eval_slice(h_df, h_all[:, k - 1], "human_val")["headline"]["sl_score"]
                for k in check_ks
            }

        # Optional DOS calibration and dynamic-exit evaluation
        if oof_df is not None and args.calibrate_dos and cfg.max_passes > 1:
            dos_info = calibrate_dos_head(
                model,
                corpus,
                oof_df,
                lam=args.dos_lambda,
                seed=args.seed,
                use_cliff_sampling=use_cliff,
                use_ortholog_bgs=use_orth,
                device=device,
            )
            dyn = _predict_sweep_exact(
                model,
                corpus,
                val_df,
                batch_size=256,
                use_dos=True,
                use_cliff_sampling=use_cliff,
                use_ortholog_bgs=use_orth,
                device=device,
            )
            res_dos = _eval_slice(val_df, dyn["scores"], val_key)
            mean_k = float(dyn["exits"].mean())
            print(
                f"  [DOS lam={args.dos_lambda}] mean_k={mean_k:.2f}/{cfg.max_passes} "
                + fmt_track_line(f"{args.name}:{track}(DOS)", res_dos),
                flush=True,
            )
            track_entry["dos"] = {
                "calibration": dos_info,
                "val_mean_exit": mean_k,
                "result": _compact_summary(res_dos),
            }

        report["tracks"][track] = track_entry
        torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, run_dir / f"stage2_{track}.pt")
        out_json.write_text(json.dumps(report, indent=2))

    report["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved sweep summary to {out_json} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
