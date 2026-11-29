"""Minimal CLI for SLB 1."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl

from sl.ancestry import build_loao_splits
from sl.data import build_benchmark
from sl.env import ActiveDiscoveryEnv, LatentEpistasisEnv
from sl.eval import evaluate, format_leaderboard, save_result


def main() -> None:
    p = argparse.ArgumentParser(prog="slb", description="SLB 1: Strict CV3 Synthetic Lethality Benchmark & RL Env")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build SLB 1 CV3, cross-species, and LOAO benchmark splits")
    pb.add_argument("--force", action="store_true")

    pe = sub.add_parser("eval", help="Evaluate a predictions parquet")
    pe.add_argument("preds", help="Parquet with columns row_id, pred (higher = more lethal)")
    pe.add_argument("--split", default="test", choices=["val", "test", "xspecies_test"])
    pe.add_argument("--name", default=None, help="If set, save result to results/<name>_<track>.json")
    pe.add_argument("--family", default="literature")
    pe.add_argument("--year", default="")
    pe.add_argument("--paper", default="")
    pe.add_argument("--notes", default="")
    pe.add_argument("--boot", type=int, default=0)

    plb = sub.add_parser("leaderboard", help="Print Markdown leaderboard")
    plb.add_argument("--track", default="cv3", choices=["cv3", "human", "xspecies", "loao"])

    sub.add_parser("env-check", help="Benchmark RL environment speed & sanity")

    args = p.parse_args()
    if args.cmd == "build":
        t0 = time.perf_counter()
        counts = build_benchmark(force=args.force)
        counts.update(build_loao_splits(force=args.force))
        dt = time.perf_counter() - t0
        print(f"Built SLB 1 in {dt:.1f}s:")
        for k, v in counts.items():
            print(f"  {k:24s}: {v:>10,d}")
    elif args.cmd == "eval":
        t0 = time.perf_counter()
        preds = pl.read_parquet(args.preds)
        res = evaluate(preds, split=args.split, boot=args.boot)
        dt = time.perf_counter() - t0
        hl = res["headline"]
        print(f"Evaluated in {dt*1000:.0f} ms | split={args.split} | screens={res['n_screens']}")
        print(
            f"  HEADLINE  AUROC={hl['auroc']:.4f}  MF-AUROC={hl['mf_auroc']:.4f}  "
            f"NonPara={hl['nonpara_auroc']:.4f}  Lift@1%={hl['lift_1pct']:.2f}x  "
            f"Spearman={hl['spearman']:.4f}"
        )
        for sp, d in res["species"].items():
            print(
                f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF-AUROC={d['mf_auroc']:.4f}  "
                f"NonPara={d['nonpara_auroc']:.4f}  Lift@1%={d['lift_1pct']:.2f}x  "
                f"Spearman={d['spearman']:.4f}  (pos={d['pos']:,d}, screens={d['n_screens']})"
            )
        if args.name:
            track = "xspecies" if args.split == "xspecies_test" else "cv3"
            out = save_result(
                args.name,
                res,
                family=args.family,
                year=args.year,
                paper=args.paper,
                notes=args.notes,
                track=track,
            )
            print(f"Saved -> {out}")
    elif args.cmd == "leaderboard":
        print(format_leaderboard(args.track))
    elif args.cmd == "env-check":
        env = LatentEpistasisEnv(split="train", pool_size=64, seed=0)
        rng = np.random.default_rng(0)
        t0 = time.perf_counter()
        n_batches = 25
        for _ in range(n_batches):
            batch = env.reset(batch_size=64)
            scores = [rng.standard_normal(len(ep.candidates)) for ep in batch]
            _, _, _, info = env.step(scores)
        dt = time.perf_counter() - t0
        eps = n_batches * 64 / dt
        print(f"LatentEpistasisEnv: {env.num_pools:,d} pools | {eps:,.0f} episodes/s | random={json.dumps(info)}")

        aenv = ActiveDiscoveryEnv(split="train", species="human", pool_size=64, budget=10, seed=0)
        obs = aenv.reset()
        tot_r = 0.0
        for j in range(10):
            obs, r, done, ainfo = aenv.step(("assay", j))
            tot_r += r
        print(f"ActiveDiscoveryEnv: query={obs['query_gene']} | 10-step random reward={tot_r:.2f} | {ainfo}")


if __name__ == "__main__":
    main()
