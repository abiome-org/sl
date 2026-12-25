"""CLI for building, evaluating, and inspecting the Synthetic Lethality Benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import polars as pl

from sl.data import (
    DATA_DIR,
    SLB_DIR,
    SLB_VERSION,
    build_benchmark,
    load_families,
    load_split,
)
from sl.eval import (
    HEADLINE_TRACKS,
    RESULT_SPLITS,
    _fmt_num,
    compare,
    evaluate,
    format_leaderboard,
    leaderboard_rows,
    sanitize_json,
    save_result,
)

GIANT_ORTHOGROUP_GENES = 150


def _audit() -> None:
    """Read-only verification of buffering ratios, active axes, and orthogroup split boundaries."""
    print(f"SLB v{SLB_VERSION} audit (read-only)\n")

    pairs = pl.concat([
        load_split(sp).select(["species", "source", "mechanism", "context", "gi_class"])
        for sp in ("train", "val", "test")
    ])
    per_src = (
        pairs.group_by(["species", "source"])
        .agg([
            (pl.col("gi_class") == 1).sum().alias("sl"),
            (pl.col("gi_class") == -1).sum().alias("buf"),
        ])
        .with_columns(pl.when(pl.col("sl") > 0).then(pl.col("buf") / pl.col("sl")).otherwise(None).alias("ratio"))
        .sort("ratio", descending=True, nulls_last=True)
    )
    print("== Buffering per source (all splits) ==")
    print("| Species | Source | SL | Buf | Buf/SL |")
    print("|---|---|---:|---:|---:|")
    for r in per_src.head(10).iter_rows(named=True):
        ratio = "n/a" if r["ratio"] is None else f"{r['ratio']:.2f}x"
        print(f"| {r['species']} | `{r['source']}` | {r['sl']:,} | {r['buf']:,} | {ratio} |")
    worst = per_src["ratio"].max()
    print(
        f"\nWorst Buf/SL ratio {worst:.2f}x | total SL {int(per_src['sl'].sum()):,} "
        f"| total Buf {int(per_src['buf'].sum()):,}"
    )

    zero_sl = (
        pairs.group_by(["species", "source", "mechanism"])
        .agg([
            (pl.col("gi_class") == 1).sum().alias("sl"),
            (pl.col("gi_class") == -1).sum().alias("buf"),
        ])
        .filter((pl.col("sl") == 0) & (pl.col("buf") > 0))
    )
    print(f"\nScreens with 0 SL but >0 buffering: {zero_sl.height}")
    for r in zero_sl.iter_rows(named=True):
        print(f"| {r['species']} | `{r['source']}` | {r['mechanism']} | Buf {r['buf']:,} |")

    print("\n== Active axes per track (saved results; n/a = file saved before v1.1) ==")
    for trk in HEADLINE_TRACKS:
        rows = leaderboard_rows(trk, split="test")
        if not rows:
            continue
        counts: dict[str, int] = {}
        for _, metrics in rows:
            key = metrics.get("n_active_axes") or "n/a"
            counts[key] = counts.get(key, 0) + 1
        detail = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
        print(f"{trk:9s} {len(rows):3d} models | {detail}")

    fam = load_families()
    fam_sha = hashlib.sha256((SLB_DIR / "families.parquet").read_bytes()).hexdigest()
    print(
        f"\nfamilies.parquet sha256 {fam_sha} | {len(fam):,} genes | "
        f"{fam['orthogroup'].n_unique():,} orthogroups"
    )
    giant = (
        fam.group_by("orthogroup")
        .agg([
            pl.len().alias("genes"),
            pl.col("split").n_unique().alias("n_splits"),
            pl.col("split").first().alias("split"),
        ])
        .filter(pl.col("genes") > GIANT_ORTHOGROUP_GENES)
        .sort("genes", descending=True)
    )
    giant_ogs = set(giant["orthogroup"].to_list())
    tr = load_split("train")
    giant_rows = int(
        tr.select(((pl.col("og_a").is_in(giant_ogs)) | (pl.col("og_b").is_in(giant_ogs))).sum()).item()
    )
    n_genes = len(fam)
    print(f"\n== Superfamilies (orthogroup > {GIANT_ORTHOGROUP_GENES} genes) ==")
    print("| Orthogroup | Genes | Distinct splits | Split |")
    print("|---|---:|---:|---|")
    for r in giant.iter_rows(named=True):
        print(f"| `{r['orthogroup']}` | {r['genes']:,} | {r['n_splits']} | {r['split']} |")
    print(
        f"\n{len(giant)} pinned superfamilies | {int(giant['genes'].sum()):,} genes "
        f"({100 * giant['genes'].sum() / n_genes:.2f}% of {n_genes:,}) "
        f"| {giant_rows:,} train pairs ({100 * giant_rows / len(tr):.2f}% of {len(tr):,})"
    )

    pd_path = DATA_DIR / "features" / "paralog_diamond.parquet"
    if pd_path.exists():
        fam_h = fam.filter(pl.col("species") == "human").select(["species", "gene", "split"])
        edges = (
            pl.read_parquet(pd_path, columns=["species", "gene_a", "gene_b", "pident", "cov_a", "cov_b", "ident_global"])
            .filter(pl.col("species") == "human")
            .join(fam_h.rename({"gene": "gene_a", "split": "split_a"}), on=["species", "gene_a"], how="inner")
            .join(fam_h.rename({"gene": "gene_b", "split": "split_b"}), on=["species", "gene_b"], how="inner")
            .with_columns(pl.min_horizontal("cov_a", "cov_b").alias("min_cov"))
        )
        crossing = edges.filter(
            (pl.col("split_a") != pl.col("split_b")) & pl.col("split_a").is_in(["train", "test"]) & pl.col("split_b").is_in(["train", "test"])
        )
        rules = {
            "pident >= 0.50": pl.col("pident") >= 0.50,
            "pident >= 0.50 & min cov >= 0.50": (pl.col("pident") >= 0.50) & (pl.col("min_cov") >= 0.50),
            "ident_global >= 0.30 & min cov >= 0.50": (pl.col("ident_global") >= 0.30) & (pl.col("min_cov") >= 0.50),
            "ident_global >= 0.50": pl.col("ident_global") >= 0.50,
        }
        print("\n== paralog_diamond human edges between train and test genes ==")
        print(f"{crossing.height:,} diamond edge rows connect one train and one test gene\n")
        print("| Rule | Edges | Test genes |")
        print("|---|---:|---:|")
        for label, cond in rules.items():
            sub = crossing.filter(cond)
            n_genes_test = sub.select(
                pl.when(pl.col("split_a") == "test").then(pl.col("gene_a")).otherwise(pl.col("gene_b")).alias("g")
            ).n_unique()
            print(f"| {label} | {sub.height:,} | {n_genes_test:,} |")

    pe_path = DATA_DIR / "features" / "paralog_ensembl.parquet"
    if pe_path.exists():
        fam_h = fam.filter(pl.col("species") == "human").select(["species", "gene", "split"])
        pe_edges = (
            pl.read_parquet(pe_path, columns=["species", "gene_a", "gene_b", "identity_a", "identity_b"])
            .filter(pl.col("species") == "human")
            .join(fam_h.rename({"gene": "gene_a", "split": "split_a"}), on=["species", "gene_a"], how="inner")
            .join(fam_h.rename({"gene": "gene_b", "split": "split_b"}), on=["species", "gene_b"], how="inner")
            .with_columns(pl.min_horizontal("identity_a", "identity_b").alias("min_id"))
        )
        pe_cross = pe_edges.filter(
            (pl.col("split_a") != pl.col("split_b"))
            & pl.col("split_a").is_in(["train", "test"])
            & pl.col("split_b").is_in(["train", "test"])
            & (pl.col("min_id") >= 0.30)
        )
        print(f"\n== paralog_ensembl human edges (min_id >= 0.30) between train and test: {pe_cross.height:,} ==")


def main() -> None:
    p = argparse.ArgumentParser(prog="slb", description="Synthetic Lethality Benchmark & RL Environments")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build orthogroup-disjoint main, cross-species, and cross-mechanism splits")
    pb.add_argument("--force", action="store_true")

    pe = sub.add_parser("eval", help="Evaluate a predictions parquet")
    pe.add_argument("preds", help="Parquet with columns row_id, pred (higher = more lethal)")
    tracks = {s: t for per_split in RESULT_SPLITS.values() for t, s in per_split.items()}
    pe.add_argument("--split", default="val", choices=tracks)
    pe.add_argument("--name", help="Save a named result in results/val/ for validation or results/ for test")
    pe.add_argument("--family", default="literature")
    pe.add_argument("--year", default="")
    pe.add_argument("--paper", default="")
    pe.add_argument("--notes", default="")
    pe.add_argument("--boot", type=int, default=0)

    pc = sub.add_parser("compare", help="Paired differences for two fixed prediction sets")
    pc.add_argument("--candidate", required=True, nargs="+", help="Candidate Parquet")
    pc.add_argument("--reference", required=True, nargs="+", help="Reference Parquet")
    pc.add_argument("--split", default="val", choices=[s for group in RESULT_SPLITS.values() for s in group.values()])
    pc.add_argument("--boot", type=int, default=1000)
    pc.add_argument("--distinct-groups", action="store_true",
                    help="Sensitivity analysis counting each orthogroup once per pair or swap")

    plb = sub.add_parser("leaderboard", help="Print Markdown leaderboard")
    plb.add_argument("--split", default="test", choices=RESULT_SPLITS)
    plb.add_argument(
        "--track",
        default="main",
        choices=list(HEADLINE_TRACKS),
    )

    sub.add_parser("audit", help="Read-only check of buffering ratios, active axes, and orthogroup split boundaries")

    sub.add_parser("env-check", help="Benchmark RL environment speed & sanity")

    args = p.parse_args()
    if args.cmd == "build":
        t0 = time.perf_counter()
        counts = build_benchmark(force=args.force)
        dt = time.perf_counter() - t0
        print(f"Built benchmark splits in {dt:.1f}s:")
        for k, v in counts.items():
            print(f"  {k:28s}: {v:>10,d}")
    elif args.cmd == "eval":
        t0 = time.perf_counter()
        preds = pl.read_parquet(args.preds)
        res = evaluate(preds, split=args.split, boot=args.boot)
        dt = time.perf_counter() - t0
        hl = res["headline"]
        print(f"Evaluated in {dt*1000:.0f} ms | split={args.split} | screens={res['n_screens']}")
        print(
            f"  HEADLINE  SL-Score={_fmt_num(hl['sl_score'], '.4f')}  Pathway={_fmt_num(hl['pathway'], '.4f')}  "
            f"Polarity={_fmt_num(hl['polarity'], '.4f')}  Context={_fmt_num(hl['context'], '.4f')}  "
            f"Paralog={_fmt_num(hl['paralog'], '.4f')}  RawAUROC={_fmt_num(hl['auroc'], '.4f')}"
        )
        if "sl_score_ci95" in hl or "auroc_ci95" in hl:
            ci_parts = []
            if "sl_score_ci95" in hl:
                lo, hi = hl["sl_score_ci95"]
                ci_parts.append(f"SL-Score=[{_fmt_num(lo, '.4f')}, {_fmt_num(hi, '.4f')}]")
            if "auroc_ci95" in hl:
                lo, hi = hl["auroc_ci95"]
                ci_parts.append(f"RawAUROC=[{_fmt_num(lo, '.4f')}, {_fmt_num(hi, '.4f')}]")
            print(f"  95% CI    {'  '.join(ci_parts)}")
        for sp, d in res["species"].items():
            print(
                f"  {sp:8s}  SL-Score={_fmt_num(d['sl_score'], '.4f')}  Pathway={_fmt_num(d['pathway'], '.4f')}  "
                f"Polarity={_fmt_num(d['polarity'], '.4f')}  Context={_fmt_num(d['context'], '.4f')}  "
                f"Paralog={_fmt_num(d['paralog'], '.4f')}  (studies={d['n_studies']}, pos={d['pos']:,d})"
            )
        if args.name:
            out = save_result(
                args.name,
                res,
                family=args.family,
                year=args.year,
                paper=args.paper,
                notes=args.notes,
                track=tracks[args.split],
            )
            print(f"Saved -> {out}")
    elif args.cmd == "compare":
        result = compare([pl.read_parquet(f) for f in args.candidate], [pl.read_parquet(f) for f in args.reference],
                         split=args.split, boot=args.boot, distinct_groups=args.distinct_groups)
        print(json.dumps(sanitize_json(result), indent=2, allow_nan=False))
    elif args.cmd == "leaderboard":
        print(format_leaderboard(args.track, split=args.split))
    elif args.cmd == "audit":
        _audit()
    elif args.cmd == "env-check":
        from sl.env import ActiveDiscoveryEnv, LatentEpistasisEnv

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
        print(
            f"LatentEpistasisEnv: {env.num_pools:,d} pools | {eps:,.0f} episodes/s | "
            f"random={json.dumps(sanitize_json(info), allow_nan=False)}"
        )

        aenv = ActiveDiscoveryEnv(split="train", species="human", pool_size=64, budget=10, seed=0)
        obs = aenv.reset()
        tot_r = 0.0
        for j in range(10):
            obs, r, _, ainfo = aenv.step(("assay", j))
            tot_r += r
        print(f"ActiveDiscoveryEnv: query={obs['query_gene']} | 10-step random reward={tot_r:.2f} | {ainfo}")


if __name__ == "__main__":
    main()
