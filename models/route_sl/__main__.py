"""Run with python -m models.route_sl --split val --tracks main human xspecies xmech."""

import argparse
import hashlib
import json
from dataclasses import asdict
from functools import cache
from pathlib import Path

import polars as pl

from models._common import fmt_track_line
from sl.data import DATA_DIR, REPO_ROOT, SLB_DIR, load_split
from sl.eval import RESULT_SPLITS, evaluate_df

from .model import CHANNELS, DEFAULT_KD, Law, Perturbation, prepare
from .reference import manifest


@cache
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance(population, coverage, split, options):
    sl = REPO_ROOT / "src/sl"
    code = [*Path(__file__).parent.glob("*.py"), sl / "eval.py", sl / "data.py"]
    code.append(REPO_ROOT / "models/_common.py")
    features = manifest(coverage, Law(**options))
    # Human and target validation tracks are views of the same physical file.
    physical = "val" if split.endswith("_target_val") else split.removeprefix("human_")
    split_file = SLB_DIR / f"pairs_{physical}.parquet"
    cols = ["row_id", "species", "gene_a", "gene_b", "context", "mechanism"]
    h = hashlib.sha256()
    for block in population.select(cols).iter_slices():
        h.update(block.write_ndjson().encode())
    return {
        "code_sha256": {str(p.relative_to(REPO_ROOT)): digest(p) for p in sorted(code)},
        "data_sha256": {p: digest(DATA_DIR / p) for p in features},
        "split_sha256": {split_file.name: digest(split_file)},
        "input_columns": cols,
        "input_sha256": h.hexdigest(),
        "population_note": "RESULT_SPLITS fingerprint excludes mechanism, expression and fitness.",
    }


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    add = parser.add_argument
    add("--split", choices=RESULT_SPLITS, default="val")
    add("--tracks", nargs="+", default=list(RESULT_SPLITS["val"]))
    switches = asdict(Law())
    for key in switches:
        add("--no-" + key, dest=key, action="store_false")
    add("--no-ppi", action="store_true", help="Disable all physical channels")
    add("--kd-fraction", type=float, default=DEFAULT_KD.u_a, help="Synthesis left")
    add("--kd-hours", type=float, default=DEFAULT_KD.hours, help="Exposure in hours")
    add("--save-preds-dir", type=Path)
    args = parser.parse_args()
    splits = RESULT_SPLITS[args.split]
    tracks = ",".join(args.tracks).split(",")
    if not set(tracks) <= splits.keys() or len(set(tracks)) != len(tracks):
        parser.error("Expected distinct tracks from " + ", ".join(splits))
    options = {k: vars(args)[k] for k in switches}
    if args.no_ppi:
        options.update(dict.fromkeys(CHANNELS, False))
    try:
        kd = Perturbation(args.kd_fraction, args.kd_fraction, args.kd_hours)
    except ValueError as error:
        parser.error(str(error))
    duration = None if kd.hours == float("inf") else kd.hours
    config = dict(options, version="6", kd_fraction=kd.u_a, kd_hours=duration)
    print("RouteSL", json.dumps(config))
    for track in tracks:
        name = splits[track]
        population = load_split(name)
        coverage = {}
        routes = prepare(population, diagnostics=coverage, **options)
        values = routes.benchmark(population["mechanism"], kd)
        preds = population.select("row_id").with_columns(pl.Series("pred", values))
        for sp, counts in coverage.items():
            subset = values[(population["species"] == sp).to_numpy()]
            counts["zero_rate"] = float((subset == 0).mean())
        print(track, json.dumps(coverage))
        result = evaluate_df(population, preds, split_name=name)
        fingerprint = result["population_sha256"]
        print(fmt_track_line(track, result), fingerprint, flush=True)
        if args.save_preds_dir:
            meta = provenance(population, coverage, name, options)
            meta.update(config, split=name, track=track, coverage=coverage)
            meta["population_sha256"] = fingerprint
            payload = json.dumps(meta, sort_keys=True)
            tag = hashlib.sha256(payload.encode()).hexdigest()[:16]
            filename = f"route_sl_{track}_{args.split}_{tag}.parquet"
            path = args.save_preds_dir / filename
            preds.write_parquet(path, metadata={"route_sl": payload}, mkdir=True)


if __name__ == "__main__":
    main()
