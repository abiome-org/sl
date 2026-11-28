"""Build and load SLB 1 strict CV3 datasets."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SLB_DATA_DIR", REPO_ROOT / "data"))
SLB_DIR = DATA_DIR / "slb1"

HEADLINE_SPECIES = ("human", "scer", "spom")
ALL_SPECIES = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")


def ensure_data_links() -> None:
    """Ensure local data directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SLB_DIR.mkdir(parents=True, exist_ok=True)


def _family_split(species: str, family: str, giant: set[tuple[str, str]]) -> str:
    if (species, family) in giant:
        return "train"
    digest = hashlib.blake2b(f"slb1|{species}|{family}".encode(), digest_size=8).hexdigest()
    bucket = int(digest, 16) % 100
    if bucket < 55:
        return "train"
    if bucket < 75:
        return "val"
    return "test"


def _build_single_fitness() -> pl.DataFrame:
    """Single-gene fitness per (species, gene) for fitness-matched evaluation and controls."""
    rows: list[pl.DataFrame] = []
    outcomes = DATA_DIR / "outcomes"

    # Human: mean Chronos gene effect across DepMap cell lines (more negative = more essential)
    dm_dir = outcomes / "depmap_26q1"
    if not dm_dir.exists():
        dm_dir = outcomes / "depmap_24q4"
    if dm_dir.exists():
        v = pl.read_parquet(dm_dir / "var.parquet")
        X = np.load(dm_dir / "X.npy", mmap_mode="r")
        fit = np.nanmean(X, axis=0).astype(np.float32)
        rows.append(
            pl.DataFrame({"species": "human", "gene": v["gene"].to_list(), "fitness": fit})
            .group_by(["species", "gene"])
            .agg(pl.col("fitness").mean())
        )

    # S. cerevisiae: Costanzo 2016 single-mutant fitness (lower = sicker; centered near 1.0)
    smf_path = outcomes / "costanzo2016_smf" / "table.parquet"
    if smf_path.exists():
        smf = pl.read_parquet(smf_path)
        fcol = "fitness_30" if "fitness_30" in smf.columns else "fitness_26"
        rows.append(
            smf.filter(pl.col("gene_a").is_not_null() & pl.col(fcol).is_not_null())
            .group_by("gene_a")
            .agg(pl.col(fcol).mean().cast(pl.Float32).alias("fitness"))
            .select(pl.lit("scer").alias("species"), pl.col("gene_a").alias("gene"), "fitness")
        )

    # S. pombe: Rodriguez-Lopez 2023 phenomics mean fitness
    rl_dir = outcomes / "rodriguezlopez2023_phenomics"
    if rl_dir.exists():
        v = pl.read_parquet(rl_dir / "var.parquet")
        fpath = rl_dir / "layer_fitness.npy"
        X = np.load(fpath if fpath.exists() else rl_dir / "X.npy", mmap_mode="r")
        fit = np.nanmean(X, axis=0).astype(np.float32)
        rows.append(
            pl.DataFrame({"species": "spom", "gene": v["gene"].to_list(), "fitness": fit})
            .group_by(["species", "gene"])
            .agg(pl.col("fitness").mean())
        )

    if not rows:
        return pl.DataFrame(schema={"species": pl.String, "gene": pl.String, "fitness": pl.Float32})
    return pl.concat(rows).with_columns(pl.col("fitness").cast(pl.Float32))


def build_benchmark(force: bool = False) -> dict[str, int]:
    """Assemble SLB 1 strict CV3 splits from parsed combinatorial screens."""
    ensure_data_links()
    out_files = [
        SLB_DIR / "families.parquet",
        SLB_DIR / "orthologs.parquet",
        SLB_DIR / "single_fitness.parquet",
        SLB_DIR / "pairs_train.parquet",
        SLB_DIR / "pairs_val.parquet",
        SLB_DIR / "pairs_test.parquet",
        SLB_DIR / "pairs_xspecies_train.parquet",
        SLB_DIR / "pairs_xspecies_test.parquet",
    ]
    if not force and all(p.exists() for p in out_files):
        return {p.stem: pl.scan_parquet(p).select(pl.len()).collect().item() for p in out_files}

    # 1. Load homology families & orthologs
    fam_src = DATA_DIR / "families_raw.parquet"
    orth_src = DATA_DIR / "orthologs_raw.parquet"
    fam_raw = pl.read_parquet(fam_src).select(["species", "gene", "family"]).unique()
    orth = pl.read_parquet(orth_src)
    orth.write_parquet(SLB_DIR / "orthologs.parquet")

    # Giant paralog families (>100 genes) stay in train so a single superfamily cannot dominate val/test.
    fam_sizes = fam_raw.group_by(["species", "family"]).len()
    giant = {
        (r["species"], r["family"])
        for r in fam_sizes.filter(pl.col("len") > 100).iter_rows(named=True)
    }

    # 2. Load all combinatorial genetic interaction screens
    screen_dir = DATA_DIR / "screens"
    parts = []
    for p in sorted(screen_dir.glob("*.parquet")):
        df = pl.read_parquet(p).select(["species", "source", "context", "gene_a", "gene_b", "score", "label"])
        parts.append(df)
    raw = pl.concat(parts)

    # Keep valid binary calls with finite continuous interaction scores; canonicalize unordered pairs.
    clean = (
        raw.filter(
            pl.col("species").is_in(ALL_SPECIES)
            & pl.col("label").is_in([0, 1])
            & pl.col("score").is_not_null()
            & pl.col("score").is_finite()
            & pl.col("gene_a").is_not_null()
            & pl.col("gene_b").is_not_null()
        )
        .with_columns(
            pl.min_horizontal("gene_a", "gene_b").alias("g1"),
            pl.max_horizontal("gene_a", "gene_b").alias("g2"),
        )
        .filter(pl.col("g1") != pl.col("g2"))
        .group_by(["species", "source", "context", "g1", "g2"])
        .agg(
            pl.col("score").mean().cast(pl.Float32).alias("score"),
            pl.col("label").mean().ge(0.5).cast(pl.Int8).alias("label"),
        )
        .rename({"g1": "gene_a", "g2": "gene_b"})
    )

    # 3. Assign every observed gene to a homology family and deterministic CV3 split
    obs_genes = pl.concat(
        [
            clean.select(["species", pl.col("gene_a").alias("gene")]),
            clean.select(["species", pl.col("gene_b").alias("gene")]),
        ]
    ).unique()
    fam_full = (
        obs_genes.join(fam_raw, on=["species", "gene"], how="left")
        .with_columns(pl.coalesce("family", pl.concat_str([pl.lit("singleton:"), "gene"])).alias("family"))
    )
    splits_col = [
        _family_split(sp, fam, giant)
        for sp, fam in zip(fam_full["species"].to_list(), fam_full["family"].to_list())
    ]
    fam_table = fam_full.with_columns(pl.Series("split", splits_col)).sort(["species", "gene"])
    fam_table.write_parquet(SLB_DIR / "families.parquet")

    # 4. Single-gene fitness table
    fit_df = _build_single_fitness()
    fit_df.write_parquet(SLB_DIR / "single_fitness.parquet")

    # 5. Join families, splits, and single-gene fitness onto pairs
    fa = fam_table.rename({"gene": "gene_a", "family": "fam_a", "split": "split_a"})
    fb = fam_table.rename({"gene": "gene_b", "family": "fam_b", "split": "split_b"})
    fit_a = fit_df.rename({"gene": "gene_a", "fitness": "fit_a"})
    fit_b = fit_df.rename({"gene": "gene_b", "fitness": "fit_b"})

    annotated = (
        clean.join(fa, on=["species", "gene_a"], how="left")
        .join(fb, on=["species", "gene_b"], how="left")
        .join(fit_a, on=["species", "gene_a"], how="left")
        .join(fit_b, on=["species", "gene_b"], how="left")
        .with_columns(
            (pl.col("fam_a") == pl.col("fam_b")).alias("is_paralog"),
            pl.when((pl.col("split_a") == "train") & (pl.col("split_b") == "train"))
            .then(pl.lit("train"))
            .when((pl.col("split_a") == "val") & (pl.col("split_b") == "val"))
            .then(pl.lit("val"))
            .when((pl.col("split_a") == "test") & (pl.col("split_b") == "test"))
            .then(pl.lit("test"))
            .otherwise(pl.lit("drop"))
            .alias("split"),
        )
    )

    cols = [
        "row_id",
        "species",
        "source",
        "context",
        "gene_a",
        "gene_b",
        "fam_a",
        "fam_b",
        "is_paralog",
        "fit_a",
        "fit_b",
        "score",
        "label",
    ]
    counts: dict[str, int] = {}
    for sp_name in ("train", "val", "test"):
        sub = (
            annotated.filter(pl.col("split") == sp_name)
            .sort(["species", "source", "context", "gene_a", "gene_b"])
            .with_row_index("row_id")
            .select(cols)
        )
        sub.write_parquet(SLB_DIR / f"pairs_{sp_name}.parquet")
        counts[f"pairs_{sp_name}"] = len(sub)

    # Cross-species zero-shot track: train strictly on non-human screens, test on strict-CV3 human test.
    xs_train = (
        annotated.filter((pl.col("species") != "human") & (pl.col("split") != "drop"))
        .sort(["species", "source", "context", "gene_a", "gene_b"])
        .with_row_index("row_id")
        .select(cols)
    )
    xs_train.write_parquet(SLB_DIR / "pairs_xspecies_train.parquet")
    counts["pairs_xspecies_train"] = len(xs_train)

    xs_test = (
        pl.read_parquet(SLB_DIR / "pairs_test.parquet")
        .filter(pl.col("species") == "human")
        .drop("row_id")
        .with_row_index("row_id")
        .select(cols)
    )
    xs_test.write_parquet(SLB_DIR / "pairs_xspecies_test.parquet")
    counts["pairs_xspecies_test"] = len(xs_test)
    return counts


def load_split(split: str = "test", species: str | None = None) -> pl.DataFrame:
    """Load a split parquet (`train`, `val`, `test`, `xspecies_train`, `xspecies_test`)."""
    path = SLB_DIR / f"pairs_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `slb build` first.")
    df = pl.read_parquet(path)
    if species is not None:
        df = df.filter(pl.col("species") == species)
    return df


def load_families() -> pl.DataFrame:
    return pl.read_parquet(SLB_DIR / "families.parquet")


def load_orthologs() -> pl.DataFrame:
    return pl.read_parquet(SLB_DIR / "orthologs.parquet")
