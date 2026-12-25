"""Build and load orthogroup-disjoint multi-species synthetic lethality benchmark splits."""

from __future__ import annotations

import hashlib
import os
import re
import warnings
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SLB_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()
SLB_DIR = Path(os.environ.get("SLB_OUT_DIR", DATA_DIR / "slb")).expanduser().resolve()

SLB_VERSION = "1.2"

HEADLINE_SPECIES = ("human", "scer", "spom")
ALL_SPECIES = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")

KO_MECHANISMS = ("CRISPR-KO", "CRISPR-Cas12a", "SGA", "E-MAP")
KD_MECHANISMS = ("CRISPRi", "RNAi", "RNAi x mutant")

# Threshold for expressed-both filtering in human screens (log2(TPM+1) in DepMap/CCLE x0)
HUMAN_EXPR_MIN_THRESHOLD = 1.0


def ensure_data_links() -> None:
    """Ensure local data directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SLB_DIR.mkdir(parents=True, exist_ok=True)


def _orthogroup_split(og_id: str, is_giant: bool) -> str:
    """Deterministic 38 / 26 / 36 orthogroup split (giant superfamilies >150 genes pinned to train).

    Double-endpoint pair retention scales quadratically (`f^2`), so allocating 26% of orthogroups
    to validation keeps validation tracks statistically powered alongside test (36%).
    """
    if is_giant:
        return "train"
    digest = hashlib.blake2b(f"slb_og|{og_id}".encode(), digest_size=8).hexdigest()
    bucket = int(digest, 16) % 100
    if bucket < 38:
        return "train"
    if bucket < 64:
        return "val"
    return "test"


def _build_orthogroups(
    obs_nodes: set[tuple[str, str]],
    fam_raw: pl.DataFrame,
    orth_raw: pl.DataFrame,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Build unified cross-species orthogroups via union-find across all 7 species.

    Merges within-species paralog families, pairwise orthologs, OrthoDB Eukaryota orthogroups
    (size <= 150), and small LUCA eggNOG groups (size <= 25) linking bacteria to eukaryotes,
    preventing cross-species ortholog leakage between train/val/test without creating multi-domain
    super-hub hairballs.
    """
    nodes = set(obs_nodes)
    fam_map: dict[tuple[str, str], str] = {}
    for sp, g, f in zip(fam_raw["species"].to_list(), fam_raw["gene"].to_list(), fam_raw["family"].to_list()):
        if sp in ALL_SPECIES and g:
            nodes.add((sp, g))
            fam_map[(sp, g)] = str(f)
    for sa, ga, sb, gb in zip(
        orth_raw["species_a"].to_list(),
        orth_raw["gene_a"].to_list(),
        orth_raw["species_b"].to_list(),
        orth_raw["gene_b"].to_list(),
    ):
        if sa in ALL_SPECIES and ga:
            nodes.add((sa, ga))
        if sb in ALL_SPECIES and gb:
            nodes.add((sb, gb))

    parent: dict[tuple[str, str], tuple[str, str]] = {n: n for n in nodes}

    def find(x: tuple[str, str]) -> tuple[str, str]:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        if a not in parent or b not in parent:
            return
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # 1. Within-species homology families
    fgrp: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for (sp, g), f in fam_map.items():
        fgrp[(sp, f)].append((sp, g))
    for grp in fgrp.values():
        first = grp[0]
        for x in grp[1:]:
            union(first, x)

    # 2. Pairwise ortholog edges
    for sa, ga, sb, gb in zip(
        orth_raw["species_a"].to_list(),
        orth_raw["gene_a"].to_list(),
        orth_raw["species_b"].to_list(),
        orth_raw["gene_b"].to_list(),
    ):
        union((sa, ga), (sb, gb))

    # 3. Cross-species OrthoDB Eukaryota & compact LUCA eggNOG orthogroups (covers all 7 species)
    og_path = DATA_DIR / "features" / "ortho_groups.parquet"
    if og_path.exists():
        og_df = pl.scan_parquet(og_path).filter(
            pl.col("species").is_in(ALL_SPECIES)
            & (pl.col("term").str.starts_with("orthodb:2759:") | pl.col("term").str.starts_with("eggnog:1:"))
        ).collect()
        euk_grp: dict[str, list[tuple[str, str]]] = defaultdict(list)
        luca_grp: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for sp, g, t in zip(og_df["species"].to_list(), og_df["gene_id"].to_list(), og_df["term"].to_list()):
            key = (sp, g)
            if key not in parent:
                continue
            if t.startswith("orthodb:2759:"):
                euk_grp[t].append(key)
            else:
                luca_grp[t].append(key)
        for grp in euk_grp.values():
            if 2 <= len(grp) <= 150:
                first = grp[0]
                for x in grp[1:]:
                    union(first, x)
        for grp in luca_grp.values():
            if 2 <= len(grp) <= 25 and any(sp == "bsub" for sp, _ in grp):
                first = grp[0]
                for x in grp[1:]:
                    union(first, x)

    # 4. Within-species DIAMOND paralogs (full-domain alignment avoids short-domain hairballs)
    pd_path = DATA_DIR / "features" / "paralog_diamond.parquet"
    if pd_path.exists():
        pd_df = (
            pl.scan_parquet(pd_path)
            .filter(
                pl.col("species").is_in(ALL_SPECIES)
                & (
                    (
                        (pl.min_horizontal("cov_a", "cov_b") >= 0.50)
                        & ((pl.col("ident_global") >= 0.30) | (pl.col("pident") >= 0.50))
                    )
                    | (pl.col("ident_global") >= 0.50)
                )
            )
            .select(["species", "gene_a", "gene_b"])
            .collect()
        )
        for sp, ga, gb in pd_df.iter_rows():
            union((sp, ga), (sp, gb))

    # 5. Within-species Ensembl paralogs (>=30% reciprocal sequence identity)
    pe_path = DATA_DIR / "features" / "paralog_ensembl.parquet"
    if pe_path.exists():
        pe_df = (
            pl.scan_parquet(pe_path)
            .filter(
                pl.col("species").is_in(ALL_SPECIES)
                & (pl.min_horizontal("identity_a", "identity_b") >= 0.30)
            )
            .select(["species", "gene_a", "gene_b"])
            .collect()
        )
        for sp, ga, gb in pe_df.iter_rows():
            union((sp, ga), (sp, gb))

    comps: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for n in nodes:
        comps[find(n)].append(n)

    og_map: dict[tuple[str, str], str] = {}
    split_map: dict[tuple[str, str], str] = {}
    for members in comps.values():
        rep = min(members)
        og_id = f"og:{rep[0]}:{rep[1]}"
        sp_split = _orthogroup_split(og_id, is_giant=(len(members) > 150))
        for m in members:
            og_map[m] = og_id
            split_map[m] = sp_split
    return fam_map, og_map, split_map


def _build_single_fitness() -> pl.DataFrame:
    """Single-gene fitness per (species, gene) for fitness-matched evaluation and controls."""
    rows: list[pl.DataFrame] = []
    outcomes = DATA_DIR / "outcomes"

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


def human_cell_alias_map(id_to_idx: dict[str, int]) -> dict[str, int]:
    """Map DepMap ModelIDs, cell-line names, and CMP synonyms onto `id_to_idx` indices."""
    alias_to_idx: dict[str, int] = dict(id_to_idx)

    def _add(name: object, idx: int, *, min_len: int = 1) -> None:
        if not name:
            return
        k = re.sub(r"[^A-Z0-9]", "", str(name).upper())
        if len(k) < min_len:
            return
        alias_to_idx.setdefault(k, idx)
        if k.startswith("NCI") and len(k) > 4:
            alias_to_idx.setdefault(k[3:], idx)

    for vname in ("depmap_26q1", "demeter2", "projectscore"):
        op = DATA_DIR / "outcomes" / vname / "obs.parquet"
        if not op.exists():
            continue
        for r in pl.read_parquet(op).iter_rows(named=True):
            ri = id_to_idx.get(str(r.get("ModelID") or "").strip())
            if ri is None:
                continue
            for col in ("CellLineName", "StrippedCellLineName", "cell"):
                _add(r.get(col), ri)

    cmp_p = DATA_DIR / "omics_human" / "CMP_model_list.csv"
    if cmp_p.exists():
        cmp = pl.read_csv(cmp_p, ignore_errors=True)
        for r in cmp.iter_rows(named=True):
            ri = id_to_idx.get(str(r.get("BROAD_ID") or "").strip())
            if ri is None:
                continue
            _add(r.get("model_name"), ri)
            for syn in str(r.get("synonyms") or "").split(";"):
                _add(syn, ri, min_len=3)

    return alias_to_idx


def _resolve_human_context_indices(ctxs: pl.Series, alias_to_idx: dict[str, int]) -> np.ndarray:
    ctx_cache: dict[str, int] = {}
    for c in ctxs.unique():
        ci = -1
        if "|ACH-" in c:
            ci = alias_to_idx.get(c.split("|")[1].strip(), -1)
        if ci < 0:
            k = re.sub(r"[^A-Z0-9]", "", c.split("|")[0].upper())
            ci = alias_to_idx.get(k, -1)
            if ci < 0 and k.startswith("NCI") and len(k) > 4:
                ci = alias_to_idx.get(k[3:], -1)
        ctx_cache[c] = ci
    return ctxs.replace_strict(ctx_cache, return_dtype=pl.Int32).to_numpy()


def _compute_human_cell_covariates(
    df: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cell-line-specific `(expr_min, fit_a, fit_b)` for human rows with pan-cancer fallback."""
    n = len(df)
    expr_min = np.full(n, np.nan, dtype=np.float32)
    fit_a = df["fit_a"].to_numpy().astype(np.float32).copy()
    fit_b = df["fit_b"].to_numpy().astype(np.float32).copy()

    h_mask = (df["species"] == "human").to_numpy()
    if not h_mask.any():
        return expr_min, fit_a, fit_b

    h_idx = np.flatnonzero(h_mask)
    h_sub = df.filter(pl.col("species") == "human")
    ctxs = h_sub["context"]

    def _gene_indices(names: Iterable[str]) -> list[np.ndarray]:
        index = {str(g): i for i, g in enumerate(names)}
        return [
            h_sub[side].replace_strict(index, default=-1, return_dtype=pl.Int32).to_numpy()
            for side in ("gene_a", "gene_b")
        ]

    x0_path = DATA_DIR / "x0_human.npz"
    if x0_path.exists():
        x0 = np.load(x0_path, allow_pickle=True)
        x0_ids = {str(x): i for i, x in enumerate(x0["ids"])}
        ex_v = np.asarray(x0["expression_values"], dtype=np.float32)
        ex_pan = np.nanmean(ex_v, axis=0).astype(np.float32)
        c_rows = _resolve_human_context_indices(ctxs, human_cell_alias_map(x0_ids))
        ia, ib = _gene_indices(x0["expression_genes"])
        valid = (ia >= 0) & (ib >= 0)
        if valid.any():
            vi = np.flatnonzero(valid)
            va = ex_pan[ia[vi]].copy()
            vb = ex_pan[ib[vi]].copy()
            has_c = c_rows[vi] >= 0
            if has_c.any():
                hi = np.flatnonzero(has_c)
                cr = c_rows[vi[hi]]
                ea_c = ex_v[cr, ia[vi[hi]]]
                eb_c = ex_v[cr, ib[vi[hi]]]
                ok_a = np.isfinite(ea_c)
                ok_b = np.isfinite(eb_c)
                va[hi[ok_a]] = ea_c[ok_a]
                vb[hi[ok_b]] = eb_c[ok_b]
            expr_min[h_idx[vi]] = np.minimum(va, vb)

    dm_dir = DATA_DIR / "outcomes" / "depmap_26q1"
    if not dm_dir.exists():
        dm_dir = DATA_DIR / "outcomes" / "depmap_24q4"
    if dm_dir.exists() and (dm_dir / "obs.parquet").exists():
        dep_obs = pl.read_parquet(dm_dir / "obs.parquet")
        dep_var = pl.read_parquet(dm_dir / "var.parquet")
        dep_X = np.asarray(np.load(dm_dir / "X.npy", mmap_mode="r"), dtype=np.float32)
        dep_ids = {
            str(mid).strip(): i
            for i, mid in enumerate(dep_obs["ModelID"].to_list())
            if mid is not None and str(mid).strip()
        }
        c_rows = _resolve_human_context_indices(ctxs, human_cell_alias_map(dep_ids))
        has_c = c_rows >= 0
        if has_c.any():
            hi = np.flatnonzero(has_c)
            cr = c_rows[hi]
            ia, ib = (idx[hi] for idx in _gene_indices(dep_var["gene"]))
            ma = ia >= 0
            if ma.any():
                vals = dep_X[cr[ma], ia[ma]]
                ok = np.isfinite(vals)
                fit_a[h_idx[hi[ma][ok]]] = vals[ok]
            mb = ib >= 0
            if mb.any():
                vals = dep_X[cr[mb], ib[mb]]
                ok = np.isfinite(vals)
                fit_b[h_idx[hi[mb][ok]]] = vals[ok]

    return expr_min, fit_a, fit_b


def _pos_cuts(base: pl.DataFrame) -> pl.DataFrame:
    """Per-screen `c_edge_cap` buffering cutoff `max(0.08, |max(SL)|, quantile(score, 1 - p_SL))`.

    A positive buffering hit must be at least as extreme as the screen's own SL magnitude edge (so
    Polarity compares true negative vs. true positive epistasis at matched magnitude) and must sit in
    the top `p_SL = n_SL / n_total` fraction of that screen-mechanism-context's scores (prevalence
    cap, so buffering calls cannot outnumber SL calls). Screens with no SL call get `+inf`: they
    contribute zero buffering rows instead of inheriting a sibling screen's cutoff.

    SL scores are negative, so `|max(SL)|` is the SL boundary closest to zero, i.e. the weakest SL
    magnitude that an opposite-sign buffering hit has to clear.
    """
    keys = ["species", "source", "mechanism", "context"]
    grouped = base.group_by(keys).agg([
        pl.len().alias("_n_tot"),
        (pl.col("label") == 1).sum().alias("_n_sl"),
        pl.col("score").filter(pl.col("label") == 1).max().abs().alias("_sl_edge"),
        pl.col("score"),
    ])
    # Polars rejects a per-group quantile level, so the prevalence quantile is computed per group.
    q_prev = [
        float(np.quantile(np.asarray(scores, dtype=np.float64), 1.0 - min(0.5, n_sl / n_tot))) if n_sl else 0.0
        for scores, n_sl, n_tot in zip(grouped["score"], grouped["_n_sl"], grouped["_n_tot"])
    ]
    return (
        grouped.with_columns(pl.Series("_q_prev", q_prev, dtype=pl.Float64))
        .with_columns(
            pl.max_horizontal(
                pl.lit(0.08), pl.col("_sl_edge").fill_null(0.0), pl.col("_q_prev")
            ).alias("_pos_cut")
        )
        .with_columns(
            pl.when(pl.col("_n_sl") == 0)
            .then(pl.lit(float("inf")))
            .otherwise(pl.col("_pos_cut"))
            .alias("_pos_cut")
        )
        .select(keys + ["_pos_cut"])
    )


def training_interaction_mask(frame: pl.DataFrame) -> np.ndarray:
    """Keep distributed labels supported by the eligible training observations.

    SLB 1.1 recovers buffering hits from previously unlabelled rows before
    splitting. A hit below the training-only cutoff has no neutral evidence.
    Drop disagreements without admitting pairs outside the published split.
    """
    keys = ["species", "source", "mechanism", "context"]
    calls = frame.join(_pos_cuts(frame), on=keys, how="left", validate="m:1", maintain_order="left")
    local = (
        pl.when(pl.col("label") == 1).then(1)
        .when(pl.col("score").is_finite() & (pl.col("score") >= pl.col("_pos_cut"))).then(-1)
        .otherwise(0)
    )
    return calls.select(local == pl.col("gi_class")).to_series().to_numpy()


def _extract_signed_screen_rows(raw: pl.DataFrame) -> pl.DataFrame:
    """Annotate every assayed pair as SL (1), neutral (0), buffering (-1), or unresolved (-2).

    Retaining unresolved measurements (`gi_class = -2`, `label = -1`) in held-out splits exposes
    the complete assayed library for inference so outcome-dependent row filtering cannot leak via
    within-screen gene frequency. Training splits filter to resolved rows (`gi_class >= -1`).
    """
    base = raw.filter(
        pl.col("species").is_in(ALL_SPECIES)
        & pl.col("score").is_not_null()
        & pl.col("score").is_finite()
        & pl.col("gene_a").is_not_null()
        & pl.col("gene_b").is_not_null()
    )

    joined = base.join(_pos_cuts(base), on=["species", "source", "mechanism", "context"], how="left").with_columns(
        pl.col("_pos_cut").fill_null(float("inf"))
    )

    labeled = (
        joined.with_columns(
            pl.when(pl.col("label") == 1)
            .then(pl.lit(1, dtype=pl.Int8))
            .when(pl.col("score") >= pl.col("_pos_cut"))
            .then(pl.lit(-1, dtype=pl.Int8))
            .when(pl.col("label") == 0)
            .then(pl.lit(0, dtype=pl.Int8))
            .otherwise(pl.lit(-2, dtype=pl.Int8))
            .alias("gi_class")
        )
        .with_columns(
            pl.min_horizontal("gene_a", "gene_b").alias("g1"),
            pl.max_horizontal("gene_a", "gene_b").alias("g2"),
        )
        .filter(pl.col("g1") != pl.col("g2"))
        .group_by(["species", "source", "context", "g1", "g2"])
        .agg([
            pl.col("mechanism").first().alias("mechanism"),
            pl.col("score").mean().cast(pl.Float32).alias("score"),
            # If duplicate rows disagree, preserve SL (1) > Positive GI (-1) > Neutral (0) > Unresolved (-2)
            pl.when((pl.col("gi_class") == 1).any())
            .then(pl.lit(1, dtype=pl.Int8))
            .when((pl.col("gi_class") == -1).any())
            .then(pl.lit(-1, dtype=pl.Int8))
            .when((pl.col("gi_class") == 0).any())
            .then(pl.lit(0, dtype=pl.Int8))
            .otherwise(pl.lit(-2, dtype=pl.Int8))
            .alias("gi_class"),
        ])
        .with_columns(
            pl.when(pl.col("gi_class") == 1)
            .then(pl.lit(1, dtype=pl.Int8))
            .when(pl.col("gi_class") == -2)
            .then(pl.lit(-1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("label")
        )
        .rename({"g1": "gene_a", "g2": "gene_b"})
    )
    return labeled


def _norm_context_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).split("|", 1)[0].upper())


def _canonical_context_map(frames: list[pl.DataFrame]) -> dict[str, str]:
    """Canonicalize human cell-line context spellings via DepMap ModelID/RRID aliases."""
    counts: dict[str, int] = {}
    for df in frames:
        for ctx, n in df.group_by("context").len().iter_rows():
            counts[ctx] = counts.get(ctx, 0) + n
    contexts = list(counts)
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def link(*keys: str) -> None:
        ids = [root(k) for k in keys if k]
        if ids:
            best = min(ids, key=lambda k: (not k.startswith("CVCL_"), not k.startswith("ACH-"), k))
            for key in ids:
                parent[key] = best

    obs_path = DATA_DIR / "outcomes/depmap_26q1/obs.parquet"
    if obs_path.exists():
        for r in pl.read_parquet(obs_path).iter_rows(named=True):
            link(
                r["ModelID"],
                (r["RRID"] or "").removeprefix("RRID:"),
                *(_norm_context_key(r[k]) for k in ("CellLineName", "StrippedCellLineName", "cell") if r.get(k)),
            )
    for ctx in contexts:
        name, *suffix = ctx.upper().split("|")
        link(
            _norm_context_key(name),
            *(k.removeprefix("RRID:") for k in (name, *suffix) if k.startswith(("ACH-", "CVCL_", "RRID:CVCL_"))),
        )
    identities = {ctx: root(_norm_context_key(ctx)) for ctx in contexts}
    canonical = {identities[c]: c for c in sorted(counts, key=lambda c: (counts[c], c))}
    return {ctx: canonical[key] for ctx, key in identities.items()}


def _screen_rows() -> pl.DataFrame:
    """Canonicalize before computing cutoffs. Count repeated measurements only once."""
    paths = [p for folder in ("screens", "screens_extra")
             for p in sorted((DATA_DIR / folder).glob("*.parquet"))]
    text = ["species", "source", "context", "mechanism", "gene_a", "gene_b"]
    screens = pl.scan_parquet(paths)
    contexts = screens.filter(pl.col("species") == "human").select("context").collect()
    aliases = _canonical_context_map([contexts])
    # A sorted Enum compares and sorts like the strings it replaces, in 2 bytes a value instead of 16.
    names = pl.concat([screens.select(name=pl.col(c).unique()) for c in text]).unique().drop_nulls().sort("name")
    as_enum = pl.col(text).cast(pl.Enum(names.collect()["name"]))
    # Only files sharing a source need to be in memory together for deduplication.
    sources = defaultdict(list)
    for path in paths:
        for source in pl.scan_parquet(path).select("source").unique().collect()["source"]:
            sources[source].append(path)
    parts = []
    for source, files in sources.items():
        raw = pl.scan_parquet(files).filter(pl.col("source") == source).select(as_enum, "score", "label").collect()
        if "human" in raw["species"]:
            raw = raw.with_columns(
                pl.when(pl.col("species") == "human").then(pl.col("context").replace(aliases))
                .otherwise(pl.col("context")).alias("context")
            )
        # Wolf assayed the same pairs with two nucleases. Each needs its own
        # cutoff before _extract_signed_screen_rows collapses the pair.
        if len(files) > 1 or "human" in raw["species"]:
            raw = raw.with_columns(
                pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
                pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            ).unique(text, keep="first", maintain_order=True)
        parts.append(_extract_signed_screen_rows(raw))
    return pl.concat(parts)


def _benchmark_families(
    clean: pl.DataFrame,
    families: pl.DataFrame,
    orth: pl.DataFrame,
    *,
    force: bool = False,
) -> pl.DataFrame:
    """Build or extend orthogroup components without moving frozen groups unless `force=True`."""
    frozen_path = DATA_DIR / "slb/families.parquet"
    frozen = pl.read_parquet(frozen_path) if (not force and frozen_path.exists()) else None
    observed = set()
    for side in ("gene_a", "gene_b"):
        observed.update(clean.select("species", side).unique().iter_rows())
    old = {}
    if frozen is not None:
        old = {(sp, g): (og, split) for sp, g, og, split in
               frozen.select("species", "gene", "orthogroup", "split").iter_rows()}
        if observed <= old.keys():
            return frozen

    fam, groups, splits = _build_orthogroups(observed.union(old), families, orth)
    new = sorted(observed - old.keys()) if old else sorted(groups)
    anchors = defaultdict(set)
    for node, assignment in old.items():
        anchors[groups[node]].add(assignment)
    rows = []
    for sp, gene in new:
        key = sp, gene
        group = groups[key]
        matches = anchors[group]
        if len(matches) > 1:
            # A new gene cannot safely inherit multiple frozen components.
            # Keep the measurements in the source file, outside every split.
            warnings.warn(f"Excluding {key}, which bridges frozen orthogroups {sorted(matches)}", stacklevel=2)
            continue
        og, split = next(iter(matches), (group, splits[key]))
        rows.append((sp, gene, fam.get(key, f"singleton:{sp}:{gene}"), og, split))
    if not rows and frozen is not None:
        return frozen
    additions = pl.DataFrame(rows, schema=["species", "gene", "family", "orthogroup", "split"], orient="row")
    return additions if frozen is None else frozen.vstack(additions)


def build_benchmark(force: bool = False) -> dict[str, int]:
    """Assemble strict cross-species orthogroup CV3 and generalization-track splits."""
    ensure_data_links()
    out_files = [
        SLB_DIR / "families.parquet",
        SLB_DIR / "orthologs.parquet",
        SLB_DIR / "single_fitness.parquet",
        SLB_DIR / "pairs_train.parquet",
        SLB_DIR / "pairs_val.parquet",
        SLB_DIR / "pairs_test.parquet",
        SLB_DIR / "pairs_xspecies_train.parquet",
        SLB_DIR / "pairs_xspecies_val.parquet",
        SLB_DIR / "pairs_xspecies_test.parquet",
        SLB_DIR / "pairs_xmech_train.parquet",
        SLB_DIR / "pairs_xmech_val.parquet",
        SLB_DIR / "pairs_xmech_test.parquet",
    ]
    if not force and all(p.exists() for p in out_files):
        return {p.stem: pl.scan_parquet(p).select(pl.len()).collect().item() for p in out_files}

    fam_raw = pl.read_parquet(DATA_DIR / "families_raw.parquet").select(["species", "gene", "family"]).unique()
    orth = pl.read_parquet(DATA_DIR / "orthologs_raw.parquet")
    orth.write_parquet(SLB_DIR / "orthologs.parquet")

    clean = _screen_rows()
    fam_table = _benchmark_families(clean, fam_raw, orth, force=force)
    path = SLB_DIR / "families.parquet"
    if not path.exists() or not pl.read_parquet(path).equals(fam_table):
        fam_table.write_parquet(path)

    fit_df = _build_single_fitness()
    fit_df.write_parquet(SLB_DIR / "single_fitness.parquet")

    # A pair whose genes fall in different splits belongs to no track. Drop those, and sort, while the
    # text is still Enum; family genes that no screen measured become null here and match nothing.
    enum = clean.schema["gene_a"]
    split = fam_table.select(pl.col("species", "gene").cast(enum, strict=False), "split")
    clean = (
        clean.join(split.rename({"gene": "gene_a"}), on=["species", "gene_a"], how="left")
        .join(split.rename({"gene": "gene_b"}), on=["species", "gene_b"], how="left")
        .filter(pl.col("split") == pl.col("split_right"))
        .drop("split_right")
        .sort(["species", "source", "context", "gene_a", "gene_b"])
        .with_columns(pl.col(enum).cast(pl.String))
    )

    fa = fam_table.drop("split").rename({"gene": "gene_a", "family": "fam_a", "orthogroup": "og_a"})
    fb = fam_table.drop("split").rename({"gene": "gene_b", "family": "fam_b", "orthogroup": "og_b"})
    fit_a = fit_df.rename({"gene": "gene_a", "fitness": "fit_a"})
    fit_b = fit_df.rename({"gene": "gene_b", "fitness": "fit_b"})

    annotated = (
        clean.join(fa, on=["species", "gene_a"], how="left", maintain_order="left")
        .join(fb, on=["species", "gene_b"], how="left", maintain_order="left")
        .join(fit_a, on=["species", "gene_a"], how="left", maintain_order="left")
        .join(fit_b, on=["species", "gene_b"], how="left", maintain_order="left")
        .with_columns((pl.col("og_a") == pl.col("og_b")).alias("is_paralog"))
    )
    expr_min, cell_fit_a, cell_fit_b = _compute_human_cell_covariates(annotated)
    annotated = annotated.with_columns(
        pl.Series("expr_min", expr_min),
        pl.Series("fit_a", cell_fit_a),
        pl.Series("fit_b", cell_fit_b),
    )

    cols = [
        "row_id",
        "species",
        "source",
        "context",
        "mechanism",
        "gene_a",
        "gene_b",
        "fam_a",
        "fam_b",
        "og_a",
        "og_b",
        "is_paralog",
        "fit_a",
        "fit_b",
        "expr_min",
        "score",
        "gi_class",
        "label",
    ]

    def _write(name: str, sub: pl.DataFrame) -> int:
        ordered = sub.with_row_index("row_id").select(cols)
        ordered.write_parquet(SLB_DIR / f"pairs_{name}.parquet")
        return len(ordered)

    counts: dict[str, int] = {}
    resolved = pl.col("gi_class") >= -1
    counts["pairs_train"] = _write("train", annotated.filter((pl.col("split") == "train") & resolved))
    for sp_name in ("val", "test"):
        counts[f"pairs_{sp_name}"] = _write(sp_name, annotated.filter(pl.col("split") == sp_name))

    # Track: Cross-Species Zero-Shot (non-human train/val orthogroups -> human test orthogroups)
    counts["pairs_xspecies_train"] = _write(
        "xspecies_train", annotated.filter((pl.col("species") != "human") & (pl.col("split") == "train") & resolved)
    )
    counts["pairs_xspecies_val"] = _write(
        "xspecies_val", annotated.filter((pl.col("species") != "human") & (pl.col("split") == "val"))
    )
    counts["pairs_xspecies_test"] = _write(
        "xspecies_test", annotated.filter((pl.col("species") == "human") & (pl.col("split") == "test"))
    )

    # Track: Cross-Mechanism (complete KO/deletion train/val -> knockdown CRISPRi/RNAi test)
    counts["pairs_xmech_train"] = _write(
        "xmech_train", annotated.filter(pl.col("mechanism").is_in(KO_MECHANISMS) & (pl.col("split") == "train") & resolved)
    )
    counts["pairs_xmech_val"] = _write(
        "xmech_val", annotated.filter(pl.col("mechanism").is_in(KO_MECHANISMS) & (pl.col("split") == "val"))
    )
    counts["pairs_xmech_test"] = _write(
        "xmech_test", annotated.filter(pl.col("mechanism").is_in(KD_MECHANISMS) & (pl.col("split") == "test"))
    )
    return counts


def _target_validation(track: str, columns: list[str] | None = None) -> pl.DataFrame:
    """Mirror each OOD evaluation population using validation orthogroups only."""
    if track == "xspecies":
        return load_split("val", species="human", columns=columns)
    if track == "xmech":
        return load_split("val", columns=columns).filter(pl.col("mechanism").is_in(KD_MECHANISMS))
    raise ValueError(f"Unknown target validation population {track}")


def orthogroup_kfold_splits(
    df: pl.DataFrame,
    *,
    k: int = 5,
    seed: int = 42,
) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    """Size-balanced orthogroup-disjoint K-fold CV (both endpoints in fold for val, neither for train)."""
    if k < 2:
        raise ValueError("k must be >= 2")
    # Count positive pairs per orthogroup for greedy load balancing across folds.
    pos = df.filter(pl.col("gi_class") == 1)
    og_counts: dict[str, int] = {}
    for col in ("og_a", "og_b"):
        for og in df[col].unique().to_list():
            if og is not None:
                og_counts.setdefault(str(og), 0)
        for og, cnt in pos.group_by(col).len().iter_rows():
            if og is not None:
                og_counts[str(og)] = og_counts.get(str(og), 0) + int(cnt)

    rng = np.random.default_rng(seed)
    ogs = sorted(og_counts)
    tie = rng.random(len(ogs))
    order = sorted(range(len(ogs)), key=lambda i: (-og_counts[ogs[i]], tie[i]))

    fold_loads = [0] * k
    fold_sizes = [0] * k
    og_to_fold: dict[str, int] = {}
    for idx in order:
        og = ogs[idx]
        best_f = min(range(k), key=lambda f: (fold_loads[f], fold_sizes[f]))
        og_to_fold[og] = best_f
        fold_loads[best_f] += og_counts[og]
        fold_sizes[best_f] += 1

    fa = pl.col("og_a").replace_strict(og_to_fold, default=-1)
    fb = pl.col("og_b").replace_strict(og_to_fold, default=-1)
    tagged = df.with_columns(fa.alias("_fa"), fb.alias("_fb"))
    splits: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    for f in range(k):
        tr = tagged.filter((pl.col("_fa") != f) & (pl.col("_fb") != f)).drop(["_fa", "_fb"])
        va = tagged.filter((pl.col("_fa") == f) & (pl.col("_fb") == f)).drop(["_fa", "_fb"])
        splits.append((tr, va))
    return splits


def load_split(split: str, species: str | None = None, columns: list[str] | None = None) -> pl.DataFrame:
    """Load a benchmark split. `<track>_target_val` selects its held-out domain within validation.

    `columns` reads a subset; it must include any column that the split or `species` filters on.
    """
    if split in ("human_val", "human_test"):
        df = load_split(split.removeprefix("human_"), species="human", columns=columns)
    elif split.endswith("_target_val"):
        df = _target_validation(split.removesuffix("_target_val"), columns)
    else:
        path = SLB_DIR / f"pairs_{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `slb build` first.")
        df = pl.read_parquet(path, columns=columns)
    if species is not None:
        df = df.filter(pl.col("species") == species)
    return df


def load_families() -> pl.DataFrame:
    return pl.read_parquet(SLB_DIR / "families.parquet")


def load_orthologs() -> pl.DataFrame:
    return pl.read_parquet(SLB_DIR / "orthologs.parquet")
