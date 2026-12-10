"""Genetically inferred human cell-line ancestry and 3-fold Leave-One-Ancestry-Out (LOAO) splits.

Ancestry proportions come from SNP-array ADMIXTURE estimates across 1,393 CCLE/COSMIC cell lines:
  Dutil et al. (2019), "An Interactive Resource to Probe Genetic Diversity and Estimated Ancestry
  in Cancer Cell Lines", Cancer Research 79(7):1263-1273 (PMC6445736).

The LOAO track holds out one genetic ancestry at a time on double-CRISPR screens only. Small-molecule
drug-combination outcomes are deliberately excluded: they add a CRISPR-to-pharmacology shift that
cannot be separated from the ancestry shift.
"""

from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sl.data import (
    DATA_DIR,
    SLB_DIR,
    ensure_data_links,
    load_split,
)
from sl.eval import axis_summary, evaluate_df

ECLA_PATH = Path(__file__).resolve().parent / "ancestry_ecla.csv.gz"
SUPERPOPS = ("EUR", "EAS", "AFR", "SAS", "AMR")
LOAO_ANCESTRIES = ("AFR", "EAS", "EUR")
# Axes that every LOAO fold can score, used for cross-ancestry gap reporting.
LOAO_MATCHED_AXES = ("polarity", "paralog")
DOMINANT_THRESHOLD = 0.50

_KNOWN_NON_ECLA_ANCESTRY: dict[str, str] = {
    "HSC5": "EAS",  # Japanese squamous cell carcinoma (JCRB1016)
    "PC9": "EAS",   # Japanese lung adenocarcinoma (ECACC 90071810)
}

LOAO_FOLDS: tuple[tuple[str, str, str, str], ...] = tuple(
    (
        anc,
        f"loao_no_{anc.lower()}_train",
        f"loao_no_{anc.lower()}_val",
        f"loao_{anc.lower()}_test",
    )
    for anc in LOAO_ANCESTRIES
)


def _norm_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def _fval(v: Any) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _load_ecla_lookups() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_cvcl: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    with gzip.open(ECLA_PATH, "rt", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            probs = {
                "EUR": _fval(row.get("Eur-north")) + _fval(row.get("Eur-south")),
                "EAS": _fval(row.get("E.Asian-north")) + _fval(row.get("E.Asian-south")),
                "AFR": _fval(row.get("African")),
                "SAS": _fval(row.get("S.Asian")),
                "AMR": _fval(row.get("Native American")),
            }
            top_pop = max(SUPERPOPS, key=lambda p: probs[p])
            dom = top_pop if probs[top_pop] >= DOMINANT_THRESHOLD else "ADMIX"
            rec = {"ancestry": dom, "source": "dutil2019_ecla", **probs}
            cv = str(row.get("CVCL") or "").strip()
            if cv and cv.upper() != "NA":
                if cv.startswith("_"):
                    cv = "CVCL" + cv
                by_cvcl[cv.upper()] = rec
            for col in ("ID", "Aliases"):
                v = str(row.get(col) or "").strip()
                if v and v.upper() != "NA":
                    for tok in re.split(r"[;,|]", v):
                        k = _norm_key(tok)
                        if k:
                            by_name[k] = rec
    return by_cvcl, by_name


def _load_depmap_rrids() -> dict[str, str]:
    rr_map: dict[str, str] = {}
    p = DATA_DIR / "outcomes" / "depmap_26q1" / "obs.parquet"
    if not p.exists():
        return rr_map
    dep = pl.read_parquet(p)
    if "RRID" not in dep.columns:
        return rr_map
    for r in dep.iter_rows(named=True):
        rr = str(r["RRID"] or "").upper().replace("RRID:", "").strip()
        if not rr:
            continue
        mid = str(r.get("ModelID") or "").strip()
        if mid:
            rr_map[mid] = rr
        for col in ("CellLineName", "StrippedCellLineName", "cell"):
            v = r.get(col)
            if v:
                k = _norm_key(v)
                if k:
                    rr_map[k] = rr
    return rr_map


def infer_context_ancestry(contexts: list[str] | None = None) -> pl.DataFrame:
    """Return genetically inferred ancestry table for human cell-line contexts."""
    if contexts is None:
        ctx_set: set[str] = set()
        for sp_name in ("train", "val", "test"):
            df = load_split(sp_name, species="human")
            ctx_set.update(df["context"].unique().to_list())
        contexts = sorted(ctx_set)

    by_cvcl, by_name = _load_ecla_lookups()
    rr_map = _load_depmap_rrids()

    rows: list[dict[str, Any]] = []
    for ctx in contexts:
        ach = ctx.split("|")[1] if "|ACH-" in ctx else ""
        base_k = _norm_key(ctx.split("|")[0])
        rr = rr_map.get(ach) or rr_map.get(base_k)
        rec = by_cvcl.get(rr) if (rr and rr in by_cvcl) else by_name.get(base_k)
        if rec is not None:
            rows.append({"context": ctx, **rec})
        elif base_k in _KNOWN_NON_ECLA_ANCESTRY:
            rows.append({
                "context": ctx,
                "ancestry": _KNOWN_NON_ECLA_ANCESTRY[base_k],
                "source": "cellosaurus_reported",
                **{p: float("nan") for p in SUPERPOPS},
            })
        else:
            rows.append({
                "context": ctx,
                "ancestry": "Unmapped",
                "source": "unmapped",
                **{p: float("nan") for p in SUPERPOPS},
            })
    return pl.DataFrame(rows)


def _canonical_context_map(frames: list[pl.DataFrame]) -> dict[str, str]:
    """Collapse context spellings that differ only by case or punctuation onto one cell-line ID.

    Some screens store the same line as `HeLa` and others as `HELA`; left alone, one cell line becomes
    two half-sized screens that each fail the per-screen positive thresholds. The canonical spelling is
    the most frequent one, ties broken alphabetically so the choice is deterministic.
    """
    counts: dict[str, dict[str, int]] = {}
    for df in frames:
        for ctx, n in df.group_by("context").agg(pl.len().alias("n")).iter_rows():
            counts.setdefault(_norm_key(ctx), {}).setdefault(ctx, 0)
            counts[_norm_key(ctx)][ctx] += int(n)
    return {
        ctx: max(spellings.items(), key=lambda kv: (kv[1], kv[0]))[0]
        for spellings in counts.values()
        for ctx in spellings
    }


def build_loao_splits(force: bool = False) -> dict[str, int]:
    """Build 3-fold orthogroup-disjoint x ancestry-disjoint Leave-One-Ancestry-Out human splits."""
    ensure_data_links()
    out_names = [f"pairs_{name}.parquet" for _, tr, va, te in LOAO_FOLDS for name in (tr, va, te)]
    if not force and all((SLB_DIR / fn).exists() for fn in out_names):
        return {Path(fn).stem: pl.scan_parquet(SLB_DIR / fn).select(pl.len()).collect().item() for fn in out_names}

    sample_df = load_split("test", species="human")
    cols = sample_df.columns

    h_tr = load_split("train", species="human")
    h_va = load_split("val", species="human")
    h_te = load_split("test", species="human")
    ctx_map = _canonical_context_map([h_tr, h_va, h_te])

    ctx_set: set[str] = set()
    for df in (h_tr, h_va, h_te):
        ctx_set.update(df["context"].unique().to_list())

    anc_df = infer_context_ancestry(sorted({ctx_map.get(c, c) for c in ctx_set}))
    anc_df.write_parquet(SLB_DIR / "human_context_ancestry.parquet")
    anc_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    def _subset(df: pl.DataFrame, allowed: set[str]) -> pl.DataFrame:
        df = df.with_columns(pl.col("context").replace(ctx_map))
        keep = [anc_map.get(c, "Unmapped") in allowed for c in df["context"].to_list()]
        return df.filter(pl.Series(keep))

    counts: dict[str, int] = {}
    for held_out, tr_name, va_name, te_name in LOAO_FOLDS:
        train_ancs = set(LOAO_ANCESTRIES) - {held_out}
        for split_key, src_df, allowed in (
            (tr_name, h_tr, train_ancs),
            (va_name, h_va, train_ancs),
            (te_name, h_te, {held_out}),
        ):
            sdf = _subset(src_df, allowed).drop("row_id").with_row_index("row_id").select(cols)
            sdf.write_parquet(SLB_DIR / f"pairs_{split_key}.parquet")
            counts[f"pairs_{split_key}"] = len(sdf)
    return counts


def evaluate_loao_fold(
    preds: pl.DataFrame | np.ndarray,
    split: str,
) -> dict[str, Any]:
    """Score predictions on one LOAO split using the 4-axis shortcut-resistant scorer."""
    build_loao_splits(force=False)
    df = load_split(split)
    anc_path = SLB_DIR / "human_context_ancestry.parquet"
    anc_df = pl.read_parquet(anc_path) if anc_path.exists() else infer_context_ancestry()
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    res = evaluate_df(df, preds, split_name=split)
    present_ancs = sorted({ctx_map.get(c, "Unmapped") for c in df["context"].unique().to_list()} & set(LOAO_ANCESTRIES))
    if len(present_ancs) == 1:
        anc = present_ancs[0]
        h = res["species"].get("human", res["headline"])
        anc_summary = {anc: dict(h)}
    else:
        anc_summary = {}
        if isinstance(preds, np.ndarray):
            p_arr = np.asarray(preds, dtype=np.float64)
        else:
            p_arr = df.select("row_id").join(preds.select(["row_id", pl.col("pred").cast(pl.Float64)]), on="row_id", how="left")["pred"].to_numpy()
        for anc in present_ancs:
            m = np.array([ctx_map.get(c, "Unmapped") == anc for c in df["context"].to_list()], dtype=bool)
            if m.sum() == 0:
                continue
            sub_df = df.filter(pl.Series(m)).drop("row_id").with_row_index("row_id")
            sub_r = evaluate_df(sub_df, p_arr[m], split_name=f"{split}_{anc}")
            anc_summary[anc] = dict(sub_r["species"].get("human", sub_r["headline"]))

    metrics = ("sl_score", "pathway", "polarity", "context", "paralog", "auroc", "mf_auroc", "auprc", "lift_1pct", "spearman")
    headline: dict[str, Any] = {}
    for m in metrics:
        vals = [anc_summary[a][m] for a in sorted(anc_summary) if np.isfinite(anc_summary[a].get(m, float("nan")))]
        headline[m] = float(np.mean(vals)) if vals else float("nan")
    headline.update(axis_summary(headline))

    return {
        "split": split,
        "headline": headline,
        "ancestries": anc_summary,
        "n_screens": res["n_screens"],
        "screens": res["screens"],
    }


def combine_loao_folds(fold_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the 3 held-out ancestry folds (AFR, EAS, EUR) into one LOAO summary."""
    metrics = ("sl_score", "pathway", "polarity", "context", "paralog", "auroc", "mf_auroc", "auprc", "lift_1pct", "spearman")
    ancestries: dict[str, dict[str, Any]] = {}
    all_screens: dict[str, dict[str, Any]] = {}
    for anc in LOAO_ANCESTRIES:
        if anc not in fold_results:
            continue
        fr = fold_results[anc]
        if anc in fr.get("ancestries", {}):
            ancestries[anc] = fr["ancestries"][anc]
        all_screens.update(fr.get("screens", {}))

    present = [a for a in LOAO_ANCESTRIES if a in ancestries]
    headline: dict[str, Any] = {}
    for m in metrics:
        vals = [ancestries[a][m] for a in present if np.isfinite(ancestries[a].get(m, float("nan")))]
        headline[m] = float(np.mean(vals)) if vals else float("nan")
    headline.update(axis_summary(headline))

    # Pathway needs non-paralog SL depth and Context needs multi-context studies, neither of which the
    # AFR/EAS folds carry, so cross-ancestry gaps are reported on the axes every fold shares.
    def _matched(anc: str) -> float:
        vals = [
            ancestries[anc][k] for k in LOAO_MATCHED_AXES if np.isfinite(ancestries[anc].get(k, float("nan")))
        ]
        return float(np.mean(vals)) if vals else float("nan")

    gaps: dict[str, float] = {}
    if "EUR" in ancestries:
        for anc in ("AFR", "EAS"):
            if anc in ancestries:
                gaps[f"{anc}-EUR"] = _matched(anc) - _matched("EUR")

    return {
        "split": "loao_3fold",
        "headline": headline,
        "ancestries": ancestries,
        "matched_axis_gaps": gaps,
        "n_screens": len(all_screens),
        "screens": all_screens,
    }
