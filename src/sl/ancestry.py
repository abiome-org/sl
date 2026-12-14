"""Human cell-line ancestry assignments and 3-fold Leave-One-Ancestry-Out (LOAO) splits.

Ancestry proportions come from SNP-array ADMIXTURE estimates across 1,393 CCLE/COSMIC cell lines:
  Dutil et al. (2019), "An Interactive Resource to Probe Genetic Diversity and Estimated Ancestry
  in Cancer Cell Lines", Cancer Research 79(7):1263-1273 (PMC6445736).

Two cell lines without an ECLA match use reported Cellosaurus assignments. Their
proportions are unknown. The LOAO track holds out one assigned ancestry at a time
on double-CRISPR screens, including interference as well as knockout assays.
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
from sl.eval import AXES, RESULT_SPLITS, aligned_predictions, axis_summary, evaluate_df

ECLA_PATH = Path(__file__).resolve().parent / "ancestry_ecla.csv.gz"
SUPERPOPS = ("EUR", "EAS", "AFR", "SAS", "AMR")
LOAO_ANCESTRIES = ("AFR", "EAS", "EUR")
# Predefined gap metrics. Only axes supported in all three folds contribute.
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
    """Return ancestry, assignment source and available proportions for each context."""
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


def aggregate_loao_bootstrap(result, blocks, return_bootstrap):
    """Average corresponding orthogroup draws across ancestries or folds for each metric."""
    blocks = tuple(blocks)
    result["bootstrap_axis_counts"] = {}
    result["bootstrap_fold_support"] = {}
    for key in ("sl_score", *AXES):
        draws = np.asarray([b["bootstrap_sl_scores"] if key == "sl_score" else b["bootstrap_axes"][key]
                            for b in blocks], dtype=float)
        counts = np.isfinite(draws).sum(axis=0)
        macro = np.divide(np.nansum(draws, axis=0), counts,
                          out=np.full(draws.shape[1], np.nan), where=counts > 0)
        finite = macro[np.isfinite(macro)]
        result["bootstrap_fold_support"][key] = np.bincount(counts, minlength=len(blocks) + 1).tolist()
        if key in AXES:
            result["bootstrap_axis_counts"][key] = len(finite)
        if finite.size:
            result["headline"][f"{key}_ci95"] = np.quantile(finite, [0.025, 0.975]).tolist()
        if return_bootstrap:
            if key == "sl_score":
                result["bootstrap_sl_scores"] = macro.tolist()
            else:
                result.setdefault("bootstrap_axes", {})[key] = macro.tolist()


def evaluate_loao_fold(
    preds: pl.DataFrame | np.ndarray,
    split: str,
    *,
    boot: int = 0,
    seed: int = 0,
    bootstrap_groups: np.ndarray | None = None,
    return_bootstrap: bool = False,
    distinct_groups: bool = False,
) -> dict[str, Any]:
    """Score predictions on one LOAO split using the 4-axis shortcut-resistant scorer."""
    df = load_split(split)
    anc_path = SLB_DIR / "human_context_ancestry.parquet"
    anc_df = pl.read_parquet(anc_path) if anc_path.exists() else infer_context_ancestry(df["context"].unique().to_list())
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    if boot and bootstrap_groups is None:
        cols = ("og_a", "og_b") if "og_a" in df.columns else ("fam_a", "fam_b")
        bootstrap_groups = np.unique(np.concatenate([df[c].to_numpy() for c in cols]))
    present_ancs = sorted({ctx_map.get(c, "Unmapped") for c in df["context"].unique().to_list()} & set(LOAO_ANCESTRIES))
    p_arr = aligned_predictions(df, preds)
    res = evaluate_df(df, p_arr, split_name=split, boot=boot if len(present_ancs) == 1 else 0,
                      seed=seed, bootstrap_groups=bootstrap_groups, return_bootstrap=boot > 0,
                      distinct_groups=distinct_groups)
    samples = []
    if len(present_ancs) == 1:
        anc = present_ancs[0]
        h = res["species"].get("human", res["headline"])
        anc_summary = {anc: dict(h)}
        if boot:
            samples.append(res)
    else:
        anc_summary = {}
        for anc in present_ancs:
            m = np.array([ctx_map.get(c, "Unmapped") == anc for c in df["context"].to_list()], dtype=bool)
            if m.sum() == 0:
                continue
            sub_df = df.filter(pl.Series(m)).drop("row_id").with_row_index("row_id")
            sub_r = evaluate_df(sub_df, p_arr[m], split_name=f"{split}_{anc}", boot=boot, seed=seed,
                                bootstrap_groups=bootstrap_groups, return_bootstrap=boot > 0,
                                distinct_groups=distinct_groups)
            anc_summary[anc] = dict(sub_r["species"].get("human", sub_r["headline"]))
            if boot:
                samples.append(sub_r)

    metrics = ("sl_score", "pathway", "polarity", "context", "paralog", "auroc", "mf_auroc", "auprc", "lift_1pct", "spearman")
    headline: dict[str, Any] = {}
    for m in metrics:
        vals = [anc_summary[a][m] for a in sorted(anc_summary) if np.isfinite(anc_summary[a].get(m, float("nan")))]
        headline[m] = float(np.mean(vals)) if vals else float("nan")
    headline.update(axis_summary(headline))

    result = {
        "split": split,
        "headline": headline,
        "ancestries": anc_summary,
        "n_screens": res["n_screens"],
        "screens": res["screens"],
    }
    if samples:
        for anc, sample in zip(present_ancs, samples, strict=True):
            anc_summary[anc]["bootstrap_axis_counts"] = {
                k: int(np.isfinite(v).sum()) for k, v in sample["bootstrap_axes"].items()
            }
        aggregate_loao_bootstrap(result, samples, return_bootstrap)
    return result


def combine_loao_folds(fold_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the 3 held-out ancestry folds (AFR, EAS, EUR) into one LOAO summary."""
    if set(fold_results) != set(LOAO_ANCESTRIES) or any(
        set(fr["ancestries"]) != {anc} for anc, fr in fold_results.items()
    ):
        raise ValueError("LOAO requires one held-out fold for each of AFR, EAS and EUR")
    if all(fr["split"] == f"loao_{anc.lower()}_target_val" for anc, fr in fold_results.items()):
        split = "val"
    elif all(fr["split"] == f"loao_{anc.lower()}_test" for anc, fr in fold_results.items()):
        split = "test"
    else:
        raise ValueError("LOAO requires matching validation or test folds")
    metrics = ("sl_score", "pathway", "polarity", "context", "paralog", "auroc", "mf_auroc", "auprc", "lift_1pct", "spearman")
    ancestries: dict[str, dict[str, Any]] = {}
    all_screens: dict[str, dict[str, Any]] = {}
    for anc in LOAO_ANCESTRIES:
        fr = fold_results[anc]
        ancestries[anc] = fr["ancestries"][anc]
        all_screens.update(fr.get("screens", {}))

    present = [a for a in LOAO_ANCESTRIES if a in ancestries]
    headline: dict[str, Any] = {}
    for m in metrics:
        vals = [ancestries[a][m] for a in present if np.isfinite(ancestries[a].get(m, float("nan")))]
        headline[m] = float(np.mean(vals)) if vals else float("nan")
    headline.update(axis_summary(headline))

    common = [k for k in LOAO_MATCHED_AXES if all(np.isfinite(ancestries[a].get(k, np.nan)) for a in present)]

    def _matched(anc: str) -> float:
        vals = [ancestries[anc][k] for k in common]
        return float(np.mean(vals)) if vals else float("nan")

    gaps: dict[str, float] = {}
    if "EUR" in ancestries:
        for anc in ("AFR", "EAS"):
            if anc in ancestries:
                gaps[f"{anc}-EUR"] = _matched(anc) - _matched("EUR")

    return {
        "split": RESULT_SPLITS[split]["loao"],
        "headline": headline,
        "ancestries": ancestries,
        "matched_axes": common,
        "matched_axis_gaps": gaps,
        "n_screens": len(all_screens),
        "screens": all_screens,
    }
