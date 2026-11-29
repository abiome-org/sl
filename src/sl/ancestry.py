"""Genetically inferred human cell-line ancestry and 3-fold Leave-One-Ancestry-Out (LOAO) SLB splits.

Ancestry proportions come from SNP-array ADMIXTURE estimates across 1,393 CCLE/COSMIC cell lines:
  Dutil et al. (2019), "An Interactive Resource to Probe Genetic Diversity and Estimated Ancestry
  in Cancer Cell Lines", Cancer Research 79(7):1263-1273 (PMC6445736).
"""

from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sl.data import DATA_DIR, SLB_DIR, ensure_data_links, load_split
from sl.eval import _eval_screen, _weighted_avg

ECLA_PATH = Path(__file__).resolve().parent / "ancestry_ecla.csv.gz"
SUPERPOPS = ("EUR", "EAS", "AFR", "SAS", "AMR")
LOAO_ANCESTRIES = ("AFR", "EAS", "EUR")
DOMINANT_THRESHOLD = 0.50

# Documented Cellosaurus origins for well-characterized lines absent from ECLA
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
    """Return genetically inferred ancestry table for SLB human cell-line contexts."""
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


def build_loao_splits(force: bool = False) -> dict[str, int]:
    """Build 3-fold CV3 x Ancestry-Disjoint Leave-One-Ancestry-Out (LOAO) human splits.

    Each fold holds out one ancestry group (`AFR`, `EAS`, or `EUR`) for testing on unseen
    gene families, while training and validating strictly on the remaining two ancestries.
    """
    ensure_data_links()
    out_names = [f"pairs_{name}.parquet" for _, tr, va, te in LOAO_FOLDS for name in (tr, va, te)]
    if not force and all((SLB_DIR / fn).exists() for fn in out_names):
        return {Path(fn).stem: pl.scan_parquet(SLB_DIR / fn).select(pl.len()).collect().item() for fn in out_names}

    anc_df = infer_context_ancestry()
    anc_df.write_parquet(SLB_DIR / "human_context_ancestry.parquet")
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    def _subset(split_name: str, allowed: set[str]) -> pl.DataFrame:
        df = load_split(split_name, species="human")
        keep = [ctx_map.get(c, "Unmapped") in allowed for c in df["context"].to_list()]
        return df.filter(pl.Series(keep)).drop("row_id").with_row_index("row_id")

    counts: dict[str, int] = {}
    for held_out, tr_name, va_name, te_name in LOAO_FOLDS:
        train_ancs = set(LOAO_ANCESTRIES) - {held_out}
        for split_key, src_split, allowed in (
            (tr_name, "train", train_ancs),
            (va_name, "val", train_ancs),
            (te_name, "test", {held_out}),
        ):
            sdf = _subset(src_split, allowed)
            sdf.write_parquet(SLB_DIR / f"pairs_{split_key}.parquet")
            counts[f"pairs_{split_key}"] = len(sdf)
    return counts


def evaluate_loao_fold(
    preds: pl.DataFrame | np.ndarray,
    split: str,
) -> dict[str, Any]:
    """Score predictions on one LOAO split (single held-out ancestry or train/val fold)."""
    build_loao_splits(force=False)
    df = load_split(split)
    anc_path = SLB_DIR / "human_context_ancestry.parquet"
    anc_df = pl.read_parquet(anc_path) if anc_path.exists() else infer_context_ancestry()
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    if isinstance(preds, np.ndarray):
        if len(preds) != len(df):
            raise ValueError(f"Expected {len(df)} predictions, got {len(preds)}")
        pred_arr = np.asarray(preds, dtype=np.float64)
    else:
        joined = df.select("row_id").join(
            preds.select(["row_id", pl.col("pred").cast(pl.Float64)]),
            on="row_id",
            how="left",
        )
        pred_arr = joined["pred"].to_numpy()
        med = float(np.nanmedian(pred_arr)) if np.isfinite(pred_arr).any() else 0.0
        pred_arr = np.nan_to_num(pred_arr, nan=med, posinf=1e6, neginf=-1e6)
    pred_arr = np.nan_to_num(pred_arr, nan=0.0, posinf=1e6, neginf=-1e6)

    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    screens: dict[str, dict[str, float]] = {}
    by_anc: dict[str, list[dict[str, float]]] = {}

    for (sp_name, src, ctx), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(
            y_all[idx], pred_arr[idx], epi_all[idx], fa_all[idx], fb_all[idx], para_all[idx]
        )
        if res is not None:
            anc = ctx_map.get(ctx, "Unmapped")
            res["ancestry"] = anc
            screens[f"{sp_name}:{src}:{ctx}"] = res
            by_anc.setdefault(anc, []).append(res)

    anc_summary: dict[str, dict[str, float]] = {}
    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    for anc, sc_list in sorted(by_anc.items()):
        weights = [float(np.sqrt(s["pos"])) for s in sc_list]
        anc_summary[anc] = {
            **{m: _weighted_avg([(s[m], w) for s, w in zip(sc_list, weights)]) for m in metrics},
            "n_screens": len(sc_list),
            "pos": int(sum(s["pos"] for s in sc_list)),
        }

    present_ancs = sorted(anc_summary.keys())
    headline: dict[str, float] = {}
    for m in metrics:
        vals = [anc_summary[a][m] for a in present_ancs if np.isfinite(anc_summary[a][m])]
        headline[m] = float(np.mean(vals)) if vals else float("nan")
    all_sc = list(screens.values())
    all_w = [float(np.sqrt(s["pos"])) for s in all_sc]
    pooled = {m: _weighted_avg([(s[m], w) for s, w in zip(all_sc, all_w)]) for m in metrics}

    return {
        "split": split,
        "headline": headline,
        "pooled": pooled,
        "ancestries": anc_summary,
        "n_screens": len(screens),
        "screens": screens,
    }


def combine_loao_folds(fold_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the 3 held-out ancestry folds (`AFR`, `EAS`, `EUR`) into one LOAO summary."""
    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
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
    headline: dict[str, float] = {}
    for m in metrics:
        vals = [ancestries[a][m] for a in present if np.isfinite(ancestries[a][m])]
        headline[m] = float(np.mean(vals)) if vals else float("nan")
    all_sc = list(all_screens.values())
    all_w = [float(np.sqrt(s["pos"])) for s in all_sc]
    pooled = {m: _weighted_avg([(s[m], w) for s, w in zip(all_sc, all_w)]) for m in metrics}

    return {
        "split": "loao_3fold",
        "headline": headline,
        "pooled": pooled,
        "ancestries": ancestries,
        "n_screens": len(all_screens),
        "screens": all_screens,
    }
