"""Genetically inferred human cell-line ancestry and Leave-One-Ancestry-Out (LOAO) SLB 1 tracks.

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
import scipy.sparse as sp

from sl.data import DATA_DIR, SLB_DIR, ensure_data_links, load_split
from sl.eval import _eval_screen, _weighted_avg, fast_auroc

ECLA_PATH = Path(__file__).resolve().parent / "ancestry_ecla.csv.gz"
SUPERPOPS = ("EUR", "EAS", "AFR", "SAS", "AMR")
DOMINANT_THRESHOLD = 0.50

# Documented Cell Model Passports / Cellosaurus fallback only for well-characterized lines absent from ECLA
_KNOWN_NON_ECLA_ANCESTRY: dict[str, str] = {
    "HSC5": "EAS",  # Japanese squamous cell carcinoma (JCRB1016)
    "PC9": "EAS",   # Japanese lung adenocarcinoma (ECACC 90071810)
}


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
    cols = dep.columns
    if "RRID" not in cols:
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
    """Return genetically inferred ancestry table for SLB 1 human cell-line contexts."""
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
    """Build strict CV3 x Ancestry-Disjoint Leave-One-Ancestry-Out (LOAO) human splits.

    Tracks:
      1. `loao_eur_to_noneur`: train/val strictly on EUR human screens -> test zero-shot on unseen-gene EAS + AFR.
      2. `loao_eas_to_other`:  train/val strictly on EAS human screens -> test zero-shot on unseen-gene EUR + AFR.
    """
    ensure_data_links()
    out_names = (
        "pairs_loao_eur_train.parquet",
        "pairs_loao_eur_val.parquet",
        "pairs_loao_noneur_test.parquet",
        "pairs_loao_eas_train.parquet",
        "pairs_loao_eas_val.parquet",
        "pairs_loao_other_test.parquet",
    )
    if not force and all((SLB_DIR / fn).exists() for fn in out_names):
        return {Path(fn).stem: pl.scan_parquet(SLB_DIR / fn).select(pl.len()).collect().item() for fn in out_names}

    anc_df = infer_context_ancestry()
    anc_df.write_parquet(SLB_DIR / "human_context_ancestry.parquet")
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    def _subset(split_name: str, allowed: set[str]) -> pl.DataFrame:
        df = load_split(split_name, species="human")
        keep = [ctx_map.get(c, "Unmapped") in allowed for c in df["context"].to_list()]
        return (
            df.filter(pl.Series(keep))
            .drop("row_id")
            .with_row_index("row_id")
        )

    splits = {
        "pairs_loao_eur_train": _subset("train", {"EUR"}),
        "pairs_loao_eur_val": _subset("val", {"EUR"}),
        "pairs_loao_noneur_test": _subset("test", {"EAS", "AFR"}),
        "pairs_loao_eas_train": _subset("train", {"EAS"}),
        "pairs_loao_eas_val": _subset("val", {"EAS"}),
        "pairs_loao_other_test": _subset("test", {"EUR", "AFR"}),
    }
    counts: dict[str, int] = {}
    for stem, sdf in splits.items():
        sdf.write_parquet(SLB_DIR / f"{stem}.parquet")
        counts[stem] = len(sdf)
    return counts


def evaluate_loao(
    preds: pl.DataFrame | np.ndarray,
    split: str = "loao_noneur_test",
) -> dict[str, Any]:
    """Score predictions on a Leave-One-Ancestry-Out split with per-ancestry & macro headlines."""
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

    # Headline = equal-weight macro-average across present ancestry groups (so AFR is not drowned by EAS/EUR)
    present_ancs = sorted(anc_summary.keys())
    headline = {
        m: float(np.nanmean([anc_summary[a][m] for a in present_ancs])) if present_ancs else float("nan")
        for m in metrics
    }
    # Also include pooled screen-weighted average across all test screens in this split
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


def ancestry_breakdown_from_result(result: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Compute genetically inferred EUR/EAS/AFR summary from any existing CV3 or X-Species result dict."""
    anc_path = SLB_DIR / "human_context_ancestry.parquet"
    anc_df = pl.read_parquet(anc_path) if anc_path.exists() else infer_context_ancestry()
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    by_anc: dict[str, list[dict[str, float]]] = {}
    for k, s in result.get("screens", {}).items():
        if not k.startswith("human:"):
            continue
        ctx = k.split(":", 2)[2]
        anc = ctx_map.get(ctx, "Unmapped")
        if anc in ("EUR", "EAS", "AFR"):
            by_anc.setdefault(anc, []).append(s)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    out: dict[str, dict[str, float]] = {}
    for anc, sc_list in sorted(by_anc.items()):
        weights = [float(np.sqrt(s["pos"])) for s in sc_list]
        out[anc] = {
            **{m: _weighted_avg([(s[m], w) for s, w in zip(sc_list, weights)]) for m in metrics},
            "n_screens": len(sc_list),
            "pos": int(sum(s["pos"] for s in sc_list)),
        }
    return out


def build_msk_paralog_clinical_pairs(
    msk_dir: Path = Path("/home/abiome/projects/slp/data/evo/msk_impact"),
    clin_path: Path = Path("/home/abiome/projects/slp/data/evo/_raw/cbio_msk_impact_50k_2026/data_clinical_patient.txt"),
    min_exp: float = 1.5,
) -> pl.DataFrame | None:
    """Compute ancestry-stratified clinical paralog biallelic co-inactivation depletion from MSK-IMPACT 50K.

    Controls for `(cancer_type, gene_panel, alteration_burden_bin)` via exact stratified
    hypergeometric expectation and excludes cis-chromosomal pairs.
    """
    if not (msk_dir / "inact.npz").exists() or not clin_path.exists():
        return None

    units = pl.read_parquet(msk_dir / "units.parquet")
    genes = pl.read_parquet(msk_dir / "genes.parquet")
    X = sp.load_npz(msk_dir / "inact.npz").tocsr().astype(np.float64)
    pat_anc: dict[str, str] = {}
    with clin_path.open("r", encoding="utf-8") as fh:
        lines = (ln for ln in fh if not ln.startswith("#"))
        reader = csv.DictReader(lines, delimiter="\t")
        for row in reader:
            pid = str(row.get("PATIENT_ID") or "").strip()
            al = str(row.get("ANCESTRY_LABEL") or "Unknown").strip()
            if al in ("nonASJ-EUR", "ASJ-EUR"):
                al = "EUR"
            if pid:
                pat_anc[pid] = al
    anc_arr = np.array([pat_anc.get(str(p), "Unknown") for p in units["patient"].to_list()], dtype=object)

    # Restrict strictly to trans-chromosomal paralog pairs (biologically calibrated on CRISPR SL: AUROC ~0.67)
    g_names = genes["gene"].to_numpy()
    g_chr = genes["chrom"].to_numpy()
    g2i = {g: i for i, g in enumerate(g_names)}
    para_df = pl.read_parquet(DATA_DIR / "features" / "paralog_ensembl.parquet").filter(pl.col("species") == "human")
    para_idx: set[tuple[int, int]] = set()
    for a, b in zip(para_df["gene_a"].to_list(), para_df["gene_b"].to_list()):
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and g_chr[ia] != g_chr[ib]:
            para_idx.add((min(ia, ib), max(ia, ib)))
    if not para_idx:
        return None
    pi_arr = np.array([p[0] for p in sorted(para_idx)], dtype=np.int32)
    pj_arr = np.array([p[1] for p in sorted(para_idx)], dtype=np.int32)

    strata_list = [
        f"{c}|{p}|{b}"
        for c, p, b in zip(units["cancer"].to_list(), units["panel"].to_list(), units["b_inact"].to_list())
    ]
    rows: list[dict[str, Any]] = []
    for grp in ("EUR", "ADMIX_OTHER", "EAS", "AFR", "SAS"):
        idx = np.flatnonzero(anc_arr == grp)
        if len(idx) < 50:
            continue
        sub_X = X[idx]
        obs_mat = (sub_X.T @ sub_X).toarray()
        obs = obs_mat[pi_arr, pj_arr]
        exp = np.zeros(len(pi_arr), dtype=np.float64)
        var = np.zeros(len(pi_arr), dtype=np.float64)
        by_st: dict[str, list[int]] = {}
        for local_i, orig_i in enumerate(idx):
            by_st.setdefault(strata_list[int(orig_i)], []).append(local_i)
        for r_list in by_st.values():
            ns = len(r_list)
            if ns < 2:
                continue
            c = np.asarray(sub_X[r_list].sum(axis=0)).ravel()
            ca, cb = c[pi_arr], c[pj_arr]
            exp += (ca * cb) / ns
            var += (ca * (ns - ca) * cb * (ns - cb)) / (ns * ns * (ns - 1.0))
        z = (obs - exp) / np.sqrt(np.maximum(var, 1e-9))
        for k_i in range(len(pi_arr)):
            if exp[k_i] >= min_exp:
                a, b = str(g_names[pi_arr[k_i]]), str(g_names[pj_arr[k_i]])
                if a > b:
                    a, b = b, a
                rows.append({
                    "ancestry": grp,
                    "gene_a": a,
                    "gene_b": b,
                    "n_patients": int(len(idx)),
                    "obs": int(obs[k_i]),
                    "exp": float(exp[k_i]),
                    "z_inact": float(z[k_i]),
                    "depleted": int(z[k_i] <= -1.5),
                })
    return pl.DataFrame(rows) if rows else None


def evaluate_msk_clinical_paralog(
    pair_scores: dict[tuple[str, str], float],
    msk_df: pl.DataFrame | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate predicted human SL scores against ancestry-stratified MSK-IMPACT clinical paralog depletion."""
    if msk_df is None:
        msk_df = build_msk_paralog_clinical_pairs()
    if msk_df is None or msk_df.height == 0:
        return {}
    out: dict[str, dict[str, float]] = {}
    for (anc,), grp in msk_df.group_by(["ancestry"], maintain_order=True):
        ys, zs, scs = [], [], []
        for a, b, dep, zv in zip(
            grp["gene_a"].to_list(), grp["gene_b"].to_list(), grp["depleted"].to_list(), grp["z_inact"].to_list()
        ):
            k = (a, b) if a < b else (b, a)
            if k in pair_scores and np.isfinite(pair_scores[k]):
                ys.append(int(dep))
                zs.append(float(-zv))
                scs.append(float(pair_scores[k]))
        if len(scs) < 10:
            continue
        ya, za, sa = np.asarray(ys), np.asarray(zs), np.asarray(scs)
        auc = fast_auroc(ya, sa) if ya.sum() >= 3 and (len(ya) - ya.sum()) >= 5 else float("nan")
        from scipy.stats import spearmanr
        rho = float(spearmanr(sa, za).statistic)
        out[str(anc)] = {
            "n_pairs": len(scs),
            "n_depleted": int(ya.sum()),
            "depletion_auroc": auc,
            "depletion_spearman": rho if np.isfinite(rho) else 0.0,
        }
    return out
