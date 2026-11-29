"""Leave-One-Ancestry-Out (LOAO) baseline suite for SLB 1 (controls + SynLeaF frontier baseline)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sl.ancestry import build_loao_splits, evaluate_loao
from sl.data import DATA_DIR, REPO_ROOT, load_split
from sl.eval import RESULTS_DIR
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges


def _save_loao(name: str, track: str, res: dict[str, Any], family: str, notes: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "name": name,
        "track": track,
        "family": family,
        "notes": notes,
        **res,
    }
    p = RESULTS_DIR / f"{name}_{track}.json"
    p.write_text(json.dumps(out, indent=2))
    return p


def _score_bio_prior_human(df: pl.DataFrame) -> np.ndarray:
    ga = df["gene_a"].to_list()
    gb = df["gene_b"].to_list()
    genes = sorted(set(ga) | set(gb))
    g2i = {g: i for i, g in enumerate(genes)}
    _, embs = load_gene_embeddings("human", ["esmc_6b"], genes=genes)
    E = embs.get("esmc_6b")
    para = load_pair_edges("human", "paralog")
    ppi = load_pair_edges("human", "ppi")
    go = load_gene_sets("human", "go")
    s = np.zeros(len(df), dtype=np.float64)
    for idx, (a, b) in enumerate(zip(ga, gb)):
        k = (a, b) if a < b else (b, a)
        p_id = para.get(k, 0.0)
        p_ppi = ppi.get(k, 0.0)
        sa, sb = go.get(a, set()), go.get(b, set())
        go_jac = len(sa & sb) / max(len(sa | sb), 1) if (sa and sb) else 0.0
        esm_cos = float(np.dot(E[g2i[a]], E[g2i[b]])) if E is not None else 0.0
        s[idx] = 2.0 * p_id + 1.0 * p_ppi + 1.0 * go_jac + 1.0 * max(0.0, esm_cos)
    return s


def _score_x0_basal(df: pl.DataFrame) -> np.ndarray:
    x0 = np.load(DATA_DIR / "x0_human.npz", allow_pickle=True)
    x0_ids = {str(x): i for i, x in enumerate(x0["ids"])}
    ex_g = {str(g): i for i, g in enumerate(x0["expression_genes"])}
    ex_v = x0["expression_values"]
    ex_mean = np.nanmean(ex_v, axis=0)

    dep_obs = pl.read_parquet(DATA_DIR / "outcomes" / "depmap_26q1" / "obs.parquet")
    strip_to_id: dict[str, str] = {}
    for row in dep_obs.iter_rows(named=True):
        mid = row["ModelID"]
        for col in ("ModelID", "CellLineName", "StrippedCellLineName", "cell"):
            v = row.get(col)
            if v:
                strip_to_id[re.sub(r"[^A-Z0-9]", "", str(v).upper())] = mid

    out = np.zeros(len(df), dtype=np.float64)
    for i, (ctx, a, b) in enumerate(zip(df["context"].to_list(), df["gene_a"].to_list(), df["gene_b"].to_list())):
        ia, ib = ex_g.get(a, -1), ex_g.get(b, -1)
        if ia < 0 or ib < 0:
            continue
        ci = -1
        if "|ACH-" in ctx and ctx.split("|")[1] in x0_ids:
            ci = x0_ids[ctx.split("|")[1]]
        else:
            k = re.sub(r"[^A-Z0-9]", "", ctx.split("|")[0].upper())
            mid = strip_to_id.get(k)
            if mid in x0_ids:
                ci = x0_ids[mid]
        if ci >= 0 and np.isfinite(ex_v[ci, ia]) and np.isfinite(ex_v[ci, ib]):
            out[i] = float(min(ex_v[ci, ia], ex_v[ci, ib]))
        elif np.isfinite(ex_mean[ia]) and np.isfinite(ex_mean[ib]):
            out[i] = float(min(ex_mean[ia], ex_mean[ib]))
    return out


def _fmt(tag: str, res: dict[str, Any]) -> str:
    hl = res["headline"]
    ancs = " | ".join(
        f"{a}={d['auroc']:.3f}(MF={d['mf_auroc']:.3f},L1={d['lift_1pct']:.1f}x)"
        for a, d in sorted(res["ancestries"].items())
    )
    return (
        f"{tag:32s} | Macro={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
        f"NP={hl['nonpara_auroc']:.4f} L1={hl['lift_1pct']:.2f}x | {ancs}"
    )


def run_controls_loao() -> None:
    build_loao_splits(force=False)
    rng = np.random.default_rng(0)
    for track, te_split in (
        ("loao_eur_to_noneur", "loao_noneur_test"),
        ("loao_eas_to_other", "loao_other_test"),
    ):
        te = load_split(te_split)
        print(f"\n=== LOAO CONTROLS: {track} ({te_split}, n={len(te):,d}) ===")
        for name, fam, notes, preds in (
            ("random", "control", "Gaussian random", rng.standard_normal(len(te))),
            ("single_fitness_only", "control", "-(fit_a + fit_b)", -(te["fit_a"].fill_null(0.0).to_numpy() + te["fit_b"].fill_null(0.0).to_numpy())),
            ("bio_prior", "control", "Paralog + PPI + GO Jaccard + ESM-C 6B cosine", _score_bio_prior_human(te)),
            ("x0_basal_expr", "control", "Cell-line basal min(expr_A(c), expr_B(c)) from x0_human.npz", _score_x0_basal(te)),
        ):
            res = evaluate_loao(preds, split=te_split)
            _save_loao(name, track, res, fam, notes)
            print(_fmt(name, res))


def run_synleaf_loao() -> None:
    """Evaluate frontier CV3/X-Species leader SynLeaF strictly on Leave-One-Ancestry-Out splits."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    import models.synleaf as slf

    t0 = time.perf_counter()
    build_loao_splits(force=False)
    all_splits = {
        k: load_split(k)
        for k in (
            "loao_eur_train", "loao_eur_val", "loao_noneur_test",
            "loao_eas_train", "loao_eas_val", "loao_other_test",
        )
    }
    universe = slf.load_bio_universe(all_splits)

    for track, tr_split, va_split, te_split, seed in (
        ("loao_eur_to_noneur", "loao_eur_train", "loao_eur_val", "loao_noneur_test", 42),
        ("loao_eas_to_other", "loao_eas_train", "loao_eas_val", "loao_other_test", 101),
    ):
        tr_df = load_split(tr_split)
        va_df = load_split(va_split)
        te_df = load_split(te_split)
        print(f"\n=== SYNLEAF LOAO: {track} (tr={len(tr_df):,d}, va={len(va_df):,d}, te={len(te_df):,d}) ===")
        graph = slf.build_track_graph(universe, train_df=tr_df, active_species=("human",), seed=seed)
        pool = slf.build_training_pool(tr_df, universe, graph, max_neg_per_pos=7, seed=seed)
        model, alpha, _ = slf.train_synleaf_track(
            track_name=track.upper(),
            universe=universe,
            graph=graph,
            pool=pool,
            val_df=va_df,
            species_weights={"human": 1.0},
            epochs=14,
            triplets_per_epoch=12_288 if len(tr_df) > 50_000 else 6_144,
            triplet_batch=512,
            seed=seed,
        )
        sym = slf.verify_symmetry(model, te_df.head(1024), universe, graph, alpha)
        ia, ib, f = slf.extract_pair_data(te_df, universe, graph, swap_ab=False)
        lg, ep = slf.predict_batched(model, graph, ia, ib, f)
        preds = lg + alpha * ep
        res = evaluate_loao(preds, split=te_split)
        res["symmetry_max_diff"] = float(sym)
        _save_loao(
            "synleaf",
            track,
            res,
            family="PoE-VAE + RGCN",
            notes=f"SynLeaF trained strictly on {tr_split}, validated on {va_split}, zero-shot tested on {te_split}.",
        )
        print(_fmt(f"synleaf (sym={sym:.1e})", res))
    print(f"\nLOAO SynLeaF finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    run_controls_loao()
    run_synleaf_loao()
