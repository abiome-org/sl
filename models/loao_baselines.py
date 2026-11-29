"""3-fold Leave-One-Ancestry-Out (LOAO) baseline suite for SLB (controls + frontier families)."""

from __future__ import annotations

import argparse
import re
import sys
import time
from typing import Any

import numpy as np
import polars as pl

from sl.ancestry import LOAO_FOLDS, build_loao_splits, combine_loao_folds, evaluate_loao_fold
from sl.data import DATA_DIR, REPO_ROOT, load_split
from sl.eval import save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges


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
        f"{a}={d['auroc']:.3f}(MF={d['mf_auroc']:.3f})"
        for a, d in sorted(res["ancestries"].items())
    )
    return (
        f"{tag:24s} | Macro={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
        f"L1={hl['lift_1pct']:.2f}x rho={hl['spearman']:.4f} | {ancs}"
    )


def _all_loao_splits() -> dict[str, pl.DataFrame]:
    build_loao_splits(force=False)
    out: dict[str, pl.DataFrame] = {}
    for _, tr, va, te in LOAO_FOLDS:
        for name in (tr, va, te):
            out[name] = load_split(name)
    return out


def run_controls_loao() -> None:
    build_loao_splits(force=False)
    rng = np.random.default_rng(0)
    ctrl_folds: dict[str, dict[str, Any]] = {
        k: {} for k in ("random", "single_fitness_only", "bio_prior", "x0_basal_expr")
    }
    for held_out, _, _, te_split in LOAO_FOLDS:
        te = load_split(te_split)
        preds_map = {
            "random": rng.standard_normal(len(te)),
            "single_fitness_only": -(te["fit_a"].fill_null(0.0).to_numpy() + te["fit_b"].fill_null(0.0).to_numpy()),
            "bio_prior": _score_bio_prior_human(te),
            "x0_basal_expr": _score_x0_basal(te),
        }
        for name, preds in preds_map.items():
            ctrl_folds[name][held_out] = evaluate_loao_fold(preds, split=te_split)

    meta = {
        "random": ("control", "—", "Gaussian random scores"),
        "single_fitness_only": ("control", "—", "-(fit_a + fit_b)"),
        "bio_prior": ("control", "—", "Paralog + PPI + GO Jaccard + ESM-C 6B cosine"),
        "x0_basal_expr": ("control", "—", "Zero-SL cell-line basal min(expr_A(c), expr_B(c)) from x0_human.npz"),
    }
    print("\n=== 3-FOLD LOAO CONTROLS ===")
    for name, folds in ctrl_folds.items():
        res = combine_loao_folds(folds)
        fam, yr, notes = meta[name]
        save_result(name, res, family=fam, year=yr, notes=notes, track="loao")
        print(_fmt(name, res))


def run_synleaf_loao() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    import models.synleaf as slf

    t0 = time.perf_counter()
    splits = _all_loao_splits()
    universe = slf.load_bio_universe(splits)
    folds: dict[str, Any] = {}
    max_sym = 0.0
    for idx, (held_out, tr_sp, va_sp, te_sp) in enumerate(LOAO_FOLDS):
        tr_df, va_df, te_df = splits[tr_sp], splits[va_sp], splits[te_sp]
        seed = 42 + idx * 17
        print(f"\n=== SYNLEAF LOAO (hold out {held_out}: tr={len(tr_df):,d}, te={len(te_df):,d}) ===")
        graph = slf.build_track_graph(universe, train_df=tr_df, active_species=("human",), seed=seed)
        pool = slf.build_training_pool(tr_df, universe, graph, max_neg_per_pos=7, seed=seed)
        model, alpha, _ = slf.train_synleaf_track(
            track_name=f"LOAO-{held_out}",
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
        max_sym = max(max_sym, float(sym))
        ia, ib, f = slf.extract_pair_data(te_df, universe, graph, swap_ab=False)
        lg, ep = slf.predict_batched(model, graph, ia, ib, f)
        folds[held_out] = evaluate_loao_fold(lg + alpha * ep, split=te_sp)

    res = combine_loao_folds(folds)
    res["symmetry_max_diff"] = max_sym
    save_result("synleaf", res, family="PoE-VAE + RGCN", year="2026", notes="3-fold CV3 x Ancestry-Disjoint LOAO.", track="loao")
    print(_fmt(f"synleaf (sym={max_sym:.1e})", res) + f" [{time.perf_counter()-t0:.1f}s]")


def run_elisl_loao() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    import models.elisl as el

    t0 = time.perf_counter()
    splits = _all_loao_splits()
    universe = el.load_bio_universe(splits)
    folds: dict[str, Any] = {}
    max_sym = 0.0
    for idx, (held_out, tr_sp, va_sp, te_sp) in enumerate(LOAO_FOLDS):
        tr_df, va_df, te_df = splits[tr_sp], splits[va_sp], splits[te_sp]
        seed = 42 + idx * 17
        print(f"\n=== ELISL LOAO (hold out {held_out}: tr={len(tr_df):,d}, te={len(te_df):,d}) ===")
        esmc = el.fit_shared_esmc_svd(universe, train_df=tr_df, holdout_dfs=[va_df, te_df], fit_species=("human",), seed=seed)
        tr_sub, tr_w = el.subsample_training_pairs(tr_df, universe, max_pairs=120_000, is_xspecies=False, seed=seed)
        b_tr = el.extract_modality_blocks(tr_sub, universe, esmc, universal_only=False)
        b_te = el.extract_modality_blocks(te_df, universe, esmc, universal_only=False)
        ens = el.fit_elisl_ensemble(tr_sub, b_tr, tr_w, seed=seed)
        sym = el.verify_strict_symmetry(ens, te_df.head(1024), universe, esmc, universal_only=False)
        max_sym = max(max_sym, float(sym))
        preds, _ = el.predict_elisl_ensemble(ens, b_te)
        folds[held_out] = evaluate_loao_fold(preds, split=te_sp)

    res = combine_loao_folds(folds)
    res["symmetry_max_diff"] = max_sym
    save_result("elisl", res, family="Early-Late Tree Ensemble", year="2025", notes="3-fold CV3 x Ancestry-Disjoint LOAO.", track="loao")
    print(_fmt(f"elisl (sym={max_sym:.1e})", res) + f" [{time.perf_counter()-t0:.1f}s]")


def run_kr4sl_loao() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    import models.kr4sl as kr

    t0 = time.perf_counter()
    splits = _all_loao_splits()
    all_list = list(splits.values())
    holdout_list = [splits[va] for _, _, va, _ in LOAO_FOLDS] + [splits[te] for _, _, _, te in LOAO_FOLDS]
    base_bundles = kr.load_species_kg_bundles(all_splits=all_list, holdout_splits=holdout_list)

    folds: dict[str, Any] = {}
    max_sym = 0.0
    for idx, (held_out, tr_sp, va_sp, te_sp) in enumerate(LOAO_FOLDS):
        tr_df, va_df, te_df = splits[tr_sp], splits[va_sp], splits[te_sp]
        seed = 42 + idx * 17
        print(f"\n=== KR4SL LOAO (hold out {held_out}: tr={len(tr_df):,d}, te={len(te_df):,d}) ===")
        bundles = kr.build_track_node_inputs(base_bundles, tr_df, mask_per_species_svd=False)
        pools, mu, sd = kr.prepare_training_pools(tr_df, bundles, include_per_species_svd_cos=True, max_neg_per_species=120_000, seed=seed)
        va_pack = kr.precompute_eval_pack(va_df, bundles, mu, sd, include_per_species_svd_cos=True)
        te_pack = kr.precompute_eval_pack(te_df, bundles, mu, sd, include_per_species_svd_cos=True)
        va_mon_df, va_mon_pack = kr._slice_monitor_from_pack(va_df, va_pack, max_neg_per_species=30_000, seed=seed + 1)
        preds_s = []
        for s_off in (0, 1):
            m, epi_w = kr.train_kr4sl(
                bundles, pools, va_mon_df, va_mon_pack,
                epochs=10, steps_per_epoch=40 if len(tr_df) > 50_000 else 28,
                batch_size=1024 if len(tr_df) > 50_000 else 512,
                lr=1.3e-3, seed=seed + s_off, tag=f"LOAO-{held_out}-s{s_off}",
            )
            if s_off == 0:
                sym = kr.verify_exact_symmetry(m, bundles, mu, sd, epi_w, include_per_species_svd_cos=True)
                max_sym = max(max_sym, float(sym))
            tp, _, _ = kr.predict_pack(m, bundles, te_pack, len(te_df), epi_weight=epi_w)
            preds_s.append((tp - tp.mean()) / max(float(tp.std()), 1e-6))
        folds[held_out] = evaluate_loao_fold(np.mean(preds_s, axis=0), split=te_sp)

    res = combine_loao_folds(folds)
    res["symmetry_max_diff"] = max_sym
    save_result("kr4sl", res, family="Heterogeneous KG Reasoning", year="2024", notes="3-fold CV3 x Ancestry-Disjoint LOAO.", track="loao")
    print(_fmt(f"kr4sl (sym={max_sym:.1e})", res) + f" [{time.perf_counter()-t0:.1f}s]")


def run_tahoe_pie_loao() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    import models.tahoe_pie as tp_mod

    t0 = time.perf_counter()
    splits = _all_loao_splits()
    raw_per_sp, _ = tp_mod.load_all_species_raw(list(splits.values()))
    folds: dict[str, Any] = {}
    max_sym = 0.0
    for idx, (held_out, tr_sp, va_sp, te_sp) in enumerate(LOAO_FOLDS):
        tr_df, va_df, te_df = splits[tr_sp], splits[va_sp], splits[te_sp]
        seed = 42 + idx * 17
        print(f"\n=== TAHOE-PIE LOAO (hold out {held_out}: tr={len(tr_df):,d}, te={len(te_df):,d}) ===")
        holdout = tp_mod._get_cv3_holdout_genes_by_species(va_df, te_df)
        bundles = tp_mod.build_track_bundles(raw_per_sp, tr_df, holdout, track="cv3", seed=seed)
        pools, mu, sd = tp_mod.prepare_training_pools(tr_df, bundles, max_neg_per_species=100_000, seed=seed)
        va_pack = tp_mod.precompute_eval_pack(va_df, bundles, mu, sd)
        te_pack = tp_mod.precompute_eval_pack(te_df, bundles, mu, sd)
        preds_s = []
        for s_off in (0, 1):
            m, epi_w = tp_mod.train_tahoe_pie(
                bundles, pools, va_df, va_pack,
                epochs=12, steps_per_epoch=70 if len(tr_df) > 50_000 else 40,
                batch_size=768 if len(tr_df) > 50_000 else 512,
                lr=1.2e-3, mod_dropout=0.20, eval_every=2, seed=seed + s_off, tag=f"LOAO-{held_out}-s{s_off}",
            )
            if s_off == 0:
                sym = tp_mod.verify_exact_symmetry(m, bundles, mu, sd, epi_w)
                max_sym = max(max_sym, float(sym))
            tp, _, _ = tp_mod.predict_pack(m, bundles, te_pack, len(te_df), epi_weight=epi_w)
            preds_s.append((tp - tp.mean()) / max(float(tp.std()), 1e-6))
        folds[held_out] = evaluate_loao_fold(np.mean(preds_s, axis=0), split=te_sp)

    res = combine_loao_folds(folds)
    res["symmetry_max_diff"] = max_sym
    save_result("tahoe_pie", res, family="Perturbation FM + Perceiver-IO", year="2026", notes="3-fold CV3 x Ancestry-Disjoint LOAO.", track="loao")
    print(_fmt(f"tahoe_pie (sym={max_sym:.1e})", res) + f" [{time.perf_counter()-t0:.1f}s]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-fold Leave-One-Ancestry-Out baselines on SLB")
    ap.add_argument("--models", type=str, default="controls,synleaf,elisl,kr4sl,tahoe_pie")
    args = ap.parse_args()
    sel = {m.strip().lower() for m in args.models.split(",") if m.strip()}
    if "controls" in sel:
        run_controls_loao()
    if "synleaf" in sel:
        run_synleaf_loao()
    if "elisl" in sel:
        run_elisl_loao()
    if "kr4sl" in sel:
        run_kr4sl_loao()
    if "tahoe_pie" in sel:
        run_tahoe_pie_loao()


if __name__ == "__main__":
    main()
