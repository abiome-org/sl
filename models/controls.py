"""Null and shortcut controls across all benchmark tracks (main, xspecies, xmech, xkingdom, loao).

Controls explicitly audit benchmark shortcut resistance:
  - `random`: uniform Gaussian noise (target 0.500 across all axes)
  - `single_fitness_only`: -(fit_a + fit_b) (exposes single-gene essentiality confounding)
  - `min_expr_pan`: pan-cancer min(expr_A, expr_B) (exposes unexpressed-gene confounding)
  - `marginal_ridge`: Ridge on single-gene marginals (A+B, min, max; ZERO pair-interaction features!)
  - `bio_prior`: label-free similarity prior (paralog identity + physical PPI + GO Jaccard + ESM-C 6B cosine)
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge

from sl.ancestry import LOAO_FOLDS, build_loao_splits, combine_loao_folds, evaluate_loao_fold
from sl.data import ALL_SPECIES, DATA_DIR, load_split
from sl.eval import _fmt_num, evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges


def _load_human_pan_expr() -> tuple[dict[str, int], np.ndarray]:
    x0 = np.load(DATA_DIR / "x0_human.npz", allow_pickle=True)
    ex_g = {str(g): i for i, g in enumerate(x0["expression_genes"])}
    ex_mean = np.nan_to_num(np.nanmean(x0["expression_values"], axis=0), nan=0.0).astype(np.float64)
    return ex_g, ex_mean


def _load_species_caches(species_list: list[str]) -> dict[str, dict[str, object]]:
    cache: dict[str, dict[str, object]] = {}
    for sp in species_list:
        ppi = load_pair_edges(sp, "ppi")
        str_e = load_pair_edges(sp, "string")
        para = load_pair_edges(sp, "paralog")
        go = load_gene_sets(sp, "go")

        def _deg(edges: dict[tuple[str, str], float]) -> dict[str, float]:
            d: dict[str, float] = {}
            for (a, b), v in edges.items():
                d[a] = d.get(a, 0.0) + v
                d[b] = d.get(b, 0.0) + v
            return d

        cache[sp] = {
            "ppi": ppi,
            "para": para,
            "go": go,
            "ppi_d": _deg(ppi),
            "str_d": _deg(str_e),
            "par_d": _deg(para),
        }
    return cache


def _score_bio_prior_df(df: pl.DataFrame, cache: dict[str, dict[str, object]]) -> np.ndarray:
    scores = np.zeros(len(df), dtype=np.float64)
    for sp in df["species"].unique().to_list():
        if sp not in cache:
            continue
        mask = (df["species"] == sp).to_numpy()
        sub = df.filter(pl.col("species") == sp)
        ga, gb = sub["gene_a"].to_list(), sub["gene_b"].to_list()
        genes = sorted(set(ga) | set(gb))
        g2i = {g: i for i, g in enumerate(genes)}
        _, embs = load_gene_embeddings(sp, ["esmc_6b"], genes=genes)
        E = embs.get("esmc_6b")
        para = cache[sp]["para"]
        ppi = cache[sp]["ppi"]
        go = cache[sp]["go"]
        s = np.zeros(len(sub), dtype=np.float64)
        for i, (a, b) in enumerate(zip(ga, gb)):
            k = (a, b) if a < b else (b, a)
            p_id = para.get(k, 0.0)
            p_ppi = ppi.get(k, 0.0)
            sa, sb = go.get(a, set()), go.get(b, set())
            go_jac = len(sa & sb) / max(len(sa | sb), 1) if (sa and sb) else 0.0
            esm_cos = float(np.dot(E[g2i[a]], E[g2i[b]])) if E is not None else 0.0
            s[i] = 2.0 * p_id + 1.0 * p_ppi + 1.0 * go_jac + 1.0 * max(0.0, esm_cos)
        scores[mask] = s
    return scores


def _build_marginal_X(
    df: pl.DataFrame,
    sp: str,
    cache: dict[str, dict[str, object]],
    ex_g: dict[str, int],
    ex_mean: np.ndarray,
) -> np.ndarray:
    ga, gb = df["gene_a"].to_list(), df["gene_b"].to_list()
    fa = df["fit_a"].fill_null(0.0).to_numpy().astype(np.float64)
    fb = df["fit_b"].fill_null(0.0).to_numpy().astype(np.float64)
    c = cache[sp]
    ppi_d, str_d, par_d, go = c["ppi_d"], c["str_d"], c["par_d"], c["go"]

    def _gf(gl: list[str], fit: np.ndarray) -> np.ndarray:
        M = np.zeros((len(gl), 6), dtype=np.float64)
        M[:, 0] = fit
        for i, g in enumerate(gl):
            M[i, 1] = np.log1p(ppi_d.get(g, 0.0))
            M[i, 2] = np.log1p(str_d.get(g, 0.0))
            M[i, 3] = np.log1p(len(go.get(g, ())))
            M[i, 4] = np.log1p(par_d.get(g, 0.0))
            if sp == "human" and g in ex_g:
                M[i, 5] = float(ex_mean[ex_g[g]])
        return M

    A, B = _gf(ga, fa), _gf(gb, fb)
    return np.hstack([A + B, np.minimum(A, B), np.maximum(A, B)])


def _score_marginal_ridge(
    tr_df: pl.DataFrame,
    te_df: pl.DataFrame,
    cache: dict[str, dict[str, object]],
    ex_g: dict[str, int],
    ex_mean: np.ndarray,
) -> np.ndarray:
    preds = np.zeros(len(te_df), dtype=np.float64)
    tr_sps = set(tr_df["species"].unique().to_list())
    # Fit a shared cross-species fallback model for zero-shot tracks
    X_all_tr, y_all_tr = [], []
    for sp in sorted(tr_sps):
        if sp not in cache:
            continue
        sub_tr = tr_df.filter((pl.col("species") == sp) & (pl.col("gi_class") >= 0))
        if len(sub_tr) > 150_000:
            pos_s = sub_tr.filter(pl.col("label") == 1)
            neg_s = sub_tr.filter(pl.col("label") == 0).sample(n=min(120_000, len(sub_tr) - len(pos_s)), seed=0)
            sub_tr = pl.concat([pos_s, neg_s])
        X_s = _build_marginal_X(sub_tr, sp, cache, ex_g, ex_mean)
        mu_s, sd_s = X_s.mean(0), X_s.std(0) + 1e-6
        X_all_tr.append((X_s - mu_s) / sd_s)
        y_all_tr.append(sub_tr["label"].to_numpy().astype(np.float64))
    X_glob = np.vstack(X_all_tr)
    y_glob = np.concatenate(y_all_tr)
    pr_g = y_glob.mean()
    sw_g = np.where(y_glob > 0.5, 0.5 / max(pr_g, 1e-6), 0.5 / max(1 - pr_g, 1e-6))
    clf_glob = Ridge(alpha=100.0).fit(X_glob, y_glob, sample_weight=sw_g)

    for sp in te_df["species"].unique().to_list():
        if sp not in cache:
            continue
        mask = (te_df["species"] == sp).to_numpy()
        sub_te = te_df.filter(pl.col("species") == sp)
        X_te = _build_marginal_X(sub_te, sp, cache, ex_g, ex_mean)
        if sp in tr_sps:
            sub_tr = tr_df.filter((pl.col("species") == sp) & (pl.col("gi_class") >= 0))
            if len(sub_tr) > 200_000:
                pos_s = sub_tr.filter(pl.col("label") == 1)
                neg_s = sub_tr.filter(pl.col("label") == 0).sample(n=min(160_000, len(sub_tr) - len(pos_s)), seed=0)
                sub_tr = pl.concat([pos_s, neg_s])
            X_tr = _build_marginal_X(sub_tr, sp, cache, ex_g, ex_mean)
            y_tr = sub_tr["label"].to_numpy().astype(np.float64)
            mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
            pr = y_tr.mean()
            sw = np.where(y_tr > 0.5, 0.5 / max(pr, 1e-6), 0.5 / max(1 - pr, 1e-6))
            clf = Ridge(alpha=100.0).fit((X_tr - mu) / sd, y_tr, sample_weight=sw)
            preds[mask] = clf.predict((X_te - mu) / sd)
        else:
            mu, sd = X_te.mean(0), X_te.std(0) + 1e-6
            preds[mask] = clf_glob.predict((X_te - mu) / sd)
    return preds


def _score_min_expr_pan(df: pl.DataFrame, ex_g: dict[str, int], ex_mean: np.ndarray) -> np.ndarray:
    out = np.zeros(len(df), dtype=np.float64)
    h_mask = (df["species"] == "human").to_numpy()
    if not h_mask.any():
        return out
    sub = df.filter(pl.col("species") == "human")
    ga, gb = sub["gene_a"].to_list(), sub["gene_b"].to_list()
    s = np.array(
        [float(min(ex_mean[ex_g[a]], ex_mean[ex_g[b]])) if (a in ex_g and b in ex_g) else 0.0 for a, b in zip(ga, gb)],
        dtype=np.float64,
    )
    out[h_mask] = s
    return out


def _print_row(track: str, name: str, res: dict) -> None:
    hl = res["headline"]
    print(
        f"  [{track:8s}] {name:22s} | SL={_fmt_num(hl['sl_score'])} | "
        f"Path={_fmt_num(hl.get('pathway'))} Pol={_fmt_num(hl.get('polarity'))} "
        f"Ctx={_fmt_num(hl.get('context'))} Para={_fmt_num(hl.get('paralog'))} | "
        f"RawAUC={_fmt_num(hl.get('auroc'))}",
        flush=True,
    )


def run_controls() -> None:
    build_loao_splits(force=False)
    cache = _load_species_caches(list(ALL_SPECIES))
    ex_g, ex_mean = _load_human_pan_expr()
    rng = np.random.default_rng(0)

    meta = {
        "random": ("control", "n/a", "Uniform Gaussian random scores"),
        "single_fitness_only": ("control", "n/a", "Single-gene fitness sum -(fit_a + fit_b)"),
        "min_expr_pan": ("control", "n/a", "Context-blind pan-cancer min(expr_A, expr_B) (zero pair info)"),
        "marginal_ridge": ("control", "n/a", "Ridge on single-gene marginals (fit, degree, GO, paralog count, expr; ZERO pair feats)"),
        "bio_prior": ("control", "n/a", "Label-free similarity prior: paralog + PPI + GO Jaccard + ESM-C 6B cosine"),
    }

    for track, tr_split, te_split in (
        ("main", "train", "test"),
        ("xspecies", "xspecies_train", "xspecies_test"),
        ("xmech", "xmech_train", "xmech_test"),
        ("xkingdom", "xkingdom_train", "xkingdom_test"),
    ):
        tr = load_split(tr_split)
        te = load_split(te_split)
        preds_map = {
            "random": rng.standard_normal(len(te)),
            "single_fitness_only": -(te["fit_a"].fill_null(0.0).to_numpy() + te["fit_b"].fill_null(0.0).to_numpy()),
            "min_expr_pan": _score_min_expr_pan(te, ex_g, ex_mean),
            "marginal_ridge": _score_marginal_ridge(tr, te, cache, ex_g, ex_mean),
            "bio_prior": _score_bio_prior_df(te, cache),
        }
        print(f"\n=== CONTROLS: {track.upper()} ===")
        for name, pr in preds_map.items():
            res = evaluate(pr, split=te_split, boot=0)
            fam, yr, notes = meta[name]
            save_result(name, res, family=fam, year=yr, notes=notes, track=track)
            _print_row(track, name, res)

    # LOAO 3-fold controls
    print("\n=== CONTROLS: LOAO ===")
    loao_folds: dict[str, dict[str, dict]] = {k: {} for k in meta}
    for held_out, tr_s, _, te_s in LOAO_FOLDS:
        tr = load_split(tr_s)
        te = load_split(te_s)
        pmap = {
            "random": rng.standard_normal(len(te)),
            "single_fitness_only": -(te["fit_a"].fill_null(0.0).to_numpy() + te["fit_b"].fill_null(0.0).to_numpy()),
            "min_expr_pan": _score_min_expr_pan(te, ex_g, ex_mean),
            "marginal_ridge": _score_marginal_ridge(tr, te, cache, ex_g, ex_mean),
            "bio_prior": _score_bio_prior_df(te, cache),
        }
        for name, pr in pmap.items():
            loao_folds[name][held_out] = evaluate_loao_fold(pr, split=te_s)
    for name, folds in loao_folds.items():
        res = combine_loao_folds(folds)
        fam, yr, notes = meta[name]
        save_result(name, res, family=fam, year=yr, notes=notes, track="loao")
        _print_row("loao", name, res)


if __name__ == "__main__":
    run_controls()
