"""Reference sanity controls for SLB 1 (random, single-gene fitness, paralog + ESM-C prior)."""

from __future__ import annotations

import numpy as np
import polars as pl

from sl.data import HEADLINE_SPECIES, load_split
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges


def run_controls() -> None:
    te = load_split("test")
    xte = load_split("xspecies_test")
    rng = np.random.default_rng(0)

    # 1. Random baseline
    r_pred = rng.standard_normal(len(te))
    r_res = evaluate(r_pred, split="test", boot=100)
    save_result("random", r_res, family="control", year="—", notes="Uniform Gaussian random scores", track="cv3")
    rx_res = evaluate(rng.standard_normal(len(xte)), split="xspecies_test", boot=100)
    save_result("random", rx_res, family="control", year="—", notes="Uniform Gaussian random scores", track="xspecies")

    # 2. Single-gene fitness shortcut control (sicker gene pair -> higher score)
    fa = te["fit_a"].fill_null(0.0).to_numpy()
    fb = te["fit_b"].fill_null(0.0).to_numpy()
    fit_pred = -(fa + fb)
    f_res = evaluate(fit_pred, split="test", boot=100)
    save_result(
        "single_fitness_only",
        f_res,
        family="control",
        year="—",
        notes="Single-gene fitness sum -(fit_a + fit_b); exposes main-effect confounding vs MF-AUROC",
        track="cv3",
    )
    xfa = xte["fit_a"].fill_null(0.0).to_numpy()
    xfb = xte["fit_b"].fill_null(0.0).to_numpy()
    fx_res = evaluate(-(xfa + xfb), split="xspecies_test", boot=100)
    save_result(
        "single_fitness_only",
        fx_res,
        family="control",
        year="—",
        notes="Single-gene fitness sum -(fit_a + fit_b)",
        track="xspecies",
    )

    # 3. Label-free biological prior: paralog identity + physical PPI + GO Jaccard + ESM-C cosine
    prior_scores = np.zeros(len(te), dtype=np.float64)
    for sp in HEADLINE_SPECIES:
        mask = (te["species"] == sp).to_numpy()
        sub = te.filter(pl.col("species") == sp)
        ga = sub["gene_a"].to_list()
        gb = sub["gene_b"].to_list()
        genes = sorted(set(ga) | set(gb))
        g2i = {g: i for i, g in enumerate(genes)}

        _, embs = load_gene_embeddings(sp, ["esmc_6b"], genes=genes)
        E = embs.get("esmc_6b")
        para = load_pair_edges(sp, "paralog")
        ppi = load_pair_edges(sp, "ppi")
        go = load_gene_sets(sp, "go")

        s = np.zeros(len(sub), dtype=np.float64)
        for idx, (a, b) in enumerate(zip(ga, gb)):
            k = (a, b) if a < b else (b, a)
            p_id = para.get(k, 0.0)
            p_ppi = ppi.get(k, 0.0)
            sa, sb = go.get(a, set()), go.get(b, set())
            go_jac = len(sa & sb) / max(len(sa | sb), 1) if (sa and sb) else 0.0
            esm_cos = float(np.dot(E[g2i[a]], E[g2i[b]])) if E is not None else 0.0
            s[idx] = 2.0 * p_id + 1.0 * p_ppi + 1.0 * go_jac + 1.0 * max(0.0, esm_cos)
        prior_scores[mask] = s

    p_res = evaluate(prior_scores, split="test", boot=100)
    save_result(
        "bio_prior",
        p_res,
        family="control",
        year="—",
        notes="Label-free prior: paralog identity + physical PPI + GO Jaccard + ESM-C 6B cosine",
        track="cv3",
    )
    h_mask = (te["species"] == "human").to_numpy()
    px_res = evaluate(prior_scores[h_mask], split="xspecies_test", boot=100)
    save_result(
        "bio_prior",
        px_res,
        family="control",
        year="—",
        notes="Label-free prior (zero SL labels)",
        track="xspecies",
    )

    for name, res in [("random", r_res), ("single_fitness_only", f_res), ("bio_prior", p_res)]:
        hl = res["headline"]
        print(
            f"{name:22s} | AUROC={hl['auroc']:.4f} | MF={hl['mf_auroc']:.4f} | "
            f"NonPara={hl['nonpara_auroc']:.4f} | Lift@1%={hl['lift_1pct']:.2f}x | rho={hl['spearman']:.4f}"
        )


if __name__ == "__main__":
    run_controls()
