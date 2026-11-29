"""Core integrity tests for SLB 1: strict CV3 disjointness, scorer invariance, and RL env."""

from __future__ import annotations

import numpy as np
import polars as pl

from sl.ancestry import build_loao_splits, evaluate_loao, infer_context_ancestry
from sl.data import load_families, load_split
from sl.env import ActiveDiscoveryEnv, LatentEpistasisEnv
from sl.eval import evaluate


def test_strict_cv3_disjointness() -> None:
    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")

    for sp in ("human", "scer", "spom"):
        def fams(df: pl.DataFrame) -> set[str]:
            s = df.filter(pl.col("species") == sp)
            return set(s["fam_a"].to_list()) | set(s["fam_b"].to_list())

        def genes(df: pl.DataFrame) -> set[str]:
            s = df.filter(pl.col("species") == sp)
            return set(s["gene_a"].to_list()) | set(s["gene_b"].to_list())

        assert fams(tr).isdisjoint(fams(va)), f"{sp} family leak train/val"
        assert fams(tr).isdisjoint(fams(te)), f"{sp} family leak train/test"
        assert fams(va).isdisjoint(fams(te)), f"{sp} family leak val/test"
        assert genes(tr).isdisjoint(genes(te)), f"{sp} gene leak train/test"

    # Canonical orientation: no self-pairs, gene_a < gene_b
    for df in (tr, va, te):
        assert (df["gene_a"] < df["gene_b"]).all()


def test_xspecies_zero_human_in_train() -> None:
    xtr = load_split("xspecies_train")
    xte = load_split("xspecies_test")
    assert "human" not in xtr["species"].unique().to_list()
    assert xte["species"].unique().to_list() == ["human"]


def test_scorer_random_and_oracle() -> None:
    te = load_split("test")
    rng = np.random.default_rng(42)
    rand_res = evaluate(rng.standard_normal(len(te)), split="test")
    assert 0.48 <= rand_res["headline"]["auroc"] <= 0.52
    assert 0.48 <= rand_res["headline"]["mf_auroc"] <= 0.52
    assert abs(rand_res["headline"]["spearman"]) < 0.03

    oracle_res = evaluate(-te["score"].to_numpy(), split="test")
    assert oracle_res["headline"]["auroc"] > 0.95
    assert oracle_res["headline"]["spearman"] > 0.99


def test_rl_environments() -> None:
    env = LatentEpistasisEnv(split="train", pool_size=32, max_steps=2, seed=0)
    batch = env.reset(batch_size=8)
    assert len(batch) == 8
    oracle = [-ep.epistasis for ep in batch]
    _, rew, done, info = env.step(oracle)
    assert not done
    assert info["mean_auroc"] > 0.95
    _, rew2, done2, _ = env.step(oracle)
    assert done2
    assert rew2.mean() > 0.7

    aenv = ActiveDiscoveryEnv(split="train", species="human", pool_size=32, budget=5, seed=0)
    obs = aenv.reset()
    assert obs["steps_left"] == 5
    _, r1, d1, _ = aenv.step(("probe", 0))
    assert r1 < 0 and not d1
    for j in range(4):
        _, _, d, _ = aenv.step(("assay", j))
    assert d


def test_loao_ancestry_disjointness() -> None:
    counts = build_loao_splits(force=False)
    assert counts["pairs_loao_eur_train"] > 100_000
    assert counts["pairs_loao_noneur_test"] > 9_000
    assert counts["pairs_loao_eas_train"] > 10_000

    anc_df = infer_context_ancestry()
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))

    for tr_name, va_name, te_name, tr_ancs, te_ancs in (
        ("loao_eur_train", "loao_eur_val", "loao_noneur_test", {"EUR"}, {"EAS", "AFR"}),
        ("loao_eas_train", "loao_eas_val", "loao_other_test", {"EAS"}, {"EUR", "AFR"}),
    ):
        tr, va, te = load_split(tr_name), load_split(va_name), load_split(te_name)
        assert {ctx_map[c] for c in tr["context"].unique().to_list()} == tr_ancs
        assert {ctx_map[c] for c in va["context"].unique().to_list()} == tr_ancs
        assert {ctx_map[c] for c in te["context"].unique().to_list()} <= te_ancs
        assert set(tr["context"].unique().to_list()).isdisjoint(set(te["context"].unique().to_list()))

        # Strict CV3 gene-family disjointness also holds simultaneously with ancestry disjointness
        f_tr = set(tr["fam_a"].to_list()) | set(tr["fam_b"].to_list())
        f_va = set(va["fam_a"].to_list()) | set(va["fam_b"].to_list())
        f_te = set(te["fam_a"].to_list()) | set(te["fam_b"].to_list())
        assert f_tr.isdisjoint(f_va) and f_tr.isdisjoint(f_te) and f_va.isdisjoint(f_te)

        oracle = evaluate_loao(-te["score"].to_numpy(), split=te_name)
        assert oracle["headline"]["auroc"] > 0.95
        assert set(oracle["ancestries"].keys()) == te_ancs

