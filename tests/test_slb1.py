"""Core integrity tests: orthogroup disjointness, zero ortholog leak, shortcut invariance, and tracks."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from sl.ancestry import (
    LOAO_ANCESTRIES,
    LOAO_FOLDS,
    _norm_key,
    build_loao_splits,
    combine_loao_folds,
    evaluate_loao_fold,
    infer_context_ancestry,
)
from sl.data import (
    DATA_DIR,
    KD_MECHANISMS,
    KO_MECHANISMS,
    SLB_DIR,
    _extract_signed_screen_rows,
    _pos_cuts,
    load_families,
    load_orthologs,
    load_split,
)
from sl.env import ActiveDiscoveryEnv, LatentEpistasisEnv
from sl.eval import (
    _eval_context_switching,
    _four_cycle_swap_accuracy,
    evaluate,
    evaluate_df,
    fast_auroc,
    sanitize_json,
    weighted_auroc,
)
from sl.features import EMBEDDING_REGISTRY, _to_matrix, load_gene_embeddings

RAW_SCREEN_COLS = ["species", "source", "context", "mechanism", "gene_a", "gene_b", "score", "label"]


def test_cross_species_orthogroup_disjointness() -> None:
    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")

    def ogs(df: pl.DataFrame) -> set[str]:
        return set(df["og_a"].to_list()) | set(df["og_b"].to_list())

    tr_og, va_og, te_og = ogs(tr), ogs(va), ogs(te)
    assert tr_og.isdisjoint(va_og), "Cross-species orthogroup leak train/val"
    assert tr_og.isdisjoint(te_og), "Cross-species orthogroup leak train/test"
    assert va_og.isdisjoint(te_og), "Cross-species orthogroup leak val/test"

    # Zero pairwise ortholog leakage across splits
    fam = load_families()
    sp_map = dict(zip(zip(fam["species"].to_list(), fam["gene"].to_list()), fam["split"].to_list()))
    orth = load_orthologs()
    leaks = 0
    for sa, ga, sb, gb in zip(
        orth["species_a"].to_list(),
        orth["gene_a"].to_list(),
        orth["species_b"].to_list(),
        orth["gene_b"].to_list(),
    ):
        s1 = sp_map.get((sa, ga))
        s2 = sp_map.get((sb, gb))
        if s1 is not None and s2 is not None and s1 != s2:
            leaks += 1
    assert leaks == 0, f"Found {leaks} ortholog edges crossing train/val/test splits"

    for df in (tr, va, te):
        assert (df["gene_a"] < df["gene_b"]).all()
        assert set(df["gi_class"].unique().to_list()).issubset({-1, 0, 1})


def test_generalization_tracks_disjointness() -> None:
    # Cross-Species: zero human in train/val, zero test orthogroups in train/val
    xtr = load_split("xspecies_train")
    xva = load_split("xspecies_val")
    xte = load_split("xspecies_test")
    assert "human" not in xtr["species"].unique().to_list()
    assert "human" not in xva["species"].unique().to_list()
    assert xte["species"].unique().to_list() == ["human"]
    te_ogs = set(xte["og_a"].to_list()) | set(xte["og_b"].to_list())
    tr_ogs = set(xtr["og_a"].to_list()) | set(xtr["og_b"].to_list())
    assert tr_ogs.isdisjoint(te_ogs), "Orthogroup leak between xspecies_train and xspecies_test"

    # Cross-Mechanism: KO train -> KD test, orthogroup-disjoint
    mtr = load_split("xmech_train")
    mte = load_split("xmech_test")
    assert set(mtr["mechanism"].unique().to_list()).issubset(set(KO_MECHANISMS))
    assert set(mte["mechanism"].unique().to_list()).issubset(set(KD_MECHANISMS))
    assert (set(mtr["og_a"].to_list()) | set(mtr["og_b"].to_list())).isdisjoint(
        set(mte["og_a"].to_list()) | set(mte["og_b"].to_list())
    )

    # Cross-Kingdom: eukaryotes train -> prokaryote bsub test, orthogroup-disjoint
    ktr = load_split("xkingdom_train")
    kte = load_split("xkingdom_test")
    assert "bsub" not in ktr["species"].unique().to_list()
    assert kte["species"].unique().to_list() == ["bsub"]
    assert (set(ktr["og_a"].to_list()) | set(ktr["og_b"].to_list())).isdisjoint(
        set(kte["og_a"].to_list()) | set(kte["og_b"].to_list())
    )


def test_scorer_shortcut_invariance_and_oracle() -> None:
    te = load_split("test")
    rng = np.random.default_rng(42)

    # Exact tie-aware frequency-weighted AUROC vs expanded unweighted AUROC
    wy = rng.integers(0, 2, size=300)
    ws = np.round(rng.standard_normal(300), 1)
    ww = rng.integers(0, 5, size=300)
    assert abs(weighted_auroc(wy, ws, ww) - fast_auroc(np.repeat(wy, ww), np.repeat(ws, ww))) < 1e-12

    rand_res = evaluate(rng.standard_normal(len(te)), split="test", boot=10, seed=0)
    hl_r = rand_res["headline"]
    assert 0.48 <= hl_r["sl_score"] <= 0.52
    assert 0.46 <= hl_r["pathway"] <= 0.54
    assert 0.47 <= hl_r["polarity"] <= 0.53
    assert 0.48 <= hl_r["context"] <= 0.52
    assert 0.45 <= hl_r["paralog"] <= 0.55
    assert "auroc_ci95" in hl_r and hl_r["auroc_ci95"][0] <= hl_r["auroc_ci95"][1]
    assert "sl_score_ci95" in hl_r and hl_r["sl_score_ci95"][0] <= hl_r["sl_score_ci95"][1]
    dumped = json.dumps(sanitize_json(rand_res), allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped

    # Exact mathematical invariance of 4-cycle swaps to ANY additive f(A) + f(B)
    sub_h = te.filter((pl.col("species") == "human") & (pl.col("source") == "billmann2026") & (pl.col("gi_class") >= 0))
    genes = sorted(set(sub_h["gene_a"].to_list()) | set(sub_h["gene_b"].to_list()))
    f_val = {g: float(rng.standard_normal()) for g in genes}
    add_pred = np.array([f_val[a] + f_val[b] for a, b in zip(sub_h["gene_a"].to_list(), sub_h["gene_b"].to_list())])
    q_acc, n_q = _four_cycle_swap_accuracy(
        sub_h["gene_a"].to_numpy(), sub_h["gene_b"].to_numpy(), sub_h["label"].to_numpy(), add_pred
    )
    assert n_q >= 200 and abs(q_acc - 0.5) < 1e-9, f"4-cycle additive leak: {q_acc}"

    # Exact mathematical invariance of context switching to ANY context-blind f(A, B)
    pair_map: dict[tuple[str, str], float] = {}
    cb_pred = np.empty(len(te), dtype=np.float64)
    for i, (a, b) in enumerate(zip(te["gene_a"].to_list(), te["gene_b"].to_list())):
        k = (a, b)
        if k not in pair_map:
            pair_map[k] = float(rng.standard_normal())
        cb_pred[i] = pair_map[k]
    ctx_r = _eval_context_switching(te, cb_pred)
    assert ctx_r["n_switch_pairs"] >= 20
    assert abs(ctx_r["context"] - 0.5) < 1e-9, f"Context-blind leak: {ctx_r}"
    # sw_rho now shares the switching pair set and weights with sw_auroc: both must be exactly 0.5 / 0
    assert abs(ctx_r["sw_auroc"] - 0.5) < 1e-9 and abs(ctx_r["sw_rho"]) < 1e-12, f"sw_rho not on switching set: {ctx_r}"
    diag = ctx_r["context_diag"]
    assert {"sw_auroc_para", "sw_auroc_nonpara", "sw_rho_para", "sw_rho_nonpara", "n_switch_para", "n_switch_nonpara"} <= set(diag)
    assert diag["n_switch_para"] + diag["n_switch_nonpara"] == ctx_r["n_switch_pairs"]
    assert diag["n_switch_para"] > 0 and diag["n_switch_nonpara"] > 0

    oracle_res = evaluate(-te["score"].to_numpy(), split="test")
    assert oracle_res["headline"]["sl_score"] > 0.95
    assert oracle_res["headline"]["pathway"] > 0.95
    assert oracle_res["headline"]["polarity"] > 0.99
    assert oracle_res["headline"]["context"] > 0.95
    assert oracle_res["headline"]["paralog"] > 0.95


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

    aenv = ActiveDiscoveryEnv(split="train", species="human", pool_size=32, budget=6, seed=0)
    obs = aenv.reset()
    assert obs["steps_left"] == 6
    obs1, r1, d1, _ = aenv.step(("probe", 0))
    assert r1 < 0 and not d1
    assert obs1["redundant_probe"] is False
    assert obs1["probe_obs"]["gene"] == obs1["probed_gene"]
    assert any(
        obs1["probe_obs"].get(k) is not None
        for k in ("single_fitness", "expr_z", "cn_z")
    )
    obs_dup, r_dup, d_dup, _ = aenv.step(("probe", 0))
    assert obs_dup["redundant_probe"] is True and r_dup < r1 and not d_dup
    for j in range(4):
        _, _, d, _ = aenv.step(("assay", j))
    assert d


def test_embeddings_svd_zero_transductive_leak() -> None:
    from sklearn.decomposition import TruncatedSVD

    fam = load_families()
    tr_genes = set(fam.filter((pl.col("species") == "human") & (pl.col("split") == "train"))["gene"].to_list())
    genes, embs = load_gene_embeddings("human", ["go_svd"], pca_dim=16)

    fname, col = EMBEDDING_REGISTRY["go_svd"]
    df_go = pl.scan_parquet(DATA_DIR / "features" / fname).filter(pl.col("species") == "human").select(["gene_id", col]).collect()
    gl, mat = _to_matrix(df_go, col)
    fit_idx = [i for i, g in enumerate(gl) if g in tr_genes]
    assert len(fit_idx) >= 17

    rng = np.random.default_rng(123)
    mat_pert = mat.copy()
    for i, g in enumerate(gl):
        if g not in tr_genes:
            v = rng.standard_normal(mat.shape[1]).astype(np.float32)
            mat_pert[i] = v / np.linalg.norm(v)

    svd_clean = TruncatedSVD(n_components=16, random_state=0).fit(mat[fit_idx])
    svd_pert = TruncatedSVD(n_components=16, random_state=0).fit(mat_pert[fit_idx])
    assert np.allclose(svd_clean.components_, svd_pert.components_, atol=0.0)

    proj = svd_clean.transform(mat).astype(np.float32)
    proj /= np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8)
    g2i = {g: i for i, g in enumerate(gl)}
    ref = np.stack([proj[g2i[g]] for g in genes])
    assert np.allclose(embs["go_svd"], ref, atol=1e-6)


def test_loao_ancestry_disjointness() -> None:
    counts = build_loao_splits(force=False)
    assert counts["pairs_loao_no_afr_train"] > 50_000
    assert counts["pairs_loao_no_eas_train"] > 50_000
    assert counts["pairs_loao_no_eur_train"] > 10_000

    anc_df = infer_context_ancestry()
    ctx_map = dict(zip(anc_df["context"].to_list(), anc_df["ancestry"].to_list()))
    saved_anc = pl.read_parquet(SLB_DIR / "human_context_ancestry.parquet")
    ctx_map.update(dict(zip(saved_anc["context"].to_list(), saved_anc["ancestry"].to_list())))

    oracle_folds = {}
    for held_out, tr_name, va_name, te_name in LOAO_FOLDS:
        expected_tr = set(LOAO_ANCESTRIES) - {held_out}
        tr, va, te = load_split(tr_name), load_split(va_name), load_split(te_name)
        assert {ctx_map[c] for c in tr["context"].unique().to_list()} == expected_tr
        assert {ctx_map[c] for c in va["context"].unique().to_list()} == expected_tr
        assert {ctx_map[c] for c in te["context"].unique().to_list()} == {held_out}
        assert set(tr["context"].unique().to_list()).isdisjoint(set(te["context"].unique().to_list()))

        og_tr = set(tr["og_a"].to_list()) | set(tr["og_b"].to_list())
        og_va = set(va["og_a"].to_list()) | set(va["og_b"].to_list())
        og_te = set(te["og_a"].to_list()) | set(te["og_b"].to_list())
        assert og_tr.isdisjoint(og_va) and og_tr.isdisjoint(og_te) and og_va.isdisjoint(og_te)

        oracle = evaluate_loao_fold(-te["score"].to_numpy(), split=te_name)
        assert oracle["headline"]["sl_score"] > 0.90
        assert set(oracle["ancestries"].keys()) == {held_out}
        oracle_folds[held_out] = oracle

    combined = combine_loao_folds(oracle_folds)
    assert combined["headline"]["sl_score"] > 0.90
    assert set(combined["ancestries"].keys()) == set(LOAO_ANCESTRIES)
    assert combined["headline"]["n_active_axes"] == f"{len(combined['headline']['active_axes'])}/4"
    assert set(combined["matched_axis_gaps"]) == {"AFR-EUR", "EAS-EUR"}


def test_c_edge_cap_buffering_rule() -> None:
    """Buffering must clear both the screen's own SL edge and its SL prevalence cap, and never stand in for an SL call."""
    rows: list[tuple] = []

    def add(source: str, pairs: list[tuple[str, str, float, int | None]]) -> None:
        for ga, gb, score, label in pairs:
            rows.append(("human", source, "ctx" + source, "CRISPR-KO", ga, gb, score, label))

    # SL edge binds: |max(SL)| = 1.0, so the 1.20 positive buffers and the two 0.90 rows do not
    add("edge", [("a1", "a2", -2.0, 1), ("a3", "a4", -1.0, 1), ("a5", "a6", 1.20, None),
                 ("a7", "a8", 0.90, None), ("a9", "a10", 0.90, 0), ("a11", "a12", 0.05, None)])
    # No SL call at all: no cutoff can be anchored, so a large positive score must not become buffering
    add("nosl", [("b1", "b2", 3.00, None), ("b3", "b4", 0.10, None)])
    # Prevalence cap binds above the SL edge: 1 SL of 10 rows puts the cutoff at the 90th percentile
    add("cap", [("c0", "c1", -0.50, 1)] + [(f"c{2 * i + 2}", f"c{2 * i + 3}", 0.10 * (i + 1), None) for i in range(9)])

    raw = pl.DataFrame(rows, schema=dict(zip(RAW_SCREEN_COLS, [pl.String] * 6 + [pl.Float64, pl.Int8])), orient="row")
    base = raw.filter(pl.col("score").is_finite())
    cuts = _pos_cuts(base)
    cut_map = dict(zip(cuts["source"].to_list(), cuts["_pos_cut"].to_list()))
    assert abs(cut_map["edge"] - 1.0) < 1e-12
    assert cut_map["nosl"] == float("inf")
    # scores are [-0.5, 0.1, ..., 0.9]; the 90th percentile of 10 points interpolates 0.8 -> 0.9
    assert abs(cut_map["cap"] - 0.81) < 1e-12

    clean = _extract_signed_screen_rows(raw)
    buf = clean.filter(pl.col("gi_class") == -1)
    assert set(zip(buf["source"].to_list(), buf["gene_a"].to_list())) == {("edge", "a5"), ("cap", "c18")}
    assert clean.filter(pl.col("source") == "nosl").height == 0
    # A raw neutral row below the cutoff stays neutral rather than flipping to buffering
    neutral = clean.filter((pl.col("source") == "edge") & (pl.col("gi_class") == 0))
    assert neutral["gene_a"].to_list() == ["a10"]


def test_wolf2025_crispr_ko_has_no_buffering() -> None:
    raw = pl.read_parquet(DATA_DIR / "screens" / "wolf2025.parquet").select(RAW_SCREEN_COLS)
    clean = _extract_signed_screen_rows(raw)

    ko = clean.filter(pl.col("mechanism") == "CRISPR-KO")
    # wolf2025 CRISPR-KO has 0 SL and 0 neutral rows, so it has nothing to anchor a cutoff and keeps no rows
    assert ko.height == 0 and int((ko["gi_class"] == -1).sum()) == 0
    cas12a = clean.filter(pl.col("mechanism") == "CRISPR-Cas12a")
    assert int((cas12a["gi_class"] == 1).sum()) > 0
    assert int((cas12a["gi_class"] == -1).sum()) > 0


def test_loao_is_pure_crispr_with_normalized_cell_lines() -> None:
    build_loao_splits(force=False)
    seen: set[str] = set()
    for _, tr_name, va_name, te_name in LOAO_FOLDS:
        for split_name in (tr_name, va_name, te_name):
            df = load_split(split_name)
            assert df["species"].unique().to_list() == ["human"]
            assert "gdsc_combos" not in df["source"].unique().to_list()
            assert "Drug-Combo" not in df["mechanism"].unique().to_list()
            seen.update(df["context"].unique().to_list())

    spellings: dict[str, str] = {}
    for ctx in sorted(seen):
        key = _norm_key(ctx)
        assert key not in spellings, f"cell-line case variants both present: {ctx} / {spellings[key]}"
        spellings[key] = ctx

    afr = evaluate_loao_fold(-load_split("loao_afr_test")["score"].to_numpy(), split="loao_afr_test")
    assert afr["headline"]["n_active_axes"] == "2/4"
    assert set(afr["headline"]["active_axes"]) == {"polarity", "paralog"}


def test_active_axes_recorded_on_every_track() -> None:
    for split_name, expected in (("test", "4/4"), ("xmech_test", "2/4"), ("xkingdom_test", "2/4")):
        df = load_split(split_name)
        res = evaluate_df(df, -df["score"].to_numpy(), split_name=split_name)
        head = res["headline"]
        assert head["n_active_axes"] == expected, f"{split_name}: {head['n_active_axes']}"
        assert head["n_active_axes"] == f"{len(head['active_axes'])}/4"
        for sp, block in res["species"].items():
            assert block["n_active_axes"] == f"{len(block['active_axes'])}/4", f"{split_name}:{sp}"
            axis_vals = [block[k] for k in block["active_axes"]]
            if axis_vals:
                assert abs(block["sl_score"] - float(np.mean(axis_vals))) < 1e-12
        assert json.dumps(sanitize_json(res), allow_nan=False)

    # Lowering the non-human paralog threshold to 10 activates Paralog for spom (ryan2012: 14 positives)
    te = load_split("test")
    spom = evaluate_df(te, -te["score"].to_numpy(), split_name="test")["species"]["spom"]
    assert spom["n_active_axes"] == "3/4" and "paralog" in spom["active_axes"]
