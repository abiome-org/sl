"""SLxGO+ (Baskar et al., bioRxiv 2026) full-data training and multi-track evaluation entrypoint.

Network-independent dual-branch training on 100% of training pairs:
  - Stage 1: Network-independent ANN functional-topology approximator fit strictly on training genes.
  - Branch 1: Full-data LightGBM classifier, Huber signed-epistasis regressor, and polarity head.
  - Branch 2: Full-dim GPU PyTorch symmetric semantic cross-encoder (`SLxGOPlusNet`) trained via
    `SignedPairEpochSampler` across 36 epochs (100% positives & buffering every epoch, full cycling
    through 100% of neutral negatives across epochs).
"""

from __future__ import annotations

import gc
import os
import sys
import warnings
from functools import cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from _common import (
    SignedPairEpochSampler,
    get_device,
    prepare_signed_training_data,
    run_standard_tracks,
)
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import logit as sp_logit
from sklearn.decomposition import TruncatedSVD
from slxgo.model import (
    TX_LGB_STATE_DIM,
    TX_PAIR_DIM,
    SLxGOPlusNet,
    SLxGOStore,
    collect_train_gene_indices,
    extract_pair_tensors,
    fit_ontology_ic,
    fit_topology_approximator,
    unit_rows,
)

from sl.features import load_human_cell_context

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
torch.set_num_threads(min(8, os.cpu_count() or 8))

LGB_MED_SVD_DIM = 16
LGB_GO_DIM = 12
LGB_DOM_DIM = 8


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    sd = float(v.std())
    if sd < 1e-6:
        return np.zeros_like(v, dtype=np.float64)
    return (v - float(v.mean())) / sd


def _fit_medcpt_svd_global(
    store: SLxGOStore,
    tr_df: pl.DataFrame,
    *,
    seed: int,
    n_components: int = LGB_MED_SVD_DIM,
) -> np.ndarray:
    """Fit compact MedCPT TruncatedSVD strictly on training genes for the LightGBM branch."""
    tr_idx = collect_train_gene_indices(store, tr_df)
    rows = [store.sp_data[sp]["medcpt"][idx] for sp, idx in sorted(tr_idx.items()) if len(idx) > 0]
    out = np.zeros((store.n_global_genes, n_components), dtype=np.float32)
    if not rows:
        return out
    x_tr = np.vstack(rows)
    k = min(n_components, x_tr.shape[0] - 1, x_tr.shape[1] - 1)
    if k < 1:
        return out
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(x_tr)
    proj = unit_rows(svd.transform(store.global_medcpt[1:]).astype(np.float32))
    out[1:, :k] = proj
    return out


def _build_lgb_matrix(
    pair_u: np.ndarray,
    ga_global: np.ndarray,
    gb_global: np.ndarray,
    med_svd_global: np.ndarray,
    store: SLxGOStore,
    ctx_mat: np.ndarray | None,
    *,
    universal_only: bool,
    chunk_size: int = 250_000,
) -> np.ndarray:
    """Assemble compact float32 LightGBM feature matrix in chunks to keep RAM footprint bounded."""
    n = len(pair_u)
    d_pair = pair_u.shape[1]
    d_med = 2 * LGB_MED_SVD_DIM
    d_extra = 0 if universal_only else (2 * LGB_GO_DIM + 2 * LGB_DOM_DIM + TX_PAIR_DIM + TX_LGB_STATE_DIM)
    x = np.zeros((n, d_pair + d_med + d_extra), dtype=np.float32)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        x[s:e, :d_pair] = pair_u[s:e]
        ga = ga_global[s:e]
        gb = gb_global[s:e]
        valid = ((ga > 0) & (gb > 0)).astype(np.float32)[:, None]

        ma = med_svd_global[ga]
        mb = med_svd_global[gb]
        c = d_pair
        x[s:e, c : c + LGB_MED_SVD_DIM] = (ma * mb) * valid
        c += LGB_MED_SVD_DIM
        x[s:e, c : c + LGB_MED_SVD_DIM] = np.abs(ma - mb) * valid
        c += LGB_MED_SVD_DIM

        if not universal_only:
            go_a = store.global_go_svd[ga, :LGB_GO_DIM]
            go_b = store.global_go_svd[gb, :LGB_GO_DIM]
            x[s:e, c : c + LGB_GO_DIM] = (go_a * go_b) * valid
            c += LGB_GO_DIM
            x[s:e, c : c + LGB_GO_DIM] = np.abs(go_a - go_b) * valid
            c += LGB_GO_DIM

            dm_a = store.global_dom_svd[ga, :LGB_DOM_DIM]
            dm_b = store.global_dom_svd[gb, :LGB_DOM_DIM]
            x[s:e, c : c + LGB_DOM_DIM] = (dm_a * dm_b) * valid
            c += LGB_DOM_DIM
            x[s:e, c : c + LGB_DOM_DIM] = np.abs(dm_a - dm_b) * valid
            c += LGB_DOM_DIM

            if ctx_mat is not None:
                x[s:e, c : c + TX_PAIR_DIM + TX_LGB_STATE_DIM] = ctx_mat[
                    s:e, : TX_PAIR_DIM + TX_LGB_STATE_DIM
                ]

    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _train_predict_lgb(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    epi_tr: np.ndarray,
    w_tr: np.ndarray,
    g_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    seed: int,
    n_estimators: int,
) -> np.ndarray:
    """Train full-data LightGBM binary, Huber signed-epistasis, and polarity heads."""
    n_jobs = min(16, os.cpu_count() or 8)
    min_child = min(60, max(10, len(x_tr) // 200))
    common_kw = {
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 7,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": min_child,
        "reg_lambda": 1.0,
        "n_jobs": n_jobs,
        "random_state": seed,
        "verbose": -1,
    }

    clf = LGBMClassifier(n_estimators=n_estimators, **common_kw)
    clf.fit(x_tr, y_tr.astype(np.int32), sample_weight=w_tr)
    p_clf = sp_logit(np.clip(clf.predict_proba(x_te)[:, 1], 1e-5, 1.0 - 1e-5))
    del clf

    reg = LGBMRegressor(n_estimators=max(80, round(0.8 * n_estimators)), objective="huber", **common_kw)
    reg.fit(x_tr, epi_tr, sample_weight=w_tr)
    p_reg = reg.predict(x_te)
    del reg

    score = _zscore_1d(p_clf) + 0.45 * _zscore_1d(p_reg)

    pol_mask = g_tr != 0
    n_pol_pos = int((g_tr[pol_mask] == 1).sum())
    n_pol_buf = int((g_tr[pol_mask] == -1).sum())
    if n_pol_pos >= 5 and n_pol_buf >= 5:
        pol_min_child = min(40, max(5, int(pol_mask.sum()) // 150))
        pol_clf = LGBMClassifier(
            n_estimators=min(320, n_estimators),
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=pol_min_child,
            reg_lambda=1.0,
            n_jobs=n_jobs,
            random_state=seed + 7,
            verbose=-1,
        )
        pol_y = (g_tr[pol_mask] == 1).astype(np.int32)
        pol_clf.fit(x_tr[pol_mask], pol_y, sample_weight=w_tr[pol_mask])
        p_pol = sp_logit(np.clip(pol_clf.predict_proba(x_te)[:, 1], 1e-5, 1.0 - 1e-5))
        del pol_clf
        score = score + 0.15 * _zscore_1d(p_pol)

    return _zscore_1d(score)


def _train_predict_neural(
    store: SLxGOStore,
    ic_gene_ont: np.ndarray,
    node_topo: np.ndarray,
    tr_full: pl.DataFrame,
    ga_tr: np.ndarray,
    gb_tr: np.ndarray,
    pair_tr: np.ndarray,
    ctx_tr: np.ndarray | None,
    has_cell_tr: np.ndarray | None,
    y_tr: np.ndarray,
    epi_tr: np.ndarray,
    g_tr: np.ndarray,
    ga_te: np.ndarray,
    gb_te: np.ndarray,
    pair_te: np.ndarray,
    ctx_te: np.ndarray | None,
    has_cell_te: np.ndarray | None,
    *,
    universal_only: bool,
    device: torch.device,
    seed: int,
    n_epochs: int = 36,
    neg_per_pos: float = 10.0,
) -> np.ndarray:
    """Train full-dim GPU SLxGOPlusNet using zero-discard SignedPairEpochSampler."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Fit feature standardization strictly on training rows.
    mu_p = pair_tr.mean(axis=0, keepdims=True)
    sd_p = np.maximum(pair_tr.std(axis=0, keepdims=True), 1e-4)
    pair_tr_n = np.clip((pair_tr - mu_p) / sd_p, -6.0, 6.0).astype(np.float32)
    pair_te_n = np.clip((pair_te - mu_p) / sd_p, -6.0, 6.0).astype(np.float32)

    ctx_tr_n: np.ndarray | None = None
    ctx_te_n: np.ndarray | None = None
    if not universal_only and ctx_tr is not None and ctx_te is not None:
        mu_c = ctx_tr.mean(axis=0, keepdims=True)
        sd_c = np.maximum(ctx_tr.std(axis=0, keepdims=True), 1e-4)
        ctx_tr_n = np.clip((ctx_tr - mu_c) / sd_c, -6.0, 6.0).astype(np.float32)
        ctx_te_n = np.clip((ctx_te - mu_c) / sd_c, -6.0, 6.0).astype(np.float32)

    med_buf = torch.from_numpy(store.global_medcpt).to(device)
    ont_buf = torch.from_numpy(np.hstack([ic_gene_ont, node_topo]).astype(np.float32)).to(device)
    go_buf = None if universal_only else torch.from_numpy(store.global_go_svd).to(device)
    dom_buf = None if universal_only else torch.from_numpy(store.global_dom_svd).to(device)

    net = SLxGOPlusNet(pair_dim=pair_tr_n.shape[1], universal_only=universal_only).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=5e-5)

    sampler = SignedPairEpochSampler(tr_full, neg_per_pos=neg_per_pos, seed=seed)
    fallback_rng = np.random.default_rng(seed)

    net.train()
    for _ in range(n_epochs):
        if sampler.species:
            ep_idx, ep_w = sampler.sample_epoch()
        else:
            ep_idx = fallback_rng.permutation(len(tr_full))
            ep_w = np.ones(len(ep_idx), dtype=np.float32)

        bs = min(4096, max(128, len(ep_idx) // 40))
        for s0 in range(0, len(ep_idx), bs):
            b_idx = ep_idx[s0 : s0 + bs]
            wb = torch.from_numpy(ep_w[s0 : s0 + bs]).to(device)
            ia = torch.from_numpy(ga_tr[b_idx].astype(np.int64)).to(device)
            ib = torch.from_numpy(gb_tr[b_idx].astype(np.int64)).to(device)
            px = torch.from_numpy(pair_tr_n[b_idx]).to(device)
            yb = torch.from_numpy(y_tr[b_idx]).to(device)
            eb = torch.from_numpy(epi_tr[b_idx]).to(device)
            gb_cls = torch.from_numpy(g_tr[b_idx]).to(device)

            go_a = None if go_buf is None else go_buf[ia]
            go_b = None if go_buf is None else go_buf[ib]
            dom_a = None if dom_buf is None else dom_buf[ia]
            dom_b = None if dom_buf is None else dom_buf[ib]
            cx = None if ctx_tr_n is None else torch.from_numpy(ctx_tr_n[b_idx]).to(device)
            hc = None if has_cell_tr is None else torch.from_numpy(has_cell_tr[b_idx]).to(device)

            out = net(
                med_buf[ia],
                med_buf[ib],
                ont_buf[ia],
                ont_buf[ib],
                px,
                go_a=go_a,
                go_b=go_b,
                dom_a=dom_a,
                dom_b=dom_b,
                ctx_x=cx,
                has_cell=hc,
            )
            lbce = (F.binary_cross_entropy_with_logits(out[:, 0], yb, reduction="none") * wb).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], eb, reduction="none") * wb).mean()

            pmask = gb_cls != 0
            if bool(pmask.any()):
                pol_t = (gb_cls[pmask] == 1).to(dtype=out.dtype)
                wb_p = wb[pmask]
                lpol = (
                    F.binary_cross_entropy_with_logits(out[pmask, 2], pol_t, reduction="none") * wb_p
                ).mean() / torch.clamp(wb_p.mean(), min=1e-4)
                loss = lbce + 0.35 * lepi + 0.20 * lpol
            else:
                loss = lbce + 0.35 * lepi

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

    net.eval()
    n_te = len(ga_te)
    o_sl = np.empty(n_te, dtype=np.float64)
    o_epi = np.empty(n_te, dtype=np.float64)
    o_pol = np.empty(n_te, dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, n_te, 16_384):
            e0 = min(s0 + 16_384, n_te)
            ia = torch.from_numpy(ga_te[s0:e0].astype(np.int64)).to(device)
            ib = torch.from_numpy(gb_te[s0:e0].astype(np.int64)).to(device)
            px = torch.from_numpy(pair_te_n[s0:e0]).to(device)
            go_a = None if go_buf is None else go_buf[ia]
            go_b = None if go_buf is None else go_buf[ib]
            dom_a = None if dom_buf is None else dom_buf[ia]
            dom_b = None if dom_buf is None else dom_buf[ib]
            cx = None if ctx_te_n is None else torch.from_numpy(ctx_te_n[s0:e0]).to(device)
            hc = None if has_cell_te is None else torch.from_numpy(has_cell_te[s0:e0]).to(device)

            out = net(
                med_buf[ia],
                med_buf[ib],
                ont_buf[ia],
                ont_buf[ib],
                px,
                go_a=go_a,
                go_b=go_b,
                dom_a=dom_a,
                dom_b=dom_b,
                ctx_x=cx,
                has_cell=hc,
            )
            arr = out.cpu().numpy()
            o_sl[s0:e0] = arr[:, 0]
            o_epi[s0:e0] = arr[:, 1]
            o_pol[s0:e0] = arr[:, 2]

    del net, opt, sched, med_buf, ont_buf, go_buf, dom_buf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    has_pol = bool(((g_tr == 1).sum() >= 5) and ((g_tr == -1).sum() >= 5))
    nn_score = _zscore_1d(o_sl) + 0.45 * _zscore_1d(o_epi) + (0.15 * _zscore_1d(o_pol) if has_pol else 0.0)
    return _zscore_1d(nn_score)


def fit_and_predict_slxgo(
    store: SLxGOStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    n_epochs: int = 36,
    topo_epochs: int = 15,
    lgb_estimators: int = 480,
) -> np.ndarray:
    """Fit full-data network-independent SLxGO+ on `tr_df` and score `te_df`."""
    del va_df, track_name
    if len(te_df) == 0:
        return np.zeros(0, dtype=np.float64)

    device = get_device()
    tr_full, w_tr, epi_tr = prepare_signed_training_data(tr_df)
    y_tr = tr_full["label"].to_numpy().astype(np.float32)
    g_tr = (
        tr_full["gi_class"].to_numpy().astype(np.int8)
        if "gi_class" in tr_full.columns
        else y_tr.astype(np.int8)
    )

    ic_pack = fit_ontology_ic(store, tr_full)
    med_svd = _fit_medcpt_svd_global(store, tr_full, seed=seed)

    if universal_only:
        h_ctx = None
    else:
        tr_human = tr_full.filter(pl.col("species") == "human")
        tr_h = set(tr_human["gene_a"].to_list()) | set(tr_human["gene_b"].to_list())
        h_ctx = load_human_cell_context(tr_h if len(tr_h) >= 32 else None)

    topo = fit_topology_approximator(
        store,
        ic_pack,
        tr_full,
        device=device,
        seed=seed,
        epochs=topo_epochs,
    )

    ga_tr, gb_tr, pair_tr, ctx_tr, has_cell_tr = extract_pair_tensors(
        tr_full,
        store,
        ic_pack,
        topo,
        h_ctx,
        universal_only=universal_only,
        device=device,
    )
    ga_te, gb_te, pair_te, ctx_te, has_cell_te = extract_pair_tensors(
        te_df,
        store,
        ic_pack,
        topo,
        h_ctx,
        universal_only=universal_only,
        device=device,
    )

    # Free frozen topology MLP weights before LightGBM / main GPU training.
    node_topo = topo.gene_node_topo
    del topo
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Branch 1: Full-data LightGBM (100% of tr_df, zero data discarding).
    x_tr_lgb = _build_lgb_matrix(
        pair_tr, ga_tr, gb_tr, med_svd, store, ctx_tr, universal_only=universal_only
    )
    x_te_lgb = _build_lgb_matrix(
        pair_te, ga_te, gb_te, med_svd, store, ctx_te, universal_only=universal_only
    )
    p_lgb = _train_predict_lgb(
        x_tr_lgb,
        y_tr,
        epi_tr,
        w_tr,
        g_tr,
        x_te_lgb,
        seed=seed,
        n_estimators=lgb_estimators,
    )
    del x_tr_lgb, x_te_lgb, med_svd
    gc.collect()

    # Branch 2: Full-dim GPU PyTorch semantic cross-encoder with SignedPairEpochSampler.
    p_nn = _train_predict_neural(
        store,
        ic_pack.global_gene_ont,
        node_topo,
        tr_full,
        ga_tr,
        gb_tr,
        pair_tr,
        ctx_tr,
        has_cell_tr,
        y_tr,
        epi_tr,
        g_tr,
        ga_te,
        gb_te,
        pair_te,
        ctx_te,
        has_cell_te,
        universal_only=universal_only,
        device=device,
        seed=seed,
        n_epochs=n_epochs,
    )

    pred = np.nan_to_num(0.50 * p_lgb + 0.50 * p_nn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    return pred


def main() -> None:
    store = cache(SLxGOStore)
    run_standard_tracks(
        name="slxgo",
        family="GO Semantic + BioText + Expr",
        year="2026",
        paper="SLxGO+ (Baskar et al., bioRxiv 2026)",
        notes=(
            "Strictly network-independent SLxGO+ combining aspect-separated GO/PANTHER/domain/pathway "
            "sparse CSR IC similarities, CV3-safe ANN functional-topology approximation, full-dim "
            "MedCPT semantic cross-encoder with gated cell-line transcriptomic FiLM, and full-data "
            "LightGBM binary + signed epistasis + polarity heads."
        ),
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_and_predict_slxgo(store(), tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
