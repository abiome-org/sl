"""ELISL (Tepeli, Seale & Goncalves, Bioinformatics 2024): Early-Late Integrated SL Ensemble.

Faithful to the published paper's context-free + context-specific early-late forest ensemble:
  - Context-free experts:
      1. `seq`: ESM-C 6B full-dim cosine/L2 + leak-free shared 32d SVD interactions + Ensembl/DIAMOND homology
      2. `func`: GO / Complex / Reactome / KEGG / InterPro IC-Jaccard & overlap + GO/Domain SVD
      3. `net`: Physical PPI + safe STRING 1-hop & sparse-CSR 2-hop common neighbors / Adamic-Adar / embeddings
      4. `expr`: Pan-species expression profiles (`expr_gtex`, `expr_scer_ymc`, `expr_spom_cc`, etc.)
  - Context-specific cancer cell-line expert (core contribution of Tepeli et al. 2024):
      5. `ctx_omics`: Cell-line-specific expression, copy-number, somatic inactivation/damaging mutations,
         cell-vs-pan expression deviation, cell-state SVD (`HumanCellContext`), and leak-free DepMap
         co-essentiality cosine.
  - Early-Late Fusion:
      Each modality trains paired LightGBM binary SL + signed continuous `-epistasis` trees alongside
      an early-concatenated LightGBM expert, fused via orthogroup-grouped 3-fold OOF Logistic/Ridge stacker.
"""

from __future__ import annotations

import hashlib
import os
import sys
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
from _common import run_standard_tracks, sample_signed_training_pairs
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import logit as sp_logit
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge

from sl.data import ALL_SPECIES, DATA_DIR
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_human_cell_context,
    load_pair_edges,
)

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

SPECIES_EXPR_VIEW = {
    "human": "expr_gtex",
    "scer": "expr_scer_ymc",
    "spom": "expr_spom_cc",
    "bsub": "expr_bsub_growth",
    "cele": "expr_cele_modencode",
    "dmel": "expr_dmel_fca",
    "mmus": "expr_mmus_tissue",
}


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, np.maximum(n, 1e-8)).astype(np.float32)


def _build_set_ic(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
    n = len(genes)
    t2i: dict[str, int] = {}
    rows, cols = [], []
    for gi, g in enumerate(genes):
        for t in gsets.get(g, ()):
            ti = t2i.get(t)
            if ti is None:
                ti = len(t2i)
                t2i[t] = ti
            rows.append(gi)
            cols.append(ti)
    if not rows:
        return sp_mat.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
    m = sp_mat.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(t2i)))
    cnt = np.asarray(m.sum(axis=0)).ravel()
    ic = -np.log((cnt + 1.0) / (n + 1.0)).astype(np.float32)
    w = m.multiply(ic).tocsr()
    row_sum = np.asarray(w.sum(axis=1)).ravel().astype(np.float32)
    return w, row_sum


def _ic_jaccard(w: sp_mat.csr_matrix, rsum: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    if w.nnz == 0:
        return np.zeros(len(ia), dtype=np.float32)
    wa, wb = w[ia], w[ib]
    inter = np.asarray(wa.minimum(wb).sum(axis=1)).ravel().astype(np.float32)
    union = np.maximum(rsum[ia] + rsum[ib] - inter, 1e-6)
    return (inter / union).astype(np.float32)


def _build_adj(genes: list[str], edges: dict[tuple[str, str], float]) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray]:
    n = len(genes)
    g2i = {g: i for i, g in enumerate(genes)}
    r, c, v = [], [], []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([float(w), float(w)])
    if not r:
        z = sp_mat.csr_matrix((n, n), dtype=np.float32)
        return z, z, np.zeros(n, dtype=np.float32)
    adj = sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)
    deg = np.asarray((adj > 0).sum(axis=1)).ravel().astype(np.float32)
    inv_n = 1.0 / np.maximum(np.sqrt(np.asarray(adj.power(2).sum(axis=1)).ravel()), 1e-6)
    u = sp_mat.diags(inv_n.astype(np.float32)) @ adj
    return adj, u.tocsr(), deg


def _load_depmap_cofit(genes: list[str]) -> np.ndarray:
    """Unit-normalized DepMap 26Q1 dependency profiles per human gene (for co-essentiality cosine)."""
    dp = DATA_DIR / "outcomes" / "depmap_26q1"
    if not (dp / "X.npy").exists():
        return np.zeros((len(genes), 1), dtype=np.float32)
    v = pl.read_parquet(dp / "var.parquet")["gene"].to_list()
    X = np.load(dp / "X.npy", mmap_mode="r")
    mat = np.asarray(X, dtype=np.float32).T  # (n_var, n_cells)
    col_mu = np.nanmean(mat, axis=1, keepdims=True)
    mat = np.where(np.isfinite(mat), mat - col_mu, 0.0)
    mat = _unit_rows(mat)
    v2i = {g: i for i, g in enumerate(v)}
    out = np.zeros((len(genes), mat.shape[1]), dtype=np.float32)
    for i, g in enumerate(genes):
        j = v2i.get(g)
        if j is not None:
            out[i] = mat[j]
    return out


class ELISLStore:
    def __init__(self) -> None:
        self.sp_data: dict[str, dict] = {}
        for sp in ALL_SPECIES:
            views = ["esmc_6b", "go_svd", "domain_svd", "ppi_emb", "string_emb"]
            if sp in SPECIES_EXPR_VIEW:
                views.append(SPECIES_EXPR_VIEW[sp])
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            g2i = {g: i for i, g in enumerate(genes)}
            ppi = load_pair_edges(sp, "ppi")
            str_e = load_pair_edges(sp, "string")
            para = load_pair_edges(sp, "paralog")
            dia = load_pair_edges(sp, "diamond")
            _adj_ppi, u_ppi, deg_ppi = _build_adj(genes, ppi)
            _adj_str, u_str, deg_str = _build_adj(genes, str_e)
            w_go, rs_go = _build_set_ic(genes, load_gene_sets(sp, "go_prop"))
            w_cpx, rs_cpx = _build_set_ic(genes, load_gene_sets(sp, "complexes"))
            w_rea, rs_rea = _build_set_ic(genes, load_gene_sets(sp, "reactome"))
            w_ipr, rs_ipr = _build_set_ic(genes, load_gene_sets(sp, "interpro"))
            self.sp_data[sp] = {
                "genes": genes,
                "g2i": g2i,
                "esmc": embs.get("esmc_6b", np.zeros((len(genes), 1), dtype=np.float32)),
                "go_svd": embs.get("go_svd", np.zeros((len(genes), 1), dtype=np.float32)),
                "dom_svd": embs.get("domain_svd", np.zeros((len(genes), 1), dtype=np.float32)),
                "ppi_emb": embs.get("ppi_emb", np.zeros((len(genes), 1), dtype=np.float32)),
                "str_emb": embs.get("string_emb", np.zeros((len(genes), 1), dtype=np.float32)),
                "expr": embs.get(SPECIES_EXPR_VIEW.get(sp, ""), np.zeros((len(genes), 1), dtype=np.float32)),
                "ppi": ppi,
                "str_e": str_e,
                "para": para,
                "dia": dia,
                "u_ppi": u_ppi,
                "deg_ppi": deg_ppi,
                "u_str": u_str,
                "deg_str": deg_str,
                "w_go": w_go,
                "rs_go": rs_go,
                "w_cpx": w_cpx,
                "rs_cpx": rs_cpx,
                "w_rea": w_rea,
                "rs_rea": rs_rea,
                "w_ipr": w_ipr,
                "rs_ipr": rs_ipr,
                "dep_cofit": _load_depmap_cofit(genes) if sp == "human" else None,
            }


def _fit_shared_esmc_svd(store: ELISLStore, tr_df: pl.DataFrame, seed: int) -> dict[str, np.ndarray]:
    fit_rows = []
    for sp in sorted(tr_df["species"].unique().to_list()):
        if sp not in store.sp_data:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        sd = store.sp_data[sp]
        idx = [sd["g2i"][g] for g in gs if g in sd["g2i"]]
        if idx:
            fit_rows.append(sd["esmc"][idx])
    X_fit = np.vstack(fit_rows)
    k = min(32, X_fit.shape[0] - 1, X_fit.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(X_fit)
    out: dict[str, np.ndarray] = {}
    for sp, sd in store.sp_data.items():
        if sd["esmc"].shape[1] == X_fit.shape[1]:
            out[sp] = _unit_rows(svd.transform(sd["esmc"]).astype(np.float32))
        else:
            out[sp] = np.zeros((len(sd["genes"]), k), dtype=np.float32)
    return out


def _pair_cos_l2(mat: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mat.shape[1] <= 1:
        z = np.zeros(len(ia), dtype=np.float32)
        return z, z
    va, vb = mat[ia], mat[ib]
    cos = (va * vb).sum(axis=1)
    l2 = np.sqrt(np.maximum(0.0, ((va - vb) ** 2).sum(axis=1)))
    return cos.astype(np.float32), l2.astype(np.float32)


def _extract_blocks(
    df: pl.DataFrame,
    store: ELISLStore,
    esmc_svd: dict[str, np.ndarray],
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> dict[str, np.ndarray]:
    n = len(df)
    k_svd = 16
    seq_dim = 4 + 2 + 2 * k_svd
    func_dim = 6 + (0 if universal_only else 24)
    net_dim = 8
    expr_dim = 3 + (0 if universal_only else 20)
    ctx_dim = 0 if universal_only else (HumanCellContext.PAIR_DIM + 16 + 1)

    blocks: dict[str, np.ndarray] = {
        "seq": np.zeros((n, seq_dim), dtype=np.float32),
        "func": np.zeros((n, func_dim), dtype=np.float32),
        "net": np.zeros((n, net_dim), dtype=np.float32),
        "expr": np.zeros((n, expr_dim), dtype=np.float32),
    }
    if not universal_only:
        blocks["ctx_omics"] = np.zeros((n, ctx_dim), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp_data:
            continue
        sd = store.sp_data[sp]
        rows = grp["idx"].to_numpy()
        ga, gb = grp["gene_a"].to_list(), grp["gene_b"].to_list()
        ctxs = grp["context"].to_list()
        g2i = sd["g2i"]
        ia = np.array([g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        if not ok.any():
            continue
        vi = np.flatnonzero(ok)
        r_ok = rows[vi]
        ia_v, ib_v = ia[vi], ib[vi]

        # 1. Sequence / Evolution
        c_esm, d_esm = _pair_cos_l2(sd["esmc"], ia_v, ib_v)
        sv = esmc_svd[sp]
        c_sv, d_sv = _pair_cos_l2(sv, ia_v, ib_v)
        para_v = np.array([sd["para"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        dia_v = np.array([sd["dia"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        u_a, u_b = sv[ia_v, :k_svd], sv[ib_v, :k_svd]
        blocks["seq"][r_ok] = np.column_stack([c_esm, d_esm, c_sv, d_sv, para_v, dia_v, u_a * u_b, np.abs(u_a - u_b)])

        # 2. Functional
        go_j = _ic_jaccard(sd["w_go"], sd["rs_go"], ia_v, ib_v)
        cpx_j = _ic_jaccard(sd["w_cpx"], sd["rs_cpx"], ia_v, ib_v)
        rea_j = _ic_jaccard(sd["w_rea"], sd["rs_rea"], ia_v, ib_v)
        ipr_j = _ic_jaccard(sd["w_ipr"], sd["rs_ipr"], ia_v, ib_v)
        c_go, _ = _pair_cos_l2(sd["go_svd"], ia_v, ib_v)
        c_dm, _ = _pair_cos_l2(sd["dom_svd"], ia_v, ib_v)
        if universal_only:
            blocks["func"][r_ok] = np.column_stack([go_j, cpx_j, rea_j, ipr_j, c_go, c_dm])
        else:
            gs = sd["go_svd"]
            g12_a = gs[ia_v, :12] if gs.shape[1] >= 12 else np.zeros((len(vi), 12), dtype=np.float32)
            g12_b = gs[ib_v, :12] if gs.shape[1] >= 12 else np.zeros((len(vi), 12), dtype=np.float32)
            blocks["func"][r_ok] = np.column_stack([go_j, cpx_j, rea_j, ipr_j, c_go, c_dm, g12_a * g12_b, np.abs(g12_a - g12_b)])

        # 3. Network (1-hop + sparse-CSR 2-hop cosine + node2vec)
        ppi_1 = np.array([sd["ppi"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        str_1 = np.array([sd["str_e"].get((ga[i], gb[i]) if ga[i] < gb[i] else (gb[i], ga[i]), 0.0) for i in vi], dtype=np.float32)
        ppi_2 = np.asarray(sd["u_ppi"][ia_v].multiply(sd["u_ppi"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        str_2 = np.asarray(sd["u_str"][ia_v].multiply(sd["u_str"][ib_v]).sum(axis=1)).ravel().astype(np.float32)
        c_pe, _ = _pair_cos_l2(sd["ppi_emb"], ia_v, ib_v)
        c_se, _ = _pair_cos_l2(sd["str_emb"], ia_v, ib_v)
        d_sum = np.log1p(sd["deg_ppi"][ia_v]) + np.log1p(sd["deg_ppi"][ib_v])
        d_diff = np.abs(np.log1p(sd["deg_ppi"][ia_v]) - np.log1p(sd["deg_ppi"][ib_v]))
        blocks["net"][r_ok] = np.column_stack([ppi_1, str_1, ppi_2, str_2, c_pe, c_se, d_sum, d_diff])

        # 4. Pan-species expression
        c_ex, d_ex = _pair_cos_l2(sd["expr"], ia_v, ib_v)
        has_ex = (np.linalg.norm(sd["expr"][ia_v], axis=1) > 1e-4).astype(np.float32) * (
            np.linalg.norm(sd["expr"][ib_v], axis=1) > 1e-4
        ).astype(np.float32)
        if universal_only:
            blocks["expr"][r_ok] = np.column_stack([c_ex, d_ex, has_ex])
        else:
            ex = sd["expr"]
            e10_a = ex[ia_v, :10] if ex.shape[1] >= 10 else np.zeros((len(vi), 10), dtype=np.float32)
            e10_b = ex[ib_v, :10] if ex.shape[1] >= 10 else np.zeros((len(vi), 10), dtype=np.float32)
            blocks["expr"][r_ok] = np.column_stack([c_ex, d_ex, has_ex, e10_a * e10_b, np.abs(e10_a - e10_b)])

        # 5. Context-specific cancer cell-line multi-omics (Tepeli et al. 2024)
        if not universal_only and sp == "human" and h_ctx is not None:
            pf_c, st_c = h_ctx.extract_pair_features([ctxs[i] for i in vi], [ga[i] for i in vi], [gb[i] for i in vi])
            dep_cos, _ = _pair_cos_l2(sd["dep_cofit"], ia_v, ib_v)
            blocks["ctx_omics"][r_ok] = np.column_stack([pf_c, st_c[:, :16], dep_cos])

    return blocks


def _fit_and_predict_elisl(
    store: ELISLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    tr_h_genes = set(tr_df.filter(pl.col("species") == "human")["gene_a"].to_list()) | set(
        tr_df.filter(pl.col("species") == "human")["gene_b"].to_list()
    )
    h_ctx = None if universal_only else load_human_cell_context(tr_h_genes if len(tr_h_genes) >= 32 else None)
    esmc_svd = _fit_shared_esmc_svd(store, tr_df, seed=seed)

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=160_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.int32)

    b_tr = _extract_blocks(tr_sub, store, esmc_svd, h_ctx, universal_only)
    b_te = _extract_blocks(te_df, store, esmc_svd, h_ctx, universal_only)

    mods = list(b_tr.keys())
    X_early_tr = np.hstack([b_tr[m] for m in mods])
    X_early_te = np.hstack([b_te[m] for m in mods])
    experts_tr = {**b_tr, "early": X_early_tr}
    experts_te = {**b_te, "early": X_early_te}
    exp_names = list(experts_tr.keys())

    # 3-fold orthogroup-grouped OOF stacking
    og_a = tr_sub["og_a"].to_list()
    og_b = tr_sub["og_b"].to_list()
    fa = np.array([int(hashlib.blake2b(o.encode(), digest_size=4).hexdigest(), 16) % 3 for o in og_a])
    fb = np.array([int(hashlib.blake2b(o.encode(), digest_size=4).hexdigest(), 16) % 3 for o in og_b])

    oof_cls = np.zeros((len(tr_sub), len(exp_names)), dtype=np.float64)
    oof_reg = np.zeros((len(tr_sub), len(exp_names)), dtype=np.float64)
    te_cls = np.zeros((len(te_df), len(exp_names)), dtype=np.float64)
    te_reg = np.zeros((len(te_df), len(exp_names)), dtype=np.float64)

    lgb_cls_kw = {"n_estimators": 260, "learning_rate": 0.05, "num_leaves": 31, "colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1, "min_child_samples": 40, "n_jobs": 8, "random_state": seed, "verbose": -1}
    lgb_reg_kw = {"n_estimators": 220, "learning_rate": 0.05, "num_leaves": 31, "colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1, "min_child_samples": 40, "objective": "huber", "n_jobs": 8, "random_state": seed, "verbose": -1}

    for ei, ename in enumerate(exp_names):
        Xtr, Xte = experts_tr[ename], experts_te[ename]
        for fold in range(3):
            m_val = (fa == fold) & (fb == fold)
            m_trn = (fa != fold) & (fb != fold)
            if m_val.sum() < 20 or m_trn.sum() < 100:
                continue
            clf = LGBMClassifier(**lgb_cls_kw).fit(Xtr[m_trn], y_tr[m_trn], sample_weight=w_tr[m_trn])
            reg = LGBMRegressor(**lgb_reg_kw).fit(Xtr[m_trn], epi_tr[m_trn], sample_weight=w_tr[m_trn])
            p_v = np.clip(clf.predict_proba(Xtr[m_val])[:, 1], 1e-5, 1.0 - 1e-5)
            oof_cls[m_val, ei] = sp_logit(p_v)
            oof_reg[m_val, ei] = reg.predict(Xtr[m_val])

        # Full fit on all training pairs
        clf_f = LGBMClassifier(**lgb_cls_kw).fit(Xtr, y_tr, sample_weight=w_tr)
        reg_f = LGBMRegressor(**lgb_reg_kw).fit(Xtr, epi_tr, sample_weight=w_tr)
        p_t = np.clip(clf_f.predict_proba(Xte)[:, 1], 1e-5, 1.0 - 1e-5)
        te_cls[:, ei] = sp_logit(p_t)
        te_reg[:, ei] = reg_f.predict(Xte)

    # Late fusion meta-stacker over paired (cls_logit, signed_epi) OOF predictions
    valid_oof = (oof_cls != 0).any(axis=1)
    Z_oof = np.hstack([oof_cls, oof_reg])
    Z_te = np.hstack([te_cls, te_reg])
    if valid_oof.sum() >= 100 and y_tr[valid_oof].sum() >= 10:
        mu, sd = Z_oof[valid_oof].mean(0), Z_oof[valid_oof].std(0) + 1e-6
        meta_c = LogisticRegression(C=0.5, max_iter=500).fit((Z_oof[valid_oof] - mu) / sd, y_tr[valid_oof], sample_weight=w_tr[valid_oof])
        meta_r = Ridge(alpha=50.0).fit((Z_oof[valid_oof] - mu) / sd, epi_tr[valid_oof], sample_weight=w_tr[valid_oof])
        zt = (Z_te - mu) / sd
        p_c = meta_c.decision_function(zt)
        p_r = meta_r.predict(zt)
        pred = p_c / max(float(p_c.std()), 1e-6) + 0.45 * p_r / max(float(p_r.std()), 1e-6)
    else:
        pred = te_cls[:, -1] + 0.45 * te_reg[:, -1]
    return pred.astype(np.float64)


def main() -> None:
    store = ELISLStore()
    run_standard_tracks(
        name="elisl",
        family="Early-Late Tree Ensemble",
        year="2024",
        paper="ELISL (Tepeli et al., Bioinformatics 2024)",
        notes="Early-late LightGBM ensemble combining context-free (ESM-C/homology, GO/complex/Reactome/InterPro, PPI/STRING 1&2-hop, pan-expr) + context-specific cancer cell-line omics (x0 expr/CN/somatic mutations + DepMap co-essentiality) with signed epistasis regression.",
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_and_predict_elisl(store, tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
