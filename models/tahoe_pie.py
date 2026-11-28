"""Tahoe-x1 3B + PIE Perceiver-IO (bioRxiv 2025-2026) on SLB 1 strict CV3 & cross-species.

Faithful multimodal Perceiver-IO gene bottleneck + perturbation foundation model architecture
evaluated on SLB 1 strict-CV3 (`cv3`) and zero-shot cross-species human (`xspecies`) tracks:

  1. Modality Token Bank per Gene (`d = 64`):
     Projects each available per-gene modality into `d = 64` tokens with learned modality
     type embeddings, explicit presence masks, and training-time modality dropout:
       - `tahoe_x1_3b`: 3B perturbation foundation model (human, leak-free 128d TruncatedSVD)
       - `esmc_6b`: universal protein LM projected via ONE shared leak-free 64d TruncatedSVD
       - `qwen3_4b_256`: universal 256d masked functional/literature embedding
       - `go_svd`: 64d Gene Ontology SVD (Procrustes-aligned on CV3; masked on xspecies)
       - `domain_svd`: 64d protein domain SVD (Procrustes-aligned on CV3; masked on xspecies)
       - `ppi_emb`: physical PPI network embedding (Procrustes-aligned on CV3; masked on xspecies)
       - `string_emb`: safe STRING network embedding (Procrustes-aligned on CV3; masked on xspecies)

  2. Perceiver-IO Gene Latent Bottleneck (`L = 4` latents -> `z_g in R^128`):
     `L = 4` learned latent queries cross-attend over present modality tokens (strictly
     respecting `key_padding_mask` with zero-modality NaN guard), followed by 1 multi-head
     self-attention + SwiGLU FFN block, pooled into `z_g in R^128`.

  3. Symmetric Pair Head:
     Combines `[0.5*(z_a + z_b), |z_a - z_b|, z_a * z_b]` + symmetric low-rank cross-latent
     bilinear terms + raw/centered cosine similarities (`cos_tahoe` when human CV3,
     `cos_esmc`, `cos_qwen`, `cos_go`, `cos_domain`, `cos_ppi_emb`, `cos_string_emb`) +
     physical PPI, 2-hop PPI, safe STRING, 2-hop STRING, Ensembl/DIAMOND paralog identity,
     GO Jaccard/overlap, and shared protein complex -> Residual MLP predicting SL logit
     (weighted BCE + within-batch ranking) and continuous `-epistasis` (Huber).

Strict CV3 & Zero Leakage:
  - Zero gene IDs, zero holdout labels, and zero val/test family features ever enter SVD,
    centering, Procrustes alignment, scalar standardization, or model training.
  - Pair scoring is bit-for-bit symmetric: `score(A, B) == score(B, A)`.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Any

# Enforce CPU-only execution and 6-thread cap prior to numerical imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

import numpy as np
import polars as pl
import scipy.sparse as sp_sparse
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.data import HEADLINE_SPECIES, load_families, load_split
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

torch.set_num_threads(6)
DEVICE = torch.device("cpu")

TOKEN_DIM = 64
NUM_LATENTS = 4
GENE_LATENT_DIM = 128
SVD_DIM = 64
TAHOE_SVD_DIM = 128
QWEN_DIM = 256
NUM_MODALITIES = 7
SCALAR_DIM = 23
TAHOE_SCALAR_COLS = 4
PAIR_CHUNK = 4096

MODALITY_NAMES: tuple[str, ...] = (
    "tahoe_x1_3b",
    "esmc_6b",
    "qwen3_4b_256",
    "go_svd",
    "domain_svd",
    "ppi_emb",
    "string_emb",
)


def _unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize non-zero rows and return `(unit_mat, has_row_mask)`."""
    mat = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    has = norms[:, 0] > 1e-6
    out = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _pad_or_trunc(mat: np.ndarray, target_dim: int) -> np.ndarray:
    """Pad with zeros or truncate columns to `target_dim`."""
    n, d = mat.shape
    if d == target_dim:
        return mat.astype(np.float32, copy=False)
    if d > target_dim:
        return mat[:, :target_dim].astype(np.float32, copy=True)
    out = np.zeros((n, target_dim), dtype=np.float32)
    if d > 0:
        out[:, :d] = mat
    return out


def _center_unit(mat: np.ndarray, has: np.ndarray, fit_mask: np.ndarray | None = None) -> np.ndarray:
    """Mean-center active rows (using `fit_mask & has` if given) and re-normalize to unit length."""
    ref = (has & fit_mask) if fit_mask is not None else has
    if int(ref.sum()) < 8:
        ref = has
    if int(ref.sum()) == 0 or mat.shape[1] == 0:
        return np.zeros_like(mat, dtype=np.float32)
    mu = mat[ref].mean(axis=0, keepdims=True)
    centered = mat - mu
    norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    out = np.where(has[:, None], centered / norms, 0.0).astype(np.float32)
    return out


def _build_set_csr(genes: list[str], gene_sets: dict[str, set[str]]) -> tuple[sp_sparse.csr_matrix, np.ndarray]:
    """Build binary CSR matrix `(N_genes, N_terms)` and per-gene term count array."""
    n_genes = len(genes)
    term_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for gi, g in enumerate(genes):
        terms = gene_sets.get(g)
        if not terms:
            continue
        for t in terms:
            ti = term_to_idx.get(t)
            if ti is None:
                ti = len(term_to_idx)
                term_to_idx[t] = ti
            rows.append(gi)
            cols.append(ti)
    if not rows:
        empty = sp_sparse.csr_matrix((n_genes, 1), dtype=np.float32)
        return empty, np.zeros(n_genes, dtype=np.float32)
    data = np.ones(len(rows), dtype=np.float32)
    mat = sp_sparse.csr_matrix((data, (rows, cols)), shape=(n_genes, len(term_to_idx)), dtype=np.float32)
    counts = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    return mat, counts


def _build_edge_structures(
    n_genes: int,
    g2i: dict[str, int],
    edges: dict[tuple[str, str], float],
    need_csr: bool = False,
) -> tuple[np.ndarray, np.ndarray, sp_sparse.csr_matrix | None]:
    """Build sorted canonical pair keys for O(log E) lookup and optional row-L2-normalized CSR."""
    if not edges:
        empty_k = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float32)
        empty_csr = sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32) if need_csr else None
        return empty_k, empty_v, empty_csr

    keys: list[int] = []
    vals: list[float] = []
    rows: list[int] = []
    cols: list[int] = []
    sym_vals: list[float] = []

    for (ga, gb), w in edges.items():
        ia = g2i.get(ga)
        ib = g2i.get(gb)
        if ia is None or ib is None or ia == ib or w <= 0.0:
            continue
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        fw = float(w)
        keys.append(lo * n_genes + hi)
        vals.append(fw)
        if need_csr:
            rows.extend((lo, hi))
            cols.extend((hi, lo))
            sym_vals.extend((fw, fw))

    if not keys:
        empty_k = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float32)
        empty_csr = sp_sparse.csr_matrix((n_genes, n_genes), dtype=np.float32) if need_csr else None
        return empty_k, empty_v, empty_csr

    k_arr = np.asarray(keys, dtype=np.int64)
    v_arr = np.asarray(vals, dtype=np.float32)
    order = np.argsort(k_arr)
    k_arr = k_arr[order]
    v_arr = v_arr[order]

    if not need_csr:
        return k_arr, v_arr, None

    adj = sp_sparse.csr_matrix(
        (np.asarray(sym_vals, dtype=np.float32), (rows, cols)),
        shape=(n_genes, n_genes),
        dtype=np.float32,
    )
    row_sq = np.asarray(adj.multiply(adj).sum(axis=1)).ravel()
    inv_norm = np.where(row_sq > 1e-12, 1.0 / np.sqrt(np.maximum(row_sq, 1e-12)), 0.0).astype(np.float32)
    adj_l2 = (sp_sparse.diags(inv_norm) @ adj).tocsr()
    return k_arr, v_arr, adj_l2


def _lookup_sorted_edges(keys_sorted: np.ndarray, vals_sorted: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    """Vectorized undirected canonical pair key lookup in O(B log E)."""
    out = np.zeros(len(query_keys), dtype=np.float32)
    if len(keys_sorted) == 0 or len(query_keys) == 0:
        return out
    pos = np.searchsorted(keys_sorted, query_keys)
    valid = pos < len(keys_sorted)
    if np.any(valid):
        vp = pos[valid]
        hit = keys_sorted[vp] == query_keys[valid]
        valid_idx = np.flatnonzero(valid)[hit]
        out[valid_idx] = vals_sorted[vp[hit]]
    return out


def load_all_species_raw(splits: list[pl.DataFrame]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Load strictly unlabeled embeddings, sparse gene sets, and biological graphs once per species."""
    t0 = time.perf_counter()
    species_genes: dict[str, set[str]] = {}
    for df in splits:
        for sp in df["species"].unique().to_list():
            sub = df.filter(pl.col("species") == sp)
            s = species_genes.setdefault(sp, set())
            s.update(sub["gene_a"].to_list())
            s.update(sub["gene_b"].to_list())

    raw_per_sp: dict[str, dict[str, Any]] = {}
    max_dims = {"tahoe": 1, "go": 64, "dom": 64, "ppi": 64, "str": 64}

    for sp in sorted(species_genes.keys()):
        views = ["esmc_6b", "qwen3_4b_256", "go_svd", "domain_svd", "ppi_emb", "string_emb"]
        if sp == "human":
            views.insert(0, "tahoe_x1_3b")

        feat_genes, feat_embs = load_gene_embeddings(sp, views, genes=None)
        genes = sorted(species_genes[sp] | set(feat_genes))
        g2i = {g: i for i, g in enumerate(genes)}
        n_genes = len(genes)

        feat_g2i = {g: i for i, g in enumerate(feat_genes)}
        src_idx = np.array([feat_g2i.get(g, -1) for g in genes], dtype=np.int32)
        valid_rows = src_idx >= 0
        valid_src = src_idx[valid_rows]

        def align_mat(vname: str, fallback_dim: int = 1) -> tuple[np.ndarray, np.ndarray]:
            src = feat_embs.get(vname)
            if src is None or src.shape[1] == 0:
                return np.zeros((n_genes, fallback_dim), dtype=np.float32), np.zeros(n_genes, dtype=bool)
            out = np.zeros((n_genes, src.shape[1]), dtype=np.float32)
            out[valid_rows] = src[valid_src]
            return _unit_rows(out)

        tahoe_raw, has_tahoe = align_mat("tahoe_x1_3b", 1) if sp == "human" else (
            np.zeros((n_genes, 1), dtype=np.float32),
            np.zeros(n_genes, dtype=bool),
        )
        esmc_raw, has_esmc = align_mat("esmc_6b", 1)
        qwen_raw, has_qwen = align_mat("qwen3_4b_256", QWEN_DIM)
        qwen_raw = _pad_or_trunc(qwen_raw, QWEN_DIM)
        qwen_raw, has_qwen = _unit_rows(qwen_raw)

        go_raw, has_go = align_mat("go_svd", 64)
        dom_raw, has_dom = align_mat("domain_svd", 64)
        ppi_emb_raw, has_ppi_emb = align_mat("ppi_emb", 64)
        str_emb_raw, has_str_emb = align_mat("string_emb", 64)

        if sp == "human" and has_tahoe.any():
            max_dims["tahoe"] = max(max_dims["tahoe"], tahoe_raw.shape[1])
        if has_go.any():
            max_dims["go"] = max(max_dims["go"], go_raw.shape[1])
        if has_dom.any():
            max_dims["dom"] = max(max_dims["dom"], dom_raw.shape[1])
        if has_ppi_emb.any():
            max_dims["ppi"] = max(max_dims["ppi"], ppi_emb_raw.shape[1])
        if has_str_emb.any():
            max_dims["str"] = max(max_dims["str"], str_emb_raw.shape[1])

        go_sets = load_gene_sets(sp, "go")
        cx_sets = load_gene_sets(sp, "complexes")
        go_csr, go_cnt = _build_set_csr(genes, go_sets)
        cx_csr, cx_cnt = _build_set_csr(genes, cx_sets)

        ppi_edges = load_pair_edges(sp, "ppi")
        str_edges = load_pair_edges(sp, "string")
        para_edges = load_pair_edges(sp, "paralog")
        dia_edges = load_pair_edges(sp, "diamond")

        ppi_k, ppi_v, ppi_l2 = _build_edge_structures(n_genes, g2i, ppi_edges, need_csr=True)
        str_k, str_v, str_l2 = _build_edge_structures(n_genes, g2i, str_edges, need_csr=True)
        para_k, para_v, _ = _build_edge_structures(n_genes, g2i, para_edges, need_csr=False)
        dia_k, dia_v, _ = _build_edge_structures(n_genes, g2i, dia_edges, need_csr=False)

        raw_per_sp[sp] = {
            "species": sp,
            "genes": genes,
            "g2i": g2i,
            "n_genes": n_genes,
            "screen_genes_idx": np.array([g2i[g] for g in sorted(species_genes[sp])], dtype=np.int32),
            "tahoe_raw": tahoe_raw,
            "has_tahoe": has_tahoe,
            "esmc_raw": esmc_raw,
            "has_esmc": has_esmc,
            "qwen_raw": qwen_raw,
            "has_qwen": has_qwen,
            "go_raw": go_raw,
            "has_go": has_go,
            "dom_raw": dom_raw,
            "has_dom": has_dom,
            "ppi_emb_raw": ppi_emb_raw,
            "has_ppi_emb": has_ppi_emb,
            "str_emb_raw": str_emb_raw,
            "has_str_emb": has_str_emb,
            "go_csr": go_csr,
            "go_cnt": go_cnt,
            "cx_csr": cx_csr,
            "cx_cnt": cx_cnt,
            "ppi_k": ppi_k,
            "ppi_v": ppi_v,
            "ppi_l2": ppi_l2,
            "str_k": str_k,
            "str_v": str_v,
            "str_l2": str_l2,
            "para_k": para_k,
            "para_v": para_v,
            "dia_k": dia_k,
            "dia_v": dia_v,
        }

    for b in raw_per_sp.values():
        b["go_raw"] = _pad_or_trunc(b["go_raw"], max_dims["go"])
        b["dom_raw"] = _pad_or_trunc(b["dom_raw"], max_dims["dom"])
        b["ppi_emb_raw"] = _pad_or_trunc(b["ppi_emb_raw"], max_dims["ppi"])
        b["str_emb_raw"] = _pad_or_trunc(b["str_emb_raw"], max_dims["str"])

    hum_cov = int(raw_per_sp["human"]["has_tahoe"].sum()) if "human" in raw_per_sp else 0
    print(
        f"[Tahoe-PIE] Loaded raw modalities & networks across {len(raw_per_sp)} species "
        f"(human tahoe_x1_3b covered={hum_cov:,d} genes, dim={max_dims['tahoe']}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return raw_per_sp, max_dims


def _get_cv3_holdout_genes_by_species(va_df: pl.DataFrame, te_df: pl.DataFrame) -> dict[str, set[str]]:
    """Collect all CV3 `val` and `test` family genes per species for strict zero-leakage fitting."""
    fam_df = load_families()
    holdout: dict[str, set[str]] = {}
    va_te_fam = fam_df.filter(pl.col("split").is_in(["val", "test"]))
    for sp in va_te_fam["species"].unique().to_list():
        holdout[sp] = set(va_te_fam.filter(pl.col("species") == sp)["gene"].to_list())
    for df in (va_df, te_df):
        for sp in df["species"].unique().to_list():
            sub = df.filter(pl.col("species") == sp)
            s = holdout.setdefault(sp, set())
            s.update(sub["gene_a"].to_list())
            s.update(sub["gene_b"].to_list())
    return holdout


def build_track_bundles(
    raw_per_sp: dict[str, dict[str, Any]],
    train_df: pl.DataFrame,
    holdout_by_sp: dict[str, set[str]],
    *,
    track: str,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Construct leak-free modality token tensors and centered representations for `cv3` or `xspecies`.

    - Fits ONE shared 64d `TruncatedSVD` for universal `esmc_6b` strictly on `train_df` non-holdout genes.
    - On `cv3`: fits leak-free 128d `TruncatedSVD` for human `tahoe_x1_3b` on non-holdout human genes
      (preventing 2560d memorization while preserving full-2560d cosines in pair scalars), and aligns
      per-species `go_svd`, `domain_svd`, `ppi_emb`, `string_emb` onto a universal anchor via Orthogonal
      Procrustes fitted strictly on non-holdout training genes.
    - On `xspecies`: masks out `tahoe_x1_3b`, `go_svd`, `domain_svd`, `ppi_emb`, `string_emb` in the
      Perceiver-IO token bank (strictly zero human genes used anywhere in fitting), relying on universal
      `esmc_6b` 64d + universal `qwen3_4b_256` tokens plus rotation-invariant/universal pair scalars.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    train_species = sorted(train_df["species"].unique().to_list())
    if track == "xspecies":
        assert "human" not in train_species, "Zero-leakage violation: human found in xspecies train_df!"

    fit_masks: dict[str, np.ndarray] = {}
    for sp, b in raw_per_sp.items():
        if sp not in train_species:
            fit_masks[sp] = np.zeros(b["n_genes"], dtype=bool)
        else:
            ho = holdout_by_sp.get(sp, set())
            fm = np.array([g not in ho for g in b["genes"]], dtype=bool)
            assert not any(b["genes"][i] in ho for i in np.flatnonzero(fm))
            fit_masks[sp] = fm

    # 1. Fit ONE shared 64d TruncatedSVD + global centering mean on universal `esmc_6b` & `qwen3_4b_256`
    esmc_blocks: list[np.ndarray] = []
    qwen_blocks: list[np.ndarray] = []
    for sp in train_species:
        b = raw_per_sp[sp]
        fm = fit_masks[sp]
        cap = 2800 if sp in HEADLINE_SPECIES else 1200
        idx_e = np.flatnonzero(fm & b["has_esmc"])
        if len(idx_e) > 0:
            take_e = idx_e if len(idx_e) <= cap else rng.choice(idx_e, size=cap, replace=False)
            esmc_blocks.append(b["esmc_raw"][take_e])
        idx_q = np.flatnonzero(fm & b["has_qwen"])
        if len(idx_q) > 0:
            take_q = idx_q if len(idx_q) <= cap else rng.choice(idx_q, size=cap, replace=False)
            qwen_blocks.append(b["qwen_raw"][take_q])

    esmc_stack = np.vstack(esmc_blocks)
    mu_esmc_global = esmc_stack.mean(axis=0, keepdims=True).astype(np.float32)
    svd_esmc = TruncatedSVD(n_components=SVD_DIM, n_iter=2, random_state=seed).fit(esmc_stack)

    qwen_stack = np.vstack(qwen_blocks)
    mu_qwen_global = qwen_stack.mean(axis=0, keepdims=True).astype(np.float32)

    esmc64_by_sp: dict[str, np.ndarray] = {}
    anchor_by_sp: dict[str, np.ndarray] = {}
    for sp, b in raw_per_sp.items():
        if b["has_esmc"].any() and b["esmc_raw"].shape[1] == esmc_stack.shape[1]:
            z_e = svd_esmc.transform(b["esmc_raw"]).astype(np.float32)
            z_e, _ = _unit_rows(z_e)
            z_e[~b["has_esmc"]] = 0.0
        else:
            z_e = np.zeros((b["n_genes"], SVD_DIM), dtype=np.float32)
        esmc64_by_sp[sp] = z_e
        q64, _ = _unit_rows(b["qwen_raw"][:, :64])
        q64[~b["has_qwen"]] = 0.0
        anchor_by_sp[sp] = np.concatenate([z_e, q64], axis=1).astype(np.float32)

    # 2. Human `tahoe_x1_3b` leak-free 128d SVD + centering (strictly on CV3 non-holdout human genes)
    hum_tahoe_tok = None
    hum_tahoe_svd_unit = None
    hum_tahoe_cent = None
    if track == "cv3" and "human" in raw_per_sp:
        bh = raw_per_sp["human"]
        valid_h = fit_masks["human"] & bh["has_tahoe"]
        valid_h_idx = np.flatnonzero(valid_h)
        assert len(valid_h_idx) > TAHOE_SVD_DIM, "Insufficient non-holdout human genes for tahoe_x1_3b SVD"
        # Include all non-holdout screen genes + random non-holdout genes up to 8,000 for fast exact SVD
        sc_idx = bh["screen_genes_idx"]
        sc_valid = sc_idx[valid_h[sc_idx]]
        if len(valid_h_idx) > 8000:
            rem = np.setdiff1d(valid_h_idx, sc_valid, assume_unique=True)
            extra = rng.choice(rem, size=max(0, 8000 - len(sc_valid)), replace=False)
            fit_h_sub = np.concatenate([sc_valid, extra])
        else:
            fit_h_sub = valid_h_idx

        svd_tahoe = TruncatedSVD(n_components=TAHOE_SVD_DIM, n_iter=2, random_state=seed).fit(
            bh["tahoe_raw"][fit_h_sub]
        )
        t_svd = svd_tahoe.transform(bh["tahoe_raw"]).astype(np.float32)
        t_std = np.maximum(t_svd[fit_h_sub].std(axis=0, keepdims=True), 1e-5)
        t_svd_scaled = (t_svd / t_std) * bh["has_tahoe"][:, None]
        t_svd_unit, _ = _unit_rows(t_svd_scaled)
        t_svd_unit[~bh["has_tahoe"]] = 0.0
        hum_tahoe_tok = np.concatenate([bh["tahoe_raw"], t_svd_unit], axis=1).astype(np.float32)
        hum_tahoe_tok[~bh["has_tahoe"]] = 0.0
        hum_tahoe_svd_unit = t_svd_unit
        hum_tahoe_cent = _center_unit(bh["tahoe_raw"], bh["has_tahoe"], fit_masks["human"])
    tahoe_tok_dim = raw_per_sp["human"]["tahoe_raw"].shape[1] + TAHOE_SVD_DIM if "human" in raw_per_sp else (1 + TAHOE_SVD_DIM)

    # 3. Reference cross-covariances on CV3 for Procrustes alignment of per-species SVDs/Node2Vecs
    ref_sp = "human" if ("human" in train_species) else train_species[0]
    ref_covs: dict[str, np.ndarray] = {}
    if track == "cv3":
        b_ref = raw_per_sp[ref_sp]
        fm_ref = fit_masks[ref_sp]
        anc_ref = anchor_by_sp[ref_sp]
        for key_raw, key_has in (
            ("go_raw", "has_go"),
            ("dom_raw", "has_dom"),
            ("ppi_emb_raw", "has_ppi_emb"),
            ("str_emb_raw", "has_str_emb"),
        ):
            idx_r = np.flatnonzero(fm_ref & b_ref[key_has])
            if len(idx_r) >= 64:
                ref_covs[key_raw] = (anc_ref[idx_r].T @ b_ref[key_raw][idx_r]) / float(len(idx_r))

    bundles: dict[str, dict[str, Any]] = {}
    for sp, b in raw_per_sp.items():
        n_g = b["n_genes"]
        fm_sp = fit_masks[sp] if sp in train_species else None

        if b["has_esmc"].any() and b["esmc_raw"].shape[1] == mu_esmc_global.shape[1]:
            ec = b["esmc_raw"] - mu_esmc_global
            ec_n = np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-8)
            esmc_cent = np.where(b["has_esmc"][:, None], ec / ec_n, 0.0).astype(np.float32)
        else:
            esmc_cent = np.zeros_like(b["esmc_raw"], dtype=np.float32)

        qc = b["qwen_raw"] - mu_qwen_global
        qc_n = np.maximum(np.linalg.norm(qc, axis=1, keepdims=True), 1e-8)
        qwen_cent = np.where(b["has_qwen"][:, None], qc / qc_n, 0.0).astype(np.float32)

        go_cent = _center_unit(b["go_raw"], b["has_go"], fm_sp)
        dom_cent = _center_unit(b["dom_raw"], b["has_dom"], fm_sp)
        ppi_cent = _center_unit(b["ppi_emb_raw"], b["has_ppi_emb"], fm_sp)
        str_cent = _center_unit(b["str_emb_raw"], b["has_str_emb"], fm_sp)

        if track == "cv3":
            if sp == "human" and hum_tahoe_tok is not None and hum_tahoe_cent is not None and hum_tahoe_svd_unit is not None:
                m_tahoe = hum_tahoe_tok
                p_tahoe = b["has_tahoe"].copy()
                tahoe_cent = hum_tahoe_cent
                tahoe_svd_u = hum_tahoe_svd_unit
            else:
                m_tahoe = np.zeros((n_g, tahoe_tok_dim), dtype=np.float32)
                p_tahoe = np.zeros(n_g, dtype=bool)
                tahoe_cent = np.zeros((n_g, 1), dtype=np.float32)
                tahoe_svd_u = np.zeros((n_g, 1), dtype=np.float32)

            aligned_mods: dict[str, np.ndarray] = {}
            anc_sp = anchor_by_sp[sp]
            for key_raw, key_has in (
                ("go_raw", "has_go"),
                ("dom_raw", "has_dom"),
                ("ppi_emb_raw", "has_ppi_emb"),
                ("str_emb_raw", "has_str_emb"),
            ):
                mat_sp = b[key_raw].copy()
                if sp != ref_sp and sp in train_species and key_raw in ref_covs:
                    idx_s = np.flatnonzero(fit_masks[sp] & b[key_has])
                    if len(idx_s) >= 64:
                        c_sp = (anc_sp[idx_s].T @ mat_sp[idx_s]) / float(len(idx_s))
                        u_m, _, wt_m = np.linalg.svd(c_sp.T @ ref_covs[key_raw], full_matrices=False)
                        q_orth = (u_m @ wt_m).astype(np.float32)
                        mat_sp = (mat_sp @ q_orth).astype(np.float32)
                        mat_sp[~b[key_has]] = 0.0
                aligned_mods[key_raw] = mat_sp

            p_go = b["has_go"].copy()
            p_dom = b["has_dom"].copy()
            p_ppi = b["has_ppi_emb"].copy()
            p_str = b["has_str_emb"].copy()
            m_go = aligned_mods["go_raw"]
            m_dom = aligned_mods["dom_raw"]
            m_ppi = aligned_mods["ppi_emb_raw"]
            m_str = aligned_mods["str_emb_raw"]
        else:
            # Cross-species zero-shot: mask out human-only tahoe_x1_3b and per-species unaligned vector tokens
            m_tahoe = np.zeros((n_g, tahoe_tok_dim), dtype=np.float32)
            p_tahoe = np.zeros(n_g, dtype=bool)
            tahoe_cent = np.zeros((n_g, 1), dtype=np.float32)
            tahoe_svd_u = np.zeros((n_g, 1), dtype=np.float32)

            m_go = np.zeros_like(b["go_raw"], dtype=np.float32)
            m_dom = np.zeros_like(b["dom_raw"], dtype=np.float32)
            m_ppi = np.zeros_like(b["ppi_emb_raw"], dtype=np.float32)
            m_str = np.zeros_like(b["str_emb_raw"], dtype=np.float32)
            p_go = np.zeros(n_g, dtype=bool)
            p_dom = np.zeros(n_g, dtype=bool)
            p_ppi = np.zeros(n_g, dtype=bool)
            p_str = np.zeros(n_g, dtype=bool)

        present_mat = np.column_stack(
            [p_tahoe, b["has_esmc"], b["has_qwen"], p_go, p_dom, p_ppi, p_str]
        )
        mod_tensors = [
            torch.from_numpy(m_tahoe),
            torch.from_numpy(esmc64_by_sp[sp]),
            torch.from_numpy(b["qwen_raw"]),
            torch.from_numpy(m_go),
            torch.from_numpy(m_dom),
            torch.from_numpy(m_ppi),
            torch.from_numpy(m_str),
        ]

        bundles[sp] = {
            **b,
            "track": track,
            "tahoe_active": p_tahoe,
            "tahoe_cent": tahoe_cent,
            "tahoe_svd_u": tahoe_svd_u,
            "esmc_cent": esmc_cent,
            "qwen_cent": qwen_cent,
            "go_cent": go_cent,
            "dom_cent": dom_cent,
            "ppi_cent": ppi_cent,
            "str_cent": str_cent,
            "mod_tensors": mod_tensors,
            "present_t": torch.from_numpy(present_mat),
        }

    print(f"  [Tahoe-PIE] Built leak-free `{track}` SVDs & Procrustes bundles in {time.perf_counter() - t0:.1f}s", flush=True)
    return bundles


def compute_pair_scalars(b: dict[str, Any], ia: np.ndarray, ib: np.ndarray, chunk_size: int = PAIR_CHUNK) -> np.ndarray:
    """Compute 23 strictly symmetric, ID-free biological & multimodal cosine pair features.

    Columns:
      [0]  cos_tahoe         (raw Tahoe-x1 3B cosine when human CV3, else 0)
      [1]  cent_cos_tahoe    (train-centered Tahoe-x1 3B cosine when human CV3, else 0)
      [2]  svd_cos_tahoe     (128d SVD Tahoe-x1 3B cosine when human CV3, else 0)
      [3]  both_tahoe        (1.0 when both genes have active Tahoe-x1 3B, else 0)
      [4]  cos_esmc          (raw ESM-C 6B cosine)
      [5]  cent_cos_esmc     (train-centered ESM-C 6B cosine)
      [6]  cos_qwen          (raw Qwen3-4B 256d cosine)
      [7]  cent_cos_qwen     (train-centered Qwen3-4B 256d cosine)
      [8]  cos_go            (raw GO SVD cosine — orthogonal-rotation invariant)
      [9]  cent_cos_go       (centered GO SVD cosine)
      [10] cos_dom           (raw domain SVD cosine — orthogonal-rotation invariant)
      [11] cos_ppi_emb       (centered physical PPI Node2Vec cosine)
      [12] cos_str_emb       (centered safe STRING Node2Vec cosine)
      [13] ppi_w             (direct physical PPI edge in [0, 1])
      [14] ppi_2hop          (2-hop row-L2-normalized physical PPI cosine)
      [15] str_w             (direct safe STRING weight in [0, 1])
      [16] str_2hop          (2-hop row-L2-normalized safe STRING cosine)
      [17] para_ensembl      (Ensembl paralog sequence identity in [0, 1])
      [18] para_diamond      (DIAMOND sequence homology identity in [0, 1])
      [19] para_max          (max(para_ensembl, para_diamond))
      [20] go_jaccard        (GO term Jaccard similarity)
      [21] go_overlap        (GO Szymkiewicz-Simpson overlap coefficient)
      [22] shared_complex    (1.0 if genes co-occur in a curated protein complex)
    """
    n = len(ia)
    out = np.zeros((n, SCALAR_DIM), dtype=np.float32)
    if n == 0:
        return out

    n_genes = b["n_genes"]
    tahoe_act = b["tahoe_active"]
    has_tahoe_any = bool(tahoe_act.any())
    tahoe_raw = b["tahoe_raw"]
    tahoe_cent = b["tahoe_cent"]
    tahoe_svd_u = b["tahoe_svd_u"]

    esmc_raw = b["esmc_raw"]
    esmc_cent = b["esmc_cent"]
    has_esmc = b["has_esmc"]

    qwen_raw = b["qwen_raw"]
    qwen_cent = b["qwen_cent"]
    has_qwen = b["has_qwen"]

    go_raw = b["go_raw"]
    go_cent = b["go_cent"]
    has_go = b["has_go"]

    dom_raw = b["dom_raw"]
    has_dom = b["has_dom"]

    ppi_cent = b["ppi_cent"]
    has_ppi_emb = b["has_ppi_emb"]

    str_cent = b["str_cent"]
    has_str_emb = b["has_str_emb"]

    go_csr = b["go_csr"]
    go_cnt = b["go_cnt"]
    cx_csr = b["cx_csr"]
    ppi_l2 = b["ppi_l2"]
    str_l2 = b["str_l2"]

    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        ca = ia[lo:hi]
        cb = ib[lo:hi]
        m = hi - lo

        p_lo = np.minimum(ca, cb).astype(np.int64)
        p_hi = np.maximum(ca, cb).astype(np.int64)
        q_keys = p_lo * n_genes + p_hi

        if has_tahoe_any:
            both_t = (tahoe_act[ca] & tahoe_act[cb]).astype(np.float32)
            cos_t = both_t * (tahoe_raw[ca] * tahoe_raw[cb]).sum(axis=1)
            ccos_t = both_t * (tahoe_cent[ca] * tahoe_cent[cb]).sum(axis=1)
            scos_t = both_t * (tahoe_svd_u[ca] * tahoe_svd_u[cb]).sum(axis=1)
        else:
            both_t = np.zeros(m, dtype=np.float32)
            cos_t = np.zeros(m, dtype=np.float32)
            ccos_t = np.zeros(m, dtype=np.float32)
            scos_t = np.zeros(m, dtype=np.float32)

        both_e = (has_esmc[ca] & has_esmc[cb]).astype(np.float32)
        cos_e = both_e * (esmc_raw[ca] * esmc_raw[cb]).sum(axis=1)
        ccos_e = both_e * (esmc_cent[ca] * esmc_cent[cb]).sum(axis=1)

        both_q = (has_qwen[ca] & has_qwen[cb]).astype(np.float32)
        cos_q = both_q * (qwen_raw[ca] * qwen_raw[cb]).sum(axis=1)
        ccos_q = both_q * (qwen_cent[ca] * qwen_cent[cb]).sum(axis=1)

        both_g = (has_go[ca] & has_go[cb]).astype(np.float32)
        cos_g = both_g * (go_raw[ca] * go_raw[cb]).sum(axis=1)
        ccos_g = both_g * (go_cent[ca] * go_cent[cb]).sum(axis=1)

        both_d = (has_dom[ca] & has_dom[cb]).astype(np.float32)
        cos_d = both_d * (dom_raw[ca] * dom_raw[cb]).sum(axis=1)

        both_pe = (has_ppi_emb[ca] & has_ppi_emb[cb]).astype(np.float32)
        cos_pe = both_pe * (ppi_cent[ca] * ppi_cent[cb]).sum(axis=1)

        both_se = (has_str_emb[ca] & has_str_emb[cb]).astype(np.float32)
        cos_se = both_se * (str_cent[ca] * str_cent[cb]).sum(axis=1)

        ppi_w = _lookup_sorted_edges(b["ppi_k"], b["ppi_v"], q_keys)
        str_w = _lookup_sorted_edges(b["str_k"], b["str_v"], q_keys)
        para_ens = _lookup_sorted_edges(b["para_k"], b["para_v"], q_keys)
        para_dia = _lookup_sorted_edges(b["dia_k"], b["dia_v"], q_keys)
        para_max = np.maximum(para_ens, para_dia)

        p2_ab = np.asarray(ppi_l2[ca].multiply(ppi_l2[cb]).sum(axis=1)).ravel().astype(np.float32)
        p2_ba = np.asarray(ppi_l2[cb].multiply(ppi_l2[ca]).sum(axis=1)).ravel().astype(np.float32)
        ppi_2hop = 0.5 * (p2_ab + p2_ba)

        s2_ab = np.asarray(str_l2[ca].multiply(str_l2[cb]).sum(axis=1)).ravel().astype(np.float32)
        s2_ba = np.asarray(str_l2[cb].multiply(str_l2[ca]).sum(axis=1)).ravel().astype(np.float32)
        str_2hop = 0.5 * (s2_ab + s2_ba)

        go_inter = np.asarray(go_csr[ca].multiply(go_csr[cb]).sum(axis=1)).ravel().astype(np.float32)
        ga_c = go_cnt[ca]
        gb_c = go_cnt[cb]
        go_union = ga_c + gb_c - go_inter
        go_min = np.minimum(ga_c, gb_c)
        go_jac = np.where(go_union > 0.0, go_inter / np.maximum(go_union, 1.0), 0.0)
        go_ovl = np.where(go_min > 0.0, go_inter / np.maximum(go_min, 1.0), 0.0)

        cx_inter = np.asarray(cx_csr[ca].multiply(cx_csr[cb]).sum(axis=1)).ravel().astype(np.float32)
        shared_cx = (cx_inter > 0.0).astype(np.float32)

        chunk_mat = np.column_stack(
            [
                cos_t,
                ccos_t,
                scos_t,
                both_t,
                cos_e,
                ccos_e,
                cos_q,
                ccos_q,
                cos_g,
                ccos_g,
                cos_d,
                cos_pe,
                cos_se,
                ppi_w,
                ppi_2hop,
                str_w,
                str_2hop,
                para_ens,
                para_dia,
                para_max,
                go_jac,
                go_ovl,
                shared_cx,
            ]
        )
        out[lo:hi] = np.nan_to_num(chunk_mat, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    return out


class SwiGLU(nn.Module):
    """Gated SwiGLU feed-forward network block (`SiLU(W_g x) * W_v x -> W_o`)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.w_gv = nn.Linear(d_model, 2 * d_ff)
        self.w_out = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w_gv(x).chunk(2, dim=-1)
        return self.w_out(self.drop(F.silu(gate) * val))


class ModalityTokenProjector(nn.Module):
    """Projects modality vector `x_m` into a `d = 64` token (`Dropout -> Linear -> LN -> GELU -> Linear -> LN`)."""

    def __init__(self, d_in: int, d_tok: int = TOKEN_DIM, in_drop: float = 0.15, out_drop: float = 0.10) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(in_drop)
        self.fc1 = nn.Linear(d_in, d_tok)
        self.ln1 = nn.LayerNorm(d_tok)
        self.fc2 = nn.Linear(d_tok, d_tok)
        self.ln2 = nn.LayerNorm(d_tok)
        self.out_drop = nn.Dropout(out_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(self.in_drop(x))))
        return self.ln2(h + self.out_drop(self.fc2(h)))


class ResidualPairBlock(nn.Module):
    """Pre-norm Residual SwiGLU MLP block for symmetric pair head."""

    def __init__(self, d_hid: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_hid)
        self.swiglu = SwiGLU(d_hid, int(d_hid * 1.5), dropout=dropout)
        self.drop = nn.Dropout(dropout * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.swiglu(self.ln(x)))


class TahoePIE(nn.Module):
    """Tahoe-x1 3B + PIE Perceiver-IO Gene Latent Bottleneck & Symmetric Pair Network."""

    def __init__(
        self,
        mod_in_dims: list[int],
        d_tok: int = TOKEN_DIM,
        n_latents: int = NUM_LATENTS,
        d_gene: int = GENE_LATENT_DIM,
        d_scalar: int = SCALAR_DIM,
        n_bilin_heads: int = 16,
        d_bilin_rank: int = 16,
        d_pair_hid: int = 256,
        mod_dropout: float = 0.20,
        dropout: float = 0.18,
    ) -> None:
        super().__init__()
        assert len(mod_in_dims) == NUM_MODALITIES
        self.n_mods = NUM_MODALITIES
        self.d_tok = d_tok
        self.n_latents = n_latents
        self.d_gene = d_gene
        self.n_bilin_heads = n_bilin_heads
        self.d_bilin_rank = d_bilin_rank
        self.mod_dropout = mod_dropout

        self.mod_projs = nn.ModuleList(
            [
                ModalityTokenProjector(
                    d_in=d_in,
                    d_tok=d_tok,
                    in_drop=(0.35 if i == 0 else 0.12),
                    out_drop=0.10,
                )
                for i, d_in in enumerate(mod_in_dims)
            ]
        )
        self.mod_type_emb = nn.Parameter(torch.randn(1, NUM_MODALITIES, d_tok) * 0.02)

        # Perceiver-IO Gene Latent Bottleneck: L = 4 learned latent queries
        self.latent_queries = nn.Parameter(torch.randn(1, n_latents, d_tok) * 0.02)
        self.norm_ca_q = nn.LayerNorm(d_tok)
        self.norm_ca_kv = nn.LayerNorm(d_tok)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_tok, num_heads=4, dropout=dropout * 0.5, batch_first=True
        )
        self.norm_ca_ff = nn.LayerNorm(d_tok)
        self.ca_ffn = SwiGLU(d_tok, d_tok * 2, dropout=dropout * 0.5)

        # 1 Self-Attention + SwiGLU FFN block over the L = 4 latents
        self.norm_sa = nn.LayerNorm(d_tok)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_tok, num_heads=4, dropout=dropout * 0.5, batch_first=True
        )
        self.norm_ff = nn.LayerNorm(d_tok)
        self.sa_ffn = SwiGLU(d_tok, d_tok * 2, dropout=dropout * 0.5)
        self.attn_drop = nn.Dropout(dropout * 0.5)

        # Pool L = 4 x 64d specialized latents into z_g in R^128
        self.latent_pool = nn.Sequential(
            nn.Linear(n_latents * d_tok, d_gene),
            nn.LayerNorm(d_gene),
        )

        # Symmetric low-rank cross-latent bilinear interaction
        self.bilin_p = nn.Linear(d_gene, n_bilin_heads * d_bilin_rank, bias=False)
        self.bilin_q = nn.Linear(d_gene, n_bilin_heads * d_bilin_rank, bias=False)

        # Symmetric Pair Head: [0.5*(z_a+z_b), |z_a-z_b|, z_a*z_b] + bilin + scalars_raw + scalars_z
        d_pair_in = 3 * d_gene + n_bilin_heads + 2 * d_scalar
        self.pair_in = nn.Sequential(
            nn.Linear(d_pair_in, d_pair_hid),
            nn.LayerNorm(d_pair_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualPairBlock(d_pair_hid, dropout=dropout)
        self.res2 = ResidualPairBlock(d_pair_hid, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_pair_hid)
        self.head_sl = nn.Linear(d_pair_hid, 1)
        self.head_epi = nn.Linear(d_pair_hid, 1)

    def encode_genes(
        self,
        bundle: dict[str, Any],
        gene_idx: torch.Tensor,
        allowed_mod_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `G` genes through the Modality Token Bank + Perceiver-IO Latent Bottleneck."""
        g_count = gene_idx.shape[0]
        present = bundle["present_t"][gene_idx]  # (G, 7) bool
        if allowed_mod_mask is not None:
            present = present & allowed_mod_mask.unsqueeze(0)

        if self.training and self.mod_dropout > 0.0:
            keep = torch.rand(present.shape, device=present.device) >= self.mod_dropout
            active = present & keep
            orig_any = present.any(dim=1)
            dropped_all = orig_any & (~active.any(dim=1))
            if bool(dropped_all.any()):
                active = torch.where(dropped_all.unsqueeze(1), present, active)
        else:
            active = present

        tok_list: list[torch.Tensor] = []
        for m_idx, proj in enumerate(self.mod_projs):
            if bool(active[:, m_idx].any()):
                xm = bundle["mod_tensors"][m_idx][gene_idx]
                tm = proj(xm)
            else:
                tm = torch.zeros((g_count, self.d_tok), dtype=torch.float32, device=gene_idx.device)
            tok_list.append(tm)

        tokens = (torch.stack(tok_list, dim=1) + self.mod_type_emb) * active.unsqueeze(-1).float()

        has_any = active.any(dim=1)
        has_any_f = has_any.float().view(g_count, 1, 1)

        safe_pad_mask = ~active
        if not bool(has_any.all()):
            safe_pad_mask = safe_pad_mask.clone()
            safe_pad_mask[~has_any, 0] = False

        latents = self.latent_queries.expand(g_count, -1, -1)
        q = self.norm_ca_q(latents)
        kv = self.norm_ca_kv(tokens)
        ca_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=safe_pad_mask, need_weights=False)
        latents = latents + self.attn_drop(ca_out) * has_any_f
        latents = latents + self.attn_drop(self.ca_ffn(self.norm_ca_ff(latents))) * has_any_f

        sa_in = self.norm_sa(latents)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        latents = latents + self.attn_drop(sa_out)
        latents = latents + self.attn_drop(self.sa_ffn(self.norm_ff(latents)))

        z_g = self.latent_pool(latents.flatten(1)) * has_any.float().unsqueeze(-1)
        return z_g

    def forward_from_latents(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        scalars_raw: torch.Tensor,
        scalars_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score pairs strictly symmetrically from `z_a, z_b in R^128` + pairwise biological scalars."""
        bsz = za.shape[0]
        sym_sum = 0.5 * (za + zb)
        sym_diff = torch.abs(za - zb)
        sym_prod = za * zb

        pa = self.bilin_p(za).view(bsz, self.n_bilin_heads, self.d_bilin_rank)
        pb = self.bilin_p(zb).view(bsz, self.n_bilin_heads, self.d_bilin_rank)
        qa = self.bilin_q(za).view(bsz, self.n_bilin_heads, self.d_bilin_rank)
        qb = self.bilin_q(zb).view(bsz, self.n_bilin_heads, self.d_bilin_rank)
        sym_bilin = ((pa * qb) + (pb * qa)).sum(dim=-1) * (0.5 / math.sqrt(float(self.d_bilin_rank)))

        pair_feat = torch.cat([sym_sum, sym_diff, sym_prod, sym_bilin, scalars_raw, scalars_z], dim=-1)
        h = self.pair_in(pair_feat)
        h = self.res1(h)
        h = self.res2(h)
        h = self.out_norm(h)
        sl_logit = self.head_sl(h).squeeze(-1)
        epi_pred = self.head_epi(h).squeeze(-1)
        return sl_logit, epi_pred


def _fitness_matched_weights(
    y: np.ndarray,
    fit_a: np.ndarray,
    fit_b: np.ndarray,
    screens: np.ndarray | None = None,
    n_bins: int = 8,
) -> np.ndarray:
    """Compute negative sampling probabilities matching `(min_fit, max_fit)` quantiles within screens."""
    neg_mask = y == 0
    n_neg = int(neg_mask.sum())
    if n_neg == 0:
        return np.empty(0, dtype=np.float64)

    weights_all = np.zeros(len(y), dtype=np.float64)

    def _compute_group_weights(idx_grp: np.ndarray) -> np.ndarray:
        yg = y[idx_grp]
        fag = fit_a[idx_grp]
        fbg = fit_b[idx_grp]
        valid = np.isfinite(fag) & np.isfinite(fbg)
        pos_v = (yg == 1) & valid
        neg_v = (yg == 0) & valid
        out_w = np.ones(len(idx_grp), dtype=np.float64)
        if int(pos_v.sum()) < 12 or int(neg_v.sum()) < 30:
            return out_w
        f_lo = np.minimum(fag[valid], fbg[valid])
        f_hi = np.maximum(fag[valid], fbg[valid])
        q_lo = np.unique(np.quantile(f_lo, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        q_hi = np.unique(np.quantile(f_hi, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        b_lo = np.searchsorted(q_lo, f_lo, side="right")
        b_hi = np.searchsorted(q_hi, f_hi, side="right")
        bins = b_lo * (n_bins + 1) + b_hi
        yv = yg[valid]
        max_b = int(bins.max()) + 1
        p_cnt = np.bincount(bins[yv == 1], minlength=max_b).astype(np.float64)
        n_cnt = np.bincount(bins[yv == 0], minlength=max_b).astype(np.float64)
        ratio = np.divide(p_cnt + 0.5, n_cnt, out=np.zeros_like(p_cnt), where=n_cnt > 0)
        out_w[valid] = ratio[bins]
        med = float(np.median(out_w[neg_v])) if np.any(neg_v) else 1.0
        out_w[(yg == 0) & (~valid)] = max(med, 1e-6)
        return out_w

    if screens is not None:
        for sc in np.unique(screens):
            idx_g = np.flatnonzero(screens == sc)
            p_sc = int((y[idx_g] == 1).sum())
            n_sc = int((y[idx_g] == 0).sum())
            if p_sc >= 12 and n_sc >= 30:
                w_g = _compute_group_weights(idx_g)
                neg_g = y[idx_g] == 0
                s_neg = float(w_g[neg_g].sum())
                if s_neg > 0:
                    w_g[neg_g] = w_g[neg_g] * (float(p_sc) / s_neg)
                weights_all[idx_g] = w_g
            else:
                weights_all[idx_g] = 1e-3
        if float(weights_all[neg_mask].sum()) <= 0:
            weights_all = _compute_group_weights(np.arange(len(y)))
    else:
        weights_all = _compute_group_weights(np.arange(len(y)))

    w_neg = np.maximum(weights_all[neg_mask], 1e-8)
    w_neg /= w_neg.sum()
    return w_neg


def prepare_training_pools(
    train_df: pl.DataFrame,
    bundles: dict[str, dict[str, Any]],
    max_neg_per_species: int = 120_000,
    active_scalar_mask: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray]:
    """Construct per-species training pools with within-screen fitness-matched & bio-hard negatives."""
    rng = np.random.default_rng(seed)
    pools: dict[str, dict[str, Any]] = {}
    scaler_blocks: list[np.ndarray] = []

    for sp in sorted(train_df["species"].unique().to_list()):
        if sp not in bundles:
            continue
        sub = train_df.filter(pl.col("species") == sp)
        y_full = sub["label"].to_numpy().astype(np.float32)
        pos_full = np.flatnonzero(y_full == 1)
        neg_full = np.flatnonzero(y_full == 0)
        if len(pos_full) < 8 or len(neg_full) < 30:
            continue

        fa_full = sub["fit_a"].to_numpy().astype(np.float64)
        fb_full = sub["fit_b"].to_numpy().astype(np.float64)
        is_para_full = sub["is_paralog"].fill_null(False).to_numpy().astype(bool)
        sc_full = (sub["source"] + ":" + sub["context"]).to_numpy()

        if len(neg_full) > max_neg_per_species:
            para_neg = neg_full[is_para_full[neg_full]]
            rem_mask = ~is_para_full[neg_full]
            rem_neg = neg_full[rem_mask]
            budget = max(2000, max_neg_per_species - len(para_neg))
            if len(rem_neg) > budget:
                w_full = _fitness_matched_weights(y_full, fa_full, fb_full, screens=sc_full)
                w_rem = w_full[rem_mask]
                w_rem /= w_rem.sum()
                n_fm = int(0.65 * budget)
                # O(N) Efraimidis-Spirakis weighted reservoir sampling without replacement
                keys = rng.exponential(scale=1.0, size=len(rem_neg)) / np.maximum(w_rem, 1e-12)
                sel_pos = np.argpartition(keys, n_fm)[:n_fm]
                sel_fm = rem_neg[sel_pos]
                keep_rem = np.ones(len(rem_neg), dtype=bool)
                keep_rem[sel_pos] = False
                leftover = rem_neg[keep_rem]
                unif_pos = rng.choice(len(leftover), size=budget - n_fm, replace=False)
                sel_unif = leftover[unif_pos]
                chosen_neg = np.concatenate([para_neg, sel_fm, sel_unif])
            else:
                chosen_neg = neg_full
            keep = np.sort(np.concatenate([pos_full, chosen_neg]))
            sub = sub[keep]

        b = bundles[sp]
        g2i = b["g2i"]
        ia = np.array([g2i[g] for g in sub["gene_a"].to_list()], dtype=np.int64)
        ib = np.array([g2i[g] for g in sub["gene_b"].to_list()], dtype=np.int64)
        y = sub["label"].to_numpy().astype(np.float32)
        fa = sub["fit_a"].to_numpy().astype(np.float64)
        fb = sub["fit_b"].to_numpy().astype(np.float64)
        is_para = sub["is_paralog"].fill_null(False).to_numpy().astype(bool)
        screens = (sub["source"] + ":" + sub["context"]).to_numpy()

        raw_neg_score = -sub["score"].to_numpy().astype(np.float32)
        y_epi = np.zeros_like(raw_neg_score)
        for sc_name in np.unique(screens):
            m = screens == sc_name
            vals = raw_neg_score[m]
            med = float(np.median(vals))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            scale = max(float((q75 - q25) / 1.349), float(np.std(vals)), 1e-4)
            y_epi[m] = np.clip((vals - med) / scale, -4.5, 7.5)

        scalars = compute_pair_scalars(b, ia, ib)
        if active_scalar_mask is not None:
            scalars = scalars * active_scalar_mask[None, :]

        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        para_pos_idx = pos_idx[is_para[pos_idx]]
        nonpara_pos_idx = pos_idx[~is_para[pos_idx]]

        fm_probs = _fitness_matched_weights(y, fa, fb, screens=screens)
        fm_cdf = np.cumsum(fm_probs)
        fm_cdf[-1] = 1.0

        if (
            active_scalar_mask is not None
            and active_scalar_mask[:TAHOE_SCALAR_COLS].sum() > 0
            and active_scalar_mask[TAHOE_SCALAR_COLS:].sum() == 0
        ):
            bio_sim = scalars[neg_idx, 1] + scalars[neg_idx, 2]
        else:
            bio_sim = (
                1.2 * np.maximum(0.0, scalars[neg_idx, 1])    # Tahoe centered cos (when human CV3)
                + 1.2 * np.maximum(0.0, scalars[neg_idx, 5])  # ESM-C centered cos
                + 1.2 * np.maximum(0.0, scalars[neg_idx, 7])  # Qwen centered cos
                + 1.4 * scalars[neg_idx, 20]                  # GO Jaccard
                + 1.0 * np.maximum(0.0, scalars[neg_idx, 8])  # GO SVD cos
                + 2.0 * scalars[neg_idx, 19]                  # Paralog max identity
                + 1.5 * scalars[neg_idx, 13]                  # Direct PPI
                + 1.2 * scalars[neg_idx, 15]                  # Direct STRING
                + 1.2 * scalars[neg_idx, 14]                  # 2-hop PPI
            )
        q82 = float(np.quantile(bio_sim, 0.82))
        hard_neg_idx = neg_idx[bio_sim >= q82]
        if len(hard_neg_idx) < 32:
            hard_neg_idx = neg_idx

        s_pos = pos_idx if len(pos_idx) <= 4000 else rng.choice(pos_idx, size=4000, replace=False)
        s_neg = neg_idx if len(neg_idx) <= 12000 else rng.choice(neg_idx, size=12000, replace=False)
        scaler_blocks.append(scalars[np.concatenate([s_pos, s_neg])])

        pools[sp] = {
            "ia": ia,
            "ib": ib,
            "y": y,
            "y_epi": y_epi,
            "scalars_raw": scalars,
            "pos_idx": pos_idx,
            "para_pos_idx": para_pos_idx,
            "nonpara_pos_idx": nonpara_pos_idx,
            "neg_idx": neg_idx,
            "fm_probs": fm_probs,
            "fm_cdf": fm_cdf,
            "hard_neg_idx": hard_neg_idx,
        }

    scaler_stack = np.vstack(scaler_blocks)
    sc_mean = scaler_stack.mean(axis=0).astype(np.float32)
    sc_std = np.maximum(scaler_stack.std(axis=0), 0.15).astype(np.float32)
    if active_scalar_mask is not None:
        sc_mean = sc_mean * active_scalar_mask
        sc_std = np.where(active_scalar_mask > 0.5, sc_std, 1.0).astype(np.float32)
    elif bundles[next(iter(bundles))]["track"] == "xspecies":
        sc_mean[:TAHOE_SCALAR_COLS] = 0.0
        sc_std[:TAHOE_SCALAR_COLS] = 1.0

    for d in pools.values():
        sz = np.clip((d["scalars_raw"] - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)
        if active_scalar_mask is not None:
            sz = sz * active_scalar_mask[None, :]
        elif bundles[next(iter(bundles))]["track"] == "xspecies":
            sz[:, :TAHOE_SCALAR_COLS] = 0.0
        d["scalars_z"] = sz

    return pools, sc_mean, sc_std


def precompute_eval_pack(
    df: pl.DataFrame,
    bundles: dict[str, dict[str, Any]],
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    active_scalar_mask: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Precompute pair indices, unique eval gene maps, and standardized scalar features."""
    df_idx = df.with_row_index("_idx")
    pack: dict[str, dict[str, Any]] = {}
    is_xs = bundles[next(iter(bundles))]["track"] == "xspecies"

    for sp in sorted(df["species"].unique().to_list()):
        if sp not in bundles:
            continue
        sub = df_idx.filter(pl.col("species") == sp)
        b = bundles[sp]
        g2i = b["g2i"]
        ia = np.array([g2i[g] for g in sub["gene_a"].to_list()], dtype=np.int64)
        ib = np.array([g2i[g] for g in sub["gene_b"].to_list()], dtype=np.int64)

        uniq_g, inv = np.unique(np.concatenate([ia, ib]), return_inverse=True)
        local_ia = inv[: len(ia)].astype(np.int64)
        local_ib = inv[len(ia) :].astype(np.int64)

        s_raw = compute_pair_scalars(b, ia, ib)
        if active_scalar_mask is not None:
            s_raw = s_raw * active_scalar_mask[None, :]
        elif is_xs:
            s_raw[:, :TAHOE_SCALAR_COLS] = 0.0

        s_z = np.clip((s_raw - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)
        if active_scalar_mask is not None:
            s_z = s_z * active_scalar_mask[None, :]
        elif is_xs:
            s_z[:, :TAHOE_SCALAR_COLS] = 0.0

        pack[sp] = {
            "row_pos": sub["_idx"].to_numpy(),
            "ia": ia,
            "ib": ib,
            "uniq_g": uniq_g,
            "local_ia": local_ia,
            "local_ib": local_ib,
            "scalars_raw": s_raw,
            "scalars_z": s_z,
        }
    return pack


@torch.no_grad()
def predict_pack(
    model: TahoePIE,
    bundles: dict[str, dict[str, Any]],
    eval_pack: dict[str, dict[str, Any]],
    n_total: int,
    epi_weight: float = 0.25,
    allowed_mod_mask: torch.Tensor | None = None,
    gene_chunk: int = 4096,
    pair_batch: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode unique genes per species once via Perceiver-IO, then score all pairs in batches."""
    model.eval()
    logits_all = np.zeros(n_total, dtype=np.float32)
    epis_all = np.zeros(n_total, dtype=np.float32)

    for sp, p in eval_pack.items():
        b = bundles[sp]
        uniq_g = p["uniq_g"]
        u_len = len(uniq_g)
        z_uniq = torch.empty((u_len, model.d_gene), dtype=torch.float32)
        for glo in range(0, u_len, gene_chunk):
            ghi = min(glo + gene_chunk, u_len)
            g_idx_t = torch.from_numpy(uniq_g[glo:ghi])
            z_uniq[glo:ghi] = model.encode_genes(b, g_idx_t, allowed_mod_mask=allowed_mod_mask)

        lia = p["local_ia"]
        lib = p["local_ib"]
        s_raw = p["scalars_raw"]
        s_z = p["scalars_z"]
        m = len(lia)
        sp_logit = np.empty(m, dtype=np.float32)
        sp_epi = np.empty(m, dtype=np.float32)

        for lo in range(0, m, pair_batch):
            hi = min(lo + pair_batch, m)
            ta = torch.from_numpy(lia[lo:hi])
            tb = torch.from_numpy(lib[lo:hi])
            traw = torch.from_numpy(s_raw[lo:hi])
            tz = torch.from_numpy(s_z[lo:hi])
            sl_l, epi_p = model.forward_from_latents(z_uniq[ta], z_uniq[tb], traw, tz)
            sp_logit[lo:hi] = sl_l.numpy()
            sp_epi[lo:hi] = epi_p.numpy()

        logits_all[p["row_pos"]] = sp_logit
        epis_all[p["row_pos"]] = sp_epi

    combined = logits_all + epi_weight * epis_all
    return combined, logits_all, epis_all


def _sample_species_batch(
    d: dict[str, Any],
    batch_size: int,
    rng: np.random.Generator,
    min_nonpara_pos_frac: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 1:3 pos:neg batch with pathway/paralog balance, fitness-matched negs, and hard negs."""
    pos_idx = d["pos_idx"]
    neg_idx = d["neg_idx"]
    n_pos = batch_size // 4
    n_neg = batch_size - n_pos

    para_p = d["para_pos_idx"]
    nonpara_p = d["nonpara_pos_idx"]
    if len(para_p) >= 4 and len(nonpara_p) >= 8:
        n_np = min(max(int(round(n_pos * min_nonpara_pos_frac)), n_pos // 2), n_pos - 4)
        n_pp = n_pos - n_np
        sel_p = np.concatenate(
            [
                nonpara_p[rng.integers(0, len(nonpara_p), size=n_np)],
                para_p[rng.integers(0, len(para_p), size=n_pp)],
            ]
        )
    else:
        sel_p = pos_idx[rng.integers(0, len(pos_idx), size=n_pos)]

    n_fm = int(0.52 * n_neg)
    n_hard = int(0.28 * n_neg)
    n_unif = n_neg - n_fm - n_hard

    fm_pos = np.searchsorted(d["fm_cdf"], rng.random(n_fm), side="right")
    sel_fm = neg_idx[np.minimum(fm_pos, len(neg_idx) - 1)]
    hard_pool = d["hard_neg_idx"]
    sel_hard = hard_pool[rng.integers(0, len(hard_pool), size=n_hard)]
    sel_unif = neg_idx[rng.integers(0, len(neg_idx), size=n_unif)]

    sel = np.concatenate([sel_p, sel_fm, sel_hard, sel_unif])
    return (
        d["ia"][sel],
        d["ib"][sel],
        d["scalars_raw"][sel],
        d["scalars_z"][sel],
        d["y"][sel],
        d["y_epi"][sel],
    )


def _evaluate_arbitrary_df(df: pl.DataFrame, pred_arr: np.ndarray) -> dict[str, Any]:
    """Evaluate predictions on any SLB 1 split or family-disjoint validation subset."""
    from sl.eval import _eval_screen, _weighted_avg

    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    by_species: dict[str, list[dict[str, float]]] = {}
    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(y_all[idx], pred_arr[idx], epi_all[idx], fa_all[idx], fb_all[idx], para_all[idx])
        if res is not None:
            by_species.setdefault(sp, []).append(res)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    species_summary: dict[str, dict[str, float]] = {}
    for sp, s_list in sorted(by_species.items()):
        species_summary[sp] = {m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics}

    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    if not present_hl:
        present_hl = list(species_summary.keys())
    headline = {m: float(np.nanmean([species_summary[sp][m] for sp in present_hl])) for m in metrics}
    return {"headline": headline, "species": species_summary}


def train_tahoe_pie(
    bundles: dict[str, dict[str, Any]],
    pools: dict[str, dict[str, Any]],
    val_df: pl.DataFrame,
    val_pack: dict[str, dict[str, Any]],
    *,
    epochs: int = 14,
    steps_per_epoch: int = 100,
    batch_size: int = 768,
    lr: float = 1.2e-3,
    mod_dropout: float = 0.20,
    allowed_mod_mask: torch.Tensor | None = None,
    eval_every: int = 2,
    seed: int = 42,
    tag: str = "CV3",
) -> tuple[TahoePIE, float]:
    """Train Tahoe-x1 3B + PIE Perceiver-IO with BCE + Huber(-epistasis) + pairwise ranking."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    sample_bundle = bundles[next(iter(bundles))]
    mod_in_dims = [int(t.shape[1]) for t in sample_bundle["mod_tensors"]]
    model = TahoePIE(mod_in_dims=mod_in_dims, mod_dropout=mod_dropout).to(DEVICE)

    tahoe_decay_params: list[nn.Parameter] = []
    regular_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("mod_projs.0.fc1.weight"):
            tahoe_decay_params.append(p)
        elif p.ndim < 2 or "norm" in pname or "ln" in pname or "queries" in pname or "mod_type_emb" in pname:
            no_decay_params.append(p)
        else:
            regular_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": tahoe_decay_params, "weight_decay": 5e-2},
            {"params": regular_params, "weight_decay": 3e-3},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    sp_schedule: list[str] = []
    for sp in sorted(pools.keys()):
        if sp == "human":
            w = 5
        elif sp in HEADLINE_SPECIES:
            w = 4
        else:
            w = 1
        sp_schedule.extend([sp] * w)

    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)
    pos_weight = torch.tensor(2.5, device=DEVICE)

    best_score = -1.0
    best_epi_w = 0.20
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stale_evals = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            sp = sp_schedule[int(rng.integers(0, len(sp_schedule)))]
            b = bundles[sp]
            ia_np, ib_np, sraw_np, sz_np, y_np, yepi_np = _sample_species_batch(
                pools[sp], batch_size=batch_size, rng=rng
            )

            pair_genes = np.concatenate([ia_np, ib_np])
            uniq_g, inv = np.unique(pair_genes, return_inverse=True)
            uniq_t = torch.from_numpy(uniq_g)
            z_uniq = model.encode_genes(b, uniq_t, allowed_mod_mask=allowed_mod_mask)

            n_b = len(ia_np)
            za = z_uniq[torch.from_numpy(inv[:n_b])]
            zb = z_uniq[torch.from_numpy(inv[n_b:])]
            traw = torch.from_numpy(sraw_np)
            tz = torch.from_numpy(sz_np)
            ty = torch.from_numpy(y_np)
            tepi = torch.from_numpy(yepi_np)

            sl_logit, epi_pred = model.forward_from_latents(za, zb, traw, tz)

            loss_bce = F.binary_cross_entropy_with_logits(sl_logit, ty, pos_weight=pos_weight)
            loss_huber = F.huber_loss(epi_pred, tepi, delta=1.0)

            pos_s = sl_logit[ty > 0.5]
            neg_s = sl_logit[ty < 0.5]
            if len(pos_s) > 0 and len(neg_s) > 0:
                loss_rank = F.softplus(-(pos_s.unsqueeze(1) - neg_s.unsqueeze(0))).mean()
            else:
                loss_rank = torch.tensor(0.0)

            loss = loss_bce + 0.30 * loss_huber + 0.22 * loss_rank
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if epoch == 1 or epoch % eval_every == 0 or epoch == epochs:
            _, val_logits, val_epis = predict_pack(
                model,
                bundles,
                val_pack,
                len(val_df),
                epi_weight=0.20,
                allowed_mod_mask=allowed_mod_mask,
            )
            best_ep_alpha = 0.20
            best_ep_res = None
            best_ep_comp = -1.0
            for alpha in (0.0, 0.15, 0.25, 0.35):
                cand = val_logits + alpha * val_epis
                res = _evaluate_arbitrary_df(val_df, cand)
                hl = res["headline"]
                np_term = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
                comp = 0.45 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.20 * np_term
                if comp > best_ep_comp:
                    best_ep_comp = comp
                    best_ep_alpha = alpha
                    best_ep_res = res

            assert best_ep_res is not None
            hl = best_ep_res["headline"]
            print(
                f"  [{tag} Ep {epoch:02d}/{epochs}] loss={ep_loss / steps_per_epoch:.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
                f"NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x "
                f"rho={hl['spearman']:.4f} (alpha={best_ep_alpha:.2f})",
                flush=True,
            )
            if best_ep_comp > best_score + 1e-5:
                best_score = best_ep_comp
                best_epi_w = best_ep_alpha
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale_evals = 0
            else:
                stale_evals += 1
                if stale_evals >= 3 and epoch >= 6:
                    print(f"  [{tag}] Early stopping at epoch {epoch}.", flush=True)
                    break

    model.load_state_dict(best_state)
    print(
        f"[{tag}] Done in {time.perf_counter() - t0:.1f}s (best val comp={best_score:.4f}, alpha={best_epi_w:.2f})",
        flush=True,
    )
    return model, best_epi_w


def split_xspecies_cv3_val(xtr_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, set[str]]]:
    """Create strict homology-family-disjoint CV3 validation split inside non-human `xspecies_train`."""
    fams = pl.concat(
        [
            xtr_df.select(["species", pl.col("fam_a").alias("fam")]),
            xtr_df.select(["species", pl.col("fam_b").alias("fam")]),
        ]
    ).unique()

    is_val_fam: dict[tuple[str, str], bool] = {}
    for sp, fam in zip(fams["species"].to_list(), fams["fam"].to_list()):
        h = int(hashlib.blake2b(f"tahoe_pie_xs_val|{sp}|{fam}".encode(), digest_size=8).hexdigest(), 16) % 100
        is_val_fam[(sp, fam)] = h < 18

    sp_list = xtr_df["species"].to_list()
    fa_list = xtr_df["fam_a"].to_list()
    fb_list = xtr_df["fam_b"].to_list()
    va_mask = np.array(
        [is_val_fam[(s, a)] and is_val_fam[(s, b)] for s, a, b in zip(sp_list, fa_list, fb_list)], dtype=bool
    )
    tr_mask = np.array(
        [(not is_val_fam[(s, a)]) and (not is_val_fam[(s, b)]) for s, a, b in zip(sp_list, fa_list, fb_list)],
        dtype=bool,
    )

    xtr_fit = xtr_df.filter(pl.Series(tr_mask))
    xtr_val = xtr_df.filter(pl.Series(va_mask))

    xs_holdout: dict[str, set[str]] = {}
    for s, ga, gb, fa, fb in zip(
        sp_list,
        xtr_df["gene_a"].to_list(),
        xtr_df["gene_b"].to_list(),
        fa_list,
        fb_list,
    ):
        if is_val_fam[(s, fa)]:
            xs_holdout.setdefault(s, set()).add(ga)
        if is_val_fam[(s, fb)]:
            xs_holdout.setdefault(s, set()).add(gb)

    return xtr_fit, xtr_val, xs_holdout


@torch.no_grad()
def verify_exact_symmetry(
    model: TahoePIE,
    bundles: dict[str, dict[str, Any]],
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    epi_weight: float,
    allowed_mod_mask: torch.Tensor | None = None,
) -> float:
    """Verify end-to-end pair symmetry `score(A, B) == score(B, A)` across species."""
    model.eval()
    rng = np.random.default_rng(2026)
    is_xs = bundles[next(iter(bundles))]["track"] == "xspecies"
    max_diff = 0.0

    for sp in HEADLINE_SPECIES:
        if sp not in bundles:
            continue
        b = bundles[sp]
        n_g = b["n_genes"]
        ia = rng.integers(0, n_g, size=512)
        ib = rng.integers(0, n_g, size=512)
        valid = ia != ib
        ia, ib = ia[valid], ib[valid]

        s_ab = compute_pair_scalars(b, ia, ib)
        s_ba = compute_pair_scalars(b, ib, ia)
        if is_xs:
            s_ab[:, :TAHOE_SCALAR_COLS] = 0.0
            s_ba[:, :TAHOE_SCALAR_COLS] = 0.0
        z_ab = np.clip((s_ab - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)
        z_ba = np.clip((s_ba - sc_mean) / sc_std, -5.0, 5.0).astype(np.float32)
        if is_xs:
            z_ab[:, :TAHOE_SCALAR_COLS] = 0.0
            z_ba[:, :TAHOE_SCALAR_COLS] = 0.0

        uniq_g, inv = np.unique(np.concatenate([ia, ib]), return_inverse=True)
        z_u = model.encode_genes(b, torch.from_numpy(uniq_g), allowed_mod_mask=allowed_mod_mask)
        za = z_u[torch.from_numpy(inv[: len(ia)])]
        zb = z_u[torch.from_numpy(inv[len(ia) :])]

        lab, eab = model.forward_from_latents(za, zb, torch.from_numpy(s_ab), torch.from_numpy(z_ab))
        lba, eba = model.forward_from_latents(zb, za, torch.from_numpy(s_ba), torch.from_numpy(z_ba))
        p_ab = (lab + epi_weight * eab).numpy()
        p_ba = (lba + epi_weight * eba).numpy()
        diff = float(np.max(np.abs(p_ab - p_ba)))
        max_diff = max(max_diff, diff)

    assert max_diff < 1e-5, f"Symmetry check failed: max |score(A,B) - score(B,A)| = {max_diff}"
    return max_diff


def run_human_tahoe_only_probe(
    cv3_bundles: dict[str, dict[str, Any]],
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
) -> dict[str, dict[str, float]]:
    """Run zero-shot cosine + supervised PIE Perceiver-IO probe using ONLY `tahoe_x1_3b` on human CV3."""
    print("\n--- [Probe] Human Tahoe-x1 3B-Only Probe (Zero Graph / Zero Other FMs) ---", flush=True)
    bh = cv3_bundles["human"]
    g2i = bh["g2i"]

    tr_h = tr_df.filter(pl.col("species") == "human")
    va_h = va_df.filter(pl.col("species") == "human")
    te_h = te_df.filter(pl.col("species") == "human")

    def _eval_cos(sub_df: pl.DataFrame, centered: bool) -> dict[str, float]:
        ia = np.array([g2i[g] for g in sub_df["gene_a"].to_list()], dtype=np.int64)
        ib = np.array([g2i[g] for g in sub_df["gene_b"].to_list()], dtype=np.int64)
        mat = bh["tahoe_cent"] if centered else bh["tahoe_raw"]
        act = bh["tahoe_active"]
        both = act[ia] & act[ib]
        cos = np.zeros(len(ia), dtype=np.float32)
        for lo in range(0, len(ia), PAIR_CHUNK):
            hi = min(lo + PAIR_CHUNK, len(ia))
            cos[lo:hi] = (mat[ia[lo:hi]] * mat[ib[lo:hi]]).sum(axis=1)
        med = float(np.median(cos[both])) if np.any(both) else 0.0
        scores = np.where(both, cos, med).astype(np.float64)
        return _evaluate_arbitrary_df(sub_df, scores)["species"]["human"]

    zs_val_raw = _eval_cos(va_h, centered=False)
    zs_test_raw = _eval_cos(te_h, centered=False)
    zs_val_cent = _eval_cos(va_h, centered=True)
    zs_test_cent = _eval_cos(te_h, centered=True)
    print(
        f"  Tahoe-x1 3B Zero-Shot Raw/Cent Cos | "
        f"VAL AUROC={zs_val_raw['auroc']:.4f}/{zs_val_cent['auroc']:.4f} | "
        f"TEST AUROC={zs_test_raw['auroc']:.4f}/{zs_test_cent['auroc']:.4f} "
        f"(MF={zs_test_cent['mf_auroc']:.4f}, NonPara={zs_test_cent['nonpara_auroc']:.4f})",
        flush=True,
    )

    only_tahoe_mod = torch.tensor([True, False, False, False, False, False, False], dtype=torch.bool)
    only_tahoe_sc = np.zeros(SCALAR_DIM, dtype=np.float32)
    only_tahoe_sc[:TAHOE_SCALAR_COLS] = 1.0

    hum_bundles = {"human": bh}
    p_pools, p_mean, p_std = prepare_training_pools(
        tr_h, hum_bundles, max_neg_per_species=100_000, active_scalar_mask=only_tahoe_sc, seed=7
    )
    p_va_pack = precompute_eval_pack(va_h, hum_bundles, p_mean, p_std, active_scalar_mask=only_tahoe_sc)
    p_te_pack = precompute_eval_pack(te_h, hum_bundles, p_mean, p_std, active_scalar_mask=only_tahoe_sc)

    val_preds: list[np.ndarray] = []
    test_preds: list[np.ndarray] = []
    for s in (7, 8):
        m_p, ew_p = train_tahoe_pie(
            hum_bundles,
            p_pools,
            va_h,
            p_va_pack,
            epochs=8,
            steps_per_epoch=65,
            batch_size=512,
            lr=1.0e-3,
            mod_dropout=0.0,
            allowed_mod_mask=only_tahoe_mod,
            eval_every=1,
            seed=s,
            tag=f"TahoeOnly-s{s}",
        )
        vp, _, _ = predict_pack(m_p, hum_bundles, p_va_pack, len(va_h), epi_weight=ew_p, allowed_mod_mask=only_tahoe_mod)
        tp, _, _ = predict_pack(m_p, hum_bundles, p_te_pack, len(te_h), epi_weight=ew_p, allowed_mod_mask=only_tahoe_mod)
        val_preds.append((vp - vp.mean()) / max(float(vp.std()), 1e-6))
        test_preds.append((tp - tp.mean()) / max(float(tp.std()), 1e-6))

    sup_val = _evaluate_arbitrary_df(va_h, np.mean(val_preds, axis=0))["species"]["human"]
    sup_test = _evaluate_arbitrary_df(te_h, np.mean(test_preds, axis=0))["species"]["human"]
    print(
        f"  Tahoe-x1 3B-Only Supervised Probe  | "
        f"VAL AUROC={sup_val['auroc']:.4f} (MF={sup_val['mf_auroc']:.4f}, NonPara={sup_val['nonpara_auroc']:.4f}) | "
        f"TEST AUROC={sup_test['auroc']:.4f} (MF={sup_test['mf_auroc']:.4f}, NonPara={sup_test['nonpara_auroc']:.4f}, "
        f"Lift@1%={sup_test['lift_1pct']:.2f}x, rho={sup_test['spearman']:.4f})",
        flush=True,
    )
    return {
        "zs_raw_val": zs_val_raw,
        "zs_raw_test": zs_test_raw,
        "zs_cent_val": zs_val_cent,
        "zs_cent_test": zs_test_cent,
        "sup_val": sup_val,
        "sup_test": sup_test,
    }


def _print_summary(title: str, res: dict[str, Any]) -> None:
    hl = res["headline"]
    ci_str = ""
    if "auroc_ci95" in hl:
        lo, hi = hl["auroc_ci95"]
        ci_str = f" [{lo:.4f}, {hi:.4f}]"
    print(
        f"\n=== {title} ===\n"
        f"  HEADLINE  AUROC={hl['auroc']:.4f}{ci_str}  MF-AUROC={hl['mf_auroc']:.4f}  "
        f"NonPara={hl['nonpara_auroc']:.4f}  AUPRC={hl['auprc']:.4f}  "
        f"Lift@1%={hl['lift_1pct']:.2f}x  Spearman={hl['spearman']:.4f}",
        flush=True,
    )
    for sp, d in res["species"].items():
        print(
            f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF-AUROC={d['mf_auroc']:.4f}  "
            f"NonPara={d['nonpara_auroc']:.4f}  AUPRC={d['auprc']:.4f}  "
            f"Lift@1%={d['lift_1pct']:.2f}x  Spearman={d['spearman']:.4f}  "
            f"(pos={d['pos']:,d}, screens={d['n_screens']})",
            flush=True,
        )


def run_tahoe_pie() -> None:
    t_start = time.perf_counter()
    print("=== Tahoe-x1 3B + PIE Perceiver-IO (2025-2026) on SLB 1 (CPU-Only, 6 Threads) ===", flush=True)

    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")

    raw_per_sp, _ = load_all_species_raw([tr_df, va_df, te_df, xtr_df, xte_df])

    # =========================================================================
    # TRACK 1: SLB 1 Strict CV3 + Human Tahoe-x1 3B-Only Probe
    # =========================================================================
    print("\n--- [Track 1] SLB 1 Strict CV3 ---", flush=True)
    cv3_holdout = _get_cv3_holdout_genes_by_species(va_df, te_df)
    cv3_bundles = build_track_bundles(raw_per_sp, tr_df, cv3_holdout, track="cv3", seed=42)

    probe_stats = run_human_tahoe_only_probe(cv3_bundles, tr_df, va_df, te_df)

    cv3_pools, cv3_mean, cv3_std = prepare_training_pools(tr_df, cv3_bundles, max_neg_per_species=120_000, seed=42)
    va_pack = precompute_eval_pack(va_df, cv3_bundles, cv3_mean, cv3_std)
    te_pack = precompute_eval_pack(te_df, cv3_bundles, cv3_mean, cv3_std)

    cv3_val_preds: list[np.ndarray] = []
    cv3_test_preds: list[np.ndarray] = []
    cv3_sym_diffs: list[float] = []
    for seed in (42, 43):
        m_cv3, epi_w = train_tahoe_pie(
            cv3_bundles,
            cv3_pools,
            va_df,
            va_pack,
            epochs=14,
            steps_per_epoch=105,
            batch_size=768,
            lr=1.2e-3,
            mod_dropout=0.20,
            eval_every=2,
            seed=seed,
            tag=f"CV3-s{seed}",
        )
        cv3_sym_diffs.append(verify_exact_symmetry(m_cv3, cv3_bundles, cv3_mean, cv3_std, epi_w))
        vp, _, _ = predict_pack(m_cv3, cv3_bundles, va_pack, len(va_df), epi_weight=epi_w)
        tp, _, _ = predict_pack(m_cv3, cv3_bundles, te_pack, len(te_df), epi_weight=epi_w)
        cv3_val_preds.append((vp - vp.mean()) / max(float(vp.std()), 1e-6))
        cv3_test_preds.append((tp - tp.mean()) / max(float(tp.std()), 1e-6))

    cv3_val_pred = np.mean(cv3_val_preds, axis=0)
    cv3_test_pred = np.mean(cv3_test_preds, axis=0)
    assert len(cv3_val_pred) == len(va_df) and np.isfinite(cv3_val_pred).all() and not np.isnan(cv3_val_pred).any()
    assert len(cv3_test_pred) == len(te_df) and np.isfinite(cv3_test_pred).all() and not np.isnan(cv3_test_pred).any()

    cv3_val_res = evaluate(cv3_val_pred, split="val")
    cv3_test_res = evaluate(cv3_test_pred, split="test", boot=100, seed=0)
    _print_summary("Tahoe-PIE SLB 1 Strict-CV3 VAL", cv3_val_res)
    _print_summary("Tahoe-PIE SLB 1 Strict-CV3 TEST", cv3_test_res)
    print(
        f"  Verified zero NaNs/Infs & exact CV3 symmetry: max |score(A,B) - score(B,A)| = {max(cv3_sym_diffs):.2e}",
        flush=True,
    )

    ps_t = probe_stats["sup_test"]
    ps_v = probe_stats["sup_val"]
    pz_r = probe_stats["zs_raw_test"]
    pz_c = probe_stats["zs_cent_test"]
    vh_hl = cv3_val_res["headline"]

    cv3_notes = (
        "Tahoe-x1 3B + PIE Perceiver-IO on SLB 1 strict CV3 (7-modality d=64 token bank with modality dropout: "
        "human Tahoe-x1 3B 128d leak-free SVD + shared 64d ESM-C 6B SVD + universal Qwen3-4B 256d + Procrustes-aligned "
        "GO SVD, domain SVD, physical PPI emb, safe STRING emb; L=4 Perceiver-IO cross-attn + self-attn + SwiGLU -> "
        "z_g in R^128; symmetric [0.5*(z_a+z_b), |z_a-z_b|, z_a*z_b] + low-rank bilinear + multimodal cosines + "
        "PPI/STRING/paralog/GO/complex Residual MLP, BCE + Huber(-epistasis), 2 seeds, CPU). "
        f"CV3 Val Headline AUROC={vh_hl['auroc']:.4f} (MF={vh_hl['mf_auroc']:.4f}, NonPara={vh_hl['nonpara_auroc']:.4f}, "
        f"Lift@1%={vh_hl['lift_1pct']:.2f}x, rho={vh_hl['spearman']:.4f}). "
        f"Human tahoe_x1_3b-only supervised probe AUROC: Test={ps_t['auroc']:.4f} (MF={ps_t['mf_auroc']:.4f}, "
        f"NonPara={ps_t['nonpara_auroc']:.4f}, Lift@1%={ps_t['lift_1pct']:.2f}x, rho={ps_t['spearman']:.4f}), "
        f"Val={ps_v['auroc']:.4f} (MF={ps_v['mf_auroc']:.4f}, NonPara={ps_v['nonpara_auroc']:.4f}); "
        f"human tahoe_x1_3b zero-shot raw/centered cosine Test AUROC={pz_r['auroc']:.4f}/{pz_c['auroc']:.4f}."
    )
    cv3_path = save_result(
        "tahoe_pie",
        cv3_test_res,
        family="Perturbation FM + Perceiver-IO",
        year="2026",
        paper="Tahoe-x1 3B & PIE (bioRxiv 2025/2026)",
        notes=cv3_notes,
        track="cv3",
    )
    print(f"Saved -> {cv3_path}", flush=True)

    # =========================================================================
    # TRACK 2: SLB 1 Cross-Species Zero-Shot Human (`xspecies`)
    # =========================================================================
    print("\n--- [Track 2] SLB 1 Cross-Species Zero-Shot Human ---", flush=True)
    assert "human" not in xtr_df["species"].unique().to_list(), "Unexpected human rows in xspecies_train!"
    xtr_fit, xtr_val, xs_holdout = split_xspecies_cv3_val(xtr_df)
    print(
        f"  xspecies family-disjoint split: fit={len(xtr_fit):,d} (pos={int(xtr_fit['label'].sum()):,d}), "
        f"val={len(xtr_val):,d} (pos={int(xtr_val['label'].sum()):,d})",
        flush=True,
    )

    xs_bundles = build_track_bundles(raw_per_sp, xtr_fit, xs_holdout, track="xspecies", seed=101)
    xs_pools, xs_mean, xs_std = prepare_training_pools(xtr_fit, xs_bundles, max_neg_per_species=120_000, seed=101)
    xs_val_pack = precompute_eval_pack(xtr_val, xs_bundles, xs_mean, xs_std)
    xs_test_pack = precompute_eval_pack(xte_df, xs_bundles, xs_mean, xs_std)

    xs_val_preds: list[np.ndarray] = []
    xs_test_preds: list[np.ndarray] = []
    xs_sym_diffs: list[float] = []
    for seed in (101, 102):
        m_xs, xs_epi_w = train_tahoe_pie(
            xs_bundles,
            xs_pools,
            xtr_val,
            xs_val_pack,
            epochs=14,
            steps_per_epoch=95,
            batch_size=768,
            lr=1.2e-3,
            mod_dropout=0.18,
            eval_every=2,
            seed=seed,
            tag=f"XSpecies-s{seed}",
        )
        xs_sym_diffs.append(verify_exact_symmetry(m_xs, xs_bundles, xs_mean, xs_std, xs_epi_w))
        xvp, _, _ = predict_pack(m_xs, xs_bundles, xs_val_pack, len(xtr_val), epi_weight=xs_epi_w)
        xtp, _, _ = predict_pack(m_xs, xs_bundles, xs_test_pack, len(xte_df), epi_weight=xs_epi_w)
        xs_val_preds.append((xvp - xvp.mean()) / max(float(xvp.std()), 1e-6))
        xs_test_preds.append((xtp - xtp.mean()) / max(float(xtp.std()), 1e-6))

    xs_val_pred = np.mean(xs_val_preds, axis=0)
    xs_test_pred = np.mean(xs_test_preds, axis=0)
    assert len(xs_test_pred) == len(xte_df) and np.isfinite(xs_test_pred).all() and not np.isnan(xs_test_pred).any()

    xs_val_res = _evaluate_arbitrary_df(xtr_val, xs_val_pred)
    xs_test_res = evaluate(xs_test_pred, split="xspecies_test", boot=100, seed=0)
    xvh = xs_val_res["headline"]
    print(
        f"\n=== Tahoe-PIE Non-Human CV3 XSpecies-VAL ===\n"
        f"  HEADLINE  AUROC={xvh['auroc']:.4f}  MF-AUROC={xvh['mf_auroc']:.4f}  "
        f"NonPara={xvh['nonpara_auroc']:.4f}  Lift@1%={xvh['lift_1pct']:.2f}x  Spearman={xvh['spearman']:.4f}",
        flush=True,
    )
    _print_summary("Tahoe-PIE SLB 1 Cross-Species Zero-Shot Human TEST", xs_test_res)
    print(
        f"  Verified zero NaNs/Infs & exact XSpecies symmetry: max |score(A,B) - score(B,A)| = {max(xs_sym_diffs):.2e}",
        flush=True,
    )

    xs_notes = (
        "Zero-shot human SL prediction on SLB 1 (`xspecies`): trained strictly on non-human SL screens using "
        "PIE Perceiver-IO (L=4 latents -> z_g in R^128) over universal cross-species tokens (shared 64d ESM-C 6B SVD "
        "fitted on non-human train + universal Qwen3-4B 256d, with per-species SVD/Node2Vec and human Tahoe-x1 3B "
        "tokens masked out via key_padding_mask) + symmetric latent/bilinear head + universal pair similarities "
        "(ESM-C/Qwen/GO cosines, GO Jaccard/overlap, shared complex, PPI, STRING, Ensembl/DIAMOND paralog; 2 seeds, CPU). "
        f"Non-human family-disjoint Val AUROC={xvh['auroc']:.4f} (MF={xvh['mf_auroc']:.4f}, "
        f"NonPara={xvh['nonpara_auroc']:.4f}, Lift@1%={xvh['lift_1pct']:.2f}x)."
    )
    xs_path = save_result(
        "tahoe_pie",
        xs_test_res,
        family="Perturbation FM + Perceiver-IO",
        year="2026",
        paper="Tahoe-x1 3B & PIE (bioRxiv 2025/2026)",
        notes=xs_notes,
        track="xspecies",
    )
    print(f"Saved -> {xs_path}", flush=True)
    print(f"\nTotal Tahoe-PIE wall time: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    run_tahoe_pie()
