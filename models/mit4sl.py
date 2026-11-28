"""MiT4SL (bioRxiv Apr 2025) on the SLB 1 strict-CV3 and zero-shot cross-species tracks.

Architecture:
- Multi-Omics Node Encoder:
  Concatenates 64d shared-basis ESM2-3B SVD + 48d GO SVD + 32d Domain SVD +
  inductive 1-hop normalized PPI & STRING neighbor-aggregated ESM2-3B & GO SVD
  context -> 2-layer LayerNorm+GELU Residual MLP -> L2-normalized z_g in R^128.
- Semi-Hard Triplet Metric Learning:
  Mines semi-hard/hard tested non-SL partners c of a and c' of b from train and
  optimizes symmetric Triplet Margin Loss: relu(||z_a - z_b||_2 - ||z_a - z_c||_2 + margin).
- Joint Metric + Symmetric Interaction Head:
  Combines z_a . z_b, ||z_a - z_b||_2, [z_a + z_b, |z_a - z_b|, z_a * z_b], and
  symmetric biological pair priors (PPI, STRING, GO Jaccard, shared complex, paralog)
  trained jointly with L_triplet + L_bce + 0.3 * L_epistasis_huber.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sl.data import HEADLINE_SPECIES, load_split
from sl.eval import _eval_screen, _weighted_avg, evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges


# ---------------------------------------------------------------------------
# Raw Biological Feature Cache (strictly ID-free and label-free)
# ---------------------------------------------------------------------------


@dataclass
class SpeciesRawBio:
    species: str
    genes: list[str]
    gene_to_local: dict[str, int]
    esm_raw: np.ndarray
    go_48: np.ndarray
    dom_32: np.ndarray
    a_ppi: sp.csr_matrix
    p_ppi: sp.csr_matrix
    a_ppi_bin: sp.csr_matrix
    deg_ppi: np.ndarray
    a_str: sp.csr_matrix
    p_str: sp.csr_matrix
    a_str_l2: sp.csr_matrix
    m_go: sp.csr_matrix
    deg_go: np.ndarray
    m_cpx: sp.csr_matrix
    deg_cpx: np.ndarray
    ppi_keys: np.ndarray
    str_keys: np.ndarray
    str_vals: np.ndarray
    para_keys: np.ndarray
    para_vals: np.ndarray
    dia_keys: np.ndarray
    dia_vals: np.ndarray


def _l2_rows(mat: np.ndarray) -> np.ndarray:
    mat = np.nan_to_num(mat.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32)


def _slice_or_pad(mat: np.ndarray, dim: int, n_rows: int) -> np.ndarray:
    if mat is None or mat.size == 0:
        return np.zeros((n_rows, dim), dtype=np.float32)
    cur = mat.shape[1]
    if cur >= dim:
        out = mat[:, :dim].astype(np.float32, copy=True)
    else:
        out = np.zeros((n_rows, dim), dtype=np.float32)
        out[:, :cur] = mat.astype(np.float32)
    return _l2_rows(out)


def _build_sorted_edge_lookup(
    edges: dict[tuple[str, str], float],
    gene_to_idx: dict[str, int],
    n_genes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not edges or n_genes == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_k = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_v, empty_k, empty_v

    us: list[int] = []
    vs: list[int] = []
    ws: list[float] = []
    get_idx = gene_to_idx.get
    for (ga, gb), w in edges.items():
        ia = get_idx(ga)
        ib = get_idx(gb)
        if ia is not None and ib is not None and ia != ib and w > 0.0 and np.isfinite(w):
            lo, hi = (ia, ib) if ia < ib else (ib, ia)
            us.append(lo)
            vs.append(hi)
            ws.append(float(w))

    if not us:
        empty_i = np.empty(0, dtype=np.int32)
        empty_k = np.empty(0, dtype=np.int64)
        empty_v = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_v, empty_k, empty_v

    u_arr = np.asarray(us, dtype=np.int32)
    v_arr = np.asarray(vs, dtype=np.int32)
    w_arr = np.asarray(ws, dtype=np.float32)
    keys = u_arr.astype(np.int64) * np.int64(n_genes) + v_arr.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    return u_arr[order], v_arr[order], w_arr[order], keys[order], w_arr[order]


def _build_term_csr(sets: dict[str, set[str]], gene_to_idx: dict[str, int], n_genes: int) -> sp.csr_matrix:
    if not sets or n_genes == 0:
        return sp.csr_matrix((n_genes, 1), dtype=np.float32)
    term_map: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    get_idx = gene_to_idx.get
    for g, terms in sets.items():
        gi = get_idx(g)
        if gi is None:
            continue
        for t in terms:
            ti = term_map.get(t)
            if ti is None:
                ti = len(term_map)
                term_map[t] = ti
            rows.append(gi)
            cols.append(ti)
    if not rows:
        return sp.csr_matrix((n_genes, 1), dtype=np.float32)
    vals = np.ones(len(rows), dtype=np.float32)
    mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_genes, len(term_map)), dtype=np.float32).tocsr()
    mat.data[:] = 1.0
    return mat


def load_species_raw_bio(species: str, extra_genes: set[str]) -> SpeciesRawBio:
    emb_genes, raw_views = load_gene_embeddings(
        species,
        views=["esm2_3b", "go_svd", "domain_svd"],
        genes=None,
        pca_dim=None,
    )
    ppi_edges = load_pair_edges(species, "ppi")
    str_edges = load_pair_edges(species, "string")
    para_edges = load_pair_edges(species, "paralog")
    dia_edges = load_pair_edges(species, "diamond")
    go_sets = load_gene_sets(species, "go")
    cpx_sets = load_gene_sets(species, "complexes")

    gene_universe = set(emb_genes) | set(extra_genes) | set(go_sets.keys()) | set(cpx_sets.keys())
    for ed in (ppi_edges, str_edges, para_edges, dia_edges):
        for ga, gb in ed.keys():
            gene_universe.add(ga)
            gene_universe.add(gb)

    genes = sorted(gene_universe)
    n = len(genes)
    gene_to_local = {g: i for i, g in enumerate(genes)}
    emb_idx = {g: i for i, g in enumerate(emb_genes)}

    def align_view(name: str) -> np.ndarray:
        if name not in raw_views:
            return np.zeros((n, 0), dtype=np.float32)
        src = raw_views[name]
        out = np.zeros((n, src.shape[1]), dtype=np.float32)
        hit_dst = [i for i, g in enumerate(genes) if g in emb_idx]
        if hit_dst:
            hit_src = [emb_idx[genes[i]] for i in hit_dst]
            out[np.asarray(hit_dst, dtype=np.int32)] = src[np.asarray(hit_src, dtype=np.int32)]
        return out

    esm_raw = _l2_rows(align_view("esm2_3b"))
    go_48 = _slice_or_pad(align_view("go_svd"), 48, n)
    dom_32 = _slice_or_pad(align_view("domain_svd"), 32, n)

    # Sparse undirected PPI graph with explicit .tocsr() conversions
    pu, pv, pw, ppi_keys, _ = _build_sorted_edge_lookup(ppi_edges, gene_to_local, n)
    if len(pu) > 0:
        r_ppi = np.concatenate([pu, pv])
        c_ppi = np.concatenate([pv, pu])
        v_ppi = np.concatenate([pw, pw])
        a_ppi = sp.coo_matrix((v_ppi, (r_ppi, c_ppi)), shape=(n, n), dtype=np.float32).tocsr()
        a_ppi = a_ppi.maximum(a_ppi.T).tocsr()
        a_ppi.setdiag(0.0)
        a_ppi.eliminate_zeros()
    else:
        a_ppi = sp.csr_matrix((n, n), dtype=np.float32)

    a_ppi_bin = (a_ppi > 0).astype(np.float32).tocsr()
    deg_ppi = np.asarray(a_ppi_bin.sum(axis=1)).ravel().astype(np.float32)
    inv_ppi = np.where(deg_ppi > 0.0, 1.0 / np.maximum(deg_ppi, 1e-12), 0.0).astype(np.float32)
    p_ppi = (sp.diags(inv_ppi).tocsr() @ a_ppi_bin).tocsr()

    # Sparse undirected STRING graph with explicit .tocsr() conversions
    su, sv, sw, str_keys, str_vals = _build_sorted_edge_lookup(str_edges, gene_to_local, n)
    if len(su) > 0:
        r_str = np.concatenate([su, sv])
        c_str = np.concatenate([sv, su])
        v_str = np.concatenate([sw, sw])
        a_str = sp.coo_matrix((v_str, (r_str, c_str)), shape=(n, n), dtype=np.float32).tocsr()
        a_str = a_str.maximum(a_str.T).tocsr()
        a_str.setdiag(0.0)
        a_str.eliminate_zeros()
    else:
        a_str = sp.csr_matrix((n, n), dtype=np.float32)

    deg_str = np.asarray(a_str.sum(axis=1)).ravel().astype(np.float32)
    inv_str = np.where(deg_str > 0.0, 1.0 / np.maximum(deg_str, 1e-12), 0.0).astype(np.float32)
    p_str = (sp.diags(inv_str).tocsr() @ a_str).tocsr()

    str_sq = a_str.multiply(a_str).tocsr()
    str_l2 = np.sqrt(np.maximum(np.asarray(str_sq.sum(axis=1)).ravel(), 0.0)).astype(np.float32)
    inv_str_l2 = np.where(str_l2 > 0.0, 1.0 / np.maximum(str_l2, 1e-12), 0.0).astype(np.float32)
    a_str_l2 = (sp.diags(inv_str_l2).tocsr() @ a_str).tocsr()

    _, _, _, para_keys, para_vals = _build_sorted_edge_lookup(para_edges, gene_to_local, n)
    _, _, _, dia_keys, dia_vals = _build_sorted_edge_lookup(dia_edges, gene_to_local, n)

    m_go = _build_term_csr(go_sets, gene_to_local, n)
    deg_go = np.asarray(m_go.sum(axis=1)).ravel().astype(np.float32)
    m_cpx = _build_term_csr(cpx_sets, gene_to_local, n)
    deg_cpx = np.asarray(m_cpx.sum(axis=1)).ravel().astype(np.float32)

    return SpeciesRawBio(
        species=species,
        genes=genes,
        gene_to_local=gene_to_local,
        esm_raw=esm_raw,
        go_48=go_48,
        dom_32=dom_32,
        a_ppi=a_ppi,
        p_ppi=p_ppi,
        a_ppi_bin=a_ppi_bin,
        deg_ppi=deg_ppi,
        a_str=a_str,
        p_str=p_str,
        a_str_l2=a_str_l2,
        m_go=m_go,
        deg_go=deg_go,
        m_cpx=m_cpx,
        deg_cpx=deg_cpx,
        ppi_keys=ppi_keys,
        str_keys=str_keys,
        str_vals=str_vals,
        para_keys=para_keys,
        para_vals=para_vals,
        dia_keys=dia_keys,
        dia_vals=dia_vals,
    )


# ---------------------------------------------------------------------------
# Track-Specific Feature Assembly (Fit Strictly on Train)
# ---------------------------------------------------------------------------


@dataclass
class TrackNodeSpace:
    species_offsets: dict[str, int]
    species_list: list[str]
    x_node_scaled: np.ndarray  # (G_total, 368)
    esm_64: np.ndarray         # (G_total, 64)
    go_48: np.ndarray          # (G_total, 48)
    dom_32: np.ndarray         # (G_total, 32)


def build_track_node_space(
    raw_cache: dict[str, SpeciesRawBio],
    species_list: list[str],
    train_genes_by_species: dict[str, set[str]],
    seed: int = 42,
) -> TrackNodeSpace:
    rng = np.random.default_rng(seed)

    # 1. Fit shared-basis 64d SVD across species strictly on train genes
    esm_dim = max((raw_cache[sp_name].esm_raw.shape[1] for sp_name in species_list), default=0)
    esm_train_blocks: list[np.ndarray] = []
    for sp_name in species_list:
        tr_genes = train_genes_by_species.get(sp_name, set())
        if not tr_genes:
            continue
        bio = raw_cache[sp_name]
        if bio.esm_raw.shape[1] != esm_dim or esm_dim == 0:
            continue
        tr_idx = np.array([bio.gene_to_local[g] for g in sorted(tr_genes) if g in bio.gene_to_local], dtype=np.int32)
        if len(tr_idx) == 0:
            continue
        sub = bio.esm_raw[tr_idx]
        valid = np.linalg.norm(sub, axis=1) > 0.5
        sub = sub[valid]
        if len(sub) > 5000:
            pick = rng.choice(len(sub), size=5000, replace=False)
            sub = sub[pick]
        if len(sub) > 0:
            esm_train_blocks.append(sub)

    svd_esm: TruncatedSVD | None = None
    if esm_train_blocks and esm_dim > 64:
        x_svd_fit = np.vstack(esm_train_blocks)
        if x_svd_fit.shape[0] > 64:
            svd_esm = TruncatedSVD(n_components=64, algorithm="randomized", n_iter=5, random_state=seed)
            svd_esm.fit(x_svd_fit)

    species_offsets: dict[str, int] = {}
    node_blocks: list[np.ndarray] = []
    esm_blocks: list[np.ndarray] = []
    go_blocks: list[np.ndarray] = []
    dom_blocks: list[np.ndarray] = []
    train_global_mask_parts: list[np.ndarray] = []

    offset = 0
    for sp_name in species_list:
        bio = raw_cache[sp_name]
        n = len(bio.genes)
        species_offsets[sp_name] = offset
        offset += n

        if svd_esm is not None and bio.esm_raw.shape[1] == esm_dim and n > 0:
            has_esm = np.linalg.norm(bio.esm_raw, axis=1) > 1e-6
            esm_64 = np.zeros((n, 64), dtype=np.float32)
            if np.any(has_esm):
                esm_64[has_esm] = svd_esm.transform(bio.esm_raw[has_esm]).astype(np.float32)
            esm_64 = _l2_rows(esm_64)
        else:
            esm_64 = _slice_or_pad(bio.esm_raw, 64, n)

        go_48 = bio.go_48
        dom_32 = bio.dom_32

        # Inductive 1-hop sparse .tocsr() neighbor aggregation of [esm_64, go_48]
        ctx_src = np.hstack([esm_64, go_48]).astype(np.float32)
        ppi_ctx = np.asarray(bio.p_ppi @ ctx_src, dtype=np.float32)
        ppi_esm = _l2_rows(ppi_ctx[:, :64])
        ppi_go = _l2_rows(ppi_ctx[:, 64:])

        str_ctx = np.asarray(bio.p_str @ ctx_src, dtype=np.float32)
        str_esm = _l2_rows(str_ctx[:, :64])
        str_go = _l2_rows(str_ctx[:, 64:])

        x_sp = np.hstack([esm_64, go_48, dom_32, ppi_esm, ppi_go, str_esm, str_go]).astype(np.float32)
        node_blocks.append(x_sp)
        esm_blocks.append(esm_64)
        go_blocks.append(go_48)
        dom_blocks.append(dom_32)

        tr_set = train_genes_by_species.get(sp_name, set())
        tr_mask = np.array([g in tr_set for g in bio.genes], dtype=bool)
        train_global_mask_parts.append(tr_mask)

    x_all = np.vstack(node_blocks).astype(np.float32)
    esm_all = np.vstack(esm_blocks).astype(np.float32)
    go_all = np.vstack(go_blocks).astype(np.float32)
    dom_all = np.vstack(dom_blocks).astype(np.float32)
    tr_mask_all = np.concatenate(train_global_mask_parts)

    # Fit node scaler strictly on train unique genes
    x_fit = x_all[tr_mask_all] if np.any(tr_mask_all) else x_all
    mean = x_fit.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(x_fit.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
    x_scaled = np.clip((x_all - mean) / std, -8.0, 8.0).astype(np.float32)
    x_scaled = np.nan_to_num(x_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    return TrackNodeSpace(
        species_offsets=species_offsets,
        species_list=species_list,
        x_node_scaled=x_scaled,
        esm_64=esm_all,
        go_48=go_all,
        dom_32=dom_all,
    )


def _lookup_sorted(keys: np.ndarray, vals: np.ndarray | None, query_keys: np.ndarray) -> np.ndarray:
    out = np.zeros(len(query_keys), dtype=np.float32)
    if len(keys) == 0 or len(query_keys) == 0:
        return out
    idx = np.searchsorted(keys, query_keys)
    idx_safe = np.minimum(idx, len(keys) - 1)
    hit = keys[idx_safe] == query_keys
    if vals is None:
        out[hit] = 1.0
    else:
        out[hit] = vals[idx_safe[hit]]
    return out


PRIOR_DIM = 15


def map_df_genes(
    df: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    node_space: TrackNodeSpace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return global (ga_idx, gb_idx) and species-local (la_idx, lb_idx)."""
    n_rows = len(df)
    ga_global = np.empty(n_rows, dtype=np.int32)
    gb_global = np.empty(n_rows, dtype=np.int32)
    la_local = np.empty(n_rows, dtype=np.int32)
    lb_local = np.empty(n_rows, dtype=np.int32)

    df_idx = df.select(["species", "gene_a", "gene_b"]).with_row_index("ridx")
    for (sp_name,), grp in df_idx.group_by(["species"], maintain_order=False):
        ridx = grp["ridx"].to_numpy()
        bio = raw_cache[sp_name]
        off = node_space.species_offsets[sp_name]
        gmap = bio.gene_to_local
        la = np.fromiter((gmap[g] for g in grp["gene_a"].to_list()), dtype=np.int32, count=len(ridx))
        lb = np.fromiter((gmap[g] for g in grp["gene_b"].to_list()), dtype=np.int32, count=len(ridx))
        la_local[ridx] = la
        lb_local[ridx] = lb
        ga_global[ridx] = la + off
        gb_global[ridx] = lb + off

    return ga_global, gb_global, la_local, lb_local


def compute_pair_priors_for_arrays(
    species_arr: np.ndarray,
    la_local: np.ndarray,
    lb_local: np.ndarray,
    ga_global: np.ndarray,
    gb_global: np.ndarray,
    raw_cache: dict[str, SpeciesRawBio],
    node_space: TrackNodeSpace,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Compute 15 strictly symmetric biological pair priors: f(A, B) == f(B, A)."""
    n_rows = len(la_local)
    priors = np.zeros((n_rows, PRIOR_DIM), dtype=np.float32)
    if n_rows == 0:
        return priors

    uniq_sp = np.unique(species_arr)
    for sp_name in uniq_sp:
        sp_rows = np.flatnonzero(species_arr == sp_name)
        bio = raw_cache[str(sp_name)]
        n_g = len(bio.genes)

        la_sp = la_local[sp_rows]
        lb_sp = lb_local[sp_rows]
        lo_sp = np.minimum(la_sp, lb_sp)
        hi_sp = np.maximum(la_sp, lb_sp)
        pkeys = lo_sp.astype(np.int64) * np.int64(n_g) + hi_sp.astype(np.int64)

        # Deduplicate unordered pairs within species for fast sparse intersections
        uniq_keys, inv = np.unique(pkeys, return_inverse=True)
        u_lo = (uniq_keys // np.int64(n_g)).astype(np.int32)
        u_hi = (uniq_keys % np.int64(n_g)).astype(np.int32)
        n_u = len(uniq_keys)

        u_priors = np.zeros((n_u, PRIOR_DIM), dtype=np.float32)
        u_priors[:, 0] = _lookup_sorted(bio.ppi_keys, None, uniq_keys)
        u_priors[:, 2] = _lookup_sorted(bio.str_keys, bio.str_vals, uniq_keys)
        para_v = _lookup_sorted(bio.para_keys, bio.para_vals, uniq_keys)
        dia_v = _lookup_sorted(bio.dia_keys, bio.dia_vals, uniq_keys)
        u_priors[:, 8] = para_v
        u_priors[:, 9] = (para_v > 0.0).astype(np.float32)
        u_priors[:, 10] = dia_v
        u_priors[:, 11] = np.maximum(para_v, dia_v)

        off = node_space.species_offsets[str(sp_name)]
        g_lo = u_lo + off
        g_hi = u_hi + off

        for s in range(0, n_u, chunk_size):
            e = min(s + chunk_size, n_u)
            clo = u_lo[s:e]
            chi = u_hi[s:e]
            cglo = g_lo[s:e]
            cghi = g_hi[s:e]

            # 2-hop PPI common neighbor Jaccard
            if bio.a_ppi_bin.nnz > 0:
                cn_ppi = np.asarray(bio.a_ppi_bin[clo].multiply(bio.a_ppi_bin[chi]).sum(axis=1)).ravel()
                uni_ppi = bio.deg_ppi[clo] + bio.deg_ppi[chi] - cn_ppi
                u_priors[s:e, 1] = np.where(uni_ppi > 0.0, cn_ppi / np.maximum(uni_ppi, 1.0), 0.0)

            # 2-hop STRING cosine similarity
            if bio.a_str_l2.nnz > 0:
                cn_str = np.asarray(bio.a_str_l2[clo].multiply(bio.a_str_l2[chi]).sum(axis=1)).ravel()
                u_priors[s:e, 3] = np.clip(cn_str, 0.0, 1.0)

            # GO Jaccard + Szymkiewicz-Simpson overlap
            if bio.m_go.nnz > 0:
                inter_go = np.asarray(bio.m_go[clo].multiply(bio.m_go[chi]).sum(axis=1)).ravel()
                uni_go = bio.deg_go[clo] + bio.deg_go[chi] - inter_go
                min_go = np.minimum(bio.deg_go[clo], bio.deg_go[chi])
                u_priors[s:e, 4] = np.where(uni_go > 0.0, inter_go / np.maximum(uni_go, 1.0), 0.0)
                u_priors[s:e, 5] = np.where(min_go > 0.0, inter_go / np.maximum(min_go, 1.0), 0.0)

            # Shared protein complex indicator + Jaccard
            if bio.m_cpx.nnz > 0:
                inter_cpx = np.asarray(bio.m_cpx[clo].multiply(bio.m_cpx[chi]).sum(axis=1)).ravel()
                uni_cpx = bio.deg_cpx[clo] + bio.deg_cpx[chi] - inter_cpx
                u_priors[s:e, 6] = (inter_cpx > 0.0).astype(np.float32)
                u_priors[s:e, 7] = np.where(uni_cpx > 0.0, inter_cpx / np.maximum(uni_cpx, 1.0), 0.0)

            # Direct multi-omics view cosines (commutative dot product)
            u_priors[s:e, 12] = (node_space.esm_64[cglo] * node_space.esm_64[cghi]).sum(axis=1)
            u_priors[s:e, 13] = (node_space.go_48[cglo] * node_space.go_48[cghi]).sum(axis=1)
            u_priors[s:e, 14] = (node_space.dom_32[cglo] * node_space.dom_32[cghi]).sum(axis=1)

        priors[sp_rows] = np.nan_to_num(u_priors[inv], nan=0.0, posinf=0.0, neginf=0.0)

    return priors


# ---------------------------------------------------------------------------
# MiT4SL Neural Architecture
# ---------------------------------------------------------------------------


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(x))
        h = self.drop(F.gelu(self.fc1(h)))
        h = self.drop(self.fc2(h))
        return x + h


class MiT4SLNet(nn.Module):
    """Multi-Omics Triplet Metric + Symmetric Interaction Network."""

    def __init__(
        self,
        node_in_dim: int = 368,
        hidden_dim: int = 256,
        emb_dim: int = 128,
        prior_dim: int = PRIOR_DIM,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 2-layer LayerNorm+GELU Residual MLP -> L2-normalized z_g in R^128
        self.res1 = ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, emb_dim)

        pair_in_dim = 2 + 3 * emb_dim + prior_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.cls_head = nn.Linear(128, 1)
        self.epi_head = nn.Linear(128, 1)
        self.prior_skip_cls = nn.Linear(2 + prior_dim, 1)
        self.prior_skip_epi = nn.Linear(2 + prior_dim, 1)

    def encode_nodes(self, x_node: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_node)
        h = self.res1(h)
        h = self.res2(h)
        z = self.out_proj(F.gelu(self.out_norm(h)))
        return F.normalize(z, p=2.0, dim=-1, eps=1e-8)

    @staticmethod
    def _sym_l2(za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        diff_abs = (za - zb).abs()
        return torch.sqrt((diff_abs * diff_abs).sum(dim=-1, keepdim=True) + 1e-8)

    def score_from_embeddings(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        priors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly commutative operations: score(A, B) == score(B, A) bit-for-bit
        dot = (za * zb).sum(dim=-1, keepdim=True)
        l2 = self._sym_l2(za, zb)
        z_sum = za + zb
        z_diff = (za - zb).abs()
        z_prod = za * zb

        pair_feat = torch.cat([dot, l2, z_sum, z_diff, z_prod, priors], dim=-1)
        skip_feat = torch.cat([dot, l2, priors], dim=-1)
        h = self.pair_mlp(pair_feat)
        logit = self.cls_head(h).squeeze(-1) + self.prior_skip_cls(skip_feat).squeeze(-1)
        epi_hat = self.epi_head(h).squeeze(-1) + self.prior_skip_epi(skip_feat).squeeze(-1)
        return logit, epi_hat


# ---------------------------------------------------------------------------
# Training Pool, Negative Partner CSR, and Semi-Hard Mining
# ---------------------------------------------------------------------------


@dataclass
class TrainIndex:
    # CSR of tested non-SL partners per global gene (strictly from train)
    neg_offsets: np.ndarray
    neg_counts: np.ndarray
    neg_neighbors: np.ndarray
    species_gene_pools: dict[int, np.ndarray]
    node_species_id: np.ndarray

    # Screen-stratified training pool with precomputed scaled priors & z-epistasis
    pool_ga: np.ndarray
    pool_gb: np.ndarray
    pool_y: np.ndarray
    pool_epi_z: np.ndarray
    pool_priors: np.ndarray
    pos_indices_by_sp: list[np.ndarray]
    sp_sampling_probs: np.ndarray
    neg_indices_by_sp: list[np.ndarray]
    prior_mean: np.ndarray
    prior_std: np.ndarray


def compute_train_screen_epistasis_z(df_train: pl.DataFrame) -> np.ndarray:
    """Standardize -score within each train screen so higher = stronger SL."""
    neg_epi = -df_train["score"].to_numpy().astype(np.float64)
    out = np.zeros(len(df_train), dtype=np.float32)
    df_idx = df_train.select(["species", "source", "context"]).with_row_index("ridx")
    for _, grp in df_idx.group_by(["species", "source", "context"], maintain_order=False):
        idx = grp["ridx"].to_numpy()
        vals = neg_epi[idx]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd < 1e-4:
            sd = 1.0
        out[idx] = np.clip((vals - mu) / sd, -5.0, 5.0).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_train_index(
    df_train: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    node_space: TrackNodeSpace,
    is_cv3: bool,
    seed: int = 42,
) -> TrainIndex:
    rng = np.random.default_rng(seed)
    n_nodes = len(node_space.x_node_scaled)

    ga_all, gb_all, la_all, lb_all = map_df_genes(df_train, raw_cache, node_space)
    y_all = df_train["label"].to_numpy().astype(np.int8)
    epi_z_all = compute_train_screen_epistasis_z(df_train)
    sp_col = df_train["species"].to_numpy()

    # Map each node to an integer species id
    sp_to_id = {sp_name: i for i, sp_name in enumerate(node_space.species_list)}
    node_species_id = np.zeros(n_nodes, dtype=np.int32)
    species_gene_pools: dict[int, np.ndarray] = {}
    for sp_name, sid in sp_to_id.items():
        off = node_space.species_offsets[sp_name]
        cnt = len(raw_cache[sp_name].genes)
        node_species_id[off : off + cnt] = sid
        tr_genes = np.unique(
            np.concatenate([ga_all[sp_col == sp_name], gb_all[sp_col == sp_name]])
        )
        species_gene_pools[sid] = tr_genes if len(tr_genes) > 0 else np.arange(off, off + cnt, dtype=np.int32)

    # Exclude any pair ever positive in train from the negative partner graph
    pos_mask = y_all == 1
    pos_lo = np.minimum(ga_all[pos_mask], gb_all[pos_mask]).astype(np.int64)
    pos_hi = np.maximum(ga_all[pos_mask], gb_all[pos_mask]).astype(np.int64)
    pos_keys = np.unique(pos_lo * np.int64(n_nodes) + pos_hi)

    neg_mask = y_all == 0
    n_ga = ga_all[neg_mask]
    n_gb = gb_all[neg_mask]
    n_lo = np.minimum(n_ga, n_gb).astype(np.int64)
    n_hi = np.maximum(n_ga, n_gb).astype(np.int64)
    n_keys = np.unique(n_lo * np.int64(n_nodes) + n_hi)
    if len(pos_keys) > 0 and len(n_keys) > 0:
        idx_p = np.searchsorted(pos_keys, n_keys)
        idx_p_safe = np.minimum(idx_p, len(pos_keys) - 1)
        pure_neg = pos_keys[idx_p_safe] != n_keys
        n_keys = n_keys[pure_neg]

    u_neg = (n_keys // np.int64(n_nodes)).astype(np.int32)
    v_neg = (n_keys % np.int64(n_nodes)).astype(np.int32)
    src_edges = np.concatenate([u_neg, v_neg])
    dst_edges = np.concatenate([v_neg, u_neg])
    order = np.argsort(src_edges, kind="mergesort")
    src_sorted = src_edges[order]
    neg_neighbors = dst_edges[order]
    neg_counts = np.bincount(src_sorted, minlength=n_nodes).astype(np.int64)
    neg_offsets = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(neg_counts, out=neg_offsets[1:])

    # Build screen-stratified training pool (positives + anchor-matched & screen negatives)
    selected_chunks: list[np.ndarray] = []
    df_idx = df_train.select(["species", "source", "context"]).with_row_index("ridx")
    for _, grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        ridx = grp["ridx"].to_numpy()
        ys = y_all[ridx]
        pos_r = ridx[ys == 1]
        neg_r = ridx[ys == 0]
        if len(pos_r) > 60_000:
            pos_r = rng.choice(pos_r, size=60_000, replace=False)

        # Anchor-matched negatives from the same screen + random screen negatives
        n_neg_keep = min(len(neg_r), max(6 * max(len(pos_r), 1), 3000), 220_000)
        if len(neg_r) > n_neg_keep:
            pos_genes = np.unique(np.concatenate([ga_all[pos_r], gb_all[pos_r]]))
            if len(pos_genes) > 0:
                in_anc = np.isin(ga_all[neg_r], pos_genes) | np.isin(gb_all[neg_r], pos_genes)
                anc_pool = neg_r[in_anc]
                other_pool = neg_r[~in_anc]
                n_anc = min(len(anc_pool), int(0.65 * n_neg_keep))
                n_oth = min(len(other_pool), n_neg_keep - n_anc)
                picks = []
                if n_anc > 0:
                    picks.append(rng.choice(anc_pool, size=n_anc, replace=False))
                if n_oth > 0:
                    picks.append(rng.choice(other_pool, size=n_oth, replace=False))
                rem = n_neg_keep - n_anc - n_oth
                if rem > 0 and len(anc_pool) > n_anc:
                    avail = np.setdiff1d(anc_pool, picks[0], assume_unique=False)
                    if len(avail) > 0:
                        picks.append(rng.choice(avail, size=min(rem, len(avail)), replace=False))
                neg_r = np.concatenate(picks) if picks else rng.choice(neg_r, size=n_neg_keep, replace=False)
            else:
                neg_r = rng.choice(neg_r, size=n_neg_keep, replace=False)

        selected_chunks.append(pos_r)
        selected_chunks.append(neg_r)

    sel = np.sort(np.unique(np.concatenate(selected_chunks)))
    pool_ga = ga_all[sel]
    pool_gb = gb_all[sel]
    pool_la = la_all[sel]
    pool_lb = lb_all[sel]
    pool_y = y_all[sel].astype(np.float32)
    pool_epi_z = epi_z_all[sel]
    pool_sp = sp_col[sel]

    raw_priors = compute_pair_priors_for_arrays(
        pool_sp, pool_la, pool_lb, pool_ga, pool_gb, raw_cache, node_space
    )
    prior_mean = raw_priors.mean(axis=0, keepdims=True).astype(np.float32)
    prior_std = np.maximum(raw_priors.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    pool_priors = np.clip((raw_priors - prior_mean) / prior_std, -8.0, 8.0).astype(np.float32)

    pos_indices_by_sp: list[np.ndarray] = []
    neg_indices_by_sp: list[np.ndarray] = []
    sp_weights: list[float] = []
    for sp_name in node_space.species_list:
        m_sp = pool_sp == sp_name
        p_idx = np.flatnonzero(m_sp & (pool_y > 0.5))
        n_idx = np.flatnonzero(m_sp & (pool_y < 0.5))
        if len(p_idx) == 0 or len(n_idx) == 0:
            continue
        pos_indices_by_sp.append(p_idx)
        neg_indices_by_sp.append(n_idx)
        if is_cv3:
            w = 1.0 if sp_name in HEADLINE_SPECIES else 0.25
        else:
            w = float(len(p_idx) ** 0.35)
        sp_weights.append(w)

    sp_probs = np.asarray(sp_weights, dtype=np.float64)
    sp_probs /= sp_probs.sum()

    return TrainIndex(
        neg_offsets=neg_offsets,
        neg_counts=neg_counts,
        neg_neighbors=neg_neighbors,
        species_gene_pools=species_gene_pools,
        node_species_id=node_species_id,
        pool_ga=pool_ga,
        pool_gb=pool_gb,
        pool_y=pool_y,
        pool_epi_z=pool_epi_z,
        pool_priors=pool_priors,
        pos_indices_by_sp=pos_indices_by_sp,
        sp_sampling_probs=sp_probs,
        neg_indices_by_sp=neg_indices_by_sp,
        prior_mean=prior_mean,
        prior_std=prior_std,
    )


def sample_tested_neg_partners(
    anchors: np.ndarray,
    train_idx: TrainIndex,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample k tested non-SL partners per anchor from train (fallback: same-species train gene)."""
    b = len(anchors)
    cnts = train_idx.neg_counts[anchors]
    offs = train_idx.neg_offsets[anchors]
    u = rng.random((b, k))
    safe_cnts = np.maximum(cnts, 1)[:, None]
    rel = (u * safe_cnts).astype(np.int64)
    gather_idx = np.minimum(offs[:, None] + rel, max(len(train_idx.neg_neighbors) - 1, 0))

    if len(train_idx.neg_neighbors) > 0:
        out = train_idx.neg_neighbors[gather_idx].copy()
    else:
        out = np.zeros((b, k), dtype=np.int32)

    missing = np.flatnonzero(cnts == 0)
    for row_i in missing:
        sid = int(train_idx.node_species_id[anchors[row_i]])
        gpool = train_idx.species_gene_pools[sid]
        out[row_i] = rng.choice(gpool, size=k, replace=True)
    return out


def semi_hard_triplet_loss(
    za: torch.Tensor,
    zb: torch.Tensor,
    zc_a: torch.Tensor,
    zc_b: torch.Tensor,
    margin: float = 0.30,
) -> torch.Tensor:
    """Symmetric semi-hard Triplet Margin Loss: relu(||z_a - z_b||_2 - ||z_a - z_c||_2 + margin)."""
    d_pos = torch.sqrt(((za - zb).abs() ** 2).sum(dim=-1) + 1e-8)  # (B,)

    diff_a = (za.unsqueeze(1) - zc_a).abs()
    d_neg_a = torch.sqrt((diff_a * diff_a).sum(dim=-1) + 1e-8)     # (B, K)

    diff_b = (zb.unsqueeze(1) - zc_b).abs()
    d_neg_b = torch.sqrt((diff_b * diff_b).sum(dim=-1) + 1e-8)     # (B, K)

    with torch.no_grad():
        dp = d_pos.unsqueeze(1)
        sh_a = (d_neg_a > dp) & (d_neg_a < dp + margin)
        masked_a = torch.where(sh_a, d_neg_a, torch.full_like(d_neg_a, 1e6))
        has_sh_a = sh_a.any(dim=1)
        idx_a = torch.where(has_sh_a, masked_a.argmin(dim=1), d_neg_a.argmin(dim=1))

        sh_b = (d_neg_b > dp) & (d_neg_b < dp + margin)
        masked_b = torch.where(sh_b, d_neg_b, torch.full_like(d_neg_b, 1e6))
        has_sh_b = sh_b.any(dim=1)
        idx_b = torch.where(has_sh_b, masked_b.argmin(dim=1), d_neg_b.argmin(dim=1))

    row_arange = torch.arange(len(d_pos), device=za.device)
    sel_a = d_neg_a[row_arange, idx_a]
    sel_b = d_neg_b[row_arange, idx_b]

    loss_a = F.relu(d_pos - sel_a + margin).mean()
    loss_b = F.relu(d_pos - sel_b + margin).mean()
    return 0.5 * (loss_a + loss_b)


# ---------------------------------------------------------------------------
# Fast Inference & Validation Helpers
# ---------------------------------------------------------------------------


@dataclass
class PreparedEvalSplit:
    df: pl.DataFrame
    ga: np.ndarray
    gb: np.ndarray
    priors_scaled: np.ndarray


def prepare_eval_split(
    df: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    node_space: TrackNodeSpace,
    prior_mean: np.ndarray,
    prior_std: np.ndarray,
) -> PreparedEvalSplit:
    ga, gb, la, lb = map_df_genes(df, raw_cache, node_space)
    sp_arr = df["species"].to_numpy()
    raw_p = compute_pair_priors_for_arrays(sp_arr, la, lb, ga, gb, raw_cache, node_space)
    scaled_p = np.clip((raw_p - prior_mean) / prior_std, -8.0, 8.0).astype(np.float32)
    return PreparedEvalSplit(df=df, ga=ga, gb=gb, priors_scaled=scaled_p)


@torch.no_grad()
def predict_split(
    model: MiT4SLNet,
    x_node_tensor: torch.Tensor,
    ga: np.ndarray,
    gb: np.ndarray,
    priors_scaled: np.ndarray,
    batch_size: int = 65_536,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    z_all = model.encode_nodes(x_node_tensor)
    n = len(ga)
    logits = np.empty(n, dtype=np.float32)
    epis = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        za = z_all[ga[s:e]]
        zb = z_all[gb[s:e]]
        pr = torch.from_numpy(priors_scaled[s:e])
        lg, ep = model.score_from_embeddings(za, zb, pr)
        logits[s:e] = lg.numpy()
        epis[s:e] = ep.numpy()
    return logits, epis


def quick_eval_df(df: pl.DataFrame, pred: np.ndarray, headline_only: bool) -> dict[str, float]:
    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    by_species: dict[str, list[dict[str, float]]] = {}
    for (sp_name, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(y_all[idx], pred[idx], epi_all[idx], fa_all[idx], fb_all[idx], para_all[idx])
        if res is not None:
            by_species.setdefault(sp_name, []).append(res)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    sp_sum: dict[str, dict[str, float]] = {}
    for sp_name, s_list in by_species.items():
        sp_sum[sp_name] = {m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics}

    target_sp = [s for s in HEADLINE_SPECIES if s in sp_sum] if headline_only else sorted(sp_sum.keys())
    return {
        m: float(np.nanmean([sp_sum[s][m] for s in target_sp])) if target_sp else float("nan")
        for m in metrics
    }


def verify_exact_symmetry(
    model: MiT4SLNet,
    x_node_tensor: torch.Tensor,
    prep: PreparedEvalSplit,
    alpha: float,
    n_check: int = 2048,
) -> float:
    m = min(n_check, len(prep.ga))
    lg_ab, ep_ab = predict_split(model, x_node_tensor, prep.ga[:m], prep.gb[:m], prep.priors_scaled[:m])
    lg_ba, ep_ba = predict_split(model, x_node_tensor, prep.gb[:m], prep.ga[:m], prep.priors_scaled[:m])
    s_ab = lg_ab + alpha * ep_ab
    s_ba = lg_ba + alpha * ep_ba
    max_diff = float(np.max(np.abs(s_ab - s_ba))) if m > 0 else 0.0
    if max_diff > 1e-6:
        raise AssertionError(f"Symmetry violation detected: max|score(A,B)-score(B,A)| = {max_diff}")
    return max_diff


# ---------------------------------------------------------------------------
# End-to-End Track Trainer
# ---------------------------------------------------------------------------


def split_xspecies_train_val(df_xs_train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Hold out a strict family-disjoint non-human CV3 validation split from xspecies_train."""
    fam_counts = (
        pl.concat(
            [
                df_xs_train.select(["species", pl.col("fam_a").alias("fam"), pl.col("gene_a").alias("g")]),
                df_xs_train.select(["species", pl.col("fam_b").alias("fam"), pl.col("gene_b").alias("g")]),
            ]
        )
        .unique()
        .group_by(["species", "fam"])
        .len()
    )
    giant = {
        (r["species"], r["fam"])
        for r in fam_counts.filter(pl.col("len") > 100).iter_rows(named=True)
    }

    uniq_sf = (
        pl.concat(
            [
                df_xs_train.select(["species", pl.col("fam_a").alias("fam")]),
                df_xs_train.select(["species", pl.col("fam_b").alias("fam")]),
            ]
        )
        .unique()
    )
    is_val_map: dict[tuple[str, str], bool] = {}
    for sp_name, fam in zip(uniq_sf["species"].to_list(), uniq_sf["fam"].to_list()):
        if (sp_name, fam) in giant:
            is_val_map[(sp_name, fam)] = False
        else:
            digest = hashlib.blake2b(f"slb1|xsval|{sp_name}|{fam}".encode(), digest_size=8).hexdigest()
            b = int(digest, 16) % 100
            is_val_map[(sp_name, fam)] = 55 <= b < 75

    sp_l = df_xs_train["species"].to_list()
    fa_l = df_xs_train["fam_a"].to_list()
    fb_l = df_xs_train["fam_b"].to_list()
    va = np.fromiter((is_val_map[(s, f)] for s, f in zip(sp_l, fa_l)), dtype=bool, count=len(sp_l))
    vb = np.fromiter((is_val_map[(s, f)] for s, f in zip(sp_l, fb_l)), dtype=bool, count=len(sp_l))

    sub_tr = df_xs_train.filter(pl.Series(~va & ~vb))
    sub_va = df_xs_train.filter(pl.Series(va & vb))
    return sub_tr, sub_va


def train_and_evaluate_track(
    track_name: str,
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    df_test: pl.DataFrame,
    raw_cache: dict[str, SpeciesRawBio],
    n_epochs: int = 10,
    steps_per_epoch: int = 55,
    batch_pos: int = 512,
    batch_neg: int = 1536,
    triplet_k: int = 8,
    triplet_margin: float = 0.30,
    seed: int = 42,
    time_budget_sec: float = 85.0,
) -> tuple[dict[str, Any], dict[str, float], float]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    is_cv3 = track_name == "cv3"

    species_list = sorted(
        set(df_train["species"].unique().to_list())
        | set(df_val["species"].unique().to_list())
        | set(df_test["species"].unique().to_list())
    )
    train_genes_by_sp: dict[str, set[str]] = {}
    for sp_name in species_list:
        sub = df_train.filter(pl.col("species") == sp_name)
        if len(sub) > 0:
            train_genes_by_sp[sp_name] = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        else:
            train_genes_by_sp[sp_name] = set()

    node_space = build_track_node_space(raw_cache, species_list, train_genes_by_sp, seed=seed)
    train_idx = build_train_index(df_train, raw_cache, node_space, is_cv3=is_cv3, seed=seed)

    prep_val = prepare_eval_split(df_val, raw_cache, node_space, train_idx.prior_mean, train_idx.prior_std)
    prep_test = prepare_eval_split(df_test, raw_cache, node_space, train_idx.prior_mean, train_idx.prior_std)

    x_node_tensor = torch.from_numpy(node_space.x_node_scaled)
    model = MiT4SLNet(
        node_in_dim=node_space.x_node_scaled.shape[1],
        hidden_dim=192,
        emb_dim=128,
        prior_dim=PRIOR_DIM,
        dropout=0.15,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs * steps_per_epoch, eta_min=1.5e-4
    )

    n_sp_groups = len(train_idx.pos_indices_by_sp)
    top_ckpts: list[tuple[float, np.ndarray, np.ndarray, dict[str, torch.Tensor]]] = []

    print(
        f"[{track_name}] Setup done in {time.perf_counter() - t0:.1f}s | "
        f"nodes={len(node_space.x_node_scaled):,} | pool_pairs={len(train_idx.pool_y):,} | "
        f"val={len(df_val):,} | test={len(df_test):,}",
        flush=True,
    )

    for epoch in range(1, n_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sum_trip = 0.0
        sum_bce = 0.0
        sum_hub = 0.0

        pos_counts = rng.multinomial(batch_pos, train_idx.sp_sampling_probs, size=steps_per_epoch)
        neg_counts = rng.multinomial(batch_neg, train_idx.sp_sampling_probs, size=steps_per_epoch)

        for step in range(steps_per_epoch):
            p_parts = []
            n_parts = []
            for g_i in range(n_sp_groups):
                cp = int(pos_counts[step, g_i])
                cn = int(neg_counts[step, g_i])
                if cp > 0:
                    src_p = train_idx.pos_indices_by_sp[g_i]
                    p_parts.append(src_p[rng.integers(0, len(src_p), size=cp)])
                if cn > 0:
                    src_n = train_idx.neg_indices_by_sp[g_i]
                    n_parts.append(src_n[rng.integers(0, len(src_n), size=cn)])

            b_pos_idx = np.concatenate(p_parts)
            b_neg_idx = np.concatenate(n_parts)
            b_all_idx = np.concatenate([b_pos_idx, b_neg_idx])

            pos_ga = train_idx.pool_ga[b_pos_idx]
            pos_gb = train_idx.pool_gb[b_pos_idx]
            cand_ca = sample_tested_neg_partners(pos_ga, train_idx, triplet_k, rng)
            cand_cb = sample_tested_neg_partners(pos_gb, train_idx, triplet_k, rng)

            all_ga = train_idx.pool_ga[b_all_idx]
            all_gb = train_idx.pool_gb[b_all_idx]

            # Encode only the unique genes touched in this step
            flat_genes = np.concatenate([all_ga, all_gb, cand_ca.ravel(), cand_cb.ravel()])
            uniq_genes, inv = np.unique(flat_genes, return_inverse=True)

            z_uniq = model.encode_nodes(x_node_tensor[uniq_genes])

            n_all = len(b_all_idx)
            n_pos = len(b_pos_idx)
            o1 = n_all
            o2 = 2 * n_all
            o3 = o2 + n_pos * triplet_k

            inv_ga = inv[:o1]
            inv_gb = inv[o1:o2]
            inv_ca = inv[o2:o3].reshape(n_pos, triplet_k)
            inv_cb = inv[o3:].reshape(n_pos, triplet_k)

            za_all = z_uniq[inv_ga]
            zb_all = z_uniq[inv_gb]
            za_pos = za_all[:n_pos]
            zb_pos = zb_all[:n_pos]
            zc_a = z_uniq[inv_ca]
            zc_b = z_uniq[inv_cb]

            l_trip = semi_hard_triplet_loss(za_pos, zb_pos, zc_a, zc_b, margin=triplet_margin)

            pr_t = torch.from_numpy(train_idx.pool_priors[b_all_idx])
            y_t = torch.from_numpy(train_idx.pool_y[b_all_idx])
            epi_t = torch.from_numpy(train_idx.pool_epi_z[b_all_idx])

            logit, epi_hat = model.score_from_embeddings(za_all, zb_all, pr_t)
            l_bce = F.binary_cross_entropy_with_logits(logit, y_t)
            l_hub = F.huber_loss(epi_hat, epi_t, delta=1.0)
            loss = l_trip + l_bce + 0.3 * l_hub

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch} step {step}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            sum_trip += float(l_trip.item())
            sum_bce += float(l_bce.item())
            sum_hub += float(l_hub.item())

        val_lg, val_ep = predict_split(
            model, x_node_tensor, prep_val.ga, prep_val.gb, prep_val.priors_scaled
        )
        val_m = quick_eval_df(df_val, val_lg + 0.10 * val_ep, headline_only=is_cv3)
        sel_score = (
            0.55 * val_m["auroc"]
            + 0.25 * val_m["mf_auroc"]
            + 0.10 * (val_m["nonpara_auroc"] if np.isfinite(val_m["nonpara_auroc"]) else val_m["auroc"])
            + 0.10 * val_m["spearman"]
        )
        state_copy = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        top_ckpts.append((sel_score, val_lg, val_ep, state_copy))
        top_ckpts.sort(key=lambda t: t[0], reverse=True)
        top_ckpts = top_ckpts[:3]

        print(
            f"[{track_name}] Ep {epoch:02d}/{n_epochs:02d} ({time.perf_counter() - ep_t0:.1f}s) | "
            f"trip={sum_trip / steps_per_epoch:.4f} bce={sum_bce / steps_per_epoch:.4f} "
            f"hub={sum_hub / steps_per_epoch:.4f} | "
            f"val AUROC={val_m['auroc']:.4f} MF={val_m['mf_auroc']:.4f} "
            f"NP={val_m['nonpara_auroc']:.4f} rho={val_m['spearman']:.4f}",
            flush=True,
        )

        if (time.perf_counter() - t0) > time_budget_sec and epoch >= 5:
            print(f"[{track_name}] Reached time budget ({time_budget_sec:.0f}s) at epoch {epoch}.", flush=True)
            break

    # Average top-3 validation checkpoints and select continuous epistasis blend weight on val
    ens_val_lg = np.mean([c[1] for c in top_ckpts], axis=0)
    ens_val_ep = np.mean([c[2] for c in top_ckpts], axis=0)

    best_alpha = 0.10
    best_obj = -1e9
    best_val_metrics: dict[str, float] = {}
    for alpha in (0.0, 0.05, 0.10, 0.15, 0.20):
        vm = quick_eval_df(df_val, ens_val_lg + alpha * ens_val_ep, headline_only=is_cv3)
        obj = (
            0.55 * vm["auroc"]
            + 0.25 * vm["mf_auroc"]
            + 0.10 * (vm["nonpara_auroc"] if np.isfinite(vm["nonpara_auroc"]) else vm["auroc"])
            + 0.10 * vm["spearman"]
        )
        if obj > best_obj:
            best_obj = obj
            best_alpha = alpha
            best_val_metrics = vm

    if is_cv3:
        val_pred_arr = (ens_val_lg + best_alpha * ens_val_ep).astype(np.float64)
        assert np.all(np.isfinite(val_pred_arr)), "NaN/Inf in CV3 val predictions!"
        val_full = evaluate(
            pl.DataFrame({"row_id": df_val["row_id"], "pred": val_pred_arr}),
            split="val",
            boot=0,
        )
        best_val_metrics = val_full["headline"]

    # Predict on test using top-3 validation checkpoints and verify exact symmetry
    test_lgs = []
    test_eps = []
    max_sym_diff = 0.0
    for rank_i, (_, _, _, sd) in enumerate(top_ckpts):
        model.load_state_dict(sd)
        if rank_i == 0:
            max_sym_diff = verify_exact_symmetry(model, x_node_tensor, prep_test, best_alpha)
        tlg, tep = predict_split(
            model, x_node_tensor, prep_test.ga, prep_test.gb, prep_test.priors_scaled
        )
        test_lgs.append(tlg)
        test_eps.append(tep)

    test_pred_arr = (np.mean(test_lgs, axis=0) + best_alpha * np.mean(test_eps, axis=0)).astype(np.float64)
    if not np.all(np.isfinite(test_pred_arr)):
        raise RuntimeError(f"Non-finite test predictions in track {track_name}!")

    test_split_name = "test" if is_cv3 else "xspecies_test"
    test_preds_df = pl.DataFrame({"row_id": df_test["row_id"], "pred": test_pred_arr})
    test_res = evaluate(test_preds_df, split=test_split_name, boot=100, seed=seed)

    # Verify zero NaNs in headline & per-species summary metrics
    for k, v in test_res["headline"].items():
        if isinstance(v, list):
            assert all(np.isfinite(x) for x in v), f"Non-finite CI in {track_name} headline.{k}"
        else:
            assert np.isfinite(v), f"Non-finite metric in {track_name} headline.{k}: {v}"
    for sp_name, sp_dict in test_res["species"].items():
        for k, v in sp_dict.items():
            assert np.isfinite(v), f"Non-finite metric in {track_name} species.{sp_name}.{k}: {v}"

    elapsed = time.perf_counter() - t0
    print(
        f"[{track_name}] Done in {elapsed:.1f}s (alpha={best_alpha:.2f}, sym_diff={max_sym_diff:.2e}) | "
        f"Test AUROC={test_res['headline']['auroc']:.4f} MF={test_res['headline']['mf_auroc']:.4f} "
        f"NP={test_res['headline']['nonpara_auroc']:.4f} AUPRC={test_res['headline']['auprc']:.4f} "
        f"Lift@1%={test_res['headline']['lift_1pct']:.2f}x rho={test_res['headline']['spearman']:.4f}",
        flush=True,
    )
    return test_res, best_val_metrics, elapsed


def main() -> None:
    t_start = time.perf_counter()
    print("=== MiT4SL (bioRxiv Apr 2025) on SLB 1 ===", flush=True)

    df_train = load_split("train")
    df_val = load_split("val")
    df_test = load_split("test")
    df_xs_train = load_split("xspecies_train")
    df_xs_test = load_split("xspecies_test")

    all_dfs = (df_train, df_val, df_test, df_xs_train, df_xs_test)
    all_species = sorted(set().union(*(set(d["species"].unique().to_list()) for d in all_dfs)))

    extra_genes_by_sp: dict[str, set[str]] = {sp_name: set() for sp_name in all_species}
    for d in all_dfs:
        for sp_name in d["species"].unique().to_list():
            sub = d.filter(pl.col("species") == sp_name)
            extra_genes_by_sp[sp_name].update(sub["gene_a"].to_list())
            extra_genes_by_sp[sp_name].update(sub["gene_b"].to_list())

    raw_cache: dict[str, SpeciesRawBio] = {}
    for sp_name in all_species:
        t_sp = time.perf_counter()
        raw_cache[sp_name] = load_species_raw_bio(sp_name, extra_genes_by_sp[sp_name])
        print(
            f"[bio] Loaded {sp_name}: {len(raw_cache[sp_name].genes):,} genes "
            f"({time.perf_counter() - t_sp:.1f}s)",
            flush=True,
        )

    # 1. Strict CV3 Track
    cv3_res, cv3_val, cv3_sec = train_and_evaluate_track(
        track_name="cv3",
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        raw_cache=raw_cache,
        n_epochs=10,
        steps_per_epoch=55,
        seed=42,
        time_budget_sec=95.0,
    )
    cv3_res["val_headline"] = cv3_val
    cv3_notes = (
        f"SLB 1 strict-CV3 MiT4SL: 64d shared-basis ESM2-3B SVD + 48d GO SVD + 32d Domain SVD + "
        f"1-hop PPI/STRING sparse neighbor context -> 2-layer LN+GELU ResMLP (128d L2 metric) + "
        f"semi-hard triplet loss + symmetric interaction head with pair priors "
        f"(val AUROC={cv3_val['auroc']:.4f}, runtime={cv3_sec:.1f}s)."
    )
    cv3_path = save_result(
        "mit4sl",
        cv3_res,
        family="Multi-Omics Triplet Metric",
        year="2025",
        paper="MiT4SL (bioRxiv Apr 2025)",
        notes=cv3_notes,
        track="cv3",
    )

    # 2. Zero-Shot Cross-Species Track (strictly non-human train -> human CV3 test)
    df_xs_subtr, df_xs_subval = split_xspecies_train_val(df_xs_train)
    xs_res, xs_val, xs_sec = train_and_evaluate_track(
        track_name="xspecies",
        df_train=df_xs_subtr,
        df_val=df_xs_subval,
        df_test=df_xs_test,
        raw_cache=raw_cache,
        n_epochs=10,
        steps_per_epoch=55,
        seed=42,
        time_budget_sec=95.0,
    )
    xs_res["val_nonhuman_headline"] = xs_val
    xs_notes = (
        f"SLB 1 zero-shot cross-species MiT4SL: trained strictly on non-human screens with "
        f"shared-basis 64d ESM2-3B SVD + pan-species GO/Domain SVD + 1-hop PPI/STRING context + "
        f"semi-hard triplet metric + symmetric pair priors "
        f"(non-human CV3 val AUROC={xs_val['auroc']:.4f}, runtime={xs_sec:.1f}s)."
    )
    xs_path = save_result(
        "mit4sl",
        xs_res,
        family="Multi-Omics Triplet Metric",
        year="2025",
        paper="MiT4SL (bioRxiv Apr 2025)",
        notes=xs_notes,
        track="xspecies",
    )

    # Final JSON integrity check on disk
    for p in (cv3_path, xs_path):
        assert p.exists(), f"Missing output result file: {p}"
        payload = json.loads(p.read_text())
        assert np.isfinite(payload["headline"]["auroc"]), f"Invalid headline AUROC in {p}"

    total_sec = time.perf_counter() - t_start
    print(f"\n=== Completed SLB 1 MiT4SL in {total_sec:.1f}s ===", flush=True)
    print(f"Saved: {cv3_path}", flush=True)
    print(f"Saved: {xs_path}", flush=True)


if __name__ == "__main__":
    main()
