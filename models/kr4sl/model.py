"""KR4SL heterogeneous biological knowledge graph builder and multi-relation GNN.

Faithful pure-PyTorch implementation of KR4SL (Jiang et al., Bioinformatics 2023):
  - Strictly SL-free biological knowledge graph per species with 4 direct gene-gene
    relations (PPI, safe STRING, Ensembl paralogy, DIAMOND homology), 4 heterogeneous
    bipartite gene<->entity relations (protein complexes, Reactome/KEGG pathways,
    informative GO terms, InterPro domains) with explicit forward & inverse edges,
    and the identity self-loop relation (`idd`).
  - Full-dimensional learned node projections (LayerNorm + Linear over raw ESM-C 6B
    and, on non-universal tracks, GO/Domain/PPI/STRING embeddings) with standardization
    fit strictly on training genes.
  - Multi-hop (L=3) relational attentive message passing (`KR4SLGNNLayer`) with learned
    per-relation embeddings, sigmoid attention gates, heterogeneous functional-entity
    reasoning, and a shared GRU state gate (`nn.GRUCell`) across hops.
  - Strictly symmetric multi-hop path & meta-path pair scorer predicting
    `(sl_logit, neg_epistasis, polarity_logit)`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import ALL_SPECIES
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

DIRECT_REL_NAMES = ("ppi", "string", "paralog", "diamond")
BIPARTITE_REL_NAMES = ("complex", "pathway", "go", "domain")
NUM_DIRECT_RELS = len(DIRECT_REL_NAMES)
NUM_BIPARTITE_RELS = len(BIPARTITE_REL_NAMES)
# 4 direct + 4 bipartite forward + 4 bipartite inverse + 1 identity self-loop (`idd`)
NUM_RELATIONS = NUM_DIRECT_RELS + 2 * NUM_BIPARTITE_RELS + 1
IDD_REL_IDX = NUM_RELATIONS - 1

DEGREE_DIM = NUM_DIRECT_RELS + NUM_BIPARTITE_RELS
NUM_PAIR_FEATURES = 19

FUNC_LOCAL_VIEWS = ("go_svd", "domain_svd")
TOPO_LOCAL_VIEWS = ("ppi_emb", "ppi_spec", "string_emb", "string_spec")
ALL_EMBEDDING_VIEWS = ("esmc_6b", *FUNC_LOCAL_VIEWS, *TOPO_LOCAL_VIEWS)


def _row_norms(mat: np.ndarray) -> np.ndarray:
    return np.linalg.norm(mat, axis=1)


def _build_gene_adj(
    n: int,
    g2i: dict[str, int],
    edges: dict[tuple[str, str], float],
) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray]:
    """Return `(raw_csr, sym_norm_csr, row_l2_csr, binary_degree)` for undirected gene edges."""
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (a, b), w in edges.items():
        ia = g2i.get(a)
        ib = g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            fw = float(w)
            rows.extend((ia, ib))
            cols.extend((ib, ia))
            vals.extend((fw, fw))
    if not rows:
        empty = sp_mat.csr_matrix((n, n), dtype=np.float32)
        return empty, empty, empty, np.zeros(n, dtype=np.float32)

    raw = sp_mat.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(n, n),
        dtype=np.float32,
    )
    raw.sum_duplicates()
    deg_w = np.asarray(raw.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg_w > 0.0, 1.0 / np.sqrt(np.maximum(deg_w, 1e-8)), 0.0).astype(np.float32)
    d_inv = sp_mat.diags(inv_sqrt)
    sym_norm = (d_inv @ raw @ d_inv).tocsr().astype(np.float32)

    sq_sum = np.asarray(raw.power(2).sum(axis=1)).ravel().astype(np.float32)
    inv_l2 = np.where(sq_sum > 0.0, 1.0 / np.sqrt(np.maximum(sq_sum, 1e-8)), 0.0).astype(np.float32)
    row_l2 = (sp_mat.diags(inv_l2) @ raw).tocsr().astype(np.float32)

    bin_deg = np.asarray((raw > 0).sum(axis=1)).ravel().astype(np.float32)
    return raw, sym_norm, row_l2, bin_deg


def _build_term_ic(
    genes: list[str],
    gsets: dict[str, set[str]],
) -> tuple[sp_mat.csr_matrix, np.ndarray]:
    """Return `(ic_weighted_gene_term_csr, per_gene_ic_sum)`."""
    n = len(genes)
    t2i: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for gi, g in enumerate(genes):
        for term in gsets.get(g, ()):
            ti = t2i.get(term)
            if ti is None:
                ti = len(t2i)
                t2i[term] = ti
            rows.append(gi)
            cols.append(ti)
    if not rows:
        return sp_mat.csr_matrix((n, 0), dtype=np.float32), np.zeros(n, dtype=np.float32)

    inc = sp_mat.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n, len(t2i)),
        dtype=np.float32,
    )
    term_counts = np.asarray(inc.sum(axis=0)).ravel().astype(np.float32)
    ic = -np.log((term_counts + 1.0) / (n + 1.0)).astype(np.float32)
    w_ic = inc.multiply(ic).tocsr().astype(np.float32)
    row_sum = np.asarray(w_ic.sum(axis=1)).ravel().astype(np.float32)
    return w_ic, row_sum


def _build_bipartite_op(
    w_ic: sp_mat.csr_matrix,
    *,
    min_term_size: int = 2,
    max_term_size: int = 150,
) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray]:
    """Build spectrally bounded bipartite propagation and row-L2 matrices over informative terms.

    Filtering out singleton and overly generic root terms matches KR4SL's ontology pruning
    and keeps singular values of `B_sym = D_g^{-1/2} W D_t^{-1/2}` bounded in `[0, 1]`.
    """
    n = w_ic.shape[0]
    if w_ic.nnz == 0 or w_ic.shape[1] == 0:
        empty = sp_mat.csr_matrix((n, 0), dtype=np.float32)
        return empty, empty, np.zeros(n, dtype=np.float32)

    term_sz = np.asarray((w_ic > 0).sum(axis=0)).ravel()
    keep = (term_sz >= min_term_size) & (term_sz <= max_term_size)
    if not keep.any():
        empty = sp_mat.csr_matrix((n, 0), dtype=np.float32)
        return empty, empty, np.zeros(n, dtype=np.float32)

    wk = w_ic[:, keep].tocsr().astype(np.float32)
    dg = np.asarray(wk.sum(axis=1)).ravel().astype(np.float32)
    dt = np.asarray(wk.sum(axis=0)).ravel().astype(np.float32)
    inv_dg = np.where(dg > 0.0, 1.0 / np.sqrt(np.maximum(dg, 1e-8)), 0.0).astype(np.float32)
    inv_dt = np.where(dt > 0.0, 1.0 / np.sqrt(np.maximum(dt, 1e-8)), 0.0).astype(np.float32)
    b_sym = (sp_mat.diags(inv_dg) @ wk @ sp_mat.diags(inv_dt)).tocsr().astype(np.float32)

    sq_sum = np.asarray(wk.power(2).sum(axis=1)).ravel().astype(np.float32)
    inv_l2 = np.where(sq_sum > 0.0, 1.0 / np.sqrt(np.maximum(sq_sum, 1e-8)), 0.0).astype(np.float32)
    row_l2 = (sp_mat.diags(inv_l2) @ wk).tocsr().astype(np.float32)
    bin_deg = np.asarray((wk > 0).sum(axis=1)).ravel().astype(np.float32)
    return b_sym, row_l2, bin_deg


def _merge_prefixed_sets(
    first: dict[str, set[str]],
    prefix_a: str,
    second: dict[str, set[str]],
    prefix_b: str,
) -> dict[str, set[str]]:
    merged: dict[str, set[str]] = {}
    for g, terms in first.items():
        if terms:
            merged[g] = {f"{prefix_a}:{t}" for t in terms}
    for g, terms in second.items():
        if terms:
            dst = merged.setdefault(g, set())
            for t in terms:
                dst.add(f"{prefix_b}:{t}")
    return merged


def _csr_to_torch_coo(mat: sp_mat.csr_matrix, device: torch.device) -> torch.Tensor | None:
    if mat.nnz == 0 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return None
    coo = mat.tocoo()
    indices = np.vstack((coo.row.astype(np.int64), coo.col.astype(np.int64)))
    idx_t = torch.from_numpy(indices).to(device=device, dtype=torch.long)
    val_t = torch.from_numpy(coo.data.astype(np.float32, copy=False)).to(device=device)
    return torch.sparse_coo_tensor(
        idx_t,
        val_t,
        size=mat.shape,
        device=device,
        check_invariants=False,
    ).coalesce()


def _csr_lookup(mat: sp_mat.csr_matrix, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    if mat.nnz == 0 or len(ia) == 0:
        return np.zeros(len(ia), dtype=np.float32)
    return np.asarray(mat[ia, ib]).ravel().astype(np.float32)


def _sparse_row_dot(
    m1: sp_mat.csr_matrix,
    m2: sp_mat.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
) -> np.ndarray:
    if m1.nnz == 0 or m2.nnz == 0 or len(ia) == 0:
        return np.zeros(len(ia), dtype=np.float32)
    return np.asarray(m1[ia].multiply(m2[ib]).sum(axis=1)).ravel().astype(np.float32)


def _ic_jaccard(
    w_ic: sp_mat.csr_matrix,
    row_sum: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
) -> np.ndarray:
    if w_ic.nnz == 0 or len(ia) == 0:
        return np.zeros(len(ia), dtype=np.float32)
    inter = np.asarray(w_ic[ia].minimum(w_ic[ib]).sum(axis=1)).ravel().astype(np.float32)
    denom = np.maximum(row_sum[ia] + row_sum[ib] - inter, 1e-6)
    return (inter / denom).astype(np.float32)


@dataclass
class SpeciesKG:
    """Clean SL-free biological knowledge graph and raw node features for one species."""

    species: str
    genes: list[str]
    g2i: dict[str, int]
    esmc: np.ndarray
    has_esmc: np.ndarray
    func_local: np.ndarray
    has_func_local: np.ndarray
    topo_local: np.ndarray
    has_topo_local: np.ndarray
    deg_profile: np.ndarray
    total_log_deg: np.ndarray
    # Direct gene-gene sparse matrices (ppi, string, paralog, diamond)
    gene_raw: tuple[sp_mat.csr_matrix, ...]
    gene_sym: tuple[sp_mat.csr_matrix, ...]
    u_ppi: sp_mat.csr_matrix
    u_str: sp_mat.csr_matrix
    u_hom: sp_mat.csr_matrix
    # Heterogeneous bipartite normalized operators (complex, pathway, go, domain)
    bip_sym: tuple[sp_mat.csr_matrix, ...]
    # Heterogeneous meta-path projections (entity <-> PPI)
    u_cpx_row: sp_mat.csr_matrix
    cpx_via_ppi: sp_mat.csr_matrix
    u_path_row: sp_mat.csr_matrix
    path_via_ppi: sp_mat.csr_matrix
    # IC-weighted term matrices for exact pairwise functional similarity
    w_go_prop: tuple[sp_mat.csr_matrix, np.ndarray]
    w_go_direct: tuple[sp_mat.csr_matrix, np.ndarray]
    w_cpx: tuple[sp_mat.csr_matrix, np.ndarray]
    w_path: tuple[sp_mat.csr_matrix, np.ndarray]
    w_ipr: tuple[sp_mat.csr_matrix, np.ndarray]


class KR4SLGraphStore:
    """Multi-species SL-free biological KG store built strictly from clean biological evidence."""

    def __init__(self, species: Iterable[str] | None = None) -> None:
        self.sp: dict[str, SpeciesKG] = {}
        self.esmc_dim = 0
        self.func_dim = 0
        self.topo_dim = 0

        target_species = tuple(species) if species is not None else ALL_SPECIES
        for sp in target_species:
            genes, embs = load_gene_embeddings(sp, ALL_EMBEDDING_VIEWS)
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}

            esmc = embs.get("esmc_6b")
            if esmc is None:
                esmc = np.zeros((n, max(self.esmc_dim, 1)), dtype=np.float32)
            else:
                esmc = np.nan_to_num(esmc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
                self.esmc_dim = max(self.esmc_dim, esmc.shape[1])
            has_esmc = _row_norms(esmc) > 1e-6

            func_parts = [embs[v] for v in FUNC_LOCAL_VIEWS if v in embs]
            if func_parts:
                func_local = np.hstack(func_parts).astype(np.float32, copy=False)
                func_local = np.nan_to_num(func_local, nan=0.0, posinf=0.0, neginf=0.0)
                self.func_dim = max(self.func_dim, func_local.shape[1])
            else:
                func_local = np.zeros((n, max(self.func_dim, 1)), dtype=np.float32)
            has_func = _row_norms(func_local) > 1e-6

            topo_parts = [embs[v] for v in TOPO_LOCAL_VIEWS if v in embs]
            if topo_parts:
                topo_local = np.hstack(topo_parts).astype(np.float32, copy=False)
                topo_local = np.nan_to_num(topo_local, nan=0.0, posinf=0.0, neginf=0.0)
                self.topo_dim = max(self.topo_dim, topo_local.shape[1])
            else:
                topo_local = np.zeros((n, max(self.topo_dim, 1)), dtype=np.float32)
            has_topo = _row_norms(topo_local) > 1e-6

            ppi_edges = load_pair_edges(sp, "ppi")
            str_edges = load_pair_edges(sp, "string")
            par_edges = load_pair_edges(sp, "paralog")
            dia_edges = load_pair_edges(sp, "diamond")

            raw_ppi, sym_ppi, u_ppi, deg_ppi = _build_gene_adj(n, g2i, ppi_edges)
            raw_str, sym_str, u_str, deg_str = _build_gene_adj(n, g2i, str_edges)
            raw_par, sym_par, _, deg_par = _build_gene_adj(n, g2i, par_edges)
            raw_dia, sym_dia, _, deg_dia = _build_gene_adj(n, g2i, dia_edges)

            hom_edges = dict(dia_edges)
            for k, v in par_edges.items():
                hom_edges[k] = max(hom_edges.get(k, 0.0), v)
            _, _, u_hom, _ = _build_gene_adj(n, g2i, hom_edges)

            # Union Reactome and KEGG under distinct prefixes so prokaryotes (KEGG) and
            # eukaryotes (Reactome + KEGG) share a unified pathway relation.
            go_prop_sets = load_gene_sets(sp, "go_prop")
            go_direct_sets = load_gene_sets(sp, "go")
            cpx_sets = load_gene_sets(sp, "complexes")
            path_sets = _merge_prefixed_sets(
                load_gene_sets(sp, "reactome"),
                "rea",
                load_gene_sets(sp, "kegg"),
                "kegg",
            )
            ipr_sets = load_gene_sets(sp, "interpro")

            w_go_prop, rs_go_prop = _build_term_ic(genes, go_prop_sets)
            w_go_direct, rs_go_direct = _build_term_ic(genes, go_direct_sets)
            w_cpx, rs_cpx = _build_term_ic(genes, cpx_sets)
            w_path, rs_path = _build_term_ic(genes, path_sets)
            w_ipr, rs_ipr = _build_term_ic(genes, ipr_sets)

            b_cpx, u_cpx_row, deg_cpx = _build_bipartite_op(w_cpx, min_term_size=2, max_term_size=150)
            b_path, u_path_row, deg_path = _build_bipartite_op(w_path, min_term_size=2, max_term_size=200)
            b_go, _, deg_go = _build_bipartite_op(w_go_prop, min_term_size=2, max_term_size=150)
            b_ipr, _, deg_ipr = _build_bipartite_op(w_ipr, min_term_size=2, max_term_size=300)

            cpx_via_ppi = (
                (sym_ppi @ u_cpx_row).tocsr().astype(np.float32)
                if (sym_ppi.nnz and u_cpx_row.nnz)
                else sp_mat.csr_matrix(u_cpx_row.shape, dtype=np.float32)
            )
            path_via_ppi = (
                (sym_ppi @ u_path_row).tocsr().astype(np.float32)
                if (sym_ppi.nnz and u_path_row.nnz)
                else sp_mat.csr_matrix(u_path_row.shape, dtype=np.float32)
            )

            raw_degs = np.column_stack(
                [deg_ppi, deg_str, deg_par, deg_dia, deg_cpx, deg_path, deg_go, deg_ipr]
            ).astype(np.float32)
            deg_profile = np.log1p(raw_degs).astype(np.float32)
            total_log_deg = np.log1p(raw_degs.sum(axis=1)).astype(np.float32)

            self.sp[sp] = SpeciesKG(
                species=sp,
                genes=genes,
                g2i=g2i,
                esmc=esmc,
                has_esmc=has_esmc,
                func_local=func_local,
                has_func_local=has_func,
                topo_local=topo_local,
                has_topo_local=has_topo,
                deg_profile=deg_profile,
                total_log_deg=total_log_deg,
                gene_raw=(raw_ppi, raw_str, raw_par, raw_dia),
                gene_sym=(sym_ppi, sym_str, sym_par, sym_dia),
                u_ppi=u_ppi,
                u_str=u_str,
                u_hom=u_hom,
                bip_sym=(b_cpx, b_path, b_go, b_ipr),
                u_cpx_row=u_cpx_row,
                cpx_via_ppi=cpx_via_ppi,
                u_path_row=u_path_row,
                path_via_ppi=path_via_ppi,
                w_go_prop=(w_go_prop, rs_go_prop),
                w_go_direct=(w_go_direct, rs_go_direct),
                w_cpx=(w_cpx, rs_cpx),
                w_path=(w_path, rs_path),
                w_ipr=(w_ipr, rs_ipr),
            )

        # Pad any missing view columns to uniform dimensions across loaded species.
        for kg in self.sp.values():
            n = len(kg.genes)
            if kg.esmc.shape[1] < self.esmc_dim:
                pad = np.zeros((n, self.esmc_dim), dtype=np.float32)
                pad[:, : kg.esmc.shape[1]] = kg.esmc
                kg.esmc = pad
            if kg.func_local.shape[1] < self.func_dim:
                pad = np.zeros((n, self.func_dim), dtype=np.float32)
                pad[:, : kg.func_local.shape[1]] = kg.func_local
                kg.func_local = pad
            if kg.topo_local.shape[1] < self.topo_dim:
                pad = np.zeros((n, self.topo_dim), dtype=np.float32)
                pad[:, : kg.topo_local.shape[1]] = kg.topo_local
                kg.topo_local = pad


def _fit_masked_stats(
    blocks: list[np.ndarray],
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not blocks:
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    mat = np.vstack(blocks).astype(np.float64, copy=False)
    mu = mat.mean(axis=0).astype(np.float32)
    sd = np.maximum(mat.std(axis=0), 1e-4).astype(np.float32)
    return mu, sd


def _apply_masked_zscore(
    mat: np.ndarray,
    mask: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float32)
    if mask.any():
        z = (mat[mask] - mu) / sd
        out[mask] = np.clip(z, -6.0, 6.0).astype(np.float32)
    return out


@dataclass
class StandardizedNodeFeatures:
    """Training-fit standardized node features for one species."""

    esmc: np.ndarray
    deg: np.ndarray
    func_local: np.ndarray | None
    topo_local: np.ndarray | None


def fit_node_standardizer(
    store: KR4SLGraphStore,
    tr_df: pl.DataFrame,
    *,
    universal_only: bool,
) -> dict[str, StandardizedNodeFeatures]:
    """Fit node feature standardization strictly on training genes in `tr_df`."""
    train_idx_by_sp: dict[str, np.ndarray] = {}
    for (sp,), grp in tr_df.select(["species", "gene_a", "gene_b"]).group_by(["species"]):
        if sp not in store.sp:
            continue
        kg = store.sp[sp]
        g_set = set(grp["gene_a"].to_list()) | set(grp["gene_b"].to_list())
        idx = np.array([kg.g2i[g] for g in g_set if g in kg.g2i], dtype=np.int64)
        if len(idx) > 0:
            train_idx_by_sp[sp] = idx

    esmc_blocks: list[np.ndarray] = []
    deg_blocks: list[np.ndarray] = []
    func_pool: list[np.ndarray] = []
    topo_pool: list[np.ndarray] = []
    func_by_sp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    topo_by_sp: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for sp, idx in train_idx_by_sp.items():
        kg = store.sp[sp]
        em = kg.has_esmc[idx]
        if em.any():
            esmc_blocks.append(kg.esmc[idx[em]])
        deg_blocks.append(kg.deg_profile[idx])
        if not universal_only:
            fm = kg.has_func_local[idx]
            if fm.any():
                fb = kg.func_local[idx[fm]]
                func_pool.append(fb)
                if len(fb) >= 16:
                    func_by_sp[sp] = _fit_masked_stats([fb], store.func_dim)
            tm = kg.has_topo_local[idx]
            if tm.any():
                tb = kg.topo_local[idx[tm]]
                topo_pool.append(tb)
                if len(tb) >= 16:
                    topo_by_sp[sp] = _fit_masked_stats([tb], store.topo_dim)

    esmc_mu, esmc_sd = _fit_masked_stats(esmc_blocks, store.esmc_dim)
    deg_mu, deg_sd = _fit_masked_stats(deg_blocks, DEGREE_DIM)
    func_global = _fit_masked_stats(func_pool, store.func_dim) if not universal_only else None
    topo_global = _fit_masked_stats(topo_pool, store.topo_dim) if not universal_only else None

    out: dict[str, StandardizedNodeFeatures] = {}
    for sp, kg in store.sp.items():
        esmc_z = _apply_masked_zscore(kg.esmc, kg.has_esmc, esmc_mu, esmc_sd)
        deg_z = np.clip((kg.deg_profile - deg_mu) / deg_sd, -6.0, 6.0).astype(np.float32)
        if universal_only:
            func_z = None
            topo_z = None
        else:
            f_mu, f_sd = func_by_sp.get(sp, func_global)
            t_mu, t_sd = topo_by_sp.get(sp, topo_global)
            func_z = _apply_masked_zscore(kg.func_local, kg.has_func_local, f_mu, f_sd)
            topo_z = _apply_masked_zscore(kg.topo_local, kg.has_topo_local, t_mu, t_sd)
        out[sp] = StandardizedNodeFeatures(
            esmc=esmc_z,
            deg=deg_z,
            func_local=func_z,
            topo_local=topo_z,
        )
    return out


def _compute_unique_pair_features(
    kg: SpeciesKG,
    ia_u: np.ndarray,
    ib_u: np.ndarray,
    chunk_size: int = 65_536,
) -> np.ndarray:
    """Compute strictly symmetric 19d biological KG meta-path features for unique `(ia, ib)` pairs."""
    m = len(ia_u)
    feats = np.zeros((m, NUM_PAIR_FEATURES), dtype=np.float32)
    raw_ppi, raw_str, raw_par, raw_dia = kg.gene_raw
    w_go_prop, rs_go_prop = kg.w_go_prop
    w_go_direct, rs_go_direct = kg.w_go_direct
    w_cpx, rs_cpx = kg.w_cpx
    w_path, rs_path = kg.w_path
    w_ipr, rs_ipr = kg.w_ipr

    for s0 in range(0, m, chunk_size):
        s1 = min(m, s0 + chunk_size)
        ia = ia_u[s0:s1]
        ib = ib_u[s0:s1]

        esm_cos = np.einsum("ij,ij->i", kg.esmc[ia], kg.esmc[ib]).astype(np.float32)
        ppi1 = _csr_lookup(raw_ppi, ia, ib)
        str1 = _csr_lookup(raw_str, ia, ib)
        par1 = _csr_lookup(raw_par, ia, ib)
        dia1 = _csr_lookup(raw_dia, ia, ib)

        ppi2 = _sparse_row_dot(kg.u_ppi, kg.u_ppi, ia, ib)
        str2 = _sparse_row_dot(kg.u_str, kg.u_str, ia, ib)
        ps2 = 0.5 * (
            _sparse_row_dot(kg.u_ppi, kg.u_str, ia, ib)
            + _sparse_row_dot(kg.u_str, kg.u_ppi, ia, ib)
        )
        par2 = _sparse_row_dot(kg.u_hom, kg.u_hom, ia, ib)
        par_ppi = 0.5 * (
            _sparse_row_dot(kg.u_hom, kg.u_ppi, ia, ib)
            + _sparse_row_dot(kg.u_ppi, kg.u_hom, ia, ib)
        )
        cpx_ppi = 0.5 * (
            _sparse_row_dot(kg.u_cpx_row, kg.cpx_via_ppi, ia, ib)
            + _sparse_row_dot(kg.cpx_via_ppi, kg.u_cpx_row, ia, ib)
        )
        path_ppi = 0.5 * (
            _sparse_row_dot(kg.u_path_row, kg.path_via_ppi, ia, ib)
            + _sparse_row_dot(kg.path_via_ppi, kg.u_path_row, ia, ib)
        )

        go_p = _ic_jaccard(w_go_prop, rs_go_prop, ia, ib)
        go_d = _ic_jaccard(w_go_direct, rs_go_direct, ia, ib)
        cpx_j = _ic_jaccard(w_cpx, rs_cpx, ia, ib)
        path_j = _ic_jaccard(w_path, rs_path, ia, ib)
        ipr_j = _ic_jaccard(w_ipr, rs_ipr, ia, ib)

        da = kg.total_log_deg[ia]
        db = kg.total_log_deg[ib]
        min_d = np.minimum(da, db)
        max_d = np.maximum(da, db)

        feats[s0:s1] = np.column_stack(
            [
                esm_cos,
                ppi1,
                str1,
                par1,
                dia1,
                ppi2,
                str2,
                ps2,
                par2,
                par_ppi,
                cpx_ppi,
                path_ppi,
                go_p,
                go_d,
                cpx_j,
                path_j,
                ipr_j,
                min_d,
                max_d,
            ]
        )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def extract_pair_arrays(
    df: pl.DataFrame,
    store: KR4SLGraphStore,
    species_list: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map rows of `df` to `(sp_ids, ia, ib, mp)` with per-species deduplicated path lookup.

    Unmapped genes map to index `len(kg.genes)` (which indexes a zero row during scoring).
    Rows whose species is absent from `store` receive `sp_id == -1`.
    """
    n = len(df)
    sp2id = {sp: i for i, sp in enumerate(species_list)}
    sp_ids = np.full(n, -1, dtype=np.int32)
    ia_out = np.zeros(n, dtype=np.int32)
    ib_out = np.zeros(n, dtype=np.int32)
    mp_out = np.zeros((n, NUM_PAIR_FEATURES), dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp or sp not in sp2id:
            continue
        kg = store.sp[sp]
        n_genes = len(kg.genes)
        rows = grp["idx"].to_numpy()
        sp_ids[rows] = sp2id[sp]

        g2i = kg.g2i
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ia = np.fromiter((g2i.get(g, n_genes) for g in ga), dtype=np.int32, count=len(ga))
        ib = np.fromiter((g2i.get(g, n_genes) for g in gb), dtype=np.int32, count=len(gb))
        ia_out[rows] = ia
        ib_out[rows] = ib

        valid = (ia < n_genes) & (ib < n_genes)
        if not valid.any():
            continue
        vi = np.flatnonzero(valid)
        va = ia[vi]
        vb = ib[vi]
        # Canonicalize undirected pair order before deduplicating repeated cell contexts.
        lo = np.minimum(va, vb).astype(np.int64)
        hi = np.maximum(va, vb).astype(np.int64)
        keys = lo * np.int64(n_genes) + hi
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        ua = (uniq_keys // np.int64(n_genes)).astype(np.int32)
        ub = (uniq_keys % np.int64(n_genes)).astype(np.int32)
        uniq_feats = _compute_unique_pair_features(kg, ua, ub)
        mp_out[rows[vi]] = uniq_feats[inv]

    return sp_ids, ia_out, ib_out, mp_out


def fit_pair_standardizer(mp_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(mp_train) == 0:
        return np.zeros(NUM_PAIR_FEATURES, dtype=np.float32), np.ones(NUM_PAIR_FEATURES, dtype=np.float32)
    mu = mp_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(mp_train.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32)
    return mu, sd


def apply_pair_standardizer(mp: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((mp - mu) / sd, -8.0, 8.0).astype(np.float32)


@dataclass
class SpeciesTensorGraph:
    """Device-resident node tensors and sparse relational operators for one species."""

    num_nodes: int
    esmc: torch.Tensor
    deg: torch.Tensor
    func_local: torch.Tensor | None
    topo_local: torch.Tensor | None
    gene_adjs: tuple[torch.Tensor | None, ...]
    bipartite_ops: tuple[tuple[torch.Tensor, torch.Tensor] | None, ...]


def build_species_tensor_graph(
    kg: SpeciesKG,
    std_feats: StandardizedNodeFeatures,
    device: torch.device,
) -> SpeciesTensorGraph:
    esmc_t = torch.from_numpy(std_feats.esmc).to(device=device)
    deg_t = torch.from_numpy(std_feats.deg).to(device=device)
    func_t = torch.from_numpy(std_feats.func_local).to(device=device) if std_feats.func_local is not None else None
    topo_t = torch.from_numpy(std_feats.topo_local).to(device=device) if std_feats.topo_local is not None else None

    gene_adjs = tuple(_csr_to_torch_coo(adj, device) for adj in kg.gene_sym)
    bip_ops_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for b_sym in kg.bip_sym:
        b_t2g = _csr_to_torch_coo(b_sym, device)
        if b_t2g is None:
            bip_ops_list.append(None)
        else:
            b_g2t = _csr_to_torch_coo(b_sym.T.tocsr(), device)
            bip_ops_list.append((b_t2g, b_g2t) if b_g2t is not None else None)

    return SpeciesTensorGraph(
        num_nodes=len(kg.genes),
        esmc=esmc_t,
        deg=deg_t,
        func_local=func_t,
        topo_local=topo_t,
        gene_adjs=gene_adjs,
        bipartite_ops=tuple(bip_ops_list),
    )


class NodeInputEncoder(nn.Module):
    """Learned full-dimensional projection of raw gene embeddings and KG degree profile."""

    def __init__(
        self,
        esmc_dim: int,
        hidden_dim: int,
        *,
        use_local_views: bool,
        func_dim: int,
        topo_dim: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_local_views = use_local_views
        self.esmc_proj = nn.Sequential(
            nn.LayerNorm(esmc_dim),
            nn.Linear(esmc_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.deg_proj = nn.Sequential(
            nn.LayerNorm(DEGREE_DIM),
            nn.Linear(DEGREE_DIM, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.esmc_gate = nn.Linear(hidden_dim, hidden_dim)
        self.deg_gate = nn.Linear(hidden_dim, hidden_dim)

        if use_local_views and func_dim > 0:
            self.func_proj = nn.Sequential(
                nn.LayerNorm(func_dim),
                nn.Linear(func_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim),
            )
            self.func_gate = nn.Linear(hidden_dim, hidden_dim)
        else:
            self.func_proj = None
            self.func_gate = None

        if use_local_views and topo_dim > 0:
            self.topo_proj = nn.Sequential(
                nn.LayerNorm(topo_dim),
                nn.Linear(topo_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim),
            )
            self.topo_gate = nn.Linear(hidden_dim, hidden_dim)
        else:
            self.topo_proj = None
            self.topo_gate = None

        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph: SpeciesTensorGraph) -> torch.Tensor:
        h_esm = self.esmc_proj(graph.esmc)
        h_deg = self.deg_proj(graph.deg)
        fused = h_esm * torch.sigmoid(self.esmc_gate(h_esm)) + h_deg * torch.sigmoid(self.deg_gate(h_deg))
        if self.func_proj is not None and self.func_gate is not None and graph.func_local is not None:
            h_f = self.func_proj(graph.func_local)
            fused = fused + h_f * torch.sigmoid(self.func_gate(h_f))
        if self.topo_proj is not None and self.topo_gate is not None and graph.topo_local is not None:
            h_t = self.topo_proj(graph.topo_local)
            fused = fused + h_t * torch.sigmoid(self.topo_gate(h_t))
        return self.out_norm(fused + h_esm)


class KR4SLGNNLayer(nn.Module):
    """Single hop of KR4SL relational attentive message passing over direct & bipartite relations."""

    def __init__(self, hidden_dim: int, attn_dim: int, n_rel: int = NUM_RELATIONS) -> None:
        super().__init__()
        self.rela_embed = nn.Embedding(n_rel, hidden_dim)
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.Ws_attn = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.Wr_attn = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.w_alpha = nn.Linear(attn_dim, 1)

        self.W_ent = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.Ws_ent_attn = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.w_ent_alpha = nn.Linear(attn_dim, 1)

        self.Wd_attn = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.We_attn = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.w_beta = nn.Linear(attn_dim, 1)

        self.W_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        e0: torch.Tensor,
        graph: SpeciesTensorGraph,
    ) -> torch.Tensor:
        base = h + e0
        dst_e = self.We_attn(e0)
        agg = torch.zeros_like(h)

        # Direct gene-gene relations: PPI, safe STRING, Ensembl paralogy, DIAMOND homology.
        for r_idx, adj in enumerate(graph.gene_adjs):
            if adj is None:
                continue
            hr = self.rela_embed.weight[r_idx]
            r_attn = self.Wr_attn(hr)
            msg = self.W1(base + hr)
            alpha_src = torch.sigmoid(self.w_alpha(F.relu(self.Ws_attn(msg) + r_attn)))
            prop = torch.sparse.mm(adj, alpha_src * msg)
            alpha_dst = torch.sigmoid(self.w_beta(F.relu(self.Wd_attn(prop) + dst_e + r_attn)))
            agg = agg + alpha_dst * prop

        # Heterogeneous bipartite relations: Gene -> Functional Entity -> Gene (forward + inverse).
        for k_idx, bip in enumerate(graph.bipartite_ops):
            if bip is None:
                continue
            b_t2g, b_g2t = bip
            r_fwd = NUM_DIRECT_RELS + k_idx
            r_inv = NUM_DIRECT_RELS + NUM_BIPARTITE_RELS + k_idx
            hr_fwd = self.rela_embed.weight[r_fwd]
            hr_inv = self.rela_embed.weight[r_inv]
            r_fwd_attn = self.Wr_attn(hr_fwd)
            r_inv_attn = self.Wr_attn(hr_inv)

            msg_g = self.W1(base + hr_fwd)
            alpha_g = torch.sigmoid(self.w_alpha(F.relu(self.Ws_attn(msg_g) + r_fwd_attn)))
            ent_raw = torch.sparse.mm(b_g2t, alpha_g * msg_g)
            ent_h = F.gelu(self.W_ent(ent_raw + hr_inv))
            alpha_ent = torch.sigmoid(self.w_ent_alpha(F.relu(self.Ws_ent_attn(ent_h) + r_inv_attn)))
            prop_g = torch.sparse.mm(b_t2g, alpha_ent * ent_h)
            alpha_dst = torch.sigmoid(self.w_beta(F.relu(self.Wd_attn(prop_g) + dst_e + r_inv_attn)))
            agg = agg + alpha_dst * prop_g

        # Identity self-loop relation (`idd`).
        hr_idd = self.rela_embed.weight[IDD_REL_IDX]
        r_idd_attn = self.Wr_attn(hr_idd)
        msg_idd = self.W1(base + hr_idd)
        alpha_idd = torch.sigmoid(self.w_alpha(F.relu(self.Ws_attn(msg_idd) + r_idd_attn)))
        agg = agg + alpha_idd * msg_idd

        return F.gelu(self.norm(self.W_h(agg)))


class KR4SLModel(nn.Module):
    """Multi-hop heterogeneous KR4SL GNN with GRU state gate and symmetric path pair scorer."""

    def __init__(
        self,
        *,
        esmc_dim: int,
        use_local_views: bool,
        func_dim: int,
        topo_dim: int,
        hidden_dim: int = 128,
        attn_dim: int = 32,
        n_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.hop_dim = hidden_dim // 2

        self.node_encoder = NodeInputEncoder(
            esmc_dim=esmc_dim,
            hidden_dim=hidden_dim,
            use_local_views=use_local_views,
            func_dim=func_dim,
            topo_dim=topo_dim,
            dropout=dropout,
        )
        self.gnn_layers = nn.ModuleList(
            [KR4SLGNNLayer(hidden_dim, attn_dim, NUM_RELATIONS) for _ in range(n_layers)]
        )
        self.gate = nn.GRUCell(hidden_dim, hidden_dim)
        self.gnn_dropout = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(hidden_dim)

        num_hops = n_layers + 1
        self.hop_projs = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, self.hop_dim), nn.GELU()) for _ in range(num_hops)]
        )
        self.hop_bilin = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_hops)])

        self.mp_encoder = nn.Sequential(
            nn.LayerNorm(NUM_PAIR_FEATURES),
            nn.Linear(NUM_PAIR_FEATURES, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        # Pairwise multi-hop path readout: num_hops cosines + num_hops bilinears + 4 cross-hop cosines
        self.num_cross_hops = 4 if n_layers >= 3 else max(0, n_layers)
        path_scalar_dim = 2 * num_hops + self.num_cross_hops
        z_cat_dim = num_hops * self.hop_dim
        pair_in_dim = 3 * z_cat_dim + 64 + NUM_PAIR_FEATURES + path_scalar_dim

        self.pair_in = nn.Sequential(
            nn.LayerNorm(pair_in_dim),
            nn.Linear(pair_in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_res = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
        )
        self.pair_out = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 3),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)

    def encode_graph(self, graph: SpeciesTensorGraph) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Run L-hop KR4SL relational message passing and return padded hop states + projected states."""
        e0 = self.node_encoder(graph)
        h = e0
        c = torch.zeros_like(e0)
        hops_raw: list[torch.Tensor] = [e0]

        for layer in self.gnn_layers:
            msg = self.gnn_dropout(layer(h, e0, graph))
            c = self.gate(msg, c)
            h = c
            hops_raw.append(h)

        # Upstream KR4SL residual skip from initial pretrained entity representation.
        hops_raw[-1] = self.final_norm(hops_raw[-1] + e0)

        zero_hop = torch.zeros((1, self.hidden_dim), dtype=e0.dtype, device=e0.device)
        hops_padded = [torch.cat([hk, zero_hop], dim=0) for hk in hops_raw]
        z_nodes = torch.cat([proj(hk) for proj, hk in zip(self.hop_projs, hops_raw)], dim=-1)
        zero_z = torch.zeros((1, z_nodes.shape[1]), dtype=z_nodes.dtype, device=z_nodes.device)
        z_cat = torch.cat([z_nodes, zero_z], dim=0)
        return hops_padded, z_cat

    def score_pairs(
        self,
        encoded: tuple[list[torch.Tensor], torch.Tensor],
        ia: torch.Tensor,
        ib: torch.Tensor,
        mp: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly symmetric pair scoring returning `(B, 3)` for `(sl_logit, neg_epi, pol_logit)`."""
        hops, z_cat = encoded
        ua = z_cat[ia]
        ub = z_cat[ib]

        scale = 1.0 / math.sqrt(self.hidden_dim)
        path_scalars: list[torch.Tensor] = []
        normed_a: list[torch.Tensor] = []
        normed_b: list[torch.Tensor] = []
        for hk, bilin in zip(hops, self.hop_bilin):
            ha = hk[ia]
            hb = hk[ib]
            na = F.normalize(ha, p=2, dim=-1, eps=1e-6)
            nb = F.normalize(hb, p=2, dim=-1, eps=1e-6)
            normed_a.append(na)
            normed_b.append(nb)
            path_scalars.append((na * nb).sum(dim=-1, keepdim=True))
            bilin_sym = 0.5 * ((bilin(ha) * hb).sum(dim=-1, keepdim=True) + (bilin(hb) * ha).sum(dim=-1, keepdim=True))
            path_scalars.append(bilin_sym * scale)

        # Symmetrized cross-hop path compatibility (mirrors directional query->target reasoning in both directions).
        if self.n_layers >= 3:
            cross_pairs = ((0, 1), (0, 2), (0, 3), (1, 2))
        else:
            cross_pairs = tuple((0, k) for k in range(1, self.n_layers + 1))
        for k1, k2 in cross_pairs:
            cross = 0.5 * (
                (normed_a[k1] * normed_b[k2]).sum(dim=-1, keepdim=True)
                + (normed_a[k2] * normed_b[k1]).sum(dim=-1, keepdim=True)
            )
            path_scalars.append(cross)

        path_vec = torch.cat(path_scalars, dim=-1)
        mp_h = self.mp_encoder(mp)
        pair_x = torch.cat(
            [0.5 * (ua + ub), torch.abs(ua - ub), ua * ub, mp_h, mp, path_vec],
            dim=-1,
        )
        h_pair = self.pair_in(pair_x)
        h_pair = h_pair + self.pair_res(h_pair)
        return self.pair_out(h_pair)
