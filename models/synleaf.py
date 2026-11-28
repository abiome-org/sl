"""SynLeaF (arXiv Mar 2026) implementation for the SLB 1 strict-CV3 benchmark.

Reference:
  SynLeaF: A Dual-Stage Multimodal Fusion Framework for Synthetic Lethality Prediction
  (arXiv:2603.22369, Mar 2026).

Architecture on SLB 1:
  - Stage 1 (Product-of-Experts Multimodal VAE + Unimodal Distillation):
      Encodes four cross-species biological modalities (`esmc_6b`, `go_svd`,
      `domain_svd`, `harrier_0p6b`, projected to 64d strictly on training genes)
      via modality-specific variational encoders predicting `(mu_m, logvar_m)`
      for present (non-zero) modalities. Combines present experts with a unit
      Gaussian prior via exact Gaussian Product-of-Experts:
          prec_poe = 1 + sum_m prec_m,   mu_poe = (sum_m prec_m * mu_m) / prec_poe
      Trained with cross-modal reconstruction, beta-KL divergence, stochastic
      modality dropout, and unimodal-to-PoE latent distillation so cold genes
      and cross-species transfers degrade gracefully under missing modalities.
  - Stage 2 (2-Layer Inductive RGCN over Sparse PPI + STRING Graphs):
      Applies 2-layer relation-specific message passing (`R_ppi`, `R_string`,
      plus gated self-loop residual) over PoE gene latents using degree-normalized
      sparse adjacency matrices (strictly inductive, zero node-ID embeddings).
  - Symmetric Pair Cross-Encoder Head:
      Combines PoE and 2-layer RGCN representations `(z_a, z_b, h1_a, h1_b, h2_a, h2_b)`
      via symmetric `[u_a + u_b, |u_a - u_b|, u_a * u_b]`, bidirectional multi-head
      cross-attention over gene-level semantic tokens, factorized symmetric bilinear
      interaction, and non-ID symmetric structural pair features (PPI weight, STRING
      weight, paralog/diamond sequence identity, 2-hop PPI/STRING common-neighbor
      cosines, GO Jaccard & overlap, shared complex, Reactome Jaccard, and masked
      modality agreement) to jointly predict binary SL logit and standardized
      continuous `-epistasis`.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
import warnings
from dataclasses import dataclass
from typing import Any

# Enforce CPU-only 8-thread execution before importing numeric/ML libraries
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

from sl.data import ALL_SPECIES, HEADLINE_SPECIES, load_split
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")
warnings.filterwarnings("ignore", message=".*Sparse invariant checks are implicitly disabled.*")

torch.set_num_threads(8)
DEVICE = torch.device("cpu")

MODALITIES: tuple[str, ...] = ("esmc_6b", "go_svd", "domain_svd", "harrier_0p6b")
LATENT_DIM = 64
PAIR_FEAT_DIM = 28


def set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Label-free biological feature & graph universe loader (loaded once)
# ---------------------------------------------------------------------------


@dataclass
class SpeciesRawBio:
    species: str
    genes: list[str]
    g2i: dict[str, int]
    raw_embs: dict[str, np.ndarray]  # modality -> (N, D_raw) float32
    w_ppi: sp_mat.csr_matrix
    w_string: sp_mat.csr_matrix
    w_paralog: sp_mat.csr_matrix
    w_diamond: sp_mat.csr_matrix
    u_ppi: sp_mat.csr_matrix  # row-L2-normalized PPI for exact 2-hop cosine
    u_string: sp_mat.csr_matrix  # row-L2-normalized STRING for exact 2-hop cosine
    adj_ppi_coo: tuple[np.ndarray, np.ndarray, np.ndarray]  # (row, col, sym_norm_val)
    adj_str_coo: tuple[np.ndarray, np.ndarray, np.ndarray]
    m_go: sp_mat.csr_matrix
    go_sizes: np.ndarray
    m_comp: sp_mat.csr_matrix
    comp_sizes: np.ndarray
    m_react: sp_mat.csr_matrix
    react_sizes: np.ndarray


def _build_sym_csr(
    edges: dict[tuple[str, str], float],
    g2i: dict[str, int],
    n: int,
) -> sp_mat.csr_matrix:
    if not edges:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    u_list: list[int] = []
    v_list: list[int] = []
    w_list: list[float] = []
    for (a, b), w in edges.items():
        ia = g2i.get(a)
        ib = g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            u_list.append(ia)
            v_list.append(ib)
            w_list.append(w)
    if not u_list:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    u = np.asarray(u_list, dtype=np.int32)
    v = np.asarray(v_list, dtype=np.int32)
    w_arr = np.asarray(w_list, dtype=np.float32)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    vals = np.concatenate([w_arr, w_arr])
    mat = sp_mat.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    return mat


def _row_unit_csr(mat: sp_mat.csr_matrix) -> sp_mat.csr_matrix:
    if mat.nnz == 0:
        return mat
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    inv = np.where(norms > 0.0, 1.0 / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    return (sp_mat.diags(inv) @ mat).tocsr()


def _sym_norm_coo(mat: sp_mat.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mat.nnz == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_v = np.zeros(0, dtype=np.float32)
        return empty_i, empty_i, empty_v
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
    normed = (sp_mat.diags(inv_sqrt) @ mat @ sp_mat.diags(inv_sqrt)).tocoo()
    return (
        normed.row.astype(np.int64),
        normed.col.astype(np.int64),
        normed.data.astype(np.float32),
    )


def _build_set_csr(
    gene_sets: dict[str, set[str]],
    g2i: dict[str, int],
    n: int,
) -> tuple[sp_mat.csr_matrix, np.ndarray]:
    if not gene_sets:
        return sp_mat.csr_matrix((n, 0), dtype=np.float32), np.zeros(n, dtype=np.float32)
    term_map: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for g, terms in gene_sets.items():
        ig = g2i.get(g)
        if ig is None or not terms:
            continue
        for t in terms:
            it = term_map.get(t)
            if it is None:
                it = len(term_map)
                term_map[t] = it
            rows.append(ig)
            cols.append(it)
    if not rows:
        return sp_mat.csr_matrix((n, 0), dtype=np.float32), np.zeros(n, dtype=np.float32)
    vals = np.ones(len(rows), dtype=np.float32)
    mat = sp_mat.coo_matrix(
        (vals, (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n, len(term_map)),
        dtype=np.float32,
    ).tocsr()
    sizes = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    return mat, sizes


def load_bio_universe(splits: dict[str, pl.DataFrame]) -> dict[str, SpeciesRawBio]:
    """Load raw multi-species biological embeddings, undirected graphs, and term sets."""
    t0 = time.perf_counter()
    assayed_by_sp: dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    for df in splits.values():
        for sp, grp in df.group_by("species"):
            sp_name = sp[0] if isinstance(sp, tuple) else sp
            if sp_name in assayed_by_sp:
                assayed_by_sp[sp_name].update(grp["gene_a"].to_list())
                assayed_by_sp[sp_name].update(grp["gene_b"].to_list())

    universe: dict[str, SpeciesRawBio] = {}
    for sp in ALL_SPECIES:
        ppi = load_pair_edges(sp, "ppi")
        string = load_pair_edges(sp, "string")
        paralog = load_pair_edges(sp, "paralog")
        diamond = load_pair_edges(sp, "diamond")

        seed_genes = assayed_by_sp[sp]
        # Keep assayed genes plus all 1-hop PPI/STRING neighbors so 2-hop topology
        # and 2-layer RGCN neighborhoods around every assayed gene are exact.
        graph_genes = set(seed_genes)
        for a, b in ppi:
            if a in seed_genes or b in seed_genes:
                graph_genes.add(a)
                graph_genes.add(b)
        for a, b in string:
            if a in seed_genes or b in seed_genes:
                graph_genes.add(a)
                graph_genes.add(b)

        genes = sorted(graph_genes)
        g2i = {g: i for i, g in enumerate(genes)}
        n = len(genes)

        _, raw_embs = load_gene_embeddings(sp, MODALITIES, genes=genes, pca_dim=None)

        w_ppi = _build_sym_csr(ppi, g2i, n)
        w_string = _build_sym_csr(string, g2i, n)
        w_paralog = _build_sym_csr(paralog, g2i, n)
        w_diamond = _build_sym_csr(diamond, g2i, n)

        u_ppi = _row_unit_csr(w_ppi)
        u_string = _row_unit_csr(w_string)
        adj_ppi_coo = _sym_norm_coo(w_ppi)
        adj_str_coo = _sym_norm_coo(w_string)

        m_go, go_sizes = _build_set_csr(load_gene_sets(sp, "go"), g2i, n)
        m_comp, comp_sizes = _build_set_csr(load_gene_sets(sp, "complexes"), g2i, n)
        m_react, react_sizes = _build_set_csr(load_gene_sets(sp, "reactome"), g2i, n)

        universe[sp] = SpeciesRawBio(
            species=sp,
            genes=genes,
            g2i=g2i,
            raw_embs=raw_embs,
            w_ppi=w_ppi,
            w_string=w_string,
            w_paralog=w_paralog,
            w_diamond=w_diamond,
            u_ppi=u_ppi,
            u_string=u_string,
            adj_ppi_coo=adj_ppi_coo,
            adj_str_coo=adj_str_coo,
            m_go=m_go,
            go_sizes=go_sizes,
            m_comp=m_comp,
            comp_sizes=comp_sizes,
            m_react=m_react,
            react_sizes=react_sizes,
        )

    tot_nodes = sum(len(v.genes) for v in universe.values())
    print(f"[BioUniverse] Loaded {len(universe)} species ({tot_nodes:,d} total graph genes) in {time.perf_counter()-t0:.1f}s")
    return universe


# ---------------------------------------------------------------------------
# 2. Track-Specific Leakage-Free Modality Alignment & Graph Assembly
# ---------------------------------------------------------------------------


@dataclass
class ModalityProjector:
    raw_mean: np.ndarray | None
    comp_T: np.ndarray | None
    vae_mu: np.ndarray
    vae_sd: np.ndarray


@dataclass
class TrackGraphData:
    species_offsets: dict[str, int]
    total_nodes: int
    x_vae: torch.Tensor  # (N_all, M, 64) standardized 64d modalities (0 where missing)
    present_mask: torch.Tensor  # (N_all, M) float32 {0, 1}
    x_unit: np.ndarray  # (N_all, M, 64) L2-unit 64d modalities (0 where missing)
    present_np: np.ndarray  # (N_all, M) float32 {0, 1}
    adj_ppi: torch.Tensor  # sparse CSR (N_all, N_all)
    adj_string: torch.Tensor  # sparse CSR (N_all, N_all)
    train_node_indices: torch.Tensor  # 1D int64 indices of strictly training-split genes
    projectors: dict[str, ModalityProjector]


def fit_modality_projectors(
    universe: dict[str, SpeciesRawBio],
    train_df: pl.DataFrame,
    fit_species: tuple[str, ...],
    seed: int = 42,
) -> tuple[dict[str, ModalityProjector], dict[str, set[str]]]:
    """Fit shared cross-species 64d PCA/SVD and scalers STRICTLY on training genes."""
    rng = np.random.default_rng(seed)
    train_genes_by_sp: dict[str, set[str]] = {sp: set() for sp in fit_species}
    for sp, grp in train_df.group_by("species"):
        sp_name = sp[0] if isinstance(sp, tuple) else sp
        if sp_name in train_genes_by_sp:
            train_genes_by_sp[sp_name].update(grp["gene_a"].to_list())
            train_genes_by_sp[sp_name].update(grp["gene_b"].to_list())

    projectors: dict[str, ModalityProjector] = {}
    for mod_name in MODALITIES:
        bal_train_blocks: list[np.ndarray] = []
        all_train_blocks: list[np.ndarray] = []
        raw_dim = 0
        for sp in fit_species:
            bio = universe[sp]
            mat = bio.raw_embs.get(mod_name)
            if mat is None or mat.shape[1] == 0:
                continue
            raw_dim = mat.shape[1]
            tr_idx = [bio.g2i[g] for g in sorted(train_genes_by_sp[sp]) if g in bio.g2i]
            if not tr_idx:
                continue
            sub = mat[np.asarray(tr_idx, dtype=np.int32)]
            norms = np.linalg.norm(sub, axis=1)
            pres = sub[norms > 1e-6]
            if len(pres) == 0:
                continue
            all_train_blocks.append(pres)
            if len(pres) > 2500:
                pick = rng.choice(len(pres), size=2500, replace=False)
                bal_train_blocks.append(pres[pick])
            else:
                bal_train_blocks.append(pres)

        if not bal_train_blocks or raw_dim == 0:
            continue

        X_fit_bal = np.vstack(bal_train_blocks).astype(np.float32)
        X_fit_all = np.vstack(all_train_blocks).astype(np.float32)

        if raw_dim > LATENT_DIM:
            raw_mean = X_fit_bal.mean(axis=0, keepdims=True).astype(np.float32)
            svd = TruncatedSVD(n_components=LATENT_DIM, random_state=seed)
            svd.fit(X_fit_bal - raw_mean)
            comp_T = svd.components_.T.astype(np.float32)
            proj_tr = (X_fit_all - raw_mean) @ comp_T
        else:
            raw_mean = None
            comp_T = None
            proj_tr = X_fit_all[:, :LATENT_DIM].copy()
            if proj_tr.shape[1] < LATENT_DIM:
                proj_tr = np.pad(proj_tr, ((0, 0), (0, LATENT_DIM - proj_tr.shape[1])))

        tr_norms = np.linalg.norm(proj_tr, axis=1, keepdims=True)
        proj_tr_unit = proj_tr / np.maximum(tr_norms, 1e-8)
        vae_mu = proj_tr_unit.mean(axis=0, keepdims=True).astype(np.float32)
        vae_sd = np.maximum(proj_tr_unit.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        projectors[mod_name] = ModalityProjector(
            raw_mean=raw_mean,
            comp_T=comp_T,
            vae_mu=vae_mu,
            vae_sd=vae_sd,
        )

    return projectors, train_genes_by_sp


def assemble_graph_from_projectors(
    universe: dict[str, SpeciesRawBio],
    projectors: dict[str, ModalityProjector],
    active_species: tuple[str, ...],
    train_genes_by_sp: dict[str, set[str]] | None = None,
) -> TrackGraphData:
    """Transform `active_species` graphs & modalities using pre-fitted training projectors."""
    offsets: dict[str, int] = {}
    cur = 0
    for sp in active_species:
        offsets[sp] = cur
        cur += len(universe[sp].genes)
    total_nodes = cur

    n_mods = len(MODALITIES)
    x_unit = np.zeros((total_nodes, n_mods, LATENT_DIM), dtype=np.float32)
    x_vae = np.zeros((total_nodes, n_mods, LATENT_DIM), dtype=np.float32)
    present_np = np.zeros((total_nodes, n_mods), dtype=np.float32)

    train_global_nodes: list[int] = []
    if train_genes_by_sp is not None:
        for sp in active_species:
            if sp not in train_genes_by_sp:
                continue
            bio = universe[sp]
            off = offsets[sp]
            for g in sorted(train_genes_by_sp[sp]):
                ig = bio.g2i.get(g)
                if ig is not None:
                    train_global_nodes.append(off + ig)
    train_node_arr = np.asarray(sorted(set(train_global_nodes)), dtype=np.int64)

    for m_idx, mod_name in enumerate(MODALITIES):
        proj_cfg = projectors.get(mod_name)
        if proj_cfg is None:
            continue
        for sp in active_species:
            bio = universe[sp]
            off = offsets[sp]
            mat = bio.raw_embs.get(mod_name)
            if mat is None or mat.shape[1] == 0:
                continue
            norms = np.linalg.norm(mat, axis=1)
            pres_mask = norms > 1e-6
            if not np.any(pres_mask):
                continue
            pres_idx = np.flatnonzero(pres_mask)
            sub = mat[pres_idx]
            if proj_cfg.comp_T is not None and proj_cfg.raw_mean is not None:
                proj = (sub - proj_cfg.raw_mean) @ proj_cfg.comp_T
            else:
                proj = sub[:, :LATENT_DIM]
                if proj.shape[1] < LATENT_DIM:
                    proj = np.pad(proj, ((0, 0), (0, LATENT_DIM - proj.shape[1])))
            p_norms = np.linalg.norm(proj, axis=1, keepdims=True)
            p_unit = (proj / np.maximum(p_norms, 1e-8)).astype(np.float32)
            p_vae = np.clip((p_unit - proj_cfg.vae_mu) / proj_cfg.vae_sd, -5.0, 5.0).astype(np.float32)

            glob_idx = off + pres_idx
            present_np[glob_idx, m_idx] = 1.0
            x_unit[glob_idx, m_idx] = p_unit
            x_vae[glob_idx, m_idx] = p_vae

    ppi_rows, ppi_cols, ppi_vals = [], [], []
    str_rows, str_cols, str_vals = [], [], []
    for sp in active_species:
        bio = universe[sp]
        off = offsets[sp]
        r, c, v = bio.adj_ppi_coo
        if len(r) > 0:
            ppi_rows.append(r + off)
            ppi_cols.append(c + off)
            ppi_vals.append(v)
        rs, cs, vs = bio.adj_str_coo
        if len(rs) > 0:
            str_rows.append(rs + off)
            str_cols.append(cs + off)
            str_vals.append(vs)

    def _make_torch_csr(
        r_list: list[np.ndarray],
        c_list: list[np.ndarray],
        v_list: list[np.ndarray],
        n: int,
    ) -> torch.Tensor:
        if not r_list:
            idx = torch.zeros((2, 0), dtype=torch.int64)
            val = torch.zeros(0, dtype=torch.float32)
        else:
            idx = torch.from_numpy(np.vstack([np.concatenate(r_list), np.concatenate(c_list)]))
            val = torch.from_numpy(np.concatenate(v_list))
        return torch.sparse_coo_tensor(idx, val, size=(n, n), device=DEVICE).coalesce().to_sparse_csr()

    adj_ppi = _make_torch_csr(ppi_rows, ppi_cols, ppi_vals, total_nodes)
    adj_string = _make_torch_csr(str_rows, str_cols, str_vals, total_nodes)

    return TrackGraphData(
        species_offsets=offsets,
        total_nodes=total_nodes,
        x_vae=torch.from_numpy(x_vae),
        present_mask=torch.from_numpy(present_np),
        x_unit=x_unit,
        present_np=present_np,
        adj_ppi=adj_ppi,
        adj_string=adj_string,
        train_node_indices=torch.from_numpy(train_node_arr),
        projectors=projectors,
    )


def build_track_graph(
    universe: dict[str, SpeciesRawBio],
    train_df: pl.DataFrame,
    active_species: tuple[str, ...],
    seed: int = 42,
) -> TrackGraphData:
    projectors, train_genes_by_sp = fit_modality_projectors(
        universe, train_df=train_df, fit_species=active_species, seed=seed
    )
    return assemble_graph_from_projectors(
        universe, projectors=projectors, active_species=active_species, train_genes_by_sp=train_genes_by_sp
    )


# ---------------------------------------------------------------------------
# 3. Vectorized Symmetric Structural + Multi-Modal Pair Feature Extractor
# ---------------------------------------------------------------------------


def extract_pair_data(
    df: pl.DataFrame,
    universe: dict[str, SpeciesRawBio],
    graph: TrackGraphData,
    swap_ab: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute global node indices `(idx_a, idx_b)` and 28 strictly symmetric pair features."""
    n_rows = len(df)
    glob_a = np.zeros(n_rows, dtype=np.int64)
    glob_b = np.zeros(n_rows, dtype=np.int64)
    feats = np.zeros((n_rows, PAIR_FEAT_DIM), dtype=np.float32)

    col_a = "gene_b" if swap_ab else "gene_a"
    col_b = "gene_a" if swap_ab else "gene_b"

    df_idx = df.select(["species", col_a, col_b]).with_row_index("_ri")
    for (sp,), grp in df_idx.group_by(["species"], maintain_order=False):
        if sp not in universe or sp not in graph.species_offsets:
            continue
        bio = universe[sp]
        off = graph.species_offsets[sp]
        g2i = bio.g2i
        ri = grp["_ri"].to_numpy()
        ga_list = grp[col_a].to_list()
        gb_list = grp[col_b].to_list()

        ia = np.fromiter((g2i[g] for g in ga_list), dtype=np.int32, count=len(ri))
        ib = np.fromiter((g2i[g] for g in gb_list), dtype=np.int32, count=len(ri))

        glob_a[ri] = ia.astype(np.int64) + off
        glob_b[ri] = ib.astype(np.int64) + off

        # Chunked CSR operations for low peak memory and cache locality
        chunk = 160_000
        sp_f = np.zeros((len(ri), PAIR_FEAT_DIM), dtype=np.float32)
        for s in range(0, len(ri), chunk):
            e = min(s + chunk, len(ri))
            ca = ia[s:e]
            cb = ib[s:e]

            w_ppi = np.asarray(bio.w_ppi[ca, cb]).ravel()
            w_str = np.asarray(bio.w_string[ca, cb]).ravel()
            w_para = np.asarray(bio.w_paralog[ca, cb]).ravel()
            w_diam = np.asarray(bio.w_diamond[ca, cb]).ravel()
            max_hom = np.maximum(w_para, w_diam)

            if bio.u_ppi.nnz > 0:
                cn_ppi = np.asarray(bio.u_ppi[ca].multiply(bio.u_ppi[cb]).sum(axis=1)).ravel()
            else:
                cn_ppi = np.zeros(e - s, dtype=np.float32)

            if bio.u_string.nnz > 0:
                cn_str = np.asarray(bio.u_string[ca].multiply(bio.u_string[cb]).sum(axis=1)).ravel()
            else:
                cn_str = np.zeros(e - s, dtype=np.float32)

            if bio.u_ppi.nnz > 0 and bio.u_string.nnz > 0:
                c_ab = np.asarray(bio.u_ppi[ca].multiply(bio.u_string[cb]).sum(axis=1)).ravel()
                c_ba = np.asarray(bio.u_ppi[cb].multiply(bio.u_string[ca]).sum(axis=1)).ravel()
                cn_cross = 0.5 * (c_ab + c_ba)
            else:
                cn_cross = np.zeros(e - s, dtype=np.float32)

            if bio.m_go.shape[1] > 0:
                go_int = np.asarray(bio.m_go[ca].multiply(bio.m_go[cb]).sum(axis=1)).ravel()
                sa = bio.go_sizes[ca]
                sb = bio.go_sizes[cb]
                go_jac = go_int / np.maximum(sa + sb - go_int, 1.0)
                go_ovl = go_int / np.maximum(np.minimum(sa, sb), 1.0)
            else:
                go_jac = np.zeros(e - s, dtype=np.float32)
                go_ovl = np.zeros(e - s, dtype=np.float32)

            if bio.m_comp.shape[1] > 0:
                cp_int = np.asarray(bio.m_comp[ca].multiply(bio.m_comp[cb]).sum(axis=1)).ravel()
                csa = bio.comp_sizes[ca]
                csb = bio.comp_sizes[cb]
                cp_shared = (cp_int > 0.0).astype(np.float32)
                cp_jac = cp_int / np.maximum(csa + csb - cp_int, 1.0)
            else:
                cp_shared = np.zeros(e - s, dtype=np.float32)
                cp_jac = np.zeros(e - s, dtype=np.float32)

            if bio.m_react.shape[1] > 0:
                re_int = np.asarray(bio.m_react[ca].multiply(bio.m_react[cb]).sum(axis=1)).ravel()
                rsa = bio.react_sizes[ca]
                rsb = bio.react_sizes[cb]
                re_jac = re_int / np.maximum(rsa + rsb - re_int, 1.0)
            else:
                re_jac = np.zeros(e - s, dtype=np.float32)

            sp_f[s:e, 0] = w_ppi
            sp_f[s:e, 1] = w_str
            sp_f[s:e, 2] = w_para
            sp_f[s:e, 3] = w_diam
            sp_f[s:e, 4] = max_hom
            sp_f[s:e, 5] = np.sqrt(np.maximum(max_hom, 0.0))
            sp_f[s:e, 6] = np.clip(cn_ppi, 0.0, 1.0)
            sp_f[s:e, 7] = np.sqrt(np.clip(cn_ppi, 0.0, 1.0))
            sp_f[s:e, 8] = np.clip(cn_str, 0.0, 1.0)
            sp_f[s:e, 9] = np.sqrt(np.clip(cn_str, 0.0, 1.0))
            sp_f[s:e, 10] = np.clip(cn_cross, 0.0, 1.0)
            sp_f[s:e, 11] = go_jac
            sp_f[s:e, 12] = go_ovl
            sp_f[s:e, 13] = cp_shared
            sp_f[s:e, 14] = cp_jac
            sp_f[s:e, 15] = re_jac

            # Multi-modal masked cosines, L2 agreement, and co-presence (12 dims)
            ga_g = ca.astype(np.int64) + off
            gb_g = cb.astype(np.int64) + off
            ua = graph.x_unit[ga_g]  # (C, 4, 64)
            ub = graph.x_unit[gb_g]  # (C, 4, 64)
            pa = graph.present_np[ga_g]  # (C, 4)
            pb = graph.present_np[gb_g]  # (C, 4)
            both = pa * pb  # (C, 4)

            cos_m = (ua * ub).sum(axis=-1) * both
            l2_dist = np.linalg.norm(ua - ub, axis=-1)
            sim_l2 = np.clip(1.0 - 0.5 * l2_dist, 0.0, 1.0) * both

            for m_i in range(4):
                base = 16 + 3 * m_i
                sp_f[s:e, base] = both[:, m_i]
                sp_f[s:e, base + 1] = np.clip(cos_m[:, m_i], -1.0, 1.0)
                sp_f[s:e, base + 2] = sim_l2[:, m_i]

        feats[ri] = np.nan_to_num(sp_f, nan=0.0, posinf=1.0, neginf=-1.0)

    return glob_a, glob_b, feats


# ---------------------------------------------------------------------------
# 4. SynLeaF Neural Architecture (PoE-VAE + 2-Layer RGCN + Cross-Encoder)
# ---------------------------------------------------------------------------


class PoEMultimodalVAE(nn.Module):
    """Stage 1: Product-of-Experts Multimodal Variational Autoencoder with Unimodal Distillation."""

    def __init__(
        self,
        n_modalities: int = 4,
        in_dim: int = 64,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        mod_drop_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_modalities = n_modalities
        self.latent_dim = latent_dim
        self.mod_drop_prob = mod_drop_prob

        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(0.10),
                    nn.Linear(hidden_dim, 2 * latent_dim),
                )
                for _ in range(n_modalities)
            ]
        )
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, in_dim),
                )
                for _ in range(n_modalities)
            ]
        )

    def encode_experts(self, x_mods: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mus = []
        logvars = []
        for m in range(self.n_modalities):
            out = self.encoders[m](x_mods[:, m, :])
            mu_m, lv_m = out.chunk(2, dim=-1)
            lv_m = torch.clamp(lv_m, min=-5.0, max=4.0)
            mus.append(mu_m)
            logvars.append(lv_m)
        return torch.stack(mus, dim=1), torch.stack(logvars, dim=1)

    def apply_modality_dropout(self, present_mask: torch.Tensor) -> torch.Tensor:
        if not self.training or self.mod_drop_prob <= 0.0:
            return present_mask
        keep = (torch.rand_like(present_mask) >= self.mod_drop_prob).float() * present_mask
        # Guarantee at least one active modality for any gene that has >= 1 present modality
        none_kept = (keep.sum(dim=1, keepdim=True) < 0.5) & (present_mask.sum(dim=1, keepdim=True) > 0.5)
        return torch.where(none_kept, present_mask, keep)

    def poe_aggregate(
        self,
        mu_m: torch.Tensor,
        logvar_m: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Gaussian Product-of-Experts with N(0, I) prior (mu_0=0, prec_0=1)."""
        mask_3d = active_mask.unsqueeze(-1)  # (N, M, 1)
        prec_m = torch.exp(-logvar_m) * mask_3d  # 0 for missing modalities
        prec_poe = 1.0 + prec_m.sum(dim=1)  # (N, D)
        var_poe = 1.0 / prec_poe
        logvar_poe = -torch.log(prec_poe)
        mu_poe = (mu_m * prec_m).sum(dim=1) * var_poe
        return mu_poe, logvar_poe, var_poe

    def forward(
        self,
        x_mods: torch.Tensor,
        present_mask: torch.Tensor,
        compute_loss: bool = False,
        beta: float = 0.03,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_m, logvar_m = self.encode_experts(x_mods)
        active_mask = self.apply_modality_dropout(present_mask)
        mu_poe, logvar_poe, var_poe = self.poe_aggregate(mu_m, logvar_m, active_mask)

        if self.training:
            eps = torch.randn_like(mu_poe)
            z_poe = mu_poe + eps * torch.sqrt(var_poe)
        else:
            z_poe = mu_poe

        if not compute_loss:
            return z_poe, mu_poe, logvar_poe, torch.zeros((), device=x_mods.device)

        # Reconstruct all truly present modalities (including dropped ones -> cross-modal alignment)
        recon_loss = torch.zeros((), device=x_mods.device)
        total_pres = present_mask.sum().clamp(min=1.0)
        for m in range(self.n_modalities):
            x_hat_m = self.decoders[m](z_poe)
            mse_m = (x_hat_m - x_mods[:, m, :]).pow(2).mean(dim=-1)
            recon_loss = recon_loss + (mse_m * present_mask[:, m]).sum() / total_pres

        # Analytical KL(q_poe(z|x) || N(0, I))
        kl = 0.5 * (mu_poe.pow(2) + var_poe - 1.0 - logvar_poe).sum(dim=-1).mean()

        # SynLeaF adaptive unimodal-to-PoE distillation (prevents modality laziness)
        distill = (
            (mu_m - mu_poe.detach().unsqueeze(1)).pow(2).mean(dim=-1) * present_mask
        ).sum() / total_pres

        vae_loss = recon_loss + beta * kl + 0.25 * distill
        return z_poe, mu_poe, logvar_poe, vae_loss


class InductiveRGCNLayer(nn.Module):
    """Single relation-specific message-passing layer over R_ppi, R_string, and self-loop."""

    def __init__(self, dim: int = 64, dropout: float = 0.10) -> None:
        super().__init__()
        self.w_self = nn.Linear(dim, dim)
        self.w_ppi = nn.Linear(dim, dim, bias=False)
        self.w_str = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(3 * dim, 3)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        adj_ppi: torch.Tensor,
        adj_string: torch.Tensor,
    ) -> torch.Tensor:
        m_ppi = torch.sparse.mm(adj_ppi, h)
        m_str = torch.sparse.mm(adj_string, h)
        g_weights = torch.softmax(self.gate(torch.cat([h, m_ppi, m_str], dim=-1)), dim=-1)
        agg = (
            g_weights[:, 0:1] * self.w_self(h)
            + g_weights[:, 1:2] * self.w_ppi(m_ppi)
            + g_weights[:, 2:3] * self.w_str(m_str)
        )
        return self.norm(h + self.drop(F.gelu(agg)))


class SymmetricTokenCrossAttention(nn.Module):
    """Bidirectional multi-head cross-attention over per-gene semantic tokens."""

    def __init__(self, dim: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def _attend(self, q_tok: torch.Tensor, kv_tok: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, _ = q_tok.shape
        q = self.q_proj(q_tok).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_tok).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_tok).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_tok, self.dim)
        return self.norm(q_tok + self.out_proj(ctx))

    def forward(self, tok_a: torch.Tensor, tok_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_ab = self._attend(tok_a, tok_b)  # (B, T, D)
        c_ba = self._attend(tok_b, tok_a)  # (B, T, D)
        # Strictly symmetric aggregations: invariant to swapping (A, B) <-> (B, A)
        c_sum = 0.5 * (c_ab + c_ba).mean(dim=1)
        c_prod = (c_ab * c_ba).mean(dim=1)
        return c_sum, c_prod


class PairCrossEncoder(nn.Module):
    """Symmetric Pair Cross-Encoder predicting binary SL logit and continuous `-epistasis`."""

    def __init__(self, dim: int = 64, pair_dim: int = PAIR_FEAT_DIM, dropout: float = 0.15) -> None:
        super().__init__()
        self.z_norm = nn.LayerNorm(dim)
        self.unc_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.g_norm = nn.LayerNorm(dim)

        self.cross_attn = SymmetricTokenCrossAttention(dim=dim, n_heads=4)
        self.bilin_proj = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

        # 6*64 (sym Hadamard/sum/diff) + 64 (attn_sum) + 64 (attn_prod) + 64 (bilinear) + 64 (pair_mlp) = 640
        in_total = 10 * dim
        self.trunk = nn.Sequential(
            nn.Linear(in_total, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )

        head_in = 256 + dim + pair_dim
        self.sl_head = nn.Linear(head_in, 1)
        self.epi_head = nn.Linear(head_in, 1)

    def forward(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        lv_a: torch.Tensor,
        lv_b: torch.Tensor,
        h1_a: torch.Tensor,
        h1_b: torch.Tensor,
        h2_a: torch.Tensor,
        h2_b: torch.Tensor,
        pair_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        za = self.z_norm(z_a)
        zb = self.z_norm(z_b)
        ua = self.unc_proj(lv_a)
        ub = self.unc_proj(lv_b)
        ga = self.g_norm(za + h2_a)
        gb = self.g_norm(zb + h2_b)

        # 4 semantic tokens per gene: [PoE latent, PoE uncertainty, RGCN-L1, RGCN-L2]
        tok_a = torch.stack([za, ua, h1_a, h2_a], dim=1)
        tok_b = torch.stack([zb, ub, h1_b, h2_b], dim=1)
        attn_sum, attn_prod = self.cross_attn(tok_a, tok_b)

        # Symmetric elementwise interactions: [g_a + g_b, |g_a - g_b|, g_a * g_b, ...]
        g_sum = ga + gb
        g_diff = torch.abs(ga - gb)
        g_prod = ga * gb
        z_prod = za * zb
        h1_prod = h1_a * h1_b
        h2_diff = torch.abs(h2_a - h2_b)

        # Factorized symmetric bilinear interaction
        ba = self.bilin_proj(torch.cat([za, h1_a, h2_a], dim=-1))
        bb = self.bilin_proj(torch.cat([zb, h1_b, h2_b], dim=-1))
        bilin = ba * bb

        p_emb = self.pair_mlp(pair_feats)

        fused = torch.cat(
            [
                g_sum,
                g_diff,
                g_prod,
                z_prod,
                h1_prod,
                h2_diff,
                attn_sum,
                attn_prod,
                bilin,
                p_emb,
            ],
            dim=-1,
        )
        hid = self.trunk(fused)
        hid = F.gelu(hid + self.res_block(hid))
        out_in = torch.cat([hid, p_emb, pair_feats], dim=-1)

        logit_sl = self.sl_head(out_in).squeeze(-1)
        pred_epi = self.epi_head(out_in).squeeze(-1)
        return logit_sl, pred_epi


class SynLeaFModel(nn.Module):
    """Complete Dual-Stage SynLeaF model (PoE-VAE + 2-Layer Inductive RGCN + Pair Cross-Encoder)."""

    def __init__(self, dim: int = LATENT_DIM, pair_dim: int = PAIR_FEAT_DIM) -> None:
        super().__init__()
        self.vae = PoEMultimodalVAE(n_modalities=len(MODALITIES), in_dim=dim, hidden_dim=128, latent_dim=dim)
        self.rgcn1 = InductiveRGCNLayer(dim=dim, dropout=0.10)
        self.rgcn2 = InductiveRGCNLayer(dim=dim, dropout=0.10)
        self.cross_encoder = PairCrossEncoder(dim=dim, pair_dim=pair_dim, dropout=0.15)

    def encode_graph(
        self,
        graph: TrackGraphData,
        compute_vae_loss: bool = False,
        beta: float = 0.03,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_poe, mu_poe, logvar_poe, vae_loss = self.vae(
            graph.x_vae,
            graph.present_mask,
            compute_loss=compute_vae_loss,
            beta=beta,
        )
        h0 = z_poe if self.training else mu_poe
        h1 = self.rgcn1(h0, graph.adj_ppi, graph.adj_string)
        h2 = self.rgcn2(h1, graph.adj_ppi, graph.adj_string)
        return h0, logvar_poe, h1, h2, vae_loss

    def score_pairs_from_node_reps(
        self,
        z: torch.Tensor,
        lv: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        idx_a: torch.Tensor,
        idx_b: torch.Tensor,
        pair_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cross_encoder(
            z[idx_a],
            z[idx_b],
            lv[idx_a],
            lv[idx_b],
            h1[idx_a],
            h1[idx_b],
            h2[idx_a],
            h2[idx_b],
            pair_feats,
        )


# ---------------------------------------------------------------------------
# 5. Fitness-Matched Hard-Negative & Species-Balanced Training Pool Builder
# ---------------------------------------------------------------------------


@dataclass
class TrainingPool:
    idx_a: np.ndarray
    idx_b: np.ndarray
    pair_feats: np.ndarray
    labels: np.ndarray
    neg_epi_z: np.ndarray
    # Per-species positive indices (into pool) paired with same-screen MF-neg and rand-neg pools
    pos_by_species: dict[str, np.ndarray]
    mf_neg_for_pos: list[np.ndarray]  # aligned to `all_pos_pool_idx`
    rand_neg_for_pos: list[np.ndarray]
    pos_pool_to_slot: dict[int, int]
    homolog_pos_pairs: tuple[np.ndarray, np.ndarray]  # (pos_pool_idx, same_screen_homolog_neg_pool_idx)


def _compute_screen_standardized_neg_epi(df: pl.DataFrame) -> np.ndarray:
    """Standardize `-score` within each training screen using robust median/MAD (strictly train)."""
    neg_epi = -df["score"].to_numpy().astype(np.float32)
    out = np.zeros(len(df), dtype=np.float32)
    df_idx = df.select(["species", "source", "context"]).with_row_index("_ri")
    for _, grp in df_idx.group_by(["species", "source", "context"], maintain_order=False):
        ri = grp["_ri"].to_numpy()
        vals = neg_epi[ri]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        scale = mad if mad > 1e-4 else float(np.std(vals))
        if scale < 1e-5:
            scale = 1.0
        out[ri] = np.clip((vals - med) / scale, -5.0, 5.0)
    return out


def build_training_pool(
    train_df: pl.DataFrame,
    universe: dict[str, SpeciesRawBio],
    graph: TrackGraphData,
    max_neg_per_pos: int = 7,
    seed: int = 42,
) -> TrainingPool:
    """Select all positives, all assayed homologs, fitness-matched hard negatives, and tail/random negatives."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    y_all = train_df["label"].to_numpy().astype(np.int8)
    fa_all = train_df["fit_a"].to_numpy().astype(np.float64)
    fb_all = train_df["fit_b"].to_numpy().astype(np.float64)
    neg_epi_z_all = _compute_screen_standardized_neg_epi(train_df)

    # Identify assayed sequence homologs from static paralog/diamond graphs
    is_hom_all = train_df["is_paralog"].fill_null(False).to_numpy().copy()
    df_sp = train_df.select(["species", "gene_a", "gene_b"]).with_row_index("_ri")
    for (sp,), grp in df_sp.group_by(["species"], maintain_order=False):
        if sp not in universe:
            continue
        bio = universe[sp]
        if bio.w_paralog.nnz == 0 and bio.w_diamond.nnz == 0:
            continue
        ri = grp["_ri"].to_numpy()
        ga = np.fromiter((bio.g2i[g] for g in grp["gene_a"].to_list()), dtype=np.int32, count=len(ri))
        gb = np.fromiter((bio.g2i[g] for g in grp["gene_b"].to_list()), dtype=np.int32, count=len(ri))
        hp = np.asarray(bio.w_paralog[ga, gb]).ravel() > 0.0 if bio.w_paralog.nnz else False
        hd = np.asarray(bio.w_diamond[ga, gb]).ravel() > 0.0 if bio.w_diamond.nnz else False
        is_hom_all[ri] |= hp | hd

    keep_mask = (y_all == 1) | is_hom_all

    # Screen-by-screen fitness-matched negative & random/tail negative selection
    screen_pos_orig: list[tuple[str, np.ndarray, dict[int, np.ndarray], np.ndarray, np.ndarray]] = []
    df_scr = train_df.select(["species", "source", "context"]).with_row_index("_ri")

    for (sp, _, _), grp in df_scr.group_by(["species", "source", "context"], maintain_order=True):
        ri = grp["_ri"].to_numpy()
        ys = y_all[ri]
        pos_orig = ri[ys == 1]
        neg_orig = ri[ys == 0]
        if len(pos_orig) == 0 or len(neg_orig) == 0:
            continue

        # Fitness quantile bins on valid single-gene fitness within screen
        fa_s = fa_all[ri]
        fb_s = fb_all[ri]
        valid_f = np.isfinite(fa_s) & np.isfinite(fb_s)
        bin_to_negs: dict[int, np.ndarray] = {}
        pos_bins = np.full(len(pos_orig), -1, dtype=np.int32)

        if valid_f.sum() >= 30:
            flo = np.minimum(fa_s[valid_f], fb_s[valid_f])
            fhi = np.maximum(fa_s[valid_f], fb_s[valid_f])
            q_lo = np.unique(np.quantile(flo, np.linspace(0, 1, 9)[1:-1]))
            q_hi = np.unique(np.quantile(fhi, np.linspace(0, 1, 9)[1:-1]))
            k_mult = len(q_hi) + 1

            all_bins = np.full(len(ri), -1, dtype=np.int32)
            b_val = np.searchsorted(q_lo, flo, side="right") * k_mult + np.searchsorted(q_hi, fhi, side="right")
            all_bins[valid_f] = b_val

            pos_local = np.flatnonzero(ys == 1)
            neg_local = np.flatnonzero(ys == 0)
            pos_bins = all_bins[pos_local]
            neg_bins = all_bins[neg_local]

            # Sample capped fitness-matched negatives per active positive bin
            uniq_pb, pb_counts = np.unique(pos_bins[pos_bins >= 0], return_counts=True)
            for b_id, cnt in zip(uniq_pb, pb_counts):
                cand = neg_orig[neg_bins == b_id]
                if len(cand) == 0:
                    continue
                cap = min(len(cand), max(16, int(cnt) * max_neg_per_pos))
                chosen = rng.choice(cand, size=cap, replace=False) if len(cand) > cap else cand
                keep_mask[chosen] = True
                bin_to_negs[int(b_id)] = chosen

        # Also sample random + epistasis-tail negatives from this screen
        n_rand = min(len(neg_orig), max(64, len(pos_orig) * 4))
        # Include top continuous negative-epistasis non-SL borderline rows + uniform random rows
        epi_neg = neg_epi_z_all[neg_orig]
        n_tail = min(len(neg_orig) // 4, n_rand // 4)
        if n_tail > 4:
            tail_idx = np.argpartition(-np.abs(epi_neg), n_tail)[:n_tail]
            tail_orig = neg_orig[tail_idx]
        else:
            tail_orig = np.zeros(0, dtype=np.int64)
        rand_orig = rng.choice(neg_orig, size=n_rand, replace=False) if len(neg_orig) > n_rand else neg_orig
        scr_rand_pool = np.unique(np.concatenate([tail_orig, rand_orig]))
        keep_mask[scr_rand_pool] = True

        hom_neg_orig = neg_orig[is_hom_all[neg_orig]]
        screen_pos_orig.append((sp, pos_orig, bin_to_negs, pos_bins, scr_rand_pool))
        _ = hom_neg_orig  # already in keep_mask via is_hom_all

    pool_orig_idx = np.flatnonzero(keep_mask)
    orig_to_pool = np.full(len(train_df), -1, dtype=np.int32)
    orig_to_pool[pool_orig_idx] = np.arange(len(pool_orig_idx), dtype=np.int32)

    sub_df = train_df[pool_orig_idx]
    idx_a, idx_b, pair_feats = extract_pair_data(sub_df, universe, graph, swap_ab=False)
    labels = y_all[pool_orig_idx].astype(np.float32)
    neg_epi_z = neg_epi_z_all[pool_orig_idx]

    # Map screen positive -> matched negative arrays into pool indices
    pos_by_sp_lists: dict[str, list[int]] = {}
    mf_neg_for_pos: list[np.ndarray] = []
    rand_neg_for_pos: list[np.ndarray] = []
    pos_pool_to_slot: dict[int, int] = {}

    for sp, pos_orig, bin_to_negs, pos_bins, scr_rand_orig in screen_pos_orig:
        rand_pool_mapped = orig_to_pool[scr_rand_orig]
        bin_mapped = {b: orig_to_pool[arr] for b, arr in bin_to_negs.items()}
        for p_o, b_id in zip(pos_orig, pos_bins):
            p_pool = int(orig_to_pool[p_o])
            slot = len(mf_neg_for_pos)
            pos_pool_to_slot[p_pool] = slot
            pos_by_sp_lists.setdefault(sp, []).append(p_pool)
            mf_cands = bin_mapped.get(int(b_id))
            if mf_cands is None or len(mf_cands) == 0:
                mf_cands = rand_pool_mapped
            mf_neg_for_pos.append(mf_cands)
            rand_neg_for_pos.append(rand_pool_mapped)

    pos_by_species = {sp: np.asarray(v, dtype=np.int32) for sp, v in pos_by_sp_lists.items() if v}

    # Build within-species homolog positive vs homolog negative contrast pairs
    hom_pos_list: list[int] = []
    hom_neg_list: list[int] = []
    sub_sp = sub_df["species"].to_numpy()
    sub_hom = is_hom_all[pool_orig_idx]
    for sp in np.unique(sub_sp):
        m_sp = sub_sp == sp
        hp = np.flatnonzero(m_sp & sub_hom & (labels > 0.5))
        hn = np.flatnonzero(m_sp & sub_hom & (labels < 0.5))
        if len(hp) > 0 and len(hn) > 0:
            reps = max(1, min(6, len(hn) // max(len(hp), 1)))
            for p_i in hp:
                picked_n = rng.choice(hn, size=reps, replace=len(hn) < reps)
                for n_i in picked_n:
                    hom_pos_list.append(int(p_i))
                    hom_neg_list.append(int(n_i))

    homolog_pairs = (
        np.asarray(hom_pos_list, dtype=np.int32),
        np.asarray(hom_neg_list, dtype=np.int32),
    )

    print(
        f"[TrainPool] {len(sub_df):,d} pairs ({int(labels.sum()):,d} pos, "
        f"{int(sub_hom.sum()):,d} homologs) built in {time.perf_counter()-t0:.1f}s"
    )
    return TrainingPool(
        idx_a=idx_a,
        idx_b=idx_b,
        pair_feats=pair_feats,
        labels=labels,
        neg_epi_z=neg_epi_z,
        pos_by_species=pos_by_species,
        mf_neg_for_pos=mf_neg_for_pos,
        rand_neg_for_pos=rand_neg_for_pos,
        pos_pool_to_slot=pos_pool_to_slot,
        homolog_pos_pairs=homolog_pairs,
    )


def sample_epoch_triplets(
    pool: TrainingPool,
    n_triplets: int,
    species_weights: dict[str, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(pos_idx, mf_neg_idx, rand_neg_idx)` indices into `pool`."""
    present_sp = [sp for sp in species_weights if sp in pool.pos_by_species]
    w_sum = sum(species_weights[sp] for sp in present_sp)
    pos_chunks: list[np.ndarray] = []
    for sp in present_sp:
        quota = max(8, int(round(n_triplets * species_weights[sp] / w_sum)))
        sp_pos = pool.pos_by_species[sp]
        picked = rng.choice(sp_pos, size=quota, replace=len(sp_pos) < quota)
        pos_chunks.append(picked)

    pos_sel = np.concatenate(pos_chunks)
    mf_sel = np.empty(len(pos_sel), dtype=np.int32)
    rd_sel = np.empty(len(pos_sel), dtype=np.int32)

    rand_u1 = rng.random(len(pos_sel))
    rand_u2 = rng.random(len(pos_sel))
    for i, p_idx in enumerate(pos_sel):
        slot = pool.pos_pool_to_slot[int(p_idx)]
        m_arr = pool.mf_neg_for_pos[slot]
        r_arr = pool.rand_neg_for_pos[slot]
        mf_sel[i] = m_arr[int(rand_u1[i] * len(m_arr))]
        rd_sel[i] = r_arr[int(rand_u2[i] * len(r_arr))]

    # Inject explicit homolog pos-vs-homolog-neg contrasts so homolog specificity is sharp
    hp, hn = pool.homolog_pos_pairs
    if len(hp) > 0:
        n_hom = min(len(hp), max(64, n_triplets // 10))
        pick_h = rng.choice(len(hp), size=n_hom, replace=len(hp) < n_hom)
        pos_sel = np.concatenate([pos_sel, hp[pick_h]])
        mf_sel = np.concatenate([mf_sel, hn[pick_h]])
        rd_sel = np.concatenate([rd_sel, hn[pick_h]])

    perm = rng.permutation(len(pos_sel))
    return pos_sel[perm], mf_sel[perm], rd_sel[perm]


# ---------------------------------------------------------------------------
# 6. Training, Validation, and Inference Routines
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_batched(
    model: SynLeaFModel,
    graph: TrackGraphData,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    pair_feats: np.ndarray,
    batch_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batched inference over pre-extracted pair tensors."""
    model.eval()
    z, lv, h1, h2, _ = model.encode_graph(graph, compute_vae_loss=False)

    n = len(idx_a)
    logits = np.empty(n, dtype=np.float64)
    epis = np.empty(n, dtype=np.float64)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ta = torch.from_numpy(idx_a[s:e])
        tb = torch.from_numpy(idx_b[s:e])
        tf = torch.from_numpy(pair_feats[s:e])
        lg, ep = model.score_pairs_from_node_reps(z, lv, h1, h2, ta, tb, tf)
        logits[s:e] = lg.numpy().astype(np.float64)
        epis[s:e] = ep.numpy().astype(np.float64)
    return logits, epis


def pretrain_poe_vae(
    model: SynLeaFModel,
    graph: TrackGraphData,
    steps: int = 50,
    batch_genes: int = 2048,
    lr: float = 2e-3,
    seed: int = 42,
) -> None:
    """Stage 1 warmup: self-supervised cross-modal PoE-VAE pretraining strictly on training genes."""
    model.vae.train()
    opt = torch.optim.AdamW(model.vae.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    tr_nodes = graph.train_node_indices.numpy()

    for step in range(steps):
        beta = 0.005 + 0.025 * (step / max(steps - 1, 1))
        pick = rng.choice(tr_nodes, size=min(batch_genes, len(tr_nodes)), replace=False)
        t_idx = torch.from_numpy(pick)
        _, _, _, vae_loss = model.vae(
            graph.x_vae[t_idx],
            graph.present_mask[t_idx],
            compute_loss=True,
            beta=beta,
        )
        opt.zero_grad()
        vae_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.vae.parameters(), 1.0)
        opt.step()


def train_synleaf_track(
    track_name: str,
    universe: dict[str, SpeciesRawBio],
    graph: TrackGraphData,
    pool: TrainingPool,
    val_df: pl.DataFrame,
    species_weights: dict[str, float],
    epochs: int = 16,
    triplets_per_epoch: int = 26_624,
    triplet_batch: int = 1_024,
    seed: int = 42,
) -> tuple[SynLeaFModel, float, dict[str, Any]]:
    """Train SynLeaF end-to-end and select best checkpoint + epistasis blend weight on val."""
    set_seeds(seed)
    t0 = time.perf_counter()
    model = SynLeaFModel(dim=LATENT_DIM, pair_dim=PAIR_FEAT_DIM).to(DEVICE)

    # Stage 1: PoE-VAE warmup on strictly training genes
    pretrain_poe_vae(model, graph, steps=55, batch_genes=2048, lr=2e-3, seed=seed)

    # Pre-extract validation pair features once
    val_ia, val_ib, val_feats = extract_pair_data(val_df, universe, graph, swap_ab=False)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    total_steps = epochs * max(1, math.ceil(triplets_per_epoch / triplet_batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_alpha = 0.25
    best_val_metrics: dict[str, Any] = {}

    tr_nodes_np = graph.train_node_indices.numpy()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        pos_i, mf_i, rd_i = sample_epoch_triplets(pool, triplets_per_epoch, species_weights, rng)

        n_t = len(pos_i)
        running_loss = 0.0
        n_batches = 0

        for s in range(0, n_t, triplet_batch):
            e = min(s + triplet_batch, n_t)
            b_pos = pos_i[s:e]
            b_mf = mf_i[s:e]
            b_rd = rd_i[s:e]
            m = len(b_pos)

            cat_idx = np.concatenate([b_pos, b_mf, b_rd])
            ta = torch.from_numpy(pool.idx_a[cat_idx])
            tb = torch.from_numpy(pool.idx_b[cat_idx])
            tf = torch.from_numpy(pool.pair_feats[cat_idx])
            ty = torch.from_numpy(pool.labels[cat_idx])
            tepi = torch.from_numpy(pool.neg_epi_z[cat_idx])

            # Graph forward pass (PoE-VAE + 2-Layer Inductive RGCN)
            z, lv, h1, h2, _ = model.encode_graph(graph, compute_vae_loss=False)
            logits, pred_epi = model.score_pairs_from_node_reps(z, lv, h1, h2, ta, tb, tf)

            # 1. Binary SL classification loss (pos_weight=1.5 since batch is 1:2 pos:neg)
            bce_loss = F.binary_cross_entropy_with_logits(
                logits,
                ty,
                pos_weight=torch.tensor(1.5, device=DEVICE),
            )

            # 2. Within-screen Matched-Fitness & Random Negative pairwise ranking losses
            lg_pos = logits[:m]
            lg_mf = logits[m : 2 * m]
            lg_rd = logits[2 * m :]
            rank_mf = F.softplus(-(lg_pos - lg_mf)).mean()
            rank_rd = F.softplus(-(lg_pos - lg_rd)).mean()

            # 3. Continuous standardized `-epistasis` Huber + pairwise epistasis ordering loss
            huber_loss = F.huber_loss(pred_epi, tepi, delta=1.0)
            ep_pos, ep_rd = pred_epi[:m], pred_epi[2 * m :]
            te_pos, te_rd = tepi[:m], tepi[2 * m :]
            epi_diff_mask = (te_pos - te_rd) > 0.5
            if epi_diff_mask.any():
                epi_rank = F.softplus(-(ep_pos[epi_diff_mask] - ep_rd[epi_diff_mask])).mean()
            else:
                epi_rank = torch.zeros((), device=DEVICE)

            # 4. Joint Stage-1 PoE-VAE regularization strictly on training genes
            vae_sub = rng.choice(tr_nodes_np, size=min(1024, len(tr_nodes_np)), replace=False)
            t_vidx = torch.from_numpy(vae_sub)
            _, _, _, vae_reg = model.vae(
                graph.x_vae[t_vidx],
                graph.present_mask[t_vidx],
                compute_loss=True,
                beta=0.03,
            )

            loss = (
                bce_loss
                + 0.85 * rank_mf
                + 0.55 * rank_rd
                + 0.35 * huber_loss
                + 0.15 * epi_rank
                + 0.10 * vae_reg
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            running_loss += float(loss.item())
            n_batches += 1

        # Validate every 2 epochs (and final epoch)
        if epoch % 2 == 0 or epoch == epochs:
            val_logits, val_epis = predict_batched(model, graph, val_ia, val_ib, val_feats)
            best_ep_alpha = 0.25
            best_ep_sel = -1.0
            best_ep_res: dict[str, Any] = {}
            for alpha in (0.0, 0.20, 0.35, 0.50):
                blended = val_logits + alpha * val_epis
                res = evaluate_dataframe(val_df, blended)
                hl = res["headline"]
                np_au = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
                sel = 0.50 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.15 * np_au
                if sel > best_ep_sel:
                    best_ep_sel = sel
                    best_ep_alpha = alpha
                    best_ep_res = res

            hl = best_ep_res["headline"]
            print(
                f"[{track_name} Ep {epoch:02d}/{epochs:02d}] loss={running_loss/max(n_batches,1):.4f} | "
                f"val AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} NonPara={hl['nonpara_auroc']:.4f} "
                f"Lift1%={hl['lift_1pct']:.2f}x rho={hl['spearman']:.4f} (alpha={best_ep_alpha:.2f}, {time.perf_counter()-ep_t0:.1f}s)"
            )
            if best_ep_sel > best_score:
                best_score = best_ep_sel
                best_alpha = best_ep_alpha
                best_val_metrics = best_ep_res
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    print(f"[{track_name}] Finished training in {time.perf_counter()-t0:.1f}s | best_alpha={best_alpha:.2f}")
    return model, best_alpha, best_val_metrics


def evaluate_dataframe(df: pl.DataFrame, pred_arr: np.ndarray) -> dict[str, Any]:
    """Evaluate predictions aligned to arbitrary validation DataFrame (supports custom xs_val)."""
    # When df matches an official split (`val`), delegate directly to `sl.eval.evaluate`
    from sl.eval import HEADLINE_SPECIES as HL_SP, _eval_screen, _weighted_avg

    pred_arr = np.asarray(pred_arr, dtype=np.float64)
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
    sp_sum: dict[str, dict[str, float]] = {}
    for sp, s_list in sorted(by_species.items()):
        sp_sum[sp] = {m: _weighted_avg([(r[m], np.sqrt(r["pos"])) for r in s_list]) for m in metrics}
        sp_sum[sp]["n_screens"] = len(s_list)
        sp_sum[sp]["pos"] = int(sum(r["pos"] for r in s_list))

    present_hl = [sp for sp in HL_SP if sp in sp_sum]
    target_sp = present_hl if present_hl else list(sp_sum.keys())
    headline = {
        m: float(np.nanmean([sp_sum[sp][m] for sp in target_sp])) if target_sp else float("nan")
        for m in metrics
    }
    return {"headline": headline, "species": sp_sum}


def split_xspecies_train_cv3(xtr: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Partition `xspecies_train` into double-family-disjoint `(xs_tr, xs_val)` splits (zero human)."""
    gene_fam = (
        pl.concat(
            [
                xtr.select(["species", pl.col("gene_a").alias("gene"), pl.col("fam_a").alias("fam")]),
                xtr.select(["species", pl.col("gene_b").alias("gene"), pl.col("fam_b").alias("fam")]),
            ]
        )
        .unique()
    )
    fam_sizes = gene_fam.group_by(["species", "fam"]).len()
    giant = {
        (r["species"], r["fam"])
        for r in fam_sizes.filter(pl.col("len") > 100).iter_rows(named=True)
    }

    uniq_sf = fam_sizes.select(["species", "fam"])
    sp_list = uniq_sf["species"].to_list()
    fm_list = uniq_sf["fam"].to_list()
    is_val = []
    for sp, fm in zip(sp_list, fm_list):
        if (sp, fm) in giant:
            is_val.append(False)
        else:
            h = int(hashlib.blake2b(f"synleaf_xs_val|{sp}|{fm}".encode(), digest_size=8).hexdigest(), 16) % 100
            is_val.append(h >= 82)  # 18% families -> ~3.2% double-disjoint validation pairs (~100k rows)

    fam_split = pl.DataFrame({"species": sp_list, "fam": fm_list, "is_val": is_val})
    fa_map = fam_split.rename({"fam": "fam_a", "is_val": "val_a"})
    fb_map = fam_split.rename({"fam": "fam_b", "is_val": "val_b"})

    joined = xtr.join(fa_map, on=["species", "fam_a"], how="left").join(
        fb_map, on=["species", "fam_b"], how="left"
    )
    xs_tr = joined.filter((~pl.col("val_a")) & (~pl.col("val_b"))).drop(["val_a", "val_b"])
    xs_val = joined.filter(pl.col("val_a") & pl.col("val_b")).drop(["val_a", "val_b"])

    tr_fams = set(zip(xs_tr["species"].to_list(), xs_tr["fam_a"].to_list())) | set(
        zip(xs_tr["species"].to_list(), xs_tr["fam_b"].to_list())
    )
    va_fams = set(zip(xs_val["species"].to_list(), xs_val["fam_a"].to_list())) | set(
        zip(xs_val["species"].to_list(), xs_val["fam_b"].to_list())
    )
    assert tr_fams.isdisjoint(va_fams), "Family overlap detected in xspecies internal split!"
    return xs_tr, xs_val


def verify_symmetry(
    model: SynLeaFModel,
    df_sample: pl.DataFrame,
    universe: dict[str, SpeciesRawBio],
    graph: TrackGraphData,
    alpha: float,
) -> float:
    """Verify exact pair-order invariance: `score(A, B) == score(B, A)`."""
    ia_ab, ib_ab, f_ab = extract_pair_data(df_sample, universe, graph, swap_ab=False)
    ia_ba, ib_ba, f_ba = extract_pair_data(df_sample, universe, graph, swap_ab=True)
    lg_ab, ep_ab = predict_batched(model, graph, ia_ab, ib_ab, f_ab)
    lg_ba, ep_ba = predict_batched(model, graph, ia_ba, ib_ba, f_ba)
    s_ab = lg_ab + alpha * ep_ab
    s_ba = lg_ba + alpha * ep_ba
    max_diff = float(np.max(np.abs(s_ab - s_ba)))
    assert max_diff < 1e-5, f"Symmetry violation: max |score(A,B) - score(B,A)| = {max_diff}"
    return max_diff


def format_metrics_summary(tag: str, res: dict[str, Any]) -> str:
    hl = res["headline"]
    lines = [
        f"=== {tag} ===",
        (
            f"  HEADLINE : AUROC={hl['auroc']:.4f} | MF-AUROC={hl['mf_auroc']:.4f} | "
            f"NonPara={hl['nonpara_auroc']:.4f} | Lift@1%={hl['lift_1pct']:.2f}x | "
            f"Spearman={hl['spearman']:.4f}"
        ),
    ]
    if "auroc_ci95" in hl:
        ci = hl["auroc_ci95"]
        lines[-1] += f" | CI95=[{ci[0]:.4f}, {ci[1]:.4f}]"
    for sp, d in sorted(res.get("species", {}).items()):
        lines.append(
            f"  {sp:8s} : AUROC={d['auroc']:.4f} | MF-AUROC={d['mf_auroc']:.4f} | "
            f"NonPara={d['nonpara_auroc']:.4f} | Lift@1%={d['lift_1pct']:.2f}x | "
            f"Spearman={d['spearman']:.4f} (pos={d['pos']:,d}, screens={d['n_screens']})"
        )
    return "\n".join(lines)


def main() -> None:
    t_start = time.perf_counter()
    set_seeds(42)

    print("Loading SLB 1 splits...")
    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")

    assert "human" not in xtr_df["species"].unique().to_list(), "Human found in xspecies_train!"

    universe = load_bio_universe(
        {
            "train": tr_df,
            "val": va_df,
            "test": te_df,
            "xspecies_train": xtr_df,
            "xspecies_test": xte_df,
        }
    )

    # =========================================================================
    # TRACK 1: SLB 1 Strict CV3 (Unified Multi-Species PoE-VAE + RGCN)
    # =========================================================================
    print("\n--- Track 1: SLB 1 Strict CV3 ---")
    cv3_graph = build_track_graph(universe, train_df=tr_df, active_species=ALL_SPECIES, seed=42)
    cv3_pool = build_training_pool(tr_df, universe, cv3_graph, max_neg_per_pos=7, seed=42)

    cv3_sp_weights = {
        "human": 0.36,
        "scer": 0.30,
        "spom": 0.27,
        "bsub": 0.03,
        "cele": 0.02,
        "dmel": 0.01,
        "mmus": 0.01,
    }
    cv3_model, cv3_alpha, _ = train_synleaf_track(
        track_name="CV3",
        universe=universe,
        graph=cv3_graph,
        pool=cv3_pool,
        val_df=va_df,
        species_weights=cv3_sp_weights,
        epochs=16,
        triplets_per_epoch=26_624,
        triplet_batch=1_024,
        seed=42,
    )

    sym_cv3 = verify_symmetry(cv3_model, te_df.head(2048), universe, cv3_graph, cv3_alpha)
    print(f"[CV3] Verified strict symmetry: max |score(A,B) - score(B,A)| = {sym_cv3:.2e}")

    # Official evaluation on CV3 val and CV3 test
    va_ia, va_ib, va_f = extract_pair_data(va_df, universe, cv3_graph, swap_ab=False)
    va_lg, va_ep = predict_batched(cv3_model, cv3_graph, va_ia, va_ib, va_f)
    va_preds = va_lg + cv3_alpha * va_ep
    assert np.isfinite(va_preds).all() and va_preds.std() > 1e-6
    cv3_val_res = evaluate(va_preds, split="val", boot=0)
    print(format_metrics_summary("SLB 1 CV3 VAL", cv3_val_res))

    te_ia, te_ib, te_f = extract_pair_data(te_df, universe, cv3_graph, swap_ab=False)
    te_lg, te_ep = predict_batched(cv3_model, cv3_graph, te_ia, te_ib, te_f)
    te_preds = te_lg + cv3_alpha * te_ep
    assert np.isfinite(te_preds).all() and te_preds.std() > 1e-6
    cv3_test_res = evaluate(te_preds, split="test", boot=50)
    print(format_metrics_summary("SLB 1 CV3 TEST", cv3_test_res))

    cv3_notes = (
        "Dual-stage SynLeaF: Stage-1 Gaussian PoE-VAE over 64d cross-species modalities "
        "(esmc_6b, go_svd, domain_svd, harrier_0p6b) with modality dropout & unimodal distillation; "
        "Stage-2 2-layer inductive RGCN over sparse PPI + STRING graphs + symmetric token cross-attention, "
        "bilinear interaction, and structural topology head trained with fitness-matched hard negatives on SLB 1 CV3."
    )
    cv3_path = save_result(
        "synleaf",
        cv3_test_res,
        family="PoE-VAE + RGCN",
        year="2026",
        paper="SynLeaF (arXiv Mar 2026)",
        notes=cv3_notes,
        track="cv3",
    )
    print(f"[CV3] Saved -> {cv3_path}")

    # =========================================================================
    # TRACK 2: SLB 1 Zero-Shot Cross-Species (Non-Human Train -> Human Test)
    # =========================================================================
    print("\n--- Track 2: SLB 1 Cross-Species (Zero-Shot Human) ---")
    xs_tr, xs_val = split_xspecies_train_cv3(xtr_df)
    print(f"[XSpecies] Strict family-disjoint split: xs_tr={len(xs_tr):,d} rows, xs_val={len(xs_val):,d} rows (zero human)")

    # Fit modality SVDs & normalizers strictly on non-human `xs_tr` genes (air-gapped from human during training)
    non_human_sp = tuple(sp for sp in ALL_SPECIES if sp != "human")
    xs_projectors, xs_tr_genes = fit_modality_projectors(
        universe, train_df=xs_tr, fit_species=non_human_sp, seed=101
    )
    xs_train_graph = assemble_graph_from_projectors(
        universe, projectors=xs_projectors, active_species=non_human_sp, train_genes_by_sp=xs_tr_genes
    )
    xs_pool = build_training_pool(xs_tr, universe, xs_train_graph, max_neg_per_pos=7, seed=101)

    xs_sp_weights = {
        "scer": 0.44,
        "spom": 0.40,
        "bsub": 0.06,
        "cele": 0.05,
        "dmel": 0.03,
        "mmus": 0.02,
    }
    xs_model, xs_alpha, xs_val_res = train_synleaf_track(
        track_name="XSpecies",
        universe=universe,
        graph=xs_train_graph,
        pool=xs_pool,
        val_df=xs_val,
        species_weights=xs_sp_weights,
        epochs=16,
        triplets_per_epoch=24_576,
        triplet_batch=1_024,
        seed=101,
    )
    print(format_metrics_summary("SLB 1 X-SPECIES INTERNAL VAL (NON-HUMAN)", xs_val_res))

    # Inductively project human modalities + human PPI/STRING graph using strictly non-human projectors
    xs_human_graph = assemble_graph_from_projectors(
        universe, projectors=xs_projectors, active_species=("human",), train_genes_by_sp=None
    )
    sym_xs = verify_symmetry(xs_model, xte_df.head(2048), universe, xs_human_graph, xs_alpha)
    print(f"[XSpecies] Verified strict symmetry: max |score(A,B) - score(B,A)| = {sym_xs:.2e}")

    xte_ia, xte_ib, xte_f = extract_pair_data(xte_df, universe, xs_human_graph, swap_ab=False)
    xte_lg, xte_ep = predict_batched(xs_model, xs_human_graph, xte_ia, xte_ib, xte_f)
    xte_preds = xte_lg + xs_alpha * xte_ep
    assert np.isfinite(xte_preds).all() and xte_preds.std() > 1e-6
    xs_test_res = evaluate(xte_preds, split="xspecies_test", boot=50)
    print(format_metrics_summary("SLB 1 X-SPECIES ZERO-SHOT HUMAN TEST", xs_test_res))

    xs_notes = (
        "Zero-shot human transfer trained strictly on non-human SLB 1 xspecies_train: "
        "cross-species aligned PoE-VAE (esmc_6b, go_svd, domain_svd, harrier_0p6b fit strictly on non-human genes) "
        "+ inductive 2-layer RGCN over species-specific PPI/STRING graphs + symmetric cross-encoder."
    )
    xs_path = save_result(
        "synleaf",
        xs_test_res,
        family="PoE-VAE + RGCN",
        year="2026",
        paper="SynLeaF (arXiv Mar 2026)",
        notes=xs_notes,
        track="xspecies",
    )
    print(f"[XSpecies] Saved -> {xs_path}")
    print(f"\nTotal SynLeaF runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
