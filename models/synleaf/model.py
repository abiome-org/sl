"""SynLeaF dual-stage multimodal PoE-VAE and inductive R-GCN architecture (pure PyTorch).

Faithful to SynLeaF (arXiv:2603.22369) adapted for multi-species, orthogroup-disjoint (CV3)
synthetic lethality prediction:
  - Multimodal gene store + clean SL-free 5-relation biological KG
    (`ppi`, `string`, `paralog`, `diamond`, `func`).
  - `OmicsPoEEncoder`: per-modality raw encoders (no lossy SVD compression) feeding an
    M x M self-VAE / cross-VAE matrix with exact Gaussian Product-of-Experts fusion,
    modality dropout, and Stage-1a unsupervised reconstruction + unimodal distillation.
  - `InductiveKGEncoder`: 2-layer pure-PyTorch R-GCN over sparse relation-normalized
    adjacencies initialized from ID-free KG structural profiles and Stage-1a PoE latents.
  - `SynLeaFModel`: Stage-1 unimodal teachers (`only_omics`, `only_kg`), Stage-2 frozen-teacher
    feature-level knowledge distillation (`UMT`), and modality-completeness-gated `UMT`/`UME`
    adaptive prediction with symmetric pair heads and cancer cell-line multi-omics context.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import ALL_SPECIES
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_pair_edges,
)

MODALITY_NAMES: tuple[str, ...] = ("esmc", "harrier", "go_svd", "dom_svd", "expr")
MODALITY_DIMS: tuple[int, ...] = (2560, 1024, 64, 64, 128)
UNIVERSAL_MOD_IDX: tuple[int, ...] = (0, 1)
LOCAL_MOD_IDX: tuple[int, ...] = (2, 3, 4)

RELATIONS: tuple[str, ...] = ("ppi", "string", "paralog", "diamond", "func")
NUM_RELATIONS = len(RELATIONS)
KG_STRUCT_DIM = 5 * NUM_RELATIONS + 6  # 31 ID-free structural & ontology richness features
PAIR_KG_DIM = 14

EXPR_MAP: dict[str, str] = {
    "human": "expr_gtex",
    "scer": "expr_scer_ymc",
    "spom": "expr_spom_cc",
    "bsub": "expr_bsub_growth",
    "cele": "expr_cele_modencode",
    "dmel": "expr_dmel_fca",
    "mmus": "expr_mmus_tissue",
}


def _pad_or_trim(arr: np.ndarray, n: int, dim: int) -> np.ndarray:
    """Align raw embedding matrix to exact shape `(n, dim)` without lossy projection."""
    out = np.zeros((n, dim), dtype=np.float32)
    if arr.size == 0 or arr.shape[0] != n or arr.shape[1] == 0:
        return out
    clean = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    k = min(dim, clean.shape[1])
    out[:, :k] = clean[:, :k]
    return out


def _edges_to_csr(
    n: int,
    g2i: dict[str, int],
    edges: dict[tuple[str, str], float],
) -> sp_mat.csr_matrix:
    """Convert undirected weighted edge dict to symmetric `(n, n)` CSR matrix."""
    r: list[int] = []
    c: list[int] = []
    v: list[float] = []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            wf = float(w)
            r.extend((ia, ib))
            c.extend((ib, ia))
            v.extend((wf, wf))
    if not r:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    mat = sp_mat.csr_matrix((np.asarray(v, dtype=np.float32), (r, c)), shape=(n, n), dtype=np.float32)
    mat.sum_duplicates()
    return mat


def _row_norm_and_unit(a: sp_mat.csr_matrix) -> tuple[sp_mat.csr_matrix, sp_mat.csr_matrix]:
    """Return row-stochastic R-GCN transition matrix `D^-1 A` and L2-row-normalized matrix."""
    if a.nnz == 0:
        z = sp_mat.csr_matrix(a.shape, dtype=np.float32)
        return z, z
    wdeg = np.asarray(a.sum(axis=1)).ravel()
    inv_d = np.where(wdeg > 1e-8, 1.0 / np.maximum(wdeg, 1e-8), 0.0).astype(np.float32)
    a_row = (sp_mat.diags(inv_d) @ a).tocsr().astype(np.float32)

    l2 = np.sqrt(np.asarray(a.power(2).sum(axis=1)).ravel())
    inv_l2 = np.where(l2 > 1e-8, 1.0 / np.maximum(l2, 1e-8), 0.0).astype(np.float32)
    u = (sp_mat.diags(inv_l2) @ a).tocsr().astype(np.float32)
    return a_row, u


def _set_ic(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
    """Build IC-weighted gene-by-term matrix and per-gene IC mass."""
    n = len(genes)
    t2i: dict[str, int] = {}
    r: list[int] = []
    c: list[int] = []
    for gi, g in enumerate(genes):
        for t in gsets.get(g, ()):
            ti = t2i.get(t)
            if ti is None:
                ti = len(t2i)
                t2i[t] = ti
            r.append(gi)
            c.append(ti)
    if not r:
        return sp_mat.csr_matrix((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)
    m = sp_mat.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, len(t2i)))
    ic = -np.log((np.asarray(m.sum(axis=0)).ravel() + 1.0) / (n + 1.0)).astype(np.float32)
    w = m.multiply(ic).tocsr()
    return w, np.asarray(w.sum(axis=1)).ravel().astype(np.float32)


def _build_functional_graph(
    n: int,
    w_go: sp_mat.csr_matrix,
    w_cpx: sp_mat.csr_matrix,
    w_rea: sp_mat.csr_matrix,
    top_k: int = 15,
    min_sim: float = 0.15,
    max_term_df: int = 200,
) -> sp_mat.csr_matrix:
    """Build sparse symmetric shared-functional-annotation KG edges (strictly SL-free)."""
    blocks: list[sp_mat.csr_matrix] = []
    for mat, mult in ((w_go, 1.0), (w_cpx, 2.0), (w_rea, 1.5)):
        if mat.nnz == 0:
            continue
        df = np.asarray((mat > 0).sum(axis=0)).ravel()
        keep = (df >= 2) & (df <= max_term_df)
        if keep.any():
            blocks.append(mat[:, keep].multiply(mult).tocsr())
    if not blocks:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)

    w = sp_mat.hstack(blocks, format="csr").astype(np.float32)
    norms = np.sqrt(np.asarray(w.power(2).sum(axis=1)).ravel())
    inv_n = np.where(norms > 1e-6, 1.0 / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
    w = (sp_mat.diags(inv_n) @ w).tocsr()
    wt = w.T.tocsr()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for s0 in range(0, n, 2048):
        s1 = min(n, s0 + 2048)
        blk = (w[s0:s1] @ wt).tocsr()
        for i in range(s1 - s0):
            gi = s0 + i
            a, b = blk.indptr[i], blk.indptr[i + 1]
            if a == b:
                continue
            ci = blk.indices[a:b]
            vi = blk.data[a:b]
            mask = (ci != gi) & (vi >= min_sim)
            ci = ci[mask]
            vi = vi[mask]
            if len(ci) == 0:
                continue
            if len(ci) > top_k:
                top = np.argpartition(vi, -top_k)[-top_k:]
                ci, vi = ci[top], vi[top]
            rows.append(np.full(len(ci), gi, dtype=np.int32))
            cols.append(ci.astype(np.int32))
            vals.append(vi.astype(np.float32))
    if not rows:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)

    a_mat = sp_mat.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float32,
    )
    return a_mat.maximum(a_mat.T).tocsr()


def _compute_kg_structural_profile(
    n: int,
    raw_adjs: dict[str, sp_mat.csr_matrix],
    w_go: tuple[sp_mat.csr_matrix, np.ndarray],
    w_cpx: tuple[sp_mat.csr_matrix, np.ndarray],
    w_rea: tuple[sp_mat.csr_matrix, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ID-free, species-invariant KG structural node profile `(n, 31)` and neighbor mask."""
    cols: list[np.ndarray] = []
    any_nbr = np.zeros(n, dtype=np.float32)

    for rel in RELATIONS:
        adj = raw_adjs[rel]
        if adj.nnz == 0:
            z = np.zeros(n, dtype=np.float32)
            cols.extend((z, z, z, z, z))
            continue
        bin_adj = adj.copy()
        bin_adj.data = np.ones_like(bin_adj.data)
        deg = np.asarray(bin_adj.sum(axis=1)).ravel().astype(np.float32)
        wdeg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
        maxw = np.asarray(adj.max(axis=1).toarray()).ravel().astype(np.float32)
        two_hop = np.asarray(bin_adj @ deg).ravel().astype(np.float32)
        has_e = (deg > 0).astype(np.float32)
        any_nbr = np.maximum(any_nbr, has_e)
        cols.extend((
            np.log1p(deg),
            np.log1p(wdeg),
            maxw,
            np.log1p(two_hop),
            has_e,
        ))

    for w_mat, rsum in (w_go, w_cpx, w_rea):
        if w_mat.nnz == 0:
            z = np.zeros(n, dtype=np.float32)
            cols.extend((z, z))
        else:
            cnt = np.diff(w_mat.indptr).astype(np.float32)
            cols.extend((np.log1p(cnt), np.log1p(np.maximum(rsum, 0.0))))

    feat = np.column_stack(cols).astype(np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat, any_nbr


def _ic_jac_chunked(
    w: sp_mat.csr_matrix,
    rsum: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk: int = 131_072,
) -> np.ndarray:
    """Compute IC-weighted Jaccard similarity in memory-bounded chunks."""
    n = len(ia)
    out = np.zeros(n, dtype=np.float32)
    if w.nnz == 0 or n == 0:
        return out
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        a_sl, b_sl = ia[s0:s1], ib[s0:s1]
        inter = np.asarray(w[a_sl].minimum(w[b_sl]).sum(axis=1)).ravel().astype(np.float32)
        denom = np.maximum(rsum[a_sl] + rsum[b_sl] - inter, 1e-6)
        out[s0:s1] = inter / denom
    return out


def _sparse_dot_chunked(
    u: sp_mat.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk: int = 131_072,
) -> np.ndarray:
    """Compute row-wise dot product `u[ia] . u[ib]` in memory-bounded chunks."""
    n = len(ia)
    out = np.zeros(n, dtype=np.float32)
    if u.nnz == 0 or n == 0:
        return out
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        out[s0:s1] = np.asarray(u[ia[s0:s1]].multiply(u[ib[s0:s1]]).sum(axis=1)).ravel().astype(np.float32)
    return out


def _sparse_lookup_chunked(
    mat: sp_mat.csr_matrix,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk: int = 262_144,
) -> np.ndarray:
    """Vectorized CSR entry lookup `mat[ia, ib]` in chunks."""
    n = len(ia)
    out = np.zeros(n, dtype=np.float32)
    if mat.nnz == 0 or n == 0:
        return out
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        out[s0:s1] = np.asarray(mat[ia[s0:s1], ib[s0:s1]]).ravel().astype(np.float32)
    return out


def csr_to_torch_coo(mat: sp_mat.csr_matrix, n_padded: int, device: torch.device) -> torch.Tensor | None:
    """Convert `(n, n)` CSR matrix into `(n_padded, n_padded)` coalesced PyTorch sparse COO tensor."""
    if mat.nnz == 0:
        return None
    coo = mat.tocoo()
    indices = np.vstack((coo.row, coo.col)).astype(np.int64, copy=False)
    idx_t = torch.from_numpy(indices).to(device=device)
    val_t = torch.from_numpy(coo.data.astype(np.float32, copy=False)).to(device=device)
    return torch.sparse_coo_tensor(idx_t, val_t, size=(n_padded, n_padded), dtype=torch.float32, device=device).coalesce()


class SynLeaFStore:
    """Multi-species full-resolution gene modality store + clean SL-free 5-relation KG."""

    def __init__(self, species: tuple[str, ...] = ALL_SPECIES) -> None:
        self.sp: dict[str, dict] = {}
        for sp in species:
            views = ["esmc_6b", "harrier_0p6b", "go_svd", "domain_svd"]
            if sp in EXPR_MAP:
                views.append(EXPR_MAP[sp])
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            g2i = {g: i for i, g in enumerate(genes)}
            n = len(genes)

            esmc = _pad_or_trim(embs.get("esmc_6b", np.empty((0, 0), dtype=np.float32)), n, MODALITY_DIMS[0])
            harrier = _pad_or_trim(embs.get("harrier_0p6b", np.empty((0, 0), dtype=np.float32)), n, MODALITY_DIMS[1])
            go_svd = _pad_or_trim(embs.get("go_svd", np.empty((0, 0), dtype=np.float32)), n, MODALITY_DIMS[2])
            dom_svd = _pad_or_trim(embs.get("domain_svd", np.empty((0, 0), dtype=np.float32)), n, MODALITY_DIMS[3])
            expr = _pad_or_trim(embs.get(EXPR_MAP.get(sp, ""), np.empty((0, 0), dtype=np.float32)), n, MODALITY_DIMS[4])

            w_go = _set_ic(genes, load_gene_sets(sp, "go_prop"))
            w_cpx = _set_ic(genes, load_gene_sets(sp, "complexes"))
            w_rea = _set_ic(genes, load_gene_sets(sp, "reactome"))

            raw_adjs: dict[str, sp_mat.csr_matrix] = {
                "ppi": _edges_to_csr(n, g2i, load_pair_edges(sp, "ppi")),
                "string": _edges_to_csr(n, g2i, load_pair_edges(sp, "string")),
                "paralog": _edges_to_csr(n, g2i, load_pair_edges(sp, "paralog")),
                "diamond": _edges_to_csr(n, g2i, load_pair_edges(sp, "diamond")),
                "func": _build_functional_graph(n, w_go[0], w_cpx[0], w_rea[0]),
            }
            norm_adjs: dict[str, sp_mat.csr_matrix] = {}
            u_adjs: dict[str, sp_mat.csr_matrix] = {}
            for rel, adj in raw_adjs.items():
                norm_adjs[rel], u_adjs[rel] = _row_norm_and_unit(adj)

            kg_struct, kg_has_nbr = _compute_kg_structural_profile(n, raw_adjs, w_go, w_cpx, w_rea)

            self.sp[sp] = {
                "genes": genes,
                "g2i": g2i,
                "n": n,
                "raw_mods": (esmc, harrier, go_svd, dom_svd, expr),
                "raw_adjs": raw_adjs,
                "norm_adjs": norm_adjs,
                "u_adjs": u_adjs,
                "w_go": w_go,
                "w_cpx": w_cpx,
                "w_rea": w_rea,
                "kg_struct": kg_struct,
                "kg_has_nbr": kg_has_nbr,
            }


@dataclass
class SpeciesGeneBundle:
    """Fold-standardized per-species gene tensors (last row `n` is an all-zero `<PAD>` entry)."""

    n: int
    mods: tuple[np.ndarray, ...]
    mask: np.ndarray
    kg_struct: np.ndarray
    kg_has_nbr: np.ndarray
    train_idx: np.ndarray


@dataclass
class SpeciesDeviceBundle:
    """GPU/CPU-resident tensors for one species during training or inference."""

    n: int
    mods: tuple[torch.Tensor, ...]
    mask: torch.Tensor
    kg_struct: torch.Tensor
    kg_has_nbr: torch.Tensor
    adjs: tuple[torch.Tensor | None, ...]


@dataclass
class PairPack:
    """Pre-indexed, leak-free pairwise arrays aligned to dataframe rows."""

    n: int
    species_names: tuple[str, ...]
    sp_id: np.ndarray
    ia: np.ndarray
    ib: np.ndarray
    pair_kg: np.ndarray
    cell_pair: np.ndarray
    cell_row: np.ndarray


def _fit_mean_std(mat: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit per-column standardization strictly on present training rows."""
    if int(present.sum()) < 16:
        return None
    sub = mat[present]
    mu = sub.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(sub.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32)
    return mu, sd


def _apply_standardize(mat: np.ndarray, present: np.ndarray, stats: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Standardize present rows only, keeping missing rows at exact zero."""
    out = np.zeros_like(mat, dtype=np.float32)
    if not present.any():
        return out
    if stats is None:
        out[present] = np.clip(mat[present], -6.0, 6.0)
    else:
        mu, sd = stats
        out[present] = np.clip((mat[present] - mu) / sd, -6.0, 6.0)
    return out


def prepare_fold_gene_views(
    store: SynLeaFStore,
    tr_df: pl.DataFrame,
    active_species: list[str],
    universal_only: bool,
) -> dict[str, SpeciesGeneBundle]:
    """Standardize full raw modalities & KG profiles strictly on training-orthogroup genes."""
    tr_idx_by_sp: dict[str, np.ndarray] = {}
    for sp in tr_df["species"].unique().to_list():
        if sp not in store.sp:
            continue
        sub = tr_df.filter(pl.col("species") == sp)
        gs = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
        g2i = store.sp[sp]["g2i"]
        idx = sorted(g2i[g] for g in gs if g in g2i)
        if idx:
            tr_idx_by_sp[sp] = np.asarray(idx, dtype=np.int64)

    # Fit shared cross-species standardization for universal modalities (esmc, harrier) strictly on train genes
    univ_stats: dict[int, tuple[np.ndarray, np.ndarray] | None] = {}
    for mi in UNIVERSAL_MOD_IDX:
        rows_fit: list[np.ndarray] = []
        for sp, idx in tr_idx_by_sp.items():
            raw = store.sp[sp]["raw_mods"][mi][idx]
            pres = np.linalg.norm(raw, axis=1) > 1e-4
            if pres.any():
                rows_fit.append(raw[pres])
        if rows_fit:
            stacked = np.vstack(rows_fit)
            univ_stats[mi] = _fit_mean_std(stacked, np.ones(len(stacked), dtype=bool))
        else:
            univ_stats[mi] = None

    # Fit shared standardization for species-invariant KG structural profiles strictly on train genes
    struct_fit = [store.sp[sp]["kg_struct"][idx] for sp, idx in tr_idx_by_sp.items()]
    if struct_fit:
        st_stack = np.vstack(struct_fit)
        kg_struct_stats = _fit_mean_std(st_stack, np.ones(len(st_stack), dtype=bool))
    else:
        kg_struct_stats = None

    bundles: dict[str, SpeciesGeneBundle] = {}
    for sp in active_species:
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        n = sd["n"]
        tr_idx = tr_idx_by_sp.get(sp, np.empty(0, dtype=np.int64))

        mods_padded: list[np.ndarray] = []
        mask = np.zeros((n + 1, len(MODALITY_NAMES)), dtype=np.float32)

        for mi, dim in enumerate(MODALITY_DIMS):
            raw = sd["raw_mods"][mi]
            if universal_only and mi in LOCAL_MOD_IDX:
                arr = np.zeros((n + 1, dim), dtype=np.float32)
                mods_padded.append(arr)
                continue

            pres = np.linalg.norm(raw, axis=1) > 1e-4
            if mi in UNIVERSAL_MOD_IDX:
                stats = univ_stats[mi]
            else:
                # Species-local SVD modality: standardize strictly on this species's train genes
                if len(tr_idx) >= 16:
                    stats = _fit_mean_std(raw[tr_idx], pres[tr_idx])
                else:
                    stats = None
            std_arr = _apply_standardize(raw, pres, stats)
            arr = np.zeros((n + 1, dim), dtype=np.float32)
            arr[:n] = std_arr
            mods_padded.append(arr)
            mask[:n, mi] = pres.astype(np.float32)

        kg_st = np.zeros((n + 1, KG_STRUCT_DIM), dtype=np.float32)
        kg_st[:n] = _apply_standardize(sd["kg_struct"], np.ones(n, dtype=bool), kg_struct_stats)
        kg_nbr = np.zeros(n + 1, dtype=np.float32)
        kg_nbr[:n] = sd["kg_has_nbr"]

        bundles[sp] = SpeciesGeneBundle(
            n=n,
            mods=tuple(mods_padded),
            mask=mask,
            kg_struct=kg_st,
            kg_has_nbr=kg_nbr,
            train_idx=tr_idx,
        )
    return bundles


def bundle_to_device(
    sp: str,
    store: SynLeaFStore,
    bundle: SpeciesGeneBundle,
    device: torch.device,
) -> SpeciesDeviceBundle:
    """Move a species's standardized gene features and sparse R-GCN adjacencies to `device`."""
    n_pad = bundle.n + 1
    sd = store.sp[sp]
    adjs = tuple(csr_to_torch_coo(sd["norm_adjs"][rel], n_pad, device) for rel in RELATIONS)
    return SpeciesDeviceBundle(
        n=bundle.n,
        mods=tuple(torch.from_numpy(m).to(device=device) for m in bundle.mods),
        mask=torch.from_numpy(bundle.mask).to(device=device),
        kg_struct=torch.from_numpy(bundle.kg_struct).to(device=device),
        kg_has_nbr=torch.from_numpy(bundle.kg_has_nbr).to(device=device),
        adjs=adjs,
    )


def extract_pair_pack(
    df: pl.DataFrame,
    store: SynLeaFStore,
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> PairPack:
    """Extract strictly symmetric, leak-free pair indices, KG topology, and human cell context."""
    n = len(df)
    species_names = tuple(sorted(store.sp.keys()))
    sp2id = {sp: i for i, sp in enumerate(species_names)}

    sp_id = np.full(n, -1, dtype=np.int16)
    ia = np.zeros(n, dtype=np.int32)
    ib = np.zeros(n, dtype=np.int32)
    pair_kg = np.zeros((n, PAIR_KG_DIM), dtype=np.float32)
    cell_pair = np.zeros((n, 1 if universal_only else HumanCellContext.PAIR_DIM), dtype=np.float32)
    cell_row = np.zeros(n, dtype=np.int32)

    if n == 0:
        return PairPack(n=0, species_names=species_names, sp_id=sp_id, ia=ia, ib=ib, pair_kg=pair_kg, cell_pair=cell_pair, cell_row=cell_row)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        sd = store.sp[sp]
        n_sp = sd["n"]
        g2i = sd["g2i"]
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()

        ia_sp = np.fromiter((g2i.get(g, n_sp) for g in ga), dtype=np.int32, count=len(ga))
        ib_sp = np.fromiter((g2i.get(g, n_sp) for g in gb), dtype=np.int32, count=len(gb))
        sp_id[rows] = sp2id[sp]
        ia[rows] = ia_sp
        ib[rows] = ib_sp

        valid = (ia_sp < n_sp) & (ib_sp < n_sp)
        if valid.any():
            vi = np.flatnonzero(valid)
            r_ok = rows[vi]
            a_v = ia_sp[vi]
            b_v = ib_sp[vi]

            esmc_raw, har_raw = sd["raw_mods"][0], sd["raw_mods"][1]
            esm_c = np.zeros(len(vi), dtype=np.float32)
            har_c = np.zeros(len(vi), dtype=np.float32)
            for s0 in range(0, len(vi), 131_072):
                s1 = min(len(vi), s0 + 131_072)
                aa, bb = a_v[s0:s1], b_v[s0:s1]
                esm_c[s0:s1] = np.einsum("ij,ij->i", esmc_raw[aa], esmc_raw[bb], optimize=True)
                har_c[s0:s1] = np.einsum("ij,ij->i", har_raw[aa], har_raw[bb], optimize=True)

            raw_adjs = sd["raw_adjs"]
            u_adjs = sd["u_adjs"]
            ppi1 = _sparse_lookup_chunked(raw_adjs["ppi"], a_v, b_v)
            str1 = _sparse_lookup_chunked(raw_adjs["string"], a_v, b_v)
            para1 = _sparse_lookup_chunked(raw_adjs["paralog"], a_v, b_v)
            dia1 = _sparse_lookup_chunked(raw_adjs["diamond"], a_v, b_v)
            func1 = _sparse_lookup_chunked(raw_adjs["func"], a_v, b_v)

            ppi2 = _sparse_dot_chunked(u_adjs["ppi"], a_v, b_v)
            str2 = _sparse_dot_chunked(u_adjs["string"], a_v, b_v)
            func2 = _sparse_dot_chunked(u_adjs["func"], a_v, b_v)

            goj = _ic_jac_chunked(*sd["w_go"], a_v, b_v)
            cpxj = _ic_jac_chunked(*sd["w_cpx"], a_v, b_v)
            reaj = _ic_jac_chunked(*sd["w_rea"], a_v, b_v)
            ok_flag = np.ones(len(vi), dtype=np.float32)

            pair_kg[r_ok] = np.column_stack((
                esm_c, har_c, ppi1, str1, para1, dia1, func1,
                ppi2, str2, func2, goj, cpxj, reaj, ok_flag,
            ))

        if not universal_only and sp == "human" and h_ctx is not None:
            ctxs = grp["context"].to_list()
            c_rows = h_ctx.resolve_rows(ctxs)
            cell_row[rows] = c_rows
            for s0 in range(0, len(rows), 131_072):
                s1 = min(len(rows), s0 + 131_072)
                pf_c, _ = h_ctx.extract_pair_features(ctxs[s0:s1], ga[s0:s1], gb[s0:s1])
                cell_pair[rows[s0:s1]] = pf_c

    return PairPack(
        n=n,
        species_names=species_names,
        sp_id=sp_id,
        ia=ia,
        ib=ib,
        pair_kg=pair_kg,
        cell_pair=cell_pair,
        cell_row=cell_row,
    )


def _symmetric_pair_features(ua: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
    """Strictly order-invariant pair interaction `[mean, |diff|, hadamard]`."""
    return torch.cat((0.5 * (ua + ub), torch.abs(ua - ub), ua * ub), dim=-1)


class OmicsPoEEncoder(nn.Module):
    """SynLeaF Cross-Modal Gaussian Product-of-Experts VAE over full-resolution gene modalities.

    Mirrors upstream `OmicsEncoder`: each modality passes through a learned full-resolution stem
    into an `M x M` self-VAE / cross-VAE matrix where off-diagonal predictors are fused via exact
    Gaussian Product-of-Experts (with unit-normal prior and modality presence masking).
    """

    LOG_VAR_MIN = -6.0
    LOG_VAR_MAX = 4.0

    def __init__(
        self,
        mod_dims: tuple[int, ...] = MODALITY_DIMS,
        stem_dim: int = 256,
        hid_dim: int = 128,
        dropout: float = 0.2,
        mod_drop_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_mods = len(mod_dims)
        self.mod_dims = mod_dims
        self.stem_dim = stem_dim
        self.hid_dim = hid_dim
        self.mod_drop_p = mod_drop_p

        stems: list[nn.Module] = []
        decoders: list[nn.Module] = []
        for d in mod_dims:
            mid = 512 if d >= 512 else stem_dim
            stems.append(
                nn.Sequential(
                    nn.Linear(d, mid),
                    nn.LayerNorm(mid),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(mid, stem_dim),
                    nn.LayerNorm(stem_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
            decoders.append(
                nn.Sequential(
                    nn.Linear(hid_dim, stem_dim),
                    nn.LayerNorm(stem_dim),
                    nn.GELU(),
                    nn.Linear(stem_dim, d),
                )
            )
        self.stems = nn.ModuleList(stems)
        self.decoders = nn.ModuleList(decoders)

        # M x M self-VAE (i == j) and cross-VAE (i != j) Gaussian parameter heads
        self.vae_heads = nn.ModuleList([
            nn.ModuleList([nn.Linear(stem_dim, 2 * hid_dim) for _ in range(self.n_mods)])
            for _ in range(self.n_mods)
        ])
        self.fc = nn.Sequential(
            nn.Linear(2 * hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    @staticmethod
    def masked_kl(mu: torch.Tensor, log_var: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        kl = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp()).mean(dim=-1)
        denom = weight.sum().clamp(min=1.0)
        return (kl * weight).sum() / denom

    def _apply_modality_dropout(self, mask: torch.Tensor) -> torch.Tensor:
        if not self.training or self.mod_drop_p <= 0.0:
            return mask
        keep = (torch.rand_like(mask) > self.mod_drop_p).float() * mask
        empty = keep.sum(dim=1, keepdim=True) < 0.5
        return torch.where(empty, mask, keep)

    def forward(
        self,
        mods: tuple[torch.Tensor, ...],
        mask: torch.Tensor,
        *,
        sample: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Encode gene modalities into `(emb, self_kl, cross_kl, self_mus)`."""
        use_sample = self.training if sample is None else sample
        m_eff = self._apply_modality_dropout(mask) if use_sample else mask
        b = mask.shape[0]
        device = mask.device

        # Encode each modality stem once and reuse across the M x M self/cross VAE heads
        hs = [self.stems[j](mods[j]) for j in range(self.n_mods)]

        self_tokens: list[torch.Tensor] = []
        cross_tokens: list[torch.Tensor] = []
        self_mus: list[torch.Tensor] = []
        self_kl = torch.zeros((), device=device)
        cross_kl = torch.zeros((), device=device)

        for i in range(self.n_mods):
            mu_self, lv_self = self.vae_heads[i][i](hs[i]).chunk(2, dim=-1)
            lv_self = lv_self.clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
            mi = m_eff[:, i]
            self_kl = self_kl + self.masked_kl(mu_self, lv_self, mi)
            self_mus.append(mu_self)
            z_self = self.reparameterize(mu_self, lv_self) if use_sample else mu_self
            self_tokens.append(z_self * mi.unsqueeze(-1))

            # Exact Gaussian Product-of-Experts over all present cross modalities j != i with N(0, I) prior
            prec = torch.ones((b, self.hid_dim), device=device, dtype=mu_self.dtype)
            wmu = torch.zeros((b, self.hid_dim), device=device, dtype=mu_self.dtype)
            cross_present = torch.zeros(b, device=device, dtype=mu_self.dtype)
            for j in range(self.n_mods):
                if j == i:
                    continue
                mj = m_eff[:, j]
                cross_present = torch.maximum(cross_present, mj)
                mu_ij, lv_ij = self.vae_heads[i][j](hs[j]).chunk(2, dim=-1)
                lv_ij = lv_ij.clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
                pr_ij = torch.exp(-lv_ij) * mj.unsqueeze(-1)
                prec = prec + pr_ij
                wmu = wmu + pr_ij * mu_ij

            poe_mu = wmu / prec
            poe_lv = (-torch.log(prec)).clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
            cross_kl = cross_kl + self.masked_kl(poe_mu, poe_lv, cross_present)
            z_cross = self.reparameterize(poe_mu, poe_lv) if use_sample else poe_mu
            cross_tokens.append(z_cross * cross_present.unsqueeze(-1))

        n_pres = m_eff.sum(dim=1, keepdim=True).clamp(min=1.0)
        self_emb = torch.stack(self_tokens, dim=1).sum(dim=1) / n_pres
        cross_emb = torch.stack(cross_tokens, dim=1).sum(dim=1) / float(self.n_mods)

        has_any = (mask.sum(dim=1, keepdim=True) > 0.5).to(self_emb.dtype)
        final_emb = self.fc(torch.cat((self_emb, cross_emb), dim=-1)) * has_any
        return final_emb, self_kl / float(self.n_mods), cross_kl / float(self.n_mods), self_mus

    def pretrain_loss(self, mods: tuple[torch.Tensor, ...], mask: torch.Tensor) -> torch.Tensor:
        """Stage-1a unsupervised PoE-VAE loss on training-orthogroup genes."""
        emb, self_kl, cross_kl, self_mus = self.forward(mods, mask, sample=True)
        rec = torch.zeros((), device=mask.device)
        distill = torch.zeros((), device=mask.device)
        active_mods = 0
        for i in range(self.n_mods):
            mi = mask[:, i]
            if float(mi.sum().item()) < 0.5:
                continue
            active_mods += 1
            denom = mi.sum().clamp(min=1.0)
            pred_x = self.decoders[i](emb)
            rec_i = (pred_x - mods[i]).pow(2).mean(dim=-1)
            rec = rec + (rec_i * mi).sum() / denom
            dist_i = (self_mus[i] - emb.detach()).pow(2).mean(dim=-1)
            distill = distill + (dist_i * mi).sum() / denom
        norm = float(max(active_mods, 1))
        return rec / norm + 0.15 * (distill / norm) + 0.02 * (self_kl + cross_kl)


class PureRGCNLayer(nn.Module):
    """Pure-PyTorch Relational Graph Convolutional Layer (no torch_geometric dependency)."""

    def __init__(self, in_dim: int, out_dim: int, num_relations: int = NUM_RELATIONS) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_relations = num_relations
        self.root = nn.Linear(in_dim, out_dim, bias=True)
        self.rel_weights = nn.ParameterList([
            nn.Parameter(torch.empty(in_dim, out_dim)) for _ in range(num_relations)
        ])
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.root.weight)
        nn.init.zeros_(self.root.bias)
        gain = 1.0 / np.sqrt(max(self.num_relations, 1))
        for w in self.rel_weights:
            nn.init.xavier_uniform_(w, gain=gain)

    def forward(self, x: torch.Tensor, adjs: tuple[torch.Tensor | None, ...]) -> torch.Tensor:
        out = self.root(x)
        # Keep sparse SpMM in float32 for cuSPARSE compatibility and numerical stability
        x_f32 = x.float()
        for r, adj in enumerate(adjs):
            if adj is None:
                continue
            w_r = self.rel_weights[r].float()
            if self.in_dim <= self.out_dim:
                agg = torch.sparse.mm(adj, x_f32)
                out = out + (agg @ w_r).to(out.dtype)
            else:
                xw = x_f32 @ w_r
                out = out + torch.sparse.mm(adj, xw).to(out.dtype)
        return out


class InductiveKGEncoder(nn.Module):
    """2-layer pure-PyTorch Inductive R-GCN over the clean SL-free 5-relation biological KG."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_relations: int = NUM_RELATIONS,
        graph_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
        )
        self.conv1 = PureRGCNLayer(out_dim, hidden_dim, num_relations=num_relations)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.skip1 = nn.Linear(out_dim, hidden_dim, bias=False)

        self.conv2 = PureRGCNLayer(hidden_dim, out_dim, num_relations=num_relations)
        self.norm2 = nn.LayerNorm(out_dim)
        self.skip2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.graph_dropout = graph_dropout

    def forward(self, x: torch.Tensor, adjs: tuple[torch.Tensor | None, ...]) -> torch.Tensor:
        h0 = self.in_proj(x)
        h0_drop = F.dropout(h0, p=0.15, training=self.training)
        h1 = self.norm1(self.conv1(h0_drop, adjs) + self.skip1(h0))
        h1 = F.dropout(F.gelu(h1), p=self.graph_dropout, training=self.training)
        h2 = self.norm2(self.conv2(h1, adjs) + self.skip2(h1))
        return h2


class CancerContextEncoder(nn.Module):
    """Encodes human cell-line multi-omics pair scalars and cell-state vectors when enabled."""

    def __init__(self, universal_only: bool, out_dim: int = 48) -> None:
        super().__init__()
        self.universal_only = universal_only
        self.out_dim = 0 if universal_only else out_dim
        if not universal_only:
            in_dim = HumanCellContext.PAIR_DIM + HumanCellContext.STATE_DIM
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, out_dim),
                nn.GELU(),
            )
        else:
            self.net = nn.Identity()

    def forward(
        self,
        cell_pair: torch.Tensor,
        cell_row: torch.Tensor,
        cell_state_table: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.universal_only or cell_state_table is None:
            return cell_pair.new_zeros((cell_pair.shape[0], self.out_dim))
        state = F.embedding(cell_row, cell_state_table)
        return self.net(torch.cat((cell_pair, state), dim=-1))


class SymmetricSingleModalHead(nn.Module):
    """Strictly symmetric Stage-1 unimodal teacher head predicting `(SL logit, -epistasis)`."""

    def __init__(self, emb_dim: int, extra_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        in_dim = 3 * emb_dim + extra_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, 2),
        )

    def forward(self, ua: torch.Tensor, ub: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        sym = _symmetric_pair_features(ua, ub)
        x = torch.cat((sym, extra), dim=-1) if extra.shape[1] > 0 else sym
        return self.mlp(x)


class SymmetricUMTFusionHead(nn.Module):
    """Stage-2 joint multimodal fusion head with symmetric cross-modal attention and cancer context."""

    def __init__(self, emb_dim: int, pair_kg_dim: int, ctx_dim: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.xattn = nn.MultiheadAttention(emb_dim, num_heads=4, dropout=0.1, batch_first=True)
        in_dim = 3 * emb_dim + 3 * emb_dim + emb_dim + emb_dim + pair_kg_dim + ctx_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, 2),
        )

    def forward(
        self,
        oa: torch.Tensor,
        ob: torch.Tensor,
        ka: torch.Tensor,
        kb: torch.Tensor,
        pair_kg: torch.Tensor,
        ctx_emb: torch.Tensor,
    ) -> torch.Tensor:
        ta = torch.stack((oa, ka), dim=1)
        tb = torch.stack((ob, kb), dim=1)
        ca, _ = self.xattn(ta, tb, tb, need_weights=False)
        cb, _ = self.xattn(tb, ta, ta, need_weights=False)
        xattn = 0.5 * (ca.mean(dim=1) + cb.mean(dim=1))

        sym_o = _symmetric_pair_features(oa, ob)
        sym_k = _symmetric_pair_features(ka, kb)
        sym_ok = 0.5 * (oa * kb + ob * ka)
        parts = [sym_o, sym_k, sym_ok, xattn, pair_kg]
        if ctx_emb.shape[1] > 0:
            parts.append(ctx_emb)
        return self.mlp(torch.cat(parts, dim=-1))


class SynLeaFModel(nn.Module):
    """Complete dual-stage SynLeaF model (`only_omics`, `only_kg`, `UMT` distillation, `UME` fusion)."""

    def __init__(
        self,
        universal_only: bool,
        *,
        hid_dim: int = 128,
        stem_dim: int = 256,
        kg_hidden_dim: int = 256,
        vae_dropout: float = 0.2,
        graph_dropout: float = 0.4,
        mlp_dropout: float = 0.35,
        mod_drop_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.universal_only = universal_only
        self.hid_dim = hid_dim
        kg_in_dim = KG_STRUCT_DIM + hid_dim

        # Stage-1 unimodal teachers (frozen during Stage-2 UMT/UME)
        self.pretrain_omics_encoder = OmicsPoEEncoder(
            MODALITY_DIMS, stem_dim=stem_dim, hid_dim=hid_dim, dropout=vae_dropout, mod_drop_p=mod_drop_p
        )
        self.pretrain_kg_encoder = InductiveKGEncoder(
            kg_in_dim, hidden_dim=kg_hidden_dim, out_dim=hid_dim, num_relations=NUM_RELATIONS, graph_dropout=graph_dropout
        )
        self.omics_ctx_enc = CancerContextEncoder(universal_only=universal_only, out_dim=48)
        self.omics_classifier = SymmetricSingleModalHead(
            emb_dim=hid_dim, extra_dim=2 + self.omics_ctx_enc.out_dim, dropout=mlp_dropout * 0.85
        )
        self.kg_classifier = SymmetricSingleModalHead(
            emb_dim=hid_dim, extra_dim=PAIR_KG_DIM, dropout=mlp_dropout * 0.85
        )

        # Stage-2 freshly initialized multimodal distillation students
        self.distill_omics_encoder = OmicsPoEEncoder(
            MODALITY_DIMS, stem_dim=stem_dim, hid_dim=hid_dim, dropout=vae_dropout, mod_drop_p=mod_drop_p
        )
        self.distill_kg_encoder = InductiveKGEncoder(
            kg_in_dim, hidden_dim=kg_hidden_dim, out_dim=hid_dim, num_relations=NUM_RELATIONS, graph_dropout=graph_dropout
        )
        self.umt_ctx_enc = CancerContextEncoder(universal_only=universal_only, out_dim=48)
        self.umt_classifier = SymmetricUMTFusionHead(
            emb_dim=hid_dim, pair_kg_dim=PAIR_KG_DIM, ctx_dim=self.umt_ctx_enc.out_dim, dropout=mlp_dropout
        )

    def freeze_teachers(self) -> None:
        """Freeze Stage-1 unimodal teachers before Stage-2 cross-modal distillation."""
        for mod in (
            self.pretrain_omics_encoder,
            self.pretrain_kg_encoder,
            self.omics_ctx_enc,
            self.omics_classifier,
            self.kg_classifier,
        ):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    @staticmethod
    def encode_omics_batch(
        encoder: OmicsPoEEncoder,
        sp_bundle: SpeciesDeviceBundle,
        ia: torch.Tensor,
        ib: torch.Tensor,
        *,
        sample: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deduplicate genes in the pair batch before running full-resolution `OmicsPoEEncoder`."""
        both = torch.cat((ia, ib), dim=0)
        uniq, inv = torch.unique(both, return_inverse=True)
        u_mods = tuple(m[uniq] for m in sp_bundle.mods)
        u_mask = sp_bundle.mask[uniq]
        u_emb, self_kl, cross_kl, _ = encoder(u_mods, u_mask, sample=sample)
        b = ia.shape[0]
        return u_emb[inv[:b]], u_emb[inv[b:]], self_kl, cross_kl

    @torch.no_grad()
    def encode_species_omics_all(
        self,
        encoder: OmicsPoEEncoder,
        sp_bundle: SpeciesDeviceBundle,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Deterministically encode every gene (including trailing `<PAD>`) in one species."""
        was_training = encoder.training
        encoder.eval()
        n_total = sp_bundle.mask.shape[0]
        out = torch.empty((n_total, self.hid_dim), dtype=torch.float32, device=sp_bundle.mask.device)
        for s0 in range(0, n_total, chunk_size):
            s1 = min(n_total, s0 + chunk_size)
            m_sl = tuple(m[s0:s1] for m in sp_bundle.mods)
            emb, _, _, _ = encoder(m_sl, sp_bundle.mask[s0:s1], sample=False)
            out[s0:s1] = emb
        if was_training:
            encoder.train()
        return out

    def forward_only_omics(
        self,
        sp_bundle: SpeciesDeviceBundle,
        ia: torch.Tensor,
        ib: torch.Tensor,
        pair_kg: torch.Tensor,
        cell_pair: torch.Tensor,
        cell_row: torch.Tensor,
        cell_state_table: torch.Tensor | None,
        *,
        sample: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        oa, ob, self_kl, cross_kl = self.encode_omics_batch(
            self.pretrain_omics_encoder, sp_bundle, ia, ib, sample=sample
        )
        ctx = self.omics_ctx_enc(cell_pair, cell_row, cell_state_table)
        # Pairwise raw PLM & text cosine similarities are pure omics/attribute scalars
        extra = torch.cat((pair_kg[:, :2], ctx), dim=-1) if ctx.shape[1] > 0 else pair_kg[:, :2]
        out = self.omics_classifier(oa, ob, extra)
        return out, self_kl, cross_kl

    def forward_only_kg(
        self,
        kg_x0: torch.Tensor,
        adjs: tuple[torch.Tensor | None, ...],
        ia: torch.Tensor,
        ib: torch.Tensor,
        pair_kg: torch.Tensor,
    ) -> torch.Tensor:
        h_kg = self.pretrain_kg_encoder(kg_x0, adjs)
        return self.kg_classifier(h_kg[ia], h_kg[ib], pair_kg)

    def forward_umt(
        self,
        sp_bundle: SpeciesDeviceBundle,
        kg_x0: torch.Tensor,
        ia: torch.Tensor,
        ib: torch.Tensor,
        pair_kg: torch.Tensor,
        cell_pair: torch.Tensor,
        cell_row: torch.Tensor,
        cell_state_table: torch.Tensor | None,
        *,
        teacher_omics_all: torch.Tensor | None = None,
        teacher_kg_all: torch.Tensor | None = None,
        sample: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage-2 UMT forward returning `(out_umt, distill_loss, self_kl, cross_kl)`."""
        if teacher_omics_all is not None and teacher_kg_all is not None:
            oa_t = teacher_omics_all[ia]
            ob_t = teacher_omics_all[ib]
            ka_t = teacher_kg_all[ia]
            kb_t = teacher_kg_all[ib]
        else:
            with torch.no_grad():
                oa_t, ob_t, _, _ = self.encode_omics_batch(
                    self.pretrain_omics_encoder, sp_bundle, ia, ib, sample=False
                )
                h_kg_t = self.pretrain_kg_encoder(kg_x0, sp_bundle.adjs)
                ka_t, kb_t = h_kg_t[ia], h_kg_t[ib]

        oa_s, ob_s, self_kl, cross_kl = self.encode_omics_batch(
            self.distill_omics_encoder, sp_bundle, ia, ib, sample=sample
        )
        h_kg_s = self.distill_kg_encoder(kg_x0, sp_bundle.adjs)
        ka_s, kb_s = h_kg_s[ia], h_kg_s[ib]

        # Symmetric feature-level knowledge distillation matching upstream SynLeaF MSE
        distill_o = 0.5 * (F.mse_loss(oa_s, oa_t) + F.mse_loss(ob_s, ob_t))
        distill_k = 0.5 * (F.mse_loss(ka_s, ka_t) + F.mse_loss(kb_s, kb_t))
        distill_loss = distill_o + distill_k

        ctx = self.umt_ctx_enc(cell_pair, cell_row, cell_state_table)
        out = self.umt_classifier(oa_s, ob_s, ka_s, kb_s, pair_kg, ctx)
        return out, distill_loss, self_kl, cross_kl

    @torch.no_grad()
    def score_pairs_adaptive(
        self,
        h_o_teacher: torch.Tensor,
        h_k_teacher: torch.Tensor,
        h_o_student: torch.Tensor,
        h_k_student: torch.Tensor,
        sp_mask: torch.Tensor,
        sp_kg_has_nbr: torch.Tensor,
        ia: torch.Tensor,
        ib: torch.Tensor,
        pair_kg: torch.Tensor,
        cell_pair: torch.Tensor,
        cell_row: torch.Tensor,
        cell_state_table: torch.Tensor | None,
        *,
        epi_blend: float = 0.40,
    ) -> torch.Tensor:
        """Combine Stage-2 UMT and Stage-1 UME teacher ensemble via modality-completeness gating."""
        ctx_t = self.omics_ctx_enc(cell_pair, cell_row, cell_state_table)
        extra_o = torch.cat((pair_kg[:, :2], ctx_t), dim=-1) if ctx_t.shape[1] > 0 else pair_kg[:, :2]
        out_o = self.omics_classifier(h_o_teacher[ia], h_o_teacher[ib], extra_o)
        out_k = self.kg_classifier(h_k_teacher[ia], h_k_teacher[ib], pair_kg)

        ctx_s = self.umt_ctx_enc(cell_pair, cell_row, cell_state_table)
        out_umt = self.umt_classifier(
            h_o_student[ia], h_o_student[ib], h_k_student[ia], h_k_student[ib], pair_kg, ctx_s
        )

        s_o = out_o[:, 0] + epi_blend * out_o[:, 1]
        s_k = out_k[:, 0] + epi_blend * out_k[:, 1]
        s_umt = out_umt[:, 0] + epi_blend * out_umt[:, 1]

        has_om = ((sp_mask[ia].sum(dim=-1) > 0.5) & (sp_mask[ib].sum(dim=-1) > 0.5)).float()
        has_kg = (sp_kg_has_nbr[ia] * sp_kg_has_nbr[ib]).float()

        # Exact 0.5/0.5 UME when both views exist; gracefully reweights toward available view when sparse
        w_o_ume = 0.5 + 0.15 * (has_om - has_kg)
        s_ume = w_o_ume * s_o + (1.0 - w_o_ume) * s_k

        # Prioritize joint distilled UMT when both views are populated, lean on UME fallback otherwise
        w_umt = 0.45 + 0.25 * (has_om * has_kg)
        return w_umt * s_umt + (1.0 - w_umt) * s_ume
