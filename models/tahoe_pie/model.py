"""Multimodal gene store and Arc PIE Perceiver-IO + Tahoe-x1 architecture for SL prediction.

Architecture combines:
  - Full-dimensional per-modality tokenizers (`LayerNorm + Linear + LayerNorm`) with learned
    source-type embeddings and source dropout (Arc PIE `source_projections` / `source_k_norms`),
    taking raw standardized embeddings without lossy SVD compression:
      `tahoe_x1_3b` (2560d, human), `esmc_6b` (2560d), `qwen3_4b` (2560d), `go_svd` (64d),
      `domain_svd` (64d), `ppi_emb` (128d), `string_emb` (128d), `depmap` (1208d, human).
  - Arc PIE Perceiver-IO encoder-processor-decoder trunk: pre-RMSNorm blocks, bias-free SDPA
    attention with per-head QK RMSNorm and learnable per-head attention scales, and KV carrier
    protection for all-masked rows.
  - Cell-line multi-omics conditioning (`HumanCellContext`, full 14d pair omics + 64d cell state)
    via gated zero-initialized FiLM and PIE-style zero-initialized output adapters.
  - Strictly symmetric pairwise interaction head (sum, abs-diff, Hadamard, indefinite low-rank
    bilinear bank, and coordinate-free pairwise evidence) predicting SL logit, signed epistasis,
    and SL-vs-buffering polarity logit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sl.data import ALL_SPECIES
from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_gene_sets,
    load_pair_edges,
    load_perturb_matrices,
)

MODALITY_NAMES: tuple[str, ...] = (
    "tahoe_x1_3b",
    "esmc_6b",
    "qwen3_4b",
    "go_svd",
    "domain_svd",
    "ppi_emb",
    "string_emb",
    "depmap",
)
UNIVERSAL_MODALITIES: frozenset[str] = frozenset({"esmc_6b", "qwen3_4b"})
HUMAN_ONLY_MODALITIES: frozenset[str] = frozenset({"tahoe_x1_3b", "depmap"})
SPECIES_LOCAL_MODALITIES: frozenset[str] = frozenset(
    {"go_svd", "domain_svd", "ppi_emb", "string_emb"}
)
MODALITY_TOKENS: dict[str, int] = {
    "tahoe_x1_3b": 2,
    "esmc_6b": 2,
    "qwen3_4b": 2,
    "go_svd": 1,
    "domain_svd": 1,
    "ppi_emb": 1,
    "string_emb": 1,
    "depmap": 2,
}
PAIR_FEATURE_DIM = 16


@dataclass(frozen=True)
class TahoePIEConfig:
    """Hyperparameters for the Perceiver-IO gene bottleneck and pairwise interaction head."""

    d_model: int = 256
    n_latents: int = 16
    n_encoder_layers: int = 2
    n_processor_layers: int = 4
    n_decoder_layers: int = 2
    n_queries: int = 4
    num_heads: int = 8
    ff_mult: int = 2
    d_gene: int = 256
    dropout: float = 0.10
    drop_src: float = 0.05
    n_bilinear: int = 32
    bilinear_rank: int = 8
    d_pair_hidden: int = 384


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if m.ndim != 2 or m.shape[1] == 0:
        n = m.shape[0] if m.ndim >= 1 else 0
        return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool)
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _set_csr(genes: list[str], gsets: dict[str, set[str]]) -> tuple[sp_mat.csr_matrix, np.ndarray]:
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
    return m, np.asarray(m.sum(axis=1)).ravel().astype(np.float32)


def _edge_adj_csr(
    n: int, g2i: dict[str, int], edges: dict[tuple[str, str], float]
) -> sp_mat.csr_matrix:
    r: list[int] = []
    c: list[int] = []
    v: list[float] = []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0:
            wf = float(w)
            r.extend([ia, ib])
            c.extend([ib, ia])
            v.extend([wf, wf])
    if not r:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    return sp_mat.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.float32)


def _row_l2_csr(adj: sp_mat.csr_matrix) -> sp_mat.csr_matrix:
    if adj.nnz == 0:
        return adj
    rs = np.asarray(adj.multiply(adj).sum(axis=1)).ravel()
    inv = np.where(rs > 1e-12, 1.0 / np.sqrt(np.maximum(rs, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv) @ adj).tocsr()


def _fit_standardizer(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(rows) == 0:
        d = rows.shape[1] if rows.ndim == 2 else 1
        return np.zeros(d, dtype=np.float32), np.ones(d, dtype=np.float32)
    mu = rows.mean(axis=0, dtype=np.float64).astype(np.float32)
    if len(rows) < 2:
        return mu, np.ones_like(mu)
    sd = np.maximum(rows.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32)
    return mu, sd


def _apply_standardizer(
    rows: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float
) -> np.ndarray:
    return np.clip((rows - mu) / sd, -clip, clip).astype(np.float32)


class TahoePIEStore:
    """In-memory store of frozen raw multi-species gene embeddings, DepMap profiles, and graphs."""

    def __init__(self, species: tuple[str, ...] = ALL_SPECIES) -> None:
        self.sp: dict[str, dict] = {}
        self.modality_dims: dict[str, int] = {}

        dm_prof_by_gene: dict[str, np.ndarray] = {}
        dm_cos_by_gene: dict[str, np.ndarray] = {}
        dm_dim = 1
        if "human" in species:
            dm = load_perturb_matrices(["depmap_26q1"])["depmap_26q1"]
            dm_genes = dm["var"]["gene"].to_list()
            profiles = np.asarray(dm["X"], dtype=np.float32).T
            if profiles.ndim != 2 or profiles.shape[0] != len(dm_genes):
                raise ValueError("DepMap columns must match the gene registry")
            dm_dim = int(profiles.shape[1])
            for gene, row in zip(dm_genes, profiles, strict=True):
                if gene is None or gene in dm_prof_by_gene:
                    continue
                valid = np.isfinite(row)
                if int(valid.sum()) < 10:
                    continue
                values = row[valid]
                mean_val = float(values.mean())
                imputed = np.where(valid, row, mean_val).astype(np.float32)
                centered = np.zeros_like(row, dtype=np.float32)
                centered[valid] = values - mean_val
                norm = float(np.linalg.norm(centered))
                if norm > 1e-6:
                    dm_prof_by_gene[gene] = imputed
                    dm_cos_by_gene[gene] = (centered / norm).astype(np.float32)
        self.modality_dims["depmap"] = dm_dim

        for sp in species:
            views = ["esmc_6b", "qwen3_4b", "go_svd", "domain_svd", "ppi_emb", "string_emb"]
            if sp == "human":
                views.insert(0, "tahoe_x1_3b")
            genes, embs = load_gene_embeddings(sp, views)
            if not genes:
                continue
            n = len(genes)
            g2i = {g: i for i, g in enumerate(genes)}

            mod_raw: dict[str, np.ndarray] = {}
            mod_has: dict[str, np.ndarray] = {}
            for name in ("tahoe_x1_3b", "esmc_6b", "qwen3_4b", "go_svd", "domain_svd", "ppi_emb", "string_emb"):
                if name in embs and embs[name].shape[1] > 0:
                    mat, has = _unit_rows(embs[name])
                    mod_raw[name] = mat
                    mod_has[name] = has
                    self.modality_dims[name] = max(self.modality_dims.get(name, 0), int(mat.shape[1]))
                else:
                    mod_raw[name] = np.zeros((n, 1), dtype=np.float32)
                    mod_has[name] = np.zeros(n, dtype=bool)

            if sp == "human":
                dm_prof = np.zeros((n, dm_dim), dtype=np.float32)
                dm_cos = np.zeros((n, dm_dim), dtype=np.float32)
                has_dm = np.zeros(n, dtype=bool)
                for i, g in enumerate(genes):
                    vp = dm_prof_by_gene.get(g)
                    if vp is not None:
                        dm_prof[i] = vp
                        dm_cos[i] = dm_cos_by_gene[g]
                        has_dm[i] = True
                if not has_dm.any():
                    raise ValueError("No usable DepMap profiles matched human gene identifiers")
            else:
                dm_prof = np.zeros((n, 1), dtype=np.float32)
                dm_cos = np.zeros((n, 1), dtype=np.float32)
                has_dm = np.zeros(n, dtype=bool)
            mod_raw["depmap"] = dm_prof
            mod_has["depmap"] = has_dm

            ppi_adj = _edge_adj_csr(n, g2i, load_pair_edges(sp, "ppi"))
            str_adj = _edge_adj_csr(n, g2i, load_pair_edges(sp, "string"))
            para_adj = _edge_adj_csr(n, g2i, load_pair_edges(sp, "paralog"))
            dia_adj = _edge_adj_csr(n, g2i, load_pair_edges(sp, "diamond"))
            self.sp[sp] = {
                "genes": genes,
                "g2i": g2i,
                "n": n,
                "raw": mod_raw,
                "has": mod_has,
                "dm_cos": dm_cos,
                "ppi_adj": ppi_adj,
                "str_adj": str_adj,
                "para_adj": para_adj,
                "dia_adj": dia_adj,
                "ppi_l2": _row_l2_csr(ppi_adj),
                "str_l2": _row_l2_csr(str_adj),
                "go_csr": _set_csr(genes, load_gene_sets(sp, "go")),
                "cx_csr": _set_csr(genes, load_gene_sets(sp, "complexes")),
            }

        for name in MODALITY_NAMES:
            self.modality_dims.setdefault(name, 1)


@dataclass
class DeviceGeneBank:
    """Compact active-gene multimodal feature tensors resident on the training/eval device."""

    feats: dict[str, Tensor]
    pres: Tensor  # (N_active + 1, n_mods) bool

    def gather(self, gids: Tensor) -> tuple[dict[str, Tensor], Tensor]:
        pres_b = self.pres[gids]
        feats_b = {name: mat[gids] for name, mat in self.feats.items()}
        return feats_b, pres_b


@dataclass
class TrackGeneBank:
    """Track-scoped standardized raw gene bank (standardization fitted strictly on train genes)."""

    key_to_gid: dict[tuple[str, str], int]
    feats: dict[str, np.ndarray]
    pres: np.ndarray
    modality_dims: dict[str, int]

    def to_device(self, device: torch.device, dtype: torch.dtype) -> DeviceGeneBank:
        feats_dev: dict[str, Tensor] = {}
        for m, name in enumerate(MODALITY_NAMES):
            if self.pres[:, m].any():
                feats_dev[name] = torch.from_numpy(self.feats[name]).to(device=device, dtype=dtype)
        return DeviceGeneBank(
            feats=feats_dev,
            pres=torch.from_numpy(self.pres).to(device=device, dtype=torch.bool),
        )


def _species_gene_sets(df: pl.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if df.height == 0:
        return out
    sub = df.select(["species", "gene_a", "gene_b"])
    for (sp,), grp in sub.group_by(["species"]):
        gs = set(grp["gene_a"].to_list()) | set(grp["gene_b"].to_list())
        gs.discard(None)
        out[str(sp)] = gs
    return out


def build_track_gene_bank(
    store: TahoePIEStore,
    tr_df: pl.DataFrame,
    te_df: pl.DataFrame,
    *,
    universal_only: bool,
) -> TrackGeneBank:
    """Build a compact active-gene table with standardization fitted strictly on `tr_df` genes."""
    tr_genes = _species_gene_sets(tr_df)
    te_genes = _species_gene_sets(te_df)
    tr_sps = sorted(sp for sp in tr_genes if sp in store.sp)

    # Fit indices per species strictly from training genes.
    fit_idx: dict[str, np.ndarray] = {}
    for sp in tr_sps:
        g2i = store.sp[sp]["g2i"]
        fit_idx[sp] = np.array(
            sorted(g2i[g] for g in tr_genes[sp] if g in g2i), dtype=np.int32
        )

    # Collect active (species, gene) union for lookup indexing (row 0 = missing/unknown gene).
    active_by_sp: dict[str, list[tuple[str, int, int]]] = {}
    key_to_gid: dict[tuple[str, str], int] = {}
    next_gid = 1
    for sp in sorted(set(tr_genes) | set(te_genes)):
        if sp not in store.sp:
            continue
        g2i = store.sp[sp]["g2i"]
        sp_entries: list[tuple[str, int, int]] = []
        for g in sorted(tr_genes.get(sp, set()) | te_genes.get(sp, set())):
            si = g2i.get(g)
            if si is None:
                continue
            key_to_gid[(sp, g)] = next_gid
            sp_entries.append((g, si, next_gid))
            next_gid += 1
        if sp_entries:
            active_by_sp[sp] = sp_entries

    n_rows = next_gid
    dims = dict(store.modality_dims)
    feats: dict[str, np.ndarray] = {
        name: np.zeros((n_rows, dims[name]), dtype=np.float32) for name in MODALITY_NAMES
    }
    pres = np.zeros((n_rows, len(MODALITY_NAMES)), dtype=bool)

    # Fit shared universal standardizers (`esmc_6b`, `qwen3_4b`) across all training species.
    univ_stats: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    for name in UNIVERSAL_MODALITIES:
        blocks: list[np.ndarray] = []
        target_d = dims[name]
        for sp in tr_sps:
            sd = store.sp[sp]
            raw = sd["raw"][name]
            if raw.shape[1] != target_d:
                continue
            idx = fit_idx[sp]
            idx_p = idx[sd["has"][name][idx]]
            if len(idx_p) > 0:
                blocks.append(raw[idx_p])
        univ_stats[name] = _fit_standardizer(np.vstack(blocks)) if blocks else None

    # Fit human-only standardizers (`tahoe_x1_3b`, `depmap`) strictly on human training genes.
    human_stats: dict[str, tuple[np.ndarray, np.ndarray] | None] = {
        name: None for name in HUMAN_ONLY_MODALITIES
    }
    if not universal_only and "human" in fit_idx and "human" in store.sp:
        sh = store.sp["human"]
        ih = fit_idx["human"]
        for name in HUMAN_ONLY_MODALITIES:
            raw = sh["raw"][name]
            if raw.shape[1] != dims[name]:
                continue
            ih_p = ih[sh["has"][name][ih]]
            if len(ih_p) > 0:
                human_stats[name] = _fit_standardizer(raw[ih_p])

    # Fit species-local standardizers (`go_svd`, `domain_svd`, `ppi_emb`, `string_emb`).
    pooled_local_stats: dict[str, tuple[np.ndarray, np.ndarray] | None] = {
        name: None for name in SPECIES_LOCAL_MODALITIES
    }
    per_sp_local_stats: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if not universal_only:
        for name in SPECIES_LOCAL_MODALITIES:
            target_d = dims[name]
            all_blocks: list[np.ndarray] = []
            for sp in tr_sps:
                sd = store.sp[sp]
                raw = sd["raw"][name]
                if raw.shape[1] != target_d:
                    continue
                idx = fit_idx[sp]
                idx_p = idx[sd["has"][name][idx]]
                if len(idx_p) > 0:
                    all_blocks.append(raw[idx_p])
                    if len(idx_p) >= 16:
                        per_sp_local_stats[(sp, name)] = _fit_standardizer(raw[idx_p])
            if all_blocks:
                pooled_local_stats[name] = _fit_standardizer(np.vstack(all_blocks))

    tr_sp_set = set(tr_sps)
    for sp, entries in active_by_sp.items():
        sd = store.sp[sp]
        src_idx = np.array([si for _, si, _ in entries], dtype=np.int32)
        dst_idx = np.array([gid for _, _, gid in entries], dtype=np.int32)

        for m, name in enumerate(MODALITY_NAMES):
            raw = sd["raw"][name]
            if raw.shape[1] != dims[name]:
                continue
            has_sub = sd["has"][name][src_idx]
            if not has_sub.any():
                continue

            stats: tuple[np.ndarray, np.ndarray] | None = None
            clip = 6.0
            if name in UNIVERSAL_MODALITIES:
                stats = univ_stats[name]
            elif name in HUMAN_ONLY_MODALITIES and not universal_only and sp == "human":
                stats = human_stats[name]
                clip = 5.0 if name == "depmap" else 6.0
            elif name in SPECIES_LOCAL_MODALITIES and not universal_only and sp in tr_sp_set:
                # Mask species-local coordinate bases in universal_only or for unseen species.
                stats = per_sp_local_stats.get((sp, name), pooled_local_stats[name])

            if stats is None:
                continue
            mu, sd_v = stats
            present_pos = np.flatnonzero(has_sub)
            feats[name][dst_idx[present_pos]] = _apply_standardizer(
                raw[src_idx[present_pos]], mu, sd_v, clip=clip
            )
            pres[dst_idx[present_pos], m] = True

    return TrackGeneBank(key_to_gid=key_to_gid, feats=feats, pres=pres, modality_dims=dims)


@dataclass
class PairBatchArrays:
    """Compact CPU arrays indexing pairs into `TrackGeneBank` plus symmetric pairwise/context evidence."""

    gid_a: np.ndarray  # (N,) int32
    gid_b: np.ndarray  # (N,) int32
    pf: np.ndarray  # (N, 16) float32
    pfc: np.ndarray  # (N, 14) float32
    c_row: np.ndarray  # (N,) int32


def _chunked_dot(
    mat: np.ndarray, has: np.ndarray, ia: np.ndarray, ib: np.ndarray, chunk_size: int
) -> np.ndarray:
    n = len(ia)
    out = np.zeros(n, dtype=np.float32)
    valid = has[ia] & has[ib]
    if not valid.any():
        return out
    vi = np.flatnonzero(valid)
    for s0 in range(0, len(vi), chunk_size):
        sl = vi[s0 : s0 + chunk_size]
        out[sl] = np.einsum("ij,ij->i", mat[ia[sl]], mat[ib[sl]], optimize=True).astype(np.float32)
    return out


def extract_pair_arrays(
    df: pl.DataFrame,
    store: TahoePIEStore,
    key_to_gid: Mapping[tuple[str, str], int],
    h_ctx: HumanCellContext | None,
    *,
    universal_only: bool,
    chunk_size: int = 32768,
) -> PairBatchArrays:
    """Extract leak-free pair indices, full-dim cosines, graph features, and cell-line omics.

    Reads only `species`, `gene_a`, `gene_b`, and `context` from `df`.
    """
    n = len(df)
    gid_a = np.zeros(n, dtype=np.int32)
    gid_b = np.zeros(n, dtype=np.int32)
    pf = np.zeros((n, PAIR_FEATURE_DIM), dtype=np.float32)
    pfc = np.zeros((n, HumanCellContext.PAIR_DIM), dtype=np.float32)
    c_row = np.zeros(n, dtype=np.int32)
    if n == 0:
        return PairBatchArrays(gid_a=gid_a, gid_b=gid_b, pf=pf, pfc=pfc, c_row=c_row)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        sp_s = str(sp)
        if sp_s not in store.sp:
            continue
        sd = store.sp[sp_s]
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list()

        g2i = sd["g2i"]
        ia = np.array([g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in gb], dtype=np.int32)

        gid_a[rows] = np.array([key_to_gid.get((sp_s, g), 0) for g in ga], dtype=np.int32)
        gid_b[rows] = np.array([key_to_gid.get((sp_s, g), 0) for g in gb], dtype=np.int32)

        ok = (ia >= 0) & (ib >= 0)
        if not ok.any():
            continue
        vi = np.flatnonzero(ok)
        r_ok = rows[vi]
        ia_v, ib_v = ia[vi], ib[vi]

        use_human_only = (not universal_only) and (sp_s == "human")
        cos_t = (
            _chunked_dot(sd["raw"]["tahoe_x1_3b"], sd["has"]["tahoe_x1_3b"], ia_v, ib_v, chunk_size)
            if use_human_only
            else np.zeros(len(vi), dtype=np.float32)
        )
        cos_e = _chunked_dot(sd["raw"]["esmc_6b"], sd["has"]["esmc_6b"], ia_v, ib_v, chunk_size)
        cos_q = _chunked_dot(sd["raw"]["qwen3_4b"], sd["has"]["qwen3_4b"], ia_v, ib_v, chunk_size)
        cos_g = _chunked_dot(sd["raw"]["go_svd"], sd["has"]["go_svd"], ia_v, ib_v, chunk_size)
        cos_d = _chunked_dot(sd["raw"]["domain_svd"], sd["has"]["domain_svd"], ia_v, ib_v, chunk_size)
        cos_pe = _chunked_dot(sd["raw"]["ppi_emb"], sd["has"]["ppi_emb"], ia_v, ib_v, chunk_size)
        cos_se = _chunked_dot(sd["raw"]["string_emb"], sd["has"]["string_emb"], ia_v, ib_v, chunk_size)
        cos_dm = (
            _chunked_dot(sd["dm_cos"], sd["has"]["depmap"], ia_v, ib_v, chunk_size)
            if use_human_only
            else np.zeros(len(vi), dtype=np.float32)
        )

        ppi1 = np.asarray(sd["ppi_adj"][ia_v, ib_v]).ravel().astype(np.float32)
        str1 = np.asarray(sd["str_adj"][ia_v, ib_v]).ravel().astype(np.float32)
        par1 = np.asarray(sd["para_adj"][ia_v, ib_v]).ravel().astype(np.float32)
        dia1 = np.asarray(sd["dia_adj"][ia_v, ib_v]).ravel().astype(np.float32)

        ppi2 = np.zeros(len(vi), dtype=np.float32)
        str2 = np.zeros(len(vi), dtype=np.float32)
        go_jac = np.zeros(len(vi), dtype=np.float32)
        sh_cx = np.zeros(len(vi), dtype=np.float32)

        ppi_l2 = sd["ppi_l2"]
        str_l2 = sd["str_l2"]
        go_csr, go_cnt = sd["go_csr"]
        cx_csr, _ = sd["cx_csr"]
        for s0 in range(0, len(vi), chunk_size):
            s1 = min(s0 + chunk_size, len(vi))
            ca, cb = ia_v[s0:s1], ib_v[s0:s1]
            if ppi_l2.nnz > 0:
                ppi2[s0:s1] = np.asarray(ppi_l2[ca].multiply(ppi_l2[cb]).sum(axis=1)).ravel()
            if str_l2.nnz > 0:
                str2[s0:s1] = np.asarray(str_l2[ca].multiply(str_l2[cb]).sum(axis=1)).ravel()
            if go_csr.nnz > 0:
                gi = np.asarray(go_csr[ca].multiply(go_csr[cb]).sum(axis=1)).ravel().astype(np.float32)
                go_jac[s0:s1] = gi / np.maximum(go_cnt[ca] + go_cnt[cb] - gi, 1.0)
            if cx_csr.nnz > 0:
                sh_cx[s0:s1] = (np.asarray(cx_csr[ca].multiply(cx_csr[cb]).sum(axis=1)).ravel() > 0).astype(np.float32)

        pf[r_ok] = np.column_stack([
            cos_t, cos_e, cos_q, cos_g, cos_d, cos_pe, cos_se, cos_dm,
            ppi1, ppi2, str1, str2, par1, dia1, go_jac, sh_cx,
        ])

        if use_human_only and h_ctx is not None:
            for s0 in range(0, len(vi), chunk_size):
                s1 = min(s0 + chunk_size, len(vi))
                sl_idx = vi[s0:s1]
                r_sl = r_ok[s0:s1]
                c_sl = [ctxs[i] for i in sl_idx]
                ga_sl = [ga[i] for i in sl_idx]
                gb_sl = [gb[i] for i in sl_idx]
                pfc_chunk, _ = h_ctx.extract_pair_features(c_sl, ga_sl, gb_sl)
                pfc[r_sl] = pfc_chunk
                c_row[r_sl] = h_ctx.resolve_rows(c_sl)

    return PairBatchArrays(gid_a=gid_a, gid_b=gid_b, pf=pf, pfc=pfc, c_row=c_row)


class RMSNorm(nn.RMSNorm):
    """RMSNorm matching weight dtype to input so fused kernels dispatch cleanly under BF16 autocast."""

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.to(x.dtype) if self.weight is not None and self.weight.dtype != x.dtype else self.weight
        return F.rms_norm(x, self.normalized_shape, weight, self.eps)


def _with_kv_carrier(x: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Append a zero KV token attendable only by rows whose every KV token is masked (Arc PIE)."""
    empty = ~kv_mask.any(dim=1)
    if not bool(empty.any()):
        return x, kv_mask
    carrier = torch.zeros(x.shape[0], 1, x.shape[2], device=x.device, dtype=x.dtype)
    return torch.cat([x, carrier], dim=1), torch.cat([kv_mask, empty[:, None]], dim=1)


class MultiHeadAttention(nn.Module):
    """Bias-free SDPA attention with per-head QK RMSNorm and learnable per-head scale (Arc PIE)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_scale = nn.Parameter(torch.full((num_heads,), 1.0 / math.sqrt(self.head_dim)))

    def forward(self, q: Tensor, kv: Tensor, kv_mask: Tensor | None = None) -> Tensor:
        b, sq, d = q.shape
        skv = kv.shape[1]
        q_heads = self.q_proj(q).view(b, sq, self.num_heads, self.head_dim).transpose(1, 2)
        k_heads = self.k_proj(kv).view(b, skv, self.num_heads, self.head_dim).transpose(1, 2)
        v_heads = self.v_proj(kv).view(b, skv, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = kv_mask[:, None, None, :] if kv_mask is not None else None
        q_heads = (self.q_norm(q_heads) * self.attn_scale.view(1, -1, 1, 1)).to(v_heads.dtype)
        k_heads = self.k_norm(k_heads).to(v_heads.dtype)
        out = F.scaled_dot_product_attention(
            q_heads,
            k_heads,
            v_heads,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
            scale=1.0,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(b, sq, d))


class FeedForward(nn.Module):
    """Bias-free Linear -> GELU -> Linear -> Dropout FFN (Arc PIE)."""

    def __init__(self, d_model: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * ff_mult
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm residual cross-attention or self-attention Perceiver block (Arc PIE)."""

    def __init__(
        self, d_model: int, num_heads: int, ff_mult: int, dropout: float, *, is_cross: bool
    ) -> None:
        super().__init__()
        self.is_cross = is_cross
        self.norm_attn = RMSNorm(d_model)
        if is_cross:
            self.norm_kv = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm_ff = RMSNorm(d_model)
        self.ff = FeedForward(d_model, ff_mult, dropout)

    def forward(
        self, x: Tensor, kv: Tensor | None = None, kv_mask: Tensor | None = None
    ) -> Tensor:
        q_normed = self.norm_attn(x)
        if self.is_cross:
            if kv is None:
                raise ValueError("kv must be provided for cross-attention blocks")
            x = x + self.attn(q_normed, self.norm_kv(kv), kv_mask)
        else:
            x = x + self.attn(q_normed, q_normed, kv_mask)
        return x + self.ff(self.norm_ff(x))


class ModalityTokenizer(nn.Module):
    """Per-modality full-dim tokenizer: LayerNorm -> Dropout -> Linear -> type/slot emb -> LayerNorm."""

    def __init__(self, in_dim: int, d_model: int, n_tokens: int, dropout: float) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_tokens = n_tokens
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, n_tokens * d_model, bias=False)
        self.slot_emb = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, type_emb: Tensor) -> Tensor:
        h = self.proj(self.in_drop(self.in_norm(x))).view(x.shape[0], self.n_tokens, self.d_model)
        return self.out_norm(h + type_emb + self.slot_emb)


class ContextOutputAdapter(nn.Module):
    """Zero-initialized residual adapter conditioning pair features on cell context (Arc PIE)."""

    def __init__(self, d_ctx_emb: int, d_pair_hidden: int, dropout: float) -> None:
        super().__init__()
        proj = nn.Linear(d_ctx_emb, d_pair_hidden, bias=False)
        nn.init.zeros_(proj.weight)
        self.net = nn.Sequential(
            RMSNorm(d_ctx_emb + d_pair_hidden),
            nn.Linear(d_ctx_emb + d_pair_hidden, d_ctx_emb),
            nn.SiLU(),
            nn.Dropout(dropout),
            proj,
        )

    def forward(self, ctx_h: Tensor, pair_h: Tensor) -> Tensor:
        return self.net(torch.cat([ctx_h, pair_h], dim=-1))


class TahoePIENet(nn.Module):
    """Full-dim Multimodal Perceiver-IO Gene Bottleneck + Cell-State FiLM + Symmetric Pair Head."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        *,
        d_pair: int = PAIR_FEATURE_DIM,
        d_ctx: int = HumanCellContext.PAIR_DIM + HumanCellContext.STATE_DIM,
        use_ctx: bool = True,
        cfg: TahoePIEConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or TahoePIEConfig()
        d = self.cfg.d_model
        self.use_ctx = use_ctx
        self.d_gene = self.cfg.d_gene

        self.mod_tokenizers = nn.ModuleDict(
            {
                name: ModalityTokenizer(
                    int(modality_dims[name]),
                    d,
                    MODALITY_TOKENS[name],
                    dropout=self.cfg.dropout,
                )
                for name in MODALITY_NAMES
            }
        )
        self.source_type_embedding = nn.Embedding(len(MODALITY_NAMES), d)
        nn.init.normal_(self.source_type_embedding.weight, std=0.02)
        self.source_dropout = nn.Dropout(self.cfg.drop_src)

        self.latents = nn.Parameter(torch.randn(self.cfg.n_latents, d) * 0.02)
        self.latent_prenorm = RMSNorm(d)
        self.encoder = nn.ModuleList(
            [
                TransformerBlock(
                    d, self.cfg.num_heads, self.cfg.ff_mult, self.cfg.dropout, is_cross=True
                )
                for _ in range(self.cfg.n_encoder_layers)
            ]
        )
        self.processor = nn.ModuleList(
            [
                TransformerBlock(
                    d, self.cfg.num_heads, self.cfg.ff_mult, self.cfg.dropout, is_cross=False
                )
                for _ in range(self.cfg.n_processor_layers)
            ]
        )
        self.gene_queries = nn.Parameter(torch.randn(self.cfg.n_queries, d) * 0.02)
        self.query_prenorm = RMSNorm(d)
        self.decoder = nn.ModuleList(
            [
                TransformerBlock(
                    d, self.cfg.num_heads, self.cfg.ff_mult, self.cfg.dropout, is_cross=True
                )
                for _ in range(self.cfg.n_decoder_layers)
            ]
        )
        self.gene_out = nn.Sequential(
            nn.Linear(self.cfg.n_queries * d, self.cfg.d_gene, bias=False),
            RMSNorm(self.cfg.d_gene),
        )

        if use_ctx:
            self.ctx_enc = nn.Sequential(
                RMSNorm(d_ctx),
                nn.Linear(d_ctx, self.cfg.d_gene),
                nn.SiLU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(self.cfg.d_gene, self.cfg.d_gene),
                RMSNorm(self.cfg.d_gene),
            )
            self.ctx_film = nn.Linear(self.cfg.d_gene, 2 * self.cfg.d_gene)
            nn.init.zeros_(self.ctx_film.weight)
            nn.init.zeros_(self.ctx_film.bias)
            self.ctx_out_adapter = ContextOutputAdapter(
                self.cfg.d_gene, self.cfg.d_pair_hidden, self.cfg.dropout
            )
        else:
            self.ctx_enc = None
            self.ctx_film = None
            self.ctx_out_adapter = None

        bil_dim = self.cfg.n_bilinear * self.cfg.bilinear_rank
        self.bp = nn.Linear(self.cfg.d_gene, bil_dim, bias=False)
        self.bq = nn.Linear(self.cfg.d_gene, bil_dim, bias=False)
        self.pair_ev_enc = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
        )

        pair_in = 3 * self.cfg.d_gene + self.cfg.n_bilinear + 64
        self.pair_trunk = nn.Sequential(
            RMSNorm(pair_in),
            nn.Linear(pair_in, self.cfg.d_pair_hidden),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.d_pair_hidden, self.cfg.d_pair_hidden),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )
        self.pair_out = nn.Linear(self.cfg.d_pair_hidden, 3)

    def _build_kv(
        self, mod_feats: Mapping[str, Tensor], pres: Tensor
    ) -> tuple[Tensor, Tensor]:
        bsz = pres.shape[0]
        device = pres.device
        dtype = self.latents.dtype
        d = self.cfg.d_model

        kv_parts: list[Tensor] = []
        mask_parts: list[Tensor] = []
        for m, name in enumerate(MODALITY_NAMES):
            n_tok = MODALITY_TOKENS[name]
            pm = pres[:, m]
            if name not in mod_feats or not bool(pm.any()):
                continue
            tok_mod: ModalityTokenizer = self.mod_tokenizers[name]  # type: ignore[assignment]
            idx_m = pm.nonzero(as_tuple=True)[0]
            type_emb = self.source_dropout(self.source_type_embedding.weight[m]).view(1, 1, d)
            proj_m = tok_mod(mod_feats[name][idx_m].to(dtype=tok_mod.proj.weight.dtype), type_emb)
            tok_buf = torch.zeros(bsz, n_tok, d, device=device, dtype=proj_m.dtype)
            tok_buf = tok_buf.index_copy(0, idx_m, proj_m)
            kv_parts.append(tok_buf)
            mask_parts.append(pm[:, None].expand(bsz, n_tok))

        if not kv_parts:
            kv = torch.zeros(bsz, 1, d, device=device, dtype=dtype)
            kv_mask = torch.ones(bsz, 1, device=device, dtype=torch.bool)
            return kv, kv_mask
        return _with_kv_carrier(torch.cat(kv_parts, dim=1), torch.cat(mask_parts, dim=1))

    def encode_genes(self, mod_feats: Mapping[str, Tensor], pres: Tensor) -> Tensor:
        """Encode a batch of genes `(B, ...)` through the Perceiver-IO bottleneck into `(B, d_gene)`."""
        bsz = pres.shape[0]
        kv, kv_mask = self._build_kv(mod_feats, pres)
        z = self.latent_prenorm(self.latents.unsqueeze(0).expand(bsz, -1, -1))
        for block in self.encoder:
            z = block(z, kv=kv, kv_mask=kv_mask)
        for block in self.processor:
            z = block(z)
        q = self.query_prenorm(self.gene_queries.unsqueeze(0).expand(bsz, -1, -1))
        for block in self.decoder:
            q = block(q, kv=z, kv_mask=None)
        gene_emb = self.gene_out(q.flatten(1))
        any_pres = pres.any(dim=1).to(gene_emb.dtype).unsqueeze(-1)
        return gene_emb * any_pres

    def score_pairs(
        self,
        za: Tensor,
        zb: Tensor,
        pf: Tensor,
        cf: Tensor | None = None,
    ) -> Tensor:
        """Strictly symmetric pair scorer returning `[sl_logit, epi_pred, pol_logit]` `(B, 3)`."""
        ctx_h: Tensor | None = None
        has_ctx: Tensor | None = None
        if self.use_ctx and cf is not None and self.ctx_enc is not None and self.ctx_film is not None:
            has_ctx = (cf.abs().sum(dim=-1, keepdim=True) > 1e-6).to(za.dtype)
            ctx_h = self.ctx_enc(cf) * has_ctx
            gamma, beta = self.ctx_film(ctx_h).chunk(2, dim=-1)
            scale = 1.0 + 0.5 * torch.tanh(gamma) * has_ctx
            shift = 0.5 * beta * has_ctx
            za = za * scale + shift
            zb = zb * scale + shift

        bsz = za.shape[0]
        k, r = self.cfg.n_bilinear, self.cfg.bilinear_rank
        pa = self.bp(za).view(bsz, k, r)
        qa = self.bq(za).view(bsz, k, r)
        pb = self.bp(zb).view(bsz, k, r)
        qb = self.bq(zb).view(bsz, k, r)
        bil = (0.5 / math.sqrt(r)) * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1))

        ev_h = self.pair_ev_enc(pf)
        sym = torch.cat([0.5 * (za + zb), torch.abs(za - zb), za * zb, bil, ev_h], dim=-1)
        pair_h = self.pair_trunk(sym)
        if ctx_h is not None and has_ctx is not None and self.ctx_out_adapter is not None:
            pair_h = pair_h + self.ctx_out_adapter(ctx_h, pair_h) * has_ctx
        return self.pair_out(pair_h)

    def forward(
        self,
        mod_feats_a: Mapping[str, Tensor],
        pres_a: Tensor,
        mod_feats_b: Mapping[str, Tensor],
        pres_b: Tensor,
        pf: Tensor,
        cf: Tensor | None = None,
    ) -> Tensor:
        za = self.encode_genes(mod_feats_a, pres_a)
        zb = self.encode_genes(mod_feats_b, pres_b)
        return self.score_pairs(za, zb, pf, cf)
