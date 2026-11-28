#!/usr/bin/env python3
"""
ESM4SL / Struct2SL (2025/2026) — Protein Sequence + 3D Structure SL Predictor on SLB 1.

Strict CV3 & Zero-Leakage Implementation:
- Modalities: ESMC-6B sequence embeddings, SaProt-1B structure-aware sequence embeddings,
  AlphaFold 3D structural geometry/confidence descriptors (17 numeric features), and
  sequence homology identities (Ensembl paralog & DIAMOND).
- Strictly excludes PPI, STRING, GO, literature/text, expression, single-gene fitness inputs,
  gene IDs, and val/test labels.
- Fits shared cross-species TruncatedSVD(64) exclusively on training-split genes and combines
  them with exact full-dimensional cosine similarity & L2 distance so within-species (CV3)
  and zero-shot cross-species (xspecies) coordinates align cleanly.
- Strictly symmetric pair scoring: score(A, B) == score(B, A).
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

torch.set_num_threads(6)

from sl.data import ALL_SPECIES, DATA_DIR, HEADLINE_SPECIES, load_split
from sl.eval import _eval_screen, _weighted_avg, evaluate, save_result
from sl.features import load_gene_embeddings, load_pair_edges

AF_NUMERIC_COLS = [
    "n_res",
    "plddt_mean",
    "plddt_median",
    "frac_lt50",
    "frac_50_70",
    "frac_70_90",
    "frac_ge90",
    "longest_disordered",
    "n_conf_segments",
    "rg",
    "rg_norm",
    "asphericity",
    "mean_neighbors",
    "rel_contact_order",
    "frac_helix",
    "frac_strand",
    "frac_coil",
]

SVD_DIM = 64
PAIR_CHUNK = 65536


@dataclass
class RawStore:
    """In-memory cache of raw sequence/3D-structure modalities across all SLB 1 species."""

    keys: List[Tuple[str, str]]
    key_to_gid: Dict[Tuple[str, str], int]
    species_of_gid: np.ndarray
    esm_full: np.ndarray  # (N_genes, D_esm) float32 unit-normalized (0 if missing)
    has_esm: np.ndarray  # (N_genes,) float32 {0, 1}
    sa_full: np.ndarray  # (N_genes, D_sa) float32 unit-normalized (0 if missing)
    has_sa: np.ndarray  # (N_genes,) float32 {0, 1}
    af_raw: np.ndarray  # (N_genes, 17) float32 with NaNs where missing
    has_af: np.ndarray  # (N_genes,) float32 {0, 1}
    paralog_edges: Dict[str, Dict[Tuple[str, str], float]]
    diamond_edges: Dict[str, Dict[Tuple[str, str], float]]


@dataclass
class SplitPack:
    df: pl.DataFrame
    ga: np.ndarray  # (N,) int32 global gene id
    gb: np.ndarray  # (N,) int32 global gene id
    base_pair: np.ndarray  # (N, 12) precomputed raw full-dim/homology symmetric scalars
    y: np.ndarray  # (N,) float32
    score: np.ndarray  # (N,) float32 epistasis
    fit_a: np.ndarray  # (N,) float32
    fit_b: np.ndarray  # (N,) float32


@dataclass
class TrackFeatures:
    g_esm: torch.Tensor  # (N_genes, 66) float32
    g_sa: torch.Tensor  # (N_genes, 66) float32
    g_af: torch.Tensor  # (N_genes, 18) float32
    pair_mean: np.ndarray  # (D_pair,) float32
    pair_std: np.ndarray  # (D_pair,) float32


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.gelu(self.norm1(x)))
        h = self.drop(h)
        h = self.fc2(F.gelu(self.norm2(h)))
        return x + self.drop(h)


class ESM4SLStructNet(nn.Module):
    """
    Symmetric Deep Bilinear + Residual Interaction MLP (ESM4SL / Struct2SL).
    Strictly permutation-invariant: forward(A, B) == forward(B, A).
    """

    def __init__(
        self,
        esm_in_dim: int = 66,
        sa_in_dim: int = 66,
        af_in_dim: int = 18,
        pair_scalar_dim: int = 24,
        gene_hid: int = 160,
        bilinear_rank: int = 64,
        mlp_dim: int = 320,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        raw_gene_dim = esm_in_dim + sa_in_dim + af_in_dim  # 150

        self.esm_enc = nn.Sequential(
            nn.Linear(esm_in_dim, 112),
            nn.LayerNorm(112),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(112, 80),
            nn.LayerNorm(80),
            nn.GELU(),
        )
        self.sa_enc = nn.Sequential(
            nn.Linear(sa_in_dim, 112),
            nn.LayerNorm(112),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(112, 80),
            nn.LayerNorm(80),
            nn.GELU(),
        )
        self.af_enc = nn.Sequential(
            nn.Linear(af_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )

        self.gene_proj = nn.Sequential(
            nn.Linear(80 + 80 + 48 + raw_gene_dim, gene_hid),
            nn.LayerNorm(gene_hid),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(gene_hid, gene_hid),
            nn.LayerNorm(gene_hid),
            nn.GELU(),
        )

        # Low-rank symmetric bilinear interaction: u_a^T (P^T diag(w) P) u_b
        self.bilinear_proj = nn.Linear(gene_hid, bilinear_rank, bias=False)
        self.bilinear_weights = nn.Parameter(torch.ones(bilinear_rank) * 0.1)

        # Cross-modal symmetric bilinear projections (ESMC <-> SaProt <-> AlphaFold 3D)
        self.cross_esm = nn.Linear(80, 32, bias=False)
        self.cross_sa = nn.Linear(80, 32, bias=False)
        self.cross_af = nn.Linear(48, 32, bias=False)

        in_dim = (
            3 * raw_gene_dim
            + 3 * gene_hid
            + (bilinear_rank + 1)
            + 96
            + pair_scalar_dim
        )

        self.pair_in = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = ResidualBlock(mlp_dim, dropout=dropout)
        self.block2 = ResidualBlock(mlp_dim, dropout=dropout)
        self.norm_out = nn.LayerNorm(mlp_dim)
        self.head_sl = nn.Linear(mlp_dim, 1)
        self.head_epi = nn.Linear(mlp_dim, 1)

    def encode_gene(
        self, z_esm: torch.Tensor, z_sa: torch.Tensor, z_af: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = torch.cat([z_esm, z_sa, z_af], dim=-1)
        h_esm = self.esm_enc(z_esm)
        h_sa = self.sa_enc(z_sa)
        h_af = self.af_enc(z_af)
        u = self.gene_proj(torch.cat([h_esm, h_sa, h_af, raw], dim=-1))
        return raw, u, h_esm, h_sa, h_af

    def forward_encoded(
        self,
        raw_a: torch.Tensor,
        u_a: torch.Tensor,
        he_a: torch.Tensor,
        hs_a: torch.Tensor,
        ha_a: torch.Tensor,
        raw_b: torch.Tensor,
        u_b: torch.Tensor,
        he_b: torch.Tensor,
        hs_b: torch.Tensor,
        ha_b: torch.Tensor,
        pair_scalars: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Strictly symmetric elementwise combinations [z_a + z_b, |z_a - z_b|, z_a * z_b]
        raw_sym = torch.cat(
            [raw_a + raw_b, torch.abs(raw_a - raw_b), raw_a * raw_b], dim=-1
        )
        u_sym = torch.cat([u_a + u_b, torch.abs(u_a - u_b), u_a * u_b], dim=-1)

        # Low-rank symmetric bilinear interaction u_a^T W u_b
        pa = self.bilinear_proj(u_a)
        pb = self.bilinear_proj(u_b)
        bilin_vec = pa * pb
        bilin_scalar = (bilin_vec * self.bilinear_weights).sum(dim=-1, keepdim=True)

        # Cross-modal symmetric bilinear terms
        ce_a, ce_b = self.cross_esm(he_a), self.cross_esm(he_b)
        cs_a, cs_b = self.cross_sa(hs_a), self.cross_sa(hs_b)
        ca_a, ca_b = self.cross_af(ha_a), self.cross_af(ha_b)
        cross_es = ce_a * cs_b + ce_b * cs_a
        cross_ea = ce_a * ca_b + ce_b * ca_a
        cross_s_af = cs_a * ca_b + cs_b * ca_a

        x = torch.cat(
            [
                raw_sym,
                u_sym,
                bilin_vec,
                bilin_scalar,
                cross_es,
                cross_ea,
                cross_s_af,
                pair_scalars,
            ],
            dim=-1,
        )
        h = self.pair_in(x)
        h = self.block1(h)
        h = self.block2(h)
        h = F.gelu(self.norm_out(h))
        return self.head_sl(h).squeeze(-1), self.head_epi(h).squeeze(-1)

    def forward(
        self,
        z_esm_a: torch.Tensor,
        z_sa_a: torch.Tensor,
        z_af_a: torch.Tensor,
        z_esm_b: torch.Tensor,
        z_sa_b: torch.Tensor,
        z_af_b: torch.Tensor,
        pair_scalars: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_a = self.encode_gene(z_esm_a, z_sa_a, z_af_a)
        enc_b = self.encode_gene(z_esm_b, z_sa_b, z_af_b)
        return self.forward_encoded(*enc_a, *enc_b, pair_scalars)


def load_raw_store(splits: Dict[str, pl.DataFrame]) -> RawStore:
    """Load sequence embeddings, AlphaFold 3D geometry, and homology edges once across species."""
    genes_by_sp: Dict[str, set[str]] = {sp: set() for sp in ALL_SPECIES}
    for df in splits.values():
        for sp, grp in df.select(["species", "gene_a", "gene_b"]).group_by("species"):
            sp_name = sp[0] if isinstance(sp, tuple) else sp
            if sp_name in genes_by_sp:
                genes_by_sp[sp_name].update(grp["gene_a"].to_list())
                genes_by_sp[sp_name].update(grp["gene_b"].to_list())

    keys: List[Tuple[str, str]] = []
    sp_gene_lists: Dict[str, List[str]] = {}
    for sp in ALL_SPECIES:
        g_sorted = sorted(genes_by_sp[sp])
        sp_gene_lists[sp] = g_sorted
        for g in g_sorted:
            keys.append((sp, g))
    key_to_gid = {k: i for i, k in enumerate(keys)}
    species_of_gid = np.array([k[0] for k in keys], dtype=object)
    n_total = len(keys)

    # Probe embedding dimensions and load per species
    loaded_sp: Dict[str, Dict[str, np.ndarray]] = {}
    esm_dim = 0
    sa_dim = 0
    for sp in ALL_SPECIES:
        g_list = sp_gene_lists[sp]
        if not g_list:
            continue
        _, emb_map = load_gene_embeddings(
            sp, ["esmc_6b", "saprot_1b"], genes=g_list, pca_dim=None
        )
        loaded_sp[sp] = emb_map
        if "esmc_6b" in emb_map and emb_map["esmc_6b"].shape[1] > 0:
            esm_dim = emb_map["esmc_6b"].shape[1]
        if "saprot_1b" in emb_map and emb_map["saprot_1b"].shape[1] > 0:
            sa_dim = emb_map["saprot_1b"].shape[1]

    esm_full = np.zeros((n_total, esm_dim), dtype=np.float32)
    sa_full = np.zeros((n_total, sa_dim), dtype=np.float32)
    offset = 0
    for sp in ALL_SPECIES:
        g_list = sp_gene_lists[sp]
        m = len(g_list)
        if m == 0:
            continue
        emb_map = loaded_sp.get(sp, {})
        if "esmc_6b" in emb_map and emb_map["esmc_6b"].shape[1] == esm_dim:
            esm_full[offset : offset + m] = emb_map["esmc_6b"]
        if "saprot_1b" in emb_map and emb_map["saprot_1b"].shape[1] == sa_dim:
            sa_full[offset : offset + m] = emb_map["saprot_1b"]
        offset += m

    has_esm = (np.linalg.norm(esm_full, axis=1) > 0.5).astype(np.float32)
    has_sa = (np.linalg.norm(sa_full, axis=1) > 0.5).astype(np.float32)

    # Load AlphaFold 3D structural descriptors
    af_path = DATA_DIR / "features" / "structure_af.parquet"
    af_df = (
        pl.read_parquet(af_path)
        .select(["species", "gene_id", *AF_NUMERIC_COLS])
        .group_by(["species", "gene_id"])
        .agg([pl.col(c).mean() for c in AF_NUMERIC_COLS])
    )
    af_raw = np.full((n_total, len(AF_NUMERIC_COLS)), np.nan, dtype=np.float32)
    has_af = np.zeros(n_total, dtype=np.float32)
    af_vals = af_df.select(AF_NUMERIC_COLS).to_numpy().astype(np.float32)
    for idx_row, (sp, gid) in enumerate(
        zip(af_df["species"].to_list(), af_df["gene_id"].to_list())
    ):
        g_idx = key_to_gid.get((sp, gid))
        if g_idx is not None:
            af_raw[g_idx] = af_vals[idx_row]
            has_af[g_idx] = 1.0

    # Load sequence homology edge dicts (paralog + DIAMOND)
    paralog_edges: Dict[str, Dict[Tuple[str, str], float]] = {}
    diamond_edges: Dict[str, Dict[Tuple[str, str], float]] = {}
    for sp in ALL_SPECIES:
        if sp_gene_lists[sp]:
            paralog_edges[sp] = load_pair_edges(sp, "paralog")
            diamond_edges[sp] = load_pair_edges(sp, "diamond")

    return RawStore(
        keys=keys,
        key_to_gid=key_to_gid,
        species_of_gid=species_of_gid,
        esm_full=esm_full,
        has_esm=has_esm,
        sa_full=sa_full,
        has_sa=has_sa,
        af_raw=af_raw,
        has_af=has_af,
        paralog_edges=paralog_edges,
        diamond_edges=diamond_edges,
    )


def compute_base_pair_scalars(
    df: pl.DataFrame, store: RawStore
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute parameter-free, strictly symmetric full-dim sequence/fold distances and homology edges.
    Columns (12):
      0: esmc_cos, 1: esmc_l2, 2: both_esm, 3: any_esm,
      4: saprot_cos, 5: saprot_l2, 6: both_sa, 7: any_sa,
      8: paralog_id, 9: paralog_bin, 10: diamond_id, 11: diamond_bin
    """
    n = df.height
    sp_list = df["species"].to_list()
    ga_list = df["gene_a"].to_list()
    gb_list = df["gene_b"].to_list()

    k2g = store.key_to_gid
    ga = np.fromiter((k2g[(s, a)] for s, a in zip(sp_list, ga_list)), dtype=np.int32, count=n)
    gb = np.fromiter((k2g[(s, b)] for s, b in zip(sp_list, gb_list)), dtype=np.int32, count=n)

    out = np.zeros((n, 12), dtype=np.float32)
    sqrt2 = math.sqrt(2.0)

    # Sequence homology lookups (canonicalized unordered key guarantees f(A,B) == f(B,A))
    para_map = store.paralog_edges
    dia_map = store.diamond_edges
    p_arr = np.zeros(n, dtype=np.float32)
    d_arr = np.zeros(n, dtype=np.float32)
    for i, (s, a, b) in enumerate(zip(sp_list, ga_list, gb_list)):
        key = (a, b) if a < b else (b, a)
        pv = para_map.get(s, {}).get(key, 0.0)
        dv = dia_map.get(s, {}).get(key, 0.0)
        if pv > 0.0:
            p_arr[i] = pv
        if dv > 0.0:
            d_arr[i] = dv

    out[:, 8] = p_arr
    out[:, 9] = (p_arr > 0.0).astype(np.float32)
    out[:, 10] = d_arr
    out[:, 11] = (d_arr > 0.0).astype(np.float32)

    # Chunked full-dim cosine & L2 distance
    for s0 in range(0, n, PAIR_CHUNK):
        s1 = min(n, s0 + PAIR_CHUNK)
        ia = ga[s0:s1]
        ib = gb[s0:s1]

        he_a = store.has_esm[ia]
        he_b = store.has_esm[ib]
        both_e = he_a * he_b
        any_e = np.maximum(he_a, he_b)
        e_cos = np.einsum("ij,ij->i", store.esm_full[ia], store.esm_full[ib]) * both_e
        e_cos = np.clip(e_cos, -1.0, 1.0)
        e_l2 = np.where(
            both_e > 0.5,
            np.sqrt(np.maximum(0.0, 2.0 - 2.0 * e_cos)),
            sqrt2,
        )
        out[s0:s1, 0] = e_cos
        out[s0:s1, 1] = e_l2
        out[s0:s1, 2] = both_e
        out[s0:s1, 3] = any_e

        hs_a = store.has_sa[ia]
        hs_b = store.has_sa[ib]
        both_s = hs_a * hs_b
        any_s = np.maximum(hs_a, hs_b)
        s_cos = np.einsum("ij,ij->i", store.sa_full[ia], store.sa_full[ib]) * both_s
        s_cos = np.clip(s_cos, -1.0, 1.0)
        s_l2 = np.where(
            both_s > 0.5,
            np.sqrt(np.maximum(0.0, 2.0 - 2.0 * s_cos)),
            sqrt2,
        )
        out[s0:s1, 4] = s_cos
        out[s0:s1, 5] = s_l2
        out[s0:s1, 6] = both_s
        out[s0:s1, 7] = any_s

    return ga, gb, out


def build_split_pack(df: pl.DataFrame, store: RawStore) -> SplitPack:
    ga, gb, base_pair = compute_base_pair_scalars(df, store)
    y = df["label"].to_numpy().astype(np.float32)
    score = df["score"].to_numpy().astype(np.float32)
    fit_a = df["fit_a"].fill_null(float("nan")).to_numpy().astype(np.float32)
    fit_b = df["fit_b"].fill_null(float("nan")).to_numpy().astype(np.float32)
    return SplitPack(
        df=df,
        ga=ga,
        gb=gb,
        base_pair=base_pair,
        y=y,
        score=score,
        fit_a=fit_a,
        fit_b=fit_b,
    )


def fit_track_representations(
    store: RawStore, train_gids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit shared 64d TruncatedSVD for ESMC-6B and SaProt-1B + 17d AlphaFold standardization
    STRICTLY on training genes (`train_gids`). Zero val/test genes are used.
    """
    n_genes = len(store.keys)

    # 1. Shared 64d TruncatedSVD for ESMC-6B
    esm_tr_mask = store.has_esm[train_gids] > 0.5
    esm_tr_gids = train_gids[esm_tr_mask]
    svd_esm = TruncatedSVD(n_components=SVD_DIM, random_state=0)
    svd_esm.fit(store.esm_full[esm_tr_gids])

    esm_svd = np.zeros((n_genes, SVD_DIM), dtype=np.float32)
    present_esm = np.flatnonzero(store.has_esm > 0.5)
    esm_svd[present_esm] = svd_esm.transform(store.esm_full[present_esm]).astype(np.float32)
    esm_svd_norm = np.linalg.norm(esm_svd, axis=1, keepdims=True)
    esm_svd_unit = np.divide(esm_svd, np.maximum(esm_svd_norm, 1e-8)) * store.has_esm[:, None]
    esm_scale = float(np.sqrt(np.mean(esm_svd[esm_tr_gids] ** 2)) + 1e-6)
    g_esm = np.concatenate(
        [
            esm_svd / esm_scale,
            esm_svd_norm,
            store.has_esm[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    # 2. Shared 64d TruncatedSVD for SaProt-1B
    sa_tr_mask = store.has_sa[train_gids] > 0.5
    sa_tr_gids = train_gids[sa_tr_mask]
    svd_sa = TruncatedSVD(n_components=SVD_DIM, random_state=0)
    svd_sa.fit(store.sa_full[sa_tr_gids])

    sa_svd = np.zeros((n_genes, SVD_DIM), dtype=np.float32)
    present_sa = np.flatnonzero(store.has_sa > 0.5)
    sa_svd[present_sa] = svd_sa.transform(store.sa_full[present_sa]).astype(np.float32)
    sa_svd_norm = np.linalg.norm(sa_svd, axis=1, keepdims=True)
    sa_svd_unit = np.divide(sa_svd, np.maximum(sa_svd_norm, 1e-8)) * store.has_sa[:, None]
    sa_scale = float(np.sqrt(np.mean(sa_svd[sa_tr_gids] ** 2)) + 1e-6)
    g_sa = np.concatenate(
        [
            sa_svd / sa_scale,
            sa_svd_norm,
            store.has_sa[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    # 3. Standardize 17 AlphaFold 3D geometry descriptors using train-gene mean/std
    af_tr = store.af_raw[train_gids]
    af_mean = np.nanmean(af_tr, axis=0)
    af_mean = np.where(np.isfinite(af_mean), af_mean, 0.0).astype(np.float32)
    af_std = np.nanstd(af_tr, axis=0)
    af_std = np.where(np.isfinite(af_std) & (af_std > 1e-6), af_std, 1.0).astype(np.float32)

    af_std_mat = (store.af_raw - af_mean[None, :]) / af_std[None, :]
    af_std_mat = np.nan_to_num(af_std_mat, nan=0.0, posinf=5.0, neginf=-5.0)
    af_std_mat = np.clip(af_std_mat, -5.0, 5.0).astype(np.float32)
    af_std_mat *= store.has_af[:, None]

    g_af = np.concatenate([af_std_mat, store.has_af[:, None]], axis=1).astype(np.float32)
    return g_esm, g_sa, g_af, esm_svd_unit, sa_svd_unit


def build_pair_scalars(
    ga: np.ndarray,
    gb: np.ndarray,
    base_pair: np.ndarray,
    g_af: np.ndarray,
    esm_svd_unit: np.ndarray,
    sa_svd_unit: np.ndarray,
    pair_mean: np.ndarray | None = None,
    pair_std: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assemble 24 strictly symmetric pairwise sequence + 3D structural features:
      0..11: base_pair (full-dim esmc/saprot cos & L2, presence, paralog, diamond)
      12: esmc 64d SVD cosine
      13: saprot 64d SVD cosine
      14: 17d AlphaFold 3D structural cosine
      15: 17d AlphaFold 3D structural normalized L2
      16: both_af
      17: any_af
      18: AlphaFold secondary-structure L1 distance (helix/strand/coil)
      19: AlphaFold size compatibility |z_n_res_a - z_n_res_b|
      20: AlphaFold minimum pLDDT confidence min(z_plddt_a, z_plddt_b)
      21: max(paralog_id, diamond_id)
      22: saprot_cos - esmc_cos (3D fold similarity excess over primary sequence)
      23: (1 - paralog_bin) * saprot_cos (non-paralog structural similarity)
    """
    n = len(ga)
    feats = np.empty((n, 24), dtype=np.float32)
    feats[:, :12] = base_pair

    af_vec = g_af[:, :17]
    has_af = g_af[:, 17]
    af_norms = np.linalg.norm(af_vec, axis=1)
    sqrt2 = math.sqrt(2.0)

    for s0 in range(0, n, PAIR_CHUNK):
        s1 = min(n, s0 + PAIR_CHUNK)
        ia = ga[s0:s1]
        ib = gb[s0:s1]

        both_e = base_pair[s0:s1, 2]
        both_s = base_pair[s0:s1, 6]
        feats[s0:s1, 12] = (
            np.einsum("ij,ij->i", esm_svd_unit[ia], esm_svd_unit[ib]) * both_e
        )
        feats[s0:s1, 13] = (
            np.einsum("ij,ij->i", sa_svd_unit[ia], sa_svd_unit[ib]) * both_s
        )

        ha = has_af[ia]
        hb = has_af[ib]
        both_a = ha * hb
        any_a = np.maximum(ha, hb)
        afa = af_vec[ia]
        afb = af_vec[ib]
        denom = np.maximum(af_norms[ia] * af_norms[ib], 1e-6)
        af_cos = np.clip(np.einsum("ij,ij->i", afa, afb) / denom, -1.0, 1.0) * both_a
        af_l2 = np.where(
            both_a > 0.5,
            np.linalg.norm(afa - afb, axis=1) / math.sqrt(17.0),
            sqrt2,
        )
        # Secondary structure cols: 14, 15, 16 (frac_helix, frac_strand, frac_coil)
        ss_l1 = np.where(
            both_a > 0.5,
            np.abs(afa[:, 14:17] - afb[:, 14:17]).mean(axis=1),
            1.0,
        )
        len_diff = np.where(both_a > 0.5, np.abs(afa[:, 0] - afb[:, 0]), 1.0)
        plddt_min = np.where(both_a > 0.5, np.minimum(afa[:, 1], afb[:, 1]), 0.0)

        feats[s0:s1, 14] = af_cos
        feats[s0:s1, 15] = af_l2
        feats[s0:s1, 16] = both_a
        feats[s0:s1, 17] = any_a
        feats[s0:s1, 18] = ss_l1
        feats[s0:s1, 19] = len_diff
        feats[s0:s1, 20] = plddt_min

    max_seq = np.maximum(base_pair[:, 8], base_pair[:, 10])
    feats[:, 21] = max_seq
    feats[:, 22] = base_pair[:, 4] - base_pair[:, 0]
    feats[:, 23] = (1.0 - base_pair[:, 9]) * base_pair[:, 4]

    feats = np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)
    if pair_mean is None or pair_std is None:
        pair_mean = feats.mean(axis=0).astype(np.float32)
        pair_std = feats.std(axis=0).astype(np.float32)
        pair_std = np.where(pair_std > 1e-5, pair_std, 1.0).astype(np.float32)

    normed = np.clip((feats - pair_mean[None, :]) / pair_std[None, :], -6.0, 6.0).astype(
        np.float32
    )
    return normed, pair_mean, pair_std


@dataclass
class ScreenSamplerInfo:
    species: str
    pos_idx: np.ndarray
    neg_idx: np.ndarray
    seq_neg_idx: np.ndarray
    pos_bins: np.ndarray | None
    bin_to_neg: Dict[int, np.ndarray]
    quota_pos: int


def prepare_training_sampler(
    pack: SplitPack,
    raw_saprot_cos: np.ndarray,
    raw_max_seq: np.ndarray,
    target_epoch_pos: int = 36000,
) -> Tuple[List[ScreenSamplerInfo], np.ndarray]:
    """
    Build per-screen standardized `-epistasis` regression targets and fitness-matched +
    sequence-hard negative pools for balanced multi-species training.
    """
    df_idx = pack.df.select(["species", "source", "context"]).with_row_index("idx")
    n = pack.df.height
    z_epi = np.zeros(n, dtype=np.float32)

    raw_screens: List[Tuple[str, np.ndarray, np.ndarray]] = []
    species_raw_weight: Dict[str, float] = {}

    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        neg_ep = -pack.score[idx]
        med = float(np.median(neg_ep))
        std = float(np.std(neg_ep))
        if not np.isfinite(std) or std < 1e-5:
            std = 1.0
        z_epi[idx] = np.clip((neg_ep - med) / std, -5.0, 5.0)

        y_s = pack.y[idx]
        pos_local = idx[y_s > 0.5]
        neg_local = idx[y_s <= 0.5]
        if len(pos_local) == 0 or len(neg_local) == 0:
            continue
        raw_screens.append((sp, pos_local, neg_local))
        species_raw_weight[sp] = species_raw_weight.get(sp, 0.0) + math.sqrt(len(pos_local))

    # Equalize species budgets across present headline/training species so yeast screens
    # cannot drown out human/fission-yeast/metazoan screens
    present_sps = sorted(species_raw_weight.keys())
    sp_target: Dict[str, float] = {}
    hl_present = [s for s in HEADLINE_SPECIES if s in species_raw_weight]
    other_present = [s for s in present_sps if s not in HEADLINE_SPECIES]
    if hl_present and other_present:
        hl_share = 0.85 / len(hl_present)
        oth_share = 0.15 / len(other_present)
        for s in hl_present:
            sp_target[s] = target_epoch_pos * hl_share
        for s in other_present:
            sp_target[s] = target_epoch_pos * oth_share
    else:
        share = 1.0 / max(1, len(present_sps))
        for s in present_sps:
            sp_target[s] = target_epoch_pos * share

    samplers: List[ScreenSamplerInfo] = []
    for sp, pos_idx, neg_idx in raw_screens:
        w_screen = math.sqrt(len(pos_idx)) / max(species_raw_weight[sp], 1e-6)
        quota_pos = max(8, int(round(sp_target[sp] * w_screen)))

        # Sequence/structure hard negatives within this screen
        hard_mask = (raw_max_seq[neg_idx] > 0.0) | (raw_saprot_cos[neg_idx] > 0.35)
        seq_neg_idx = neg_idx[hard_mask]

        # Fitness-quantile bins on (min(fit_a, fit_b), max(fit_a, fit_b))
        all_s = np.concatenate([pos_idx, neg_idx])
        fa_s = pack.fit_a[all_s]
        fb_s = pack.fit_b[all_s]
        fin = np.isfinite(fa_s) & np.isfinite(fb_s)
        pos_bins: np.ndarray | None = None
        bin_to_neg: Dict[int, np.ndarray] = {}

        if fin.sum() >= 50:
            f_lo = np.minimum(fa_s[fin], fb_s[fin])
            f_hi = np.maximum(fa_s[fin], fb_s[fin])
            q_lo = np.unique(np.quantile(f_lo, np.linspace(0, 1, 7)[1:-1]))
            q_hi = np.unique(np.quantile(f_hi, np.linspace(0, 1, 7)[1:-1]))
            stride = len(q_hi) + 1

            fa_p, fb_p = pack.fit_a[pos_idx], pack.fit_b[pos_idx]
            fin_p = np.isfinite(fa_p) & np.isfinite(fb_p)
            pos_bins = np.full(len(pos_idx), -1, dtype=np.int32)
            if fin_p.any():
                b_lo = np.searchsorted(q_lo, np.minimum(fa_p[fin_p], fb_p[fin_p]), side="right")
                b_hi = np.searchsorted(q_hi, np.maximum(fa_p[fin_p], fb_p[fin_p]), side="right")
                pos_bins[fin_p] = b_lo * stride + b_hi

            fa_n, fb_n = pack.fit_a[neg_idx], pack.fit_b[neg_idx]
            fin_n = np.isfinite(fa_n) & np.isfinite(fb_n)
            if fin_n.any():
                neg_fin_idx = neg_idx[fin_n]
                nb_lo = np.searchsorted(q_lo, np.minimum(fa_n[fin_n], fb_n[fin_n]), side="right")
                nb_hi = np.searchsorted(q_hi, np.maximum(fa_n[fin_n], fb_n[fin_n]), side="right")
                nb = nb_lo * stride + nb_hi
                order = np.argsort(nb, kind="mergesort")
                nb_sorted = nb[order]
                neg_sorted = neg_fin_idx[order]
                uniq_b, starts, counts = np.unique(
                    nb_sorted, return_index=True, return_counts=True
                )
                for b_val, st, ct in zip(uniq_b, starts, counts):
                    bin_to_neg[int(b_val)] = neg_sorted[st : st + ct]

        samplers.append(
            ScreenSamplerInfo(
                species=sp,
                pos_idx=pos_idx,
                neg_idx=neg_idx,
                seq_neg_idx=seq_neg_idx,
                pos_bins=pos_bins,
                bin_to_neg=bin_to_neg,
                quota_pos=quota_pos,
            )
        )

    return samplers, z_epi


def sample_epoch_indices(
    samplers: List[ScreenSamplerInfo], rng: np.random.Generator, neg_ratio: float = 2.5
) -> np.ndarray:
    """Sample balanced positives + (fitness-matched, sequence-hard, uniform) negatives."""
    chunks: List[np.ndarray] = []
    for s in samplers:
        n_p = len(s.pos_idx)
        q = s.quota_pos
        if q <= n_p:
            sel_local = rng.choice(n_p, size=q, replace=False)
        else:
            sel_local = rng.choice(n_p, size=q, replace=True)
        chosen_pos = s.pos_idx[sel_local]
        chunks.append(chosen_pos)

        n_neg_total = max(4, int(round(q * neg_ratio)))
        n_fit = int(round(n_neg_total * 0.55))
        n_seq = int(round(n_neg_total * 0.15)) if len(s.seq_neg_idx) > 0 else 0
        n_uni = n_neg_total - n_fit - n_seq

        if n_fit > 0 and s.pos_bins is not None and s.bin_to_neg:
            pb = s.pos_bins[sel_local]
            pb_rep = rng.choice(pb, size=n_fit, replace=True)
            fit_neg = np.empty(n_fit, dtype=np.int64)
            uniq_b, inv = np.unique(pb_rep, return_inverse=True)
            for bi, b_val in enumerate(uniq_b):
                mask = inv == bi
                cnt = int(mask.sum())
                pool = s.bin_to_neg.get(int(b_val))
                if pool is not None and len(pool) > 0:
                    fit_neg[mask] = pool[rng.integers(0, len(pool), size=cnt)]
                else:
                    fit_neg[mask] = s.neg_idx[rng.integers(0, len(s.neg_idx), size=cnt)]
            chunks.append(fit_neg)
        else:
            n_uni += n_fit

        if n_seq > 0 and len(s.seq_neg_idx) > 0:
            chunks.append(s.seq_neg_idx[rng.integers(0, len(s.seq_neg_idx), size=n_seq)])

        if n_uni > 0:
            chunks.append(s.neg_idx[rng.integers(0, len(s.neg_idx), size=n_uni)])

    all_idx = np.concatenate(chunks)
    rng.shuffle(all_idx)
    return all_idx


@torch.no_grad()
def predict_pair_heads(
    model: ESM4SLStructNet,
    tf: TrackFeatures,
    ga: np.ndarray,
    gb: np.ndarray,
    pair_scalars: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode unique genes once, then evaluate pair interaction blocks in fast chunks."""
    model.eval()
    raw_g, u_g, he_g, hs_g, ha_g = model.encode_gene(tf.g_esm, tf.g_sa, tf.g_af)

    n = len(ga)
    logits = np.empty(n, dtype=np.float32)
    epis = np.empty(n, dtype=np.float32)
    chunk = 32768
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        ia = torch.from_numpy(ga[s0:s1]).long()
        ib = torch.from_numpy(gb[s0:s1]).long()
        ps = torch.from_numpy(pair_scalars[s0:s1])
        lg, ep = model.forward_encoded(
            raw_g[ia],
            u_g[ia],
            he_g[ia],
            hs_g[ia],
            ha_g[ia],
            raw_g[ib],
            u_g[ib],
            he_g[ib],
            hs_g[ib],
            ha_g[ib],
            ps,
        )
        logits[s0:s1] = lg.numpy()
        epis[s0:s1] = ep.numpy()
    return logits, epis


def evaluate_df_fast(df: pl.DataFrame, preds: np.ndarray) -> Dict[str, Any]:
    """In-memory SLB 1 screen/species scorer matching `sl.eval.evaluate` for arbitrary subset DataFrames."""
    y_all = df["label"].to_numpy().astype(np.int8)
    epi_all = df["score"].to_numpy().astype(np.float64)
    fa_all = df["fit_a"].to_numpy().astype(np.float64)
    fb_all = df["fit_b"].to_numpy().astype(np.float64)
    para_all = df["is_paralog"].to_numpy().astype(bool)
    pred_arr = np.asarray(preds, dtype=np.float64)

    df_idx = df.select(["species", "source", "context"]).with_row_index("idx")
    by_species: Dict[str, List[Dict[str, float]]] = {}
    for (sp, _, _), grp in df_idx.group_by(["species", "source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy()
        res = _eval_screen(
            y_all[idx], pred_arr[idx], epi_all[idx], fa_all[idx], fb_all[idx], para_all[idx]
        )
        if res is not None:
            by_species.setdefault(sp, []).append(res)

    metrics = ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    species_summary: Dict[str, Dict[str, float]] = {}
    for sp, s_list in sorted(by_species.items()):
        species_summary[sp] = {
            m: _weighted_avg([(r[m], math.sqrt(r["pos"])) for r in s_list]) for m in metrics
        }
    present_hl = [sp for sp in HEADLINE_SPECIES if sp in species_summary]
    target_sps = present_hl if present_hl else list(species_summary.keys())
    headline = {
        m: float(np.nanmean([species_summary[sp][m] for sp in target_sps]))
        for m in metrics
    }
    return {"headline": headline, "species": species_summary}


def composite_val_score(hl: Dict[str, float]) -> float:
    np_v = hl["nonpara_auroc"] if np.isfinite(hl["nonpara_auroc"]) else hl["auroc"]
    mf_v = hl["mf_auroc"] if np.isfinite(hl["mf_auroc"]) else hl["auroc"]
    sp_v = hl["spearman"] if np.isfinite(hl["spearman"]) else 0.0
    return 0.45 * hl["auroc"] + 0.25 * mf_v + 0.20 * np_v + 0.10 * sp_v


def train_single_seed(
    seed: int,
    tf: TrackFeatures,
    train_pack: SplitPack,
    train_pair_scalars: np.ndarray,
    samplers: List[ScreenSamplerInfo],
    z_epi: np.ndarray,
    val_pack: SplitPack,
    val_pair_scalars: np.ndarray,
    epochs: int = 16,
    batch_size: int = 2048,
    patience: int = 4,
) -> ESM4SLStructNet:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = ESM4SLStructNet(
        esm_in_dim=tf.g_esm.shape[1],
        sa_in_dim=tf.g_sa.shape[1],
        af_in_dim=tf.g_af.shape[1],
        pair_scalar_dim=train_pair_scalars.shape[1],
        gene_hid=160,
        bilinear_rank=64,
        mlp_dim=320,
        dropout=0.20,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=3e-5
    )

    best_score = -1e9
    best_state: Dict[str, torch.Tensor] | None = None
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_idx = sample_epoch_indices(samplers, rng, neg_ratio=2.5)
        n_ep = len(ep_idx)

        for b0 in range(0, n_ep, batch_size):
            b_idx = ep_idx[b0 : b0 + batch_size]
            if len(b_idx) < 16:
                continue
            ia = torch.from_numpy(train_pack.ga[b_idx]).long()
            ib = torch.from_numpy(train_pack.gb[b_idx]).long()
            ps = torch.from_numpy(train_pair_scalars[b_idx])
            yb = torch.from_numpy(train_pack.y[b_idx])
            eb = torch.from_numpy(z_epi[b_idx])

            # Randomly swap (A, B) -> (B, A) 50% of the time during training as an extra
            # symmetry regularizer alongside architectural permutation invariance
            if rng.random() < 0.5:
                ia, ib = ib, ia

            optimizer.zero_grad(set_to_none=True)
            logit, pred_epi = model(
                tf.g_esm[ia],
                tf.g_sa[ia],
                tf.g_af[ia],
                tf.g_esm[ib],
                tf.g_sa[ib],
                tf.g_af[ib],
                ps,
            )
            loss_bce = F.binary_cross_entropy_with_logits(logit, yb)
            loss_epi = F.huber_loss(pred_epi, eb, delta=1.0)
            loss = loss_bce + 0.35 * loss_epi
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

        val_logits, val_epis = predict_pair_heads(
            model, tf, val_pack.ga, val_pack.gb, val_pair_scalars
        )
        val_pred = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0))) + 0.15 * np.tanh(
            val_epis * 0.5
        )
        val_res = evaluate_df_fast(val_pack.df, val_pred)
        sc = composite_val_score(val_res["headline"])

        if sc > best_score + 1e-5:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience and epoch >= 7:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def calibrate_head_blend(
    val_df: pl.DataFrame, val_prob: np.ndarray, val_epi: np.ndarray
) -> float:
    """Tune continuous `-epistasis` head weight strictly on validation split."""
    epi_sig = 1.0 / (1.0 + np.exp(-np.clip(val_epi, -20.0, 20.0)))
    best_w = 0.20
    best_s = -1e9
    for w in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        pred = (1.0 - w) * val_prob + w * epi_sig
        s = composite_val_score(evaluate_df_fast(val_df, pred)["headline"])
        if s > best_s:
            best_s = s
            best_w = w
    return best_w


def verify_strict_symmetry(
    models: List[ESM4SLStructNet],
    tf: TrackFeatures,
    store: RawStore,
    test_df: pl.DataFrame,
    esm_svd_unit: np.ndarray,
    sa_svd_unit: np.ndarray,
    blend_w: float,
) -> float:
    """Assert exact pair symmetry `score(A, B) == score(B, A)` from raw pair inputs."""
    sub_ab = test_df.head(min(1024, test_df.height))
    sub_ba = sub_ab.with_columns(
        pl.col("gene_b").alias("gene_a"),
        pl.col("gene_a").alias("gene_b"),
    )

    ga1, gb1, bp1 = compute_base_pair_scalars(sub_ab, store)
    ps1, _, _ = build_pair_scalars(
        ga1,
        gb1,
        bp1,
        tf.g_af.numpy(),
        esm_svd_unit,
        sa_svd_unit,
        tf.pair_mean,
        tf.pair_std,
    )

    ga2, gb2, bp2 = compute_base_pair_scalars(sub_ba, store)
    ps2, _, _ = build_pair_scalars(
        ga2,
        gb2,
        bp2,
        tf.g_af.numpy(),
        esm_svd_unit,
        sa_svd_unit,
        tf.pair_mean,
        tf.pair_std,
    )

    p1_acc = np.zeros(len(ga1), dtype=np.float64)
    p2_acc = np.zeros(len(ga2), dtype=np.float64)
    for m in models:
        lg1, ep1 = predict_pair_heads(m, tf, ga1, gb1, ps1)
        lg2, ep2 = predict_pair_heads(m, tf, ga2, gb2, ps2)
        pr1 = 1.0 / (1.0 + np.exp(-np.clip(lg1, -30.0, 30.0)))
        pr2 = 1.0 / (1.0 + np.exp(-np.clip(lg2, -30.0, 30.0)))
        es1 = 1.0 / (1.0 + np.exp(-np.clip(ep1, -20.0, 20.0)))
        es2 = 1.0 / (1.0 + np.exp(-np.clip(ep2, -20.0, 20.0)))
        p1_acc += (1.0 - blend_w) * pr1 + blend_w * es1
        p2_acc += (1.0 - blend_w) * pr2 + blend_w * es2

    p1_acc /= len(models)
    p2_acc /= len(models)
    max_asym = float(np.max(np.abs(p1_acc - p2_acc)))
    if not np.isfinite(max_asym) or max_asym > 1e-5:
        raise AssertionError(f"Symmetry check failed: max |score(A,B) - score(B,A)| = {max_asym}")
    return max_asym


def assert_zero_nans(metrics: Dict[str, Any], label: str) -> None:
    hl = metrics["headline"]
    for k, v in hl.items():
        if isinstance(v, list):
            if not all(np.isfinite(x) for x in v):
                raise AssertionError(f"NaN/Inf in {label} headline.{k}: {v}")
        elif not np.isfinite(v):
            raise AssertionError(f"NaN/Inf in {label} headline.{k}: {v}")


def run_track(
    track_name: str,
    store: RawStore,
    train_pack: SplitPack,
    val_pack: SplitPack,
    test_pack: SplitPack,
    eval_split_name: str,
    seeds: Tuple[int, ...] = (42, 1337),
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    t0 = time.perf_counter()
    train_gids = np.unique(np.concatenate([train_pack.ga, train_pack.gb]))
    g_esm, g_sa, g_af, esm_svd_unit, sa_svd_unit = fit_track_representations(
        store, train_gids
    )

    ps_train, p_mean, p_std = build_pair_scalars(
        train_pack.ga,
        train_pack.gb,
        train_pack.base_pair,
        g_af,
        esm_svd_unit,
        sa_svd_unit,
    )
    ps_val, _, _ = build_pair_scalars(
        val_pack.ga,
        val_pack.gb,
        val_pack.base_pair,
        g_af,
        esm_svd_unit,
        sa_svd_unit,
        p_mean,
        p_std,
    )
    ps_test, _, _ = build_pair_scalars(
        test_pack.ga,
        test_pack.gb,
        test_pack.base_pair,
        g_af,
        esm_svd_unit,
        sa_svd_unit,
        p_mean,
        p_std,
    )

    tf = TrackFeatures(
        g_esm=torch.from_numpy(g_esm),
        g_sa=torch.from_numpy(g_sa),
        g_af=torch.from_numpy(g_af),
        pair_mean=p_mean,
        pair_std=p_std,
    )

    raw_saprot_cos = train_pack.base_pair[:, 4]
    raw_max_seq = np.maximum(train_pack.base_pair[:, 8], train_pack.base_pair[:, 10])
    samplers, z_epi = prepare_training_sampler(
        train_pack, raw_saprot_cos, raw_max_seq, target_epoch_pos=36000
    )

    models: List[ESM4SLStructNet] = []
    val_prob_ens = np.zeros(len(val_pack.ga), dtype=np.float64)
    val_epi_ens = np.zeros(len(val_pack.ga), dtype=np.float64)
    test_prob_ens = np.zeros(len(test_pack.ga), dtype=np.float64)
    test_epi_ens = np.zeros(len(test_pack.ga), dtype=np.float64)

    for seed in seeds:
        m = train_single_seed(
            seed=seed,
            tf=tf,
            train_pack=train_pack,
            train_pair_scalars=ps_train,
            samplers=samplers,
            z_epi=z_epi,
            val_pack=val_pack,
            val_pair_scalars=ps_val,
            epochs=16,
            batch_size=2048,
            patience=4,
        )
        models.append(m)

        vl, ve = predict_pair_heads(m, tf, val_pack.ga, val_pack.gb, ps_val)
        tl, te = predict_pair_heads(m, tf, test_pack.ga, test_pack.gb, ps_test)

        val_prob_ens += 1.0 / (1.0 + np.exp(-np.clip(vl, -30.0, 30.0)))
        val_epi_ens += ve
        test_prob_ens += 1.0 / (1.0 + np.exp(-np.clip(tl, -30.0, 30.0)))
        test_epi_ens += te

    val_prob_ens /= len(seeds)
    val_epi_ens /= len(seeds)
    test_prob_ens /= len(seeds)
    test_epi_ens /= len(seeds)

    blend_w = calibrate_head_blend(val_pack.df, val_prob_ens, val_epi_ens)
    val_preds = (1.0 - blend_w) * val_prob_ens + blend_w * (
        1.0 / (1.0 + np.exp(-np.clip(val_epi_ens, -20.0, 20.0)))
    )
    test_preds = (1.0 - blend_w) * test_prob_ens + blend_w * (
        1.0 / (1.0 + np.exp(-np.clip(test_epi_ens, -20.0, 20.0)))
    )

    if not np.isfinite(val_preds).all() or not np.isfinite(test_preds).all():
        raise AssertionError(f"Non-finite predictions detected in track {track_name}")

    max_asym = verify_strict_symmetry(
        models, tf, store, test_pack.df, esm_svd_unit, sa_svd_unit, blend_w
    )

    val_metrics = (
        evaluate(val_preds, split="val", boot=0)
        if track_name == "cv3"
        else evaluate_df_fast(val_pack.df, val_preds)
    )
    test_metrics = evaluate(test_preds, split=eval_split_name, boot=200, seed=0)
    assert_zero_nans(val_metrics, f"{track_name}_val")
    assert_zero_nans(test_metrics, f"{track_name}_test")

    dt = time.perf_counter() - t0
    print(
        f"[{track_name}] done in {dt:.1f}s | blend_w={blend_w:.2f} | max_asym={max_asym:.2e} | "
        f"val AUROC={val_metrics['headline']['auroc']:.4f} | "
        f"test AUROC={test_metrics['headline']['auroc']:.4f} "
        f"MF={test_metrics['headline']['mf_auroc']:.4f} "
        f"NonPara={test_metrics['headline']['nonpara_auroc']:.4f} "
        f"Lift@1%={test_metrics['headline']['lift_1pct']:.2f}x "
        f"Spearman={test_metrics['headline']['spearman']:.4f}"
    )
    return val_metrics, test_metrics, max_asym


def main() -> None:
    t_start = time.perf_counter()
    print("=== ESM4SL / Struct2SL (2025/2026) on SLB 1 ===")

    df_train = load_split("train")
    df_val = load_split("val")
    df_test = load_split("test")
    df_xs_all = load_split("xspecies_train")
    df_xs_test = load_split("xspecies_test")

    splits_map = {
        "train": df_train,
        "val": df_val,
        "test": df_test,
        "xspecies_train": df_xs_all,
        "xspecies_test": df_xs_test,
    }
    t_load0 = time.perf_counter()
    store = load_raw_store(splits_map)
    print(
        f"Loaded {len(store.keys):,} unique genes across {len(ALL_SPECIES)} species in "
        f"{time.perf_counter() - t_load0:.1f}s "
        f"(ESMC={store.esm_full.shape[1]}d, SaProt={store.sa_full.shape[1]}d, AF=17d)."
    )

    # Build CV3 packs
    pack_train = build_split_pack(df_train, store)
    pack_val = build_split_pack(df_val, store)
    pack_test = build_split_pack(df_test, store)

    cv3_val_m, cv3_test_m, cv3_asym = run_track(
        track_name="cv3",
        store=store,
        train_pack=pack_train,
        val_pack=pack_val,
        test_pack=pack_test,
        eval_split_name="test",
        seeds=(42, 1337),
    )

    cv3_notes = (
        f"2-seed Symmetric Deep Bilinear + Residual Interaction MLP on shared-SVD ESMC-6B (64d) + "
        f"SaProt-1B (64d) + 17d AlphaFold 3D geometry + full-dim sequence/fold distances & "
        f"paralog/DIAMOND homology (strict CV3, zero network/GO/expression/IDs; "
        f"val AUROC={cv3_val_m['headline']['auroc']:.4f}, max_asym={cv3_asym:.2e})."
    )
    p_cv3 = save_result(
        "esm4sl_struct",
        cv3_test_m,
        family="Protein Sequence + 3D Structure",
        year="2026",
        paper="ESM4SL / Struct2SL (2025/2026)",
        notes=cv3_notes,
        track="cv3",
    )

    # Cross-species zero-shot track: partition xspecies_train into family-disjoint non-human
    # validation pairs (matching strict-CV3 non-human `val`) and non-human training pairs.
    val_nonhuman_keys = df_val.filter(pl.col("species") != "human").select(
        ["species", "source", "context", "gene_a", "gene_b"]
    )
    df_xs_val = df_xs_all.join(
        val_nonhuman_keys,
        on=["species", "source", "context", "gene_a", "gene_b"],
        how="semi",
    )
    df_xs_tr = df_xs_all.join(
        val_nonhuman_keys,
        on=["species", "source", "context", "gene_a", "gene_b"],
        how="anti",
    )

    pack_xs_tr = build_split_pack(df_xs_tr, store)
    pack_xs_val = build_split_pack(df_xs_val, store)
    pack_xs_test = build_split_pack(df_xs_test, store)

    xs_val_m, xs_test_m, xs_asym = run_track(
        track_name="xspecies",
        store=store,
        train_pack=pack_xs_tr,
        val_pack=pack_xs_val,
        test_pack=pack_xs_test,
        eval_split_name="xspecies_test",
        seeds=(42, 1337),
    )

    xs_notes = (
        f"Zero-shot non-human -> human transfer; 2-seed Symmetric Deep Bilinear + Residual "
        f"Interaction MLP on shared-SVD ESMC-6B (64d) + SaProt-1B (64d) + 17d AlphaFold 3D "
        f"geometry + full-dim sequence/fold distances & paralog/DIAMOND homology "
        f"(non-human CV3-val AUROC={xs_val_m['headline']['auroc']:.4f}, max_asym={xs_asym:.2e})."
    )
    p_xs = save_result(
        "esm4sl_struct",
        xs_test_m,
        family="Protein Sequence + 3D Structure",
        year="2026",
        paper="ESM4SL / Struct2SL (2025/2026)",
        notes=xs_notes,
        track="xspecies",
    )

    print("\n--- CV3 Per-Species Test Summary ---")
    for sp, sm in cv3_test_m["species"].items():
        print(
            f"  {sp:6s}: AUROC={sm['auroc']:.4f} | MF={sm['mf_auroc']:.4f} | "
            f"NonPara={sm['nonpara_auroc']:.4f} | AUPRC={sm['auprc']:.4f} | "
            f"Lift@1%={sm['lift_1pct']:.2f}x | Spearman={sm['spearman']:.4f}"
        )
    print("\n---CV3 Validation Headline---")
    print(cv3_val_m["headline"])
    print("\n---CV3 Test Headline---")
    print(cv3_test_m["headline"])
    print("\n---XSpecies Validation Headline (Non-Human)---")
    print(xs_val_m["headline"])
    print("\n---XSpecies Test Headline (Zero-Shot Human)---")
    print(xs_test_m["headline"])
    print(f"\nSaved: {p_cv3} and {p_xs}")
    print(f"Total runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
