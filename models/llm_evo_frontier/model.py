"""Strictly graph-free and ontology-free universal 4-FM store and gated multimodal pair network.

Uses strictly frozen precomputed embeddings from 4 universal open-weight foundation models
across all 7 benchmark species (zero PPI, STRING, GO, complexes, Reactome, InterPro, or
curated paralog edges):
  - `qwen3_4b`      (2560d, Qwen3-4B masked functional text LLM)
  - `harrier_0p6b`  (1024d, Harrier-0.6B cross-species masked text encoder)
  - `evo2_1b_tss`   (1920d, Evo 2 1B genomic promoter/TSS DNA FM)
  - `generator_tx`  (2048d, GENERator 1.2B eukaryotic coding/transcript DNA FM)
  - `generator_tss` (2048d, GENERator 1.2B eukaryotic promoter/TSS DNA FM)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import ALL_SPECIES, DATA_DIR, ensure_data_links
from sl.features import EMBEDDING_REGISTRY

FM_VIEWS: tuple[str, ...] = (
    "qwen3_4b",
    "harrier_0p6b",
    "evo2_1b_tss",
    "generator_tx",
    "generator_tss",
)
LLM_VIEW_INDICES: tuple[int, ...] = (0, 1)
DNA_VIEW_INDICES: tuple[int, ...] = (2, 3, 4)
NUM_PAIR_SCALARS: int = 7 * len(FM_VIEWS) + 10


def _series_to_f32_matrix(series: pl.Series) -> np.ndarray:
    arr = series.to_numpy()
    if arr.dtype == object or arr.ndim != 2:
        rows = [np.asarray(v, dtype=np.float32) for v in series.to_list()]
        return np.stack(rows, axis=0) if rows else np.zeros((0, 0), dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)


def _unit_normalize(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    has = norms[:, 0] > 1e-6
    out = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32, copy=False)
    out[~has] = 0.0
    return out, has


class LLMEvoStore:
    """Compact multi-species store for the 4 universal open-weight FMs (5 views)."""

    def __init__(self, views: tuple[str, ...] = FM_VIEWS) -> None:
        ensure_data_links()
        self.views: tuple[str, ...] = tuple(views)
        self.view_dims: dict[str, int] = {}
        # sp -> view -> (g2i, unit_mat) for valid genes only (avoids zero-padding full proteomes)
        self.sp: dict[str, dict[str, tuple[dict[str, int], np.ndarray]]] = {
            sp: {} for sp in ALL_SPECIES
        }
        feat_dir = DATA_DIR / "features"

        for view in self.views:
            if view not in EMBEDDING_REGISTRY:
                raise KeyError(f"Unknown FM view '{view}'")
            fname, col = EMBEDDING_REGISTRY[view]
            path = feat_dir / fname
            if not path.exists():
                raise FileNotFoundError(f"Missing precomputed FM file: {path}")
            df = (
                pl.scan_parquet(path)
                .filter(pl.col("species").is_in(ALL_SPECIES))
                .select(["species", "gene_id", col])
                .collect()
                .unique(subset=["species", "gene_id"], keep="first", maintain_order=True)
            )
            dim_v = 0
            for (sp,), grp in df.group_by(["species"], maintain_order=True):
                mat = _series_to_f32_matrix(grp[col])
                if mat.ndim != 2 or mat.shape[1] == 0:
                    continue
                dim_v = max(dim_v, int(mat.shape[1]))
                unit, has = _unit_normalize(mat)
                if not has.any():
                    continue
                valid_idx = np.flatnonzero(has)
                genes_all = grp["gene_id"].to_list()
                g2i = {genes_all[int(i)]: row for row, i in enumerate(valid_idx)}
                self.sp[str(sp)][view] = (g2i, np.ascontiguousarray(unit[valid_idx], dtype=np.float32))
            if dim_v == 0:
                raise ValueError(f"FM view '{view}' has no valid embeddings across {ALL_SPECIES}")
            self.view_dims[view] = dim_v

        self.dims_tuple: tuple[int, ...] = tuple(self.view_dims[v] for v in self.views)


@dataclass(frozen=True)
class ViewStandardizer:
    """Leak-free per-view gene-level standardization statistics fitted strictly on training genes."""

    views: tuple[str, ...]
    dims: tuple[int, ...]
    universal_only: bool
    global_mean: dict[str, np.ndarray]
    species_mean: dict[str, dict[str, np.ndarray]]
    global_std: dict[str, np.ndarray]

    def center_for(self, view: str, species: str) -> np.ndarray:
        if self.universal_only:
            return self.global_mean[view]
        return self.species_mean[view].get(species, self.global_mean[view])


def fit_standardizer(
    store: LLMEvoStore,
    tr_df: pl.DataFrame,
    universal_only: bool,
) -> ViewStandardizer:
    """Fit gene-level mean/std strictly on training genes in `tr_df`.

    On `universal_only` tracks (`xspecies`), all species share one species-balanced
    global training mean so the network sees real inter-species composition shifts during training.
    Otherwise, each seen species uses an empirical-Bayes shrunk training-gene mean.
    """
    tr_genes_by_sp: dict[str, set[str]] = {}
    for (sp,), grp in tr_df.select(["species", "gene_a", "gene_b"]).group_by(["species"]):
        sp_s = str(sp)
        if sp_s in store.sp:
            tr_genes_by_sp[sp_s] = set(grp["gene_a"].to_list()) | set(grp["gene_b"].to_list())

    global_mean: dict[str, np.ndarray] = {}
    species_mean: dict[str, dict[str, np.ndarray]] = {}
    global_std: dict[str, np.ndarray] = {}

    for view in store.views:
        dim_v = store.view_dims[view]
        sp_mats: dict[str, np.ndarray] = {}
        sp_raw_mu: dict[str, np.ndarray] = {}
        sp_weights: dict[str, float] = {}

        for sp, genes in sorted(tr_genes_by_sp.items()):
            entry = store.sp[sp].get(view)
            if entry is None:
                continue
            g2i, mat = entry
            idx = [g2i[g] for g in genes if g in g2i]
            if len(idx) >= 8:
                sub = mat[np.asarray(idx, dtype=np.int64)]
                sp_mats[sp] = sub
                sp_raw_mu[sp] = sub.astype(np.float64).mean(axis=0)
                sp_weights[sp] = float(min(len(idx), 512))

        if not sp_mats:
            pooled: list[np.ndarray] = []
            for sp, genes in sorted(tr_genes_by_sp.items()):
                entry = store.sp[sp].get(view)
                if entry is None:
                    continue
                g2i, mat = entry
                idx = [g2i[g] for g in genes if g in g2i]
                if idx:
                    pooled.append(mat[np.asarray(idx, dtype=np.int64)])
            if pooled:
                x_all = np.vstack(pooled).astype(np.float64)
                g_mu = x_all.mean(axis=0)
                raw_sd = np.sqrt(np.mean((x_all - g_mu) ** 2, axis=0))
                sd_floor = max(1e-6, 0.05 * float(np.median(raw_sd)))
                g_sd = np.maximum(raw_sd, sd_floor)
            else:
                g_mu = np.zeros(dim_v, dtype=np.float64)
                g_sd = np.ones(dim_v, dtype=np.float64)
            global_mean[view] = g_mu.astype(np.float32)
            species_mean[view] = {}
            global_std[view] = g_sd.astype(np.float32)
            continue

        tot_w = sum(sp_weights.values())
        g_mu = sum(sp_weights[sp] * sp_raw_mu[sp] for sp in sp_mats) / tot_w

        sp_shrunk: dict[str, np.ndarray] = {}
        if not universal_only:
            for sp, sub in sp_mats.items():
                n_sp = float(len(sub))
                alpha = n_sp / (n_sp + 64.0)
                sp_shrunk[sp] = (alpha * sp_raw_mu[sp] + (1.0 - alpha) * g_mu).astype(np.float32)

        # Accumulate coordinate variance in float64 so highly anisotropic DNA FMs retain full precision.
        g_var = np.zeros(dim_v, dtype=np.float64)
        for sp, sub in sp_mats.items():
            center = g_mu if universal_only else sp_shrunk[sp].astype(np.float64)
            diff = sub.astype(np.float64) - center
            g_var += (sp_weights[sp] / tot_w) * np.mean(diff * diff, axis=0)
        raw_sd = np.sqrt(np.maximum(g_var, 0.0))
        sd_floor = max(1e-6, 0.05 * float(np.median(raw_sd)))
        g_sd = np.maximum(raw_sd, sd_floor)

        global_mean[view] = g_mu.astype(np.float32)
        species_mean[view] = sp_shrunk
        global_std[view] = g_sd.astype(np.float32)

    return ViewStandardizer(
        views=store.views,
        dims=store.dims_tuple,
        universal_only=universal_only,
        global_mean=global_mean,
        species_mean=species_mean,
        global_std=global_std,
    )


class PreparedGeneBank:
    """Active-gene GPU lookup table storing full raw unit vectors and standardized embeddings."""

    def __init__(
        self,
        gene_table: pl.DataFrame,
        r_views: list[torch.Tensor],
        z_views: list[torch.Tensor],
        has_views: torch.Tensor,
        dims: tuple[int, ...],
        device: torch.device,
    ) -> None:
        self.gene_table = gene_table
        self.r_views = r_views
        self.z_views = z_views
        self.has_views = has_views
        self.dims = dims
        self.device = device
        self.n_rows = int(has_views.shape[0])

    @torch.no_grad()
    def compute_pair_scalars(self, ia: torch.Tensor, ib: torch.Tensor) -> torch.Tensor:
        """Compute strictly symmetric exact full-dim cosine and L2/L1 pair scalars in float32."""
        per_view: list[torch.Tensor] = []
        b_list: list[torch.Tensor] = []
        cz_list: list[torch.Tensor] = []
        l2z_list: list[torch.Tensor] = []

        for vi, dim_v in enumerate(self.dims):
            ma = self.has_views[ia, vi]
            mb = self.has_views[ib, vi]
            both = ma * mb
            any_cov = 0.5 * (ma + mb)

            ra = self.r_views[vi][ia]
            rb = self.r_views[vi][ib]
            cos_raw = both * (ra * rb).sum(dim=-1).clamp(-1.0, 1.0)
            # Compute Euclidean norm of difference directly to avoid cancellation near cos ~= 1.
            l2_raw = both * torch.linalg.vector_norm(ra - rb, dim=-1)

            za = self.z_views[vi][ia]
            zb = self.z_views[vi][ib]
            z_diff = za - zb
            l2_z = both * (torch.linalg.vector_norm(z_diff, dim=-1) / math.sqrt(float(dim_v)))
            l1_z = both * z_diff.abs().mean(dim=-1)
            na = torch.linalg.vector_norm(za, dim=-1)
            nb = torch.linalg.vector_norm(zb, dim=-1)
            cos_z = both * ((za * zb).sum(dim=-1) / (na * nb).clamp(min=1e-6)).clamp(-1.0, 1.0)

            per_view.extend([both, any_cov, cos_raw, l2_raw, cos_z, l2_z, l1_z])
            b_list.append(both)
            cz_list.append(cos_z)
            l2z_list.append(l2_z)

        b_mat = torch.stack(b_list, dim=-1)
        cz_mat = torch.stack(cz_list, dim=-1)
        l2z_mat = torch.stack(l2z_list, dim=-1)

        b_cnt = b_mat.sum(dim=-1)
        b_den = b_cnt.clamp(min=1.0)
        has_any = b_cnt > 0.5
        zeros = torch.zeros_like(b_cnt)

        mean_cos_z = (cz_mat * b_mat).sum(dim=-1) / b_den
        max_cos_z = torch.where(
            has_any,
            torch.where(b_mat > 0.5, cz_mat, torch.full_like(cz_mat, -2.0)).amax(dim=-1),
            zeros,
        )
        mean_l2_z = (l2z_mat * b_mat).sum(dim=-1) / b_den
        min_l2_z = torch.where(
            has_any,
            torch.where(b_mat > 0.5, l2z_mat, torch.full_like(l2z_mat, 1e3)).amin(dim=-1),
            zeros,
        )

        llm_idx = list(LLM_VIEW_INDICES)
        dna_idx = list(DNA_VIEW_INDICES)
        b_llm = b_mat[:, llm_idx]
        b_dna = b_mat[:, dna_idx]
        llm_cnt = b_llm.sum(dim=-1)
        dna_cnt = b_dna.sum(dim=-1)

        llm_cos_z = (cz_mat[:, llm_idx] * b_llm).sum(dim=-1) / llm_cnt.clamp(min=1.0)
        llm_l2_z = (l2z_mat[:, llm_idx] * b_llm).sum(dim=-1) / llm_cnt.clamp(min=1.0)
        dna_cos_z = (cz_mat[:, dna_idx] * b_dna).sum(dim=-1) / dna_cnt.clamp(min=1.0)
        dna_l2_z = (l2z_mat[:, dna_idx] * b_dna).sum(dim=-1) / dna_cnt.clamp(min=1.0)

        both_dom = ((llm_cnt > 0.5) & (dna_cnt > 0.5)).to(dtype=b_cnt.dtype)
        llm_dna_agree = both_dom * (llm_cos_z * dna_cos_z)
        llm_dna_diff = both_dom * (llm_cos_z - dna_cos_z)

        per_view.extend([
            mean_cos_z,
            max_cos_z,
            mean_l2_z,
            min_l2_z,
            llm_cos_z,
            llm_l2_z,
            dna_cos_z,
            dna_l2_z,
            llm_dna_agree,
            llm_dna_diff,
        ])
        return torch.stack(per_view, dim=-1)


def build_gene_bank(
    store: LLMEvoStore,
    std: ViewStandardizer,
    dfs: list[pl.DataFrame],
    device: torch.device,
) -> PreparedGeneBank:
    """Materialize a compact active-gene lookup table on `device` using only `species/gene_a/gene_b`."""
    parts: list[pl.DataFrame] = []
    for df in dfs:
        if len(df) == 0:
            continue
        parts.append(df.select(pl.col("species"), pl.col("gene_a").alias("gene")))
        parts.append(df.select(pl.col("species"), pl.col("gene_b").alias("gene")))

    if not parts:
        empty_tbl = pl.DataFrame(
            schema={"species": pl.String, "gene": pl.String, "bank_id": pl.Int64}
        )
        r_views = [torch.zeros((1, d), dtype=torch.float32, device=device) for d in std.dims]
        z_views = [torch.zeros((1, d), dtype=torch.float32, device=device) for d in std.dims]
        has_views = torch.zeros((1, len(std.views)), dtype=torch.float32, device=device)
        return PreparedGeneBank(empty_tbl, r_views, z_views, has_views, std.dims, device)

    uniq = (
        pl.concat(parts)
        .filter(pl.col("species").is_not_null() & pl.col("gene").is_not_null())
        .unique(subset=["species", "gene"])
        .sort(["species", "gene"])
        .with_row_index("bank_id", offset=1)
        .with_columns(pl.col("bank_id").cast(pl.Int64))
    )
    n_rows = uniq.height + 1
    n_views = len(std.views)

    r_np = [np.zeros((n_rows, d), dtype=np.float32) for d in std.dims]
    z_np = [np.zeros((n_rows, d), dtype=np.float32) for d in std.dims]
    has_np = np.zeros((n_rows, n_views), dtype=np.float32)

    for (sp,), grp in uniq.group_by(["species"], maintain_order=True):
        sp_s = str(sp)
        if sp_s not in store.sp:
            continue
        genes = grp["gene"].to_list()
        bids = grp["bank_id"].to_numpy()
        for vi, view in enumerate(std.views):
            entry = store.sp[sp_s].get(view)
            if entry is None:
                continue
            g2i, mat = entry
            src_idx: list[int] = []
            dst_idx: list[int] = []
            for g, bid in zip(genes, bids, strict=True):
                j = g2i.get(g)
                if j is not None:
                    src_idx.append(j)
                    dst_idx.append(int(bid))
            if not src_idx:
                continue
            raw_sel = mat[np.asarray(src_idx, dtype=np.int64)]
            dst_arr = np.asarray(dst_idx, dtype=np.int64)
            center = std.center_for(view, sp_s)
            sd = std.global_std[view]
            z_sel = np.clip((raw_sel - center) / sd, -6.0, 6.0).astype(np.float32)
            r_np[vi][dst_arr] = raw_sel
            z_np[vi][dst_arr] = z_sel
            has_np[dst_arr, vi] = 1.0

    r_views = [torch.from_numpy(a).to(device) for a in r_np]
    z_views = [torch.from_numpy(a).to(device) for a in z_np]
    has_views = torch.from_numpy(has_np).to(device)
    return PreparedGeneBank(uniq, r_views, z_views, has_views, std.dims, device)


def map_pair_indices(bank: PreparedGeneBank, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Map `(species, gene_a, gene_b)` rows of `df` to integer bank IDs (0 if unmapped)."""
    if len(df) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    ia = (
        df.select(pl.col("species"), pl.col("gene_a").alias("gene"))
        .join(bank.gene_table, on=["species", "gene"], how="left", maintain_order="left")["bank_id"]
        .fill_null(0)
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    ib = (
        df.select(pl.col("species"), pl.col("gene_b").alias("gene"))
        .join(bank.gene_table, on=["species", "gene"], how="left", maintain_order="left")["bank_id"]
        .fill_null(0)
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    return ia, ib


class EncodedGenes(NamedTuple):
    h_lin: torch.Tensor
    tokens: torch.Tensor
    mask: torch.Tensor
    gene: torch.Tensor
    llm: torch.Tensor
    has_llm: torch.Tensor
    dna: torch.Tensor
    has_dna: torch.Tensor


def _masked_pool(tokens: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(mask < 0.5, -1e4)
    weights = torch.softmax(masked_logits, dim=-1) * mask
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return (tokens * weights.unsqueeze(-1)).sum(dim=1)


class LLMEvoFrontierNet(nn.Module):
    """Full-dim multimodal FM encoder with gated cross-view fusion and symmetric pair interactions."""

    def __init__(
        self,
        view_dims: tuple[int, ...],
        *,
        d_model: int = 128,
        d_view_pair: int = 64,
        n_heads: int = 4,
        bil_out: int = 16,
        bil_rank: int = 8,
        x_bil_out: int = 24,
        d_scalars: int = NUM_PAIR_SCALARS,
        input_noise: float = 0.05,
        input_dropout: float = 0.15,
        view_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.view_dims = tuple(view_dims)
        self.n_views = len(self.view_dims)
        self.d_model = d_model
        self.d_view_pair = d_view_pair
        self.bil_out = bil_out
        self.bil_rank = bil_rank
        self.x_bil_out = x_bil_out
        self.input_noise = input_noise
        self.input_dropout = input_dropout
        self.view_dropout = view_dropout

        # Learned full-dim Linear + LayerNorm projections per FM view (zero SVD crush).
        self.in_proj = nn.ModuleList([nn.Linear(d, d_model) for d in self.view_dims])
        self.in_post = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in self.view_dims
        ])
        self.view_emb = nn.Parameter(torch.randn(1, self.n_views, d_model) * 0.02)

        # Cross-view masked self-attention + FFN over the 5 FM tokens per gene.
        self.attn_norm = nn.LayerNorm(d_model)
        self.view_attn = nn.MultiheadAttention(d_model, num_heads=n_heads, dropout=0.10, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.view_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(0.10),
        )
        self.token_out_norm = nn.LayerNorm(d_model)

        # Gated multimodal gene pooling (global + LLM/DNA domain gates).
        self.gene_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.llm_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.dna_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        # Per-view shift-invariant pre-LN difference norms, symmetric bilinears, and pair encoders.
        self.diff_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in self.view_dims])
        self.bil_p = nn.ModuleList([nn.Linear(d_model, bil_out * bil_rank, bias=False) for _ in self.view_dims])
        self.bil_q = nn.ModuleList([nn.Linear(d_model, bil_out * bil_rank, bias=False) for _ in self.view_dims])
        view_pair_in = 4 * d_model + bil_out
        self.view_pair_proj = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(view_pair_in),
                nn.Linear(view_pair_in, d_view_pair),
                nn.GELU(),
                nn.LayerNorm(d_view_pair),
            )
            for _ in self.view_dims
        ])
        self.pair_gate = nn.Sequential(
            nn.Linear(d_view_pair, d_view_pair // 2),
            nn.GELU(),
            nn.Linear(d_view_pair // 2, 1),
        )

        # Cross-domain LLM <-> DNA and fused-gene indefinite symmetric bilinears.
        self.llm_bil = nn.Linear(d_model, x_bil_out * bil_rank, bias=False)
        self.dna_bil = nn.Linear(d_model, x_bil_out * bil_rank, bias=False)
        self.fused_bil_p = nn.Linear(d_model, x_bil_out * bil_rank, bias=False)
        self.fused_bil_q = nn.Linear(d_model, x_bil_out * bil_rank, bias=False)

        # Full-dim exact pair scalar encoder + skip normalization.
        self.scalar_norm = nn.LayerNorm(d_scalars)
        self.scalar_enc = nn.Sequential(
            nn.Linear(d_scalars, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )

        head_in = (
            (self.n_views + 1) * d_view_pair
            + x_bil_out
            + 3 * d_model
            + x_bil_out
            + 64
            + d_scalars
        )
        self.head_in = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 384),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.head_res = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.head_out = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 3),
        )

    def _apply_view_dropout(self, mask: torch.Tensor) -> torch.Tensor:
        if not self.training or self.view_dropout <= 0.0:
            return mask
        n = mask.shape[0]
        n_present = mask.sum(dim=1)
        eligible = (n_present >= 2.0) & (torch.rand(n, device=mask.device) < self.view_dropout)
        if not eligible.any():
            return mask
        out = mask.clone()
        elig_idx = torch.nonzero(eligible, as_tuple=False).squeeze(-1)
        probs = out[elig_idx]
        drop_col = torch.multinomial(probs, num_samples=1).squeeze(-1)
        out[elig_idx, drop_col] = 0.0
        return out

    def encode_views(self, z_list: list[torch.Tensor], mask: torch.Tensor) -> EncodedGenes:
        """Encode full-dim standardized per-view tensors into contextualized multimodal gene states."""
        mask_eff = self._apply_view_dropout(mask)
        h_lin_parts: list[torch.Tensor] = []
        tok_parts: list[torch.Tensor] = []

        for vi in range(self.n_views):
            zv = z_list[vi]
            mv = mask_eff[:, vi : vi + 1]
            if self.training:
                if self.input_noise > 0.0:
                    zv = zv + torch.randn_like(zv) * self.input_noise
                if self.input_dropout > 0.0:
                    zv = F.dropout(zv, p=self.input_dropout, training=True)
            h_lin = self.in_proj[vi](zv) * mv
            t_v = self.in_post[vi](h_lin) * mv
            h_lin_parts.append(h_lin)
            tok_parts.append(t_v)

        h_lin_all = torch.stack(h_lin_parts, dim=1)  # (N, V, d)
        toks = (torch.stack(tok_parts, dim=1) + self.view_emb) * mask_eff.unsqueeze(-1)

        mask_bool = mask_eff > 0.5
        any_present = mask_bool.any(dim=1)
        safe_kpm = ~mask_bool
        if not any_present.all():
            safe_kpm = safe_kpm.clone()
            safe_kpm[~any_present, 0] = False

        qkv = self.attn_norm(toks)
        attn_out, _ = self.view_attn(qkv, qkv, qkv, key_padding_mask=safe_kpm, need_weights=False)
        toks = (toks + attn_out) * mask_eff.unsqueeze(-1)
        toks = (toks + self.view_ffn(self.ffn_norm(toks))) * mask_eff.unsqueeze(-1)
        toks = self.token_out_norm(toks) * mask_eff.unsqueeze(-1)

        g_all = _masked_pool(toks, self.gene_gate(toks).squeeze(-1), mask_eff)

        llm_idx = list(LLM_VIEW_INDICES)
        dna_idx = list(DNA_VIEW_INDICES)
        llm_toks = toks[:, llm_idx, :]
        llm_mask = mask_eff[:, llm_idx]
        g_llm = _masked_pool(llm_toks, self.llm_gate(llm_toks).squeeze(-1), llm_mask)
        has_llm = (llm_mask.sum(dim=1, keepdim=True) > 0.5).to(dtype=toks.dtype)

        dna_toks = toks[:, dna_idx, :]
        dna_mask = mask_eff[:, dna_idx]
        g_dna = _masked_pool(dna_toks, self.dna_gate(dna_toks).squeeze(-1), dna_mask)
        has_dna = (dna_mask.sum(dim=1, keepdim=True) > 0.5).to(dtype=toks.dtype)

        return EncodedGenes(
            h_lin=h_lin_all,
            tokens=toks,
            mask=mask_eff,
            gene=g_all,
            llm=g_llm,
            has_llm=has_llm,
            dna=g_dna,
            has_dna=has_dna,
        )

    def encode_gene_indices(self, bank: PreparedGeneBank, gene_ids: torch.Tensor) -> EncodedGenes:
        z_list = [z[gene_ids] for z in bank.z_views]
        mask = bank.has_views[gene_ids]
        return self.encode_views(z_list, mask)

    @torch.no_grad()
    def encode_bank(self, bank: PreparedGeneBank, chunk_size: int = 4096) -> EncodedGenes:
        """Encode every gene in `bank` once for fast cached inference over large pair splits."""
        parts: list[EncodedGenes] = []
        for s0 in range(0, bank.n_rows, chunk_size):
            ids = torch.arange(s0, min(s0 + chunk_size, bank.n_rows), device=bank.device, dtype=torch.long)
            parts.append(self.encode_gene_indices(bank, ids))
        return EncodedGenes(*(torch.cat([p[i] for p in parts], dim=0) for i in range(len(EncodedGenes._fields))))

    def score_encoded_pairs(
        self,
        enc: EncodedGenes,
        ia: torch.Tensor,
        ib: torch.Tensor,
        pf: torch.Tensor,
    ) -> torch.Tensor:
        """Compute strictly symmetric `(B, 3)` outputs `(z_sl, z_buf, pred_epi)` from encoded genes."""
        bsz = ia.shape[0]
        ha, hb = enc.h_lin[ia], enc.h_lin[ib]
        ua, ub = enc.tokens[ia], enc.tokens[ib]
        ma, mb = enc.mask[ia], enc.mask[ib]
        ga, gb = enc.gene[ia], enc.gene[ib]
        la, lb = enc.llm[ia], enc.llm[ib]
        hla, hlb = enc.has_llm[ia], enc.has_llm[ib]
        da, db = enc.dna[ia], enc.dna[ib]
        hda, hdb = enc.has_dna[ia], enc.has_dna[ib]

        scale_bil = 0.5 / math.sqrt(float(self.bil_rank))
        view_pair_list: list[torch.Tensor] = []
        any_mask_list: list[torch.Tensor] = []

        for vi in range(self.n_views):
            mva = ma[:, vi : vi + 1]
            mvb = mb[:, vi : vi + 1]
            both_v = mva * mvb
            any_v = (mva + mvb).clamp(max=1.0)

            # Pre-LN linear difference cancels any additive unseen-species shift identically.
            delta_v = both_v * self.diff_norm[vi](torch.abs(ha[:, vi] - hb[:, vi]))
            u_a, u_b = ua[:, vi], ub[:, vi]
            u_sum = 0.5 * (u_a + u_b)
            u_diff = both_v * torch.abs(u_a - u_b)
            u_prod = both_v * (u_a * u_b)

            pa = self.bil_p[vi](u_a).view(bsz, self.bil_out, self.bil_rank)
            qa = self.bil_q[vi](u_a).view(bsz, self.bil_out, self.bil_rank)
            pb = self.bil_p[vi](u_b).view(bsz, self.bil_out, self.bil_rank)
            qb = self.bil_q[vi](u_b).view(bsz, self.bil_out, self.bil_rank)
            bil_v = both_v * scale_bil * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1))

            pv_in = torch.cat([delta_v, u_sum, u_diff, u_prod, bil_v], dim=-1)
            pv = self.view_pair_proj[vi](pv_in) * any_v
            view_pair_list.append(pv)
            any_mask_list.append(any_v.squeeze(-1))

        pair_toks = torch.stack(view_pair_list, dim=1)  # (B, V, d_view_pair)
        any_mask = torch.stack(any_mask_list, dim=1)    # (B, V)
        pair_gated = _masked_pool(pair_toks, self.pair_gate(pair_toks).squeeze(-1), any_mask)

        # Symmetric cross-domain LLM <-> DNA indefinite bilinear interaction.
        p_la = self.llm_bil(la).view(bsz, self.x_bil_out, self.bil_rank)
        p_lb = self.llm_bil(lb).view(bsz, self.x_bil_out, self.bil_rank)
        q_da = self.dna_bil(da).view(bsz, self.x_bil_out, self.bil_rank)
        q_db = self.dna_bil(db).view(bsz, self.x_bil_out, self.bil_rank)
        w_ab = hla * hdb
        w_ba = hlb * hda
        x_den = (w_ab + w_ba).clamp(min=1.0) * math.sqrt(float(self.bil_rank))
        x_bil = (w_ab * (p_la * q_db).sum(dim=-1) + w_ba * (p_lb * q_da).sum(dim=-1)) / x_den

        # Fused gene-level symmetric interactions.
        both_any = ((ma.sum(dim=1, keepdim=True) > 0.5) & (mb.sum(dim=1, keepdim=True) > 0.5)).to(dtype=ga.dtype)
        f_pa = self.fused_bil_p(ga).view(bsz, self.x_bil_out, self.bil_rank)
        f_qa = self.fused_bil_q(ga).view(bsz, self.x_bil_out, self.bil_rank)
        f_pb = self.fused_bil_p(gb).view(bsz, self.x_bil_out, self.bil_rank)
        f_qb = self.fused_bil_q(gb).view(bsz, self.x_bil_out, self.bil_rank)
        f_bil = both_any * scale_bil * ((f_pa * f_qb).sum(dim=-1) + (f_pb * f_qa).sum(dim=-1))

        pf_n = self.scalar_norm(pf)
        pf_h = self.scalar_enc(pf_n)

        feat = torch.cat([
            pair_toks.flatten(1),
            pair_gated,
            x_bil,
            0.5 * (ga + gb),
            both_any * torch.abs(ga - gb),
            both_any * (ga * gb),
            f_bil,
            pf_h,
            pf_n,
        ], dim=-1)
        h = self.head_in(feat)
        h = h + self.head_res(h)
        return self.head_out(h)

    def forward_batch(
        self,
        bank: PreparedGeneBank,
        ia: torch.Tensor,
        ib: torch.Tensor,
        pf: torch.Tensor,
    ) -> torch.Tensor:
        """Encode unique genes in a minibatch and score all `(ia, ib)` pairs."""
        bsz = ia.shape[0]
        uniq_ids, inv = torch.unique(torch.cat([ia, ib], dim=0), return_inverse=True)
        enc = self.encode_gene_indices(bank, uniq_ids)
        return self.score_encoded_pairs(enc, inv[:bsz], inv[bsz:], pf)

    @staticmethod
    def combine_outputs(out: torch.Tensor) -> torch.Tensor:
        """Convert `(z_sl, z_buf, pred_epi)` into a single SL ranking score in float64."""
        o = out.to(dtype=torch.float64)
        return o[:, 0] - 0.5 * F.softplus(o[:, 1]) + 0.35 * o[:, 2]
