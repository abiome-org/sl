"""Strictly graph-free PLM + 3D structure + cancer cell-line omics attention model.

Synthesizes:
  - ESM4SL (Yang et al., 2025): cell-line-to-gene cross-attention, multi-layer intra-gene
    self-attention, bidirectional inter-gene cross-attention, and multi-head attention pooling.
  - Struct2SL: AlphaFold 3D structure + protein sequence fusion via a regularized MLP head.

Strictly excludes PPI, STRING, GO, complexes, Reactome, KEGG, and curated paralog/DIAMOND edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import ALL_SPECIES, DATA_DIR, ensure_data_links
from sl.features import HumanCellContext

AF_COLS: tuple[str, ...] = (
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
)

# Right-skewed count/size/radius columns log1p-transformed before training-gene z-scoring.
AF_LOG_INDICES: tuple[int, ...] = (0, 7, 8, 9, 10)

PLM_VIEWS: tuple[tuple[str, str, str, int], ...] = (
    ("esmc_mean", "plm_esmc_6b.parquet", "mean", 2560),
    ("esmc_mid", "plm_esmc_6b.parquet", "mean_mid", 2560),
    ("esmc_max", "plm_esmc_6b.parquet", "max", 2560),
    ("esm2_mean", "plm_esm2_3b.parquet", "mean", 2560),
    ("saprot_mean", "plm_saprot_1b.parquet", "mean", 1280),
    ("saprot_max", "plm_saprot_1b.parquet", "max", 1280),
)

GENE_OMICS_DIM = 9
PAIR_OMICS_DIM = HumanCellContext.PAIR_DIM
CELL_STATE_DIM = HumanCellContext.STATE_DIM
PAIR_GEOM_DIM = len(PLM_VIEWS) * 4 + 2 + 9  # 35 strictly graph-free sequence/3D pair features


def _unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mat = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    has = norms[:, 0] > 1e-6
    out = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32, copy=False)
    out[~has] = 0.0
    return out, has


def _transform_af_raw(raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32).copy()
    for col_i in AF_LOG_INDICES:
        col = arr[:, col_i]
        fin = np.isfinite(col)
        col[fin] = np.log1p(np.maximum(col[fin], 0.0))
        arr[:, col_i] = col
    return arr


@dataclass(frozen=True)
class FeatureStats:
    """Standardization statistics fitted strictly on training-split genes."""

    plm_mu: dict[str, np.ndarray]
    plm_inv_sd: dict[str, np.ndarray]
    af_mu: np.ndarray
    af_inv_sd: np.ndarray


@dataclass(frozen=True)
class GeneFeatureBank:
    """Device-resident raw L2-normalized gene feature tables (row 0 = missing sentinel)."""

    esmc_mean: torch.Tensor
    esmc_mid: torch.Tensor
    esmc_max: torch.Tensor
    esm2_mean: torch.Tensor
    saprot_mean: torch.Tensor
    saprot_max: torch.Tensor
    has_esmc: torch.Tensor
    has_esm2: torch.Tensor
    has_saprot: torch.Tensor
    af_raw: torch.Tensor
    has_af: torch.Tensor


@dataclass(frozen=True)
class CellOmicsArrays:
    """Leak-free per-gene and pairwise human cell-line multi-omics arrays."""

    o_a: np.ndarray
    o_b: np.ndarray
    pair_ctx: np.ndarray
    cell_row: np.ndarray
    has_human_omics: np.ndarray


class ESM4SLStructStore:
    """Strictly graph-free multi-species protein sequence + 3D structure gene store."""

    def __init__(self) -> None:
        ensure_data_links()
        feat_dir = DATA_DIR / "features"

        # Group required columns per parquet so each file is read once.
        file_cols: dict[str, list[tuple[str, str, int]]] = {}
        for view_name, fname, col, dim in PLM_VIEWS:
            file_cols.setdefault(fname, []).append((view_name, col, dim))

        raw_tables: dict[str, tuple[list[tuple[str, str]], dict[str, np.ndarray]]] = {}
        plm_keys_set: set[tuple[str, str]] = set()

        for fname, specs in file_cols.items():
            path = feat_dir / fname
            if not path.exists():
                continue
            cols = ["species", "gene_id", *[col for _, col, _ in specs]]
            df = pl.read_parquet(path, columns=cols).filter(pl.col("species").is_in(ALL_SPECIES))
            keys = list(zip(df["species"].to_list(), df["gene_id"].to_list()))
            plm_keys_set.update(keys)
            mats = {view_name: df[col].to_numpy().astype(np.float32, copy=False) for view_name, col, _ in specs}
            raw_tables[fname] = (keys, mats)

        plm_keys = sorted(plm_keys_set)
        self.plm_key_to_idx: dict[tuple[str, str], int] = {k: i + 1 for i, k in enumerate(plm_keys)}
        n_plm = len(plm_keys) + 1  # row 0 = unknown sentinel

        self.plm: dict[str, np.ndarray] = {}
        self.plm_has: dict[str, np.ndarray] = {}
        for view_name, _, _, dim in PLM_VIEWS:
            self.plm[view_name] = np.zeros((n_plm, dim), dtype=np.float32)
            self.plm_has[view_name] = np.zeros(n_plm, dtype=bool)

        for fname, (keys, mats) in raw_tables.items():
            dst = np.fromiter((self.plm_key_to_idx[k] for k in keys), dtype=np.int32, count=len(keys))
            for view_name, mat in mats.items():
                unit, has = _unit_rows(mat)
                self.plm[view_name][dst] = unit
                self.plm_has[view_name][dst] = has

        self.has_esmc = self.plm_has["esmc_mean"] & self.plm_has["esmc_mid"] & self.plm_has["esmc_max"]
        self.has_esm2 = self.plm_has["esm2_mean"]
        self.has_saprot = self.plm_has["saprot_mean"] & self.plm_has["saprot_max"]

        # Load AlphaFold2 3D geometry & confidence descriptors across all 7 species.
        af_path = feat_dir / "structure_af.parquet"
        self.af_key_to_idx: dict[tuple[str, str], int] = {}
        if af_path.exists():
            af_df = (
                pl.read_parquet(af_path, columns=["species", "gene_id", *AF_COLS])
                .filter(pl.col("species").is_in(ALL_SPECIES))
                .group_by(["species", "gene_id"])
                .agg([pl.col(c).mean() for c in AF_COLS])
                .sort(["species", "gene_id"])
            )
            af_keys = list(zip(af_df["species"].to_list(), af_df["gene_id"].to_list()))
            self.af_key_to_idx = {k: i + 1 for i, k in enumerate(af_keys)}
            vals = _transform_af_raw(af_df.select(AF_COLS).to_numpy().astype(np.float32, copy=False))
            n_af = len(af_keys) + 1
            self.af_raw = np.full((n_af, len(AF_COLS)), np.nan, dtype=np.float32)
            self.af_raw[0] = 0.0
            self.af_raw[1:] = vals
            self.has_af = np.zeros(n_af, dtype=bool)
            self.has_af[1:] = np.isfinite(vals).any(axis=1)
        else:
            self.af_raw = np.zeros((1, len(AF_COLS)), dtype=np.float32)
            self.has_af = np.zeros(1, dtype=bool)

        self._device_banks: dict[str, GeneFeatureBank] = {}

    def get_device_bank(self, device: torch.device) -> GeneFeatureBank:
        """Return a cached device-resident view of the raw gene feature tables."""
        key = str(device)
        bank = self._device_banks.get(key)
        if bank is not None:
            return bank

        af_clean = np.nan_to_num(self.af_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        bank = GeneFeatureBank(
            esmc_mean=torch.from_numpy(self.plm["esmc_mean"]).to(device=device),
            esmc_mid=torch.from_numpy(self.plm["esmc_mid"]).to(device=device),
            esmc_max=torch.from_numpy(self.plm["esmc_max"]).to(device=device),
            esm2_mean=torch.from_numpy(self.plm["esm2_mean"]).to(device=device),
            saprot_mean=torch.from_numpy(self.plm["saprot_mean"]).to(device=device),
            saprot_max=torch.from_numpy(self.plm["saprot_max"]).to(device=device),
            has_esmc=torch.from_numpy(self.has_esmc).to(device=device),
            has_esm2=torch.from_numpy(self.has_esm2).to(device=device),
            has_saprot=torch.from_numpy(self.has_saprot).to(device=device),
            af_raw=torch.from_numpy(af_clean).to(device=device),
            has_af=torch.from_numpy(self.has_af).to(device=device),
        )
        self._device_banks[key] = bank
        return bank

    def index_pairs(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Map pair endpoints to `(plm_a, plm_b, af_a, af_b)` integer lookup indices."""
        n = len(df)
        if n == 0:
            z = np.empty(0, dtype=np.int32)
            return z, z, z, z

        sps = df["species"].to_list()
        ga = df["gene_a"].to_list()
        gb = df["gene_b"].to_list()
        plm_get = self.plm_key_to_idx.get
        af_get = self.af_key_to_idx.get

        plm_a = np.fromiter((plm_get((s, g), 0) for s, g in zip(sps, ga)), dtype=np.int32, count=n)
        plm_b = np.fromiter((plm_get((s, g), 0) for s, g in zip(sps, gb)), dtype=np.int32, count=n)
        af_a = np.fromiter((af_get((s, g), 0) for s, g in zip(sps, ga)), dtype=np.int32, count=n)
        af_b = np.fromiter((af_get((s, g), 0) for s, g in zip(sps, gb)), dtype=np.int32, count=n)
        return plm_a, plm_b, af_a, af_b


def fit_feature_stats(store: ESM4SLStructStore, tr_df: pl.DataFrame) -> FeatureStats:
    """Fit per-dimension mean and inverse std strictly on unique genes present in `tr_df`."""
    genes_a = tr_df.select(["species", pl.col("gene_a").alias("gene")])
    genes_b = tr_df.select(["species", pl.col("gene_b").alias("gene")])
    tr_genes = pl.concat([genes_a, genes_b]).unique()
    keys = list(zip(tr_genes["species"].to_list(), tr_genes["gene"].to_list()))

    plm_idx = np.array([store.plm_key_to_idx[k] for k in keys if k in store.plm_key_to_idx], dtype=np.int32)
    af_idx = np.array([store.af_key_to_idx[k] for k in keys if k in store.af_key_to_idx], dtype=np.int32)

    plm_mu: dict[str, np.ndarray] = {}
    plm_inv_sd: dict[str, np.ndarray] = {}
    for view_name, _, _, dim in PLM_VIEWS:
        valid = plm_idx[store.plm_has[view_name][plm_idx]] if len(plm_idx) else np.empty(0, dtype=np.int32)
        if len(valid) >= 2:
            sub = store.plm[view_name][valid].astype(np.float64, copy=False)
            mu = sub.mean(axis=0)
            sd = sub.std(axis=0)
            # Floor prevents near-constant coordinates from amplifying noise across species/kingdoms.
            sd_floor = max(1e-4, 0.1 * float(np.median(sd)))
            inv_sd = 1.0 / np.maximum(sd, sd_floor)
            plm_mu[view_name] = mu.astype(np.float32)
            plm_inv_sd[view_name] = inv_sd.astype(np.float32)
        else:
            plm_mu[view_name] = np.zeros(dim, dtype=np.float32)
            plm_inv_sd[view_name] = np.ones(dim, dtype=np.float32)

    valid_af = af_idx[store.has_af[af_idx]] if len(af_idx) else np.empty(0, dtype=np.int32)
    if len(valid_af) >= 2:
        sub_af = store.af_raw[valid_af].astype(np.float64, copy=False)
        mu_af = np.nanmean(sub_af, axis=0)
        sd_af = np.nanstd(sub_af, axis=0)
        mu_af = np.where(np.isfinite(mu_af), mu_af, 0.0)
        sd_af = np.where(np.isfinite(sd_af) & (sd_af > 1e-4), sd_af, 1.0)
        af_mu = mu_af.astype(np.float32)
        af_inv_sd = (1.0 / sd_af).astype(np.float32)
    else:
        af_mu = np.zeros(len(AF_COLS), dtype=np.float32)
        af_inv_sd = np.ones(len(AF_COLS), dtype=np.float32)

    return FeatureStats(plm_mu=plm_mu, plm_inv_sd=plm_inv_sd, af_mu=af_mu, af_inv_sd=af_inv_sd)


def _extract_single_gene_omics(
    h_ctx: HumanCellContext,
    c_rows: np.ndarray,
    genes: list[str],
) -> np.ndarray:
    """Vectorized per-gene multi-omics `[expr_z, expr_delta, has_expr, cn_z, cn_delta, has_cn, inact, mut, has_cell]`."""
    n = len(genes)
    out = np.zeros((n, GENE_OMICS_DIM), dtype=np.float32)
    if n == 0:
        return out

    has_c = c_rows > 0
    x0_rows = c_rows - 1
    out[:, 8] = has_c.astype(np.float32)

    ex_i = np.fromiter((h_ctx.ex_g2i.get(g, -1) for g in genes), dtype=np.int32, count=n)
    ve = ex_i >= 0
    if ve.any():
        vi = np.flatnonzero(ve)
        ei = ex_i[vi]
        pan = h_ctx.ex_pan[ei]
        val = pan.copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cv = h_ctx.ex_z[x0_rows[vi[hi]], ei[hi]]
            ok = np.isfinite(cv)
            val[hi[ok]] = cv[ok]
        fin = np.isfinite(val)
        if fin.any():
            fi = vi[fin]
            out[fi, 0] = val[fin]
            out[fi, 1] = np.where(np.isfinite(pan[fin]), val[fin] - pan[fin], 0.0)
            out[fi, 2] = 1.0

    cn_i = np.fromiter((h_ctx.cn_g2i.get(g, -1) for g in genes), dtype=np.int32, count=n)
    vc = cn_i >= 0
    if vc.any():
        vi = np.flatnonzero(vc)
        ci = cn_i[vi]
        pan = h_ctx.cn_pan[ci]
        val = pan.copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cv = h_ctx.cn_z[x0_rows[vi[hi]], ci[hi]]
            ok = np.isfinite(cv)
            val[hi[ok]] = cv[ok]
        fin = np.isfinite(val)
        if fin.any():
            fi = vi[fin]
            out[fi, 3] = val[fin]
            out[fi, 4] = np.where(np.isfinite(pan[fin]), val[fin] - pan[fin], 0.0)
            out[fi, 5] = 1.0

    if h_ctx.inact is not None and has_c.any():
        hi = np.flatnonzero(has_c)
        cr = x0_rows[hi]
        si = np.fromiter((h_ctx.som_g2i.get(genes[i], -1) for i in hi), dtype=np.int32, count=len(hi))
        ms = si >= 0
        if ms.any():
            out[hi[ms], 6] = (np.asarray(h_ctx.inact[cr[ms], si[ms]]).ravel() > 0).astype(np.float32)
            if h_ctx.mut is not None:
                out[hi[ms], 7] = (np.asarray(h_ctx.mut[cr[ms], si[ms]]).ravel() > 0).astype(np.float32)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_cell_omics(
    df: pl.DataFrame,
    h_ctx: HumanCellContext | None,
    universal_only: bool,
) -> CellOmicsArrays | None:
    """Extract leak-free human cell-line multi-omics arrays (None when `universal_only=True`)."""
    if universal_only or h_ctx is None:
        return None

    n = len(df)
    o_a = np.zeros((n, GENE_OMICS_DIM), dtype=np.float32)
    o_b = np.zeros((n, GENE_OMICS_DIM), dtype=np.float32)
    pair_ctx = np.zeros((n, PAIR_OMICS_DIM), dtype=np.float32)
    cell_row = np.zeros(n, dtype=np.int32)
    has_human_omics = np.zeros(n, dtype=np.float32)

    if n == 0:
        return CellOmicsArrays(o_a=o_a, o_b=o_b, pair_ctx=pair_ctx, cell_row=cell_row, has_human_omics=has_human_omics)

    h_mask = (df["species"] == "human").to_numpy()
    if h_mask.any():
        h_idx = np.flatnonzero(h_mask)
        h_sub = df.filter(pl.col("species") == "human").select(["context", "gene_a", "gene_b"])
        ctxs = h_sub["context"].to_list()
        ga = h_sub["gene_a"].to_list()
        gb = h_sub["gene_b"].to_list()

        c_rows = h_ctx.resolve_rows(ctxs)
        pfc, _ = h_ctx.extract_pair_features(ctxs, ga, gb)
        o_a[h_idx] = _extract_single_gene_omics(h_ctx, c_rows, ga)
        o_b[h_idx] = _extract_single_gene_omics(h_ctx, c_rows, gb)
        pair_ctx[h_idx] = pfc
        cell_row[h_idx] = c_rows
        has_human_omics[h_idx] = 1.0

    return CellOmicsArrays(o_a=o_a, o_b=o_b, pair_ctx=pair_ctx, cell_row=cell_row, has_human_omics=has_human_omics)


class MultiHeadCrossAttention(nn.Module):
    """Scaled dot-product multi-head self/cross-attention with key-padding mask (ESM4SL)."""

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.dropout = dropout

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(proj.weight)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if kv is None:
            kv = q
        bsz, lq, _ = q.shape
        lk = kv.shape[1]

        qs = self.q_proj(q).view(bsz, lq, self.num_heads, self.head_dim).transpose(1, 2) * self.scale
        ks = self.k_proj(kv).view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)
        vs = self.v_proj(kv).view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(qs, ks.transpose(-2, -1)).float()  # (B, H, Lq, Lk)
        if kv_mask is not None:
            scores = scores.masked_fill(kv_mask[:, None, None, :], float("-inf"))
        attn = F.softmax(scores, dim=-1).to(vs.dtype)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, vs).transpose(1, 2).reshape(bsz, lq, self.embed_dim)
        return self.out_proj(out)


class MultiLayerCrossAttention(nn.Module):
    """Multi-layer Pre-LN Transformer self/cross-attention block (ESM4SL)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        is_cross: bool = True,
    ) -> None:
        super().__init__()
        self.is_cross = is_cross
        self.attns = nn.ModuleList([MultiHeadCrossAttention(embed_dim, num_heads, dropout) for _ in range(num_layers)])
        self.q_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.kv_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)]) if is_cross else None
        self.ff_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim * ffn_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * ffn_mult, embed_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for i, (attn, q_norm, ff_norm, ffn) in enumerate(zip(self.attns, self.q_norms, self.ff_norms, self.ffns)):
            qn = q_norm(q)
            kvn = None if (kv is None or self.kv_norms is None) else self.kv_norms[i](kv)
            q = q + attn(qn, kvn, kv_mask)
            q = q + ffn(ff_norm(q))
        return self.out_norm(q)


class AttentionPooling(nn.Module):
    """Multi-head masked attention pooling over token sequences (ESM4SL)."""

    def __init__(self, hidden_size: int, attention_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, 1, bias=False),
            )
            for _ in range(attention_heads)
        ])
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_size * attention_heads, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = []
        for head in self.heads:
            logits = head(x).squeeze(-1).float()  # (B, L)
            logits = logits.masked_fill(mask, float("-inf"))
            weights = self.dropout(F.softmax(logits, dim=-1)).to(x.dtype)
            pooled.append(torch.bmm(weights.unsqueeze(1), x).squeeze(1))
        return self.out_proj(torch.cat(pooled, dim=-1))


class RawModalityProjection(nn.Module):
    """Direct learned projection from full raw PLM/structure vectors (no SVD compression)."""

    def __init__(self, in_dim: int, d_model: int, input_dropout: float, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(input_dropout),
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(frozen=True)
class ESM4SLStructConfig:
    d_model: int = 128
    num_heads: int = 4
    sa_layers: int = 2
    ca_layers: int = 2
    cell_ca_layers: int = 1
    pool_heads: int = 4
    dropout: float = 0.10
    input_dropout: float = 0.15
    head_dropout: float = 0.20
    saprot_drop_prob: float = 0.12
    use_cell: bool = True


class ESM4SLStructNet(nn.Module):
    """Graph-free ESM4SL + Struct2SL dual-gene cross-attention and signed epistasis network."""

    def __init__(self, stats: FeatureStats, cfg: ESM4SLStructConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_cell = cfg.use_cell
        d = cfg.d_model

        # Frozen training-gene standardization statistics.
        for view_name, _, _, _ in PLM_VIEWS:
            self.register_buffer(f"mu_{view_name}", torch.from_numpy(stats.plm_mu[view_name]))
            self.register_buffer(f"inv_{view_name}", torch.from_numpy(stats.plm_inv_sd[view_name]))
        self.register_buffer("mu_af", torch.from_numpy(stats.af_mu))
        self.register_buffer("inv_af", torch.from_numpy(stats.af_inv_sd))

        # Direct projections over full raw embeddings (2560d / 1280d / 17d).
        self.proj_esmc_mean = RawModalityProjection(2560, d, cfg.input_dropout, cfg.dropout)
        self.proj_esmc_mid = RawModalityProjection(2560, d, cfg.input_dropout, cfg.dropout)
        self.proj_esmc_max = RawModalityProjection(2560, d, cfg.input_dropout, cfg.dropout)
        self.proj_esm2_mean = RawModalityProjection(2560, d, cfg.input_dropout, cfg.dropout)
        self.proj_saprot_mean = RawModalityProjection(1280, d, cfg.input_dropout, cfg.dropout)
        self.proj_saprot_max = RawModalityProjection(1280, d, cfg.input_dropout, cfg.dropout)
        self.proj_af = RawModalityProjection(len(AF_COLS), d, 0.0, cfg.dropout)
        self.mod_emb = nn.Parameter(torch.randn(7, d) * 0.02)

        # Layer 1 (ESM4SL): cell-line multi-omics tokens & gene-to-cell cross-attention.
        if cfg.use_cell:
            self.cell_gene_proj = nn.Sequential(
                nn.LayerNorm(GENE_OMICS_DIM),
                nn.Linear(GENE_OMICS_DIM, d),
                nn.GELU(),
                nn.Linear(d, d),
                nn.LayerNorm(d),
            )
            self.cell_ex_proj = nn.Sequential(nn.Linear(32, d), nn.LayerNorm(d), nn.GELU())
            self.cell_cn_proj = nn.Sequential(nn.Linear(16, d), nn.LayerNorm(d), nn.GELU())
            self.cell_som_proj = nn.Sequential(nn.Linear(16, d), nn.LayerNorm(d), nn.GELU())
            self.cell_tok_emb = nn.Parameter(torch.randn(4, d) * 0.02)
            self.gene_cell_ca = MultiLayerCrossAttention(
                embed_dim=d, num_heads=cfg.num_heads, num_layers=cfg.cell_ca_layers, dropout=cfg.dropout
            )

        # Layer 2 (ESM4SL): intra-gene self-attention across sequence + 3D structure tokens.
        self.gene_sa = MultiLayerCrossAttention(
            embed_dim=d, num_heads=cfg.num_heads, num_layers=cfg.sa_layers, dropout=cfg.dropout, is_cross=False
        )
        # Layer 3 (ESM4SL): bidirectional inter-gene cross-attention (A <- B and B <- A).
        self.gene_ca = MultiLayerCrossAttention(
            embed_dim=d, num_heads=cfg.num_heads, num_layers=cfg.ca_layers, dropout=cfg.dropout
        )
        self.pool = AttentionPooling(hidden_size=d, attention_heads=cfg.pool_heads, dropout=cfg.dropout)

        # Symmetric Struct2SL/ESM4SL fusion head predicting [sl_logit, signed_epistasis, polarity_logit].
        bilin_dim = 64
        self.bilin = nn.Linear(d, bilin_dim, bias=False)
        in_d = 3 * d + bilin_dim + PAIR_GEOM_DIM
        if cfg.use_cell:
            in_d += PAIR_OMICS_DIM + CELL_STATE_DIM

        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 384),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout * 0.75),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout * 0.5),
            nn.Linear(96, 3),
        )

    def _std(self, x: torch.Tensor, mu: torch.Tensor, inv_sd: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
        z = ((x - mu) * inv_sd).clamp(-6.0, 6.0)
        return z * has.to(z.dtype).unsqueeze(-1)

    def _plm_pair_stats(
        self,
        raw_a: torch.Tensor,
        raw_b: torch.Tensor,
        std_a: torch.Tensor,
        std_b: torch.Tensor,
        both: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bf = both.to(raw_a.dtype)
        cos_raw = (raw_a * raw_b).sum(dim=-1) * bf
        ua = F.normalize(std_a.float(), dim=-1, eps=1e-6)
        ub = F.normalize(std_b.float(), dim=-1, eps=1e-6)
        cos_std = ((ua * ub).sum(dim=-1) * bf.float()).to(raw_a.dtype)
        dist = (((std_a.float() - std_b.float()).pow(2).mean(dim=-1) + 1e-6).sqrt() * bf.float()).to(raw_a.dtype)
        return bf, cos_raw, cos_std, dist

    def _build_cell_tokens(
        self,
        gene_omics: torch.Tensor,
        cell_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t0 = self.cell_gene_proj(gene_omics)
        t1 = self.cell_ex_proj(cell_state[:, :32])
        t2 = self.cell_cn_proj(cell_state[:, 32:48])
        t3 = self.cell_som_proj(cell_state[:, 48:64])
        toks = torch.stack([t0, t1, t2, t3], dim=1) + self.cell_tok_emb.unsqueeze(0)

        # Keep token 0 always unmasked so softmax is strictly finite even for pan-cancer/non-human rows.
        no_cell = gene_omics[:, 8] < 0.5
        kv_mask = torch.stack(
            [torch.zeros_like(no_cell, dtype=torch.bool), no_cell, no_cell, no_cell],
            dim=1,
        )
        return toks, kv_mask

    def forward(
        self,
        bank: GeneFeatureBank,
        plm_a: torch.Tensor,
        plm_b: torch.Tensor,
        af_a: torch.Tensor,
        af_b: torch.Tensor,
        o_a: torch.Tensor | None = None,
        o_b: torch.Tensor | None = None,
        pair_ctx: torch.Tensor | None = None,
        cell_state: torch.Tensor | None = None,
        has_human_omics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Gather raw embeddings directly from the device-resident gene bank.
        em_a, em_b = bank.esmc_mean[plm_a], bank.esmc_mean[plm_b]
        emd_a, emd_b = bank.esmc_mid[plm_a], bank.esmc_mid[plm_b]
        emx_a, emx_b = bank.esmc_max[plm_a], bank.esmc_max[plm_b]
        e2_a, e2_b = bank.esm2_mean[plm_a], bank.esm2_mean[plm_b]
        sm_a, sm_b = bank.saprot_mean[plm_a], bank.saprot_mean[plm_b]
        sx_a, sx_b = bank.saprot_max[plm_a], bank.saprot_max[plm_b]
        af_ra, af_rb = bank.af_raw[af_a], bank.af_raw[af_b]

        has_esmc_a, has_esmc_b = bank.has_esmc[plm_a], bank.has_esmc[plm_b]
        has_esm2_a, has_esm2_b = bank.has_esm2[plm_a], bank.has_esm2[plm_b]
        has_sa_a, has_sa_b = bank.has_saprot[plm_a], bank.has_saprot[plm_b]
        has_af_a, has_af_b = bank.has_af[af_a], bank.has_af[af_b]

        # Structured SaProt modality dropout during training improves cross-kingdom generalization
        # to prokaryotes (bsub) where SaProt embeddings are unavailable.
        if self.training and self.cfg.saprot_drop_prob > 0.0:
            can_drop = (has_esmc_a | has_esm2_a | has_af_a) & (has_esmc_b | has_esm2_b | has_af_b)
            drop_sa = (torch.rand(plm_a.shape[0], device=plm_a.device) < self.cfg.saprot_drop_prob) & can_drop
            has_sa_a = has_sa_a & ~drop_sa
            has_sa_b = has_sa_b & ~drop_sa

        # Standardize with frozen training-gene statistics.
        zem_a = self._std(em_a, self.mu_esmc_mean, self.inv_esmc_mean, has_esmc_a)
        zem_b = self._std(em_b, self.mu_esmc_mean, self.inv_esmc_mean, has_esmc_b)
        zemd_a = self._std(emd_a, self.mu_esmc_mid, self.inv_esmc_mid, has_esmc_a)
        zemd_b = self._std(emd_b, self.mu_esmc_mid, self.inv_esmc_mid, has_esmc_b)
        zemx_a = self._std(emx_a, self.mu_esmc_max, self.inv_esmc_max, has_esmc_a)
        zemx_b = self._std(emx_b, self.mu_esmc_max, self.inv_esmc_max, has_esmc_b)
        ze2_a = self._std(e2_a, self.mu_esm2_mean, self.inv_esm2_mean, has_esm2_a)
        ze2_b = self._std(e2_b, self.mu_esm2_mean, self.inv_esm2_mean, has_esm2_b)
        zsm_a = self._std(sm_a, self.mu_saprot_mean, self.inv_saprot_mean, has_sa_a)
        zsm_b = self._std(sm_b, self.mu_saprot_mean, self.inv_saprot_mean, has_sa_b)
        zsx_a = self._std(sx_a, self.mu_saprot_max, self.inv_saprot_max, has_sa_a)
        zsx_b = self._std(sx_b, self.mu_saprot_max, self.inv_saprot_max, has_sa_b)
        zaf_a = self._std(af_ra, self.mu_af, self.inv_af, has_af_a)
        zaf_b = self._std(af_rb, self.mu_af, self.inv_af, has_af_b)

        # Project full raw embeddings into 7 modality tokens per gene.
        toks_a = torch.stack(
            [
                self.proj_esmc_mean(zem_a),
                self.proj_esmc_mid(zemd_a),
                self.proj_esmc_max(zemx_a),
                self.proj_esm2_mean(ze2_a),
                self.proj_saprot_mean(zsm_a),
                self.proj_saprot_max(zsx_a),
                self.proj_af(zaf_a),
            ],
            dim=1,
        ) + self.mod_emb.unsqueeze(0)
        toks_b = torch.stack(
            [
                self.proj_esmc_mean(zem_b),
                self.proj_esmc_mid(zemd_b),
                self.proj_esmc_max(zemx_b),
                self.proj_esm2_mean(ze2_b),
                self.proj_saprot_mean(zsm_b),
                self.proj_saprot_max(zsx_b),
                self.proj_af(zaf_b),
            ],
            dim=1,
        ) + self.mod_emb.unsqueeze(0)

        # Build token key-padding masks (True = masked); guarantee at least 1 unmasked token per gene.
        mask_a = ~torch.stack([has_esmc_a, has_esmc_a, has_esmc_a, has_esm2_a, has_sa_a, has_sa_a, has_af_a], dim=1)
        mask_b = ~torch.stack([has_esmc_b, has_esmc_b, has_esmc_b, has_esm2_b, has_sa_b, has_sa_b, has_af_b], dim=1)
        all_miss_a = mask_a.all(dim=1)
        all_miss_b = mask_b.all(dim=1)
        if all_miss_a.any():
            mask_a = mask_a.clone()
            mask_a[all_miss_a, 0] = False
        if all_miss_b.any():
            mask_b = mask_b.clone()
            mask_b[all_miss_b, 0] = False

        # Layer 1 (ESM4SL): cell-line multi-omics conditioning via gated gene-to-cell cross-attention.
        if self.use_cell and o_a is not None and o_b is not None and cell_state is not None and has_human_omics is not None:
            ct_a, cm_a = self._build_cell_tokens(o_a, cell_state)
            ct_b, cm_b = self._build_cell_tokens(o_b, cell_state)
            gate = has_human_omics.to(toks_a.dtype)[:, None, None]
            toks_a = toks_a + gate * (self.gene_cell_ca(toks_a, ct_a, cm_a) - toks_a)
            toks_b = toks_b + gate * (self.gene_cell_ca(toks_b, ct_b, cm_b) - toks_b)

        # Layer 2 (ESM4SL): intra-gene self-attention.
        toks_a = self.gene_sa(toks_a, kv=None, kv_mask=mask_a)
        toks_b = self.gene_sa(toks_b, kv=None, kv_mask=mask_b)

        # Layer 3 (ESM4SL): symmetric bidirectional inter-gene cross-attention.
        new_a = self.gene_ca(toks_a, kv=toks_b, kv_mask=mask_b)
        new_b = self.gene_ca(toks_b, kv=toks_a, kv_mask=mask_a)

        za = self.pool(new_a, mask_a)
        zb = self.pool(new_b, mask_b)

        # Strictly graph-free sequence + 3D structure geometric pair interactions.
        both_esmc = has_esmc_a & has_esmc_b
        both_esm2 = has_esm2_a & has_esm2_b
        both_sa = has_sa_a & has_sa_b
        both_af = has_af_a & has_af_b

        s_em = self._plm_pair_stats(em_a, em_b, zem_a, zem_b, both_esmc)
        s_emd = self._plm_pair_stats(emd_a, emd_b, zemd_a, zemd_b, both_esmc)
        s_emx = self._plm_pair_stats(emx_a, emx_b, zemx_a, zemx_b, both_esmc)
        s_e2 = self._plm_pair_stats(e2_a, e2_b, ze2_a, ze2_b, both_esm2)
        s_sm = self._plm_pair_stats(sm_a, sm_b, zsm_a, zsm_b, both_sa)
        s_sx = self._plm_pair_stats(sx_a, sx_b, zsx_a, zsx_b, both_sa)

        sa_minus_esmc = (s_sm[2] - s_em[2]) * (both_sa & both_esmc).to(em_a.dtype)
        max_minus_mean = (s_emx[2] - s_em[2]) * both_esmc.to(em_a.dtype)

        baf = both_af.to(em_a.dtype)
        af_ua = F.normalize(zaf_a.float(), dim=-1, eps=1e-6)
        af_ub = F.normalize(zaf_b.float(), dim=-1, eps=1e-6)
        af_cos = ((af_ua * af_ub).sum(dim=-1) * baf.float()).to(em_a.dtype)
        af_l1 = (zaf_a - zaf_b).abs().mean(dim=-1) * baf
        af_ss_l1 = (zaf_a[:, 14:17] - zaf_b[:, 14:17]).abs().mean(dim=-1) * baf
        af_len_d = (zaf_a[:, 0] - zaf_b[:, 0]).abs() * baf
        af_plddt_min = torch.minimum(zaf_a[:, 1], zaf_b[:, 1]) * baf
        af_plddt_d = (zaf_a[:, 1] - zaf_b[:, 1]).abs() * baf
        af_rg_d = (zaf_a[:, 10] - zaf_b[:, 10]).abs() * baf
        af_rco_d = (zaf_a[:, 13] - zaf_b[:, 13]).abs() * baf

        pf = torch.stack(
            [
                *s_em,
                *s_emd,
                *s_emx,
                *s_e2,
                *s_sm,
                *s_sx,
                sa_minus_esmc,
                max_minus_mean,
                baf,
                af_cos,
                af_l1,
                af_ss_l1,
                af_len_d,
                af_plddt_min,
                af_plddt_d,
                af_rg_d,
                af_rco_d,
            ],
            dim=-1,
        )

        bil = self.bilin(za) * self.bilin(zb)
        parts = [0.5 * (za + zb), (za - zb).abs(), za * zb, bil, pf]
        if self.use_cell and pair_ctx is not None and cell_state is not None and has_human_omics is not None:
            g_row = has_human_omics.to(za.dtype).unsqueeze(-1)
            parts.extend([pair_ctx * g_row, cell_state * g_row])
        return self.head(torch.cat(parts, dim=-1))
