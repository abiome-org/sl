"""Arc Virtual Cell Foundation Models (State SE-600M & Stack Large) on SLB 1 strict CV3.

Evaluates 2025-2026 human virtual-cell / single-cell perturbation foundation model
representations out of the box on SLB 1 strict CV3 without biological graph priors
(no PPI, STRING, GO, or curated paralog edges):
  - Arc Institute State SE-600M (`state_se600m`, 2048d perturbation-adapted embeddings)
  - Arc Institute Stack Large (`stack_large`, 1600d contextual multi-cell embeddings)

Architecture (`ArcVirtualCellNet`):
  - Leak-free preprocessing: centering and 64d TruncatedSVD projections are fitted
    strictly on non-holdout human genes (excluding all `val` and `test` families/genes).
  - Coverage-gated modality encoders (`Dropout -> Linear -> LayerNorm -> GELU -> Dropout`)
    multiplied by per-gene coverage masks so missing `stack_large` genes map identically
    to zero without distorting `state_se600m`.
  - Strictly symmetric pair interaction layer combining `[u_a + u_b, |u_a - u_b|, u_a * u_b]`,
    indefinite low-rank symmetric bilinear forms (within-modality and cross-modality),
    and full-dimension scalar invariants (`cos_state`, `cos_stack`, `l2_state`, `l2_stack`,
    train-centered cosines, and 64d SVD cosines).
  - 3-seed Residual MLP ensemble trained on human CV3 `train` pairs with within-screen
    fitness-matched & cosine-hard negative sampling, weighted BCE + continuous
    within-screen standardized `-epistasis` Huber loss, AdamW + cosine LR, and early
    stopping on human CV3 `val`.
  - Non-human species (`scer`, `spom`, etc.) receive neutral `0.5` predictions because
    State SE-600M and Stack Large are human virtual-cell foundation models.
"""

from __future__ import annotations

import copy
import os
import time
import warnings

# Enforce CPU-only execution and 6-thread cap before numerical imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import polars as pl
from scipy.stats import ConstantInputWarning
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from sl.data import load_families, load_split
from sl.eval import _eval_screen, _weighted_avg, evaluate, save_result
from sl.features import load_gene_embeddings

torch.set_num_threads(6)

ARC_VIEWS: tuple[str, ...] = ("state_se600m", "stack_large")
REF_SCFM_VIEWS: tuple[str, ...] = ("transcriptformer", "scgpt")
SVD_DIM: int = 64
PAIR_CHUNK: int = 32768


def _get_strict_holdout_genes(va_h: pl.DataFrame, te_h: pl.DataFrame) -> set[str]:
    """Return all human genes belonging to CV3 `val` or `test` families/splits."""
    fam_h = load_families().filter(pl.col("species") == "human")
    holdout = set(fam_h.filter(pl.col("split").is_in(["val", "test"]))["gene"].to_list())
    holdout.update(va_h["gene_a"].to_list())
    holdout.update(va_h["gene_b"].to_list())
    holdout.update(te_h["gene_a"].to_list())
    holdout.update(te_h["gene_b"].to_list())
    return holdout


def prepare_human_views_from_loaded(
    raw_genes: list[str],
    raw_embs: dict[str, np.ndarray],
    all_genes: list[str],
    holdout_genes: set[str],
    view_names: tuple[str, ...],
    svd_dim: int = SVD_DIM,
) -> dict[str, dict[str, np.ndarray]]:
    """Align preloaded unit-normalized embeddings and fit leak-free centering + 64d SVDs."""
    raw_g2i = {g: i for i, g in enumerate(raw_genes)}
    fit_gene_mask = np.array([g not in holdout_genes for g in all_genes], dtype=bool)

    # Programmatic zero-leakage check: zero holdout genes may enter fit_gene_mask.
    assert not any(all_genes[i] in holdout_genes for i in np.flatnonzero(fit_gene_mask))

    views: dict[str, dict[str, np.ndarray]] = {}
    for name in view_names:
        src = raw_embs[name]
        dim = src.shape[1]
        e_raw = np.zeros((len(all_genes), dim), dtype=np.float32)
        for i, g in enumerate(all_genes):
            j = raw_g2i.get(g)
            if j is not None:
                e_raw[i] = src[j]

        cov = (np.linalg.norm(e_raw, axis=1) > 0.5).astype(np.float32)
        fit_valid = fit_gene_mask & (cov > 0.5)
        if int(fit_valid.sum()) <= svd_dim:
            raise RuntimeError(f"Insufficient non-holdout genes ({fit_valid.sum()}) for {name}")

        # Train/unlabeled mean-centered unit vectors (strictly fitted on non-holdout genes)
        mu = e_raw[fit_valid].mean(axis=0, keepdims=True)
        e_cent = e_raw - mu
        cent_norm = np.maximum(np.linalg.norm(e_cent, axis=1, keepdims=True), 1e-8)
        e_cent = np.where(cov[:, None] > 0.5, e_cent / cent_norm, 0.0).astype(np.float32)

        if name in ARC_VIEWS:
            # 64d SVD fitted strictly on non-holdout unit-normalized raw embeddings
            svd = TruncatedSVD(n_components=svd_dim, random_state=42)
            svd.fit(e_raw[fit_valid])
            e_svd = svd.transform(e_raw).astype(np.float32)
            svd_std = np.maximum(e_svd[fit_valid].std(axis=0, keepdims=True), 1e-6)
            e_svd_scaled = (e_svd / svd_std) * cov[:, None]
            svd_norm = np.maximum(np.linalg.norm(e_svd_scaled, axis=1, keepdims=True), 1e-8)
            e_svd_unit = np.where(cov[:, None] > 0.5, e_svd_scaled / svd_norm, 0.0).astype(np.float32)
        else:
            e_svd_scaled = np.zeros((len(all_genes), 1), dtype=np.float32)
            e_svd_unit = np.zeros((len(all_genes), 1), dtype=np.float32)

        views[name] = {
            "raw": e_raw,
            "cent": e_cent,
            "svd": e_svd_scaled,
            "svd_unit": e_svd_unit,
            "cov": cov,
        }
    return views


def compute_pair_scalars(
    ia: np.ndarray,
    ib: np.ndarray,
    views: dict[str, dict[str, np.ndarray]],
    active_views: tuple[str, ...],
) -> np.ndarray:
    """Compute strictly symmetric pairwise scalar invariants in cache-friendly chunks.

    Per active view (7 features):
      [both_cov, mean_cov, cos_raw, l2_raw, cos_cent, l2_cent, cos_svd]
    Plus 1 cross-view `both_state * both_stack` flag when both Arc views are active.
    """
    n = len(ia)
    n_per_view = 7
    has_cross = len(active_views) == 2
    n_cols = len(active_views) * n_per_view + (1 if has_cross else 0)
    out = np.empty((n, n_cols), dtype=np.float32)

    for start in range(0, n, PAIR_CHUNK):
        end = min(n, start + PAIR_CHUNK)
        sa, sb = ia[start:end], ib[start:end]
        col = 0
        both_list = []
        for vname in active_views:
            v = views[vname]
            ca = v["cov"][sa]
            cb = v["cov"][sb]
            both = ca * cb
            any_sym = 0.5 * (ca + cb)

            # Multiplication and addition of float32 vectors are bit-for-bit commutative.
            cos_raw = both * (v["raw"][sa] * v["raw"][sb]).sum(axis=1)
            l2_raw = both * np.sqrt(np.maximum(2.0 - 2.0 * cos_raw, 0.0))

            cos_cent = both * (v["cent"][sa] * v["cent"][sb]).sum(axis=1)
            l2_cent = both * np.sqrt(np.maximum(2.0 - 2.0 * cos_cent, 0.0))

            cos_svd = both * (v["svd_unit"][sa] * v["svd_unit"][sb]).sum(axis=1)

            out[start:end, col : col + n_per_view] = np.stack(
                [both, any_sym, cos_raw, l2_raw, cos_cent, l2_cent, cos_svd], axis=1
            )
            both_list.append(both)
            col += n_per_view

        if has_cross:
            out[start:end, col] = both_list[0] * both_list[1]

    return out


class ScalarStandardizer:
    """Standardize continuous pairwise scalar features strictly on `train` covered pairs."""

    def __init__(self, n_views: int) -> None:
        self.n_views = n_views
        self.means: dict[int, float] = {}
        self.stds: dict[int, float] = {}

    def fit(self, s_train: np.ndarray) -> ScalarStandardizer:
        for v_idx in range(self.n_views):
            base = v_idx * 7
            both_mask = s_train[:, base] > 0.5
            for offset in (2, 3, 4, 5, 6):
                c = base + offset
                if int(both_mask.sum()) > 10:
                    self.means[c] = float(s_train[both_mask, c].mean())
                    self.stds[c] = max(float(s_train[both_mask, c].std()), 1e-5)
                else:
                    self.means[c] = 0.0
                    self.stds[c] = 1.0
        return self

    def transform(self, s: np.ndarray) -> np.ndarray:
        out = s.copy()
        for v_idx in range(self.n_views):
            base = v_idx * 7
            both = out[:, base]
            for offset in (2, 3, 4, 5, 6):
                c = base + offset
                out[:, c] = ((out[:, c] - self.means[c]) / self.stds[c]) * both
        return out


def build_training_sampler_and_targets(
    tr_h: pl.DataFrame,
    cos_signal: np.ndarray,
    fit_win_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Construct within-screen standardized `-epistasis` and fitness/cosine-hard negative pools.

    Uses `fit_a`, `fit_b`, `score`, and `label` strictly on human `train` rows to:
      1. Standardize `-score` (`-epistasis`) per `(source, context)` screen via median/IQR.
      2. Match each positive with within-screen negatives of closely matched `(fit_a, fit_b)`
         so the network cannot exploit single-gene fitness or screen base-rate shortcuts.
      3. Include high-cosine within-screen negatives as hard negatives.
    """
    tr_y = tr_h["label"].to_numpy().astype(np.float32)
    tr_epi_raw = -tr_h["score"].to_numpy().astype(np.float32)
    tr_epi_z = np.zeros_like(tr_epi_raw)

    fa = tr_h["fit_a"].fill_null(0.0).to_numpy().astype(np.float32)
    fb = tr_h["fit_b"].fill_null(0.0).to_numpy().astype(np.float32)
    f_lo = np.minimum(fa, fb)
    f_hi = np.maximum(fa, fb)

    all_neg_global = np.flatnonzero(tr_y < 0.5).astype(np.int32)
    df_idx = tr_h.select(["source", "context"]).with_row_index("idx")

    pos_list: list[int] = []
    fit_windows: list[np.ndarray] = []
    hard_pools: list[np.ndarray] = []
    rand_pools: list[np.ndarray] = []

    for (_, _), grp in df_idx.group_by(["source", "context"], maintain_order=True):
        idx = grp["idx"].to_numpy().astype(np.int32)
        vals = tr_epi_raw[idx]
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        scale = max(iqr / 1.349, float(np.std(vals)), 1e-3)
        tr_epi_z[idx] = np.clip((vals - med) / scale, -5.0, 6.0)

        p_idx = idx[tr_y[idx] > 0.5]
        n_idx = idx[tr_y[idx] < 0.5]
        if len(p_idx) == 0:
            continue
        if len(n_idx) < fit_win_size:
            n_idx = all_neg_global

        # Sort screen negatives by symmetric fitness sum + worst-gene fitness
        f_key_n = 0.6 * (f_lo[n_idx] + f_hi[n_idx]) + 0.4 * f_lo[n_idx]
        order_f = np.argsort(f_key_n)
        n_sorted = n_idx[order_f]
        f_sorted = f_key_n[order_f]

        q75 = float(np.quantile(cos_signal[n_idx], 0.75))
        n_hard = n_idx[cos_signal[n_idx] >= q75]
        if len(n_hard) == 0:
            n_hard = n_idx

        for pi in p_idx:
            pos_list.append(int(pi))
            fp = float(0.6 * (f_lo[pi] + f_hi[pi]) + 0.4 * f_lo[pi])
            loc = int(np.searchsorted(f_sorted, fp))
            lo = max(0, loc - fit_win_size // 2)
            hi = min(len(n_sorted), lo + fit_win_size)
            lo = max(0, hi - fit_win_size)
            win_arr = n_sorted[lo:hi]
            if len(win_arr) < fit_win_size:
                win_arr = np.resize(win_arr, fit_win_size)
            fit_windows.append(win_arr.astype(np.int32))
            hard_pools.append(n_hard)
            rand_pools.append(n_idx)

    pos_indices = np.array(pos_list, dtype=np.int32)
    fit_win_mat = np.stack(fit_windows, axis=0)  # (M, fit_win_size)
    return tr_y, tr_epi_z, pos_indices, fit_win_mat, hard_pools, rand_pools


def sample_balanced_epoch(
    rng: np.random.Generator,
    pos_indices: np.ndarray,
    fit_win_mat: np.ndarray,
    hard_pools: list[np.ndarray],
    rand_pools: list[np.ndarray],
) -> np.ndarray:
    """Sample 1 positive : 2 fitness-matched neg : 1 cosine-hard neg : 1 random screen neg."""
    m, w = fit_win_mat.shape
    rows = np.arange(m)
    f1 = fit_win_mat[rows, rng.integers(0, w, size=m)]
    f2 = fit_win_mat[rows, rng.integers(0, w, size=m)]
    h1 = np.fromiter((p[rng.integers(len(p))] for p in hard_pools), dtype=np.int32, count=m)
    r1 = np.fromiter((p[rng.integers(len(p))] for p in rand_pools), dtype=np.int32, count=m)
    epoch_idx = np.concatenate([pos_indices, f1, f2, h1, r1])
    rng.shuffle(epoch_idx)
    return epoch_idx


class ResidualBlock(nn.Module):
    """Pre-norm style Residual MLP block with LayerNorm, GELU, and Dropout."""

    def __init__(self, d_hid: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class ModalityGeneEncoder(nn.Module):
    """Modality-specific `Dropout -> Linear -> LayerNorm -> GELU -> Dropout` gated by coverage."""

    def __init__(self, d_raw: int, d_svd: int, d_proj: int, in_drop: float = 0.30, proj_drop: float = 0.20) -> None:
        super().__init__()
        self.d_raw = d_raw
        self.raw_drop = nn.Dropout(in_drop)
        self.fc = nn.Linear(d_raw + d_svd, d_proj)
        self.norm = nn.LayerNorm(d_proj)
        self.out_drop = nn.Dropout(proj_drop)

    def forward(self, x_raw: torch.Tensor, x_svd: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        # Gate by coverage mask so missing genes produce identically 0.0 vectors.
        x = torch.cat([self.raw_drop(x_raw), x_svd], dim=-1)
        u = self.out_drop(F.gelu(self.norm(self.fc(x))))
        return u * cov.unsqueeze(-1)


class ArcVirtualCellNet(nn.Module):
    """Strictly symmetric virtual-cell foundation model pair interaction network."""

    def __init__(
        self,
        view_dims: list[tuple[int, int]],
        d_scalar: int,
        d_proj: int = 128,
        n_heads: int = 16,
        d_rank: int = 16,
        d_hid: int = 256,
        sum_scale: float = 0.12,
    ) -> None:
        super().__init__()
        self.n_views = len(view_dims)
        self.n_heads = n_heads
        self.d_rank = d_rank
        self.sum_scale = sum_scale
        self.sum_drop = nn.Dropout(0.35)

        self.encoders = nn.ModuleList(
            [ModalityGeneEncoder(d_raw, d_svd, d_proj) for d_raw, d_svd in view_dims]
        )
        self.bilin_p = nn.ModuleList(
            [nn.Linear(d_proj, n_heads * d_rank, bias=False) for _ in view_dims]
        )
        self.bilin_q = nn.ModuleList(
            [nn.Linear(d_proj, n_heads * d_rank, bias=False) for _ in view_dims]
        )
        self.has_cross = self.n_views == 2
        if self.has_cross:
            self.cross_p = nn.Linear(d_proj, n_heads * d_rank, bias=False)
            self.cross_q = nn.Linear(d_proj, n_heads * d_rank, bias=False)

        n_bilin_blocks = self.n_views + (1 if self.has_cross else 0)
        d_pair = self.n_views * (3 * d_proj) + n_bilin_blocks * n_heads + d_scalar

        self.in_proj = nn.Sequential(
            nn.Linear(d_pair, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.res1 = ResidualBlock(d_hid, dropout=0.25)
        self.res2 = ResidualBlock(d_hid, dropout=0.25)
        self.head_cls = nn.Linear(d_hid, 1)
        self.head_epi = nn.Linear(d_hid, 1)

    def encode_unique_genes(
        self,
        uniq_idx: torch.Tensor,
        gene_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
        for enc, (x_raw, x_svd, cov) in zip(self.encoders, gene_tensors):
            c = cov[uniq_idx]
            u = enc(x_raw[uniq_idx], x_svd[uniq_idx], c)
            encoded.append((u, c))
        return encoded

    def forward_from_encoded(
        self,
        encoded_views: list[tuple[torch.Tensor, torch.Tensor]],
        ia_local: torch.Tensor,
        ib_local: torch.Tensor,
        scal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = ia_local.shape[0]
        scale = 1.0 / float(np.sqrt(self.d_rank))
        parts: list[torch.Tensor] = []
        both_masks: list[torch.Tensor] = []
        u_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for v_idx, (u, c) in enumerate(encoded_views):
            ua, ub = u[ia_local], u[ib_local]
            both = (c[ia_local] * c[ib_local]).unsqueeze(-1)
            both_masks.append(both)
            u_pairs.append((ua, ub))

            # Symmetric interaction: [u_a + u_b, |u_a - u_b|, u_a * u_b] (difference/product gated by pair coverage)
            u_sum = self.sum_scale * self.sum_drop(ua + ub)
            u_diff = both * torch.abs(ua - ub)
            u_prod = both * (ua * ub)
            parts.extend([u_sum, u_diff, u_prod])

            # Indefinite low-rank symmetric bilinear term: 0.5 * (<P(u_a), Q(u_b)> + <P(u_b), Q(u_a)>)
            pa = self.bilin_p[v_idx](ua).view(bsz, self.n_heads, self.d_rank)
            qa = self.bilin_q[v_idx](ua).view(bsz, self.n_heads, self.d_rank)
            pb = self.bilin_p[v_idx](ub).view(bsz, self.n_heads, self.d_rank)
            qb = self.bilin_q[v_idx](ub).view(bsz, self.n_heads, self.d_rank)
            bil = both * (0.5 * scale * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1)))
            parts.append(bil)

        if self.has_cross:
            (ua_s, ub_s), (ua_k, ub_k) = u_pairs[0], u_pairs[1]
            both_x = both_masks[0] * both_masks[1]
            px_a = self.cross_p(ua_s).view(bsz, self.n_heads, self.d_rank)
            qx_a = self.cross_q(ua_k).view(bsz, self.n_heads, self.d_rank)
            px_b = self.cross_p(ub_s).view(bsz, self.n_heads, self.d_rank)
            qx_b = self.cross_q(ub_k).view(bsz, self.n_heads, self.d_rank)
            bil_x = both_x * (0.5 * scale * ((px_a * qx_b).sum(dim=-1) + (px_b * qx_a).sum(dim=-1)))
            parts.append(bil_x)

        parts.append(scal)
        z = torch.cat(parts, dim=-1)
        h = self.in_proj(z)
        h = self.res1(h)
        h = self.res2(h)
        return self.head_cls(h).squeeze(-1), self.head_epi(h).squeeze(-1)

    def forward_batch(
        self,
        ia: torch.Tensor,
        ib: torch.Tensor,
        scal: torch.Tensor,
        gene_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cat_g = torch.cat([ia, ib], dim=0)
        uniq, inv = torch.unique(cat_g, return_inverse=True)
        encoded = self.encode_unique_genes(uniq, gene_tensors)
        bsz = ia.shape[0]
        return self.forward_from_encoded(encoded, inv[:bsz], inv[bsz:], scal)


@torch.no_grad()
def predict_human_pairs(
    model: ArcVirtualCellNet,
    ia_np: np.ndarray,
    ib_np: np.ndarray,
    s_np: np.ndarray,
    gene_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    batch_size: int = 16384,
) -> np.ndarray:
    """Score human pairs efficiently by encoding unique genes once and batching pair MLP."""
    model.eval()
    uniq_np, inv = np.unique(np.concatenate([ia_np, ib_np]), return_inverse=True)
    encoded = model.encode_unique_genes(torch.from_numpy(uniq_np).long(), gene_tensors)
    n = len(ia_np)
    ia_local = torch.from_numpy(inv[:n]).long()
    ib_local = torch.from_numpy(inv[n:]).long()

    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        sl = slice(start, end)
        logit, epi = model.forward_from_encoded(
            encoded,
            ia_local[sl],
            ib_local[sl],
            torch.from_numpy(s_np[sl]),
        )
        # Monotonic blend of calibrated SL probability and continuous -epistasis head in (0, 1)
        preds[sl] = (0.85 * torch.sigmoid(logit) + 0.15 * torch.sigmoid(epi)).numpy()
    return preds


class FastHumanValScorer:
    """In-memory exact replica of `sl.eval.evaluate` human species summary for fast early stopping."""

    def __init__(self, va_h: pl.DataFrame) -> None:
        y = va_h["label"].to_numpy().astype(np.int8)
        epi = va_h["score"].to_numpy().astype(np.float64)
        fa = va_h["fit_a"].to_numpy().astype(np.float64)
        fb = va_h["fit_b"].to_numpy().astype(np.float64)
        para = va_h["is_paralog"].to_numpy().astype(bool)
        df_idx = va_h.select(["source", "context"]).with_row_index("idx")
        self.screens = []
        for (_, _), grp in df_idx.group_by(["source", "context"], maintain_order=True):
            idx = grp["idx"].to_numpy()
            pos = int(y[idx].sum())
            neg = len(idx) - pos
            if pos >= 5 and neg >= 20:
                self.screens.append((idx, y[idx], epi[idx], fa[idx], fb[idx], para[idx], float(np.sqrt(pos))))

    def score_sel(self, human_preds: np.ndarray) -> float:
        p64 = np.asarray(human_preds, dtype=np.float64)
        res_list = []
        for idx, y_s, epi_s, fa_s, fb_s, para_s, w in self.screens:
            r = _eval_screen(y_s, p64[idx], epi_s, fa_s, fb_s, para_s)
            if r is not None:
                res_list.append((r, w))
        auroc = _weighted_avg([(r["auroc"], w) for r, w in res_list])
        mf = _weighted_avg([(r["mf_auroc"], w) for r, w in res_list])
        np_a = _weighted_avg([(r["nonpara_auroc"], w) for r, w in res_list])
        return 0.35 * auroc + 0.40 * mf + 0.25 * np_a


def eval_human_on_split(human_preds: np.ndarray, split_df: pl.DataFrame, split_name: str, boot: int = 0) -> dict:
    """Place human predictions into full SLB 1 split with 0.5 for non-human rows and evaluate."""
    full_preds = np.full(len(split_df), 0.5, dtype=np.float64)
    hum_mask = (split_df["species"] == "human").to_numpy()
    full_preds[hum_mask] = human_preds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        return evaluate(full_preds, split=split_name, boot=boot, seed=0)


def _slice_pair_scalars(s_arc_full: np.ndarray, active_views: tuple[str, ...]) -> np.ndarray:
    """Slice precomputed 15-column ARC_VIEWS scalar matrix for single- or dual-view runs."""
    if active_views == ARC_VIEWS:
        return s_arc_full
    if active_views == ("state_se600m",):
        return s_arc_full[:, 0:7]
    if active_views == ("stack_large",):
        return s_arc_full[:, 7:14]
    raise ValueError(f"Unexpected active_views: {active_views}")


def train_ensemble_for_views(
    active_views: tuple[str, ...],
    views: dict[str, dict[str, np.ndarray]],
    val_scorer: FastHumanValScorer,
    tr_ia: np.ndarray,
    tr_ib: np.ndarray,
    va_ia: np.ndarray,
    va_ib: np.ndarray,
    te_ia: np.ndarray,
    te_ib: np.ndarray,
    s_arc_tr: np.ndarray,
    s_arc_va: np.ndarray,
    s_arc_te: np.ndarray,
    sampler_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]],
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 9,
    patience: int = 3,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, list[ArcVirtualCellNet], ScalarStandardizer, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Train a 3-seed Residual MLP ensemble for `active_views` with early stopping on CV3 `val`."""
    s_tr_raw = _slice_pair_scalars(s_arc_tr, active_views)
    s_va_raw = _slice_pair_scalars(s_arc_va, active_views)
    s_te_raw = _slice_pair_scalars(s_arc_te, active_views)

    scaler = ScalarStandardizer(n_views=len(active_views)).fit(s_tr_raw)
    s_tr = scaler.transform(s_tr_raw)
    s_va = scaler.transform(s_va_raw)
    s_te = scaler.transform(s_te_raw)

    tr_y, tr_epi_z, pos_indices, fit_win_mat, hard_pools, rand_pools = sampler_pack

    gene_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    view_dims: list[tuple[int, int]] = []
    for vname in active_views:
        v = views[vname]
        gene_tensors.append(
            (
                torch.from_numpy(v["raw"]),
                torch.from_numpy(v["svd"]),
                torch.from_numpy(v["cov"]),
            )
        )
        view_dims.append((v["raw"].shape[1], v["svd"].shape[1]))

    val_ensemble = np.zeros(len(va_ia), dtype=np.float64)
    test_ensemble = np.zeros(len(te_ia), dtype=np.float64)
    trained_models: list[ArcVirtualCellNet] = []

    label_tag = "+".join(active_views)
    base_lr = 4.5e-4
    for seed in seeds:
        t_s = time.perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(1000 + seed)

        model = ArcVirtualCellNet(view_dims=view_dims, d_scalar=s_tr.shape[1])
        # Stronger weight decay on high-dimensional raw gene projections to prevent CV3 family overfitting
        enc_decay_params = []
        other_params = []
        for pname, p in model.named_parameters():
            if "encoders" in pname and "fc.weight" in pname:
                enc_decay_params.append(p)
            else:
                other_params.append(p)

        opt = torch.optim.AdamW(
            [
                {"params": enc_decay_params, "weight_decay": 6e-2},
                {"params": other_params, "weight_decay": 1.5e-2},
            ],
            lr=base_lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - 1, 1), eta_min=2e-5)

        best_sel = -1.0
        best_ep = 0
        best_val_preds = None
        best_weights = None
        stale = 0

        for ep in range(1, epochs + 1):
            model.train()
            ep_idx = sample_balanced_epoch(rng, pos_indices, fit_win_mat, hard_pools, rand_pools)
            n_steps = max(1, (len(ep_idx) + batch_size - 1) // batch_size)
            for step_i, start in enumerate(range(0, len(ep_idx), batch_size)):
                if ep == 1:
                    warm = base_lr * float(step_i + 1) / float(n_steps)
                    for pg in opt.param_groups:
                        pg["lr"] = warm

                b = ep_idx[start : start + batch_size]
                ia_b = torch.from_numpy(tr_ia[b]).long()
                ib_b = torch.from_numpy(tr_ib[b]).long()
                sc_b = torch.from_numpy(s_tr[b])
                yb = torch.from_numpy(tr_y[b])
                eb = torch.from_numpy(tr_epi_z[b])

                logit, epi_pred = model.forward_batch(ia_b, ib_b, sc_b, gene_tensors)
                pos_w = torch.where(yb > 0.5, 2.0, 1.0)
                loss_bce = F.binary_cross_entropy_with_logits(logit, yb, weight=pos_w)
                loss_epi = F.huber_loss(epi_pred, eb, delta=1.5)
                loss = loss_bce + 0.35 * loss_epi

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if ep >= 2:
                sched.step()

            vp = predict_human_pairs(model, va_ia, va_ib, s_va, gene_tensors)
            sel = val_scorer.score_sel(vp)

            if sel > best_sel + 1e-5:
                best_sel = sel
                best_ep = ep
                best_val_preds = vp
                best_weights = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience and ep >= 4:
                    break

        assert best_weights is not None and best_val_preds is not None
        model.load_state_dict(best_weights)
        tp = predict_human_pairs(model, te_ia, te_ib, s_te, gene_tensors)

        val_ensemble += best_val_preds / len(seeds)
        test_ensemble += tp / len(seeds)
        trained_models.append(model)
        print(
            f"  [{label_tag}] seed={seed} best_ep={best_ep:02d} ({time.perf_counter() - t_s:.1f}s) "
            f"val composite={best_sel:.4f}"
        )

    return val_ensemble.astype(np.float32), test_ensemble.astype(np.float32), trained_models, scaler, gene_tensors


def zeroshot_cosine_scores(
    ia: np.ndarray,
    ib: np.ndarray,
    view: dict[str, np.ndarray],
    centered: bool = False,
) -> np.ndarray:
    """Zero-SL-label cosine similarity baseline mapped smoothly to [0, 1]."""
    mat = view["cent"] if centered else view["raw"]
    cov = view["cov"]
    both = (cov[ia] * cov[ib]) > 0.5
    cos = np.zeros(len(ia), dtype=np.float32)
    for start in range(0, len(ia), PAIR_CHUNK):
        end = min(len(ia), start + PAIR_CHUNK)
        sa, sb = ia[start:end], ib[start:end]
        cos[start:end] = (mat[sa] * mat[sb]).sum(axis=1)
    med = float(np.median(cos[both])) if both.any() else 0.0
    s = np.where(both, cos, med)
    return (0.5 + 0.5 * np.clip(s, -1.0, 1.0)).astype(np.float32)


def _fmt_metrics(d: dict[str, float]) -> str:
    return (
        f"AUROC={d['auroc']:.4f} | MF-AUROC={d['mf_auroc']:.4f} | "
        f"NonPara={d['nonpara_auroc']:.4f} | Lift@1%={d['lift_1pct']:.2f}x | "
        f"Spearman={d['spearman']:.4f}"
    )


def run() -> None:
    t0 = time.perf_counter()
    print("=== SLB 1 Strict-CV3: Arc Virtual Cell Foundation Models (State SE-600M & Stack Large) ===")

    tr_h = load_split("train", species="human")
    va_all = load_split("val")
    te_all = load_split("test")
    va_h = va_all.filter(pl.col("species") == "human")
    te_h = te_all.filter(pl.col("species") == "human")

    holdout_genes = _get_strict_holdout_genes(va_h, te_h)
    screen_genes = (
        set(tr_h["gene_a"].to_list())
        | set(tr_h["gene_b"].to_list())
        | set(va_h["gene_a"].to_list())
        | set(va_h["gene_b"].to_list())
        | set(te_h["gene_a"].to_list())
        | set(te_h["gene_b"].to_list())
    )
    all_view_names = ARC_VIEWS + REF_SCFM_VIEWS
    raw_union_genes, raw_embs = load_gene_embeddings("human", all_view_names)
    all_genes = sorted(set(raw_union_genes) | screen_genes)
    g2i = {g: i for i, g in enumerate(all_genes)}

    views = prepare_human_views_from_loaded(
        raw_union_genes, raw_embs, all_genes, holdout_genes, all_view_names, svd_dim=SVD_DIM
    )
    del raw_embs
    print(f"Loaded leak-free human views & {SVD_DIM}d SVDs in {time.perf_counter() - t0:.1f}s")

    tr_ia = np.array([g2i[g] for g in tr_h["gene_a"].to_list()], dtype=np.int32)
    tr_ib = np.array([g2i[g] for g in tr_h["gene_b"].to_list()], dtype=np.int32)
    va_ia = np.array([g2i[g] for g in va_h["gene_a"].to_list()], dtype=np.int32)
    va_ib = np.array([g2i[g] for g in va_h["gene_b"].to_list()], dtype=np.int32)
    te_ia = np.array([g2i[g] for g in te_h["gene_a"].to_list()], dtype=np.int32)
    te_ib = np.array([g2i[g] for g in te_h["gene_b"].to_list()], dtype=np.int32)

    # Precompute pairwise scalar invariants and within-screen training pools once
    t_sc = time.perf_counter()
    s_arc_tr = compute_pair_scalars(tr_ia, tr_ib, views, ARC_VIEWS)
    s_arc_va = compute_pair_scalars(va_ia, va_ib, views, ARC_VIEWS)
    s_arc_te = compute_pair_scalars(te_ia, te_ib, views, ARC_VIEWS)
    cos_sig_tr = s_arc_tr[:, 4] + 0.5 * s_arc_tr[:, 11]
    sampler_pack = build_training_sampler_and_targets(tr_h, cos_sig_tr)
    print(f"Precomputed pair scalars & fitness-matched pools in {time.perf_counter() - t_sc:.1f}s")

    # 1. Zero-shot cosine similarity baselines (zero SL pair labels!)
    print("\n--- Zero-Shot Cosine Similarity (Zero SL Labels) ---")
    zs_summary: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    for vname in all_view_names:
        vp_raw = zeroshot_cosine_scores(va_ia, va_ib, views[vname], centered=False)
        tp_raw = zeroshot_cosine_scores(te_ia, te_ib, views[vname], centered=False)
        vh_r = eval_human_on_split(vp_raw, va_all, "val")["species"]["human"]
        th_r = eval_human_on_split(tp_raw, te_all, "test")["species"]["human"]
        zs_summary[f"{vname}_raw_cos"] = (vh_r, th_r)
        print(f"  {vname:18s} (raw cos)  VAL : {_fmt_metrics(vh_r)}")
        print(f"  {vname:18s} (raw cos)  TEST: {_fmt_metrics(th_r)}")

        if vname in ARC_VIEWS:
            vp_c = zeroshot_cosine_scores(va_ia, va_ib, views[vname], centered=True)
            tp_c = zeroshot_cosine_scores(te_ia, te_ib, views[vname], centered=True)
            vh_c = eval_human_on_split(vp_c, va_all, "val")["species"]["human"]
            th_c = eval_human_on_split(tp_c, te_all, "test")["species"]["human"]
            zs_summary[f"{vname}_cent_cos"] = (vh_c, th_c)
            print(f"  {vname:18s} (cent cos) VAL : {_fmt_metrics(vh_c)}")
            print(f"  {vname:18s} (cent cos) TEST: {_fmt_metrics(th_c)}")

    val_scorer = FastHumanValScorer(va_h)

    # 2. Single-modality supervised CV3 ablations (3-seed ensembles)
    print("\n--- Single-Modality Supervised CV3 Ablations (3-Seed Residual MLP) ---")
    va_state, te_state, _, _, _ = train_ensemble_for_views(
        ("state_se600m",),
        views,
        val_scorer,
        tr_ia,
        tr_ib,
        va_ia,
        va_ib,
        te_ia,
        te_ib,
        s_arc_tr,
        s_arc_va,
        s_arc_te,
        sampler_pack,
        epochs=8,
    )
    vh_state = eval_human_on_split(va_state, va_all, "val")["species"]["human"]
    th_state = eval_human_on_split(te_state, te_all, "test")["species"]["human"]
    print(f"  state_se600m only  VAL : {_fmt_metrics(vh_state)}")
    print(f"  state_se600m only  TEST: {_fmt_metrics(th_state)}")

    va_stack, te_stack, _, _, _ = train_ensemble_for_views(
        ("stack_large",),
        views,
        val_scorer,
        tr_ia,
        tr_ib,
        va_ia,
        va_ib,
        te_ia,
        te_ib,
        s_arc_tr,
        s_arc_va,
        s_arc_te,
        sampler_pack,
        epochs=8,
    )
    vh_stack = eval_human_on_split(va_stack, va_all, "val")["species"]["human"]
    th_stack = eval_human_on_split(te_stack, te_all, "test")["species"]["human"]
    print(f"  stack_large only   VAL : {_fmt_metrics(vh_stack)}")
    print(f"  stack_large only   TEST: {_fmt_metrics(th_stack)}")

    # 3. Primary Model: Arc Virtual Cell (State SE-600M + Stack Large, 3-seed ensemble)
    print("\n--- Primary Model: arc_virtual_cell (State SE-600M + Stack Large, 3-Seed Ensemble) ---")
    va_both, te_both, primary_models, primary_scaler, primary_gt = train_ensemble_for_views(
        ARC_VIEWS,
        views,
        val_scorer,
        tr_ia,
        tr_ib,
        va_ia,
        va_ib,
        te_ia,
        te_ib,
        s_arc_tr,
        s_arc_va,
        s_arc_te,
        sampler_pack,
        epochs=9,
    )

    # 4. Strict symmetry verification: score(A, B) == score(B, A) on swapped test pairs
    n_chk = min(4096, len(te_ia))
    s_ab = primary_scaler.transform(compute_pair_scalars(te_ia[:n_chk], te_ib[:n_chk], views, ARC_VIEWS))
    s_ba = primary_scaler.transform(compute_pair_scalars(te_ib[:n_chk], te_ia[:n_chk], views, ARC_VIEWS))
    p_ab = sum(predict_human_pairs(m, te_ia[:n_chk], te_ib[:n_chk], s_ab, primary_gt) for m in primary_models) / len(primary_models)
    p_ba = sum(predict_human_pairs(m, te_ib[:n_chk], te_ia[:n_chk], s_ba, primary_gt) for m in primary_models) / len(primary_models)
    max_asym = float(np.max(np.abs(p_ab - p_ba)))
    print(f"  Symmetry check on {n_chk} test pairs: max |score(A,B) - score(B,A)| = {max_asym:.3e}")
    assert max_asym < 1e-6, f"Symmetry violated: {max_asym}"

    # 5. Assemble full SLB 1 val & test prediction vectors (0.5 for non-human species) and verify zero NaNs
    full_val_preds = np.full(len(va_all), 0.5, dtype=np.float64)
    full_val_preds[(va_all["species"] == "human").to_numpy()] = va_both

    full_test_preds = np.full(len(te_all), 0.5, dtype=np.float64)
    full_test_preds[(te_all["species"] == "human").to_numpy()] = te_both

    assert np.isfinite(full_val_preds).all() and not np.isnan(full_val_preds).any(), "NaN/Inf in val preds!"
    assert np.isfinite(full_test_preds).all() and not np.isnan(full_test_preds).any(), "NaN/Inf in test preds!"
    print(f"  Verified zero NaNs/Infs across all {len(full_test_preds):,d} SLB 1 test rows.")

    val_res = eval_human_on_split(va_both, va_all, "val")
    test_res = eval_human_on_split(te_both, te_all, "test", boot=200)

    vh_both = val_res["species"]["human"]
    th_both = test_res["species"]["human"]
    hl_test = test_res["headline"]

    print(f"\n  arc_virtual_cell HUMAN VAL : {_fmt_metrics(vh_both)}")
    print(f"  arc_virtual_cell HUMAN TEST: {_fmt_metrics(th_both)}")
    print(f"  arc_virtual_cell HEADLINE  : {_fmt_metrics(hl_test)} (scer=0.500, spom=0.500 neutral)")

    zs_st_v, zs_st_t = zs_summary["state_se600m_raw_cos"]
    zs_stc_v, zs_stc_t = zs_summary["state_se600m_cent_cos"]
    zs_tf_t = zs_summary["transcriptformer_raw_cos"][1]
    zs_sg_t = zs_summary["scgpt_raw_cos"][1]

    notes = (
        "Zero-graph, zero-prior evaluation of Arc Virtual Cell FMs (State SE-600M 2048d + Stack Large 1600d; "
        "raw unit vectors + leak-free 64d SVDs, coverage-gated symmetric bilinear + Residual MLP 3-seed ensemble, "
        "fitness-matched & cosine-hard within-screen negatives, BCE + Huber(-epistasis)). "
        "Non-human species (scer, spom, etc.) set to neutral 0.5 since State SE-600M and Stack Large are human "
        "virtual-cell foundation models. "
        f"Human CV3 Test={th_both['auroc']:.4f} (MF={th_both['mf_auroc']:.4f}, NonPara={th_both['nonpara_auroc']:.4f}, "
        f"Lift@1%={th_both['lift_1pct']:.2f}x, rho={th_both['spearman']:.4f}); "
        f"Human CV3 Val={vh_both['auroc']:.4f} (MF={vh_both['mf_auroc']:.4f}, NonPara={vh_both['nonpara_auroc']:.4f}, "
        f"Lift@1%={vh_both['lift_1pct']:.2f}x, rho={vh_both['spearman']:.4f}). "
        f"Human CV3 Test ablations: State SE-600M MLP={th_state['auroc']:.4f} (MF={th_state['mf_auroc']:.4f}, "
        f"NonPara={th_state['nonpara_auroc']:.4f}, Lift@1%={th_state['lift_1pct']:.2f}x), "
        f"Stack Large MLP={th_stack['auroc']:.4f} (MF={th_stack['mf_auroc']:.4f}, NonPara={th_stack['nonpara_auroc']:.4f}, "
        f"Lift@1%={th_stack['lift_1pct']:.2f}x), "
        f"State SE-600M zero-shot raw/cent cos={zs_st_t['auroc']:.4f}/{zs_stc_t['auroc']:.4f} "
        f"(Val={zs_st_v['auroc']:.4f}/{zs_stc_v['auroc']:.4f}), "
        f"TranscriptFormer zero-shot cos={zs_tf_t['auroc']:.4f}, scGPT zero-shot cos={zs_sg_t['auroc']:.4f}."
    )

    out_path = save_result(
        "arc_virtual_cell",
        test_res,
        family="Virtual Cell FM (State+Stack)",
        year="2026",
        paper="Arc State SE-600M & Stack (bioRxiv 2025/2026)",
        notes=notes,
        track="cv3",
    )
    dt = time.perf_counter() - t0
    print(f"\nSaved -> {out_path} in {dt:.1f}s total.")


if __name__ == "__main__":
    run()
