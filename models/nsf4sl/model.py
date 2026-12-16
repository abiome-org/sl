"""NSF4SL (Wang et al., Bioinformatics 2022): Positive-Only BYOL Contrastive Architecture.

Ported from JieZheng-ShanghaiTech/NSF4SL to leak-free, full-dimension multi-modal biological
gene features (zero SynLethKG or SL edges in node representations):
  - Learned per-modality `Linear + LayerNorm` projections over full raw gene embeddings
    (ESM-C 6B 2560d, Harrier-0.6B 1024d, 1-hop physical PPI / safe STRING neighbor-smoothed
    universal embeddings, plus full-dim GO/Domain/PPI/STRING local views when not universal-only).
  - Strictly CV3-safe standardization fitted only on training-gene statistics.
  - Online encoder MLP (`512 -> 256 -> latent`), BYOL predictor MLP, EMA target encoder,
    feature-wise mean-replacement masking augmentation (`aug_ratio`), modality dropout,
    weighted symmetric cosine contrastive loss, and unit-hypersphere VICReg anti-collapse.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import ALL_SPECIES
from sl.features import load_gene_embeddings, load_pair_edges

BASE_EMBEDDING_VIEWS: tuple[str, ...] = (
    "esmc_6b",
    "harrier_0p6b",
    "go_svd",
    "domain_svd",
    "ppi_emb",
    "ppi_spec",
    "string_emb",
    "string_spec",
)

UNIVERSAL_MODALITIES: tuple[str, ...] = (
    "esmc_6b",
    "harrier_0p6b",
    "ppi_esmc",
    "str_esmc",
    "ppi_harrier",
    "str_harrier",
)

LOCAL_MODALITIES: tuple[str, ...] = (
    "go_svd",
    "domain_svd",
    "ppi_emb",
    "ppi_spec",
    "string_emb",
    "string_spec",
)

ALL_MODALITIES: tuple[str, ...] = UNIVERSAL_MODALITIES + LOCAL_MODALITIES

MODALITY_PROJ_DIMS: dict[str, int] = {
    "esmc_6b": 192,
    "harrier_0p6b": 192,
    "ppi_esmc": 128,
    "str_esmc": 128,
    "ppi_harrier": 128,
    "str_harrier": 128,
    "go_svd": 64,
    "domain_svd": 64,
    "ppi_emb": 96,
    "ppi_spec": 64,
    "string_emb": 96,
    "string_spec": 64,
}


@dataclass(frozen=True)
class NSF4SLConfig:
    latent_dim: int = 256
    hid1: int = 512
    hid2: int = 256
    dropout: float = 0.20
    aug_ratio: float = 0.15
    mod_drop: float = 0.10
    epochs: int = 60
    min_total_steps: int = 1200
    max_epochs: int = 120
    warmup_epochs: int = 5
    batch_size: int = 512
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 2e-2
    grad_clip: float = 2.0
    tau_base: float = 0.992
    tau_final: float = 0.999
    self_weight: float = 0.10
    vicreg_weight: float = 0.15
    vicreg_gamma: float = 0.85
    vicreg_cov_weight: float = 0.04
    eval_chunk_size: int = 4096


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 2 or arr.shape[1] == 0:
        n = arr.shape[0] if arr.ndim >= 1 else 0
        return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool)
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(arr, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _pad_cols(m: np.ndarray, dim: int) -> np.ndarray:
    if m.shape[1] == dim:
        return m
    out = np.zeros((m.shape[0], dim), dtype=np.float32)
    k = min(m.shape[1], dim)
    out[:, :k] = m[:, :k]
    return out


def _prepend_zero_row(mat: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reserve row 0 as an all-zero fallback entry for genes absent from feature tables."""
    z_mat = np.zeros((mat.shape[0] + 1, mat.shape[1]), dtype=np.float32)
    z_mat[1:] = mat
    z_pres = np.zeros(len(present) + 1, dtype=np.float32)
    z_pres[1:] = present.astype(np.float32)
    return z_mat, z_pres


def _sym_adj(n: int, g2i: dict[str, int], edges: dict[tuple[str, str], float]) -> sp_mat.csr_matrix:
    """Symmetric normalized adjacency D^{-1/2} A D^{-1/2} on clean non-SL biological graphs."""
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib and w > 0.0:
            fw = float(w)
            rows.extend((ia, ib))
            cols.extend((ib, ia))
            vals.extend((fw, fw))
    if not rows:
        return sp_mat.csr_matrix((n, n), dtype=np.float32)
    adj = sp_mat.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    return (sp_mat.diags(inv_sqrt) @ adj @ sp_mat.diags(inv_sqrt)).tocsr()


def _xavier_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


class NSF4SLStore:
    """Full-dimension multi-species gene feature store with clean 1-hop graph smoothing."""

    def __init__(self, species: Iterable[str] | None = None) -> None:
        target_species = tuple(ALL_SPECIES) if species is None else tuple(species)
        self.sp: dict[str, dict] = {}
        self.dims: dict[str, int] = {m: 1 for m in ALL_MODALITIES}

        for sp in target_species:
            genes, embs = load_gene_embeddings(sp, BASE_EMBEDDING_VIEWS)
            if not genes:
                continue
            n = len(genes)
            raw_g2i = {g: i for i, g in enumerate(genes)}

            base_mats: dict[str, np.ndarray] = {}
            base_pres: dict[str, np.ndarray] = {}
            for view in BASE_EMBEDDING_VIEWS:
                raw = embs.get(view, np.zeros((n, 1), dtype=np.float32))
                mat, has = _unit_rows(raw)
                base_mats[view] = mat
                base_pres[view] = has

            a_ppi = _sym_adj(n, raw_g2i, load_pair_edges(sp, "ppi"))
            a_str = _sym_adj(n, raw_g2i, load_pair_edges(sp, "string"))

            ppi_esmc, has_ppi_esmc = _unit_rows(a_ppi @ base_mats["esmc_6b"])
            str_esmc, has_str_esmc = _unit_rows(a_str @ base_mats["esmc_6b"])
            ppi_har, has_ppi_har = _unit_rows(a_ppi @ base_mats["harrier_0p6b"])
            str_har, has_str_har = _unit_rows(a_str @ base_mats["harrier_0p6b"])

            all_mats: dict[str, np.ndarray] = {
                **base_mats,
                "ppi_esmc": ppi_esmc,
                "str_esmc": str_esmc,
                "ppi_harrier": ppi_har,
                "str_harrier": str_har,
            }
            all_pres: dict[str, np.ndarray] = {
                **base_pres,
                "ppi_esmc": has_ppi_esmc,
                "str_esmc": has_str_esmc,
                "ppi_harrier": has_ppi_har,
                "str_harrier": has_str_har,
            }

            feats: dict[str, np.ndarray] = {}
            present: dict[str, np.ndarray] = {}
            for m in ALL_MODALITIES:
                f_mat, f_pres = _prepend_zero_row(all_mats[m], all_pres[m])
                feats[m] = f_mat
                present[m] = f_pres
                self.dims[m] = max(self.dims[m], f_mat.shape[1])

            self.sp[sp] = {
                "genes": genes,
                "g2i": {g: i + 1 for i, g in enumerate(genes)},
                "n": n + 1,
                "feats": feats,
                "present": present,
            }

        # Ensure uniform per-modality column width across all loaded species.
        for sd in self.sp.values():
            for m in ALL_MODALITIES:
                sd["feats"][m] = _pad_cols(sd["feats"][m], self.dims[m])

    @staticmethod
    def active_modalities(universal_only: bool) -> tuple[str, ...]:
        return UNIVERSAL_MODALITIES if universal_only else ALL_MODALITIES

    def fit_modality_stats(
        self,
        pos_df: pl.DataFrame,
        modalities: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit per-feature mean and inverse std strictly on training genes in `pos_df`."""
        nodes_by_sp: dict[str, np.ndarray] = {}
        for sp in sorted(pos_df["species"].unique().to_list()):
            if sp not in self.sp:
                continue
            g2i = self.sp[sp]["g2i"]
            sub = pos_df.filter(pl.col("species") == sp)
            genes = set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list())
            idx = np.array(sorted({g2i[g] for g in genes if g in g2i}), dtype=np.int32)
            if len(idx) > 0:
                nodes_by_sp[sp] = idx

        mean_parts: list[np.ndarray] = []
        inv_std_parts: list[np.ndarray] = []
        for m in modalities:
            dim = self.dims[m]
            chunks: list[np.ndarray] = []
            for sp, idx in nodes_by_sp.items():
                sd = self.sp[sp]
                pres = sd["present"][m][idx] > 0.5
                if pres.any():
                    chunks.append(sd["feats"][m][idx[pres]])
            if chunks:
                vals = np.vstack(chunks)
                if vals.shape[0] >= 2:
                    mu = vals.mean(axis=0, dtype=np.float64)
                    sd_v = vals.std(axis=0, dtype=np.float64)
                    # Map constant/dead coordinates to zero instead of amplifying numerical noise.
                    inv_sd = np.where(sd_v > 1e-5, 1.0 / np.maximum(sd_v, 1e-5), 0.0)
                    mean_parts.append(mu.astype(np.float32))
                    inv_std_parts.append(inv_sd.astype(np.float32))
                    continue
            mean_parts.append(np.zeros(dim, dtype=np.float32))
            inv_std_parts.append(np.ones(dim, dtype=np.float32))

        return np.concatenate(mean_parts), np.concatenate(inv_std_parts)

    def pack_species_genes(
        self,
        sp: str,
        indices: np.ndarray,
        modalities: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack raw full-dimension features and modality presence flags for `indices` in `sp`."""
        sd = self.sp[sp]
        x_raw = np.concatenate([sd["feats"][m][indices] for m in modalities], axis=1).astype(np.float32, copy=False)
        present = np.column_stack([sd["present"][m][indices] for m in modalities]).astype(np.float32, copy=False)
        return x_raw, present

    def build_positive_gene_bank(
        self,
        pos_df: pl.DataFrame,
        modalities: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pack all unique genes appearing in `pos_df` and map 100% of positive rows to bank indices."""
        total_dim = sum(self.dims[m] for m in modalities)
        n_mod = len(modalities)

        sp_list = pos_df["species"].to_list()
        ga_list = pos_df["gene_a"].to_list()
        gb_list = pos_df["gene_b"].to_list()

        # Bank row 0 is reserved for unknown/unfeatured genes so zero positive pairs are dropped.
        key_to_bank: dict[tuple[str, int], int] = {}
        bank_keys: list[tuple[str, int]] = []

        def _register(sp: str, gene: str) -> int:
            sd = self.sp.get(sp)
            if sd is None:
                return 0
            gi = sd["g2i"].get(gene, 0)
            if gi == 0:
                return 0
            key = (sp, gi)
            bi = key_to_bank.get(key)
            if bi is None:
                bi = len(bank_keys) + 1
                key_to_bank[key] = bi
                bank_keys.append(key)
            return bi

        n_rows = len(pos_df)
        pair_a = np.empty(n_rows, dtype=np.int64)
        pair_b = np.empty(n_rows, dtype=np.int64)
        for i, (sp, ga, gb) in enumerate(zip(sp_list, ga_list, gb_list)):
            pair_a[i] = _register(sp, ga)
            pair_b[i] = _register(sp, gb)

        bank_x = np.zeros((len(bank_keys) + 1, total_dim), dtype=np.float32)
        bank_present = np.zeros((len(bank_keys) + 1, n_mod), dtype=np.float32)

        by_sp: dict[str, tuple[list[int], list[int]]] = {}
        for bi_0, (sp, gi) in enumerate(bank_keys):
            dst_list, src_list = by_sp.setdefault(sp, ([], []))
            dst_list.append(bi_0 + 1)
            src_list.append(gi)

        for sp, (dst_list, src_list) in by_sp.items():
            x_sp, p_sp = self.pack_species_genes(sp, np.asarray(src_list, dtype=np.int32), modalities)
            dst = np.asarray(dst_list, dtype=np.int64)
            bank_x[dst] = x_sp
            bank_present[dst] = p_sp

        return bank_x, bank_present, pair_a, pair_b


class NSF4SLBranch(nn.Module):
    """Per-modality Linear + LayerNorm projections feeding the NSF4SL encoder MLP."""

    def __init__(
        self,
        modalities: tuple[str, ...],
        mod_dims: dict[str, int],
        *,
        latent_dim: int = 256,
        hid1: int = 512,
        hid2: int = 256,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.modalities = modalities
        self.mod_slices: list[tuple[int, int]] = []
        offset = 0
        projs: list[nn.Module] = []
        norms: list[nn.Module] = []
        proj_total = 0
        for m in modalities:
            d_in = mod_dims[m]
            d_out = MODALITY_PROJ_DIMS[m]
            self.mod_slices.append((offset, offset + d_in))
            offset += d_in
            projs.append(nn.Linear(d_in, d_out, bias=False))
            norms.append(nn.LayerNorm(d_out))
            proj_total += d_out

        self.mod_projs = nn.ModuleList(projs)
        self.mod_norms = nn.ModuleList(norms)
        fused_dim = proj_total + len(modalities)

        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, hid1),
            nn.LayerNorm(hid1),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hid1, hid2),
            nn.LayerNorm(hid2),
            nn.LeakyReLU(0.1),
            nn.Linear(hid2, latent_dim),
        )

    def forward(self, x_std: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for i, (s, e) in enumerate(self.mod_slices):
            has_i = present[:, i : i + 1]
            # Zero both input and output for absent modalities so missing views produce zero gradient.
            xm = x_std[:, s:e] * has_i
            hm = F.leaky_relu(self.mod_norms[i](self.mod_projs[i](xm)), 0.1) * has_i
            parts.append(hm)
        parts.append(present)
        return self.mlp(torch.cat(parts, dim=-1))


class NSF4SLNet(nn.Module):
    """Positive-only BYOL architecture matching Wang et al. (Bioinformatics 2022)."""

    def __init__(
        self,
        modalities: tuple[str, ...],
        mod_dims: dict[str, int],
        feat_mean: np.ndarray,
        feat_inv_std: np.ndarray,
        cfg: NSF4SLConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = cfg or NSF4SLConfig()
        self.modalities = modalities
        self.aug_ratio = cfg.aug_ratio
        self.mod_drop = cfg.mod_drop

        self.register_buffer("feat_mean", torch.from_numpy(np.asarray(feat_mean, dtype=np.float32)))
        self.register_buffer("feat_inv_std", torch.from_numpy(np.asarray(feat_inv_std, dtype=np.float32)))

        self.online_encoder = NSF4SLBranch(
            modalities,
            mod_dims,
            latent_dim=cfg.latent_dim,
            hid1=cfg.hid1,
            hid2=cfg.hid2,
            dropout=cfg.dropout,
        )
        self.predictor = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hid1),
            nn.LayerNorm(cfg.hid1),
            nn.LeakyReLU(0.1),
            nn.Linear(cfg.hid1, cfg.latent_dim),
        )

        self.online_encoder.apply(_xavier_init)
        self.predictor.apply(_xavier_init)

        self.target_encoder = copy.deepcopy(self.online_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

    def train(self, mode: bool = True) -> NSF4SLNet:
        super().train(mode)
        self.target_encoder.eval()
        return self

    def _standardize(self, x_raw: torch.Tensor) -> torch.Tensor:
        return ((x_raw - self.feat_mean) * self.feat_inv_std).clamp(-6.0, 6.0)

    def _augment(self, x_std: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Feature-wise mean replacement: in standardized space, training-gene column mean is 0.0.
        if self.aug_ratio > 0.0:
            keep_feat = (torch.rand_like(x_std) >= self.aug_ratio).to(x_std.dtype)
            x_aug = x_std * keep_feat
        else:
            x_aug = x_std

        present_aug = present
        if self.mod_drop > 0.0 and present.shape[1] > 1:
            keep_mod = (torch.rand_like(present) >= self.mod_drop).to(present.dtype)
            cand = present * keep_mod
            revert = (present.sum(dim=1, keepdim=True) > 0.5) & (cand.sum(dim=1, keepdim=True) < 0.5)
            present_aug = torch.where(revert, present, cand)

        return x_aug, present_aug

    def encode_online(self, x_raw: torch.Tensor, present: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        x_std = self._standardize(x_raw)
        if augment:
            x_std, present = self._augment(x_std, present)
        return self.online_encoder(x_std, present)

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return self.predictor(z)

    @torch.no_grad()
    def encode_target(self, x_raw: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        x_std = self._standardize(x_raw)
        return self.target_encoder(x_std, present)

    def forward(
        self,
        xa: torch.Tensor,
        ha: torch.Tensor,
        xb: torch.Tensor,
        hb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        za_aug = self.encode_online(xa, ha, augment=True)
        zb_aug = self.encode_online(xb, hb, augment=True)
        pa_aug = self.predict(za_aug)
        pb_aug = self.predict(zb_aug)
        with torch.no_grad():
            ta = self.encode_target(xa, ha)
            tb = self.encode_target(xb, hb)
        return za_aug, zb_aug, pa_aug, pb_aug, ta, tb

    @torch.no_grad()
    def update_ema(self, tau: float) -> None:
        for po, pt in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(tau).add_(po.data, alpha=1.0 - tau)

    @staticmethod
    def pair_scores(pa: torch.Tensor, ta: torch.Tensor, pb: torch.Tensor, tb: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((pa * tb).sum(dim=-1) + (pb * ta).sum(dim=-1))


def _vicreg_hypersphere(u_norm: torch.Tensor, *, gamma: float = 0.85, cov_weight: float = 0.04) -> torch.Tensor:
    """Variance + covariance anti-collapse penalty on L2-normalized embeddings scaled by sqrt(D)."""
    b, d = u_norm.shape
    if b < 8:
        return u_norm.new_zeros(())
    ui = u_norm * math.sqrt(float(d))
    uc = ui - ui.mean(dim=0, keepdim=True)
    std = torch.sqrt(uc.pow(2).mean(dim=0) + 1e-4)
    l_var = F.relu(gamma - std).mean()
    cov = (uc.T @ uc) / float(b - 1)
    l_cov = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / float(d)
    return l_var + cov_weight * l_cov


def nsf4sl_loss(
    za_aug: torch.Tensor,
    zb_aug: torch.Tensor,
    pa_aug: torch.Tensor,
    pb_aug: torch.Tensor,
    ta: torch.Tensor,
    tb: torch.Tensor,
    weights: torch.Tensor,
    *,
    self_weight: float = 0.10,
    vicreg_weight: float = 0.15,
    vicreg_gamma: float = 0.85,
    vicreg_cov_weight: float = 0.04,
) -> torch.Tensor:
    """Weighted symmetric positive-only BYOL cosine loss + encoder view stability + VICReg."""
    pa_n = F.normalize(pa_aug, dim=-1, eps=1e-8)
    pb_n = F.normalize(pb_aug, dim=-1, eps=1e-8)
    ta_n = F.normalize(ta, dim=-1, eps=1e-8)
    tb_n = F.normalize(tb, dim=-1, eps=1e-8)
    za_n = F.normalize(za_aug, dim=-1, eps=1e-8)
    zb_n = F.normalize(zb_aug, dim=-1, eps=1e-8)

    l_cross = (2.0 - 2.0 * (pa_n * tb_n).sum(dim=-1)) + (2.0 - 2.0 * (pb_n * ta_n).sum(dim=-1))
    l_self = (2.0 - 2.0 * (za_n * ta_n).sum(dim=-1)) + (2.0 - 2.0 * (zb_n * tb_n).sum(dim=-1))

    w_norm = weights / weights.sum().clamp_min(1e-8)
    loss_pair = (w_norm * (l_cross + self_weight * l_self)).sum()

    if vicreg_weight > 0.0:
        loss_reg = _vicreg_hypersphere(
            torch.cat([za_n, zb_n], dim=0),
            gamma=vicreg_gamma,
            cov_weight=vicreg_cov_weight,
        )
        return loss_pair + vicreg_weight * loss_reg
    return loss_pair
