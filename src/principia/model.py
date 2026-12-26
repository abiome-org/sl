"""Principia: Clean, unified 4-layer Pre-RMSNorm Encoder-Only Bidirectional Transformer.

Architectural properties:
- Zero positional encoding + weight-tied `[GENE_A]` / `[GENE_B]` tokens => exact `A <-> B`
  permutation invariance while preserving directional `A -> B` and `B -> A` alignment.
- Typed `(value, is_observed)` feature projectors per semantic token family; completely `NULL`
  tokens are excluded from self-attention via `key_padding_mask` (`attn_mask`).
- Explicit `disable_dropout` control on `encode` and heads guarantees noise-free deterministic
  counterfactual differences `V(B | do(A), c*) - V(B | c*)` and within-lineage paired contrasts
  even during `model.train()` with full autograd.
- Pure neural Transformer end-to-end across all 3 nested regimes (`Principia-Evo`,
  `Principia-Base`, `Principia`) with zero linear priors or residual-crushing shortcuts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from principia.corpus import (
    BIOPHYS_DIMS,
    D_ASSEMBLY,
    D_BACKUP_STATIC,
    D_BACKUP_TOTAL,
    D_COMPLEX,
    D_CTX,
    D_EVO_MAX,
    D_GENE_CELL,
    D_GENE_DIR_EVO,
    D_GENE_DIR_PERT,
    D_GENE_STATIC,
    D_GENE_TOTAL,
    D_HETEROMER,
    D_OMEGA,
    D_PAGEL,
    D_PERT,
    D_PLM_GEOM,
    D_POCKET,
    D_RASCH,
    D_ROUTE,
    D_SWAP,
    EVO_KIND_OMEGA,
    EVO_KIND_RASCH,
    MAX_BACKUP_TOKENS,
    MAX_EVO_TOKENS,
    MAX_PERT_TOKENS,
    N_CELL_RAW,
    N_HET_THERMOS,
    N_PARA_THERMOS,
    N_PERT_ROLES,
    N_PERT_THERMOS,
    N_ROUTE_THERMOS,
    PERT_ROLE_CHEMGEN_PROFILE,
    PERT_ROLE_DIRECT_RECOIL,
    PERT_ROLE_VIAB_KD_CLIFF,
    PERT_ROLE_VIAB_KO_CLIFF,
    SPECIES_LIST,
)

# Per-species unlabeled standardization layout over all 7 pan-cell-line heads
N_SPECIES = len(SPECIES_LIST)  # 7
PAN_HEAD_NAMES: tuple[str, ...] = ("cliff", "coess", "recoil", "para", "evo", "route", "het")
N_PAN_HEADS = len(PAN_HEAD_NAMES)  # 7

# Canonical 9-channel pan-cell-line pure-neural mechanistic basis `z_9` (exact 0.000e+00 cell-line invariance!)
MECH_HEAD_NAMES: tuple[str, ...] = (
    "z_cliff_nat",
    "z_chem_nat",
    "z_coess_h_nat",
    "z_rec_nat",
    "z_para",
    "z_para_tail",
    "z_evo",
    "z_route",
    "z_het_nonpara",
)

# Zero-SL pan-cell-line `Principia-Base` pillar weights (normalized by active denominator!)
BASE_HEAD_WEIGHTS: tuple[float, ...] = (1.50, 1.00, 0.25, 0.20, 0.75, 0.40, 0.50, 0.50, 0.30)

MODEL_INPUT_KEYS: tuple[str, ...] = (
    "gene_a_val",
    "gene_a_obs",
    "gene_b_val",
    "gene_b_obs",
    "pocket_val",
    "pocket_obs",
    "pocket_valid",
    "swap_val",
    "swap_obs",
    "swap_valid",
    "heteromer_val",
    "heteromer_obs",
    "heteromer_valid",
    "assembly_val",
    "assembly_obs",
    "assembly_valid",
    "complex_val",
    "complex_obs",
    "complex_valid",
    "route_val",
    "route_obs",
    "route_valid",
    "plm_geom_val",
    "plm_geom_obs",
    "plm_geom_valid",
    "evo_val",
    "evo_obs",
    "evo_valid",
    "evo_kind",
    "evo_sid",
    "evo_ts",
    "backup_val",
    "backup_obs",
    "backup_valid",
    "pert_val",
    "pert_obs",
    "pert_valid",
    "pert_aid",
    "pert_role",
    "ctx_val",
    "ctx_obs",
    "ctx_valid",
    "ctx_lineage_id",
    "ctx_mech_id",
    "is_human_exact_ctx",
    "sp_id",
)


@dataclass
class PrincipiaConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ffn_mult: float = 8.0 / 3.0
    dropout: float = 0.10
    attn_dropout: float = 0.05
    n_evo_sources: int = 64
    n_evo_timescales: int = 6
    n_route_thermos: int = N_ROUTE_THERMOS
    n_het_thermos: int = N_HET_THERMOS
    n_para_thermos: int = N_PARA_THERMOS
    n_pert_assays: int = 32
    n_pert_roles: int = N_PERT_ROLES
    n_pert_thermos: int = N_PERT_THERMOS
    n_lineages: int = 128
    n_mechanisms: int = 4
    max_evo_tokens: int = MAX_EVO_TOKENS
    max_backup_tokens: int = MAX_BACKUP_TOKENS
    max_pert_tokens: int = MAX_PERT_TOKENS

    @property
    def d_ff(self) -> int:
        raw = int(round(self.d_model * self.ffn_mult))
        return max(64, ((raw + 63) // 64) * 64)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PrincipiaConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight


class TypedTokenProjector(nn.Module):
    """Maps `(normalized_value, is_observed)` feature vectors into `d_model` + learned token-type embedding."""

    def __init__(self, n_features: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_features = n_features
        self.dropout_p = float(dropout)
        self.fc1 = nn.Linear(2 * n_features, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.norm = RMSNorm(d_model)
        self.type_emb = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(
        self, val: torch.Tensor, obs: torch.Tensor, *, disable_dropout: bool = False
    ) -> torch.Tensor:
        obs_f = obs.to(val.dtype)
        clean_val = val * obs_f
        x = torch.cat([clean_val, obs_f], dim=-1)
        h1 = F.silu(self.fc1(x))
        h1 = F.dropout(h1, p=self.dropout_p, training=self.training and not disable_dropout)
        h = self.fc2(h1)
        return self.norm(h) + self.type_emb


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.dropout_p = float(dropout)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, *, disable_dropout: bool = False) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        out = self.w_down(F.silu(gate) * up)
        return F.dropout(out, p=self.dropout_p, training=self.training and not disable_dropout)


class BidirectionalBlock(nn.Module):
    """Pre-RMSNorm bidirectional self-attention (QK-RMSNorm, no positional encoding) + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        attn_dropout: float,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = float(dropout)
        self.attn_dropout = float(attn_dropout)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, keep_mask: torch.Tensor, *, disable_dropout: bool = False
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        use_drop = self.training and not disable_dropout
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = keep_mask[:, None, None, :]
        dp = self.attn_dropout if use_drop else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        x = x + F.dropout(self.o_proj(attn_out), p=self.dropout_p, training=use_drop)
        x = x + self.ffn(self.norm2(x), disable_dropout=disable_dropout)
        return x * keep_mask.unsqueeze(-1).to(x.dtype)


class PrincipiaModel(nn.Module):
    """Unified Principia encoder-only Transformer for `Principia-Evo`, `Principia-Base`, and `Principia`."""

    def __init__(self, cfg: PrincipiaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. [CLS] readout token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # 2. Weight-tied, position-free [GENE_A] / [GENE_B] projector
        self.gene_proj = TypedTokenProjector(D_GENE_TOTAL, d, dropout=cfg.dropout * 0.5)

        # 3. Seven Calyx biophysical / pathway / PLM-geometry pair token projectors
        self.pocket_proj = TypedTokenProjector(D_POCKET, d, dropout=cfg.dropout * 0.5)
        self.swap_proj = TypedTokenProjector(D_SWAP, d, dropout=cfg.dropout * 0.5)
        self.heteromer_proj = TypedTokenProjector(D_HETEROMER, d, dropout=cfg.dropout * 0.5)
        self.assembly_proj = TypedTokenProjector(D_ASSEMBLY, d, dropout=cfg.dropout * 0.5)
        self.complex_proj = TypedTokenProjector(D_COMPLEX, d, dropout=cfg.dropout * 0.5)
        self.route_proj = TypedTokenProjector(D_ROUTE, d, dropout=cfg.dropout * 0.5)
        self.plm_geom_proj = TypedTokenProjector(D_PLM_GEOM, d, dropout=cfg.dropout * 0.5)

        # 4. Variable-length per-clade / per-cohort [EVO_1..M] projectors & metadata embeddings
        self.pagel_proj = TypedTokenProjector(D_PAGEL, d, dropout=cfg.dropout * 0.5)
        self.omega_proj = TypedTokenProjector(D_OMEGA, d, dropout=cfg.dropout * 0.5)
        self.rasch_proj = TypedTokenProjector(D_RASCH, d, dropout=cfg.dropout * 0.5)
        self.evo_source_emb = nn.Embedding(cfg.n_evo_sources, d)
        self.evo_timescale_emb = nn.Embedding(cfg.n_evo_timescales, d)

        # 5. Dynamic [BACKUP_1..K] projector
        self.backup_proj = TypedTokenProjector(D_BACKUP_TOTAL, d, dropout=cfg.dropout * 0.5)

        # 6. Per-assay [PERT_1..P] projector + assay & shared cross-species role embeddings
        self.pert_proj = TypedTokenProjector(D_PERT, d, dropout=cfg.dropout * 0.5)
        self.pert_assay_emb = nn.Embedding(cfg.n_pert_assays, d)
        self.pert_role_emb = nn.Embedding(cfg.n_pert_roles, d)

        # 7. Target context & mechanism [CTX_MECH] projector & embeddings
        self.ctx_proj = TypedTokenProjector(D_CTX, d, dropout=cfg.dropout * 0.5)
        self.lineage_emb = nn.Embedding(cfg.n_lineages, d)
        self.mech_emb = nn.Embedding(cfg.n_mechanisms, d)

        # Encoder-only bidirectional Transformer stack (NO positional encoding!)
        self.blocks = nn.ModuleList(
            [
                BidirectionalBlock(
                    d_model=d,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                    attn_dropout=cfg.attn_dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        # ---- Pure-Neural 8-Head Mechanistic Bottleneck (ZERO linear bypasses!) ----

        # Stage 1 (`Principia-Evo`, 0 pert, 0 SL): 4 disentangled unsupervised heads off `h_cls`
        # 1. Evolutionary co-conservation (`eta_evo`: 17 Pagel + 3 Omega + clean Trans somatic Rasch)
        self.eta_evo_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.evo_alpha = nn.Parameter(torch.zeros(cfg.n_evo_sources))
        self.evo_bias = nn.Parameter(torch.zeros(cfg.n_evo_sources))
        self.evo_log_sigma = nn.Parameter(torch.zeros(cfg.n_evo_sources))

        # 2. Kirchhoff route mechanics & interactome parallel sockets (`eta_route`: 3 thermometers)
        self.eta_route_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.route_alpha = nn.Parameter(torch.zeros(cfg.n_route_thermos))
        self.route_bias = nn.Parameter(torch.zeros(cfg.n_route_thermos))
        self.route_log_sigma = nn.Parameter(torch.zeros(cfg.n_route_thermos))

        # 3. 3D obligate heteromer & co-complex buffering coupling (`eta_het`: 4 thermometers, - for buffering)
        self.eta_het_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.het_alpha = nn.Parameter(torch.zeros(cfg.n_het_thermos))
        self.het_bias = nn.Parameter(torch.zeros(cfg.n_het_thermos))
        self.het_log_sigma = nn.Parameter(torch.zeros(cfg.n_het_thermos))

        # 4. Cross-modal structural backup redundancy (`eta_para`: 5 thermometers incl. hom_iso)
        self.eta_para_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.para_alpha = nn.Parameter(torch.zeros(cfg.n_para_thermos))
        self.para_bias = nn.Parameter(torch.zeros(cfg.n_para_thermos))
        self.para_log_sigma = nn.Parameter(torch.zeros(cfg.n_para_thermos))

        # Stage 2 (`Principia-Base`, 0 SL): 3 pan-cell-line perturbation heads + cis-residualized viability/recoil
        # 5. Signed directional viability cliffs (`eta_cliff`: tids 0..9)
        self.eta_cliff_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        # 6. Cross-platform GLS co-essentiality & profile coupling (`eta_coess`: tids 10..19)
        self.eta_coess_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        # 7. Direct asymmetric single-KO compensatory recoil (`eta_recoil`: tids 20..23)
        self.eta_recoil_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.pert_alpha = nn.Parameter(torch.zeros(cfg.n_pert_thermos))
        self.pert_bias = nn.Parameter(torch.zeros(cfg.n_pert_thermos))
        self.pert_log_sigma = nn.Parameter(torch.zeros(cfg.n_pert_thermos))

        # Auxiliary masked-token reconstruction heads (used during Principia-Evo pretraining)
        self.evo_recon_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, D_EVO_MAX))
        self.bio_fam_emb = nn.Embedding(len(BIOPHYS_DIMS), d)
        self.bio_recon_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, max(BIOPHYS_DIMS)))

        # 8. Within-lineage single-gene viability & directed recoil heads (Stage-2 observed pretraining)
        self.viab_fc1 = nn.Linear(3 * d, d // 2)
        self.viab_fc2 = nn.Linear(d // 2, 1)
        self.recoil_fc1 = nn.Linear(3 * d, d // 2)
        self.recoil_fc2 = nn.Linear(d // 2, 1)
        self._head_dropout_p = float(cfg.dropout * 0.5)

        # Per-species + global fallback unlabeled standardization buffers for all 7 pan-cell-line heads
        self.register_buffer("pan_global_mean", torch.zeros(N_PAN_HEADS, dtype=torch.float32))
        self.register_buffer("pan_global_std", torch.ones(N_PAN_HEADS, dtype=torch.float32))
        self.register_buffer("pan_sp_mean", torch.zeros((N_SPECIES, N_PAN_HEADS), dtype=torch.float32))
        self.register_buffer("pan_sp_std", torch.ones((N_SPECIES, N_PAN_HEADS), dtype=torch.float32))
        self.register_buffer("pan_sp_valid", torch.zeros(N_SPECIES, dtype=torch.bool))
        self.register_buffer("er_mean", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("er_std", torch.tensor(0.25, dtype=torch.float32))
        self.register_buffer("mn_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("mn_std", torch.tensor(1.5, dtype=torch.float32))
        self.register_buffer("evo_calibrated", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("base_calibrated", torch.tensor(False, dtype=torch.bool))

        # Stage 3 (`Principia` Full): 9-channel pan readout (over unfrozen top Transformer block + 7 eta_*_head)
        # + positive scalar context-gain calibration (`meta_ctx_log_scale`) over zero-SL stoichiometric `s_ctx_base`.
        self.meta_lat_w = nn.Parameter(torch.tensor(BASE_HEAD_WEIGHTS, dtype=torch.float32))
        self.meta_log_temp = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.meta_ctx_log_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.tau_buf_raw = nn.Parameter(torch.tensor(-0.75, dtype=torch.float32))
        self.tau_gap_raw = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))

        # TWFE weight-tied single-gene nuisance MLP (8 slots: [evo, route, het, para, cliff, coess, recoil, sl_ord]):
        # absorbs additive single-gene marginal shortcuts ONLY during training; discarded completely at inference!
        self.gene_nuisance_dim = D_GENE_STATIC + N_CELL_RAW  # 39
        self.gene_nuisance_head = nn.Sequential(
            nn.Linear(2 * self.gene_nuisance_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 8),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight, gain=0.8)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        self.reset_stage3_adapter_to_base()

    def reset_stage3_adapter_to_base(self) -> None:
        """Init Stage-3 readout so Step 0 matches `Principia-Base` bit-for-bit (`ctx_scale` = 1.0)."""
        with torch.no_grad():
            self.meta_lat_w.copy_(torch.tensor(BASE_HEAD_WEIGHTS, dtype=torch.float32, device=self.meta_lat_w.device))
            self.meta_log_temp.zero_()
            self.meta_ctx_log_scale.zero_()

    def copy_evo_to_pert_heads(self) -> None:
        """Initialize the 3 Stage-2 perturbation heads from `eta_evo_head` at the start of `Principia-Base`."""
        sd = self.eta_evo_head.state_dict()
        self.eta_cliff_head.load_state_dict(sd)
        self.eta_coess_head.load_state_dict(sd)
        self.eta_recoil_head.load_state_dict(sd)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def ordered_thresholds(self) -> tuple[torch.Tensor, torch.Tensor]:
        tau_buf = self.tau_buf_raw
        tau_sl = tau_buf + F.softplus(self.tau_gap_raw) + 0.10
        return tau_buf, tau_sl

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        *,
        disable_dropout: bool = False,
        pert_assay_drop_p: float = 0.0,
        zero_lineage_emb: bool = False,
        zero_mech_emb: bool = False,
        mask_live_cell: bool = False,
        mask_pert: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode typed token sequence through the 4-layer bidirectional Transformer.

        When `mask_live_cell=True`, all live cell-state channels on `[GENE_A/B]` and `[BACKUP_1..6]`
        are zeroed/masked and `[CTX_MECH]` is omitted from self-attention, guaranteeing exact
        `0.000e+00` invariance of pan-pair representations (`eta_evo`, `eta_para`, `eta_base`) to
        live cell-line noise. When `mask_pert=True`, all `[PERT_1..P]` tokens and directed perturbation
        channels on `[GENE_A/B]` are likewise omitted.
        """
        gene_a_val = batch["gene_a_val"]
        gene_a_obs = batch["gene_a_obs"]
        gene_b_val = batch["gene_b_val"]
        gene_b_obs = batch["gene_b_obs"]
        backup_val = batch["backup_val"]
        backup_obs = batch["backup_obs"]
        bsz = gene_a_val.shape[0]
        device = gene_a_val.device
        dtype = gene_a_val.dtype
        dd = disable_dropout

        if mask_live_cell or mask_pert:
            gene_a_val = gene_a_val.clone()
            gene_a_obs = gene_a_obs.clone()
            gene_b_val = gene_b_val.clone()
            gene_b_obs = gene_b_obs.clone()

        if mask_live_cell:
            cell_off = D_GENE_STATIC + D_GENE_DIR_EVO
            cell_end = cell_off + D_GENE_CELL
            gene_a_val[:, cell_off:cell_end] = 0.0
            gene_a_obs[:, cell_off:cell_end] = False
            gene_b_val[:, cell_off:cell_end] = 0.0
            gene_b_obs[:, cell_off:cell_end] = False
            backup_val = backup_val.clone()
            backup_obs = backup_obs.clone()
            backup_val[..., D_BACKUP_STATIC:] = 0.0
            backup_obs[..., D_BACKUP_STATIC:] = False

        if mask_pert:
            pert_off = D_GENE_STATIC + D_GENE_DIR_EVO + D_GENE_CELL
            pert_end = pert_off + D_GENE_DIR_PERT
            gene_a_val[:, pert_off:pert_end] = 0.0
            gene_a_obs[:, pert_off:pert_end] = False
            gene_b_val[:, pert_off:pert_end] = 0.0
            gene_b_obs[:, pert_off:pert_end] = False

        # 1. [CLS]
        tok_cls = self.cls_token.expand(bsz, 1, -1).to(dtype)
        mask_cls = torch.ones((bsz, 1), device=device, dtype=torch.bool)

        # 2. [GENE_A], [GENE_B] (weight-tied, zero positional encoding!)
        tok_ga = self.gene_proj(gene_a_val, gene_a_obs, disable_dropout=dd).unsqueeze(1)
        tok_gb = self.gene_proj(gene_b_val, gene_b_obs, disable_dropout=dd).unsqueeze(1)
        mask_genes = torch.ones((bsz, 2), device=device, dtype=torch.bool)

        # 3. Seven Calyx biophysical / pathway / PLM-geometry pair tokens (masked out completely when NULL)
        tok_pk = self.pocket_proj(batch["pocket_val"], batch["pocket_obs"], disable_dropout=dd).unsqueeze(1)
        tok_sw = self.swap_proj(batch["swap_val"], batch["swap_obs"], disable_dropout=dd).unsqueeze(1)
        tok_ht = self.heteromer_proj(batch["heteromer_val"], batch["heteromer_obs"], disable_dropout=dd).unsqueeze(1)
        tok_as = self.assembly_proj(batch["assembly_val"], batch["assembly_obs"], disable_dropout=dd).unsqueeze(1)
        tok_cx = self.complex_proj(batch["complex_val"], batch["complex_obs"], disable_dropout=dd).unsqueeze(1)
        tok_rt = self.route_proj(batch["route_val"], batch["route_obs"], disable_dropout=dd).unsqueeze(1)
        tok_pl = self.plm_geom_proj(batch["plm_geom_val"], batch["plm_geom_obs"], disable_dropout=dd).unsqueeze(1)
        tok_bio = torch.cat([tok_pk, tok_sw, tok_ht, tok_as, tok_cx, tok_rt, tok_pl], dim=1)
        mask_bio = torch.stack(
            [
                batch["pocket_valid"],
                batch["swap_valid"],
                batch["heteromer_valid"],
                batch["assembly_valid"],
                batch["complex_valid"],
                batch["route_valid"],
                batch["plm_geom_valid"],
            ],
            dim=1,
        )

        # 4. Variable-length per-clade / per-cohort [EVO_1..M] tokens
        evo_val = batch["evo_val"]
        evo_obs = batch["evo_obs"]
        evo_kind = batch["evo_kind"]
        evo_sid = batch["evo_sid"].clamp(0, self.cfg.n_evo_sources - 1)
        evo_ts = batch["evo_ts"].clamp(0, self.cfg.n_evo_timescales - 1)
        mask_evo = batch["evo_valid"]

        h_pg = self.pagel_proj(evo_val[..., :D_PAGEL], evo_obs[..., :D_PAGEL], disable_dropout=dd)
        h_om = self.omega_proj(evo_val[..., :D_OMEGA], evo_obs[..., :D_OMEGA], disable_dropout=dd)
        h_ra = self.rasch_proj(evo_val[..., :D_RASCH], evo_obs[..., :D_RASCH], disable_dropout=dd)
        is_om = (evo_kind == EVO_KIND_OMEGA).unsqueeze(-1)
        is_ra = (evo_kind == EVO_KIND_RASCH).unsqueeze(-1)
        tok_evo = torch.where(is_ra, h_ra, torch.where(is_om, h_om, h_pg))
        tok_evo = tok_evo + self.evo_source_emb(evo_sid) + self.evo_timescale_emb(evo_ts)
        tok_evo = tok_evo * mask_evo.unsqueeze(-1).to(tok_evo.dtype)

        # 5. Dynamic [BACKUP_1..K] tokens
        mask_bk = batch["backup_valid"]
        tok_bk = self.backup_proj(backup_val, backup_obs, disable_dropout=dd)
        tok_bk = tok_bk * mask_bk.unsqueeze(-1).to(tok_bk.dtype)

        # 6. Per-assay [PERT_1..P] tokens with shared cross-species role embedding + assay-emb dropout
        if mask_pert:
            mask_pt = torch.zeros_like(batch["pert_valid"])
            tok_pt = tok_cls.new_zeros((bsz, mask_pt.shape[1], self.cfg.d_model))
        else:
            mask_pt = batch["pert_valid"]
            pert_aid = batch["pert_aid"].clamp(0, self.cfg.n_pert_assays - 1)
            pert_role = batch["pert_role"].clamp(0, self.cfg.n_pert_roles - 1)
            a_emb = self.pert_assay_emb(pert_aid)
            if self.training and (not dd) and pert_assay_drop_p > 0.0:
                keep_a = (torch.rand(pert_aid.shape, device=device) >= pert_assay_drop_p).to(a_emb.dtype).unsqueeze(-1)
                a_emb = a_emb * keep_a
            r_emb = self.pert_role_emb(pert_role)
            tok_pt = self.pert_proj(batch["pert_val"], batch["pert_obs"], disable_dropout=dd) + a_emb + r_emb
            tok_pt = tok_pt * mask_pt.unsqueeze(-1).to(tok_pt.dtype)

        # 7. Target context & mechanism [CTX_MECH] (omitted completely when mask_live_cell=True!)
        if mask_live_cell:
            mask_ctx = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            tok_ctx = tok_cls.new_zeros((bsz, 1, self.cfg.d_model))
        else:
            mask_ctx = batch["ctx_valid"].unsqueeze(1)
            tok_ctx_h = self.ctx_proj(batch["ctx_val"], batch["ctx_obs"], disable_dropout=dd)
            if not zero_lineage_emb:
                lin_id = batch["ctx_lineage_id"].clamp(0, self.cfg.n_lineages - 1)
                tok_ctx_h = tok_ctx_h + self.lineage_emb(lin_id)
            if not zero_mech_emb:
                mech_id = batch["ctx_mech_id"].clamp(0, self.cfg.n_mechanisms - 1)
                tok_ctx_h = tok_ctx_h + self.mech_emb(mech_id)
            tok_ctx = tok_ctx_h.unsqueeze(1) * mask_ctx.unsqueeze(-1).to(tok_ctx_h.dtype)

        # Assemble full sequence & zero masked tokens before attention
        x = torch.cat([tok_cls, tok_ga, tok_gb, tok_bio, tok_evo, tok_bk, tok_pt, tok_ctx], dim=1)
        keep_mask = torch.cat(
            [mask_cls, mask_genes, mask_bio, mask_evo, mask_bk, mask_pt, mask_ctx], dim=1
        )
        x = x * keep_mask.unsqueeze(-1).to(x.dtype)

        for blk in self.blocks:
            x = blk(x, keep_mask, disable_dropout=dd)
        x = self.final_norm(x) * keep_mask.unsqueeze(-1).to(x.dtype)

        return {
            "h_cls": x[:, 0, :],
            "h_a": x[:, 1, :],
            "h_b": x[:, 2, :],
            "h_ctx": x[:, -1, :],
            "h_seq": x,
            "keep_mask": keep_mask,
        }

    # ---- Head Readouts ----

    def predict_gene_nuisance(
        self, batch: dict[str, torch.Tensor], *, include_cell: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weight-tied single-gene TWFE nuisance terms `(m_a, m_b)` of shape `(B, 8)` for
        `[evo, route, het, para, cliff, coess, recoil, sl_ord]`.

        Reads strictly single-gene static + (optionally) raw cell channels with ZERO pairwise tokens.
        Used ONLY during training on unmatched losses; discarded completely at inference!
        """
        cell_off = D_GENE_STATIC + D_GENE_DIR_EVO

        def _one(g_val: torch.Tensor, g_obs: torch.Tensor) -> torch.Tensor:
            sv = g_val[:, :D_GENE_STATIC]
            so = g_obs[:, :D_GENE_STATIC]
            if include_cell:
                cv = g_val[:, cell_off : cell_off + N_CELL_RAW]
                co = g_obs[:, cell_off : cell_off + N_CELL_RAW]
            else:
                cv = g_val.new_zeros((g_val.shape[0], N_CELL_RAW))
                co = g_obs.new_zeros((g_obs.shape[0], N_CELL_RAW))
            v = torch.cat([sv, cv], dim=-1)
            o = torch.cat([so, co], dim=-1).to(v.dtype)
            return self.gene_nuisance_head(torch.cat([v * o, o], dim=-1))

        return _one(batch["gene_a_val"], batch["gene_a_obs"]), _one(batch["gene_b_val"], batch["gene_b_obs"])

    def predict_eta_evo(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_evo_head(h_cls).squeeze(-1)

    def predict_eta_route(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_route_head(h_cls).squeeze(-1)

    def predict_eta_het(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_het_head(h_cls).squeeze(-1)

    def predict_eta_para(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_para_head(h_cls).squeeze(-1)

    def predict_eta_cliff(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_cliff_head(h_cls).squeeze(-1)

    def predict_eta_coess(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_coess_head(h_cls).squeeze(-1)

    def predict_eta_recoil(self, h_cls: torch.Tensor) -> torch.Tensor:
        return self.eta_recoil_head(h_cls).squeeze(-1)

    def _standardize_pan_heads(self, raw_7: torch.Tensor, sp_id: torch.Tensor) -> torch.Tensor:
        """Per-species (with global fallback) unlabeled standardization over the 7 pan-cell-line heads."""
        sp_idx = sp_id.to(device=raw_7.device, dtype=torch.long).clamp(0, N_SPECIES - 1)
        use_sp = self.pan_sp_valid[sp_idx].unsqueeze(-1)
        mu = torch.where(use_sp, self.pan_sp_mean[sp_idx], self.pan_global_mean.unsqueeze(0))
        sd = torch.where(use_sp, self.pan_sp_std[sp_idx], self.pan_global_std.unsqueeze(0)).clamp_min(1e-3)
        return (raw_7.float() - mu) / sd

    @staticmethod
    def _pert_availability_flags(
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Smooth modality availability weights strictly from assembled tokens (native 1.0, ortholog 0.5, 0 species IDs)."""
        pv = batch["pert_valid"]
        pr = batch["pert_role"]
        is_nat = pv & (batch["pert_val"][..., 14] < 0.5)
        is_ort = pv & (batch["pert_val"][..., 14] >= 0.5)
        has_cliff_tok = (pr == PERT_ROLE_VIAB_KO_CLIFF) | (pr == PERT_ROLE_VIAB_KD_CLIFF)
        has_prof_tok = (pr == PERT_ROLE_CHEMGEN_PROFILE) | (pv & batch["pert_obs"][..., 1])
        has_rec_tok = (pr == PERT_ROLE_DIRECT_RECOIL) & batch["pert_obs"][..., 12:14].any(dim=-1)
        nat_cliff = (is_nat & has_cliff_tok).any(1)
        f_cliff = torch.where(nat_cliff, 1.0, torch.where((is_ort & has_cliff_tok).any(1), 0.5, 0.0))
        f_chem = torch.where(
            ~nat_cliff & (is_nat & has_prof_tok).any(1),
            1.0,
            torch.where(~nat_cliff & (is_ort & has_prof_tok).any(1), 0.5, 0.0),
        )
        f_coess_h = torch.where(nat_cliff, 1.0, 0.0)
        f_rec = torch.where(
            (is_nat & has_rec_tok).any(1),
            1.0,
            torch.where((is_ort & has_rec_tok).any(1), 0.5, 0.0),
        )
        return f_cliff, f_chem, f_coess_h, f_rec

    def predict_evo_score(self, h_cls: torch.Tensor, sp_id: torch.Tensor) -> dict[str, torch.Tensor]:
        """Unlabeled zero-SL `Principia-Evo` readout with per-species standardization (0 pert, 0 SL).

        `eta_het` is an auxiliary obligate-complex polarity head that enters `z_het_nonpara` in Stage 3;
        the `Principia-Evo` score combines `z_evo`, `z_route`, and `z_para` directly.
        """
        eta_evo = self.predict_eta_evo(h_cls)
        eta_route = self.predict_eta_route(h_cls)
        eta_het = self.predict_eta_het(h_cls)
        eta_para = self.predict_eta_para(h_cls)
        z0 = eta_evo.new_zeros(eta_evo.shape)
        raw_7 = torch.stack([z0, z0, z0, eta_para, eta_evo, eta_route, eta_het], dim=-1)
        z_pan = self._standardize_pan_heads(raw_7, sp_id)
        z_para, z_evo, z_route = z_pan[:, 3], z_pan[:, 4], z_pan[:, 5]
        s_evo = 0.35 * z_evo + 0.30 * z_route + 0.35 * z_para
        return {
            "s_evo": s_evo,
            "eta_evo": eta_evo,
            "eta_route": eta_route,
            "eta_het": eta_het,
            "eta_para": eta_para,
        }

    def predict_evo_clade(
        self, eta_evo: torch.Tensor, source_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sids = source_ids.clamp(0, self.cfg.n_evo_sources - 1)
        a_t = F.softplus(self.evo_alpha[sids]) + 1e-3
        b_t = self.evo_bias[sids]
        log_sig = self.evo_log_sigma[sids].clamp(-1.5, 2.0)
        sig = torch.exp(log_sig)
        return a_t * eta_evo + b_t, sig, log_sig

    def predict_route_thermo(
        self, eta_route: torch.Tensor, thermo_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tids = thermo_ids.clamp(0, self.cfg.n_route_thermos - 1)
        a_t = F.softplus(self.route_alpha[tids]) + 1e-3
        b_t = self.route_bias[tids]
        log_sig = self.route_log_sigma[tids].clamp(-1.5, 2.0)
        sig = torch.exp(log_sig)
        return a_t * eta_route + b_t, sig, log_sig

    def predict_het_thermo(
        self, eta_het: torch.Tensor, thermo_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tids = thermo_ids.clamp(0, self.cfg.n_het_thermos - 1)
        a_t = F.softplus(self.het_alpha[tids]) + 1e-3
        b_t = self.het_bias[tids]
        log_sig = self.het_log_sigma[tids].clamp(-1.5, 2.0)
        sig = torch.exp(log_sig)
        return a_t * eta_het + b_t, sig, log_sig

    def predict_para_thermo(
        self, eta_para: torch.Tensor, thermo_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Positive-scale cross-modal structural redundancy thermometer likelihood head (0 pert, 0 SL)."""
        tids = thermo_ids.clamp(0, self.cfg.n_para_thermos - 1)
        a_t = F.softplus(self.para_alpha[tids]) + 1e-3
        b_t = self.para_bias[tids]
        log_sig = self.para_log_sigma[tids].clamp(-1.5, 2.0)
        sig = torch.exp(log_sig)
        return a_t * eta_para + b_t, sig, log_sig

    def predict_pert_thermo(
        self, eta_val: torch.Tensor, thermo_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Positive-scale single-perturbation assay thermometer likelihood head (0 SL labels)."""
        tids = thermo_ids.clamp(0, self.cfg.n_pert_thermos - 1)
        a_t = F.softplus(self.pert_alpha[tids]) + 1e-3
        b_t = self.pert_bias[tids]
        log_sig = self.pert_log_sigma[tids].clamp(-1.5, 2.0)
        sig = torch.exp(log_sig)
        return a_t * eta_val + b_t, sig, log_sig

    def reconstruct_evo_vec(
        self,
        h_cls_sel: torch.Tensor,
        source_ids: torch.Tensor,
        timescale_ids: torch.Tensor,
    ) -> torch.Tensor:
        sids = source_ids.clamp(0, self.cfg.n_evo_sources - 1)
        tids = timescale_ids.clamp(0, self.cfg.n_evo_timescales - 1)
        q_emb = self.evo_source_emb(sids) + self.evo_timescale_emb(tids)
        return self.evo_recon_head(torch.cat([h_cls_sel, q_emb], dim=-1))

    def reconstruct_biophys_vec(
        self, h_cls_sel: torch.Tensor, fam_ids: torch.Tensor
    ) -> torch.Tensor:
        fids = fam_ids.clamp(0, len(BIOPHYS_DIMS) - 1)
        return self.bio_recon_head(torch.cat([h_cls_sel, self.bio_fam_emb(fids)], dim=-1))

    def predict_viability(
        self, enc: dict[str, torch.Tensor], *, disable_dropout: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weight-tied single-gene viability predictions `(V(A | c, m), V(B | c, m))` reading `[h_g, h_cls, h_ctx]`."""
        h_cls, h_a, h_b, h_ctx = enc["h_cls"], enc["h_a"], enc["h_b"], enc["h_ctx"]
        use_drop = self.training and not disable_dropout
        ha_h = F.dropout(
            F.silu(self.viab_fc1(torch.cat([h_a, h_cls, h_ctx], dim=-1))),
            p=self._head_dropout_p,
            training=use_drop,
        )
        hb_h = F.dropout(
            F.silu(self.viab_fc1(torch.cat([h_b, h_cls, h_ctx], dim=-1))),
            p=self._head_dropout_p,
            training=use_drop,
        )
        v_a = self.viab_fc2(ha_h).squeeze(-1)
        v_b = self.viab_fc2(hb_h).squeeze(-1)
        return v_a, v_b

    def predict_recoil(
        self, enc: dict[str, torch.Tensor], *, disable_dropout: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weight-tied directed single-KO recoil predictions `(X[dA -> B], X[dB -> A])`."""
        h_cls, h_a, h_b = enc["h_cls"], enc["h_a"], enc["h_b"]
        use_drop = self.training and not disable_dropout
        hab = F.dropout(
            F.silu(self.recoil_fc1(torch.cat([h_a, h_b, h_cls], dim=-1))), p=self._head_dropout_p, training=use_drop
        )
        hba = F.dropout(
            F.silu(self.recoil_fc1(torch.cat([h_b, h_a, h_cls], dim=-1))), p=self._head_dropout_p, training=use_drop
        )
        return self.recoil_fc2(hab).squeeze(-1), self.recoil_fc2(hba).squeeze(-1)

    def extract_base_latents(
        self,
        batch_obs: dict[str, torch.Tensor],
        *,
        disable_dropout: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Extract canonical 9-channel pan basis `z_9`, pan-invariant `s_pan_base`, and zero-SL `s_base`.

        Canonical 9-channel pan basis `z_9`:
          `[z_cliff_nat, z_chem_nat, z_coess_h_nat, z_rec_nat, z_para, z_para_tail, z_evo, z_route, z_het_nonpara]`
        Evolutionary/biophysical heads (`z_para`, `z_evo`, `z_route`, `z_het`) read `enc_evo` with
        `mask_live_cell=True, mask_pert=True, zero_lineage_emb=True` (exact `regime="evo"` training distribution);
        perturbation heads (`z_cliff`, `z_coess`, `z_recoil`) read `enc_pert` with `[PERT]` tokens visible
        (`regime="base"` training distribution). Both are standardized per-species via unlabeled train-only buffers.
        Live context modulation (`s_ctx_base`) is gated strictly to human exact-context rows and uses zero-SL
        stoichiometric expression ratio `ctx_val[:, 11]` (`er_raw = min(E_A, E_B)/(max(E_A, E_B)+1)`) and minimum
        expression z-score `ctx_val[:, 2]` (`mn_ez = min(E_A_z, E_B_z)`).
        """
        enc_evo = self.encode(
            batch_obs,
            disable_dropout=disable_dropout,
            zero_lineage_emb=True,
            mask_live_cell=True,
            mask_pert=True,
        )
        h_evo = enc_evo["h_cls"]
        eta_para = self.predict_eta_para(h_evo)
        eta_evo = self.predict_eta_evo(h_evo)
        eta_route = self.predict_eta_route(h_evo)
        eta_het = self.predict_eta_het(h_evo)

        if bool(batch_obs["pert_valid"].any().item()):
            enc_pert = self.encode(
                batch_obs,
                disable_dropout=disable_dropout,
                zero_lineage_emb=True,
                mask_live_cell=True,
                mask_pert=False,
            )
        else:
            enc_pert = enc_evo
        h_pert = enc_pert["h_cls"]
        eta_cliff = self.predict_eta_cliff(h_pert)
        eta_coess = self.predict_eta_coess(h_pert)
        eta_recoil = self.predict_eta_recoil(h_pert)

        raw_7 = torch.stack(
            [eta_cliff, eta_coess, eta_recoil, eta_para, eta_evo, eta_route, eta_het], dim=-1
        )
        z_pan = self._standardize_pan_heads(raw_7, batch_obs["sp_id"])
        z_cliff, z_coess, z_recoil, z_para, z_evo, z_route, z_het = z_pan.unbind(dim=-1)

        # High-redundancy paralog tail + non-paralog heteromer/co-complex polarity gate
        z_para_tail = 0.5 * F.softplus(2.0 * (z_para - 1.5))
        z_het_nonpara = z_het * (1.0 - torch.sigmoid(2.0 * (z_para - 1.5)))

        # Modality availability weights (native 1.0, ortholog-projected 0.5) extracted strictly from assembled tokens
        f_cliff, f_chem, f_coess_h, f_rec = self._pert_availability_flags(batch_obs)
        h_ctx_f = batch_obs["is_human_exact_ctx"].to(torch.float32)
        z_er_gated = (
            ((batch_obs["ctx_val"][:, 11].float() - self.er_mean) / self.er_std.clamp_min(1e-3))
            * batch_obs["ctx_obs"][:, 11].to(torch.float32)
            * h_ctx_f
        )
        z_mn_gated = (
            ((batch_obs["ctx_val"][:, 2].float() - self.mn_mean) / self.mn_std.clamp_min(1e-3))
            * batch_obs["ctx_obs"][:, 2].to(torch.float32)
            * h_ctx_f
        )

        z_9 = torch.stack(
            [
                z_cliff * f_cliff,
                z_coess * f_chem,
                z_coess * f_coess_h,
                z_recoil * f_rec,
                z_para,
                z_para_tail,
                z_evo,
                z_route,
                z_het_nonpara,
            ],
            dim=-1,
        )
        base_w = z_9.new_tensor(BASE_HEAD_WEIGHTS)
        active_flags = torch.stack(
            [
                f_cliff,
                f_chem,
                f_coess_h,
                f_rec,
                torch.ones_like(f_cliff),
                torch.ones_like(f_cliff),
                torch.ones_like(f_cliff),
                torch.ones_like(f_cliff),
                torch.ones_like(f_cliff),
            ],
            dim=-1,
        )
        base_den = (base_w * active_flags).sum(dim=-1).clamp_min(1e-4)
        s_pan_base = (z_9 * base_w).sum(dim=-1) / base_den
        s_ctx_base = 0.22 * torch.tanh(0.5 * (z_er_gated + 0.5 * z_mn_gated)) * h_ctx_f
        s_base = s_pan_base + s_ctx_base
        return {
            "s_base": s_base,
            "s_pan_base": s_pan_base,
            "s_ctx_base": s_ctx_base,
            "z_9": z_9,
            "base_den": base_den,
            "z_para": z_para,
            "z_er_gated": z_er_gated,
            "z_mn_gated": z_mn_gated,
            "eta_cliff": eta_cliff,
            "eta_coess": eta_coess,
            "eta_recoil": eta_recoil,
            "eta_para": eta_para,
            "eta_evo": eta_evo,
            "eta_route": eta_route,
            "eta_het": eta_het,
            "enc_evo": enc_evo,
            "enc_pert": enc_pert,
        }

    def predict_base_counterfactual(
        self,
        batch_obs: dict[str, torch.Tensor],
        *,
        disable_dropout: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Zero-SL `Principia-Base` readout (`s_pan_base + s_ctx_base`; stoichiometric context on exact human rows)."""
        return self.extract_base_latents(batch_obs, disable_dropout=disable_dropout)

    def predict_stage3_from_latents(
        self,
        z_9: torch.Tensor,
        base_den: torch.Tensor,
        z_para: torch.Tensor,
        ctx_val: torch.Tensor,
        ctx_obs: torch.Tensor,
        is_human_exact_ctx: torch.Tensor,
        *,
        s_ctx_base: torch.Tensor | None = None,
        disable_dropout: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Pan-invariant neural epistasis readout (`s_pan`) + calibrated live-context score (`temp * ctx_scale * s_ctx_base`).

        Exact Step-0 equivalence with `Principia-Base`: when `meta_lat_w == BASE_HEAD_WEIGHTS`,
        `meta_log_temp == 0.0`, and `meta_ctx_log_scale == 0.0`, `score == s_base` bit-for-bit.
        `s_pan` depends only on `z_9` (cell-line- and dose-masked), so exact cell-line and dose invariance holds.
        """
        del z_para, ctx_val, ctx_obs, disable_dropout
        # Non-negativity is enforced via projected gradient descent (`clamp_min_(0.0)`) after optimizer/EMA steps,
        # preserving exact non-zero gradients at the boundary `w_k == 0.0`.
        w = self.meta_lat_w.float()
        temp = torch.exp(self.meta_log_temp.float().clamp(-0.5, 0.5))
        s_pan = temp * ((z_9.float() * w).sum(dim=-1) / base_den.float().clamp_min(1e-4))

        h_ctx_f = is_human_exact_ctx.to(torch.float32)
        ctx_scale = torch.exp(self.meta_ctx_log_scale.float().clamp(-0.20, 0.35))
        s_ctx = (
            temp * ctx_scale * s_ctx_base.float() * h_ctx_f
            if s_ctx_base is not None
            else torch.zeros_like(s_pan)
        )

        score = s_pan + s_ctx
        tau_buf, tau_sl = self.ordered_thresholds()
        return {"score": score, "s_pan": s_pan, "s_ctx": s_ctx, "tau_buf": tau_buf, "tau_sl": tau_sl}

    def predict_full(
        self,
        batch_obs: dict[str, torch.Tensor],
        *,
        disable_dropout_sl: bool = False,
    ) -> dict[str, torch.Tensor]:
        """End-to-end `Principia` forward pass over pan-invariant neural epistasis + orthogonal context adapter."""
        lat = self.extract_base_latents(batch_obs, disable_dropout=True)
        sl = self.predict_stage3_from_latents(
            lat["z_9"],
            lat["base_den"],
            lat["z_para"],
            batch_obs["ctx_val"],
            batch_obs["ctx_obs"],
            batch_obs["is_human_exact_ctx"],
            s_ctx_base=lat["s_ctx_base"],
            disable_dropout=disable_dropout_sl,
        )
        return {
            "score": sl["score"],
            "s_pan": sl["s_pan"],
            "s_ctx": sl["s_ctx"],
            "s_base": lat["s_base"],
            "z_9": lat["z_9"],
            "eta_evo": lat["eta_evo"],
            "eta_para": lat["eta_para"],
            "tau_buf": sl["tau_buf"],
            "tau_sl": sl["tau_sl"],
        }
