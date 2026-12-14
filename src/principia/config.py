"""Model sizes and training configuration for Principia."""

from dataclasses import dataclass
from typing import Literal, get_args

HoursReadout = Literal["hybrid", "jepa_only", "linear_top256"]
DataTier = Literal["full", "ppi_pert", "genomics_expr"]
RandomInit = Literal["both", "core", "encoder"]
RANDOM_INITS = get_args(RandomInit)
HOURS_READOUTS = get_args(HoursReadout)
DATA_TIERS = get_args(DataTier)

DATA_TIER_GROUPS: dict[str, frozenset[str] | None] = {
    "genomics_expr": frozenset({"sequence", "plm", "dna", "struct", "expr", "scfm"}),
    "ppi_pert": frozenset({"sequence", "plm", "dna", "struct", "expr", "scfm", "ppi", "loc", "abundance"}),
    "full": None,
}
DATA_TIER_OBJECTIVES: dict[str, frozenset[str] | None] = {
    "genomics_expr": frozenset({"viability"}),
    "ppi_pert": frozenset({"viability", "hours", "seconds"}),
    "full": None,
}


@dataclass(frozen=True, slots=True)
class PrincipiaConfig:
    size: str = "xs"
    hours_readout: HoursReadout = "hybrid"
    data_tier: DataTier = "full"
    data_fraction: float = 1.0
    data_fraction_seed: int = 0
    exclude_species: tuple[str, ...] = ()
    use_scfm: bool = True
    use_commutativity_loss: bool = True
    use_sigreg_u: bool = True
    pathway_tile_sampling: bool = True
    within_cell_ranking: bool = False
    phys_sidecar: bool = False
    use_seconds_loss: bool = True
    allow_domain_rp: bool = False
    full_data: bool = False
    use_phenotype_loss: bool = True
    use_evolutionary_loss: bool = True
    pheno_tiles: int = 4
    ppi_tiles: int = 4
    ppi_tile_pairs: int = 256
    ppi_focal_gamma: float = 2.0
    ppi_focal_alpha: float = 0.25
    evo_sidecar_share: float = 0.25
    # Compact bottleneck encoder dimensions (decoupled from d_model so scaling adds
    # capacity to the recurrent core rather than input projections).
    enc_dim: int = 64
    n_pool_heads: int = 4
    n_pool_queries: int = 12
    branch_rank: int = 16
    # Recurrent core dimensions.
    d_model: int = 320
    n_slots: int = 24
    n_heads: int = 8
    core_layers: int = 4
    ff_mult: int = 3
    grad_checkpoint: bool = True
    k_train_min: int = 4
    k_train_max: int = 8
    k_grad: int = 8
    k_eval: int = 8
    rollout_slots: int | None = None
    modality_dropout: float = 0.35
    cross_clade_drop_prob: float = 0.50
    sigreg_projections: int = 24
    sigreg_weight: float = 0.05
    commutativity_weight: float = 0.1
    commutativity_pairs: int = 8
    core_reg_weight: float = 0.01
    ema_decay: float = 0.996
    top_readout: int = 256
    random_readout: int = 256
    seed: int = 42
    lr: float = 3e-4
    muon_lr: float = 0.015
    optimizer: Literal["adamw", "muon"] = "adamw"
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    decay_frac: float = 0.2
    steps: int = 4800
    hours_batch_size: int = 128
    viab_batch_size: int = 512
    somatic_tiles: int = 4
    tile_genes: int = 64
    tile_pairs: int = 1024
    evo_tile_pairs: int = 512
    evo_branches: int = 8
    eval_batch_size: int = 1024
    pretrain_eval_draws: int = 16
    amp_bf16: bool = True
    log_dir: str = "runs/principia"
    exp_id: str = "principia"
    parent_exp_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.exclude_species, list):
            object.__setattr__(self, "exclude_species", tuple(self.exclude_species))
        if self.hours_readout not in HOURS_READOUTS:
            raise ValueError(f"Unknown hours_readout: {self.hours_readout!r}")
        if self.data_tier not in DATA_TIERS:
            raise ValueError(f"Unknown data_tier: {self.data_tier!r}")
        if not 0 < self.data_fraction <= 1 or self.data_fraction_seed < 0:
            raise ValueError("data_fraction must be in (0, 1] and data_fraction_seed must be nonnegative")
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError("Unknown optimizer")
        if min(self.d_model, self.n_heads, self.n_slots, self.core_layers, self.ff_mult) < 1 or self.d_model % self.n_heads:
            raise ValueError("Positive model dimensions and d_model divisible by n_heads are required")
        if min(self.enc_dim, self.n_pool_heads, self.n_pool_queries, self.branch_rank) < 1 or self.enc_dim % self.n_pool_heads:
            raise ValueError("Positive encoder bottleneck dimensions and enc_dim divisible by n_pool_heads are required")
        if not 1 <= self.k_train_min <= self.k_train_max or min(self.k_grad, self.k_eval) < 1:
            raise ValueError("Invalid rollout depth")
        if self.rollout_slots is not None and (self.rollout_slots < 1 or self.n_slots % self.rollout_slots):
            raise ValueError("Rollout slots must divide the number of cell slots")
        if min(self.steps, self.pretrain_eval_draws, self.hours_batch_size, self.viab_batch_size, self.somatic_tiles,
               self.tile_pairs, self.evo_tile_pairs, self.evo_branches, self.sigreg_projections, self.eval_batch_size,
               self.commutativity_pairs, self.top_readout, self.random_readout, self.ppi_tiles,
               self.ppi_tile_pairs, self.pheno_tiles) < 1 or self.tile_genes < 2:
            raise ValueError("Invalid batch or tile size")
        if not all(0 <= p <= 1 for p in (self.modality_dropout, self.cross_clade_drop_prob, self.ema_decay,
                                         self.evo_sidecar_share, self.ppi_focal_alpha)) or self.ppi_focal_gamma < 0:
            raise ValueError("Dropout, EMA, focal-alpha, and sidecar-share values must lie between zero and one")
        if min(self.lr, self.muon_lr, self.grad_clip) <= 0:
            raise ValueError("Learning rates and gradient clip must be positive")
        if self.full_data and not (self.phys_sidecar and self.allow_domain_rp):
            raise ValueError("full_data requires phys_sidecar and allow_domain_rp")
        if min(self.warmup_frac, self.decay_frac) < 0 or self.warmup_frac + self.decay_frac > 1:
            raise ValueError("Warmup and decay fractions must sum to at most one")
        if not self.exp_id or self.exp_id in (".", "..") or "/" in self.exp_id or "\\" in self.exp_id:
            raise ValueError("exp_id must be a single nonempty directory name")


CONFIGS = {
    "xs": PrincipiaConfig(
        size="xs", d_model=320, n_heads=8, n_slots=24, core_layers=4, ff_mult=3,
        grad_checkpoint=True, lr=3e-4, muon_lr=0.015,
    ),
    "s": PrincipiaConfig(
        size="s", d_model=512, n_heads=8, n_slots=24, core_layers=5, ff_mult=3,
        grad_checkpoint=True, lr=3e-4, muon_lr=0.015,
    ),
    "m": PrincipiaConfig(
        size="m", d_model=768, n_heads=12, n_slots=32, core_layers=6, ff_mult=3,
        grad_checkpoint=True, lr=2.5e-4, muon_lr=0.012, eval_batch_size=512,
    ),
}
