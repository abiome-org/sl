"""Experiment switches and model sizes for Principia v2."""

from dataclasses import dataclass, replace
from typing import Literal, get_args

CoreType = Literal[
    "mt_fe_gr_ortho",
    "mt_fe_gr_cons",
    "mt_fe_gr_unconstrained",
    "mz_koopman_jepa",
    "mz_liebig",
    "rg_ot_flow",
    "rg_learned_phi",
    "deq_vfe",
    "deq_learned_phi",
]
HoursReadout = Literal["hybrid", "jepa_only", "linear_top256"]
CORE_TYPES = get_args(CoreType)
HOURS_READOUTS = get_args(HoursReadout)


@dataclass(frozen=True, slots=True)
class PrincipiaV2Config:
    size: str = "xs"
    core_type: CoreType = "mt_fe_gr_ortho"
    hours_readout: HoursReadout = "hybrid"
    use_scfm: bool = True
    use_commutativity_loss: bool = True
    use_sigreg_u: bool = True
    # Opt-in: seed a third of Evo/Somatic tiles from split-0 co-essentiality/ERC
    # neighbors instead of the default half PLM, half uniform. Off keeps sampling
    # bit-identical to Wave 5B.1.
    pathway_tile_sampling: bool = False
    # Opt-in auxiliary loss on block-layout viability batches: rank the predictions of
    # genes within one cell.
    within_cell_ranking: bool = False
    # Opt-in physical-interactome sidecar: pure experimental PPI embeddings/statistics,
    # pan-species raw expression atlases, localization, abundance, and haploinsufficiency
    # modalities, plus the split-0 physical-binding seconds primitive (build-phys-sidecar).
    phys_sidecar: bool = False
    # Enable the seconds physical-binding primitive when phys_sidecar is loaded.
    use_seconds_loss: bool = True
    # Re-enable the rebuilt split-0 domain_rp modality that the base encoder skips.
    allow_domain_rp: bool = False
    # Opt-in full-data sidecar (build-full-sidecar): a superset of the phys sidecar that adds
    # every remaining leak-free pure-biology source (annotation, expression, phylogenetic,
    # and population features; extra Hours, double-perturbation, viability, monotherapy,
    # co-inactivation, and Dollo-loss cohorts; paralog/context/adjacency relations) and the
    # mutant-phenotype primitive. It requires phys_sidecar and allow_domain_rp.
    full_data: bool = False
    # Enable the mutant-phenotype primitive when the full-data sidecar is loaded.
    use_phenotype_loss: bool = True
    pheno_tiles: int = 4
    ppi_tiles: int = 4
    ppi_tile_pairs: int = 256
    ppi_focal_gamma: float = 2.0
    ppi_focal_alpha: float = 0.25
    # Share of evolutionary tile draws spent on sidecar (Dollo co-loss) clades when a
    # sidecar is loaded. The remaining draws keep the base clade distribution.
    evo_sidecar_share: float = 0.25
    d_model: int = 256
    n_slots: int = 24
    n_heads: int = 8
    k_train_min: int = 2
    # Depth 8 rollouts stay in-distribution at evaluation, where Wave 5B.1 leaders lost
    # 0.007-0.015 SL-Score between K=4 and K=8 with residual still 0.04-0.07 per step.
    k_train_max: int = 8
    k_grad: int = 4
    k_eval: int = 8
    modality_dropout: float = 0.35
    cross_clade_drop_prob: float = 0.50
    sigreg_projections: int = 24
    sigreg_weight: float = 0.05
    commutativity_weight: float = 0.1
    commutativity_pairs: int = 8
    core_reg_weight: float = 0.01
    sigma_denoise: float = 0.15
    denoise_weight: float = 0.1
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
    steps: int = 4000
    # Save an intermediate checkpoint every N micro-steps; 0 disables. The S/M scaling
    # runs evaluate each snapshot on val.
    checkpoint_every: int = 0
    max_operator_flops: int | None = None
    hours_batch_size: int = 128
    viab_batch_size: int = 512
    somatic_tiles: int = 4
    tile_genes: int = 64
    tile_pairs: int = 1024
    evo_tile_pairs: int = 512
    evo_branches: int = 8
    branch_omega_space: Literal["rate", "standardized_rate_proxy"] = "standardized_rate_proxy"
    eval_batch_size: int = 1024
    compile_model: bool = True
    amp_bf16: bool = True
    log_dir: str = "runs/principia-v2"
    exp_id: str = "EXP-001"
    parent_exp_id: str | None = None

    def __post_init__(self) -> None:
        if self.core_type not in CORE_TYPES or self.hours_readout not in HOURS_READOUTS:
            raise ValueError("Unknown core or Hours readout")
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError("Unknown optimizer")
        if self.branch_omega_space not in ("rate", "standardized_rate_proxy"):
            raise ValueError("Unknown branch omega target scale")
        if min(self.d_model, self.n_heads, self.n_slots) < 1 or self.d_model % self.n_heads:
            raise ValueError("Positive model dimensions and d_model divisible by n_heads are required")
        if not 0 <= self.k_train_min <= self.k_train_max or min(self.k_grad, self.k_eval) < 1:
            raise ValueError("Invalid rollout depth")
        if min(self.steps, self.hours_batch_size, self.viab_batch_size, self.somatic_tiles,
               self.tile_pairs, self.evo_tile_pairs, self.evo_branches, self.sigreg_projections, self.eval_batch_size,
               self.commutativity_pairs, self.top_readout, self.random_readout, self.ppi_tiles,
               self.ppi_tile_pairs, self.pheno_tiles) < 1 or self.tile_genes < 2:
            raise ValueError("Invalid experiment or batch size")
        if not all(0 <= p <= 1 for p in (self.modality_dropout, self.cross_clade_drop_prob, self.ema_decay,
                                         self.evo_sidecar_share, self.ppi_focal_alpha)) or self.ppi_focal_gamma < 0:
            raise ValueError("Dropout, EMA, focal-alpha, and sidecar-share values must lie between zero and one")
        if min(self.lr, self.muon_lr, self.grad_clip, self.sigma_denoise) <= 0:
            raise ValueError("Learning rates, gradient clip, and noise scale must be positive")
        if self.max_operator_flops is not None and self.max_operator_flops <= 0:
            raise ValueError("A FLOP budget must be positive")
        if self.full_data and not (self.phys_sidecar and self.allow_domain_rp):
            raise ValueError("full_data subsumes phys_sidecar and allow_domain_rp; enable both")
        if self.checkpoint_every < 0:
            raise ValueError("checkpoint_every must be nonnegative")
        if min(self.warmup_frac, self.decay_frac) < 0 or self.warmup_frac + self.decay_frac > 1:
            raise ValueError("WSD warmup and decay must fit within the training budget")
        if not self.exp_id or self.exp_id in (".", "..") or "/" in self.exp_id or "\\" in self.exp_id:
            raise ValueError("exp_id must be a single nonempty directory name")


CONFIGS = {
    "xs": PrincipiaV2Config(),
    "s": replace(PrincipiaV2Config(), size="s", d_model=384, n_slots=32),
    "m": replace(PrincipiaV2Config(), size="m", d_model=512, n_slots=32),
}
