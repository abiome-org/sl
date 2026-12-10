"""Tier 2 residual energy tilt fitted by direct ranking on the four SLB reward axes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cores import CoreOutput
from .eval import SLInputs, predict_pairs
from .objectives import WorldModel
from .train import seed_torch, write_json

if TYPE_CHECKING:
    from .corpus import PureBioStore

AXES = ("pathway", "polarity", "context", "paralog")


@dataclass(frozen=True, slots=True)
class RLConfig:
    steps: int = 80
    lr: float = 1e-3
    rank: int = 8
    screen_rows: int = 384
    context_pairs: int = 24
    temperature: float = 1.0
    anchor_weight: float = 0.15
    # Paralog episodes anti-transfer: their rank gradients moved train screens while
    # costing the val Paralog axis 0.023-0.049 at every anchor weight tried, so paralog
    # rows are pinned to the base scores by default instead of being ranked.
    paralog_anchor_weight: float = 8.0
    axes: tuple[str, ...] = ("pathway", "polarity", "context")
    head: str = "scalar_tilt"

    def __post_init__(self):
        if min(self.steps, self.rank, self.context_pairs) < 1 or self.screen_rows < 64:
            raise ValueError("Invalid Tier 2 rollout or episode size")
        if min(self.lr, self.temperature, self.anchor_weight) <= 0:
            raise ValueError("Tier 2 optimizer, margin temperature, and anchor weight must be positive")
        if self.paralog_anchor_weight < 1:
            raise ValueError("Paralog anchor rows cannot weigh less than the remaining rows")
        if not self.axes or any(a not in AXES for a in self.axes) or len(set(self.axes)) != len(self.axes):
            raise ValueError("Tier 2 axes must be a nonempty subset of the four SLB reward axes")
        if self.head not in HEADS:
            raise ValueError("Unknown Tier 2 head")


class ResidualTilt(nn.Module):
    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.latent = nn.Linear(d_model, rank, bias=False)
        self.operator = nn.Linear(d_model, rank, bias=False)
        self.context = nn.Linear(d_model, rank)
        self.energy = nn.Linear(rank, 1, bias=False)
        nn.init.zeros_(self.energy.weight)

    def forward(self, out: CoreOutput, u: Tensor, z0: Tensor) -> Tensor:
        z = out.Z_traj.mean(-2)
        features = self.latent(z) + self.operator(u)[None] + self.context(z0.mean(-2))[None]
        return self.energy(F.silu(features)).squeeze(-1).float()


class RolloutSymTilt(nn.Module):
    """Tier 2 head over the frozen world model's own rollout states, strictly pair-swap
    symmetric: every feature is built from commutative sums and products of the two
    single-perturbation trajectories, so exchanging the pair genes leaves the score
    bit-identical. Reads z0, Za, Zb, Zab trajectories plus the depth-wise reference
    epistasis; zero pair features, zero bio-prior bridge."""

    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.delta_sum = nn.Linear(d_model, rank, bias=False)
        self.delta_prod = nn.Linear(d_model, rank, bias=False)
        self.epistasis = nn.Linear(d_model, rank, bias=False)
        self.phi_scale = nn.Parameter(torch.zeros(()))
        self.energy = nn.Linear(3 * rank + 1, 1, bias=False)
        nn.init.zeros_(self.energy.weight)

    def forward(self, z0: Tensor, za: Tensor, zb: Tensor, zab: Tensor, d2_phi: Tensor,
                dphi_a: Tensor, dphi_b: Tensor) -> Tensor:
        # z0 (B, S, d); za, zb, zab (K, B, S, d); d2_phi, dphi_a, dphi_b (K, B).
        # The single-KO potentials arrive for the richer head; this published head
        # ignores them so its fitted scores stay exactly as they were.
        del dphi_a, dphi_b
        da, db = za - z0[None], zb - z0[None]
        pair_sum = zab - (za + zb - z0[None])
        features = (
            self.delta_sum(da + db).mean(dim=-2),
            self.delta_prod(da * db).mean(dim=-2),
            self.epistasis(pair_sum).mean(dim=-2),
        )
        joined = torch.cat((*features, (self.phi_scale * d2_phi)[..., None]), dim=-1)
        return self.energy(F.silu(joined)).squeeze(-1).float()


class RolloutRichTilt(nn.Module):
    """Richer rollout-state Tier 2 head: per-slot trajectory invariants (delta sum,
    absolute delta difference, delta product, epistasis) pooled by mean, max, and L2
    norm across slots; per-slot cosine between the two single trajectories; the six
    single/double-KO potential invariants; and the basal slot state, all at every
    rollout depth. Every feature is commutative in the pair genes, so swapping the
    pair leaves the score bit-identical. Reads only frozen world-model outputs:
    zero pair features, zero bio-prior bridge."""

    def __init__(self, d_model: int, rank: int = 64):
        super().__init__()
        self.slot_sum = nn.Linear(d_model, rank, bias=False)
        self.slot_diff = nn.Linear(d_model, rank, bias=False)
        self.slot_prod = nn.Linear(d_model, rank, bias=False)
        self.slot_epi = nn.Linear(d_model, rank, bias=False)
        self.basal = nn.Linear(d_model, rank)
        # 12 pooled slot projections + 3 pooled cosine stats + 6 potential invariants
        # + basal projection.
        in_dim = 12 * rank + 3 + 6 + rank
        self.mlp = nn.Sequential(nn.Linear(in_dim, rank), nn.LayerNorm(rank), nn.SiLU(), nn.Dropout(0.15))
        self.residual = nn.Sequential(nn.Linear(rank, rank), nn.LayerNorm(rank), nn.SiLU())
        self.energy = nn.Linear(rank, 1, bias=False)
        nn.init.zeros_(self.energy.weight)

    def forward(self, z0: Tensor, za: Tensor, zb: Tensor, zab: Tensor, d2_phi: Tensor,
                dphi_a: Tensor, dphi_b: Tensor) -> Tensor:
        # z0 (B, S, d); za, zb, zab (K, B, S, d); d2_phi, dphi_a, dphi_b (K, B)
        da, db = za - z0[None], zb - z0[None]
        feats: list[Tensor] = []
        for proj, v in ((self.slot_sum, da + db), (self.slot_diff, (da - db).abs()),
                        (self.slot_prod, da * db), (self.slot_epi, zab - (za + zb - z0[None]))):
            p = proj(v)  # (K, B, S, rank)
            feats.extend((p.mean(dim=-2), p.amax(dim=-2), p.norm(dim=-2)))
        cos = F.cosine_similarity(da, db, dim=-1)  # (K, B, S)
        feats.extend(x[..., None] for x in (cos.mean(dim=-1), cos.amax(dim=-1), cos.norm(dim=-1)))
        feats.extend(x[..., None] for x in (
            d2_phi, dphi_a + dphi_b, (dphi_a - dphi_b).abs(), dphi_a * dphi_b,
            dphi_a.minimum(dphi_b), dphi_a.maximum(dphi_b)))
        z0_mean = self.basal(z0.mean(dim=-2))[None].expand(zab.shape[0], -1, -1)
        feats.append(z0_mean)
        h = self.mlp(torch.cat([f.float() for f in feats], dim=-1))
        h = h + self.residual(h)
        return self.energy(F.silu(h)).squeeze(-1).float()


HEADS = {"scalar_tilt": ResidualTilt, "rollout_sym": RolloutSymTilt, "rollout_rich": RolloutRichTilt}


class RewardEpisodes:
    """Sample stratified train screens and preserve full context-switch groups."""

    def __init__(self, inputs: SLInputs, cfg: RLConfig, rng: np.random.Generator):
        self.inputs, self.cfg, self.rng = inputs, cfg, rng
        rows = inputs.df.with_row_index("rl_row")
        self.screens: list[list[np.ndarray]] = []
        gi = rows["gi_class"].to_numpy()
        para = rows["is_paralog"].to_numpy().astype(bool)
        for screen in rows.partition_by(["species", "source", "context"], maintain_order=True):
            idx = screen["rl_row"].to_numpy()
            if (gi[idx] == 1).sum() < 5 or (gi[idx] == 0).sum() < 20:
                continue
            self.screens.append([idx[(gi[idx] == label) & (para[idx] == p)]
                                 for p in (False, True) for label in (0, 1, -1)])
        context = rows.filter(pl.col("species") == "human").group_by(["source", "gene_a", "gene_b"]).agg(
            pl.col("context").n_unique().alias("n_contexts"),
            (pl.col("gi_class") == 1).any().alias("has_sl"),
            (pl.col("gi_class") == 0).any().alias("has_neutral"),
            pl.col("rl_row").sort().alias("members"),
        ).filter(pl.col("has_sl") & pl.col("has_neutral") & (pl.col("n_contexts") >= 4))
        self.context_groups = context.sort(["source", "gene_a", "gene_b"])["members"].to_list()
        if not self.screens:
            raise ValueError("No eligible SLB train screens for Tier 2")

    def sample(self) -> SLInputs:
        bins = self.screens[self.rng.integers(len(self.screens))]
        quota = self.cfg.screen_rows // len(bins)
        parts = [self.rng.choice(b, min(quota, len(b)), replace=False) for b in bins if len(b)]
        budget = self.cfg.screen_rows - sum(len(x) for x in parts)
        if budget:
            selected = np.concatenate(parts)
            remaining = np.setdiff1d(np.concatenate(bins), selected)
            parts.append(self.rng.choice(remaining, min(budget, len(remaining)), replace=False))
        if self.context_groups:
            ids = self.rng.choice(len(self.context_groups), min(len(self.context_groups), self.cfg.context_pairs), replace=False)
            parts.extend(np.asarray(self.context_groups[i], dtype=np.int64) for i in ids)
        return self.inputs.take(np.unique(np.concatenate(parts)))


def episode_axis_pairs(inputs: SLInputs) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Positive/negative row pairs per axis, mirroring the official screen structure:
    within-screen margins for Pathway, Polarity, and Paralog, and within-pair
    cross-context margins for Context switching."""
    from sl.eval import HUMAN_EXPR_MIN_THRESHOLD

    df = inputs.df.with_row_index("row")
    y = df["label"].to_numpy().astype(bool)
    gi = df["gi_class"].to_numpy()
    para = df["is_paralog"].to_numpy().astype(bool)
    pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {axis: [] for axis in AXES}
    for screen in df.partition_by(["species", "source", "context"], maintain_order=True):
        i = screen["row"].to_numpy().astype(np.int64)
        ex = (screen["expr_min"].to_numpy() if "expr_min" in screen.columns
              else np.full(len(i), np.nan))
        if screen["species"][0] == "human" and np.isfinite(ex).mean() > 0.5:
            ex_ok = np.isfinite(ex) & (ex >= HUMAN_EXPR_MIN_THRESHOLD)
        else:
            ex_ok = np.ones(len(i), dtype=bool)
        g, labels, paralogs = gi[i], y[i], para[i]
        binary = g >= 0
        masks = {"pathway": binary & ~paralogs & ex_ok,
                 "paralog": binary & paralogs & ex_ok,
                 "polarity": (g != 0) & ex_ok}
        for axis, mask in masks.items():
            if axis == "polarity":
                pos, neg = i[mask & (g == 1)], i[mask & (g == -1)]
            else:
                pos, neg = i[mask & labels], i[mask & ~labels]
            if len(pos) and len(neg):
                pairs[axis].append((pos, neg))
    for group in df.filter(pl.col("species") == "human").partition_by(
            ["source", "gene_a", "gene_b"], maintain_order=True):
        i = group["row"].to_numpy().astype(np.int64)
        if group["context"].n_unique() >= 2 and y[i].any() and not y[i].all():
            pairs["context"].append((i[y[i]], i[~y[i]]))
    return pairs


def episode_axis_scores(frame: pl.DataFrame, action: Tensor) -> dict[str, float | None]:
    """True four-axis SLB reward of one action on the episode frame."""
    from sl.eval import evaluate_df

    headline = evaluate_df(frame, action.detach().cpu().numpy(), split_name="train")["headline"]
    return {axis: (float(headline[axis]) if math.isfinite(headline[axis]) else None) for axis in AXES}


def ranking_loss(
    tilted: Tensor, ref: Tensor, axis_pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    temperature: float, row_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Softplus margins pulling positives above negatives at every rollout depth, with the
    recurrent-depth square weighting carried over from the trajectory policy objective.
    Each axis and each screen's pair set contribute equally, mirroring the official
    per-screen, study-weighted aggregation. The anchor keeps the tilt local; paralog rows
    can weigh more because their base ordering is the strongest and transfers best."""
    std = ref.std(dim=-1, keepdim=True).clamp_min(1e-6)
    depth = torch.arange(1, tilted.shape[0] + 1, device=tilted.device, dtype=torch.float32)
    depth = depth.square() / depth.square().sum()
    axis_terms = []
    for pairs in axis_pairs.values():
        if not pairs:
            continue
        per_set = torch.stack([
            F.softplus(-(tilted[:, pos].unsqueeze(-2) - tilted[:, neg].unsqueeze(-1))
                       / (temperature * std.unsqueeze(-1))).mean(dim=(-1, -2))
            for pos, neg in pairs])
        axis_terms.append(per_set.mean(dim=0))
    deviation = ((tilted - ref) / std).square()
    anchor = (deviation * row_weights).sum() / row_weights.sum() if row_weights is not None \
        else deviation.mean()
    return (depth * torch.stack(axis_terms).mean(dim=0)).sum(), anchor


def train_rl(
    model: WorldModel, store: PureBioStore, pretrain_evidence: dict, cfg: RLConfig, *,
    exp_id: str, output: Path, track: str = "main",
) -> tuple[nn.Module, dict]:
    if output.exists():
        raise FileExistsError(f"Tier 2 checkpoint already exists: {output}")
    model.eval().requires_grad_(False)
    seed = model.cfg.seed + 777
    seed_torch(seed, model.device)
    rng = np.random.default_rng(seed)
    data = SLInputs.train_split(store, track)
    episodes = RewardEpisodes(data, cfg, rng)
    head = HEADS[cfg.head](model.cfg.d_model, cfg.rank).to(model.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr)
    start = time.perf_counter()
    history = []
    for step in range(cfg.steps):
        # Cosine decay to zero across the fit so long Tier 2 runs settle instead of
        # oscillating at a constant learning rate.
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * 0.5 * (1 + math.cos(math.pi * step / cfg.steps))
        inputs = episodes.sample()
        if isinstance(head, ResidualTilt):
            pred = predict_pairs(model, store, inputs, model.cfg.k_eval, tilt=head)
        else:
            pred = predict_pairs(model, store, inputs, model.cfg.k_eval, pair_tilt=head)
        ref, tilted = (-pred.delta2).unbind(0)
        ref = ref.detach()
        axis_pairs = {axis: pairs for axis, pairs in episode_axis_pairs(inputs).items()
                      if axis in cfg.axes}
        if not any(axis_pairs.values()):
            continue
        para = torch.from_numpy(inputs.df["is_paralog"].to_numpy().astype(bool)).to(tilted.device)
        row_weights = torch.where(para, cfg.paralog_anchor_weight,
                                  torch.ones_like(para, dtype=tilted.dtype)).to(tilted.dtype)
        rank, anchor = ranking_loss(tilted, ref, axis_pairs, cfg.temperature, row_weights)
        loss = rank + cfg.anchor_weight * anchor
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        axes = episode_axis_scores(inputs.df, tilted[-1])
        stats = torch.stack((loss.detach(), rank.detach(), anchor.detach(), norm.detach())).cpu().tolist()
        if not all(math.isfinite(x) for x in stats):
            raise FloatingPointError(f"Non-finite Tier 2 update: {stats}")
        optimizer.step()
        active = [v for v in axes.values() if v is not None]
        history.append(dict(zip(("loss", "rank_loss", "l2_anchor", "grad_norm"), stats), axes=axes,
                            axis_mean=float(np.mean(active)) if active else None))
    output.parent.mkdir(parents=True, exist_ok=True)
    elapsed = time.perf_counter() - start
    evidence = {**pretrain_evidence, "exp_id": exp_id, "parent_exp_id": model.cfg.exp_id,
                "tier": 2, "seed": seed, "reward_track": track, "rl_config": asdict(cfg), "rl_steps": history,
                "rl_wall_seconds": elapsed, "rl_gpu_minutes": elapsed / 60 if model.device.type == "cuda" else 0.0}
    tmp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    torch.save({"tilt": head.state_dict(), "evidence": evidence}, tmp)
    tmp.replace(output)
    write_json(output.with_suffix(".json"), evidence)
    return head.eval(), evidence


@torch.no_grad()
def evaluate_tilt(
    model: WorldModel, store: PureBioStore, head: nn.Module, evidence: dict,
    *, split: str = "val", track: str = "main", boot: int = 200, output: Path,
) -> dict:
    from sl.eval import evaluate_df

    if split not in ("val", "test"):
        raise ValueError("Tier 2 evaluation accepts val or test, never train")
    if track != evidence["reward_track"]:
        raise ValueError("Tier 2 evaluation track must match its reward training track")
    data = SLInputs.from_arrays(store.load_slb_eval_arrays(split=split, track=track), store)
    if isinstance(head, ResidualTilt):
        result = predict_pairs(model, store, data, model.cfg.k_eval, tilt=head)
    else:
        result = predict_pairs(model, store, data, model.cfg.k_eval, pair_tilt=head)
    ref, after = -result.delta2[:, -1].float().cpu().numpy()
    if not np.isfinite(ref).all() or not np.isfinite(after).all():
        raise FloatingPointError("Non-finite Tier 2 epistasis")
    val = evaluate_df(data.df, after, split_name=split, boot=boot, seed=model.cfg.seed)
    rec = {**evidence, "split": split, "track": track, split: val,
           "reference": evaluate_df(data.df, ref, split_name=split),
           "sl_score_ci95": val["headline"].get("sl_score_ci95"),
           "residual_traj": result.residual.cpu().tolist()}
    write_json(output, rec)
    return rec
