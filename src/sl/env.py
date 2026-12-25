"""Fast, verifiable RL environments built directly on orthogroup-disjoint CV3 episodes.

Supports two complementary RL workflows:
1. `LatentEpistasisEnv`: Batched millisecond verifiable-reward environment for
   post-training non-token latent reasoning / JEPA models (GRPO, RLOO, PPO, REINFORCE).
2. `ActiveDiscoveryEnv`: Multi-step interactive experimental discovery environment
   where an agent spends a budget inspecting single-gene perturbations or calling SL pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from sl.data import DATA_DIR, load_split
from sl.features import HumanCellContext, load_human_cell_context

_HUMAN_CELL_CTX: HumanCellContext | None = None
_HUMAN_CELL_CTX_TRIED: bool = False


def _get_human_cell_context() -> HumanCellContext | None:
    """Lazily load and cache the leak-free human cell-line context for single-gene probes."""
    global _HUMAN_CELL_CTX, _HUMAN_CELL_CTX_TRIED
    if not _HUMAN_CELL_CTX_TRIED:
        _HUMAN_CELL_CTX_TRIED = True
        if (DATA_DIR / "x0_human.npz").exists():
            _HUMAN_CELL_CTX = load_human_cell_context()
    return _HUMAN_CELL_CTX


def _ndcg_at_k(y: np.ndarray, s: np.ndarray, k: int = 10) -> float:
    k = min(k, len(y))
    order = np.argsort(-s)[:k]
    gains = y[order].astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float((gains * discounts).sum())
    ideal = np.sort(y)[::-1][:k].astype(np.float64)
    idcg = float((ideal * discounts).sum())
    return dcg / idcg if idcg > 0 else 0.0


def _ranks(x: np.ndarray) -> np.ndarray:
    """Tie-averaged ranks, all NaN if any value is.

    Same values as scipy's `rankdata`, whose per-call overhead is many times the cost of ranking one episode.
    """
    order = np.argsort(x)
    xs = x[order]
    if np.isnan(xs[-1]):
        return np.full(len(x), np.nan)
    ranks = np.empty(len(x))
    ranks[order] = (xs.searchsorted(xs, "left") + xs.searchsorted(xs, "right") + 1) / 2
    return ranks


def _auroc(pos: np.ndarray, ranks: np.ndarray) -> float:
    """Mann-Whitney AUROC of the candidates in mask `pos` against the rest."""
    p = int(pos.sum())
    q = len(pos) - p
    if p == 0 or q == 0:
        return float("nan")
    return float((ranks[pos].sum() - p * (p + 1) / 2) / (p * q))


def _spearman(rx: np.ndarray, ry: np.ndarray) -> float:
    """Spearman rho from two rank vectors; 0 where it is undefined (a constant or NaN side)."""
    mid = (len(rx) + 1) / 2
    dx, dy = rx - mid, ry - mid
    den = float(np.sqrt((dx @ dx) * (dy @ dy)))
    return float(dx @ dy) / den if den > 0 else 0.0


@dataclass
class Episode:
    species: str
    source: str
    context: str
    query_gene: str
    candidates: np.ndarray      # (K,) str gene_ids
    labels: np.ndarray          # (K,) int8 (0/1)
    epistasis: np.ndarray       # (K,) float32 (negative = lethal)
    gi_class: np.ndarray | None = None  # (K,) int8 (-1=buffering, 0=neutral, 1=SL)


class LatentEpistasisEnv:
    """Batched verifiable-reward RL environment over orthogroup-disjoint query episodes.

    Each episode presents an unseen query gene A and K candidate partner genes B
    from the same experimental screen (strictly inside the chosen split so train RL
    episodes never touch val/test gene families).

    The agent can take 1..max_steps latent refinement steps; on the terminal step
    it emits a vector of K scores and receives an exact verifiable reward combining
    AUROC, NDCG@K, and continuous epistasis Spearman correlation.
    """

    def __init__(
        self,
        split: str = "train",
        species: str | None = None,
        pool_size: int = 64,
        min_pos: int = 2,
        max_steps: int = 1,
        step_cost: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.split = split
        self.pool_size = pool_size
        self.min_pos = min_pos
        self.max_steps = max_steps
        self.step_cost = step_cost
        self.rng = np.random.default_rng(seed)

        df = load_split(split, species=species)
        if "gi_class" in df.columns:
            df = df.filter(pl.col("gi_class") >= -1)
        self._single_fitness: dict[tuple[str, str], float] = {}
        if "fit_a" in df.columns and "fit_b" in df.columns:
            fit_tbl = (
                pl.concat([
                    df.select([pl.col("species"), pl.col("gene_a").alias("gene"), pl.col("fit_a").alias("fitness")]),
                    df.select([pl.col("species"), pl.col("gene_b").alias("gene"), pl.col("fit_b").alias("fitness")]),
                ])
                .filter(pl.col("fitness").is_not_null() & pl.col("fitness").is_finite())
                .group_by(["species", "gene"])
                .agg(pl.col("fitness").mean())
            )
            for sp, g, f in zip(
                fit_tbl["species"].to_list(),
                fit_tbl["gene"].to_list(),
                fit_tbl["fitness"].to_list(),
            ):
                self._single_fitness[(str(sp), str(g))] = float(f)

        has_gi = "gi_class" in df.columns
        extra = ["gi_class"] if has_gi else []
        # Index both orientations as query -> partners within each screen
        a_view = df.select(
            "species", "source", "context",
            pl.col("gene_a").alias("query"),
            pl.col("gene_b").alias("cand"),
            "label", "score", *extra,
        )
        b_view = df.select(
            "species", "source", "context",
            pl.col("gene_b").alias("query"),
            pl.col("gene_a").alias("cand"),
            "label", "score", *extra,
        )
        keys = ["species", "source", "context", "query"]
        # Pool order decides which episode each seed draws, so it must not depend on hash partitioning.
        groups = (
            pl.concat([a_view, b_view])
            .group_by(keys, maintain_order=True)
            .agg("cand", "label", "score", *extra, pos=pl.col("label").sum(), n=pl.len())
            .filter((pl.col("pos") >= min_pos) & (pl.col("n") - pl.col("pos") >= max(4, min_pos * 2)))
        )
        if groups.is_empty():
            raise ValueError(f"No valid RL episodes found for split={split}, species={species}")
        ends = np.cumsum(groups["n"].to_numpy())[:-1]

        def _split(col: str, dtype: type | None = None) -> list[np.ndarray]:
            flat = groups[col].explode().to_numpy()
            return np.split(flat if dtype is None else flat.astype(dtype), ends)

        labels = _split("label", np.int8)
        self._pools = [
            Episode(
                species=sp,
                source=src,
                context=ctx,
                query_gene=q,
                candidates=cand,
                labels=y,
                epistasis=epi,
                gi_class=gi,
            )
            for (sp, src, ctx, q), cand, y, epi, gi in zip(
                groups.select(keys).iter_rows(),
                _split("cand"),
                labels,
                _split("score", np.float32),
                _split("gi_class", np.int8) if has_gi else labels,
                strict=True,
            )
        ]
        self._active: list[Episode] = []
        self._step_idx = 0

    @property
    def num_pools(self) -> int:
        return len(self._pools)

    def reset(self, batch_size: int = 32) -> list[Episode]:
        """Sample a batch of K-candidate episodes."""
        idxs = self.rng.integers(0, len(self._pools), size=batch_size)
        batch: list[Episode] = []
        for i in idxs:
            ep = self._pools[int(i)]
            gi = ep.gi_class if ep.gi_class is not None else ep.labels
            pos_idx = np.flatnonzero(ep.labels == 1)
            pgi_idx = np.flatnonzero(gi == -1)
            neu_idx = np.flatnonzero((ep.labels == 0) & (gi == 0))
            n_pos = min(len(pos_idx), max(self.min_pos, self.pool_size // 8))
            n_neg_tot = min(len(pgi_idx) + len(neu_idx), self.pool_size - n_pos)
            n_pgi = min(len(pgi_idx), max(0, round(0.30 * n_neg_tot)))
            n_neu = min(len(neu_idx), n_neg_tot - n_pgi)
            parts = [self.rng.choice(pos_idx, size=n_pos, replace=False)]
            if n_pgi > 0:
                parts.append(self.rng.choice(pgi_idx, size=n_pgi, replace=False))
            if n_neu > 0:
                parts.append(self.rng.choice(neu_idx, size=n_neu, replace=False))
            sel = np.concatenate(parts)
            self.rng.shuffle(sel)
            batch.append(
                Episode(
                    species=ep.species,
                    source=ep.source,
                    context=ep.context,
                    query_gene=ep.query_gene,
                    candidates=ep.candidates[sel],
                    labels=ep.labels[sel],
                    epistasis=ep.epistasis[sel],
                    gi_class=gi[sel],
                )
            )
        self._active = batch
        self._step_idx = 0
        return batch

    def score_batch(self, pred_scores: list[np.ndarray] | np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Compute exact verifiable per-episode rewards combining anchor ranking, polarity, NDCG, and Spearman."""
        rewards = np.zeros(len(self._active), dtype=np.float32)
        aurocs, pols, ndcgs, rhos = [], [], [], []
        for i, ep in enumerate(self._active):
            s = np.asarray(pred_scores[i], dtype=np.float64)
            ranks = _ranks(s)
            auc = _auroc(ep.labels == 1, ranks)
            ndcg = _ndcg_at_k(ep.labels, s, k=min(10, len(ep.labels)))
            rho = _spearman(ranks, _ranks(-ep.epistasis))
            gi = ep.gi_class if ep.gi_class is not None else ep.labels
            m_pol = gi != 0
            if int((gi == 1).sum()) >= 1 and int((gi == -1).sum()) >= 1:
                pol = _auroc(gi[m_pol] == 1, _ranks(s[m_pol]))
                r = 0.35 * (2.0 * (auc - 0.5)) + 0.25 * (2.0 * (pol - 0.5)) + 0.25 * ndcg + 0.15 * max(-1.0, rho)
                pols.append(pol)
            else:
                r = 0.50 * (2.0 * (auc - 0.5)) + 0.30 * ndcg + 0.20 * max(-1.0, rho)
            rewards[i] = float(r)
            aurocs.append(auc)
            ndcgs.append(ndcg)
            rhos.append(rho)
        info = {
            "mean_auroc": float(np.mean(aurocs)),
            "mean_polarity": float(np.mean(pols)) if pols else float("nan"),
            "mean_ndcg10": float(np.mean(ndcgs)),
            "mean_spearman": float(np.mean(rhos)),
            "mean_reward": float(np.mean(rewards)),
        }
        return rewards, info

    def step(
        self,
        pred_scores: list[np.ndarray] | np.ndarray,
        halt: np.ndarray | None = None,
    ) -> tuple[list[Episode], np.ndarray, bool, dict[str, float]]:
        """Advance one reasoning/scoring step; supports adaptive-compute halting."""
        self._step_idx += 1
        done = self._step_idx >= self.max_steps
        if halt is not None and bool(np.all(halt)):
            done = True
        rewards, info = self.score_batch(pred_scores)
        if self.step_cost > 0:
            rewards = rewards - np.float32(self.step_cost * self._step_idx)
        return self._active, rewards, done, info


class ActiveDiscoveryEnv:
    """Multi-step interactive synthetic-lethality discovery environment.

    Given an unseen query gene A and candidate pool B_0..B_{K-1}, the agent takes
    sequential actions under a fixed budget:
      - ("probe", j): observe single-gene fitness and (for human) cell-line expression,
        copy-number, and somatic mutation/inactivation stats for candidate j without
        revealing pair labels or epistasis. Returns `probed_gene`, `probe_obs`,
        `redundant_probe`, and cumulative `probed_history` in `obs`. Repeated probes
        incur `2 * probe_cost` penalty.
      - ("assay", j): test pair (A, B_j) in the wet lab and receive verifiable epistasis reward.
    """

    def __init__(
        self,
        split: str = "train",
        species: str | None = "human",
        pool_size: int = 128,
        budget: int = 16,
        probe_cost: float = 0.05,
        seed: int = 0,
    ) -> None:
        self._base = LatentEpistasisEnv(split=split, species=species, pool_size=pool_size, min_pos=3, seed=seed)
        self.budget = budget
        self.probe_cost = probe_cost
        self._ep: Episode | None = None
        self._assayed: set[int] = set()
        self._probed: set[int] = set()
        self._probed_obs: dict[int, dict[str, Any]] = {}
        self._steps_left = 0

    def _probe_gene(self, species: str, context: str, gene: str) -> dict[str, Any]:
        """Collect leak-free single-gene observations for `(species, context, gene)`."""
        rec: dict[str, Any] = {
            "gene": gene,
            "species": species,
            "context": context,
            "single_fitness": self._base._single_fitness.get((species, gene)),
        }
        if species == "human":
            hcc = _get_human_cell_context()
            if hcc is not None:
                rec.update(hcc.extract_gene_features(context, gene))
        return rec

    def reset(self) -> dict[str, Any]:
        self._ep = self._base.reset(batch_size=1)[0]
        self._assayed = set()
        self._probed = set()
        self._probed_obs = {}
        self._steps_left = self.budget
        return {
            "species": self._ep.species,
            "source": self._ep.source,
            "context": self._ep.context,
            "query_gene": self._ep.query_gene,
            "candidates": self._ep.candidates.copy(),
            "steps_left": self._steps_left,
            "assayed_mask": np.zeros(len(self._ep.candidates), dtype=bool),
            "probed_mask": np.zeros(len(self._ep.candidates), dtype=bool),
            "probed_history": {},
        }

    def step(self, action: tuple[str, int]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        assert self._ep is not None, "Call reset() before step()."
        kind, idx = action
        idx = int(idx)
        n = len(self._ep.candidates)
        if not (0 <= idx < n):
            raise IndexError(f"Candidate index {idx} out of range [0, {n})")

        self._steps_left -= 1
        reward = 0.0
        obs_extra: dict[str, Any] = {}

        if kind == "probe":
            gene = str(self._ep.candidates[idx])
            if idx in self._probed:
                reward = -2.0 * self.probe_cost
                obs_extra["redundant_probe"] = True
                obs_extra["probed_gene"] = gene
                obs_extra["probe_obs"] = dict(self._probed_obs[idx])
            else:
                self._probed.add(idx)
                p_obs = self._probe_gene(self._ep.species, self._ep.context, gene)
                self._probed_obs[idx] = p_obs
                reward = -self.probe_cost
                obs_extra["redundant_probe"] = False
                obs_extra["probed_gene"] = gene
                obs_extra["probe_obs"] = dict(p_obs)
        elif kind == "assay":
            if idx in self._assayed:
                reward = -0.25  # Penalize redundant wet-lab assays
            else:
                self._assayed.add(idx)
                hit = int(self._ep.labels[idx])
                epi = float(self._ep.epistasis[idx])
                reward = (1.0 + 0.1 * max(0.0, -epi)) if hit == 1 else -0.1
                obs_extra["hit"] = hit
                obs_extra["epistasis"] = epi
        else:
            raise ValueError(f"Unknown action kind '{kind}'; expected 'probe' or 'assay'.")

        done = self._steps_left <= 0 or len(self._assayed) == n
        assayed_mask = np.zeros(n, dtype=bool)
        if self._assayed:
            assayed_mask[list(self._assayed)] = True
        probed_mask = np.zeros(n, dtype=bool)
        if self._probed:
            probed_mask[list(self._probed)] = True

        obs = {
            "species": self._ep.species,
            "source": self._ep.source,
            "context": self._ep.context,
            "query_gene": self._ep.query_gene,
            "candidates": self._ep.candidates.copy(),
            "steps_left": self._steps_left,
            "assayed_mask": assayed_mask,
            "probed_mask": probed_mask,
            "probed_history": {k: dict(v) for k, v in self._probed_obs.items()},
            **obs_extra,
        }
        hits_found = int(self._ep.labels[assayed_mask].sum()) if assayed_mask.any() else 0
        total_pos = int(self._ep.labels.sum())
        info = {"hits_found": hits_found, "total_pos": total_pos, "recall": hits_found / max(total_pos, 1)}
        return obs, float(reward), done, info
