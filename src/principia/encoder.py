"""Pure-biology gene operators and cell, cohort, and branch context slots."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PrincipiaV2Config

if TYPE_CHECKING:
    from .corpus import ModalityTable


class ModalityProjection(nn.Module):
    def __init__(self, table: ModalityTable, d: int):
        super().__init__()
        self.name, self.group, self.clade = table.name, table.group, table.clade
        self.register_buffer("gene_to_row", torch.as_tensor(table.gene_to_row, dtype=torch.int32), persistent=False)
        self.register_buffer("values", torch.as_tensor(table.values, dtype=torch.float16), persistent=False)
        self.proj = nn.Linear(self.values.shape[-1], d)
        self.norm = nn.RMSNorm(d)
        self.embedding = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, genes: Tensor, masked_branch_idx: Tensor | None) -> tuple[Tensor, Tensor]:
        idx = self.gene_to_row[genes.clamp_min(0)].long()
        present = (genes >= 0) & (idx >= 0)
        if not self.values.shape[0]:
            return self.embedding.expand(genes.numel(), -1), present
        values = self.values[idx.clamp_min(0)]
        if masked_branch_idx is not None:
            hidden = torch.zeros(values.shape[-1], dtype=torch.bool, device=values.device)
            # Each evolutionary table uses one clade's branch index as its column index.
            hidden = hidden.scatter(0, masked_branch_idx.long(), True)
            values = values.masked_fill(hidden, 0)
            present = present & (~hidden).any()
        if not torch.is_autocast_enabled(values.device.type):
            values = values.to(self.proj.weight.dtype)
        projected = self.norm(self.proj(values))
        return projected + self.embedding.to(projected.dtype), present


class StrictBioEncoder(nn.Module):
    def __init__(
        self,
        cfg: PrincipiaV2Config,
        tables: Iterable[ModalityTable],
        *,
        omics_dim: int,
        n_species: int,
        n_cohorts: int,
        n_clades: int,
        n_branches: int,
        n_modes: int = 5,
    ):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        from .blocklist import assert_path_allowed

        selected = []
        for t in tables:
            # domain_svd never loads; the rebuilt split-0 domain_rp shard is opt-in and
            # the raw upstream fit stays blocked by the path allowlist.
            if t.name == "domain_svd" or (t.name == "domain_rp" and not cfg.allow_domain_rp):
                continue
            if not cfg.use_scfm and t.group == "scfm":
                continue
            assert_path_allowed(t.name, allow_domain_rp=cfg.allow_domain_rp)
            selected.append(t)
        self.modalities = nn.ModuleList(ModalityProjection(t, d) for t in selected)
        self.pool_query = nn.Parameter(torch.randn(cfg.n_heads, 1, d // cfg.n_heads))
        self.pool_kv = nn.Linear(d, 2 * d, bias=False)
        self.pool_out = nn.Linear(d, d)
        self.pool_norm = nn.RMSNorm(d)
        self.missing_gene = nn.Parameter(torch.randn(d) * 0.02)
        self.dosage_proj = nn.Linear(4, d, bias=False)
        self.mode_emb = nn.Embedding(n_modes, d)
        self.prototypes = nn.Parameter(torch.randn(cfg.n_slots, d) * 0.4)
        self.species = nn.Embedding(n_species, d)
        self.cohort = nn.Embedding(n_cohorts, d)
        self.clade = nn.Embedding(n_clades, d)
        self.branch = nn.Embedding(n_clades * n_branches, d)
        self.n_branches = n_branches
        self.omics_proj = nn.Linear(omics_dim, d, bias=False) if omics_dim else None
        self.context_film = nn.Linear(d, 2 * d)
        self.context_norm = nn.RMSNorm(d)
        with torch.no_grad():
            self.mode_emb.weight.mul_(0.02)

    def modality_keep(self) -> Tensor:
        n = len(self.modalities)
        device = self.prototypes.device
        if not self.training:
            return torch.ones(n, dtype=torch.bool, device=device)
        drop_evo = torch.rand((), device=device) < self.cfg.cross_clade_drop_prob
        evo = torch.tensor([m.group == "evo_branch" for m in self.modalities], device=device, dtype=torch.bool)
        return (~(evo & drop_evo)) & (torch.rand(n, device=device) >= self.cfg.modality_dropout)

    def gene_ops(
        self,
        genes: Tensor,
        *,
        keep: Tensor | None = None,
        masked_clade: str | int | None = None,
        masked_branch_idx: Tensor | None = None,
    ) -> Tensor:
        shape = genes.shape
        flat = genes.reshape(-1).long()
        if keep is None:
            keep = self.modality_keep()
        if self.modalities:
            tokens, present = zip(*(
                m(flat, masked_branch_idx if m.group == "evo_branch" and m.clade == masked_clade else None)
                for m in self.modalities
            ))
            tokens = torch.stack(tokens, dim=1)
            valid = torch.stack(present, dim=1) & keep
            # The null token participates only when no measured modality is available.
            tokens = torch.cat((tokens, self.missing_gene.to(tokens).expand(flat.numel(), 1, -1)), dim=1)
            valid = torch.cat((valid, ~valid.any(dim=1, keepdim=True)), dim=1)
            h = self.cfg.n_heads
            k, v = self.pool_kv(tokens).unflatten(-1, (2, h, -1)).permute(2, 0, 3, 1, 4).unbind()
            q = self.pool_query.to(k).expand(flat.numel(), -1, -1, -1)
            pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
            result = self.pool_norm(self.pool_out(pooled.flatten(1))).to(pooled.dtype)
        else:
            result = self.missing_gene.expand(flat.numel(), -1)
        result = torch.where(flat[:, None] >= 0, result, 0)
        return result.reshape(*shape, self.cfg.d_model)

    def with_dosage(self, u: Tensor, dosage: Tensor, has_dosage: Tensor) -> Tensor:
        dosage = torch.where(has_dosage[..., None], dosage, 0)
        return u + self.dosage_proj(dosage.to(self.dosage_proj.weight.dtype)).to(u.dtype)

    @staticmethod
    def intervention_sum(genes: Tensor, operators: Tensor) -> Tensor:
        """Canonical set order and duplicate elimination, including padded and empty sets."""
        ids, order = genes.sort(dim=-1, stable=True)
        ordered = operators.gather(-2, order[..., None].expand_as(operators))
        unique = (ids >= 0) & torch.cat((torch.ones_like(ids[..., :1], dtype=torch.bool),
                                       ids[..., 1:] != ids[..., :-1]), dim=-1)
        return torch.where(unique[..., None], ordered, 0).sum(dim=-2)

    def context_vector(self, species: Tensor, cohort: Tensor, omics: Tensor, has_omics: Tensor) -> Tensor:
        context = self.species(species.long())
        if self.omics_proj is None:
            return context + self.cohort(cohort.long())
        measured = self.omics_proj(torch.where(has_omics[..., None], omics, 0).to(self.omics_proj.weight.dtype))
        return context + torch.where(has_omics[..., None], measured, self.cohort(cohort.long()).to(measured.dtype))

    def slots(self, context: Tensor) -> Tensor:
        scale, shift = self.context_film(context).chunk(2, dim=-1)
        base = self.prototypes.to(scale)
        return self.context_norm(base * (1 + scale.tanh().unsqueeze(-2)) + shift.unsqueeze(-2)).to(scale.dtype)

    def somatic_slots(self, cohort: Tensor) -> Tensor:
        return self.slots(self.cohort(cohort.long()))

    def evolutionary_slots(self, clade: Tensor, branch: Tensor) -> Tensor:
        return self.slots(self.clade(clade.long()) + self.branch(clade.long() * self.n_branches + branch.long()))


def sigreg_u(operators: Tensor, n_proj: int = 24, valid: Tensor | None = None) -> Tensor:
    """Epps-Pulley characteristic-function discrepancy with Gaussian-weighted quadrature."""
    x = operators.reshape(-1, operators.shape[-1]).float()
    with torch.autocast(x.device.type, enabled=False):
        unit = F.normalize(torch.randn(x.shape[-1], n_proj, device=x.device), dim=0)
        t = torch.linspace(0, 5, 17, device=x.device)
        gaussian = (-0.5 * t.square()).exp()
        angles = (x @ unit)[..., None] * t
        weights = torch.ones_like(x[:, 0]) if valid is None else valid.flatten().to(x.dtype)
        n = weights.sum()
        mean_cos = (angles.cos() * weights[:, None, None]).sum(dim=0) / n.clamp_min(1)
        mean_sin = (angles.sin() * weights[:, None, None]).sum(dim=0) / n.clamp_min(1)
        dist = (mean_cos - gaussian).square() + mean_sin.square()
        integral = 2 * torch.trapezoid(dist * gaussian, t, dim=-1)
        return torch.where(n > 0, integral.mean(), 0)
