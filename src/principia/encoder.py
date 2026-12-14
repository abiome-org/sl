"""Pure-biology gene operators and cell, cohort, and branch context slots."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cell import DOSAGE_DIM
from .config import DATA_TIER_GROUPS, PrincipiaConfig
from .kernel import fused_modality_project, supports_cuda_kernels

if TYPE_CHECKING:
    from .corpus import ModalityTable


class ModalityProjection(nn.Module):
    def __init__(self, table: ModalityTable, enc_dim: int):
        super().__init__()
        self.name, self.group, self.clade = table.name, table.group, table.clade
        self.proj = nn.Linear(table.values.shape[-1], enc_dim)
        self.norm = nn.RMSNorm(enc_dim)
        self.embedding = nn.Parameter(torch.randn(enc_dim) * 0.02)

    def forward(self, genes: Tensor, masked_branch_idx: Tensor | None, gene_to_row: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
        idx = gene_to_row[genes.clamp_min(0)].long()
        present = (genes >= 0) & (idx >= 0)
        if not values.shape[0]:
            return self.embedding.expand(genes.numel(), -1), present
        values = values[idx.clamp_min(0)]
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


class BioEncoder(nn.Module):
    def __init__(
        self,
        cfg: PrincipiaConfig,
        tables: Iterable[ModalityTable],
        *,
        observed_species: Sequence[bool],
        n_species: int,
        n_cohorts: int,
        branches_by_clade: Sequence[int],
        n_modes: int = 5,
    ):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        b = cfg.enc_dim
        q = cfg.n_pool_queries
        from .blocklist import assert_path_allowed

        allowed_groups = DATA_TIER_GROUPS[cfg.data_tier]
        selected = []
        for t in tables:
            # domain_svd never loads; the rebuilt split-0 domain_rp shard is opt-in and
            # the raw upstream fit stays blocked by the path allowlist.
            if t.name == "domain_svd" or (t.name == "domain_rp" and not cfg.allow_domain_rp):
                continue
            if not cfg.use_scfm and t.group == "scfm":
                continue
            if allowed_groups is not None and t.group not in allowed_groups:
                continue
            assert_path_allowed(t.name, allow_domain_rp=cfg.allow_domain_rp)
            selected.append(t)
        self.modalities = nn.ModuleList(ModalityProjection(t, b) for t in selected)
        # Pack immutable split-specific tables once. The student and EMA encoder share these buffers.
        widths, metadata, tiles = [], [], []
        self.mask_columns = {}
        offset = self.total_width = 0
        for i, table in enumerate(selected):
            rows, width = table.values.shape
            widths.append((offset, rows, width))
            metadata.append((offset, rows, width, self.total_width))
            tiles.extend((i, d, k) for d in range(0, b, 8) for k in range(0, width, 32))
            if table.group == "evo_branch":
                self.mask_columns.setdefault(table.clade, []).append((i, self.total_width, width))
            offset += rows * width
            self.total_width += width
        self.table_shapes = tuple(widths)
        maps = [torch.as_tensor(t.gene_to_row, dtype=torch.int32) for t in selected]
        values = [torch.as_tensor(t.values, dtype=torch.float16).reshape(-1) for t in selected]
        self.register_buffer("rows", torch.stack(maps) if maps else torch.empty(0, 0, dtype=torch.int32), persistent=False)
        self.register_buffer("values", torch.cat(values) if values else torch.empty(0, dtype=torch.float16), persistent=False)
        self.register_buffer("table_meta", torch.tensor(metadata, dtype=torch.long), persistent=False)
        self.register_buffer("weight_tiles", torch.tensor(tiles, dtype=torch.int32), persistent=False)
        self.register_buffer("is_evo", torch.tensor([t.group == "evo_branch" for t in selected],
                                                   dtype=torch.bool), persistent=False)
        # Multi-query bottleneck pooling preserves a q * b dimensional representation into d_model
        # while keeping the 109 modality input tables compact and independent of d_model.
        self.pool_query = nn.Parameter(torch.randn(cfg.n_pool_heads, q, b // cfg.n_pool_heads) * 0.2)
        self.pool_kv = nn.Linear(b, 2 * b, bias=False)
        self.pool_out = nn.Linear(q * b, d)
        self.pool_norm = nn.RMSNorm(d)
        self.missing_gene = nn.Parameter(torch.randn(b) * 0.02)
        self.dosage_film = nn.Linear(DOSAGE_DIM, 2 * d, bias=False)
        nn.init.zeros_(self.dosage_film.weight)
        self.mode_emb = nn.Embedding(n_modes, d)
        self.prototypes = nn.Parameter(torch.randn(cfg.n_slots, d) * 0.4)
        self.species = nn.Embedding(n_species, b)
        self.cohort = nn.Embedding(n_cohorts, b)
        n_clades = len(branches_by_clade)
        self.clade = nn.Embedding(n_clades, b)
        offsets = []
        total_branches = 0
        for count in branches_by_clade:
            offsets.append(total_branches)
            total_branches += int(count)
        self.total_branches = max(1, total_branches)
        self.register_buffer("branch_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.branch_emb = nn.Embedding(self.total_branches, cfg.branch_rank)
        self.branch_up = nn.Linear(cfg.branch_rank, b, bias=False)
        self.register_buffer("observed_species", torch.tensor(observed_species, dtype=torch.bool), persistent=False)
        self.cell_q = nn.Linear(d, b, bias=False)
        self.cell_kv = nn.Linear(b + DOSAGE_DIM, 2 * b, bias=False)
        self.cell_out = nn.Linear(b, d)
        nn.init.zeros_(self.cell_out.weight)
        nn.init.zeros_(self.cell_out.bias)
        self.context_film = nn.Linear(b, 2 * d)
        self.context_norm = nn.RMSNorm(d)
        with torch.no_grad():
            self.mode_emb.weight.mul_(0.02)
            self.species.weight.mul_(0.02)
            self.cohort.weight.mul_(0.02)
            self.clade.weight.mul_(0.02)
            self.branch_emb.weight.mul_(0.02)

    def branch_flat_index(self, clade: Tensor, branch: Tensor) -> Tensor:
        return self.branch_offsets[clade.long()] + branch.long()

    def modality_keep(self) -> Tensor:
        n = len(self.modalities)
        device = self.prototypes.device
        if not self.training:
            return torch.ones(n, dtype=torch.bool, device=device)
        drop_evo = torch.rand((), device=device) < self.cfg.cross_clade_drop_prob
        return (~(self.is_evo & drop_evo)) & (torch.rand(n, device=device) >= self.cfg.modality_dropout)

    def _pool_gene_features(
        self,
        genes: Tensor,
        *,
        keep: Tensor | None = None,
        masked_clade: str | int | None = None,
        masked_branch_idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        flat = genes.reshape(-1).long()
        if keep is None:
            keep = self.modality_keep()
        if self.modalities:
            if (supports_cuda_kernels(flat) and self.values.dtype == torch.float16
                    and all(p.dtype == torch.float32 for m in self.modalities
                            for p in (m.proj.weight, m.proj.bias, m.norm.weight, m.embedding))
                    and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)):
                tokens, valid = fused_modality_project(self, flat, keep, masked_clade, masked_branch_idx)
            else:
                tokens, present = zip(*(
                    m(flat, masked_branch_idx if m.group == "evo_branch" and m.clade == masked_clade else None,
                      self.rows[i], self.values.narrow(0, offset, count * width).view(count, width))
                    for i, (m, (offset, count, width)) in enumerate(zip(self.modalities, self.table_shapes))
                ))
                tokens = torch.stack(tokens, dim=1)
                valid = torch.stack(present, dim=1) & keep
            # The null token participates only when no measured modality is available.
            tokens = torch.cat((tokens, self.missing_gene.to(tokens).expand(flat.numel(), 1, -1)), dim=1)
            valid = torch.cat((valid, ~valid.any(dim=1, keepdim=True)), dim=1)
            h = self.cfg.n_pool_heads
            k, v = self.pool_kv(tokens).unflatten(-1, (2, h, -1)).permute(2, 0, 3, 1, 4).unbind()
            q = self.pool_query.to(k).expand(flat.numel(), -1, -1, -1)
            pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
            # (N, H, Q, Dh) -> (N, Q, H, Dh) -> (N, Q * b)
            pooled = pooled.transpose(1, 2).reshape(flat.numel(), -1)
        else:
            pooled = self.missing_gene.expand(flat.numel(), self.cfg.n_pool_queries, -1).reshape(flat.numel(), -1)
        return pooled, flat

    def gene_ops(
        self,
        genes: Tensor,
        *,
        keep: Tensor | None = None,
        masked_clade: str | int | None = None,
        masked_branch_idx: Tensor | None = None,
    ) -> Tensor:
        shape = genes.shape
        pooled, flat = self._pool_gene_features(
            genes, keep=keep, masked_clade=masked_clade, masked_branch_idx=masked_branch_idx,
        )
        return self.project_genes(pooled, flat).reshape(*shape, self.cfg.d_model)

    def project_genes(self, pooled: Tensor, genes: Tensor) -> Tensor:
        result = self.pool_norm(self.pool_out(pooled)).to(pooled.dtype)
        return torch.where(genes[..., None] >= 0, result, 0)

    def gene_codes(
        self,
        genes: Tensor,
        *,
        keep: Tensor | None = None,
    ) -> Tensor:
        """Compact bottleneck gene codes for landmarks and the EMA teacher."""
        shape = genes.shape
        pooled, flat = self._pool_gene_features(genes, keep=keep)
        result = pooled.reshape(flat.numel(), self.cfg.n_pool_queries, self.cfg.enc_dim).mean(dim=1)
        result = F.rms_norm(result, (self.cfg.enc_dim,)).to(pooled.dtype)
        result = torch.where(flat[:, None] >= 0, result, 0)
        return result.reshape(*shape, self.cfg.enc_dim)

    def with_dosage(self, u: Tensor, dosage: Tensor, has_dosage: Tensor, *, dosage_noise: float = 0.0) -> Tensor:
        if dosage_noise > 0:
            dosage = dosage.clone()
            continuous = (0, 1, 3)
            dosage[..., continuous] += torch.randn_like(dosage[..., continuous]) * dosage_noise
        present = has_dosage[..., None]
        values = torch.where(present, dosage, 0).to(self.dosage_film.weight.dtype)
        scale, shift = self.dosage_film(values).to(u.dtype).chunk(2, dim=-1)
        return torch.where(present, u * (1 + scale.tanh()) + shift, u)

    def context_vector(self, species: Tensor, cohort: Tensor) -> Tensor:
        seen = self.observed_species[species.long()]
        return torch.where(seen[:, None], self.species(species.long()) + self.cohort(cohort.long()), 0)

    def slots(self, context: Tensor, residual: Tensor | None = None) -> Tensor:
        scale, shift = self.context_film(context).chunk(2, dim=-1)
        z = self.prototypes.to(scale) * (1 + scale.tanh().unsqueeze(-2)) + shift.unsqueeze(-2)
        if residual is not None:
            z = z + residual.to(z)
        z = self.context_norm(z).to(scale.dtype)
        n = self.cfg.rollout_slots
        if n is not None and n != self.cfg.n_slots:
            z = z.unflatten(1, (n, -1)).mean(dim=2)
        return z

    def cell_slots(self, species, cohort, panel_ids, panel_dosage, cell_inverse, *, change=None, keep=None,
                   cell_panel_dropout: float = 0.0):
        context = self.context_vector(species, cohort)
        if change is not None:
            context = context + change
        if not panel_ids.numel():
            return self.slots(context)
        genes, lookup = torch.unique(panel_ids, return_inverse=True)
        if keep is None:
            keep = self.modality_keep()
        # Many cells share landmarks. Encode each once, bounding the activation
        # size even for batches covering most of the split-zero gene universe.
        if self.cfg.grad_checkpoint and torch.is_grad_enabled() and genes.numel() > 2048:
            codes = torch.cat([checkpoint(self.gene_codes, g, keep=keep, use_reentrant=False)
                               for g in genes.split(2048)])
        else:
            codes = torch.cat([self.gene_codes(g, keep=keep) for g in genes.split(2048)])
        features = torch.cat((codes[lookup], panel_dosage.to(codes)), dim=-1)
        heads = self.cfg.n_pool_heads
        k, v = self.cell_kv(features).unflatten(-1, (2, heads, -1)).permute(2, 0, 3, 1, 4).unbind()
        q = self.cell_q(self.prototypes).unflatten(-1, (heads, -1)).transpose(0, 1)
        valid = panel_ids >= 0
        measured = valid.any(1)
        if cell_panel_dropout > 0:
            # If all landmarks would drop, keep the highest draw among valid entries.
            draws = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, -1)
            valid = valid & ((draws >= cell_panel_dropout) | (draws == draws.amax(1, keepdim=True)))
        # Give empty panels a finite attention row and discard the entire
        # projected residual, including its learned bias, for those cells.
        valid = valid | ~measured[:, None]
        attended = F.scaled_dot_product_attention(q.expand(len(k), -1, -1, -1), k, v,
                                                  attn_mask=valid[:, None, None, :])
        residual = self.cell_out(attended.transpose(1, 2).flatten(2))
        residual = torch.where(measured[:, None, None], residual, 0)
        return self.slots(context, residual[cell_inverse])

    def somatic_slots(self, cohort: Tensor) -> Tensor:
        return self.slots(self.cohort(cohort.long()))

    def evolutionary_slots(self, clade: Tensor, branch: Tensor) -> Tensor:
        br = self.branch_up(self.branch_emb(self.branch_flat_index(clade, branch)))
        return self.slots(self.clade(clade.long()) + br)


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
