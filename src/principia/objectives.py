"""Observation links from the same latent states and scalar potential."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import PrincipiaV2Config
from .cores import (
    CoreOutput, DEQCore, FreeEnergyCore, MoriZwanzigLiebigCore, build_core, epistasis,
    rollout_slot_impacts, rollout_tile_epistasis,
)
from .encoder import StrictBioEncoder, sigreg_u

if TYPE_CHECKING:
    from .corpus import EvoTileBatch, HoursBatch, PhenoBatch, PpiTileBatch, PureBioStore, SomaticTileBatch, ViabBatch


class LossOutput(NamedTuple):
    loss: Tensor
    data_loss: Tensor
    residual: Tensor
    measures: dict[str, Tensor]


def log_kimura(z: Tensor) -> Tensor:
    """Log fixation multiplier; stable for strongly positive and negative selection."""
    a = z.abs().clamp_min(1e-3)
    exact = a.log() - (-torch.expm1(-a)).log() + z.clamp_max(0)
    return torch.where(z.abs() < 1e-3, z / 2 - z.square() / 24 + z.pow(4) / 2880, exact)


def kimura(z: Tensor) -> Tensor:
    return log_kimura(z).exp()


def masked_huber(pred: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    valid = weight > 0
    pred = torch.where(valid, pred.float(), 0)
    target = torch.where(valid, target.float(), 0)
    return (F.huber_loss(pred, target, reduction="none") * weight.float()).sum() / weight.sum().clamp_min(1)


def select_readouts(y: Tensor, mask: Tensor, top: int, random: int) -> tuple[Tensor, Tensor]:
    width = y.shape[-1]
    best = torch.where(mask, y.abs(), -torch.inf).topk(min(top, width), dim=-1).indices
    remaining = mask.scatter(-1, best, False)
    sample = torch.where(remaining, torch.rand_like(y), -torch.inf).topk(min(random, max(0, width - top)), dim=-1).indices
    return torch.cat((best, sample), -1), torch.cat((mask.gather(-1, best), remaining.gather(-1, sample)), -1)


def viability_transform(store: PureBioStore, n_cohorts: int) -> Tensor:
    """Fit sign, neutral center and robust scale to prepared split-zero viability shards.

    Full-data cohorts state their sign and neutral center (and, for binary calls, their
    scale) in the manifest, because heterogeneous assays share no default convention."""
    transform = torch.tensor([1., 0., 1.]).repeat(n_cohorts, 1)
    viability = store.manifest.get("viability", {})
    cohort_names = {m["cohort_id"]: name for name, m in viability.items()}
    for cohort, table, valid in store._viab:
        name = cohort_names[cohort]
        stated = viability[name].get("transform")
        if stated is not None and stated.get("scale") is not None:
            transform[cohort] = torch.tensor([stated["sign"], stated["center"], stated["scale"]])
            continue
        # Bound the scan on large cell-by-gene shards. All finite row indices are already in the store.
        sample = valid[::max(1, len(valid) // 200_000)]
        values = table["values"].reshape(-1)[sample].astype(np.float32)
        q10, q25, median, q75, q90 = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
        scale = (q75 - q25) / 1.349
        if scale < 0.05:
            scale = (q90 - q10) / 2.563
        sign = -1.0 if name == "hart_tko" else 1.0
        center = median if name == "hart_tko" else float(name in {"costanzo2016_smf", "bsub_iyo844"})
        if stated is not None:
            sign, center = stated["sign"], stated["center"]
        transform[cohort] = torch.tensor([sign, center, max(0.05, scale)])
    return transform


class WorldModel(nn.Module):
    def __init__(self, cfg: PrincipiaV2Config, store: PureBioStore):
        super().__init__()
        self.cfg = cfg
        self.encoder = StrictBioEncoder(
            cfg, store.modalities.values(), omics_dim=store.cell_omics_dim,
            n_species=len(store.species_names), n_cohorts=store.n_cohorts + 1,
            n_clades=len(store.n_branches_by_clade), n_branches=max(store.n_branches_by_clade.values()),
        )
        with torch.no_grad():
            self.encoder.cohort.weight[-1].zero_()
        self.core = build_core(cfg)

    @property
    def device(self) -> torch.device:
        return self.encoder.prototypes.device

    def tensor(self, value, dtype=None) -> Tensor:
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def cell_context(self, store: PureBioStore, cell, species, cohort, *, encoder=None) -> Tensor:
        encoder = self.encoder if encoder is None else encoder
        omics, has_omics = store.get_cell_omics(torch.as_tensor(cell, dtype=torch.long))
        return encoder.context_vector(self.tensor(species), self.tensor(cohort),
                                      self.tensor(omics), self.tensor(has_omics, torch.bool))

    def dosage_ops(self, store: PureBioStore, cell, genes, u: Tensor) -> Tensor:
        dosage, has_dosage = store.get_gene_dosage(torch.as_tensor(cell, dtype=torch.long),
                                                   torch.as_tensor(genes, dtype=torch.long))
        return self.encoder.with_dosage(u, self.tensor(dosage), self.tensor(has_dosage, torch.bool))


class UnifiedObjective(nn.Module):
    def __init__(self, model: WorldModel, store: PureBioStore):
        super().__init__()
        self.model = model
        cfg, enc = model.cfg, model.encoder
        n_cohorts, n_clades = enc.cohort.num_embeddings, enc.clade.num_embeddings
        self.viab_beta = nn.Embedding(n_cohorts, 1)
        self.viab_bias = nn.Embedding(n_cohorts, 1)
        self.register_buffer("viab_transform", viability_transform(store, n_cohorts))
        somatic_signed = torch.zeros(n_cohorts, dtype=torch.bool)
        pancan = store.manifest.get("somatic", {}).get("pancan")
        if pancan is not None:
            somatic_signed[pancan["cohort_id"]] = True
        self.register_buffer("somatic_signed", somatic_signed)
        self.som_beta_bias = nn.Embedding(n_cohorts, 2)
        # Per-species logit scale and bias for physical-binding supervision: interactome
        # label quality differs by species, so the seconds link calibrates per species.
        self.ppi_beta = nn.Embedding(enc.species.num_embeddings * store.n_relations, 2)
        # Mutant-phenotype multi-label head on the single-KO slot response (full data).
        self.pheno_head = nn.Linear(cfg.d_model, store.n_pheno_terms) if store.phenotypes_available else None
        self.branch_beta = nn.Embedding(enc.branch.num_embeddings, 1)
        self.clade_beta_bias = nn.Embedding(n_clades, 2)
        self.cis = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))
        for link in (self.viab_beta, self.viab_bias, self.som_beta_bias, self.ppi_beta,
                     self.branch_beta, self.clade_beta_bias):
            nn.init.zeros_(link.weight)
        if isinstance(model.core, FreeEnergyCore) or cfg.core_type == "rg_ot_flow":
            # Energy is a mean across slots/features; observation links need a matching initial unit.
            for link in (self.viab_beta, self.branch_beta, self.som_beta_bias):
                nn.init.constant_(link.weight[:, 0], 16.0)
        if pancan is not None:
            nn.init.zeros_(self.som_beta_bias.weight[pancan["cohort_id"], :1])
        if cfg.hours_readout != "jepa_only":
            self.gene_query = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.slot_kv = None
            if isinstance(model.core, MoriZwanzigLiebigCore):
                # mz_liebig: the gene query attends across slots of the response delta
                # instead of collapsing them to a mean, so readout genes must find slots.
                self.slot_kv = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
                self.read_out = nn.Linear(cfg.d_model, 1, bias=False)
        if cfg.hours_readout != "linear_top256":
            storage = {id(v): v for v in enc.buffers()}
            self.teacher = copy.deepcopy(enc, storage).requires_grad_(False).eval()
        else:
            self.teacher = None

    @torch.no_grad()
    def update_teacher(self) -> None:
        if self.teacher is not None:
            torch._foreach_lerp_(list(self.teacher.parameters()), list(self.model.encoder.parameters()),
                                1 - self.model.cfg.ema_decay)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def _loss(self, data, u, valid, outputs: tuple[CoreOutput, ...], **measures) -> LossOutput:
        cfg = self.model.cfg
        reg = torch.stack([o.extra_reg for o in outputs]).mean()
        if isinstance(self.model.core, DEQCore):
            measures["jacobian_frob_sq"] = reg
            reg = reg / (cfg.n_slots * cfg.d_model)
        if cfg.use_sigreg_u:
            reg_u = sigreg_u(u, cfg.sigreg_projections, valid)
            measures["sigreg_u"] = reg_u
        else:
            reg_u = 0.0
        residual = torch.cat([o.residual_traj[-1] for o in outputs]).mean()
        loss = data + cfg.core_reg_weight * reg + cfg.sigreg_weight * reg_u
        return LossOutput(loss, data, residual, measures)

    def _commute(
        self, a: Tensor, b: Tensor, za: Tensor, zb: Tensor, zab: Tensor,
        k_steps: int, k_grad: int, valid: Tensor | None = None,
    ) -> Tensor:
        core = self.model.core
        n = min(self.model.cfg.commutativity_pairs, a.shape[0])
        if n == 0:
            return a.new_zeros(())
        if valid is not None:
            idx = (torch.rand_like(valid, dtype=torch.float32) + valid.float()).topk(n).indices
        else:
            idx = torch.randperm(a.shape[0], device=a.device)[:n]
        ab = core(za[idx], b[idx], k_steps, k_grad).Z_final.float()
        ba = core(zb[idx], a[idx], k_steps, k_grad).Z_final.float()
        simultaneous = zab[idx].float()
        err = ((ab - simultaneous).square() + (ba - simultaneous).square() +
               (ab - ba).square()).mean((-1, -2)) / 3
        if valid is None:
            return err.mean()
        active = valid[idx]
        return (err * active).sum() / active.sum().clamp_min(1)

    def hours(self, store: PureBioStore, batch: HoursBatch, k_steps: int, k_grad: int) -> LossOutput:
        model = self.model
        enc, cfg, core, to = model.encoder, model.cfg, model.core, model.tensor
        gene = to(batch.pert_gene, torch.long)
        mode = to(batch.pert_mode, torch.long)
        keep = enc.modality_keep()
        raw = enc.gene_ops(gene, keep=keep)
        pert = model.dosage_ops(store, batch.cell_idx, batch.pert_gene, raw)
        pert = torch.where(gene[..., None] >= 0, pert + enc.mode_emb(mode).to(pert.dtype), 0)
        if bool((batch.pert_gene_b >= 0).any()):
            # Split-0 double perturbations act through the additive intervention sum.
            gene_b = to(batch.pert_gene_b, torch.long)
            pert_b = model.dosage_ops(store, batch.cell_idx, batch.pert_gene_b, enc.gene_ops(gene_b, keep=keep))
            pert = pert + torch.where(gene_b[..., None] >= 0, pert_b + enc.mode_emb(mode).to(pert.dtype), 0)
        c = model.cell_context(store, batch.cell_idx, batch.species_id, batch.cohort_id)
        z0 = enc.slots(c)
        response = core(z0, pert, k_steps, k_grad)
        basal = core(z0, torch.zeros_like(pert), k_steps, k_grad)
        observed, mask = to(batch.delta_x, torch.float32), to(batch.readout_mask, torch.bool)
        readout_genes = to(batch.readout_genes, torch.long)
        mask = mask & (readout_genes >= 0)
        observed = torch.where(mask, observed, 0)
        err = observed.new_zeros(())
        measures = {}
        if cfg.hours_readout != "jepa_only":
            chosen, chosen_mask = select_readouts(observed, mask, cfg.top_readout, cfg.random_readout)
            chosen_genes = readout_genes.gather(-1, chosen)
            # Deduplicate the chosen readout genes before encoding: gene_ops is strictly
            # per-gene, so encoding each unique id once and gathering back is exactly the
            # duplicated encoding at a fraction of the cost.
            flat_chosen = chosen_genes.reshape(-1)
            unique_chosen, inverse_chosen = torch.unique(flat_chosen.clamp_min(0), return_inverse=True)
            if self.training and unique_chosen.numel() >= 8192:
                ops_unique = torch.cat([
                    checkpoint(enc.gene_ops, chunk, keep=keep, use_reentrant=False)
                    for chunk in unique_chosen.split(4096)
                ])
            else:
                ops_unique = enc.gene_ops(unique_chosen, keep=keep)
            query_ops = ops_unique[inverse_chosen].reshape(*chosen_genes.shape, -1)
            queries = self.gene_query(query_ops)
            if self.slot_kv is None:
                delta = (response.Z_final - basal.Z_final).mean(-2).to(queries.dtype)
                pred = (queries @ delta.unsqueeze(-1)).squeeze(-1).float() / cfg.d_model ** 0.5
            else:
                slots = (response.Z_final - basal.Z_final).to(queries.dtype)
                k_slots, v_slots = self.slot_kv(slots).chunk(2, dim=-1)
                attended = F.scaled_dot_product_attention(queries, k_slots, v_slots)
                # read_out is a Linear(d, 1): its default init already carries the 1/sqrt(d)
                # scale, so no further normalization is applied here.
                pred = self.read_out(attended).squeeze(-1).float()
            target = observed.gather(-1, chosen)
            cosine = F.cosine_similarity(torch.where(chosen_mask, pred, 0),
                                         torch.where(chosen_mask, target, 0), dim=-1)
            nonzero = (target.abs() * chosen_mask).sum(-1) > 0
            lin = masked_huber(pred, target, chosen_mask) + ((1 - cosine) * nonzero).sum() / nonzero.sum().clamp_min(1)
            err = err + lin
            measures["hours_cosine"] = (cosine * nonzero).sum() / nonzero.sum().clamp_min(1)
        if self.teacher is not None:
            with torch.no_grad():
                # Reuse learned context and gene encoders, rather than an untrained target-only head.
                teach_c = model.cell_context(store, batch.cell_idx, batch.species_id, batch.cohort_id,
                                             encoder=self.teacher)
                # One unique-gene teacher pass replaces the per-row re-encoding of the same
                # readout pool; the per-row weighted sum is unchanged up to fp32 summation order.
                flat_readout = readout_genes.reshape(-1)
                unique_readout, inverse_readout = torch.unique(flat_readout.clamp_min(0), return_inverse=True)
                features = self.teacher.gene_ops(unique_readout)
                y = observed.reshape(-1, 1).to(features.dtype)
                change = (features[inverse_readout] * y).reshape(readout_genes.shape + (-1,)).sum(1)
                change = change / mask.sum(-1, keepdim=True).clamp_min(1).sqrt().to(change.dtype)
                z_post = self.teacher.slots(teach_c + change)
            valid = mask.any(-1)
            jepa = (response.Z_final.float() - z_post.float()).square().mean((-1, -2))
            err = err + (jepa * valid).sum() / valid.sum().clamp_min(1)
            if isinstance(core, FreeEnergyCore):
                anchor = z0.detach()
                eps = torch.randn_like(anchor)
                _, f = core.energy.evaluate(anchor + cfg.sigma_denoise * eps, None, anchor, value=False, force=True)
                f = f * (anchor.shape[-2] * anchor.shape[-1])
                denoise = (cfg.sigma_denoise * f.float() + eps.float()).square().mean()
                err = err + cfg.denoise_weight * denoise
        return self._loss(err, raw, gene >= 0, (basal, response), **measures)

    def viability(self, store: PureBioStore, batch: ViabBatch, k_steps: int, k_grad: int) -> LossOutput:
        model = self.model
        enc, cfg, core, to = model.encoder, model.cfg, model.core, model.tensor
        ga = to(batch.gene_a, torch.long)
        is_pair = to(batch.is_pair, torch.bool)
        keep = enc.modality_keep()
        block = batch.block_shape
        paired = bool(batch.is_pair.any())
        raw = enc.gene_ops(ga[:block[1]] if block else ga, keep=keep)
        if block:
            rows, cols = block
            a = model.dosage_ops(store, batch.cell_idx, batch.gene_a, raw.repeat(rows, 1))
            z0 = enc.slots(model.cell_context(store, batch.cell_idx[::cols], batch.species_id[::cols],
                                              batch.cohort_id[::cols]))
        else:
            a = model.dosage_ops(store, batch.cell_idx, batch.gene_a, raw)
            z0 = enc.slots(model.cell_context(store, batch.cell_idx, batch.species_id, batch.cohort_id))
        if bool((batch.pert_mode >= 0).any()):
            # Monotherapy screens perturb the drug's single split-0 target in drug mode.
            mode = to(batch.pert_mode, torch.long)
            a = a + torch.where(mode[:, None] >= 0, enc.mode_emb(mode.clamp_min(0)).to(a.dtype), 0)
        if paired:
            gb = to(batch.gene_b, torch.long)
            ub = enc.gene_ops(gb, keep=keep)
            b = model.dosage_ops(store, batch.cell_idx, batch.gene_b, ub)
            b = torch.where(is_pair[:, None], b, 0)
            out = core(z0.repeat(4, 1, 1), torch.cat((torch.zeros_like(a), a, b, a + b)), k_steps, k_grad)
            p0, pa, pb, pab = out.phi_final.reshape(4, len(z0))
            delta = torch.where(is_pair, epistasis(pab, pa, pb, p0), pa - p0)
            outputs = (out,)
        else:
            basal = core(z0, a.new_zeros(len(z0), a.shape[-1]), k_steps, k_grad)
            single = core(z0.repeat_interleave(block[1], 0) if block else z0, a, k_steps, k_grad)
            p0 = basal.phi_final.repeat_interleave(block[1]) if block else basal.phi_final
            delta = single.phi_final - p0
            outputs = basal, single
        cohort = to(batch.cohort_id, torch.long)
        beta = F.softplus(self.viab_beta(cohort).squeeze(-1).float())
        sign, center, scale = self.viab_transform[cohort].unbind(-1)
        y = sign * (to(batch.target, torch.float32) - center) / scale
        pred = beta * delta + self.viab_bias(cohort).squeeze(-1).float()
        err = masked_huber(pred, y, torch.isfinite(y))
        measures = {"viability_mae": torch.where(torch.isfinite(y), (pred - y).abs(), 0).mean()}
        if block:
            pr, yy = pred.reshape(block), y.reshape(block)
            ia, ib = torch.triu_indices(block[0], block[0], 1, device=pred.device)
            cells = to(batch.cell_idx[::block[1]], torch.long)
            valid = ((cells[ia] >= 0) & (cells[ib] >= 0) & (cells[ia] != cells[ib]))[:, None]
            valid = valid & torch.isfinite(yy[ia]) & torch.isfinite(yy[ib])
            selectivity = masked_huber(pr[ia] - pr[ib], yy[ia] - yy[ib], valid)
            measures["within_gene_selectivity"] = selectivity
            err = err + 0.5 * selectivity
            # Gene pairs inside one cell: rank the predictions like the targets. This is an
            # auxiliary; the masked_huber on every entry stays the main signal.
            if cfg.within_cell_ranking:
                ja, jb = torch.triu_indices(block[1], block[1], 1, device=pred.device)
                gap = yy[:, ja] - yy[:, jb]
                ranked = torch.isfinite(gap) & (gap.abs() > 0.1)
                rank = F.softplus(0.25 - (pr[:, ja] - pr[:, jb]) * torch.sign(gap))
                ranking = (rank * ranked).sum() / ranked.sum().clamp_min(1)
                measures["within_cell_ranking"] = ranking
                err = err + 0.25 * ranking
            else:
                measures["within_cell_ranking"] = err.new_zeros(())
        else:
            measures["within_gene_selectivity"] = err.new_zeros(())
            measures["within_cell_ranking"] = err.new_zeros(())
        if cfg.use_commutativity_loss and paired:
            _, za, zb, zab = out.Z_final.unflatten(0, (4, len(z0))).unbind()
            comm = self._commute(a, b, za, zb, zab, k_steps, k_grad, is_pair)
            measures["commutativity"] = comm
            err = err + cfg.commutativity_weight * comm
        valid = ga[:len(raw)] >= 0
        if paired:
            raw, valid = torch.cat((raw, ub)), torch.cat((valid, (gb >= 0) & is_pair))
        return self._loss(err, raw, valid, outputs, **measures)

    def somatic_prediction(self, delta: Tensor, cohort: Tensor, cis_dist_mb: Tensor) -> Tensor:
        raw_beta, bias = self.som_beta_bias(cohort.long()).float().unbind(-1)
        beta = torch.where(self.somatic_signed[cohort], raw_beta, F.softplus(raw_beta))
        pred = beta * delta + bias
        if self.training:
            known = torch.isfinite(cis_dist_mb) & (cis_dist_mb >= 0) & (cis_dist_mb < 1e6)
            dist = torch.where(known, cis_dist_mb, 0).log1p()
            pred = pred + torch.where(known, self.cis(dist[:, None]).squeeze(-1).float(), 0)
        return pred

    def somatic(self, batch: SomaticTileBatch, k_steps: int, k_grad: int) -> LossOutput:
        enc, cfg, core, to = self.model.encoder, self.model.cfg, self.model.core, self.model.tensor
        tiles = to(batch.tile_idx, torch.long)
        ga, gb = to(batch.pair_i, torch.long), to(batch.pair_j, torch.long)
        cohorts, genes = to(batch.cohort_id, torch.long), to(batch.genes, torch.long)
        z0, u = enc.somatic_slots(cohorts), enc.gene_ops(genes)
        result = rollout_tile_epistasis(core, z0, u, ga, gb, k_steps, k_grad, tile_idx=tiles)
        pred = self.somatic_prediction(result.delta2_phi, cohorts[tiles], to(batch.cis_dist_mb, torch.float32))
        y = to(batch.target_logodds, torch.float32)
        weight = torch.where(torch.isfinite(y), to(batch.pair_weight, torch.float32), 0)
        err = masked_huber(pred, y, weight)
        measures = {}
        if cfg.use_commutativity_loss:
            single = result.singles.Z_final.unflatten(0, u.shape[:2])
            comm = self._commute(
                u[tiles, ga], u[tiles, gb], single[tiles, ga], single[tiles, gb],
                result.doubles.Z_final, k_steps, k_grad, weight > 0)
            measures["commutativity"] = comm
            err = err + cfg.commutativity_weight * comm
        return self._loss(err, u, genes >= 0, (result.basal, result.singles, result.doubles), **measures)

    def evolutionary(self, batch: EvoTileBatch, k_steps: int, k_grad: int) -> LossOutput:
        enc, cfg, core, to = self.model.encoder, self.model.cfg, self.model.core, self.model.tensor
        branch = to(batch.branch_idx, torch.long)
        clade = to(batch.clade_id, torch.long).expand_as(branch)
        ga, gb = to(batch.pair_i, torch.long), to(batch.pair_j, torch.long)
        genes = to(batch.genes, torch.long)
        masked_branches = to(batch.masked_branch_idx, torch.long)
        ops = enc.gene_ops(genes, masked_clade=batch.masked_clade, masked_branch_idx=masked_branches)
        z0 = enc.evolutionary_slots(clade, branch)
        u = ops.expand(len(branch), -1, -1)
        result = rollout_tile_epistasis(core, z0, u, ga, gb, k_steps, k_grad)
        beta = F.softplus(self.branch_beta(clade * enc.n_branches + branch).float())
        y = to(batch.branch_omega, torch.float32)
        omega_valid = to(batch.omega_mask, torch.bool) & torch.isfinite(y)
        if cfg.branch_omega_space == "rate":
            omega_valid = omega_valid & (y > 0)
            y = y.clamp_min(1e-20).log()
        omega_err = masked_huber(log_kimura(beta * result.delta_phi), y, omega_valid)
        # Corpi provide pair-level, direction-averaged targets, not a branch-by-pair target matrix.
        b = beta * result.delta_phi[:, gb]
        a = beta * result.delta_phi[:, ga]
        interaction = beta * result.delta2_phi
        conditional = (0.5 * ((log_kimura(b + interaction) - log_kimura(b)) +
                              (log_kimura(a + interaction) - log_kimura(a)))).mean(0)
        cond_err = masked_huber(conditional, to(batch.cond_dw_target, torch.float32), to(batch.cond_dw_mask, torch.bool))
        signed_beta, bias = self.clade_beta_bias(clade[0]).float().unbind()
        onset = signed_beta * result.delta2_phi.mean(0) + bias
        onset_err = masked_huber(onset, to(batch.onset_coloss_target, torch.float32), to(batch.onset_coloss_mask, torch.bool))
        err = omega_err + cond_err + onset_err
        measures = {"omega": omega_err, "conditional_rate": cond_err, "onset": onset_err}
        if cfg.use_commutativity_loss:
            n, g, _ = u.shape
            p = len(ga)
            single = result.singles.Z_final.unflatten(0, (n, g))
            pair_mask = (to(batch.cond_dw_mask, torch.bool) | to(batch.onset_coloss_mask, torch.bool)).repeat(n)
            comm = self._commute(
                u[:, ga].flatten(0, 1), u[:, gb].flatten(0, 1),
                single[:, ga].flatten(0, 1), single[:, gb].flatten(0, 1), result.doubles.Z_final,
                k_steps, k_grad, pair_mask)
            measures["commutativity"] = comm
            err = err + cfg.commutativity_weight * comm
        return self._loss(err, ops, genes >= 0, (result.basal, result.singles, result.doubles),
                          **measures)

    def seconds(self, batch: PpiTileBatch, k_steps: int, k_grad: int) -> LossOutput:
        """Physical-binding supervision on the seconds timescale.

        Each gene's single-KO rollout defines a slot-impact vector; a pair binds when
        those impacts overlap. The symmetric cosine is scored against the split-0 edge
        labels with a per-species calibrated logit, and focal weighting keeps the
        always-present negatives from swamping the positives."""
        enc, cfg, core, to = self.model.encoder, self.model.cfg, self.model.core, self.model.tensor
        genes = to(batch.genes, torch.long)
        sp = to(batch.species_id, torch.long)
        ga, gb = to(batch.pair_i, torch.long), to(batch.pair_j, torch.long)
        tiles = to(batch.tile_idx, torch.long)
        # Neutral species context: the reserved extra cohort row is zero-initialized.
        unknown = torch.full_like(sp, enc.cohort.num_embeddings - 1)
        z0 = enc.slots(enc.species(sp) + enc.cohort(unknown))
        u = enc.gene_ops(genes)
        result = rollout_slot_impacts(core, z0, u, k_steps, k_grad)
        impacts = F.normalize(result.delta_z.flatten(-2).float(), dim=-1)
        cos = (impacts[tiles, ga] * impacts[tiles, gb]).sum(-1)
        y = to(batch.label, torch.float32)
        weight = to(batch.pair_weight, torch.float32)
        relation = to(batch.relation, torch.long)
        calibration = relation * enc.species.num_embeddings + sp
        scale, bias = self.ppi_beta(calibration[tiles]).float().unbind(-1)
        logit = F.softplus(scale) * cos + bias
        p = torch.sigmoid(logit)
        pt = torch.where(y > 0.5, p, 1 - p).clamp_min(1e-6)
        alpha = torch.where(y > 0.5, cfg.ppi_focal_alpha, 1 - cfg.ppi_focal_alpha)
        err = (-alpha * (1 - pt).pow(cfg.ppi_focal_gamma) * pt.log() * weight).sum() / weight.sum().clamp_min(1)
        pos = (y > 0.5) & (weight > 0)
        neg = (y <= 0.5) & (weight > 0)
        measures = {"ppi_pos_cos": (cos * pos).sum() / pos.sum().clamp_min(1),
                    "ppi_neg_cos": (cos * neg).sum() / neg.sum().clamp_min(1)}
        return self._loss(err, u, genes >= 0, (result.basal, result.singles), **measures)

    def phenotype(self, batch: PhenoBatch, k_steps: int, k_grad: int) -> LossOutput:
        """Curated mutant-phenotype supervision on the single-KO slot response.

        Each split-0 gene's knockout rollout, relative to the basal state of its species,
        is mean-pooled over slots and read out as independent phenotype-term logits; only
        the terms of the tile's species and phenotyped genes enter the loss."""
        enc, core, to = self.model.encoder, self.model.core, self.model.tensor
        genes = to(batch.genes, torch.long)
        sp = to(batch.species_id, torch.long)
        unknown = torch.full_like(sp, enc.cohort.num_embeddings - 1)
        z0 = enc.slots(enc.species(sp) + enc.cohort(unknown))
        u = enc.gene_ops(genes)
        result = rollout_slot_impacts(core, z0, u, k_steps, k_grad)
        logits = self.pheno_head(result.delta_z.mean(-2).to(self.pheno_head.weight.dtype)).float()
        y = to(batch.label, torch.float32)
        mask = to(batch.mask, torch.bool)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        # Rare positives: weight each term's positives and negatives equally within a tile.
        pos, neg = mask & (y > 0.5), mask & (y <= 0.5)
        weight = (pos / pos.sum((0, 1), keepdim=True).clamp_min(1) +
                  neg / neg.sum((0, 1), keepdim=True).clamp_min(1)).float()
        active = (weight.sum((0, 1)) > 0).sum().clamp_min(1)
        err = (bce * weight).sum() / (2 * active)
        prob = torch.sigmoid(logits)
        measures = {"pheno_pos_p": (prob * pos).sum() / pos.sum().clamp_min(1),
                    "pheno_neg_p": (prob * neg).sum() / neg.sum().clamp_min(1)}
        return self._loss(err, u, genes >= 0, (result.basal, result.singles), **measures)
