"""Observation links from the same latent states and scalar potential."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import PrincipiaConfig
from .cores import (
    CoreOutput,
    MoriZwanzigCore,
    basal_set,
    epistasis,
    pair_set,
    rollout_groups,
    rollout_slot_impacts,
    rollout_tile_epistasis,
    single_set,
)
from .encoder import BioEncoder, sigreg_u

if TYPE_CHECKING:
    from .corpus import (
        EvoTileBatch,
        HoursBatch,
        PhenoBatch,
        PpiTileBatch,
        PureBioStore,
        SomaticTileBatch,
        ViabBatch,
    )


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
    def __init__(self, cfg: PrincipiaConfig, store: PureBioStore):
        super().__init__()
        self.cfg = cfg
        self.encoder = BioEncoder(
            cfg, store.modalities.values(), observed_species=[sp not in cfg.exclude_species for sp in store.species_names],
            n_species=len(store.species_names), n_cohorts=store.n_cohorts + 1,
            branches_by_clade=store.branches_by_clade_id,
        )
        with torch.no_grad():
            self.encoder.cohort.weight[-1].zero_()
            if not store.cells.has_training_profiles:
                self.encoder.dosage_film.weight.zero_()
                self.encoder.cell_out.weight.zero_()
                self.encoder.cell_out.bias.zero_()
        self.core = MoriZwanzigCore(cfg)

    @property
    def device(self) -> torch.device:
        return self.encoder.prototypes.device

    def tensor(self, value, dtype=None) -> Tensor:
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def cell_inputs(self, store: PureBioStore, cell, species, cohort):
        panel, _, inverse, dosage = store.cells.panels(np.asarray(torch.as_tensor(cell).cpu()))
        if not (panel >= 0).any():
            panel, dosage = panel[:, :0], dosage[:, :0]
        return self.tensor(species), self.tensor(cohort), self.tensor(panel), self.tensor(dosage), self.tensor(inverse)

    def cell_slots(self, store: PureBioStore, cell, species, cohort, *, keep=None) -> Tensor:
        return self.encoder.cell_slots(*self.cell_inputs(store, cell, species, cohort), keep=keep)

    def dosage_ops(self, store: PureBioStore, cell, genes, u: Tensor) -> Tensor:
        dosage, has_dosage = store.cells.dosages(np.asarray(torch.as_tensor(cell).cpu()),
                                                 np.asarray(torch.as_tensor(genes).cpu()))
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
        self.branch_beta = nn.Embedding(enc.total_branches, 1)
        self.clade_beta_bias = nn.Embedding(n_clades, 2)
        for link in (self.viab_beta, self.viab_bias, self.som_beta_bias, self.ppi_beta,
                     self.branch_beta, self.clade_beta_bias):
            nn.init.zeros_(link.weight)
        if pancan is not None:
            nn.init.zeros_(self.som_beta_bias.weight[pancan["cohort_id"], :1])
        if cfg.hours_readout != "jepa_only":
            self.gene_query = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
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
        n = min(self.model.cfg.commutativity_pairs, len(valid) if valid is not None else len(a))
        if n == 0:
            return a.new_zeros(())
        if valid is not None:
            idx = (torch.rand_like(valid, dtype=torch.float32) + valid.float()).topk(n).indices
            active = valid[idx]
            if len(valid) != len(a):
                # Draw in the original order to preserve the random stream. Only
                # supported double states exist in the compact evolutionary tile.
                idx = (valid.cumsum(0)[idx] - 1).clamp_min(0)
        else:
            idx = torch.randperm(a.shape[0], device=a.device)[:n]
        forward, reverse = rollout_groups(core, (za[idx], zb[idx]), (single_set(b[idx]), single_set(a[idx])),
                                          k_steps, k_grad)
        ab, ba = forward.Z_final.float(), reverse.Z_final.float()
        simultaneous = zab[idx].float()
        err = ((ab - simultaneous).square() + (ba - simultaneous).square() +
               (ab - ba).square()).mean((-1, -2)) / 3
        if valid is None:
            return err.mean()
        return (err * active).sum() / active.sum().clamp_min(1)

    def hours(self, store: PureBioStore, batch: HoursBatch, k_steps: int, k_grad: int) -> LossOutput:
        model = self.model
        enc, cfg, core, to = model.encoder, model.cfg, model.core, model.tensor
        gene = to(batch.pert_gene, torch.long)
        mode = to(batch.pert_mode, torch.long)
        keep = enc.modality_keep()
        raw = enc.gene_ops(gene, keep=keep)
        pert = model.dosage_ops(store, batch.cell_idx, batch.pert_gene, raw)
        pert = pert + enc.mode_emb(mode).to(pert.dtype)
        if bool((batch.pert_gene_b >= 0).any()):
            gene_b = to(batch.pert_gene_b, torch.long)
            pert_b = model.dosage_ops(store, batch.cell_idx, batch.pert_gene_b, enc.gene_ops(gene_b, keep=keep))
            pert_b = pert_b + enc.mode_emb(mode).to(pert.dtype)
            active = pair_set(pert, pert_b, (gene_b >= 0) & (gene_b != gene), gene >= 0)
        else:
            active = single_set(pert, gene >= 0)
        cell_inputs = model.cell_inputs(store, batch.cell_idx, batch.species_id, batch.cohort_id)
        z0 = enc.cell_slots(*cell_inputs, keep=keep)
        response, basal = rollout_groups(core, (z0, z0), (active, basal_set(z0)), k_steps, k_grad)
        observed, mask = to(batch.delta_x, torch.float32), to(batch.readout_mask, torch.bool)
        readout_genes = to(batch.readout_genes, torch.long)
        mask = mask & (readout_genes >= 0)
        observed = torch.where(mask, observed, 0)
        err = observed.new_zeros(())
        measures = {}
        if self.teacher is not None:
            # The loader already has the readout IDs on CPU. Share their index across both encoders.
            ids, inverse = torch.unique(batch.readout_genes.long(), return_inverse=True)
            unique_readout, inverse_readout = to(ids), to(inverse)
        if cfg.hours_readout != "jepa_only":
            chosen, chosen_mask = select_readouts(observed, mask, cfg.top_readout, cfg.random_readout)
            if self.teacher is not None and chosen.shape == readout_genes.shape:
                unique_chosen, inverse_chosen = unique_readout, inverse_readout.gather(-1, chosen)
            else:
                chosen_genes = readout_genes.gather(-1, chosen)
                unique_chosen, inverse_chosen = torch.unique(chosen_genes, return_inverse=True)
            if self.training and unique_chosen.numel() >= 8192:
                ops_unique = torch.cat([
                    checkpoint(enc.gene_ops, chunk, keep=keep, use_reentrant=False)
                    for chunk in unique_chosen.split(4096)
                ])
            else:
                ops_unique = enc.gene_ops(unique_chosen, keep=keep)
            query_ops = ops_unique[inverse_chosen]
            queries = self.gene_query(query_ops)
            delta = (response.Z_final - basal.Z_final).mean(-2).to(queries.dtype)
            pred = (queries @ delta.unsqueeze(-1)).squeeze(-1).float() / cfg.d_model ** 0.5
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
                features = self.teacher.gene_codes(unique_readout)
                change = (features[inverse_readout] * observed.to(features.dtype).unsqueeze(-1)).sum(1)
                change = change / mask.sum(-1, keepdim=True).clamp_min(1).sqrt().to(change.dtype)
                z_post = self.teacher.cell_slots(*cell_inputs, change=change)
            valid = mask.any(-1)
            jepa = (response.Z_final.float() - z_post.float()).square().mean((-1, -2))
            err = err + (jepa * valid).sum() / valid.sum().clamp_min(1)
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
            z0 = model.cell_slots(store, batch.cell_idx[::cols], batch.species_id[::cols],
                                  batch.cohort_id[::cols], keep=keep)
        else:
            a = model.dosage_ops(store, batch.cell_idx, batch.gene_a, raw)
            z0 = model.cell_slots(store, batch.cell_idx, batch.species_id, batch.cohort_id, keep=keep)
        if bool((batch.pert_mode >= 0).any()):
            # Monotherapy screens perturb the drug's single split-0 target in drug mode.
            mode = to(batch.pert_mode, torch.long)
            a = a + torch.where(mode[:, None] >= 0, enc.mode_emb(mode.clamp_min(0)).to(a.dtype), 0)
        if paired:
            gb = to(batch.gene_b, torch.long)
            ub = enc.gene_ops(gb, keep=keep)
            b = model.dosage_ops(store, batch.cell_idx, batch.gene_b, ub)
            distinct = is_pair & (gb >= 0) & (gb != ga)
            sets = (basal_set(z0), single_set(a), single_set(b, distinct), pair_set(a, b, distinct))
            outputs = rollout_groups(core, (z0,) * 4, sets, k_steps, k_grad)
            p0, pa, pb, pab = (out.phi_final for out in outputs)
            delta = torch.where(is_pair, torch.where(distinct, epistasis(pab, pa, pb, p0), 0), pa - p0)
        else:
            single_z0 = z0.repeat_interleave(block[1], 0) if block else z0
            basal, single = rollout_groups(core, (z0, single_z0), (basal_set(z0), single_set(a)),
                                          k_steps, k_grad)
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
            _, za, zb, zab = (out.Z_final for out in outputs)
            comm = self._commute(a, b, za, zb, zab, k_steps, k_grad, distinct)
            measures["commutativity"] = comm
            err = err + cfg.commutativity_weight * comm
        valid = ga[:len(raw)] >= 0
        if paired:
            raw, valid = torch.cat((raw, ub)), torch.cat((valid, (gb >= 0) & is_pair))
        return self._loss(err, raw, valid, outputs, **measures)

    def somatic_prediction(self, delta: Tensor, cohort: Tensor) -> Tensor:
        raw_beta, bias = self.som_beta_bias(cohort.long()).float().unbind(-1)
        beta = torch.where(self.somatic_signed[cohort], raw_beta, F.softplus(raw_beta))
        return beta * delta + bias

    def somatic(self, batch: SomaticTileBatch, k_steps: int, k_grad: int) -> LossOutput:
        enc, cfg, core, to = self.model.encoder, self.model.cfg, self.model.core, self.model.tensor
        tiles = to(batch.tile_idx, torch.long)
        ga, gb = to(batch.pair_i, torch.long), to(batch.pair_j, torch.long)
        cohorts, genes = to(batch.cohort_id, torch.long), to(batch.genes, torch.long)
        z0, u = enc.somatic_slots(cohorts), enc.gene_ops(genes)
        result = rollout_tile_epistasis(core, z0, u, ga, gb, k_steps, k_grad, tile_idx=tiles)
        pred = self.somatic_prediction(result.delta2_phi, cohorts[tiles])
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
        beta = F.softplus(self.branch_beta(enc.branch_flat_index(clade, branch)).float())
        active = batch.cond_dw_mask
        selected = to(active.nonzero(as_tuple=True)[0], torch.long)
        if selected.numel():
            # Onset needs only singles. Simulate doubles only for measured rate contrasts.
            ia, ib = ga[selected], gb[selected]
            tile = rollout_tile_epistasis(core, z0, u, ia, ib, k_steps, k_grad)
            delta_phi = tile.delta_phi
            basal, singles = tile.basal, tile.singles
            single_slots = singles.Z_final.unflatten(0, u.shape[:2])
            delta_z = single_slots - basal.Z_final[:, None]
            outputs = (basal, singles, tile.doubles)
            # Loss of A conditions B's rate. The reverse contrast may be unobserved.
            a, b = beta * delta_phi[:, ia], beta * delta_phi[:, ib]
            interaction = beta * tile.delta2_phi
            directions = torch.stack((log_kimura(b + interaction) - log_kimura(b),
                                      log_kimura(a + interaction) - log_kimura(a)), dim=-1).mean(0)
            support = to(batch.cond_dw_support, torch.float32)[selected]
            # Preserve total pair weight while keeping opposite directional errors distinct.
            weight = support / support.sum(-1, keepdim=True).sqrt()
            cond_err = masked_huber(directions, to(batch.cond_dw_target, torch.float32)[selected], weight)
            if cfg.use_commutativity_loss:
                comm = self._commute(
                    u[:, ia].flatten(0, 1), u[:, ib].flatten(0, 1),
                    single_slots[:, ia].flatten(0, 1), single_slots[:, ib].flatten(0, 1),
                    tile.doubles.Z_final, k_steps, k_grad, to(active, torch.bool).repeat(len(branch)))
        else:
            impacts = rollout_slot_impacts(core, z0, u, k_steps, k_grad)
            delta_phi, delta_z = impacts.delta_phi, impacts.delta_z
            outputs = (impacts.basal, impacts.singles)
            cond_err = delta_phi.new_zeros(())
            comm = delta_phi.new_zeros(())

        y = to(batch.branch_omega, torch.float32)
        omega_valid = to(batch.omega_mask, torch.bool) & torch.isfinite(y)
        omega_err = masked_huber(log_kimura(beta * delta_phi), y, omega_valid)

        # Compare single-KO slot responses within each branch, then average over branches.
        with torch.autocast(delta_z.device.type, enabled=False):
            unit = F.normalize(delta_z.flatten(-2).float(), dim=-1)
            mean_cos = torch.bmm(unit, unit.transpose(1, 2)).mean(0)[ga, gb]
        raw_scale, bias = self.clade_beta_bias(clade[0]).float().unbind()
        onset = F.softplus(raw_scale) * mean_cos + bias
        onset_err = masked_huber(onset, to(batch.onset_coloss_target, torch.float32), to(batch.onset_coloss_mask, torch.bool))
        err = omega_err + cond_err + onset_err
        measures = {"omega": omega_err, "conditional_rate": cond_err, "onset": onset_err}
        if cfg.use_commutativity_loss:
            measures["commutativity"] = comm
            err = err + cfg.commutativity_weight * comm
        return self._loss(err, ops, genes >= 0, outputs, **measures)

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
