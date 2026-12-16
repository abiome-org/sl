"""CILANTRO-SL (Hua, Haber & Jian Ma, bioRxiv Feb 2026) — Graph-Free Viability-Aware FiLM Model.

Strictly graph-free (zero PPI, STRING, GO, protein complexes, or curated paralog edges).
Implements the two-stage CILANTRO-SL architecture over full raw human perturbation/viability
modalities (Geneformer v2, Replogle K562 & RPE1 Perturb-seq, DepMap 26Q1 Chronos, GTEx
expression, and `HumanCellContext` cell-line multi-omics):
  - Stage 1 (`ViabilityFiLMEncoder`): Gated multi-prior FiLM conditioning of cell-line context
    and gene-in-cell omics by learned per-modality raw projections (`Linear + LayerNorm`, no
    lossy SVD compression) to predict cell-line-specific single-gene KO viability and produce
    penultimate viability embeddings `v(c, g)`.
  - Stage 2 (`CilantroSLNet`): Strictly symmetric pairwise SL + signed epistasis + polarity head
    combining `(v(c, A), v(c, B))`, low-rank bilinear interaction, predicted context viability,
    and leak-free pairwise perturbation/co-essentiality/compensation evidence.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from sl.features import (
    HumanCellContext,
    load_gene_embeddings,
    load_human_cell_context,
    load_perturb_matrices,
)

PAIR_SCALAR_DIM = 42
GENE_CELL_OMICS_DIM = 8
GENE_META_DIM = 10


def _unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(arr, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def _standardize_train_only(
    mat: np.ndarray,
    has_mask: np.ndarray,
    fit_mask: np.ndarray,
    clip: float = 6.0,
) -> np.ndarray:
    """Column-standardize `mat` strictly from `fit_mask & has_mask`, zeroing uncovered rows."""
    valid = fit_mask & has_mask
    if int(valid.sum()) >= 2:
        mu = mat[valid].mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        sd = np.maximum(mat[valid].std(axis=0, keepdims=True, dtype=np.float64), 1e-4).astype(np.float32)
    else:
        mu = np.zeros((1, mat.shape[1]), dtype=np.float32)
        sd = np.ones((1, mat.shape[1]), dtype=np.float32)
    out = np.clip((mat - mu) / sd, -clip, clip).astype(np.float32)
    out[~has_mask] = 0.0
    return out


def _centered_unit_rows(
    mat: np.ndarray,
    has_mask: np.ndarray,
    fit_mask: np.ndarray,
) -> np.ndarray:
    """Subtract training-orthogroup mean before unit-normalizing to sharpen cosine similarity."""
    valid = fit_mask & has_mask
    if int(valid.sum()) >= 2:
        mu = mat[valid].mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    else:
        mu = np.zeros((1, mat.shape[1]), dtype=np.float32)
    centered = mat - mu
    centered[~has_mask] = 0.0
    unit, _ = _unit_rows(centered)
    unit[~has_mask] = 0.0
    return unit


def _load_replogle(entry: dict[str, object], g2i: dict[str, int], n_slots: int) -> dict[str, np.ndarray]:
    """Load single-gene Replogle Perturb-seq matrix with compact row storage (slot 0 = empty)."""
    obs: pl.DataFrame = entry["obs"]  # type: ignore[assignment]
    var: pl.DataFrame = entry["var"]  # type: ignore[assignment]
    X = entry["X"]
    m_expr = (pl.col("pert_type") == "gene") & pl.col("gene_a").is_not_null()
    if "gene_b" in obs.columns:
        m_expr = m_expr & pl.col("gene_b").is_null()
    vrows = np.flatnonzero(obs.select(m_expr).to_series().to_numpy())
    ga = obs["gene_a"].to_list()
    rows: list[int] = []
    gs: list[str] = []
    for r in vrows:
        g = ga[int(r)]
        if g in g2i:
            rows.append(int(r))
            gs.append(g)

    x_sub = np.clip(
        np.nan_to_num(
            np.asarray(X[np.asarray(rows, dtype=np.int64)], dtype=np.float32),  # type: ignore[index]
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        -15.0,
        15.0,
    )
    uniq_g = sorted(set(gs))
    pmap = {g: i for i, g in enumerate(uniq_g)}
    grp = np.array([pmap[g] for g in gs], dtype=np.int32)
    m_pert = np.zeros((len(uniq_g), x_sub.shape[1]), dtype=np.float32)
    cnt = np.bincount(grp, minlength=len(uniq_g)).astype(np.float32)
    np.add.at(m_pert, grp, x_sub)
    m_pert /= np.maximum(cnt[:, None], 1.0)

    vgenes = var["gene"].to_list()
    vc: list[int] = []
    vcg: list[str] = []
    seen_c: set[str] = set()
    for ci, vg in enumerate(vgenes):
        if vg in g2i and vg not in seen_c:
            seen_c.add(vg)
            vc.append(ci)
            vcg.append(vg)
    m_clean = m_pert[:, np.asarray(vc, dtype=np.int64)]
    u_raw, _ = _unit_rows(m_clean)
    p_norm = np.linalg.norm(m_clean, axis=1).astype(np.float32)

    # Compact table: row 0 is reserved all-zeros for unperturbed genes.
    u_compact = np.zeros((len(uniq_g) + 1, m_clean.shape[1]), dtype=np.float32)
    u_compact[1:] = u_raw

    p_gidx = np.array([g2i[g] for g in uniq_g], dtype=np.int32)
    r_gidx = np.array([g2i[g] for g in vcg], dtype=np.int32)
    cov_p = np.zeros(n_slots, dtype=bool)
    cov_p[p_gidx] = True
    pert_row = np.full(n_slots, -1, dtype=np.int32)
    pert_row[p_gidx] = np.arange(len(uniq_g), dtype=np.int32)
    pert_row_1 = np.zeros(n_slots, dtype=np.int32)
    pert_row_1[p_gidx] = np.arange(1, len(uniq_g) + 1, dtype=np.int32)
    read_col = np.full(n_slots, -1, dtype=np.int32)
    read_col[r_gidx] = np.arange(len(vcg), dtype=np.int32)
    read_col_1 = np.zeros(n_slots, dtype=np.int32)
    read_col_1[r_gidx] = np.arange(1, len(vcg) + 1, dtype=np.int32)
    norm_full = np.zeros(n_slots, dtype=np.float32)
    norm_full[p_gidx] = p_norm
    return {
        "m_clean": m_clean,
        "u_compact": u_compact,
        "p_gidx": p_gidx,
        "r_gidx": r_gidx,
        "cov_p": cov_p,
        "pert_row": pert_row,
        "pert_row_1": pert_row_1,
        "read_col": read_col,
        "read_col_1": read_col_1,
        "norm": norm_full,
    }


def _chunked_dot(
    mat: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    mask: np.ndarray,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Memory-bounded exact row dot products over `mask` without materializing `(N, D)` arrays."""
    out = np.zeros(len(ia), dtype=np.float32)
    if mat.shape[1] == 0:
        return out
    idx = np.flatnonzero(mask)
    for s0 in range(0, len(idx), chunk_size):
        bi = idx[s0 : s0 + chunk_size]
        out[bi] = np.einsum("ij,ij->i", mat[ia[bi]], mat[ib[bi]], optimize=True)
    return out


class CilantroStore:
    """Strictly graph-free human perturbation, viability, and expression store (slot 0 = <UNK>)."""

    def __init__(self) -> None:
        emb_genes, raw_embs = load_gene_embeddings("human", ["geneformer_v2", "expr_gtex"])
        pm = load_perturb_matrices(["replogle2022_k562_gwps", "replogle2022_rpe1", "depmap_26q1"])
        univ: set[str] = set(emb_genes)
        for k in ("replogle2022_k562_gwps", "replogle2022_rpe1", "depmap_26q1"):
            e = pm.get(k)
            if e is None:
                continue
            obs = e["obs"]
            var = e["var"]
            if isinstance(obs, pl.DataFrame) and "gene_a" in obs.columns:
                univ.update(g for g in obs["gene_a"].to_list() if g)
            if isinstance(var, pl.DataFrame) and "gene" in var.columns:
                univ.update(g for g in var["gene"].to_list() if g)

        # Slot 0 is reserved for unknown/out-of-universe genes; real genes occupy 1..len(genes).
        self.genes = sorted(univ)
        self.g2i = {g: i + 1 for i, g in enumerate(self.genes)}
        self.n_slots = len(self.genes) + 1

        e_g2i = {g: i for i, g in enumerate(emb_genes)}
        er = np.array([e_g2i.get(g, -1) for g in self.genes], dtype=np.int32)
        ok = er >= 0
        ok_slots = np.flatnonzero(ok) + 1

        gf = np.zeros((self.n_slots, raw_embs["geneformer_v2"].shape[1]), dtype=np.float32)
        gf[ok_slots] = raw_embs["geneformer_v2"][er[ok]]
        self.gf, self.has_gf = _unit_rows(gf)

        gx = np.zeros((self.n_slots, raw_embs["expr_gtex"].shape[1]), dtype=np.float32)
        gx[ok_slots] = raw_embs["expr_gtex"][er[ok]]
        self.gx, self.has_gx = _unit_rows(gx)

        self.k562 = _load_replogle(pm["replogle2022_k562_gwps"], self.g2i, self.n_slots)
        self.rpe1 = _load_replogle(pm["replogle2022_rpe1"], self.g2i, self.n_slots)

        # DepMap 26Q1 gene x cell_line Chronos viability matrix
        dm_e = pm["depmap_26q1"]
        X_dm = np.asarray(dm_e["X"], dtype=np.float32)
        dm_var: pl.DataFrame = dm_e["var"]  # type: ignore[assignment]
        dm_obs: pl.DataFrame = dm_e["obs"]  # type: ignore[assignment]
        vg = dm_var["gene"].to_list()
        M_dm = X_dm.T.copy() if X_dm.shape[1] == len(vg) else X_dm.copy()
        M_dm[~np.isfinite(M_dm)] = np.nan
        n_lines = M_dm.shape[1]

        self.dm_raw = np.full((self.n_slots, n_lines), np.nan, dtype=np.float32)
        self.dm_imp = np.zeros((self.n_slots, n_lines), dtype=np.float32)
        self.dm_u_pear = np.zeros((self.n_slots, n_lines), dtype=np.float32)
        self.dm_stats = np.zeros((self.n_slots, 3), dtype=np.float32)
        self.has_dm = np.zeros(self.n_slots, dtype=bool)
        seen_dm: set[int] = set()
        for r_i, g in enumerate(vg):
            gi = self.g2i.get(g)
            if gi is None or gi in seen_dm:
                continue
            row = M_dm[r_i]
            if int(np.isfinite(row).sum()) >= 10:
                seen_dm.add(gi)
                mu = float(np.nanmean(row))
                sd = float(np.nanstd(row))
                mn = float(np.nanmin(row))
                imp = np.where(np.isfinite(row), row, mu).astype(np.float32)
                self.dm_raw[gi] = row
                self.dm_imp[gi] = imp
                self.dm_stats[gi] = (mu, sd, mn)
                rc = imp - imp.mean()
                rn = float(np.linalg.norm(rc))
                if rn > 1e-6:
                    self.dm_u_pear[gi] = rc / rn
                self.has_dm[gi] = True

        self.dm_model_ids: list[str] = [str(r or "").strip() for r in dm_obs["ModelID"].to_list()]
        self.dm_alias_to_col: dict[str, int] = {}
        for i, r in enumerate(dm_obs.iter_rows(named=True)):
            mid = str(r.get("ModelID") or "").strip()
            if mid:
                self.dm_alias_to_col[mid] = i
            for col in ("CellLineName", "StrippedCellLineName", "cell"):
                v = r.get(col)
                if v:
                    k = re.sub(r"[^A-Z0-9]", "", str(v).upper())
                    if k:
                        self.dm_alias_to_col.setdefault(k, i)
                        if k.startswith("NCI") and len(k) > 4:
                            self.dm_alias_to_col.setdefault(k[3:], i)
        self._dm_ctx_cache: dict[str, int] = {}

    def resolve_dm_cols(self, contexts: list[str]) -> np.ndarray:
        """Map context strings to DepMap column indices (`-1` if unmapped)."""
        out = np.full(len(contexts), -1, dtype=np.int32)
        for i, c in enumerate(contexts):
            ci = self._dm_ctx_cache.get(c)
            if ci is None:
                ci = -1
                if isinstance(c, str) and "|ACH-" in c:
                    ci = self.dm_alias_to_col.get(c.split("|")[1].strip(), -1)
                if ci < 0 and isinstance(c, str):
                    k = re.sub(r"[^A-Z0-9]", "", c.split("|")[0].upper())
                    ci = self.dm_alias_to_col.get(k, -1)
                    if ci < 0 and k.startswith("NCI") and len(k) > 4:
                        ci = self.dm_alias_to_col.get(k[3:], -1)
                self._dm_ctx_cache[c] = ci
            out[i] = ci
        return out


@dataclass
class GeneModalityBank:
    """Device-resident standardized full-raw modality tables (zero SVD compression)."""

    gf: torch.Tensor
    gx: torch.Tensor
    k562: torch.Tensor
    rpe1: torch.Tensor
    dm: torch.Tensor
    meta: torch.Tensor
    k562_row1: torch.Tensor
    rpe1_row1: torch.Tensor
    has_flags: torch.Tensor
    cell_state: torch.Tensor


class FoldFeaturePack:
    """CV3 leak-free train-orthogroup-fitted modality tables, cell context, and pair extractors."""

    def __init__(self, store: CilantroStore, tr_genes: set[str], device: torch.device) -> None:
        self.store = store
        self.device = device
        n_slots = store.n_slots

        fit_mask = np.zeros(n_slots, dtype=bool)
        for g in tr_genes:
            gi = store.g2i.get(g)
            if gi is not None:
                fit_mask[gi] = True
        self.fit_mask = fit_mask

        self.h_ctx: HumanCellContext = load_human_cell_context(tr_genes if len(tr_genes) >= 32 else None)

        # Full raw modality standardization strictly on training-orthogroup genes
        gf_std = _standardize_train_only(store.gf, store.has_gf, fit_mask)
        gx_std = _standardize_train_only(store.gx, store.has_gx, fit_mask)
        dm_std = _standardize_train_only(store.dm_imp, store.has_dm, fit_mask)

        def _std_compact_rep(rep: dict[str, np.ndarray]) -> np.ndarray:
            u = rep["u_compact"]
            n_rows = u.shape[0]
            has_r = np.zeros(n_rows, dtype=bool)
            has_r[1:] = True
            fit_r = np.zeros(n_rows, dtype=bool)
            fit_r[1:] = fit_mask[rep["p_gidx"]]
            return _standardize_train_only(u, has_r, fit_r)

        k562_std = _std_compact_rep(store.k562)
        rpe1_std = _std_compact_rep(store.rpe1)

        # Train-only scalar gene metadata (10d): DepMap stats (3), Replogle norms (2), coverage (5)
        dm_st_std = _standardize_train_only(store.dm_stats, store.has_dm, fit_mask)
        kn_log = np.log1p(store.k562["norm"])[:, None].astype(np.float32)
        rn_log = np.log1p(store.rpe1["norm"])[:, None].astype(np.float32)
        kn_std = _standardize_train_only(kn_log, store.k562["cov_p"], fit_mask)
        rn_std = _standardize_train_only(rn_log, store.rpe1["cov_p"], fit_mask)
        cov_flags = np.column_stack([
            store.has_gf,
            store.has_gx,
            store.k562["cov_p"],
            store.rpe1["cov_p"],
            store.has_dm,
        ]).astype(np.float32)
        meta_std = np.hstack([dm_st_std, kn_std, rn_std, cov_flags]).astype(np.float32)

        # Leak-free centered unit vectors & GLS-debiased co-essentiality for pairwise scalars
        self.gf_u_cent = _centered_unit_rows(store.gf, store.has_gf, fit_mask)
        self.gx_u_cent = _centered_unit_rows(store.gx, store.has_gx, fit_mask)

        fit_dm = fit_mask & store.has_dm
        if int(fit_dm.sum()) >= 4:
            line_mu = store.dm_imp[fit_dm].mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        else:
            line_mu = np.zeros((1, store.dm_imp.shape[1]), dtype=np.float32)
        dm_deb = store.dm_imp - line_mu
        dm_deb -= dm_deb.mean(axis=1, keepdims=True)
        dm_u_gls, _ = _unit_rows(dm_deb)
        dm_u_gls[~store.has_dm] = 0.0
        self.dm_u_gls = dm_u_gls

        # Train-perturbation-only Replogle readout co-regulation vectors (strictly CV3-safe)
        self.k562_read_u = self._build_train_readout_u(store.k562, fit_mask)
        self.rpe1_read_u = self._build_train_readout_u(store.rpe1, fit_mask)

        # Pre-align HumanCellContext per-gene omics tables to store slots for fast (cell, gene) lookup
        self.ex_gidx = np.full(n_slots, -1, dtype=np.int32)
        self.cn_gidx = np.full(n_slots, -1, dtype=np.int32)
        self.som_gidx = np.full(n_slots, -1, dtype=np.int32)
        for i, g in enumerate(store.genes):
            slot = i + 1
            self.ex_gidx[slot] = self.h_ctx.ex_g2i.get(g, -1)
            self.cn_gidx[slot] = self.h_ctx.cn_g2i.get(g, -1)
            self.som_gidx[slot] = self.h_ctx.som_g2i.get(g, -1)
        self.inact_u8: np.ndarray | None = (
            (self.h_ctx.inact.toarray() > 0).astype(np.uint8) if self.h_ctx.inact is not None else None
        )
        self.mut_u8: np.ndarray | None = (
            (self.h_ctx.mut.toarray() > 0).astype(np.uint8) if self.h_ctx.mut is not None else None
        )

        # Map DepMap cell lines to HumanCellContext rows for Stage 1 (cell, gene) viability pretraining
        dm_cols: list[int] = []
        hc_rows: list[int] = []
        for col_i, mid in enumerate(store.dm_model_ids):
            hr = self.h_ctx.alias_to_row.get(mid, 0)
            if hr > 0:
                dm_cols.append(col_i)
                hc_rows.append(hr)
        self.dm_to_hc_cols = np.asarray(dm_cols, dtype=np.int32)
        self.dm_to_hc_rows = np.asarray(hc_rows, dtype=np.int32)

        # Upload compact standardized modality tables to active device
        self.bank = GeneModalityBank(
            gf=torch.from_numpy(gf_std).to(device),
            gx=torch.from_numpy(gx_std).to(device),
            k562=torch.from_numpy(k562_std).to(device),
            rpe1=torch.from_numpy(rpe1_std).to(device),
            dm=torch.from_numpy(dm_std).to(device),
            meta=torch.from_numpy(meta_std).to(device),
            k562_row1=torch.from_numpy(store.k562["pert_row_1"].astype(np.int64)).to(device),
            rpe1_row1=torch.from_numpy(store.rpe1["pert_row_1"].astype(np.int64)).to(device),
            has_flags=torch.from_numpy(cov_flags).to(device),
            cell_state=torch.from_numpy(self.h_ctx.cell_state).to(device),
        )

        self.pf_mu = np.zeros((1, PAIR_SCALAR_DIM), dtype=np.float32)
        self.pf_sd = np.ones((1, PAIR_SCALAR_DIM), dtype=np.float32)

    @staticmethod
    def _build_train_readout_u(rep: dict[str, np.ndarray], fit_mask: np.ndarray) -> np.ndarray:
        """Unit-normalized transcript response vectors across training-orthogroup knockouts only."""
        tr_rows = np.flatnonzero(fit_mask[rep["p_gidx"]])
        n_read = rep["m_clean"].shape[1]
        if len(tr_rows) < 4 or n_read == 0:
            return np.zeros((n_read + 1, 0), dtype=np.float32)
        sub = rep["m_clean"][tr_rows].T.copy()  # (n_read, n_tr_pert)
        sub -= sub.mean(axis=1, keepdims=True)
        u, _ = _unit_rows(sub)
        out = np.zeros((n_read + 1, len(tr_rows)), dtype=np.float32)
        out[1:] = u
        return out

    def extract_gene_cell_omics(self, hc_rows: np.ndarray, g_slots: np.ndarray) -> np.ndarray:
        """Return `(N, 8)` gene-in-cell omics for aligned `(hc_rows, g_slots)` pairs."""
        n = len(g_slots)
        out = np.zeros((n, GENE_CELL_OMICS_DIM), dtype=np.float32)
        if n == 0:
            return out
        has_c = hc_rows > 0
        x0 = hc_rows - 1
        out[:, 6] = has_c.astype(np.float32)

        ei = self.ex_gidx[g_slots]
        ve = ei >= 0
        if ve.any():
            vi = np.flatnonzero(ve)
            e_idx = ei[vi]
            pan = self.h_ctx.ex_pan[e_idx]
            val = pan.copy()
            hc = x0[vi] >= 0
            if hc.any():
                hi = np.flatnonzero(hc)
                cv = self.h_ctx.ex_z[x0[vi[hi]], e_idx[hi]]
                ok = np.isfinite(cv)
                val[hi[ok]] = cv[ok]
            out[vi, 0] = val
            out[vi, 1] = val - pan
            out[vi, 7] = 1.0

        ci = self.cn_gidx[g_slots]
        vc = ci >= 0
        if vc.any():
            vi = np.flatnonzero(vc)
            c_idx = ci[vi]
            pan = self.h_ctx.cn_pan[c_idx]
            val = pan.copy()
            hc = x0[vi] >= 0
            if hc.any():
                hi = np.flatnonzero(hc)
                cv = self.h_ctx.cn_z[x0[vi[hi]], c_idx[hi]]
                ok = np.isfinite(cv)
                val[hi[ok]] = cv[ok]
            out[vi, 2] = val
            out[vi, 3] = val - pan

        if self.inact_u8 is not None and has_c.any():
            hi = np.flatnonzero(has_c)
            si = self.som_gidx[g_slots[hi]]
            ms = si >= 0
            if ms.any():
                mi = hi[ms]
                out[mi, 4] = self.inact_u8[x0[mi], si[ms]].astype(np.float32)
                if self.mut_u8 is not None:
                    out[mi, 5] = self.mut_u8[x0[mi], si[ms]].astype(np.float32)

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_gene_cell_omics_grid(self, hc_rows: np.ndarray, g_slots: np.ndarray) -> np.ndarray:
        """Return `(len(g_slots), len(hc_rows), 8)` gene-in-cell omics for Stage 1 batches."""
        bg, bc = len(g_slots), len(hc_rows)
        g_rep = np.repeat(g_slots, bc)
        c_rep = np.tile(hc_rows, bg)
        return self.extract_gene_cell_omics(c_rep, g_rep).reshape(bg, bc, GENE_CELL_OMICS_DIM)

    def compute_pair_scalars(
        self,
        ia: np.ndarray,
        ib: np.ndarray,
        dm_cols: np.ndarray,
    ) -> np.ndarray:
        """Compute 42 strictly graph-free, symmetric pairwise biological evidence scalars."""
        n = len(ia)
        if n == 0:
            return np.zeros((0, PAIR_SCALAR_DIM), dtype=np.float32)

        store = self.store
        n_slots = store.n_slots

        # Deduplicate unordered gene pairs for context-free cosines and directional compensation
        lo = np.minimum(ia, ib).astype(np.int64)
        hi = np.maximum(ia, ib).astype(np.int64)
        uniq_keys, inv = np.unique(lo * n_slots + hi, return_inverse=True)
        ua = (uniq_keys // n_slots).astype(np.int32)
        ub = (uniq_keys % n_slots).astype(np.int32)

        both_gf_b = store.has_gf[ua] & store.has_gf[ub]
        cos_gf = _chunked_dot(store.gf, ua, ub, both_gf_b)
        cos_gf_c = _chunked_dot(self.gf_u_cent, ua, ub, both_gf_b)

        both_gx_b = store.has_gx[ua] & store.has_gx[ub]
        cos_gx = _chunked_dot(store.gx, ua, ub, both_gx_b)
        cos_gx_c = _chunked_dot(self.gx_u_cent, ua, ub, both_gx_b)

        both_dm_b = store.has_dm[ua] & store.has_dm[ub]
        pear_dm = _chunked_dot(store.dm_u_pear, ua, ub, both_dm_b)
        gls_dm = _chunked_dot(self.dm_u_gls, ua, ub, both_dm_b)

        def _rep_pair(rep: dict[str, np.ndarray], read_u: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
            pa, pb = rep["pert_row_1"][ua], rep["pert_row_1"][ub]
            bp_b = (pa > 0) & (pb > 0)
            cos_p = _chunked_dot(rep["u_compact"], pa, pb, bp_b)

            ra, cb = rep["pert_row"][ua], rep["read_col"][ub]
            rb, ca = rep["pert_row"][ub], rep["read_col"][ua]
            mab = (ra >= 0) & (cb >= 0)
            mba = (rb >= 0) & (ca >= 0)
            dm_m = rep["m_clean"]
            vab = np.where(mab, dm_m[np.maximum(ra, 0), np.maximum(cb, 0)], 0.0)
            vba = np.where(mba, dm_m[np.maximum(rb, 0), np.maximum(ca, 0)], 0.0)
            has_c = mab | mba
            den = np.maximum(mab.astype(np.float32) + mba.astype(np.float32), 1.0)
            c_mean = (vab + vba) / den
            c_abs = (np.abs(vab) + np.abs(vba)) / den
            c_max = np.where(has_c, np.maximum(np.where(mab, vab, -1e9), np.where(mba, vba, -1e9)), 0.0)
            c_min = np.where(has_c, np.minimum(np.where(mab, vab, 1e9), np.where(mba, vba, 1e9)), 0.0)

            rca, rcb = rep["read_col_1"][ua], rep["read_col_1"][ub]
            br_b = (rca > 0) & (rcb > 0) & (read_u.shape[1] > 0)
            cos_r = _chunked_dot(read_u, rca, rcb, br_b)
            feats = [
                bp_b.astype(np.float32),
                cos_p,
                has_c.astype(np.float32),
                c_mean,
                c_max,
                c_min,
                c_abs,
                br_b.astype(np.float32),
                cos_r,
            ]
            return feats, cos_p, cos_r

        rk, cos_pk, cos_rk = _rep_pair(store.k562, self.k562_read_u)
        rr, _, _ = _rep_pair(store.rpe1, self.rpe1_read_u)

        uniq_cf_free = np.column_stack([
            both_gf_b.astype(np.float32),
            cos_gf,
            cos_gf_c,
            both_gx_b.astype(np.float32),
            cos_gx,
            cos_gx_c,
            both_dm_b.astype(np.float32),
            pear_dm,
            gls_dm,
            np.maximum(gls_dm, 0.0) ** 2,
            np.minimum(gls_dm, 0.0) ** 2,
            gls_dm * cos_gx_c,
            gls_dm * cos_gf_c,
            *rk,
            *rr,
            cos_pk * gls_dm,
            cos_rk * gls_dm,
            cos_gf_c * cos_gx_c,
        ]).astype(np.float32)

        # Cell-line-specific DepMap Chronos pair features (8d, strictly symmetric)
        dm_cell = np.zeros((n, 8), dtype=np.float32)
        both_dm_n = store.has_dm[ia] & store.has_dm[ib]
        if both_dm_n.any():
            vi = np.flatnonzero(both_dm_n)
            ga_v, gb_v = ia[vi], ib[vi]
            pan_a = store.dm_stats[ga_v, 0]
            pan_b = store.dm_stats[gb_v, 0]
            va = pan_a.copy()
            vb = pan_b.copy()
            dc = dm_cols[vi]
            has_dc = dc >= 0
            if has_dc.any():
                hi = np.flatnonzero(has_dc)
                ca = store.dm_raw[ga_v[hi], dc[hi]]
                cb = store.dm_raw[gb_v[hi], dc[hi]]
                oka, okb = np.isfinite(ca), np.isfinite(cb)
                va[hi[oka]] = ca[oka]
                vb[hi[okb]] = cb[okb]
                dm_cell[vi[hi], 0] = (oka & okb).astype(np.float32)
            da = va - pan_a
            db = vb - pan_b
            dm_cell[vi, 1] = np.minimum(va, vb)
            dm_cell[vi, 2] = 0.5 * (va + vb)
            dm_cell[vi, 3] = np.abs(va - vb)
            dm_cell[vi, 4] = np.clip(va * vb, -6.0, 6.0)
            dm_cell[vi, 5] = np.minimum(da, db)
            dm_cell[vi, 6] = 0.5 * (da + db)
            dm_cell[vi, 7] = np.abs(da - db)

        out = np.hstack([uniq_cf_free[inv], dm_cell]).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=6.0, neginf=-6.0)

    def fit_pair_scaler(self, pf_train: np.ndarray) -> None:
        if len(pf_train) >= 2:
            self.pf_mu = pf_train.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.pf_sd = np.maximum(pf_train.std(axis=0, keepdims=True, dtype=np.float64), 1e-4).astype(np.float32)

    def transform_pair_scalars(self, pf: np.ndarray) -> np.ndarray:
        return np.clip((pf - self.pf_mu) / self.pf_sd, -6.0, 6.0).astype(np.float32)

    def extract_pair_arrays(
        self,
        df: pl.DataFrame,
        *,
        fit_scaler: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract gene slots, context rows, standardized pair scalars, cell omics, and per-gene omics.

        Only reads `gene_a`, `gene_b`, and `context` (strictly CV3-safe for `te_df`).
        """
        ga = df["gene_a"].to_list()
        gb = df["gene_b"].to_list()
        ctxs = df["context"].to_list()
        ia = np.array([self.store.g2i.get(g, 0) for g in ga], dtype=np.int32)
        ib = np.array([self.store.g2i.get(g, 0) for g in gb], dtype=np.int32)
        hc_rows = self.h_ctx.resolve_rows(ctxs)
        dm_cols = self.store.resolve_dm_cols(ctxs)

        pf_raw = self.compute_pair_scalars(ia, ib, dm_cols)
        if fit_scaler:
            self.fit_pair_scaler(pf_raw)
        pf = self.transform_pair_scalars(pf_raw)

        cf_pair, _ = self.h_ctx.extract_pair_features(ctxs, ga, gb)
        omics_a = self.extract_gene_cell_omics(hc_rows, ia)
        omics_b = self.extract_gene_cell_omics(hc_rows, ib)
        return ia, ib, hc_rows, pf, cf_pair.astype(np.float32), omics_a, omics_b


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (CILANTRO-SL `film.py`): residual-centered gamma(z)*x + beta(z)."""

    def __init__(self, primary_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.cond_gen = nn.Linear(cond_dim, primary_dim * 2)
        nn.init.zeros_(self.cond_gen.weight)
        nn.init.zeros_(self.cond_gen.bias)

    def forward(self, primary_input: torch.Tensor, cond_input: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.cond_gen(cond_input).chunk(2, dim=-1)
        return primary_input * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta


class _RawModalityProj(nn.Module):
    """Full-raw modality projection (`Dropout -> Linear -> LayerNorm -> SiLU`) without SVD compression."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.fc(self.drop(x))))


class ViabilityFiLMEncoder(nn.Module):
    """Stage 1 CILANTRO-SL gated multi-prior FiLM viability encoder (`FiLMNetTwoRepr` architecture)."""

    def __init__(
        self,
        d_gf: int,
        d_gx: int,
        d_k562: int,
        d_rpe1: int,
        d_dm: int,
        d_cell_state: int = HumanCellContext.STATE_DIM,
        d_hidden: int = 256,
        d_viab: int = 128,
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.d_viab = d_viab

        # Learned per-modality full-raw input projections (no SVD crush)
        self.proj_gf = _RawModalityProj(d_gf, 128, dropout=0.15)
        self.proj_gx = _RawModalityProj(d_gx, 64, dropout=0.10)
        self.proj_k562 = _RawModalityProj(d_k562, 128, dropout=0.30)
        self.proj_rpe1 = _RawModalityProj(d_rpe1, 128, dropout=0.30)
        self.proj_dm = _RawModalityProj(d_dm, 128, dropout=0.20)
        self.proj_meta = _RawModalityProj(GENE_META_DIM, 64, dropout=0.05)

        d_ctx_in = d_cell_state + GENE_CELL_OMICS_DIM
        self.ctx_enc = nn.Sequential(
            nn.LayerNorm(d_ctx_in),
            nn.Linear(d_ctx_in, d_hidden),
            nn.SiLU(),
            nn.LayerNorm(d_hidden),
        )

        # Upstream FiLMNetTwoRepr-style gated per-modality FiLM conditioning
        self._branch_dims = (128, 64, 128, 128, 128, 64)
        self.films = nn.ModuleList([FiLMLayer(d_hidden, dm) for dm in self._branch_dims])
        self.gates = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in self._branch_dims])
        for gate in self.gates:
            nn.init.normal_(gate.weight, mean=0.0, std=1e-3)
            nn.init.constant_(gate.bias, -1.5)

        self.gene_fuse = nn.Sequential(
            nn.LayerNorm(sum(self._branch_dims)),
            nn.Linear(sum(self._branch_dims), d_hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d_hidden, d_hidden),
        )

        self.viab_norm = nn.LayerNorm(d_hidden)
        self.viab_res = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d_hidden, d_hidden),
        )
        # Penultimate viability embedding (`x_temp` in upstream `net_layers.py`)
        self.viab_proj = nn.Linear(d_hidden, d_viab)
        self.viab_out_norm = nn.LayerNorm(d_viab)

        # Stage 1 readout heads: context-specific (Chronos, Chronos_delta) + non-leaking auxiliaries
        self.viab_head = nn.Linear(d_viab, 2)
        self.aux_dm_stats_head = nn.Sequential(
            nn.LayerNorm(128 + 64 + 128 + 128),
            nn.Linear(128 + 64 + 128 + 128, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )
        self.aux_rep_norm_head = nn.Sequential(
            nn.LayerNorm(128 + 64),
            nn.Linear(128 + 64, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def raw_projection_parameters(self) -> list[nn.Parameter]:
        mods = (self.proj_gf, self.proj_gx, self.proj_k562, self.proj_rpe1, self.proj_dm)
        return [p for m in mods for p in m.parameters()]

    def encode_gene_modalities(
        self,
        bank: GeneModalityBank,
        gene_slots: torch.Tensor,
        *,
        dm_override: torch.Tensor | None = None,
        drop_dm_prob: float = 0.0,
        modality_dropout: float = 0.0,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Project full raw modalities for a unique set of genes with optional modality dropout."""
        u = gene_slots.shape[0]
        device = gene_slots.device
        flags = bank.has_flags[gene_slots]  # (U, 5): gf, gx, k562, rpe1, dm

        m_gf = flags[:, 0:1]
        m_gx = flags[:, 1:2]
        m_k5 = flags[:, 2:3]
        m_rp = flags[:, 3:4]
        m_dm = flags[:, 4:5]

        if self.training and modality_dropout > 0.0:
            keep = (torch.rand((u, 4), device=device) >= modality_dropout).float()
            # Keep at least one available modality active per gene when possible
            any_keep = (keep * flags[:, :4]).sum(dim=1, keepdim=True) > 0
            keep = torch.where(any_keep, keep, torch.ones_like(keep))
            m_gf = m_gf * keep[:, 0:1]
            m_gx = m_gx * keep[:, 1:2]
            m_k5 = m_k5 * keep[:, 2:3]
            m_rp = m_rp * keep[:, 3:4]

        if self.training and drop_dm_prob > 0.0:
            m_dm = m_dm * (torch.rand((u, 1), device=device) >= drop_dm_prob).float()

        e_gf = self.proj_gf(bank.gf[gene_slots]) * m_gf
        e_gx = self.proj_gx(bank.gx[gene_slots]) * m_gx

        # Project compact Replogle tables only on covered rows to avoid wasted compute on zeros
        k_rows = bank.k562_row1[gene_slots]
        e_k5 = torch.zeros((u, 128), dtype=e_gf.dtype, device=device)
        k_act = (k_rows > 0) & (m_k5[:, 0] > 0.5)
        if k_act.any():
            e_k5[k_act] = self.proj_k562(bank.k562[k_rows[k_act]])

        r_rows = bank.rpe1_row1[gene_slots]
        e_rp = torch.zeros((u, 128), dtype=e_gf.dtype, device=device)
        r_act = (r_rows > 0) & (m_rp[:, 0] > 0.5)
        if r_act.any():
            e_rp[r_act] = self.proj_rpe1(bank.rpe1[r_rows[r_act]])

        dm_in = bank.dm[gene_slots] if dm_override is None else dm_override
        e_dm = self.proj_dm(dm_in) * m_dm

        meta_in = bank.meta[gene_slots]
        if dm_override is not None or drop_dm_prob > 0.0:
            # Exclude DepMap summary stats during Stage 1 viability pretraining
            meta_in = meta_in.clone()
            meta_in[:, :3] = 0.0
            meta_in[m_dm[:, 0] < 0.5, 9] = 0.0
        m_meta = (gene_slots > 0).float().unsqueeze(-1)
        e_meta = self.proj_meta(meta_in) * m_meta

        masks = torch.cat([m_gf, m_gx, m_k5, m_rp, m_dm, m_meta], dim=-1)
        return (e_gf, e_gx, e_k5, e_rp, e_dm, e_meta), masks

    def modulate_viability(
        self,
        embs: tuple[torch.Tensor, ...],
        masks: torch.Tensor,
        cell_state: torch.Tensor,
        gene_omics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply gated multi-prior FiLM to `(cell_state, gene_omics)` -> `(viab_emb, viab_pred)`."""
        h_ctx = self.ctx_enc(torch.cat([cell_state, gene_omics], dim=-1))
        h = h_ctx
        for idx, (film_layer, gate_layer, emb) in enumerate(zip(self.films, self.gates, embs, strict=True)):
            g = torch.sigmoid(gate_layer(h_ctx)) * masks[:, idx : idx + 1]
            h = h + g * film_layer(h_ctx, emb)

        h = self.viab_norm(h + self.gene_fuse(torch.cat(embs, dim=-1)))
        h = h + self.viab_res(h)
        viab_emb = self.viab_out_norm(self.viab_proj(h))
        viab_pred = self.viab_head(F.silu(viab_emb))
        return viab_emb, viab_pred


class CilantroSLNet(nn.Module):
    """Complete two-stage CILANTRO-SL network (Stage 1 FiLM viability encoder + Stage 2 pair head)."""

    def __init__(
        self,
        d_gf: int,
        d_gx: int,
        d_k562: int,
        d_rpe1: int,
        d_dm: int,
        d_pair: int = PAIR_SCALAR_DIM,
        d_ctx_pair: int = HumanCellContext.PAIR_DIM,
        d_cell_state: int = HumanCellContext.STATE_DIM,
        d_viab: int = 128,
        bilin_k: int = 24,
        bilin_rank: int = 16,
    ) -> None:
        super().__init__()
        self.viab_enc = ViabilityFiLMEncoder(
            d_gf=d_gf,
            d_gx=d_gx,
            d_k562=d_k562,
            d_rpe1=d_rpe1,
            d_dm=d_dm,
            d_cell_state=d_cell_state,
            d_hidden=256,
            d_viab=d_viab,
        )
        self.bilin_k = bilin_k
        self.bilin_rank = bilin_rank
        self.bilin_p = nn.Linear(d_viab, bilin_k * bilin_rank, bias=False)
        self.bilin_q = nn.Linear(d_viab, bilin_k * bilin_rank, bias=False)

        d_cf = d_ctx_pair + d_cell_state
        # 3*d_viab (sum, |diff|, prod) + 1 (cos) + bilin_k + 8 (pred viab pair) + d_pair + d_cf
        in_d = 3 * d_viab + 1 + bilin_k + 8 + d_pair + d_cf
        self.pair_in = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 256),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.pair_res = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(256, 256),
        )
        self.pair_ctx_film = FiLMLayer(256, d_cf)
        self.pair_out = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 3),  # [logit_sl, pred_epi, logit_polarity]
        )

    def pair_head_parameters(self) -> list[nn.Parameter]:
        mods = (self.bilin_p, self.bilin_q, self.pair_in, self.pair_res, self.pair_ctx_film, self.pair_out)
        return [p for m in mods for p in m.parameters()]

    def forward_pair(
        self,
        bank: GeneModalityBank,
        ia: torch.Tensor,
        ib: torch.Tensor,
        hc_rows: torch.Tensor,
        omics_a: torch.Tensor,
        omics_b: torch.Tensor,
        pf: torch.Tensor,
        cf_pair: torch.Tensor,
        *,
        modality_dropout: float = 0.0,
    ) -> torch.Tensor:
        """Strictly symmetric forward pass for gene pairs `(ia, ib)` in cell contexts `hc_rows`."""
        bsz = ia.shape[0]
        uniq_g, inv = torch.unique(torch.cat([ia, ib], dim=0), return_inverse=True)
        inv_a = inv[:bsz]
        inv_b = inv[bsz:]

        u_embs, u_masks = self.viab_enc.encode_gene_modalities(
            bank, uniq_g, modality_dropout=modality_dropout
        )
        # Gather gene modality projections for both endpoints in one batched FiLM pass
        inv_ab = torch.cat([inv_a, inv_b], dim=0)
        ab_embs = tuple(e[inv_ab] for e in u_embs)
        ab_masks = u_masks[inv_ab]

        c_state = bank.cell_state[hc_rows]
        ab_c_state = torch.cat([c_state, c_state], dim=0)
        ab_omics = torch.cat([omics_a, omics_b], dim=0)

        v_ab, viab_ab = self.viab_enc.modulate_viability(ab_embs, ab_masks, ab_c_state, ab_omics)
        va, vb = v_ab[:bsz], v_ab[bsz:]
        vh_a, vh_b = viab_ab[:bsz], viab_ab[bsz:]

        # Symmetric predicted single-gene viability pair features (8d)
        va0, vb0 = vh_a[:, 0], vh_b[:, 0]
        va1, vb1 = vh_a[:, 1], vh_b[:, 1]
        viab_pair = torch.stack(
            [
                torch.minimum(va0, vb0),
                0.5 * (va0 + vb0),
                torch.abs(va0 - vb0),
                torch.clamp(va0 * vb0, -6.0, 6.0),
                torch.minimum(va1, vb1),
                0.5 * (va1 + vb1),
                torch.abs(va1 - vb1),
                torch.clamp(va1 * vb1, -6.0, 6.0),
            ],
            dim=-1,
        )

        # Strictly symmetric low-rank bilinear interaction
        pa = self.bilin_p(va).view(bsz, self.bilin_k, self.bilin_rank)
        qa = self.bilin_q(va).view(bsz, self.bilin_k, self.bilin_rank)
        pb = self.bilin_p(vb).view(bsz, self.bilin_k, self.bilin_rank)
        qb = self.bilin_q(vb).view(bsz, self.bilin_k, self.bilin_rank)
        bil = (0.5 / math.sqrt(self.bilin_rank)) * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1))

        cos_v = F.cosine_similarity(va, vb, dim=-1, eps=1e-6).unsqueeze(-1)
        cf = torch.cat([cf_pair, c_state], dim=-1)
        sym = torch.cat([0.5 * (va + vb), torch.abs(va - vb), va * vb, cos_v, bil, viab_pair, pf, cf], dim=-1)

        h = self.pair_in(sym)
        h = h + self.pair_res(h)
        h = h + 0.5 * self.pair_ctx_film(h, cf)
        return self.pair_out(h)
