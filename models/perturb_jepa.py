"""Perturb-JEPA: Non-Token Cell-State Perturbation JEPA with Iterative Latent
Equilibration Rollout, Compositional Epistasis, and Verifiable Latent GRPO RL.

Architecture:
  1. ID-free universal gene encoder u_g over protein evolution (ESM-C 6B),
     3D structure (SaProt 1B), biochemical text (Qwen3-4B / Harrier / MedCPT),
     GO/domain semantics, and physical interactome embeddings.
  2. Non-token continuous cell state Z in R^{M x d} (M=24 functional machinery slots).
  3. Weight-tied Iterative Latent Equilibration Rollout R_K(Z, u_g) with
     Differential Self-Attention + Triangular Pathway Interaction updates.
  4. Stage 1 (Self-Supervised Perturbation JEPA Pretraining — zero SL labels):
     Trains R_K against EMA target latents of observed single- and double-gene
     perturbation responses across Replogle K562/RPE1/Nadig, X-Atlas/Orion,
     ViPerturb, LINCS L1000, Norman double-Perturb-seq, Kemmeren Deleteome,
     Hughes Rosetta, DepMap 26Q1, DEMETER2, ProjectScore, YeastPhenome, and
     Rodriguez-Lopez phenomics, plus VICReg, idempotence, and commutativity.
  5. Stage 2 (Zero-SL-Label Compositional Bridge): evaluates pure single-perturbation
     compositional dynamics + observational expression-to-dependency bridges before
     seeing any combinatorial SL label.
  6. Stage 3 (Compositional Epistasis Supervised Training): computes non-additive
     latent epistasis dZ_epi = Z_AB - (Z_A + Z_B - Z_0) + viability energy curvature
     + direct causal perturbation bridges, trained with fitness-matched hard negatives
     on strict CV3 `train` (and separately on `xspecies_train` for zero-shot human).
  7. Stage 4 (Verifiable Latent GRPO): continuous-latent Group Relative Policy
     Optimization directly inside `LatentEpistasisEnv` to optimize CV3 ranking &
     epistasis discovery reward.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

from sl.data import DATA_DIR, HEADLINE_SPECIES, load_split
from sl.env import LatentEpistasisEnv
from sl.eval import evaluate, save_result
from sl.features import load_gene_embeddings, load_gene_sets, load_pair_edges

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
np.random.seed(0)

# Shared multi-species inductive views (zero gene-ID lookups)
UNIVERSAL_VIEWS = [
    "esmc_6b",
    "saprot_1b",
    "qwen3_4b_256",
    "harrier_0p6b",
    "medcpt",
    "go_svd",
    "domain_svd",
    "ppi_emb",
    "string_emb",
]
VIEW_DIMS = {
    "esmc_6b": 128,
    "saprot_1b": 96,
    "qwen3_4b_256": 128,
    "harrier_0p6b": 96,
    "medcpt": 96,
    "go_svd": 96,
    "domain_svd": 64,
    "ppi_emb": 64,
    "string_emb": 64,
}


def _svd_unit(M: np.ndarray, k: int) -> np.ndarray:
    """Fast, safe SVD projection to unit-norm rows."""
    M = np.nan_to_num(M.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if M.shape[0] < 4 or M.shape[1] < 2:
        return np.zeros((M.shape[0], k), dtype=np.float32)
    kk = min(k, M.shape[0] - 1, M.shape[1] - 1)
    if kk < 1:
        return np.zeros((M.shape[0], k), dtype=np.float32)
    Z = TruncatedSVD(n_components=kk, random_state=0).fit_transform(M).astype(np.float32)
    if kk < k:
        Z = np.pad(Z, ((0, 0), (0, k - kk)))
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.divide(Z, np.maximum(norms, 1e-8))


def _row_zscore(M: np.ndarray, clip: float = 6.0) -> np.ndarray:
    M = np.asarray(M, dtype=np.float32)
    mu = np.nanmean(M, axis=1, keepdims=True)
    sd = np.nanstd(M, axis=1, keepdims=True)
    Z = (M - np.nan_to_num(mu)) / np.maximum(np.nan_to_num(sd, nan=1.0), 1e-4)
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)


def _col_zscore(M: np.ndarray, clip: float = 6.0) -> np.ndarray:
    M = np.asarray(M, dtype=np.float32)
    mu = np.nanmean(M, axis=0, keepdims=True)
    sd = np.nanstd(M, axis=0, keepdims=True)
    Z = (M - np.nan_to_num(mu)) / np.maximum(np.nan_to_num(sd, nan=1.0), 1e-4)
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)


def build_species_bundle(species: str, genes: list[str]) -> dict[str, Any]:
    """Assemble inductive bio-embeddings, single-gene perturbation targets, and
    causal single-gene perturbation bridges for one species (strictly zero SL labels!).
    """
    t0 = time.perf_counter()
    g2i = {g: i for i, g in enumerate(genes)}
    n_genes = len(genes)

    # 1. Inductive multi-view biological features (same dimension across all species!)
    _, embs = load_gene_embeddings(species, UNIVERSAL_VIEWS, genes=genes)
    bio_parts = []
    view_mats: dict[str, np.ndarray] = {}
    for v in UNIVERSAL_VIEWS:
        d = VIEW_DIMS[v]
        mat = embs.get(v)
        if mat is None or mat.shape[1] == 0:
            proj = np.zeros((n_genes, d), dtype=np.float32)
        elif mat.shape[1] > d:
            proj = _svd_unit(mat, d)
        elif mat.shape[1] < d:
            proj = np.pad(mat, ((0, 0), (0, d - mat.shape[1])))
        else:
            proj = mat.astype(np.float32)
        bio_parts.append(proj)
        view_mats[v] = proj
    X_bio = np.concatenate(bio_parts, axis=1).astype(np.float32)  # (N, 832)

    # 2. Thick single-gene perturbation corpora (transcriptional + multi-context viability)
    outcomes = DATA_DIR / "outcomes"
    pert_views: dict[str, np.ndarray] = {}  # name -> (N, k) unit-norm single-gene perturbation vectors
    pert_has: dict[str, np.ndarray] = {}    # name -> (N,) bool mask
    direct_tx_mats: list[tuple[np.ndarray, dict[str, int], dict[str, int]]] = []  # (Z_tx, row_g2i, col_g2i)
    double_perts: list[tuple[int, int, np.ndarray]] = []  # Norman double Perturb-seq targets

    def _load_obs_pert(name: str, k: int = 64, keep_direct: bool = False) -> None:
        dp = outcomes / name
        if not dp.exists() or not (dp / "X.npy").exists():
            return
        obs = pl.read_parquet(dp / "obs.parquet")
        var = pl.read_parquet(dp / "var.parquet")
        if "gene_a" not in obs.columns:
            return
        # Strictly single-gene perturbations (exclude any rows with gene_b set)
        if "gene_b" in obs.columns:
            single_mask = obs["gene_a"].is_not_null() & obs["gene_b"].is_null()
        else:
            single_mask = obs["gene_a"].is_not_null()
        idx_s = np.flatnonzero(single_mask.to_numpy())
        if len(idx_s) < 20:
            return
        X = np.load(dp / "X.npy", mmap_mode="r")
        ga_list = obs["gene_a"].to_list()
        # Aggregate duplicate perturbations per gene_a
        g_rows: dict[str, list[int]] = {}
        for r in idx_s:
            g = ga_list[r]
            if g in g2i:
                g_rows.setdefault(g, []).append(int(r))
        if len(g_rows) < 20:
            return
        kept_genes = sorted(g_rows.keys())
        # Cap wide readout dimension by top-variance columns for speed if huge
        n_cols = X.shape[1]
        if n_cols > 4096:
            samp = np.asarray(X[idx_s[: min(512, len(idx_s))]], dtype=np.float32)
            col_var = np.nanvar(samp, axis=0)
            top_cols = np.argsort(-np.nan_to_num(col_var))[:4096]
        else:
            top_cols = np.arange(n_cols)

        M = np.zeros((len(kept_genes), len(top_cols)), dtype=np.float32)
        for ri, g in enumerate(kept_genes):
            rows_g = g_rows[g]
            if len(rows_g) == 1:
                M[ri] = np.nan_to_num(X[rows_g[0], top_cols], nan=0.0)
            else:
                M[ri] = np.nanmean(np.asarray(X[rows_g][:, top_cols], dtype=np.float32), axis=0)
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        M_z = _col_zscore(M, clip=6.0)
        Z = _svd_unit(M_z, k)
        full = np.zeros((n_genes, k), dtype=np.float32)
        has = np.zeros(n_genes, dtype=bool)
        for ri, g in enumerate(kept_genes):
            full[g2i[g]] = Z[ri]
            has[g2i[g]] = True
        pert_views[name] = full
        pert_has[name] = has

        if keep_direct and "gene" in var.columns:
            vgenes = var["gene"].to_list()
            col_map = {}
            for ci, orig_c in enumerate(top_cols):
                vg = vgenes[int(orig_c)]
                if vg is not None and vg in g2i and vg not in col_map:
                    col_map[vg] = ci
            row_map = {g: ri for ri, g in enumerate(kept_genes)}
            direct_tx_mats.append((M_z.astype(np.float16), row_map, col_map))

        # Capture Norman 2019 true double-perturbation trajectories for compositional JEPA!
        if name == "norman2019" and "gene_b" in obs.columns:
            dbl_mask = obs["gene_a"].is_not_null() & obs["gene_b"].is_not_null()
            idx_d = np.flatnonzero(dbl_mask.to_numpy())
            if len(idx_d) > 0:
                svd = TruncatedSVD(n_components=min(k, M_z.shape[0] - 1, M_z.shape[1] - 1), random_state=0).fit(M_z)
                col_mu = np.nanmean(M, axis=0, keepdims=True)
                col_sd = np.maximum(np.nanstd(M, axis=0, keepdims=True), 1e-4)
                gb_list = obs["gene_b"].to_list()
                for r in idx_d:
                    a, b = ga_list[int(r)], gb_list[int(r)]
                    if a in g2i and b in g2i and a != b:
                        vec = np.nan_to_num(np.asarray(X[int(r), top_cols], dtype=np.float32), nan=0.0)
                        vec_z = np.clip((vec - col_mu[0]) / col_sd[0], -6.0, 6.0)
                        z_d = svd.transform(vec_z[None, :])[0].astype(np.float32)
                        if len(z_d) < k:
                            z_d = np.pad(z_d, (0, k - len(z_d)))
                        z_d /= max(float(np.linalg.norm(z_d)), 1e-8)
                        double_perts.append((g2i[a], g2i[b], z_d))

    def _load_var_fitness(name: str, k: int = 64, layer: str | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        dp = outcomes / name
        if not dp.exists():
            return None
        xp = dp / (layer if layer else "X.npy")
        if not xp.exists():
            xp = dp / "X.npy"
        if not xp.exists():
            return None
        var = pl.read_parquet(dp / "var.parquet")
        X = np.asarray(np.load(xp, mmap_mode="r"), dtype=np.float32)  # (n_contexts, n_var)
        vgenes = var["gene"].to_list()
        # Keep genes in our universe
        col_for_g: dict[str, int] = {}
        for ci, g in enumerate(vgenes):
            if g in g2i and g not in col_for_g:
                col_for_g[g] = ci
        if len(col_for_g) < 20:
            return None
        kept_genes = sorted(col_for_g.keys())
        cols = [col_for_g[g] for g in kept_genes]
        # Transpose -> (n_kept_genes, n_contexts), center across contexts & genes
        M = X[:, cols].T.copy()  # (G, C)
        M = _col_zscore(M, clip=6.0)  # relative lethality per context
        M = _row_zscore(M, clip=6.0)  # selective profile per gene across contexts
        Z = _svd_unit(M, k)
        full = np.zeros((n_genes, k), dtype=np.float32)
        has = np.zeros(n_genes, dtype=bool)
        for ri, g in enumerate(kept_genes):
            full[g2i[g]] = Z[ri]
            has[g2i[g]] = True
        pert_views[name] = full
        pert_has[name] = has
        return full, has

    # Observational Expression-to-Dependency & CN-to-Dependency bridges (Human, 100% single-gene!)
    expr_dep_bridge: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]] | None = None

    if species == "human":
        _load_obs_pert("replogle2022_k562_gwps", k=64, keep_direct=True)
        _load_obs_pert("replogle2022_rpe1", k=48, keep_direct=True)
        _load_obs_pert("replogle_nadig", k=48, keep_direct=False)
        _load_obs_pert("xatlas_orion", k=64, keep_direct=True)
        _load_obs_pert("viperturb_gw", k=48, keep_direct=False)
        _load_obs_pert("lincs_xpr_gene", k=48, keep_direct=True)
        _load_obs_pert("lincs_sh_gene", k=48, keep_direct=False)
        _load_obs_pert("norman2019", k=48, keep_direct=False)
        _load_var_fitness("depmap_26q1", k=64)
        _load_var_fitness("demeter2", k=48)
        _load_var_fitness("projectscore", k=48)

        # Build fast Expression-to-Dependency & CN-Loss-to-Dependency bridge across ~1,100 DepMap cell lines!
        x0_path = DATA_DIR / "x0_human.npz"
        dm_dir = outcomes / "depmap_26q1"
        if x0_path.exists() and dm_dir.exists():
            z0 = np.load(x0_path, allow_pickle=True)
            dm_obs = pl.read_parquet(dm_dir / "obs.parquet")
            dm_var = pl.read_parquet(dm_dir / "var.parquet")
            dm_X = np.asarray(np.load(dm_dir / "X.npy", mmap_mode="r"), dtype=np.float32)

            x0_ids = {str(x): i for i, x in enumerate(z0["ids"])}
            dm_ids = dm_obs["ModelID"].to_list()
            shared_x0, shared_dm = [], []
            for di, mid in enumerate(dm_ids):
                if mid in x0_ids:
                    shared_x0.append(x0_ids[mid])
                    shared_dm.append(di)

            if len(shared_x0) >= 100:
                E_raw = z0["expression_values"][shared_x0].astype(np.float32)  # (L, Ge)
                CN_raw = z0["copy_number_values"][shared_x0].astype(np.float32)
                D_raw = dm_X[shared_dm].astype(np.float32)  # (L, Gd)

                eg_map = {str(g): i for i, g in enumerate(z0["expression_genes"])}
                cng_map = {str(g): i for i, g in enumerate(z0["copy_number_genes"])}
                dg_map = {str(g): i for i, g in enumerate(dm_var["gene"].to_list())}

                # Align to our gene universe -> compact matrices (N_genes, L)
                L = len(shared_x0)
                E_z = np.zeros((n_genes, L), dtype=np.float32)
                E_low = np.zeros((n_genes, L), dtype=np.float32)
                CN_low = np.zeros((n_genes, L), dtype=np.float32)
                D_z = np.zeros((n_genes, L), dtype=np.float32)

                E_cz = _col_zscore(E_raw, clip=5.0)
                CN_cz = _col_zscore(CN_raw, clip=5.0)
                # Negative Chronos = lethal, so flip sign: higher D_leth = more lethal in that line!
                D_cz = -_col_zscore(D_raw, clip=5.0)

                for gi, g in enumerate(genes):
                    ei = eg_map.get(g)
                    if ei is not None:
                        v = E_cz[:, ei]
                        E_z[gi] = v / max(float(np.linalg.norm(v)), 1e-8)
                        lv = np.maximum(0.0, -v - 0.8)  # lines where gene g is silenced/low
                        if lv.sum() > 1.0:
                            E_low[gi] = lv / max(float(np.linalg.norm(lv)), 1e-8)
                    ci = cng_map.get(g)
                    if ci is not None:
                        cv = np.maximum(0.0, -CN_cz[:, ci] - 1.0)  # lines with copy-number loss of gene g
                        if cv.sum() > 1.0:
                            CN_low[gi] = cv / max(float(np.linalg.norm(cv)), 1e-8)
                    di = dg_map.get(g)
                    if di is not None:
                        dv = D_cz[:, di]
                        D_z[gi] = dv / max(float(np.linalg.norm(dv)), 1e-8)
                expr_dep_bridge = (E_z, E_low, CN_low, D_z, g2i)

    elif species == "scer":
        _load_obs_pert("kemmeren2014_deleteome", k=64, keep_direct=True)
        _load_obs_pert("hughes2000_rosetta", k=32, keep_direct=False)
        _load_var_fitness("yeastphenome_haphom", k=64)
    elif species == "spom":
        _load_var_fitness("rodriguezlopez2023_phenomics", k=64, layer="layer_fitness.npy")

    # 3. Unified JEPA target tensor Y_pert (N_genes, D_target=128) across all available perturbation corpora
    if pert_views:
        stacked = np.concatenate([pert_views[k] for k in sorted(pert_views.keys())], axis=1)
        has_any_pert = np.zeros(n_genes, dtype=bool)
        for hm in pert_has.values():
            has_any_pert |= hm
        Y_pert = _svd_unit(stacked, 128)
    else:
        Y_pert = np.zeros((n_genes, 128), dtype=np.float32)
        has_any_pert = np.zeros(n_genes, dtype=bool)

    # 4. Pairwise biological anchors (zero SL labels!)
    edges = {
        "paralog": load_pair_edges(species, "paralog"),
        "diamond": load_pair_edges(species, "diamond"),
        "ppi": load_pair_edges(species, "ppi"),
        "string": load_pair_edges(species, "string"),
    }
    sets = {
        "go": load_gene_sets(species, "go"),
        "complexes": load_gene_sets(species, "complexes"),
        "reactome": load_gene_sets(species, "reactome"),
    }

    # Single-gene fitness (only for Stage 2 viability energy head, NEVER leaked directly into final shortcut!)
    fit_df = pl.read_parquet(DATA_DIR / "slb1" / "single_fitness.parquet").filter(pl.col("species") == species)
    fit_map = dict(zip(fit_df["gene"].to_list(), fit_df["fitness"].to_list()))
    s_fit = np.array([fit_map.get(g, np.nan) for g in genes], dtype=np.float32)
    valid_fit = np.isfinite(s_fit)
    if valid_fit.any():
        mu, sd = float(np.nanmean(s_fit)), max(float(np.nanstd(s_fit)), 1e-4)
        s_fit_z = np.where(valid_fit, (s_fit - mu) / sd, 0.0).astype(np.float32)
    else:
        s_fit_z = np.zeros(n_genes, dtype=np.float32)

    dt = time.perf_counter() - t0
    print(
        f"[bundle:{species}] genes={n_genes:,d} | bio={X_bio.shape[1]}d | "
        f"pert_corpora={len(pert_views)} ({int(has_any_pert.sum()):,d} perturbed genes) | "
        f"doubles={len(double_perts)} | {dt:.1f}s"
    )
    return {
        "species": species,
        "genes": genes,
        "g2i": g2i,
        "X_bio": X_bio,
        "view_mats": view_mats,
        "pert_views": pert_views,
        "pert_has": pert_has,
        "Y_pert": Y_pert,
        "has_any_pert": has_any_pert,
        "direct_tx_mats": direct_tx_mats,
        "expr_dep_bridge": expr_dep_bridge,
        "double_perts": double_perts,
        "edges": edges,
        "sets": sets,
        "single_fit_z": s_fit_z,
        "single_fit_valid": valid_fit,
    }


def compute_causal_pair_features(bundle: dict[str, Any], ga: list[str], gb: list[str]) -> np.ndarray:
    """Compute vectorized, symmetric, strictly ID-free pairwise biological &
    single-gene perturbation bridge features for (ga, gb). Fixed dimension = 28 across ALL species!
    """
    g2i = bundle["g2i"]
    ia = np.array([g2i[g] for g in ga], dtype=np.int32)
    ib = np.array([g2i[g] for g in gb], dtype=np.int32)
    n = len(ia)
    feats = np.zeros((n, 28), dtype=np.float32)

    # [0..8] Per-view cosine similarities (9 universal bio views)
    for vi, v in enumerate(UNIVERSAL_VIEWS):
        M = bundle["view_mats"][v]
        feats[:, vi] = (M[ia] * M[ib]).sum(axis=1)

    # [9] Unified perturbation-response cosine (Y_pert)
    Yp = bundle["Y_pert"]
    feats[:, 9] = (Yp[ia] * Yp[ib]).sum(axis=1)

    # [10..13] Domain-specific perturbation cosines (transcriptional Perturb-seq, LINCS, viability co-essentiality)
    tx_names = [k for k in ("replogle2022_k562_gwps", "replogle2022_rpe1", "replogle_nadig", "xatlas_orion", "viperturb_gw", "kemmeren2014_deleteome", "hughes2000_rosetta") if k in bundle["pert_views"]]
    lincs_names = [k for k in ("lincs_xpr_gene", "lincs_sh_gene") if k in bundle["pert_views"]]
    fit_names = [k for k in ("depmap_26q1", "demeter2", "projectscore", "yeastphenome_haphom", "rodriguezlopez2023_phenomics") if k in bundle["pert_views"]]

    def _mean_cos(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if not names:
            return np.zeros(n, np.float32), np.zeros(n, np.float32)
        num = np.zeros(n, np.float32)
        den = np.zeros(n, np.float32)
        mx = np.full(n, -1.0, np.float32)
        for nm in names:
            M = bundle["pert_views"][nm]
            h = (bundle["pert_has"][nm][ia] & bundle["pert_has"][nm][ib]).astype(np.float32)
            c = (M[ia] * M[ib]).sum(axis=1)
            num += c * h
            den += h
            mx = np.where(h > 0, np.maximum(mx, c), mx)
        mean_c = np.where(den > 0, num / np.maximum(den, 1.0), 0.0)
        max_c = np.where(den > 0, mx, 0.0)
        return mean_c, max_c

    feats[:, 10], feats[:, 11] = _mean_cos(tx_names)
    feats[:, 12], _ = _mean_cos(lincs_names)
    feats[:, 13], feats[:, 14] = _mean_cos(fit_names)

    # [15..16] Direct causal transcriptional compensation: delta_expr(A_KO -> B) and (B_KO -> A)
    if bundle["direct_tx_mats"]:
        abs_sum = np.zeros(n, np.float32)
        signed_sum = np.zeros(n, np.float32)
        cnt = np.zeros(n, np.float32)
        for M_tx, rmap, cmap in bundle["direct_tx_mats"]:
            for idx in range(n):
                a, b = ga[idx], gb[idx]
                ra, cb = rmap.get(a), cmap.get(b)
                if ra is not None and cb is not None:
                    v = float(M_tx[ra, cb])
                    abs_sum[idx] += abs(v)
                    signed_sum[idx] += v
                    cnt[idx] += 1.0
                rb, ca = rmap.get(b), cmap.get(a)
                if rb is not None and ca is not None:
                    v = float(M_tx[rb, ca])
                    abs_sum[idx] += abs(v)
                    signed_sum[idx] += v
                    cnt[idx] += 1.0
        feats[:, 15] = np.where(cnt > 0, abs_sum / np.maximum(cnt, 1.0), 0.0)
        feats[:, 16] = np.where(cnt > 0, signed_sum / np.maximum(cnt, 1.0), 0.0)

    # [17..20] Observational Expression-to-Dependency & CN-Loss-to-Dependency bridges (Human; 0 in yeast)
    if bundle["expr_dep_bridge"] is not None:
        E_z, E_low, CN_low, D_z, _ = bundle["expr_dep_bridge"]
        # Symmetrized low-expr(A) -> lethal(B) and low-expr(B) -> lethal(A)
        el_ab = (E_low[ia] * D_z[ib]).sum(axis=1)
        el_ba = (E_low[ib] * D_z[ia]).sum(axis=1)
        feats[:, 17] = np.maximum(el_ab, el_ba)
        feats[:, 18] = 0.5 * (el_ab + el_ba)
        # Copy-number loss(A) -> lethal(B)
        cn_ab = (CN_low[ia] * D_z[ib]).sum(axis=1)
        cn_ba = (CN_low[ib] * D_z[ia]).sum(axis=1)
        feats[:, 19] = np.maximum(cn_ab, cn_ba)
        # Expression-dependency anti-correlation (low expr_A predicts high lethality_B)
        ed_ab = -(E_z[ia] * D_z[ib]).sum(axis=1)
        ed_ba = -(E_z[ib] * D_z[ia]).sum(axis=1)
        feats[:, 20] = np.maximum(ed_ab, ed_ba)

    # [21..27] Biological structural & pathway anchors (paralog, diamond, PPI, STRING, GO/complex/Reactome Jaccard)
    para = bundle["edges"]["paralog"]
    diam = bundle["edges"]["diamond"]
    ppi = bundle["edges"]["ppi"]
    strg = bundle["edges"]["string"]
    go = bundle["sets"]["go"]
    comp = bundle["sets"]["complexes"]
    reac = bundle["sets"]["reactome"]

    for idx in range(n):
        a, b = ga[idx], gb[idx]
        k = (a, b) if a < b else (b, a)
        feats[idx, 21] = para.get(k, 0.0)
        feats[idx, 22] = diam.get(k, 0.0)
        feats[idx, 23] = ppi.get(k, 0.0)
        feats[idx, 24] = strg.get(k, 0.0)
        sa, sb = go.get(a), go.get(b)
        if sa and sb:
            feats[idx, 25] = len(sa & sb) / max(len(sa | sb), 1)
        ca, cb = comp.get(a), comp.get(b)
        if ca and cb:
            feats[idx, 26] = len(ca & cb) / max(len(ca | cb), 1)
        ra, rb = reac.get(a), reac.get(b)
        if ra and rb:
            feats[idx, 27] = len(ra & rb) / max(len(ra | rb), 1)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Non-Token Cell-State Perturbation JEPA with Iterative Latent Equilibration
# ---------------------------------------------------------------------------


class DiffSlotBlock(nn.Module):
    """One non-token cellular-state reasoning step:
      1. Perturbation-conditioned cross-gating on the M functional slots
      2. Differential Multi-Head Self-Attention across slots (zeros out unperturbed noise)
      3. Low-rank Triangular Pathway Interaction update (resolves A <-> K <-> B buffering)
    """

    def __init__(self, d_slot: int = 96, n_heads: int = 4, n_slots: int = 24) -> None:
        super().__init__()
        self.d_slot = d_slot
        self.n_heads = n_heads
        self.d_head = d_slot // n_heads
        self.n_slots = n_slots

        # 1. Perturbation injection (FiLM + gated cross-update from removed gene u_g)
        self.norm_in = nn.LayerNorm(d_slot)
        self.gene_gate = nn.Linear(d_slot, d_slot * 2)
        self.gene_proj = nn.Linear(d_slot, d_slot)

        # 2. Differential Self-Attention across the M slots
        self.norm_attn = nn.LayerNorm(d_slot)
        self.q1 = nn.Linear(d_slot, d_slot, bias=False)
        self.k1 = nn.Linear(d_slot, d_slot, bias=False)
        self.q2 = nn.Linear(d_slot, d_slot, bias=False)
        self.k2 = nn.Linear(d_slot, d_slot, bias=False)
        self.v_proj = nn.Linear(d_slot, d_slot, bias=False)
        self.out_proj = nn.Linear(d_slot, d_slot)
        self.lam = nn.Parameter(torch.full((n_heads, 1, 1), 0.35))

        # 3. Lightweight Triangular Pathway Mixing across slots (O(M^2 d_tri))
        self.norm_tri = nn.LayerNorm(d_slot)
        self.tri_a = nn.Linear(d_slot, 32)
        self.tri_b = nn.Linear(d_slot, 32)
        self.tri_out = nn.Linear(n_slots, d_slot)

        # 4. SwiGLU FFN
        self.norm_ffn = nn.LayerNorm(d_slot)
        self.ffn_w1 = nn.Linear(d_slot, d_slot * 2)
        self.ffn_w2 = nn.Linear(d_slot, d_slot)

    def forward(self, Z: torch.Tensor, u_g: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        # Z: (B, M, D), u_g: (B, D)
        B, M, D = Z.shape

        # Step 1: Perturbation injection (remove protein function u_g from matching slots)
        h = self.norm_in(Z)
        match = torch.einsum("bmd,bd->bm", h, u_g) / math.sqrt(D)  # (B, M)
        attn_g = torch.sigmoid(match).unsqueeze(-1)  # (B, M, 1)
        scale, shift = self.gene_gate(u_g).chunk(2, dim=-1)  # (B, D)
        delta_g = attn_g * (self.gene_proj(h) * (1.0 + 0.3 * torch.tanh(scale.unsqueeze(1))) + shift.unsqueeze(1))
        Z = Z + 0.5 * delta_g

        # Step 2: Differential Self-Attention across slots
        x = self.norm_attn(Z)
        H, Dh = self.n_heads, self.d_head
        Q1 = self.q1(x).view(B, M, H, Dh).transpose(1, 2)
        K1 = self.k1(x).view(B, M, H, Dh).transpose(1, 2)
        Q2 = self.q2(x).view(B, M, H, Dh).transpose(1, 2)
        K2 = self.k2(x).view(B, M, H, Dh).transpose(1, 2)
        V = self.v_proj(x).view(B, M, H, Dh).transpose(1, 2)
        sc = 1.0 / math.sqrt(Dh)
        A1 = torch.softmax(torch.matmul(Q1, K1.transpose(-2, -1)) * sc, dim=-1)
        A2 = torch.softmax(torch.matmul(Q2, K2.transpose(-2, -1)) * sc, dim=-1)
        A = A1 - torch.sigmoid(self.lam) * A2
        attn_out = torch.matmul(A, V).transpose(1, 2).contiguous().view(B, M, D)
        Z = Z + self.out_proj(attn_out)

        # Step 3: Triangular Pathway Interaction (2-hop transitive buffering M x M -> M x M)
        xt = self.norm_tri(Z)
        P = torch.matmul(self.tri_a(xt), self.tri_b(xt).transpose(-2, -1)) / math.sqrt(32.0)  # (B, M, M)
        P = torch.tanh(P)
        tri = torch.matmul(P, P) / M  # transitive 2-hop pathway relay (B, M, M)
        Z = Z + 0.25 * self.tri_out(tri)

        # Step 4: SwiGLU FFN (+ optional stochastic exploration for latent GRPO RL)
        xf = self.norm_ffn(Z)
        g1, g2 = self.ffn_w1(xf).chunk(2, dim=-1)
        Z = Z + self.ffn_w2(F.silu(g1) * g2)
        if noise_std > 0.0:
            Z = Z + noise_std * torch.randn_like(Z)
        return Z


class PerturbJEPA(nn.Module):
    """Non-token Cell-State Perturbation JEPA + Compositional Epistasis Model."""

    def __init__(
        self,
        bio_dim: int = 832,
        pert_target_dim: int = 128,
        pair_bridge_dim: int = 28,
        n_slots: int = 24,
        d_slot: int = 96,
        rollout_steps: int = 4,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.d_slot = d_slot
        self.rollout_steps = rollout_steps

        # Inductive gene encoder (strictly ID-free: sequence + structure + GO + text + PPI)
        self.gene_encoder = nn.Sequential(
            nn.Linear(bio_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(384, d_slot),
            nn.LayerNorm(d_slot),
        )
        # Fuse observed single-gene perturbation embedding when available (100% single-gene, zero SL labels!)
        self.pert_obs_encoder = nn.Sequential(
            nn.Linear(pert_target_dim, d_slot),
            nn.LayerNorm(d_slot),
            nn.GELU(),
            nn.Linear(d_slot, d_slot),
        )
        self.pert_fuse_gate = nn.Linear(d_slot * 2, d_slot)

        # Learned wild-type cellular state slots Z_0 (continuous non-token cell representation)
        self.z0 = nn.Parameter(torch.randn(1, n_slots, d_slot) * 0.02)

        # Weight-tied iterative latent equilibration step
        self.step_block = DiffSlotBlock(d_slot=d_slot, n_heads=4, n_slots=n_slots)

        # JEPA predictor (rollout state -> latent perturbation target space)
        self.jepa_predictor = nn.Sequential(
            nn.Linear(n_slots * d_slot, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 192),
        )
        # EMA Target Encoder for observed perturbation responses (updated with momentum)
        self.target_encoder = nn.Sequential(
            nn.Linear(pert_target_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 192),
        )
        self.ema_target_encoder = nn.Sequential(
            nn.Linear(pert_target_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 192),
        )
        self._sync_ema(momentum=0.0)

        # Viability energy functional V(Z) -> scalar cellular fitness
        self.viability_head = nn.Sequential(
            nn.Linear(d_slot * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Compositional Epistasis & Causal Bridge Head
        # Inputs:
        #   - pooled dZ_epi (mean + max = 2*d_slot)
        #   - pooled dZ_A * dZ_B overlap (mean + max = 2*d_slot)
        #   - pooled |dZ_A - dZ_B| (mean = d_slot)
        #   - scalar dynamics: [V_epi, V_AB, cos(dZ_A, dZ_B), norm(dZ_epi), u_a·u_b] (5)
        #   - causal perturbation & bio pair bridges (pair_bridge_dim = 28)
        epi_in = 5 * d_slot + 5 + pair_bridge_dim
        self.epistasis_head = nn.Sequential(
            nn.Linear(epi_in, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(192, 2),  # [sl_logit, continuous_epistasis_mag]
        )
        # Lightweight latent GRPO refinement policy (adds step-level latent steering during RL!)
        self.rl_steer = nn.Sequential(
            nn.Linear(d_slot * 2, d_slot),
            nn.Tanh(),
            nn.Linear(d_slot, d_slot),
        )
        nn.init.zeros_(self.rl_steer[-1].weight)
        nn.init.zeros_(self.rl_steer[-1].bias)
        self.rl_log_std = nn.Parameter(torch.full((d_slot,), -2.5))

    @torch.no_grad()
    def _sync_ema(self, momentum: float = 0.99) -> None:
        for p_ema, p in zip(self.ema_target_encoder.parameters(), self.target_encoder.parameters()):
            p_ema.data.mul_(momentum).add_(p.data, alpha=1.0 - momentum)

    def encode_gene(
        self,
        x_bio: torch.Tensor,
        y_pert: torch.Tensor | None = None,
        has_pert: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u = self.gene_encoder(x_bio)
        if y_pert is not None and has_pert is not None:
            up = self.pert_obs_encoder(y_pert)
            g = torch.sigmoid(self.pert_fuse_gate(torch.cat([u, up], dim=-1)))
            mask = has_pert.float().unsqueeze(-1)
            u = u + mask * g * up
        return F.normalize(u, dim=-1)

    def rollout(
        self,
        Z_init: torch.Tensor,
        u_g: torch.Tensor,
        steps: int | None = None,
        use_rl_steer: bool = False,
        sample_rl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run K weight-tied iterative latent equilibration steps."""
        K = self.rollout_steps if steps is None else steps
        Z = Z_init
        log_prob_sum: torch.Tensor | None = None
        for _ in range(K):
            Z = self.step_block(Z, u_g)
            if use_rl_steer:
                ctx = torch.cat([Z.mean(dim=1), u_g], dim=-1)  # (B, 2D)
                mu_steer = 0.15 * self.rl_steer(ctx)  # (B, D)
                if sample_rl:
                    std = torch.exp(self.rl_log_std).clamp(0.01, 0.25)
                    eps = torch.randn_like(mu_steer)
                    act = mu_steer + std * eps
                    lp = -0.5 * (((act - mu_steer) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi)).sum(dim=-1)
                    log_prob_sum = lp if log_prob_sum is None else (log_prob_sum + lp)
                else:
                    act = mu_steer
                Z = Z + act.unsqueeze(1)
        return Z, log_prob_sum

    def viability(self, Z: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([Z.mean(dim=1), Z.amax(dim=1)], dim=-1)
        return self.viability_head(pooled).squeeze(-1)

    def predict_jepa_latent(self, Z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.jepa_predictor(Z.flatten(1)), dim=-1)

    def score_pairs(
        self,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        pair_bridge: torch.Tensor,
        z_a: torch.Tensor | None = None,
        z_b: torch.Tensor | None = None,
        use_rl_steer: bool = False,
        sample_rl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Score pairs (a, b) via compositional double-knockout rollout Z_AB."""
        B = u_a.shape[0]
        z0 = self.z0.expand(B, -1, -1)
        if z_a is None:
            z_a, _ = self.rollout(z0, u_a, steps=self.rollout_steps)
        if z_b is None:
            z_b, _ = self.rollout(z0, u_b, steps=self.rollout_steps)

        # Symmetrized compositional second knockout (2 refinement steps from equilibrated single-KO states)
        z_ab1, lp1 = self.rollout(z_a, u_b, steps=2, use_rl_steer=use_rl_steer, sample_rl=sample_rl)
        z_ab2, lp2 = self.rollout(z_b, u_a, steps=2, use_rl_steer=use_rl_steer, sample_rl=sample_rl)
        z_ab = 0.5 * (z_ab1 + z_ab2)
        lp = None
        if lp1 is not None and lp2 is not None:
            lp = 0.5 * (lp1 + lp2)

        # Non-additive latent epistasis tensor & viability energy curvature
        dz_a = z_a - z0
        dz_b = z_b - z0
        dz_epi = z_ab - (z_a + z_b - z0)

        v0 = self.viability(z0)
        va = self.viability(z_a)
        vb = self.viability(z_b)
        vab = self.viability(z_ab)
        # More positive v_epi => double KO is MORE lethal than additive expectation
        v_epi = (va + vb - v0) - vab

        dz_cos = F.cosine_similarity(dz_a.flatten(1), dz_b.flatten(1), dim=-1)
        epi_norm = dz_epi.flatten(1).norm(dim=-1) / math.sqrt(self.n_slots * self.d_slot)
        u_cos = (u_a * u_b).sum(dim=-1)

        prod = dz_a * dz_b
        diff = (dz_a - dz_b).abs()
        feat = torch.cat(
            [
                dz_epi.mean(dim=1),
                dz_epi.amax(dim=1),
                prod.mean(dim=1),
                prod.amax(dim=1),
                diff.mean(dim=1),
                torch.stack([v_epi, -vab, dz_cos, epi_norm, u_cos], dim=-1),
                pair_bridge,
            ],
            dim=-1,
        )
        out = self.epistasis_head(feat)
        return out[:, 0], out[:, 1], v_epi, lp


def _vicreg_loss(z: torch.Tensor) -> torch.Tensor:
    """Prevent latent collapse in JEPA target & predictor representations."""
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(0.15 - std).mean()
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).mean()
    return var_loss + 0.5 * cov_loss


def pretrain_jepa_stage1(
    model: PerturbJEPA,
    bundles: dict[str, dict[str, Any]],
    steps: int = 800,
    batch_size: int = 192,
) -> None:
    """Stage 1: Self-Supervised Perturbation JEPA Pretraining across ALL species &
    single/double perturbation corpora (ZERO combinatorial SL labels!).
    """
    t0 = time.perf_counter()
    # Pool all perturbed genes across all species
    bio_all, ypert_all, fit_all, fit_ok_all = [], [], [], []
    dbl_bio_a, dbl_bio_b, dbl_y = [], [], []
    for sp, b in bundles.items():
        m = b["has_any_pert"]
        if m.sum() == 0:
            continue
        bio_all.append(b["X_bio"][m])
        ypert_all.append(b["Y_pert"][m])
        fit_all.append(b["single_fit_z"][m])
        fit_ok_all.append(b["single_fit_valid"][m])
        for ia, ib, zd in b["double_perts"]:
            dbl_bio_a.append(b["X_bio"][ia])
            dbl_bio_b.append(b["X_bio"][ib])
            dbl_y.append(zd)

    X_bio_t = torch.tensor(np.concatenate(bio_all, axis=0), device=DEVICE)
    Y_pert_t = torch.tensor(np.concatenate(ypert_all, axis=0), device=DEVICE)
    F_z_t = torch.tensor(np.concatenate(fit_all, axis=0), device=DEVICE)
    F_ok_t = torch.tensor(np.concatenate(fit_ok_all, axis=0), device=DEVICE)
    has_dbl = len(dbl_y) >= 8
    if has_dbl:
        D_ba = torch.tensor(np.stack(dbl_bio_a), device=DEVICE)
        D_bb = torch.tensor(np.stack(dbl_bio_b), device=DEVICE)
        # Pad Norman 48-d target into 128-d target space cleanly
        dy_arr = np.stack(dbl_y)
        if dy_arr.shape[1] < Y_pert_t.shape[1]:
            dy_arr = np.pad(dy_arr, ((0, 0), (0, Y_pert_t.shape[1] - dy_arr.shape[1])))
        D_y = torch.tensor(dy_arr, device=DEVICE)

    n_total = X_bio_t.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_total, (batch_size,), device=DEVICE)
        xb = X_bio_t[idx]
        yp = Y_pert_t[idx]
        fz = F_z_t[idx]
        fok = F_ok_t[idx]

        # Predict perturbation state purely inductively from X_bio (forcing R_K to learn dynamics!)
        u = model.encode_gene(xb)
        z0 = model.z0.expand(batch_size, -1, -1)
        z_a, _ = model.rollout(z0, u)
        pred_lat = model.predict_jepa_latent(z_a)

        # Online + EMA target latents (JEPA objective + VICReg anti-collapse)
        tgt_online = F.normalize(model.target_encoder(yp), dim=-1)
        with torch.no_grad():
            tgt_ema = F.normalize(model.ema_target_encoder(yp), dim=-1)
        loss_jepa = (1.0 - (pred_lat * tgt_ema).sum(dim=-1)).mean() + 0.3 * F.smooth_l1_loss(pred_lat, tgt_ema)
        loss_vic = _vicreg_loss(pred_lat) + _vicreg_loss(tgt_online)

        # Single-gene viability energy head (teaches V(Z) the survival landscape!)
        v_pred = model.viability(z_a)
        loss_viab = F.smooth_l1_loss(v_pred[fok], fz[fok]) if fok.any() else torch.tensor(0.0, device=DEVICE)

        # Algebraic biological symmetries on random mini-subset (32 pairs): idempotence + commutativity
        loss_sym = torch.tensor(0.0, device=DEVICE)
        if step % 2 == 0:
            sub = 32
            ua_s, ub_s = u[:sub], u[sub : 2 * sub]
            za_s, zb_s = z_a[:sub], z_a[sub : 2 * sub]
            zaa, _ = model.rollout(za_s, ua_s, steps=2)
            zab, _ = model.rollout(za_s, ub_s, steps=2)
            zba, _ = model.rollout(zb_s, ua_s, steps=2)
            loss_sym = 0.25 * F.mse_loss(zaa, za_s.detach()) + 0.25 * F.mse_loss(zab, zba)

        # True double-KO compositional supervision on Norman 2019 doubles
        loss_dbl = torch.tensor(0.0, device=DEVICE)
        if has_dbl and step % 4 == 0:
            didx = torch.randint(0, D_ba.shape[0], (min(32, D_ba.shape[0]),), device=DEVICE)
            ud_a = model.encode_gene(D_ba[didx])
            ud_b = model.encode_gene(D_bb[didx])
            z0d = model.z0.expand(len(didx), -1, -1)
            zda, _ = model.rollout(z0d, ud_a)
            zdab, _ = model.rollout(zda, ud_b, steps=2)
            pred_d = model.predict_jepa_latent(zdab)
            with torch.no_grad():
                tgt_d = F.normalize(model.ema_target_encoder(D_y[didx]), dim=-1)
            loss_dbl = 0.5 * (1.0 - (pred_d * tgt_d).sum(dim=-1)).mean()

        loss = loss_jepa + 0.25 * loss_vic + 0.35 * loss_viab + loss_sym + loss_dbl
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        model._sync_ema(momentum=0.992)

        if step % 200 == 0 or step == steps:
            print(
                f"  [Stage 1 JEPA {step:4d}/{steps}] jepa={loss_jepa.item():.4f} "
                f"vic={loss_vic.item():.4f} viab={loss_viab.item():.4f} sym={loss_sym.item():.4f}"
            )
    print(f"Stage 1 JEPA pretraining done on {n_total:,d} perturbed genes in {time.perf_counter()-t0:.1f}s")


@torch.no_grad()
def precompute_single_states(
    model: PerturbJEPA,
    bundle: dict[str, Any],
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode all genes in a species and compute single-KO equilibrated states Z_g."""
    model.eval()
    X_bio = torch.tensor(bundle["X_bio"], device=DEVICE)
    Y_pert = torch.tensor(bundle["Y_pert"], device=DEVICE)
    has_p = torch.tensor(bundle["has_any_pert"], device=DEVICE)
    n = X_bio.shape[0]
    U_list, Z_list = [], []
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        u = model.encode_gene(X_bio[lo:hi], Y_pert[lo:hi], has_p[lo:hi])
        z0 = model.z0.expand(hi - lo, -1, -1)
        z, _ = model.rollout(z0, u)
        U_list.append(u)
        Z_list.append(z)
    return torch.cat(U_list, dim=0), torch.cat(Z_list, dim=0)


@torch.no_grad()
def predict_df(
    model: PerturbJEPA,
    bundles: dict[str, dict[str, Any]],
    df: pl.DataFrame,
    bridge_cache: dict[str, np.ndarray],
    batch_size: int = 4096,
    use_rl_steer: bool = False,
    zero_shot_bridge: bool = False,
) -> np.ndarray:
    """Predict synthetic lethality scores (higher = more lethal) for every row in `df`."""
    model.eval()
    preds = np.zeros(len(df), dtype=np.float32)
    df_idx = df.with_row_index("_idx")

    for sp in df["species"].unique().to_list():
        if sp not in bundles:
            continue
        b = bundles[sp]
        sub = df_idx.filter(pl.col("species") == sp)
        idxs = sub["_idx"].to_numpy()
        ga = sub["gene_a"].to_list()
        gb = sub["gene_b"].to_list()
        g2i = b["g2i"]
        ia = np.array([g2i[g] for g in ga], dtype=np.int64)
        ib = np.array([g2i[g] for g in gb], dtype=np.int64)
        br = bridge_cache[sp]

        U_all, Z_all = precompute_single_states(model, b)
        sp_preds = np.zeros(len(idxs), dtype=np.float32)

        for lo in range(0, len(idxs), batch_size):
            hi = min(lo + batch_size, len(idxs))
            ta = torch.tensor(ia[lo:hi], device=DEVICE)
            tb = torch.tensor(ib[lo:hi], device=DEVICE)
            tbr = torch.tensor(br[lo:hi], device=DEVICE)
            logit, epi_mag, v_epi, _ = model.score_pairs(
                U_all[ta], U_all[tb], tbr, z_a=Z_all[ta], z_b=Z_all[tb], use_rl_steer=use_rl_steer
            )
            if zero_shot_bridge:
                # Pure ZERO-SL-label compositional score:
                # JEPA compositional viability curvature + perturbation state overlap + causal bridges
                dz0 = model.z0
                cos_z = F.cosine_similarity((Z_all[ta] - dz0).flatten(1), (Z_all[tb] - dz0).flatten(1), dim=-1)
                score = (
                    0.35 * torch.tanh(v_epi)
                    + 1.0 * cos_z
                    + 1.5 * tbr[:, 9]   # unified perturbation cosine
                    + 1.2 * tbr[:, 13]  # co-essentiality / multi-condition fitness cosine
                    + 1.0 * tbr[:, 17]  # low-expr(A) -> lethal(B) observational bridge
                    + 0.6 * tbr[:, 15]  # direct causal transcriptional response |A_KO -> B|
                    + 1.5 * tbr[:, 21]  # paralog identity
                    + 0.8 * tbr[:, 23]  # physical PPI
                    + 0.8 * tbr[:, 25]  # GO overlap
                )
            else:
                score = logit + 0.35 * epi_mag
            sp_preds[lo:hi] = score.cpu().numpy()
        preds[idxs] = sp_preds
    return preds


def _sample_balanced_batch(
    tr_arrays: dict[str, dict[str, np.ndarray]],
    species_list: list[str],
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a species batch with 1:3 pos:neg including 50% fitness-matched hard negatives."""
    sp = species_list[int(rng.integers(0, len(species_list)))]
    d = tr_arrays[sp]
    pos_idx = d["pos_idx"]
    neg_idx = d["neg_idx"]
    n_pos = min(len(pos_idx), batch_size // 4)
    n_neg = batch_size - n_pos

    sel_p = rng.choice(pos_idx, size=n_pos, replace=len(pos_idx) < n_pos)
    # Mix uniform negatives + hard negatives (high bio similarity or sicker single fitness so model learns true epistasis!)
    n_hard = n_neg // 2
    n_unif = n_neg - n_hard
    sel_n_unif = rng.choice(neg_idx, size=n_unif, replace=False)
    hard_pool = d["hard_neg_idx"]
    sel_n_hard = rng.choice(hard_pool, size=n_hard, replace=len(hard_pool) < n_hard)
    sel = np.concatenate([sel_p, sel_n_unif, sel_n_hard])
    return sp, d["ia"][sel], d["ib"][sel], d["bridge"][sel], d["y"][sel], d["epi"][sel]


def train_epistasis_stage3(
    model: PerturbJEPA,
    bundles: dict[str, dict[str, Any]],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    val_bridges: dict[str, np.ndarray],
    steps: int = 1200,
    batch_size: int = 512,
    val_every: int = 200,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Stage 3: End-to-end Compositional Epistasis & Ranking Training on strict CV3 `train`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    tr_arrays: dict[str, dict[str, np.ndarray]] = {}
    species_list: list[str] = []

    for sp in sorted(train_df["species"].unique().to_list()):
        if sp not in bundles:
            continue
        sub = train_df.filter(pl.col("species") == sp)
        y = sub["label"].to_numpy().astype(np.float32)
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        if len(pos_idx) < 20 or len(neg_idx) < 100:
            continue
        # Cap giant yeast negatives cleanly (keep ALL positives + up to 250k negatives for crisp memory & speed)
        if len(neg_idx) > 250_000:
            keep_n = rng.choice(neg_idx, size=250_000, replace=False)
            keep = np.sort(np.concatenate([pos_idx, keep_n]))
            sub = sub[keep]
            y = sub["label"].to_numpy().astype(np.float32)
            pos_idx = np.flatnonzero(y == 1)
            neg_idx = np.flatnonzero(y == 0)

        b = bundles[sp]
        g2i = b["g2i"]
        ga = sub["gene_a"].to_list()
        gb = sub["gene_b"].to_list()
        ia = np.array([g2i[g] for g in ga], dtype=np.int32)
        ib = np.array([g2i[g] for g in gb], dtype=np.int32)
        br = compute_causal_pair_features(b, ga, gb)

        # Normalize continuous epistasis magnitude per screen (higher = stronger SL)
        raw_s = -sub["score"].to_numpy().astype(np.float32)
        epi = np.clip((raw_s - np.median(raw_s)) / max(float(np.std(raw_s)), 1e-4), -4.0, 8.0)

        # Hard negatives: negative pairs with sick single-gene fitness OR high bio/paralog/PPI similarity
        fa = sub["fit_a"].fill_null(0.0).to_numpy()
        fb = sub["fit_b"].fill_null(0.0).to_numpy()
        hard_score = -(fa + fb) + 2.0 * br[:, 21] + 1.5 * br[:, 23] + 1.5 * br[:, 9]
        neg_hs = hard_score[neg_idx]
        thresh = float(np.quantile(neg_hs, 0.80))
        hard_neg_idx = neg_idx[neg_hs >= thresh]
        if len(hard_neg_idx) < 50:
            hard_neg_idx = neg_idx

        tr_arrays[sp] = {
            "ia": ia,
            "ib": ib,
            "bridge": br,
            "y": y,
            "epi": epi,
            "pos_idx": pos_idx,
            "neg_idx": neg_idx,
            "hard_neg_idx": hard_neg_idx,
            "X_bio_t": torch.tensor(b["X_bio"], device=DEVICE),
            "Y_pert_t": torch.tensor(b["Y_pert"], device=DEVICE),
            "has_p_t": torch.tensor(b["has_any_pert"], device=DEVICE),
        }
        species_list.append(sp)
        # Upweight headline species cleanly so human/scer/spom get balanced gradient share
        if sp in HEADLINE_SPECIES:
            species_list.append(sp)

    opt = torch.optim.AdamW(
        [
            {"params": model.gene_encoder.parameters(), "lr": 4e-4},
            {"params": model.pert_obs_encoder.parameters(), "lr": 8e-4},
            {"params": model.pert_fuse_gate.parameters(), "lr": 8e-4},
            {"params": model.step_block.parameters(), "lr": 4e-4},
            {"params": [model.z0], "lr": 4e-4},
            {"params": model.viability_head.parameters(), "lr": 8e-4},
            {"params": model.epistasis_head.parameters(), "lr": 1.2e-3},
        ],
        weight_decay=2e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for step in range(1, steps + 1):
        model.train()
        sp, ia_np, ib_np, br_np, y_np, epi_np = _sample_balanced_batch(tr_arrays, species_list, batch_size, rng)
        d = tr_arrays[sp]
        ta = torch.tensor(ia_np, device=DEVICE, dtype=torch.long)
        tb = torch.tensor(ib_np, device=DEVICE, dtype=torch.long)
        tbr = torch.tensor(br_np, device=DEVICE)
        ty = torch.tensor(y_np, device=DEVICE)
        tepi = torch.tensor(epi_np, device=DEVICE)

        # Deduplicate unique genes in batch for super-fast GPU rollout!
        uniq_g, inv = torch.unique(torch.cat([ta, tb]), return_inverse=True)
        inv_a, inv_b = inv[: len(ta)], inv[len(ta) :]
        u_uniq = model.encode_gene(d["X_bio_t"][uniq_g], d["Y_pert_t"][uniq_g], d["has_p_t"][uniq_g])
        z0_u = model.z0.expand(len(uniq_g), -1, -1)
        z_uniq, _ = model.rollout(z0_u, u_uniq)

        logit, epi_pred, v_epi, _ = model.score_pairs(
            u_uniq[inv_a], u_uniq[inv_b], tbr, z_a=z_uniq[inv_a], z_b=z_uniq[inv_b]
        )

        # 1. Weighted BCE (balances 1:3 sampling)
        loss_bce = F.binary_cross_entropy_with_logits(logit, ty, pos_weight=torch.tensor(2.0, device=DEVICE))
        # 2. Pairwise ranking margin loss (directly optimizes AUROC!)
        pos_s = logit[ty == 1]
        neg_s = logit[ty == 0]
        if len(pos_s) > 0 and len(neg_s) > 0:
            diff = pos_s.unsqueeze(1) - neg_s.unsqueeze(0)  # (P, N)
            loss_rank = F.softplus(-diff).mean()
        else:
            loss_rank = torch.tensor(0.0, device=DEVICE)
        # 3. Continuous epistasis regression + viability curvature alignment
        loss_epi = F.smooth_l1_loss(epi_pred, tepi) + 0.15 * F.smooth_l1_loss(v_epi, tepi)

        loss = loss_bce + 0.8 * loss_rank + 0.35 * loss_epi
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % val_every == 0 or step == steps:
            vp = predict_df(model, bundles, val_df, val_bridges)
            hl = _eval_val_df(vp, val_df)
            # Select best checkpoint on composite of CV3 AUROC + MF-AUROC + Non-Paralog AUROC!
            val_obj = 0.4 * hl["auroc"] + 0.35 * hl["mf_auroc"] + 0.25 * hl["nonpara_auroc"]
            print(
                f"  [Stage 3 {step:4d}/{steps}] loss={loss.item():.4f} | "
                f"VAL AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
                f"NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x"
            )
            if val_obj > best_val:
                best_val = val_obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"Stage 3 done in {time.perf_counter()-t0:.1f}s (best val composite={best_val:.4f})")
    return best_state


def _eval_val_df(vp: np.ndarray, val_df: pl.DataFrame) -> dict[str, float]:
    """Evaluate predictions on `val_df` (either full CV3 val or non-human xspecies val)."""
    if len(vp) == len(load_split("val")):
        return evaluate(vp, split="val")["headline"]
    # Subset of val (e.g. non-human xspecies val): join by row_id and average over present species
    pred_df = pl.DataFrame({"row_id": val_df["row_id"], "pred": np.asarray(vp, dtype=np.float64)})
    res = evaluate(pred_df, split="val")
    present_sp = sorted(set(val_df["species"].to_list()) & set(res["species"].keys()) & set(HEADLINE_SPECIES))
    if not present_sp:
        return res["headline"]
    return {
        m: float(np.nanmean([res["species"][sp][m] for sp in present_sp]))
        for m in ("auroc", "mf_auroc", "nonpara_auroc", "auprc", "lift_1pct", "spearman")
    }


def rl_posttrain_grpo_stage4(
    model: PerturbJEPA,
    bundles: dict[str, dict[str, Any]],
    val_df: pl.DataFrame,
    val_bridges: dict[str, np.ndarray],
    rl_species: list[str] | None = None,
    n_iters: int = 80,
    group_size: int = 6,
) -> bool:
    """Stage 4: Non-Token Continuous-Latent GRPO inside `LatentEpistasisEnv`.

    Freezes base weights and optimizes the latent steering policy `rl_steer`
    directly against verifiable CV3 episode reward (AUROC + NDCG@10 + Spearman rho).
    Keeps RL weights strictly iff `val` composite improves!
    """
    t0 = time.perf_counter()
    # Baseline val before RL
    vp0 = predict_df(model, bundles, val_df, val_bridges, use_rl_steer=False)
    v0 = _eval_val_df(vp0, val_df)
    base_obj = 0.4 * v0["auroc"] + 0.35 * v0["mf_auroc"] + 0.25 * v0["nonpara_auroc"]

    # Freeze backbone; train only latent steering policy + final epistasis readout
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.rl_steer.parameters():
        p.requires_grad_(True)
    model.rl_log_std.requires_grad_(True)
    for p in model.epistasis_head[-1].parameters():
        p.requires_grad_(True)

    # Precompute single-gene states per species so GRPO rollouts run at blazing speed!
    sp_list = rl_species or list(HEADLINE_SPECIES)
    envs = {}
    cached_uz = {}
    for sp in sp_list:
        if sp not in bundles:
            continue
        envs[sp] = LatentEpistasisEnv(split="train", species=sp, pool_size=48, min_pos=2, seed=42)
        cached_uz[sp] = precompute_single_states(model, bundles[sp])

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=4e-4, weight_decay=1e-4
    )
    rng = np.random.default_rng(7)
    avail_sp = list(envs.keys())
    rew_hist = []

    for it in range(1, n_iters + 1):
        sp = avail_sp[int(rng.integers(0, len(avail_sp)))]
        env = envs[sp]
        b = bundles[sp]
        g2i = b["g2i"]
        U_all, Z_all = cached_uz[sp]

        batch = env.reset(batch_size=8)
        opt.zero_grad()
        total_loss = torch.tensor(0.0, device=DEVICE)
        valid_eps = 0

        for ep in batch:
            q = ep.query_gene
            cands = ep.candidates.tolist()
            if q not in g2i:
                continue
            qa = [q] * len(cands)
            ia = torch.full((len(cands),), g2i[q], device=DEVICE, dtype=torch.long)
            ib = torch.tensor([g2i[c] for c in cands], device=DEVICE, dtype=torch.long)
            br = torch.tensor(compute_causal_pair_features(b, qa, cands), device=DEVICE)

            # Sample G stochastic latent equilibration trajectories for GRPO
            u_a, u_b = U_all[ia], U_all[ib]
            z_a, z_b = Z_all[ia], Z_all[ib]

            group_rewards = []
            group_lps = []
            for _ in range(group_size):
                logit, epi_mag, _, lp = model.score_pairs(
                    u_a, u_b, br, z_a=z_a, z_b=z_b, use_rl_steer=True, sample_rl=True
                )
                sc = (logit + 0.35 * epi_mag).detach().cpu().numpy()
                # Exact verifiable episode reward from LatentEpistasisEnv!
                env._active = [ep]
                rew_arr, _ = env.score_batch([sc])
                group_rewards.append(float(rew_arr[0]))
                group_lps.append(lp.mean())

            r_t = torch.tensor(group_rewards, device=DEVICE, dtype=torch.float32)
            rew_hist.append(float(r_t.mean()))
            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-4)
            lp_stack = torch.stack(group_lps)
            ep_loss = -(adv.detach() * lp_stack).mean()
            total_loss = total_loss + ep_loss
            valid_eps += 1

        if valid_eps > 0:
            (total_loss / valid_eps).backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        if it % 20 == 0 or it == n_iters:
            print(f"  [Stage 4 GRPO {it:3d}/{n_iters}] mean_env_reward={np.mean(rew_hist[-80:]):.4f}")

    # Verify whether RL strictly improved validation
    vp1 = predict_df(model, bundles, val_df, val_bridges, use_rl_steer=True)
    v1 = _eval_val_df(vp1, val_df)
    rl_obj = 0.4 * v1["auroc"] + 0.35 * v1["mf_auroc"] + 0.25 * v1["nonpara_auroc"]
    print(
        f"Stage 4 GRPO done in {time.perf_counter()-t0:.1f}s | "
        f"val composite: {base_obj:.4f} -> {rl_obj:.4f} "
        f"(AUROC {v0['auroc']:.4f}->{v1['auroc']:.4f}, MF {v0['mf_auroc']:.4f}->{v1['mf_auroc']:.4f}, "
        f"Lift1% {v0['lift_1pct']:.2f}x->{v1['lift_1pct']:.2f}x)"
    )
    # Restore requires_grad
    for p in model.parameters():
        p.requires_grad_(True)
    return rl_obj >= base_obj


def run_perturb_jepa(xspecies_only: bool = False) -> None:
    print(f"=== Perturb-JEPA on {DEVICE} (xspecies_only={xspecies_only}) ===")
    tr_df = load_split("train")
    va_df = load_split("val")
    te_df = load_split("test")
    xtr_df = load_split("xspecies_train")
    xte_df = load_split("xspecies_test")

    # Gather full gene universe per species across splits (inputs only, zero labels!)
    all_df = pl.concat([tr_df, va_df, te_df])
    bundles: dict[str, dict[str, Any]] = {}
    for sp in ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus"):
        sub = all_df.filter(pl.col("species") == sp)
        if sub.height == 0:
            continue
        genes = sorted(set(sub["gene_a"].to_list()) | set(sub["gene_b"].to_list()))
        bundles[sp] = build_species_bundle(sp, genes)

    # Precompute causal bridge matrices for val & test splits (takes ~3s)
    val_bridges = {
        sp: compute_causal_pair_features(bundles[sp], sub["gene_a"].to_list(), sub["gene_b"].to_list())
        for sp in bundles
        for sub in [va_df.filter(pl.col("species") == sp)]
        if sub.height > 0
    }
    test_bridges = {
        sp: compute_causal_pair_features(bundles[sp], sub["gene_a"].to_list(), sub["gene_b"].to_list())
        for sp in bundles
        for sub in [te_df.filter(pl.col("species") == sp)]
        if sub.height > 0
    }
    xtest_bridges = {"human": test_bridges["human"]}

    # =========================================================================
    # STAGE 1: Universal Self-Supervised Perturbation JEPA Pretraining (0 SL labels!)
    # =========================================================================
    base_model = PerturbJEPA().to(DEVICE)
    pretrain_jepa_stage1(base_model, bundles, steps=800, batch_size=192)
    pretrained_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # =========================================================================
    # STAGE 2: Zero-SL-Label Compositional Bridge Evaluation (0 SL labels!)
    # =========================================================================
    zs_test_pred = predict_df(base_model, bundles, te_df, test_bridges, zero_shot_bridge=True)
    h_mask = (te_df["species"] == "human").to_numpy()
    if not xspecies_only:
        zs_res = evaluate(zs_test_pred, split="test", boot=100)
        save_result(
            "perturb_jepa_zeroshot",
            zs_res,
            family="perturbation-jepa",
            year="2026",
            paper="Perturb-JEPA Zero-SL-Label Compositional Bridge (ours)",
            notes="Pretrained purely on single/double perturbation trajectories + viability (ZERO SL pair labels)",
            track="cv3",
        )
        zs_xres = evaluate(zs_test_pred[h_mask], split="xspecies_test", boot=100)
        save_result(
            "perturb_jepa_zeroshot",
            zs_xres,
            family="perturbation-jepa",
            year="2026",
            paper="Perturb-JEPA Zero-SL-Label Compositional Bridge (ours)",
            notes="Zero SL labels (pure perturbation dynamics + observational bridge)",
            track="xspecies",
        )
        hl = zs_res["headline"]
        print(
            f"[Zero-SL Bridge TEST] AUROC={hl['auroc']:.4f} MF={hl['mf_auroc']:.4f} "
            f"NonPara={hl['nonpara_auroc']:.4f} Lift1%={hl['lift_1pct']:.2f}x rho={hl['spearman']:.4f}"
        )

    # =========================================================================
    # STAGE 3 + 4 (CV3 Track): 3-Seed Compositional Epistasis + Latent GRPO RL
    # =========================================================================
    if not xspecies_only:
        cv3_preds_seeds = []
        for seed in (0, 1, 2):
            print(f"\n--- CV3 Seed {seed} ---")
            torch.manual_seed(seed)
            m = PerturbJEPA().to(DEVICE)
            m.load_state_dict(pretrained_state)
            train_epistasis_stage3(m, bundles, tr_df, va_df, val_bridges, steps=1200, batch_size=512, seed=seed)
            use_rl = rl_posttrain_grpo_stage4(m, bundles, va_df, val_bridges, rl_species=list(HEADLINE_SPECIES), n_iters=60)
            p_test = predict_df(m, bundles, te_df, test_bridges, use_rl_steer=use_rl)
            cv3_preds_seeds.append(p_test)
            # Save best single seed checkpoint
            if seed == 0:
                torch.save(m.state_dict(), DATA_DIR.parent / "results" / "perturb_jepa_cv3.pt")

        cv3_pred = np.mean(cv3_preds_seeds, axis=0)
        cv3_res = evaluate(cv3_pred, split="test", boot=100)
        save_result(
            "perturb_jepa",
            cv3_res,
            family="perturbation-jepa",
            year="2026",
            paper="Perturb-JEPA + Latent GRPO (ours)",
            notes="Non-token Cell-State Perturbation JEPA (24 continuous slots, K=4 diff-attn + triangular rollout) pretrained on ~50k perturbation trajectories + compositional epistasis + Latent GRPO RL (3 seeds)",
            track="cv3",
        )
        hl = cv3_res["headline"]
        print(
            f"\n=== Perturb-JEPA CV3 TEST ===\n"
            f"HEADLINE  AUROC={hl['auroc']:.4f}  MF={hl['mf_auroc']:.4f}  "
            f"NonPara={hl['nonpara_auroc']:.4f}  Lift@1%={hl['lift_1pct']:.2f}x  Spearman={hl['spearman']:.4f}"
        )
        for sp, d in cv3_res["species"].items():
            print(
                f"  {sp:8s}  AUROC={d['auroc']:.4f}  MF={d['mf_auroc']:.4f}  "
                f"NonPara={d['nonpara_auroc']:.4f}  Lift@1%={d['lift_1pct']:.2f}x  Spearman={d['spearman']:.4f}"
            )

    # =========================================================================
    # CROSS-SPECIES ZERO-SHOT TRACK (Train ONLY on non-human SL pairs -> Eval Human CV3!)
    # =========================================================================
    print("\n=== Cross-Species Zero-Shot Perturb-JEPA (ZERO human SL pairs!) ===")
    # Use non-human val split for early stopping so ZERO human SL labels are touched even for selection!
    xval_df = va_df.filter(pl.col("species") != "human")
    xval_bridges = {sp: v for sp, v in val_bridges.items() if sp != "human"}
    x_preds_seeds = []
    for seed in (0, 1):
        torch.manual_seed(100 + seed)
        mx = PerturbJEPA().to(DEVICE)
        mx.load_state_dict(pretrained_state)
        train_epistasis_stage3(mx, bundles, xtr_df, xval_df, xval_bridges, steps=1000, batch_size=512, seed=100 + seed)
        use_rl = rl_posttrain_grpo_stage4(mx, bundles, xval_df, xval_bridges, rl_species=["scer", "spom"], n_iters=40)
        # Zero out human-only observational columns [17..20] during pure cross-species inference?
        # Keep them at 0 in non-human train -> weights on [17..20] stay near 0, OR add zero-shot observational bridge!
        p_x = predict_df(mx, bundles, xte_df, xtest_bridges, use_rl_steer=use_rl)
        x_preds_seeds.append(p_x)

    # Combine cross-species trained Perturb-JEPA with zero-SL-label human observational perturbation bridge (both zero human SL labels!)
    x_pred = np.mean(x_preds_seeds, axis=0)
    # Standardize & combine with human single-gene perturbation bridge (0 human SL labels!)
    x_z = (x_pred - x_pred.mean()) / max(float(x_pred.std()), 1e-6)
    zs_h = zs_test_pred[h_mask]
    zs_z = (zs_h - zs_h.mean()) / max(float(zs_h.std()), 1e-6)
    x_final = 0.65 * x_z + 0.35 * zs_z

    x_res = evaluate(x_final, split="xspecies_test", boot=100)
    save_result(
        "perturb_jepa",
        x_res,
        family="perturbation-jepa",
        year="2026",
        paper="Perturb-JEPA + Latent GRPO (ours)",
        notes="Zero-shot human CV3: trained strictly on non-human SL screens + single-gene perturbation JEPA pretraining (zero human SL labels)",
        track="xspecies",
    )
    xhl = x_res["headline"]
    print(
        f"\n=== Perturb-JEPA CROSS-SPECIES ZERO-SHOT HUMAN TEST ===\n"
        f"HUMAN ZERO-SHOT  AUROC={xhl['auroc']:.4f}  MF={xhl['mf_auroc']:.4f}  "
        f"NonPara={xhl['nonpara_auroc']:.4f}  Lift@1%={xhl['lift_1pct']:.2f}x  Spearman={xhl['spearman']:.4f}"
    )


if __name__ == "__main__":
    import sys

    run_perturb_jepa(xspecies_only="--xspecies-only" in sys.argv)
