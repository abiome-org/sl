"""Unified multi-species perturbation corpus and inductive biological universe for Principia."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from sl.data import ALL_SPECIES, DATA_DIR, ensure_data_links, load_split
from sl.features import EMBEDDING_REGISTRY, load_gene_embeddings, load_gene_sets, load_pair_edges

CACHE_DIR = DATA_DIR / "principia_cache"
CACHE_VERSION = "v1"

# Perturbation mode IDs (signed biological intervention semantics)
MODE_KO = 0      # CRISPR KO / deletion / tet-off
MODE_KD = 1      # shRNA / CRISPRi knockdown
MODE_OE = 2      # Overexpression / CRISPRa
MODE_DRUG = 3    # Small-molecule perturbation mapped to gene targets
MODE_DOUBLE = 4  # Combinatorial genetic double perturbation
NUM_MODES = 5

MAX_TARGETS = 6

# Transcriptional / proteomic perturbation corpora: (name, mode, species_hint)
PERT_CORPORA: list[tuple[str, int, str]] = [
    ("tahoe100m", MODE_DRUG, "human"),
    ("lincs_xpr_cell", MODE_KO, "human"),
    ("lincs_sh_cgs", MODE_KD, "human"),
    ("lincs_oe_cell", MODE_OE, "human"),
    ("xatlas_orion", MODE_KO, "human"),
    ("viperturb_gw", MODE_KO, "human"),
    ("replogle2022_k562_gwps", MODE_KD, "human"),
    ("replogle2022_rpe1", MODE_KD, "human"),
    ("replogle_nadig", MODE_KD, "human"),
    ("replogle2022_k562_essential", MODE_KD, "human"),
    ("feng2026_ipsc_gw", MODE_KO, "human"),
    ("ipsc_kolf_pan", MODE_KO, "human"),
    ("creeds_human", MODE_KO, "human"),
    ("frangieh2021", MODE_KO, "human"),
    ("jiang2025", MODE_KO, "human"),
    ("tian2021_crispri", MODE_KD, "human"),
    ("tian2021_crispra", MODE_OE, "human"),
    ("adamson2016", MODE_KD, "human"),
    ("vcc2025_h1", MODE_KO, "human"),
    ("norman2019", MODE_DOUBLE, "human"),
    ("wessels2023", MODE_DOUBLE, "human"),
    ("oeztuerk2022_pombe_proteome", MODE_KO, "spom"),
    ("kemmeren2014_deleteome", MODE_KO, "scer"),
    ("holstege_doubles", MODE_DOUBLE, "scer"),
    ("hughes2000_rosetta", MODE_KO, "scer"),
    ("mnaimneh2004_tet", MODE_KO, "scer"),
    ("hu2007_tf_deletions", MODE_KO, "scer"),
    ("invivo_brain_gene", MODE_KO, "mmus"),
    ("creeds_mouse", MODE_KO, "mmus"),
]

# Viability / fitness landscape corpora (rows = contexts/conditions, cols = perturbed genes)
VIAB_CORPORA: list[tuple[str, str]] = [
    ("depmap_26q1", "human"),
    ("orcs_human", "human"),
    ("demeter2", "human"),
    ("projectscore", "human"),
    ("yeastphenome_haphom", "scer"),
    ("yeastphenome_het", "scer"),
    ("hillenmeyer2008_chemgen", "scer"),
    ("rodriguezlopez2023_phenomics", "spom"),
]

SPECIES_LIST = ["human", "scer", "spom", "mmus", "bsub", "cele", "dmel"]
SP_TO_ID = {sp: i for i, sp in enumerate(SPECIES_LIST)}

AF_COLS = [
    "n_res", "plddt_mean", "plddt_median", "frac_lt50", "frac_50_70",
    "frac_70_90", "frac_ge90", "longest_disordered", "n_conf_segments",
    "rg", "rg_norm", "asphericity", "mean_neighbors", "rel_contact_order",
    "frac_helix", "frac_strand", "frac_coil",
]


def _l2_norm(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, np.maximum(n, 1e-8), dtype=np.float32)


def _norm_adj(n: int, edges: dict[tuple[str, str], float], g2i: dict[str, int]) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for (a, b), w in edges.items():
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is None or ib is None or ia == ib or not math.isfinite(w) or w <= 0:
            continue
        rows.extend([ia, ib])
        cols.extend([ib, ia])
        vals.extend([float(w), float(w)])
    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    A = sparse.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    D = sparse.diags(inv_sqrt)
    return (D @ A @ D).tocsr()


def _load_raw_view_all(view_name: str, gene_keys: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Load raw unit-normalized embedding matrix aligned to `(species, gene_id)` keys."""
    fname, col = EMBEDDING_REGISTRY[view_name]
    p = DATA_DIR / "features" / fname
    key_to_i = {k: i for i, k in enumerate(gene_keys)}
    if not p.exists():
        return np.zeros((len(gene_keys), 1), dtype=np.float32), np.zeros(len(gene_keys), dtype=np.float32)

    df = pl.scan_parquet(p).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id", col]).collect()
    sps = df["species"].to_list()
    gids = df["gene_id"].to_list()
    vecs = df[col].to_list()
    dim = 0
    for v in vecs:
        if v is not None and len(v) > 0:
            dim = len(v)
            break
    if dim == 0:
        return np.zeros((len(gene_keys), 1), dtype=np.float32), np.zeros(len(gene_keys), dtype=np.float32)

    mat = np.zeros((len(gene_keys), dim), dtype=np.float32)
    cov = np.zeros(len(gene_keys), dtype=np.float32)
    for sp, g, v in zip(sps, gids, vecs):
        idx = key_to_i.get((sp, g))
        if idx is not None and v is not None and len(v) == dim:
            arr = np.asarray(v, dtype=np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            nm = float(np.linalg.norm(arr))
            if nm > 1e-8:
                mat[idx] = arr / nm
                cov[idx] = 1.0
    return mat, cov


def _fit_shared_svd(
    mat: np.ndarray,
    cov: np.ndarray,
    fit_mask: np.ndarray,
    species_ids: np.ndarray,
    n_comp: int,
) -> np.ndarray:
    """Per-species mean-center using train genes only, then fit ONE shared cross-species SVD."""
    n, d = mat.shape
    if d <= 1 or cov.sum() < 10:
        return np.zeros((n, n_comp), dtype=np.float32)
    centered = mat.copy()
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        if m_sp.sum() == 0:
            continue
        m_fit = m_sp & fit_mask
        mu = centered[m_fit].mean(axis=0) if m_fit.sum() >= 16 else centered[m_sp].mean(axis=0)
        centered[m_sp] -= mu
        centered[m_sp] = _l2_norm(centered[m_sp])

    k = min(n_comp, d, max(1, int((fit_mask & (cov > 0.5)).sum()) - 1))
    svd = TruncatedSVD(n_components=k, random_state=0)
    fit_idx = np.flatnonzero(fit_mask & (cov > 0.5))
    svd.fit(centered[fit_idx])
    proj = svd.transform(centered).astype(np.float32)
    proj = np.where(cov[:, None] > 0.5, _l2_norm(proj), 0.0).astype(np.float32)
    if k < n_comp:
        out = np.zeros((n, n_comp), dtype=np.float32)
        out[:, :k] = proj
        return out
    return proj


def _load_per_species_svd(
    view_name: str,
    gene_keys: list[tuple[str, str]],
    species_ids: np.ndarray,
    fit_mask: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load per-species embedding/SVD views (used in CV3; masked out in xspecies zero-shot)."""
    mat, cov = _load_raw_view_all(view_name, gene_keys)
    n, d = mat.shape
    out = np.zeros((n, n_comp), dtype=np.float32)
    if d <= 1:
        return out, cov
    for sp_id in range(len(SPECIES_LIST)):
        m_sp = (species_ids == sp_id) & (cov > 0.5)
        cnt = int(m_sp.sum())
        if cnt < 4:
            continue
        sub = mat[m_sp]
        if d <= n_comp:
            out[m_sp, :d] = _l2_norm(sub)
        else:
            m_fit = m_sp & fit_mask
            fit_rows = mat[m_fit] if int(m_fit.sum()) >= n_comp + 4 else sub
            k = min(n_comp, d, fit_rows.shape[0] - 1)
            svd = TruncatedSVD(n_components=k, random_state=0).fit(fit_rows)
            out[m_sp, :k] = _l2_norm(svd.transform(sub).astype(np.float32))
    return out, cov


def _load_drug_targets() -> dict[str, list[str]]:
    p = DATA_DIR / "outcomes" / "drug_targets" / "table.parquet"
    if not p.exists():
        return {}
    df = pl.read_parquet(p).filter(pl.col("species") == "human")
    out: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    # Sort primary targets first so multi-target drugs keep their highest-confidence targets
    if "primary" in df.columns:
        df = df.sort("primary", descending=True)
    for dn, ga in zip(df["drug_name"].to_list(), df["gene_a"].to_list()):
        if not dn or not ga:
            continue
        key = dn.lower().strip()
        s = seen.setdefault(key, set())
        if ga not in s and len(s) < MAX_TARGETS:
            s.add(ga)
            out.setdefault(key, []).append(ga)
    return out


def build_principia_cache(force: bool = False) -> Path:
    """Build shared gene universe + standardized FP16 perturbation/viability cache on disk."""
    ensure_data_links()
    meta_path = CACHE_DIR / "meta.json"
    if meta_path.exists() and not force:
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("version") == CACHE_VERSION:
                return CACHE_DIR
        except Exception:
            pass

    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "corpora").mkdir(exist_ok=True)
    (CACHE_DIR / "viab").mkdir(exist_ok=True)

    # 1. Gather complete multi-species gene vocabulary across SLB 1 splits, families, and perturbation corpora
    gene_set: set[tuple[str, str]] = set()
    fam_df = pl.read_parquet(DATA_DIR / "slb1" / "families.parquet")
    gene_split_map: dict[tuple[str, str], int] = {}
    split_code = {"train": 0, "val": 1, "test": 2}
    for sp, g, s in zip(fam_df["species"].to_list(), fam_df["gene"].to_list(), fam_df["split"].to_list()):
        if sp in SP_TO_ID and g:
            gene_set.add((sp, g))
            gene_split_map[(sp, g)] = split_code.get(s, 0)

    for split_name in ("train", "val", "test"):
        sdf = load_split(split_name)
        sc = split_code[split_name]
        for sp, ga, gb in zip(sdf["species"].to_list(), sdf["gene_a"].to_list(), sdf["gene_b"].to_list()):
            if sp in SP_TO_ID:
                gene_set.add((sp, ga))
                gene_set.add((sp, gb))
                gene_split_map.setdefault((sp, ga), sc)
                gene_split_map.setdefault((sp, gb), sc)

    out_dir = DATA_DIR / "outcomes"
    drug_targets = _load_drug_targets()

    for cname, mode, sp_hint in PERT_CORPORA:
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp in SP_TO_ID and "gene" in var.columns:
            for g in var["gene"].drop_nulls().to_list():
                gene_set.add((vsp, g))
        osp = obs["species"][0] if "species" in obs.columns and obs.height > 0 else sp_hint
        if osp in SP_TO_ID:
            if "gene_a" in obs.columns:
                for g in obs["gene_a"].drop_nulls().to_list():
                    gene_set.add((osp, g))
            if "gene_b" in obs.columns:
                for g in obs["gene_b"].drop_nulls().to_list():
                    gene_set.add((osp, g))
            if mode == MODE_DRUG and "drug" in obs.columns:
                for d in obs["drug"].drop_nulls().unique().to_list():
                    for tg in drug_targets.get(d.lower().strip(), []):
                        gene_set.add((osp, tg))

    for vname, sp_hint in VIAB_CORPORA:
        vp = out_dir / vname
        if not (vp / "X.npy").exists():
            continue
        var = pl.read_parquet(vp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp in SP_TO_ID and "gene" in var.columns:
            for g in var["gene"].drop_nulls().to_list():
                gene_set.add((vsp, g))

    gene_keys = sorted(gene_set)
    n_genes = len(gene_keys)
    key_to_i = {k: i for i, k in enumerate(gene_keys)}
    species_ids = np.array([SP_TO_ID[sp] for sp, _ in gene_keys], dtype=np.int16)
    gene_splits = np.array([gene_split_map.get(k, 0) for k in gene_keys], dtype=np.int8)
    # Fit SVDs and scalers strictly on non-holdout (split == 0) genes
    fit_mask = gene_splits == 0

    print(
        f"[corpus] Gene universe: {n_genes:,d} genes across {len(SPECIES_LIST)} species "
        f"(train={int((gene_splits==0).sum()):,d}, val={int((gene_splits==1).sum()):,d}, test={int((gene_splits==2).sum()):,d})"
    )

    # 2. Universal cross-species embeddings (identical coordinates across all species)
    esmc_raw, esmc_cov = _load_raw_view_all("esmc_6b", gene_keys)
    esmc_128 = _fit_shared_svd(esmc_raw, esmc_cov, fit_mask, species_ids, 128)
    del esmc_raw

    saprot_raw, saprot_cov = _load_raw_view_all("saprot_1b", gene_keys)
    saprot_64 = _fit_shared_svd(saprot_raw, saprot_cov, fit_mask, species_ids, 64)
    del saprot_raw

    harrier_raw, harrier_cov = _load_raw_view_all("harrier_0p6b", gene_keys)
    harrier_64 = _fit_shared_svd(harrier_raw, harrier_cov, fit_mask, species_ids, 64)
    del harrier_raw

    qwen_raw, qwen_cov = _load_raw_view_all("qwen3_4b_256", gene_keys)
    qwen_64 = _fit_shared_svd(qwen_raw, qwen_cov, fit_mask, species_ids, 64)
    del qwen_raw

    medcpt_raw, medcpt_cov = _load_raw_view_all("medcpt", gene_keys)
    medcpt_64 = _fit_shared_svd(medcpt_raw, medcpt_cov, fit_mask, species_ids, 64)
    del medcpt_raw

    # AlphaFold 3D structural descriptors (17d standardized on train genes + coverage)
    af_mat = np.zeros((n_genes, len(AF_COLS)), dtype=np.float32)
    af_cov = np.zeros(n_genes, dtype=np.float32)
    af_path = DATA_DIR / "features" / "structure_af.parquet"
    if af_path.exists():
        af_df = pl.scan_parquet(af_path).filter(pl.col("species").is_in(SPECIES_LIST)).select(["species", "gene_id"] + AF_COLS).collect()
        vals = af_df.select(AF_COLS).to_numpy().astype(np.float32)
        for row_i, (sp, g) in enumerate(zip(af_df["species"].to_list(), af_df["gene_id"].to_list())):
            idx = key_to_i.get((sp, g))
            if idx is not None:
                v = np.nan_to_num(vals[row_i], nan=0.0, posinf=0.0, neginf=0.0)
                af_mat[idx] = v
                af_cov[idx] = 1.0
        af_fit = fit_mask & (af_cov > 0.5)
        if af_fit.sum() > 16:
            mu = af_mat[af_fit].mean(axis=0)
            sd = np.maximum(af_mat[af_fit].std(axis=0), 1e-6)
            af_mat = np.where(af_cov[:, None] > 0.5, np.clip((af_mat - mu) / sd, -5.0, 5.0), 0.0).astype(np.float32)

    # 3. Inductive 1-hop & 2-hop biological graph context over universal esmc/harrier features
    ppi_ctx = np.zeros((n_genes, 96), dtype=np.float32)
    str_ctx = np.zeros((n_genes, 96), dtype=np.float32)
    para_ctx = np.zeros((n_genes, 64), dtype=np.float32)
    hop2_ctx = np.zeros((n_genes, 64), dtype=np.float32)
    deg_feats = np.zeros((n_genes, 6), dtype=np.float32)

    base_96 = np.concatenate([esmc_128[:, :64], harrier_64[:, :32]], axis=1)
    base_64 = esmc_128[:, :64]

    for sp_id, sp in enumerate(SPECIES_LIST):
        sp_idx = np.flatnonzero(species_ids == sp_id)
        if len(sp_idx) == 0:
            continue
        sp_genes = [gene_keys[i][1] for i in sp_idx]
        g2local = {g: j for j, g in enumerate(sp_genes)}
        n_sp = len(sp_idx)

        A_ppi = _norm_adj(n_sp, load_pair_edges(sp, "ppi"), g2local)
        A_str = _norm_adj(n_sp, load_pair_edges(sp, "string"), g2local)
        para_edges = load_pair_edges(sp, "paralog")
        diam_edges = load_pair_edges(sp, "diamond")
        merged_para = dict(para_edges)
        for k, v in diam_edges.items():
            merged_para[k] = max(merged_para.get(k, 0.0), v)
        A_para = _norm_adj(n_sp, merged_para, g2local)

        b96 = base_96[sp_idx]
        b64 = base_64[sp_idx]
        p1 = A_ppi @ b96
        s1 = A_str @ b96
        pa1 = A_para @ b64
        # 2-hop pathway & paralog-of-partner buffering neighborhood
        h2 = 0.5 * (A_ppi @ (A_ppi @ b64)) + 0.5 * (A_para @ (A_ppi @ b64))

        ppi_ctx[sp_idx] = _l2_norm(p1)
        str_ctx[sp_idx] = _l2_norm(s1)
        para_ctx[sp_idx] = _l2_norm(pa1)
        hop2_ctx[sp_idx] = _l2_norm(h2)

        go_sets = load_gene_sets(sp, "go")
        cpx_sets = load_gene_sets(sp, "complexes")
        deg_ppi = np.log1p(np.diff(A_ppi.indptr).astype(np.float32))
        deg_str = np.log1p(np.diff(A_str.indptr).astype(np.float32))
        deg_par = np.log1p(np.diff(A_para.indptr).astype(np.float32))
        deg_go = np.log1p(np.array([len(go_sets.get(g, ())) for g in sp_genes], dtype=np.float32))
        deg_cpx = np.log1p(np.array([len(cpx_sets.get(g, ())) for g in sp_genes], dtype=np.float32))
        max_para = np.zeros(n_sp, dtype=np.float32)
        for (a, b), w in merged_para.items():
            ia, ib = g2local.get(a), g2local.get(b)
            if ia is not None and ib is not None:
                if w > max_para[ia]:
                    max_para[ia] = w
                if w > max_para[ib]:
                    max_para[ib] = w
        deg_feats[sp_idx] = np.stack([deg_ppi, deg_str, deg_par, deg_go, deg_cpx, max_para], axis=1)

    # Standardize deg_feats strictly on train genes
    d_mu = deg_feats[fit_mask].mean(axis=0)
    d_sd = np.maximum(deg_feats[fit_mask].std(axis=0), 1e-6)
    deg_feats = np.clip((deg_feats - d_mu) / d_sd, -5.0, 5.0).astype(np.float32)

    cov_flags = np.stack([esmc_cov, saprot_cov, harrier_cov, qwen_cov, medcpt_cov, af_cov], axis=1).astype(np.float32)

    # Universal block (733d): identical coordinate semantics across all species
    X_univ = np.concatenate(
        [esmc_128, saprot_64, harrier_64, qwen_64, medcpt_64, af_mat, ppi_ctx, str_ctx, para_ctx, hop2_ctx, deg_feats, cov_flags],
        axis=1,
    ).astype(np.float32)

    # 4. Per-species block (320d): active in CV3, zeroed in xspecies zero-shot
    go_64, _ = _load_per_species_svd("go_svd", gene_keys, species_ids, fit_mask, 64)
    dom_32, _ = _load_per_species_svd("domain_svd", gene_keys, species_ids, fit_mask, 32)
    # Species expression
    expr_32 = np.zeros((n_genes, 32), dtype=np.float32)
    for sp_name, vname in [("human", "expr_gtex"), ("scer", "expr_scer_ymc"), ("spom", "expr_spom_cc")]:
        e_mat, _ = _load_per_species_svd(vname, gene_keys, species_ids, fit_mask, 32)
        m = species_ids == SP_TO_ID[sp_name]
        expr_32[m] = e_mat[m]
    state_64, _ = _load_per_species_svd("state_se600m", gene_keys, species_ids, fit_mask, 64)
    tahoe_64, _ = _load_per_species_svd("tahoe_x1_3b", gene_keys, species_ids, fit_mask, 64)
    gf_64, _ = _load_per_species_svd("geneformer_v2", gene_keys, species_ids, fit_mask, 64)
    X_spec = np.concatenate([go_64, dom_32, expr_32, state_64, tahoe_64, gf_64], axis=1).astype(np.float32)

    np.save(CACHE_DIR / "X_univ.npy", X_univ)
    np.save(CACHE_DIR / "X_spec.npy", X_spec)
    np.save(CACHE_DIR / "species_ids.npy", species_ids)
    np.save(CACHE_DIR / "gene_splits.npy", gene_splits)
    pl.DataFrame({
        "gene_idx": np.arange(n_genes, dtype=np.int32),
        "species": [sp for sp, _ in gene_keys],
        "gene_id": [g for _, g in gene_keys],
        "split": gene_splits,
    }).write_parquet(CACHE_DIR / "genes.parquet")
    print(f"[corpus] Saved inductive gene features: X_univ={X_univ.shape}, X_spec={X_spec.shape} in {time.perf_counter()-t0:.1f}s")

    # 5. Pack standardized FP16 perturbation trajectories with strict CV3 family splits
    context_vocab: dict[str, int] = {"<unk>": 0}
    pert_meta: list[dict[str, Any]] = []
    tot_tr_rows = 0
    tot_va_rows = 0
    tot_entries = 0

    for cid, (cname, mode, sp_hint) in enumerate(PERT_CORPORA):
        cp = out_dir / cname
        if not (cp / "X.npy").exists():
            continue
        X_raw = np.load(cp / "X.npy", mmap_mode="r")
        obs = pl.read_parquet(cp / "obs.parquet")
        var = pl.read_parquet(cp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        osp = obs["species"][0] if "species" in obs.columns and obs.height > 0 else sp_hint
        if vsp not in SP_TO_ID or osp not in SP_TO_ID:
            continue

        # Map readout columns to global gene_idx
        col_keep = []
        col_gids = []
        seen_c: set[int] = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = key_to_i.get((vsp, g)) if g else None
            if gi is not None and gi not in seen_c:
                seen_c.add(gi)
                col_keep.append(ci)
                col_gids.append(gi)
        if len(col_keep) < 32:
            continue
        col_keep_arr = np.asarray(col_keep, dtype=np.int32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)

        # Map each row's perturbation target gene(s), mode, dose, context, and strict CV3 split
        ga_list = obs["gene_a"].to_list() if "gene_a" in obs.columns else [None] * obs.height
        gb_list = obs["gene_b"].to_list() if "gene_b" in obs.columns else [None] * obs.height
        pt_list = obs["pert_type"].to_list() if "pert_type" in obs.columns else [None] * obs.height
        drug_list = obs["drug"].to_list() if "drug" in obs.columns else [None] * obs.height
        dose_list = obs["dose_um"].to_list() if "dose_um" in obs.columns else [0.0] * obs.height
        cell_list = obs["cell"].to_list() if "cell" in obs.columns else [cname] * obs.height

        row_keep = []
        row_targets = []
        row_modes = []
        row_doses = []
        row_ctxs = []
        row_splits = []

        for ri in range(obs.height):
            pt = str(pt_list[ri] or "").lower()
            if pt == "control":
                continue
            tgs: list[int] = []
            rmode = mode
            if mode == MODE_DRUG:
                dn = drug_list[ri]
                if dn:
                    for tg in drug_targets.get(str(dn).lower().strip(), []):
                        gi = key_to_i.get((osp, tg))
                        if gi is not None and gi not in tgs:
                            tgs.append(gi)
            else:
                ga = ga_list[ri]
                gb = gb_list[ri]
                if ga:
                    gi = key_to_i.get((osp, ga))
                    if gi is not None:
                        tgs.append(gi)
                if gb:
                    gj = key_to_i.get((osp, gb))
                    if gj is not None and gj not in tgs:
                        tgs.append(gj)
                if len(tgs) >= 2:
                    rmode = MODE_DOUBLE
                elif mode == MODE_DOUBLE and len(tgs) == 1:
                    rmode = MODE_KO
            if not tgs:
                continue
            tgs = tgs[:MAX_TARGETS]

            # Strict CV3 split: exclude test-family perturbations (split==2), hold out val-family (split==1)
            splits_t = [int(gene_splits[g]) for g in tgs]
            if any(s == 2 for s in splits_t):
                rsplit = 2
            elif any(s == 1 for s in splits_t):
                rsplit = 1
            else:
                rsplit = 0
            if rsplit == 2:
                continue  # never store or touch test-family perturbation inputs

            pad = tgs + [-1] * (MAX_TARGETS - len(tgs))
            ctx_str = f"{cname}:{cell_list[ri] or 'default'}"
            if ctx_str not in context_vocab:
                context_vocab[ctx_str] = len(context_vocab)
            dv = dose_list[ri]
            dose_f = float(math.log1p(max(0.0, float(dv)))) if (dv is not None and math.isfinite(float(dv))) else 0.0

            row_keep.append(ri)
            row_targets.append(pad)
            row_modes.append(rmode)
            row_doses.append(dose_f)
            row_ctxs.append(context_vocab[ctx_str])
            row_splits.append(rsplit)

        if len(row_keep) < 8:
            continue
        row_keep_arr = np.asarray(row_keep, dtype=np.int32)
        row_splits_arr = np.asarray(row_splits, dtype=np.int8)
        tr_pos = np.flatnonzero(row_splits_arr == 0)
        va_pos = np.flatnonzero(row_splits_arr == 1)
        if len(tr_pos) < 4:
            continue

        # Estimate corpus robust global mean & std strictly from train rows so unit-variance NLL baseline = 1.4189 nats
        rng_s = np.random.default_rng(cid)
        samp_r = tr_pos[rng_s.choice(len(tr_pos), size=min(256, len(tr_pos)), replace=False)]
        samp_c = col_keep_arr[rng_s.choice(len(col_keep_arr), size=min(1024, len(col_keep_arr)), replace=False)]
        sample_blk = np.asarray(X_raw[row_keep_arr[samp_r]][:, samp_c], dtype=np.float32)
        fin = sample_blk[np.isfinite(sample_blk)]
        if len(fin) < 64:
            continue
        c_mu = float(np.mean(fin))
        c_sd = float(np.std(fin))
        if c_sd < 1e-6:
            continue

        # Stream-pack standardized float16 matrix to disk (chunked to keep peak RAM tiny)
        n_r = len(row_keep_arr)
        n_c = len(col_keep_arr)
        out_fp = CACHE_DIR / "corpora" / f"{cname}.npy"
        X_out = np.lib.format.open_memmap(out_fp, mode="w+", dtype=np.float16, shape=(n_r, n_c))
        chunk = 2048
        for s0 in range(0, n_r, chunk):
            s1 = min(n_r, s0 + chunk)
            blk = np.asarray(X_raw[row_keep_arr[s0:s1]][:, col_keep_arr], dtype=np.float32)
            # Preserve NaNs so invalid entries are masked cleanly in NLL
            blk = (blk - c_mu) / c_sd
            blk = np.where(np.isfinite(blk), np.clip(blk, -8.0, 8.0), np.nan)
            X_out[s0:s1] = blk.astype(np.float16)
        del X_out

        np.savez(
            CACHE_DIR / "corpora" / f"{cname}_meta.npz",
            col_gids=col_gids_arr,
            targets=np.asarray(row_targets, dtype=np.int32),
            modes=np.asarray(row_modes, dtype=np.int8),
            doses=np.asarray(row_doses, dtype=np.float32),
            ctxs=np.asarray(row_ctxs, dtype=np.int32),
            splits=row_splits_arr,
        )
        pert_meta.append({
            "name": cname,
            "corpus_id": cid,
            "species": osp,
            "species_id": SP_TO_ID[osp],
            "n_rows": int(n_r),
            "n_train": int(len(tr_pos)),
            "n_val": int(len(va_pos)),
            "n_cols": int(n_c),
            "mu": c_mu,
            "sd": c_sd,
        })
        tot_tr_rows += len(tr_pos)
        tot_va_rows += len(va_pos)
        tot_entries += n_r * n_c

    print(
        f"[corpus] Packed {len(pert_meta)} perturbation corpora: "
        f"{tot_tr_rows:,d} train + {tot_va_rows:,d} held-out-gene val trajectories "
        f"({tot_entries/1e9:.2f}B readout entries) in {time.perf_counter()-t0:.1f}s"
    )

    # 6. Pack standardized FP16 viability landscapes (rows = contexts, cols = perturbed genes)
    viab_meta: list[dict[str, Any]] = []
    tot_v_entries = 0
    for vid, (vname, sp_hint) in enumerate(VIAB_CORPORA):
        vp = out_dir / vname
        if not (vp / "X.npy").exists():
            continue
        X_raw = np.load(vp / "X.npy", mmap_mode="r")
        var = pl.read_parquet(vp / "var.parquet")
        vsp = var["species"][0] if "species" in var.columns and var.height > 0 else sp_hint
        if vsp not in SP_TO_ID:
            continue

        # Keep train (split==0) and val (split==1) gene columns; strictly exclude test (split==2)
        col_keep, col_gids, col_splits = [], [], []
        seen_c = set()
        for ci, g in enumerate(var["gene"].to_list()):
            gi = key_to_i.get((vsp, g)) if g else None
            if gi is None or gi in seen_c:
                continue
            gs = int(gene_splits[gi])
            if gs == 2:
                continue
            seen_c.add(gi)
            col_keep.append(ci)
            col_gids.append(gi)
            col_splits.append(gs)
        if len(col_keep) < 64:
            continue
        col_keep_arr = np.asarray(col_keep, dtype=np.int32)
        col_gids_arr = np.asarray(col_gids, dtype=np.int32)
        col_splits_arr = np.asarray(col_splits, dtype=np.int8)
        tr_cols = np.flatnonzero(col_splits_arr == 0)
        if len(tr_cols) < 32:
            continue

        blk = np.asarray(X_raw[:, col_keep_arr], dtype=np.float32)
        fin = blk[:, tr_cols]
        fin = fin[np.isfinite(fin)]
        if len(fin) < 64:
            continue
        v_mu = float(np.mean(fin))
        v_sd = float(np.std(fin))
        if v_sd < 1e-6:
            continue
        blk = (blk - v_mu) / v_sd
        blk = np.where(np.isfinite(blk), np.clip(blk, -8.0, 8.0), np.nan).astype(np.float16)

        np.save(CACHE_DIR / "viab" / f"{vname}.npy", blk)
        np.savez(
            CACHE_DIR / "viab" / f"{vname}_meta.npz",
            col_gids=col_gids_arr,
            col_splits=col_splits_arr,
        )
        viab_meta.append({
            "name": vname,
            "viab_id": vid,
            "species": vsp,
            "species_id": SP_TO_ID[vsp],
            "n_contexts": int(blk.shape[0]),
            "n_train_genes": int(len(tr_cols)),
            "n_val_genes": int((col_splits_arr == 1).sum()),
            "mu": v_mu,
            "sd": v_sd,
        })
        tot_v_entries += blk.size

    print(f"[corpus] Packed {len(viab_meta)} viability corpora ({tot_v_entries/1e6:.1f}M entries) in {time.perf_counter()-t0:.1f}s")

    meta = {
        "version": CACHE_VERSION,
        "n_genes": n_genes,
        "d_univ": int(X_univ.shape[1]),
        "d_spec": int(X_spec.shape[1]),
        "n_contexts": len(context_vocab),
        "n_pert_corpora": len(pert_meta),
        "n_viab_corpora": len(viab_meta),
        "tot_train_trajectories": int(tot_tr_rows),
        "tot_val_trajectories": int(tot_va_rows),
        "tot_readout_entries": int(tot_entries),
        "tot_viab_entries": int(tot_v_entries),
        "pert_corpora": pert_meta,
        "viab_corpora": viab_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return CACHE_DIR


class PrincipiaUniverse:
    """Fast memory-mapped loader for gene features, perturbation trajectories, viability, and pair priors."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or build_principia_cache(force=False)
        self.meta = json.loads((self.cache_dir / "meta.json").read_text())
        self.X_univ = np.load(self.cache_dir / "X_univ.npy")
        self.X_spec = np.load(self.cache_dir / "X_spec.npy")
        self.species_ids = np.load(self.cache_dir / "species_ids.npy")
        self.gene_splits = np.load(self.cache_dir / "gene_splits.npy")

        gdf = pl.read_parquet(self.cache_dir / "genes.parquet")
        self.key_to_i: dict[tuple[str, str], int] = {
            (sp, g): int(i)
            for i, sp, g in zip(gdf["gene_idx"].to_list(), gdf["species"].to_list(), gdf["gene_id"].to_list())
        }
        self.n_genes = self.X_univ.shape[0]
        self.d_univ = self.X_univ.shape[1]
        self.d_spec = self.X_spec.shape[1]
        self.n_contexts = int(self.meta["n_contexts"])

        # Memory-map perturbation corpora (OS page cache shares memory across dual-GPU processes)
        self.pert_corpora: list[dict[str, Any]] = []
        for cm in self.meta["pert_corpora"]:
            cname = cm["name"]
            X_mm = np.load(self.cache_dir / "corpora" / f"{cname}.npy", mmap_mode="r")
            mz = np.load(self.cache_dir / "corpora" / f"{cname}_meta.npz")
            splits = mz["splits"]
            self.pert_corpora.append({
                **cm,
                "X": X_mm,
                "col_gids": mz["col_gids"],
                "targets": mz["targets"],
                "modes": mz["modes"],
                "doses": mz["doses"],
                "ctxs": mz["ctxs"],
                "splits": splits,
                "tr_idx": np.flatnonzero(splits == 0).astype(np.int32),
                "va_idx": np.flatnonzero(splits == 1).astype(np.int32),
            })

        # Sampling weights proportional to sqrt(n_train_rows) so yeast/doubles/human all get rich coverage
        w = np.array([math.sqrt(max(1, len(c["tr_idx"]))) for c in self.pert_corpora], dtype=np.float64)
        # Upweight genetic doubles so non-additive composition gets crisp signal
        for i, c in enumerate(self.pert_corpora):
            if c["name"] in ("norman2019", "wessels2023", "holstege_doubles"):
                w[i] *= 3.0
        self.pert_probs = w / w.sum()

        self.viab_corpora: list[dict[str, Any]] = []
        for vm in self.meta["viab_corpora"]:
            vname = vm["name"]
            X_mm = np.load(self.cache_dir / "viab" / f"{vname}.npy", mmap_mode="r")
            mz = np.load(self.cache_dir / "viab" / f"{vname}_meta.npz")
            cs = mz["col_splits"]
            self.viab_corpora.append({
                **vm,
                "X": X_mm,
                "col_gids": mz["col_gids"],
                "tr_cols": np.flatnonzero(cs == 0).astype(np.int32),
                "va_cols": np.flatnonzero(cs == 1).astype(np.int32),
            })
        vw = np.array([math.sqrt(max(1, c["n_contexts"] * len(c["tr_cols"]))) for c in self.viab_corpora], dtype=np.float64)
        self.viab_probs = vw / vw.sum()

        # Lazy caches for pair structural/observational features
        self._pair_cache: dict[str, dict[str, Any]] = {}

    def sample_pert_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        n_readouts: int | None = None,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample a homogeneous corpus batch as raw fp16 (NaNs preserved for fused GPU masking)."""
        if split == "train":
            ci = int(rng.choice(len(self.pert_corpora), p=self.pert_probs))
            c = self.pert_corpora[ci]
            pool = c["tr_idx"]
        else:
            valid = [i for i, x in enumerate(self.pert_corpora) if len(x["va_idx"]) >= 4]
            ci = int(rng.choice(valid))
            c = self.pert_corpora[ci]
            pool = c["va_idx"]

        n_b = min(batch_size, len(pool)) if split != "train" else batch_size
        ridx = pool[rng.integers(0, len(pool), size=n_b)]
        n_c = len(c["col_gids"])
        if n_readouts is None or n_readouts >= n_c:
            X_sub = np.asarray(c["X"][ridx])
            rgids = c["col_gids"].astype(np.int64)
        else:
            r_sel = rng.choice(n_c, size=n_readouts, replace=False)
            X_sub = np.asarray(c["X"][ridx][:, r_sel])
            rgids = c["col_gids"][r_sel].astype(np.int64)

        return {
            "corpus_id": np.full(n_b, c["corpus_id"], dtype=np.int64),
            "species_id": np.full(n_b, c["species_id"], dtype=np.int64),
            "ctx_id": c["ctxs"][ridx].astype(np.int64),
            "mode": c["modes"][ridx].astype(np.int64),
            "dose": c["doses"][ridx].astype(np.float32),
            "targets": c["targets"][ridx].astype(np.int64),
            "readout_gids": rgids,
            "y_f16": X_sub,
        }

    def build_fixed_val_pert_batches(
        self,
        n_batches: int = 24,
        batch_size: int = 128,
        n_readouts: int = 256,
        seed: int = 12345,
    ) -> list[dict[str, np.ndarray]]:
        """Deterministic held-out unseen-gene validation suite (~786k continuous readout targets)."""
        rng = np.random.default_rng(seed)
        valid_c = [i for i, x in enumerate(self.pert_corpora) if len(x["va_idx"]) >= 8]
        # Weight val benchmark proportional to sqrt(n_val) so all major corpora & species are represented
        w = np.array([math.sqrt(len(self.pert_corpora[i]["va_idx"])) for i in valid_c], dtype=np.float64)
        w /= w.sum()
        batches = []
        for bi in range(n_batches):
            ci = valid_c[bi % len(valid_c)] if bi < len(valid_c) else int(rng.choice(valid_c, p=w))
            c = self.pert_corpora[ci]
            pool = c["va_idx"]
            n_b = min(batch_size, len(pool))
            ridx = pool[rng.choice(len(pool), size=n_b, replace=len(pool) < n_b)]
            n_c = len(c["col_gids"])
            r_sel = rng.choice(n_c, size=min(n_readouts, n_c), replace=False) if n_c > n_readouts else np.arange(n_c)
            X_sub = np.asarray(c["X"][ridx][:, r_sel], dtype=np.float32)
            valid_mask = np.isfinite(X_sub)
            X_sub = np.where(valid_mask, X_sub, 0.0)
            batches.append({
                "name": c["name"],
                "corpus_id": np.full(n_b, c["corpus_id"], dtype=np.int64),
                "species_id": np.full(n_b, c["species_id"], dtype=np.int64),
                "ctx_id": c["ctxs"][ridx].astype(np.int64),
                "mode": c["modes"][ridx].astype(np.int64),
                "dose": c["doses"][ridx].astype(np.float32),
                "targets": c["targets"][ridx].astype(np.int64),
                "readout_gids": c["col_gids"][r_sel].astype(np.int64),
                "y": X_sub,
                "mask": valid_mask.astype(np.float32),
            })
        return batches

    def sample_viab_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 256,
        split: str = "train",
    ) -> dict[str, np.ndarray]:
        """Sample single-gene viability measurements across DepMap / ORCS / YeastPhenome."""
        if split == "train":
            vi = int(rng.choice(len(self.viab_corpora), p=self.viab_probs))
        else:
            valid = [i for i, v in enumerate(self.viab_corpora) if len(v["va_cols"]) >= 8]
            vi = int(rng.choice(valid))
        v = self.viab_corpora[vi]
        cpool = v["tr_cols"] if split == "train" else v["va_cols"]
        ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
        col_idx = cpool[rng.integers(0, len(cpool), size=batch_size)]
        y = np.asarray(v["X"][ctx_idx, col_idx], dtype=np.float32)
        mask = np.isfinite(y).astype(np.float32)
        y = np.where(mask > 0.5, y, 0.0)
        return {
            "viab_id": np.full(batch_size, v["viab_id"], dtype=np.int64),
            "species_id": np.full(batch_size, v["species_id"], dtype=np.int64),
            "ctx_hash": (ctx_idx % 256).astype(np.int64),
            "gene_id": v["col_gids"][col_idx].astype(np.int64),
            "y": y,
            "mask": mask,
        }

    def build_fixed_val_viab_batches(self, n_batches: int = 12, batch_size: int = 256, seed: int = 54321) -> list[dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        valid = [i for i, v in enumerate(self.viab_corpora) if len(v["va_cols"]) >= 8]
        out = []
        for bi in range(n_batches):
            v = self.viab_corpora[valid[bi % len(valid)]]
            cpool = v["va_cols"]
            ctx_idx = rng.integers(0, v["n_contexts"], size=batch_size)
            col_idx = cpool[rng.integers(0, len(cpool), size=batch_size)]
            y = np.asarray(v["X"][ctx_idx, col_idx], dtype=np.float32)
            mask = np.isfinite(y).astype(np.float32)
            y = np.where(mask > 0.5, y, 0.0)
            out.append({
                "viab_id": np.full(batch_size, v["viab_id"], dtype=np.int64),
                "species_id": np.full(batch_size, v["species_id"], dtype=np.int64),
                "ctx_hash": (ctx_idx % 256).astype(np.int64),
                "gene_id": v["col_gids"][col_idx].astype(np.int64),
                "y": y,
                "mask": mask,
            })
        return out

    # ------------------------------------------------------------------
    # Fast vectorized pair biological & 2-hop KG structural features (20d)
    # ------------------------------------------------------------------
    def _ensure_species_pair_cache(self, sp: str) -> dict[str, Any]:
        if sp in self._pair_cache:
            return self._pair_cache[sp]
        sp_id = SP_TO_ID[sp]
        sp_mask = self.species_ids == sp_id
        sp_global = np.flatnonzero(sp_mask)
        gdf = pl.read_parquet(self.cache_dir / "genes.parquet").filter(pl.col("species") == sp)
        genes = gdf["gene_id"].to_list()
        g2l = {g: i for i, g in enumerate(genes)}
        n = len(genes)

        ppi = load_pair_edges(sp, "ppi")
        string = load_pair_edges(sp, "string")
        para = load_pair_edges(sp, "paralog")
        diam = load_pair_edges(sp, "diamond")
        go_sets = load_gene_sets(sp, "go")
        cpx_sets = load_gene_sets(sp, "complexes")
        react_sets = load_gene_sets(sp, "reactome")

        # GO Information Content weights
        term_cnt: dict[str, int] = {}
        for ts in go_sets.values():
            for t in ts:
                term_cnt[t] = term_cnt.get(t, 0) + 1
        n_go = max(1, len(go_sets))
        term_ic = {t: -math.log((c + 1.0) / (n_go + 1.0)) for t, c in term_cnt.items()}

        # Sparse 2-hop meta-path matrices (exact symmetric CSR)
        A_ppi = _norm_adj(n, ppi, g2l)
        A_str = _norm_adj(n, string, g2l)
        merged_para = dict(para)
        for k, v in diam.items():
            merged_para[k] = max(merged_para.get(k, 0.0), v)
        A_para = _norm_adj(n, merged_para, g2l)
        P2_ppi = (A_ppi @ A_ppi).tocsr()
        P2_ps = (A_ppi @ A_str + A_str @ A_ppi).tocsr()
        P2_para_ppi = (A_para @ A_ppi + A_ppi @ A_para).tocsr()

        # Observational DepMap / x0_human bridges for human (zero SL labels!)
        dep_mat = None
        dep_g2i: dict[str, int] = {}
        x0_expr = None
        x0_cn = None
        x0_g2i: dict[str, int] = {}
        if sp == "human":
            dp = DATA_DIR / "outcomes" / "depmap_26q1"
            if (dp / "X.npy").exists():
                Xd = np.asarray(np.load(dp / "X.npy"), dtype=np.float32)  # (1208, 18530)
                vd = pl.read_parquet(dp / "var.parquet")["gene"].to_list()
                mu = np.nanmean(Xd, axis=0, keepdims=True)
                Xd = np.where(np.isfinite(Xd), Xd - np.nan_to_num(mu, 0.0), 0.0)
                dep_mat = _l2_norm(Xd.T)  # (G, 1208)
                dep_g2i = {g: i for i, g in enumerate(vd) if g}
            x0p = DATA_DIR / "x0_human.npz"
            if x0p.exists() and dep_mat is not None:
                z = np.load(x0p, allow_pickle=True)
                if "expr" in z and "genes" in z:
                    x0_g = [str(g) for g in z["genes"]]
                    x0_g2i = {g: i for i, g in enumerate(x0_g)}
                    ex = np.nan_to_num(z["expr"].astype(np.float32), 0.0)
                    if ex.shape[0] == len(x0_g):
                        ex = ex - ex.mean(axis=1, keepdims=True)
                        x0_expr = _l2_norm(ex)
                    if "cn" in z:
                        cn = np.nan_to_num(z["cn"].astype(np.float32), 0.0)
                        if cn.shape[0] == len(x0_g):
                            cn = cn - cn.mean(axis=1, keepdims=True)
                            x0_cn = _l2_norm(cn)

        self._pair_cache[sp] = {
            "g2l": g2l,
            "ppi": ppi,
            "string": string,
            "para": para,
            "diam": diam,
            "go": go_sets,
            "go_ic": term_ic,
            "cpx": cpx_sets,
            "react": react_sets,
            "P2_ppi": P2_ppi,
            "P2_ps": P2_ps,
            "P2_para_ppi": P2_para_ppi,
            "dep_mat": dep_mat,
            "dep_g2i": dep_g2i,
            "x0_expr": x0_expr,
            "x0_cn": x0_cn,
            "x0_g2i": x0_g2i,
        }
        return self._pair_cache[sp]

    def extract_pair_features(
        self,
        sp: str,
        genes_a: list[str],
        genes_b: list[str],
        universal_only: bool = False,
    ) -> np.ndarray:
        """Compute 20 strictly symmetric biological + 2-hop KG + observational pair features."""
        n = len(genes_a)
        feats = np.zeros((n, 20), dtype=np.float32)
        if sp not in SP_TO_ID or n == 0:
            return feats
        pc = self._ensure_species_pair_cache(sp)
        g2l = pc["g2l"]
        ppi, string, para, diam = pc["ppi"], pc["string"], pc["para"], pc["diam"]
        go_sets, go_ic, cpx_sets, react_sets = pc["go"], pc["go_ic"], pc["cpx"], pc["react"]

        la = np.array([g2l.get(a, -1) for a in genes_a], dtype=np.int32)
        lb = np.array([g2l.get(b, -1) for b in genes_b], dtype=np.int32)
        ga_glob = np.array([self.key_to_i.get((sp, a), 0) for a in genes_a], dtype=np.int32)
        gb_glob = np.array([self.key_to_i.get((sp, b), 0) for b in genes_b], dtype=np.int32)

        # Universal view cosines (slices of X_univ)
        # esmc: [0:128], saprot: [128:192], harrier: [192:256], qwen: [256:320], medcpt: [320:384], ppi_ctx: [401:497]
        U = self.X_univ
        feats[:, 0] = (U[ga_glob, 0:128] * U[gb_glob, 0:128]).sum(axis=1)
        feats[:, 1] = (U[ga_glob, 128:192] * U[gb_glob, 128:192]).sum(axis=1)
        feats[:, 2] = (U[ga_glob, 192:256] * U[gb_glob, 192:256]).sum(axis=1)
        feats[:, 3] = (U[ga_glob, 256:320] * U[gb_glob, 256:320]).sum(axis=1)
        feats[:, 4] = (U[ga_glob, 320:384] * U[gb_glob, 320:384]).sum(axis=1)
        feats[:, 5] = (U[ga_glob, 401:497] * U[gb_glob, 401:497]).sum(axis=1)

        # 2-hop sparse CSR lookups
        valid_l = (la >= 0) & (lb >= 0)
        if valid_l.any():
            vi = np.flatnonzero(valid_l)
            va, vb = la[vi], lb[vi]
            feats[vi, 6] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_ppi"][va, vb]).ravel()))
            feats[vi, 7] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_ps"][va, vb]).ravel()))
            feats[vi, 8] = np.log1p(np.maximum(0.0, np.asarray(pc["P2_para_ppi"][va, vb]).ravel()))

        # 1-hop edges & ontology IC overlaps
        for i, (a, b) in enumerate(zip(genes_a, genes_b)):
            k = (a, b) if a < b else (b, a)
            feats[i, 9] = ppi.get(k, 0.0)
            feats[i, 10] = string.get(k, 0.0)
            feats[i, 11] = para.get(k, 0.0)
            feats[i, 12] = diam.get(k, 0.0)
            sa, sb = go_sets.get(a), go_sets.get(b)
            if sa and sb:
                inter = sa & sb
                if inter:
                    uni = sa | sb
                    feats[i, 13] = len(inter) / len(uni)
                    ic_in = sum(go_ic.get(t, 1.0) for t in inter)
                    ic_un = sum(go_ic.get(t, 1.0) for t in uni)
                    feats[i, 14] = ic_in / max(ic_un, 1e-6)
                    feats[i, 15] = max(go_ic.get(t, 0.0) for t in inter) / 10.0
            ca, cb = cpx_sets.get(a), cpx_sets.get(b)
            if ca and cb and (ca & cb):
                feats[i, 16] = 1.0
            ra, rb = react_sets.get(a), react_sets.get(b)
            if ra and rb:
                ri = ra & rb
                if ri:
                    feats[i, 17] = len(ri) / len(ra | rb)

        # Species-specific virtual-cell & DepMap co-essentiality (zeroed in universal_only/xspecies mode)
        if not universal_only:
            S = self.X_spec
            # state_se600m + tahoe_x1_3b + go_svd cosine average
            feats[:, 18] = (S[ga_glob, 0:64] * S[gb_glob, 0:64]).sum(axis=1)
            if pc["dep_mat"] is not None:
                dm = pc["dep_mat"]
                dg = pc["dep_g2i"]
                da = np.array([dg.get(a, -1) for a in genes_a], dtype=np.int32)
                db = np.array([dg.get(b, -1) for b in genes_b], dtype=np.int32)
                vm = (da >= 0) & (db >= 0)
                if vm.any():
                    vi = np.flatnonzero(vm)
                    feats[vi, 19] = (dm[da[vi]] * dm[db[vi]]).sum(axis=1)
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
