"""Monomodal multi-species corpus index and cliff-stratified 281-token scene assembler.

Compiles strictly monomodal biological tables (baseline omics, single-gene perturbation viability
and transcriptional recoil, somatic alterations, evolutionary loss, protein embeddings, and
AlphaFold structure geometry) into a fast cached index across all 7 SLB species.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

from sl.data import DATA_DIR, load_orthologs

SPECIES_LIST = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")
CACHE_VERSION = "v1"
CACHE_DIR = DATA_DIR / "_principia_cache"

N_GENES = 8
N_BGS = 32
N_SLOTS = 13
D_READ = 14
D_ESMC = 1152
D_AF = 17
D_EVO = 16
D_INTR = D_ESMC + D_AF + D_EVO  # 1185

# Global physical operator metadata for the 13 modal slots:
# [status_binary, dosage, log10_tau, ch0..ch6] (10 dims).
# Combined with [val_std, dev_gene_med, status_obs, status_extreme] (4 dims) -> 14-d r_m.
# Channels: 0=mRNA, 1=protein, 2=CN/inact, 3=viability, 4=epigenetic/phospho, 5=perturb_recoil, 6=evo_loss
SLOT_NAMES = (
    "mrna",          # 0: intact mRNA abundance (delta=0.0, tau=0.0, ch=0)
    "protein_1",     # 1: mass-spec proteomics primary (ProCan / pombe proteome)
    "protein_2",     # 2: mass-spec proteomics secondary (Gygi)
    "copy_number",   # 3: intact DNA copy number
    "somatic_inact", # 4: binary somatic inactivation (CCLE/TCGA)
    "somatic_homdel",# 5: binary homozygous deletion (CCLE/TCGA)
    "epigenetic",    # 6: promoter methylation / phospho (RRBS / RPPA)
    "viab_ko_1",     # 7: complete KO viability primary (DepMap26q1 / yeastphenome_haphom / rodriguezlopez / bsub_gem / orcs_fly)
    "viab_ko_2",     # 8: complete KO viability secondary (DepMap24q4 prob / hillenmeyer / spom_kinase)
    "viab_ko_3",     # 9: complete KO viability tertiary (ProjectScore)
    "viab_kd",       # 10: partial knockdown viability (DEMETER2 RNAi / yeastphenome_het, delta=-0.5)
    "perturb_recoil",# 11: single-gene perturb-seq / deleteome transcriptional recoil
    "evo_loss",      # 12: phylogenetic gene loss across species/branches
)

def _make_slot_meta() -> np.ndarray:
    # Columns: [status_binary, dosage, log10_tau, ch0, ch1, ch2, ch3, ch4, ch5, ch6]
    specs = [
        (0.0,  0.0,  0.0, 0),  # 0 mrna
        (0.0,  0.0,  0.0, 1),  # 1 protein_1
        (0.0,  0.0,  0.0, 1),  # 2 protein_2
        (0.0,  0.0,  0.0, 2),  # 3 copy_number
        (1.0, -1.0,  0.5, 2),  # 4 somatic_inact
        (1.0, -1.0,  0.5, 2),  # 5 somatic_homdel
        (0.0,  0.0,  0.0, 4),  # 6 epigenetic
        (0.0, -1.0,  0.1, 3),  # 7 viab_ko_1
        (0.0, -1.0,  0.1, 3),  # 8 viab_ko_2
        (0.0, -1.0,  0.1, 3),  # 9 viab_ko_3
        (0.0, -0.5,  0.1, 3),  # 10 viab_kd
        (0.0, -0.5, -0.4, 5),  # 11 perturb_recoil
        (1.0, -1.0,  0.9, 6),  # 12 evo_loss
    ]
    out = np.zeros((len(specs), 10), dtype=np.float32)
    for i, (sb, dos, tau, ch) in enumerate(specs):
        out[i, 0] = sb
        out[i, 1] = dos
        out[i, 2] = tau
        out[i, 3 + ch] = 1.0
    return out

SLOT_META = _make_slot_meta()  # (13, 10) float32
BASELINE_SLOTS = (0, 1, 2, 3, 4, 5, 6, 12)
VIABILITY_SLOTS = (7, 8, 9, 10)


def _robust_std_and_dev(X: np.ndarray, *, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Compute (val_std, dev_gene_med) preserving NaN for unobserved entries."""
    X = np.asarray(X, dtype=np.float32)
    fin = np.isfinite(X)
    if not fin.any():
        nan = np.full(X.shape, np.nan, dtype=np.float16)
        return nan, nan

    if binary:
        # Global binary scale + gene-level deviation from mean frequency
        Xf = np.where(fin, (X > 0).astype(np.float32), 0.0)
        cnt = np.maximum(fin.sum(axis=0, keepdims=True), 1)
        freq = Xf.sum(axis=0, keepdims=True) / cnt
        sd_g = np.sqrt(np.maximum(freq * (1.0 - freq), 1e-3))
        val_std = np.where(fin, np.where(Xf > 0.5, 2.0, -0.2), np.nan)
        dev_med = np.where(fin, np.clip((Xf - freq) / sd_g, -6.0, 6.0), np.nan)
        return val_std.astype(np.float16), dev_med.astype(np.float16)

    # Global standardization across matrix (dataset-level val_std)
    vals_f = X[fin]
    g_med = float(np.median(vals_f))
    g_mad = float(np.median(np.abs(vals_f - g_med))) * 1.4826
    g_scale = g_mad if g_mad > 1e-4 else max(float(np.std(vals_f)), 1e-4)
    val_std = np.where(fin, np.clip((X - g_med) / g_scale, -6.0, 6.0), np.nan)

    # Per-gene median and robust scale (dev_gene_med)
    with np.errstate(all="ignore"):
        col_med = np.nanmedian(X, axis=0)
        col_mad = np.nanmedian(np.abs(X - col_med[None, :]), axis=0) * 1.4826
        col_std = np.nanstd(X, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, g_med)
    col_scale = np.where(col_mad > 1e-4, col_mad, np.where(col_std > 1e-4, col_std, g_scale))
    dev_med = np.where(fin, np.clip((X - col_med[None, :]) / col_scale[None, :], -6.0, 6.0), np.nan)
    return val_std.astype(np.float16), dev_med.astype(np.float16)


def _topk_cosine_neighbors(X: np.ndarray, k: int = 8, chunk: int = 2048) -> np.ndarray:
    """Return (N, k) int32 top-k cosine neighbors excluding self (-1 where norm == 0)."""
    n = X.shape[0]
    out = np.full((n, k), -1, dtype=np.int32)
    if n <= 1:
        return out
    Xf = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(Xf, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-6)
    if valid.sum() <= 1:
        return out
    Xn = np.divide(Xf, np.maximum(norms, 1e-8), dtype=np.float32)
    Xn[~valid] = 0.0
    k_eff = min(k, int(valid.sum()) - 1)
    Xt = Xn.T
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sim = Xn[s:e] @ Xt  # (c, n)
        sim[:, ~valid] = -2.0
        rows = np.arange(e - s)
        sim[rows, s + rows] = -2.0
        idx = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
        vals = np.take_along_axis(sim, idx, axis=1)
        order = np.argsort(-vals, axis=1)
        top_idx = np.take_along_axis(idx, order, axis=1)
        top_vals = np.take_along_axis(vals, order, axis=1)
        top_idx = np.where(top_vals > -1.5, top_idx, -1)
        v_mask = valid[s:e]
        out[s:e, :k_eff] = np.where(v_mask[:, None], top_idx, -1)
    return out


def _clean_ctx_key(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _canonical_species_genes(species: str, data_dir: Path) -> list[str]:
    genes: set[str] = set()
    g_path = data_dir / "features/genes.parquet"
    if g_path.exists():
        df = pl.read_parquet(g_path).filter(pl.col("species") == species)
        genes.update(df["gene_id"].drop_nulls().to_list())
    for p in sorted((data_dir / "slb").glob("pairs_*.parquet")):
        df = pl.scan_parquet(p).filter(pl.col("species") == species).select("gene_a", "gene_b").collect()
        if len(df):
            genes.update(df["gene_a"].to_list())
            genes.update(df["gene_b"].to_list())
    return sorted(genes)


@dataclass
class BgGroup:
    """Compact dense modal block for one coherent family of backgrounds."""

    name: str
    slots: tuple[int, ...]          # global slot IDs (length S)
    val_std: np.ndarray             # (N_bg, N_g, S) float16 (NaN where unobserved)
    dev_med: np.ndarray             # (N_bg, N_g, S) float16 (NaN where unobserved)
    bg_keys: list[str]              # canonical background identifiers (length N_bg)
    offset: int = 0                 # global bg offset within species


@dataclass
class SpeciesStore:
    species: str
    genes: list[str]
    g2i: dict[str, int]
    intr: np.ndarray                # (N_g, 1185) float16
    wing_intr: np.ndarray           # (N_g, 8) int32
    wing_cov: np.ndarray            # (N_g, 8) int32
    groups: list[BgGroup]
    n_bgs: int
    bg_to_group: np.ndarray         # (n_bgs, 2) int32 -> (group_idx, local_bg_idx)
    ctx_map: dict[str, int]         # uppercase stripped context key -> global bg_idx
    low_bgs: np.ndarray             # (N_g, 16) int32
    high_bgs: np.ndarray            # (N_g, 8) int32
    rich_bgs: np.ndarray            # (N_rich,) int32 (backgrounds with high observation density)
    multimodal_bgs: np.ndarray      # (N_mm,) int32 (backgrounds with >= 2 slots active, e.g. cell lines)


def _load_intrinsic_matrix(species: str, genes: list[str], g2i: dict[str, int], data_dir: Path) -> np.ndarray:
    n_g = len(genes)
    intr = np.zeros((n_g, D_INTR), dtype=np.float32)

    # 1. ESM-C 600M mean embeddings (1152-d, L2-normalized)
    esmc_path = data_dir / "features/plm_esmc_600m.parquet"
    if esmc_path.exists():
        df = pl.read_parquet(esmc_path, columns=["species", "gene_id", "mean"]).filter(pl.col("species") == species)
        if len(df):
            g_ids = df["gene_id"].to_list()
            vecs = df["mean"].to_numpy()
            if vecs.ndim == 2 and vecs.shape[1] == D_ESMC:
                norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
                vecs = (vecs / norms).astype(np.float32)
                for r, gid in enumerate(g_ids):
                    idx = g2i.get(gid)
                    if idx is not None:
                        intr[idx, :D_ESMC] = vecs[r]

    # 2. AlphaFold geometry / disorder profile (17 scalars)
    af_path = data_dir / "features/structure_af.parquet"
    if af_path.exists():
        df = pl.read_parquet(af_path).filter(pl.col("species") == species)
        af_cols = [c for c in df.columns if c not in ("species", "gene_id", "uniprot")][:D_AF]
        if len(df) and af_cols:
            mat = df.select(af_cols).to_numpy().astype(np.float32)
            # Robust per-column standardization within species
            for c in range(mat.shape[1]):
                col = mat[:, c]
                fin = np.isfinite(col)
                if fin.sum() > 2:
                    med = float(np.median(col[fin]))
                    mad = float(np.median(np.abs(col[fin] - med))) * 1.4826
                    sc = mad if mad > 1e-4 else max(float(np.std(col[fin])), 1e-4)
                    mat[:, c] = np.where(fin, np.clip((col - med) / sc, -5.0, 5.0), 0.0)
                else:
                    mat[:, c] = 0.0
            for r, gid in enumerate(df["gene_id"].to_list()):
                idx = g2i.get(gid)
                if idx is not None:
                    intr[idx, D_ESMC : D_ESMC + mat.shape[1]] = mat[r]

    # 3. Monomodal abundance & evolutionary constraint summary (16 scalars)
    evo_base = D_ESMC + D_AF
    # Col 0: has_esmc, Col 1: has_af
    intr[:, evo_base + 0] = (np.linalg.norm(intr[:, :D_ESMC], axis=1) > 1e-4).astype(np.float32)
    intr[:, evo_base + 1] = (np.linalg.norm(intr[:, D_ESMC:evo_base], axis=1) > 1e-4).astype(np.float32)

    # Cols 2-4: PaxDB protein abundance (log10_ppm, rank_pct, obs)
    pax_path = data_dir / "features/protein_abundance_paxdb.parquet"
    if pax_path.exists():
        df = pl.read_parquet(pax_path).filter(pl.col("species") == species)
        if len(df):
            lp = df["log10_ppm"].to_numpy().astype(np.float32)
            rp = df["rank_pct"].to_numpy().astype(np.float32)
            fin = np.isfinite(lp)
            mu = float(np.median(lp[fin])) if fin.any() else 0.0
            sd = max(float(np.std(lp[fin])), 1e-3) if fin.any() else 1.0
            for r, gid in enumerate(df["gene_id"].to_list()):
                idx = g2i.get(gid)
                if idx is not None:
                    if np.isfinite(lp[r]):
                        intr[idx, evo_base + 2] = float(np.clip((lp[r] - mu) / sd, -5.0, 5.0))
                        intr[idx, evo_base + 4] = 1.0
                    if np.isfinite(rp[r]):
                        intr[idx, evo_base + 3] = float(rp[r] * 2.0 - 1.0)

    # Cols 5-15: evolutionary loss rate summaries from data/evo/
    evo_dirs_by_sp = {
        "human": [
            ("evo/loss_human_eukaryota", "loss.npz"),
            ("evo/loss_human_metazoa", "loss.npz"),
            ("evo/loss_human_mammalia", "loss.npz"),
            ("evo/ccle_depmap", "inact.npz"),
            ("evo/ccle_depmap", "homdel_abs.npz"),
            ("evo/tcga_pancan", "del2.npz"),
            ("evo/tcga_pancan", "dmg.npz"),
        ],
        "scer": [
            ("evo/y1000_scer", "absent.npz"),
            ("evo/fungi_scer", "absent.npz"),
            ("evo/loss_scer_eukaryota", "loss.npz"),
            ("evo/loss_scer_fungi", "loss.npz"),
            ("evo/peter2018_scer", "loss.npz"),
        ],
        "spom": [
            ("evo/fungi_spom", "absent.npz"),
            ("evo/loss_spom_fungi", "loss.npz"),
            ("evo/loss_spom_eukaryota", "loss.npz"),
        ],
        "bsub": [
            ("evo/loss_bsub_bacteria", "loss.npz"),
            ("evo/loss_bsub_firmicutes", "loss.npz"),
            ("evo/loss_bsub_bacilli", "loss.npz"),
        ],
        "cele": [
            ("evo/loss_cele_eukaryota", "loss.npz"),
            ("evo/loss_cele_metazoa", "loss.npz"),
        ],
        "dmel": [
            ("evo/loss_dmel_metazoa", "loss.npz"),
        ],
        "mmus": [
            ("evo/loss_mmus_mammalia", "loss.npz"),
        ],
    }
    for j, (rel_dir, npz_name) in enumerate(evo_dirs_by_sp.get(species, [])[:10]):
        p = data_dir / rel_dir
        fp = p / npz_name
        gp = p / "genes.parquet"
        if not (fp.exists() and gp.exists()):
            continue
        gdf = pl.read_parquet(gp)
        gcol = "gene" if "gene" in gdf.columns else gdf.columns[0]
        M = sp.load_npz(fp)
        rate = np.asarray((M > 0).mean(axis=0)).ravel().astype(np.float32)
        if rate.size:
            mu, sd = float(np.mean(rate)), max(float(np.std(rate)), 1e-4)
            z = np.clip((rate - mu) / sd, -5.0, 5.0)
            for c_idx, gname in enumerate(gdf[gcol].to_list()):
                gi = g2i.get(str(gname))
                if gi is not None and c_idx < len(z):
                    intr[gi, evo_base + 5 + j] = float(z[c_idx])

    return intr.astype(np.float16)


def _align_matrix_to_genes(
    X: np.ndarray, src_genes: list[str], g2i: dict[str, int], n_g: int
) -> np.ndarray:
    """Scatter (N_bg, N_src) into (N_bg, n_g) float32 filled with NaN."""
    out = np.full((X.shape[0], n_g), np.nan, dtype=np.float32)
    src_idx, dst_idx = [], []
    seen: set[int] = set()
    for si, g in enumerate(src_genes):
        di = g2i.get(str(g))
        if di is not None and di not in seen:
            seen.add(di)
            src_idx.append(si)
            dst_idx.append(di)
    if src_idx:
        out[:, np.array(dst_idx, dtype=np.int64)] = X[:, np.array(src_idx, dtype=np.int64)]
    return out


def _build_human_groups(
    genes: list[str], g2i: dict[str, int], data_dir: Path
) -> tuple[list[BgGroup], dict[str, int], np.ndarray]:
    """Build aligned human cell-line multi-omic block + Perturb-seq + evo loss blocks."""
    n_g = len(genes)
    groups: list[BgGroup] = []
    ctx_map: dict[str, int] = {}

    # --- Group 0: Aligned Living Human Cell Lines (slots 0..10) ---
    dm_obs = pl.read_parquet(data_dir / "outcomes/depmap_26q1/obs.parquet")
    dm_var = pl.read_parquet(data_dir / "outcomes/depmap_26q1/var.parquet")
    dm_achs = dm_obs["ModelID"].to_list()

    x0 = np.load(data_dir / "x0_human.npz", allow_pickle=True)
    x0_achs = [str(s) for s in x0["ids"]]

    # Unified living cell-line axis: DepMap 26q1 union x0_human (ordered deterministically)
    ach_set = sorted(set(dm_achs) | set(x0_achs))
    ach2r = {a: i for i, a in enumerate(ach_set)}
    n_cl = len(ach_set)

    # Strict DepMap-only context map (prevents alias collisions)
    for mid, stripped, cname in dm_obs.select("ModelID", "StrippedCellLineName", "CellLineName").iter_rows():
        r = ach2r.get(str(mid))
        if r is None:
            continue
        for k in filter(None, [str(mid).upper(), str(stripped or "").upper(), _clean_ctx_key(cname)]):
            ctx_map[k] = r

    # Secondary ID maps strictly for loading ProCan / Gygi / RRBS onto ACH IDs
    sidm2ach: dict[str, str] = {}
    ccle2ach: dict[str, str] = {}
    name2ach: dict[str, str] = {k: ach_set[v] for k, v in ctx_map.items()}
    omics_dir = data_dir / "omics_human"
    cmp_path = omics_dir / "CMP_model_list.csv"
    if cmp_path.exists():
        cmp = pl.read_csv(cmp_path, ignore_errors=True)
        for sidm, broad, ccle, mname in cmp.select("model_id", "BROAD_ID", "CCLE_ID", "model_name").iter_rows():
            if broad and str(broad) in ach2r:
                if sidm:
                    sidm2ach[str(sidm)] = str(broad)
                if ccle:
                    ccle2ach[str(ccle).upper()] = str(broad)
                if mname:
                    name2ach.setdefault(_clean_ctx_key(mname), str(broad))
    met_path = omics_dir / "CCLE_metabolomics.csv"
    if met_path.exists():
        met_df = pl.read_csv(met_path, ignore_errors=True).filter(pl.col("DepMap_ID").is_not_null())
        for cid, ach in met_df.select("CCLE_ID", "DepMap_ID").iter_rows():
            if cid and ach and str(ach) in ach2r:
                ccle2ach[str(cid).upper()] = str(ach)

    cl_slots = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    cl_val = np.full((n_cl, n_g, len(cl_slots)), np.nan, dtype=np.float16)
    cl_dev = np.full((n_cl, n_g, len(cl_slots)), np.nan, dtype=np.float16)

    def _place_slot(slot_pos: int, row_achs: list[str], src_genes: list[str], mat: np.ndarray, *, binary: bool = False) -> None:
        rows_src, rows_dst = [], []
        seen_r: set[int] = set()
        for i, a in enumerate(row_achs):
            r = ach2r.get(a)
            if r is not None and r not in seen_r:
                seen_r.add(r)
                rows_src.append(i)
                rows_dst.append(r)
        if not rows_src:
            return
        sub = mat[np.array(rows_src, dtype=np.int64)]
        aligned = _align_matrix_to_genes(sub, src_genes, g2i, n_g)
        vs, dm = _robust_std_and_dev(aligned, binary=binary)
        dst_arr = np.array(rows_dst, dtype=np.int64)
        cl_val[dst_arr, :, slot_pos] = vs
        cl_dev[dst_arr, :, slot_pos] = dm

    # Slot 0: x0 mRNA, Slot 3: x0 copy number
    _place_slot(0, x0_achs, [str(s) for s in x0["expression_genes"]], x0["expression_values"].astype(np.float32))
    _place_slot(3, x0_achs, [str(s) for s in x0["copy_number_genes"]], x0["copy_number_values"].astype(np.float32))

    # Slot 1: ProCan mass-spec proteomics
    pro_path = omics_dir / "ProCan_protein_8498.txt"
    if pro_path.exists():
        up2gene: dict[str, str] = {}
        idm = pl.read_parquet(data_dir / "features/id_map.parquet").filter(pl.col("species") == "human")
        for g, term in idm.select("gene_id", "term").iter_rows():
            if term.startswith(("uniprot_entry:", "uniprot:")):
                up2gene[term.split(":", 1)[1].upper()] = g
        with pro_path.open("rt") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            p_genes, keep_c, seen = [], [], set()
            for idx, col in enumerate(hdr[1:], 1):
                pts = col.split(";")
                g = up2gene.get(pts[1].strip().upper() if len(pts) > 1 else "") or up2gene.get(pts[0].strip().upper())
                if g and g in g2i and g not in seen:
                    seen.add(g)
                    p_genes.append(g)
                    keep_c.append(idx)
            ach_rows: dict[str, list[np.ndarray]] = {}
            for line in fh:
                pts = line.rstrip("\n").split("\t")
                p0 = pts[0].split(";")
                cname = p0[1] if len(p0) > 1 else ""
                ach = sidm2ach.get(p0[0].strip()) or name2ach.get(_clean_ctx_key(cname))
                if not ach or ach not in ach2r:
                    continue
                row = np.full(len(keep_c), np.nan, dtype=np.float32)
                for j, sj in enumerate(keep_c):
                    if sj < len(pts) and pts[sj]:
                        try:
                            row[j] = float(pts[sj])
                        except ValueError:
                            pass
                ach_rows.setdefault(ach, []).append(row)
        if ach_rows:
            p_achs = sorted(ach_rows)
            M_pro = np.empty((len(p_achs), len(p_genes)), dtype=np.float32)
            with np.errstate(all="ignore"):
                for i, a in enumerate(p_achs):
                    M_pro[i] = ach_rows[a][0] if len(ach_rows[a]) == 1 else np.nanmean(np.vstack(ach_rows[a]), axis=0)
            _place_slot(1, p_achs, p_genes, M_pro)

    # Slot 2: Gygi mass-spec proteomics
    gygi_path = omics_dir / "Gygi_protein_quant.csv.gz"
    if gygi_path.exists():
        with gzip.open(gygi_path, "rt") as fh:
            rdr = csv.reader(fh)
            hdr = next(rdr)
            g_col = hdr.index("Gene_Symbol")
            samp_cols = [(i, c.split("_TenPx")[0].upper()) for i, c in enumerate(hdr) if "_TenPx" in c]
            s_idx, s_achs = [], []
            seen_a: set[str] = set()
            for ci, cid in samp_cols:
                ach = ccle2ach.get(cid) or name2ach.get(_clean_ctx_key(cid.split("_")[0]))
                if ach and ach in ach2r and ach not in seen_a:
                    seen_a.add(ach)
                    s_idx.append(ci)
                    s_achs.append(ach)
            if s_idx:
                gene_acc: dict[str, list[np.ndarray]] = {}
                for row in rdr:
                    if len(row) <= g_col:
                        continue
                    g = row[g_col].strip()
                    if g not in g2i:
                        continue
                    vec = np.full(len(s_idx), np.nan, dtype=np.float32)
                    for k, ci in enumerate(s_idx):
                        if ci < len(row) and row[ci]:
                            try:
                                vec[k] = float(row[ci])
                            except ValueError:
                                pass
                    gene_acc.setdefault(g, []).append(vec)
                if gene_acc:
                    g_list = sorted(gene_acc)
                    M_gygi = np.empty((len(s_achs), len(g_list)), dtype=np.float32)
                    with np.errstate(all="ignore"):
                        for j, g in enumerate(g_list):
                            M_gygi[:, j] = gene_acc[g][0] if len(gene_acc[g]) == 1 else np.nanmean(np.vstack(gene_acc[g]), axis=0)
                    _place_slot(2, s_achs, g_list, M_gygi)

    # Slots 4 & 5: CCLE somatic inact and homdel_abs
    ccle_dir = data_dir / "evo/ccle_depmap"
    if (ccle_dir / "inact.npz").exists():
        cu = pl.read_parquet(ccle_dir / "units.parquet")["unit"].to_list()
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        M_in = sp.load_npz(ccle_dir / "inact.npz").toarray().astype(np.float32)
        _place_slot(4, [str(u) for u in cu], [str(g) for g in cg], M_in, binary=True)
    if (ccle_dir / "homdel_abs.npz").exists():
        cu = pl.read_parquet(ccle_dir / "units.parquet")["unit"].to_list()
        cg = pl.read_parquet(ccle_dir / "genes.parquet")["gene"].to_list()
        M_hd = sp.load_npz(ccle_dir / "homdel_abs.npz").toarray().astype(np.float32)
        _place_slot(5, [str(u) for u in cu], [str(g) for g in cg], M_hd, binary=True)

    # Slot 6: CCLE RRBS promoter methylation
    rrbs_path = omics_dir / "CCLE_RRBS_TSS1kb.txt.gz"
    if rrbs_path.exists():
        with gzip.open(rrbs_path, "rt") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            r_idx, r_achs = [], []
            seen_r: set[str] = set()
            for ci, cid in enumerate(hdr[3:], 3):
                c_up = cid.strip().upper()
                ach = ccle2ach.get(c_up) or name2ach.get(_clean_ctx_key(c_up.split("_")[0]))
                if ach and ach in ach2r and ach not in seen_r:
                    seen_r.add(ach)
                    r_idx.append(ci)
                    r_achs.append(ach)
            if r_idx:
                g_rows: dict[str, np.ndarray] = {}
                for line in fh:
                    pts = line.rstrip("\n").split("\t")
                    g = pts[0].split("_")[0]
                    if g not in g2i or g in g_rows:
                        continue
                    vec = np.full(len(r_idx), np.nan, dtype=np.float32)
                    for k, ci in enumerate(r_idx):
                        if ci < len(pts):
                            v = pts[ci].strip()
                            if v and v.lower() != "nan":
                                try:
                                    vec[k] = float(v)
                                except ValueError:
                                    pass
                    g_rows[g] = vec
                if g_rows:
                    g_list = sorted(g_rows)
                    M_rrbs = np.stack([g_rows[g] for g in g_list], axis=1)
                    _place_slot(6, r_achs, g_list, M_rrbs)

    # Slot 7: DepMap 26q1 CRISPR-KO (Chronos)
    X_dm = np.load(data_dir / "outcomes/depmap_26q1/X.npy").astype(np.float32)
    _place_slot(7, dm_achs, dm_var["gene"].to_list(), X_dm)

    # Slot 8: DepMap 24q4 dependency probability (negated so lower = more lethal, matching Chronos sign)
    obs24 = pl.read_parquet(data_dir / "outcomes/depmap_24q4/obs.parquet")
    var24 = pl.read_parquet(data_dir / "outcomes/depmap_24q4/var.parquet")
    X24 = -np.load(data_dir / "outcomes/depmap_24q4/layer_dependency.npy").astype(np.float32)
    _place_slot(8, obs24["ModelID"].to_list(), var24["gene"].to_list(), X24)

    # Slot 9: ProjectScore Sanger CRISPR-KO
    obsp = pl.read_parquet(data_dir / "outcomes/projectscore/obs.parquet")
    varp = pl.read_parquet(data_dir / "outcomes/projectscore/var.parquet")
    Xp = np.load(data_dir / "outcomes/projectscore/X.npy").astype(np.float32)
    _place_slot(9, obsp["ModelID"].to_list(), varp["gene"].to_list(), Xp)

    # Slot 10: DEMETER2 RNAi partial KD (delta = -0.5)
    obsd = pl.read_parquet(data_dir / "outcomes/demeter2/obs.parquet")
    vard = pl.read_parquet(data_dir / "outcomes/demeter2/var.parquet")
    Xd = np.load(data_dir / "outcomes/demeter2/X.npy").astype(np.float32)
    _place_slot(10, obsd["ModelID"].to_list(), vard["gene"].to_list(), Xd)

    groups.append(BgGroup("human_cell_lines", cl_slots, cl_val, cl_dev, ach_set))

    # --- Group 1: Replogle K562 + RPE1 Perturb-seq (top 384 highest-signal perturbations, slot 11) ---
    rep_dir = data_dir / "outcomes/replogle2022_k562_gwps"
    if (rep_dir / "X.npy").exists():
        Xr = np.load(rep_dir / "X.npy", mmap_mode="r")
        vr = pl.read_parquet(rep_dir / "var.parquet")["gene"].to_list()
        obsr = pl.read_parquet(rep_dir / "obs.parquet")["pert"].to_list()
        # Deterministic top-384 highest L2-energy perturbations (strongest cellular recoil)
        energies = np.nanmean(np.square(np.asarray(Xr, dtype=np.float32)), axis=1)
        top_r = np.sort(np.argpartition(energies, -min(384, len(energies)))[-min(384, len(energies)) :])
        al = _align_matrix_to_genes(np.asarray(Xr[top_r], dtype=np.float32), vr, g2i, n_g)
        vs, dm = _robust_std_and_dev(al)
        groups.append(BgGroup("human_replogle", (11,), vs[:, :, None], dm[:, :, None], [f"rep:{obsr[i]}" for i in top_r]))

    # --- Group 2: Human evolutionary loss branches (slot 12) ---
    evo_dir = data_dir / "evo/loss_human_eukaryota"
    if (evo_dir / "loss.npz").exists():
        M_ev = sp.load_npz(evo_dir / "loss.npz").toarray().astype(np.float32)
        eg = pl.read_parquet(evo_dir / "genes.parquet")["gene"].to_list()
        eu = pl.read_parquet(evo_dir / "units.parquet")["unit"].to_list()
        # Keep top 256 informative branches with moderate loss count
        cnts = (M_ev > 0).sum(axis=1)
        keep = np.flatnonzero((cnts >= 20) & (cnts <= int(0.8 * M_ev.shape[1])))
        if len(keep) > 256:
            keep = keep[np.linspace(0, len(keep) - 1, 256, dtype=np.int64)]
        if len(keep):
            al = _align_matrix_to_genes(M_ev[keep], [str(g) for g in eg], g2i, n_g)
            vs, dm = _robust_std_and_dev(al, binary=True)
            groups.append(BgGroup("human_evo_loss", (12,), vs[:, :, None], dm[:, :, None], [f"evo:{eu[i]}" for i in keep]))

    # Co-variation matrix for human local wing neighbors: DepMap 26q1 (slot 7) + x0 mRNA (slot 0)
    cov_src = np.concatenate(
        [
            np.nan_to_num(cl_dev[:, :, 7].astype(np.float32), nan=0.0).T,
            0.5 * np.nan_to_num(cl_dev[:, :, 0].astype(np.float32), nan=0.0).T,
        ],
        axis=1,
    )
    return groups, ctx_map, cov_src


def _build_nonhuman_groups(
    species: str, genes: list[str], g2i: dict[str, int], data_dir: Path
) -> tuple[list[BgGroup], dict[str, int], np.ndarray]:
    """Build monomodal background groups for nonhuman species."""
    n_g = len(genes)
    groups: list[BgGroup] = []
    ctx_map: dict[str, int] = {}
    cov_parts: list[np.ndarray] = []

    def _add_outcome_npy(
        name: str,
        rel_dir: str,
        slot: int,
        max_rows: int = 512,
        ctx_col: str | None = None,
        binary: bool = False,
    ) -> None:
        p = data_dir / "outcomes" / rel_dir
        if not (p / "X.npy").exists():
            return
        X = np.load(p / "X.npy", mmap_mode="r")
        var = pl.read_parquet(p / "var.parquet")["gene"].to_list()
        obs = pl.read_parquet(p / "obs.parquet")
        n_r = X.shape[0]
        if n_r > max_rows:
            # Deterministic selection by highest finite variance across genes
            Xf = np.asarray(X, dtype=np.float32)
            with np.errstate(all="ignore"):
                score = np.nanvar(Xf, axis=1) * np.isfinite(Xf).mean(axis=1)
            score = np.nan_to_num(score, nan=-1.0)
            keep = np.sort(np.argpartition(score, -max_rows)[-max_rows:])
            sub = Xf[keep]
        else:
            keep = np.arange(n_r, dtype=np.int64)
            sub = np.asarray(X, dtype=np.float32)
        al = _align_matrix_to_genes(sub, [str(g) for g in var], g2i, n_g)
        vs, dm = _robust_std_and_dev(al, binary=binary)
        if ctx_col and ctx_col in obs.columns:
            names = [str(obs[ctx_col][int(i)]) for i in keep]
        else:
            names = [f"{name}:{int(i)}" for i in keep]
        offset = sum(g.val_std.shape[0] for g in groups)
        if ctx_col:
            for li, nm in enumerate(names):
                k = _clean_ctx_key(nm)
                if k and k not in ctx_map:
                    ctx_map[k] = offset + li
        groups.append(BgGroup(name, (slot,), vs[:, :, None], dm[:, :, None], names))
        if slot in (0, 1, 7, 8, 10, 11):
            cov_parts.append(np.nan_to_num(dm.astype(np.float32), nan=0.0).T)

    def _add_evo_npz(name: str, rel_dir: str, npz_file: str, max_rows: int = 384) -> None:
        p = data_dir / "evo" / rel_dir
        fp = p / npz_file
        if not fp.exists():
            return
        M = sp.load_npz(fp).toarray().astype(np.float32)
        eg = pl.read_parquet(p / "genes.parquet")
        gcol = "gene" if "gene" in eg.columns else eg.columns[0]
        cnts = (M > 0).sum(axis=1)
        keep = np.flatnonzero((cnts >= 10) & (cnts <= int(0.85 * M.shape[1])))
        if len(keep) > max_rows:
            keep = keep[np.linspace(0, len(keep) - 1, max_rows, dtype=np.int64)]
        if not len(keep):
            return
        al = _align_matrix_to_genes(M[keep], [str(g) for g in eg[gcol].to_list()], g2i, n_g)
        vs, dm = _robust_std_and_dev(al, binary=True)
        groups.append(BgGroup(name, (12,), vs[:, :, None], dm[:, :, None], [f"{name}:{int(i)}" for i in keep]))
        cov_parts.append(0.5 * np.nan_to_num(dm.astype(np.float32), nan=0.0).T)

    if species == "scer":
        _add_outcome_npy("scer_yp_haphom", "yeastphenome_haphom", slot=7, max_rows=512)
        _add_outcome_npy("scer_yp_het", "yeastphenome_het", slot=10, max_rows=384)
        _add_outcome_npy("scer_hillenmeyer", "hillenmeyer2008_chemgen", slot=8, max_rows=256)
        _add_outcome_npy("scer_kemmeren", "kemmeren2014_deleteome", slot=11, max_rows=384)
        _add_evo_npz("scer_y1000", "y1000_scer", "absent.npz", max_rows=384)
    elif species == "spom":
        _add_outcome_npy("spom_rodriguezlopez", "rodriguezlopez2023_phenomics", slot=7, max_rows=256, ctx_col="condition")
        _add_outcome_npy("spom_kinase_del", "spom_kinase_deletions_nitrogen", slot=8, max_rows=256)
        _add_outcome_npy("spom_proteome", "oeztuerk2022_pombe_proteome", slot=1, max_rows=512)
        _add_evo_npz("spom_fungi", "fungi_spom", "absent.npz", max_rows=260)
    elif species == "bsub":
        # Single-gene GEM KO across growth media
        ko_p = data_dir / "outcomes/bsub_iyo844/ko.parquet"
        if ko_p.exists():
            df = pl.read_parquet(ko_p)
            media = sorted(df["medium"].unique().to_list())
            m2r = {m: i for i, m in enumerate(media)}
            mat = np.full((len(media), n_g), np.nan, dtype=np.float32)
            for g, med, gr, wt in df.select("gene", "medium", "growth", "wt_growth").iter_rows():
                gi = g2i.get(str(g))
                if gi is not None and med in m2r and wt and wt > 0:
                    mat[m2r[med], gi] = float(gr) / float(wt)
            vs, dm = _robust_std_and_dev(mat)
            groups.append(BgGroup("bsub_gem", (7,), vs[:, :, None], dm[:, :, None], [str(m) for m in media]))
            cov_parts.append(np.nan_to_num(dm.astype(np.float32), nan=0.0).T)
        _add_evo_npz("bsub_bacilli", "loss_bsub_bacilli", "loss.npz", max_rows=384)
        _add_evo_npz("bsub_bacteria", "loss_bsub_bacteria", "loss.npz", max_rows=384)
    elif species == "cele":
        _add_evo_npz("cele_metazoa", "loss_cele_metazoa", "loss.npz", max_rows=384)
        _add_evo_npz("cele_euk", "loss_cele_eukaryota", "loss.npz", max_rows=256)
    elif species == "dmel":
        _add_outcome_npy("dmel_orcs", "orcs_fly", slot=7, max_rows=64)
        _add_evo_npz("dmel_metazoa", "loss_dmel_metazoa", "loss.npz", max_rows=384)
    elif species == "mmus":
        _add_outcome_npy("mmus_creeds", "creeds_mouse", slot=11, max_rows=384)
        _add_evo_npz("mmus_mammalia", "loss_mmus_mammalia", "loss.npz", max_rows=384)

    if cov_parts:
        cov_src = np.concatenate(cov_parts, axis=1)
    else:
        cov_src = np.zeros((n_g, 1), dtype=np.float32)
    return groups, ctx_map, cov_src


def _compute_cliff_bg_indices(groups: list[BgGroup], n_g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-gene lowest-state and highest-state backgrounds plus global rich/multimodal sets."""
    total_bgs = sum(g.val_std.shape[0] for g in groups)
    low_bgs = np.full((n_g, 16), -1, dtype=np.int32)
    high_bgs = np.full((n_g, 8), -1, dtype=np.int32)
    if total_bgs == 0:
        return low_bgs, high_bgs, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    # Combine baseline-state deviation across all groups to rank cliff-edge backgrounds per gene.
    # Lower score = stronger natural depletion / loss / silencing of gene g in background c.
    state_score = np.full((total_bgs, n_g), np.nan, dtype=np.float32)
    bg_obs_density = np.zeros(total_bgs, dtype=np.float32)
    mm_mask = np.zeros(total_bgs, dtype=bool)

    offset = 0
    for grp in groups:
        nb = grp.val_std.shape[0]
        sl = slice(offset, offset + nb)
        fin_any = np.isfinite(grp.dev_med)  # (nb, n_g, S)
        bg_obs_density[sl] = fin_any.mean(axis=(1, 2))
        if len(grp.slots) >= 2:
            mm_mask[sl] = True

        # Prefer intact/somatic/evo baseline slots; fallback to all slots in viability-only groups
        base_pos = [i for i, s in enumerate(grp.slots) if s in BASELINE_SLOTS]
        use_pos = base_pos if base_pos else list(range(len(grp.slots)))

        # Invert binary loss slots (4, 5, 12) so loss=1 gives strongly negative score (lowest intact state!)
        acc = np.zeros((nb, n_g), dtype=np.float32)
        cnt = np.zeros((nb, n_g), dtype=np.float32)
        for pi in use_pos:
            sid = grp.slots[pi]
            arr = grp.dev_med[:, :, pi].astype(np.float32)
            f = np.isfinite(arr)
            sign = -1.5 if sid in (4, 5, 12) else 1.0
            acc += np.where(f, sign * arr, 0.0)
            cnt += f.astype(np.float32)
        state_score[sl] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
        offset += nb

    # Compute top-16 lowest and top-8 highest backgrounds per gene in chunks
    for s in range(0, n_g, 2048):
        e = min(s + 2048, n_g)
        block = state_score[:, s:e]  # (total_bgs, c)
        # Lowest (natural depletion / silencing / loss)
        lo_in = np.where(np.isfinite(block), block, 1e6)
        k_lo = min(16, total_bgs)
        idx_lo = np.argpartition(lo_in, k_lo - 1, axis=0)[:k_lo, :]
        val_lo = np.take_along_axis(lo_in, idx_lo, axis=0)
        ord_lo = np.argsort(val_lo, axis=0)
        top_lo = np.take_along_axis(idx_lo, ord_lo, axis=0)
        top_vlo = np.take_along_axis(val_lo, ord_lo, axis=0)
        low_bgs[s:e, :k_lo] = np.where(top_vlo < 1e5, top_lo, -1).T

        # Highest (natural amplification / high baseline)
        hi_in = np.where(np.isfinite(block), block, -1e6)
        k_hi = min(8, total_bgs)
        idx_hi = np.argpartition(hi_in, total_bgs - k_hi, axis=0)[-k_hi:, :]
        val_hi = np.take_along_axis(hi_in, idx_hi, axis=0)
        ord_hi = np.argsort(-val_hi, axis=0)
        top_hi = np.take_along_axis(idx_hi, ord_hi, axis=0)
        top_vhi = np.take_along_axis(val_hi, ord_hi, axis=0)
        high_bgs[s:e, :k_hi] = np.where(top_vhi > -1e5, top_hi, -1).T

    rich_bgs = np.argsort(-bg_obs_density).astype(np.int32)
    multimodal_bgs = np.flatnonzero(mm_mask).astype(np.int32)
    return low_bgs, high_bgs, rich_bgs, multimodal_bgs


def _build_or_load_species(species: str, data_dir: Path, cache_dir: Path, rebuild: bool = False) -> SpeciesStore:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"species_{species}_{CACHE_VERSION}.pt"
    if cpath.exists() and not rebuild:
        blob = torch.load(cpath, map_location="cpu", weights_only=False)
        groups = [
            BgGroup(g["name"], tuple(g["slots"]), g["val_std"], g["dev_med"], g["bg_keys"], g["offset"])
            for g in blob["groups"]
        ]
        return SpeciesStore(
            species=species,
            genes=blob["genes"],
            g2i={g: i for i, g in enumerate(blob["genes"])},
            intr=blob["intr"],
            wing_intr=blob["wing_intr"],
            wing_cov=blob["wing_cov"],
            groups=groups,
            n_bgs=blob["n_bgs"],
            bg_to_group=blob["bg_to_group"],
            ctx_map=blob["ctx_map"],
            low_bgs=blob["low_bgs"],
            high_bgs=blob["high_bgs"],
            rich_bgs=blob["rich_bgs"],
            multimodal_bgs=blob["multimodal_bgs"],
        )

    genes = _canonical_species_genes(species, data_dir)
    g2i = {g: i for i, g in enumerate(genes)}
    intr = _load_intrinsic_matrix(species, genes, g2i, data_dir)
    if species == "human":
        groups, ctx_map, cov_src = _build_human_groups(genes, g2i, data_dir)
    else:
        groups, ctx_map, cov_src = _build_nonhuman_groups(species, genes, g2i, data_dir)

    offset = 0
    bg_to_group_rows = []
    for gi, grp in enumerate(groups):
        grp.offset = offset
        nb = grp.val_std.shape[0]
        bg_to_group_rows.append(np.stack([np.full(nb, gi, dtype=np.int32), np.arange(nb, dtype=np.int32)], axis=1))
        offset += nb
    bg_to_group = np.concatenate(bg_to_group_rows, axis=0) if bg_to_group_rows else np.zeros((0, 2), dtype=np.int32)

    wing_intr = _topk_cosine_neighbors(intr[:, :D_ESMC], k=8)
    wing_cov = _topk_cosine_neighbors(cov_src, k=8)
    low_bgs, high_bgs, rich_bgs, multimodal_bgs = _compute_cliff_bg_indices(groups, len(genes))

    blob = {
        "genes": genes,
        "intr": intr,
        "wing_intr": wing_intr,
        "wing_cov": wing_cov,
        "groups": [
            {
                "name": g.name,
                "slots": list(g.slots),
                "val_std": g.val_std,
                "dev_med": g.dev_med,
                "bg_keys": g.bg_keys,
                "offset": g.offset,
            }
            for g in groups
        ],
        "n_bgs": offset,
        "bg_to_group": bg_to_group,
        "ctx_map": ctx_map,
        "low_bgs": low_bgs,
        "high_bgs": high_bgs,
        "rich_bgs": rich_bgs,
        "multimodal_bgs": multimodal_bgs,
    }
    torch.save(blob, cpath)
    return SpeciesStore(
        species=species,
        genes=genes,
        g2i=g2i,
        intr=intr,
        wing_intr=wing_intr,
        wing_cov=wing_cov,
        groups=groups,
        n_bgs=offset,
        bg_to_group=bg_to_group,
        ctx_map=ctx_map,
        low_bgs=low_bgs,
        high_bgs=high_bgs,
        rich_bgs=rich_bgs,
        multimodal_bgs=multimodal_bgs,
    )


def _deterministic_seed(species: str, ia: int, ib: int, target_bg: int, salt: int = 0) -> int:
    lo, hi = (ia, ib) if ia <= ib else (ib, ia)
    h = hashlib.blake2b(f"{species}:{lo}:{hi}:{target_bg}:{salt}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


class MonomodalCorpus:
    """Multi-species monomodal observation corpus and vectorized 281-token scene sampler."""

    def __init__(
        self,
        species: tuple[str, ...] = SPECIES_LIST,
        data_dir: Path = DATA_DIR,
        cache_dir: Path = CACHE_DIR,
        rebuild: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.stores: dict[str, SpeciesStore] = {
            sp: _build_or_load_species(sp, data_dir, cache_dir, rebuild=rebuild) for sp in species
        }
        # Build ortholog lookup: (sp, gi) -> list of (other_sp, other_gi)
        self.orth: dict[tuple[str, int], list[tuple[str, int]]] = {}
        orth_df = load_orthologs()
        for spa, ga, spb, gb in orth_df.select("species_a", "gene_a", "species_b", "gene_b").iter_rows():
            if spa in self.stores and spb in self.stores:
                ia = self.stores[spa].g2i.get(ga)
                ib = self.stores[spb].g2i.get(gb)
                if ia is not None and ib is not None:
                    self.orth.setdefault((spa, ia), []).append((spb, ib))
                    self.orth.setdefault((spb, ib), []).append((spa, ia))
        # Sort ortholog links deterministically for canonical tie-breaking
        for k in self.orth:
            self.orth[k].sort()

    def _gather_scene(
        self,
        store: SpeciesStore,
        gene_ids: np.ndarray,   # (8,) int32 (-1 = padding/unobserved)
        bg_ids: np.ndarray,     # (32,) int32 (-1 = unobserved)
        *,
        orth_bgs: list[tuple[str, int, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gather (intr[8,1185], val[8,32,13], dev[8,32,13], obs[8,32,13]) for one scene."""
        intr = np.zeros((N_GENES, D_INTR), dtype=np.float32)
        valid_g = gene_ids >= 0
        if valid_g.any():
            intr[valid_g] = store.intr[gene_ids[valid_g]].astype(np.float32)

        val = np.zeros((N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        dev = np.zeros((N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        obs = np.zeros((N_GENES, N_BGS, N_SLOTS), dtype=bool)

        if valid_g.any() and store.n_bgs > 0:
            g_pos = np.flatnonzero(valid_g)
            g_idx = gene_ids[g_pos]
            # Group requested backgrounds by their BgGroup for fast vectorized indexing
            valid_b = np.flatnonzero((bg_ids >= 0) & (bg_ids < store.n_bgs))
            if len(valid_b):
                g_map = store.bg_to_group[bg_ids[valid_b]]  # (vb, 2)
                for grp_i in np.unique(g_map[:, 0]):
                    m = g_map[:, 0] == grp_i
                    b_pos = valid_b[m]
                    b_loc = g_map[m, 1]
                    grp = store.groups[int(grp_i)]
                    # (len(b_loc), len(g_idx), S) -> transpose to (len(g_idx), len(b_loc), S)
                    v_sub = grp.val_std[np.ix_(b_loc, g_idx)].astype(np.float32).transpose(1, 0, 2)
                    d_sub = grp.dev_med[np.ix_(b_loc, g_idx)].astype(np.float32).transpose(1, 0, 2)
                    f_sub = np.isfinite(v_sub) & np.isfinite(d_sub)
                    for si, global_slot in enumerate(grp.slots):
                        f_s = f_sub[:, :, si]
                        val[np.ix_(g_pos, b_pos, [global_slot])] = np.where(f_s, v_sub[:, :, si], 0.0)[:, :, None]
                        dev[np.ix_(g_pos, b_pos, [global_slot])] = np.where(f_s, d_sub[:, :, si], 0.0)[:, :, None]
                        obs[np.ix_(g_pos, b_pos, [global_slot])] = f_s[:, :, None]

        # Optional cross-species ortholog backgrounds placed in designated bg positions
        if orth_bgs:
            for other_sp, bg_slot_pos, mapped_g_ids in orth_bgs:
                ostore = self.stores.get(other_sp)
                if ostore is None or ostore.n_bgs == 0:
                    continue
                vg = np.flatnonzero(mapped_g_ids >= 0)
                if not len(vg):
                    continue
                obg = int(bg_slot_pos[1])
                if obg < 0 or obg >= ostore.n_bgs:
                    continue
                gi_o, loc_o = int(ostore.bg_to_group[obg, 0]), int(ostore.bg_to_group[obg, 1])
                grp = ostore.groups[gi_o]
                mg = mapped_g_ids[vg]
                v_sub = grp.val_std[loc_o, mg, :].astype(np.float32)  # (len(vg), S)
                d_sub = grp.dev_med[loc_o, mg, :].astype(np.float32)
                f_sub = np.isfinite(v_sub) & np.isfinite(d_sub)
                b_pos_idx = int(bg_slot_pos[0])
                for si, global_slot in enumerate(grp.slots):
                    f_s = f_sub[:, si]
                    val[vg, b_pos_idx, global_slot] = np.where(f_s, v_sub[:, si], 0.0)
                    dev[vg, b_pos_idx, global_slot] = np.where(f_s, d_sub[:, si], 0.0)
                    obs[vg, b_pos_idx, global_slot] = f_s

        return intr, val, dev, obs

    def _select_symmetric_panel(
        self,
        store: SpeciesStore,
        ia: int,
        ib: int,
        context: str,
        *,
        use_cliff_sampling: bool = True,
        use_ortholog_bgs: bool = True,
        rng: np.random.Generator | None = None,
        salt: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, tuple[int, int], np.ndarray]]]:
        """Select 8 genes and 32 backgrounds with exact A <-> B swap symmetry."""
        n_g = len(store.genes)
        # 1. Target background
        target_bg = -1
        if context:
            ck = _clean_ctx_key(context)
            target_bg = store.ctx_map.get(str(context).upper(), store.ctx_map.get(ck, -1))
            if target_bg < 0 and "|" in str(context):
                for part in str(context).split("|"):
                    target_bg = store.ctx_map.get(part.strip().upper(), store.ctx_map.get(_clean_ctx_key(part), -1))
                    if target_bg >= 0:
                        break

        local_rng = rng if rng is not None else np.random.default_rng(_deterministic_seed(store.species, ia, ib, target_bg, salt))

        # 2. 6 local wing genes (canonical sorted union -> exact A <-> B symmetry)
        exclude_g = {ia, ib}
        wing: list[int] = []

        def _add_sorted_pair_neighbors(arr: np.ndarray, per_gene: int) -> None:
            cand: set[int] = set()
            for gi in (ia, ib):
                if gi >= 0:
                    picked = 0
                    for nb in arr[gi]:
                        ni = int(nb)
                        if ni >= 0 and ni not in exclude_g and ni not in wing:
                            cand.add(ni)
                            picked += 1
                            if picked >= per_gene:
                                break
            for ni in sorted(cand):
                if len(wing) < N_GENES - 2:
                    wing.append(ni)

        if use_cliff_sampling:
            _add_sorted_pair_neighbors(store.wing_intr, 1)
            _add_sorted_pair_neighbors(store.wing_cov, 2)
            if len(wing) < N_GENES - 2:
                _add_sorted_pair_neighbors(store.wing_cov, 4)
            if len(wing) < N_GENES - 2:
                _add_sorted_pair_neighbors(store.wing_intr, 4)

        while len(wing) < N_GENES - 2 and n_g > len(exclude_g) + len(wing):
            cand_g = int(local_rng.integers(0, n_g))
            if cand_g not in exclude_g and cand_g not in wing:
                wing.append(cand_g)
        while len(wing) < N_GENES - 2:
            wing.append(-1)

        gene_ids = np.array([ia, ib, *wing[: N_GENES - 2]], dtype=np.int32)

        # 3. 31 reference backgrounds (canonical sorted union -> exact A <-> B symmetry)
        ref_bgs: list[int] = []
        used_b: set[int] = {target_bg} if target_bg >= 0 else set()

        # Reserve up to 6 cross-species ortholog backgrounds for nonhuman species when orthologs exist
        orth_bgs: list[tuple[str, tuple[int, int], np.ndarray]] = []
        n_orth_reserved = 0
        if use_ortholog_bgs and store.species != "human" and "human" in self.stores:
            hstore = self.stores["human"]
            mapped = np.full(N_GENES, -1, dtype=np.int32)
            for pos, gi in enumerate(gene_ids):
                if gi >= 0:
                    for osp, ogi in self.orth.get((store.species, int(gi)), ()):
                        if osp == "human":
                            mapped[pos] = ogi
                            break
            if mapped[0] >= 0 and mapped[1] >= 0 and hstore.n_bgs > 0:
                hcand: set[int] = set()
                for hgi in (int(mapped[0]), int(mapped[1])):
                    for b in hstore.low_bgs[hgi, :3]:
                        if int(b) >= 0:
                            hcand.add(int(b))
                hsel = sorted(hcand)[:6]
                if len(hsel) < 6 and len(hstore.multimodal_bgs):
                    extra = local_rng.choice(hstore.multimodal_bgs, size=min(6 - len(hsel), len(hstore.multimodal_bgs)), replace=False)
                    for b in sorted(int(x) for x in extra):
                        if b not in hsel:
                            hsel.append(b)
                for k, hb in enumerate(hsel[:6]):
                    orth_bgs.append(("human", (N_BGS - 1 - k, hb), mapped))
                n_orth_reserved = len(orth_bgs)

        n_native_ref = (N_BGS - 1) - n_orth_reserved
        if store.n_bgs > 0:
            if use_cliff_sampling:
                lo_union: set[int] = set()
                hi_union: set[int] = set()
                for gi in (ia, ib):
                    if gi >= 0:
                        for b in store.low_bgs[gi, :8]:
                            bi = int(b)
                            if bi >= 0 and bi not in used_b:
                                lo_union.add(bi)
                        for b in store.high_bgs[gi, :2]:
                            bi = int(b)
                            if bi >= 0 and bi not in used_b:
                                hi_union.add(bi)
                for bi in sorted(lo_union):
                    if len(ref_bgs) < min(16, n_native_ref):
                        ref_bgs.append(bi)
                        used_b.add(bi)
                for bi in sorted(hi_union):
                    if bi not in used_b and len(ref_bgs) < min(20, n_native_ref):
                        ref_bgs.append(bi)
                        used_b.add(bi)

            # Fill remaining native backgrounds from rich/multimodal pool (deterministic symmetric RNG)
            pool = store.multimodal_bgs if len(store.multimodal_bgs) >= n_native_ref else store.rich_bgs
            if len(pool) > 0 and len(ref_bgs) < n_native_ref:
                need = n_native_ref - len(ref_bgs)
                draws = local_rng.choice(pool, size=min(len(pool), need * 2 + 8), replace=False)
                for b in draws:
                    bi = int(b)
                    if bi not in used_b:
                        ref_bgs.append(bi)
                        used_b.add(bi)
                        if len(ref_bgs) >= n_native_ref:
                            break
            if len(ref_bgs) < n_native_ref and store.n_bgs > len(used_b):
                for bi in range(store.n_bgs):
                    if bi not in used_b:
                        ref_bgs.append(bi)
                        used_b.add(bi)
                        if len(ref_bgs) >= n_native_ref:
                            break

        bg_ids = np.full(N_BGS, -1, dtype=np.int32)
        bg_ids[0] = target_bg
        for k, bi in enumerate(ref_bgs[:n_native_ref]):
            bg_ids[1 + k] = bi
        return gene_ids, bg_ids, orth_bgs

    def assemble_pair_batch(
        self,
        species_list: list[str] | np.ndarray,
        gene_a_list: list[str] | np.ndarray,
        gene_b_list: list[str] | np.ndarray,
        context_list: list[str] | np.ndarray,
        *,
        use_cliff_sampling: bool = True,
        use_ortholog_bgs: bool = True,
        salt: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Assemble exact A <-> B invariant 281-token scene tensors for a batch of queries."""
        bsz = len(gene_a_list)
        intr_b = np.zeros((bsz, N_GENES, D_INTR), dtype=np.float32)
        val_b = np.zeros((bsz, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        dev_b = np.zeros((bsz, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        obs_b = np.zeros((bsz, N_GENES, N_BGS, N_SLOTS), dtype=bool)

        for i in range(bsz):
            sp_name = str(species_list[i])
            store = self.stores[sp_name]
            ia = store.g2i.get(str(gene_a_list[i]), -1)
            ib = store.g2i.get(str(gene_b_list[i]), -1)
            gids, bids, obgs = self._select_symmetric_panel(
                store,
                ia,
                ib,
                str(context_list[i] or ""),
                use_cliff_sampling=use_cliff_sampling,
                use_ortholog_bgs=use_ortholog_bgs,
                salt=salt,
            )
            intr, val, dev, obs = self._gather_scene(store, gids, bids, orth_bgs=obgs)
            intr_b[i] = intr
            val_b[i] = val
            dev_b[i] = dev
            obs_b[i] = obs

        return {
            "intr": torch.from_numpy(intr_b),
            "val": torch.from_numpy(val_b),
            "dev": torch.from_numpy(dev_b),
            "obs": torch.from_numpy(obs_b),
        }

    def sample_pretrain_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        allowed_species: tuple[str, ...] = ("human", "scer", "spom", "bsub"),
        species_probs: tuple[float, ...] = (0.50, 0.25, 0.15, 0.10),
        use_cliff_sampling: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Sample a Stage 1 monomodal masked-prediction batch (student + unmasked teacher)."""
        sps = [s for s in allowed_species if s in self.stores and self.stores[s].n_bgs >= 8]
        probs = np.array([species_probs[allowed_species.index(s)] for s in sps], dtype=np.float64)
        probs /= probs.sum()

        intr_b = np.zeros((batch_size, N_GENES, D_INTR), dtype=np.float32)
        val_t = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        dev_t = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=np.float32)
        obs_t = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=bool)
        mask_r = np.zeros((batch_size, N_GENES, N_BGS, N_SLOTS), dtype=bool)

        for i in range(batch_size):
            sp_name = str(rng.choice(sps, p=probs))
            store = self.stores[sp_name]
            n_g = len(store.genes)

            # Pick anchor gene A from genes with observations, and partner B (50% local neighbor, 50% random)
            ia = int(rng.integers(0, n_g))
            if rng.random() < 0.5:
                cands = [int(x) for x in store.wing_cov[ia] if int(x) >= 0] + [
                    int(x) for x in store.wing_intr[ia] if int(x) >= 0
                ]
                ib = int(rng.choice(cands)) if cands else int(rng.integers(0, n_g))
            else:
                ib = int(rng.integers(0, n_g))
            if ib == ia:
                ib = (ia + 1) % n_g

            # Pick target background from multimodal pool when available
            pool = store.multimodal_bgs if len(store.multimodal_bgs) >= 8 else store.rich_bgs
            t_bg = int(rng.choice(pool)) if len(pool) else 0
            # Mix 70% cliff-stratified / 30% uniform random panels for robustness
            cliff_flag = use_cliff_sampling and (rng.random() < 0.70)
            ctx_key = store.groups[int(store.bg_to_group[t_bg, 0])].bg_keys[int(store.bg_to_group[t_bg, 1])]
            gids, bids, obgs = self._select_symmetric_panel(
                store, ia, ib, ctx_key, use_cliff_sampling=cliff_flag, use_ortholog_bgs=False, rng=rng
            )
            bids[0] = t_bg
            intr, val, dev, obs = self._gather_scene(store, gids, bids, orth_bgs=obgs)

            # Structured masking policy: 40% cross-modality target, 35% cross-dosage, 25% gene-bg block
            m = np.zeros_like(obs)
            u = rng.random()
            if u < 0.40:
                # Hide 1-2 active slots across target bg + 1-3 additional bgs
                active_slots = np.flatnonzero(obs[:, 0, :].any(axis=0))
                if len(active_slots) >= 2:
                    n_hide = 1 if len(active_slots) <= 3 else int(rng.integers(1, 3))
                    hide_s = rng.choice(active_slots, size=n_hide, replace=False)
                    extra_b = rng.choice(np.arange(1, N_BGS), size=int(rng.integers(1, 4)), replace=False)
                    b_sel = np.concatenate([[0], extra_b])
                    m[:, b_sel[:, None], hide_s[None, :]] = obs[:, b_sel[:, None], hide_s[None, :]]
            elif u < 0.75:
                # Cross-dosage masking: hide delta=-0.5 (slot 10) or KO viability (slots 7..9) across 4-8 bgs
                has_kd = obs[:, :, 10].any()
                has_ko = obs[:, :, 7:10].any()
                b_sel = rng.choice(np.arange(0, N_BGS), size=int(rng.integers(4, 9)), replace=False)
                if has_kd and (not has_ko or rng.random() < 0.5):
                    m[:, b_sel, 10] = obs[:, b_sel, 10]
                elif has_ko:
                    m[:, b_sel, 7:10] = obs[:, b_sel, 7:10]

            # Fallback / 25% gene-background block masking whenever mask is empty
            if not m.any():
                g_sel = rng.choice(np.arange(0, N_GENES), size=int(rng.integers(1, 3)), replace=False)
                b_sel = rng.choice(np.arange(0, N_BGS), size=int(rng.integers(4, 9)), replace=False)
                m[np.ix_(g_sel, b_sel)] = obs[np.ix_(g_sel, b_sel)]
                if not m.any() and obs.any():
                    # Guarantee at least one masked reading when any reading exists
                    nz = np.argwhere(obs)
                    pick = nz[int(rng.integers(0, len(nz)))]
                    m[pick[0], pick[1], pick[2]] = True

            intr_b[i] = intr
            val_t[i] = val
            dev_t[i] = dev
            obs_t[i] = obs
            mask_r[i] = m

        # Student sees strictly zeroed values/obs wherever masked
        obs_s = obs_t & (~mask_r)
        val_s = np.where(obs_s, val_t, 0.0)
        dev_s = np.where(obs_s, dev_t, 0.0)

        return {
            "intr": torch.from_numpy(intr_b),
            "val_s": torch.from_numpy(val_s),
            "dev_s": torch.from_numpy(dev_s),
            "obs_s": torch.from_numpy(obs_s),
            "val_t": torch.from_numpy(val_t),
            "dev_t": torch.from_numpy(dev_t),
            "obs_t": torch.from_numpy(obs_t),
            "mask_r": torch.from_numpy(mask_r),
        }
