"""Build strictly held-out clinical somatic & pharmacogenetic validation tables in
`/home/abiome/projects/sl/data/corpus/`.

Outputs:
- `data/corpus/clinical_holdout_somatic.parquet` (MSK-IMPACT 50k + METABRIC via `calyx.rasch_fit_and_score`
  with exact panel coverage masks, cancer/subtype stratification, genomic synteny residualization,
  and patient overall-survival log-rank / RMST60 stratification)
- `data/corpus/clinical_holdout_drugs.parquet` (GDSC1, GDSC2, PRISM 19Q4 biomarker-by-drug Welch
  t-tests against CCLE/DepMap biallelic inactivation, DrugComb synergy, and curated clinical SL panel)
"""

from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy import stats

from principia.corpus_build import (
    CALYX_PYTHON_DIR,
    CORPUS_DIR,
    DATA_DIR,
)

if str(CALYX_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(CALYX_PYTHON_DIR))

import calyx  # noqa: E402

_CHROM_TO_U16: dict[str, int] = {str(i): i for i in range(1, 23)}
_CHROM_TO_U16.update({"X": 23, "Y": 24, "MT": 25})

# Published clinical / translational synthetic lethality benchmark panel:
# (biomarker_gene, target_gene, clinical_evidence, mechanism_note)
CURATED_CLINICAL_SL: tuple[tuple[str, str, str, str], ...] = (
    # Homologous recombination deficiency -> PARP / POLQ
    ("BRCA1", "PARP1", "FDA_approved", "HRD-PARP"),
    ("BRCA2", "PARP1", "FDA_approved", "HRD-PARP"),
    ("PALB2", "PARP1", "Phase_II_III", "HRD-PARP"),
    ("RAD51C", "PARP1", "Phase_II_III", "HRD-PARP"),
    ("RAD51D", "PARP1", "Phase_II_III", "HRD-PARP"),
    ("ATM", "PARP1", "FDA_approved", "DDR-PARP"),
    ("CDK12", "PARP1", "FDA_approved", "HRD-PARP"),
    ("BRCA1", "PARP2", "FDA_approved", "HRD-PARP"),
    ("BRCA2", "PARP2", "FDA_approved", "HRD-PARP"),
    ("BRCA1", "POLQ", "Phase_I_II", "HRD-POLQ"),
    ("BRCA2", "POLQ", "Phase_I_II", "HRD-POLQ"),
    # 9p21 MTAP deletion -> PRMT5 / MAT2A / WDR77
    ("MTAP", "PRMT5", "Phase_I_II", "MTA-cooperative PRMT5"),
    ("MTAP", "MAT2A", "Phase_I_II", "SAM depletion MAT2A"),
    ("MTAP", "WDR77", "Preclinical_validated", "PRMT5-MEP50 complex"),
    # SWI/SNF & chromatin remodeling
    ("ARID1A", "EZH2", "Phase_I_II", "SWI/SNF-PRC2"),
    ("ARID1A", "ARID1B", "Preclinical_validated", "BAF paralog"),
    ("ARID1A", "ATR", "Phase_I_II", "SWI/SNF-ATR"),
    ("SMARCA4", "SMARCA2", "Phase_I_II", "BRG1-BRM paralog"),
    ("CREBBP", "EP300", "Phase_I_II", "HAT paralog"),
    ("EP300", "CREBBP", "Phase_I_II", "HAT paralog"),
    # Cohesin complex paralog
    ("STAG2", "STAG1", "Preclinical_validated", "Cohesin paralog"),
    # MSI / MMR deficiency -> WRN helicase
    ("MLH1", "WRN", "Phase_I_II", "MSI-WRN"),
    ("MSH2", "WRN", "Phase_I_II", "MSI-WRN"),
    ("MSH6", "WRN", "Phase_I_II", "MSI-WRN"),
    ("PMS2", "WRN", "Phase_I_II", "MSI-WRN"),
    # Cell-cycle / replication stress / checkpoint
    ("RB1", "AURKA", "Phase_I_II", "RB1-AuroraA"),
    ("RB1", "AURKB", "Phase_I_II", "RB1-AuroraB"),
    ("RB1", "SKP2", "Preclinical_validated", "RB1-SKP2"),
    ("TP53", "WEE1", "Phase_II_III", "G1/S-G2/M checkpoint"),
    ("TP53", "ATR", "Phase_I_II", "TP53-ATR"),
    ("TP53", "CHEK1", "Phase_I_II", "TP53-CHK1"),
    ("CCNE1", "PKMYT1", "Phase_II_III", "CCNE1-PKMYT1"),
    ("CCNE1", "WEE1", "Phase_I_II", "CCNE1-WEE1"),
    ("ATM", "ATR", "Phase_I_II", "ATM-ATR"),
    ("FBXW7", "KIF18A", "Phase_I_II", "CIN-KIF18A"),
    ("TP53", "KIF18A", "Phase_I_II", "CIN-KIF18A"),
    # Signaling / metabolic / tumor-suppressor targets
    ("PTEN", "PIK3CB", "Phase_I_II", "PTEN-p110beta"),
    ("KRAS", "STK33", "Preclinical_validated", "KRAS-STK33"),
    ("KRAS", "SHOC2", "Preclinical_validated", "KRAS-SHOC2"),
    ("KRAS", "RAF1", "Phase_I_II", "KRAS-CRAF"),
    ("KRAS", "SOS1", "Phase_I_II", "KRAS-SOS1"),
    ("KRAS", "PTPN11", "Phase_I_II", "KRAS-SHP2"),
    ("VHL", "EPAS1", "FDA_approved", "VHL-HIF2A"),
    ("CDH1", "ROS1", "Phase_I_II", "CDH1-ROS1"),
    # Collateral lethality & validated human paralog SL pairs
    ("VPS4A", "VPS4B", "Preclinical_validated", "ESCRT paralog"),
    ("VPS4B", "VPS4A", "Preclinical_validated", "ESCRT paralog"),
    ("ENO1", "ENO2", "Preclinical_validated", "1p36 collateral"),
    ("MAGOH", "MAGOHB", "Preclinical_validated", "EJC paralog"),
    ("NXT1", "NXT2", "Preclinical_validated", "Nuclear export paralog"),
    ("DUSP4", "DUSP6", "Preclinical_validated", "MAPK phosphatase paralog"),
    ("BCL2L1", "MCL1", "Phase_I_II", "Anti-apoptotic paralog"),
    ("MCL1", "BCL2L1", "Phase_I_II", "Anti-apoptotic paralog"),
)


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment preserving NaNs."""
    n = len(pvals)
    q = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(pvals)
    m = int(valid.sum())
    if m == 0:
        return q
    idx = np.flatnonzero(valid)
    pv = np.clip(pvals[idx], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    adj = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty(m, dtype=np.float64)
    out_v[order] = adj
    q[idx] = out_v
    return q


def _rasch_stratum_worker(
    args: tuple[
        str,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
    ],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Run `calyx.rasch_fit_and_score` on one homogeneous cohort stratum."""
    stratum_name, obs, ch, ar, sb, eb, local_pairs, global_pair_idx, dp_threshold = args
    if str(CALYX_PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(CALYX_PYTHON_DIR))
    import calyx as _calyx

    res = _calyx.rasch_fit_and_score(obs, ch, ar, sb, eb, local_pairs, dp_threshold=dp_threshold)
    return (
        stratum_name,
        global_pair_idx,
        res.n_support.copy(),
        res.obs_ab.copy(),
        res.mu_ab.copy(),
        res.var_ab.copy(),
        res.p_depletion.copy(),
        res.p_enrichment.copy(),
        float(res.max_marginal_residual),
        int(res.n_iter),
    )


def _apply_calyx_synteny_residualization(
    z_raw: np.ndarray,
    log_odds_raw: np.ndarray,
    p_two_sided: np.ndarray,
    n_support: np.ndarray,
    ch_a: np.ndarray,
    ar_a: np.ndarray,
    mid_a: np.ndarray,
    ch_b: np.ndarray,
    ar_b: np.ndarray,
    mid_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror `calyx` `evo.epistasis.{fit_cis_distance_baseline, apply_synteny_residualization}` exactly."""
    n = len(z_raw)
    same_ch = (ch_a == ch_b) & (ch_a > 0)
    same_arm = same_ch & (ar_a == ar_b)
    synteny = np.where(same_arm, 2, np.where(same_ch, 1, 0)).astype(np.int8)
    dist_bp = np.where(same_ch, np.abs(mid_a.astype(np.int64) - mid_b.astype(np.int64)), -1).astype(np.int64)

    edges = np.array([1.0e6, 5.0e6, 2.0e7, 5.0e7], dtype=np.float64)
    n_bins = len(edges) + 1
    z_resid = z_raw.copy()
    lo_resid = log_odds_raw.copy()
    p_resid = p_two_sided.copy()

    # SameArmCis 5-bin distance baseline
    cis_mask = (synteny == 2) & (n_support > 0)
    if cis_mask.any():
        cis_idx = np.flatnonzero(cis_mask)
        bins = np.digitize(dist_bp[cis_idx].astype(np.float64), edges, right=False)
        for b in range(n_bins):
            bm = bins == b
            if not bm.any():
                continue
            bi = cis_idx[bm]
            zb = z_raw[bi]
            lob = log_odds_raw[bi]
            mz = float(np.mean(zb))
            mlo = float(np.mean(lob))
            sd = float(np.std(zb, ddof=1)) if len(bi) >= 2 else 1.0
            sd = max(sd, 1.0)
            z_resid[bi] = (zb - mz) / sd
            lo_resid[bi] = lob - mlo
            p_resid[bi] = np.minimum(1.0, 2.0 * stats.norm.sf(np.abs(z_resid[bi])))

    # SameChromDiffArm baseline
    da_mask = (synteny == 1) & (n_support > 0)
    if da_mask.any():
        di = np.flatnonzero(da_mask)
        zd = z_raw[di]
        lod = log_odds_raw[di]
        mz = float(np.mean(zd))
        mlo = float(np.mean(lod))
        sd = float(np.std(zd, ddof=1)) if len(di) >= 2 else 1.0
        sd = max(sd, 1.0)
        z_resid[di] = (zd - mz) / sd
        lo_resid[di] = lod - mlo
        p_resid[di] = np.minimum(1.0, 2.0 * stats.norm.sf(np.abs(z_resid[di])))

    q_fdr = _bh_fdr(p_resid)
    return synteny, dist_bp, z_resid, lo_resid, p_resid, q_fdr


def _combined_poisson_binomial_tails(
    obs_ab: np.ndarray,
    mu_ab: np.ndarray,
    var_ab: np.ndarray,
    n_active_strata: np.ndarray,
    single_p_dep: np.ndarray,
    single_p_enr: np.ndarray,
    log_p_zero: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine independent stratum Poisson-binomial tails:
    - exact Calyx tail when 1 active stratum,
    - exact product `exp(sum log P_k(K_k=0))` when `obs_ab == 0`,
    - moment-matched Binomial/Poisson tail when `obs_ab > 0` across >1 active strata.
    """
    n = len(obs_ab)
    p_dep = np.ones(n, dtype=np.float64)
    p_enr = np.ones(n, dtype=np.float64)

    m1 = (n_active_strata == 1) & (var_ab > 1.0e-15)
    p_dep[m1] = np.clip(single_p_dep[m1], 0.0, 1.0)
    p_enr[m1] = np.clip(single_p_enr[m1], 0.0, 1.0)

    m_multi = (n_active_strata > 1) & (var_ab > 1.0e-15)
    m_zero = m_multi & (obs_ab == 0)
    if m_zero.any():
        p_dep[m_zero] = np.clip(np.exp(log_p_zero[m_zero]), 0.0, 1.0)
        p_enr[m_zero] = 1.0

    m_pos = m_multi & (obs_ab > 0)
    if m_pos.any():
        idx = np.flatnonzero(m_pos)
        k = obs_ab[idx]
        mu = mu_ab[idx]
        var = var_ab[idx]
        # Sum of independent Bernoullis has var <= mu. Match exact (mu, var) with Binomial(n_eff, p_eff)
        # or Poisson(mu) when var / mu >= 0.9999.
        ratio = np.clip(var / np.maximum(mu, 1.0e-15), 0.0, 1.0)
        is_pois = ratio >= 0.9999
        pd_out = np.ones(len(idx), dtype=np.float64)
        pe_out = np.ones(len(idx), dtype=np.float64)

        if is_pois.any():
            pi = np.flatnonzero(is_pois)
            pd_out[pi] = stats.poisson.cdf(k[pi], mu[pi])
            pe_out[pi] = stats.poisson.sf(k[pi] - 1, mu[pi])

        if (~is_pois).any():
            bi = np.flatnonzero(~is_pois)
            p_eff = np.clip(1.0 - ratio[bi], 1.0e-5, 1.0 - 1.0e-9)
            n_eff = np.maximum(np.rint(mu[bi] / p_eff), k[bi]).astype(np.int64)
            p_adj = np.clip(mu[bi] / n_eff, 1.0e-12, 1.0 - 1.0e-12)
            pd_out[bi] = stats.binom.cdf(k[bi], n_eff, p_adj)
            pe_out[bi] = stats.binom.sf(k[bi] - 1, n_eff, p_adj)

        p_dep[idx] = np.clip(pd_out, 0.0, 1.0)
        p_enr[idx] = np.clip(pe_out, 0.0, 1.0)

    return p_dep, p_enr


def _km_rmst(times: np.ndarray, events: np.ndarray, tau: float = 60.0) -> float:
    """Exact Kaplan-Meier restricted mean survival time up to horizon `tau` months."""
    n = len(times)
    if n == 0:
        return float("nan")
    order = np.argsort(times, kind="mergesort")
    t = times[order]
    e = events[order]
    surv = 1.0
    prev_t = 0.0
    area = 0.0
    at_risk = n
    i = 0
    while i < n:
        ti = float(t[i])
        if ti >= tau:
            area += surv * (tau - prev_t)
            return float(area)
        j = i
        d = 0
        while j < n and t[j] == ti:
            d += int(e[j])
            j += 1
        if d > 0:
            area += surv * (ti - prev_t)
            surv *= 1.0 - (d / at_risk)
            prev_t = ti
        at_risk -= j - i
        i = j
    # All patients censored/failed before tau: integrate flat tail to min(last_time, tau) or tau
    area += surv * (tau - prev_t)
    return float(area)


def _compute_pair_survival_stratification(
    inact_csc: sp.csc_matrix,
    covered_mask_csc: np.ndarray | None,
    os_months: np.ndarray,
    os_event: np.ndarray,
    pair_ga: np.ndarray,
    pair_gb: np.ndarray,
    obs_ab_hint: np.ndarray,
    min_both: int = 5,
    min_single: int = 10,
) -> dict[str, np.ndarray]:
    """Compute exact Mantel-Haenszel log-rank test & 60-month RMST comparing co-inactivated
    (`A=1 & B=1`) vs single-inactivated (`A=1 XOR B=1`) patients per pair.

    Positive `os_logrank_z` and positive `rmst60_diff_months` indicate BETTER survival in
    co-inactivated tumors (synthetic-lethal tumor vulnerability).
    """
    n_pairs = len(pair_ga)
    n_os_both = np.zeros(n_pairs, dtype=np.int32)
    n_os_single = np.zeros(n_pairs, dtype=np.int32)
    lr_z = np.full(n_pairs, np.nan, dtype=np.float32)
    lr_p = np.full(n_pairs, np.nan, dtype=np.float32)
    rmst_both = np.full(n_pairs, np.nan, dtype=np.float32)
    rmst_single = np.full(n_pairs, np.nan, dtype=np.float32)
    rmst_diff = np.full(n_pairs, np.nan, dtype=np.float32)

    valid_os = np.isfinite(os_months) & (os_months >= 0.0) & (os_event >= 0)
    os_idx = np.flatnonzero(valid_os)
    if len(os_idx) == 0:
        return {
            "n_os_both": n_os_both,
            "n_os_single": n_os_single,
            "os_logrank_z": lr_z,
            "os_logrank_p": lr_p,
            "rmst60_both_months": rmst_both,
            "rmst60_single_months": rmst_single,
            "rmst60_diff_months": rmst_diff,
        }

    # Restrict to OS-valid patients sorted by survival time once for O(n_sub) log-rank per pair
    t_sub = os_months[os_idx]
    e_sub = os_event[os_idx].astype(np.int8)
    sort_ord = np.argsort(t_sub, kind="mergesort")
    os_sorted_rows = os_idx[sort_ord]
    t_sorted = t_sub[sort_ord]
    e_sorted = e_sub[sort_ord]

    # Map inact CSC to OS-sorted row coordinates
    inact_os = inact_csc[os_sorted_rows, :].tocsc()
    cov_os = covered_mask_csc[os_sorted_rows, :] if covered_mask_csc is not None else None
    n_genes = inact_os.shape[1]
    gene_pos: list[np.ndarray] = [
        inact_os.indices[inact_os.indptr[g] : inact_os.indptr[g + 1]] for g in range(n_genes)
    ]

    # Only evaluate pairs with obs_ab_hint >= min_both (cannot reach min_both OS patients otherwise)
    cand_idx = np.flatnonzero(obs_ab_hint >= min_both)
    for k in cand_idx.tolist():
        ga = int(pair_ga[k])
        gb = int(pair_gb[k])
        pa = gene_pos[ga]
        pb = gene_pos[gb]
        if len(pa) < min_both or len(pb) < min_both:
            continue
        both = np.intersect1d(pa, pb, assume_unique=True)
        if cov_os is not None:
            both = both[cov_os[both, ga] & cov_os[both, gb]]
        nb = len(both)
        n_os_both[k] = nb
        if nb < min_both:
            continue
        # Single-inactivated patients: A XOR B among patients covered for both genes
        union_ab = np.union1d(pa, pb)
        single = np.setdiff1d(union_ab, both, assume_unique=True)
        if cov_os is not None:
            single = single[cov_os[single, ga] & cov_os[single, gb]]
        ns = len(single)
        n_os_single[k] = ns
        if ns < min_single:
            continue

        # Merge sorted index arrays (both & single are already sorted in ascending survival time!)
        comb_idx = np.union1d(both, single)
        is_both = np.isin(comb_idx, both, assume_unique=True)
        tc = t_sorted[comb_idx]
        ec = e_sorted[comb_idx]

        # Exact Mantel-Haenszel log-rank test at unique event times
        # Compute suffix sums (at-risk counts) using unique time boundaries
        m = len(tc)
        o_both = 0.0
        e_both = 0.0
        v_both = 0.0
        n1_risk = float(nb)
        n_risk = float(m)
        i = 0
        while i < m:
            ti = tc[i]
            j = i
            d_tot = 0
            d1 = 0
            rem1 = 0
            while j < m and tc[j] == ti:
                b_flag = bool(is_both[j])
                if b_flag:
                    rem1 += 1
                if ec[j] == 1:
                    d_tot += 1
                    if b_flag:
                        d1 += 1
                j += 1
            if d_tot > 0 and n_risk > 1.0:
                frac = n1_risk / n_risk
                o_both += d1
                e_both += d_tot * frac
                v_both += d_tot * frac * (1.0 - frac) * ((n_risk - d_tot) / (n_risk - 1.0))
            n1_risk -= rem1
            n_risk -= j - i
            i = j

        if v_both > 1.0e-12:
            # Positive z => fewer observed deaths than expected in co-inactivated tumors (better survival)
            z = float((e_both - o_both) / math.sqrt(v_both))
            lr_z[k] = np.float32(z)
            lr_p[k] = np.float32(float(math.erfc(abs(z) / math.sqrt(2.0))))

        rb = _km_rmst(t_sorted[both], e_sorted[both], tau=60.0)
        rs = _km_rmst(t_sorted[single], e_sorted[single], tau=60.0)
        if math.isfinite(rb) and math.isfinite(rs):
            rmst_both[k] = np.float32(rb)
            rmst_single[k] = np.float32(rs)
            rmst_diff[k] = np.float32(rb - rs)

    return {
        "n_os_both": n_os_both,
        "n_os_single": n_os_single,
        "os_logrank_z": lr_z,
        "os_logrank_p": lr_p,
        "rmst60_both_months": rmst_both,
        "rmst60_single_months": rmst_single,
        "rmst60_diff_months": rmst_diff,
    }


def _load_msk_panel_coverage(
    msk_dir: Path,
    raw_dir: Path,
    msk_u: pl.DataFrame,
    msk_g: pl.DataFrame,
) -> dict[str, np.ndarray]:
    """Return exact boolean gene-coverage mask (length 505) per MSK-IMPACT panel version.

    Combines `data_CNA.ascna.txt` non-NA coverage, `data_mutations.txt` gene presence per panel,
    and cohort event matrices so unsequenced genes on smaller panels (IMPACT341/410/468) are
    masked as `Option.None` (`-1`), never fake `0`.
    """
    panels = msk_u["panel"].to_numpy()
    panel_map = dict(zip(msk_u["unit"].to_list(), msk_u["panel"].to_list()))
    genes = msk_g["gene"].to_list()
    raws = msk_g["raw"].to_list()
    n_g = len(genes)
    panel_names = sorted(set(panels.tolist()))

    # 1. Exact mutation panel coverage from data_mutations.txt
    mut_by_p: dict[str, set[str]] = {p: set() for p in panel_names}
    mut_path = raw_dir / "data_mutations.txt"
    if mut_path.exists():
        with open(mut_path) as fh:
            for line in fh:
                if not line.startswith("#"):
                    hdr = line.rstrip("\n").split("\t")
                    break
            gi, si = hdr.index("Hugo_Symbol"), hdr.index("Tumor_Sample_Barcode")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > max(gi, si):
                    p = panel_map.get(parts[si])
                    if p is not None:
                        mut_by_p[p].add(parts[gi])

    # 2. Exact ASCNA non-NA coverage per panel from data_CNA.ascna.txt
    ascna_by_p: dict[str, set[str]] = {p: set() for p in panel_names}
    ascna_path = raw_dir / "data_CNA.ascna.txt"
    if ascna_path.exists():
        with open(ascna_path) as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            col_panels = [panel_map.get(s) for s in hdr[1:]]
            p_cols = {p: [i for i, cp in enumerate(col_panels) if cp == p][:200] for p in panel_names}
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                sym = parts[0]
                vals = parts[1:]
                for p, cols in p_cols.items():
                    if cols and any(vals[c] not in ("NA", "", "nan") for c in cols):
                        ascna_by_p[p].add(sym)

    # 3. Union with harmonized event matrices so renamed symbols stay covered
    m_any = (
        sp.load_npz(msk_dir / "inact.npz")
        + sp.load_npz(msk_dir / "hit.npz")
        + sp.load_npz(msk_dir / "trunc.npz")
        + sp.load_npz(msk_dir / "del2.npz")
        + sp.load_npz(msk_dir / "amp2.npz")
    ).tocsr()

    cov_by_panel: dict[str, np.ndarray] = {}
    for p in panel_names:
        rows = np.flatnonzero(panels == p)
        c_any = np.asarray((m_any[rows, :] > 0).sum(axis=0)).ravel()
        mask = np.zeros(n_g, dtype=bool)
        for i in range(n_g):
            if (
                c_any[i] > 0
                or raws[i] in mut_by_p[p]
                or genes[i] in mut_by_p[p]
                or raws[i] in ascna_by_p[p]
                or genes[i] in ascna_by_p[p]
            ):
                mask[i] = True
        cov_by_panel[p] = mask
    return cov_by_panel


def _load_metabric_cna_na_mask(
    raw_cna_path: Path,
    met_u: pl.DataFrame,
    met_g: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(row_indices, col_indices)` of exact `NA` cells in METABRIC `data_cna.txt`."""
    if not raw_cna_path.exists():
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    u_to_row = {u: i for i, u in enumerate(met_u["unit"].to_list())}
    raw_to_col = {r: i for i, r in enumerate(met_g["raw"].to_list())}
    gene_to_col = {g: i for i, g in enumerate(met_g["gene"].to_list())}

    na_r: list[int] = []
    na_c: list[int] = []
    with open(raw_cna_path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        sample_rows = [u_to_row.get(s, -1) for s in hdr[2:]]
        for line in fh:
            if "\tNA" not in line and "\t\t" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            sym = parts[0]
            col = raw_to_col.get(sym, gene_to_col.get(sym, -1))
            if col < 0:
                continue
            for j, val in enumerate(parts[2:]):
                if val in ("NA", "", "nan"):
                    r = sample_rows[j]
                    if r >= 0:
                        na_r.append(r)
                        na_c.append(col)
    return np.asarray(na_r, dtype=np.int32), np.asarray(na_c, dtype=np.int32)


def _score_somatic_cohort(
    cohort: str,
    target_pairs_df: pl.DataFrame,
    h_genes_df: pl.DataFrame,
    n_workers: int,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score one held-out clinical somatic cohort (`msk_impact` or `metabric`) via `calyx.rasch_fit_and_score`."""
    t0 = time.time()
    evo_dir = DATA_DIR / "evo" / cohort
    coh_u = pl.read_parquet(evo_dir / "units.parquet")
    coh_g = pl.read_parquet(evo_dir / "genes.parquet")
    inact_csr = (sp.load_npz(evo_dir / "inact.npz") > 0).tocsr()
    inact_csc = inact_csr.tocsc()

    genes = coh_g["gene"].to_list()
    g_to_col = {g: i for i, g in enumerate(genes)}
    n_genes = len(genes)
    n_samples = coh_u.height

    # Genomic coordinates: prefer canonical GRCh38 from genes.parquet, fallback to cohort genes.parquet
    h_coord = {
        r["gene_id"]: (r["chrom"], r["arm"], r["start_bp"], r["end_bp"])
        for r in h_genes_df.select(["gene_id", "chrom", "arm", "start_bp", "end_bp"]).iter_rows(named=True)
    }
    ch_arr = np.zeros(n_genes, dtype=np.uint16)
    ar_arr = np.zeros(n_genes, dtype=np.uint8)
    sb_arr = np.zeros(n_genes, dtype=np.uint64)
    eb_arr = np.zeros(n_genes, dtype=np.uint64)
    for i, r in enumerate(coh_g.select(["gene", "chrom", "arm", "start", "end"]).iter_rows(named=True)):
        hc = h_coord.get(r["gene"])
        if hc is not None and hc[0] is not None and hc[2] is not None and hc[3] is not None:
            chrom, arm, sbp, ebp = hc
        else:
            chrom, arm, sbp, ebp = r["chrom"], r["arm"], r["start"], r["end"]
        ch_arr[i] = _CHROM_TO_U16.get(str(chrom), 0)
        ar_arr[i] = 0 if str(arm).endswith("p") else 1
        sb_arr[i] = int(sbp)
        eb_arr[i] = int(ebp)
    mid_arr = (sb_arr // 2) + (eb_arr // 2)

    # Filter target pairs to pairs where both genes exist in cohort AND have >= 1 cohort inactivation
    gene_inact_cnt = np.asarray(inact_csr.sum(axis=0)).ravel()
    active_gene_set = {genes[i] for i in range(n_genes) if gene_inact_cnt[i] > 0}
    tp = target_pairs_df.filter(pl.col("gene_a").is_in(active_gene_set) & pl.col("gene_b").is_in(active_gene_set))

    pair_ga = np.fromiter((g_to_col[g] for g in tp["gene_a"].to_list()), dtype=np.int32, count=tp.height)
    pair_gb = np.fromiter((g_to_col[g] for g in tp["gene_b"].to_list()), dtype=np.int32, count=tp.height)
    n_pairs = tp.height

    # Load clinical patient survival metadata & build cohort strata + coverage masks
    os_months = np.full(n_samples, np.nan, dtype=np.float64)
    os_event = np.full(n_samples, -1, dtype=np.int8)
    covered_mask: np.ndarray | None = None
    strata: list[tuple[str, np.ndarray, np.ndarray]] = []  # (name, sample_rows, gene_cov_bool)

    if cohort == "msk_impact":
        raw_dir = DATA_DIR / "evo" / "_raw" / "cbio_msk_impact_50k_2026"
        cov_by_panel = _load_msk_panel_coverage(evo_dir, raw_dir, coh_u, coh_g)
        panels = coh_u["panel"].to_numpy()
        cancers = coh_u["cancer"].fill_null("Unknown").to_numpy()

        # Per-sample coverage mask for survival stratification
        covered_mask = np.zeros((n_samples, n_genes), dtype=bool)
        for p, gmask in cov_by_panel.items():
            covered_mask[panels == p, :] = gmask

        # Group into homogeneous (cancer, panel) strata; pool small cancer types (<50 on panel) into _OTHER
        for p, gmask in cov_by_panel.items():
            p_rows = np.flatnonzero(panels == p)
            c_vals, c_cnts = np.unique(cancers[p_rows], return_counts=True)
            other_rows: list[np.ndarray] = []
            for c_name, cnt in zip(c_vals.tolist(), c_cnts.tolist()):
                rows_cp = p_rows[cancers[p_rows] == c_name]
                if cnt >= 50:
                    strata.append((f"{p}|{c_name}", rows_cp, gmask))
                else:
                    other_rows.append(rows_cp)
            if other_rows:
                strata.append((f"{p}|_OTHER", np.sort(np.concatenate(other_rows)), gmask))

        # Load MSK-IMPACT patient survival
        pat = pl.read_csv(
            raw_dir / "data_clinical_patient.txt",
            separator="\t",
            comment_prefix="#",
            null_values=["NA", ""],
            infer_schema_length=0,
        ).select(["PATIENT_ID", "OS_STATUS", "OS_MONTHS"])
        pat_map = {}
        for pid, st, mo in pat.iter_rows():
            if pid and st in ("LIVING", "DECEASED") and mo is not None:
                try:
                    mv = float(mo)
                    if math.isfinite(mv) and mv >= 0.0:
                        pat_map[pid] = (mv, 1 if st == "DECEASED" else 0)
                except ValueError:
                    pass
        for i, pid in enumerate(coh_u["patient"].to_list()):
            sv = pat_map.get(pid)
            if sv is not None:
                os_months[i], os_event[i] = sv
        na_rows_global = np.empty(0, dtype=np.int32)
        na_cols_global = np.empty(0, dtype=np.int32)

    elif cohort == "metabric":
        raw_dir = DATA_DIR / "evo" / "_raw" / "cbio_brca_metabric"
        na_rows_global, na_cols_global = _load_metabric_cna_na_mask(raw_dir / "data_cna.txt", coh_u, coh_g)
        pat = pl.read_csv(
            raw_dir / "data_clinical_patient.txt",
            separator="\t",
            comment_prefix="#",
            null_values=["NA", ""],
            infer_schema_length=0,
        ).select(["PATIENT_ID", "CLAUDIN_SUBTYPE", "OS_STATUS", "OS_MONTHS"])
        sub_map: dict[str, str] = {}
        pat_map = {}
        for pid, sub, st, mo in pat.iter_rows():
            if not pid:
                continue
            sub_map[pid] = sub if (sub and sub != "NC") else "_UNCLASSIFIED"
            if st in ("0:LIVING", "1:DECEASED") and mo is not None:
                try:
                    mv = float(mo)
                    if math.isfinite(mv) and mv >= 0.0:
                        pat_map[pid] = (mv, 1 if st.startswith("1:") else 0)
                except ValueError:
                    pass
        subtypes = np.array([sub_map.get(p, "_UNCLASSIFIED") for p in coh_u["patient"].to_list()], dtype=object)
        for i, pid in enumerate(coh_u["patient"].to_list()):
            sv = pat_map.get(pid)
            if sv is not None:
                os_months[i], os_event[i] = sv
        all_cov = np.ones(n_genes, dtype=bool)
        for st_name in sorted(set(subtypes.tolist())):
            rows_st = np.flatnonzero(subtypes == st_name)
            strata.append((f"PAM50|{st_name}", rows_st, all_cov))
    else:
        raise ValueError(f"Unsupported somatic cohort: {cohort}")

    # Accumulators across strata
    n_support_tot = np.zeros(n_pairs, dtype=np.int64)
    obs_ab_tot = np.zeros(n_pairs, dtype=np.int64)
    mu_ab_tot = np.zeros(n_pairs, dtype=np.float64)
    var_ab_tot = np.zeros(n_pairs, dtype=np.float64)
    n_active_strata = np.zeros(n_pairs, dtype=np.int16)
    single_p_dep = np.ones(n_pairs, dtype=np.float64)
    single_p_enr = np.ones(n_pairs, dtype=np.float64)
    log_p_zero = np.zeros(n_pairs, dtype=np.float64)

    # Pre-index NA coordinates per sample for METABRIC
    na_by_sample: dict[int, list[int]] = {}
    if len(na_rows_global) > 0:
        for r, c in zip(na_rows_global.tolist(), na_cols_global.tolist()):
            na_by_sample.setdefault(r, []).append(c)

    # Prepare parallel Calyx jobs per stratum
    jobs: list[tuple[Any, ...]] = []
    for st_name, s_rows, gmask in strata:
        sub_csr = inact_csr[s_rows, :]
        g_cnt = np.asarray(sub_csr.sum(axis=0)).ravel()
        active_cols = np.flatnonzero(gmask & (g_cnt > 0))

        # Pairs where BOTH genes are covered on this panel contribute n_samples_stratum to n_support
        # (for active pairs, exact support accounting for any NA cells comes back from Calyx)
        both_cov = gmask[pair_ga] & gmask[pair_gb]
        act_flag = np.zeros(n_genes, dtype=bool)
        act_flag[active_cols] = True
        both_act = both_cov & act_flag[pair_ga] & act_flag[pair_gb]

        # Inactive-but-covered pairs contribute full stratum sample count (minus rare NA if METABRIC)
        inact_cov_idx = np.flatnonzero(both_cov & ~both_act)
        if len(inact_cov_idx) > 0:
            n_support_tot[inact_cov_idx] += len(s_rows)

        if len(active_cols) < 2 or not both_act.any():
            continue

        # Dense int8 observation matrix (n_stratum_samples, n_active_genes) with exact -1 NA masks
        obs_s = sub_csr[:, active_cols].toarray().astype(np.int8)
        if na_by_sample:
            col_remap = {int(g): j for j, g in enumerate(active_cols.tolist())}
            for li, orig_r in enumerate(s_rows.tolist()):
                na_cs = na_by_sample.get(orig_r)
                if na_cs:
                    for c in na_cs:
                        j = col_remap.get(c)
                        if j is not None:
                            obs_s[li, j] = -1

        g_to_loc = np.full(n_genes, -1, dtype=np.int32)
        g_to_loc[active_cols] = np.arange(len(active_cols), dtype=np.int32)
        g_pair_idx = np.flatnonzero(both_act)
        loc_pairs = np.column_stack([g_to_loc[pair_ga[g_pair_idx]], g_to_loc[pair_gb[g_pair_idx]]]).astype(np.uint32)

        jobs.append((
            st_name,
            obs_s,
            ch_arr[active_cols].copy(),
            ar_arr[active_cols].copy(),
            sb_arr[active_cols].copy(),
            eb_arr[active_cols].copy(),
            loc_pairs,
            g_pair_idx,
            64,
        ))

    # Execute Calyx Rasch MLE + scoring across strata in parallel (sort largest first for load balance)
    jobs.sort(key=lambda x: x[1].shape[0] * x[1].shape[1], reverse=True)
    max_res_seen = 0.0
    max_iter_seen = 0
    eff_workers = min(n_workers, max(len(jobs), 1))

    if eff_workers <= 1:
        results = [_rasch_stratum_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            results = list(pool.map(_rasch_stratum_worker, jobs))

    for _st_name, g_idx, ns_k, obs_k, mu_k, var_k, pdep_k, penr_k, max_res_k, n_iter_k in results:
        max_res_seen = max(max_res_seen, max_res_k)
        max_iter_seen = max(max_iter_seen, n_iter_k)
        n_support_tot[g_idx] += np.rint(ns_k).astype(np.int64)
        obs_ab_tot[g_idx] += np.rint(obs_k).astype(np.int64)
        mu_ab_tot[g_idx] += mu_k
        var_ab_tot[g_idx] += var_k
        has_var = var_k > 1.0e-15
        if has_var.any():
            hi = g_idx[has_var]
            n_active_strata[hi] += 1
            first_m = n_active_strata[hi] == 1
            if first_m.any():
                fi = hi[first_m]
                fk = np.flatnonzero(has_var)[first_m]
                single_p_dep[fi] = pdep_k[fk]
                single_p_enr[fi] = penr_k[fk]
            zero_m = np.rint(obs_k[has_var]).astype(np.int64) == 0
            if zero_m.any():
                zi = hi[zero_m]
                zk = np.flatnonzero(has_var)[zero_m]
                log_p_zero[zi] += np.log(np.maximum(pdep_k[zk], 1.0e-300))

    # Combined exact stratified Rasch statistics
    z_raw = np.where(var_ab_tot > 1.0e-15, (obs_ab_tot - mu_ab_tot) / np.sqrt(np.maximum(var_ab_tot, 1.0e-15)), 0.0)
    nf = n_support_tot.astype(np.float64)
    of = obs_ab_tot.astype(np.float64)
    num_odds = (of + 0.5) / np.maximum(nf - of + 0.5, 0.5)
    den_odds = (mu_ab_tot + 0.5) / np.maximum(nf - mu_ab_tot + 0.5, 0.5)
    log_odds_raw = np.where(n_support_tot > 0, np.log(num_odds / den_odds), 0.0)

    p_dep, p_enr = _combined_poisson_binomial_tails(
        obs_ab_tot, mu_ab_tot, var_ab_tot, n_active_strata, single_p_dep, single_p_enr, log_p_zero
    )
    p_two = np.minimum(1.0, 2.0 * np.minimum(p_dep, p_enr))

    synteny, dist_bp, z_resid, lo_resid, p_resid, q_fdr = _apply_calyx_synteny_residualization(
        z_raw,
        log_odds_raw,
        p_two,
        n_support_tot,
        ch_arr[pair_ga],
        ar_arr[pair_ga],
        mid_arr[pair_ga],
        ch_arr[pair_gb],
        ar_arr[pair_gb],
        mid_arr[pair_gb],
    )

    # Patient overall survival stratification (both vs single-inactivated)
    surv = _compute_pair_survival_stratification(
        inact_csc, covered_mask, os_months, os_event, pair_ga, pair_gb, obs_ab_tot
    )

    out = pl.DataFrame(
        {
            "cohort": [cohort] * n_pairs,
            "gene_a": tp["gene_a"],
            "gene_b": tp["gene_b"],
            "og_a": tp["og_a"],
            "og_b": tp["og_b"],
            "pair_split": tp["pair_split"],
            "n_support": n_support_tot.astype(np.int32),
            "obs_ab": obs_ab_tot.astype(np.int32),
            "mu_ab": mu_ab_tot,
            "var_ab": var_ab_tot,
            "z_raw": z_raw,
            "log_odds_raw": log_odds_raw,
            "p_depletion": p_dep,
            "p_enrichment": p_enr,
            "z_resid": z_resid,
            "log_odds_resid": lo_resid,
            "p_resid": p_resid,
            "q_fdr": q_fdr,
            "synteny": synteny,
            "genomic_dist_bp": pl.Series("genomic_dist_bp", dist_bp, dtype=pl.Int64).replace(-1, None),
            "n_strata_active": n_active_strata,
            "n_os_both": surv["n_os_both"],
            "n_os_single": surv["n_os_single"],
            "os_logrank_z": pl.Series("os_logrank_z", surv["os_logrank_z"], dtype=pl.Float32).fill_nan(None),
            "os_logrank_p": pl.Series("os_logrank_p", surv["os_logrank_p"], dtype=pl.Float32).fill_nan(None),
            "rmst60_both_months": pl.Series("rmst60_both_months", surv["rmst60_both_months"], dtype=pl.Float32).fill_nan(None),
            "rmst60_single_months": pl.Series("rmst60_single_months", surv["rmst60_single_months"], dtype=pl.Float32).fill_nan(None),
            "rmst60_diff_months": pl.Series("rmst60_diff_months", surv["rmst60_diff_months"], dtype=pl.Float32).fill_nan(None),
        }
    )

    stats_d = {
        "cohort": cohort,
        "rows": out.height,
        "n_strata": len(strata),
        "n_jobs": len(jobs),
        "max_marginal_residual": max_res_seen,
        "max_iter": max_iter_seen,
        "n_pairs_q_fdr_lt_010": int((q_fdr < 0.10).sum()),
        "n_pairs_with_os": int(out["os_logrank_z"].is_not_null().sum()),
        "n_os_patients": int((np.isfinite(os_months) & (os_event >= 0)).sum()),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return out, stats_d


def build_clinical_holdout_somatic(
    h_genes_df: pl.DataFrame,
    h_og_map: dict[str, tuple[str, str]],
    n_workers: int,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build `clinical_holdout_somatic.parquet` across strictly held-out MSK-IMPACT and METABRIC."""
    pu = (
        pl.scan_parquet(CORPUS_DIR / "pair_universe.parquet")
        .filter(
            (pl.col("species") == "human")
            & (pl.col("in_slb") | pl.col("is_paralog") | pl.col("in_ppi") | pl.col("in_complex"))
        )
        .select(["gene_a", "gene_b", "og_a", "og_b", "pair_split"])
        .collect()
    )

    # Also ensure every curated clinical SL pair is included in somatic evaluation
    cur_rows = []
    for a, b, _, _ in CURATED_CLINICAL_SL:
        if a in h_og_map and b in h_og_map and a != b:
            ga, gb = (a, b) if a < b else (b, a)
            oga, spa = h_og_map[ga]
            ogb, spb = h_og_map[gb]
            ps = spa if spa == spb else "cross"
            cur_rows.append((ga, gb, oga, ogb, ps))
    cur_df = pl.DataFrame(
        cur_rows, schema=["gene_a", "gene_b", "og_a", "og_b", "pair_split"], orient="row"
    ).unique(subset=["gene_a", "gene_b"])
    target_pairs = pl.concat([pu, cur_df], how="vertical").unique(subset=["gene_a", "gene_b"]).sort(["gene_a", "gene_b"])

    msk_df, msk_stats = _score_somatic_cohort("msk_impact", target_pairs, h_genes_df, n_workers=n_workers)
    print(f"[clinical_holdout] msk_impact: {msk_stats}", flush=True)

    met_df, met_stats = _score_somatic_cohort("metabric", target_pairs, h_genes_df, n_workers=n_workers)
    print(f"[clinical_holdout] metabric: {met_stats}", flush=True)

    full = pl.concat([msk_df, met_df], how="vertical")
    out_path = CORPUS_DIR / "clinical_holdout_somatic.parquet"
    full.write_parquet(out_path)
    return full, {"msk_impact": msk_stats, "metabric": met_stats, "total_rows": full.height}


def _score_single_drug_screen(
    source: str,
    metric_col: str,
    ccle_uid_to_row: dict[str, int],
    ccle_genes: list[str],
    ccle_inact: np.ndarray,
    dt_map: dict[str, list[str]],
    dt_name_map: dict[str, str],
    h_og_map: dict[str, tuple[str, str]],
    eligible_pair_set: set[tuple[str, str]],
    driver_genes: set[str],
    *,
    max_targets: int = 10,
    include_driver_genomewide: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Vectorized exact Welch t-test of drug sensitivity in biomarker-inactivated vs intact cell lines."""
    t0 = time.time()
    df = pl.read_parquet(DATA_DIR / "outcomes" / source / "table.parquet")
    df = df.filter(pl.col("depmap_id").is_not_null() & pl.col(metric_col).is_finite())

    # Resolve drug -> target genes (prefer targets_a, fallback to drug_targets primary/tier<=2)
    drug_meta = df.select(
        ["drug_id", "targets_a"] + (["drug_name"] if "drug_name" in df.columns else [])
    ).unique(subset=["drug_id"])
    drug_targets: dict[str, list[str]] = {}
    drug_names: dict[str, str | None] = {}
    for r in drug_meta.iter_rows(named=True):
        did = str(r["drug_id"])
        drug_names[did] = str(r["drug_name"]) if r.get("drug_name") else dt_name_map.get(did)
        ts = [str(g) for g in (r["targets_a"] or []) if str(g) in h_og_map]
        if not ts:
            ts = [g for g in dt_map.get(did, []) if g in h_og_map]
        ts = sorted(set(ts))
        if 1 <= len(ts) <= max_targets:
            drug_targets[did] = ts

    # Match cell lines with CCLE/DepMap inactivation matrix
    df_sub = df.filter(pl.col("drug_id").is_in(list(drug_targets.keys())) & pl.col("depmap_id").is_in(list(ccle_uid_to_row.keys())))
    # Collapse duplicate (drug_id, depmap_id) measurements cleanly by mean
    agg = df_sub.group_by(["drug_id", "depmap_id"]).agg(pl.col(metric_col).mean().alias("y"))

    cells = sorted(set(agg["depmap_id"].to_list()))
    drugs = sorted(set(agg["drug_id"].to_list()))
    c_to_i = {c: i for i, c in enumerate(cells)}
    d_to_j = {d: j for j, d in enumerate(drugs)}
    n_c, n_d = len(cells), len(drugs)

    # Dense (n_c, n_d) drug response matrix Y with NaN for unmeasured cell-drug pairs
    Y = np.full((n_c, n_d), np.nan, dtype=np.float64)
    ci = np.fromiter((c_to_i[c] for c in agg["depmap_id"].to_list()), dtype=np.int32, count=agg.height)
    dj = np.fromiter((d_to_j[d] for d in agg["drug_id"].to_list()), dtype=np.int32, count=agg.height)
    Y[ci, dj] = agg["y"].to_numpy().astype(np.float64)

    # Slice CCLE inactivation matrix to matched cell lines & human spine genes with >= 3 inactivations
    ccle_rows = np.array([ccle_uid_to_row[c] for c in cells], dtype=np.int32)
    X_full = ccle_inact[ccle_rows, :]  # (n_c, n_ccle_genes), float64 0/1
    inact_counts = X_full.sum(axis=0)
    keep_b = [i for i, g in enumerate(ccle_genes) if inact_counts[i] >= 3 and g in h_og_map]
    biomarkers = [ccle_genes[i] for i in keep_b]
    X = X_full[:, keep_b].astype(np.float64)  # (n_c, n_b)
    n_b = len(biomarkers)

    # Vectorized exact Welch t-test across ALL (biomarker, drug) combinations via BLAS
    M = np.isfinite(Y).astype(np.float64)
    Y0 = np.where(np.isfinite(Y), Y, 0.0)
    Y0_sq = Y0 * Y0

    n1 = X.T @ M
    n0 = (1.0 - X).T @ M
    s1 = X.T @ Y0
    s1_sq = X.T @ Y0_sq
    s0 = (1.0 - X).T @ Y0
    s0_sq = (1.0 - X).T @ Y0_sq

    # Extract eligible (biomarker, drug, target_gene) rows without outcome-based filtering
    out_rows: list[tuple[Any, ...]] = []
    b_is_driver = [b in driver_genes for b in biomarkers]
    b_cnt_ok_driver = (inact_counts[keep_b] >= 10).tolist()

    for j, did in enumerate(drugs):
        targets = drug_targets[did]
        n_tgt = len(targets)
        dname = drug_names.get(did)
        for tgt in targets:
            for bi in range(n_b):
                bm = biomarkers[bi]
                if bm == tgt:
                    continue
                ga, gb = (bm, tgt) if bm < tgt else (tgt, bm)
                in_elig = (ga, gb) in eligible_pair_set
                is_drv = include_driver_genomewide and n_tgt <= 5 and b_is_driver[bi] and b_cnt_ok_driver[bi]
                if not in_elig and not is_drv:
                    continue
                c1 = int(round(n1[bi, j]))
                c0 = int(round(n0[bi, j]))
                min_req = 3 if in_elig else 5
                if c1 < min_req or c0 < 20:
                    continue

                m1 = s1[bi, j] / c1
                m0 = s0[bi, j] / c0
                v1 = max((s1_sq[bi, j] - c1 * m1 * m1) / (c1 - 1), 0.0)
                v0 = max((s0_sq[bi, j] - c0 * m0 * m0) / (c0 - 1), 0.0)
                se2 = (v1 / c1) + (v0 / c0)
                if se2 <= 1.0e-18:
                    continue
                delta = m1 - m0
                t_val = delta / math.sqrt(se2)
                # Welch-Satterthwaite degrees of freedom
                num_df = se2 * se2
                den_df = ((v1 / c1) ** 2) / (c1 - 1) + ((v0 / c0) ** 2) / (c0 - 1)
                df_w = num_df / den_df if den_df > 1.0e-30 else float(c1 + c0 - 2)
                pval = float(2.0 * stats.t.sf(abs(t_val), max(df_w, 1.0)))

                pooled_var = ((c1 - 1) * v1 + (c0 - 1) * v0) / max(c1 + c0 - 2, 1)
                cohen_d = delta / math.sqrt(pooled_var) if pooled_var > 1.0e-18 else 0.0

                oga, spa = h_og_map[ga]
                ogb, spb = h_og_map[gb]
                ps = spa if spa == spb else "cross"
                out_rows.append((
                    source,
                    ga,
                    gb,
                    bm,
                    tgt,
                    oga,
                    ogb,
                    ps,
                    did,
                    dname,
                    n_tgt,
                    c1,
                    c0,
                    float(m1),
                    float(m0),
                    float(delta),
                    float(t_val),
                    float(cohen_d),
                    float(-cohen_d),  # sl_effect: positive = biomarker loss increases drug sensitivity
                    pval,
                    None,  # q_fdr filled below
                    None,  # clinical_evidence
                ))

    schema = {
        "source": pl.String,
        "gene_a": pl.String,
        "gene_b": pl.String,
        "biomarker_gene": pl.String,
        "target_gene": pl.String,
        "og_a": pl.String,
        "og_b": pl.String,
        "pair_split": pl.String,
        "drug_id": pl.String,
        "drug_name": pl.String,
        "n_drug_targets": pl.Int32,
        "n_inact": pl.Int32,
        "n_intact": pl.Int32,
        "mean_inact": pl.Float32,
        "mean_intact": pl.Float32,
        "delta_response": pl.Float32,
        "welch_t": pl.Float32,
        "cohens_d": pl.Float32,
        "sl_effect": pl.Float32,
        "p_value": pl.Float64,
        "q_fdr": pl.Float64,
        "clinical_evidence": pl.String,
    }
    res_df = pl.DataFrame(out_rows, schema=schema, orient="row")
    if res_df.height > 0:
        q = _bh_fdr(res_df["p_value"].to_numpy())
        res_df = res_df.with_columns(pl.Series("q_fdr", q, dtype=pl.Float64))

    st = {
        "source": source,
        "rows": res_df.height,
        "n_drugs_scored": len(drugs),
        "n_cells_matched": n_c,
        "n_biomarkers": n_b,
        "n_sig_fdr10": int((res_df["q_fdr"] < 0.10).sum()) if res_df.height > 0 else 0,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return res_df, st


def _build_drugcomb_rows(h_og_map: dict[str, tuple[str, str]]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Aggregate DrugComb drug-pair synergy (Bliss/ZIP/S-mean) across all held-out blocks."""
    t0 = time.time()
    dc = pl.read_parquet(
        DATA_DIR / "outcomes" / "drugcomb" / "table.parquet",
        columns=["study", "cell_line", "gene_a", "gene_b", "zip", "bliss", "s_mean", "n_targets_a", "n_targets_b"],
    )
    h_set = set(h_og_map.keys())
    dc = (
        dc.filter(
            pl.col("gene_a").is_in(h_set)
            & pl.col("gene_b").is_in(h_set)
            & (pl.col("gene_a") != pl.col("gene_b"))
            & pl.col("bliss").is_finite()
        )
        .with_columns([
            pl.min_horizontal("gene_a", "gene_b").alias("ga"),
            pl.max_horizontal("gene_a", "gene_b").alias("gb"),
        ])
        .group_by(["ga", "gb"])
        .agg([
            pl.len().cast(pl.Int32).alias("n_blocks"),
            pl.col("cell_line").n_unique().cast(pl.Int32).alias("n_cells"),
            pl.col("bliss").mean().alias("bliss_mean"),
            pl.col("bliss").std(ddof=1).alias("bliss_sd"),
            pl.col("zip").filter(pl.col("zip").is_finite()).mean().alias("zip_mean"),
            pl.col("s_mean").filter(pl.col("s_mean").is_finite()).mean().alias("s_mean"),
            pl.max_horizontal(pl.col("n_targets_a").min(), pl.col("n_targets_b").min()).cast(pl.Int32).alias("min_ntgt"),
        ])
    )

    out_rows: list[tuple[Any, ...]] = []
    for r in dc.iter_rows(named=True):
        ga, gb = r["ga"], r["gb"]
        oga, spa = h_og_map[ga]
        ogb, spb = h_og_map[gb]
        ps = spa if spa == spb else "cross"
        nb = int(r["n_blocks"])
        bm = float(r["bliss_mean"])
        bsd = float(r["bliss_sd"]) if r["bliss_sd"] is not None and math.isfinite(r["bliss_sd"]) else float("nan")
        if nb >= 3 and math.isfinite(bsd) and bsd > 1.0e-9:
            t_val = bm / (bsd / math.sqrt(nb))
            cd = bm / bsd
            pval = float(2.0 * stats.t.sf(abs(t_val), nb - 1))
        else:
            t_val = None
            cd = None
            pval = None
        zm = float(r["zip_mean"]) if r["zip_mean"] is not None and math.isfinite(r["zip_mean"]) else None
        sm = float(r["s_mean"]) if r["s_mean"] is not None and math.isfinite(r["s_mean"]) else None
        out_rows.append((
            "drugcomb",
            ga,
            gb,
            None,
            None,
            oga,
            ogb,
            ps,
            None,
            None,
            r["min_ntgt"],
            nb,
            int(r["n_cells"]),
            bm,
            zm,
            sm,
            t_val,
            cd,
            cd,  # sl_effect: positive = synergistic Bliss score
            pval,
            None,
            None,
        ))

    schema = {
        "source": pl.String,
        "gene_a": pl.String,
        "gene_b": pl.String,
        "biomarker_gene": pl.String,
        "target_gene": pl.String,
        "og_a": pl.String,
        "og_b": pl.String,
        "pair_split": pl.String,
        "drug_id": pl.String,
        "drug_name": pl.String,
        "n_drug_targets": pl.Int32,
        "n_inact": pl.Int32,
        "n_intact": pl.Int32,
        "mean_inact": pl.Float32,
        "mean_intact": pl.Float32,
        "delta_response": pl.Float32,
        "welch_t": pl.Float32,
        "cohens_d": pl.Float32,
        "sl_effect": pl.Float32,
        "p_value": pl.Float64,
        "q_fdr": pl.Float64,
        "clinical_evidence": pl.String,
    }
    res_df = pl.DataFrame(out_rows, schema=schema, orient="row")
    if res_df.height > 0:
        p_arr = np.array([x if x is not None else np.nan for x in res_df["p_value"].to_list()], dtype=np.float64)
        q = _bh_fdr(p_arr)
        res_df = res_df.with_columns(pl.Series("q_fdr", q, dtype=pl.Float64).fill_nan(None))
    return res_df, {"source": "drugcomb", "rows": res_df.height, "elapsed_s": round(time.time() - t0, 2)}


def _build_curated_clinical_rows(h_og_map: dict[str, tuple[str, str]]) -> pl.DataFrame:
    """Build strictly mapped canonical HGNC rows for `source='curated_clinical_sl'`."""
    out_rows: list[tuple[Any, ...]] = []
    seen: set[tuple[str, str]] = set()
    for bm, tgt, ev, note in CURATED_CLINICAL_SL:
        if bm not in h_og_map or tgt not in h_og_map:
            raise ValueError(f"Curated clinical SL symbol not in human spine: ({bm}, {tgt})")
        ga, gb = (bm, tgt) if bm < tgt else (tgt, bm)
        if (bm, tgt) in seen:
            continue
        seen.add((bm, tgt))
        oga, spa = h_og_map[ga]
        ogb, spb = h_og_map[gb]
        ps = spa if spa == spb else "cross"
        out_rows.append((
            "curated_clinical_sl",
            ga,
            gb,
            bm,
            tgt,
            oga,
            ogb,
            ps,
            None,
            note,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            ev,
        ))
    schema = {
        "source": pl.String,
        "gene_a": pl.String,
        "gene_b": pl.String,
        "biomarker_gene": pl.String,
        "target_gene": pl.String,
        "og_a": pl.String,
        "og_b": pl.String,
        "pair_split": pl.String,
        "drug_id": pl.String,
        "drug_name": pl.String,
        "n_drug_targets": pl.Int32,
        "n_inact": pl.Int32,
        "n_intact": pl.Int32,
        "mean_inact": pl.Float32,
        "mean_intact": pl.Float32,
        "delta_response": pl.Float32,
        "welch_t": pl.Float32,
        "cohens_d": pl.Float32,
        "sl_effect": pl.Float32,
        "p_value": pl.Float64,
        "q_fdr": pl.Float64,
        "clinical_evidence": pl.String,
    }
    return pl.DataFrame(out_rows, schema=schema, orient="row")


def build_clinical_holdout_drugs(
    h_og_map: dict[str, tuple[str, str]],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build `clinical_holdout_drugs.parquet` from GDSC1, GDSC2, PRISM, DrugComb, and curated clinical SL."""
    # Load CCLE/DepMap somatic inactivation matrix
    ccle_dir = DATA_DIR / "evo" / "ccle_depmap"
    ccle_u = pl.read_parquet(ccle_dir / "units.parquet")
    ccle_g = pl.read_parquet(ccle_dir / "genes.parquet")
    ccle_uid_to_row = {u: i for i, u in enumerate(ccle_u["unit"].to_list())}
    ccle_genes = ccle_g["gene"].to_list()
    ccle_inact = (sp.load_npz(ccle_dir / "inact.npz") > 0).toarray().astype(np.float64)

    # Drug-target & drug-name map from data/outcomes/drug_targets/table.parquet (primary or tier <= 2)
    dt_raw = pl.read_parquet(
        DATA_DIR / "outcomes" / "drug_targets" / "table.parquet",
        columns=["drug_id", "drug_name", "gene_a", "primary", "tier"],
    )
    dt_name_map: dict[str, str] = {}
    for did, dname in dt_raw.select(["drug_id", "drug_name"]).drop_nulls().unique(subset=["drug_id"]).iter_rows():
        dt_name_map[str(did)] = str(dname)

    dt = (
        dt_raw.filter(pl.col("gene_a").is_not_null() & (pl.col("primary") | (pl.col("tier") <= 2)))
        .unique(subset=["drug_id", "gene_a"])
    )
    dt_map: dict[str, list[str]] = {}
    for did, g in dt.select(["drug_id", "gene_a"]).iter_rows():
        dt_map.setdefault(str(did), []).append(str(g))

    # Eligible human pair set: all human pair_universe pairs + all curated clinical SL pairs
    pu_h = (
        pl.scan_parquet(CORPUS_DIR / "pair_universe.parquet")
        .filter(pl.col("species") == "human")
        .select(["gene_a", "gene_b"])
        .collect()
    )
    eligible_pairs: set[tuple[str, str]] = set(zip(pu_h["gene_a"].to_list(), pu_h["gene_b"].to_list()))
    for a, b, _, _ in CURATED_CLINICAL_SL:
        eligible_pairs.add((a, b) if a < b else (b, a))

    # Cancer-gene biomarker set (505 MSK-IMPACT genes) for outcome-blind GDSC1/2 coverage
    driver_genes = set(pl.read_parquet(DATA_DIR / "evo" / "msk_impact" / "genes.parquet")["gene"].to_list())

    gdsc1_df, s_g1 = _score_single_drug_screen(
        "gdsc1", "ln_ic50", ccle_uid_to_row, ccle_genes, ccle_inact, dt_map, dt_name_map, h_og_map,
        eligible_pairs, driver_genes, max_targets=10, include_driver_genomewide=True,
    )
    print(f"[clinical_holdout] gdsc1: {s_g1}", flush=True)

    gdsc2_df, s_g2 = _score_single_drug_screen(
        "gdsc2", "ln_ic50", ccle_uid_to_row, ccle_genes, ccle_inact, dt_map, dt_name_map, h_og_map,
        eligible_pairs, driver_genes, max_targets=10, include_driver_genomewide=True,
    )
    print(f"[clinical_holdout] gdsc2: {s_g2}", flush=True)

    prism_df, s_pr = _score_single_drug_screen(
        "prism_primary_19q4", "lfc", ccle_uid_to_row, ccle_genes, ccle_inact, dt_map, dt_name_map, h_og_map,
        eligible_pairs, driver_genes, max_targets=10, include_driver_genomewide=False,
    )
    print(f"[clinical_holdout] prism_primary_19q4: {s_pr}", flush=True)

    dc_df, s_dc = _build_drugcomb_rows(h_og_map)
    print(f"[clinical_holdout] drugcomb: {s_dc}", flush=True)

    cur_df = _build_curated_clinical_rows(h_og_map)
    print(f"[clinical_holdout] curated_clinical_sl: rows={cur_df.height}", flush=True)

    full = pl.concat([gdsc1_df, gdsc2_df, prism_df, dc_df, cur_df], how="vertical")
    # Ensure zero NaNs leak into Parquet (only true Arrow NULLs)
    for col in ("mean_inact", "mean_intact", "delta_response", "welch_t", "cohens_d", "sl_effect", "p_value", "q_fdr"):
        full = full.with_columns(pl.col(col).fill_nan(None))

    out_path = CORPUS_DIR / "clinical_holdout_drugs.parquet"
    full.write_parquet(out_path)
    return full, {
        "gdsc1": s_g1,
        "gdsc2": s_g2,
        "prism_primary_19q4": s_pr,
        "drugcomb": s_dc,
        "curated_clinical_sl": {"rows": cur_df.height},
        "total_rows": full.height,
    }


def build_clinical_holdouts(n_workers: int | None = None) -> dict[str, Any]:
    """Build both strictly held-out clinical validation tables in `data/corpus/`."""
    t_start = time.time()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    workers = n_workers if n_workers is not None else min(os.cpu_count() or 8, 24)

    h_genes_df = pl.read_parquet(CORPUS_DIR / "genes.parquet").filter(pl.col("species") == "human")
    h_og_df = pl.read_parquet(CORPUS_DIR / "orthogroups.parquet").filter(pl.col("species") == "human")
    h_og_map = {
        g: (og, sp)
        for g, og, sp in h_og_df.select(["gene_id", "og_id", "split"]).iter_rows()
    }

    _, somatic_stats = build_clinical_holdout_somatic(h_genes_df, h_og_map, n_workers=workers)
    _, drug_stats = build_clinical_holdout_drugs(h_og_map)

    elapsed = round(time.time() - t_start, 2)
    print(f"[clinical_holdout] Done in {elapsed}s", flush=True)
    return {"elapsed_s": elapsed, "somatic": somatic_stats, "drugs": drug_stats}


if __name__ == "__main__":
    build_clinical_holdouts()
