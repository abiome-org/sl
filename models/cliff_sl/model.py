"""CliffSL: Zero-shot asymmetric viability-cliff and capacity-margin model for synthetic lethality.

Operates with zero SL training labels and zero literature/GO ontologies. Separates parallel backup
redundancy (synthetic lethality) from series/same-complex masking (buffering) via the asymmetric
cliff slope d(Dep_B) / d(X0_A) across natural baseline cell states, 2-hop pathway cliff propagation,
target-context capacity demand, microbial evolutionary/stress dynamics, and ortholog projection.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from sl.data import DATA_DIR, load_families, load_orthologs


def _norm_cols(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    fin = np.isfinite(X)
    cnt = fin.sum(axis=0)
    Xf = np.where(fin, X, 0.0)
    mu = Xf.sum(axis=0, keepdims=True) / np.maximum(cnt[None, :], 1)
    Xc = np.where(fin, Xf - mu, 0.0)
    return np.divide(Xc, np.maximum(np.linalg.norm(Xc, axis=0, keepdims=True), 1e-8), dtype=np.float32)


def _std_cols(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    fin = np.isfinite(X)
    cnt = fin.sum(axis=0)
    Xf = np.where(fin, X, 0.0)
    mu = Xf.sum(axis=0, keepdims=True) / np.maximum(cnt[None, :], 1)
    Xc = np.where(fin, Xf - mu, 0.0)
    sd = np.sqrt(np.divide((Xc**2).sum(axis=0, keepdims=True), np.maximum(cnt[None, :], 1)))
    return np.divide(Xc, np.maximum(sd, 1e-6), dtype=np.float32)


def _lineage_resid(X: np.ndarray, lineages: list[str]) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    fin = np.isfinite(X)
    out = np.full_like(X, np.nan)
    lin_arr = np.array([str(lin or "UNK") for lin in lineages])
    for lin in np.unique(lin_arr):
        m = lin_arr == lin
        sub, fsub = X[m], fin[m]
        cnt = fsub.sum(axis=0)
        mu = np.divide(np.where(fsub, sub, 0.0).sum(axis=0), np.maximum(cnt, 1))
        out[m] = np.where(fsub, sub - mu[None, :], np.nan)
    return out


def _pc_whiten_cols(X: np.ndarray, n_drop: int = 10) -> np.ndarray:
    """Project out top n_drop cell-line global PCs (lineage/growth confounders) before normalizing."""
    Xn = _norm_cols(X)
    gram = Xn @ Xn.T
    _, evecs = np.linalg.eigh(gram)
    u = evecs[:, -n_drop:]
    return _norm_cols(Xn - u @ (u.T @ Xn))


def _align_two(
    achs_a: list[str],
    Ma: np.ndarray,
    achs_b: list[str],
    Mb: np.ndarray,
    id2lin: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    i_a = {a: i for i, a in enumerate(achs_a)}
    i_b = {a: i for i, a in enumerate(achs_b)}
    shared = [a for a in achs_a if a in i_b]
    ra = np.array([i_a[a] for a in shared], dtype=np.int64)
    rb = np.array([i_b[a] for a in shared], dtype=np.int64)
    lins = [id2lin.get(a, "UNK") for a in shared]
    return Ma[ra], Mb[rb], lins, shared


def _pair_max_dot(
    A_g_by_c: np.ndarray,
    B_g_by_c: np.ndarray,
    g2a: dict[str, int],
    g2b: dict[str, int],
    ga: list[str],
    gb: list[str],
) -> np.ndarray:
    """Symmetrize directed cliff (A->B vs B->A) by max so single-sided natural variance is preserved."""
    n = len(ga)
    s1 = np.full(n, np.nan, dtype=np.float32)
    s2 = np.full(n, np.nan, dtype=np.float32)
    ia1 = np.array([g2a.get(g, -1) for g in ga], dtype=np.int64)
    ib1 = np.array([g2b.get(g, -1) for g in gb], dtype=np.int64)
    ok1 = (ia1 >= 0) & (ib1 >= 0)
    if ok1.any():
        idx = np.flatnonzero(ok1)
        for s in range(0, len(idx), 50_000):
            sl = idx[s : s + 50_000]
            s1[sl] = np.einsum("ij,ij->i", A_g_by_c[ia1[sl]], B_g_by_c[ib1[sl]])
    ia2 = np.array([g2a.get(g, -1) for g in gb], dtype=np.int64)
    ib2 = np.array([g2b.get(g, -1) for g in ga], dtype=np.int64)
    ok2 = (ia2 >= 0) & (ib2 >= 0)
    if ok2.any():
        idx = np.flatnonzero(ok2)
        for s in range(0, len(idx), 50_000):
            sl = idx[s : s + 50_000]
            s2[sl] = np.einsum("ij,ij->i", A_g_by_c[ia2[sl]], B_g_by_c[ib2[sl]])
    both = np.isfinite(s1) & np.isfinite(s2)
    return np.where(both, np.maximum(s1, s2), np.where(np.isfinite(s1), s1, s2))


def _pair_sym_dot(M_g_by_d: np.ndarray, g2i: dict[str, int], ga: list[str], gb: list[str]) -> np.ndarray:
    n = len(ga)
    ia = np.array([g2i.get(g, -1) for g in ga], dtype=np.int64)
    ib = np.array([g2i.get(g, -1) for g in gb], dtype=np.int64)
    ok = (ia >= 0) & (ib >= 0)
    out = np.full(n, np.nan, dtype=np.float32)
    if ok.any():
        idx = np.flatnonzero(ok)
        for s in range(0, len(idx), 50_000):
            sl = idx[s : s + 50_000]
            out[sl] = np.einsum("ij,ij->i", M_g_by_d[ia[sl]], M_g_by_d[ib[sl]])
    return out


def _zscore(x: np.ndarray) -> np.ndarray:
    f = np.isfinite(x)
    if f.sum() < 2:
        return np.zeros_like(x, dtype=np.float32)
    sd = float(np.std(x[f]))
    if sd < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.where(f, np.clip((x - np.median(x[f])) / sd, -5.0, 5.0), 0.0).astype(np.float32)


def _weighted_zmean(items: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Precision-weighted mean of robust z-scores, ignoring missing entries per row."""
    n = len(items[0][0]) if items else 0
    num = np.zeros(n, dtype=np.float32)
    den = np.zeros(n, dtype=np.float32)
    for arr, w in items:
        f = np.isfinite(arr)
        if f.sum() < 2:
            continue
        sd = float(np.std(arr[f]))
        if sd < 1e-8:
            continue
        mu = float(np.median(arr[f]))
        zv = np.where(f, np.clip((arr - mu) / sd, -5.0, 5.0), 0.0).astype(np.float32)
        wf = np.where(f, float(w), 0.0).astype(np.float32)
        num += zv * wf
        den += wf
    return np.where(den > 0, num / np.maximum(den, 1e-8), np.nan).astype(np.float32)


class _HumanCliffOperator:
    """Multi-omic human cliff-slope, 2-hop pathway cliff, and target-context capacity operator."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        omics_dir = data_dir / "omics_human"

        dm_obs = pl.read_parquet(data_dir / "outcomes/depmap_26q1/obs.parquet")
        dm_var = pl.read_parquet(data_dir / "outcomes/depmap_26q1/var.parquet")
        self.dm_achs = dm_obs["ModelID"].to_list()
        self.dm_genes = dm_var["gene"].to_list()
        self.dm_g2i = {g: i for i, g in enumerate(self.dm_genes)}
        self.X_dm = np.load(data_dir / "outcomes/depmap_26q1/X.npy").astype(np.float32)
        self.id2lin = dict(zip(self.dm_achs, dm_obs["OncotreeLineage"].to_list()))

        # Strict DepMap-only context lookup prevents external alias collisions during context matching.
        self.ctx2ach: dict[str, str] = {}
        for mid, stripped, cname in dm_obs.select("ModelID", "StrippedCellLineName", "CellLineName").iter_rows():
            for k in filter(
                None,
                [
                    str(mid).upper(),
                    str(stripped or "").upper(),
                    re.sub(r"[^A-Z0-9]", "", str(cname or "").upper()),
                ],
            ):
                self.ctx2ach[k] = str(mid)

        x0 = np.load(data_dir / "x0_human.npz", allow_pickle=True)
        self.x0_achs = [str(s) for s in x0["ids"]]
        self.e_genes = [str(s) for s in x0["expression_genes"]]
        self.c_genes = [str(s) for s in x0["copy_number_genes"]]
        self.e_g2i = {g: i for i, g in enumerate(self.e_genes)}
        self.c_g2i = {g: i for i, g in enumerate(self.c_genes)}
        self.E_raw = x0["expression_values"].astype(np.float32)
        self.C_raw = x0["copy_number_values"].astype(np.float32)
        self.E_raw_z = _std_cols(self.E_raw)

        # DepMap 26q1 aligned to x0_human (1,177 cell lines)
        E_26, D_26, lin_26, sh_26 = _align_two(self.x0_achs, self.E_raw, self.dm_achs, self.X_dm, self.id2lin)
        C_26, _, _, _ = _align_two(self.x0_achs, self.C_raw, self.dm_achs, self.X_dm, self.id2lin)
        self.sh_26 = sh_26
        self.E26_lin = _norm_cols(_lineage_resid(E_26, lin_26))
        self.C26_lin = _norm_cols(_lineage_resid(C_26, lin_26))
        self.D26_lin = _norm_cols(_lineage_resid(D_26, lin_26))
        self.E26_pc = _pc_whiten_cols(E_26, 10)
        self.C26_pc = _pc_whiten_cols(C_26, 10)
        self.D26_pc = _pc_whiten_cols(D_26, 10)
        self.D26_rel_z = _std_cols(D_26)

        # DepMap 24q4 nonlinear dependency probability (1,178 cell lines)
        obs24 = pl.read_parquet(data_dir / "outcomes/depmap_24q4/obs.parquet")
        var24 = pl.read_parquet(data_dir / "outcomes/depmap_24q4/var.parquet")
        self.g24 = {g: i for i, g in enumerate(var24["gene"].to_list())}
        X24p = -np.load(data_dir / "outcomes/depmap_24q4/layer_dependency.npy").astype(np.float32)
        E24, D24, lin24, _ = _align_two(self.x0_achs, self.E_raw, obs24["ModelID"].to_list(), X24p, self.id2lin)
        self.E24_lin = _norm_cols(_lineage_resid(E24, lin24))
        self.D24_lin = _norm_cols(_lineage_resid(D24, lin24))

        # DEMETER2 RNAi (554 aligned lines, non-CRISPR perturbation modality)
        obsd = pl.read_parquet(data_dir / "outcomes/demeter2/obs.parquet")
        vard = pl.read_parquet(data_dir / "outcomes/demeter2/var.parquet")
        self.gdem = {g: i for i, g in enumerate(vard["gene"].to_list())}
        Xd = np.load(data_dir / "outcomes/demeter2/X.npy").astype(np.float32)
        Ed, Dd, lind, _ = _align_two(self.x0_achs, self.E_raw, obsd["ModelID"].to_list(), Xd, self.id2lin)
        Cd, _, _, _ = _align_two(self.x0_achs, self.C_raw, obsd["ModelID"].to_list(), Xd, self.id2lin)
        self.Edem_lin = _norm_cols(_lineage_resid(Ed, lind))
        self.Cdem_lin = _norm_cols(_lineage_resid(Cd, lind))
        self.Ddem_lin = _norm_cols(_lineage_resid(Dd, lind))
        self.n_dem = Ed.shape[0]

        # ProjectScore Sanger CRISPR (315 aligned lines, independent CRISPR library)
        obsp = pl.read_parquet(data_dir / "outcomes/projectscore/obs.parquet")
        varp = pl.read_parquet(data_dir / "outcomes/projectscore/var.parquet")
        self.gps = {g: i for i, g in enumerate(varp["gene"].to_list())}
        Xp = np.load(data_dir / "outcomes/projectscore/X.npy").astype(np.float32)
        Ep, Dp, linp, _ = _align_two(self.x0_achs, self.E_raw, obsp["ModelID"].to_list(), Xp, self.id2lin)
        Cp, _, _, _ = _align_two(self.x0_achs, self.C_raw, obsp["ModelID"].to_list(), Xp, self.id2lin)
        self.Eps_lin = _norm_cols(_lineage_resid(Ep, linp))
        self.Cps_lin = _norm_cols(_lineage_resid(Cp, linp))
        self.Dps_lin = _norm_cols(_lineage_resid(Dp, linp))
        self.n_ps = Ep.shape[0]

        # CCLE somatic inactivation cliff (1,192 aligned lines)
        ccle_u = pl.read_parquet(data_dir / "evo/ccle_depmap/units.parquet")
        ccle_g = pl.read_parquet(data_dir / "evo/ccle_depmap/genes.parquet")
        ccle_in = sp.load_npz(data_dir / "evo/ccle_depmap/inact.npz").tocsc()
        dm_id2r = {m: i for i, m in enumerate(self.dm_achs)}
        c_id2r = {m: i for i, m in enumerate(ccle_u["unit"].to_list())}
        sh_c = [m for m in self.dm_achs if m in c_id2r]
        self.X_al_c = self.X_dm[np.array([dm_id2r[m] for m in sh_c])]
        self.M_in_c = ccle_in[np.array([c_id2r[m] for m in sh_c])].tocsc()
        self.M_in_c.data = (self.M_in_c.data > 0).astype(np.float32)
        self.ccle_g2i = {g: i for i, g in enumerate(ccle_g["gene"].to_list())}

        # Optional deep human omics (ProCan proteomics, CCLE metabolomics, CCLE RPPA phosphoproteomics)
        self.has_procan = False
        self.has_metab = False
        self.has_rppa = False
        self._load_optional_omics(omics_dir)

        # Common gene grid for 2-hop pathway cliff propagation & cell-line module demand
        self.common_g = sorted(set(self.e_genes) & set(self.dm_genes) & set(self.c_genes))
        self.cg2i = {g: i for i, g in enumerate(self.common_g)}
        e_cidx = np.array([self.e_g2i[g] for g in self.common_g], dtype=np.int64)
        c_cidx = np.array([self.c_g2i[g] for g in self.common_g], dtype=np.int64)
        d_cidx = np.array([self.dm_g2i[g] for g in self.common_g], dtype=np.int64)
        self.D_pc_c = self.D26_pc[:, d_cidx]
        self.E_lin_c = self.E26_lin[:, e_cidx]
        self.C_pc_c = self.C26_pc[:, c_cidx]
        self.D_rel_c = self.D26_rel_z[:, d_cidx]

        self.x0_a2r = {a: i for i, a in enumerate(self.x0_achs)}
        self.sh26_a2r = {a: i for i, a in enumerate(self.sh_26)}

        # Paralog families for 3rd-paralog backup buffer depletion in target cell line c
        fam_df = load_families().filter(pl.col("species") == "human")
        self.fam2g: dict[str, list[str]] = {}
        self.g2fam: dict[str, str] = {}
        for g, fam in fam_df.select("gene", "family").iter_rows():
            if fam:
                self.fam2g.setdefault(fam, []).append(g)
                self.g2fam[g] = fam

    def _load_optional_omics(self, omics_dir: Path) -> None:
        if not omics_dir.exists():
            return
        sidm2ach: dict[str, str] = {}
        ccle2ach: dict[str, str] = {}
        name2ach: dict[str, str] = dict(self.ctx2ach)
        cmp_path = omics_dir / "CMP_model_list.csv"
        if cmp_path.exists():
            cmp = pl.read_csv(cmp_path, ignore_errors=True)
            for sidm, broad, ccle, mname in cmp.select("model_id", "BROAD_ID", "CCLE_ID", "model_name").iter_rows():
                if broad and str(broad).startswith("ACH-"):
                    if sidm:
                        sidm2ach[str(sidm)] = str(broad)
                    if ccle:
                        ccle2ach[str(ccle).upper()] = str(broad)
                    if mname:
                        name2ach.setdefault(re.sub(r"[^A-Z0-9]", "", str(mname).upper()), str(broad))

        met_path = omics_dir / "CCLE_metabolomics.csv"
        if met_path.exists():
            met_df = pl.read_csv(met_path, ignore_errors=True).filter(pl.col("DepMap_ID").is_not_null())
            for cid, ach in met_df.select("CCLE_ID", "DepMap_ID").iter_rows():
                if cid and ach:
                    ccle2ach[str(cid).upper()] = str(ach)
            met_achs = met_df["DepMap_ID"].to_list()
            met_cols = [c for c in met_df.columns if c not in ("CCLE_ID", "DepMap_ID")]
            M_met = met_df.select(met_cols).to_numpy().astype(np.float32)
            self.met_a2r = {a: i for i, a in enumerate(met_achs)}
            self.M_met_z = _std_cols(M_met)
            Met_al, Dmet_al, linm, _ = _align_two(met_achs, M_met, self.dm_achs, self.X_dm, self.id2lin)
            self.W_met = (
                _norm_cols(_lineage_resid(Dmet_al, linm)).T @ _norm_cols(_lineage_resid(Met_al, linm))
            ).astype(np.float32)
            self.has_metab = True

        rppa_path = omics_dir / "CCLE_RPPA.csv"
        if rppa_path.exists():
            rpp_df = pl.read_csv(rppa_path, ignore_errors=True)
            r_achs, r_rows = [], []
            for row in rpp_df.iter_rows():
                cid = str(row[0]).strip().upper()
                ach = ccle2ach.get(cid) or name2ach.get(re.sub(r"[^A-Z0-9]", "", cid.split("_")[0]))
                if ach:
                    r_achs.append(ach)
                    r_rows.append([float(v) if v is not None else float("nan") for v in row[1:]])
            if r_achs:
                M_rpp = np.array(r_rows, dtype=np.float32)
                self.rpp_a2r = {a: i for i, a in enumerate(r_achs)}
                self.M_rpp_z = _std_cols(M_rpp)
                Rpp_al, Drpp_al, linr, _ = _align_two(r_achs, M_rpp, self.dm_achs, self.X_dm, self.id2lin)
                self.W_rpp = (
                    _norm_cols(_lineage_resid(Drpp_al, linr)).T @ _norm_cols(_lineage_resid(Rpp_al, linr))
                ).astype(np.float32)
                self.has_rppa = True

        pro_path = omics_dir / "ProCan_protein_8498.txt"
        if pro_path.exists():
            up2gene: dict[str, str] = {}
            idm = pl.read_parquet(self.data_dir / "features/id_map.parquet").filter(pl.col("species") == "human")
            for g, term in idm.select("gene_id", "term").iter_rows():
                if term.startswith(("uniprot_entry:", "uniprot:")):
                    up2gene[term.split(":", 1)[1].upper()] = g
            with pro_path.open("rt") as fh:
                hdr = fh.readline().rstrip("\n").split("\t")
                p_genes, keep_c, seen = [], [], set()
                for idx, col in enumerate(hdr[1:], 1):
                    pts = col.split(";")
                    g = up2gene.get(pts[1].strip().upper() if len(pts) > 1 else "") or up2gene.get(
                        pts[0].strip().upper()
                    )
                    if g and g not in seen:
                        seen.add(g)
                        p_genes.append(g)
                        keep_c.append(idx)
                ach_rows: dict[str, list[np.ndarray]] = {}
                for line in fh:
                    pts = line.rstrip("\n").split("\t")
                    p0 = pts[0].split(";")
                    cname = p0[1] if len(p0) > 1 else ""
                    ach = sidm2ach.get(p0[0].strip()) or name2ach.get(re.sub(r"[^A-Z0-9]", "", cname.upper()))
                    if not ach:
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
                self.pro_g2i = {g: i for i, g in enumerate(p_genes)}
                Pal, Dpal, linp, _ = _align_two(p_achs, M_pro, self.dm_achs, self.X_dm, self.id2lin)
                self.P_lin = _norm_cols(_lineage_resid(Pal, linp))
                self.Dp_lin = _norm_cols(_lineage_resid(Dpal, linp))
                self.n_pro = Pal.shape[0]
                self.has_procan = True

    def score_pairs_cliff(self, ga: list[str], gb: list[str]) -> tuple[np.ndarray, dict[str, object]]:
        """Precision-weighted (sqrt(N)) multi-omic 1-hop + 2-hop human physical cliff score."""
        e_lin = _pair_max_dot(self.E26_lin.T, self.D26_lin.T, self.e_g2i, self.dm_g2i, ga, gb)
        e_pc = _pair_max_dot(self.E26_pc.T, self.D26_pc.T, self.e_g2i, self.dm_g2i, ga, gb)
        c_lin = _pair_max_dot(self.C26_lin.T, self.D26_lin.T, self.c_g2i, self.dm_g2i, ga, gb)
        c_pc = _pair_max_dot(self.C26_pc.T, self.D26_pc.T, self.c_g2i, self.dm_g2i, ga, gb)
        p24 = _pair_max_dot(self.E24_lin.T, self.D24_lin.T, self.e_g2i, self.g24, ga, gb)
        d_e = _pair_max_dot(self.Edem_lin.T, self.Ddem_lin.T, self.e_g2i, self.gdem, ga, gb)
        d_c = _pair_max_dot(self.Cdem_lin.T, self.Ddem_lin.T, self.c_g2i, self.gdem, ga, gb)
        ps_e = _pair_max_dot(self.Eps_lin.T, self.Dps_lin.T, self.e_g2i, self.gps, ga, gb)
        ps_c = _pair_max_dot(self.Cps_lin.T, self.Dps_lin.T, self.c_g2i, self.gps, ga, gb)

        # 2-hop pathway cliff propagation: Series_mod(A) @ Cliff -> B (strictly excluding self)
        q_genes = sorted((set(ga) | set(gb)) & set(self.cg2i))
        qg2i = {g: i for i, g in enumerate(q_genes)}
        q_cidx = np.array([self.cg2i[g] for g in q_genes], dtype=np.int64)
        sim_q = (self.D_pc_c[:, q_cidx].T @ self.D_pc_c).astype(np.float32)
        n_c = len(self.sh_26)
        E_mod = np.zeros((len(q_genes), n_c), dtype=np.float32)
        C_mod = np.zeros((len(q_genes), n_c), dtype=np.float32)
        mod_dem = np.zeros((len(q_genes), n_c), dtype=np.float32)
        for qi in range(len(q_genes)):
            row = sim_q[qi]
            row[q_cidx[qi]] = -1.0
            top = np.argpartition(row, -15)[-15:]
            w = np.maximum(row[top], 0.0)
            ws = float(w.sum())
            if ws > 1e-4:
                w = w / ws
                E_mod[qi] = w @ self.E_lin_c[:, top].T
                C_mod[qi] = w @ self.C_pc_c[:, top].T
                mod_dem[qi] = -(self.D_rel_c[:, top] @ w)
        E_mod_n = E_mod / np.maximum(np.linalg.norm(E_mod, axis=1, keepdims=True), 1e-8)
        C_mod_n = C_mod / np.maximum(np.linalg.norm(C_mod, axis=1, keepdims=True), 1e-8)
        hop2_e = _pair_max_dot(E_mod_n, self.D26_lin.T, qg2i, self.dm_g2i, ga, gb)
        hop2_c = _pair_max_dot(C_mod_n, self.D26_pc.T, qg2i, self.dm_g2i, ga, gb)

        # Somatic inactivation cliff (CCLE inact x DepMap Chronos)
        col_sums = np.asarray(self.M_in_c.sum(axis=0)).ravel()
        indptr, indices = self.M_in_c.indptr, self.M_in_c.indices
        dm_means = np.nanmean(self.X_al_c, axis=0)
        dm_vars = np.nanvar(self.X_al_c, axis=0)
        dm_cnts = np.isfinite(self.X_al_c).sum(axis=0)
        cache: dict[tuple[int, int], float] = {}
        c_in = np.full(len(ga), np.nan, dtype=np.float32)
        for k in range(len(ga)):
            vals = []
            for src, dst in ((ga[k], gb[k]), (gb[k], ga[k])):
                ia, ib = self.ccle_g2i.get(src, -1), self.dm_g2i.get(dst, -1)
                if ia < 0 or ib < 0 or col_sums[ia] < 5:
                    continue
                key = (ia, ib)
                if key not in cache:
                    xb = self.X_al_c[indices[indptr[ia] : indptr[ia + 1]], ib]
                    xb = xb[np.isfinite(xb)]
                    n1, n0 = len(xb), int(dm_cnts[ib]) - len(xb)
                    if n1 < 5 or n0 < 20:
                        cache[key] = float("nan")
                    else:
                        m1 = float(xb.mean())
                        m0 = (float(dm_means[ib]) * float(dm_cnts[ib]) - float(xb.sum())) / n0
                        se = math.sqrt(max(float(dm_vars[ib]), 1e-6) * (1.0 / n1 + 1.0 / n0))
                        cache[key] = (m0 - m1) / se
                if math.isfinite(cache[key]):
                    vals.append(cache[key])
            if vals:
                c_in[k] = float(np.mean(vals))

        w_dem = math.sqrt(self.n_dem / 1177.0)
        w_ps = math.sqrt(self.n_ps / 1177.0)
        terms: list[tuple[np.ndarray, float]] = [
            (e_lin, 1.0),
            (e_pc, 1.0),
            (c_lin, 1.0),
            (c_pc, 1.0),
            (p24, 1.0),
            (d_e, w_dem),
            (d_c, w_dem),
            (ps_e, w_ps),
            (ps_c, w_ps),
            (c_in, 1.0),
            (hop2_e, 0.5),
            (hop2_c, 0.5),
        ]
        if self.has_procan:
            pro = _pair_max_dot(self.P_lin.T, self.Dp_lin.T, self.pro_g2i, self.dm_g2i, ga, gb)
            terms.append((pro, math.sqrt(self.n_pro / 1177.0)))
        return _weighted_zmean(terms), {"qg2i": qg2i, "mod_dem": mod_dem}

    def score_context(self, df: pl.DataFrame, qg2i: dict[str, int], mod_dem: np.ndarray) -> np.ndarray:
        """Target-context capacity margin: active expression floor + RPPA/metab load + module demand + 3rd paralog."""
        ga, gb, ctxs = df["gene_a"].to_list(), df["gene_b"].to_list(), df["context"].to_list()
        n = len(ga)
        ctx_min_expr = np.full(n, np.nan, dtype=np.float32)
        ctx_mod_dem = np.full(n, np.nan, dtype=np.float32)
        ctx_met_load = np.full(n, np.nan, dtype=np.float32)
        ctx_rpp_load = np.full(n, np.nan, dtype=np.float32)
        ctx_3rd_para = np.full(n, np.nan, dtype=np.float32)

        for k in range(n):
            ach = None
            for part in reversed(str(ctxs[k]).split("|")):
                k1 = part.strip().upper()
                k2 = re.sub(r"[^A-Z0-9]", "", k1)
                if k1 in self.ctx2ach:
                    ach = self.ctx2ach[k1]
                    break
                if k2 in self.ctx2ach:
                    ach = self.ctx2ach[k2]
                    break
            if not ach:
                continue

            xr = self.x0_a2r.get(ach, -1)
            if xr >= 0:
                ea, eb = self.e_g2i.get(ga[k], -1), self.e_g2i.get(gb[k], -1)
                if ea >= 0 and eb >= 0:
                    va, vb = float(self.E_raw[xr, ea]), float(self.E_raw[xr, eb])
                    if math.isfinite(va) and math.isfinite(vb):
                        ctx_min_expr[k] = min(va, vb)
                fa, fb = self.g2fam.get(ga[k]), self.g2fam.get(gb[k])
                if fa and fa == fb:
                    others = [g for g in self.fam2g[fa] if g != ga[k] and g != gb[k] and g in self.e_g2i]
                    if others:
                        oe = [
                            float(self.E_raw_z[xr, self.e_g2i[g]])
                            for g in others
                            if math.isfinite(float(self.E_raw_z[xr, self.e_g2i[g]]))
                        ]
                        if oe:
                            ctx_3rd_para[k] = -max(oe)
                    else:
                        ctx_3rd_para[k] = 0.0

            dr = self.sh26_a2r.get(ach, -1)
            if dr >= 0:
                qa, qb = qg2i.get(ga[k], -1), qg2i.get(gb[k], -1)
                if qa >= 0 and qb >= 0:
                    ctx_mod_dem[k] = 0.5 * (float(mod_dem[qa, dr]) + float(mod_dem[qb, dr]))

            da, db = self.dm_g2i.get(ga[k], -1), self.dm_g2i.get(gb[k], -1)
            if da >= 0 and db >= 0:
                if self.has_metab:
                    mr = self.met_a2r.get(ach, -1)
                    if mr >= 0:
                        ctx_met_load[k] = float(-np.dot(self.M_met_z[mr], 0.5 * (self.W_met[da] + self.W_met[db])))
                if self.has_rppa:
                    rr = self.rpp_a2r.get(ach, -1)
                    if rr >= 0:
                        ctx_rpp_load[k] = float(-np.dot(self.M_rpp_z[rr], 0.5 * (self.W_rpp[da] + self.W_rpp[db])))

        return _weighted_zmean([
            (ctx_min_expr, 1.0),
            (ctx_rpp_load, 0.6),
            (ctx_mod_dem, 0.5),
            (ctx_3rd_para, 0.3),
            (ctx_met_load, 0.3),
        ])


class _ScerCapacityOperator:
    """Zero-SL-label S. cerevisiae capacity operator (y1000 ERC + YeastPhenome + chemostat + deleteome + sockets/PLM)."""

    def __init__(self, data_dir: Path) -> None:
        ym = json.loads((data_dir / "evoatlas/work/y1000/y1000_meta.json").read_text())
        yz = np.load(data_dir / "evoatlas/work/y1000/y1000_matrices.npz")
        self.y_g2i = {g: i for i, g in enumerate(ym["genes"])}
        self.Y_rel = _norm_cols(yz["Y_rel"])

        yp_var = pl.read_parquet(data_dir / "outcomes/yeastphenome_haphom/var.parquet")
        self.Yp_pc = _pc_whiten_cols(np.load(data_dir / "outcomes/yeastphenome_haphom/X.npy"), 5)
        self.yp_g2i = {g: i for i, g in enumerate(yp_var["gene"].to_list())}

        chem_df = pl.read_parquet(data_dir / "features/expr_scer_chemostat.parquet").filter(pl.col("species") == "scer")
        ch_mat = np.stack(chem_df["log2_ratio"].to_numpy()).astype(np.float32)
        ch_mat -= ch_mat.mean(axis=1, keepdims=True)
        self.ch_mat = ch_mat / np.maximum(np.linalg.norm(ch_mat, axis=1, keepdims=True), 1e-8)
        self.ch_g2i = {g: i for i, g in enumerate(chem_df["gene_id"].to_list())}

        k_obs = pl.read_parquet(data_dir / "outcomes/kemmeren2014_deleteome/obs.parquet")
        X_k = np.load(data_dir / "outcomes/kemmeren2014_deleteome/X.npy")
        gr: dict[str, list[int]] = {}
        for i, g in enumerate(k_obs["gene_a"].to_list()):
            if g:
                gr.setdefault(str(g), []).append(i)
        ug = sorted(gr)
        Mk = np.empty((len(ug), X_k.shape[1]), dtype=np.float32)
        with np.errstate(all="ignore"):
            for i, g in enumerate(ug):
                Mk[i] = X_k[gr[g][0]] if len(gr[g]) == 1 else np.nanmean(X_k[gr[g]], axis=0)
        Mk = np.nan_to_num(Mk, nan=0.0, posinf=0.0, neginf=0.0)
        Mk -= Mk.mean(axis=1, keepdims=True)
        self.Mk = Mk / np.maximum(np.linalg.norm(Mk, axis=1, keepdims=True), 1e-8)
        self.k_g2i = {g: i for i, g in enumerate(ug)}

        self.plm_sock = _SpeciesNativePlmSocket(data_dir, "scer")

    def score_pairs(self, ga: list[str], gb: list[str]) -> np.ndarray:
        erc = _pair_sym_dot(self.Y_rel.T, self.y_g2i, ga, gb)
        yp = _pair_sym_dot(self.Yp_pc.T, self.yp_g2i, ga, gb)
        ch = _pair_sym_dot(self.ch_mat, self.ch_g2i, ga, gb)
        kg = _pair_sym_dot(self.Mk, self.k_g2i, ga, gb)
        plm, sock = self.plm_sock.score_pairs(ga, gb)
        return _weighted_zmean([(erc, 1.0), (yp, 1.0), (ch, 0.8), (kg, 0.6), (sock, 1.0), (plm, 1.0)])


class _SpeciesNativePlmSocket:
    """Intrinsic ESM-C 600M structural cosine + macromolecular complex/PPI socket occupancy."""

    def __init__(self, data_dir: Path, species: str) -> None:
        cpx = pl.read_parquet(data_dir / "features/complexes.parquet").filter(pl.col("species") == species)
        self.g_cpx: dict[str, set[str]] = {}
        for g, term in cpx.select("gene_id", "term").iter_rows():
            self.g_cpx.setdefault(g, set()).add(term)

        ppi = pl.read_parquet(data_dir / "features/ppi_physical_union_v3.parquet").filter(pl.col("species") == species)
        self.adj: dict[str, set[str]] = {}
        for a, b in ppi.select("gene_a", "gene_b").iter_rows():
            if a != b:
                self.adj.setdefault(a, set()).add(b)
                self.adj.setdefault(b, set()).add(a)

        plm_df = pl.read_parquet(data_dir / "features/plm_esmc_600m.parquet").filter(pl.col("species") == species)
        pm = np.stack(plm_df["mean"].to_numpy()).astype(np.float32)
        self.pm = pm / np.maximum(np.linalg.norm(pm, axis=1, keepdims=True), 1e-8)
        self.p_g2i = {g: i for i, g in enumerate(plm_df["gene_id"].to_list())}

    def score_pairs(self, ga: list[str], gb: list[str]) -> tuple[np.ndarray, np.ndarray]:
        plm = _pair_sym_dot(self.pm, self.p_g2i, ga, gb)
        sock = np.full(len(ga), np.nan, dtype=np.float32)
        for idx, (a, b) in enumerate(zip(ga, gb)):
            ca, cb = self.g_cpx.get(a), self.g_cpx.get(b)
            sc_c = len(ca & cb) / len(ca | cb) if (ca and cb and (ca & cb)) else 0.0
            na, nb = self.adj.get(a), self.adj.get(b)
            if na and nb:
                sock[idx] = 1.5 * sc_c + (0.5 if b in na else 0.0) + 2.0 * (len(na & nb) / len(na | nb))
            elif sc_c > 0:
                sock[idx] = 1.5 * sc_c
        return plm, sock


class CliffSL:
    """Multi-species zero-shot physical capacity-cliff estimator for synthetic lethality."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.human = _HumanCliffOperator(data_dir)
        self.scer = _ScerCapacityOperator(data_dir)

        # Bidirectional ortholog map for zero-label cross-species capacity projection
        odf = load_orthologs()
        self.ortho_map: dict[tuple[str, str], dict[str, list[str]]] = {}
        for sa, ga, sb, gb in odf.select("species_a", "gene_a", "species_b", "gene_b").iter_rows():
            self.ortho_map.setdefault((sa, sb), {}).setdefault(ga, []).append(gb)
            self.ortho_map.setdefault((sb, sa), {}).setdefault(gb, []).append(ga)

        # Native stress/physiology arrays for spom and bsub
        rl_var = pl.read_parquet(data_dir / "outcomes/rodriguezlopez2023_phenomics/var.parquet")
        self.X_rl = _pc_whiten_cols(np.load(data_dir / "outcomes/rodriguezlopez2023_phenomics/X.npy"), 5)
        self.rl_g2i = {g: i for i, g in enumerate(rl_var["gene"].to_list())}

        bs_df = pl.read_parquet(data_dir / "features/expr_bsub_growth.parquet").filter(pl.col("species") == "bsub")
        bs_m = np.stack(bs_df["signal"].to_numpy()).astype(np.float32)
        bs_m -= bs_m.mean(axis=1, keepdims=True)
        self.bs_m = bs_m / np.maximum(np.linalg.norm(bs_m, axis=1, keepdims=True), 1e-8)
        self.bs_g2i = {g: i for i, g in enumerate(bs_df["gene_id"].to_list())}

        self._native_ps: dict[str, _SpeciesNativePlmSocket] = {}

    def _get_native_ps(self, species: str) -> _SpeciesNativePlmSocket:
        if species not in self._native_ps:
            self._native_ps[species] = _SpeciesNativePlmSocket(self.data_dir, species)
        return self._native_ps[species]

    def _ortho_project(
        self,
        src_species: str,
        tgt_species: str,
        ga_tgt: list[str],
        gb_tgt: list[str],
        scorer_fn,
    ) -> np.ndarray:
        mapping = self.ortho_map.get((tgt_species, src_species), {})
        q_pairs: list[tuple[str, str]] = []
        pair_to_rows: dict[tuple[str, str], list[int]] = {}
        for k, (a, b) in enumerate(zip(ga_tgt, gb_tgt)):
            oa = mapping.get(a)
            ob = mapping.get(b)
            if not oa or not ob:
                continue
            for sa in oa[:3]:
                for sb in ob[:3]:
                    if sa == sb:
                        continue
                    key = (sa, sb) if sa < sb else (sb, sa)
                    if key not in pair_to_rows:
                        pair_to_rows[key] = []
                        q_pairs.append(key)
                    pair_to_rows[key].append(k)
        out = np.full(len(ga_tgt), np.nan, dtype=np.float32)
        if not q_pairs:
            return out
        sc = scorer_fn([x[0] for x in q_pairs], [x[1] for x in q_pairs])
        sums = np.zeros(len(ga_tgt), dtype=np.float64)
        cnts = np.zeros(len(ga_tgt), dtype=np.int32)
        for key, v in zip(q_pairs, sc):
            if math.isfinite(float(v)):
                for r in pair_to_rows[key]:
                    sums[r] += float(v)
                    cnts[r] += 1
        ok = cnts > 0
        out[ok] = (sums[ok] / cnts[ok]).astype(np.float32)
        return out

    def predict(self, query: pl.DataFrame) -> np.ndarray:
        """Predict zero-shot synthetic lethality scores strictly from (gene_a, gene_b, species, context)."""
        preds = np.zeros(len(query), dtype=np.float64)
        sp_arr = query["species"].to_numpy()
        for sp_name in sorted(query["species"].unique().to_list()):
            idx = np.flatnonzero(sp_arr == sp_name)
            sub = query[idx.tolist()]
            ga, gb = sub["gene_a"].to_list(), sub["gene_b"].to_list()
            if sp_name == "human":
                hc, aux = self.human.score_pairs_cliff(ga, gb)
                ctx = self.human.score_context(sub, aux["qg2i"], aux["mod_dem"])
                sc = _zscore(hc) + 0.5 * _zscore(ctx)
            elif sp_name == "scer":
                s_nat = self.scer.score_pairs(ga, gb)
                s_hum = self._ortho_project(
                    "human", "scer", ga, gb, lambda a, b: self.human.score_pairs_cliff(a, b)[0]
                )
                sc = _weighted_zmean([(s_nat, 1.0), (s_hum, 0.35)])
            elif sp_name == "spom":
                plm_p, sock_p = self._get_native_ps("spom").score_pairs(ga, gb)
                rl_p = _pair_sym_dot(self.X_rl.T, self.rl_g2i, ga, gb)
                p_scer = self._ortho_project("scer", "spom", ga, gb, self.scer.score_pairs)
                p_hum = self._ortho_project(
                    "human", "spom", ga, gb, lambda a, b: self.human.score_pairs_cliff(a, b)[0]
                )
                sc = _weighted_zmean([(rl_p, 1.0), (p_scer, 1.0), (p_hum, 0.7), (sock_p, 0.5), (plm_p, 0.5)])
            elif sp_name == "bsub":
                plm_b, _ = self._get_native_ps("bsub").score_pairs(ga, gb)
                gr_b = _pair_sym_dot(self.bs_m, self.bs_g2i, ga, gb)
                b_scer = self._ortho_project("scer", "bsub", ga, gb, self.scer.score_pairs)
                sc = _weighted_zmean([(plm_b, 1.0), (gr_b, 0.5), (b_scer, 0.5)])
            else:
                plm_o, sock_o = self._get_native_ps(sp_name).score_pairs(ga, gb)
                o_hum = self._ortho_project(
                    "human", sp_name, ga, gb, lambda a, b: self.human.score_pairs_cliff(a, b)[0]
                )
                sc = _weighted_zmean([(o_hum, 1.0), (plm_o, 0.5), (sock_o, 0.5)])
            fin = np.isfinite(sc)
            med = float(np.nanmedian(sc)) if fin.any() else 0.0
            preds[idx] = np.where(fin, sc, med)
        return preds
