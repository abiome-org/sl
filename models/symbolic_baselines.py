"""Canonical published zero-label / symbolic synthetic lethality baselines on SLB v1.2.

Evaluates four foundational untrained mechanistic SL methods across all headline tracks:
  - `daisy` (Jerby-Arnon et al., Cell 2014): Somatic SCNA/LOF Survival-of-the-Fittest +
    un-residualized shRNA/CRISPR low-expression essentiality trigger + positive co-expression.
  - `isle` (Lee et al., Nat. Commun. 2018): Pan-cancer tumor co-inactivation depletion across
    9,026 TCGA tumors + low-activity essentiality trigger + phylogenetic co-conservation + context under-expression.
  - `wainberg_gls` (Wainberg et al., Nat. Genet. 2021): Shrinkage-GLS whitened single-gene fitness
    co-essentiality inner product D_A^T Sigma^{-1} D_B across species.
  - `fba_gpr` (Folger et al., Mol. Syst. Biol. 2011): Genome-scale metabolic stoichiometry (S v = 0)
    nullspace Schur-complement flux coupling + exact Boolean Gene-Protein-Reaction (GPR) double-KO epistasis.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "models"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from _common import reference_args, reference_folds
from cliff_sl.model import _align, _cdot, _col_z, _unit, _wz, _z

from sl.data import DATA_DIR, human_cell_alias_map, load_families, load_orthologs
from sl.eval import _fmt_num, evaluate_df, save_result

META = {
    "daisy": (
        "Zero-Shot Symbolic (DAISY)",
        "2014",
        "Jerby-Arnon et al., Cell 2014",
        (
            "Zero SL labels. Convergence of Somatic SCNA/LOF Survival-of-the-Fittest, un-residualized "
            "shRNA/CRISPR low-expression essentiality examination, and positive pairwise co-expression."
        ),
    ),
    "isle": (
        "Zero-Shot Symbolic (ISLE)",
        "2018",
        "Lee et al., Nat. Commun. 2018",
        (
            "Zero SL labels. Burden-controlled pan-cancer TCGA co-inactivation depletion (9,026 tumors) + "
            "low-activity essentiality trigger + phylogenetic co-conservation + target-context under-expression."
        ),
    ),
    "wainberg_gls": (
        "Zero-Shot Symbolic (GLS Co-Essentiality)",
        "2021",
        "Wainberg et al., Nat. Genet. 2021",
        (
            "Zero SL labels. Generalized least squares (shrinkage-GLS) whitened single-gene perturbation "
            "co-essentiality inner product across DepMap, YeastPhenome, Rodriguez-Lopez, and iYO844."
        ),
    ),
    "fba_gpr": (
        "Zero-Shot Metabolic Stoichiometry (FBA+GPR)",
        "2011",
        "Folger et al., Mol. Syst. Biol. 2011",
        (
            "Zero SL labels. Genome-scale metabolic reconstruction (Human-GEM, Yeast-GEM, Pombe-GEM, iYO844) "
            "exact Boolean GPR isozyme/subunit double-KO evaluation + S v = 0 nullspace stoichiometric coupling."
        ),
    ),
}


def _parse_gpr(rule: str):
    """Parse a COBRA Boolean GPR string ('(A and B) or C') into nested ('or'|'and'|'g', ...) tuples."""
    toks = re.findall(r"\(|\)|\band\b|\bor\b|[^\s()]+", rule.strip())
    if not toks:
        return None
    pos = 0

    def _expr():
        items = [_term()]
        nonlocal pos
        while pos < len(toks) and toks[pos].lower() == "or":
            pos += 1
            items.append(_term())
        return items[0] if len(items) == 1 else ("or", items)

    def _term():
        items = [_atom()]
        nonlocal pos
        while pos < len(toks) and toks[pos].lower() == "and":
            pos += 1
            items.append(_atom())
        return items[0] if len(items) == 1 else ("and", items)

    def _atom():
        nonlocal pos
        if pos >= len(toks):
            return ("g", "")
        t = toks[pos]
        if t == "(":
            pos += 1
            node = _expr()
            if pos < len(toks) and toks[pos] == ")":
                pos += 1
            return node
        pos += 1
        return ("g", t)

    return _expr()


def _eval_gpr(node, ko_set: set[str]) -> bool:
    kind, val = node
    if kind == "g":
        return val not in ko_set
    if kind == "and":
        return all(_eval_gpr(c, ko_set) for c in val)
    return any(_eval_gpr(c, ko_set) for c in val)


def _gpr_genes(node, acc: set[str]) -> None:
    kind, val = node
    if kind == "g":
        if val:
            acc.add(val)
    else:
        for c in val:
            _gpr_genes(c, acc)


def _remap_gpr(node, mp: dict[str, str]):
    k, v = node
    if k == "g":
        return ("g", mp.get(v, v))
    return (k, [_remap_gpr(c, mp) for c in v])


def _gls_whiten(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wainberg shrinkage-GLS whitening across rows (screens/cell lines) returning (G, R_active) unit vectors."""
    obs = np.isfinite(X).sum(0) >= max(3, min(15, X.shape[0] // 4))
    if obs.sum() < 8:
        return _unit(X).T, obs
    Xz = np.nan_to_num(_col_z(X), nan=0.0)
    Xs = Xz[:, obs]
    rs = Xs.std(1, keepdims=True)
    act = rs[:, 0] > 1e-4
    if act.sum() < 4:
        return _unit(X).T, obs
    Xa = Xs[act] / np.maximum(rs[act], 1e-4)
    Ra = Xa.shape[0]
    if Ra <= 2500:
        cov = (Xa @ Xa.T) / float(Xa.shape[1])
        ev, u = np.linalg.eigh(0.85 * cov + 0.15 * (float(np.trace(cov)) / Ra) * np.eye(Ra, dtype=np.float32))
        Dg = ((u * (1.0 / np.sqrt(np.maximum(ev, 1e-5)))[None, :]) @ u.T).astype(np.float32) @ Xz[act]
    else:
        # Low-rank Woodburry/QR shrinkage-GLS when n_screens > 2500 (e.g. YeastPhenome 8,372 screens)
        k = 64
        q, _ = np.linalg.qr(Xa @ np.random.default_rng(0).standard_normal((Xa.shape[1], k + 8)).astype(np.float32))
        q, _ = np.linalg.qr(Xa @ (Xa.T @ q))
        ub, sv, _ = np.linalg.svd(q.T @ Xa, full_matrices=False)
        u = q @ ub[:, :k]
        lam = (sv[:k] ** 2) / float(Xa.shape[1])
        tr = float((Xa * Xa).sum()) / float(Xa.shape[1] * Ra)
        c0 = 0.15 * tr
        scale = (1.0 / np.sqrt(0.85 * lam + c0)) - (1.0 / np.sqrt(max(c0, 1e-5)))
        Dg = (1.0 / np.sqrt(max(c0, 1e-5))) * Xz[act] + u @ (scale[:, None] * (u.T @ Xz[act]))
    return (Dg / np.maximum(np.linalg.norm(Dg, axis=0, keepdims=True), 1e-6)).T.astype(np.float32), obs


def _fit_rasch_tcga_null(T_al: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit exact max-entropy Bernoulli null p_ti = sigmoid(a_t + b_i) matching row and column margins.

    Returns (E_uniq, g_uid, max_p) where E_uniq[u, v] = sum_t p_t(u) p_t(v) over unique column counts
    and g_uid maps each gene index to its row/col in E_uniq (0 is reserved for zero-count genes).
    """
    r = T_al.sum(1).astype(np.float64)
    c = T_al.sum(0).astype(np.float64)
    M = r.sum()
    if M <= 0:
        return np.zeros((1, 1), dtype=np.float32), np.zeros(T_al.shape[1], dtype=np.int32), 0.0
    r_vals, r_cnt = np.unique(r, return_counts=True)
    c_vals, c_inv, c_cnt = np.unique(c, return_inverse=True, return_counts=True)
    rm, cm = r_vals > 0, c_vals > 0
    rv, rc = r_vals[rm], r_cnt[rm].astype(np.float64)
    cv, cc = c_vals[cm], c_cnt[cm].astype(np.float64)
    p0 = float(np.clip(M / (rc.sum() * cc.sum()), 1e-6, 1.0 - 1e-6))
    a = np.log(np.clip(rv / max(cc.sum(), 1.0), 1e-8, 1.0 - 1e-8)) - np.log(p0)
    cp = np.clip(cv / max(rc.sum(), 1.0), 1e-8, 1.0 - 1e-8)
    b = np.log(cp) - np.log(1.0 - cp)
    for _ in range(50):
        P = 1.0 / (1.0 + np.exp(-np.clip(a[:, None] + b[None, :], -30.0, 30.0)))
        gr = P @ cc - rv
        a -= np.clip(gr / np.maximum((P * (1.0 - P)) @ cc, 1e-12), -5.0, 5.0)
        P = 1.0 / (1.0 + np.exp(-np.clip(a[:, None] + b[None, :], -30.0, 30.0)))
        gc = P.T @ rc - cv
        b -= np.clip(gc / np.maximum((P * (1.0 - P)).T @ rc, 1e-12), -5.0, 5.0)
        b_mean = b.mean()
        b -= b_mean
        a += b_mean
        if max(float(np.max(np.abs(gr))), float(np.max(np.abs(gc)))) < 1e-4:
            break
    P = 1.0 / (1.0 + np.exp(-np.clip(a[:, None] + b[None, :], -30.0, 30.0)))
    E_nz = (P.T * rc[None, :]) @ P
    E_uniq = np.zeros((len(cv) + 1, len(cv) + 1), dtype=np.float32)
    E_uniq[1:, 1:] = E_nz.astype(np.float32)
    # Map nonzero unique-count buckets to 1..len(cv), leaving zero-count genes at 0
    uid_map = np.zeros(len(c_vals), dtype=np.int32)
    uid_map[cm] = np.arange(1, len(cv) + 1, dtype=np.int32)
    return E_uniq, uid_map[c_inv], float(P.max())


def _load_phylo_matrix(evo_dir: Path, rel: str, fn: str) -> tuple[np.ndarray, list[str]]:
    """Load phylogenetic loss/absence matrix, masking out-of-risk branches or recovering censored tips."""
    p = evo_dir / rel
    gdf = pl.read_parquet(p / "genes.parquet")
    gc = "gene" if "gene" in gdf.columns else gdf.columns[0]
    genes = [str(x) for x in gdf[gc].to_list()]
    if fn == "loss.npz":
        L = sp.load_npz(p / fn).toarray().astype(np.float32)
        ar_path = p / "atrisk.npz"
        if ar_path.exists():
            AR = sp.load_npz(ar_path).toarray() > 0
            L = np.where(AR, L, np.nan)
        return L, genes
    # Tip absent.npz archives zero out genes above the censoring threshold; recover (~atrisk | loss) on matched tree tips.
    lp = evo_dir / f"{rel}_loss"
    if (lp / "loss.npz").exists() and (lp / "atrisk.npz").exists() and (lp / "units.parquet").exists() and (p / "units.parquet").exists():
        un_tip = pl.read_parquet(p / "units.parquet")
        un_los = pl.read_parquet(lp / "units.parquet")
        l_rows = [r for r in un_los.with_row_index("_i").to_dicts() if r.get("n_leaves") == 1]
        if "label" in un_los.columns and "unit" in un_tip.columns:
            lmap = {r["label"]: r["_i"] for r in l_rows}
            li = [lmap[u] for u in un_tip["unit"].to_list() if u in lmap]
        elif "taxid" in un_los.columns and "taxid" in un_tip.columns:
            lmap = {r["taxid"]: r["_i"] for r in l_rows}
            li = [lmap[t] for t in un_tip["taxid"].to_list() if t in lmap]
        else:
            li = []
        if li:
            lgdf = pl.read_parquet(lp / "genes.parquet")
            lgc = "gene" if "gene" in lgdf.columns else lgdf.columns[0]
            L = sp.load_npz(lp / "loss.npz")[li].toarray() > 0
            AR = sp.load_npz(lp / "atrisk.npz")[li].toarray() > 0
            return ((~AR) | L).astype(np.float32), [str(x) for x in lgdf[lgc].to_list()]
    return sp.load_npz(p / fn).toarray().astype(np.float32), genes


class SymbolicBaselineSuite:
    """Shared low-memory precomputation and exact evaluation for DAISY, ISLE, Wainberg-GLS, and FBA+GPR."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.d, self.fams = data_dir, load_families()
        self.genes: dict[str, list[str]] = {}
        self.g2i: dict[str, dict[str, int]] = {}
        for sp_n in ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus"):
            gs = sorted(set(self.fams.filter(pl.col("species") == sp_n)["gene"].to_list()))
            self.genes[sp_n] = gs
            self.g2i[sp_n] = {g: i for i, g in enumerate(gs)}
        self.ortho: dict[tuple[str, str], dict[str, list[str]]] = {}
        for sa, ga, sb, gb in load_orthologs().select("species_a", "gene_a", "species_b", "gene_b").iter_rows():
            self.ortho.setdefault((sa, sb), {}).setdefault(ga, []).append(gb)
            self.ortho.setdefault((sb, sa), {}).setdefault(gb, []).append(ga)

        self._init_human()
        self._init_nonhuman()
        self._init_gems()

    def _init_human(self) -> None:
        g2h, Gh = self.g2i["human"], len(self.genes["human"])
        dm_obs = pl.read_parquet(self.d / "outcomes/depmap_26q1/obs.parquet")
        dm_var = pl.read_parquet(self.d / "outcomes/depmap_26q1/var.parquet")
        dm_achs = dm_obs["ModelID"].to_list()
        obsd = pl.read_parquet(self.d / "outcomes/demeter2/obs.parquet")
        vard = pl.read_parquet(self.d / "outcomes/demeter2/var.parquet")
        with np.load(self.d / "x0_human.npz", allow_pickle=True) as x0:
            x0_achs = [str(s) for s in x0["ids"]]
            achs = sorted(set(dm_achs) & set(x0_achs))
            a2r, C = {a: i for i, a in enumerate(achs)}, len(achs)
            self.E_raw = _align(x0["expression_values"].astype(np.float32), [str(s) for s in x0["expression_genes"]], g2h, Gh, x0_achs, a2r, C)
            CN_raw = _align(x0["copy_number_values"].astype(np.float32), [str(s) for s in x0["copy_number_genes"]], g2h, Gh, x0_achs, a2r, C)
        self.h_alias = human_cell_alias_map(a2r)
        D26_raw = _align(np.load(self.d / "outcomes/depmap_26q1/X.npy").astype(np.float32), dm_var["gene"].to_list(), g2h, Gh, dm_achs, a2r, C)
        Ddem_raw = _align(np.load(self.d / "outcomes/demeter2/X.npy").astype(np.float32), vard["gene"].to_list(), g2h, Gh, obsd["ModelID"].to_list(), a2r, C)

        self.E_obs, self.CN_obs = np.isfinite(self.E_raw).sum(0) >= 15, np.isfinite(CN_raw).sum(0) >= 15
        self.D26_obs, self.Ddem_obs = np.isfinite(D26_raw).sum(0) >= 15, np.isfinite(Ddem_raw).sum(0) >= 15
        self.E_cz = _col_z(self.E_raw)

        # Un-residualized DAISY / ISLE vectors (faithfully un-residualized per Jerby-Arnon 2014 & Lee 2018)
        self.E_u = _unit(self.E_raw).T
        Ez, Cz = np.nan_to_num(self.E_cz, nan=0.0), np.nan_to_num(_col_z(CN_raw), nan=0.0)
        E_low = np.maximum(-Ez - 1.0, 0.0)
        C_low = np.maximum(-Cz - 1.0, 0.0)
        self.E_lo_w = (E_low / np.maximum(E_low.sum(0, keepdims=True), 3.0)).T.astype(np.float32)
        self.C_lo_w = (C_low / np.maximum(C_low.sum(0, keepdims=True), 3.0)).T.astype(np.float32)
        self.D26_neg = (-np.nan_to_num(_col_z(D26_raw), nan=0.0)).T.astype(np.float32)
        self.Ddem_neg = (-np.nan_to_num(_col_z(Ddem_raw), nan=0.0)).T.astype(np.float32)

        # Wainberg GLS on DepMap 26q1
        self.gls_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {"human": _gls_whiten(D26_raw)}

        # TCGA pan-cancer somatic homozygous deletion + damaging mutation co-inactivation (9,026 tumors)
        tcga_dir = self.d / "evo/tcga_pancan"
        tg = [str(g) for g in pl.read_parquet(tcga_dir / "genes.parquet")["gene"].to_list()]
        T_mat = (
            (sp.load_npz(tcga_dir / "del2.npz").toarray().astype(np.float32) > 0)
            | (sp.load_npz(tcga_dir / "dmg.npz").toarray().astype(np.float32) > 0)
        ).astype(np.float32)
        T_al = np.nan_to_num(_align(T_mat, tg, g2h, Gh), nan=0.0)
        self.tcga_obs = T_al.sum(0) >= 5
        # Store compact CSR (G, T) for fast observed co-inactivation dot products
        self.T_csr = sp.csr_matrix(T_al.T)
        # Exact max-entropy Bernoulli null matching both tumor burden and gene frequency margins (0 < p_ti < 1)
        self.tcga_E_uniq, self.tcga_g_uid, self.tcga_max_p = _fit_rasch_tcga_null(T_al)
        del T_mat, T_al

        # Phylogenetic presence/absence profiles (at-risk masked for loss matrices; uncensored tips recovered from *_loss)
        self.phylo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sp_n, rel, fn in (
            ("human", "loss_human_eukaryota", "loss.npz"),
            ("scer", "y1000_scer", "absent.npz"),
            ("spom", "fungi_spom", "absent.npz"),
            ("bsub", "loss_bsub_bacteria", "loss.npz"),
        ):
            M, g_list = _load_phylo_matrix(self.d / "evo", rel, fn)
            al = _align(M, g_list, self.g2i[sp_n], len(self.genes[sp_n]))
            V = _unit(al).T
            self.phylo[sp_n] = (V, (np.isfinite(al).sum(0) >= 5) & (np.linalg.norm(V, axis=1) > 1e-6))

    def _init_nonhuman(self) -> None:
        # Expression profiles for DAISY co-expression & fitness matrices for Wainberg GLS
        self.expr_nh: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sp_n, fn, col in (
            ("scer", "expr_scer_chemostat.parquet", "log2_ratio"),
            ("spom", "expr_spom_cellcycle.parquet", "log2_ratio"),
            ("bsub", "expr_bsub_growth.parquet", "signal"),
        ):
            g2s, Gs = self.g2i[sp_n], len(self.genes[sp_n])
            df = pl.scan_parquet(self.d / f"features/{fn}").filter(pl.col("species") == sp_n).collect()
            V, o = np.zeros((Gs, len(df[col][0])), dtype=np.float32), np.zeros(Gs, dtype=bool)
            for gid, vec in zip(df["gene_id"].to_list(), df[col].to_list()):
                if (gi := g2s.get(str(gid))) is not None and (n := float(np.linalg.norm(a := np.asarray(vec, np.float32) - np.mean(vec)))) > 1e-6:
                    V[gi], o[gi] = a / n, True
            self.expr_nh[sp_n] = (V, o)

        for sp_n, rdir in (("scer", "yeastphenome_haphom"), ("spom", "rodriguezlopez2023_phenomics")):
            g2s, Gs = self.g2i[sp_n], len(self.genes[sp_n])
            vg = pl.read_parquet(self.d / f"outcomes/{rdir}/var.parquet")["gene"].to_list()
            X = np.load(self.d / f"outcomes/{rdir}/X.npy").astype(np.float32)
            self.gls_vecs[sp_n] = _gls_whiten(_align(X, vg, g2s, Gs))

        g2b, Gb = self.g2i["bsub"], len(self.genes["bsub"])
        ko_df = pl.read_parquet(self.d / "outcomes/bsub_iyo844/ko.parquet")
        meds = sorted(ko_df["medium"].unique().to_list())
        m2r = {md: i for i, md in enumerate(meds)}
        M_fb = np.full((len(meds), Gb), np.nan, dtype=np.float32)
        for g, md, ratio in ko_df.select("gene", "medium", "ratio").iter_rows():
            if (gi := g2b.get(str(g))) is not None and ratio is not None:
                M_fb[m2r[md], gi] = float(ratio)
        self.gls_vecs["bsub"] = _gls_whiten(M_fb)

    def _init_gems(self) -> None:
        """Build exact Boolean GPR reaction trees + S v = 0 nullspace stoichiometric coupling per species."""
        self.gems: dict[str, dict] = {}
        for sp_n, gdir in (("human", "human_gem"), ("scer", "yeast_gem"), ("spom", "pombe_gem"), ("bsub", "bsub_iyo844")):
            g2s, Gs = self.g2i[sp_n], len(self.genes[sp_n])
            p = self.d / "outcomes" / gdir
            gdf = pl.read_parquet(p / "genes.parquet")
            mid2canon: dict[str, str] = {}
            for row in gdf.to_dicts():
                canon = str(row.get("gene") or row.get("gene_id") or "")
                if canon not in g2s and str(row.get("name") or "") in g2s:
                    canon = str(row["name"])
                if canon in g2s:
                    for k in ("model_id", "gene_id", "gene", "name"):
                        if row.get(k):
                            mid2canon[str(row[k])] = canon

            with gzip.open(p / "model.json.gz", "rt") as fh:
                mj = json.load(fh)
            m2i = {m["id"]: i for i, m in enumerate(mj["metabolites"])}
            R, M_cnt = len(mj["reactions"]), len(m2i)
            sr, sc, sv = [], [], []
            bio_r = 0
            rxn_trees = [None] * R
            g_to_rxns: dict[int, list[int]] = {}
            for ri, rxn in enumerate(mj["reactions"]):
                if rxn.get("objective_coefficient"):
                    bio_r = ri
                for mid, coeff in rxn.get("metabolites", {}).items():
                    if mid in m2i and coeff:
                        sr.append(m2i[mid])
                        sc.append(ri)
                        sv.append(float(coeff))
                rule = (rxn.get("gene_reaction_rule") or "").strip()
                if rule:
                    tree = _parse_gpr(rule)
                    if tree is not None:
                        rt = _remap_gpr(tree, mid2canon)
                        c_gs: set[str] = set()
                        _gpr_genes(rt, c_gs)
                        valid_gis = [g2s[cg] for cg in c_gs if cg in g2s]
                        if valid_gis:
                            rxn_trees[ri] = rt
                            for gi in valid_gis:
                                g_to_rxns.setdefault(gi, []).append(ri)

            S = sp.csc_matrix((sv, (sr, sc)), shape=(M_cnt, R))
            # Minimum-norm steady-state biomass flux v0 = (I - S^T (S S^T + eps I)^{-1} S) e_bio
            A_sys = (S @ S.T + 1e-3 * sp.eye(M_cnt, format="csc")).tocsc()
            lu = spla.splu(A_sys)
            eb = np.zeros(R, dtype=np.float64)
            eb[bio_r] = 1.0
            v0 = (eb - S.T @ lu.solve(S @ eb)).astype(np.float32)
            v0 /= max(float(np.abs(v0[bio_r])), 1e-6)

            # 64-d randomized steady-state nullspace sketch Z_null = (I - S^T A^{-1} S) Omega
            rng = np.random.default_rng(42)
            Om = rng.standard_normal((R, 64)).astype(np.float64)
            Zn = (Om - S.T @ lu.solve(S @ Om)).astype(np.float32)
            Zn /= np.maximum(np.linalg.norm(Zn, axis=1, keepdims=True), 1e-6)

            # Currency-downweighted metabolite incidence for local metabolic branch proximity
            S_abs = sp.csr_matrix((np.ones(len(sv), np.float32), (sr, sc)), shape=(M_cnt, R))
            m_deg = np.asarray(S_abs.sum(1)).ravel()
            # Exclude hyper-ubiquitous currency cofactors (H2O, H+, ATP, NAD, Pi: top degree > 80)
            w_met = np.where((m_deg >= 2) & (m_deg <= 60), 1.0 / np.sqrt(np.log1p(m_deg)), 0.0).astype(np.float32)
            B_met = (sp.diags(w_met) @ S_abs).tocsc()

            # Aggregate per-gene single-KO reaction flux vector & metabolite neighborhood
            G_zn = np.zeros((Gs, 64), dtype=np.float32)
            G_bio = np.zeros(Gs, dtype=np.float32)
            G_obs = np.zeros(Gs, dtype=bool)
            mr_l, mc_l, mv_l = [], [], []
            for gi, rlist in g_to_rxns.items():
                g_name = self.genes[sp_n][gi]
                ko_1 = {g_name}
                dead_r = [ri for ri in rlist if rxn_trees[ri] is not None and not _eval_gpr(rxn_trees[ri], ko_1)]
                use_r = dead_r if dead_r else rlist
                G_obs[gi] = True
                w_r = np.abs(v0[use_r]) + 0.05
                G_zn[gi] = (w_r[:, None] * Zn[use_r]).sum(0)
                if (n := float(np.linalg.norm(G_zn[gi]))) > 1e-6:
                    G_zn[gi] /= n
                G_bio[gi] = float(np.abs(v0[dead_r]).sum()) if dead_r else 0.0
                sub_m = np.asarray(B_met[:, use_r].sum(1)).ravel()
                nz_m = np.flatnonzero(sub_m > 0)
                mr_l.extend([gi] * len(nz_m))
                mc_l.extend(nz_m.tolist())
                mv_l.extend(sub_m[nz_m].tolist())
            G_met = sp.csr_matrix((mv_l, (mr_l, mc_l)), shape=(Gs, M_cnt))

            self.gems[sp_n] = {
                "rxn_trees": rxn_trees,
                "g_to_rxns": {k: set(v) for k, v in g_to_rxns.items()},
                "v0": np.abs(v0),
                "G_zn": G_zn,
                "G_bio": G_bio,
                "G_obs": G_obs,
                "G_met": G_met,
            }

    def _ortho_u(self, tgt_sp: str, src_sp: str, ua: np.ndarray, ub: np.ndarray, fn_u) -> np.ndarray:
        g2s, Gs = self.g2i[src_sp], len(self.genes[src_sp])
        t_genes, mp = self.genes[tgt_sp], self.ortho.get((tgt_sp, src_sp), {})
        otab = np.full((len(t_genes), 2), -1, dtype=np.int32)
        for gi, g in enumerate(t_genes):
            hits = [g2s[sg] for sg in mp.get(g, ()) if sg in g2s][:2]
            otab[gi, : len(hits)] = hits
        ak, ar = [], []
        for ca in range(2):
            for cb in range(2):
                sa, sb = otab[ua, ca], otab[ub, cb]
                if len(r := np.flatnonzero((sa >= 0) & (sb >= 0) & (sa != sb)).astype(np.int32)):
                    ak.append(np.minimum(sa[r], sb[r]).astype(np.int64) * Gs + np.maximum(sa[r], sb[r]).astype(np.int64))
                    ar.append(r)
        if not ak:
            return np.full(len(ua), np.nan, dtype=np.float32)
        uk, inv = np.unique(np.concatenate(ak), return_inverse=True)
        sc, rc = fn_u((uk // Gs).astype(np.int32), (uk % Gs).astype(np.int32))[inv], np.concatenate(ar)
        fin, sums, cnts = np.isfinite(sc), np.zeros(len(ua), dtype=np.float64), np.zeros(len(ua), dtype=np.int32)
        np.add.at(sums, rc[fin], sc[fin].astype(np.float64))
        np.add.at(cnts, rc[fin], 1)
        return np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan).astype(np.float32)

    def _tcga_depletion_u(self, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        ok = self.tcga_obs[ua] & self.tcga_obs[ub]
        obs_co = np.zeros(len(ua), dtype=np.float32)
        for s in range(0, len(ua), 32768):
            sl = slice(s, s + 32768)
            obs_co[sl] = np.asarray(self.T_csr[ua[sl]].multiply(self.T_csr[ub[sl]]).sum(1)).ravel().astype(np.float32)
        exp_co = self.tcga_E_uniq[self.tcga_g_uid[ua], self.tcga_g_uid[ub]]
        return np.where(ok, (exp_co - obs_co) / np.sqrt(exp_co + 1.0), np.nan).astype(np.float32)

    def _human_daisy_u(self, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        def _sym(A, Ao, B, Bo):
            o1, o2 = Ao[ua] & Bo[ub], Ao[ub] & Bo[ua]
            s1, s2 = np.where(o1, _cdot(A, B, ua, ub), np.nan), np.where(o2, _cdot(A, B, ub, ua), np.nan)
            return np.where(o1 & o2, 0.5 * (s1 + s2), np.where(o1, s1, s2))

        sof_cn = _sym(self.C_lo_w, self.CN_obs, self.D26_neg, self.D26_obs)
        sof_tcga = self._tcga_depletion_u(ua, ub)
        fn_crispr = _sym(self.E_lo_w, self.E_obs, self.D26_neg, self.D26_obs)
        fn_shrna = _sym(self.E_lo_w, self.E_obs, self.Ddem_neg, self.Ddem_obs)
        coexpr = np.where(self.E_obs[ua] & self.E_obs[ub], _cdot(self.E_u, self.E_u, ua, ub), np.nan)
        return _wz([(sof_cn, 1.0), (sof_tcga, 0.5), (fn_crispr, 1.0), (fn_shrna, 1.0), (coexpr, 1.0)])

    def _human_isle_u(self, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        tcga_dep = self._tcga_depletion_u(ua, ub)
        o1, o2 = self.E_obs[ua] & self.D26_obs[ub], self.E_obs[ub] & self.D26_obs[ua]
        s1, s2 = np.where(o1, _cdot(self.E_lo_w, self.D26_neg, ua, ub), np.nan), np.where(o2, _cdot(self.E_lo_w, self.D26_neg, ub, ua), np.nan)
        low_trig = np.where(o1 & o2, np.maximum(s1, s2), np.where(o1, s1, s2))
        Vp, op = self.phylo["human"]
        phy = np.where(op[ua] & op[ub], _cdot(Vp, Vp, ua, ub), np.nan)
        return _wz([(tcga_dep, 1.0), (low_trig, 1.0), (phy, 1.0)])

    def _human_gls_u(self, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        Vh, oh = self.gls_vecs["human"]
        return np.where(oh[ua] & oh[ub], _cdot(Vh, Vh, ua, ub), np.nan)

    def _human_fba_u(self, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        return self._fba_species_u("human", ua, ub)

    def _fba_species_u(self, sp_n: str, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        if sp_n not in self.gems:
            return self._ortho_u(sp_n, "human", ua, ub, self._human_fba_u)
        gm = self.gems[sp_n]
        obs, G_zn, G_met, g_rxns, trees, v0 = gm["G_obs"], gm["G_zn"], gm["G_met"], gm["g_to_rxns"], gm["rxn_trees"], gm["v0"]
        gs = self.genes[sp_n]
        ok = obs[ua] & obs[ub]
        # 1. Exact Boolean GPR evaluation on shared reactions
        gpr_sc = np.zeros(len(ua), dtype=np.float32)
        for idx in np.flatnonzero(ok):
            ia, ib = int(ua[idx]), int(ub[idx])
            shared = g_rxns.get(ia, set()) & g_rxns.get(ib, set())
            if shared:
                ga_s, gb_s = gs[ia], gs[ib]
                ka, kb, kab = {ga_s}, {gb_s}, {ga_s, gb_s}
                val = 0.0
                for ri in shared:
                    tr = trees[ri]
                    ra, rb, rab = _eval_gpr(tr, ka), _eval_gpr(tr, kb), _eval_gpr(tr, kab)
                    w = 1.0 + 3.0 * float(v0[ri])
                    if ra and rb and not rab:
                        val += w  # OR-isozyme synthetic lethal reaction knockout
                    elif (not ra) and (not rb):
                        val -= 0.75 * w  # AND-complex obligate series buffering
                gpr_sc[idx] = val

        # 2. Cross-reaction metabolic intermediate sharing & nullspace rerouting minus rigid series chain coupling
        met_sh = np.zeros(len(ua), dtype=np.float32)
        for s in range(0, len(ua), 65536):
            sl = slice(s, s + 65536)
            met_sh[sl] = np.log1p(np.asarray(G_met[ua[sl]].multiply(G_met[ub[sl]]).sum(1)).ravel().astype(np.float32))
        null_c = np.abs(_cdot(G_zn, G_zn, ua, ub))
        # In S v = 0, |cos| -> 1 means rigid 1-D linear series chain (blocking A already blocks B -> buffering);
        # intermediate nullspace coupling + shared metabolite pool indicates parallel bypass rerouting.
        bypass = met_sh + 0.8 * null_c - 1.5 * np.maximum(null_c - 0.85, 0.0) * 6.0
        raw = gpr_sc + 0.35 * bypass
        return np.where(ok, raw, np.nan).astype(np.float32)

    def score_all(self, query: pl.DataFrame) -> dict[str, np.ndarray]:
        n = len(query)
        out = {k: np.zeros(n, dtype=np.float64) for k in META}
        parts = query.with_row_index("_r").partition_by("species", as_dict=True)
        for sp_key in sorted(parts, key=lambda k: k[0] if isinstance(k, tuple) else k):
            sp_n = str(sp_key[0] if isinstance(sp_key, tuple) else sp_key)
            sub = parts[sp_key]
            idx = sub["_r"].to_numpy()
            if sp_n not in self.g2i:
                continue
            g2s, Gs = self.g2i[sp_n], len(self.genes[sp_n])
            ia = np.fromiter((g2s.get(g, -1) for g in sub["gene_a"]), np.int32, sub.height)
            ib = np.fromiter((g2s.get(g, -1) for g in sub["gene_b"]), np.int32, sub.height)
            ok, ias, ibs = (ia >= 0) & (ib >= 0), np.maximum(ia, 0), np.maximum(ib, 0)
            uk, inv = np.unique(np.minimum(ias, ibs).astype(np.int64) * Gs + np.maximum(ias, ibs).astype(np.int64), return_inverse=True)
            ua, ub = (uk // Gs).astype(np.int32), (uk % Gs).astype(np.int32)

            # 1. DAISY
            if sp_n == "human":
                u_daisy = self._human_daisy_u(ua, ub)
            else:
                h_d = self._ortho_u(sp_n, "human", ua, ub, self._human_daisy_u)
                if sp_n in self.expr_nh:
                    Ve, oe = self.expr_nh[sp_n]
                    ce = np.where(oe[ua] & oe[ub], _cdot(Ve, Ve, ua, ub), np.nan)
                    u_daisy = _wz([(ce, 1.0), (h_d, 1.0)])
                else:
                    u_daisy = h_d
            s_daisy = np.where(ok, u_daisy[inv], np.nan)

            # 2. ISLE
            if sp_n == "human":
                u_isle = self._human_isle_u(ua, ub)
                base_isle = _z(np.where(ok, u_isle[inv], np.nan))
                ccache: dict[str, int] = {}
                ctxs = sub["context"].to_list()
                for c in set(ctxs):
                    s = str(c or "")
                    ri = self.h_alias.get(s.split("|")[1].strip(), -1) if "|ACH-" in s else -1
                    for p in reversed(s.split("|")) if ri < 0 else ():
                        k1, k2 = p.strip().upper(), re.sub(r"[^A-Z0-9]", "", p.strip().upper())
                        if hits := [self.h_alias[k] for k in (k1, k2, k2[3:] if k2.startswith("NCI") and len(k2) > 4 else "") if k and k in self.h_alias]:
                            ri = hits[0]
                            break
                    ccache[c] = ri
                cr = np.fromiter((ccache[c] for c in ctxs), np.int32, sub.height)
                hcm, crs = ok & (cr >= 0), np.maximum(cr, 0)
                # ISLE clinical context rule: candidate SL pair active when at least one partner is under-expressed in c
                under_c = -np.minimum(np.where(hcm, self.E_cz[crs, ias], np.nan), np.where(hcm, self.E_cz[crs, ibs], np.nan))
                s_isle = base_isle + 0.30 * _z(under_c)
            else:
                h_i = self._ortho_u(sp_n, "human", ua, ub, self._human_isle_u)
                if sp_n in self.phylo:
                    Vp, op = self.phylo[sp_n]
                    phy = np.where(op[ua] & op[ub], _cdot(Vp, Vp, ua, ub), np.nan)
                    u_isle = _wz([(phy, 1.0), (h_i, 1.0)])
                else:
                    u_isle = h_i
                s_isle = np.where(ok, u_isle[inv], np.nan)

            # 3. Wainberg GLS
            if sp_n in self.gls_vecs:
                Vg, og = self.gls_vecs[sp_n]
                u_gls = np.where(og[ua] & og[ub], _cdot(Vg, Vg, ua, ub), np.nan)
                if sp_n != "human":
                    h_g = self._ortho_u(sp_n, "human", ua, ub, self._human_gls_u)
                    u_gls = _wz([(u_gls, 1.0), (h_g, 0.5)])
            else:
                u_gls = self._ortho_u(sp_n, "human", ua, ub, self._human_gls_u)
            s_gls = np.where(ok, u_gls[inv], np.nan)

            # 4. Metabolic FBA + Boolean GPR
            u_fba = self._fba_species_u(sp_n, ua, ub)
            if sp_n != "human":
                h_f = self._ortho_u(sp_n, "human", ua, ub, self._human_fba_u)
                u_fba = _wz([(u_fba, 1.0), (h_f, 0.5)])
            # Non-metabolic gene pairs default to neutral baseline (0.0), metabolic pairs retain signed GPR/flux score
            s_fba = np.where(ok & np.isfinite(u_fba[inv]), u_fba[inv], 0.0)

            for k_name, s_arr in (("daisy", s_daisy), ("isle", s_isle), ("wainberg_gls", s_gls), ("fba_gpr", s_fba)):
                fin = np.isfinite(s_arr)
                out[k_name][idx] = np.where(fin, s_arr, float(np.nanmedian(s_arr)) if fin.any() else 0.0)
        return out


def main() -> None:
    args = reference_args(controls=True)
    suite = SymbolicBaselineSuite()
    for key, split, _, _, te in reference_folds(args):
        query = te.select("gene_a", "gene_b", "species", "context", "row_id")
        all_preds = suite.score_all(query)
        for name, pred in all_preds.items():
            fam, yr, pap, nts = META[name]
            frame = te.select("row_id").with_columns(pl.Series("pred", pred))
            if args.save_preds_dir:
                frame.write_parquet(args.save_preds_dir / f"{name}_{key}_{args.split}_preds.parquet")
            res = evaluate_df(te, frame, split_name=split)
            save_result(name, res, family=fam, year=yr, paper=pap, notes=nts, track=key, uses_text_fm=False)
            hl = res["headline"]
            print(
                f"  [{key:8s}] {name:16s} | SL={_fmt_num(hl.get('sl_score'), '.4f')} | "
                f"Path={_fmt_num(hl.get('pathway'), '.4f')} Pol={_fmt_num(hl.get('polarity'), '.4f')} "
                f"Ctx={_fmt_num(hl.get('context'), '.4f')} Para={_fmt_num(hl.get('paralog'), '.4f')} | "
                f"RawAUC={_fmt_num(hl.get('auroc'), '.4f')} Lift1%={_fmt_num(hl.get('lift_1pct'), '.2f')}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
