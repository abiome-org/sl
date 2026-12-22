"""CliffSL: Symbolic viability-cliff, direct-recoil, anti-masking socket, and stoichiometry model.

Models synthetic lethality through explicit physical equations with zero neural layers and zero GO/text:
1. Cis-residualized dual-tail viability cliffs: removes target gene B's cis-(E_B, CN_B) self-effect before
   contracting lineage-residualized depletion hinges against leaky knockout lethality, plus GLS co-essentiality.
2. Direct single-deletion recoil & stress panels: asymmetric compensatory upregulation X[delta_A, B] and
   QR-whitened single-perturbation profiles across metabolic, chemical-genomic, proteome, and deleteome assays.
3. WGD-aware 3rd-paralog isolation, anti-masking 2-hop PPI sockets, target-cell stoichiometric dosage symmetry +
   physiological quantile coordination (-|z_A(c) - z_B(c)|), and orthogroup-CV CMA-ES calibration of physical constants.
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp
from cliff_sl.cma import CompiledSLBEvaluator, cma_es

from sl.data import DATA_DIR, human_cell_alias_map, load_families, load_orthologs

HUMAN_PARAM_SPEC: tuple[tuple[str, float, float, float], ...] = (
    ("w_ec_mx",       1.00, 0.70, 1.45),
    ("w_ec_mn",       0.70, 0.45, 1.05),
    ("w_hg_mx",       1.00, 0.70, 1.45),
    ("w_cc_mx",       0.60, 0.40, 0.90),
    ("w_p24_mx",      0.60, 0.40, 0.90),
    ("w_coess",       0.60, 0.35, 0.65),
    ("w_sap",         0.80, 0.60, 1.25),
    ("w_esmc",        0.60, 0.45, 0.95),
    ("alpha_plm_c3",  0.65, 0.50, 0.90),
    ("w_sock",        0.40, 0.25, 0.70),
    ("alpha_ser_cpx", 1.50, 1.10, 2.10),
    ("w_para",        2.50, 2.00, 3.20),
    ("alpha_act_c3",  0.50, 0.38, 0.72),
)
HUMAN_X0 = np.array([p[1] for p in HUMAN_PARAM_SPEC], dtype=np.float64)
HUMAN_LO = np.array([p[2] for p in HUMAN_PARAM_SPEC], dtype=np.float64)
HUMAN_HI = np.array([p[3] for p in HUMAN_PARAM_SPEC], dtype=np.float64)

SCER_W0 = (1.0, 1.0, 0.6, 0.8, 0.7, 0.6, 0.6, 0.7, 1.0, 1.0, 0.8, 0.9, 0.5)
SCER_X0 = np.array([*SCER_W0, 1.50], dtype=np.float64)
SCER_LO = np.array([*(0.50 * w for w in SCER_W0), 0.50], dtype=np.float64)
SCER_HI = np.array([*(1.70 * w for w in SCER_W0), 3.50], dtype=np.float64)


# Intentional batch-level transductive standardization (median/std computed over the query split).
# Pair scores depend on the query batch composition and collapse to zero when fewer than 4 finite entries are present.
def _z(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    f = np.isfinite(x)
    if int(f.sum()) < 4:
        return np.zeros_like(x, dtype=np.float32)
    med, sd = float(np.median(x[f])), float(np.std(x[f]))
    return np.where(f, np.clip((x - med) / max(sd, 1e-8), -clip, clip), 0.0).astype(np.float32)


def _prep_ch(arr: np.ndarray, clip: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    f = np.isfinite(arr)
    if int(f.sum()) < 4 or (sd := float(np.std(arr[f]))) < 1e-8:
        return np.zeros_like(arr, dtype=np.float32), np.zeros_like(arr, dtype=np.float32)
    return np.where(f, np.clip((arr - float(np.median(arr[f]))) / sd, -clip, clip), 0.0).astype(np.float32), f.astype(np.float32)


def _wz(items: list[tuple[np.ndarray, float]], clip: float = 5.0, tau: float = 1.5) -> np.ndarray:
    n = len(items[0][0])
    num, den = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    for arr, w in items:
        f = np.isfinite(arr)
        if w != 0.0 and int(f.sum()) >= 4 and (sd := float(np.std(arr[f]))) >= 1e-8:
            num += np.where(f, np.clip((arr - float(np.median(arr[f]))) / sd, -clip, clip) * float(w), 0.0).astype(np.float32)
            den += np.where(f, abs(float(w)), 0.0).astype(np.float32)
    return np.where(den > 0, num / (den + float(tau)), np.nan).astype(np.float32)


def _col_z(X: np.ndarray, clip: float = 5.0) -> np.ndarray:
    fin, Xf = np.isfinite(X), np.where(np.isfinite(X), X, 0.0)
    cnt = np.maximum(fin.sum(0, keepdims=True), 1)
    Xc = np.where(fin, Xf - Xf.sum(0, keepdims=True) / cnt, 0.0)
    return np.where(fin, np.clip(Xc / np.sqrt(np.maximum((Xc * Xc).sum(0, keepdims=True) / cnt, 1e-6)), -clip, clip), np.nan).astype(np.float32)


def _unit(X: np.ndarray) -> np.ndarray:
    Xz = np.nan_to_num(_col_z(X), nan=0.0)
    return (Xz / np.maximum(np.linalg.norm(Xz, axis=0, keepdims=True), 1e-6)).astype(np.float32)


def _lin_resid(X: np.ndarray, lins: np.ndarray) -> np.ndarray:
    out, fin = np.full_like(X, np.nan), np.isfinite(X)
    for lin in np.unique(lins):
        m = lins == lin
        s, fs = X[m], fin[m]
        out[m] = np.where(fs, s - (np.where(fs, s, 0.0).sum(0) / np.maximum(fs.sum(0), 1))[None, :], np.nan)
    return out


def _qr_whiten(X: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    obs, Xn = np.isfinite(X).sum(0) >= max(3, min(10, X.shape[0] // 5)), _unit(X)
    if min(Xn.shape) <= k + 8:
        return Xn.T.astype(np.float32), obs
    q, _ = np.linalg.qr(Xn @ np.random.default_rng(0).standard_normal((Xn.shape[1], k + 8)).astype(np.float32))
    q, _ = np.linalg.qr(Xn @ (Xn.T @ q))
    u = q @ np.linalg.svd(q.T @ Xn, full_matrices=False)[0][:k].T
    return _unit(Xn - u @ (u.T @ Xn)).T.astype(np.float32), obs


def _cdot(A: np.ndarray, B: np.ndarray, ia: np.ndarray, ib: np.ndarray, ch: int = 16384) -> np.ndarray:
    out = np.empty(len(ia), dtype=np.float32)
    for s in range(0, len(ia), ch):
        out[s : s + ch] = np.einsum("ij,ij->i", A[ia[s : s + ch]], B[ib[s : s + ch]])
    return out


def _top_k(M: np.ndarray, obs: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    ti, ts, val = np.full((len(M), k), -1, dtype=np.int32), np.zeros((len(M), k), dtype=np.float32), np.flatnonzero(obs)
    if len(val) <= k + 1:
        return ti, ts
    Ev = M[val]
    for s in range(0, len(val), 1024):
        rg = val[s : s + 1024]
        S = M[rg] @ Ev.T
        for loc in range(len(rg)):
            S[loc, s + loc] = -2.0
        p = np.argpartition(S, -k, axis=1)[:, -k:]
        ps = np.take_along_axis(S, p, axis=1)
        o = np.argsort(-ps, axis=1)
        ti[rg], ts[rg] = val[np.take_along_axis(p, o, axis=1)], np.take_along_axis(ps, o, axis=1)
    return ti, ts


def _align(M: np.ndarray, c_genes: list[str], g2i: dict[str, int], G: int, r_ids: list[str] | None = None, r2i: dict[str, int] | None = None, R: int | None = None) -> np.ndarray:
    cs, cd, sc = [], [], set()
    for j, g in enumerate(c_genes):
        if (c := g2i.get(str(g))) is not None and c not in sc:
            sc.add(c)
            cs.append(j)
            cd.append(c)
    if r_ids is None or r2i is None:
        out = np.full((M.shape[0], G), np.nan, dtype=np.float32)
        if cs:
            out[:, np.asarray(cd, dtype=np.int64)] = M[:, np.asarray(cs, dtype=np.int64)]
        return out
    out, rs, rd, sr = np.full((int(R or 0), G), np.nan, dtype=np.float32), [], [], set()
    for i, a in enumerate(r_ids):
        if (r := r2i.get(str(a))) is not None and r not in sr:
            sr.add(r)
            rs.append(i)
            rd.append(r)
    if rs and cs:
        out[np.ix_(np.asarray(rd), np.asarray(cd))] = M[np.asarray(rs)][:, np.asarray(cs)]
    return out


def _og_folds(df: pl.DataFrame, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    pos = df.filter(pl.col("gi_class") == 1)
    og_counts: dict[str, int] = {}
    for col in ("og_a", "og_b"):
        for og in df[col].unique().to_list():
            if og is not None:
                og_counts.setdefault(str(og), 0)
        for og, cnt in pos.group_by(col).len().iter_rows():
            if og is not None:
                og_counts[str(og)] = og_counts.get(str(og), 0) + int(cnt)
    ogs = sorted(og_counts)
    tie = np.random.default_rng(seed).random(len(ogs))
    fload, fsize, og2f = [0] * k, [0] * k, {}
    for idx_o in sorted(range(len(ogs)), key=lambda i: (-og_counts[ogs[i]], tie[i])):
        og = ogs[idx_o]
        bf = min(range(k), key=lambda f: (fload[f], fsize[f]))
        og2f[og] = bf
        fload[bf] += og_counts[og]
        fsize[bf] += 1
    fa = np.array([og2f.get(str(x), -1) for x in df["og_a"].to_list()], dtype=np.int32)
    fb = np.array([og2f.get(str(x), -1) for x in df["og_b"].to_list()], dtype=np.int32)
    return fa, fb


class CliffSL:
    """Multi-species symbolic viability-cliff, direct-recoil, and stoichiometric capacity estimator."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.d, self.fams, self._st, fdir = data_dir, load_families(), {}, data_dir / "features"
        self._train_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._feat = {
            "dia": pl.read_parquet(fdir / "paralog_diamond.parquet", columns=["species", "gene_a", "gene_b", "ident_global", "bsr_min"])
            .select(["species", "gene_a", "gene_b", pl.max_horizontal(pl.col("ident_global").fill_null(0.0), pl.col("bsr_min").fill_null(0.0)).alias("v")])
            .partition_by("species", as_dict=True),
            "ens": pl.read_parquet(fdir / "paralog_ensembl.parquet", columns=["species", "gene_a", "gene_b", "identity_a", "identity_b", "wgd_pair", "gene_split"])
            .filter(~pl.col("gene_split").fill_null(False))
            .select(["species", "gene_a", "gene_b", (0.5 * (pl.col("identity_a").fill_null(0.0) + pl.col("identity_b").fill_null(0.0)) * (1.0 + 0.25 * pl.col("wgd_pair").fill_null(False).cast(pl.Float32))).alias("v")])
            .partition_by("species", as_dict=True),
            "cpx": pl.read_parquet(fdir / "complexes.parquet", columns=["species", "gene_id", "term"]).partition_by("species", as_dict=True),
            "ppi": pl.read_parquet(fdir / "ppi_physical_union_v3.parquet", columns=["species", "gene_a", "gene_b"]).partition_by("species", as_dict=True),
        }
        self.ortho: dict[tuple[str, str], dict[str, list[str]]] = {}
        for sa, ga, sb, gb in load_orthologs().select("species_a", "gene_a", "species_b", "gene_b").iter_rows():
            self.ortho.setdefault((sa, sb), {}).setdefault(ga, []).append(gb)
            self.ortho.setdefault((sb, sa), {}).setdefault(gb, []).append(ga)
        self._init_human()
        self._init_nonhuman()

    def _part(self, key: str, species: str) -> pl.DataFrame | None:
        return self._feat[key].get((species,), self._feat[key].get(species))

    def _struct(self, species: str) -> dict[str, Any]:
        if species in self._st:
            return self._st[species]
        gs = sorted(set(self.fams.filter(pl.col("species") == species)["gene"].to_list())) or sorted(
            set(pl.scan_parquet(self.d / "features/plm_esmc_6b.parquet").filter(pl.col("species") == species).select("gene_id").collect()["gene_id"].to_list())
        )
        g2i, G, plms = {g: i for i, g in enumerate(gs)}, len(gs), {}
        for key, fn in (("esmc", "plm_esmc_6b.parquet"), ("sap", "plm_saprot_1b.parquet")):
            df = pl.scan_parquet(self.d / "features" / fn).filter(pl.col("species") == species).select(["gene_id", "mean"]).collect()
            if df.height:
                M, obs = np.zeros((G, len(df["mean"][0])), dtype=np.float32), np.zeros(G, dtype=bool)
                for gid, v in zip(df["gene_id"].to_list(), df["mean"].to_list()):
                    if (gi := g2i.get(str(gid))) is not None and v is not None and (n := float(np.linalg.norm(a := np.asarray(v, dtype=np.float32)))) > 1e-8:
                        M[gi], obs[gi] = a / n, True
                plms[key] = (M, obs, *_top_k(M, obs, 8))

        hrs, hcs, hvs = [], [], []
        for key in ("dia", "ens"):
            if (df := self._part(key, species)) is not None and df.height:
                ia = np.fromiter((g2i.get(str(x), -1) for x in df["gene_a"]), np.int32, df.height)
                ib = np.fromiter((g2i.get(str(x), -1) for x in df["gene_b"]), np.int32, df.height)
                v = np.where((vr := df["v"].to_numpy().astype(np.float32)) > 1.5, vr / 100.0, vr)
                mk = (ia >= 0) & (ib >= 0) & (ia != ib) & (v > 0)
                hrs.extend([ia[mk], ib[mk]])
                hcs.extend([ib[mk], ia[mk]])
                hvs.extend([v[mk], v[mk]])
        H = sp.csr_matrix((np.concatenate(hvs) if hvs else np.empty(0, np.float32), (np.concatenate(hrs) if hrs else np.empty(0, np.int32), np.concatenate(hcs) if hcs else np.empty(0, np.int32))), shape=(G, G))
        h_coo = sp.triu(H, k=1).tocoo()
        ho = np.argsort(hk := h_coo.row.astype(np.int64) * G + h_coo.col.astype(np.int64))
        ht4_v, ht4_i = np.zeros((G, 4), dtype=np.float32), np.full((G, 4), -1, dtype=np.int32)
        for gi in range(G):
            if (e := H.indptr[gi + 1]) > (s := H.indptr[gi]):
                top = np.argsort(-(vg := H.data[s:e]))[:4]
                ht4_v[gi, : len(top)], ht4_i[gi, : len(top)] = vg[top], H.indices[s:e][top]

        cpx_keys = np.empty(0, dtype=np.int64)
        if (cpx := self._part("cpx", species)) is not None and cpx.height:
            t2i = {t: i for i, t in enumerate(sorted(set(cpx["term"].to_list())))}
            if pairs := [(g2i[str(g)], t2i[t]) for g, t in zip(cpx["gene_id"], cpx["term"]) if str(g) in g2i]:
                cr, cc = zip(*pairs)
                cm = sp.csr_matrix((np.ones(len(cr), np.float32), (cr, cc)), shape=(G, len(t2i)))
                cc_coo = sp.triu(cm @ cm.T, k=1).tocoo()
                cpx_keys = np.sort(cc_coo.row.astype(np.int64) * G + cc_coo.col.astype(np.int64))

        pr, pc = np.empty(0, np.int32), np.empty(0, np.int32)
        if (ppi := self._part("ppi", species)) is not None and ppi.height:
            ia = np.fromiter((g2i.get(str(x), -1) for x in ppi["gene_a"]), np.int32, ppi.height)
            ib = np.fromiter((g2i.get(str(x), -1) for x in ppi["gene_b"]), np.int32, ppi.height)
            mk = (ia >= 0) & (ib >= 0) & (ia != ib)
            pr, pc = np.concatenate([ia[mk], ib[mk]]), np.concatenate([ib[mk], ia[mk]])
        A_ppi = sp.csr_matrix((np.ones(len(pr), dtype=np.float32), (pr, pc)), shape=(G, G))
        if A_ppi.nnz:
            A_ppi.data[:] = 1.0
        deg = np.asarray(A_ppi.sum(1)).ravel()
        B_aa = (A_ppi @ sp.diags(1.0 / np.sqrt(np.maximum(np.log1p(deg), 1.0)))).tocsr()
        self._st[species] = {"genes": gs, "g2i": g2i, "G": G, "plms": plms, "h_keys": hk[ho], "h_vals": h_coo.data[ho].astype(np.float32), "ht4_i": ht4_i, "ht4_v": ht4_v, "cpx_keys": cpx_keys, "B_aa": B_aa, "deg": deg}
        return self._st[species]

    def _score_struct_u(self, st: dict[str, Any], uk: np.ndarray, ua: np.ndarray, ub: np.ndarray) -> dict[str, np.ndarray]:
        res: dict[str, np.ndarray] = {}
        for key in ("esmc", "sap"):
            if key not in st["plms"]:
                res[f"{key}_raw"] = res[f"{key}_c3"] = res[key] = np.full(len(ua), np.nan, dtype=np.float32)
            else:
                M, obs, ti, ts = st["plms"][key]
                c3 = np.maximum(np.where(ti[ua, 0] != ub, ts[ua, 0], ts[ua, 1]), np.where(ti[ub, 0] != ua, ts[ub, 0], ts[ub, 1]))
                ok_p = obs[ua] & obs[ub]
                raw_p = np.where(ok_p, _cdot(M, M, ua, ub), np.nan).astype(np.float32)
                c3_p = np.where(ok_p, np.maximum(c3, 0.0), np.nan).astype(np.float32)
                res[f"{key}_raw"], res[f"{key}_c3"], res[key] = raw_p, c3_p, raw_p - 0.65 * c3_p
        hk, hv, ck, B_aa, ht4_i, ht4_v = st["h_keys"], st["h_vals"], st["cpx_keys"], st["B_aa"], st["ht4_i"], st["ht4_v"]
        hab = np.where(hk[p := np.minimum(np.searchsorted(hk, uk), len(hk) - 1)] == uk, hv[p], 0.0) if len(hk) else np.zeros(len(ua), dtype=np.float32)
        same_cpx = (ck[np.minimum(np.searchsorted(ck, uk), len(ck) - 1)] == uk).astype(np.float32) if len(ck) else np.zeros(len(ua), dtype=np.float32)
        aa = np.zeros(len(ua), dtype=np.float32)
        for s in range(0, len(ua), 65536):
            aa[s : s + 65536] = np.log1p(np.asarray(B_aa[ua[s : s + 65536]].multiply(B_aa[ub[s : s + 65536]]).sum(1)).ravel().astype(np.float32))
        hc3 = np.maximum(np.where(ht4_i[ua, 0] != ub, ht4_v[ua, 0], ht4_v[ua, 1]), np.where(ht4_i[ub, 0] != ua, ht4_v[ub, 0], ht4_v[ub, 1]))
        has_net = ((st["deg"][ua] > 0) & (st["deg"][ub] > 0)) | (same_cpx > 0)
        res.update(hab=hab, same_cpx=same_cpx, aa=aa, has_net=has_net, seq_iso=np.where(hab > 0, hab - 0.5 * hc3, np.nan), sock=np.where(has_net, aa - 1.5 * same_cpx * (hab < 0.20).astype(np.float32), np.nan))
        return res

    def _init_human(self) -> None:
        st = self._struct("human")
        g2i, G = st["g2i"], st["G"]
        dm_obs, dm_var = pl.read_parquet(self.d / "outcomes/depmap_26q1/obs.parquet"), pl.read_parquet(self.d / "outcomes/depmap_26q1/var.parquet")
        dm_achs = dm_obs["ModelID"].to_list()
        with np.load(self.d / "x0_human.npz", allow_pickle=True) as x0:
            x0_achs = [str(s) for s in x0["ids"]]
            achs = sorted(set(dm_achs) & set(x0_achs))
            a2r, C = {a: i for i, a in enumerate(achs)}, len(achs)
            self.E_raw = _align(x0["expression_values"].astype(np.float32), [str(s) for s in x0["expression_genes"]], g2i, G, x0_achs, a2r, C)
            CN_raw = _align(x0["copy_number_values"].astype(np.float32), [str(s) for s in x0["copy_number_genes"]], g2i, G, x0_achs, a2r, C)
        lins, self.h_alias = np.array([str(dict(zip(dm_achs, dm_obs["OncotreeLineage"].to_list())).get(a, "UNK")) for a in achs]), human_cell_alias_map(a2r)
        D26_raw = _align(np.load(self.d / "outcomes/depmap_26q1/X.npy").astype(np.float32), dm_var["gene"].to_list(), g2i, G, dm_achs, a2r, C)
        o24, v24 = pl.read_parquet(self.d / "outcomes/depmap_24q4/obs.parquet"), pl.read_parquet(self.d / "outcomes/depmap_24q4/var.parquet")
        D24_raw = _align(-np.load(self.d / "outcomes/depmap_24q4/layer_dependency.npy").astype(np.float32), v24["gene"].to_list(), g2i, G, o24["ModelID"].to_list(), a2r, C)
        self.E_obs, self.CN_obs, self.D26_obs, self.D24_obs = (np.isfinite(X).sum(0) >= 15 for X in (self.E_raw, CN_raw, D26_raw, D24_raw))
        Ez, Cz = np.nan_to_num(_col_z(self.E_raw), nan=0.0), np.nan_to_num(_col_z(CN_raw), nan=0.0)

        def _cis(D: np.ndarray) -> np.ndarray:
            f = np.isfinite(Dz := _col_z(D))
            Df, en2 = np.where(f, Dz, 0.0), np.maximum((Ez * Ez * f).sum(0, keepdims=True), 1.0)
            D1, Co = np.where(f, Df - ((Df * Ez).sum(0, keepdims=True) / en2) * Ez, 0.0), np.where(f, Cz - ((Cz * Ez * f).sum(0, keepdims=True) / en2) * Ez, 0.0)
            return np.where(f, D1 - ((D1 * Co).sum(0, keepdims=True) / np.maximum((Co * Co).sum(0, keepdims=True), 1.0)) * Co, np.nan).astype(np.float32)

        D26c, D24c = _cis(D26_raw), _cis(D24_raw)
        del D26_raw, D24_raw
        self.E_l, self.C_l, self.D26c_l, self.D24c_l = (_unit(_lin_resid(X, lins)).T for X in (self.E_raw, CN_raw, D26c, D24c))
        del CN_raw, D24c
        Ez_l, Dl_z = np.nan_to_num(_col_z(_lin_resid(self.E_raw, lins)), nan=0.0), np.nan_to_num(_col_z(_lin_resid(D26c, lins)), nan=0.0)
        Elo, Ehi = np.maximum(-Ez_l - 0.8, 0.0), np.maximum(Ez_l - 0.8, 0.0)
        self.E_hg = ((Elo / np.maximum(Elo.sum(0, keepdims=True), 1.0)) - 0.5 * (Ehi / np.maximum(Ehi.sum(0, keepdims=True), 1.0))).T.astype(np.float32)
        self.D_ng = (-0.5 * Dl_z + np.maximum(-Dl_z - 0.3, 0.0) - 0.25 * np.maximum(Dl_z - 0.8, 0.0)).T.astype(np.float32)

        Dz_s = np.nan_to_num(_col_z(D26c[:, self.D26_obs]), nan=0.0)
        Dz_s /= np.maximum(Dz_s.std(1, keepdims=True), 1e-4)
        cov = (Dz_s @ Dz_s.T) / float(Dz_s.shape[1])
        ev, u = np.linalg.eigh(0.85 * cov + 0.15 * (float(np.trace(cov)) / C) * np.eye(C, dtype=np.float32))
        Dg = ((u * (1.0 / np.sqrt(np.maximum(ev, 1e-5)))[None, :]) @ u.T).astype(np.float32) @ np.nan_to_num(_col_z(D26c), nan=0.0)
        del D26c
        self.D_gls, self.E_cz = (Dg / np.maximum(np.linalg.norm(Dg, axis=0, keepdims=True), 1e-6)).T.astype(np.float32), _col_z(self.E_raw)
        self.E_pan = np.where((ef := np.isfinite(self.E_raw)).any(0), np.where(ef, self.E_raw, 0.0).sum(0) / np.maximum(ef.sum(0), 1), 0.0).astype(np.float32)
        gc.collect()

    def _init_nonhuman(self) -> None:
        def _panel(rdir: str, g2i: dict[str, int], G: int) -> tuple[np.ndarray, np.ndarray]:
            vg, X = pl.read_parquet(self.d / f"outcomes/{rdir}/var.parquet")["gene"].to_list(), np.load(self.d / f"outcomes/{rdir}/X.npy").astype(np.float32)
            return _qr_whiten(_align(X, vg, g2i, G), 5)

        def _recoil(rdir: str, g2i: dict[str, int], G: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
            obs, var = pl.read_parquet(self.d / f"outcomes/{rdir}/obs.parquet"), pl.read_parquet(self.d / f"outcomes/{rdir}/var.parquet")["gene"].to_list()
            Xz = _col_z(X := np.load(self.d / f"outcomes/{rdir}/X.npy").astype(np.float32))
            grp: dict[int, list[int]] = {}
            for ri, (ga, gb) in enumerate(zip(obs["gene_a"].to_list(), obs["gene_b"].to_list() if "gene_b" in obs.columns else [None] * len(obs))):
                if ga and gb is None and str(ga) in g2i:
                    grp.setdefault(g2i[str(ga)], []).append(ri)
            V, o, rmap, rows_z = np.zeros((G, X.shape[1]), dtype=np.float32), np.zeros(G, dtype=bool), np.full(G, -1, dtype=np.int32), []
            for ir, (gi, rl) in enumerate(sorted(grp.items())):
                sx, sxz = X[rl], Xz[rl]
                xf, xfz = np.isfinite(sx), np.isfinite(sxz)
                v = np.where(xf.any(0), np.where(xf, sx, 0.0).sum(0) / np.maximum(xf.sum(0), 1), 0.0).astype(np.float32)
                if (n := float(np.linalg.norm(v := v - v.mean()))) > 1e-6:
                    V[gi], o[gi] = v / n, True
                rmap[gi] = ir
                rows_z.append(np.where(xfz.any(0), np.where(xfz, sxz, 0.0).sum(0) / np.maximum(xfz.sum(0), 1), np.nan))
            cmap = np.full(G, -1, dtype=np.int32)
            for ci, g in enumerate(var):
                if (gi := g2i.get(str(g))) is not None and cmap[gi] < 0:
                    cmap[gi] = ci
            return (V, o), (np.asarray(rows_z, dtype=np.float32), rmap, cmap)

        def _row_expr(fn: str, sp_n: str, col: str, g2i: dict[str, int], G: int) -> tuple[np.ndarray, np.ndarray]:
            df = pl.scan_parquet(self.d / f"features/{fn}").filter(pl.col("species") == sp_n).collect()
            V, o = np.zeros((G, len(df[col][0])), dtype=np.float32), np.zeros(G, dtype=bool)
            for gid, vec in zip(df["gene_id"].to_list(), df[col].to_list()):
                if (gi := g2i.get(str(gid))) is not None and (n := float(np.linalg.norm(a := np.asarray(vec, dtype=np.float32) - np.mean(vec)))) > 1e-6:
                    V[gi], o[gi] = a / n, True
            return V, o

        stc, stp, stb = self._struct("scer"), self._struct("spom"), self._struct("bsub")
        g2c, Gc, g2p, Gp, g2b, Gb = stc["g2i"], stc["G"], stp["g2i"], stp["G"], stb["g2i"], stb["G"]
        with np.load(self.d / "evoatlas/work/y1000/y1000_matrices.npz") as yz:
            My = _align(yz["Y_rel"].astype(np.float32), json.loads((self.d / "evoatlas/work/y1000/y1000_meta.json").read_text())["genes"], g2c, Gc)
        kem_vo, self.kem_dir = _recoil("kemmeren2014_deleteome", g2c, Gc)
        oez_vo, self.oez_dir = _recoil("oeztuerk2022_pombe_proteome", g2p, Gp)
        self.scer_core = [(_unit(My).T, np.isfinite(My).sum(0) >= 10, 1.0), (*_panel("yeastphenome_haphom", g2c, Gc), 1.0), (*_panel("hillenmeyer2008_chemgen", g2c, Gc), 0.6), (*_row_expr("expr_scer_chemostat.parquet", "scer", "log2_ratio", g2c, Gc), 0.8), (*kem_vo, 0.7), (*_panel("kemmeren2014_deleteome", g2c, Gc), 0.6)]
        self.scer_panels = [*self.scer_core, (*_panel("yeastphenome_het", g2c, Gc), 0.6)]
        self.spom_panels = [(*_panel("rodriguezlopez2023_phenomics", g2p, Gp), 1.0), (*_panel("spom_kinase_deletions_nitrogen", g2p, Gp), 0.8), (*oez_vo, 1.5), (*_panel("oeztuerk2022_pombe_proteome", g2p, Gp), 0.8), (*_row_expr("expr_spom_cellcycle.parquet", "spom", "log2_ratio", g2p, Gp), 0.7)]
        self.bsub_panels = [(*_row_expr("expr_bsub_growth.parquet", "bsub", "signal", g2b, Gb), 0.6)]
        gc.collect()

    @staticmethod
    def _dir_u(dir_tup: tuple[np.ndarray, np.ndarray, np.ndarray], ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        Rm, rmap, cmap = dir_tup
        ra, rb, ca, cb = rmap[ua], rmap[ub], cmap[ua], cmap[ub]
        v1 = np.where((ra >= 0) & (cb >= 0), Rm[np.maximum(ra, 0), np.maximum(cb, 0)], np.nan)
        v2 = np.where((rb >= 0) & (ca >= 0), Rm[np.maximum(rb, 0), np.maximum(ca, 0)], np.nan)
        f1, f2 = np.isfinite(v1), np.isfinite(v2)
        return np.where(f1 & f2, 0.5 * (v1 + v2), np.where(f1, v1, v2)).astype(np.float32)

    def _human_core_u(self, uk: np.ndarray, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        del uk
        def _as(A: np.ndarray, Ao: np.ndarray, B: np.ndarray, Bo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            o1, o2 = Ao[ua] & Bo[ub], Ao[ub] & Bo[ua]
            s1, s2 = np.where(o1, _cdot(A, B, ua, ub), np.nan), np.where(o2, _cdot(A, B, ub, ua), np.nan)
            return np.where(o1 & o2, np.maximum(s1, s2), np.where(o1, s1, s2)), np.where(o1 & o2, np.minimum(s1, s2), np.where(o1, s1, s2))

        ec_mx, ec_mn = _as(self.E_l, self.E_obs, self.D26c_l, self.D26_obs)
        hg_mx, _ = _as(self.E_hg, self.E_obs, self.D_ng, self.D26_obs)
        return _wz([(ec_mx, 1.0), (ec_mn, 0.8), (hg_mx, 1.0)])

    def _scer_core_u(self, uk: np.ndarray, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        del uk
        return _wz([*[(np.where(o[ua] & o[ub], _cdot(V, V, ua, ub), np.nan), w) for V, o, w in self.scer_core], (self._dir_u(self.kem_dir, ua, ub), 0.7)])

    def _ortho_u(self, tgt_sp: str, src_sp: str, ua: np.ndarray, ub: np.ndarray, fn_u: Any) -> np.ndarray:
        tgt_st, src_st, mp = self._struct(tgt_sp), self._struct(src_sp), self.ortho.get((tgt_sp, src_sp), {})
        Gs, otab = src_st["G"], np.full((tgt_st["G"], 2), -1, dtype=np.int32)
        for gi, g in enumerate(tgt_st["genes"]):
            hits = [src_st["g2i"][sg] for sg in mp.get(g, ()) if sg in src_st["g2i"]][:2]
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
        sc, rc = fn_u(uk, (uk // Gs).astype(np.int32), (uk % Gs).astype(np.int32))[inv], np.concatenate(ar)
        fin, sums, cnts = np.isfinite(sc), np.zeros(len(ua), dtype=np.float64), np.zeros(len(ua), dtype=np.int32)
        np.add.at(sums, rc[fin], sc[fin].astype(np.float64))
        np.add.at(cnts, rc[fin], 1)
        return np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan).astype(np.float32)

    def _extract_human_basis(self, sub: pl.DataFrame) -> dict[str, Any]:
        st = self._struct("human")
        g2i, G = st["g2i"], st["G"]
        ia = np.fromiter((g2i.get(g, -1) for g in sub["gene_a"]), np.int32, sub.height)
        ib = np.fromiter((g2i.get(g, -1) for g in sub["gene_b"]), np.int32, sub.height)
        ok, ias, ibs = (ia >= 0) & (ib >= 0), np.maximum(ia, 0), np.maximum(ib, 0)
        uk, inv = np.unique(np.minimum(ias, ibs).astype(np.int64) * G + np.maximum(ias, ibs).astype(np.int64), return_inverse=True)
        ua, ub = (uk // G).astype(np.int32), (uk % G).astype(np.int32)

        def _as(A: np.ndarray, Ao: np.ndarray, B: np.ndarray, Bo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            o1, o2 = Ao[ua] & Bo[ub], Ao[ub] & Bo[ua]
            s1, s2 = np.where(o1, _cdot(A, B, ua, ub), np.nan), np.where(o2, _cdot(A, B, ub, ua), np.nan)
            return np.where(o1 & o2, np.maximum(s1, s2), np.where(o1, s1, s2)), np.where(o1 & o2, np.minimum(s1, s2), np.where(o1, s1, s2))

        ec_mx, ec_mn = _as(self.E_l, self.E_obs, self.D26c_l, self.D26_obs)
        hg_mx, _ = _as(self.E_hg, self.E_obs, self.D_ng, self.D26_obs)
        cc_mx, _ = _as(self.C_l, self.CN_obs, self.D26c_l, self.D26_obs)
        p24_mx, _ = _as(self.E_l, self.E_obs, self.D24c_l, self.D24_obs)
        coess = np.where(self.D26_obs[ua] & self.D26_obs[ub], _cdot(self.D_gls, self.D_gls, ua, ub), np.nan)
        s_u = self._score_struct_u(st, uk, ua, ub)

        st_pairs = [_prep_ch(a) for a in (ec_mx, ec_mn, hg_mx, cc_mx, p24_mx, coess)]
        Z_ST = np.column_stack([p[0] for p in st_pairs]).astype(np.float32)
        F_ST = np.column_stack([p[1] for p in st_pairs]).astype(np.float32)

        ccache: dict[Any, int] = {}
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

        ea_c, eb_c = np.where(hcm, self.E_raw[crs, ias], np.nan), np.where(hcm, self.E_raw[crs, ibs], np.nan)
        eza, ezb = np.where(hcm, self.E_cz[crs, ias], np.nan), np.where(hcm, self.E_cz[crs, ibs], np.nan)
        er_c = np.minimum(ea_c, eb_c) / (np.maximum(ea_c, eb_c) + 1.0)
        ctx_pairs = [_prep_ch(a) for a in (er_c, np.minimum(eza, ezb))]
        Z_CTX = np.column_stack([p[0] for p in ctx_pairs]).astype(np.float32)
        F_CTX = np.column_stack([p[1] for p in ctx_pairs]).astype(np.float32)

        hab_row, ht4_i, ht4_v, act_c3 = np.where(ok, s_u["hab"][inv], 0.0), st["ht4_i"], st["ht4_v"], np.zeros(sub.height, dtype=np.float32)
        if len(pm := np.flatnonzero(hab_row > 0)):
            for gs_src, gs_oth in ((ias[pm], ibs[pm]), (ibs[pm], ias[pm])):
                for sl in range(4):
                    w_g, w_h = ht4_i[gs_src, sl], ht4_v[gs_src, sl]
                    if len(vw := np.flatnonzero((w_g >= 0) & (w_g != gs_oth) & (w_h > 0))):
                        rw, wg = pm[vw], w_g[vw]
                        ew = np.maximum(np.where(hcm[rw], np.nan_to_num(self.E_raw[crs[rw], wg], nan=self.E_pan[wg]), self.E_pan[wg]), 0.0)
                        act_c3[rw] = np.maximum(act_c3[rw], w_h[vw] * (ew / (ew + 2.0)))

        return {
            "ok": ok, "inv": inv, "Z_ST": Z_ST, "F_ST": F_ST, "Z_CTX": Z_CTX, "F_CTX": F_CTX,
            "sap_raw": s_u["sap_raw"], "sap_c3": s_u["sap_c3"], "esmc_raw": s_u["esmc_raw"], "esmc_c3": s_u["esmc_c3"],
            "aa": s_u["aa"], "same_cpx": s_u["same_cpx"], "has_net": s_u["has_net"],
            "nonhom": (s_u["hab"] < 0.20).astype(np.float32), "hab_row": hab_row, "act_c3": act_c3,
        }

    @staticmethod
    def _eval_human_basis(b: dict[str, Any], theta: np.ndarray, row_mask: np.ndarray | None = None) -> np.ndarray:
        w_st = theta[:6].astype(np.float32)
        w_sap, w_esmc, a_c3, w_sock, a_ser, w_para, a_act3 = (float(x) for x in theta[6:13])

        sap_z, sap_f = _prep_ch(b["sap_raw"] - a_c3 * b["sap_c3"])
        esmc_z, esmc_f = _prep_ch(b["esmc_raw"] - a_c3 * b["esmc_c3"])
        sock_z, sock_f = _prep_ch(np.where(b["has_net"], b["aa"] - a_ser * b["same_cpx"] * b["nonhom"], np.nan))

        num_u = b["Z_ST"] @ w_st + w_sap * sap_z + w_esmc * esmc_z + w_sock * sock_z
        den_u = b["F_ST"] @ np.abs(w_st) + abs(w_sap) * sap_f + abs(w_esmc) * esmc_f + abs(w_sock) * sock_f
        st_u = np.where(den_u > 0, num_u / (den_u + 1.5), np.nan)

        # Context stoichiometry & missingness prior remain fixed (train has only 5 multi-context study clusters).
        w_c = np.array([1.0, 0.5], dtype=np.float32)
        if row_mask is None:
            base = _z(np.where(b["ok"], st_u[b["inv"]], np.nan))
            num_c, den_c = b["Z_CTX"] @ w_c, b["F_CTX"] @ np.abs(w_c)
            ctx = _z(np.where(den_c > 0, num_c / (den_c + 1.5), np.nan))
            sc = base + w_para * np.maximum(b["hab_row"] - a_act3 * b["act_c3"], 0.0) + 0.35 * ctx
        else:
            ok_m, inv_m = b["ok"][row_mask], b["inv"][row_mask]
            base = _z(np.where(ok_m, st_u[inv_m], np.nan))
            num_c, den_c = b["Z_CTX"][row_mask] @ w_c, b["F_CTX"][row_mask] @ np.abs(w_c)
            ctx = _z(np.where(den_c > 0, num_c / (den_c + 1.5), np.nan))
            sc = base + w_para * np.maximum(b["hab_row"][row_mask] - a_act3 * b["act_c3"][row_mask], 0.0) + 0.35 * ctx
        fin = np.isfinite(sc)
        return np.where(fin, sc, float(np.nanmedian(sc)) if fin.any() else 0.0)

    def _extract_scer_basis(self, sub: pl.DataFrame) -> dict[str, Any]:
        st = self._struct("scer")
        g2i, G = st["g2i"], st["G"]
        ia = np.fromiter((g2i.get(g, -1) for g in sub["gene_a"]), np.int32, sub.height)
        ib = np.fromiter((g2i.get(g, -1) for g in sub["gene_b"]), np.int32, sub.height)
        ok, ias, ibs = (ia >= 0) & (ib >= 0), np.maximum(ia, 0), np.maximum(ib, 0)
        uk, inv = np.unique(np.minimum(ias, ibs).astype(np.int64) * G + np.maximum(ias, ibs).astype(np.int64), return_inverse=True)
        ua, ub = (uk // G).astype(np.int32), (uk % G).astype(np.int32)
        s_u, h_pr = self._score_struct_u(st, uk, ua, ub), self._ortho_u("scer", "human", ua, ub, self._human_core_u)
        p_chs = [np.where(o[ua] & o[ub], _cdot(V, V, ua, ub), np.nan) for V, o, _ in self.scer_panels]
        raw_list = [*p_chs, self._dir_u(self.kem_dir, ua, ub), s_u["sock"], s_u["sap"], s_u["esmc"], s_u["seq_iso"], h_pr]
        pairs = [_prep_ch(a) for a in raw_list]
        return {"ok": ok, "inv": inv, "Z_U": np.column_stack([p[0] for p in pairs]).astype(np.float32), "F_U": np.column_stack([p[1] for p in pairs]).astype(np.float32)}

    @staticmethod
    def _eval_scer_basis(b: dict[str, Any], theta: np.ndarray, row_mask: np.ndarray | None = None) -> np.ndarray:
        w, tau = theta[:-1].astype(np.float32), float(theta[-1])
        num, den = b["Z_U"] @ w, b["F_U"] @ np.abs(w)
        u_sc = np.where(den > 0, num / (den + tau), np.nan)
        sc = np.where(b["ok"], u_sc[b["inv"]], np.nan) if row_mask is None else np.where(b["ok"][row_mask], u_sc[b["inv"][row_mask]], np.nan)
        fin = np.isfinite(sc)
        return np.where(fin, sc, float(np.nanmedian(sc)) if fin.any() else 0.0)

    def fit_params(self, train: pl.DataFrame, seed: int = 42, query_species: set[str] | None = None) -> dict[str, np.ndarray]:
        """Fit compact symbolic constants via 3-subfold orthogroup-bagged CMA-ES on powered species in `train`."""
        params: dict[str, np.ndarray] = {"human": HUMAN_X0.copy(), "scer": SCER_X0.copy()}
        for sp_name, x0, lo, hi, cap_s, extract_fn, eval_fn in (
            ("human", HUMAN_X0, HUMAN_LO, HUMAN_HI, 0.12, self._extract_human_basis, self._eval_human_basis),
            ("scer", SCER_X0, SCER_LO, SCER_HI, 0.35, self._extract_scer_basis, self._eval_scer_basis),
        ):
            if query_species is not None and sp_name not in query_species:
                continue
            sub = train.filter(pl.col("species") == sp_name)
            if sub.height == 0:
                continue
            gi = sub["gi_class"].to_numpy()
            if int((gi == 1).sum()) < 4000 or int((gi == -1).sum()) < 1500:
                continue
            fp = hashlib.blake2b(sub["row_id"].to_numpy().astype("<u8").tobytes(), digest_size=8).hexdigest()
            ckey = (sp_name, fp)
            if ckey not in self._train_cache:
                self._train_cache[ckey] = extract_fn(sub)
            basis = self._train_cache[ckey]

            fa, fb = _og_folds(sub, k=3, seed=seed)
            fold_ths = []
            for f in range(3):
                tr_mask = (fa != f) & (fb != f)
                ev_f = CompiledSLBEvaluator(sub.filter(pl.Series(tr_mask)), cap_share=cap_s)

                def _loss(
                    th: np.ndarray,
                    gen: int,
                    _b: dict[str, Any] = basis,
                    _m: np.ndarray = tr_mask,
                    _ev: CompiledSLBEvaluator = ev_f,
                    _fn: Any = eval_fn,
                ) -> float:
                    tau_s = 0.02 * max(0.0, 1.0 - gen / 16.0)
                    return -float(_ev.evaluate(_z(_fn(_b, th, _m), clip=np.inf), smooth_tau=tau_s)["sl_score"])

                fold_ths.append(cma_es(_loss, x0, lo, hi, sigma0=0.22, max_gens=20, popsize=12, seed=seed * 31 + f, l2_prior=8e-3))
            mean_th = np.mean(fold_ths, axis=0)
            # Empirical-Bayes shrinkage on targeted-library human data protects cross-library/cross-mechanism transfer.
            params[sp_name] = (0.5 * x0 + 0.5 * mean_th) if sp_name == "human" else mean_th
        return params

    def predict(self, query: pl.DataFrame, params: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Predict synthetic lethality scores strictly from `(gene_a, gene_b, species, context)`."""
        th_h = params["human"] if params and "human" in params else HUMAN_X0
        th_c = params["scer"] if params and "scer" in params else SCER_X0
        preds, parts = np.zeros(len(query), dtype=np.float64), query.with_row_index("_r").partition_by("species", as_dict=True)
        for sp_key in sorted(parts, key=lambda k: k[0] if isinstance(k, tuple) else k):
            sp_name = str(sp_key[0] if isinstance(sp_key, tuple) else sp_key)
            sub = parts[sp_key]
            idx = sub["_r"].to_numpy()
            if sp_name == "human":
                preds[idx] = _z(self._eval_human_basis(self._extract_human_basis(sub), th_h), clip=np.inf)
                continue
            if sp_name == "scer":
                preds[idx] = _z(self._eval_scer_basis(self._extract_scer_basis(sub), th_c), clip=np.inf)
                continue

            st = self._struct(sp_name)
            g2i, G = st["g2i"], st["G"]
            ia, ib = np.fromiter((g2i.get(g, -1) for g in sub["gene_a"]), np.int32, sub.height), np.fromiter((g2i.get(g, -1) for g in sub["gene_b"]), np.int32, sub.height)
            ok, ias, ibs = (ia >= 0) & (ib >= 0), np.maximum(ia, 0), np.maximum(ib, 0)
            uk, inv = np.unique(np.minimum(ias, ibs).astype(np.int64) * G + np.maximum(ias, ibs).astype(np.int64), return_inverse=True)
            ua, ub = (uk // G).astype(np.int32), (uk % G).astype(np.int32)
            s_u, h_pr = self._score_struct_u(st, uk, ua, ub), self._ortho_u(sp_name, "human", ua, ub, self._human_core_u)
            panels = {"spom": self.spom_panels, "bsub": self.bsub_panels}.get(sp_name, ())
            terms = [(np.where(o[ua] & o[ub], _cdot(V, V, ua, ub), np.nan), w) for V, o, w in panels]
            if sp_name == "spom":
                terms += [(self._dir_u(self.oez_dir, ua, ub), 0.8), (s_u["sock"], 0.4), (s_u["seq_iso"], 0.5), (h_pr, 1.0), (self._ortho_u("spom", "scer", ua, ub, self._scer_core_u), 0.8)]
            elif sp_name == "bsub":
                terms += [(s_u["esmc"], 1.0), (self._ortho_u("bsub", "scer", ua, ub, self._scer_core_u), 0.6), (h_pr, 0.4)]
            else:
                terms += [(h_pr, 1.0), (s_u["sap"], 0.6), (s_u["esmc"], 0.5), (s_u["sock"], 0.4)]
            sc = np.where(ok, _wz(terms)[inv], np.nan)
            preds[idx] = np.where(fin := np.isfinite(sc), sc, float(np.nanmedian(sc)) if fin.any() else 0.0)
        return preds
