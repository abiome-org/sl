"""Network-independent SLxGO+ data store, ANN topology approximator, and neural cross-encoder.

Implements the SLxGO / SLxGO+ framework (Baskar et al., bioRxiv 2026) strictly without PPI,
STRING, or curated paralog tables:
  1. Multi-species GO (BP/MF/CC propagated + direct), PANTHER (family/subfamily), InterPro, Pfam,
     Reactome, KEGG, localization, and UniProt keyword ontologies with CV3-safe training-gene IC.
  2. Universal 768d MedCPT biomedical text embeddings + species functional/expression SVD views.
  3. Network-independent ANN functional-topology approximator trained strictly on training-gene
     co-annotation graphs to predict node/pair topological features purely from MedCPT + GO profile.
  4. SLxGO+ strictly transcriptomic human cell-line context (`HumanCellContext` basal expression,
     cell-vs-pan expression deviation, and leak-free transcriptomic cell-state SVD) with gated FiLM.
  5. Strictly symmetric full-dim neural semantic cross-encoder (`SLxGOPlusNet`) with multi-task
     binary SL, signed epistasis regression, and SL-vs-buffering polarity supervision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp_mat
import torch
from torch import nn

from sl.data import ALL_SPECIES, DATA_DIR, ensure_data_links
from sl.features import HumanCellContext, load_gene_embeddings

ONTOLOGY_KEYS: tuple[str, ...] = (
    "go_bp",
    "go_mf",
    "go_cc",
    "go_dir",
    "panther_fam",
    "panther_sub",
    "interpro",
    "pfam",
    "reactome",
    "kegg",
    "loc",
    "uniprot_kw",
)

GENE_PROFILE_ONTS: tuple[str, ...] = (
    "go_bp",
    "go_mf",
    "go_cc",
    "panther_fam",
    "interpro",
    "reactome",
    "uniprot_kw",
)

GRAPH_ONTS: tuple[str, ...] = (
    "go_bp",
    "go_mf",
    "go_cc",
    "panther_fam",
    "interpro",
    "pfam",
    "reactome",
    "kegg",
    "loc",
    "uniprot_kw",
)

SPECIES_EXPR_VIEWS: dict[str, tuple[str, ...]] = {
    "human": ("expr_gtex", "expr_ts", "expr_hpa_celltype"),
    "scer": ("expr_scer_ymc", "expr_scer_chemostat", "expr_scer_meiosis", "expr_scer_isolates"),
    "spom": ("expr_spom_cc", "expr_spom_segregants"),
    "bsub": ("expr_bsub_growth",),
    "cele": ("expr_cele_modencode",),
    "dmel": ("expr_dmel_fca",),
    "mmus": ("expr_mmus_tissue",),
}

MEDCPT_DIM = 768
GO_SVD_DIM = 64
DOM_SVD_DIM = 64
GENE_ONT_DIM = len(GENE_PROFILE_ONTS) * 2
NODE_TOPO_DIM = 6
PAIR_TOPO_DIM = 5
TX_PAIR_DIM = 10
TX_STATE_DIM = 32
TX_LGB_STATE_DIM = 16
UNIVERSAL_PAIR_DIM = len(ONTOLOGY_KEYS) * 4 + 8 + 2 + 7 + PAIR_TOPO_DIM + 2 * NODE_TOPO_DIM


def unit_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize non-zero rows of a 2D float32 array without NaN/Inf propagation."""
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, np.maximum(norms, 1e-8)).astype(np.float32)


def _pad_or_trim(mat: np.ndarray | None, n_rows: int, width: int) -> np.ndarray:
    out = np.zeros((n_rows, width), dtype=np.float32)
    if mat is None or mat.size == 0:
        return out
    cols = min(width, mat.shape[1])
    out[:, :cols] = mat[:, :cols]
    return out


def _scan_ontology_tables() -> dict[str, dict[str, dict[str, set[str]]]]:
    """Scan all 12 strictly functional ontology tables once across `ALL_SPECIES`."""
    ensure_data_links()
    feat_dir = DATA_DIR / "features"
    tables: dict[str, dict[str, dict[str, set[str]]]] = {k: {} for k in ONTOLOGY_KEYS}

    def _add_rows(
        key: str,
        sps: list[str | None],
        genes: list[str | None],
        terms: list[str | None],
    ) -> None:
        bucket = tables[key]
        for sp, g, t in zip(sps, genes, terms):
            if sp is not None and g is not None and t is not None:
                bucket.setdefault(sp, {}).setdefault(g, set()).add(t)

    p_gp = feat_dir / "go_prop_clean.parquet"
    if p_gp.exists():
        df = (
            pl.scan_parquet(p_gp)
            .filter(pl.col("species").is_in(ALL_SPECIES))
            .select(["species", "gene_id", "term", "aspect"])
            .collect()
        )
        aspect_map = {"P": "go_bp", "F": "go_mf", "C": "go_cc"}
        for asp, okey in aspect_map.items():
            sub = df.filter(pl.col("aspect") == asp)
            _add_rows(okey, sub["species"].to_list(), sub["gene_id"].to_list(), sub["term"].to_list())

    p_pan = feat_dir / "panther.parquet"
    if p_pan.exists():
        df = (
            pl.scan_parquet(p_pan)
            .filter(pl.col("species").is_in(ALL_SPECIES))
            .select(["species", "gene_id", "term", "level"])
            .collect()
        )
        for lvl, okey in (("family", "panther_fam"), ("subfamily", "panther_sub")):
            sub = df.filter(pl.col("level") == lvl)
            _add_rows(okey, sub["species"].to_list(), sub["gene_id"].to_list(), sub["term"].to_list())

    simple_files: dict[str, str] = {
        "go_dir": "go_clean.parquet",
        "interpro": "interpro.parquet",
        "pfam": "pfam.parquet",
        "reactome": "reactome.parquet",
        "kegg": "kegg.parquet",
        "loc": "loc_clean.parquet",
        "uniprot_kw": "uniprot_kw.parquet",
    }
    for okey, fname in simple_files.items():
        p = feat_dir / fname
        if not p.exists():
            continue
        df = (
            pl.scan_parquet(p)
            .filter(pl.col("species").is_in(ALL_SPECIES))
            .select(["species", "gene_id", "term"])
            .collect()
        )
        _add_rows(okey, df["species"].to_list(), df["gene_id"].to_list(), df["term"].to_list())

    return tables


def _build_binary_csr(
    genes: list[str],
    gsets: dict[str, set[str]],
    vocab: dict[str, int],
) -> sp_mat.csr_matrix:
    n_genes = len(genes)
    n_terms = max(len(vocab), 1)
    rows: list[int] = []
    cols: list[int] = []
    for gi, g in enumerate(genes):
        terms = gsets.get(g)
        if not terms:
            continue
        for t in terms:
            ti = vocab.get(t)
            if ti is not None:
                rows.append(gi)
                cols.append(ti)
    if not rows:
        return sp_mat.csr_matrix((n_genes, n_terms), dtype=np.float32)
    mat = sp_mat.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_genes, n_terms),
        dtype=np.float32,
    )
    mat.sum_duplicates()
    mat.data[:] = 1.0
    return mat


class SLxGOStore:
    """Strictly network-independent multi-species store of ontologies, BioText, and expression."""

    def __init__(self) -> None:
        ont_tables = _scan_ontology_tables()
        self.vocabs: dict[str, dict[str, int]] = {}
        for okey in ONTOLOGY_KEYS:
            all_terms: set[str] = set()
            for sp_map in ont_tables[okey].values():
                for tset in sp_map.values():
                    all_terms.update(tset)
            self.vocabs[okey] = {t: i for i, t in enumerate(sorted(all_terms))}

        self.sp_data: dict[str, dict] = {}
        self.sp_offsets: dict[str, int] = {}

        med_blocks: list[np.ndarray] = [np.zeros((1, MEDCPT_DIM), dtype=np.float32)]
        go_blocks: list[np.ndarray] = [np.zeros((1, GO_SVD_DIM), dtype=np.float32)]
        dom_blocks: list[np.ndarray] = [np.zeros((1, DOM_SVD_DIM), dtype=np.float32)]
        cursor = 1

        for sp in ALL_SPECIES:
            expr_views = SPECIES_EXPR_VIEWS.get(sp, ())
            genes, embs = load_gene_embeddings(sp, ["medcpt", "go_svd", "domain_svd", *expr_views])
            if not genes:
                continue
            n_g = len(genes)
            med = _pad_or_trim(embs.get("medcpt"), n_g, MEDCPT_DIM)
            go_s = _pad_or_trim(embs.get("go_svd"), n_g, GO_SVD_DIM)
            dom_s = _pad_or_trim(embs.get("domain_svd"), n_g, DOM_SVD_DIM)

            ex_parts = [embs[v] for v in expr_views if v in embs and embs[v].shape[1] > 0]
            if ex_parts:
                expr_mat = unit_rows(np.hstack(ex_parts))
                has_expr = np.linalg.norm(expr_mat, axis=1) > 1e-4
            else:
                expr_mat = np.zeros((n_g, 1), dtype=np.float32)
                has_expr = np.zeros(n_g, dtype=bool)

            ont_bins = {
                okey: _build_binary_csr(genes, ont_tables[okey].get(sp, {}), self.vocabs[okey])
                for okey in ONTOLOGY_KEYS
            }

            self.sp_offsets[sp] = cursor
            self.sp_data[sp] = {
                "genes": genes,
                "g2i": {g: i for i, g in enumerate(genes)},
                "offset": cursor,
                "medcpt": med,
                "go_svd": go_s,
                "domain_svd": dom_s,
                "expr": expr_mat,
                "has_expr": has_expr,
                "ont_bin": ont_bins,
            }
            med_blocks.append(med)
            go_blocks.append(go_s)
            dom_blocks.append(dom_s)
            cursor += n_g

        self.n_global_genes = cursor
        self.global_medcpt = np.vstack(med_blocks).astype(np.float32)
        self.global_go_svd = np.vstack(go_blocks).astype(np.float32)
        self.global_dom_svd = np.vstack(dom_blocks).astype(np.float32)


@dataclass
class OntologyICPack:
    """CV3-safe Information Content weights and gene ontology richness profiles fit on training genes."""

    sp_weighted: dict[str, dict[str, tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray, np.ndarray]]]
    global_gene_ont: np.ndarray  # (n_global_genes, GENE_ONT_DIM) standardized using train genes only
    sp_go_tot_ic: dict[str, np.ndarray]
    sp_go_tot_cnt: dict[str, np.ndarray]


def collect_train_gene_indices(store: SLxGOStore, tr_df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return sorted unique local gene indices appearing in `tr_df` for each species."""
    out: dict[str, np.ndarray] = {}
    sp_col = tr_df.select(["species", "gene_a", "gene_b"])
    for (sp,), grp in sp_col.group_by(["species"], maintain_order=True):
        if sp not in store.sp_data:
            continue
        g2i = store.sp_data[sp]["g2i"]
        genes = set(grp["gene_a"].to_list()) | set(grp["gene_b"].to_list())
        idx = sorted(g2i[g] for g in genes if g in g2i)
        if idx:
            out[sp] = np.asarray(idx, dtype=np.int32)
    return out


def fit_ontology_ic(store: SLxGOStore, tr_df: pl.DataFrame) -> OntologyICPack:
    """Compute cross-species universal term IC strictly from training genes in `tr_df`."""
    tr_idx = collect_train_gene_indices(store, tr_df)
    n_tr_total = max(sum(len(v) for v in tr_idx.values()), 1)

    ic_by_ont: dict[str, np.ndarray] = {}
    for okey in ONTOLOGY_KEYS:
        n_terms = max(len(store.vocabs[okey]), 1)
        counts = np.zeros(n_terms, dtype=np.float64)
        for sp, idx in tr_idx.items():
            mat = store.sp_data[sp]["ont_bin"][okey]
            if mat.nnz > 0:
                counts += np.asarray(mat[idx].sum(axis=0)).ravel()
        ic = -np.log((counts + 1.0) / (n_tr_total + 1.0))
        ic_by_ont[okey] = np.maximum(ic, 1e-4).astype(np.float32)

    sp_weighted: dict[str, dict[str, tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray, np.ndarray]]] = {}
    sp_go_tot_ic: dict[str, np.ndarray] = {}
    sp_go_tot_cnt: dict[str, np.ndarray] = {}
    raw_gene_ont = np.zeros((store.n_global_genes, GENE_ONT_DIM), dtype=np.float32)

    for sp, sd in store.sp_data.items():
        n_g = len(sd["genes"])
        offset = sd["offset"]
        sp_w: dict[str, tuple[sp_mat.csr_matrix, sp_mat.csr_matrix, np.ndarray, np.ndarray]] = {}
        for okey in ONTOLOGY_KEYS:
            bmat = sd["ont_bin"][okey]
            wmat = bmat.multiply(ic_by_ont[okey]).tocsr() if bmat.nnz > 0 else bmat
            rsum = np.asarray(wmat.sum(axis=1)).ravel().astype(np.float32)
            rcnt = np.asarray(bmat.sum(axis=1)).ravel().astype(np.float32)
            sp_w[okey] = (wmat, bmat, rsum, rcnt)
        sp_weighted[sp] = sp_w

        sp_go_tot_ic[sp] = (
            sp_w["go_bp"][2] + sp_w["go_mf"][2] + sp_w["go_cc"][2]
        ).astype(np.float32)
        sp_go_tot_cnt[sp] = (
            sp_w["go_bp"][3] + sp_w["go_mf"][3] + sp_w["go_cc"][3]
        ).astype(np.float32)

        prof = np.zeros((n_g, GENE_ONT_DIM), dtype=np.float32)
        for j, okey in enumerate(GENE_PROFILE_ONTS):
            _, _, rsum, rcnt = sp_w[okey]
            prof[:, 2 * j] = np.log1p(rcnt)
            prof[:, 2 * j + 1] = np.log1p(rsum)
        raw_gene_ont[offset : offset + n_g] = prof

    # Standardize gene ontology profile strictly on training genes.
    tr_global_rows = np.concatenate(
        [store.sp_offsets[sp] + idx for sp, idx in tr_idx.items()]
    ) if tr_idx else np.arange(1, store.n_global_genes, dtype=np.int32)
    mu = raw_gene_ont[tr_global_rows].mean(axis=0, keepdims=True)
    sd_v = np.maximum(raw_gene_ont[tr_global_rows].std(axis=0, keepdims=True), 1e-4)
    norm_gene_ont = np.clip((raw_gene_ont - mu) / sd_v, -5.0, 5.0).astype(np.float32)
    norm_gene_ont[0] = 0.0

    return OntologyICPack(
        sp_weighted=sp_weighted,
        global_gene_ont=norm_gene_ont,
        sp_go_tot_ic=sp_go_tot_ic,
        sp_go_tot_cnt=sp_go_tot_cnt,
    )


def _ic_pair_feats_chunked(
    wmat: sp_mat.csr_matrix,
    bmat: sp_mat.csr_matrix,
    rsum: np.ndarray,
    rcnt: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    chunk_size: int = 100_000,
) -> np.ndarray:
    """Compute exact chunked sparse CSR ontology IC similarities (Resnik, IC-Jaccard, Lin, overlap)."""
    n = len(ia)
    out = np.zeros((n, 4), dtype=np.float32)
    if wmat.nnz == 0 or n == 0:
        return out
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        ca, cb = ia[s:e], ib[s:e]
        inter = wmat[ca].multiply(bmat[cb]).tocsr()
        inter.eliminate_zeros()
        if inter.nnz == 0:
            continue
        inter_ic = np.asarray(inter.sum(axis=1)).ravel().astype(np.float32)
        resnik = np.asarray(inter.max(axis=1).toarray()).ravel().astype(np.float32)
        denom_sum = rsum[ca] + rsum[cb]
        out[s:e, 0] = resnik
        out[s:e, 1] = inter_ic / np.maximum(denom_sum - inter_ic, 1e-6)
        out[s:e, 2] = (2.0 * inter_ic) / np.maximum(denom_sum, 1e-6)
        out[s:e, 3] = np.diff(inter.indptr).astype(np.float32) / np.maximum(
            np.minimum(rcnt[ca], rcnt[cb]), 1.0
        )
    return out


class TopologyApproxNet(nn.Module):
    """Network-independent SLxGO ANN predicting functional-graph topology from MedCPT + GO profile."""

    def __init__(self, in_dim: int = MEDCPT_DIM + GENE_ONT_DIM, latent_dim: int = 256) -> None:
        super().__init__()
        self.gene_enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.node_head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, NODE_TOPO_DIM),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(latent_dim * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, PAIR_TOPO_DIM),
        )

    def encode_genes(self, x_gene: torch.Tensor) -> torch.Tensor:
        return self.gene_enc(x_gene)

    def predict_nodes(self, h_gene: torch.Tensor) -> torch.Tensor:
        return self.node_head(h_gene)

    def predict_pairs(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        sym = torch.cat([0.5 * (h_a + h_b), torch.abs(h_a - h_b), h_a * h_b], dim=-1)
        return self.pair_head(sym)


def _cap_csr_top_k(mat: sp_mat.csr_matrix, max_k: int) -> sp_mat.csr_matrix:
    """Keep at most `max_k` largest entries per CSR row to bound 2-hop graph density."""
    if mat.nnz == 0:
        return mat
    n = mat.shape[0]
    row_nnz = np.diff(mat.indptr)
    if int(row_nnz.max()) <= max_k:
        return mat
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for i in range(n):
        s, e = mat.indptr[i], mat.indptr[i + 1]
        cnt = e - s
        if cnt == 0:
            continue
        c_i = mat.indices[s:e]
        v_i = mat.data[s:e]
        if cnt > max_k:
            top = np.argpartition(-v_i, max_k - 1)[:max_k]
            c_i, v_i = c_i[top], v_i[top]
        rows.append(np.full(len(c_i), i, dtype=np.int32))
        cols.append(c_i)
        vals.append(v_i)
    if not rows:
        return sp_mat.csr_matrix(mat.shape, dtype=np.float32)
    return sp_mat.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=mat.shape,
        dtype=np.float32,
    )


def build_functional_graph_targets(
    store: SLxGOStore,
    ic_pack: OntologyICPack,
    tr_df: pl.DataFrame,
    seed: int,
    max_total_pairs: int = 90_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct purely ontology/BioText functional co-annotation graphs strictly on training genes.

    Returns `(node_global_idx, node_targets, pair_global_a, pair_global_b, pair_targets)`.
    Zero PPI or STRING data is used anywhere.
    """
    rng = np.random.default_rng(seed)
    tr_idx = collect_train_gene_indices(store, tr_df)
    valid_sps = [sp for sp, idx in sorted(tr_idx.items()) if len(idx) >= 8]
    if not valid_sps:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, NODE_TOPO_DIM), dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, PAIR_TOPO_DIM), dtype=np.float32),
        )

    tot_genes = sum(len(tr_idx[sp]) for sp in valid_sps)
    node_g_list: list[np.ndarray] = []
    node_y_list: list[np.ndarray] = []
    pair_a_list: list[np.ndarray] = []
    pair_b_list: list[np.ndarray] = []
    pair_y_list: list[np.ndarray] = []

    sp_pairs_df = tr_df.select(["species", "gene_a", "gene_b"])

    for sp in valid_sps:
        sd = store.sp_data[sp]
        offset = sd["offset"]
        idx = tr_idx[sp]
        n_tr = len(idx)
        k_nn = min(25, n_tr - 1)

        # Row-normalized ontology IC matrix restricted strictly to training genes.
        ont_mats = [ic_pack.sp_weighted[sp][ok][0][idx] for ok in GRAPH_ONTS]
        f_tr = sp_mat.hstack(ont_mats, format="csr").astype(np.float32)
        f_norms = np.sqrt(np.asarray(f_tr.multiply(f_tr).sum(axis=1)).ravel()).astype(np.float32)
        inv_fn = np.where(f_norms > 1e-6, 1.0 / np.maximum(f_norms, 1e-6), 0.0).astype(np.float32)
        f_tr = sp_mat.diags(inv_fn).dot(f_tr).tocsr()
        m_tr = sd["medcpt"][idx]

        # Build sparse top-k functional/semantic adjacency strictly among training genes.
        rows_k: list[np.ndarray] = []
        cols_k: list[np.ndarray] = []
        vals_k: list[np.ndarray] = []
        chunk = 1024
        for s in range(0, n_tr, chunk):
            e = min(s + chunk, n_tr)
            sim = (f_tr[s:e] @ f_tr.T).toarray().astype(np.float32)
            sim += 0.35 * (m_tr[s:e] @ m_tr.T)
            ar = np.arange(e - s)
            sim[ar, s + ar] = -1.0
            top_c = np.argpartition(-sim, k_nn - 1, axis=1)[:, :k_nn]
            top_v = np.take_along_axis(sim, top_c, axis=1)
            keep = top_v > 0.10
            if keep.any():
                ri, ci = np.nonzero(keep)
                rows_k.append((s + ri).astype(np.int32))
                cols_k.append(top_c[ri, ci].astype(np.int32))
                vals_k.append(top_v[ri, ci].astype(np.float32))

        if not rows_k:
            continue

        a_dir = sp_mat.csr_matrix(
            (np.concatenate(vals_k), (np.concatenate(rows_k), np.concatenate(cols_k))),
            shape=(n_tr, n_tr),
            dtype=np.float32,
        )
        a_sym = _cap_csr_top_k((0.5 * (a_dir + a_dir.T)).tocsr(), max_k=64)
        a_sym.setdiag(0.0)
        a_sym.eliminate_zeros()
        if a_sym.nnz == 0:
            continue

        b_bin = a_sym.copy()
        b_bin.data[:] = 1.0
        deg = np.asarray(b_bin.sum(axis=1)).ravel().astype(np.float32)
        strength = np.asarray(a_sym.sum(axis=1)).ravel().astype(np.float32)
        log_deg = np.log1p(deg)

        # Power-method PageRank on the functional co-annotation graph.
        inv_str = np.where(strength > 1e-6, 1.0 / np.maximum(strength, 1e-6), 0.0).astype(np.float32)
        p_mat = sp_mat.diags(inv_str).dot(a_sym).tocsr()
        p_t = p_mat.T.tocsr()
        dangling = (strength <= 1e-6).astype(np.float32)
        pr = np.full(n_tr, 1.0 / n_tr, dtype=np.float32)
        for _ in range(15):
            dang_mass = float((pr * dangling).sum())
            pr = (0.15 + 0.85 * dang_mass) / n_tr + 0.85 * (p_t @ pr)
        pr_feat = np.log1p(n_tr * pr).astype(np.float32)

        # Exact local clustering coefficient and 2-hop ego reach.
        b2 = (b_bin @ b_bin).tocsr()
        tri = np.asarray(b2.multiply(b_bin).sum(axis=1)).ravel().astype(np.float32)
        clust = tri / np.maximum(deg * (deg - 1.0), 1.0)
        b2.setdiag(0.0)
        b2.eliminate_zeros()
        ego2 = np.log1p(np.diff(b2.indptr)).astype(np.float32)
        avg_nbr_deg = (b_bin @ log_deg) / np.maximum(deg, 1.0)

        ny = np.column_stack([log_deg, strength, pr_feat, clust, ego2, avg_nbr_deg]).astype(np.float32)
        ny_mu = ny.mean(axis=0, keepdims=True)
        ny_sd = np.maximum(ny.std(axis=0, keepdims=True), 1e-4)
        ny = np.clip((ny - ny_mu) / ny_sd, -4.0, 4.0).astype(np.float32)

        node_g_list.append((offset + idx).astype(np.int32))
        node_y_list.append(ny)

        # Sample training-gene pairs for pair-topology supervision.
        sp_budget = max(512, round(max_total_pairs * (n_tr / max(tot_genes, 1))))
        u_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []

        # 1) 1-hop and 2-hop functional neighbor pairs (high-proximity regime)
        coo1 = a_sym.tocoo()
        m1 = coo1.row < coo1.col
        if m1.any():
            r1, c1 = coo1.row[m1], coo1.col[m1]
            take1 = min(len(r1), sp_budget // 3)
            sel1 = rng.choice(len(r1), size=take1, replace=False) if len(r1) > take1 else np.arange(len(r1))
            u_parts.append(r1[sel1].astype(np.int32))
            v_parts.append(c1[sel1].astype(np.int32))

        b2_cap = _cap_csr_top_k(b2, max_k=32).tocoo()
        m2 = b2_cap.row < b2_cap.col
        if m2.any():
            r2, c2 = b2_cap.row[m2], b2_cap.col[m2]
            take2 = min(len(r2), sp_budget // 4)
            sel2 = rng.choice(len(r2), size=take2, replace=False) if len(r2) > take2 else np.arange(len(r2))
            u_parts.append(r2[sel2].astype(np.int32))
            v_parts.append(c2[sel2].astype(np.int32))

        # 2) Observed training pairs (gene IDs only, never labels)
        local_to_pos = {int(g_i): pos for pos, g_i in enumerate(idx)}
        g2i = sd["g2i"]
        sp_sub = sp_pairs_df.filter(pl.col("species") == sp)
        if len(sp_sub) > 0:
            take_obs = min(len(sp_sub), sp_budget // 4)
            if len(sp_sub) > take_obs:
                obs_idx = rng.choice(len(sp_sub), size=take_obs, replace=False)
                sp_sub = sp_sub[obs_idx.tolist()]
            ua = np.array([local_to_pos.get(g2i.get(g, -1), -1) for g in sp_sub["gene_a"].to_list()], dtype=np.int32)
            ub = np.array([local_to_pos.get(g2i.get(g, -1), -1) for g in sp_sub["gene_b"].to_list()], dtype=np.int32)
            ok = (ua >= 0) & (ub >= 0) & (ua != ub)
            if ok.any():
                u_parts.append(ua[ok])
                v_parts.append(ub[ok])

        # 3) Random background pairs within training genes
        n_rand = max(128, sp_budget - sum(len(x) for x in u_parts))
        ru = rng.integers(0, n_tr, size=n_rand, dtype=np.int32)
        rv = rng.integers(0, n_tr, size=n_rand, dtype=np.int32)
        ok_r = ru != rv
        u_parts.append(ru[ok_r])
        v_parts.append(rv[ok_r])

        uu = np.concatenate(u_parts)
        vv = np.concatenate(v_parts)
        if len(uu) == 0:
            continue

        # Compute exact 1-hop, Adamic-Adar, Jaccard, 2-step RW, and 3-step RW targets.
        inv_log_d = (1.0 / np.maximum(np.log(deg + 2.0), 1.0)).astype(np.float32)
        b_aa = b_bin.multiply(inv_log_d).tocsr()
        p2 = _cap_csr_top_k((p_mat @ p_mat).tocsr(), max_k=64)

        p_adj = np.asarray(a_sym[uu, vv]).ravel().astype(np.float32)
        p_aa = np.log1p(np.asarray(b_aa[uu].multiply(b_bin[vv]).sum(axis=1)).ravel()).astype(np.float32)
        cn = np.asarray(b_bin[uu].multiply(b_bin[vv]).sum(axis=1)).ravel().astype(np.float32)
        p_jac = cn / np.maximum(deg[uu] + deg[vv] - cn, 1.0)
        p_rw2 = np.log1p(100.0 * np.asarray(p_mat[uu].multiply(p_t[vv]).sum(axis=1)).ravel()).astype(np.float32)
        p_rw3 = np.log1p(100.0 * np.asarray(p2[uu].multiply(p_t[vv]).sum(axis=1)).ravel()).astype(np.float32)

        py = np.column_stack([p_adj, p_aa, p_jac, p_rw2, p_rw3]).astype(np.float32)
        pair_a_list.append((offset + idx[uu]).astype(np.int32))
        pair_b_list.append((offset + idx[vv]).astype(np.int32))
        pair_y_list.append(py)

    if not node_g_list:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, NODE_TOPO_DIM), dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, PAIR_TOPO_DIM), dtype=np.float32),
        )

    node_g = np.concatenate(node_g_list)
    node_y = np.vstack(node_y_list).astype(np.float32)
    pair_a = np.concatenate(pair_a_list) if pair_a_list else np.empty(0, dtype=np.int32)
    pair_b = np.concatenate(pair_b_list) if pair_b_list else np.empty(0, dtype=np.int32)
    if pair_y_list:
        pair_y = np.vstack(pair_y_list).astype(np.float32)
        py_mu = pair_y.mean(axis=0, keepdims=True)
        py_sd = np.maximum(pair_y.std(axis=0, keepdims=True), 1e-4)
        pair_y = np.clip((pair_y - py_mu) / py_sd, -4.0, 4.0).astype(np.float32)
    else:
        pair_y = np.empty((0, PAIR_TOPO_DIM), dtype=np.float32)

    return node_g, node_y, pair_a, pair_b, pair_y


@dataclass
class TopoPredCache:
    """Frozen ANN topology predictor + precomputed per-gene latents and node topology."""

    net: TopologyApproxNet | None
    gene_latent: np.ndarray  # (n_global_genes, 256)
    gene_node_topo: np.ndarray  # (n_global_genes, NODE_TOPO_DIM)


def fit_topology_approximator(
    store: SLxGOStore,
    ic_pack: OntologyICPack,
    tr_df: pl.DataFrame,
    *,
    device: torch.device,
    seed: int,
    epochs: int = 15,
) -> TopoPredCache:
    """Fit SLxGO's network-independent ANN topology approximator purely from MedCPT + GO profile."""
    node_g, node_y, pair_a, pair_b, pair_y = build_functional_graph_targets(
        store, ic_pack, tr_df, seed=seed
    )
    if len(node_g) < 8 or len(pair_a) < 32:
        return TopoPredCache(
            net=None,
            gene_latent=np.zeros((store.n_global_genes, 256), dtype=np.float32),
            gene_node_topo=np.zeros((store.n_global_genes, NODE_TOPO_DIM), dtype=np.float32),
        )

    gene_x_np = np.hstack([store.global_medcpt, ic_pack.global_gene_ont]).astype(np.float32)
    gene_x_t = torch.from_numpy(gene_x_np).to(device)

    torch.manual_seed(seed)
    net = TopologyApproxNet(in_dim=gene_x_np.shape[1], latent_dim=256).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    node_g_t = torch.from_numpy(node_g.astype(np.int64)).to(device)
    node_y_t = torch.from_numpy(node_y).to(device)
    rng = np.random.default_rng(seed)

    n_pairs = len(pair_a)
    bs = min(1024, max(128, n_pairs // 20))
    n_nodes = len(node_g)
    node_bs = min(1024, max(64, n_nodes // 8))

    net.train()
    for _ in range(epochs):
        perm = rng.permutation(n_pairs)
        n_perm = rng.permutation(n_nodes)
        n_cursor = 0
        for s0 in range(0, n_pairs, bs):
            idx = perm[s0 : s0 + bs]
            ia_t = torch.from_numpy(pair_a[idx].astype(np.int64)).to(device)
            ib_t = torch.from_numpy(pair_b[idx].astype(np.int64)).to(device)
            py_t = torch.from_numpy(pair_y[idx]).to(device)

            h_a = net.encode_genes(gene_x_t[ia_t])
            h_b = net.encode_genes(gene_x_t[ib_t])
            loss_p = nn.functional.smooth_l1_loss(net.predict_pairs(h_a, h_b), py_t)

            if n_cursor >= n_nodes:
                n_perm = rng.permutation(n_nodes)
                n_cursor = 0
            ni = n_perm[n_cursor : n_cursor + node_bs]
            n_cursor += node_bs
            ng_idx = node_g_t[ni]
            loss_n = nn.functional.smooth_l1_loss(
                net.predict_nodes(net.encode_genes(gene_x_t[ng_idx])),
                node_y_t[ni],
            )
            loss = loss_p + 0.5 * loss_n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

    net.eval()
    h_all = np.zeros((store.n_global_genes, 256), dtype=np.float32)
    nt_all = np.zeros((store.n_global_genes, NODE_TOPO_DIM), dtype=np.float32)
    with torch.no_grad():
        for s0 in range(1, store.n_global_genes, 4096):
            e0 = min(s0 + 4096, store.n_global_genes)
            h_chunk = net.encode_genes(gene_x_t[s0:e0])
            nt_chunk = net.predict_nodes(h_chunk)
            h_all[s0:e0] = h_chunk.cpu().numpy()
            nt_all[s0:e0] = nt_chunk.cpu().numpy()

    return TopoPredCache(net=net, gene_latent=h_all, gene_node_topo=nt_all)


def predict_pair_topology(
    topo: TopoPredCache,
    ga_global: np.ndarray,
    gb_global: np.ndarray,
    device: torch.device,
    batch_size: int = 32_768,
) -> np.ndarray:
    """Predict synthetic pair topology purely from frozen MedCPT + GO latents."""
    n = len(ga_global)
    out = np.zeros((n, PAIR_TOPO_DIM), dtype=np.float32)
    if topo.net is None or n == 0:
        return out
    ok = (ga_global > 0) & (gb_global > 0)
    if not ok.any():
        return out
    vi = np.flatnonzero(ok)
    h_t = torch.from_numpy(topo.gene_latent).to(device)
    topo.net.eval()
    with torch.no_grad():
        for s0 in range(0, len(vi), batch_size):
            sl = vi[s0 : s0 + batch_size]
            ia = torch.from_numpy(ga_global[sl].astype(np.int64)).to(device)
            ib = torch.from_numpy(gb_global[sl].astype(np.int64)).to(device)
            pred = topo.net.predict_pairs(h_t[ia], h_t[ib])
            out[sl] = pred.cpu().numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_slxgo_transcriptomics(
    h_ctx: HumanCellContext,
    contexts: list[str],
    genes_a: list[str],
    genes_b: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly transcriptomic SLxGO+ cell-line expression scalars (10d) and state (32d).

    Uses ONLY basal expression (`ex_z`, `ex_pan`, and expression cell-state SVD `cell_state[:, :32]`),
    never copy-number or somatic mutation layers.
    """
    n = len(genes_a)
    pair_tx = np.zeros((n, TX_PAIR_DIM), dtype=np.float32)
    c_rows = h_ctx.resolve_rows(contexts)
    has_c = c_rows > 0
    pair_tx[:, 9] = has_c.astype(np.float32)
    x0_rows = c_rows - 1

    ea_i = np.array([h_ctx.ex_g2i.get(g, -1) for g in genes_a], dtype=np.int32)
    eb_i = np.array([h_ctx.ex_g2i.get(g, -1) for g in genes_b], dtype=np.int32)
    ve = (ea_i >= 0) & (eb_i >= 0)
    if ve.any():
        vi = np.flatnonzero(ve)
        vai, vbi = ea_i[vi], eb_i[vi]
        pa, pb = h_ctx.ex_pan[vai], h_ctx.ex_pan[vbi]
        va, vb = pa.copy(), pb.copy()
        hc = x0_rows[vi] >= 0
        if hc.any():
            hi = np.flatnonzero(hc)
            cr = x0_rows[vi[hi]]
            ca = h_ctx.ex_z[cr, vai[hi]]
            cb = h_ctx.ex_z[cr, vbi[hi]]
            oka, okb = np.isfinite(ca), np.isfinite(cb)
            va[hi[oka]] = ca[oka]
            vb[hi[okb]] = cb[okb]
        da, db = va - pa, vb - pb
        pair_tx[vi, 0] = np.minimum(va, vb)
        pair_tx[vi, 1] = np.maximum(va, vb)
        pair_tx[vi, 2] = 0.5 * (va + vb)
        pair_tx[vi, 3] = np.abs(va - vb)
        pair_tx[vi, 4] = np.clip(va * vb, -8.0, 8.0)
        pair_tx[vi, 5] = np.minimum(da, db)
        pair_tx[vi, 6] = np.maximum(da, db)
        pair_tx[vi, 7] = 0.5 * (da + db)
        pair_tx[vi, 8] = np.abs(da - db)

    pair_tx = np.nan_to_num(pair_tx, nan=0.0, posinf=0.0, neginf=0.0)
    state_tx = np.nan_to_num(h_ctx.cell_state[c_rows, :TX_STATE_DIM], nan=0.0, posinf=0.0, neginf=0.0)
    return pair_tx.astype(np.float32), state_tx.astype(np.float32)


def extract_pair_tensors(
    df: pl.DataFrame,
    store: SLxGOStore,
    ic_pack: OntologyICPack,
    topo: TopoPredCache,
    h_ctx: HumanCellContext | None,
    *,
    universal_only: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Extract global gene indices, universal pair features (82d), and SLxGO+ transcriptomics.

    Strictly reads ONLY `species`, `gene_a`, `gene_b`, and `context` from `df`.
    """
    n = len(df)
    ga_global = np.zeros(n, dtype=np.int32)
    gb_global = np.zeros(n, dtype=np.int32)
    pair_u = np.zeros((n, UNIVERSAL_PAIR_DIM), dtype=np.float32)
    ctx_mat = None if universal_only else np.zeros((n, TX_PAIR_DIM + TX_STATE_DIM), dtype=np.float32)
    has_cell = None if universal_only else np.zeros(n, dtype=np.float32)

    idx_df = df.select(["species", "gene_a", "gene_b", "context"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp_data:
            continue
        sd = store.sp_data[sp]
        offset = sd["offset"]
        rows = grp["idx"].to_numpy()
        ga = grp["gene_a"].to_list()
        gb = grp["gene_b"].to_list()
        ctxs = grp["context"].to_list()
        g2i = sd["g2i"]

        ia = np.array([g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok_a = ia >= 0
        ok_b = ib >= 0
        if ok_a.any():
            ga_global[rows[ok_a]] = offset + ia[ok_a]
        if ok_b.any():
            gb_global[rows[ok_b]] = offset + ib[ok_b]

        ok = ok_a & ok_b
        if ok.any():
            vi = np.flatnonzero(ok)
            r_ok = rows[vi]
            ia_v, ib_v = ia[vi], ib[vi]

            sp_w = ic_pack.sp_weighted[sp]
            ont_blocks: dict[str, np.ndarray] = {}
            col = 0
            for okey in ONTOLOGY_KEYS:
                blk = _ic_pair_feats_chunked(*sp_w[okey], ia_v, ib_v)
                ont_blocks[okey] = blk
                pair_u[r_ok, col : col + 4] = blk
                col += 4

            # Gene-level ontology specificity + cross-aspect polarity/paralog contrasts (8d)
            gic_a = np.log1p(ic_pack.sp_go_tot_ic[sp][ia_v])
            gic_b = np.log1p(ic_pack.sp_go_tot_ic[sp][ib_v])
            gcn_a = np.log1p(ic_pack.sp_go_tot_cnt[sp][ia_v])
            gcn_b = np.log1p(ic_pack.sp_go_tot_cnt[sp][ib_v])
            pair_u[r_ok, col] = np.minimum(gic_a, gic_b)
            pair_u[r_ok, col + 1] = np.maximum(gic_a, gic_b)
            pair_u[r_ok, col + 2] = np.abs(gic_a - gic_b)
            pair_u[r_ok, col + 3] = np.minimum(gcn_a, gcn_b)
            pair_u[r_ok, col + 4] = np.maximum(gcn_a, gcn_b)
            pair_u[r_ok, col + 5] = ont_blocks["go_mf"][:, 2] - ont_blocks["go_cc"][:, 2]
            pair_u[r_ok, col + 6] = ont_blocks["go_bp"][:, 2] - ont_blocks["go_cc"][:, 2]
            pair_u[r_ok, col + 7] = ont_blocks["panther_fam"][:, 1] * (1.0 - ont_blocks["go_cc"][:, 2])
            col += 8

            # Basis-free full-dim embedding similarities (MedCPT 2d + GO/Domain/Expr 7d)
            mc = sd["medcpt"]
            c_mc = (mc[ia_v] * mc[ib_v]).sum(axis=1)
            d_mc = np.sqrt(np.maximum(0.0, ((mc[ia_v] - mc[ib_v]) ** 2).sum(axis=1)))
            pair_u[r_ok, col] = c_mc
            pair_u[r_ok, col + 1] = d_mc
            col += 2

            gs = sd["go_svd"]
            c_go = (gs[ia_v] * gs[ib_v]).sum(axis=1)
            d_go = np.sqrt(np.maximum(0.0, ((gs[ia_v] - gs[ib_v]) ** 2).sum(axis=1)))
            pair_u[r_ok, col] = c_go
            pair_u[r_ok, col + 1] = d_go
            col += 2

            ds = sd["domain_svd"]
            c_dm = (ds[ia_v] * ds[ib_v]).sum(axis=1)
            d_dm = np.sqrt(np.maximum(0.0, ((ds[ia_v] - ds[ib_v]) ** 2).sum(axis=1)))
            pair_u[r_ok, col] = c_dm
            pair_u[r_ok, col + 1] = d_dm
            col += 2

            ex = sd["expr"]
            he = (sd["has_expr"][ia_v] & sd["has_expr"][ib_v]).astype(np.float32)
            if ex.shape[1] > 1:
                c_ex = (ex[ia_v] * ex[ib_v]).sum(axis=1) * he
                d_ex = np.sqrt(np.maximum(0.0, ((ex[ia_v] - ex[ib_v]) ** 2).sum(axis=1))) * he
            else:
                c_ex = np.zeros(len(vi), dtype=np.float32)
                d_ex = np.zeros(len(vi), dtype=np.float32)
            pair_u[r_ok, col] = c_ex
            pair_u[r_ok, col + 1] = d_ex
            pair_u[r_ok, col + 2] = he

        # Human SLxGO+ strictly transcriptomic features (even if a gene is missing from store)
        if not universal_only and sp == "human" and h_ctx is not None and ctx_mat is not None and has_cell is not None:
            p_tx, s_tx = extract_slxgo_transcriptomics(h_ctx, ctxs, ga, gb)
            ctx_mat[rows, :TX_PAIR_DIM] = p_tx
            ctx_mat[rows, TX_PAIR_DIM:] = s_tx
            has_cell[rows] = p_tx[:, 9]

    # Attach ANN-approximated synthetic pair + node topology (strictly universal & network-independent).
    topo_start = len(ONTOLOGY_KEYS) * 4 + 8 + 2 + 7
    pair_u[:, topo_start : topo_start + PAIR_TOPO_DIM] = predict_pair_topology(
        topo, ga_global, gb_global, device=device
    )
    nt_a = topo.gene_node_topo[ga_global]
    nt_b = topo.gene_node_topo[gb_global]
    valid_both = ((ga_global > 0) & (gb_global > 0)).astype(np.float32)[:, None]
    node_start = topo_start + PAIR_TOPO_DIM
    pair_u[:, node_start : node_start + NODE_TOPO_DIM] = 0.5 * (nt_a + nt_b) * valid_both
    pair_u[:, node_start + NODE_TOPO_DIM : node_start + 2 * NODE_TOPO_DIM] = np.abs(nt_a - nt_b) * valid_both

    pair_u = np.nan_to_num(pair_u, nan=0.0, posinf=0.0, neginf=0.0)
    return ga_global, gb_global, pair_u, ctx_mat, has_cell


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.block(x)


class SLxGOPlusNet(nn.Module):
    """Full-dim symmetric GPU neural cross-encoder for SLxGO+ with gated transcriptomic FiLM."""

    def __init__(
        self,
        pair_dim: int,
        *,
        universal_only: bool,
        ctx_dim: int = TX_PAIR_DIM + TX_STATE_DIM,
        gene_dim: int = 192,
        trunk_dim: int = 256,
    ) -> None:
        super().__init__()
        self.universal_only = universal_only

        self.med_enc = nn.Sequential(
            nn.LayerNorm(MEDCPT_DIM),
            nn.Linear(MEDCPT_DIM, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.ont_enc = nn.Sequential(
            nn.LayerNorm(GENE_ONT_DIM + NODE_TOPO_DIM),
            nn.Linear(GENE_ONT_DIM + NODE_TOPO_DIM, 64),
            nn.GELU(),
        )
        fuse_in = 192 + 64
        if not universal_only:
            self.go_enc = nn.Sequential(
                nn.LayerNorm(GO_SVD_DIM),
                nn.Linear(GO_SVD_DIM, 64),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.dom_enc = nn.Sequential(
                nn.LayerNorm(DOM_SVD_DIM),
                nn.Linear(DOM_SVD_DIM, 48),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            fuse_in += 64 + 48
        else:
            self.go_enc = None
            self.dom_enc = None

        self.gene_fuse = nn.Sequential(
            nn.Linear(fuse_in, gene_dim),
            nn.LayerNorm(gene_dim),
            nn.GELU(),
        )
        self.gene_res = _ResBlock(gene_dim, dropout=0.15)

        self.sem_pair_enc = nn.Sequential(
            nn.LayerNorm(gene_dim * 3),
            nn.Linear(gene_dim * 3, 256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.pair_enc = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 160),
            nn.GELU(),
        )
        self.fusion_in = nn.Sequential(
            nn.LayerNorm(256 + 160),
            nn.Linear(256 + 160, trunk_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        if not universal_only:
            self.ctx_enc = nn.Sequential(
                nn.LayerNorm(ctx_dim),
                nn.Linear(ctx_dim, 128),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(128, 96),
                nn.GELU(),
            )
            self.film_head = nn.Linear(96, trunk_dim * 2)
            self.ctx_skip = nn.Linear(96, trunk_dim)
        else:
            self.ctx_enc = None
            self.film_head = None
            self.ctx_skip = None

        self.res1 = _ResBlock(trunk_dim, dropout=0.2)
        self.res2 = _ResBlock(trunk_dim, dropout=0.2)
        self.out = nn.Sequential(nn.LayerNorm(trunk_dim), nn.Linear(trunk_dim, 3))

    def _encode_gene(
        self,
        med: torch.Tensor,
        ont_topo: torch.Tensor,
        go_s: torch.Tensor | None,
        dom_s: torch.Tensor | None,
    ) -> torch.Tensor:
        parts = [self.med_enc(med), self.ont_enc(ont_topo)]
        if not self.universal_only and self.go_enc is not None and self.dom_enc is not None:
            assert go_s is not None and dom_s is not None
            parts.append(self.go_enc(go_s))
            parts.append(self.dom_enc(dom_s))
        z = self.gene_fuse(torch.cat(parts, dim=-1))
        return self.gene_res(z)

    def forward(
        self,
        med_a: torch.Tensor,
        med_b: torch.Tensor,
        ont_a: torch.Tensor,
        ont_b: torch.Tensor,
        pair_x: torch.Tensor,
        go_a: torch.Tensor | None = None,
        go_b: torch.Tensor | None = None,
        dom_a: torch.Tensor | None = None,
        dom_b: torch.Tensor | None = None,
        ctx_x: torch.Tensor | None = None,
        has_cell: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_a = self._encode_gene(med_a, ont_a, go_a, dom_a)
        z_b = self._encode_gene(med_b, ont_b, go_b, dom_b)
        sym = torch.cat([0.5 * (z_a + z_b), torch.abs(z_a - z_b), z_a * z_b], dim=-1)
        h_sem = self.sem_pair_enc(sym)
        h_pair = self.pair_enc(pair_x)
        h = self.fusion_in(torch.cat([h_sem, h_pair], dim=-1))

        if (
            not self.universal_only
            and self.ctx_enc is not None
            and self.film_head is not None
            and self.ctx_skip is not None
            and ctx_x is not None
            and has_cell is not None
        ):
            gate = has_cell.unsqueeze(-1)
            c_h = self.ctx_enc(ctx_x)
            gamma, beta = self.film_head(c_h).chunk(2, dim=-1)
            h = h * (1.0 + gate * 0.5 * torch.tanh(gamma)) + gate * (beta + self.ctx_skip(c_h))

        h = self.res1(h)
        h = self.res2(h)
        return self.out(h)
