#!/usr/bin/env python3
"""CellGemma-E4B (Google DeepMind, Dec 2026) — frontier virtual-cell reference for SLB v1.1.

`google/cellgemma-e4b` is an Apache 2.0, ungated Gemma-4 E4B causal LM (8B total /
4.5B effective, 42 layers) whose tokenizer extends the base vocabulary with ~20K
human protein-coding gene symbols as single tokens. It was pretrained on WikiCrow text,
knowledge-graph sentences, and non-perturbation scRNA-seq (scBaseCount, CELLxGENE, HCA),
then fine-tuned on 10 public perturbation datasets (Tahoe-100M, SciPlex, EmeraldBay,
LINCS L1000, Norman combinatorial CRISPRa, Nadig/Replogle CRISPRi in HepG2/Jurkat/K562/RPE1,
VCC, Parse, Dong, TISCH2). Several of those corpora overlap SLB human test screens, so this
runs as an out-of-protocol frontier reference (`uses_text_fm=True`), not an apples-to-apples
SLB baseline.

Modes:
  (default)           Score `cellgemma_e4b_tokens` on SLB v1.1 human tracks (main, xmech, loao) on CPU.
  --extract-tokens    Rebuild `data/features/cellgemma_e4b_tokens.parquet` on CPU from the
                      safetensors embedding tables (no full model load, no GPU).
  --extract-pert      GPU (RTX 3090). One forward pass per `Gene knockdown:` prompt in the
                      exact trained template, extracting the last-layer hidden state at
                      `Target: `, the first-step sign logits, and the +GENE/-GENE conditioned
                      gene-logit profiles over every vocab gene. Includes double-KO prompts
                      (two consecutive `Gene knockdown:` entries) for switching and paralog
                      pairs. `--benchmark N` measures throughput and exits without saving.
  --score-pert        Supervised SLB probe (`cellgemma_e4b_pert`) over the extracted
                      contextualized hidden states (needs --extract-pert output).
  --score-zero-sl     Native zero-SL evaluation (`cellgemma_e4b_zero_sl`) from the signed
                      +GENE/-GENE logit profiles; no SLB training pairs (needs --extract-pert).

Token facts (verified against the shipped tokenizer): each human gene symbol is a single
token (96.7% of SLB human genes); `+GENE`/`-GENE` are NOT single tokens but the global sign
tokens `+`/`-` followed by the gene token, so the signed static views differ from the plain
gene token by a gene-independent constant before unit normalization. The informative static
views are the 2,560-d input embedding and the 10,752-d (42x256) Per-Layer-Embedding
token-identity row (`model.embed_tokens_per_layer.weight`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import run_standard_tracks, sample_signed_training_pairs
from sl.ancestry import combine_loao_folds
from sl.data import DATA_DIR, load_families, load_split
from sl.eval import evaluate, evaluate_df, save_result
from sl.features import load_gene_embeddings, load_human_cell_context

torch.set_num_threads(8)

MODEL_ID = "google/cellgemma-e4b"
TOKENS_PARQUET = DATA_DIR / "features" / "cellgemma_e4b_tokens.parquet"
PERT_DIR = DATA_DIR / "features" / "cellgemma_e4b_pert"

FM_VIEWS = ("cellgemma_gene", "cellgemma_plus", "cellgemma_minus", "cellgemma_ple")

NOTES_TOKENS = (
    "Out-of-protocol frontier reference: google/cellgemma-e4b (Apache 2.0) static gene-token "
    "embeddings (2,560-d input token + 10,752-d Per-Layer-Embedding token-identity rows + signed "
    "+GENE/-GENE compositions) with cancer cell-line multi-omics FiLM conditioning. CellGemma is a "
    "text/KG/perturbation virtual-cell FM pretrained on WikiCrow, kg_sentences, and scBaseCount/"
    "CELLxGENE/HCA scRNA-seq and fine-tuned on Tahoe-100M, SciPlex, EmeraldBay, LINCS L1000, Norman "
    "combinatorial CRISPRa, Nadig/Replogle CRISPRi (HepG2/Jurkat/K562/RPE1), VCC, Parse, Dong, and "
    "TISCH2; several of these corpora likely overlap SLB human test genes and screens, so scores "
    "are not comparable to ID-free baselines."
)
NOTES_PERT = (
    "Out-of-protocol frontier reference: google/cellgemma-e4b (Apache 2.0) contextualized "
    "Gene-knockdown last-layer hidden states at 'Target: ' from the exact trained prompt template "
    "(KG-sentence perturbation text, cell-line basal-expression 'Source:', K562-CRISPRi mean-shift "
    "'Mean Global prediction:'), with cancer cell-line multi-omics FiLM conditioning. CellGemma is a "
    "text/KG/perturbation virtual-cell FM whose pretraining corpora (scBaseCount, CellxGene, "
    "Replogle, Norman, Tahoe, KG sentences) likely overlap SLB test genes; scores are not comparable "
    "to ID-free baselines."
)
NOTES_ZERO_SL = (
    "Zero-SL native evaluation: google/cellgemma-e4b (Apache 2.0) signed +GENE/-GENE first-step "
    "logit response profiles delta_l(c, g) from exact-template Gene-knockdown prompts, composed into "
    "pair scores with zero SLB training pairs (formula selected on val). Out-of-protocol frontier "
    "reference: CellGemma's pretraining corpora (scBaseCount, CellxGene, Replogle, Norman, Tahoe, "
    "KG sentences) likely overlap SLB test genes; scores are not comparable to ID-free baselines."
)


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _unit_rows(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if m.ndim != 2 or m.shape[1] == 0:
        n = m.shape[0] if m.ndim >= 1 else 0
        return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=bool)
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    has = nrm[:, 0] > 1e-6
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[~has] = 0.0
    return out, has


def single_token_gene_ids(tok) -> dict[str, int]:
    """SLB human genes that tokenize to exactly one token (the CellGemma gene-native vocabulary)."""
    fam = load_families()
    genes = sorted(fam.filter(pl.col("species") == "human")["gene"].to_list())
    out: dict[str, int] = {}
    for g in genes:
        ids = tok(g, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and tok.decode(ids) == g:
            out[g] = int(ids[0])
    return out


# --------------------------------------------------------------------------------------
# --extract-tokens: static token tables from the safetensors embedding shards (CPU only)
# --------------------------------------------------------------------------------------


def extract_token_features() -> Path:
    import pyarrow as pa
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    snap = Path(snapshot_download(MODEL_ID))
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    gene_ids = single_token_gene_ids(tok)
    if not gene_ids:
        raise RuntimeError("No SLB human genes resolved to single CellGemma tokens")
    plus_id = tok("+", add_special_tokens=False)["input_ids"][0]
    minus_id = tok("-", add_special_tokens=False)["input_ids"][0]

    names = sorted(gene_ids)
    ids = torch.tensor([gene_ids[g] for g in names], dtype=torch.long)
    with safe_open(snap / index["model.embed_tokens.weight"], framework="pt") as f:
        emb = f.get_tensor("model.embed_tokens.weight")
        rows = emb[ids].float().numpy().astype(np.float32)
        e_plus = emb[plus_id].float().numpy().astype(np.float32)
        e_minus = emb[minus_id].float().numpy().astype(np.float32)
        del emb
    # Per-Layer-Embedding token-identity rows: [vocab, num_layers * per_layer_dim] = [282240, 10752]
    with safe_open(snap / index["model.embed_tokens_per_layer.weight"], framework="pt") as f:
        ple = f.get_tensor("model.embed_tokens_per_layer.weight")
        ple_rows = ple[ids].float().numpy().astype(np.float32)
        del ple
    assert np.isfinite(rows).all() and np.isfinite(ple_rows).all()

    def _fsl(mat: np.ndarray) -> pa.Array:
        flat = pa.array(mat.reshape(-1), type=pa.float32())
        return pa.FixedSizeListArray.from_arrays(flat, mat.shape[1])

    fam = load_families()
    n_human = fam.filter(pl.col("species") == "human").height
    df = pl.from_arrow(
        pa.table(
            {
                "species": pa.array(["human"] * len(names)),
                "gene_id": pa.array(names),
                "gene": _fsl(rows),
                "plus": _fsl(rows + e_plus[None, :]),
                "minus": _fsl(rows + e_minus[None, :]),
                "ple": _fsl(ple_rows),
            }
        )
    )
    TOKENS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(TOKENS_PARQUET)
    print(f"wrote {TOKENS_PARQUET}: {df.height} of {n_human} SLB human genes", flush=True)
    return TOKENS_PARQUET


# --------------------------------------------------------------------------------------
# cellgemma_e4b_tokens: static-token probe (CPU)
# --------------------------------------------------------------------------------------


class CellGemmaStore:
    def __init__(self) -> None:
        genes, embs = load_gene_embeddings("human", list(FM_VIEWS))
        self.genes = genes
        self.g2i = {g: i for i, g in enumerate(genes)}
        self.view: dict[str, np.ndarray] = {}
        self.has: dict[str, np.ndarray] = {}
        for v in FM_VIEWS:
            mat, h = _unit_rows(embs.get(v, np.zeros((len(genes), 1), dtype=np.float32)))
            self.view[v] = mat
            self.has[v] = h


class CellGemmaNet(nn.Module):
    """Symmetric pair probe over the four CellGemma static gene-token views with FiLM cell conditioning."""

    def __init__(self, d_ctx: int, d_pair: int) -> None:
        super().__init__()
        self.enc_v = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(65), nn.Linear(65, 96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 80), nn.LayerNorm(80)
                )
                for _ in FM_VIEWS
            ]
        )
        self.ctx_film = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 640))
        # One symmetric bilinear form per view plus the gene x PLE and plus x minus cross forms.
        self.bil = nn.ModuleList([nn.Linear(80, 12 * 10, bias=False) for _ in range(len(FM_VIEWS) + 2)])
        in_d = 3 * 320 + (len(FM_VIEWS) + 2) * 12 + d_pair + d_ctx
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(224, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor, cf: torch.Tensor) -> torch.Tensor:
        va = torch.cat([e(xa[:, i * 65:(i + 1) * 65]) for i, e in enumerate(self.enc_v)], dim=-1)
        vb = torch.cat([e(xb[:, i * 65:(i + 1) * 65]) for i, e in enumerate(self.enc_v)], dim=-1)
        sc, sh = self.ctx_film(cf).chunk(2, dim=-1)
        g = 1.0 + 0.25 * torch.tanh(sc)
        va = va * g + 0.25 * sh
        vb = vb * g + 0.25 * sh

        views_a = torch.stack([va[:, i * 80:(i + 1) * 80] for i in range(len(FM_VIEWS))], dim=1)
        views_b = torch.stack([vb[:, i * 80:(i + 1) * 80] for i in range(len(FM_VIEWS))], dim=1)
        bsz = va.shape[0]
        c = 0.5 / np.sqrt(10.0)
        bil = []
        for k in range(len(FM_VIEWS)):
            pa = self.bil[k](views_a[:, k]).view(bsz, 12, 10)
            pb = self.bil[k](views_b[:, k]).view(bsz, 12, 10)
            bil.append(c * ((pa * pb).sum(-1) + (pb * pa).sum(-1)))
        for k, (i, j) in enumerate(((0, 3), (1, 2))):  # gene x ple, plus x minus
            pa = self.bil[len(FM_VIEWS) + k](views_a[:, i]).view(bsz, 12, 10)
            qb = self.bil[len(FM_VIEWS) + k](views_b[:, j]).view(bsz, 12, 10)
            pb = self.bil[len(FM_VIEWS) + k](views_b[:, i]).view(bsz, 12, 10)
            qa = self.bil[len(FM_VIEWS) + k](views_a[:, j]).view(bsz, 12, 10)
            bil.append(c * ((pa * qb).sum(-1) + (pb * qa).sum(-1)))

        sym = torch.cat([0.5 * (va + vb), torch.abs(va - vb), va * vb, *bil, pf, cf], dim=-1)
        return self.head(sym)


def _fit_predict_tokens(
    store: CellGemmaStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    fit_mask = np.array([g in tr_genes for g in store.genes], dtype=bool)
    h_ctx = load_human_cell_context(tr_genes if len(tr_genes) >= 32 else None)

    # Per-view train-gene centering + 64-d SVD, fit strictly on training genes only.
    cent: dict[str, np.ndarray] = {}
    svd_tok: dict[str, np.ndarray] = {}
    for vi, v in enumerate(FM_VIEWS):
        raw, has = store.view[v], store.has[v]
        vf = fit_mask & has
        mu = raw[vf].mean(axis=0, keepdims=True) if vf.sum() > 8 else np.zeros((1, raw.shape[1]), dtype=np.float32)
        cent[v] = np.where(has[:, None], raw - mu, 0.0).astype(np.float32)
        k = min(64, int(vf.sum()) - 1, raw.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, n_iter=3, random_state=seed + vi).fit(raw[vf])
        z = np.zeros((len(store.genes), 64), dtype=np.float32)
        z[has, :k] = svd.transform(raw[has]).astype(np.float32)
        sd = np.maximum(z[vf].std(axis=0, keepdims=True), 1e-5)
        z = np.clip((z / sd) * has[:, None], -6.0, 6.0).astype(np.float32)
        svd_tok[v] = z
    G_tok = np.hstack([np.column_stack([svd_tok[v], store.has[v].astype(np.float32)]) for v in FM_VIEWS]).astype(
        np.float32
    )  # 4 * 65 = 260d

    def _extract(df_in: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ga, gb, ctxs = df_in["gene_a"].to_list(), df_in["gene_b"].to_list(), df_in["context"].to_list()
        ia = np.array([store.g2i.get(g, -1) for g in ga], dtype=np.int32)
        ib = np.array([store.g2i.get(g, -1) for g in gb], dtype=np.int32)
        ok = (ia >= 0) & (ib >= 0)
        ia_s, ib_s = np.maximum(ia, 0), np.maximum(ib, 0)
        xa = np.where(ok[:, None], G_tok[ia_s], 0.0).astype(np.float32)
        xb = np.where(ok[:, None], G_tok[ib_s], 0.0).astype(np.float32)

        pf_parts = [ok.astype(np.float32)[:, None]]
        for v in FM_VIEWS:
            hv = store.has[v]
            both = ok & hv[ia_s] & hv[ib_s]
            cos_raw = (store.view[v][ia_s] * store.view[v][ib_s]).sum(axis=1)
            pf_parts.append(
                np.column_stack(
                    [
                        both.astype(np.float32),
                        0.5 * (hv[ia_s].astype(np.float32) + hv[ib_s].astype(np.float32)),
                        both * cos_raw,
                        both * (cent[v][ia_s] * cent[v][ib_s]).sum(axis=1),
                        both * np.sqrt(np.maximum(2.0 - 2.0 * cos_raw, 0.0)),
                    ]
                )
            )
        pf = np.hstack(pf_parts).astype(np.float32)
        pfc, stc = h_ctx.extract_pair_features(ctxs, ga, gb)
        cf = np.column_stack([pfc, stc[:, :24]]).astype(np.float32)
        return xa, xb, pf, cf

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=110_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf, cf = _extract(tr_sub)

    net = CellGemmaNet(d_ctx=cf.shape[1], d_pair=pf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=8e-5)
    net.train()
    for _ in range(12):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net(
                torch.from_numpy(xa[idx]), torch.from_numpy(xb[idx]),
                torch.from_numpy(pf[idx]), torch.from_numpy(cf[idx]),
            )
            wb = torch.from_numpy(w_tr[idx])
            lbce = (
                F.binary_cross_entropy_with_logits(out[:, 0], torch.from_numpy(y_tr[idx]), reduction="none") * wb
            ).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
            loss = lbce + 0.45 * lepi
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(te_df), 16384):
            sub = te_df.slice(s0, min(16384, len(te_df) - s0))
            ea = _extract(sub)
            o = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    return preds


# --------------------------------------------------------------------------------------
# --extract-pert: GPU contextualized `Gene knockdown:` extraction (RTX 3090)
# --------------------------------------------------------------------------------------

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TOP_SOURCE_GENES = 1000  # model-card template: top-1,000 expressed genes, ranked highest first


class PertPromptBuilder:
    """Exact-template CellGemma perturbation prompts for SLB (context, gene[, gene]) queries.

    The perturbation text uses each gene's knowledge-graph sentence (`kg_sentences.json`),
    matching the genetic-perturbation format CellGemma was fine-tuned on; combinatorial
    knockdowns are consecutive `Gene knockdown:` entries. `Source:` is the SLB cell line's
    basal expression ranked over single-token genes (top 1,000); `Mean Global prediction:`
    applies the shipped K562 CRISPRi mean-shift vector to that same basal profile, matching
    the genetic-perturbation decoder. Contexts that do not resolve to a DepMap cell line in
    `x0_human.npz` fall back to the pan-cancer mean basal profile.
    """

    def __init__(self) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        kg_raw = json.loads(Path(hf_hub_download(MODEL_ID, "kg_sentences.json")).read_text())
        self.kg = {g: str(s).strip() for g, s in kg_raw.items()}
        gene_ids = single_token_gene_ids(tok)
        # Query genes must be single tokens and have a knowledge-graph sentence.
        self.queryable = sorted(set(gene_ids) & set(self.kg))
        self.gene_ids = gene_ids
        self.profile_genes = sorted(gene_ids)  # canonical profile axis order
        md_raw = json.loads(Path(hf_hub_download(MODEL_ID, "decoders/k562/mean_delta_global.json")).read_text())

        z = np.load(DATA_DIR / "x0_human.npz", allow_pickle=True)
        x0 = np.asarray(z["expression_values"], dtype=np.float32)
        x0_g2i = {str(g): i for i, g in enumerate(z["expression_genes"])}
        keep = [i for i, g in enumerate(self.profile_genes) if g in x0_g2i]
        cols = [x0_g2i[self.profile_genes[i]] for i in keep]
        self.prof_x0 = np.zeros((x0.shape[0], len(self.profile_genes)), dtype=np.float32)
        self.prof_x0[:, keep] = x0[:, cols]
        x0_mean = np.nanmean(x0, axis=0)
        self.prof_mean = np.array(
            [x0_mean[x0_g2i[g]] if g in x0_g2i else 0.0 for g in self.profile_genes], dtype=np.float32
        )
        self.prof_md = np.array([float(md_raw.get(g, 0.0)) for g in self.profile_genes], dtype=np.float32)
        self._ctx_cache: dict[str, tuple[str, str]] = {}

    def _context_lists(self, context: str, ctx_rows: dict[str, int]) -> tuple[str, str]:
        if context in self._ctx_cache:
            return self._ctx_cache[context]
        row = ctx_rows.get(context, 0)
        vals = self.prof_x0[row - 1] if row > 0 else self.prof_mean
        order = np.argsort(vals)[::-1]
        source = " ".join(self.profile_genes[i] for i in order[:TOP_SOURCE_GENES] if vals[i] > 0)
        baseline = np.maximum(0.0, vals + self.prof_md)
        order_b = np.argsort(baseline)[::-1]
        mean_pred = " ".join(self.profile_genes[i] for i in order_b[:TOP_SOURCE_GENES] if baseline[i] > 0)
        self._ctx_cache[context] = (source, mean_pred)
        return source, mean_pred

    def build(self, context: str, genes: tuple[str, ...], ctx_rows: dict[str, int]) -> str:
        parts = [f"Gene knockdown: {self.kg[g]}" for g in genes]
        source, mean_pred = self._context_lists(context, ctx_rows)
        return (
            f"{PREAMBLE}\n\n" + "\n".join(parts) + "\n\n"
            f"Source: {source}\n\nMean Global prediction: {mean_pred}\nTarget: "
        )

    def est_tokens(self, genes: tuple[str, ...]) -> int:
        return 2100 + sum(len(self.kg[g]) for g in genes) // 3


def _context_row_map(human_ctx) -> dict[str, int]:
    """Pre-resolve every SLB human context string to an x0 cell-bank row (0 = pan-cancer mean)."""
    contexts: set[str] = set()
    for sp in ("train", "val", "test", "xmech_test", "loao_afr_test", "loao_eas_test", "loao_eur_test"):
        df = load_split(sp, species="human")
        if df.height:
            contexts.update(df["context"].unique().to_list())
    return {c: int(human_ctx.resolve_rows([c])[0]) for c in sorted(contexts)}


def _pert_query_plan(
    builder: PertPromptBuilder, splits: list[str], max_singles: int, max_doubles: int
) -> pl.DataFrame:
    """Single (context, gene) prompts ranked by pair frequency plus double-KO prompts for
    multi-context switching pairs and paralog pairs, under explicit budgets.

    Every (context, gene) touched by a chosen double prompt is force-included as a single so
    the zero-SL non-additivity comparison never mixes coverage.
    """
    queryable = set(builder.queryable)
    frames = [
        load_split(sp, species="human").select(["context", "gene_a", "gene_b", "is_paralog"]).with_columns(pl.lit(sp).alias("split"))
        for sp in splits
    ]
    allp = pl.concat(frames).filter(
        pl.col("gene_a").is_in(queryable) & pl.col("gene_b").is_in(queryable)
    )

    freq = (
        pl.concat(
            [
                allp.group_by(["context", "gene_a"]).agg(pl.len().alias("n")).rename({"gene_a": "gene"}),
                allp.group_by(["context", "gene_b"]).agg(pl.len().alias("n")).rename({"gene_b": "gene"}),
            ]
        )
        .group_by(["context", "gene"])
        .agg(pl.col("n").sum())
        .sort("n", descending=True)
    )

    pair_ctx = (
        allp.group_by(["gene_a", "gene_b"])
        .agg(
            pl.col("context").n_unique().alias("n_ctx"),
            pl.col("is_paralog").first().alias("is_paralog"),
            pl.len().alias("n"),
        )
        .sort("n", descending=True)
    )
    # Double-KO prompts: pairs observed in >= 4 distinct contexts (the switching set) or
    # paralog pairs, one prompt per (pair, context). `max_doubles` bounds double PROMPTS,
    # split evenly between switching and paralog rows, most frequent first.
    pair_ctx = pair_ctx.with_columns(
        ((pl.col("n_ctx") >= 4) & ~pl.col("is_paralog")).alias("is_switch")
    )
    ctx_of = allp.select(["context", "gene_a", "gene_b"]).unique()

    def _double_rows(mask: pl.Expr, cap: int) -> pl.DataFrame:
        cand = pair_ctx.filter(mask).select(["gene_a", "gene_b", "n"])
        return (
            cand.join(ctx_of, on=["gene_a", "gene_b"], how="inner")
            .sort(["n", "gene_a", "gene_b"], descending=[True, False, False])
            .head(max(cap, 0))
            .with_columns(pl.lit("double").alias("kind"))
        )

    dbl_rows = pl.concat(
        [
            _double_rows(pl.col("is_switch"), max_doubles // 2),
            _double_rows(pl.col("is_paralog"), max_doubles - max_doubles // 2),
        ]
    ).unique(subset=["context", "gene_a", "gene_b"], keep="first")

    must = (
        pl.concat(
            [
                dbl_rows.select(["context", pl.col("gene_a").alias("gene")]),
                dbl_rows.select(["context", pl.col("gene_b").alias("gene")]),
            ]
        )
        .unique()
        .join(freq, on=["context", "gene"], how="inner")
    )
    fill = freq.join(must.select(["context", "gene"]), on=["context", "gene"], how="anti").head(
        max(0, max_singles - must.height)
    )
    singles = (
        pl.concat([must, fill])
        .with_columns(pl.lit("single").alias("kind"), pl.lit(None, dtype=pl.String).alias("gene_b"))
        .select(["context", "gene", "gene_b", "kind", "n"])
        .rename({"gene": "gene_a"})
    )
    doubles = dbl_rows.select(["context", "gene_a", "gene_b", "kind", "n"])
    return pl.concat([singles, doubles])


def extract_pert(args: argparse.Namespace) -> None:
    """GPU extraction: last-layer hidden at `Target: `, first-step sign logits, and
    +GENE/-GENE conditioned gene-logit profiles, one prompt forward plus two 1-token decodes.
    With --append, already-extracted (context, gene_a, gene_b, kind) rows are skipped and new
    rows are concatenated onto the existing manifest/npz."""
    if not torch.cuda.is_available():
        raise SystemExit("--extract-pert needs CUDA; rerun once the RTX 3090 is free")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    builder = PertPromptBuilder()
    h_ctx = load_human_cell_context()
    ctx_rows = _context_row_map(h_ctx)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"  # keeps the final real token at index -1 and sliding windows intact
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    queries = _pert_query_plan(builder, args.splits.split(","), args.max_prompts, args.max_doubles)
    if args.append and (PERT_DIR / "manifest.parquet").exists():
        # Null join keys never match in polars, so singles (gene_b=None) would always look new;
        # cast all-single manifests back to String and use "" as the join sentinel.
        done = (
            pl.read_parquet(PERT_DIR / "manifest.parquet")
            .select(["context", "gene_a", "gene_b", "kind"])
            .with_columns(pl.col("gene_b").cast(pl.String).fill_null(""))
        )
        queries = queries.with_columns(pl.col("gene_b").fill_null("")).join(
            done, on=["context", "gene_a", "gene_b", "kind"], how="anti"
        )
        print(f"append mode: {queries.height} new prompts after skipping already-extracted rows", flush=True)
    n_singles = queries.filter(pl.col("kind") == "single").height
    n_doubles = queries.filter(pl.col("kind") == "double").height
    n_plan = queries.height
    print(f"extraction plan: {n_singles} single + {n_doubles} double prompts", flush=True)

    # Batch near-equal-length prompts together to limit padding waste. Benchmark mode takes the
    # longest prompts first so throughput and peak VRAM are worst-case numbers.
    queries = queries.with_columns(
        pl.struct(["gene_a", "gene_b"]).map_elements(
            lambda s: builder.est_tokens((s["gene_a"],) + ((s["gene_b"],) if s["gene_b"] else ())),
            return_dtype=pl.Int64,
        ).alias("est_len")
    ).sort("est_len", descending=True)
    if args.benchmark:
        queries = queries.head(args.benchmark)
    if queries.height == 0:
        print("nothing to extract", flush=True)
        return

    plus_id = tok("+", add_special_tokens=False)["input_ids"][0]
    minus_id = tok("-", add_special_tokens=False)["input_ids"][0]
    profile_ids = torch.tensor([builder.gene_ids[g] for g in builder.profile_genes], device=device)
    softcap = 30.0

    def _head(h: torch.Tensor) -> torch.Tensor:
        """Gemma4 causal-LM head (tied embeddings) with the final-logit softcap, on selected rows only."""
        lg = model.lm_head(h.to(model.lm_head.weight.dtype)).float()
        return softcap * torch.tanh(lg / softcap)

    hidden_all, up_all, dn_all, meta = [], [], [], []
    t0 = time.time()
    n_done = 0
    n_tok = 0
    torch.cuda.reset_peak_memory_stats()

    PERT_DIR.mkdir(parents=True, exist_ok=True)

    # Merge any previous extraction once up front so every checkpoint flush (and the final
    # one) writes the complete accumulated state; a crash then only loses work since the
    # last flush, and --append resumes from the manifest.
    if not args.benchmark and args.append and (PERT_DIR / "pert.npz").exists():
        prev = pl.read_parquet(PERT_DIR / "manifest.parquet")
        zp = np.load(PERT_DIR / "pert.npz")
        meta.insert(0, prev.drop("row").with_columns(pl.col("gene_b").cast(pl.String)))
        hidden_all.insert(0, zp["hidden"].astype(np.float32))
        up_all.insert(0, zp["logit_up"].astype(np.float16))
        dn_all.insert(0, zp["logit_dn"].astype(np.float16))
        print(f"append mode: resuming from {prev.height} existing rows", flush=True)
        del zp

    def flush(final: bool) -> None:
        manifest = pl.concat(meta).with_row_index("row")
        hidden = np.concatenate(hidden_all, axis=0)
        up = np.concatenate(up_all, axis=0)
        dn = np.concatenate(dn_all, axis=0)
        for name, writer in (
            ("manifest.parquet", lambda p: manifest.write_parquet(p)),
            (
                "pert.npz",
                # a file handle, because np.savez appends ".npz" to bare paths
                lambda p: np.savez(
                    open(p, "wb"),
                    hidden=hidden,
                    logit_up=up,
                    logit_dn=dn,
                    profile_genes=np.array(builder.profile_genes),
                ),
            ),
        ):
            tmp = PERT_DIR / (name + ".tmp")
            writer(tmp)
            os.replace(tmp, PERT_DIR / name)
        print(
            f"  {'wrote' if final else 'checkpointed'} {manifest.height} rows to {PERT_DIR.name}/ "
            f"({(time.time() - t0) / 60:.1f} min elapsed)",
            flush=True,
        )

    for s0 in range(0, queries.height, args.batch):
        chunk = queries[s0 : s0 + args.batch]
        prompts = [
            builder.build(
                r["context"],
                (r["gene_a"],) + ((r["gene_b"],) if r["gene_b"] else ()),
                ctx_rows,
            )
            for r in chunk.iter_rows(named=True)
        ]
        enc = tok(
            [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device).long()
        B, L = ids.shape
        lens = am.sum(-1)
        pos = (am.cumsum(-1) - 1).clamp(min=0).long()  # 0-based RoPE positions; leading pads are masked

        with torch.no_grad():
            out = model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
            h_last = out.last_hidden_state[:, -1].float()  # left padding: last slot is `Target: `
            sign_step = _head(h_last)
            # Two sign decodes from the SAME prefill cache. transformers 5.x mutates a
            # DynamicCache even when use_cache=False, so the second decode would attend
            # over the first sign token (measured: mean 8.4 logits drift on the +-30 softcap
            # scale). Recording + crop(-1) rolls the cache back exactly (verified bit-exact).
            out.past_key_values.activate_past_recording()
            dec_am = torch.cat([am, torch.ones(B, 1, dtype=torch.long, device=device)], dim=1)
            dec_pos = lens.long().unsqueeze(1)
            logits_up = _head(
                model.model(
                    input_ids=torch.full((B, 1), plus_id, dtype=torch.long, device=device),
                    attention_mask=dec_am,
                    position_ids=dec_pos,
                    past_key_values=out.past_key_values,
                    use_cache=True,
                ).last_hidden_state[:, -1].float()
            )
            out.past_key_values.crop(-1)
            logits_dn = _head(
                model.model(
                    input_ids=torch.full((B, 1), minus_id, dtype=torch.long, device=device),
                    attention_mask=dec_am,
                    position_ids=dec_pos,
                    past_key_values=out.past_key_values,
                    use_cache=False,
                ).last_hidden_state[:, -1].float()
            )

        hidden_all.append(h_last.cpu().numpy().astype(np.float32))
        up_all.append(logits_up[:, profile_ids].cpu().numpy().astype(np.float16))
        dn_all.append(logits_dn[:, profile_ids].cpu().numpy().astype(np.float16))
        meta.append(
            pl.DataFrame(
                {
                    "context": chunk["context"].to_list(),
                    "gene_a": chunk["gene_a"].to_list(),
                    "gene_b": pl.Series("gene_b", chunk["gene_b"].to_list(), dtype=pl.String),
                    "kind": chunk["kind"].to_list(),
                    "n": chunk["n"].to_list(),
                    "logit_plus": sign_step[:, plus_id].cpu().numpy().astype(np.float32).tolist(),
                    "logit_minus": sign_step[:, minus_id].cpu().numpy().astype(np.float32).tolist(),
                    "prompt_tokens": lens.cpu().numpy().astype(np.int32).tolist(),
                }
            )
        )
        n_done += B
        n_tok += int(lens.sum())
        if n_done % (args.batch * 20) < args.batch:
            rate = n_done / (time.time() - t0)
            print(
                f"  {n_done}/{queries.height} prompts | {rate:.2f} prompts/s | eta {(queries.height - n_done) / max(rate, 1e-9) / 60:.1f} min",
                flush=True,
            )
        if n_done % args.ckpt < args.batch and n_done < queries.height:
            flush(final=False)

    if args.benchmark:
        rate = n_done / (time.time() - t0)
        tok_rate = n_tok / (time.time() - t0)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"benchmark: {n_done} prompts / {n_tok:,} tokens in {time.time()-t0:.0f}s = {tok_rate:,.0f} tokens/s "
            f"(~{tok_rate * 8.9e-3:.1f} TFLOP/s at 8.9 GFLOP/token) | peak VRAM {peak_gb:.1f} GB "
            f"| full plan ({n_plan} prompts) would take {(n_plan / max(rate, 1e-9)) / 3600:.1f} h at this prompt rate",
            flush=True,
        )
        return

    flush(final=True)


# --------------------------------------------------------------------------------------
# --score-pert / --score-zero-sl (consume the GPU extraction)
# --------------------------------------------------------------------------------------


class PertStore:
    """Contextualized single-knockdown hidden states keyed by (context, gene)."""

    def __init__(self) -> None:
        manifest = pl.read_parquet(PERT_DIR / "manifest.parquet")
        z = np.load(PERT_DIR / "pert.npz", allow_pickle=True)
        self.profile_genes = [str(g) for g in z["profile_genes"]]
        self.g2p = {g: i for i, g in enumerate(self.profile_genes)}
        hidden = z["hidden"].astype(np.float32)
        self.hidden, self.has = _unit_rows(hidden)
        singles = manifest.filter(pl.col("kind") == "single")
        # Prefer the pair's own context; fall back to the gene's highest-frequency extracted context.
        self.ctx_gene: dict[tuple[str, str], int] = {}
        self.gene_best: dict[str, tuple[int, int]] = {}  # gene -> (row, n)
        for r in singles.iter_rows(named=True):
            self.ctx_gene[(r["context"], r["gene_a"])] = r["row"]
            best = self.gene_best.get(r["gene_a"])
            if best is None or r["n"] > best[1]:
                self.gene_best[r["gene_a"]] = (r["row"], r["n"])
        self.manifest = manifest


class PertProbeNet(nn.Module):
    """Symmetric pair probe over two contextualized knockdown hidden states with FiLM cell conditioning."""

    def __init__(self, d_ctx: int, d_pair: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.LayerNorm(65), nn.Linear(65, 96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 80), nn.LayerNorm(80)
        )
        self.ctx_film = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 160))
        self.bp = nn.Linear(80, 12 * 10, bias=False)
        self.bq = nn.Linear(80, 12 * 10, bias=False)
        in_d = 3 * 80 + 12 + d_pair + d_ctx
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, 224),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(224, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, pf: torch.Tensor, cf: torch.Tensor) -> torch.Tensor:
        sc, sh = self.ctx_film(cf).chunk(2, dim=-1)
        g = 1.0 + 0.25 * torch.tanh(sc)
        ua = self.enc(xa) * g + 0.25 * sh
        ub = self.enc(xb) * g + 0.25 * sh
        bsz = ua.shape[0]
        c = 0.5 / np.sqrt(10.0)
        bil = c * (
            (self.bp(ua).view(bsz, 12, 10) * self.bq(ub).view(bsz, 12, 10)).sum(-1)
            + (self.bp(ub).view(bsz, 12, 10) * self.bq(ua).view(bsz, 12, 10)).sum(-1)
        )
        sym = torch.cat([0.5 * (ua + ub), torch.abs(ua - ub), ua * ub, bil, pf, cf], dim=-1)
        return self.head(sym)


def _fit_predict_pert(
    store: PertStore,
    h_ctx,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 64-d SVD of the contextualized hidden states, fit strictly on train-gene single rows.
    singles = store.manifest.filter(pl.col("kind") == "single")
    tr_genes = set(tr_df["gene_a"].to_list()) | set(tr_df["gene_b"].to_list())
    fit_rows = np.array(
        [r["row"] for r in singles.iter_rows(named=True) if r["gene_a"] in tr_genes], dtype=np.int64
    )
    H = store.hidden  # unit-normalized (N, 2560)
    if len(fit_rows) >= 16:
        svd = TruncatedSVD(n_components=64, n_iter=4, random_state=seed).fit(H[fit_rows])
        G_all = svd.transform(H).astype(np.float32)
    else:
        G_all = H[:, :64].copy()
    G_all /= np.maximum(np.linalg.norm(G_all, axis=1, keepdims=True), 1e-8)
    sd = np.maximum(G_all[fit_rows].std(axis=0, keepdims=True), 1e-5) if len(fit_rows) >= 16 else 1.0
    G_all = np.clip(G_all / sd, -6.0, 6.0).astype(np.float32)
    G_all *= store.has[:, None]  # zero rows for uncovered queries

    def _extract(df_in: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ga, gb, ctxs = df_in["gene_a"].to_list(), df_in["gene_b"].to_list(), df_in["context"].to_list()
        n = len(ga)
        xa = np.zeros((n, 65), dtype=np.float32)
        xb = np.zeros((n, 65), dtype=np.float32)
        pf = np.zeros((n, 3), dtype=np.float32)
        for i, (a, b, c) in enumerate(zip(ga, gb, ctxs)):
            ra = store.ctx_gene.get((c, a))
            if ra is None:
                best = store.gene_best.get(a)
                ra = best[0] if best is not None else None
            rb = store.ctx_gene.get((c, b))
            if rb is None:
                best = store.gene_best.get(b)
                rb = best[0] if best is not None else None
            ha = float(ra is not None)
            hb = float(rb is not None)
            va = G_all[ra] if ra is not None else np.zeros(64, dtype=np.float32)
            vb = G_all[rb] if rb is not None else np.zeros(64, dtype=np.float32)
            xa[i, :64] = va
            xa[i, 64] = ha
            xb[i, :64] = vb
            xb[i, 64] = hb
            pf[i, 0] = ha * hb
            pf[i, 1] = 0.5 * (ha + hb)
            pf[i, 2] = (ha * hb) * float(va @ vb)
        pfc, stc = h_ctx.extract_pair_features(ctxs, ga, gb)
        cf = np.column_stack([pfc, stc[:, :24]]).astype(np.float32)
        return xa, xb, pf, cf

    tr_sub, w_tr, epi_tr = sample_signed_training_pairs(tr_df, max_pairs=110_000, seed=seed)
    y_tr = tr_sub["label"].to_numpy().astype(np.float32)
    xa, xb, pf, cf = _extract(tr_sub)

    net = PertProbeNet(d_ctx=cf.shape[1], d_pair=pf.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=8e-5)
    net.train()
    for _ in range(12):
        perm = rng.permutation(len(y_tr))
        for s0 in range(0, len(y_tr), 1024):
            idx = perm[s0:s0 + 1024]
            out = net(
                torch.from_numpy(xa[idx]), torch.from_numpy(xb[idx]),
                torch.from_numpy(pf[idx]), torch.from_numpy(cf[idx]),
            )
            wb = torch.from_numpy(w_tr[idx])
            lbce = (
                F.binary_cross_entropy_with_logits(out[:, 0], torch.from_numpy(y_tr[idx]), reduction="none") * wb
            ).mean()
            lepi = (F.smooth_l1_loss(out[:, 1], torch.from_numpy(epi_tr[idx]), reduction="none") * wb).mean()
            loss = lbce + 0.45 * lepi
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    preds = np.empty(len(te_df), dtype=np.float64)
    with torch.no_grad():
        for s0 in range(0, len(te_df), 16384):
            sub = te_df.slice(s0, min(16384, len(te_df) - s0))
            ea = _extract(sub)
            o = net(*[torch.from_numpy(a) for a in ea])
            preds[s0:s0 + len(sub)] = (o[:, 0] + 0.45 * o[:, 1]).numpy()
    return preds


def score_pert() -> None:
    if not PERT_DIR.exists():
        raise SystemExit(f"{PERT_DIR} missing; run --extract-pert on the GPU first")
    store = PertStore()
    h_ctx = load_human_cell_context()
    run_standard_tracks(
        name="cellgemma_e4b_pert",
        family="Frontier Virtual-Cell Text FM (Graph-Free)",
        year="2026",
        paper="CellGemma-E4B, Google DeepMind (Dec 2026), google/cellgemma-e4b",
        notes=NOTES_PERT,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_pert(store, h_ctx, tr, va, te, u, s, t),
        human_only=True,
        uses_text_fm=True,
    )


def score_zero_sl() -> None:
    """Native zero-SL: signed +GENE/-GENE logit-profile scores with no SLB training pairs.

    Fixed score family (evaluated on val, single winner reported on test):
      cross_response  -mean of delta_l(c,A)[B] and delta_l(c,B)[A]
      profile_cos     cosine of delta_l(c,A) and delta_l(c,B)
      double_self     -mean of delta_l(c,AB)[A] and delta_l(c,AB)[B]
      double_nonadd   -||delta_l(c,AB) - delta_l(c,A) - delta_l(c,B)||
    """
    if not PERT_DIR.exists():
        raise SystemExit(f"{PERT_DIR} missing; run --extract-pert on the GPU first")
    manifest = pl.read_parquet(PERT_DIR / "manifest.parquet")
    z = np.load(PERT_DIR / "pert.npz", allow_pickle=True)
    up, dn = z["logit_up"].astype(np.float32), z["logit_dn"].astype(np.float32)
    delta = up - dn
    g2p = {str(g): i for i, g in enumerate(z["profile_genes"])}

    single = manifest.filter(pl.col("kind") == "single")
    dbl = manifest.filter(pl.col("kind") == "double")
    single_rows = {(r["context"], r["gene_a"]): r["row"] for r in single.iter_rows(named=True)}
    dbl_rows = {(r["context"], r["gene_a"], r["gene_b"]): r["row"] for r in dbl.iter_rows(named=True)}

    def _score(fn_name: str, row: pl.DataFrame) -> np.ndarray:
        ctx, ga, gb = row["context"], row["gene_a"], row["gene_b"]
        ra, rb = single_rows.get((ctx, ga)), single_rows.get((ctx, gb))
        if ra is None or rb is None:
            return np.zeros(1, dtype=np.float64)  # caller filters coverage before calling
        va, vb = delta[ra], delta[rb]
        if fn_name == "cross_response":
            return np.array([-0.5 * (va[g2p[gb]] + vb[g2p[ga]])], dtype=np.float64)
        if fn_name == "profile_cos":
            return np.array([float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))], dtype=np.float64)
        rd = dbl_rows.get((ctx, ga, gb), dbl_rows.get((ctx, gb, ga)))
        if fn_name == "double_self":
            if rd is None:
                return np.zeros(1, dtype=np.float64)
            vd = delta[rd]
            return np.array([-0.5 * (vd[g2p[ga]] + vd[g2p[gb]])], dtype=np.float64)
        if fn_name == "double_nonadd":
            if rd is None:
                return np.zeros(1, dtype=np.float64)
            e = delta[rd] - va - vb
            return np.array([-float(np.linalg.norm(e))], dtype=np.float64)
        raise KeyError(fn_name)

    def _eval_formula(name: str, split: str) -> tuple[dict, pl.DataFrame]:
        df = load_split(split, species="human")
        # Only rows with full coverage for the formula (both singles, plus the double when it needs one)
        keys_a = [single_rows.get((c, a)) is not None for c, a in zip(df["context"], df["gene_a"])]
        keys_b = [single_rows.get((c, b)) is not None for c, b in zip(df["context"], df["gene_b"])]
        cov = np.array(keys_a) & np.array(keys_b)
        if name.startswith("double"):
            dcov = np.array(
                [
                    (dbl_rows.get((c, a, b)) is not None) or (dbl_rows.get((c, b, a)) is not None)
                    for c, a, b in zip(df["context"], df["gene_a"], df["gene_b"])
                ]
            )
            cov &= dcov
        keep = np.flatnonzero(cov)
        sub = df[keep.tolist()]
        preds = np.array(
            [_score(name, r)[0] for r in sub.select(["context", "gene_a", "gene_b"]).iter_rows(named=True)],
            dtype=np.float64,
        )
        res = evaluate_df(sub, preds, split_name=split, boot=0)
        res["coverage"] = {"n_rows": int(cov.sum()), "n_total": int(len(df))}
        return res, sub

    names = ("cross_response", "profile_cos", "double_self", "double_nonadd")
    val_scores: dict[str, float] = {}
    val_cov: dict[str, int] = {}
    for name in names:
        res, _ = _eval_formula(name, "val")
        val_scores[name] = res["headline"]["sl_score"] if res["headline"]["sl_score"] is not None else -1.0
        val_cov[name] = res["coverage"]["n_rows"]
        print(
            f"  zero-SL[{name}] val SL={res['headline']['sl_score']} (coverage {res['coverage']['n_rows']}/{res['coverage']['n_total']})",
            flush=True,
        )
    # Prefer the best val formula with enough val support, then require nonzero test coverage.
    order = sorted(names, key=lambda n: val_scores.get(n, -1.0), reverse=True)
    preferred = next((n for n in order if val_cov.get(n, 0) >= 100), order[0])
    best, test_res = preferred, None
    for cand in [preferred] + [n for n in order if n != preferred]:
        test_res, _ = _eval_formula(cand, "test")
        best = cand
        if test_res["coverage"]["n_rows"] > 0:
            break
    test_res["selected_formula"] = best
    test_res["val_scores"] = val_scores
    test_res["headline"]["coverage"] = f"{test_res['coverage']['n_rows']}/{test_res['coverage']['n_total']}"

    meta = dict(
        family="Frontier Virtual-Cell Text FM (Graph-Free)",
        year="2026",
        paper="CellGemma-E4B, Google DeepMind (Dec 2026), google/cellgemma-e4b",
        notes=NOTES_ZERO_SL,
        uses_text_fm=True,
    )
    save_result("cellgemma_e4b_zero_sl", test_res, track="main", **meta)
    hl = test_res["headline"]
    print(
        f"  zero-SL main ({best}) SL={hl['sl_score']:.4f} | Path={hl.get('pathway')} Pol={hl.get('polarity')} "
        f"Ctx={hl.get('context')} Para={hl.get('paralog')} | coverage {test_res['coverage']}",
        flush=True,
    )

    # Same val-selected formula on the other human tracks, coverage-limited to extracted prompts.
    xmech_res, _ = _eval_formula(best, "xmech_test")
    xmech_res["selected_formula"] = best
    xmech_res["val_scores"] = val_scores
    xmech_res["headline"]["coverage"] = f"{xmech_res['coverage']['n_rows']}/{xmech_res['coverage']['n_total']}"
    save_result("cellgemma_e4b_zero_sl", xmech_res, track="xmech", **meta)
    xh = xmech_res["headline"]
    print(
        f"  zero-SL xmech ({best}) SL={xh['sl_score']:.4f} | Path={xh.get('pathway')} Pol={xh.get('polarity')} "
        f"| coverage {xmech_res['coverage']}",
        flush=True,
    )

    fold_res: dict[str, dict[str, Any]] = {}
    for anc, fold in (("AFR", "loao_afr_test"), ("EAS", "loao_eas_test"), ("EUR", "loao_eur_test")):
        fr, _ = _eval_formula(best, fold)
        blk = fr["species"].get("human", fr["headline"]) if "species" in fr else fr["headline"]
        fr["selected_formula"] = best
        fr["headline"]["coverage"] = f"{fr['coverage']['n_rows']}/{fr['coverage']['n_total']}"
        fold_res[anc] = {
            "split": fold,
            "headline": blk,
            "ancestries": {anc: blk},
            "screens": fr["screens"],
            "coverage": fr["coverage"],
        }
    comb = combine_loao_folds(fold_res)
    comb["selected_formula"] = best
    comb["val_scores"] = val_scores
    comb["fold_coverage"] = {a: fold_res[a]["coverage"] for a in fold_res}
    save_result("cellgemma_e4b_zero_sl", comb, track="loao", **meta)
    ch = comb["headline"]
    anc_s = " / ".join(f"{a}={comb['ancestries'][a]['sl_score']:.3f}" for a in ("AFR", "EAS", "EUR") if a in comb["ancestries"])
    print(
        f"  zero-SL loao ({best}) SL={ch['sl_score']:.4f} | Path={ch.get('pathway')} Pol={ch.get('polarity')} "
        f"Ctx={ch.get('context')} Para={ch.get('paralog')} | {anc_s} | fold coverage "
        f"{ {a: fold_res[a]['coverage']['n_rows'] for a in fold_res} }",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="CellGemma-E4B frontier reference for SLB v1.1")
    ap.add_argument("--extract-tokens", action="store_true", help="rebuild the static token parquet on CPU")
    ap.add_argument("--extract-pert", action="store_true", help="GPU: contextualized Gene knockdown extraction")
    ap.add_argument("--score-pert", action="store_true", help="supervised probe over extracted hidden states")
    ap.add_argument("--score-zero-sl", action="store_true", help="native zero-SL from signed logit profiles")
    ap.add_argument("--splits", type=str, default="train,val,test,xmech_test,loao_afr_test,loao_eas_test,loao_eur_test")
    ap.add_argument("--max-prompts", type=int, default=6000, help="budget for single-KD prompts")
    ap.add_argument("--max-doubles", type=int, default=1500, help="budget for double-KO prompts")
    ap.add_argument("--batch", type=int, default=4, help="4 fits the 3090 at ~20GB peak (6 OOMs on the PLE fp32 norm)")
    ap.add_argument("--benchmark", type=int, default=0, help="measure throughput on N prompts and exit")
    ap.add_argument("--ckpt", type=int, default=1000, help="checkpoint the extraction every N prompts")
    ap.add_argument("--append", action="store_true", help="skip already-extracted rows and append")
    args, _ = ap.parse_known_args()

    if args.extract_tokens:
        extract_token_features()
        return
    if args.extract_pert:
        extract_pert(args)
        return
    if args.score_pert:
        score_pert()
        return
    if args.score_zero_sl:
        score_zero_sl()
        return

    if not TOKENS_PARQUET.exists():
        extract_token_features()
    store = CellGemmaStore()
    run_standard_tracks(
        name="cellgemma_e4b_tokens",
        family="Frontier Virtual-Cell Text FM (Graph-Free)",
        year="2026",
        paper="CellGemma-E4B, Google DeepMind (Dec 2026), google/cellgemma-e4b",
        notes=NOTES_TOKENS,
        fit_predict_fn=lambda tr, va, te, u, s, t: _fit_predict_tokens(store, tr, va, te, u, s, t),
        human_only=True,
        uses_text_fm=True,
    )


if __name__ == "__main__":
    main()
