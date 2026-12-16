"""CellGemma-E4B data stores, extraction/zero-SL pipelines, and PyTorch pair probes.

`google/cellgemma-e4b` is an Apache 2.0 Gemma-4 E4B causal LM (42 layers, 2,560-d hidden state,
256-d per-layer embeddings across all 42 layers = 10,752-d PLE) whose tokenizer extends the base
vocabulary with ~20K human protein-coding gene symbols as single tokens. All supervised probes
operate strictly on frozen extracted representations without fine-tuning the 8B backbone.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "models"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from sl.data import DATA_DIR, ensure_data_links, load_families, load_split
from sl.eval import RESULT_SPLITS, evaluate_df, save_result
from sl.features import load_human_cell_context

MODEL_ID = "google/cellgemma-e4b"
TOKENS_PARQUET = DATA_DIR / "features" / "cellgemma_e4b_tokens.parquet"
PERT_DIR = DATA_DIR / "features" / "cellgemma_e4b_pert"

TOKEN_DIM = 2560
NUM_PLE_LAYERS = 42
PLE_LAYER_DIM = 256
PLE_DIM = NUM_PLE_LAYERS * PLE_LAYER_DIM

FAMILY = "Frontier Virtual-Cell Text FM (Graph-Free)"
YEAR = "2026"
PAPER = "CellGemma-E4B, Google DeepMind (Dec 2026), google/cellgemma-e4b"

NOTES_TOKENS = (
    "Out-of-protocol frontier reference with likely data leakage against SLB human screens: "
    "frozen google/cellgemma-e4b (Apache 2.0, no backbone fine-tuning) full 2,560-d input token "
    "embeddings and full 10,752-d (42x256) Per-Layer-Embedding rows with per-layer learned "
    "projections, signed +GENE/-GENE geometry, and cancer cell-line multi-omics FiLM conditioning. "
    "CellGemma is pretrained on WikiCrow, kg_sentences, and scBaseCount/CELLxGENE/HCA scRNA-seq "
    "and fine-tuned on Tahoe-100M, SciPlex, EmeraldBay, LINCS L1000, Norman combinatorial CRISPRa, "
    "Nadig/Replogle CRISPRi (HepG2/Jurkat/K562/RPE1), VCC, Parse, Dong, and TISCH2; several of "
    "these corpora likely overlap SLB human screens and test genes, so scores are not comparable "
    "to ID-free baselines."
)
NOTES_PERT = (
    "Out-of-protocol frontier reference with likely data leakage against SLB human screens: "
    "frozen google/cellgemma-e4b (Apache 2.0, no backbone fine-tuning) full 2,560-d contextualized "
    "Gene-knockdown last-layer hidden states at 'Target: ' and first-step sign logits from the "
    "exact trained prompt template (KG-sentence perturbation text, cell-line basal-expression "
    "'Source:', K562-CRISPRi mean-shift 'Mean Global prediction:'), with cancer cell-line "
    "multi-omics FiLM conditioning. CellGemma's pretraining and perturbation fine-tuning corpora "
    "(scBaseCount, CELLxGENE, Replogle, Norman, Tahoe, KG sentences) likely overlap SLB human "
    "screens and test genes, so scores are not comparable to ID-free baselines."
)
NOTES_ZERO_SL = (
    "Out-of-protocol frontier reference with likely data leakage against SLB human screens: "
    "zero-SL native evaluation using frozen google/cellgemma-e4b (Apache 2.0) signed +GENE/-GENE "
    "first-step logit response profiles delta_l(c, g) from exact-template Gene-knockdown prompts, "
    "composed into pair scores with zero SLB training pairs (formula selected on val). CellGemma's "
    "pretraining and perturbation fine-tuning corpora (scBaseCount, CELLxGENE, Replogle, Norman, "
    "Tahoe, KG sentences) likely overlap SLB human screens and test genes, so scores are not "
    "comparable to ID-free baselines."
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TOP_SOURCE_GENES = 1000  # model-card template: top-1,000 expressed genes, ranked highest first


# --------------------------------------------------------------------------------------
# Shared normalization and parquet helpers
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


def _unit_layers(m: np.ndarray) -> np.ndarray:
    """Unit-normalize a `(N, L, D)` per-layer embedding array independently per layer."""
    m = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.linalg.norm(m, axis=-1, keepdims=True)
    out = np.divide(m, np.maximum(nrm, 1e-8)).astype(np.float32)
    out[nrm[..., 0] <= 1e-6] = 0.0
    return out


def _parquet_matrix(df: pl.DataFrame, col: str, expected_dim: int) -> np.ndarray:
    """Read a fixed-size vector column directly to a contiguous `(N, D)` float32 array."""
    s = df[col]
    if isinstance(s.dtype, pl.Array):
        arr = np.asarray(s.to_numpy(), dtype=np.float32)
    else:
        raw = s.to_list()
        arr = np.zeros((len(raw), expected_dim), dtype=np.float32)
        for i, v in enumerate(raw):
            if v is not None and len(v) == expected_dim:
                arr[i] = np.asarray(v, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _standardize_1d(vals: np.ndarray, fit_idx: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    vals = np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(fit_idx) >= 2:
        sub = vals[fit_idx]
        mu = float(sub.mean())
        sd = max(float(sub.std()), 1e-4)
    else:
        mu, sd = 0.0, 1.0
    out = np.clip((vals - mu) / sd, -6.0, 6.0).astype(np.float32)
    out[~valid_mask] = 0.0
    return out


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
# --extract-pert: GPU contextualized `Gene knockdown:` extraction
# --------------------------------------------------------------------------------------


class PertPromptBuilder:
    """Exact-template CellGemma perturbation prompts for SLB (context, gene[, gene]) queries.

    The perturbation text uses each gene's knowledge-graph sentence (`kg_sentences.json`),
    matching the genetic-perturbation format CellGemma was fine-tuned on; combinatorial
    knockdowns are consecutive `Gene knockdown:` entries. `Source:` is the SLB cell line's
    basal expression ranked over single-token genes (top 1,000); `Mean Global prediction:`
    applies the shipped K562 CRISPRi mean-shift vector to that same basal profile. Contexts
    that do not resolve to a DepMap cell line in `x0_human.npz` fall back to the pan-cancer
    mean basal profile.
    """

    def __init__(self) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        kg_raw = json.loads(Path(hf_hub_download(MODEL_ID, "kg_sentences.json")).read_text())
        self.kg = {g: str(s).strip() for g, s in kg_raw.items()}
        gene_ids = single_token_gene_ids(tok)
        self.queryable = sorted(set(gene_ids) & set(self.kg))
        self.gene_ids = gene_ids
        self.profile_genes = sorted(gene_ids)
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


def _context_row_map(human_ctx, splits: list[str]) -> dict[str, int]:
    """Pre-resolve every SLB human context string to an x0 cell-bank row (0 = pan-cancer mean)."""
    contexts: set[str] = set()
    for sp in splits:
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
        load_split(sp, species="human")
        .select(["context", "gene_a", "gene_b", "is_paralog"])
        .with_columns(pl.lit(sp).alias("split"))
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
        raise SystemExit("--extract-pert needs CUDA; rerun once the GPU is free")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    builder = PertPromptBuilder()
    h_ctx = load_human_cell_context()
    ctx_rows = _context_row_map(h_ctx, args.splits.split(","))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"  # keeps the final real token at index -1 and sliding windows intact
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    queries = _pert_query_plan(builder, args.splits.split(","), args.max_prompts, args.max_doubles)
    if args.append and (PERT_DIR / "manifest.parquet").exists():
        # Null join keys never match in polars; map nulls to "" for the anti-join then restore None.
        done = (
            pl.read_parquet(PERT_DIR / "manifest.parquet")
            .select(["context", "gene_a", "gene_b", "kind"])
            .with_columns(pl.col("gene_b").cast(pl.String).fill_null(""))
        )
        queries = (
            queries.with_columns(pl.col("gene_b").fill_null(""))
            .join(done, on=["context", "gene_a", "gene_b", "kind"], how="anti")
            .with_columns(
                pl.when(pl.col("gene_b") == "").then(None).otherwise(pl.col("gene_b")).alias("gene_b")
            )
        )
        print(f"append mode: {queries.height} new prompts after skipping already-extracted rows", flush=True)
    n_singles = queries.filter(pl.col("kind") == "single").height
    n_doubles = queries.filter(pl.col("kind") == "double").height
    n_plan = queries.height
    print(f"extraction plan: {n_singles} single + {n_doubles} double prompts", flush=True)

    queries = queries.with_columns(
        pl.struct(["gene_a", "gene_b"])
        .map_elements(
            lambda s: builder.est_tokens((s["gene_a"],) + ((s["gene_b"],) if s["gene_b"] else ())),
            return_dtype=pl.Int64,
        )
        .alias("est_len")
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
        """Gemma-4 causal-LM head (tied embeddings) with final-logit softcap."""
        lg = model.lm_head(h.to(model.lm_head.weight.dtype)).float()
        return softcap * torch.tanh(lg / softcap)

    hidden_all, up_all, dn_all, meta = [], [], [], []
    t0 = time.time()
    n_done = 0
    n_tok = 0
    torch.cuda.reset_peak_memory_stats()

    PERT_DIR.mkdir(parents=True, exist_ok=True)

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
        manifest_tmp = PERT_DIR / "manifest.parquet.tmp"
        manifest.write_parquet(manifest_tmp)
        archive_tmp = PERT_DIR / "pert.npz.tmp"
        with archive_tmp.open("wb") as f:
            np.savez(f, hidden=hidden, logit_up=up, logit_dn=dn, profile_genes=np.array(builder.profile_genes))
        os.replace(archive_tmp, PERT_DIR / "pert.npz")
        os.replace(manifest_tmp, PERT_DIR / "manifest.parquet")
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
        B = ids.shape[0]
        lens = am.sum(-1)
        pos = (am.cumsum(-1) - 1).clamp(min=0).long()

        with torch.no_grad():
            out = model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
            h_last = out.last_hidden_state[:, -1].float()  # left padding: last slot is `Target: `
            sign_step = _head(h_last)
            # transformers 5.x mutates DynamicCache even with use_cache=False; recording + crop(-1)
            # rolls the cache back to the exact prefill state between `+` and `-` decodes.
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
                f"  {n_done}/{queries.height} prompts | {rate:.2f} prompts/s | "
                f"eta {(queries.height - n_done) / max(rate, 1e-9) / 60:.1f} min",
                flush=True,
            )
        if n_done % args.ckpt < args.batch and n_done < queries.height:
            flush(final=False)

    if args.benchmark:
        rate = n_done / (time.time() - t0)
        tok_rate = n_tok / (time.time() - t0)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"benchmark: {n_done} prompts / {n_tok:,} tokens in {time.time() - t0:.0f}s = {tok_rate:,.0f} tokens/s "
            f"(~{tok_rate * 8.9e-3:.1f} TFLOP/s at 8.9 GFLOP/token) | peak VRAM {peak_gb:.1f} GB "
            f"| full plan ({n_plan} prompts) would take {(n_plan / max(rate, 1e-9)) / 3600:.1f} h at this prompt rate",
            flush=True,
        )
        return

    flush(final=True)


# --------------------------------------------------------------------------------------
# Frozen token store & strict train-gene standardization (cellgemma_e4b_tokens)
# --------------------------------------------------------------------------------------


@dataclass
class TokenStandardizer:
    """Fold-local standardization of raw 2,560-d input tokens and 42x256 PLE rows."""

    store: CellGemmaTokenStore
    gene_std: np.ndarray  # (N + 1, 2560) float32, row 0 = sentinel zero
    ple_std: np.ndarray  # (N + 1, 42, 256) float32, row 0 = sentinel zero
    z_norm: np.ndarray  # (N + 1,) float32
    mu_u_gene: np.ndarray  # (1, 2560) float32
    mu_u_plus: np.ndarray  # (1, 2560) float32
    mu_u_minus: np.ndarray  # (1, 2560) float32
    mu_u_ple: np.ndarray  # (1, 42, 256) float32

    PAIR_DIM: int = 104

    def compute_pair_features(
        self,
        ia: np.ndarray,
        ib: np.ndarray,
        *,
        device: torch.device | None = None,
        chunk_size: int = 4096,
    ) -> np.ndarray:
        """Strictly symmetric `(N, 104)` pairwise geometry across input, signed +/-, and all 42 PLE layers."""
        n = len(ia)
        out = np.zeros((n, self.PAIR_DIM), dtype=np.float32)
        if n == 0:
            return out

        dev = device if device is not None else torch.device("cpu")
        st = self.store
        has_t = torch.from_numpy(st.has.astype(np.float32)).to(dev)
        ug_t = torch.from_numpy(st.u_gene).to(dev)
        up_t = torch.from_numpy(st.u_plus).to(dev)
        um_t = torch.from_numpy(st.u_minus).to(dev)
        uple_t = torch.from_numpy(st.u_ple).to(dev)
        zn_t = torch.from_numpy(self.z_norm).to(dev)

        mg_t = torch.from_numpy(self.mu_u_gene).to(dev)
        mp_t = torch.from_numpy(self.mu_u_plus).to(dev)
        mm_t = torch.from_numpy(self.mu_u_minus).to(dev)
        mple_t = torch.from_numpy(self.mu_u_ple).to(dev)

        def _view_tri(u_tbl: torch.Tensor, mu_v: torch.Tensor, a_i: torch.Tensor, b_i: torch.Tensor, both: torch.Tensor):
            va = u_tbl[a_i]
            vb = u_tbl[b_i]
            cos_r = (va * vb).sum(dim=-1)
            ca = va - mu_v
            cb = vb - mu_v
            cos_c = (ca * cb).sum(dim=-1) / (ca.norm(dim=-1) * cb.norm(dim=-1) + 1e-6)
            l2 = torch.sqrt((2.0 - 2.0 * cos_r).clamp_min(0.0))
            return both * cos_r, both * cos_c, both * l2

        with torch.no_grad():
            for s0 in range(0, n, chunk_size):
                s1 = min(n, s0 + chunk_size)
                a_i = torch.from_numpy(ia[s0:s1]).to(dev, dtype=torch.long)
                b_i = torch.from_numpy(ib[s0:s1]).to(dev, dtype=torch.long)
                ha = has_t[a_i]
                hb = has_t[b_i]
                both = ha * hb
                mean_h = 0.5 * (ha + hb)

                g_cr, g_cc, g_l2 = _view_tri(ug_t, mg_t, a_i, b_i, both)
                p_cr, p_cc, p_l2 = _view_tri(up_t, mp_t, a_i, b_i, both)
                m_cr, m_cc, m_l2 = _view_tri(um_t, mm_t, a_i, b_i, both)

                na = zn_t[a_i]
                nb = zn_t[b_i]
                n_min = both * torch.minimum(na, nb)
                n_max = both * torch.maximum(na, nb)
                n_dif = both * (na - nb).abs()

                pa = uple_t[a_i]  # (B, 42, 256)
                pb = uple_t[b_i]
                cos_l = (pa * pb).sum(dim=-1) * both.unsqueeze(-1)  # (B, 42)
                cpa = pa - mple_t
                cpb = pb - mple_t
                ccos_l = (
                    (cpa * cpb).sum(dim=-1) / (cpa.norm(dim=-1) * cpb.norm(dim=-1) + 1e-6)
                ) * both.unsqueeze(-1)

                ple_stats = torch.stack(
                    [
                        cos_l.mean(dim=-1),
                        cos_l.max(dim=-1).values,
                        cos_l.min(dim=-1).values,
                        cos_l.std(dim=-1, unbiased=False),
                        ccos_l.mean(dim=-1),
                        ccos_l.max(dim=-1).values,
                    ],
                    dim=-1,
                )

                scalars = torch.stack(
                    [both, mean_h, g_cr, g_cc, g_l2, p_cr, p_cc, p_l2, m_cr, m_cc, m_l2, n_min, n_max, n_dif],
                    dim=-1,
                )
                chunk_pf = torch.cat([scalars, ple_stats, cos_l, ccos_l], dim=-1)
                out[s0:s1] = chunk_pf.cpu().numpy()

        del has_t, ug_t, up_t, um_t, uple_t, zn_t, mg_t, mp_t, mm_t, mple_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class CellGemmaTokenStore:
    """In-memory frozen static CellGemma token tables (2,560-d input + 42x256 PLE + signed views).

    Row 0 is reserved as an all-zero sentinel for genes outside the single-token vocabulary.
    """

    def __init__(self, path: Path | None = None) -> None:
        ensure_data_links()
        pq = path if path is not None else TOKENS_PARQUET
        df = pl.read_parquet(pq).filter(pl.col("species") == "human").sort("gene_id")
        genes = df["gene_id"].to_list()
        n = len(genes)

        raw_g = _parquet_matrix(df, "gene", TOKEN_DIM)
        raw_p = _parquet_matrix(df, "plus", TOKEN_DIM)
        raw_m = _parquet_matrix(df, "minus", TOKEN_DIM)
        raw_ple = _parquet_matrix(df, "ple", PLE_DIM).reshape(n, NUM_PLE_LAYERS, PLE_LAYER_DIM)

        u_g, has_g = _unit_rows(raw_g)
        u_p, _ = _unit_rows(raw_p)
        u_m, _ = _unit_rows(raw_m)
        u_ple = _unit_layers(raw_ple)
        ple_norm = np.linalg.norm(raw_ple.reshape(n, -1), axis=1)
        has = has_g & (ple_norm > 1e-6)
        log_nrm = np.log1p(np.linalg.norm(raw_g, axis=1)).astype(np.float32)

        self.genes = genes
        self.g2i = {g: i + 1 for i, g in enumerate(genes)}  # 0 = missing sentinel
        self.has = np.zeros(n + 1, dtype=bool)
        self.has[1:] = has

        self.raw_gene = np.zeros((n + 1, TOKEN_DIM), dtype=np.float32)
        self.raw_gene[1:] = raw_g
        self.raw_ple = np.zeros((n + 1, NUM_PLE_LAYERS, PLE_LAYER_DIM), dtype=np.float32)
        self.raw_ple[1:] = raw_ple

        self.u_gene = np.zeros((n + 1, TOKEN_DIM), dtype=np.float32)
        self.u_gene[1:] = u_g
        self.u_plus = np.zeros((n + 1, TOKEN_DIM), dtype=np.float32)
        self.u_plus[1:] = u_p
        self.u_minus = np.zeros((n + 1, TOKEN_DIM), dtype=np.float32)
        self.u_minus[1:] = u_m
        self.u_ple = np.zeros((n + 1, NUM_PLE_LAYERS, PLE_LAYER_DIM), dtype=np.float32)
        self.u_ple[1:] = u_ple

        self.log_norm_gene = np.zeros(n + 1, dtype=np.float32)
        self.log_norm_gene[1:] = log_nrm

    def map_pairs(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Map pair gene symbols to 1-based table indices (0 = missing); never touches labels."""
        g2i = self.g2i
        ia = np.fromiter((g2i.get(g, 0) for g in df["gene_a"].to_list()), dtype=np.int64, count=len(df))
        ib = np.fromiter((g2i.get(g, 0) for g in df["gene_b"].to_list()), dtype=np.int64, count=len(df))
        return ia, ib

    def fit_standardizer(self, tr_genes: set[str]) -> TokenStandardizer:
        """Fit gene-level standardization strictly on `tr_genes` (CV3-safe)."""
        fit_idx = np.array([self.g2i[g] for g in tr_genes if g in self.g2i and self.has[self.g2i[g]]], dtype=np.int64)
        if len(fit_idx) >= 2:
            g_sub = self.raw_gene[fit_idx]
            mu_g = g_sub.mean(axis=0, keepdims=True)
            sd_g = np.maximum(g_sub.std(axis=0, keepdims=True), 1e-4)

            p_sub = self.raw_ple[fit_idx]
            mu_p = p_sub.mean(axis=0, keepdims=True)
            sd_p = np.maximum(p_sub.std(axis=0, keepdims=True), 1e-4)

            mu_ug = self.u_gene[fit_idx].mean(axis=0, keepdims=True).astype(np.float32)
            mu_up = self.u_plus[fit_idx].mean(axis=0, keepdims=True).astype(np.float32)
            mu_um = self.u_minus[fit_idx].mean(axis=0, keepdims=True).astype(np.float32)
            mu_uple = self.u_ple[fit_idx].mean(axis=0, keepdims=True).astype(np.float32)
        else:
            mu_g = np.zeros((1, TOKEN_DIM), dtype=np.float32)
            sd_g = np.ones((1, TOKEN_DIM), dtype=np.float32)
            mu_p = np.zeros((1, NUM_PLE_LAYERS, PLE_LAYER_DIM), dtype=np.float32)
            sd_p = np.ones((1, NUM_PLE_LAYERS, PLE_LAYER_DIM), dtype=np.float32)
            mu_ug = np.zeros((1, TOKEN_DIM), dtype=np.float32)
            mu_up = np.zeros((1, TOKEN_DIM), dtype=np.float32)
            mu_um = np.zeros((1, TOKEN_DIM), dtype=np.float32)
            mu_uple = np.zeros((1, NUM_PLE_LAYERS, PLE_LAYER_DIM), dtype=np.float32)

        gene_std = np.clip((self.raw_gene - mu_g) / sd_g, -6.0, 6.0).astype(np.float32)
        gene_std[~self.has] = 0.0

        ple_std = np.clip((self.raw_ple - mu_p) / sd_p, -6.0, 6.0).astype(np.float32)
        ple_std[~self.has] = 0.0

        z_norm = _standardize_1d(self.log_norm_gene, fit_idx, self.has)
        return TokenStandardizer(
            store=self,
            gene_std=gene_std,
            ple_std=ple_std,
            z_norm=z_norm,
            mu_u_gene=mu_ug,
            mu_u_plus=mu_up,
            mu_u_minus=mu_um,
            mu_u_ple=mu_uple,
        )


# --------------------------------------------------------------------------------------
# Frozen contextualized pert-state store & standardizer (cellgemma_e4b_pert)
# --------------------------------------------------------------------------------------


@dataclass
class PertStandardizer:
    """Fold-local standardization of full 2,560-d contextualized knockdown hidden states."""

    store: CellGemmaPertStore
    hidden_std: np.ndarray  # (M + 1, 2560) float32, row 0 = sentinel zero
    z_norm: np.ndarray  # (M + 1,) float32
    z_logit_plus: np.ndarray  # (M + 1,) float32
    z_logit_minus: np.ndarray  # (M + 1,) float32
    z_sign_diff: np.ndarray  # (M + 1,) float32
    mu_u_hidden: np.ndarray  # (1, 2560) float32

    PAIR_DIM: int = 17

    def compute_pair_features(
        self,
        ra: np.ndarray,
        rb: np.ndarray,
        exact_a: np.ndarray,
        exact_b: np.ndarray,
        *,
        device: torch.device | None = None,
        chunk_size: int = 16384,
    ) -> np.ndarray:
        """Strictly symmetric `(N, 17)` pairwise geometry over full 2,560-d hidden states and sign logits."""
        n = len(ra)
        out = np.zeros((n, self.PAIR_DIM), dtype=np.float32)
        if n == 0:
            return out

        dev = device if device is not None else torch.device("cpu")
        st = self.store
        has_t = torch.from_numpy(st.has.astype(np.float32)).to(dev)
        uh_t = torch.from_numpy(st.u_hidden).to(dev)
        mu_t = torch.from_numpy(self.mu_u_hidden).to(dev)
        zn_t = torch.from_numpy(self.z_norm).to(dev)
        lp_t = torch.from_numpy(self.z_logit_plus).to(dev)
        lm_t = torch.from_numpy(self.z_logit_minus).to(dev)
        sd_t = torch.from_numpy(self.z_sign_diff).to(dev)

        with torch.no_grad():
            for s0 in range(0, n, chunk_size):
                s1 = min(n, s0 + chunk_size)
                a_i = torch.from_numpy(ra[s0:s1]).to(dev, dtype=torch.long)
                b_i = torch.from_numpy(rb[s0:s1]).to(dev, dtype=torch.long)
                ea = torch.from_numpy(exact_a[s0:s1]).to(dev, dtype=torch.float32)
                eb = torch.from_numpy(exact_b[s0:s1]).to(dev, dtype=torch.float32)

                ha = has_t[a_i]
                hb = has_t[b_i]
                both = ha * hb
                mean_h = 0.5 * (ha + hb)
                both_ex = ea * eb * both
                mean_ex = 0.5 * (ea + eb) * mean_h

                va = uh_t[a_i]
                vb = uh_t[b_i]
                cos_r = (va * vb).sum(dim=-1)
                ca = va - mu_t
                cb = vb - mu_t
                cos_c = (ca * cb).sum(dim=-1) / (ca.norm(dim=-1) * cb.norm(dim=-1) + 1e-6)
                l2 = torch.sqrt((2.0 - 2.0 * cos_r).clamp_min(0.0))

                na, nb = zn_t[a_i], zn_t[b_i]
                sda, sdb = sd_t[a_i], sd_t[b_i]
                lpa, lpb = lp_t[a_i], lp_t[b_i]
                lma, lmb = lm_t[a_i], lm_t[b_i]

                chunk_pf = torch.stack(
                    [
                        both,
                        mean_h,
                        both_ex,
                        mean_ex,
                        both * cos_r,
                        both * cos_c,
                        both * l2,
                        both * torch.minimum(na, nb),
                        both * torch.maximum(na, nb),
                        both * (na - nb).abs(),
                        both * torch.minimum(sda, sdb),
                        both * torch.maximum(sda, sdb),
                        both * (sda - sdb).abs(),
                        both * (sda * sdb).clamp(-8.0, 8.0),
                        both * 0.5 * (lpa + lpb),
                        both * 0.5 * (lma + lmb),
                        both * (lpa - lpb).abs(),
                    ],
                    dim=-1,
                )
                out[s0:s1] = chunk_pf.cpu().numpy()

        del has_t, uh_t, mu_t, zn_t, lp_t, lm_t, sd_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class CellGemmaPertStore:
    """Contextualized single-knockdown hidden states keyed by `(context, gene)` with row 0 as sentinel."""

    def __init__(self, pert_dir: Path | None = None) -> None:
        pdir = pert_dir if pert_dir is not None else PERT_DIR
        manifest = pl.read_parquet(pdir / "manifest.parquet")
        z = np.load(pdir / "pert.npz", allow_pickle=True)
        self.profile_genes = [str(g) for g in z["profile_genes"]]
        self.g2p = {g: i for i, g in enumerate(self.profile_genes)}

        raw_h = np.nan_to_num(np.asarray(z["hidden"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        u_h, has_h = _unit_rows(raw_h)
        m, d = raw_h.shape
        self.hidden_dim = d

        self.raw_hidden = np.zeros((m + 1, d), dtype=np.float32)
        self.raw_hidden[1:] = raw_h
        self.u_hidden = np.zeros((m + 1, d), dtype=np.float32)
        self.u_hidden[1:] = u_h
        self.has = np.zeros(m + 1, dtype=bool)
        self.has[1:] = has_h
        self.log_norm = np.zeros(m + 1, dtype=np.float32)
        self.log_norm[1:] = np.log1p(np.linalg.norm(raw_h, axis=1)).astype(np.float32)

        lp = np.nan_to_num(manifest["logit_plus"].to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lm = np.nan_to_num(manifest["logit_minus"].to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self.logit_plus = np.zeros(m + 1, dtype=np.float32)
        self.logit_plus[1:] = lp
        self.logit_minus = np.zeros(m + 1, dtype=np.float32)
        self.logit_minus[1:] = lm
        self.sign_diff = self.logit_plus - self.logit_minus

        singles = manifest.filter(pl.col("kind") == "single")
        self.ctx_gene: dict[tuple[str, str], int] = {}
        self.gene_best: dict[str, tuple[int, int]] = {}  # gene -> (1-based row, n)
        self.single_gene_rows: list[tuple[int, str]] = []
        for r in singles.iter_rows(named=True):
            row_idx = int(r["row"]) + 1
            gene = str(r["gene_a"])
            ctx = str(r["context"])
            n_obs = int(r["n"])
            self.ctx_gene[(ctx, gene)] = row_idx
            self.single_gene_rows.append((row_idx, gene))
            best = self.gene_best.get(gene)
            if best is None or n_obs > best[1]:
                self.gene_best[gene] = (row_idx, n_obs)
        self.manifest = manifest

    def map_pairs(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Resolve `(context, gene)` pairs to 1-based pert rows with exact-context flags."""
        ga = df["gene_a"].to_list()
        gb = df["gene_b"].to_list()
        ctxs = df["context"].to_list()
        n = len(ga)
        ra = np.zeros(n, dtype=np.int64)
        rb = np.zeros(n, dtype=np.int64)
        exact_a = np.zeros(n, dtype=np.float32)
        exact_b = np.zeros(n, dtype=np.float32)
        ctx_gene = self.ctx_gene
        gene_best = self.gene_best
        for i, (a, b, c) in enumerate(zip(ga, gb, ctxs)):
            idx_a = ctx_gene.get((c, a))
            if idx_a is not None:
                ra[i] = idx_a
                exact_a[i] = 1.0
            else:
                best = gene_best.get(a)
                if best is not None:
                    ra[i] = best[0]
            idx_b = ctx_gene.get((c, b))
            if idx_b is not None:
                rb[i] = idx_b
                exact_b[i] = 1.0
            else:
                best = gene_best.get(b)
                if best is not None:
                    rb[i] = best[0]
        return ra, rb, exact_a, exact_b

    def fit_standardizer(self, tr_genes: set[str]) -> PertStandardizer:
        """Fit hidden-state and sign-logit standardization strictly on training-gene single rows."""
        fit_idx = np.array(
            [row_idx for row_idx, gene in self.single_gene_rows if gene in tr_genes and self.has[row_idx]],
            dtype=np.int64,
        )
        if len(fit_idx) >= 2:
            sub = self.raw_hidden[fit_idx]
            mu_h = sub.mean(axis=0, keepdims=True)
            sd_h = np.maximum(sub.std(axis=0, keepdims=True), 1e-4)
            mu_uh = self.u_hidden[fit_idx].mean(axis=0, keepdims=True).astype(np.float32)
        else:
            mu_h = np.zeros((1, self.hidden_dim), dtype=np.float32)
            sd_h = np.ones((1, self.hidden_dim), dtype=np.float32)
            mu_uh = np.zeros((1, self.hidden_dim), dtype=np.float32)

        hidden_std = np.clip((self.raw_hidden - mu_h) / sd_h, -6.0, 6.0).astype(np.float32)
        hidden_std[~self.has] = 0.0

        return PertStandardizer(
            store=self,
            hidden_std=hidden_std,
            z_norm=_standardize_1d(self.log_norm, fit_idx, self.has),
            z_logit_plus=_standardize_1d(self.logit_plus, fit_idx, self.has),
            z_logit_minus=_standardize_1d(self.logit_minus, fit_idx, self.has),
            z_sign_diff=_standardize_1d(self.sign_diff, fit_idx, self.has),
            mu_u_hidden=mu_uh,
        )


# --------------------------------------------------------------------------------------
# PyTorch probe architectures (full raw representations, zero SVD bottleneck)
# --------------------------------------------------------------------------------------


class CellGemmaTokensNet(nn.Module):
    """Symmetric pair probe over full 2,560-d input tokens and 42x256 PLE rows with FiLM conditioning.

    Each of Gemma-4 E4B's 42 per-layer embedding slices has its own coordinate basis, so PLE is
    encoded with layer-dedicated learned projections `W: (42, 256, d_layer)` rather than a pooled
    or SVD-compressed bottleneck, retaining both a fused PLE gene vector and all 42 layer-wise
    pairwise interaction channels.
    """

    def __init__(
        self,
        d_ctx: int,
        d_pair: int = TokenStandardizer.PAIR_DIM,
        *,
        token_dim: int = TOKEN_DIM,
        num_ple_layers: int = NUM_PLE_LAYERS,
        ple_layer_dim: int = PLE_LAYER_DIM,
        d_ple_layer_out: int = 16,
        d_branch: int = 160,
        bil_heads: int = 16,
        bil_rank: int = 12,
    ) -> None:
        super().__init__()
        self.num_ple_layers = num_ple_layers
        self.d_ple_layer_out = d_ple_layer_out
        self.d_branch = d_branch
        self.bil_heads = bil_heads
        self.bil_rank = bil_rank

        self.in_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Dropout(0.25),
            nn.Linear(token_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, d_branch),
            nn.LayerNorm(d_branch),
        )

        self.ple_in_norm = nn.LayerNorm(ple_layer_dim)
        self.ple_in_drop = nn.Dropout(0.25)
        self.ple_w = nn.Parameter(torch.empty(num_ple_layers, ple_layer_dim, d_ple_layer_out))
        self.ple_b = nn.Parameter(torch.zeros(num_ple_layers, d_ple_layer_out))
        bound = 1.0 / math.sqrt(ple_layer_dim)
        nn.init.uniform_(self.ple_w, -bound, bound)
        self.ple_layer_norm = nn.LayerNorm(d_ple_layer_out)
        self.ple_fuse = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(num_ple_layers * d_ple_layer_out, d_branch),
            nn.LayerNorm(d_branch),
        )

        d_gene = 2 * d_branch
        self.ctx_enc = nn.Sequential(
            nn.LayerNorm(d_ctx),
            nn.Linear(d_ctx, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.ctx_film = nn.Linear(128, 2 * d_gene)

        # Symmetric bilinear forms: in x in, ple x ple, and cross in x ple.
        self.bil_in = nn.Linear(d_branch, bil_heads * bil_rank, bias=False)
        self.bil_ple = nn.Linear(d_branch, bil_heads * bil_rank, bias=False)
        self.bil_cross_in = nn.Linear(d_branch, bil_heads * bil_rank, bias=False)
        self.bil_cross_ple = nn.Linear(d_branch, bil_heads * bil_rank, bias=False)

        self.pf_enc = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )

        in_d = 3 * d_gene + 3 * bil_heads + 2 * num_ple_layers + 128 + 128
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Dropout(0.25),
            nn.Linear(in_d, 320),
            nn.LayerNorm(320),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(320, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, 2),
        )

    def encode_gene(
        self,
        x_gene: torch.Tensor,
        x_ple: torch.Tensor,
        has_tok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode full `(N, 2560)` input token and `(N, 42, 256)` PLE embeddings per gene."""
        mask = has_tok.view(-1, 1)
        h_in = self.in_proj(x_gene) * mask
        xp = self.ple_in_drop(self.ple_in_norm(x_ple))
        z_layers = torch.einsum("nld,ldk->nlk", xp, self.ple_w) + self.ple_b
        z_layers = F.gelu(self.ple_layer_norm(z_layers)) * mask.unsqueeze(-1)
        h_ple = self.ple_fuse(z_layers.flatten(1)) * mask
        return h_in, h_ple, z_layers

    def score_encoded(
        self,
        ha_in: torch.Tensor,
        ha_ple: torch.Tensor,
        za_layers: torch.Tensor,
        hb_in: torch.Tensor,
        hb_ple: torch.Tensor,
        zb_layers: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly symmetric pair scoring from pre-encoded gene representations."""
        va = torch.cat([ha_in, ha_ple], dim=-1)
        vb = torch.cat([hb_in, hb_ple], dim=-1)

        ctx_h = self.ctx_enc(cf)
        sc, sh = self.ctx_film(ctx_h).chunk(2, dim=-1)
        g = 1.0 + 0.25 * torch.tanh(sc)
        va = va * g + 0.25 * sh
        vb = vb * g + 0.25 * sh

        va_in, va_ple = va.chunk(2, dim=-1)
        vb_in, vb_ple = vb.chunk(2, dim=-1)
        bsz = va.shape[0]
        h, r = self.bil_heads, self.bil_rank
        scale = 1.0 / math.sqrt(float(r))

        pin_a = self.bil_in(va_in).view(bsz, h, r)
        pin_b = self.bil_in(vb_in).view(bsz, h, r)
        bil_in = scale * (pin_a * pin_b).sum(dim=-1)

        ppl_a = self.bil_ple(va_ple).view(bsz, h, r)
        ppl_b = self.bil_ple(vb_ple).view(bsz, h, r)
        bil_ple = scale * (ppl_a * ppl_b).sum(dim=-1)

        cin_a = self.bil_cross_in(va_in).view(bsz, h, r)
        cin_b = self.bil_cross_in(vb_in).view(bsz, h, r)
        cpl_a = self.bil_cross_ple(va_ple).view(bsz, h, r)
        cpl_b = self.bil_cross_ple(vb_ple).view(bsz, h, r)
        bil_cross = (0.5 * scale) * ((cin_a * cpl_b).sum(dim=-1) + (cin_b * cpl_a).sum(dim=-1))

        layer_scale = 1.0 / math.sqrt(float(self.d_ple_layer_out))
        layer_bil = layer_scale * (za_layers * zb_layers).sum(dim=-1)
        layer_diff = (za_layers - zb_layers).abs().mean(dim=-1)

        pf_h = self.pf_enc(pf)
        sym = torch.cat(
            [
                0.5 * (va + vb),
                (va - vb).abs(),
                va * vb,
                bil_in,
                bil_ple,
                bil_cross,
                layer_bil,
                layer_diff,
                pf_h,
                ctx_h,
            ],
            dim=-1,
        )
        return self.head(sym)

    def forward(
        self,
        ga: torch.Tensor,
        plea: torch.Tensor,
        ha: torch.Tensor,
        gb: torch.Tensor,
        pleb: torch.Tensor,
        hb: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        ha_in, ha_ple, za_l = self.encode_gene(ga, plea, ha)
        hb_in, hb_ple, zb_l = self.encode_gene(gb, pleb, hb)
        return self.score_encoded(ha_in, ha_ple, za_l, hb_in, hb_ple, zb_l, pf, cf)

    def forward_indexed(
        self,
        gene_tbl: torch.Tensor,
        ple_tbl: torch.Tensor,
        has_tbl: torch.Tensor,
        ia: torch.Tensor,
        ib: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        """Encode only the unique genes appearing in the minibatch, then score pairs."""
        both = torch.cat([ia, ib], dim=0)
        uniq, inv = torch.unique(both, return_inverse=True)
        u_in, u_ple, u_layers = self.encode_gene(gene_tbl[uniq], ple_tbl[uniq], has_tbl[uniq])
        bsz = ia.shape[0]
        inv_a, inv_b = inv[:bsz], inv[bsz:]
        return self.score_encoded(
            u_in[inv_a],
            u_ple[inv_a],
            u_layers[inv_a],
            u_in[inv_b],
            u_ple[inv_b],
            u_layers[inv_b],
            pf,
            cf,
        )


class CellGemmaPertNet(nn.Module):
    """Symmetric pair probe over full 2,560-d contextualized knockdown hidden states with FiLM conditioning."""

    def __init__(
        self,
        d_ctx: int,
        d_pair: int = PertStandardizer.PAIR_DIM,
        *,
        hidden_dim: int = TOKEN_DIM,
        d_enc: int = 160,
        bil_heads: int = 16,
        bil_rank: int = 12,
    ) -> None:
        super().__init__()
        self.d_enc = d_enc
        self.bil_heads = bil_heads
        self.bil_rank = bil_rank

        self.enc = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, d_enc),
            nn.LayerNorm(d_enc),
        )
        self.ctx_enc = nn.Sequential(
            nn.LayerNorm(d_ctx),
            nn.Linear(d_ctx, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.ctx_film = nn.Linear(128, 2 * d_enc)
        self.bil_p = nn.Linear(d_enc, bil_heads * bil_rank, bias=False)
        self.bil_q = nn.Linear(d_enc, bil_heads * bil_rank, bias=False)
        self.pf_enc = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )

        in_d = 3 * d_enc + bil_heads + 64 + 128
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Dropout(0.25),
            nn.Linear(in_d, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def encode_hidden(self, x_h: torch.Tensor, has_h: torch.Tensor) -> torch.Tensor:
        return self.enc(x_h) * has_h.view(-1, 1)

    def score_encoded(
        self,
        ua: torch.Tensor,
        ub: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        ctx_h = self.ctx_enc(cf)
        sc, sh = self.ctx_film(ctx_h).chunk(2, dim=-1)
        g = 1.0 + 0.25 * torch.tanh(sc)
        ua = ua * g + 0.25 * sh
        ub = ub * g + 0.25 * sh

        bsz = ua.shape[0]
        h, r = self.bil_heads, self.bil_rank
        c = 0.5 / math.sqrt(float(r))
        pa = self.bil_p(ua).view(bsz, h, r)
        qb = self.bil_q(ub).view(bsz, h, r)
        pb = self.bil_p(ub).view(bsz, h, r)
        qa = self.bil_q(ua).view(bsz, h, r)
        bil = c * ((pa * qb).sum(dim=-1) + (pb * qa).sum(dim=-1))

        pf_h = self.pf_enc(pf)
        sym = torch.cat([0.5 * (ua + ub), (ua - ub).abs(), ua * ub, bil, pf_h, ctx_h], dim=-1)
        return self.head(sym)

    def forward(
        self,
        xa: torch.Tensor,
        ha: torch.Tensor,
        xb: torch.Tensor,
        hb: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        ua = self.encode_hidden(xa, ha)
        ub = self.encode_hidden(xb, hb)
        return self.score_encoded(ua, ub, pf, cf)

    def forward_indexed(
        self,
        h_tbl: torch.Tensor,
        has_tbl: torch.Tensor,
        ra: torch.Tensor,
        rb: torch.Tensor,
        pf: torch.Tensor,
        cf: torch.Tensor,
    ) -> torch.Tensor:
        both = torch.cat([ra, rb], dim=0)
        uniq, inv = torch.unique(both, return_inverse=True)
        u_h = self.encode_hidden(h_tbl[uniq], has_tbl[uniq])
        bsz = ra.shape[0]
        inv_a, inv_b = inv[:bsz], inv[bsz:]
        return self.score_encoded(u_h[inv_a], u_h[inv_b], pf, cf)


# --------------------------------------------------------------------------------------
# --score-zero-sl: native zero-SL evaluation from signed +GENE/-GENE logit profiles
# --------------------------------------------------------------------------------------


def score_zero_sl(split: str) -> None:
    """Native zero-SL: signed +GENE/-GENE logit-profile scores with no SLB training pairs.

    Fixed score family (evaluated on val, single winner reported on target split):
      cross_response  -mean of delta_l(c,A)[B] and delta_l(c,B)[A]
      profile_cos     cosine of delta_l(c,A) and delta_l(c,B)
      double_self     -mean of delta_l(c,AB)[A] and delta_l(c,AB)[B]
      double_nonadd   -||delta_l(c,AB) - delta_l(c,A) - delta_l(c,B)||
    """
    if not PERT_DIR.exists():
        raise SystemExit(f"{PERT_DIR} missing; run --extract-pert on the GPU first")
    manifest = pl.read_parquet(PERT_DIR / "manifest.parquet")
    z = np.load(PERT_DIR / "pert.npz", allow_pickle=True)
    delta = z["logit_up"].astype(np.float32) - z["logit_dn"].astype(np.float32)
    norms = np.linalg.norm(delta, axis=1).astype(np.float64)
    g2p = {str(g): i for i, g in enumerate(z["profile_genes"])}

    single = manifest.filter(pl.col("kind") == "single")
    dbl = manifest.filter(pl.col("kind") == "double")
    single_rows = {(r["context"], r["gene_a"]): int(r["row"]) for r in single.iter_rows(named=True)}
    dbl_rows = {(r["context"], r["gene_a"], r["gene_b"]): int(r["row"]) for r in dbl.iter_rows(named=True)}

    def _eval_formula(name: str, target_split: str) -> dict:
        population = load_split(target_split)
        df = population.filter(pl.col("species") == "human")
        ctxs = df["context"].to_list()
        ga = df["gene_a"].to_list()
        gb = df["gene_b"].to_list()

        ra_list, rb_list, rd_list, keep_idx, ia_list, ib_list = [], [], [], [], [], []
        needs_dbl = name.startswith("double")
        for i, (c, a, b) in enumerate(zip(ctxs, ga, gb)):
            ra = single_rows.get((c, a))
            rb = single_rows.get((c, b))
            if ra is None or rb is None or a not in g2p or b not in g2p:
                continue
            if needs_dbl:
                rd = dbl_rows.get((c, a, b), dbl_rows.get((c, b, a)))
                if rd is None:
                    continue
                rd_list.append(rd)
            keep_idx.append(i)
            ra_list.append(ra)
            rb_list.append(rb)
            ia_list.append(g2p[a])
            ib_list.append(g2p[b])

        coverage = {"n_rows": len(keep_idx), "n_total": len(population)}
        if not keep_idx:
            return {"headline": {"sl_score": None}, "coverage": coverage}

        sub = df[keep_idx]
        ra_arr = np.asarray(ra_list, dtype=np.int64)
        rb_arr = np.asarray(rb_list, dtype=np.int64)
        ia_arr = np.asarray(ia_list, dtype=np.int64)
        ib_arr = np.asarray(ib_list, dtype=np.int64)
        n_sub = len(keep_idx)

        if name == "cross_response":
            preds = -0.5 * (delta[ra_arr, ib_arr].astype(np.float64) + delta[rb_arr, ia_arr].astype(np.float64))
        elif name == "profile_cos":
            preds = np.empty(n_sub, dtype=np.float64)
            for s0 in range(0, n_sub, 2048):
                s1 = min(n_sub, s0 + 2048)
                va = delta[ra_arr[s0:s1]]
                vb = delta[rb_arr[s0:s1]]
                dots = np.einsum("ij,ij->i", va, vb, dtype=np.float64)
                preds[s0:s1] = dots / (norms[ra_arr[s0:s1]] * norms[rb_arr[s0:s1]] + 1e-9)
        elif name == "double_self":
            rd_arr = np.asarray(rd_list, dtype=np.int64)
            preds = -0.5 * (delta[rd_arr, ia_arr].astype(np.float64) + delta[rd_arr, ib_arr].astype(np.float64))
        elif name == "double_nonadd":
            rd_arr = np.asarray(rd_list, dtype=np.int64)
            preds = np.empty(n_sub, dtype=np.float64)
            for s0 in range(0, n_sub, 1024):
                s1 = min(n_sub, s0 + 1024)
                e = delta[rd_arr[s0:s1]] - delta[ra_arr[s0:s1]] - delta[rb_arr[s0:s1]]
                preds[s0:s1] = -np.linalg.norm(e, axis=1).astype(np.float64)
        else:
            raise KeyError(name)

        res = evaluate_df(sub, preds, split_name=target_split, boot=0)
        res["coverage"] = coverage
        return res

    # Select exactly once using validation; missing evaluation coverage never changes the formula.
    names = ("cross_response", "profile_cos", "double_self", "double_nonadd")
    validation = {n: _eval_formula(n, "human_val") for n in names}
    scores = {k: v["headline"]["sl_score"] for k, v in validation.items()}
    for key, val in validation.items():
        print(f"  zero-SL {key} val SL={scores[key]} coverage={val['coverage']}", flush=True)
    candidates = [k for k, score in scores.items() if score is not None and np.isfinite(score)]
    if not candidates:
        print("No formula has scorable validation observations.")
        return
    best = max(candidates, key=lambda k: (validation[k]["coverage"]["n_rows"] >= 100, scores[k]))
    print(f"Selected {best} using validation only.")
    meta = {
        "family": FAMILY,
        "year": YEAR,
        "paper": PAPER,
        "notes": NOTES_ZERO_SL,
        "uses_text_fm": True,
    }
    targets = {k: RESULT_SPLITS[split][k] for k in ("human", "xmech")}
    for key, target in targets.items():
        res = validation[best] if target == "human_val" else _eval_formula(best, target)
        cov = res["coverage"]
        print(f"  zero-SL {target} SL={res['headline']['sl_score']} coverage={cov}", flush=True)
        if cov["n_rows"] != cov["n_total"] or not cov["n_rows"]:
            continue
        res.update(selected_formula=best, val_scores=scores)
        save_result("cellgemma_e4b_zero_sl", res, track=key, **meta)
