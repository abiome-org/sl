"""Stage 2 shortcut-canceling SLB post-training, out-of-fold DOS calibration, and fast batched inference."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from models._common import compute_signed_weights, standardize_screen_epistasis
from principia.corpus import SPECIES_LIST, MonomodalCorpus
from principia.losses import (
    caliper_pathway_loss,
    context_switch_loss,
    cosine_ema_decay,
    cumulative_link_nll,
    cumulative_link_per_sample,
    cycle_oe_loss,
    matched_polarity_loss,
    paralog_contrast_loss,
    stage1_loss,
    update_ema,
)
from principia.model import PrincipiaConfig, PrincipiaModel

SP2ID = {s: i for i, s in enumerate(SPECIES_LIST)}


def _ctx_group_hash_array(df: pl.DataFrame) -> np.ndarray:
    """Fast vectorized 64-bit hash of within-source unordered (source, species, min(gene_a, gene_b), max(gene_a, gene_b))."""
    lo = pl.min_horizontal("gene_a", "gene_b")
    hi = pl.max_horizontal("gene_a", "gene_b")
    return (
        df.select(pl.concat_str(["source", "species", lo, hi], separator="|").hash(seed=42).reinterpret(signed=True))
        .to_series()
        .to_numpy()
    )


def _paralog_og_group_array(df: pl.DataFrame) -> np.ndarray:
    """Positive int64 hash of (species, og_a) for expressed paralog pairs, 0 for non-paralogs."""
    if "is_paralog" not in df.columns or "og_a" not in df.columns:
        return np.zeros(len(df), dtype=np.int64)
    is_p = df["is_paralog"].fill_null(False).to_numpy().astype(bool)
    og_h = (
        df.select(
            pl.concat_str(["species", pl.col("og_a").fill_null("")], separator="|")
            .hash(seed=101)
            .reinterpret(signed=True)
        )
        .to_series()
        .to_numpy()
    )
    og_pos = np.abs(og_h)
    og_pos = np.where(og_pos == 0, 1, og_pos)
    return np.where(is_p, og_pos, 0).astype(np.int64)


def _standardized_caliper_covariates(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return per-species standardized (N, 3) covariates [fit_min, fit_max, expr_min] and (N, 3) validity mask."""
    n = len(df)
    cov = np.zeros((n, 3), dtype=np.float32)
    mask = np.zeros((n, 3), dtype=bool)
    fa = df["fit_a"].to_numpy().astype(np.float32) if "fit_a" in df.columns else np.full(n, np.nan, dtype=np.float32)
    fb = df["fit_b"].to_numpy().astype(np.float32) if "fit_b" in df.columns else np.full(n, np.nan, dtype=np.float32)
    em = df["expr_min"].to_numpy().astype(np.float32) if "expr_min" in df.columns else np.full(n, np.nan, dtype=np.float32)
    f_ok = np.isfinite(fa) & np.isfinite(fb)
    fmin = np.where(f_ok, np.minimum(fa, fb), np.nan)
    fmax = np.where(f_ok, np.maximum(fa, fb), np.nan)
    raw = np.stack([fmin, fmax, em], axis=1)
    sp_arr = df["species"].to_numpy()
    for sp in np.unique(sp_arr):
        m_sp = sp_arr == sp
        for c in range(3):
            vals = raw[m_sp, c]
            fin = np.isfinite(vals)
            if fin.sum() >= 10:
                sd = float(np.std(vals[fin]))
                if sd > 1e-4:
                    mu = float(np.mean(vals[fin]))
                    z = np.clip((vals - mu) / sd, -5.0, 5.0)
                    cov[m_sp, c] = np.where(fin, z, 0.0)
                    mask[m_sp, c] = fin
    return cov, mask


class SLBStage2Sampler:
    """Structured multi-signal Stage 2 sampler: balanced rows, within-source expressed context switches,
    within-OG paralog contrasts, and fitness-balanced non-paralog 4-cycles."""

    def __init__(self, df: pl.DataFrame, corpus: MonomodalCorpus, seed: int = 42) -> None:
        if "gi_class" in df.columns:
            df = df.filter(pl.col("gi_class") >= -1)
        # Keep only expressed human pairs (expr_min >= 1.0) matching SLB's evaluation domain so Stage 2
        # never wastes capacity on the unexpressed-gene neutral shortcut (expr_min < 1.0).
        if "expr_min" in df.columns:
            df = df.filter((pl.col("species") != "human") | (pl.col("expr_min").is_not_null() & (pl.col("expr_min") >= 1.0)))
        self.n = len(df)
        self.species = df["species"].to_numpy()
        self.source = df["source"].fill_null("").to_numpy() if "source" in df.columns else np.full(self.n, "", dtype=object)
        self.gene_a = df["gene_a"].to_numpy()
        self.gene_b = df["gene_b"].to_numpy()
        self.context = df["context"].fill_null("").to_numpy()
        self.gi_class = df["gi_class"].to_numpy().astype(np.int64)
        self.z_epi = standardize_screen_epistasis(df).astype(np.float32)
        self.sp_id = np.array([SP2ID.get(str(s), 0) for s in self.species], dtype=np.int64)
        self.is_paralog = (
            df["is_paralog"].fill_null(False).to_numpy().astype(bool)
            if "is_paralog" in df.columns
            else np.zeros(self.n, dtype=bool)
        )
        self.ctx_group = _ctx_group_hash_array(df)
        self.og_group = _paralog_og_group_array(df)
        self.cov, self.cov_mask = _standardized_caliper_covariates(df)

        # Species-, class-, and study-capped sampling probabilities (mirrors SLB's <= 35% per-study cap
        # so one giant library such as billmann2026 cannot dominate 85% of human non-paralog gradients).
        w = compute_signed_weights(df).astype(np.float64)
        w = np.maximum(w, 1e-6)
        for sp in np.unique(self.species):
            m_sp = self.species == sp
            srcs = np.unique(self.source[m_sp])
            if len(srcs) < 3:
                continue
            sp_tot = float(w[m_sp].sum())
            cap_frac = 0.30 if len(srcs) >= 4 else 0.40
            # Iteratively cap oversized studies and redistribute weight proportionally to remaining studies
            for _ in range(4):
                capped_any = False
                for src in srcs:
                    m_s = m_sp & (self.source == src)
                    s_tot = float(w[m_s].sum())
                    if s_tot > cap_frac * sp_tot and sp_tot > s_tot:
                        w[m_s] *= (cap_frac * sp_tot) / s_tot
                        capped_any = True
                cur_tot = float(w[m_sp].sum())
                if cur_tot > 0:
                    w[m_sp] *= sp_tot / cur_tot
                if not capped_any:
                    break
        self.sample_probs = w / w.sum()
        self.row_weights = np.clip(w, 0.25, 8.0).astype(np.float32)

        # Resolve target background indices once per unique (species, context) to filter true distinct-context switches
        ctx_lookup: dict[tuple[str, str], int] = {}
        for sp_u, ctx_u in df.select("species", pl.col("context").fill_null("")).unique().iter_rows():
            ctx_lookup[(str(sp_u), str(ctx_u))] = corpus.resolve_target_bg(str(sp_u), str(ctx_u))
        tbg_arr = np.array(
            [ctx_lookup[(str(s), str(c))] for s, c in zip(self.species, self.context)], dtype=np.int32
        )
        em_arr = df["expr_min"].to_numpy().astype(np.float32) if "expr_min" in df.columns else np.full(self.n, np.nan, dtype=np.float32)
        expr_ok = (self.species != "human") | (np.isfinite(em_arr) & (em_arr >= 1.0))

        # Index within-(source, pair) expressed context-switching groups with strictly distinct matched contexts
        self.ctx_switch_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        sw_df = (
            pl.DataFrame(
                {
                    "idx": np.arange(self.n, dtype=np.int64),
                    "cg": self.ctx_group,
                    "gi": self.gi_class,
                    "tbg": tbg_arr,
                    "ex": expr_ok,
                }
            )
            .filter((pl.col("tbg") >= 0) & pl.col("ex"))
            .group_by("cg")
            .agg(
                [
                    pl.col("idx"),
                    pl.col("gi"),
                    pl.col("tbg"),
                    pl.col("gi").min().alias("gmin"),
                    pl.col("gi").max().alias("gmax"),
                    pl.col("tbg").n_unique().alias("n_bg"),
                ]
            )
            .filter((pl.col("gmin") < pl.col("gmax")) & (pl.col("n_bg") >= 2))
            .sort("cg")
        )
        for idxs, gis, tbgs, gmin, gmax in sw_df.select("idx", "gi", "tbg", "gmin", "gmax").iter_rows():
            hi_r = [(r, b) for r, g, b in zip(idxs, gis, tbgs) if g > gmin]
            lo_r = [(r, b) for r, g, b in zip(idxs, gis, tbgs) if g < gmax]
            if any(b1 != b2 for _, b1 in hi_r for _, b2 in lo_r):
                self.ctx_switch_pairs.append(
                    (np.array([r for r, _ in hi_r], dtype=np.int64), np.array([r for r, _ in lo_r], dtype=np.int64))
                )

        # Index within-orthogroup expressed paralog contrast groups (SL vs Neutral in the SAME orthogroup)
        self.paralog_og_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        paralog_og_sps: list[str] = []
        pg_df = (
            pl.DataFrame(
                {
                    "idx": np.arange(self.n, dtype=np.int64),
                    "sp": self.species,
                    "og": self.og_group,
                    "gi": self.gi_class,
                    "ex": expr_ok,
                }
            )
            .filter((pl.col("og") > 0) & pl.col("ex") & pl.col("gi").is_in([0, 1]))
            .group_by("og")
            .agg(
                [
                    pl.col("sp").first().alias("sp"),
                    pl.col("idx").filter(pl.col("gi") == 1).alias("pos_idx"),
                    pl.col("idx").filter(pl.col("gi") == 0).alias("neg_idx"),
                ]
            )
            .filter((pl.col("pos_idx").list.len() >= 1) & (pl.col("neg_idx").list.len() >= 1))
            .sort("og")
        )
        for sp_v, pos_l, neg_l in pg_df.select("sp", "pos_idx", "neg_idx").iter_rows():
            self.paralog_og_pairs.append((np.array(pos_l, dtype=np.int64), np.array(neg_l, dtype=np.int64)))
            paralog_og_sps.append(str(sp_v))
        if paralog_og_sps:
            # Square-root inverse species-OG weighting balances human (182 OGs) and scer (31 OGs) without over-repeating tiny spom/bsub OGs
            sp_counts: dict[str, int] = {}
            for s in paralog_og_sps:
                sp_counts[s] = sp_counts.get(s, 0) + 1
            pw = np.array([1.0 / math.sqrt(max(sp_counts[s], 10)) for s in paralog_og_sps], dtype=np.float64)
            self.paralog_og_probs = pw / pw.sum()
        else:
            self.paralog_og_probs = np.zeros(0, dtype=np.float64)

        # Index fitness-balanced, non-paralog, expressed SL/Buffering-anchored within-screen 4-cycles
        self.cycles = self._mine_four_cycles(df, seed=seed)

    def _mine_four_cycles(self, df: pl.DataFrame, *, seed: int = 42, max_cycles: int = 40_000) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cycles: list[tuple[int, int, int, int]] = []
        cols = ["species", "source", "context", "gene_a", "gene_b", "gi_class"]
        for opt_c in ("is_paralog", "expr_min", "fit_a", "fit_b"):
            if opt_c in df.columns:
                cols.append(opt_c)
        idx_df = df.select(cols).with_row_index("idx")
        if "is_paralog" in idx_df.columns:
            idx_df = idx_df.filter(~pl.col("is_paralog").fill_null(False))
        if "expr_min" in idx_df.columns:
            idx_df = idx_df.filter((pl.col("species") != "human") | (pl.col("expr_min") >= 1.0))

        groups = idx_df.partition_by(["species", "source", "context"], maintain_order=True)
        per_grp = max(300, max_cycles // max(len(groups), 1))

        for grp in groups:
            if len(grp) < 40:
                continue
            idxs = grp["idx"].to_numpy()
            ga = grp["gene_a"].to_list()
            gb = grp["gene_b"].to_list()
            gc = grp["gi_class"].to_numpy()
            if "fit_a" in grp.columns and "fit_b" in grp.columns:
                fa = grp["fit_a"].to_numpy().astype(np.float32)
                fb = grp["fit_b"].to_numpy().astype(np.float32)
                spread = np.where(np.isfinite(fa) & np.isfinite(fb), np.abs(fa - fb), np.nan)
                fin_sp = spread[np.isfinite(spread)]
                sp_tol = 0.35 * max(float(np.std(fin_sp)), 1e-3) if fin_sp.size >= 10 else 1e9
            else:
                spread = np.full(len(grp), np.nan, dtype=np.float32)
                sp_tol = 1e9

            adj: dict[str, dict[str, tuple[int, int, float]]] = {}
            anchors: list[tuple[str, str, int, int, float]] = []
            for r_i, a, b, gval, sp_v in zip(idxs, ga, gb, gc, spread):
                ri, gv, sv = int(r_i), int(gval), float(sp_v)
                adj.setdefault(a, {})[b] = (ri, gv, sv)
                adj.setdefault(b, {})[a] = (ri, gv, sv)
                if gv != 0:
                    anchors.append((a, b, ri, gv, sv))
            if not anchors:
                continue
            rng.shuffle(anchors)
            found = 0
            for a, b, r_ab, gv_ab, sv_ab in anchors:
                if found >= per_grp or len(cycles) >= max_cycles:
                    break
                nb_a = [d for d, (_, g, _) in adj[a].items() if d != b and g == 0]
                nb_b = [c for c, (_, g, _) in adj[b].items() if c != a and g == 0]
                if not nb_a or not nb_b:
                    continue
                nb_a_sub = nb_a if len(nb_a) <= 16 else [nb_a[int(i)] for i in rng.choice(len(nb_a), 16, replace=False)]
                nb_b_sub = nb_b if len(nb_b) <= 16 else [nb_b[int(i)] for i in rng.choice(len(nb_b), 16, replace=False)]
                for d in nb_a_sub:
                    adj_d = adj[d]
                    r_ad, _, sv_ad = adj[a][d]
                    hit = False
                    for c in nb_b_sub:
                        if c != d and c in adj_d:
                            r_cd, g_cd, sv_cd = adj_d[c]
                            if (gv_ab + g_cd) * gv_ab > 0:
                                r_cb, _, sv_cb = adj[b][c]
                                # Match non-additive fitness spread |fit_a-fit_b|+|fit_c-fit_d| across diagonals (SLB 1.2)
                                if (
                                    np.isfinite(sv_ab)
                                    and np.isfinite(sv_cd)
                                    and np.isfinite(sv_ad)
                                    and np.isfinite(sv_cb)
                                    and abs((sv_ab + sv_cd) - (sv_ad + sv_cb)) > sp_tol
                                ):
                                    continue
                                cycles.append((r_ab, r_cd, r_ad, r_cb))
                                found += 1
                                hit = True
                                break
                    if hit or found >= per_grp:
                        break
        return np.array(cycles, dtype=np.int64) if cycles else np.zeros((0, 4), dtype=np.int64)

    def sample_indices(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        n_ctx_pairs: int = 6,
        n_para_pairs: int | None = None,
        n_cycles: int = 3,
    ) -> tuple[np.ndarray, int, int, int]:
        """Return (row_indices[B], n_ctx_rows, n_para_rows, n_cyc_rows) laid out as [main | ctx | para | cyc]."""
        if n_para_pairs is None:
            # Keep 1 within-OG paralog pair on low-OG tracks (xspecies needs paralog supervision without heavy oversampling)
            n_para_pairs = 1 if len(self.paralog_og_pairs) < 80 else 2
        n_cyc_rows = 4 * n_cycles if len(self.cycles) > 0 and batch_size >= 32 else 0
        n_ctx_rows = 2 * n_ctx_pairs if len(self.ctx_switch_pairs) > 0 and batch_size >= 32 else 0
        n_para_rows = 2 * n_para_pairs if len(self.paralog_og_pairs) > 0 and batch_size >= 32 else 0
        n_main = max(4, batch_size - n_cyc_rows - n_ctx_rows - n_para_rows)

        parts = [rng.choice(self.n, size=n_main, replace=True, p=self.sample_probs)]
        if n_ctx_rows > 0:
            c_idx = rng.integers(0, len(self.ctx_switch_pairs), size=n_ctx_pairs)
            ctx_rows = []
            for ci in c_idx:
                hi_r, lo_r = self.ctx_switch_pairs[int(ci)]
                ctx_rows.append(int(hi_r[int(rng.integers(0, len(hi_r)))]))
                ctx_rows.append(int(lo_r[int(rng.integers(0, len(lo_r)))]))
            parts.append(np.array(ctx_rows, dtype=np.int64))
        if n_para_rows > 0:
            p_idx = rng.choice(len(self.paralog_og_pairs), size=n_para_pairs, replace=True, p=self.paralog_og_probs)
            para_rows = []
            for pi in p_idx:
                pos_r, neg_r = self.paralog_og_pairs[int(pi)]
                para_rows.append(int(pos_r[int(rng.integers(0, len(pos_r)))]))
                para_rows.append(int(neg_r[int(rng.integers(0, len(neg_r)))]))
            parts.append(np.array(para_rows, dtype=np.int64))
        if n_cyc_rows > 0:
            cy_idx = rng.integers(0, len(self.cycles), size=n_cycles)
            parts.append(self.cycles[cy_idx].reshape(-1))
        return np.concatenate(parts, axis=0), n_ctx_rows, n_para_rows, n_cyc_rows


def finetune_stage2(
    corpus: MonomodalCorpus,
    train_df: pl.DataFrame,
    cfg: PrincipiaConfig,
    *,
    init_model: PrincipiaModel | None = None,
    steps: int = 1000,
    batch_size: int = 64,
    lr: float = 1.7e-4,
    backbone_lr_mult: float = 0.25,
    enc_lr_mult: float = 0.25,
    min_lr: float = 1e-5,
    weight_decay: float = 0.20,
    warmup_steps: int = 120,
    seed: int = 42,
    use_cliff_sampling: bool = True,
    use_ortholog_bgs: bool = True,
    tether_weight: float = 0.15,
    tether_every: int = 4,
    edge_dropout: float = 0.15,
    use_cycle_oe: bool = True,
    log_every: int = 300,
    device: torch.device | None = None,
) -> PrincipiaModel:
    """Train Principia Stage 2 with cumulative-link ordinal loss, Cycle OE, Polarity, Context-Switch, and Stage 1 tether."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PrincipiaModel(cfg).to(device)
    if init_model is not None:
        model.load_pretrained_trunk(init_model.state_dict())
    model.reset_stage2_head()
    teacher = None
    if tether_weight > 0:
        teacher = PrincipiaModel(cfg).to(device).eval()
        teacher.load_state_dict(model.state_dict(), strict=True)
        for p in teacher.parameters():
            p.requires_grad_(False)
    # Clean Stage 2 Polyak/EMA weight average over the converged second half of Stage 2
    s2_ema = PrincipiaModel(cfg).to(device).eval()
    s2_ema.load_state_dict(model.state_dict(), strict=True)
    for p in s2_ema.parameters():
        p.requires_grad_(False)
    ema_start = max(100, steps // 2)
    if device.type == "cuda":
        model._run_one_pass = torch.compile(model._run_one_pass, dynamic=True)
        s2_ema._run_one_pass = torch.compile(s2_ema._run_one_pass, dynamic=True)

    sampler = SLBStage2Sampler(train_df, corpus, seed=seed)
    # Differential LR: Stage 1 pretrains encoders, prelude, core, AND coda -> only the lean read_head (~0.39M)
    # and ordinal thresholds adapt at 1.0x lr while the entire pretrained trunk stays anchored at 0.25x lr!
    bb_mult = backbone_lr_mult if init_model is not None else 1.0
    en_mult = enc_lr_mult if init_model is not None else 1.0
    head_decay, head_nodecay = [], []
    enc_decay, enc_nodecay = [], []
    bb_decay, bb_nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or name.startswith("dos_head."):
            continue
        is_nd = (
            p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "emb" in name
            or "tau_" in name
            or "phys_log_w" in name
            or "orth_phys_logit" in name
        )
        if name.startswith(("read_head.", "phys_log_w", "native_phys_log_w", "orth_phys_logit", "tau_")):
            (head_nodecay if is_nd else head_decay).append(p)
        elif name.startswith(("edge_enc.", "psi.", "phi.", "role_emb", "token_norm")):
            (enc_nodecay if is_nd else enc_decay).append(p)
        else:
            (bb_nodecay if is_nd else bb_decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": head_decay, "weight_decay": weight_decay, "lr_mult": 1.0},
            {"params": head_nodecay, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": enc_decay, "weight_decay": weight_decay, "lr_mult": en_mult},
            {"params": enc_nodecay, "weight_decay": 0.0, "lr_mult": en_mult},
            {"params": bb_decay, "weight_decay": weight_decay, "lr_mult": bb_mult},
            {"params": bb_nodecay, "weight_decay": 0.0, "lr_mult": bb_mult},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(max(warmup_steps, 1))
        frac = min(max((step - warmup_steps) / float(max(steps - warmup_steps, 1)), 0.0), 1.0)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * frac))

    rng = np.random.default_rng(seed + 777)
    use_amp = device.type == "cuda"
    k_max = cfg.max_passes
    # Mildly increasing pass weights [0.6..1.0] keep k=1 grounded while focusing capacity on deep passes 2..K
    pass_w = torch.linspace(0.6, 1.0, k_max, device=device, dtype=torch.float32)
    pass_w = pass_w / pass_w.sum()

    def _make_s2_batch(step_seed: int, do_tether: bool) -> dict[str, object]:
        lrng = np.random.default_rng(step_seed)
        r_idx, n_ctx, n_para, n_cyc = sampler.sample_indices(batch_size, lrng)
        # Random A <-> B swap augmentation (50%) on non-cycle rows (cycle rows are symmetric too)
        ga = sampler.gene_a[r_idx].copy()
        gb = sampler.gene_b[r_idx].copy()
        swap = lrng.random(len(r_idx)) < 0.5
        ga_s = np.where(swap, gb, ga)
        gb_s = np.where(swap, ga, gb)
        scene = corpus.assemble_pair_batch(
            sampler.species[r_idx],
            ga_s,
            gb_s,
            sampler.context[r_idx],
            use_cliff_sampling=use_cliff_sampling,
            use_ortholog_bgs=use_ortholog_bgs,
            salt=int(lrng.integers(0, 10000)),
        )
        out: dict[str, object] = {
            "scene": scene,
            "gi": torch.from_numpy(sampler.gi_class[r_idx]),
            "z_epi": torch.from_numpy(sampler.z_epi[r_idx]),
            "sp_id": torch.from_numpy(sampler.sp_id[r_idx]),
            "is_paralog": torch.from_numpy(sampler.is_paralog[r_idx]),
            "ctx_group": torch.from_numpy(sampler.ctx_group[r_idx]),
            "og_group": torch.from_numpy(sampler.og_group[r_idx]),
            "cov": torch.from_numpy(sampler.cov[r_idx]),
            "cov_mask": torch.from_numpy(sampler.cov_mask[r_idx]),
            "n_ctx": n_ctx,
            "n_para": n_para,
            "n_cyc": n_cyc,
        }
        if do_tether:
            out["tether"] = corpus.sample_pretrain_batch(
                max(16, batch_size // 2), lrng, use_cliff_sampling=use_cliff_sampling
            )
        return out

    model.train()
    t0 = time.perf_counter()
    seeds = rng.integers(0, 2**31 - 1, size=steps, dtype=np.int64)
    acc = {"loss": 0.0, "ord": 0.0, "pth": 0.0, "cyc": 0.0, "pol": 0.0, "ctx": 0.0, "par": 0.0, "mag": 0.0, "tet": 0.0}
    acc_n = 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(_make_s2_batch, int(seeds[0]), tether_weight > 0 and (0 % tether_every == 0))
        for step in range(steps):
            pack = fut.result()
            if step + 1 < steps:
                fut = pool.submit(
                    _make_s2_batch,
                    int(seeds[step + 1]),
                    tether_weight > 0 and ((step + 1) % tether_every == 0),
                )

            scene = {k: v.to(device, non_blocking=True) for k, v in pack["scene"].items()}
            gi = pack["gi"].to(device, non_blocking=True)
            z_epi = pack["z_epi"].to(device, non_blocking=True)
            sp_id = pack["sp_id"].to(device, non_blocking=True)
            is_paralog = pack["is_paralog"].to(device, non_blocking=True)
            ctx_group = pack["ctx_group"].to(device, non_blocking=True)
            og_group = pack["og_group"].to(device, non_blocking=True)
            cov = pack["cov"].to(device, non_blocking=True)
            cov_mask = pack["cov_mask"].to(device, non_blocking=True)
            n_ctx = int(pack["n_ctx"])
            n_para = int(pack["n_para"])
            n_cyc = int(pack["n_cyc"])

            cur_lr = _lr_for_step(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                edge_in = scene["edge"]
                obs_in = scene["obs"]
                if edge_dropout > 0.0:
                    # Independent per-row dropout on main rows (strong anti-OG-memorization) while sharing masks
                    # inside each paired contrast (ctx-switch pair, within-OG paralog pair, 4-cycle) so static
                    # features cancel cleanly without cross-row dropout noise; target c* (bg=0) stays intact.
                    bsz_cur = edge_in.shape[0]
                    e_keep = (torch.rand((bsz_cur, 1, edge_in.shape[2]), device=device) >= edge_dropout).to(
                        edge_in.dtype
                    )
                    o_keep = (
                        torch.rand((bsz_cur, obs_in.shape[1], obs_in.shape[2] - 1, obs_in.shape[3]), device=device)
                        >= edge_dropout
                        if obs_in.shape[2] > 1
                        else None
                    )
                    n_main_cur = bsz_cur - n_ctx - n_para - n_cyc
                    if n_ctx >= 2:
                        s_ctx = n_main_cur
                        e_keep[s_ctx + 1 : s_ctx + n_ctx : 2] = e_keep[s_ctx : s_ctx + n_ctx : 2]
                        if o_keep is not None:
                            o_keep[s_ctx + 1 : s_ctx + n_ctx : 2] = o_keep[s_ctx : s_ctx + n_ctx : 2]
                    if n_para >= 2:
                        s_par = n_main_cur + n_ctx
                        e_keep[s_par + 1 : s_par + n_para : 2] = e_keep[s_par : s_par + n_para : 2]
                        if o_keep is not None:
                            o_keep[s_par + 1 : s_par + n_para : 2] = o_keep[s_par : s_par + n_para : 2]
                    if n_cyc >= 4:
                        s_cyc = bsz_cur - n_cyc
                        for off in (1, 2, 3):
                            e_keep[s_cyc + off : bsz_cur : 4] = e_keep[s_cyc : bsz_cur : 4]
                            if o_keep is not None:
                                o_keep[s_cyc + off : bsz_cur : 4] = o_keep[s_cyc : bsz_cur : 4]
                    edge_in = edge_in * e_keep
                    if o_keep is not None:
                        obs_in = obs_in.clone()
                        obs_in[:, :, 1:, :] = obs_in[:, :, 1:, :] & o_keep
                out = model.forward_all_passes(scene["intr"], edge_in, scene["val"], scene["dev"], obs_in)
                scores = out["scores"]  # (B, K)
                f_loop = out["f_loop"]  # (B, K)
                mags = out["mags"]      # (B, K)
                tau_b, tau_s = model.thresholds
                is_inter = (gi != 0).float()

                l_ord = scores.new_zeros((), dtype=torch.float32)
                l_pth = scores.new_zeros((), dtype=torch.float32)
                l_cyc = scores.new_zeros((), dtype=torch.float32)
                l_pol = scores.new_zeros((), dtype=torch.float32)
                l_ctx = scores.new_zeros((), dtype=torch.float32)
                l_par = scores.new_zeros((), dtype=torch.float32)
                l_mag = scores.new_zeros((), dtype=torch.float32)

                for k in range(k_max):
                    wk = pass_w[k]
                    sk = scores[:, k]
                    l_ord = l_ord + wk * cumulative_link_nll(sk, gi, tau_b, tau_s)
                    l_pth = l_pth + wk * caliper_pathway_loss(sk, gi, sp_id, is_paralog, cov, cov_mask)
                    l_pol = l_pol + wk * matched_polarity_loss(sk, gi, sp_id, cov, cov_mask)
                    l_ctx = l_ctx + wk * context_switch_loss(sk, gi, ctx_group, cov, cov_mask)
                    l_par = l_par + wk * paralog_contrast_loss(sk, gi, og_group, cov, cov_mask)
                    l_mag = l_mag + wk * F.binary_cross_entropy_with_logits(mags[:, k].float(), is_inter)
                    if use_cycle_oe and n_cyc >= 4:
                        l_cyc = l_cyc + wk * cycle_oe_loss(sk[-n_cyc:], z_epi[-n_cyc:], gi[-n_cyc:])

                # Shortcut-free caliper/cycle losses dominate; residual shrinkage (0.60 * f_loop^2) keeps the
                # looped J-FFN focused on genuine context/polarity/multi-hop gains without canceling s_phys.
                l_par_w = 0.35 if len(sampler.paralog_og_pairs) < 80 else 0.70
                l_reg = (
                    3e-3 * scores.float().pow(2).mean()
                    + 0.60 * f_loop.float().pow(2).mean()
                    + 0.05 * model.phys_log_w.float().pow(2).mean()
                    + 0.05 * model.native_phys_log_w.float().pow(2).mean()
                )
                loss = (
                    0.05 * l_ord
                    + 1.0 * l_pth
                    + 1.0 * l_cyc
                    + 1.0 * l_pol
                    + 2.0 * l_ctx
                    + l_par_w * l_par
                    + 0.05 * l_mag
                    + l_reg
                )
                l_tet_val = 0.0
                if "tether" in pack and teacher is not None:
                    tb = {k: v.to(device, non_blocking=True) for k, v in pack["tether"].items()}
                    l_tet, _ = stage1_loss(model, teacher, tb)
                    loss = loss + (tether_weight * tether_every) * l_tet
                    l_tet_val = float(l_tet.detach())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if teacher is not None:
                update_ema(teacher, model, cosine_ema_decay(step, steps, base=0.998, end=0.9997))
            if step == ema_start:
                s2_ema.load_state_dict(model.state_dict(), strict=True)
            elif step > ema_start:
                update_ema(s2_ema, model, 0.990)

            acc["loss"] += float(loss.detach())
            acc["ord"] += float(l_ord.detach())
            acc["pth"] += float(l_pth.detach())
            acc["cyc"] += float(l_cyc.detach())
            acc["pol"] += float(l_pol.detach())
            acc["ctx"] += float(l_ctx.detach())
            acc["par"] += float(l_par.detach())
            acc["mag"] += float(l_mag.detach())
            acc["tet"] += l_tet_val
            acc_n += 1

            if (step + 1) % log_every == 0 or step == steps - 1:
                ms = 1000.0 * (time.perf_counter() - t0) / float(step + 1)
                tb_v, ts_v = float(model.thresholds[0].detach()), float(model.thresholds[1].detach())
                print(
                    f"  [S2 {step + 1:4d}/{steps}] loss={acc['loss']/acc_n:.4f} "
                    f"ord={acc['ord']/acc_n:.3f} pth={acc['pth']/acc_n:.3f} cyc={acc['cyc']/acc_n:.3f} "
                    f"pol={acc['pol']/acc_n:.3f} ctx={acc['ctx']/acc_n:.3f} par={acc['par']/acc_n:.3f} "
                    f"tau=({tb_v:.2f},{ts_v:.2f}) ({ms:.0f}ms/st)",
                    flush=True,
                )
                acc = {k: 0.0 for k in acc}
                acc_n = 0

    if steps > ema_start:
        s2_ema.eval()
        return s2_ema
    model.eval()
    return model


@torch.no_grad()
def predict_df(
    model: PrincipiaModel,
    corpus: MonomodalCorpus,
    df: pl.DataFrame,
    *,
    batch_size: int = 512,
    use_dos: bool = False,
    n_passes: int | None = None,
    return_all_passes: bool = False,
    use_cliff_sampling: bool = True,
    use_ortholog_bgs: bool = True,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Run batched inference over any SLB dataframe with overlapped CPU scene assembly."""
    device = device or next(model.parameters()).device
    model.eval()
    n = len(df)
    k_max = n_passes if n_passes is not None else model.cfg.max_passes
    sp_arr = df["species"].to_numpy()
    ga_arr = df["gene_a"].to_numpy()
    gb_arr = df["gene_b"].to_numpy()
    ctx_arr = df["context"].fill_null("").to_numpy()

    scores_out = np.zeros(n, dtype=np.float64)
    exits_out = np.full(n, k_max, dtype=np.int32)
    all_scores_out = np.zeros((n, k_max), dtype=np.float32) if return_all_passes else None
    use_amp = device.type == "cuda"

    starts = list(range(0, n, batch_size))

    def _assemble(s: int) -> dict[str, torch.Tensor]:
        e = min(s + batch_size, n)
        return corpus.assemble_pair_batch(
            sp_arr[s:e],
            ga_arr[s:e],
            gb_arr[s:e],
            ctx_arr[s:e],
            use_cliff_sampling=use_cliff_sampling,
            use_ortholog_bgs=use_ortholog_bgs,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_assemble, s) for s in starts[:4]]
        next_submit = 4
        for bi, s in enumerate(starts):
            e = min(s + batch_size, n)
            batch_cpu = futs[bi].result()
            if next_submit < len(starts):
                futs.append(pool.submit(_assemble, starts[next_submit]))
                next_submit += 1
            batch = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if return_all_passes or not use_dos:
                    out = model.forward_all_passes(
                        batch["intr"], batch["edge"], batch["val"], batch["dev"], batch["obs"], n_passes=k_max
                    )
                    sc_all = out["scores"].float().cpu().numpy()
                    if all_scores_out is not None:
                        all_scores_out[s:e] = sc_all
                    # When returning all passes for sweep diagnostics keep final pass in scores;
                    # for default inference without DOS average deep recurrent passes 2..K (k=1 is shallow warmup).
                    scores_out[s:e] = sc_all[:, -1] if return_all_passes else (
                        sc_all[:, 1:].mean(axis=1) if k_max >= 2 else sc_all[:, 0]
                    )
                else:
                    sc, ex = model.predict_dynamic(
                        batch["intr"],
                        batch["edge"],
                        batch["val"],
                        batch["dev"],
                        batch["obs"],
                        use_dos=use_dos,
                        n_passes=k_max,
                    )
                    scores_out[s:e] = sc.float().cpu().numpy()
                    exits_out[s:e] = ex.cpu().numpy()

    res = {"scores": scores_out, "exits": exits_out}
    if all_scores_out is not None:
        res["all_scores"] = all_scores_out
    return res


def calibrate_dos_head(
    model: PrincipiaModel,
    corpus: MonomodalCorpus,
    oof_df: pl.DataFrame,
    *,
    lam: float = 0.005,
    max_rows: int = 16_000,
    batch_size: int = 128,
    epochs: int = 8,
    lr: float = 1e-3,
    seed: int = 42,
    use_cliff_sampling: bool = True,
    use_ortholog_bgs: bool = True,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Train DOS head via backward induction D_k = L_k - L_{j(k+1)} - lam * (j(k+1) - k) on held-out fold data."""
    if "gi_class" in oof_df.columns:
        oof_df = oof_df.filter(pl.col("gi_class") >= -1)
    device = device or next(model.parameters()).device
    k_max = model.cfg.max_passes
    if k_max <= 1 or len(oof_df) == 0:
        return {"mean_exit": float(k_max)}

    rng = np.random.default_rng(seed)
    if len(oof_df) > max_rows:
        w = compute_signed_weights(oof_df).astype(np.float64)
        p = w / w.sum()
        pick = np.sort(rng.choice(len(oof_df), size=max_rows, replace=False, p=p))
        sub_df = oof_df[pick.tolist()]
    else:
        sub_df = oof_df

    n = len(sub_df)
    sp_arr = sub_df["species"].to_numpy()
    ga_arr = sub_df["gene_a"].to_numpy()
    gb_arr = sub_df["gene_b"].to_numpy()
    ctx_arr = sub_df["context"].fill_null("").to_numpy()
    gi_arr = torch.from_numpy(sub_df["gi_class"].to_numpy().astype(np.int64))

    model.eval()
    tau_b, tau_s = model.thresholds
    dos_dim = 2 * model.cfg.d_model + 16
    feats_all = torch.empty((n, k_max, dos_dim), dtype=torch.float32)
    losses_all = torch.empty((n, k_max), dtype=torch.float32)
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            batch = corpus.assemble_pair_batch(
                sp_arr[s:e],
                ga_arr[s:e],
                gb_arr[s:e],
                ctx_arr[s:e],
                use_cliff_sampling=use_cliff_sampling,
                use_ortholog_bgs=use_ortholog_bgs,
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            gi_b = gi_arr[s:e].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_all_passes(batch["intr"], batch["edge"], batch["val"], batch["dev"], batch["obs"])
            feats_all[s:e] = out["dos_feats"].float().cpu()
            for k in range(k_max):
                losses_all[s:e, k] = cumulative_link_per_sample(out["scores"][:, k], gi_b, tau_b, tau_s).cpu()

    # Exact backward induction from k = K-2 down to 0 (0-indexed pass k corresponds to pass k+1)
    # Initialize optimal future exit j_next = K - 1 for all rows
    opt = torch.optim.AdamW(model.dos_head.parameters(), lr=lr, weight_decay=1e-3)
    chosen_j = torch.full((n,), k_max - 1, dtype=torch.long)
    targets = torch.zeros((n, k_max - 1), dtype=torch.float32)

    # First pass backward to initialize targets, then joint refinement with policy updates
    for _round in range(2):
        chosen_j.fill_(k_max - 1)
        for k in range(k_max - 2, -1, -1):
            l_k = losses_all[:, k]
            l_j = losses_all[torch.arange(n), chosen_j]
            targets[:, k] = l_k - l_j - lam * (chosen_j.float() - float(k))
            # Train DOS head on passes >= k
            model.dos_head.train()
            for _ in range(max(2, epochs // 2)):
                perm = torch.randperm(n)
                for s in range(0, n, 256):
                    idx = perm[s : s + 256]
                    x_k = feats_all[idx, k].to(device)
                    y_k = targets[idx, k].to(device)
                    pred = model.dos_head(x_k).squeeze(-1)
                    loss = F.huber_loss(pred, y_k, delta=0.5)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.dos_head.eval()
            with torch.no_grad():
                d_hat = []
                for s in range(0, n, 512):
                    d_hat.append(model.dos_head(feats_all[s : s + 512, k].to(device)).squeeze(-1).cpu())
                d_hat_k = torch.cat(d_hat, dim=0)
                chosen_j = torch.where(d_hat_k <= 0.0, torch.full_like(chosen_j, k), chosen_j)

    mean_exit = float((chosen_j.float() + 1.0).mean())
    return {"mean_exit": mean_exit, "lam": lam}
