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
    context_switch_loss,
    cosine_ema_decay,
    cumulative_link_nll,
    cumulative_link_per_sample,
    cycle_oe_loss,
    matched_polarity_loss,
    stage1_loss,
    update_ema,
)
from principia.model import PrincipiaConfig, PrincipiaModel

SP2ID = {s: i for i, s in enumerate(SPECIES_LIST)}


def _pair_hash_array(df: pl.DataFrame) -> np.ndarray:
    """Fast vectorized 64-bit hash of canonical unordered (species, min(gene_a, gene_b), max(gene_a, gene_b))."""
    lo = pl.min_horizontal("gene_a", "gene_b")
    hi = pl.max_horizontal("gene_a", "gene_b")
    return (
        df.select(pl.concat_str(["species", lo, hi], separator="|").hash(seed=42).reinterpret(signed=True))
        .to_series()
        .to_numpy()
    )


class SLBStage2Sampler:
    """Structured multi-signal Stage 2 sampler combining balanced rows, context-switch pairs, and 4-cycles."""

    def __init__(self, df: pl.DataFrame, seed: int = 42) -> None:
        self.n = len(df)
        self.species = df["species"].to_numpy()
        self.gene_a = df["gene_a"].to_numpy()
        self.gene_b = df["gene_b"].to_numpy()
        self.context = df["context"].fill_null("").to_numpy()
        self.gi_class = df["gi_class"].to_numpy().astype(np.int64)
        self.z_epi = standardize_screen_epistasis(df).astype(np.float32)
        self.sp_id = np.array([SP2ID.get(str(s), 0) for s in self.species], dtype=np.int64)
        self.pair_hash = _pair_hash_array(df)

        # Species- and class-balanced sampling probabilities
        w = compute_signed_weights(df).astype(np.float64)
        w = np.maximum(w, 1e-6)
        self.sample_probs = w / w.sum()
        self.row_weights = np.clip(w, 0.25, 8.0).astype(np.float32)

        # Index within-pair context-switching groups via fast Polars grouping
        self.ctx_switch_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        sw_df = (
            pl.DataFrame({"idx": np.arange(self.n, dtype=np.int64), "ph": self.pair_hash, "gi": self.gi_class})
            .group_by("ph")
            .agg([pl.col("idx"), pl.col("gi"), pl.col("gi").min().alias("gmin"), pl.col("gi").max().alias("gmax")])
            .filter(pl.col("gmin") < pl.col("gmax"))
        )
        for idxs, gis, gmin, gmax in sw_df.select("idx", "gi", "gmin", "gmax").iter_rows():
            hi_r = np.array([r for r, g in zip(idxs, gis) if g > gmin], dtype=np.int64)
            lo_r = np.array([r for r, g in zip(idxs, gis) if g < gmax], dtype=np.int64)
            if len(hi_r) and len(lo_r):
                self.ctx_switch_pairs.append((hi_r, lo_r))

        # Index within-screen 4-cycles: pre-mine up to 40,000 exact 4-cycles (a,b), (c,d), (a,d), (c,b)
        self.cycles = self._mine_four_cycles(df, seed=seed)

    def _mine_four_cycles(self, df: pl.DataFrame, *, seed: int = 42, max_cycles: int = 40_000) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cycles: list[tuple[int, int, int, int]] = []
        idx_df = df.select(["species", "source", "context", "gene_a", "gene_b"]).with_row_index("idx")
        groups = idx_df.partition_by(["species", "source", "context"], maintain_order=False)
        per_grp = max(200, max_cycles // max(len(groups), 1))

        for grp in groups:
            if len(grp) < 40:
                continue
            idxs = grp["idx"].to_numpy()
            ga = grp["gene_a"].to_list()
            gb = grp["gene_b"].to_list()
            adj: dict[str, dict[str, int]] = {}
            for r_i, a, b in zip(idxs, ga, gb):
                ri = int(r_i)
                adj.setdefault(a, {})[b] = ri
                adj.setdefault(b, {})[a] = ri
            nodes = [g for g, nb in adj.items() if len(nb) >= 2]
            if len(nodes) < 4:
                continue
            found = 0
            attempts = min(per_grp * 6, 4000)
            for _ in range(attempts):
                if found >= per_grp or len(cycles) >= max_cycles:
                    break
                a = nodes[int(rng.integers(0, len(nodes)))]
                nb_a = list(adj[a].keys())
                if len(nb_a) < 2:
                    continue
                b_i, d_i = rng.choice(len(nb_a), size=2, replace=False)
                b, d = nb_a[int(b_i)], nb_a[int(d_i)]
                # Need c != a connected to both b and d
                nb_b = adj.get(b, {})
                nb_d = adj.get(d, {})
                common = [c for c in nb_b if c in nb_d and c != a and c != b and c != d]
                if common:
                    c = common[int(rng.integers(0, len(common)))]
                    cycles.append((adj[a][b], adj[c][d], adj[a][d], adj[c][b]))
                    found += 1
        return np.array(cycles, dtype=np.int64) if cycles else np.zeros((0, 4), dtype=np.int64)

    def sample_indices(
        self, batch_size: int, rng: np.random.Generator, *, n_ctx_pairs: int = 4, n_cycles: int = 2
    ) -> tuple[np.ndarray, int]:
        """Return (row_indices[B], n_cycle_rows) where the final n_cycle_rows form exact 4-cycles."""
        n_cyc_rows = 4 * n_cycles if len(self.cycles) > 0 and batch_size >= 16 else 0
        n_ctx_rows = 2 * n_ctx_pairs if len(self.ctx_switch_pairs) > 0 and batch_size >= 16 else 0
        n_main = batch_size - n_cyc_rows - n_ctx_rows

        parts = [rng.choice(self.n, size=n_main, replace=True, p=self.sample_probs)]
        if n_ctx_rows > 0:
            c_idx = rng.integers(0, len(self.ctx_switch_pairs), size=n_ctx_pairs)
            ctx_rows = []
            for ci in c_idx:
                hi_r, lo_r = self.ctx_switch_pairs[int(ci)]
                ctx_rows.append(int(hi_r[int(rng.integers(0, len(hi_r)))]))
                ctx_rows.append(int(lo_r[int(rng.integers(0, len(lo_r)))]))
            parts.append(np.array(ctx_rows, dtype=np.int64))
        if n_cyc_rows > 0:
            cy_idx = rng.integers(0, len(self.cycles), size=n_cycles)
            parts.append(self.cycles[cy_idx].reshape(-1))
        return np.concatenate(parts, axis=0), n_cyc_rows


def finetune_stage2(
    corpus: MonomodalCorpus,
    train_df: pl.DataFrame,
    cfg: PrincipiaConfig,
    *,
    init_model: PrincipiaModel | None = None,
    steps: int = 4000,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    min_lr: float = 1e-5,
    weight_decay: float = 0.05,
    warmup_steps: int = 200,
    seed: int = 42,
    use_cliff_sampling: bool = True,
    use_ortholog_bgs: bool = True,
    tether_weight: float = 0.1,
    tether_every: int = 4,
    use_cycle_oe: bool = True,
    log_every: int = 400,
    device: torch.device | None = None,
) -> PrincipiaModel:
    """Train Principia Stage 2 with cumulative-link ordinal loss, Cycle OE, Polarity, Context-Switch, and Stage 1 tether."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PrincipiaModel(cfg).to(device)
    if init_model is not None:
        model.load_state_dict(init_model.state_dict(), strict=True)
    teacher = None
    if tether_weight > 0:
        teacher = PrincipiaModel(cfg).to(device).eval()
        teacher.load_state_dict(model.state_dict(), strict=True)
        for p in teacher.parameters():
            p.requires_grad_(False)
    if device.type == "cuda":
        model._run_one_pass = torch.compile(model._run_one_pass, dynamic=True)

    sampler = SLBStage2Sampler(train_df, seed=seed)
    # Don't train DOS head during Stage 2 core optimization (trained out-of-fold afterwards)
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or name.startswith("dos_head."):
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name or "tau_" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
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
    pass_w = torch.arange(1, k_max + 1, device=device, dtype=torch.float32)
    pass_w = pass_w / pass_w.sum()

    def _make_s2_batch(step_seed: int, do_tether: bool) -> dict[str, object]:
        lrng = np.random.default_rng(step_seed)
        r_idx, n_cyc = sampler.sample_indices(batch_size, lrng)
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
            "pair_hash": torch.from_numpy(sampler.pair_hash[r_idx]),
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
    acc = {"loss": 0.0, "ord": 0.0, "cyc": 0.0, "pol": 0.0, "ctx": 0.0, "mag": 0.0, "tet": 0.0}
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
            pair_hash = pack["pair_hash"].to(device, non_blocking=True)
            n_cyc = int(pack["n_cyc"])

            cur_lr = _lr_for_step(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_all_passes(scene["intr"], scene["val"], scene["dev"], scene["obs"])
                scores = out["scores"]  # (B, K)
                mags = out["mags"]      # (B, K)
                tau_b, tau_s = model.thresholds
                is_inter = (gi != 0).float()

                l_ord = scores.new_zeros((), dtype=torch.float32)
                l_cyc = scores.new_zeros((), dtype=torch.float32)
                l_pol = scores.new_zeros((), dtype=torch.float32)
                l_ctx = scores.new_zeros((), dtype=torch.float32)
                l_mag = scores.new_zeros((), dtype=torch.float32)

                for k in range(k_max):
                    wk = pass_w[k]
                    sk = scores[:, k]
                    l_ord = l_ord + wk * cumulative_link_nll(sk, gi, tau_b, tau_s)
                    l_pol = l_pol + wk * matched_polarity_loss(sk, gi, sp_id)
                    l_ctx = l_ctx + wk * context_switch_loss(sk, gi, pair_hash)
                    l_mag = l_mag + wk * F.binary_cross_entropy_with_logits(mags[:, k].float(), is_inter)
                    if use_cycle_oe and n_cyc >= 4:
                        l_cyc = l_cyc + wk * cycle_oe_loss(sk[-n_cyc:], z_epi[-n_cyc:])

                loss = l_ord + 0.5 * l_cyc + 0.5 * l_pol + 0.3 * l_ctx + 0.15 * l_mag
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

            acc["loss"] += float(loss.detach())
            acc["ord"] += float(l_ord.detach())
            acc["cyc"] += float(l_cyc.detach())
            acc["pol"] += float(l_pol.detach())
            acc["ctx"] += float(l_ctx.detach())
            acc["mag"] += float(l_mag.detach())
            acc["tet"] += l_tet_val
            acc_n += 1

            if (step + 1) % log_every == 0 or step == steps - 1:
                ms = 1000.0 * (time.perf_counter() - t0) / float(step + 1)
                tb_v, ts_v = float(model.thresholds[0].detach()), float(model.thresholds[1].detach())
                print(
                    f"  [S2 {step + 1:4d}/{steps}] loss={acc['loss']/acc_n:.4f} "
                    f"ord={acc['ord']/acc_n:.3f} cyc={acc['cyc']/acc_n:.3f} pol={acc['pol']/acc_n:.3f} "
                    f"ctx={acc['ctx']/acc_n:.3f} tau=({tb_v:.2f},{ts_v:.2f}) ({ms:.0f}ms/st)",
                    flush=True,
                )
                acc = {k: 0.0 for k in acc}
                acc_n = 0

    model.eval()
    return model


@torch.no_grad()
def predict_df(
    model: PrincipiaModel,
    corpus: MonomodalCorpus,
    df: pl.DataFrame,
    *,
    batch_size: int = 128,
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
                if return_all_passes:
                    out = model.forward_all_passes(
                        batch["intr"], batch["val"], batch["dev"], batch["obs"], n_passes=k_max
                    )
                    sc_all = out["scores"].float().cpu().numpy()
                    all_scores_out[s:e] = sc_all
                    scores_out[s:e] = sc_all[:, -1]
                else:
                    sc, ex = model.predict_dynamic(
                        batch["intr"],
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
                out = model.forward_all_passes(batch["intr"], batch["val"], batch["dev"], batch["obs"])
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
