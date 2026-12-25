"""GPU training and multi-track evaluation entrypoint for NSF4SL."""

from __future__ import annotations

import math
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from _common import _species_shares, get_device, run_standard_tracks
from nsf4sl.model import NSF4SLConfig, NSF4SLNet, NSF4SLStore, nsf4sl_loss


def compute_positive_weights(pos_df: pl.DataFrame) -> np.ndarray:
    """Species-balanced and sub-linear multiplicity weights over 100% of positive SL rows."""
    n = len(pos_df)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    canon = pos_df.select([
        pl.col("species"),
        pl.min_horizontal("gene_a", "gene_b").alias("_g1"),
        pl.max_horizontal("gene_a", "gene_b").alias("_g2"),
    ])
    counts = canon.with_columns(
        pl.len().over(["species", "_g1", "_g2"]).alias("_occ")
    )["_occ"].to_numpy().astype(np.float64)

    # Every positive row participates; multi-context pairs scale as 1 + 0.5 * log(occ) in total.
    w = (1.0 + 0.5 * np.log(np.maximum(counts, 1.0))) / np.maximum(counts, 1.0)

    sp_arr = pos_df["species"].to_numpy()
    uniq_sps = sorted({str(s) for s in pos_df["species"].unique().to_list()})
    sp_counts = {sp: int((sp_arr == sp).sum()) for sp in uniq_sps}
    shares = _species_shares(sp_counts)
    for sp in uniq_sps:
        m = sp_arr == sp
        w_sum = float(w[m].sum())
        if w_sum > 0.0:
            w[m] *= (shares[sp] * n) / w_sum

    w /= max(float(w.mean()), 1e-8)
    return w.astype(np.float32)


def _cosine_warmup_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return 0.1 + 0.9 * (float(step + 1) / float(warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def predict_pairs(
    net: NSF4SLNet,
    store: NSF4SLStore,
    te_df: pl.DataFrame,
    modalities: tuple[str, ...],
    device: torch.device,
    *,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Symmetric positive-only BYOL inference; reads only `(species, gene_a, gene_b)` from `te_df`."""
    net.eval()
    preds = np.zeros(len(te_df), dtype=np.float64)
    if len(te_df) == 0:
        return preds

    idx_df = te_df.select(["species", "gene_a", "gene_b"]).with_row_index("idx")
    for (sp,), grp in idx_df.group_by(["species"], maintain_order=True):
        if sp not in store.sp:
            continue
        g2i = store.sp[sp]["g2i"]
        rows = grp["idx"].to_numpy()
        ia = np.array([g2i.get(g, 0) for g in grp["gene_a"].to_list()], dtype=np.int32)
        ib = np.array([g2i.get(g, 0) for g in grp["gene_b"].to_list()], dtype=np.int32)

        uniq_idx = np.unique(np.concatenate([ia, ib]))
        loc_a = np.searchsorted(uniq_idx, ia)
        loc_b = np.searchsorted(uniq_idx, ib)

        x_raw, pres = store.pack_species_genes(sp, uniq_idx, modalities)
        n_uniq = len(uniq_idx)
        p_parts: list[np.ndarray] = []
        t_parts: list[np.ndarray] = []
        for s0 in range(0, n_uniq, chunk_size):
            s1 = min(n_uniq, s0 + chunk_size)
            xb = torch.from_numpy(x_raw[s0:s1]).to(device, non_blocking=True)
            hb = torch.from_numpy(pres[s0:s1]).to(device, non_blocking=True)
            z_on = net.encode_online(xb, hb, augment=False)
            p_b = F.normalize(net.predict(z_on), dim=-1, eps=1e-8)
            t_b = F.normalize(net.encode_target(xb, hb), dim=-1, eps=1e-8)
            p_parts.append(p_b.cpu().numpy())
            t_parts.append(t_b.cpu().numpy())

        p_sp = np.vstack(p_parts)
        t_sp = np.vstack(t_parts)
        s_ab = (p_sp[loc_a] * t_sp[loc_b]).sum(axis=1, dtype=np.float64)
        s_ba = (p_sp[loc_b] * t_sp[loc_a]).sum(axis=1, dtype=np.float64)
        preds[rows] = 0.5 * (s_ab + s_ba)

    return preds


def fit_predict_nsf4sl(
    store: NSF4SLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
    *,
    cfg: NSF4SLConfig | None = None,
) -> np.ndarray:
    """Train NSF4SL strictly on positive SL pairs (`label == 1`) and score `te_df`."""
    del va_df, track_name
    cfg = cfg or NSF4SLConfig()
    device = get_device()

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    # Strictly positive-only training: filter to label == 1 immediately; zero negatives ever seen.
    pos_df = tr_df.filter(pl.col("label") == 1)
    n_pos = len(pos_df)
    if n_pos == 0:
        return np.zeros(len(te_df), dtype=np.float64)
    assert (pos_df["label"].to_numpy() == 1).all(), "NSF4SL must train strictly on positive SL pairs."

    modalities = store.active_modalities(universal_only)
    feat_mean, feat_inv_std = store.fit_modality_stats(pos_df, modalities)
    bank_x, bank_pres, pair_a, pair_b = store.build_positive_gene_bank(pos_df, modalities)
    assert len(pair_a) == n_pos, "All positive SL rows must participate in training."
    pos_weights = compute_positive_weights(pos_df)

    bank_x_t = torch.from_numpy(bank_x).to(device)
    bank_pres_t = torch.from_numpy(bank_pres).to(device)
    pair_a_t = torch.from_numpy(pair_a).to(device)
    pair_b_t = torch.from_numpy(pair_b).to(device)
    weights_t = torch.from_numpy(pos_weights).to(device)

    net = NSF4SLNet(
        modalities=modalities,
        mod_dims=store.dims,
        feat_mean=feat_mean,
        feat_inv_std=feat_inv_std,
        cfg=cfg,
    ).to(device)

    trainable_params = list(net.online_encoder.parameters()) + list(net.predictor.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    eff_batch = min(cfg.batch_size, max(64, n_pos // 16))
    n_batches = max(1, math.ceil(n_pos / eff_batch))
    n_epochs = max(cfg.epochs, min(cfg.max_epochs, math.ceil(cfg.min_total_steps / n_batches)))
    total_steps = n_epochs * n_batches
    warmup_steps = min(cfg.warmup_epochs * n_batches, total_steps // 5)
    min_ratio = cfg.min_lr / max(cfg.lr, 1e-12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: _cosine_warmup_factor(s, total_steps, warmup_steps, min_ratio),
    )

    net.train()
    step = 0
    for _ in range(n_epochs):
        perm = rng.permutation(n_pos)
        for batch_np in np.array_split(perm, n_batches):
            step += 1
            b_idx = torch.from_numpy(batch_np).to(device, dtype=torch.long)
            ia = pair_a_t[b_idx]
            ib = pair_b_t[b_idx]
            wb = weights_t[b_idx]

            za, zb, pa, pb, ta, tb = net(
                bank_x_t[ia],
                bank_pres_t[ia],
                bank_x_t[ib],
                bank_pres_t[ib],
            )
            loss = nsf4sl_loss(
                za,
                zb,
                pa,
                pb,
                ta,
                tb,
                wb,
                self_weight=cfg.self_weight,
                vicreg_weight=cfg.vicreg_weight,
                vicreg_gamma=cfg.vicreg_gamma,
                vicreg_cov_weight=cfg.vicreg_cov_weight,
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
            opt.step()
            sched.step()

            tau = cfg.tau_final - (cfg.tau_final - cfg.tau_base) * 0.5 * (
                1.0 + math.cos(math.pi * float(step) / float(total_steps))
            )
            net.update_ema(tau)

    return predict_pairs(net, store, te_df, modalities, device, chunk_size=cfg.eval_chunk_size)


def main() -> None:
    store = cache(NSF4SLStore)
    run_standard_tracks(
        name="nsf4sl",
        family="Positive-Only Contrastive (BYOL)",
        year="2022",
        paper="Wang et al., NSF4SL (Bioinformatics 2022)",
        notes=(
            "Strictly positive-only BYOL contrastive learning (100% SL positives, zero negatives seen) "
            "with full-dimension per-modality encoders, feature-wise mean-replacement augmentation, "
            "EMA target network, and hypersphere VICReg anti-collapse."
        ),
        uses_text_fm=True,
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_nsf4sl(store(), tr, va, te, u, s, t),
    )


if __name__ == "__main__":
    main()
