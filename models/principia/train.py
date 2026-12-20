"""SLB official training & evaluation entrypoint for Principia."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
import torch

from models._common import get_device, run_standard_tracks
from principia.corpus import MonomodalCorpus
from principia.finetune import calibrate_dos_head, finetune_stage2, predict_df
from principia.model import PrincipiaConfig, PrincipiaModel
from principia.pretrain import pretrain_stage1
from sl.data import orthogroup_kfold_splits


def _extra_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-core-layers", type=int, default=2)
    p.add_argument("--max-passes", type=int, default=4)
    p.add_argument("--pretrain-steps", type=int, default=5000)
    p.add_argument("--pretrain-ckpt", type=Path, default=None)
    p.add_argument("--ft-steps", type=int, default=900)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-s1", type=float, default=3e-4)
    p.add_argument("--lr-s2", type=float, default=1.8e-4)
    p.add_argument("--tether-weight", type=float, default=0.15)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--no-jffn", action="store_true")
    p.add_argument("--stochastic-jffn", action="store_true")
    p.add_argument("--no-attnres", action="store_true")
    p.add_argument("--rld-clip", type=float, default=2.0)
    p.add_argument("--no-cliff-sampling", action="store_true")
    p.add_argument("--no-orth-bgs", action="store_true")
    p.add_argument("--use-dos", action="store_true")
    p.add_argument("--dos-lambda", type=float, default=0.005)
    args, _ = p.parse_known_args()
    return args


def main() -> None:
    extra = _extra_args()
    device = get_device(prefer_gpu=True)
    cfg = PrincipiaConfig(
        d_model=extra.d_model,
        n_heads=extra.n_heads,
        n_core_layers=extra.n_core_layers,
        max_passes=extra.max_passes,
        jepa_z_dim=extra.d_model // 2,
        use_jffn=not extra.no_jffn,
        stochastic_jffn=extra.stochastic_jffn,
        use_attnres=not extra.no_attnres,
        rld_clip=extra.rld_clip,
        dropout=extra.dropout,
    )
    corpus = MonomodalCorpus()
    stage1_cache: dict[int, PrincipiaModel] = {}

    def _get_stage1(seed: int) -> PrincipiaModel | None:
        if extra.pretrain_ckpt and extra.pretrain_ckpt.exists():
            if -1 not in stage1_cache:
                blob = torch.load(extra.pretrain_ckpt, map_location=device, weights_only=False)
                m = PrincipiaModel(cfg).to(device)
                m.load_pretrained_trunk(blob["model"])
                stage1_cache[-1] = m
            return stage1_cache[-1]
        if extra.pretrain_steps <= 0:
            return None
        if seed not in stage1_cache:
            m, _ = pretrain_stage1(
                corpus,
                cfg,
                steps=extra.pretrain_steps,
                batch_size=extra.batch_size,
                lr=extra.lr_s1,
                seed=seed,
                use_jepa=cfg.use_jffn,
                use_cliff_sampling=not extra.no_cliff_sampling,
                out_dir=Path(f"runs/principia/stage1_s{seed}"),
                device=device,
            )
            stage1_cache[seed] = m
        return stage1_cache[seed]

    def fit_predict(
        train: pl.DataFrame,
        calibration: pl.DataFrame,
        query: pl.DataFrame,
        is_xspecies: bool,
        seed: int,
        track: str,
    ) -> np.ndarray:
        s1 = _get_stage1(seed)
        use_cliff = not extra.no_cliff_sampling
        use_orth = not extra.no_orth_bgs
        fit_df = train
        oof_df = None
        if extra.use_dos and cfg.max_passes > 1:
            folds = orthogroup_kfold_splits(train, k=5, seed=seed)
            fit_df, oof_df = folds[0]

        model = finetune_stage2(
            corpus,
            fit_df,
            cfg,
            init_model=s1,
            steps=extra.ft_steps,
            batch_size=extra.batch_size,
            lr=extra.lr_s2,
            seed=seed,
            use_cliff_sampling=use_cliff,
            use_ortholog_bgs=use_orth,
            tether_weight=extra.tether_weight if s1 is not None else 0.0,
            device=device,
        )
        if oof_df is not None and extra.use_dos:
            calibrate_dos_head(
                model,
                corpus,
                oof_df,
                lam=extra.dos_lambda,
                seed=seed,
                use_cliff_sampling=use_cliff,
                use_ortholog_bgs=use_orth,
                device=device,
            )
        preds = predict_df(
            model,
            corpus,
            query,
            batch_size=512,
            use_dos=extra.use_dos,
            use_cliff_sampling=use_cliff,
            use_ortholog_bgs=use_orth,
            device=device,
        )
        return preds["scores"]

    run_standard_tracks(
        name="principia",
        family="Principia (Looped J-FFN)",
        year="2026",
        paper="Principia v1: Bidirectional Looped Encoder with Distributional J-FFN & DOS",
        notes=(
            f"d={cfg.d_model}, heads={cfg.n_heads}, core={cfg.n_core_layers}x{cfg.max_passes}, "
            f"jffn={cfg.use_jffn}, attnres={cfg.use_attnres}, dos={extra.use_dos}"
        ),
        fit_predict_fn=fit_predict,
        human_only=False,
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
