"""SLB official training & evaluation entrypoint for Principia (`Principia-Evo`, `Principia-Base`, `Principia`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
import torch

from models._common import get_device, run_standard_tracks
from principia.corpus import CorpusState, DEFAULT_CORPUS_DIR, FlatCorpus
from principia.model import PrincipiaConfig, PrincipiaModel
from principia.trainer import (
    eval_clinical_holdout,
    load_checkpoint,
    predict_slb_df,
    train_principia_base,
    train_principia_evo,
    train_principia_full,
)
from sl.eval import sanitize_json


def _extra_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Principia unified training & SLB evaluation entrypoint (Principia-Evo / Principia-Base / Principia)."
    )
    p.add_argument("--tracks", default="main,xspecies,xmech", help="Comma-separated SLB tracks.")
    p.add_argument("--split", choices=("val", "test"), default="val", help="SLB evaluation split (default: val).")
    p.add_argument("--seeds", default="42,101", help="Comma-separated random seeds.")
    p.add_argument("--save-preds-dir", type=Path, default=None, help="Optional directory to save prediction parquets.")
    p.add_argument("--model", choices=("evo", "base", "full", "all"), default="all")
    p.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    p.add_argument(
        "--evo-ckpt",
        type=str,
        default=None,
        help="Path (or '{seed}' template, e.g. checkpoints/principia_evo_s{seed}.pt) to an existing Principia-Evo checkpoint.",
    )
    p.add_argument(
        "--base-ckpt",
        type=str,
        default=None,
        help="Path (or '{seed}' template, e.g. checkpoints/principia_base_s{seed}.pt) to an existing Principia-Base checkpoint.",
    )
    p.add_argument(
        "--pretrain-splits",
        type=str,
        default="train",
        help="Comma-separated pair_universe splits allowed for self-supervised Evo/Base training (default: train).",
    )
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.10, help="Dropout for Principia-Evo & Principia-Base.")
    p.add_argument("--ema-decay", type=float, default=0.99, help="Polyak/EMA decay over second half of Stage 3 (0 disables).")
    p.add_argument("--lambda-sp", type=float, default=200000.0, help="L2-SP penalty weight on unfrozen Stage-3 backbone params.")
    p.add_argument("--lambda-replay", type=float, default=0.15, help="Unlabeled train-split pert/para replay loss weight in Stage 3.")
    p.add_argument("--evo-steps", type=int, default=6000)
    p.add_argument("--base-steps", type=int, default=4000)
    p.add_argument("--full-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=64, help="Batch size for Principia-Base (and default for Evo).")
    p.add_argument("--evo-batch-size", type=int, default=None, help="Defaults to --batch-size if unset.")
    p.add_argument("--full-batch-size", type=int, default=96, help="Batch size for Principia Stage 3 fine-tuning.")
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--lr-evo", type=float, default=3e-4)
    p.add_argument("--lr-base", type=float, default=2e-4)
    p.add_argument("--lr-full", type=float, default=8e-4)
    p.add_argument("--lr-backbone", type=float, default=3e-6, help="Stage-3 LR for unfrozen blocks.3, final_norm, and 7 eta_*_head.")
    p.add_argument("--lr-meta", type=float, default=1e-3, help="Stage-3 LR for meta_lat_w (meta_log_temp uses --lr-full).")
    p.add_argument("--lr-ctx", type=float, default=1e-3, help="Stage-3 LR for scalar context gain (meta_ctx_log_scale).")
    p.add_argument(
        "--strict-corpus",
        action="store_true",
        help="Raise FileNotFoundError if any optional corpus table is missing.",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable FlatCorpus disk index cache under data/corpus/_index_cache/.",
    )
    p.add_argument(
        "--eval-clinical",
        action="store_true",
        help="Evaluate strictly held-out clinical somatic (MSK-IMPACT, METABRIC) and drug benchmarks.",
    )
    args = p.parse_args()
    args.pretrain_splits = tuple(s.strip() for s in args.pretrain_splits.split(",") if s.strip())
    args.seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not args.seed_list:
        raise ValueError("--seeds must specify at least one integer seed.")
    if len(set(args.seed_list)) != len(args.seed_list):
        raise ValueError(f"--seeds contains duplicate seeds: {args.seed_list}")
    return args


def _verify_ckpt_vocabs(ckpt_path: Path, c_state: CorpusState, corpus: FlatCorpus, *, stage: str) -> None:
    """Verify loaded checkpoint vocabularies match the active `FlatCorpus` (prevents silent ID drift across seeds)."""
    if c_state.evo_source_to_id != corpus.state.evo_source_to_id:
        raise ValueError(f"Vocabulary mismatch in {stage} checkpoint {ckpt_path}: evo_source_to_id differs from corpus.")
    if stage == "base" or bool(c_state.pert_assay_to_id):
        if c_state.pert_assay_to_id != corpus.state.pert_assay_to_id:
            raise ValueError(
                f"Vocabulary mismatch in {stage} checkpoint {ckpt_path}: pert_assay_to_id differs from corpus."
            )
    if stage == "base" or len(c_state.lineage_to_id) > 2:
        if c_state.lineage_to_id != corpus.state.lineage_to_id:
            raise ValueError(
                f"Vocabulary mismatch in {stage} checkpoint {ckpt_path}: lineage_to_id differs from corpus."
            )


def _resolve_ckpt_for_seed(tmpl: str, seed: int) -> Path:
    return Path(tmpl.format(seed=seed)) if "{seed}" in tmpl else Path(tmpl)


def _validate_ckpt_spec(tmpl: str | None, seeds: list[int], *, stage: str, allow_shared_multi_seed: bool) -> list[Path]:
    """Verify every explicitly requested checkpoint path exists and guard against accidental seed duplication."""
    if tmpl is None:
        return []
    is_templated = "{seed}" in tmpl
    if not is_templated and len(seeds) > 1 and not allow_shared_multi_seed:
        raise ValueError(
            f"--{stage}-ckpt={tmpl!r} is a single literal path, but multiple seeds {seeds} were requested "
            f"for evaluating {stage}. Pass a '{{seed}}' template (e.g. 'runs/principia_{stage}_s{{seed}}.pt') "
            f"or a single seed to avoid silently duplicating identical predictions across seeds."
        )
    resolved = [_resolve_ckpt_for_seed(tmpl, s) for s in seeds]
    missing = [str(p) for p in resolved if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Explicit --{stage}-ckpt checkpoint(s) do not exist on disk: {missing}"
        )
    if not is_templated and len(seeds) > 1 and allow_shared_multi_seed:
        print(
            f"[principia] Starting downstream training seeds {seeds} from shared pretrained --{stage}-ckpt={tmpl}",
            flush=True,
        )
    return resolved


def main() -> None:
    args = _extra_args()
    device = get_device(prefer_gpu=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_evo = args.model in ("evo", "all")
    run_base = args.model in ("base", "all")
    run_full = args.model in ("full", "all")
    need_cell_pert = run_base or run_full
    seeds = args.seed_list

    # Strict upfront validation of any user-provided checkpoint paths
    evo_paths = _validate_ckpt_spec(
        args.evo_ckpt, seeds, stage="evo", allow_shared_multi_seed=not run_evo
    )
    base_paths = _validate_ckpt_spec(
        args.base_ckpt, seeds, stage="base", allow_shared_multi_seed=(run_full and not run_base)
    )

    # Reuse frozen train scalers & vocabularies from checkpoint on CPU (avoids transient GPU allocation)
    frozen_state = None
    active_cfg = PrincipiaConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
    )
    freeze_evo_vocab = False
    freeze_pert_vocab = False
    cpu_dev = torch.device("cpu")

    if base_paths:
        _, loaded_cfg, frozen_state, _ = load_checkpoint(base_paths[0], cpu_dev)
        active_cfg = loaded_cfg
        freeze_evo_vocab = True
        freeze_pert_vocab = True
        print(f"[principia] Loaded frozen scalers/vocabs & cfg from {base_paths[0]}", flush=True)
    elif evo_paths:
        _, loaded_cfg, frozen_state, _ = load_checkpoint(evo_paths[0], cpu_dev)
        active_cfg = loaded_cfg
        freeze_evo_vocab = True
        # When transitioning Evo -> Base, allow empty pert/lineage vocabs to populate if absent in evo_ckpt
        freeze_pert_vocab = bool(frozen_state.pert_assay_to_id)
        print(f"[principia] Loaded frozen Evo scalers/vocabs & cfg from {evo_paths[0]}", flush=True)

    corpus = FlatCorpus(
        args.corpus_dir,
        load_cell_pert=need_cell_pert,
        frozen_state=frozen_state,
        freeze_evo_vocab=freeze_evo_vocab,
        freeze_pert_vocab=freeze_pert_vocab,
        strict_optional_tables=args.strict_corpus,
        use_cache=not args.no_cache,
    )

    # Upfront multi-seed checkpoint vocabulary check before any training/eval begins
    for p_ev in evo_paths:
        _, _, cs_ev, _ = load_checkpoint(p_ev, cpu_dev)
        _verify_ckpt_vocabs(p_ev, cs_ev, corpus, stage="evo")
    for p_ba in base_paths:
        _, _, cs_ba, _ = load_checkpoint(p_ba, cpu_dev)
        _verify_ckpt_vocabs(p_ba, cs_ba, corpus, stage="base")

    evo_cache: dict[int, PrincipiaModel] = {}
    base_cache: dict[int, PrincipiaModel] = {}
    full_cache: dict[tuple[str, int], PrincipiaModel] = {}
    evo_bsz = args.evo_batch_size if args.evo_batch_size is not None else args.batch_size

    def _get_evo(seed: int) -> PrincipiaModel:
        if args.evo_ckpt is not None:
            p = _resolve_ckpt_for_seed(args.evo_ckpt, seed)
            if seed not in evo_cache:
                m, _, cs_ev, _ = load_checkpoint(p, device)
                _verify_ckpt_vocabs(p, cs_ev, corpus, stage="evo")
                evo_cache[seed] = m
            return evo_cache[seed]
        if seed not in evo_cache:
            m, _ = train_principia_evo(
                corpus,
                active_cfg,
                steps=args.evo_steps,
                batch_size=evo_bsz,
                lr=args.lr_evo,
                seed=seed,
                pretrain_splits=args.pretrain_splits,
                out_dir=args.ckpt_dir,
                device=device,
            )
            evo_cache[seed] = m
        return evo_cache[seed]

    def _get_base(seed: int) -> PrincipiaModel:
        if args.base_ckpt is not None:
            p = _resolve_ckpt_for_seed(args.base_ckpt, seed)
            if seed not in base_cache:
                m, _, cs_ba, _ = load_checkpoint(p, device)
                _verify_ckpt_vocabs(p, cs_ba, corpus, stage="base")
                base_cache[seed] = m
            return base_cache[seed]
        if seed not in base_cache:
            evo_m = _get_evo(seed) if (args.evo_steps > 0 or args.evo_ckpt is not None) else None
            m, _ = train_principia_base(
                corpus,
                active_cfg,
                init_model=evo_m,
                steps=args.base_steps,
                batch_size=args.batch_size,
                lr=args.lr_base,
                seed=seed,
                pretrain_splits=args.pretrain_splits,
                out_dir=args.ckpt_dir,
                device=device,
            )
            base_cache[seed] = m
        return base_cache[seed]

    cfg_desc = (
        f"d={active_cfg.d_model}, L={active_cfg.n_layers}, H={active_cfg.n_heads}, "
        f"pretrain_splits={','.join(args.pretrain_splits)}"
    )

    # 1. Principia-Evo (0 Lab Perturbations, 0 SL Labels)
    if run_evo:
        def fit_predict_evo(
            train: pl.DataFrame,
            calibration: pl.DataFrame,
            query: pl.DataFrame,
            is_xspecies: bool,
            seed: int,
            track: str,
        ) -> np.ndarray:
            del train, calibration, is_xspecies
            m = _get_evo(seed)
            return predict_slb_df(
                m, corpus, query, mode="evo", track=track, batch_size=args.eval_batch_size, device=device
            )

        run_standard_tracks(
            name="principia_evo",
            family="Principia (Encoder-Only Transformer)",
            year="2026",
            paper="Principia-Evo: Zero-SL Evolution & Calyx 3D Biophysics Masked-Clade Transformer",
            notes=f"{cfg_desc}, 0 pert, 0 SL",
            fit_predict_fn=fit_predict_evo,
            human_only=False,
            uses_text_fm=False,
        )

    # 2. Principia-Base (Evo + Single-Perturbation & Biophysical State, 0 SL Labels)
    if run_base:
        def fit_predict_base(
            train: pl.DataFrame,
            calibration: pl.DataFrame,
            query: pl.DataFrame,
            is_xspecies: bool,
            seed: int,
            track: str,
        ) -> np.ndarray:
            del train, calibration, is_xspecies
            m = _get_base(seed)
            return predict_slb_df(
                m, corpus, query, mode="base", track=track, batch_size=args.eval_batch_size, device=device
            )

        run_standard_tracks(
            name="principia_base",
            family="Principia (Encoder-Only Transformer)",
            year="2026",
            paper="Principia-Base: Zero-SL Single-Perturbation & Biophysical State Transformer",
            notes=f"{cfg_desc}, 0 SL",
            fit_predict_fn=fit_predict_base,
            human_only=False,
            uses_text_fm=False,
        )

    # 3. Principia (Fine-Tuned from Principia-Base on Combinatorial Screens)
    if run_full:
        def fit_predict_full(
            train: pl.DataFrame,
            calibration: pl.DataFrame,
            query: pl.DataFrame,
            is_xspecies: bool,
            seed: int,
            track: str,
        ) -> np.ndarray:
            del calibration, is_xspecies
            base_m = _get_base(seed) if (args.base_steps > 0 or args.base_ckpt is not None) else None
            m, _ = train_principia_full(
                corpus,
                train,
                active_cfg,
                init_model=base_m,
                steps=args.full_steps,
                batch_size=args.full_batch_size,
                lr=args.lr_full,
                lr_ctx=args.lr_ctx,
                lr_backbone=args.lr_backbone,
                lr_meta=args.lr_meta,
                ema_decay=args.ema_decay,
                lambda_sp=args.lambda_sp,
                lambda_replay=args.lambda_replay,
                seed=seed,
                track=track,
                out_dir=args.ckpt_dir,
                device=device,
            )
            full_cache[(track, seed)] = m
            return predict_slb_df(
                m, corpus, query, mode="full", track=track, batch_size=args.eval_batch_size, device=device
            )

        run_standard_tracks(
            name="principia",
            family="Principia (Encoder-Only Transformer)",
            year="2026",
            paper="Principia: Unified Evolution, Calyx 3D Biophysics & Combinatorial Epistasis Transformer",
            notes=f"{cfg_desc}, stage3 blocks.3+readout",
            fit_predict_fn=fit_predict_full,
            human_only=False,
            uses_text_fm=False,
        )

    # 4. Strictly Held-Out Clinical Holdout Suite (multi-seed ensemble mean, ONLY when explicitly requested!)
    if args.eval_clinical:
        clin_out: dict[str, Any] = {}
        if run_evo and evo_cache:
            clin_out["principia_evo"] = eval_clinical_holdout(
                [evo_cache[s] for s in seeds if s in evo_cache],
                corpus,
                mode="evo",
                batch_size=args.eval_batch_size,
                device=device,
            )
        if run_base and base_cache:
            clin_out["principia_base"] = eval_clinical_holdout(
                [base_cache[s] for s in seeds if s in base_cache],
                corpus,
                mode="base",
                batch_size=args.eval_batch_size,
                device=device,
            )
        if run_full and full_cache:
            for key_t in ("main", "xspecies"):
                matches = [full_cache[(key_t, s)] for s in seeds if (key_t, s) in full_cache]
                if matches:
                    clin_out[f"principia_{key_t}"] = eval_clinical_holdout(
                        matches,
                        corpus,
                        mode="full",
                        batch_size=args.eval_batch_size,
                        device=device,
                    )
        out_json = args.ckpt_dir / "clinical_holdout_eval.json"
        clean_json = json.dumps(sanitize_json(clin_out), indent=2, allow_nan=False)
        out_json.write_text(clean_json)
        print(f"[principia] Clinical holdout evaluation written to {out_json}", flush=True)
        print(clean_json, flush=True)


if __name__ == "__main__":
    main()
