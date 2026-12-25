"""Train and evaluate ELISL across all five multi-species SLB tracks."""

from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "models") not in sys.path:
    sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import polars as pl
from _common import run_standard_tracks
from elisl.model import ELISLModel, ELISLStore


def fit_predict_elisl(
    store: ELISLStore,
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    te_df: pl.DataFrame,
    universal_only: bool,
    seed: int,
    track_name: str,
) -> np.ndarray:
    """Fit ELISL on 100% of `tr_df` and score `te_df`."""
    del va_df, track_name
    model = ELISLModel(universal_only=universal_only, seed=seed)
    model.fit(store, tr_df)
    return model.predict(store, te_df)


def main() -> None:
    store = cache(ELISLStore)
    run_standard_tracks(
        name="elisl",
        family="Early-Late Tree Ensemble",
        year="2024",
        paper="ELISL (Tepeli et al., Bioinformatics 2024)",
        notes=(
            "Early-late LightGBM ensemble combining context-free views (ESM-C 6B full-dim + leak-free SVD + "
            "Ensembl/DIAMOND homology, GO/complex/Reactome/KEGG/InterPro/Pfam/localization IC-Jaccard & overlap + "
            "joint GO/domain SVD, physical PPI/STRING 1-hop & 2-hop topology + node2vec/spectral embeddings, "
            "pan-species expression) with human cancer cell-line multi-omics and DepMap conditional dependency, "
            "fused via full-coverage orthogroup-grouped OOF stacking over paired SL classification and signed "
            "epistasis regression."
        ),
        fit_predict_fn=lambda tr, va, te, u, s, t: fit_predict_elisl(store(), tr, va, te, u, s, t),
        human_only=False,
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
