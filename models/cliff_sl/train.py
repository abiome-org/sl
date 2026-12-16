"""Zero-shot runner for CliffSL across all SLB headline tracks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "models"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
from _common import run_standard_tracks
from cliff_sl.model import CliffSL

NAME = "cliff_sl"
FAMILY = "Zero-Shot Physical Capacity"
YEAR = "2026"
PAPER = "This work (zero-SL-label capacity-cliff model)"
NOTES = (
    "Zero SL training labels, zero literature/GO ontologies. Precision-weighted (sqrt(N)) "
    "asymmetric cliff slopes d(Dep_B)/d(X0_A) across mRNA/CN/ProCan/CCLE-inact x "
    "DepMap/DEMETER2/ProjectScore + 2-hop pathway cliff + target-context capacity margin "
    "(min_expr, RPPA phospho-load, module demand, 3rd-paralog buffer, metabolomics) in human; "
    "y1000 ERC + YeastPhenome + deleteome + sockets/PLM in yeast; ortholog projection across species. "
    "Uses unlabeled human omics on xspecies human queries (zero human SL labels)."
)


def main() -> None:
    engine: CliffSL | None = None
    # CliffSL is deterministic and label-free; cache per-track predictions across seeds.
    pred_cache: dict[tuple[str, int], np.ndarray] = {}

    def fit_predict(
        train: pl.DataFrame,
        calibration: pl.DataFrame,
        query: pl.DataFrame,
        universal_only: bool,
        seed: int,
        track: str,
    ) -> np.ndarray:
        nonlocal engine
        del train, calibration, universal_only, seed
        key = (track, len(query))
        if key not in pred_cache:
            if engine is None:
                engine = CliffSL()
            pred_cache[key] = engine.predict(query)
        return pred_cache[key]

    run_standard_tracks(
        name=NAME,
        family=FAMILY,
        year=YEAR,
        paper=PAPER,
        notes=NOTES,
        fit_predict_fn=fit_predict,
        human_only=False,
        uses_text_fm=False,
    )


if __name__ == "__main__":
    main()
