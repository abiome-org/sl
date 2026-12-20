"""Multi-track symbolic CMA-ES runner for CliffSL across all SLB headline tracks."""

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
from cliff_sl.model import HUMAN_PARAM_SPEC, HUMAN_X0, CliffSL, _z

NAME = "cliff_sl"
FAMILY = "Symbolic Physical Capacity (CMA-ES)"
YEAR = "2026"
PAPER = "This work (non-neural symbolic capacity-cliff model)"
NOTES = (
    "Non-neural symbolic capacity-cliff model with zero literature/GO ontologies. Combines "
    "cis-residualized dual-tail viability cliffs (mRNA/CN depletion hinges x leaky-lethality "
    "DepMap 26q1/24q4 + shrinkage-GLS co-essentiality), WGD-aware 3D/sequence 3rd-paralog "
    "isolation (SaProt-1B, ESM-C 6B, DIAMOND/Ensembl), 2-hop Adamic-Adar physical socket sharing "
    "minus obligate series-complex masking, target-context stoichiometric dosage symmetry "
    "min(E_A,E_B)/(max(E_A,E_B)+1) + Michaelis-Menten expressed-3rd-paralog gating in human; "
    "direct asymmetric single-deletion recoil X[delta_A,B] + stress/deletion panels and ortholog "
    "projection across species. Calibrates 13 human pairwise and 14 S. cerevisiae physical constants "
    "strictly on orthogroup-disjoint subfolds of `train` via pure-NumPy (mu/mu_w, lambda)-CMA-ES "
    "(zero human-label fitting on `xspecies`)."
)


def main() -> None:
    engine: CliffSL | None = None
    query_basis_cache: dict[tuple[str, int], dict[str, dict]] = {}

    def fit_predict(
        train: pl.DataFrame,
        calibration: pl.DataFrame,
        query: pl.DataFrame,
        universal_only: bool,
        seed: int,
        track: str,
    ) -> np.ndarray:
        nonlocal engine
        del calibration, universal_only
        if engine is None:
            engine = CliffSL()
        q_species = {str(s) for s in query["species"].unique().to_list()}
        params = engine.fit_params(train, seed=seed, query_species=q_species)
        if not np.allclose(params["human"], HUMAN_X0):
            moved = ", ".join(
                f"{nm}={val:.2f}({p0:.2f})"
                for (nm, p0, _, _), val in zip(HUMAN_PARAM_SPEC, params["human"])
            )
            print(f"    [cma-es:{track}:seed={seed}] {moved}", flush=True)

        qkey = (track, len(query))
        if qkey not in query_basis_cache:
            q_parts = query.with_row_index("_r").partition_by("species", as_dict=True)
            q_map: dict[str, dict] = {}
            for sp_k, sub in q_parts.items():
                sp_n = str(sp_k[0] if isinstance(sp_k, tuple) else sp_k)
                idx = sub["_r"].to_numpy()
                if sp_n == "human":
                    q_map[sp_n] = {"idx": idx, "basis": engine._extract_human_basis(sub)}
                elif sp_n == "scer":
                    q_map[sp_n] = {"idx": idx, "basis": engine._extract_scer_basis(sub)}
                else:
                    q_map[sp_n] = {"idx": idx, "const": engine.predict(sub.drop("_r"))}
            query_basis_cache[qkey] = q_map

        out = np.zeros(len(query), dtype=np.float64)
        for sp_n, entry in query_basis_cache[qkey].items():
            if sp_n == "human":
                out[entry["idx"]] = _z(engine._eval_human_basis(entry["basis"], params["human"]), clip=np.inf)
            elif sp_n == "scer":
                out[entry["idx"]] = _z(engine._eval_scer_basis(entry["basis"], params["scer"]), clip=np.inf)
            else:
                out[entry["idx"]] = entry["const"]
        return out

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
