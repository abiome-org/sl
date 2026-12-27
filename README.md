# sl

Models, evaluation benchmarks, and RL environments for mechanistic synthetic lethality (SL) prediction across unseen cross-species orthogroups and perturbation mechanisms.

The repository includes the following components.
- **Principia** ([src/principia/](src/principia/), [models/principia/](models/principia/)) — 5.04M-parameter (`5,039,425`) 4-layer Pre-RMSNorm encoder-only Transformer over the unified flat corpus (`data/corpus/`, same-split orthology firewalls) trained across three nested supervision regimes: `Principia-Evo` (evolution + biophysical residuals only, zero perturbation or SL labels), `Principia-Base` (+ single-gene perturbations including CRISPR/RNAi/Perturb-seq knockdown surfaces and zero-SL basal stoichiometry context, zero combinatorial SL labels), and `Principia` (Stage-3 L2-SP + unlabeled-replay fine-tuning of `blocks.3`, `final_norm`, the 7 pan `eta_*_head`s [`1,034,823` backbone params], and a 13-scalar readout on SL Bench combinatorial epistasis screens).
- **Models & baselines** ([models/](models/)) — `RouteSL` (zero-parameter symbolic interaction propensity model with no SL or perturbation training), `CliffSL` (physical capacity-cliff model calibrated with CMA-ES on `train`, zero human SL labels on `xspecies`), `4` zero-shot symbolic baselines (`daisy`, `isle`, `wainberg_gls`, `fba_gpr`), `13` supervised literature reference implementations (`14` registered scored configurations; `cellgemma_e4b_zero_sl` is unregistered on `test` due to partial coverage), plus `5` shortcut and prior controls.
- **SL Bench** ([src/sl/](src/sl/)) — an orthogroup-disjoint, 3-class signed-epistasis (`gi_class ∈ {-1, 0, 1}`) benchmark with a single four-capability headline scalar (`SL-Score`) and four headline tracks (`main`, `human`, `xspecies`, `xmech`).
- **RL environments [TO BE REPLACED !]** ([src/sl/env.py](src/sl/env.py)) — `LatentEpistasisEnv` for polarity-aware verifiable-reward ranking RL and `ActiveDiscoveryEnv` for budgeted sequential discovery.

## Benchmark (SL Bench)

Genes across all seven species (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*, *M. musculus*) are clustered into unified cross-species orthogroups (`OrthoDB` + Ensembl paralogs + full-domain `DIAMOND` paralogs + inter-species ortholog connected components) and split `38 / 26 / 36` into `train / val / test` so neither gene's orthogroup in a held-out pair appears in training in *any* species. Training splits retain resolved calls (`gi_class ∈ {-1, 0, 1}`, `1,651,186` train pairs). Validation and test splits expose the full assayed library (`1,147,500` val pairs with `528,902` resolved; `2,912,609` test pairs with `1,360,267` resolved, including `18,534` SL positives and `5,424` positive-buffering `gi_class == -1` pairs), tagging unresolved gray-zone measurements as `gi_class == -2` (`label == -1`) so query gene degree cannot leak evaluation outcomes. Human rows carry cell-line-specific expression (`expr_min`) and DepMap single-gene fitness (`fit_a`, `fit_b`, falling back to pan-cancer means when a cell line is absent from DepMap).

### Headline Scalar (`SL-Score`, chance = `0.500`)

`SL-Score` is the mean of the finite capability scores. Main first averages each capability over supported headline species. Context is specific to human screens.

1. **Pathway** uses non-paralog fitness-balanced four-cycle swaps on expressed pairs (`expr_min >= 1.0` in human). Each swap has four distinct endpoints and matches the non-additive fitness spread `|fit_a - fit_b| + |fit_c - fit_d|` across the SL and neutral diagonals so both additive (`f(A) + f(B)`) and non-additive (`max`, `min`, `|fit_a - fit_b|`) single-gene effects cancel. Screens with fewer than 30 qualifying swaps use pairwise caliper-matched AUROC on `(min_fit, max_fit, expr_min)` in human and `(min_fit, max_fit)` in non-human species (no unmatched fallback).
2. **Polarity (`Pol`):** Pairwise caliper-matched AUROC separating synthetic lethality (`gi_class == +1`) from positive buffering epistasis (`gi_class == -1`) on expressed gene pairs (`expr_min >= 1.0`), controlling for `(min_fit, max_fit, expr_min)` in human and `(min_fit, max_fit)` in non-human species (no unmatched fallback).
3. **Context (`Ctx`):** Multi-cell-line switching across identical human gene pairs assayed in `>= 4` expressed contexts (`expr_min >= 1.0`). Within each pair, predictions are percentile-ranked inside each context over the common set of pairs assayed across all of that pair's expressed contexts so context-blind predictors and arbitrary monotone per-screen transforms (`h_c(f(pair))`, including screen-wide SL prevalence shifts) score `0.500` exact, then combined from within-pair caliper-matched `sw_auroc` (matched on cell-line `expr_min`, `min_fit`, and `max_fit`) and partial Spearman `sw_rho` controlling for cell-line `expr_min` and `fit_a + fit_b` (`0.5 * sw_auroc + 0.5 * (0.5 + 0.5 * sw_rho)`).
4. **Paralog (`Para`):** Within-orthogroup caliper-matched AUROC on expressed paralog pairs, comparing lethal and neutral pairs only inside the same orthogroup while controlling for `(min_fit, max_fit, expr_min)` in human and `(min_fit, max_fit)` in non-human species. Screens within each species are weighted by matched comparison count (`para_comps`) rather than study-level log weights so tiny screens do not receive disproportionate share. Headline species averages require `>= 5` represented orthogroups and `>= 25` matched comparisons per species (yielding `human` and *S. cerevisiae* on both `val` and `test`).

### Generalization Tracks
- **Main (`main`) & Human (`human`):** Unified 3-species headline (`human`, `scer`, `spom`, equal weight) plus the human slice (`517,207` assayed / `290,412` resolved test pairs with `4,260` SL positives and `2,713` positive-buffering pairs; `183,957` assayed / `102,629` resolved val pairs).
- **Cross-Species (`xspecies`):** Uses nonhuman training pairs (`1,264,555` rows) and evaluates human pairs in held-out orthogroups (`517,207` assayed test rows; `183,957` assayed val rows). The split constrains SL Bench training labels while allowing unlabeled human molecular data during pretraining and target validation during model selection.
- **Cross-Mechanism (`xmech`):** Trained strictly on KO/deletion mechanisms (`1,589,543` pairs: `CRISPR-KO`, `CRISPR-Cas12a`, `SGA`, `E-MAP`), evaluated on held-out knockdown orthogroups (`104,304` assayed / `65,032` resolved test pairs and `40,536` assayed / `22,092` resolved val pairs across human `CRISPRi` and nonhuman `RNAi` / `RNAi x mutant`). Because `human` is the only headline species present in `xmech`, the `xmech` headline (`Pathway` and `Polarity`) scores human `CRISPRi` screens while nonhuman knockdown screens are reported in `species` diagnostics.

SL Bench derives buffering cutoffs from whole screens before splitting; validation and test labels stay fixed. `orthogroup_kfold_splits` in `src/sl/data.py` provides orthogroup-disjoint K-fold CV over any training split for out-of-fold calibration and model selection. Saved result JSONs record `population_sha256`; `load_results` rejects population fingerprint mismatches.

The standard bootstrap multiplies orthogroup multiplicities for each endpoint on cross-orthogroup comparisons, and weights within-orthogroup `Paralog` comparisons linearly by the sampled orthogroup multiplicity. As a sensitivity analysis, `evaluate_df(..., distinct_groups=True)` counts each group once within a pair or a four-gene swap. Check the number of defined draws for each capability.

## Leaderboards

The tables below show the saved SL Bench test results (`results/`). For validation results, use `slb leaderboard --track main --split val` (or `human`, `xspecies`, `xmech`); validation entries live in `results/val/`. The Human leaderboard includes the human slice of each Main submission plus human-only submissions (`cilantro_sl`, `arc_virtual_cell`, `cellgemma_e4b_tokens`, `cellgemma_e4b_pert`). `cellgemma_e4b_zero_sl` is omitted from the registered test tables because it covers `361,203 / 517,207` `human_test` rows and `70,379 / 104,304` `xmech_test` rows.

### Main Benchmark (Unified 3-Species Headline)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `route_sl` | Zero-Shot Symbolic (RouteSL) | 2026 | **0.619** | 0.631 | 0.541 | 0.549 | 0.754 | 4/4 | no | 0.636 | 6.74x |
| 2 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.618** | 0.665 | 0.548 | 0.510 | 0.751 | 4/4 | no | 0.672 | 8.88x |
| 3 | `cliff_sl` | Symbolic Physical Capacity (CMA-ES) | 2026 | **0.614** | 0.589 | 0.553 | 0.540 | 0.773 | 4/4 | no | 0.613 | 6.99x |
| 4 | `principia` | Principia (Encoder-Only Transformer) | 2026 | **0.614** | 0.600 | 0.549 | 0.538 | 0.769 | 4/4 | no | 0.639 | 7.60x |
| 5 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.613** | 0.621 | 0.557 | 0.515 | 0.760 | 4/4 | yes | 0.674 | 9.20x |
| 6 | `principia_base` | Principia (Encoder-Only Transformer) | 2026 | **0.613** | 0.596 | 0.548 | 0.541 | 0.767 | 4/4 | no | 0.638 | 7.63x |
| 7 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.605** | 0.643 | 0.545 | 0.524 | 0.710 | 4/4 | yes | 0.673 | 9.41x |
| 8 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.603** | 0.595 | 0.570 | 0.500 | 0.747 | 4/4 | no | 0.633 | 7.50x |
| 9 | `synleaf` | PoE-VAE + RGCN + Distillation | 2026 | **0.603** | 0.651 | 0.569 | 0.495 | 0.696 | 4/4 | yes | 0.684 | 9.81x |
| 10 | `mit4sl` | Multi-Omics Triplet GNN | 2025 | **0.596** | 0.603 | 0.547 | 0.522 | 0.709 | 4/4 | no | 0.638 | 7.45x |
| 11 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.589** | 0.594 | 0.556 | 0.500 | 0.708 | 4/4 | yes | 0.614 | 6.65x |
| 12 | `musl` | Tri-Branch CNN+Stat+GNN | 2025 | **0.579** | 0.623 | 0.562 | 0.466 | 0.666 | 4/4 | no | 0.617 | 6.49x |
| 13 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.572** | 0.622 | 0.538 | 0.500 | 0.627 | 4/4 | yes | 0.574 | 6.05x |
| 14 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.571** | 0.557 | 0.493 | 0.515 | 0.719 | 4/4 | no | 0.590 | 4.96x |
| 15 | `bio_prior` | control |  | **0.570** | 0.583 | 0.501 | 0.500 | 0.695 | 4/4 | no | 0.580 | 4.45x |
| 16 | `principia_evo` | Principia (Encoder-Only Transformer) | 2026 | **0.567** | 0.559 | 0.487 | 0.500 | 0.724 | 4/4 | no | 0.613 | 4.24x |
| 17 | `daisy` | Zero-Shot Symbolic (DAISY) | 2014 | **0.565** | 0.540 | 0.505 | 0.500 | 0.714 | 4/4 | no | 0.575 | 3.43x |
| 18 | `marginal_ridge` | control |  | **0.560** | 0.528 | 0.492 | 0.517 | 0.701 | 4/4 | no | 0.681 | 6.15x |
| 19 | `wainberg_gls` | Zero-Shot Symbolic (GLS Co-Essentiality) | 2021 | **0.532** | 0.571 | 0.531 | 0.500 | 0.527 | 4/4 | no | 0.558 | 3.61x |
| 20 | `min_expr_pan` | control |  | **0.522** | 0.512 | 0.493 | 0.500 | 0.582 | 4/4 | no | 0.551 | 2.18x |
| 21 | `single_fitness_only` | control |  | **0.515** | 0.507 | 0.511 | 0.537 | 0.506 | 4/4 | no | 0.639 | 3.40x |
| 22 | `fba_gpr` | Zero-Shot Metabolic Stoichiometry (FBA+GPR) | 2011 | **0.503** | 0.507 | 0.502 | 0.500 | 0.502 | 4/4 | no | 0.501 | 1.38x |
| 23 | `isle` | Zero-Shot Symbolic (ISLE) | 2018 | **0.498** | 0.476 | 0.515 | 0.473 | 0.527 | 4/4 | no | 0.529 | 2.27x |
| 24 | `random` | control |  | **0.496** | 0.505 | 0.473 | 0.499 | 0.508 | 4/4 | no | 0.496 | 0.95x |

### Human Orthogroup-Disjoint Slice

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `principia` | Principia (Encoder-Only Transformer) | 2026 | **0.629** | 0.604 | 0.618 | 0.538 | 0.757 | 4/4 | no | 0.683 | 10.27x |
| 2 | `cliff_sl` | Symbolic Physical Capacity (CMA-ES) | 2026 | **0.629** | 0.601 | 0.639 | 0.540 | 0.737 | 4/4 | no | 0.672 | 11.06x |
| 3 | `principia_base` | Principia (Encoder-Only Transformer) | 2026 | **0.626** | 0.605 | 0.611 | 0.541 | 0.746 | 4/4 | no | 0.681 | 10.01x |
| 4 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.607** | 0.631 | 0.564 | 0.510 | 0.723 | 4/4 | no | 0.706 | 8.03x |
| 5 | `route_sl` | Zero-Shot Symbolic (RouteSL) | 2026 | **0.602** | 0.580 | 0.558 | 0.549 | 0.721 | 4/4 | no | 0.645 | 6.43x |
| 6 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.598** | 0.566 | 0.619 | 0.533 | 0.675 | 4/4 | no | 0.685 | 5.26x |
| 7 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.589** | 0.593 | 0.562 | 0.515 | 0.686 | 4/4 | yes | 0.688 | 7.13x |
| 8 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.588** | 0.598 | 0.587 | 0.500 | 0.668 | 4/4 | yes | 0.593 | 3.44x |
| 9 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.588** | 0.589 | 0.594 | 0.518 | 0.650 | 4/4 | no | 0.671 | 4.72x |
| 10 | `daisy` | Zero-Shot Symbolic (DAISY) | 2014 | **0.584** | 0.567 | 0.565 | 0.500 | 0.705 | 4/4 | no | 0.677 | 7.12x |
| 11 | `synleaf` | PoE-VAE + RGCN + Distillation | 2026 | **0.582** | 0.640 | 0.569 | 0.495 | 0.625 | 4/4 | yes | 0.693 | 7.19x |
| 12 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.581** | 0.604 | 0.559 | 0.524 | 0.636 | 4/4 | yes | 0.683 | 6.98x |
| 13 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.581** | 0.544 | 0.576 | 0.500 | 0.703 | 4/4 | no | 0.627 | 4.95x |
| 14 | `mit4sl` | Multi-Omics Triplet GNN | 2025 | **0.579** | 0.567 | 0.564 | 0.522 | 0.664 | 4/4 | no | 0.661 | 5.94x |
| 15 | `marginal_ridge` | control |  | **0.564** | 0.545 | 0.473 | 0.517 | 0.721 | 4/4 | no | 0.662 | 6.75x |
| 16 | `musl` | Tri-Branch CNN+Stat+GNN | 2025 | **0.562** | 0.617 | 0.563 | 0.466 | 0.602 | 4/4 | no | 0.638 | 5.69x |
| 17 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.557** | 0.517 | 0.506 | 0.515 | 0.691 | 4/4 | no | 0.605 | 6.53x |
| 18 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.551** | 0.573 | 0.554 | 0.500 | 0.577 | 4/4 | yes | 0.551 | 5.02x |
| 19 | `bio_prior` | control |  | **0.548** | 0.546 | 0.506 | 0.500 | 0.638 | 4/4 | no | 0.607 | 4.11x |
| 20 | `principia_evo` | Principia (Encoder-Only Transformer) | 2026 | **0.547** | 0.551 | 0.461 | 0.500 | 0.677 | 4/4 | no | 0.621 | 4.40x |
| 21 | `isle` | Zero-Shot Symbolic (ISLE) | 2018 | **0.547** | 0.474 | 0.553 | 0.473 | 0.686 | 4/4 | no | 0.591 | 5.01x |
| 22 | `min_expr_pan` | control |  | **0.545** | 0.535 | 0.479 | 0.500 | 0.665 | 4/4 | no | 0.653 | 4.55x |
| 23 | `single_fitness_only` | control |  | **0.529** | 0.511 | 0.538 | 0.537 | 0.529 | 4/4 | no | 0.612 | 2.94x |
| 24 | `cellgemma_e4b_pert` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.526** | 0.547 | 0.526 | 0.534 | 0.499 | 4/4 | yes | 0.613 | 2.97x |
| 25 | `cellgemma_e4b_tokens` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.524** | 0.509 | 0.555 | 0.538 | 0.492 | 4/4 | yes | 0.640 | 3.97x |
| 26 | `wainberg_gls` | Zero-Shot Symbolic (GLS Co-Essentiality) | 2021 | **0.518** | 0.608 | 0.542 | 0.500 | 0.421 | 4/4 | no | 0.578 | 4.25x |
| 27 | `fba_gpr` | Zero-Shot Metabolic Stoichiometry (FBA+GPR) | 2011 | **0.502** | 0.510 | 0.503 | 0.500 | 0.495 | 4/4 | no | 0.501 | 2.27x |
| 28 | `random` | control |  | **0.494** | 0.492 | 0.469 | 0.499 | 0.515 | 4/4 | no | 0.504 | 0.74x |

### Cross-Species Zero-Shot Human (`xspecies`, zero human SL pairs in training)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `cliff_sl` | Symbolic Physical Capacity (CMA-ES) | 2026 | **0.630** | 0.601 | 0.640 | 0.544 | 0.737 | 4/4 | no | 0.672 | 11.08x |
| 2 | `principia` | Principia (Encoder-Only Transformer) | 2026 | **0.629** | 0.604 | 0.615 | 0.539 | 0.757 | 4/4 | no | 0.682 | 10.32x |
| 3 | `principia_base` | Principia (Encoder-Only Transformer) | 2026 | **0.626** | 0.605 | 0.611 | 0.541 | 0.746 | 4/4 | no | 0.681 | 10.01x |
| 4 | `route_sl` | Zero-Shot Symbolic (RouteSL) | 2026 | **0.602** | 0.580 | 0.558 | 0.549 | 0.721 | 4/4 | no | 0.645 | 6.43x |
| 5 | `mit4sl` | Multi-Omics Triplet GNN | 2025 | **0.585** | 0.597 | 0.519 | 0.500 | 0.723 | 4/4 | no | 0.604 | 5.58x |
| 6 | `daisy` | Zero-Shot Symbolic (DAISY) | 2014 | **0.584** | 0.567 | 0.565 | 0.500 | 0.705 | 4/4 | no | 0.677 | 7.12x |
| 7 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.575** | 0.550 | 0.526 | 0.500 | 0.725 | 4/4 | no | 0.609 | 3.24x |
| 8 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.573** | 0.560 | 0.544 | 0.500 | 0.686 | 4/4 | no | 0.594 | 3.99x |
| 9 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.561** | 0.591 | 0.555 | 0.500 | 0.597 | 4/4 | yes | 0.610 | 3.16x |
| 10 | `synleaf` | PoE-VAE + RGCN + Distillation | 2026 | **0.554** | 0.517 | 0.525 | 0.500 | 0.675 | 4/4 | yes | 0.562 | 2.99x |
| 11 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.549** | 0.473 | 0.467 | 0.500 | 0.757 | 4/4 | no | 0.564 | 2.30x |
| 12 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.549** | 0.531 | 0.484 | 0.500 | 0.680 | 4/4 | yes | 0.571 | 4.25x |
| 13 | `bio_prior` | control |  | **0.548** | 0.546 | 0.506 | 0.500 | 0.638 | 4/4 | no | 0.607 | 4.11x |
| 14 | `principia_evo` | Principia (Encoder-Only Transformer) | 2026 | **0.547** | 0.551 | 0.461 | 0.500 | 0.677 | 4/4 | no | 0.621 | 4.40x |
| 15 | `isle` | Zero-Shot Symbolic (ISLE) | 2018 | **0.547** | 0.474 | 0.553 | 0.473 | 0.686 | 4/4 | no | 0.591 | 5.01x |
| 16 | `musl` | Tri-Branch CNN+Stat+GNN | 2025 | **0.546** | 0.543 | 0.516 | 0.500 | 0.627 | 4/4 | no | 0.581 | 2.40x |
| 17 | `min_expr_pan` | control |  | **0.545** | 0.535 | 0.479 | 0.500 | 0.665 | 4/4 | no | 0.653 | 4.55x |
| 18 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.534** | 0.519 | 0.528 | 0.500 | 0.588 | 4/4 | yes | 0.536 | 2.29x |
| 19 | `marginal_ridge` | control |  | **0.532** | 0.471 | 0.495 | 0.517 | 0.643 | 4/4 | no | 0.628 | 3.59x |
| 20 | `single_fitness_only` | control |  | **0.529** | 0.511 | 0.538 | 0.537 | 0.529 | 4/4 | no | 0.612 | 2.94x |
| 21 | `wainberg_gls` | Zero-Shot Symbolic (GLS Co-Essentiality) | 2021 | **0.518** | 0.608 | 0.542 | 0.500 | 0.421 | 4/4 | no | 0.578 | 4.25x |
| 22 | `random` | control |  | **0.506** | 0.495 | 0.495 | 0.480 | 0.556 | 4/4 | no | 0.501 | 0.99x |
| 23 | `fba_gpr` | Zero-Shot Metabolic Stoichiometry (FBA+GPR) | 2011 | **0.502** | 0.510 | 0.503 | 0.500 | 0.495 | 4/4 | no | 0.501 | 2.27x |
| 24 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.475** | 0.462 | 0.452 | 0.500 | 0.487 | 4/4 | yes | 0.443 | 0.97x |

### Cross-Mechanism (`xmech`: KO/Deletion → Knockdown CRISPRi/RNAi)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `cliff_sl` | Symbolic Physical Capacity (CMA-ES) | 2026 | **0.627** | 0.668 | 0.586 | n/a | n/a | 2/4 | no | 0.574 | 3.04x |
| 2 | `wainberg_gls` | Zero-Shot Symbolic (GLS Co-Essentiality) | 2021 | **0.625** | 0.657 | 0.592 | n/a | n/a | 2/4 | no | 0.605 | 6.17x |
| 3 | `principia` | Principia (Encoder-Only Transformer) | 2026 | **0.615** | 0.639 | 0.592 | n/a | n/a | 2/4 | no | 0.565 | 4.60x |
| 4 | `musl` | Tri-Branch CNN+Stat+GNN | 2025 | **0.613** | 0.640 | 0.587 | n/a | n/a | 2/4 | no | 0.509 | 2.20x |
| 5 | `principia_base` | Principia (Encoder-Only Transformer) | 2026 | **0.609** | 0.638 | 0.580 | n/a | n/a | 2/4 | no | 0.561 | 4.33x |
| 6 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.598** | 0.586 | 0.611 | n/a | n/a | 2/4 | yes | 0.527 | 1.00x |
| 7 | `synleaf` | PoE-VAE + RGCN + Distillation | 2026 | **0.590** | 0.671 | 0.508 | n/a | n/a | 2/4 | yes | 0.605 | 3.33x |
| 8 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.583** | 0.520 | 0.646 | n/a | n/a | 2/4 | yes | 0.556 | 2.17x |
| 9 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.578** | 0.552 | 0.603 | n/a | n/a | 2/4 | yes | 0.512 | 2.35x |
| 10 | `route_sl` | Zero-Shot Symbolic (RouteSL) | 2026 | **0.575** | 0.598 | 0.552 | n/a | n/a | 2/4 | no | 0.577 | 5.24x |
| 11 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.570** | 0.610 | 0.529 | n/a | n/a | 2/4 | yes | 0.570 | 3.77x |
| 12 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.566** | 0.607 | 0.524 | n/a | n/a | 2/4 | no | 0.566 | 2.65x |
| 13 | `single_fitness_only` | control |  | **0.558** | 0.502 | 0.614 | n/a | n/a | 2/4 | no | 0.508 | 1.66x |
| 14 | `mit4sl` | Multi-Omics Triplet GNN | 2025 | **0.555** | 0.594 | 0.517 | n/a | n/a | 2/4 | no | 0.561 | 1.08x |
| 15 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.549** | 0.520 | 0.577 | n/a | n/a | 2/4 | no | 0.515 | 1.89x |
| 16 | `daisy` | Zero-Shot Symbolic (DAISY) | 2014 | **0.536** | 0.526 | 0.545 | n/a | n/a | 2/4 | no | 0.572 | 1.93x |
| 17 | `isle` | Zero-Shot Symbolic (ISLE) | 2018 | **0.520** | 0.498 | 0.543 | n/a | n/a | 2/4 | no | 0.498 | 0.42x |
| 18 | `bio_prior` | control |  | **0.511** | 0.562 | 0.461 | n/a | n/a | 2/4 | no | 0.551 | 3.52x |
| 19 | `random` | control |  | **0.507** | 0.521 | 0.493 | n/a | n/a | 2/4 | no | 0.513 | 1.48x |
| 20 | `fba_gpr` | Zero-Shot Metabolic Stoichiometry (FBA+GPR) | 2011 | **0.503** | 0.502 | 0.503 | n/a | n/a | 2/4 | no | 0.502 | 1.72x |
| 21 | `marginal_ridge` | control |  | **0.493** | 0.537 | 0.450 | n/a | n/a | 2/4 | no | 0.481 | 1.56x |
| 22 | `principia_evo` | Principia (Encoder-Only Transformer) | 2026 | **0.488** | 0.614 | 0.361 | n/a | n/a | 2/4 | no | 0.525 | 2.66x |
| 23 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.478** | 0.426 | 0.530 | n/a | n/a | 2/4 | no | 0.492 | 1.60x |
| 24 | `min_expr_pan` | control |  | **0.470** | 0.553 | 0.387 | n/a | n/a | 2/4 | no | 0.474 | 0.71x |

## RL Environments

[src/sl/env.py](src/sl/env.py) exposes two gym-style environments over split-isolated screens: `LatentEpistasisEnv` (batched ranking episodes with explicit positive-buffering negatives rewarded by `AUROC + Polarity + NDCG@10 + Spearman`) and `ActiveDiscoveryEnv` (budgeted sequential `probe` / `assay` discovery).

```python
from sl.env import LatentEpistasisEnv, ActiveDiscoveryEnv

env = LatentEpistasisEnv(split="train", pool_size=64, seed=0)
episodes = env.reset(batch_size=64)
obs, rewards, dones, info = env.step(policy_scores)

aenv = ActiveDiscoveryEnv(split="train", species="human", pool_size=64, budget=10)
obs = aenv.reset()
obs, reward, done, info = aenv.step(("probe", 3))
obs, reward, done, info = aenv.step(("assay", 3))
```

## Usage

The `data/` directory holds raw biological sources (`features/`, `outcomes/`, `evo/`, `evoatlas/`, `omics_human/`, `screens/`, `screens_extra/`, `x0_human.npz`), benchmark splits (`data/slb/`), and the unified flat Arrow/Parquet training corpus for Principia (`data/corpus/`). Set `SLB_DATA_DIR` to override the `data/` root if desired. Run `slb build` to build the benchmark splits.

To stage additional human screens, install `openpyxl` and run `python -m sl.ingest_extra`. The builder reads both `screens/` and `screens_extra/`. Existing assignments come from `$SLB_DATA_DIR/slb/families.parquet`.

```bash
pip install -e .
slb leaderboard --track main
slb leaderboard --track human --split val
slb env-check

# Score RouteSL (zero-parameter symbolic, no SL training), CliffSL (CMA-ES on train; zero human SL labels on xspecies), or Principia (Principia-Evo / Principia-Base / Principia) on validation tracks
python -m models.route_sl --split val --tracks main human xspecies xmech
python models/cliff_sl/train.py --split val --tracks main,xspecies,xmech --seeds 42,101
python models/principia/train.py --split val --model all --tracks main,xspecies,xmech --seeds 42,101,202 --strict-corpus --eval-clinical
```

The shared reference runner defaults to validation. For example, run `python models/slxgo/train.py --tracks main,xspecies,xmech --seeds 42,101 --save-preds-dir predictions` to fit and score the mean prediction across seeds. Each OOD validation track scores its target population. Validation fitting receives no calibration rows. For human-only models, `main` produces a human entry. Set `SLB_RESULTS_DIR` to keep a separate leaderboard, for example `$UR_ARTIFACTS/results` inside an experiment. CellGemma's zero-SL mode reports partial coverage separately and registers only complete populations.

For final scoring, CILANTRO-SL calibrates each seed against human validation rows with `label == 0`, including buffering interactions. It uses raw scores when the calibration pool has fewer than 50 rows or 20 negatives. Calibration can change ensemble rankings. With `--save-preds-dir`, calibrated runs also save the uncalibrated ensemble and its seed scores in `*_raw_preds.parquet`. The result records the aggregation and distinguishes the available calibration pool from rows used by each fold.

`slb eval` accepts a Parquet file with one finite `pred` per `row_id`. It defaults to validation. With `--name`, validation results go to `results/val/` and test results to `results/`. The human leaderboard includes the human slice of each main result and submissions with `--split human_val` or `--split human_test` that cover only those same human rows. `slb leaderboard` defaults to the published test results.

`slb compare --candidate candidate.parquet --reference reference.parquet --split human_val` reports candidate minus reference with 1,000 paired orthogroup bootstrap draws by default.

## Layout

```text
src/sl/
  data.py              # Cross-species orthogroup-disjoint split builder (main/xspecies/xmech) & K-fold CV
  eval.py              # 4-capability SL-Score (Pathway/Polarity/Context/Paralog), 4-cycle swap & bootstrap CIs
  features.py          # Multi-omics, embedding, and perturbation feature loaders
  ingest_extra.py      # Optional ingestion for additional human screens under data/screens_extra/
  env.py               # Polarity-aware LatentEpistasisEnv and ActiveDiscoveryEnv
  cli.py               # `slb` command-line tool
src/principia/
  corpus.py            # FlatCorpus loader, mmap index cache & A<->B-symmetric structured pair tokenizer
  model.py             # 4-layer Pre-RMSNorm encoder-only Transformer with Evo, Base, and Stage-3 readout heads
  losses.py            # Cross-view masked biophysical reconstruction, single-perturbation & Stage-3 epistasis losses
  trainer.py           # Principia-Evo, Principia-Base, Stage-3 L2-SP/replay trainers & clinical holdout evaluator
  corpus_build/        # Flat Parquet corpus builders (spine, evo/3D/route biophysical residuals, cell/pert, clinical holdouts)
models/
  _common.py           # Full-data training utilities, epoch sampler, GPU device helper & multi-track harness
  controls.py          # random, single_fitness_only, min_expr_pan, marginal_ridge, bio_prior
  symbolic_baselines.py # Zero-shot symbolic baselines: daisy, isle, wainberg_gls, fba_gpr
  route_sl/            # model.py + reference.py + __main__.py — RouteSL: zero-parameter symbolic interaction propensity
  cliff_sl/            # model.py + cma.py + train.py — CliffSL: asymmetric viability-cliff & capacity-margin model (CMA-ES)
  principia/           # train.py — Principia multi-track SL Bench & clinical holdout entrypoint
  arc_virtual_cell/    # model.py + train.py — State SE-600M + Stack Large (graph-free)
  cellgemma/           # model.py + train.py — CellGemma-E4B frontier virtual-cell reference (out-of-protocol)
  cilantro_sl/         # model.py + train.py — CILANTRO-SL: viability FiLM pretraining + conformal calibration
  elisl/               # model.py + train.py — ELISL: early-late LightGBM ensemble + conditional dependency
  esm4sl_struct/       # model.py + train.py — ESM4SL / Struct2SL: ESM-C/ESM-2 + SaProt + AlphaFold + attention
  kr4sl/               # model.py + train.py — KR4SL: heterogeneous SL-free biological KG GNN + GRUCell
  llm_evo_frontier/    # model.py + train.py — Qwen3-4B + Harrier + Evo 2 1B + GENERator (graph-free)
  mit4sl/              # model.py + train.py — MiT4SL: HGT + contextualized DeepGCN/GENConv + triplet InfoNCE
  musl/                # model.py + train.py — MuSL: 2D expression CNN + 35 stats + ESM-2 GraphSAGE + gating
  nsf4sl/              # model.py + train.py — NSF4SL: positive-only BYOL contrastive
  slxgo/               # model.py + train.py — SLxGO+: ontology semantics + TopologyApproxNet + cell transcriptomics
  synleaf/             # model.py + train.py — SynLeaF: PoE-VAE + inductive R-GCN + UMT/UME fusion
  tahoe_pie/           # model.py + train.py — Tahoe-x1 3B + Arc PIE Perceiver-IO
checkpoints/           # Clinical holdout evaluation JSON and local Principia checkpoints (`.pt` files gitignored)
results/               # Published SL Bench test scores and a separate val/ subdirectory
```
