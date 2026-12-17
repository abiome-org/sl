# sl

Models, evaluation benchmarks, and RL environments for mechanistic synthetic lethality (SL) prediction across unseen cross-species orthogroups and perturbation mechanisms.

The repository includes the following components.
- **Principia** ([src/principia/](src/principia/), [models/principia/](models/principia/)) — bidirectional looped encoder with Distributional `J-FFN`, relational equality-biased attention (`same_gene`, `same_background`), monomodal EMA-JEPA + `SIGReg` pretraining, `Cycle OE` + cumulative-link post-training, and Deep Optimal Stopping (DOS).
- **Models & baselines** ([models/](models/)) — `CliffSL` (zero-shot physical capacity-cliff model), `13` supervised literature reference implementations (`15` scored configurations), plus `5` shortcut and prior controls.
- **SLB** ([src/sl/](src/sl/)) — an orthogroup-disjoint, 3-class signed-epistasis (`gi_class ∈ {-1, 0, 1}`) benchmark with a single four-capability headline scalar (`SL-Score`) and four headline tracks (`main`, `human`, `xspecies`, `xmech`).
- **RL environments** ([src/sl/env.py](src/sl/env.py)) — `LatentEpistasisEnv` for polarity-aware verifiable-reward ranking RL and `ActiveDiscoveryEnv` for budgeted sequential discovery.

## Benchmark (SLB)

Genes across all seven species (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*, *M. musculus*) are clustered into unified cross-species orthogroups (`OrthoDB` + paralog + `DIAMOND` + inter-species ortholog connected components) and split `50 / 16 / 34` into `train / val / test` so neither gene's orthogroup in a test pair appears in training in *any* species (`2,583,080` train / `210,090` val / `1,231,298` test pairs; `16,766` test SL positives and `5,024` test positive-buffering `gi_class == -1` pairs).

### Headline Scalar (`SL-Score`, chance = `0.500`)

`SL-Score` is the mean of the finite capability scores. Main first averages each capability over supported headline species. Context is specific to human screens.

1. **Pathway** uses non-paralog four-cycle swaps. Each swap has four distinct endpoints. Different swaps can share genes. Additive gene effects cancel within a swap. Screens with fewer than 30 qualifying swaps use matched AUROC.
2. **Polarity (`Pol`):** Stratified `matched_2d_auroc` separating synthetic lethality (`gi_class == +1`) from positive buffering epistasis (`gi_class == -1`) on expressed gene pairs (`expr_min >= 1.0`), controlling for `(min_fit, expr_min)` in human and `(min_fit, max_fit)` in non-human species.
3. **Context (`Ctx`):** Multi-cell-line switching across identical human gene pairs assayed in `>= 4` contexts (`0.5 * sw_auroc + 0.5 * (0.5 + 0.5 * sw_rho)`).
4. **Paralog (`Para`)** uses matched AUROC on expressed paralog pairs. Each pair belongs to one orthogroup. A lethal pair and its matched neutral comparison can belong to different orthogroups. The score can reward differences between families.

### Generalization Tracks
- **Main (`main`) & Human (`human`):** Unified 3-species headline (`human`, `scer`, `spom`, equal weight) plus the human slice (`273,008` test pairs, `4,048` SL positives, `2,566` positive-buffering pairs; `38,105` val pairs).
- **Cross-Species (`xspecies`):** Uses nonhuman training pairs (`2,009,528` rows) and evaluates human pairs in held-out orthogroups (`273,008` test rows; `38,105` val rows). The split constrains SLB training labels while allowing unlabeled human molecular data during pretraining and target validation during model selection.
- **Cross-Mechanism (`xmech`):** Trained strictly on KO/deletion mechanisms (`2,478,963` pairs: `CRISPR-KO`, `CRISPR-Cas12a`, `SGA`, `E-MAP`), tested on held-out knockdown orthogroups (`53,700` test pairs / `9,372` val pairs across `CRISPRi`, `RNAi`, and `RNAi x mutant`).

SLB 1.1 derives buffering cutoffs from whole screens before splitting; validation and test labels stay fixed. `orthogroup_kfold_splits` in `src/sl/data.py` provides orthogroup-disjoint K-fold CV over any training split for out-of-fold calibration and model selection.

The standard bootstrap multiplies orthogroup multiplicities for each endpoint, including twice for two genes in one family. As a sensitivity analysis, `evaluate_df(..., distinct_groups=True)` counts each group once within a pair or a four-gene swap. In a matched AUROC comparison a group shared by the positive and negative pairs still contributes to both weights. Check the number of defined draws for each capability.

The separate `paralog_sensitivity` record restricts matched lethal and neutral pairs to the same orthogroup within each screen. It omits unmatched fallbacks and reports the remaining comparisons, orthogroups, screens and studies per species. Its AUROC uses the usual study weighting with the retained positive counts. It has no effect on SL-Score.

## Leaderboards

These tables use saved test results (`results/`). For model selection, use `slb leaderboard --track main --split val` (or `human`, `xspecies`, `xmech`); validation entries live in `results/val/` (where `cliff_sl` is currently scored during development before final test evaluation). The Human leaderboard includes the human subset of each Main submission. A model trained only on human labels can also submit a separate Human entry.

### Main Benchmark (Unified 3-Species Headline)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.620** | 0.625 | 0.549 | 0.532 | 0.774 | 4/4 | no | 0.673 | 7.71x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.620** | 0.619 | 0.560 | 0.557 | 0.744 | 4/4 | yes | 0.666 | 8.24x |
| 3 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.611** | 0.605 | 0.535 | 0.510 | 0.793 | 4/4 | yes | 0.627 | 5.67x |
| 4 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.598** | 0.594 | 0.556 | 0.529 | 0.712 | 4/4 | no | 0.649 | 6.04x |
| 5 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.594** | 0.569 | 0.555 | 0.519 | 0.733 | 4/4 | no | 0.629 | 5.14x |
| 6 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.590** | 0.624 | 0.551 | 0.519 | 0.668 | 4/4 | yes | 0.640 | 6.76x |
| 7 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.581** | 0.600 | 0.546 | 0.500 | 0.678 | 4/4 | yes | 0.630 | 6.12x |
| 8 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.578** | 0.570 | 0.544 | 0.500 | 0.698 | 4/4 | no | 0.618 | 5.07x |
| 9 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.577** | 0.532 | 0.548 | 0.499 | 0.727 | 4/4 | no | 0.583 | 3.04x |
| 10 | `bio_prior` | control | n/a | **0.575** | 0.546 | 0.502 | 0.500 | 0.751 | 4/4 | no | 0.582 | 4.72x |
| 11 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.567** | 0.617 | 0.528 | 0.500 | 0.622 | 4/4 | yes | 0.581 | 2.55x |
| 12 | `marginal_ridge` | control | n/a | **0.540** | 0.539 | 0.482 | 0.500 | 0.638 | 4/4 | no | 0.683 | 5.70x |
| 13 | `cilantro_sl`* | Graph-Free Perturbation + Conformal | 2026 | **0.537** | 0.519 | 0.544 | 0.542 | 0.542 | 4/4 | no | 0.548 | 2.46x |
| 14 | `arc_virtual_cell`* | Virtual Cell FM (Graph-Free) | 2025-26 | **0.518** | 0.520 | 0.523 | 0.502 | 0.526 | 4/4 | no | 0.533 | 1.85x |
| 15 | `cellgemma_e4b_tokens`* | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.515** | 0.519 | 0.514 | 0.496 | 0.532 | 4/4 | yes | 0.539 | 1.41x |
| 16 | `cellgemma_e4b_pert`* | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.512** | 0.527 | 0.490 | 0.520 | 0.510 | 4/4 | yes | 0.525 | 1.60x |
| 17 | `min_expr_pan` | control | n/a | **0.511** | 0.520 | 0.501 | 0.500 | 0.521 | 4/4 | no | 0.552 | 2.06x |
| 18 | `random` | control | n/a | **0.498** | 0.499 | 0.478 | 0.522 | 0.493 | 4/4 | no | 0.500 | 0.86x |
| 19 | `single_fitness_only` | control | n/a | **0.495** | 0.517 | 0.471 | 0.500 | 0.492 | 4/4 | no | 0.642 | 3.03x |
| 20 | `cellgemma_e4b_zero_sl`* | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.477** | 0.532 | 0.508 | 0.374 | 0.494 | 4/4 | yes | 0.464 | 0.99x |

*\*`cilantro_sl`, `arc_virtual_cell`, and `cellgemma_e4b_*` are human-only graph-free models (`cellgemma_e4b_zero_sl` scores covered human subsets without non-human species).*

### Human Orthogroup-Disjoint Slice

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.621** | 0.639 | 0.571 | 0.532 | 0.742 | 4/4 | no | 0.695 | 6.04x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.608** | 0.605 | 0.568 | 0.557 | 0.702 | 4/4 | yes | 0.673 | 6.71x |
| 3 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.590** | 0.557 | 0.632 | 0.542 | 0.627 | 4/4 | no | 0.645 | 5.10x |
| 4 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.587** | 0.565 | 0.582 | 0.499 | 0.702 | 4/4 | no | 0.611 | 4.47x |
| 5 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.587** | 0.610 | 0.552 | 0.529 | 0.657 | 4/4 | no | 0.655 | 4.43x |
| 6 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.582** | 0.555 | 0.555 | 0.519 | 0.698 | 4/4 | no | 0.616 | 4.44x |
| 7 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.581** | 0.634 | 0.496 | 0.500 | 0.694 | 4/4 | yes | 0.613 | 3.47x |
| 8 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.567** | 0.607 | 0.554 | 0.519 | 0.591 | 4/4 | yes | 0.637 | 4.33x |
| 9 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.562** | 0.574 | 0.512 | 0.500 | 0.662 | 4/4 | yes | 0.597 | 3.60x |
| 10 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.561** | 0.543 | 0.526 | 0.510 | 0.664 | 4/4 | yes | 0.615 | 3.92x |
| 11 | `bio_prior` | control | n/a | **0.559** | 0.518 | 0.487 | 0.500 | 0.731 | 4/4 | no | 0.607 | 4.69x |
| 12 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.556** | 0.580 | 0.538 | 0.500 | 0.605 | 4/4 | no | 0.600 | 2.68x |
| 13 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.552** | 0.561 | 0.570 | 0.502 | 0.577 | 4/4 | no | 0.598 | 3.27x |
| 14 | `cellgemma_e4b_tokens` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.548** | 0.557 | 0.542 | 0.496 | 0.597 | 4/4 | yes | 0.618 | 1.94x |
| 15 | `min_expr_pan` | control | n/a | **0.532** | 0.561 | 0.504 | 0.500 | 0.564 | 4/4 | no | 0.657 | 3.91x |
| 16 | `cellgemma_e4b_pert` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.525** | 0.581 | 0.469 | 0.520 | 0.530 | 4/4 | yes | 0.576 | 2.53x |
| 17 | `marginal_ridge` | control | n/a | **0.515** | 0.540 | 0.436 | 0.500 | 0.584 | 4/4 | no | 0.662 | 5.51x |
| 18 | `single_fitness_only` | control | n/a | **0.499** | 0.531 | 0.454 | 0.500 | 0.511 | 4/4 | no | 0.623 | 2.23x |
| 19 | `random` | control | n/a | **0.496** | 0.480 | 0.446 | 0.522 | 0.535 | 4/4 | no | 0.497 | 0.36x |
| 20 | `cellgemma_e4b_zero_sl` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.477** | 0.532 | 0.508 | 0.374 | 0.494 | 4/4 | yes | 0.464 | 0.99x |

### Cross-Species Zero-Shot Human (`xspecies`, zero human SL pairs in training)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.591** | 0.611 | 0.518 | 0.500 | 0.735 | 4/4 | no | 0.630 | 5.01x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.585** | 0.611 | 0.559 | 0.500 | 0.669 | 4/4 | yes | 0.628 | 2.74x |
| 3 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.582** | 0.616 | 0.519 | 0.500 | 0.693 | 4/4 | yes | 0.606 | 3.66x |
| 4 | `bio_prior` | control | n/a | **0.559** | 0.518 | 0.487 | 0.500 | 0.731 | 4/4 | no | 0.607 | 4.69x |
| 5 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.549** | 0.564 | 0.471 | 0.500 | 0.662 | 4/4 | yes | 0.592 | 2.15x |
| 6 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.546** | 0.547 | 0.471 | 0.500 | 0.668 | 4/4 | no | 0.582 | 4.15x |
| 7 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.545** | 0.553 | 0.497 | 0.500 | 0.628 | 4/4 | no | 0.553 | 3.19x |
| 8 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.537** | 0.529 | 0.504 | 0.500 | 0.615 | 4/4 | yes | 0.597 | 3.30x |
| 9 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.535** | 0.512 | 0.532 | 0.500 | 0.598 | 4/4 | no | 0.563 | 1.64x |
| 10 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.534** | 0.525 | 0.497 | 0.500 | 0.616 | 4/4 | no | 0.576 | 1.27x |
| 11 | `min_expr_pan` | control | n/a | **0.532** | 0.561 | 0.504 | 0.500 | 0.564 | 4/4 | no | 0.657 | 3.91x |
| 12 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.526** | 0.564 | 0.490 | 0.500 | 0.551 | 4/4 | yes | 0.547 | 2.43x |
| 13 | `random` | control | n/a | **0.518** | 0.521 | 0.507 | 0.544 | 0.498 | 4/4 | no | 0.500 | 0.50x |
| 14 | `marginal_ridge` | control | n/a | **0.512** | 0.531 | 0.434 | 0.500 | 0.584 | 4/4 | no | 0.636 | 3.29x |
| 15 | `single_fitness_only` | control | n/a | **0.499** | 0.531 | 0.454 | 0.500 | 0.511 | 4/4 | no | 0.623 | 2.23x |

### Cross-Mechanism (`xmech`: KO/Deletion → Knockdown CRISPRi/RNAi)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.579** | 0.631 | 0.526 | n/a | n/a | 2/4 | no | 0.637 | 5.03x |
| 2 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.576** | 0.651 | 0.501 | n/a | n/a | 2/4 | yes | 0.627 | 3.27x |
| 3 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.560** | 0.588 | 0.532 | n/a | n/a | 2/4 | no | 0.630 | 6.19x |
| 4 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.557** | 0.530 | 0.583 | n/a | n/a | 2/4 | no | 0.542 | 0.90x |
| 5 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.548** | 0.603 | 0.492 | n/a | n/a | 2/4 | yes | 0.602 | 4.22x |
| 6 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.540** | 0.599 | 0.482 | n/a | n/a | 2/4 | yes | 0.578 | 3.21x |
| 7 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.531** | 0.605 | 0.457 | n/a | n/a | 2/4 | yes | 0.591 | 5.80x |
| 8 | `random` | control | n/a | **0.531** | 0.487 | 0.574 | n/a | n/a | 2/4 | no | 0.494 | 0.90x |
| 9 | `cellgemma_e4b_pert` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.529** | 0.567 | 0.492 | n/a | n/a | 2/4 | yes | 0.485 | 1.49x |
| 10 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.524** | 0.526 | 0.522 | n/a | n/a | 2/4 | no | 0.570 | 3.01x |
| 11 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.523** | 0.553 | 0.494 | n/a | n/a | 2/4 | no | 0.506 | 1.47x |
| 12 | `cellgemma_e4b_zero_sl` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.515** | 0.555 | 0.475 | n/a | n/a | 2/4 | yes | 0.468 | 1.53x |
| 13 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.507** | 0.549 | 0.464 | n/a | n/a | 2/4 | no | 0.549 | 3.15x |
| 14 | `min_expr_pan` | control | n/a | **0.493** | 0.567 | 0.420 | n/a | n/a | 2/4 | no | 0.513 | 0.95x |
| 15 | `cellgemma_e4b_tokens` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.483** | 0.481 | 0.486 | n/a | n/a | 2/4 | yes | 0.489 | 0.62x |
| 16 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.476** | 0.462 | 0.490 | n/a | n/a | 2/4 | yes | 0.543 | 2.53x |
| 17 | `single_fitness_only` | control | n/a | **0.473** | 0.543 | 0.404 | n/a | n/a | 2/4 | no | 0.554 | 2.00x |
| 18 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.458** | 0.497 | 0.420 | n/a | n/a | 2/4 | no | 0.537 | 0.36x |
| 19 | `bio_prior` | control | n/a | **0.450** | 0.559 | 0.341 | n/a | n/a | 2/4 | no | 0.565 | 5.10x |
| 20 | `marginal_ridge` | control | n/a | **0.429** | 0.499 | 0.358 | n/a | n/a | 2/4 | no | 0.521 | 0.92x |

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

The `data/` directory holds all raw biological sources (`features/`, `outcomes/`, `evo/`, `evoatlas/`, `omics_human/`, `screens/`, `screens_extra/`, `x0_human.npz`) and SLB benchmark splits (`data/slb/`). Set `SLB_DATA_DIR` to override the `data/` root if desired. Run `slb build` to build the benchmark splits.

To stage additional human screens, install `openpyxl` and run `python -m sl.ingest_extra`. The builder reads both `screens/` and `screens_extra/`. Existing assignments come from `$SLB_DATA_DIR/slb/families.parquet`.

```bash
pip install -e .
slb leaderboard --track main
slb leaderboard --track human --split val
slb env-check

# Score CliffSL (zero SL labels) or Principia v1 on validation tracks
python models/cliff_sl/train.py --split val --tracks main,xspecies,xmech --seeds 42,101
python models/principia/train.py --split val --tracks main,xspecies,xmech --seeds 42,101

# Run compact Principia architecture sweeps on --split val and print comparison table
python -m principia.sweep --name v1_jffn_k8 --tracks main,xspecies,xmech --d-model 384 --n-heads 6 --max-passes 8 --pretrain-steps 1000 --ft-steps 1000 --calibrate-dos
python -m principia.sweep --compare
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
  corpus.py            # 7-species monomodal corpus index & A<->B-symmetric cliff-stratified 281-token sampler
  model.py             # Bidirectional looped encoder (Prelude, 2-layer Core w/ RelAttn & J-FFN, Coda, DOS)
  losses.py            # EMA-JEPA NLL, Semigroup-JEPA, SIGReg, Cumulative-Link, Cycle OE, Polarity, Context-Switch
  pretrain.py          # Stage 1 monomodal EMA-JEPA + SIGReg trainer
  finetune.py          # Stage 2 SLB trainer, OOF backward-induction DOS calibration, batched inference
  sweep.py             # Compact --split val comparative architecture sweep harness & table printer
models/
  _common.py           # Full-data training utilities, epoch sampler, GPU device helper & multi-track harness
  controls.py          # random, single_fitness_only, min_expr_pan, marginal_ridge, bio_prior
  cliff_sl/            # model.py + train.py — CliffSL: zero-shot asymmetric viability-cliff & capacity-margin model
  principia/           # train.py — Principia v1 multi-track SLB entrypoint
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
results/               # Published test scores and a separate val/ subdirectory
```
