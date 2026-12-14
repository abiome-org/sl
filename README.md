# sl

Models, evaluation benchmarks, and RL environments for mechanistic synthetic lethality (SL) prediction across unseen cross-species orthogroups, perturbation mechanisms, biological kingdoms, and human genetic ancestries.

The repository includes the following components.
- **Principia** ([src/principia/](src/principia/), [command-line interface](src/principia/cli.py)) — a looped continuous cell-state perturbation world model for compositional epistasis prediction (`XS`, `S`, and `M`).
- **Literature & control baselines** ([models/](models/)) — `13` reference model implementations (`15` scored model configurations) plus `5` shortcut and prior controls.
- **SLB** ([src/sl/](src/sl/)) — an orthogroup-disjoint, 3-class signed-epistasis (`gi_class ∈ {-1, 0, 1}`) benchmark with a single four-capability headline scalar (`SL-Score`) and five generalization tracks.
- **RL environments** ([src/sl/env.py](src/sl/env.py)) — `LatentEpistasisEnv` for polarity-aware verifiable-reward ranking RL and `ActiveDiscoveryEnv` for budgeted sequential discovery.

## Principia

Principia encodes genes and basal cell profiles, then applies a weight-tied stack of slot-attention blocks to the unperturbed cell, each single perturbation and their combination. It ranks pairs by the same core survival potential in all four states, `Φ(A) + Φ(B) − Φ(AB) − Φ(∅)`. A higher score predicts stronger synthetic lethality. Clinical scoring adds no output head.

- **Biology pretraining.** The full data inventory has 216 ingested sources and 109 input tables. Six objectives cover physical binding, molecular responses, viability, somatic co-inactivation, evolution and mutant phenotypes. The model uses split-0 supervision without SLB rewards. Held-out genes retain features for inference. Some frozen PPI and STRING descriptors were computed on whole graphs upstream, so full-data features are transductive.
- **Capacity.** Twelve 64-dimensional queries pool available modalities. The default `mz_set_liebig` cores have 7.95M, 25.32M and 68.16M parameters at XS, S and M. The corresponding full-data encoders have 3.83M, 4.04M and 4.32M. See the [architecture notes](figures/principia/docs/facts.md) for exact counts and the survival readout.
- **Supervised adaptation.** `contrast` trains the recurrent core and shared encoder maps on SLB training comparisons. Fitness coverage stratifies sampling only. Each gene enters the core separately, and the model learns interactions through recurrent dynamics. Compare with `--random-init both` on the same schedule to isolate the value of pretraining.

## Benchmark (SLB)

Genes across all seven species (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*, *M. musculus*) are clustered into unified cross-species orthogroups (`OrthoDB` + paralog + `DIAMOND` + inter-species ortholog connected components) and split `50 / 16 / 34` into `train / val / test` so neither gene's orthogroup in a test pair appears in training in *any* species (`2,546,149` train / `204,420` val / `1,207,785` test pairs; `15,687` test SL positives and `4,594` test positive-buffering `gi_class == -1` pairs).

### Headline Scalar (`SL-Score`, chance = `0.500`)

`SL-Score` is the mean of the finite capability scores. Main first averages each capability over supported headline species. Context is specific to human screens.

1. **Pathway** uses non-paralog four-cycle swaps. Each swap has four distinct endpoints. Different swaps can share genes. Additive gene effects cancel within a swap. Screens with fewer than 30 qualifying swaps use matched AUROC.
2. **Polarity (`Pol`):** Stratified `matched_2d_auroc` separating synthetic lethality (`gi_class == +1`) from positive buffering epistasis (`gi_class == -1`) on expressed gene pairs (`expr_min >= 1.0`), controlling for `(min_fit, expr_min)` in human and `(min_fit, max_fit)` in non-human species.
3. **Context (`Ctx`):** Multi-cell-line switching across identical human gene pairs assayed in `>= 4` contexts (`0.5 * sw_auroc + 0.5 * (0.5 + 0.5 * sw_rho)`).
4. **Paralog (`Para`)** uses matched AUROC on expressed paralog pairs. Each pair belongs to one orthogroup. A lethal pair and its matched neutral comparison can belong to different orthogroups. The score can reward differences between families.

### Generalization Tracks
- **Main (`main`) & Human (`human`):** Unified 3-species headline (`human`, `scer`, `spom`, equal weight) plus the human slice (`249,495` test pairs, `2,969` SL positives, `2,136` positive-buffering pairs).
- **Cross-Species (`xspecies`)** uses nonhuman training pairs (`2,009,528` rows before eligibility filtering) and evaluates human pairs in held-out orthogroups (`249,495` test rows). The split constrains SLB training labels. It allows human molecular data during pretraining and human target validation during model selection.
- **Cross-Mechanism (`xmech`):** Trained strictly on KO/deletion mechanisms (`2,442,408` pairs: `CRISPR-KO`, `CRISPR-Cas12a`, `SGA`, `E-MAP`), tested on held-out knockdown orthogroups (`53,511` pairs across `CRISPRi`, `RNAi` and `RNAi x mutant`).
- **Cross-Kingdom (`xkingdom`)** uses eukaryotic training pairs (`2,522,356` rows before eligibility filtering) and evaluates *B. subtilis* pairs in held-out orthogroups (`11,044` test rows).
- **Leave-One-Ancestry-Out (`loao`)** holds out one of `AFR`, `EAS` and `EUR` at a time on human double-CRISPR screens, including CRISPRi. The mapping uses Dutil et al. (2019) SNP-derived estimates, supplemented by genomic data and reported donor populations from Cellosaurus and ATCC. The ancestry table distinguishes reported proxies from measured proportions and retains the original source. Unknown and admixed contexts stay outside the three folds. The fold populations also differ in study and perturbation mechanism, so differences between folds cannot be attributed to ancestry alone.

SLB 1.1 derives buffering cutoffs from whole screens before splitting. Principia recomputes support within the eligible training track and drops disagreements without adding pairs or relabeling missing evidence as neutral. The original row inclusion rule can still depend on whole-screen statistics. Validation and test labels stay fixed.

Published orthogroups use the benchmark identifiers. Some identifiers are aliases for genes assigned to a different split. Principia merges explicit `alias_of` identities before constructing the corpus, keeps the most restrictive split across their assignments and excludes held-out identities from both pretraining and SLB rewards. It preserves the benchmark row IDs and scoring groups.

The standard bootstrap multiplies orthogroup multiplicities for each endpoint, including twice for two genes in one family. As a sensitivity analysis, `evaluate_df(..., distinct_groups=True)` counts each group once within a pair or a four-gene swap. In a matched AUROC comparison a group shared by the positive and negative pairs still contributes to both weights. Check the number of defined draws for each capability.

The separate `paralog_sensitivity` record restricts matched lethal and neutral pairs to the same orthogroup within each screen. It omits unmatched fallbacks and reports the remaining comparisons, orthogroups, screens and studies per species. Its AUROC uses the usual study weighting with the retained positive counts. It has no effect on SL-Score.

## Leaderboards

These tables use saved test results. For model selection, use `slb leaderboard --track main --split val` or replace `main` with another track. Validation entries live in `results/val/`. The Human leaderboard includes the human subset of each Main submission. A model trained only on human labels can also submit a separate Human entry.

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

### Cross-Kingdom (`xkingdom`: Eukaryotes → Prokaryote *B. subtilis*)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Axes | TextFM | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | `random` | control | n/a | **0.623** | 0.532 | 0.714 | n/a | n/a | 2/4 | no | 0.506 | 0.00x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.611** | 0.596 | 0.626 | n/a | n/a | 2/4 | yes | 0.654 | 10.87x |
| 3 | `bio_prior` | control | n/a | **0.593** | 0.562 | 0.625 | n/a | n/a | 2/4 | no | 0.600 | 2.42x |
| 4 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.573** | 0.604 | 0.542 | n/a | n/a | 2/4 | yes | 0.612 | 2.42x |
| 5 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.551** | 0.511 | 0.592 | n/a | n/a | 2/4 | yes | 0.567 | 1.21x |
| 6 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.549** | 0.519 | 0.580 | n/a | n/a | 2/4 | yes | 0.514 | 1.21x |
| 7 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.535** | 0.532 | 0.538 | n/a | n/a | 2/4 | no | 0.499 | 0.00x |
| 8 | `marginal_ridge` | control | n/a | **0.524** | 0.511 | 0.536 | n/a | n/a | 2/4 | no | 0.586 | 2.42x |
| 9 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.500** | 0.477 | 0.524 | n/a | n/a | 2/4 | no | 0.584 | 2.42x |
| 10 | `min_expr_pan` | control | n/a | **0.500** | 0.500 | 0.500 | n/a | n/a | 2/4 | no | 0.500 | 0.00x |
| 11 | `single_fitness_only` | control | n/a | **0.500** | 0.500 | 0.500 | n/a | n/a | 2/4 | no | 0.500 | 0.00x |
| 12 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.451** | 0.391 | 0.511 | n/a | n/a | 2/4 | yes | 0.599 | 3.62x |
| 13 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.450** | 0.451 | 0.449 | n/a | n/a | 2/4 | no | 0.391 | 0.00x |
| 14 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.434** | 0.485 | 0.383 | n/a | n/a | 2/4 | no | 0.407 | 0.00x |
| 15 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.428** | 0.434 | 0.422 | n/a | n/a | 2/4 | no | 0.532 | 2.42x |

### Leave-One-Ancestry-Out (`loao`, 3-fold orthogroup × ancestry-disjoint human transfer)

| # | Model | Family | Year | LOAO SL-Score | Pathway | Polarity | Paralog | Axes | TextFM | Raw AUROC | AFR / EAS / EUR |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| 1 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.698** | 0.632 | 0.758 | 0.692 | 4/4 | no | 0.686 | 0.760 / 0.735 / 0.599 |
| 2 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.686** | 0.631 | 0.686 | 0.775 | 4/4 | no | 0.749 | 0.805 / 0.651 / 0.602 |
| 3 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.658** | 0.530 | 0.660 | 0.680 | 4/4 | yes | 0.737 | 0.821 / 0.614 / 0.538 |
| 4 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.631** | 0.523 | 0.665 | 0.645 | 4/4 | yes | 0.702 | 0.710 / 0.591 / 0.594 |
| 5 | `cellgemma_e4b_zero_sl` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.622** | 0.595 | 0.612 | 0.596 | 4/4 | yes | 0.507 | 0.857 / 0.512 / 0.496 |
| 6 | `cellgemma_e4b_tokens` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.620** | 0.495 | 0.623 | 0.647 | 4/4 | yes | 0.662 | 0.723 / 0.576 / 0.562 |
| 7 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.612** | 0.453 | 0.568 | 0.695 | 4/4 | yes | 0.700 | 0.732 / 0.561 / 0.543 |
| 8 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.611** | 0.550 | 0.523 | 0.687 | 4/4 | no | 0.725 | 0.653 / 0.600 / 0.579 |
| 9 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.609** | 0.517 | 0.607 | 0.630 | 4/4 | no | 0.675 | 0.660 / 0.598 / 0.569 |
| 10 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.600** | 0.541 | 0.568 | 0.670 | 4/4 | no | 0.676 | 0.651 / 0.546 / 0.603 |
| 11 | `cellgemma_e4b_pert` | Frontier Virtual-Cell Text FM (Graph-Free) | 2026 | **0.597** | 0.600 | 0.637 | 0.557 | 4/4 | yes | 0.632 | 0.613 / 0.627 / 0.551 |
| 12 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.596** | 0.627 | 0.561 | 0.644 | 4/4 | no | 0.653 | 0.644 / 0.568 / 0.577 |
| 13 | `random` | control | n/a | **0.574** | 0.425 | 0.656 | 0.554 | 4/4 | no | 0.534 | 0.707 / 0.492 / 0.522 |
| 14 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.572** | 0.380 | 0.577 | 0.692 | 4/4 | yes | 0.684 | 0.647 / 0.471 / 0.597 |
| 15 | `bio_prior` | control | n/a | **0.568** | 0.387 | 0.600 | 0.650 | 4/4 | no | 0.644 | 0.648 / 0.496 / 0.561 |
| 16 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.561** | 0.506 | 0.534 | 0.613 | 4/4 | no | 0.634 | 0.512 / 0.617 / 0.554 |
| 17 | `single_fitness_only` | control | n/a | **0.550** | 0.502 | 0.581 | 0.558 | 4/4 | no | 0.680 | 0.587 / 0.556 / 0.506 |
| 18 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.543** | 0.559 | 0.564 | 0.563 | 4/4 | yes | 0.560 | 0.512 / 0.530 / 0.589 |
| 19 | `marginal_ridge` | control | n/a | **0.538** | 0.497 | 0.507 | 0.626 | 4/4 | no | 0.713 | 0.533 / 0.508 / 0.574 |
| 20 | `min_expr_pan` | control | n/a | **0.509** | 0.517 | 0.501 | 0.531 | 4/4 | no | 0.702 | 0.489 / 0.496 / 0.542 |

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

The data directory contains the SLB screens, feature tables and perturbation corpora. It is excluded from Git. Both CLIs use `SLB_DATA_DIR` to locate an external data root. Set it explicitly for a wheel install. For a fresh data root with the source files and legacy gene registry in place, run `slb build`, then `principia build-corpus`, then `principia build-full-sidecar`. The base and full stores live under `principia_v2_canonical/`. Checkpoints are bound to the corpus and sidecar manifests used during fitting. Changing the registry requires rebuilding both stores and retraining.

To stage additional human screens, install `openpyxl` and run `python -m sl.ingest_extra`. The builder reads both `screens/` and `screens_extra/`. Set `SLB_OUT_DIR="$SLB_DATA_DIR/slb_expanded"` for both `slb build --force` and subsequent reads to keep the rebuilt splits separate. Existing assignments always come from `$SLB_DATA_DIR/slb/families.parquet`.

```bash
pip install -e .
slb leaderboard --track main
slb leaderboard --track human --split val
slb env-check
ur submit -r cpu -- .venv/bin/python -m principia.cli verify-full-data
```

The shared reference runner also defaults to validation. For example, run `python models/slxgo.py --match-principia --tracks main,xspecies,loao --seeds 42,101 --save-preds-dir predictions` to fit on the same eligible rows as Principia and score the mean prediction across seeds. Each OOD validation track scores its target population. Validation fitting receives no calibration rows. For human-only models, `main` produces a human entry. Set `SLB_RESULTS_DIR` to keep a separate leaderboard, for example `$UR_ARTIFACTS/results` inside an experiment. CellGemma's zero-SL mode reports partial coverage separately and registers only complete populations.

For final scoring, CILANTRO-SL calibrates each seed against human validation rows with `label == 0`, including buffering interactions. It uses raw scores when the calibration pool has fewer than 50 rows or 20 negatives. Calibration can change ensemble rankings. With `--save-preds-dir`, calibrated runs also save the uncalibrated ensemble and its seed scores in `*_raw_preds.parquet`. The result records the aggregation and distinguishes the available calibration pool from rows used by each fold.

Run GPU training and evaluation through `ur` in an experiment workspace. This example keeps both checkpoints, the summary and validation predictions in the same run.

```bash
ur submit -r gpu -- bash -c '
  set -euo pipefail
  py=.venv/bin/python
  out="$UR_ARTIFACTS"
  "$py" -m principia.cli pretrain --size s --full-data --seed 42 --steps 6000 \
    --exp-id principia-s --log-dir "$out" --device cuda:0
  "$py" -m principia.cli contrast --checkpoint "$out/principia-s/pretrain.pt" \
    --exp-id main-s --track main --crossed-context \
    --output "$out/main-s/post.pt" --device cuda:0
  "$py" -m principia.cli eval-clinical --checkpoint "$out/main-s/post.pt" \
    --tracks main,human --split val --output "$out/main-s/clinical-val.json" \
    --save-preds-dir "$out/main-s/predictions" --device cuda:0
'
```

`slb eval` accepts a Parquet file with one finite `pred` per `row_id`. It defaults to validation. With `--name`, validation results go to `results/val/` and test results to `results/`. The human leaderboard includes the human slice of each main result and submissions with `--split human_val` or `--split human_test` that cover only those same human rows. `slb leaderboard` defaults to the published test results. Keep `--split test` sealed during development.

Add `--name` to `eval-clinical` or `eval-loao` to register a single model's scored tracks with SLB. A joint main and human evaluation produces one main entry that also appears on the human leaderboard. In an `ur` job the entries are mirrored under `$UR_ARTIFACTS/results/`, with validation in the `val/` subdirectory.

`slb compare --candidate candidate.parquet --reference reference.parquet --split human_val` reports candidate minus reference with 1,000 paired orthogroup bootstrap draws by default. Use `--split loao_target_val` with three paths after each flag in AFR, EAS, EUR order.

Use `contrast --random-init` (`both`, `core`, or `encoder`) to reset those components to their initial seeded weights before fine-tuning.

### Training and inference

- Source builds require Rust and Cargo on Linux. On first use in each process, Cargo checks the locked, offline build of `rust/principia_kernel` and recompiles changed sources. Linux wheels include the compiled library.
- The fused recurrent kernels use the current PyTorch stream. NVIDIA GPUs with compute capability 8.0+ require `libnvrtc.so.13`; the R9700 (`gfx1201`) requires `libhiprtc.so.7` and `libamdhip64.so.7`. The fused modality projection uses NVIDIA matrix instructions. Other devices fall back to PyTorch.
- Pretraining samples four to eight recurrent steps (full BPTT, `k_grad=8`) and uses the full slot bank. `contrast` defaults to four steps, all slots, and EMA weight averaging (`--ema-decay 0.985`) to produce a single model checkpoint. `eval-clinical` runs BF16 recurrent rollouts with FP32 potential readouts at the checkpoint's depth and slot count. `eval-zero-sl` sweeps depth on validation only.
- `--data-fraction` subsamples split-0 supervision after reserving 5% within each source.
- [MoriZwanzigCore](src/principia/cores.py) uses a fused Mori-Zwanzig recurrent core with an FP32 cell-conditioned signed quadratic survival potential and zero pair-specific classifier heads.
- Each slot attends to up to 128 high and 128 low split-zero expression landmarks. Dosage normalization uses the same reference genes at training and inference. Measured target genes receive dosage modulation; empty profiles contribute zero.
- `contrast --adapt-encoder` tunes pooling, dosage, cell attention, and context parameters at `--encoder-lr 5e-5` (freezing `species` on `xspecies`/`xkingdom` so unseen target species stay aligned). Use `--adapt-modalities` (optionally with `--modality-lr`) to include the modality tables, `--freeze-encoder` to tune only the core, and optional `--potential-lr` / `--context-lr` for separate learning rates. Regularization defaults to `--modality-dropout 0.35`, `--cross-clade-dropout 0.5`, `--op-dropout 0.15` (shared across singletons and doubles for exact pair-swap symmetry), and decoupled L2-SP (`--l2sp-weight 0.5`, disabled with `--random-init`).
- Contrast fine-tuning averages the ranking loss over all recurrent steps (`--no-trajectory-loss` uses the final step alone). `--crossed-context` compares two orthogroup-disjoint pairs in the same two measured cell lines to cancel additive cell and pair effects. `--balance-repeats` downweights comparisons that reuse rows within an optimizer step.
- Metrics in `$UR_METRICS` report `encoder_params`, `core_params`, `head_params`, `peak_vram_gb`, and split scores.

### Transfer protocols

The training track determines which SLB labels may be used. Ordinary `xspecies` training permits human data outside SL supervision. To exclude human-indexed genes, assay targets and basal profiles during local fitting, pretrain with `--exclude-species human --no-scfm` and use `--track xspecies` for supervised adaptation. Training pools the eligible nonhuman genes for local standardization, drops transforms fitted with human observations when they cannot be refitted, and excludes evolutionary trees with human branches. Human basal expression and copy number remain available at inference when training included nonhuman profiles.

The stored `xspecies_val`, `xmech_val`, `xkingdom_val` and `loao_no_*_val` splits measure the source populations. Principia's `--split val` selects the corresponding `*_target_val` rows from existing validation orthogroups (human, knockdown, *B. subtilis*, and the excluded ancestry).

For LOAO, adapt the same parent separately with `--track loao_afr`, `loao_eas` and `loao_eur`, then pass the three checkpoints to `eval-loao --afr`, `--eas` and `--eur`. Each model scores the ancestry left out of its SLB training. LOAO averages the three fold scores with shared orthogroup bootstrap draws.

## Layout

```text
src/sl/
  data.py              # Cross-species orthogroup-disjoint split builder (main/xspecies/xmech/xkingdom)
  ancestry.py          # Cell-line ancestry assignments and 3-fold LOAO splits & eval
  ancestry_ecla.csv.gz # Dutil et al. (2019) ECLA cell-line ADMIXTURE proportions
  eval.py              # 4-capability SL-Score (Pathway/Polarity/Context/Paralog), 4-cycle swap & bootstrap CIs
  features.py          # Multi-omics, embedding, and perturbation feature loaders
  corpus.py            # Multi-species perturbation, cell-state, evo-KO & pharmacology cache
  env.py               # Polarity-aware LatentEpistasisEnv and ActiveDiscoveryEnv
  cli.py               # `slb` command-line tool
src/principia/
  config.py            # PrincipiaConfig and XS / S / M presets
  blocklist.py         # Pure-biology source allowlist & split-0 orthogroup guards
  corpus.py            # PureBioStore loader, split-guarded builders & CPU samplers
  full.py              # Full-data 216-source / 109-modality sidecar builder
  kernel.py            # Rust sampling helpers & fused CUDA/HIP kernels
  encoder.py           # BioEncoder, context slots and intervention operators
  cell.py              # Basal profiles and gene-level dosage
  cores.py             # Looped Mori-Zwanzig core & epistasis operators
  objectives.py        # Multi-timescale pretraining objectives (seconds/hours/viab/somatic/evo/pheno)
  train.py             # Pretraining loop, WSD schedule & checkpoint I/O
  eval.py              # Single-model zero-SL & SLB evaluation
  contrast.py          # Within-assay contrast fine-tuning with EMA weight averaging
  cli.py               # `principia` command-line tool
models/
  _common.py           # Shared HumanCellContext multi-omics loader & multi-track harness
  synleaf.py           # SynLeaF: PoE-VAE + inductive RGCN + multi-omics
  tahoe_pie.py         # Tahoe-x1 3B + PIE Perceiver-IO
  kr4sl.py             # KR4SL: 5-relation KG GNN + 2-hop meta-paths
  slxgo.py             # SLxGO: GO semantic similarity + MedCPT + cell expression
  cilantro_sl.py       # CILANTRO-SL: Geneformer v2 + Perturb-seq + split-conformal (graph-free)
  arc_virtual_cell.py  # Arc Virtual Cell: State SE-600M + Stack Large (graph-free)
  cellgemma.py         # CellGemma-E4B frontier virtual-cell reference (graph-free, out-of-protocol)
  mit4sl.py            # MiT4SL: multi-omics triplet metric learning
  esm4sl_struct.py     # ESM4SL / Struct2SL: ESM-C 6B + SaProt 1B + AlphaFold + omics
  musl.py              # MuSL: CNN + MLP + ESM-2 GNN + omics
  elisl.py             # ELISL: early-late stacked forest ensemble + cell omics
  llm_evo_frontier.py  # Qwen3-4B + Harrier + Evo 2 1B + GENERator (graph-free)
  nsf4sl.py            # NSF4SL: positive-only BYOL contrastive
  controls.py          # random, single_fitness_only, min_expr_pan, marginal_ridge, bio_prior
results/               # Published test scores and a separate val/ subdirectory
```
