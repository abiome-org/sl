# sl

Models, evaluation benchmarks, and RL environments for mechanistic synthetic lethality (SL) prediction across unseen cross-species orthogroups, perturbation mechanisms, biological kingdoms, and human genetic ancestries.

This repository contains:
- **Principia** ([src/principia/](src/principia/), CLI entrypoint [models/principia.py](models/principia.py)) — a continuous cell-state perturbation world model for compositional epistasis prediction (`XS`, `S`, and `M`).
- **Literature & control baselines** ([models/](models/)) — `12` paper-faithful reference implementations plus `5` shortcut and prior controls.
- **SLB** ([src/sl/](src/sl/)) — an orthogroup-disjoint, 3-class signed-epistasis (`gi_class ∈ {-1, 0, 1}`) benchmark with a single four-capability headline scalar (`SL-Score`) and five generalization tracks.
- **RL environments** ([src/sl/env.py](src/sl/env.py)) — `LatentEpistasisEnv` for polarity-aware verifiable-reward ranking RL and `ActiveDiscoveryEnv` for budgeted sequential discovery.

## Principia

Principia is a pure-biology, zero-SL-leakage recurrent cell-state world model (`src/principia/`, CLI `python -m principia.cli` / `principia`). Every modality table, target, edge endpoint, and fitted transform is restricted to split-0 orthogroups with zero SL/GI screens and zero text/LLM embeddings.

- **Pure-biology corpus (`--full-data`):** 109 modalities across 216 verified leak-free biological sources (expression atlases, split-0 IDF annotation vocabularies, genomic FMs, physical interactome embeddings, localization, abundance, phylogenetic profiles) and 6 supervision primitives (`seconds` pair relations, `hours` single/double perturbations, `viability` essentiality and monotherapy pharmacology, `somatic` co-inactivation, `evolutionary` Dollo co-loss, and `phenotype` mutant ontologies).
- **Experiments via `ur`:** All training and evaluation runs are branched and scheduled on the RTX 3090 through `ur` (`ur fork`, `ur submit -r gpu`, `ur log`, `ur trace`).

```bash
python -m principia.cli verify-full-data --report verify.json
python -m principia.cli pretrain --size xs --core-type mz_koopman_jepa --pathway-tile-sampling --full-data --device cuda:0
python -m principia.cli eval-zero-sl <checkpoint.pt> --split val --track main --device cuda:0
```

## Benchmark (SLB)

Genes across all seven species (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*, *M. musculus*) are clustered into unified cross-species orthogroups (`OrthoDB` + paralog + `DIAMOND` + inter-species ortholog connected components) and split `50 / 16 / 34` into `train / val / test` so neither gene's orthogroup in a test pair appears in training in *any* species (`2,568,133` train / `206,313` val / `1,218,266` test pairs; `15,687` test SL positives and `15,283` test positive-buffering `gi_class == -1` pairs).

### Headline Scalar (`SL-Score`, chance = `0.500`)

Models are ranked by a single scalar `SL-Score`, the equal-weight mean of four mechanistic capabilities:
1. **Pathway (`Path`):** Non-paralog 4-cycle swap accuracy (`quad_acc`, bit-exact `0.500` invariance to any additive single-gene marginal score `f(A) + f(B)` whenever `>= 30` disjoint 4-cycles exist, otherwise fitness/expression-matched AUROC).
2. **Polarity (`Pol`):** Stratified `matched_2d_auroc` separating synthetic lethality (`gi_class == +1`) from positive buffering epistasis (`gi_class == -1`) on expressed gene pairs (`expr_min >= 1.0`), controlling for `(min_fit, expr_min)` in human and `(min_fit, max_fit)` in non-human species.
3. **Context (`Ctx`):** Multi-cell-line switching across identical human gene pairs assayed in `>= 4` contexts (`0.5 * sw_auroc + 0.5 * (0.5 + 0.5 * sw_rho)`).
4. **Paralog (`Para`):** Stratified `matched_2d_auroc` on expressed paralog pairs (`is_paralog == True`), controlling for single-gene fitness and expression.

### Generalization Tracks
- **Main (`main`) & Human (`human`):** Unified 3-species headline (`human`, `scer`, `spom`, equal weight) plus the human slice (`256,577` test pairs, `2,969` SL positives).
- **Cross-Species (`xspecies`):** Trained strictly on non-human orthogroups (`2,016,761` pairs), tested zero-shot on held-out human orthogroups (`256,577` pairs).
- **Cross-Mechanism (`xmech`):** Trained strictly on KO/deletion mechanisms (`2,461,692` pairs: `CRISPR-KO`, `CRISPR-Cas12a`, `SGA`, `E-MAP`), tested on held-out knockdown orthogroups (`54,469` pairs: `CRISPRi`, `RNAi`).
- **Cross-Kingdom (`xkingdom`):** Trained strictly on eukaryotic orthogroups (`2,544,195` pairs), tested zero-shot on prokaryote *B. subtilis* (`11,061` pairs).
- **Leave-One-Ancestry-Out (`loao`):** 3-fold orthogroup-disjoint × ancestry-disjoint human transfer (`AFR`, `EAS`, `EUR`) using SNP-inferred cell-line ancestries (Dutil et al., 2019), combining CRISPR and selective GDSC combination screens.

## Leaderboards

### Main Benchmark (Unified 3-Species Headline)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.634** | 0.634 | 0.576 | 0.532 | 0.794 | 0.668 | 7.70x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.625** | 0.623 | 0.586 | **0.563** | 0.729 | 0.660 | 8.20x |
| 3 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.606** | 0.620 | 0.568 | 0.530 | 0.706 | 0.638 | 6.56x |
| 4 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.601** | 0.578 | 0.591 | 0.526 | 0.710 | 0.638 | 6.50x |
| 5 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.597** | 0.588 | 0.563 | 0.530 | 0.707 | 0.618 | 4.80x |
| 6 | `bio_prior` | control | — | **0.594** | 0.546 | 0.534 | 0.500 | 0.796 | 0.582 | 4.72x |
| 7 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.585** | 0.566 | 0.531 | 0.545 | 0.697 | 0.628 | 6.83x |
| 8 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.582** | 0.550 | 0.540 | 0.529 | 0.711 | 0.572 | 3.28x |
| 9 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.576** | 0.596 | 0.545 | 0.500 | 0.664 | 0.560 | 2.72x |
| 10 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.576** | 0.569 | 0.546 | 0.500 | 0.688 | 0.599 | 5.15x |
| 11 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.547** | 0.561 | 0.556 | 0.500 | 0.570 | 0.605 | 5.43x |
| 12 | `marginal_ridge` | control | — | **0.540** | 0.540 | 0.526 | 0.500 | 0.593 | 0.683 | 5.70x |
| 13 | `cilantro_sl`* | Graph-Free Perturbation + Conformal | 2026 | **0.539** | 0.523 | 0.534 | 0.516 | 0.580 | 0.550 | 2.37x |
| 14 | `arc_virtual_cell`* | Virtual Cell FM (Graph-Free) | 2025-26 | **0.525** | 0.523 | 0.537 | 0.496 | 0.543 | 0.539 | 2.04x |
| 15 | `min_expr_pan` | control | — | **0.512** | 0.520 | 0.496 | 0.500 | 0.532 | 0.552 | 2.06x |
| 16 | `random` | control | — | **0.494** | 0.506 | 0.485 | 0.492 | 0.492 | 0.500 | 0.92x |
| 17 | `single_fitness_only` | control | — | **0.491** | 0.517 | 0.480 | 0.500 | 0.466 | 0.642 | 3.03x |

*\*`cilantro_sl` and `arc_virtual_cell` are human-only graph-free models; non-human species default to `0.500` in the 3-species average.*

### Human Orthogroup-Disjoint Slice

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.630** | 0.649 | 0.579 | 0.532 | 0.760 | 0.692 | 6.80x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.620** | 0.615 | 0.581 | **0.563** | 0.720 | 0.671 | 7.31x |
| 3 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.601** | 0.572 | 0.604 | 0.526 | 0.703 | 0.656 | 5.74x |
| 4 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.594** | 0.623 | 0.578 | 0.530 | 0.644 | 0.647 | 3.78x |
| 5 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.588** | 0.570 | 0.603 | 0.516 | 0.661 | 0.649 | 4.82x |
| 6 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.580** | 0.541 | 0.580 | 0.529 | 0.672 | 0.603 | 4.31x |
| 7 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.578** | 0.549 | 0.561 | 0.530 | 0.673 | 0.636 | 2.66x |
| 8 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.572** | 0.604 | 0.558 | 0.500 | 0.627 | 0.585 | 4.48x |
| 9 | `bio_prior` | control | — | **0.569** | 0.518 | 0.527 | 0.500 | 0.731 | 0.607 | 4.69x |
| 10 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.565** | 0.568 | **0.610** | 0.496 | 0.587 | 0.617 | 3.84x |
| 11 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.561** | 0.585 | 0.532 | 0.500 | 0.628 | 0.600 | 3.20x |
| 12 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.561** | 0.535 | 0.505 | 0.545 | 0.660 | 0.633 | 5.61x |
| 13 | `marginal_ridge` | control | — | **0.530** | 0.542 | 0.495 | 0.500 | 0.584 | 0.662 | 5.51x |
| 14 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.529** | 0.520 | 0.527 | 0.500 | 0.568 | 0.580 | 2.42x |
| 15 | `min_expr_pan` | control | — | **0.529** | 0.561 | 0.489 | 0.500 | 0.564 | 0.657 | 3.91x |
| 16 | `single_fitness_only` | control | — | **0.498** | 0.531 | 0.450 | 0.500 | 0.511 | 0.623 | 2.23x |
| 17 | `random` | control | — | **0.478** | 0.498 | 0.448 | 0.492 | 0.472 | 0.495 | 0.54x |

### Cross-Species Zero-Shot Human (`xspecies`, zero human SL pairs in training)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Context | Paralog | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.612** | **0.640** | 0.570 | 0.500 | 0.738 | 0.626 | 4.48x |
| 2 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.590** | 0.580 | 0.547 | 0.500 | 0.732 | 0.624 | 5.65x |
| 3 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.582** | 0.617 | 0.531 | 0.500 | 0.679 | 0.603 | 3.46x |
| 4 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.574** | 0.584 | 0.545 | 0.500 | 0.668 | 0.630 | 4.15x |
| 5 | `bio_prior` | control | — | **0.569** | 0.518 | 0.527 | 0.500 | 0.731 | 0.607 | 4.69x |
| 6 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.564** | 0.550 | 0.539 | 0.500 | 0.665 | 0.575 | 3.74x |
| 7 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.560** | 0.576 | 0.522 | 0.500 | 0.643 | 0.595 | 2.87x |
| 8 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.529** | 0.452 | 0.524 | 0.500 | 0.641 | 0.547 | 1.36x |
| 9 | `min_expr_pan` | control | — | **0.529** | 0.561 | 0.489 | 0.500 | 0.564 | 0.657 | 3.91x |
| 10 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.527** | 0.546 | 0.492 | 0.500 | 0.570 | 0.561 | 0.98x |
| 11 | `marginal_ridge` | control | — | **0.522** | 0.539 | 0.468 | 0.500 | 0.582 | 0.636 | 3.27x |
| 12 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.516** | 0.515 | 0.484 | 0.500 | 0.566 | 0.576 | 1.47x |
| 13 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.516** | 0.501 | 0.492 | 0.500 | 0.572 | 0.529 | 3.38x |
| 14 | `single_fitness_only` | control | — | **0.498** | 0.531 | 0.450 | 0.500 | 0.511 | 0.623 | 2.23x |
| 15 | `random` | control | — | **0.474** | 0.477 | 0.484 | 0.499 | 0.437 | 0.482 | 0.92x |

### Cross-Mechanism (`xmech`: KO/Deletion → Knockdown CRISPRi/RNAi)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.591** | 0.674 | 0.509 | **0.645** | **5.93x** |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.580** | 0.639 | 0.521 | 0.603 | 1.95x |
| 3 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.575** | 0.606 | 0.543 | 0.553 | 0.92x |
| 4 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.563** | 0.592 | 0.535 | 0.638 | 5.47x |
| 5 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.558** | 0.588 | 0.529 | 0.556 | 1.56x |
| 6 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.551** | 0.612 | 0.489 | 0.559 | 3.29x |
| 7 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.550** | 0.633 | 0.466 | 0.590 | 4.48x |
| 8 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.531** | 0.466 | **0.596** | 0.517 | 0.64x |
| 9 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.523** | 0.534 | 0.511 | 0.562 | 2.84x |
| 10 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.502** | 0.433 | 0.571 | 0.549 | 0.00x |
| 11 | `random` | control | — | **0.500** | 0.488 | 0.512 | 0.496 | 1.17x |
| 12 | `bio_prior` | control | — | **0.497** | 0.559 | 0.435 | 0.565 | 5.10x |
| 13 | `min_expr_pan` | control | — | **0.491** | 0.567 | 0.416 | 0.513 | 0.95x |
| 14 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.483** | 0.488 | 0.479 | 0.547 | 1.96x |
| 15 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.475** | 0.496 | 0.453 | 0.523 | 1.05x |
| 16 | `single_fitness_only` | control | — | **0.471** | 0.543 | 0.398 | 0.554 | 2.00x |
| 17 | `marginal_ridge` | control | — | **0.438** | 0.500 | 0.377 | 0.521 | 0.92x |

### Cross-Kingdom (`xkingdom`: Eukaryotes → Prokaryote *B. subtilis*)

| # | Model | Family | Year | SL-Score | Pathway | Polarity | Raw AUROC | Lift@1% |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `bio_prior` | control | — | **0.620** | 0.562 | **0.678** | 0.600 | 2.42x |
| 2 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.600** | 0.626 | 0.575 | **0.671** | **9.66x** |
| 3 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.569** | 0.562 | 0.576 | 0.510 | 3.62x |
| 4 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.552** | 0.574 | 0.529 | 0.538 | 1.21x |
| 5 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.545** | 0.485 | 0.604 | 0.559 | 0.00x |
| 6 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.531** | **0.630** | 0.432 | 0.391 | 1.21x |
| 7 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.531** | 0.511 | 0.551 | 0.589 | 6.04x |
| 8 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.529** | 0.498 | 0.560 | 0.535 | 1.21x |
| 9 | `random` | control | — | **0.518** | 0.498 | 0.539 | 0.542 | 2.42x |
| 10 | `marginal_ridge` | control | — | **0.503** | 0.511 | 0.495 | 0.586 | 2.42x |
| 11 | `min_expr_pan` | control | — | **0.500** | 0.500 | 0.500 | 0.500 | 0.00x |
| 12 | `single_fitness_only` | control | — | **0.500** | 0.500 | 0.500 | 0.500 | 0.00x |
| 13 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.434** | 0.315 | 0.552 | 0.502 | 1.21x |
| 14 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.430** | 0.506 | 0.353 | 0.416 | 0.00x |
| 15 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.421** | 0.409 | 0.434 | 0.565 | 2.42x |

### Leave-One-Ancestry-Out (`loao`, 3-fold orthogroup × ancestry-disjoint human transfer)

| # | Model | Family | Year | LOAO SL-Score | Pathway | Polarity | Paralog | Raw AUROC | AFR / EAS / EUR |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `elisl` | Early-Late Tree Ensemble | 2024 | **0.622** | 0.512 | 0.714 | 0.745 | 0.720 | 0.658 / 0.608 / 0.599 |
| 2 | `esm4sl_struct` | PLM + 3D Structure + Omics | 2025 | **0.610** | 0.549 | 0.673 | 0.700 | 0.677 | 0.659 / 0.595 / 0.577 |
| 3 | `llm_evo_frontier` | LLM + Genomic DNA FM (Graph-Free) | 2026 | **0.595** | 0.549 | 0.601 | 0.729 | 0.676 | 0.632 / 0.554 / 0.598 |
| 4 | `cilantro_sl` | Graph-Free Perturbation + Conformal | 2026 | **0.583** | 0.556 | 0.622 | 0.656 | 0.650 | 0.496 / **0.669** / 0.585 |
| 5 | `marginal_ridge` | control | — | **0.578** | 0.566 | 0.619 | 0.626 | 0.701 | 0.655 / 0.504 / 0.574 |
| 6 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2025-26 | **0.575** | 0.473 | 0.656 | 0.697 | 0.697 | 0.600 / 0.549 / 0.575 |
| 7 | `arc_virtual_cell` | Virtual Cell FM (Graph-Free) | 2025-26 | **0.573** | 0.583 | 0.561 | 0.606 | 0.662 | 0.514 / 0.624 / 0.581 |
| 8 | `slxgo` | GO Semantic + BioText + Expr | 2026 | **0.569** | 0.447 | 0.644 | 0.678 | 0.690 | 0.591 / 0.565 / 0.549 |
| 9 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.568** | 0.527 | 0.599 | 0.686 | 0.717 | 0.555 / 0.558 / 0.591 |
| 10 | `nsf4sl` | Positive-Only Contrastive (BYOL) | 2022 | **0.565** | 0.578 | 0.590 | 0.591 | 0.593 | 0.589 / 0.521 / 0.585 |
| 11 | `bio_prior` | control | — | **0.564** | 0.499 | 0.606 | 0.650 | 0.641 | 0.629 / 0.493 / 0.569 |
| 12 | `kr4sl` | Heterogeneous KG Reasoning | 2023 | **0.561** | **0.617** | 0.530 | 0.597 | 0.639 | 0.525 / 0.571 / 0.587 |
| 13 | `synleaf` | PoE-VAE + RGCN + Omics | 2026 | **0.553** | 0.452 | 0.539 | 0.711 | 0.672 | 0.531 / 0.564 / 0.565 |
| 14 | `single_fitness_only` | control | — | **0.547** | 0.555 | 0.574 | 0.558 | 0.678 | 0.606 / 0.522 / 0.514 |
| 15 | `musl` | Tri-Branch CNN+MLP+GNN | 2025 | **0.546** | 0.560 | 0.525 | 0.632 | 0.667 | 0.456 / 0.622 / 0.561 |
| 16 | `min_expr_pan` | control | — | **0.535** | 0.568 | 0.541 | 0.531 | 0.695 | 0.591 / 0.475 / 0.539 |
| 17 | `random` | control | — | **0.471** | 0.509 | 0.455 | 0.427 | 0.492 | 0.392 / 0.497 / 0.522 |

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

Raw screens, features, and perturbation corpora live under `data/` (not committed to git; override via `SLB_DATA_DIR`).

```bash
pip install -e .
slb build
slb eval preds.parquet --split test --boot 100 --name my_model --family my_family --year 2026
slb leaderboard --track main       # also: human, xspecies, xmech, xkingdom, loao
slb env-check && pytest -q
```

## Layout

```text
src/sl/
  data.py              # Cross-species orthogroup-disjoint split builder (main/xspecies/xmech/xkingdom)
  ancestry.py          # SNP-inferred cell-line ancestry and 3-fold LOAO splits & eval
  ancestry_ecla.csv.gz # Dutil et al. (2019) ECLA cell-line ADMIXTURE proportions
  eval.py              # 4-capability SL-Score (Pathway/Polarity/Context/Paralog), 4-cycle swap & bootstrap CIs
  features.py          # Multi-omics, embedding, and perturbation feature loaders
  corpus.py            # Leak-free multi-species perturbation, cell-state, evo-KO & pharmacology cache
  env.py               # Polarity-aware LatentEpistasisEnv and ActiveDiscoveryEnv
  cli.py               # `slb` command-line tool
src/principia/
  config.py            # PrincipiaV2Config, CONFIGS (XS / S / M), core types & experiment switches
  blocklist.py         # Pure-biology source allowlist & split-0 orthogroup guards
  corpus.py            # PureBioStore loader, split-guarded builders & CPU samplers
  full.py              # Full-data 216-source / 109-modality sidecar builder
  inventory.py         # 100% on-disk corpus accounting table
  verify.py            # Leak, inventory, data-sanity & CPU round-trip verification
  encoder.py           # StrictBioEncoder & SIGReg
  cores.py             # Recurrent latent-dynamics cores & epistasis operators
  objectives.py        # Multi-timescale world-model objectives (seconds/hours/viab/somatic/evo/pheno)
  train.py             # Pretraining loop, WSD schedule, checkpointing & evidence metadata
  eval.py              # Cached zero-SL evaluation against SLB
  rl.py                # Tier 2 post-training tilts
  cli.py               # `principia` command-line tool
models/
  _common.py           # Shared HumanCellContext multi-omics loader & multi-track harness
  principia.py         # Thin CLI entrypoint forwarding to `principia.cli:main`
  synleaf.py           # SynLeaF: PoE-VAE + inductive RGCN + multi-omics
  tahoe_pie.py         # Tahoe-x1 3B + PIE Perceiver-IO
  kr4sl.py             # KR4SL: 5-relation KG GNN + 2-hop meta-paths
  slxgo.py             # SLxGO: GO semantic similarity + MedCPT + cell expression
  cilantro_sl.py       # CILANTRO-SL: Geneformer v2 + Perturb-seq + split-conformal (graph-free)
  arc_virtual_cell.py  # Arc Virtual Cell: State SE-600M + Stack Large (graph-free)
  cellgemma.py        # CellGemma-E4B frontier virtual-cell reference (graph-free, out-of-protocol)
  mit4sl.py            # MiT4SL: multi-omics triplet metric learning
  esm4sl_struct.py     # ESM4SL / Struct2SL: ESM-C 6B + SaProt 1B + AlphaFold + omics
  musl.py              # MuSL: CNN + MLP + ESM-2 GNN + omics
  elisl.py             # ELISL: early-late stacked forest ensemble + cell omics
  llm_evo_frontier.py  # Qwen3-4B + Harrier + Evo 2 1B + GENERator (graph-free)
  nsf4sl.py            # NSF4SL: positive-only BYOL contrastive
  controls.py          # random, single_fitness_only, min_expr_pan, marginal_ridge, bio_prior
results/               # Evaluation JSONs across all tracks
tests/test_slb1.py     # Orthogroup disjointness, 4-capability scorer, LOAO & RL environment tests
```
