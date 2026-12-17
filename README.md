# sl

Models, evaluation benchmarks, and RL environments for synthetic lethality (SL) prediction in unseen gene families, cross-species transfer, and underrepresented human genetic ancestries.

This repository contains:
- Models [models/](models/) - Reference models
- Principia [WIP, NO RELEASED WEIGHTS] ([models/principia.py](models/principia.py)) — a continuous cell-state perturbation world model for compositional epistasis prediction.
- SL Bench ([src/sl/](src/sl/)) — a CV3 multi-species, cross-species, and leave-one-ancestry-out benchmark.
- RL environments [TO BE REPLACED !] ([src/sl/env.py](src/sl/env.py)) — `LatentEpistasisEnv` for verifiable-reward ranking RL and `ActiveDiscoveryEnv` for budgeted sequential discovery.

## Principia

Principia is our line of world models designed to address the sparsity of combinatorial SL screens, especially in human cells and non-European backgrounds, whereas single-gene perturbation, evolutionary, and functional genomics data are abundant. Principia pretrains a cell-state conditioned perturbation world model with zero SL labels and strict exclusion of all CV3 test gene families on:
- `41` transcriptional and proteomic perturbation corpora (`106,000` training trajectories, `1.88B` readout entries) and `3` double-KO transcriptional epistasis corpora;
- `24` sign-aligned viability datasets (`125.4M` measurements), `8` monotherapy pharmacology screens (`1.25M` training responses), and `7` compositional synergy corpora (`352.8k` training pairs);
- `34` evolutionary and somatic tumor double-knockout selection cohorts (`7.04M` training pairs across `5,245` OrthoDB Eukaryota genomes, Y1000+ yeasts, fungi, TCGA PanCan, PCAWG WGS, and MSK-IMPACT);
- `923` multi-species mutant phenotype ontology terms (`SGD`, `PomBase`, `WormBase`).

Genes are encoded without IDs from lossless full-resolution foundation models, sequence, structure, shared-Eukaryota evolutionary profiles, literature, and network features, modulated by per-cell-line dosage and somatic status. A cell is represented as `M = 16–48` continuous latent slots conditioned on basal cell state (`1,185` DepMap cell lines: expression, copy number, and damaging mutations) and updated over `K = 4–6` weight-tied equilibration steps with latent JEPA (natural somatic lesions, commutativity, idempotence) and displacement VICReg regularization. To score a pair `(A, B)`, Principia rolls out `A`, `B`, and `A + B`, extracts symmetric dynamical curvature (`||Z_AB - Z_A - Z_B + Z_0||`), viability energy, synergy, evolutionary double-KO depletion, and epistasis-attention slot pooling alongside lossless biological priors, fine-tunes with two-stage LP-FT (`L2-SP` layerwise decay + regularized species-FiLM head on CV3/LOAO; frozen world model + species-agnostic ResDCN head + pure-neural zero-SL biophysics anchor on cross-species), and finishes with screen-level verifiable GRPO in `LatentEpistasisEnv`.

| Size | Params | Slots (`M`) | Width (`d`) | Layers (`L`) | Steps (`K`) | Pretrain Readouts |
|---|---:|---:|---:|---:|---:|---:|
| `principia_xs` | 1.68M | 16 | 128 | 1 | 4 | 271.0B |
| `principia_s` | 8.85M | 32 | 320 | 2 | 6 | 168.3B |
| `principia_m` | 47.0M | 48 | 640 | 4 | 4 | 70.9B |

### Principia Base Capabilities (`split == 2` held-out genes/pairs, zero SL labels)

Evaluated directly from the pretrained world model (`--eval-base`) on strictly held-out test gene families without task-specific fine-tuning or SL supervision:

| Benchmark (zero SL labels) | Metric | `principia_xs` | `principia_s` | `principia_m` |
|---|---|---:|---:|---:|
| Cross-species ortholog retrieval (*S. cer.* → *S. pombe*, zero ortholog labels) | Op AUROC (Top-10) | 0.943 (87.4%) | 0.969 (93.3%) | **0.982 (97.8%)** |
| Cross-species ortholog retrieval (Human → *S. pombe* / *S. cer.*, zero labels) | Op AUROC | 0.852 / 0.854 | 0.909 / 0.874 | **0.937 / 0.891** |
| Protein complex co-membership (Human / *S. cer.*, zero complex labels) | Op AUROC | 0.739 / 0.783 | **0.783 / 0.824** | 0.765 / 0.823 |
| Unseen-gene essentiality (DepMap 26Q1 / *S. pombe* phenomics) | AUROC / ρ | 0.958 / 0.472 | **0.958** / 0.500 | 0.958 / **0.524** |
| Unseen-target monotherapy pharmacology (GDSC2 / GDSC1 / PRISM) | Spearman ρ | 0.400 / 0.237 / 0.115 | **0.480** / 0.291 / 0.128 | 0.435 / **0.304 / 0.159** |
| Unseen-gene perturbation (*S. pombe* proteome / LINCS CRISPR) | Cosine | **0.463** / 0.108 | 0.451 / **0.152** | 0.289 / 0.121 |
| Unseen-gene mutant phenotypes (*S. cer.* / *S. pombe* / *C. elegans*) | Macro AUROC | 0.764 / 0.777 / 0.848 | **0.785** / 0.787 / 0.854 | 0.784 / **0.789 / 0.858** |
| Unseen-pair evolutionary double-KO depletion (Fungi / Metazoa / MSK-IMPACT del2) | AUROC | 0.900 / 0.883 / 0.532 | **0.933** / 0.909 / 0.509 | 0.920 / **0.910 / 0.550** |
| Conditional cancer dependency selectivity (120 unseen genes × 256 cell lines) | Frac ρ > 0 | 66.7% | 62.5% | **69.2%** |
| Zero-SL prediction (pure-neural Human / bridged Human) | AUROC | 0.661 / 0.687 | **0.671 / 0.693** | 0.650 / 0.677 |

```bash
python models/principia.py --build-cache-only
python models/principia.py --size m --pretrain-minutes 90 --eval-base --sl-steps 800 --seeds 3 --tracks cv3,xspecies,loao
```

## SLB

SLB is a benchmark for synthetic lethality prediction, designed to test model performance in non-ideal conditions. Genes are grouped into homology families and split `55 / 20 / 25` into `train / val / test`, so neither gene's family in a test pair appears in training (strict CV3 / double-cold). Across six species (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*), that gives `3,000,513` train, `381,546` val, and `633,747` test pairs (`78` scored test screens with `>= 5` positives and `>= 20` negatives).

Tracks:
- **Strict CV3:** headline metrics averaged equally across the three multi-screen species (`human`, `scer`, `spom`).
- **Human CV3:** the `68` scored human test screens (`1,589` positives).
- **Cross-Species Zero-Shot:** `3,206,865` non-human training pairs evaluated on `123,681` held-out human pairs (`68` scored screens, zero human SL labels in training).
- **Leave-One-Ancestry-Out (LOAO):** 3-fold CV3 × ancestry-disjoint human transfer using SNP-inferred cell-line ancestries (Dutil et al., 2019; `70 / 76` human contexts mapped: `52 EUR`, `14 EAS`, `4 AFR`, `0 SAS/AMR`). Each fold holds out one ancestry for testing on unseen gene families and trains strictly on the remaining two:
  - **Hold out `AFR` (`EUR + EAS → AFR`):** `88` train screens (`2,864` pos) → `4` `AFR` test screens (`RKO`, `NCI-H23`, `HeLa`).
  - **Hold out `EAS` (`EUR + AFR → EAS`):** `78` train screens (`2,580` pos) → `11` `EAS` test screens.
  - **Hold out `EUR` (`EAS + AFR → EUR`):** `20` train screens (`500` pos) → `50` `EUR` test screens.

Metrics are computed per screen and weighted by $\sqrt{\text{positives}}$ within each species (LOAO macro-averages equally across test ancestry groups):
- **AUROC:** hit ranking (`0.50` is chance; on human screens, cross-study wet-lab reproducibility of the same gene pair is `0.736`).
- **Matched-Fit:** AUROC stratified within `(min_fit, max_fit)` single-gene fitness bins, separating interaction signal from single-gene essentiality (`single_fitness_only` scores `0.631` raw CV3 AUROC vs. `0.548` Matched-Fit).
- **Non-Paralog:** AUROC on pairs from different homology families.
- **Lift@1%** and **Spearman ρ:** top-`1%` enrichment and rank correlation with `-epistasis`.

## Scores

### Strict CV3 (3-species headline)

| # | Model | Family | Year | CV3 AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ | Human / Scer / Spom |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `principia_m` | Principia World Model | 2026 | **0.728** | **0.676** | **0.703** | **10.81x** | 0.058 | **0.726** / **0.797** / **0.661** |
| 2 | `principia_xs` | Principia World Model | 2026 | **0.720** | 0.666 | 0.695 | 9.77x | **0.060** | 0.722 / 0.785 / 0.654 |
| 3 | `principia_s` | Principia World Model | 2026 | **0.712** | 0.674 | 0.694 | 9.81x | 0.051 | 0.704 / 0.783 / 0.651 |
| 4 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.692** | 0.642 | 0.671 | 7.77x | 0.053 | 0.719 / 0.732 / 0.624 |
| 5 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.658** | 0.623 | 0.637 | 5.80x | 0.047 | 0.695 / 0.693 / 0.586 |
| 6 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.653** | 0.618 | 0.640 | 7.59x | 0.057 | 0.701 / 0.680 / 0.577 |
| 7 | `slxgo` | GO Semantic + BioText | 2026 | **0.652** | 0.613 | 0.637 | 7.81x | 0.044 | 0.657 / 0.707 / 0.593 |
| 8 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.646** | 0.608 | 0.630 | 6.08x | 0.048 | 0.657 / 0.712 / 0.570 |
| 9 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.641** | 0.600 | 0.613 | 4.32x | 0.027 | 0.650 / 0.700 / 0.574 |
| 10 | `single_fitness_only` | control | — | **0.631** | 0.548 | 0.633 | 3.25x | 0.032 | 0.606 / 0.739 / 0.547 |
| 11 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.629** | 0.611 | 0.619 | 5.23x | 0.041 | 0.636 / 0.662 / 0.589 |
| 12 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.622** | 0.602 | 0.610 | 6.23x | 0.039 | 0.625 / 0.656 / 0.585 |
| 13 | `llm_evo_frontier` | LLM + DNA Genomic FM | 2026 | **0.622** | 0.606 | 0.615 | 5.67x | 0.031 | 0.652 / 0.643 / 0.570 |
| 14 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.593** | 0.601 | 0.559 | 5.76x | 0.037 | 0.593 / 0.609 / 0.577 |
| 15 | `bio_prior` | control | — | **0.582** | 0.583 | 0.535 | 4.42x | 0.033 | 0.655 / 0.578 / 0.514 |
| 16 | `cilantro_sl`* | Perturbation + Conformal FM | 2026 | **0.561** | 0.557 | 0.554 | 2.23x | 0.029 | 0.684 / 0.500 / 0.500 |
| 17 | `arc_virtual_cell`* | Virtual Cell FM (State+Stack) | 2026 | **0.556** | 0.551 | 0.543 | 1.79x | 0.027 | 0.668 / 0.500 / 0.500 |
| 18 | `random` | control | — | **0.501** | 0.501 | 0.498 | 0.86x | -0.002 | 0.491 / 0.496 / 0.515 |

*\*`cilantro_sl` and `arc_virtual_cell` are human-only models; non-human species default to `0.500` in the 3-species average.*

### Human CV3 (68 screens, 1,589 positives)

| # | Model | Family | Year | Human AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `principia_m` | Principia World Model | 2026 | **0.726** | 0.696 | 0.654 | **9.51x** | 0.131 |
| 2 | `principia_xs` | Principia World Model | 2026 | **0.722** | 0.685 | 0.648 | 7.56x | 0.139 |
| 3 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.719** | 0.683 | 0.658 | 6.66x | 0.130 |
| 4 | `principia_s` | Principia World Model | 2026 | **0.704** | **0.701** | 0.654 | 9.01x | 0.113 |
| 5 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.701** | 0.694 | **0.663** | 6.67x | **0.147** |
| 6 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.695** | 0.670 | 0.636 | 6.05x | 0.114 |
| 7 | `cilantro_sl` | Perturbation + Conformal FM | 2026 | **0.684** | 0.672 | 0.661 | 4.72x | 0.087 |
| 8 | `arc_virtual_cell` | Virtual Cell FM (State+Stack) | 2026 | **0.668** | 0.654 | 0.628 | 3.38x | 0.082 |
| 9 | `slxgo` | GO Semantic + BioText | 2026 | **0.657** | 0.621 | 0.611 | 7.18x | 0.097 |
| 10 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.657** | 0.661 | 0.612 | 5.11x | 0.111 |
| 11 | `bio_prior` | control | — | **0.655** | 0.649 | 0.520 | 4.06x | 0.102 |
| 12 | `llm_evo_frontier` | LLM + DNA Genomic FM | 2026 | **0.652** | 0.634 | 0.635 | 5.99x | 0.064 |
| 13 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.650** | 0.641 | 0.567 | 5.58x | 0.070 |
| 14 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.636** | 0.644 | 0.608 | 3.88x | 0.091 |
| 15 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.625** | 0.624 | 0.584 | 6.45x | 0.087 |
| 16 | `single_fitness_only` | control | — | **0.606** | 0.539 | 0.610 | 2.94x | 0.065 |
| 17 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.593** | 0.597 | 0.498 | 3.80x | 0.095 |
| 18 | `random` | control | — | **0.491** | 0.494 | 0.482 | 0.72x | 0.002 |

### Cross-Species Zero-Shot Human (no human SL pairs in training)

| # | Model | Family | Year | Zero-Shot AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `principia_xs` | Principia World Model | 2026 | **0.692** | 0.660 | 0.572 | 6.10x | 0.121 |
| 2 | `principia_m` | Principia World Model | 2026 | **0.685** | 0.676 | 0.608 | 6.08x | 0.124 |
| 3 | `principia_s` | Principia World Model | 2026 | **0.685** | 0.690 | 0.584 | **6.42x** | 0.113 |
| 4 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.675** | 0.654 | **0.629** | 2.91x | 0.093 |
| 5 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.668** | 0.645 | 0.592 | 4.13x | **0.130** |
| 6 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.667** | 0.664 | 0.500 | 3.75x | 0.114 |
| 7 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.666** | **0.692** | 0.546 | 6.34x | 0.128 |
| 8 | `bio_prior` | control | — | **0.655** | 0.649 | 0.520 | 4.06x | 0.102 |
| 9 | `slxgo` | GO Semantic + BioText | 2026 | **0.648** | 0.621 | 0.583 | 5.92x | 0.067 |
| 10 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.636** | 0.640 | 0.491 | 4.16x | 0.078 |
| 11 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.619** | 0.606 | 0.477 | 2.31x | 0.079 |
| 12 | `llm_evo_frontier` | LLM + DNA Genomic FM | 2026 | **0.614** | 0.565 | 0.572 | 2.38x | 0.063 |
| 13 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.612** | 0.610 | 0.498 | 2.83x | 0.078 |
| 14 | `single_fitness_only` | control | — | **0.606** | 0.539 | 0.610 | 2.94x | 0.065 |
| 15 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.605** | 0.638 | 0.507 | 3.73x | 0.083 |
| 16 | `random` | control | — | **0.490** | 0.500 | 0.483 | 0.59x | 0.007 |

### Leave-One-Ancestry-Out (3-fold CV3 × ancestry-disjoint human transfer)

| # | Model | Family | Year | LOAO Macro | Matched-Fit | Lift@1% | Spearman ρ | AFR / EAS / EUR |
|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `principia_m` | Principia World Model | 2026 | **0.737** | **0.762** | **13.92x** | **0.141** | **0.795** / 0.713 / 0.702 |
| 2 | `principia_xs` | Principia World Model | 2026 | **0.730** | 0.742 | 10.55x | 0.134 | 0.760 / 0.728 / **0.703** |
| 3 | `principia_s` | Principia World Model | 2026 | **0.722** | 0.729 | 12.12x | 0.126 | 0.770 / 0.696 / 0.701 |
| 4 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.718** | 0.735 | 6.95x | 0.118 | 0.789 / 0.710 / 0.655 |
| 5 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.700** | 0.705 | 6.84x | 0.107 | 0.773 / 0.658 / 0.669 |
| 6 | `x0_basal_expr` | control (0 SL labels) | — | **0.696** | 0.684 | 2.87x | 0.130 | 0.765 / 0.688 / 0.635 |
| 7 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.687** | 0.666 | 7.83x | 0.068 | 0.740 / 0.714 / 0.608 |
| 8 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.680** | 0.665 | 7.77x | 0.085 | 0.685 / **0.729** / 0.627 |
| 9 | `bio_prior` | control | — | **0.675** | 0.667 | 2.80x | 0.103 | 0.700 / 0.668 / 0.657 |
| 10 | `single_fitness_only` | control | — | **0.617** | 0.521 | 3.33x | 0.056 | 0.642 / 0.623 / 0.586 |
| 11 | `random` | control | — | **0.495** | 0.517 | 3.10x | -0.016 | 0.503 / 0.494 / 0.488 |

## RL environments

[src/sl/env.py](src/sl/env.py) exposes two gym-style environments over split-isolated screens: `LatentEpistasisEnv` (batched ranking episodes rewarded by `AUROC + NDCG@10 + Spearman`, used for GRPO in `models/principia.py`) and `ActiveDiscoveryEnv` (budgeted sequential `probe` / `assay` discovery).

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
slb leaderboard --track cv3       # also: human, xspecies, loao
slb env-check && pytest -q
```

## Layout

```text
src/sl/
  data.py              # CV3 homology-disjoint and cross-species split builder
  ancestry.py          # SNP-inferred cell-line ancestry and 3-fold LOAO splits & eval
  ancestry_ecla.csv.gz # Dutil et al. (2019) ECLA cell-line ADMIXTURE proportions
  eval.py              # Screen-weighted metrics, Matched-Fit AUROC, bootstrap CIs
  features.py          # Multi-omics, embedding, and perturbation feature loaders
  corpus.py            # Leak-free multi-species perturbation, cell-state & pharmacology cache
  env.py               # LatentEpistasisEnv and ActiveDiscoveryEnv
  cli.py               # `slb` command-line tool
models/
  principia.py         # Principia perturbation world model (XS / S / M)
  loao_baselines.py    # 3-fold LOAO controls and literature baselines
  synleaf.py           # SynLeaF: PoE-VAE + inductive RGCN
  tahoe_pie.py         # Tahoe-x1 3B + PIE Perceiver-IO
  kr4sl.py             # KR4SL: 5-relation KG GNN + 2-hop meta-paths
  slxgo.py             # SLxGO: GO semantic similarity + MedCPT
  cilantro_sl.py       # CILANTRO-SL: Geneformer v2 + Perturb-seq + split-conformal
  arc_virtual_cell.py  # Arc Virtual Cell: State SE-600M + Stack Large
  mit4sl.py            # MiT4SL: multi-omics triplet metric learning
  esm4sl_struct.py     # ESM4SL / Struct2SL: ESM-C 6B + SaProt 1B + AlphaFold
  musl.py              # MuSL: CNN + MLP + ESM-2 GNN
  elisl.py             # ELISL: early-late stacked forest ensemble
  llm_evo_frontier.py  # Qwen3-4B + Harrier + Evo 2 1B + GENERator
  nsf4sl.py            # NSF4SL: positive-only BYOL contrastive
  controls.py          # random, single_fitness_only, bio_prior
results/               # Evaluation JSONs
tests/test_slb1.py     # Split disjointness, scorer, LOAO, and RL environment tests
```
