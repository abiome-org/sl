# SLB 1

A benchmark, reinforcement learning suite, and model collection for predicting synthetic lethality (SL) between unseen gene pairs.

Most SL benchmarks leak gene identity or homology across train and test splits. SLB 1 splits strictly by homology family (CV3 / double-cold), so neither gene's family in a test pair appears anywhere in training. It also tracks matched-fitness and non-paralog subsets so single-gene essentiality and paralog lookup cannot inflate scores.

## Benchmark setup

- **Strict CV3 split (55 / 20 / 25 by homology family):** 3,000,513 train, 381,546 val, and 633,747 test pairs across 78 screens in six species (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*). Headline CV3 metrics average across the three multi-screen species (`human`, `scer`, `spom`).
- **Cross-species zero-shot track:** 3,206,865 non-human SL pairs evaluated on 123,681 held-out human pairs across 68 screens, with zero human SL labels in training.
- **Metrics:** per-screen $\sqrt{\text{pos}}$-weighted AUROC (with family-cluster bootstrap 95% CIs), Matched-Fitness AUROC (stratified within `(min_fit, max_fit)` quantile bins), Non-Paralog AUROC, Lift@1%, and Spearman $\rho$ against `-epistasis`.

## Leaderboards

### Strict CV3 (3-species headline)

| # | Model | Family | Year | CV3 AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ | Human / Scer / Spom |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.692** | 0.642 | **0.671** | 7.77x | 0.053 | **0.719** / 0.732 / **0.624** |
| 2 | `principia_xs` | Principia World Model | 2026 | **0.687** | 0.641 | 0.653 | **7.84x** | 0.053 | 0.702 / **0.756** / 0.604 |
| 3 | `principia_s` | Principia World Model | 2026 | **0.682** | 0.637 | 0.640 | 7.39x | 0.053 | 0.715 / 0.747 / 0.583 |
| 4 | `principia_m` | Principia World Model | 2026 | **0.681** | **0.643** | 0.649 | 7.08x | 0.052 | 0.707 / 0.754 / 0.582 |
| 5 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.658** | 0.623 | 0.637 | 5.80x | 0.047 | 0.695 / 0.693 / 0.586 |
| 6 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.653** | 0.618 | 0.640 | 7.59x | **0.057** | 0.701 / 0.680 / 0.577 |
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
| 1 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.719** | 0.683 | 0.658 | 6.66x | 0.130 |
| 2 | `principia_s` | Principia World Model | 2026 | **0.715** | 0.697 | 0.594 | 7.12x | 0.133 |
| 3 | `principia_m` | Principia World Model | 2026 | **0.707** | **0.706** | 0.614 | **8.14x** | 0.118 |
| 4 | `principia_xs` | Principia World Model | 2026 | **0.702** | 0.682 | 0.601 | 6.67x | 0.121 |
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

### Cross-species zero-shot human (no human SL pairs in training)

| # | Model | Family | Year | Zero-Shot AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman ρ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.675** | 0.654 | **0.629** | 2.91x | 0.093 |
| 2 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.668** | 0.645 | 0.592 | 4.13x | **0.130** |
| 3 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.667** | 0.664 | 0.500 | 3.75x | 0.114 |
| 4 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.666** | **0.692** | 0.546 | 6.34x | 0.128 |
| 5 | `principia_xs` | Principia World Model | 2026 | **0.666** | 0.683 | 0.602 | **7.69x** | 0.096 |
| 6 | `principia_s` | Principia World Model | 2026 | **0.655** | 0.660 | 0.590 | 5.93x | 0.090 |
| 7 | `bio_prior` | control | — | **0.655** | 0.649 | 0.520 | 4.06x | 0.102 |
| 8 | `slxgo` | GO Semantic + BioText | 2026 | **0.648** | 0.621 | 0.583 | 5.92x | 0.067 |
| 9 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.636** | 0.640 | 0.491 | 4.16x | 0.078 |
| 10 | `principia_m` | Principia World Model | 2026 | **0.635** | 0.647 | 0.552 | 4.13x | 0.081 |
| 11 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.619** | 0.606 | 0.477 | 2.31x | 0.079 |
| 12 | `llm_evo_frontier` | LLM + DNA Genomic FM | 2026 | **0.614** | 0.565 | 0.572 | 2.38x | 0.063 |
| 13 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.612** | 0.610 | 0.498 | 2.83x | 0.078 |
| 14 | `single_fitness_only` | control | — | **0.606** | 0.539 | 0.610 | 2.94x | 0.065 |
| 15 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.605** | 0.638 | 0.507 | 3.73x | 0.083 |
| 16 | `random` | control | — | **0.490** | 0.500 | 0.483 | 0.59x | 0.007 |

A few takeaways from the baselines:
- `single_fitness_only` reaches `0.631` raw CV3 AUROC (`0.739` in yeast) without modeling interactions at all, and drops to `0.548` under Matched-Fitness — which is why Matched-Fitness matters here.
- Graph-free human models (`cilantro_sl` at `0.684`, `arc_virtual_cell` at `0.668`) are competitive with KG-based models (`synleaf` `0.719`, `kr4sl` `0.701`), and `cilantro_sl` holds empirical conformal FPR below nominal $\alpha$ (`0.034` at $\alpha = 0.05$).
- Positive-only training (`nsf4sl`) avoids collapse (`0.593` CV3), though training with fitness-matched negatives adds roughly 10 AUROC points.

## Principia

[models/principia.py](models/principia.py) is our multi-species perturbation world model (`XS`: 1.1M, `S`: 7.0M, `M`: 42.1M parameters). Instead of tokenizing genes into sequences, it represents a cell as a small set of continuous latent slots updated through weight-tied equilibration blocks (FiLM conditioning, differential attention, triangular mixing, and SwiGLU).

It pretrains on 29 transcriptional and proteomic perturbation corpora (98,541 training trajectories, 1.22B readout entries — excluding all CV3 test gene families) plus 8 viability datasets, decoding full gene panels per step via a factorized bilinear readout head. For SL prediction, it composes single- and double-knockout rollouts (`Z_A`, `Z_B`, `Z_AB`) through a coordinate-free rotation-invariant geometry head (plus a compact low-rank latent residual on multi-species CV3), fine-tunes with L2-SP anchoring, and finishes with verifiable-reward GRPO post-training in `LatentEpistasisEnv`.

```bash
# Build the leak-free perturbation cache once, then train and evaluate
python models/principia.py --build-cache-only
python models/principia.py --size s --pretrain-minutes 40 --sl-steps 1000 --seeds 2
```

## Quickstart

```bash
pip install -e .

# Build CV3 and cross-species splits from data/
slb build

# Evaluate a predictions parquet (columns: row_id, pred)
slb eval preds.parquet --split test --boot 100 --name my_model --family my_family --year 2026

# Print leaderboards
slb leaderboard --track cv3
slb leaderboard --track human
slb leaderboard --track xspecies

# Verify environments and test suite
slb env-check
pytest -q
```

## RL environments

Two gym-style environments live in [src/sl/env.py](src/sl/env.py): `LatentEpistasisEnv` (batch ranking episodes with `AUROC + NDCG@10 + Spearman` reward) and `ActiveDiscoveryEnv` (budgeted sequential perturbation probing and SL assaying).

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

## Layout

```text
src/sl/
  data.py        # CV3 family-disjoint and cross-species split builder
  eval.py        # Screen-weighted metrics and bootstrap CIs
  features.py    # Multi-omics, embedding, and perturbation feature loaders
  corpus.py      # Leak-free multi-species perturbation and viability cache
  env.py         # LatentEpistasisEnv and ActiveDiscoveryEnv
  cli.py         # `slb` command-line tool
models/
  principia.py         # Principia perturbation world model (XS / S / M)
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
results/               # Evaluation JSONs across all tracks
tests/test_slb1.py     # Split disjointness, scorer, and RL environment tests
```
