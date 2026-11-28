# SLB 1 — Strict CV3 Synthetic Lethality Benchmark, RL Environments & Frontier Models

**SLB 1** is a lean, zero-bureaucracy benchmark, reinforcement learning suite, and frontier model collection for **strict double-cold (CV3) synthetic lethality (SL) prediction**: predicting genetic interactions between gene pairs `(A, B)` where **neither gene A's nor gene B's homology family was ever seen during training**.

- **Strict CV3 Splits (55 / 20 / 25 by homology family)**: `3,000,513` train, `381,546` val, and `633,747` test pairs across **78 test screens** (`human`, *S. cerevisiae*, *S. pombe*, *B. subtilis*, *C. elegans*, *D. melanogaster*).
- **Cross-Species Zero-Shot Track**: `3,206,865` non-human SL pairs $\rightarrow$ `123,681` held-out human CV3 test pairs across **68 human screens** (zero human SL labels ever seen).
- **Anti-Shortcut Metrics**: Per-screen `sqrt(pos)`-weighted **AUROC** (with family-cluster bootstrap CIs), **Matched-Fitness AUROC** (adaptive `12/8/6/4` quantile bins over `(min_fit, max_fit)` to defeat single-gene essentiality shortcuts), **Non-Paralog AUROC** (pathway buffering only), **Lift@1%**, and **Spearman $\rho$** against continuous `-epistasis`.
- **Two Native RL Environments**:
  - `LatentEpistasisEnv` (~1,600 episodes/s, 6,755 CV3 training pools): verifiable episode reward (`AUROC + NDCG@10 + Spearman`) for latent reasoning & GRPO policy optimization.
  - `ActiveDiscoveryEnv`: budget-constrained multi-step sequential perturbation probing `("probe", j)` and combinatorial SL assaying `("assay", j)`.

---

## SLB 1 Leaderboards

### Track 1 — Strict CV3 (3-Species Headline: Human / *S. cerevisiae* / *S. pombe*)

| # | Model | Family | Year | CV3 AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman $\rho$ | Human / Scer / Spom |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `perturb_jepa` | Perturbation-JEPA (ours) | 2026 | **0.704** | **0.653** | **0.684** | **8.42x** | 0.052 | 0.705 / **0.761** / **0.645** |
| 2 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.692** | 0.642 | 0.671 | 7.77x | 0.053 | **0.719** / 0.732 / 0.624 |
| 3 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.658** | 0.623 | 0.637 | 5.80x | 0.047 | 0.695 / 0.693 / 0.586 |
| 4 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.653** | 0.618 | 0.640 | 7.59x | **0.057** | 0.701 / 0.680 / 0.577 |
| 5 | `slxgo` | GO Semantic + BioText | 2026 | **0.652** | 0.613 | 0.637 | 7.81x | 0.044 | 0.657 / 0.707 / 0.593 |
| 6 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.646** | 0.608 | 0.630 | 6.08x | 0.048 | 0.657 / 0.712 / 0.570 |
| 7 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.641** | 0.600 | 0.613 | 4.32x | 0.027 | 0.650 / 0.700 / 0.574 |
| 8 | `single_fitness_only` | control | — | **0.631** | 0.548 | 0.633 | 3.25x | 0.032 | 0.606 / 0.739 / 0.547 |
| 9 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.629** | 0.611 | 0.619 | 5.23x | 0.041 | 0.636 / 0.662 / 0.589 |
| 10 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.622** | 0.602 | 0.610 | 6.23x | 0.039 | 0.625 / 0.656 / 0.585 |
| 11 | `llm_evo_frontier` | LLM + DNA Genomic FM | 2026 | **0.622** | 0.606 | 0.615 | 5.67x | 0.031 | 0.652 / 0.643 / 0.570 |
| 12 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.593** | 0.601 | 0.559 | 5.76x | 0.037 | 0.593 / 0.609 / 0.577 |
| 13 | `perturb_jepa_zeroshot` | Perturbation-JEPA (0 SL labels) | 2026 | **0.586** | 0.609 | 0.549 | 2.91x | 0.039 | 0.656 / 0.581 / 0.521 |
| 14 | `bio_prior` | control | — | **0.582** | 0.583 | 0.535 | 4.42x | 0.033 | 0.655 / 0.578 / 0.514 |
| 15 | `cilantro_sl`* | Perturbation + Conformal FM | 2026 | **0.561** | 0.557 | 0.554 | 2.23x | 0.029 | 0.684 / 0.500 / 0.500 |
| 16 | `arc_virtual_cell`* | Virtual Cell FM (State+Stack) | 2026 | **0.556** | 0.551 | 0.543 | 1.79x | 0.027 | 0.668 / 0.500 / 0.500 |
| 17 | `random` | control | — | **0.501** | 0.501 | 0.498 | 0.86x | -0.002 | 0.491 / 0.496 / 0.515 |

*\*`cilantro_sl` and `arc_virtual_cell` are human-only graph-free foundation models; non-human species are scored neutral `0.500` in the 3-species headline. See the Human Strict-CV3 table below for direct human comparisons.*

---

### Track 1 — Human Strict-CV3 (68 Screens, 1,589 Positives)

| # | Model | Family | Year | Human AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman $\rho$ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.719** | 0.683 | 0.658 | 6.66x | 0.130 |
| 2 | `perturb_jepa` | Perturbation-JEPA (ours) | 2026 | **0.705** | 0.693 | 0.649 | **7.92x** | 0.116 |
| 3 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.701** | **0.694** | **0.663** | 6.67x | **0.147** |
| 4 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.695** | 0.670 | 0.636 | 6.05x | 0.114 |
| 5 | `cilantro_sl` | Perturbation + Conformal FM (graph-free) | 2026 | **0.684** | 0.672 | 0.661 | 4.72x | 0.087 |
| 6 | `arc_virtual_cell` | Virtual Cell FM: State+Stack (graph-free) | 2026 | **0.668** | 0.654 | 0.628 | 3.38x | 0.082 |
| 7 | `slxgo` | GO Semantic + BioText (graph-free) | 2026 | **0.657** | 0.621 | 0.611 | 7.18x | 0.097 |
| 8 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.657** | 0.661 | 0.612 | 5.11x | 0.111 |
| 9 | `perturb_jepa_zeroshot` | Perturbation-JEPA (0 SL labels) | 2026 | **0.656** | 0.650 | 0.551 | 2.53x | 0.092 |
| 10 | `bio_prior` | control | — | **0.655** | 0.649 | 0.520 | 4.06x | 0.102 |
| 11 | `llm_evo_frontier` | LLM + DNA Genomic FM (graph-free) | 2026 | **0.652** | 0.634 | 0.635 | 5.99x | 0.064 |
| 12 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.650** | 0.641 | 0.567 | 5.58x | 0.070 |
| 13 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.636** | 0.644 | 0.608 | 3.88x | 0.091 |
| 14 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.625** | 0.624 | 0.584 | 6.45x | 0.087 |
| 15 | `single_fitness_only` | control | — | **0.606** | 0.539 | 0.610 | 2.94x | 0.065 |
| 16 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.593** | 0.597 | 0.498 | 3.80x | 0.095 |
| 17 | `random` | control | — | **0.491** | 0.494 | 0.482 | 0.72x | 0.002 |

---

### Track 2 — Cross-Species Zero-Shot Human (Zero Human SL Pairs Seen)

| # | Model | Family | Year | Zero-Shot Human AUROC | Matched-Fit | Non-Paralog | Lift@1% | Spearman $\rho$ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `synleaf` | PoE-VAE + RGCN | 2026 | **0.675** | 0.654 | **0.629** | 2.91x | 0.093 |
| 2 | `perturb_jepa` | Perturbation-JEPA (ours) | 2026 | **0.670** | 0.638 | 0.558 | 3.72x | 0.097 |
| 3 | `musl` | Tri-Branch CNN+GNN+MLP | 2026 | **0.668** | 0.645 | 0.592 | 4.13x | **0.130** |
| 4 | `tahoe_pie` | Perturbation FM + Perceiver-IO | 2026 | **0.667** | 0.664 | 0.500 | 3.75x | 0.114 |
| 5 | `kr4sl` | Heterogeneous KG Reasoning | 2024 | **0.666** | **0.692** | 0.546 | **6.34x** | 0.128 |
| 6 | `perturb_jepa_zeroshot` | Perturbation-JEPA (0 SL labels) | 2026 | **0.656** | 0.650 | 0.551 | 2.53x | 0.092 |
| 7 | `bio_prior` | control | — | **0.655** | 0.649 | 0.520 | 4.06x | 0.102 |
| 8 | `slxgo` | GO Semantic + BioText | 2026 | **0.648** | 0.621 | 0.583 | 5.92x | 0.067 |
| 9 | `elisl` | Early-Late Tree Ensemble | 2025 | **0.636** | 0.640 | 0.491 | 4.16x | 0.078 |
| 10 | `esm4sl_struct` | Protein Sequence + 3D Structure | 2026 | **0.619** | 0.606 | 0.477 | 2.31x | 0.079 |
| 11 | `llm_evo_frontier` | LLM + DNA Genomic FM | 2026 | **0.614** | 0.565 | 0.572 | 2.38x | 0.063 |
| 12 | `nsf4sl` | Positive-Only BYOL Contrastive | 2023 | **0.612** | 0.610 | 0.498 | 2.83x | 0.078 |
| 13 | `single_fitness_only` | control | — | **0.606** | 0.539 | 0.610 | 2.94x | 0.065 |
| 14 | `mit4sl` | Multi-Omics Triplet Metric | 2025 | **0.605** | 0.638 | 0.507 | 3.73x | 0.083 |
| 15 | `random` | control | — | **0.490** | 0.500 | 0.483 | 0.59x | 0.007 |

---

## Perturb-JEPA Architecture (`models/perturb_jepa.py`)

Synthetic lethality datasets are thin, but single-gene perturbation corpora (Replogle K562/RPE1/Nadig, X-Atlas/Orion, ViPerturb, LINCS, Norman/Wessels Perturb-seq, Kemmeren Deleteome, Hughes Rosetta, DepMap 26Q1, DEMETER2, ProjectScore, YeastPhenome, Rodriguez-Lopez) are thick. **Perturb-JEPA** turns thick perturbation trajectories into a **non-token continuous cell-state world model**:

1. **Continuous Cell-State Latent & Iterative Equilibration**: Represents a cell as `M = 24` continuous pathway slots ($Z \in \mathbb{R}^{24 \times 96}$) updated by `K = 4` weight-tied **Differential Self-Attention + Triangular Pathway Mixing** blocks conditioned on gene intervention operators (`u_g`) derived from biological priors and single-gene perturbation trajectories.
2. **Stage 1 — Self-Supervised Perturbation JEPA Pretraining (0 SL Labels)**: Trained across **25,390 perturbed genes** using masked perturbation-trajectory prediction (JEPA cosine/MSE), VICReg anti-collapse regularization, single-gene viability energy prediction, and exact operator algebra (idempotence $T_A(T_A(Z_0)) = T_A(Z_0)$ and commutativity $T_B(T_A(Z_0)) = T_A(T_B(Z_0))$).
3. **Stage 2 — Zero-SL-Label Compositional Bridge (`perturb_jepa_zeroshot`)**: Scores unseen pairs purely from non-additive double-knockout rollout curvature $\Delta E_{AB} = E(Z_{AB}) - E(Z_A) - E(Z_B) + E(Z_0)$ plus observational DepMap expression/copy-number-to-dependency and causal Perturb-seq transcriptional compensation bridges — achieving **0.656 Human CV3 AUROC (0.650 MF)** without seeing a single SL label.
4. **Stage 3 & 4 — Compositional Epistasis & Continuous-Latent GRPO RL**: Fine-tunes the compositional interaction head with fitness-matched hard negatives, pairwise ranking, and continuous `-epistasis` supervision, followed by verifiable-reward continuous-latent GRPO inside `LatentEpistasisEnv` (gated strictly on CV3 validation improvement).

---

## Key Scientific Findings Across the 2026 Frontier

1. **Thick perturbation pretraining breaks 0.70 strict-CV3**: `Perturb-JEPA` leads overall CV3 (**0.704 AUROC**, **0.653 MF**, **0.684 Non-Paralog**, **8.42x Lift@1%**, **0.761** *S. cerevisiae*, **0.645** *S. pombe*) and lifts zero-shot human performance from `0.656` (zero SL labels) to `0.670` (zero human SL labels).
2. **Graph-free perturbation & virtual-cell FMs are genuinely competitive on human CV3**: With **zero PPI/STRING/KG edges**, `CILANTRO-SL` (Geneformer v2 316M + Replogle Perturb-seq + DepMap 26Q1 + GTEx + split-conformal calibration) reaches **0.684 Human AUROC / 0.661 Non-Paralog** while guaranteeing valid CV3 conformal error control (`alpha=0.05` $\rightarrow$ empirical test FPR `0.0344`, `alpha=0.10` $\rightarrow$ FPR `0.0808`). Standalone `Tahoe-x1 3B` reaches **0.672 Human AUROC**, and `Arc State SE-600M + Stack Large` reaches **0.668 Human AUROC** (`State SE-600M` alone `0.648`, `Stack Large` alone `0.636`; zero-shot cosines: `TranscriptFormer 0.596`, `State SE-600M 0.581`, `Stack Large 0.579`, `scGPT 0.548`).
3. **Inductive relational message passing & 2-hop KG motifs dominate human transfer**: `SynLeaF` (PoE-VAE + 2-layer inductive RGCN) achieves #1 Human CV3 (**0.719**) and #1 Cross-Species Zero-Shot Human (**0.675**, **0.629 Non-Paralog**). `KR4SL` (5-relation KG + explicit 2-hop `Paralog-PPI` meta-paths) achieves #1 Human Matched-Fitness (**0.694**), #1 Human Non-Paralog (**0.663**), #1 Human Spearman (**0.147**), and #1 Cross-Species Zero-Shot Human Matched-Fitness (**0.692**) and Lift@1% (**6.34x**).
4. **Biomedical text FMs beat pure DNA FMs out of the box**: Centered zero-shot cosines on CV3 validation show open-weight biomedical LLM embeddings (`Harrier-0.6B 0.610`, `Qwen3-4B 0.606`) carry strong standalone epistasis signal, whereas DNA foundation models (`GENERator 0.533`, `Evo 2 1B 0.507`) carry minimal standalone signal; pure protein sequence + 3D structure (`ESM-C 6B + SaProt 1B + AlphaFold`) reaches **0.641** CV3 (`0.650` Human) without any graphs or text.
5. **Positive-only learning survives CV3 without collapse, but hard negatives add +10 AUROC**: `NSF4SL` (positive-only BYOL, zero negative SL pairs seen) avoids collapse (`erank = 118/128`) and reaches **0.593** CV3 (**0.601 MF**, **5.76x Lift@1%**), beating `bio_prior` (`0.582`) while trailing hard-negative models by ~10–11 points.
6. **Matched-Fitness AUROC exposes essentiality shortcuts**: `single_fitness_only` scores a misleading **0.631** raw AUROC (**0.739** on *S. cerevisiae*) purely from single-gene essentiality, which drops to **0.548** under adaptive matched-fitness stratification.

---

## Quickstart

```bash
# Install editable
pip install -e .

# Build strict-CV3 and cross-species splits from data/
slb build

# Evaluate a predictions parquet (columns: row_id, pred)
slb eval preds.parquet --split test --boot 100 --name my_model --family my_family --year 2026

# View leaderboards
slb leaderboard --track cv3
slb leaderboard --track human
slb leaderboard --track xspecies

# Verify RL environments
slb env-check
pytest -q
```

### Python RL Environment Usage

```python
from sl.env import LatentEpistasisEnv, ActiveDiscoveryEnv

# 1) Fast verifiable-reward batch environment for latent reasoning / GRPO RL
env = LatentEpistasisEnv(split="train", pool_size=64, seed=0)
episodes = env.reset(batch_size=64)
obs, rewards, dones, info = env.step(policy_scores)  # AUROC + NDCG@10 + Spearman

# 2) Interactive perturbation probing + SL assaying environment
aenv = ActiveDiscoveryEnv(split="train", species="human", pool_size=64, budget=10)
obs = aenv.reset()
obs, reward, done, info = aenv.step(("probe", 3))    # observe single-gene perturbation delta
obs, reward, done, info = aenv.step(("assay", 3))    # test combinatorial SL (+1.0 / -0.05)
```

---

## Repository Layout

```text
src/sl/
  data.py        # Strict CV3 double-family-disjoint & Cross-Species Zero-Shot split builder
  eval.py        # Fast screen-weighted scorer (AUROC, MF-AUROC, NonPara, Lift@1%, Spearman, CI95)
  features.py    # Clean ID-free multi-omics, foundation embedding & perturbation loaders
  env.py         # LatentEpistasisEnv (GRPO) & ActiveDiscoveryEnv (sequential discovery)
  cli.py         # `slb` CLI (build | eval | leaderboard | env-check)
models/
  perturb_jepa.py      # Non-Token Cell-State Perturbation JEPA + Zero-SL Bridge + Latent GRPO RL
  synleaf.py           # SynLeaF (arXiv Mar 2026): PoE Multimodal VAE + 2-Layer Inductive RGCN
  tahoe_pie.py         # Tahoe-x1 3B + PIE Perceiver-IO (bioRxiv 2025/2026)
  kr4sl.py             # KR4SL (Bioinformatics/ISMB): 5-Relation KG Attentive GNN + 2-Hop Meta-Paths
  slxgo.py             # SLxGO (bioRxiv 2025/2026): Network-Independent GO IC + MedCPT Cross-Encoder
  cilantro_sl.py       # CILANTRO-SL (bioRxiv Feb 2026): Graph-Free Geneformer v2 + Perturb-seq + Split-Conformal
  arc_virtual_cell.py  # Arc Virtual Cell FMs (bioRxiv 2025/2026): State SE-600M + Stack Large
  mit4sl.py            # MiT4SL (bioRxiv Apr 2025): Multi-Omics Semi-Hard Triplet Metric Learning
  esm4sl_struct.py     # ESM4SL / Struct2SL (2025/2026): ESM-C 6B + SaProt 1B + AlphaFold 3D Geometry
  musl.py              # MuSL (2025/2026): Tri-Branch 2D-CNN + Tabular MLP + ESM-2 3B GNN
  elisl.py             # ELISL (Bioinformatics 2024/2025): Early-Late Family-OOF Stacked Forest Ensemble
  llm_evo_frontier.py  # Open-Weight LLM + Genomic DNA FM Frontier (Qwen3-4B + Harrier + Evo 2 1B + GENERator)
  nsf4sl.py            # NSF4SL (Bioinformatics): Negative-Sample-Free Positive-Only BYOL Contrastive
  controls.py          # Sanity controls (random, single_fitness_only, bio_prior)
results/               # Verified JSON evaluation artifacts for all tracks
tests/test_slb1.py     # Strict CV3 disjointness, zero-human xspecies, scorer, and RL env tests
```
