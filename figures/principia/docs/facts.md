# Principia architecture

The implementation in [src/principia](../../../src/principia/) defines the current model.

## Capacity

[MoriZwanzigCore](../../../src/principia/cores.py) uses the following [presets](../../../src/principia/config.py). Counts assume `--full-data` (109 biological modality tables and six pretraining objectives). The pretraining objective heads are discarded after pretraining; clinical scoring uses the core's survival potential directly with zero pair-specific heads.

| Preset | Width | Attention heads | Slots | Blocks per step | Encoder | Core | Core share | Pretraining heads | Clinical heads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XS | 320 | 8 | 24 | 4 | 3,832,336 | 6,457,282 | 62.76% | 334,032 | 0 |
| S | 512 | 8 | 24 | 5 | 4,037,200 | 20,459,010 | 83.52% | 621,456 | 0 |
| M | 768 | 12 | 32 | 6 | 4,316,496 | 54,874,370 | 92.71% | 1,119,376 | 0 |

## Biological inputs

- [BioEncoder](../../../src/principia/encoder.py) projects each available modality to width 64, pools unmasked modality tokens with 12 learned queries (4 heads), and maps the 768-dimensional bottleneck to the core width. A mean over queries supplies shared gene codes.
- [CellProfiles](../../../src/principia/cell.py) encodes expression z-score, rank, presence, and copy-number z-score (or relative abundance). Each slot prototype attends over up to 128 high and 128 low split-0 expression landmarks. Measured target dosage modulates the gene operator via a zero-initialized FiLM map; missing profiles leave slots and operators unchanged. Matched controls and species atlases supply nonhuman profiles; unseen species contribute zero species embedding.
- Pretraining uses split-0 supervision and locally fitted transforms. Excluding human observations (`--exclude-species human --no-scfm`) drops human-indexed supervision, human-only modalities, and trees containing human tips.

## Recurrent dynamics and scoring

[MoriZwanzigCore](../../../src/principia/cores.py) applies the same fused Mori-Zwanzig block stack at each step: active perturbation operators sum symmetrically, modulate normalized slots via FiLM, run multi-head slot attention and SwiGLU feed-forward updates with residual scale `1/√(2L)`, and mix an exponentially weighted three-step memory residual before RMS normalization.

Its FP32 scalar survival potential `Φ(Z | Z₀)` combines a linear mean-slot term with a cell-conditioned signed quadratic homeostatic energy over `ΔZ = Z − Z₀` (per-slot gated by `softplus(ctx_gate(Z₀))` plus slot-pooled rank `d/2` lethal and buffering projections). Clinical scoring performs basal, single, and double rollouts and computes:

```text
S(A,B | c) = Φ(A | c) + Φ(B | c) − Φ(AB | c) − Φ(∅ | c)
```

Repeated endpoints yield one active perturbation and zero interaction by definition. [Contrast fine-tuning](../../../src/principia/contrast.py) optimizes the same score directly with EMA weight averaging (`--ema-decay 0.985`) to produce a single model checkpoint.

Pretraining samples four to eight recurrent steps (`k_grad=8`, full BPTT) over all slots. Contrast fine-tuning defaults to four steps and averages ranking loss over the trajectory. Evaluation runs BF16 recurrent steps with FP32 potential readouts at the checkpoint depth.

## Pretraining objectives

[UnifiedObjective](../../../src/principia/objectives.py) trains on non-SLB biological observations:

| Objective | Signal |
|---|---|
| seconds | Physical binding via cosine similarity of single-perturbation slot changes. |
| hours | Single and double transcriptional responses with gene queries and an EMA latent target. |
| viability | Gene essentiality and single-agent response via changes in survival potential. |
| somatic | Cross-chromosome tumor co-inactivation via second potential differences. |
| evolutionary | Standardized branch-rate proxies (Kimura link), directional conditional rate shifts, and Dollo co-loss onset. |
| phenotype | Multi-label mutant phenotypes from single-perturbation slot changes. |
