# Brief — Principia Architecture Schematic

> This document describes the archived particle-based schematic. For the current model, see [Principia architecture](facts.md).

- **Mode:** `design` (redoing the user's rough draft architecture diagram into a publication-quality Nature-style schematic grounded strictly in the actual `/home/abiome/projects/sl` codebase on disk).
- **Format:** `journal` (Nature double-column width: `183 mm × 137 mm`, two stacked full-width panels so labels are 6–7 pt).
- **Audience:** Computational biology and machine learning readers (Nature / Nature Methods / ICML / NeurIPS cross-disciplinary audience).
- **Style:** Clean, flat, publication-grade Nature architecture schematic using `engine/cs.js` conventions: crisp white/cool-grey neutral structural framing, four colour-blind-safe semantic roles carried consistently across both panels (Blue = Perturbation & Clamp `u / P_clamp / q`; Green = Basal Homeostasis `X_0 / Z_0 / β_0`; Warm Amber-Vermillion = Annealing Dynamics `τ_k`, Attention-Entropy Precision Gate & Boltzmann Energy; Plum = Survival Potential `Φ`, with Vermillion SL vs Neutral 0 vs Green Buf signed epistasis polarity), Arial 5.5–7.5 pt live vector text with Unicode mathematical symbols.

## One-sentence takeaway
Principia equilibrates `M` basal cell-state slots under persistent clamped gene perturbations over `K` weight-tied annealed cell blocks (with internal attention-entropy precision gating, SwiGLU, `Z_0` homeostatic contraction, and power-law cooling noise `τ_k → 0`) across `S` antithetic particles, then applies Boltzmann consensus into two parallel physical observables—query readout and survival potential `Φ`—to predict signed epistasis (`SL / 0 / Buf`).

## Key ideas (must be immediately conveyed)
1. **Redone accurately from `abiome/sl` on disk (user criterion):** Preserve the two-panel system-overview + block-detail structure of the draft, while correcting all stale/draft inaccuracies to match `models/principia.py`.
2. **Dual persistent rails prevent perturbation washout and state runaway:** Both the clamped intervention token `P_clamp` (prepended to `[P_clamp, h]` keys/values) and basal cell state `Z_0` (homeostatic contraction `+ β_0(Z_0 − Z)`) persist across every block and every loop step `k = 1…K`.
3. **2D test-time compute (`K` cooling steps × `S` antithetic particles):** One weight-tied `L`-layer denoising operator loops `K` times (`K = 4` train; `K = 2…12` test-time) over `S` antithetic particles (`Z^{(0)} = Z_0 + τ_0 ε_0`), with step-level Langevin cooling noise `(τ_k/√K) ε_k` decaying as `τ_k = τ_max(1 − k/K)^{1.5} → 0` into a locked attractor `Z*`.
4. **Exact `CellStateBlock` mechanism (Panel b):** AdaLN-Zero FiLM conditioned on `u_k = u + StepMLP(s_k, τ_k)` modulates QK-Norm SDPA over `[P_clamp, h]`, an internal attention-entropy precision gate `prec = 2σ(W_p z_n + α_H H)` gates attention before `(r_s · g_1)` residual addition, followed by AdaLN-Zero SwiGLU (`r_s · g_2` residual) and homeostatic `Z_0` contraction `β_0(Z_0 − Z)`.
5. **Unified Boltzmann Coda with exactly two physical observables:** `BoltzmannFreeEnergy` (`w_s = softmax(−β E_s)`) aggregates `S` equilibrated particles into parallel (1) `ObservableQueryReadout` (`⟨h(Z*, Z_0), q⟩`: expression, compensation, `1,536` traits) and (2) `ObservableSurvivalPotential` (`Φ(Z*, Z_0)` with `Φ(Z_0, Z_0) = 0`, separating 2nd-order collapse curvature `Δ²Φ` for SL from 1st-order phenocopy `κ` for buffering), yielding signed epistasis `SL / 0 / Buf`.

## Claims the figure must NOT imply
- Must NOT imply an inter-loop `entropy gate` sitting between loops (in `models/principia.py:328-333`, attention-entropy precision gating is *inside* `CellStateBlock`).
- Must NOT imply `Masked Cross-Attn` or `(μ, σ)` probabilistic clamp encoding in Prelude (actual `encode_genes` uses precision-gated fusion of `X_univ` and `X_spec` + 7-d dosage FiLM → `(u, q)` and `clamp_proj(u)`).
- Must NOT imply a separate `[SURV]` slot token (there are `M = 16–32` uniform continuous latent slots; `ObservableSurvivalPotential` pools all slots with learned attention).
- Must NOT imply Langevin noise is added after every single layer inside a block (noise `(τ_k/√K) ε_k` is added once per outer loop step `k`, after all `L` blocks, and vanishes at `k = K`).
- Must NOT claim unmeasured performance numbers or draw fabricated curves.

## Scope
- This figure explains the **Principia world model architecture and annealed cell block internals** (Model Fig. 1).
- Pretraining corpora counts, benchmark leaderboards (SLB tracks), LP-FT / GRPO post-training losses, and exact hyperparameters live in the caption (`docs/caption.md`) and results figures.
