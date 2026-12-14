# Draft Comparison & Choice (`figure_a.js` vs `figure_b.js`)

> This document describes the archived particle-based schematic. For the current model, see [Principia architecture](facts.md).

Both concepts were rendered at 300 dpi (`figure/out/principia_a.png`, `figure/out/principia_b.png`) and inspected at print size and 360 px thumbnail size alongside `tools/check.mjs` diagnostics.

## Draft A (`figure/figure_a.js`) — Unrolled `K`-Loop Pipeline + Aligned Cooling/Drift Trace + Block Zoom
**Strengths:**
- Unrolled `Loop 1 (high τ₁) → Loop 2 (τ₂ < τ₁) → ··· → Loop K (τ_K = 0)` with warm-to-cool tint progression reads immediately even at thumbnail scale and directly upgrades the user's original mental model.
- Aligned computed cooling curve (`τ_k = τ_max(1 − k/K)^{1.5}`) and real `Principia-S` terminal drift contraction (`results/principia_ttc_scaling.json`) sit cleanly on a shared horizontal coordinate directly beneath the loops (P1, P24).
- Zero gate FAILs; clean vertical alignment and no overflowing box labels.

**Art-editor flags to fix during polish:**
1. Diagonal grey dashed zoom lines from Loop K Block 1 to Panel b cross directly over the Coda boxes (`Boltzmann consensus`, `1. Query readout`, `2. Survival Φ`). Must reroute cleanly through clear space without crossing any box or label.
2. Vertical blue drop arrow into Loop 2 crosses the green `Basal Z₀ homeostatic rail` label; top rail labels need clear positioning / halo.
3. Layer indices `1` and `2` sit directly on the left orange border of Loop 1 (`0.43` busy-art overlap).
4. In Panel b, the dashed blue `P_clamp` rail passes right through the `sc₁,sh₁` label, and the `Entropy precision` module is drawn serially rather than as an explicit parallel Hadamard gate (`H(A) → prec ⊙ Attn`, matching `principia.py:328-333`).
5. Median label size is `5.2 pt` and word count is `200` (`1.14 words/cm²`) due to repeating identical 4-line text inside all 6 unrolled block cards; simplify repeated block cards, trim caption-like phrases, and increase label sizes to `5.8–7.0 pt` so print legibility jumps dramatically.
6. Show `q` explicitly routing along the blue rail to `1. Query readout` (`⟨h(Z*, Z₀), q⟩`).

## Draft B (`figure/figure_b.js`) — Compact Looped Operator + `S`-Particle Annealing Funnel + Expanded Block Zoom
**Strengths:**
- The `S`-particle antithetic trajectory funnel contracting to attractor `Z*` at `τ_K = 0` is visually vivid and communicates stochastic cooling at a glance.
- Panel b's explicit parallel `Entropy gate → ⊙` side-branch accurately captures `(probs @ V) * prec`.
- Lower word count (`169` words).

**Art-editor flags:**
1. Severe text overflow inside the wide `Block 1` and `Block L` boxes (`Block 1: QK-Norm SDPA + Entropy prec · SwiGLU + Z₀` sticks past both box borders).
2. Gate FAIL on 5 labels below `5.0 pt` (`4.95 pt`) plus sub/superscript warnings.
3. Diagonal zoom wedge crosses the entire Coda column (same issue as Draft A).
4. Collapsing Loops 1…K into a single feedback box loses the clean side-by-side step progression (`τ₁ → τ₂ → τ_K = 0`) that makes the original schematic immediately traceable.

## Decision
**Pick Draft A (`figure/figure_a.js`)** because it passes the gate cleanly, keeps every box contained, and conveys the unrolled cooling progression far more legibly; copy it to `figure/figure.js` and incorporate Draft B's two strongest ideas—the parallel `Entropy gate → ⊙` branch in Panel b and antithetic particle contraction cues on the aligned cooling trace—while fixing every art-editor flag above.
