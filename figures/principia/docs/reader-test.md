# Cold Reader Test (Step 10, `review=own`)

> This document describes the archived particle-based schematic. For the current model, see [Principia architecture](facts.md).

## Cold Read of Thumbnail (`principia-thumb.png`, 360 px) & Full Print Render (`principia.png`)

**Main claim read from the figure alone (before consulting `docs/brief.md`):**
- **Panel a (`Principia world model`):** A continuous cell-state perturbation world model encodes gene perturbations (`Genes` → `Precision fusion` → `Dosage FiLM` → `u_AB, q → P_clamp`) and basal cell context (`Cell X₀` → `E_cell(X₀)` → `M slots Z₀` → `S particles Z₀ + τ₀ε₀`) into an initial antithetic ensemble `S × [Z⁽⁰⁾, P_clamp]`. Two persistent top rails—blue `Persistent P_clamp rail` (with dashed `query q` extending to readout) and green `Basal Z₀ rail`—feed every step of a weight-tied `L`-block operator (`L1`, `L2`) looped `K` times (`K = 2–12` steps × `S = 1–8` particles). The loops visually cool from warm amber (`Loop 1 · τ₁`) through gold (`Loop 2 · τ₂`) to cool blue (`Loop K · τ_K = 0`), with per-loop thermal noise (`τ₁ε₁`, `τ₂ε₂`) added between loops. Directly underneath, an aligned annealing strip shows `S` antithetic trajectories starting symmetrically around `Z₀` and contracting inside the power-law envelope `τ_k = τ_max(1 − k/K)^{1.5}` to lock at attractor `Z*` at `k = K`. A dark `Boltzmann consensus` module (`softmax(−βE_s)`) aggregates particles and feeds two parallel Coda observables—(1) `Query readout` (`⟨h(Z*, Z₀), q⟩`, expression and traits) and (2) `Survival Φ` (`Φ(Z₀, Z₀) = 0`, separating `Δ²Φ` for SL from `κ` for Buf)—outputting signed epistasis (`SL / 0 / Buf`).
- **Panel b (`Annealed cell block`):** Linked cleanly via badge `b` and a top-routed grey dashed bridge from `Loop K` Block 1, showing one `CellStateBlock` inside a matching dashed frame: `State Z⁽ᵏ⁻¹⁾` passes through `RMSNorm + AdaLN` (modulated by `u_k(τ_k)` via `sc₁, sh₁`), `QK-Norm SDPA` with dashed blue `P_clamp` prepended to `[P_clamp; h] → K, V`, a parallel amber `Entropy gate (H(A) → prec)` multiplying attention via `⊙`, `W_O`, gated residual `× r_s g₁` and `+`, a second `RMSNorm + AdaLN` (`sc₂, sh₂`) + `SwiGLU` (`SiLU(W₁) ⊙ W₂ → W₃`) + gated residual `× r_s g₂` and `+`, and green homeostatic contraction `Z + β₀(Z₀ − Z)` tapped by `β₀` and `Z₀`. Explicitly *outside* the dashed block boundary, `(τ_k/√K)ε_k · per loop` is added once per loop before `State Z⁽ᵏ⁾`.
- **Illustrative vs measured distinction:** The cooling envelope `τ_k = τ_max(1 − k/K)^{1.5}` is exact from the model definition; the particle trajectories inside it are clearly schematic/illustrative of antithetic convergence from `Z₀` to `Z*` (noted explicitly in `docs/caption.md`).

## Score Against Brief's Key Ideas
| # | Brief Key Idea | Result | Notes |
|---|---|---|---|
| 1 | Redone accurately from `abiome/sl` on disk, preserving two-panel system + block layout | **Conveyed** | Exact match to `models/principia.py`, clean Nature-style two-panel layout |
| 2 | Dual persistent rails (`P_clamp` and `Z₀`) across all loops and Coda | **Conveyed** | Blue and green top rails are unmistakable even in the 360 px thumbnail |
| 3 | 2D test-time compute (`K` cooling steps × `S` antithetic particles, `τ_k → 0` lock) | **Conveyed** | Warm→cool loops + aligned particle-contraction funnel + `K = 2–12 · S = 1–8` bar |
| 4 | Exact `CellStateBlock` internals (AdaLN-Zero, `[P_clamp; h]` SDPA, internal entropy precision gate `⊙`, SwiGLU, `Z₀` contraction, outer per-loop noise) | **Conveyed** | Every operation, residual, and rail is cleanly traced in Panel b |
| 5 | Unified Boltzmann consensus + 2 parallel physical observables → `SL / 0 / Buf` | **Conveyed** | Parallel tap from `Boltzmann consensus` into `1. Query readout` and `2. Survival Φ` → tri-colour `SL / 0 / Buf` pills |

## Must-Not Claims Check
- Inter-loop `entropy gate` between loops? **Absent** (correctly placed inside `CellStateBlock` as parallel `Entropy gate → ⊙`).
- Stale `Masked Cross-Attn` or `(μ, σ)` clamp? **Absent** (shows actual `Precision fusion` + `Dosage FiLM` → `u_{AB}, q → P_{clamp}`).
- Stale `[SURV]` slot? **Absent** (shows `M slots Z₀`).
- Per-layer Langevin noise inside block? **Absent** (per-loop noise sits between loops in Panel a and outside the dashed block frame in Panel b).
- Unmeasured performance claims? **Absent**.

**False claims detected:** None. No further figure edits required.
