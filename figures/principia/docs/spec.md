# Spec Card — Principia Architecture Schematic

> This document describes the archived particle-based schematic. For the current model, see [Principia architecture](facts.md).

**Skeleton:** Causal left-to-right pipeline + zoom from system to part (Panel a shows the end-to-end Principia world model from Prelude through `K`-loop annealed energy relaxation to the 2-observable Boltzmann Coda; Panel b zooms into one `Annealed cell block` via a neutral-grey dashed magnification link, per P8, P9, P10).
**Takeaway (one sentence):** Principia equilibrates `M` basal cell-state slots under persistent clamped perturbations across `K` weight-tied annealed cell blocks and `S` antithetic particles, then aggregates by Boltzmann free energy into parallel query-readout and survival-potential (`Φ`) observables to resolve signed epistasis (`SL / 0 / Buf`).
**Size:** `183 mm × 96 mm` (Nature double-column width, ~1.91:1 landscape aspect ratio).
**Hero:** none, neural world-model architecture and mathematical block diagram whose logic and residual/attention routing are inherently 2D flat (P25, P30; `route=flat`, using `engine/cs.js` architecture conventions and a real computed annealing/contraction curve).

---

## Concept Exploration & Scoring (Design Mode, Full Depth)

| Criterion | Concept A: Unrolled `K`-Loop Pipeline + Aligned Cooling Trace + DiT Block Zoom | Concept B: Compact Looped Operator + `S`-Particle Annealing Funnel + Expanded SDPA/Block Zoom | Concept C: 2-Row Stacked (Top Pipeline, Bottom Horizontal Block + TTC Plot) |
|---|---|---|---|
| 5-second takeaway | **5/5** — Left→right flow immediately reads Prelude → Loop 1 → Loop 2 → ··· → Loop K (cooling visually warm→cool) → Boltzmann Coda; directly mirrors and elevates the user's draft layout | **5/5** — Strong visual hero: single crisp `L`-block operator with `K×` loop arc beside an `S`-particle annealing funnel contracting to `Z*`, plus spacious Panel b | **3.5/5** — Splits reading across two rows; horizontal block breaks CS vertical reading convention |
| Faithful to `principia.py` | **5/5** — Exact match: `encode_genes` precision fusion + dosage FiLM, `M` slots, persistent `P_clamp` & `Z_0` rails, internal entropy precision gate, per-loop `(τ_k/√K)ε_k` vanishing at `τ_K=0`, exact `CellStateBlock`, 2-observable Coda | **5/5** — Same 100% codebase fidelity, plus explicitly depicts pair composition `u_A, u_B → u_AB` and `(Z_A*, Z_B*, Z_AB*)` feeding `Δ²Φ` vs `κ` | **5/5** — Faithful, adds real TTC curve |
| Draws signal state (P1) | **4.5/5** — Aligned computed cooling curve `τ_k → 0` & terminal drift contraction strip directly beneath Loops 1…K (P24 shared coordinate!) plus thermal tint gradient across loops | **5/5** — Draws `S` antithetic particle trajectories explicitly converging from high-`τ_1` spread to locked attractor `Z*` along cooling axis `k = 1 → K` | **4/5** — Separate TTC plot, less integrated into pipeline |
| Explains vs impresses (P4) | **5/5** — Pure explanatory clarity; zero decorative bloat; every arrow and gate traceable | **4.5/5** — High clarity and visual richness; slightly more conceptual in center zone | **3.5/5** — Risk of feeling like two pasted figures |
| **Decision** | **Keep for Draft A (`figure_a.js`)** | **Keep for Draft B (`figure_b.js`)** | Drop (breaks ~2:1 aspect & vertical CS block convention) |

Both Concept A (`figure_a.js`) and Concept B (`figure_b.js`) will be built to full first-draft quality, rendered at 300 dpi, inspected side-by-side, and evaluated in `docs/choice.md`.

---

## Panels (Shared 2-Panel Skeleton)
| Panel | Job (one line) | Position / share of the figure |
|---|---|---|
| a | End-to-end Principia world model: Prelude encoding, persistent `P_clamp` & `Z_0` rails, `K`-step annealed equilibration over `S` particles (`τ_k → 0`), and 2-observable Boltzmann Coda → `SL / 0 / Buf` | Left: `x = 1 mm, y = 1 mm, w = 123 mm, h = 94 mm` (~67% width) |
| b | Exact internal dataflow of one `Annealed cell block` (`CellStateBlock`) zoomed from Panel a: AdaLN-Zero (`u_k`), QK-Norm SDPA over `[P_clamp; h]`, internal attention-entropy precision gate, SwiGLU, homeostatic `Z_0` contraction, and outer loop noise exit | Right: `x = 126 mm, y = 1 mm, w = 56 mm, h = 94 mm` (~31% width) |

---

## Components
| Panel | Component | Label (exact text) | Look (type, colour role, 2D/3D) | Source |
|---|---|---|---|---|
| a | Gene input pill | `Genes` | Dark blue rounded pill (`#145A82`, white bold text), 2D | draw (`D.box`) |
| a | Gene encoder | `Precision fusion` / `Dosage FiLM` | Soft blue box (`#E6F1F8`, `#1D6FA5` border), 2D | draw (`D.box`) |
| a | Operator / clamp box | `u, q` → `P_clamp` | Soft blue box with pair sym note `u_AB`, 2D | draw (`D.box`) |
| a | Cell input pill | `Cell X₀` | Dark green rounded pill (`#166B52`, white bold text), 2D | draw (`D.box`) |
| a | Cell state encoder | `E_cell(X₀)` / `M slots Z₀` | Soft green box (`#E6F5EF`, `#1E8465` border), 2D | draw (`D.box`) |
| a | Particle init box | `S particles` / `Z⁽⁰⁾ = Z₀ + τ₀ε₀` | Warm amber-tinted box (`#FDF0E4`, `#C85A17` border), 2D | draw (`D.box`) |
| a | Persistent top rails | `Persistent P_clamp rail`, `Basal Z₀ rail` | Blue (`#1D6FA5`) and green (`#1E8465`) horizontal buses with clean taps into each loop, 2D | draw (`D.bus` / `D.route`) |
| a | Weight-tied cooling loops | `Loop 1 (τ₁)`, `Loop 2 (τ₂)`, `Loop K (τ_K = 0)` | Rounded containers tinted warm amber → pale amber → cool slate-blue; inside each: `L` stacked `CellStateBlock` modules (`QK-Norm SDPA + prec`, `SwiGLU + Z₀`) and inter-loop noise nodes `+(τ_k/√K)ε_k` (Draft A), or weight-tied `L`-block loop + `S`-particle annealing funnel (Draft B), 2D | draw (`D.repeatFrame`, `D.box`, `D.opNode`, `L.path`) |
| a | Aligned cooling / drift trace | `Cooling τ_k → 0`, `Drift → 0` | Exact computed power-law curve `(1 − k/K)^{1.5}` + real `Principia-S` terminal drift contraction (K=2..12 from `principia_ttc_scaling.json`), aligned horizontally beneath Loops 1…K (P1, P24), 2D | compute (JS math + JSON facts, `L.smooth`) |
| a | Boltzmann consensus | `Boltzmann consensus` / `softmax(−β E_s)` | Dark warm-slate/amber header box (`#3D342F` or `#9A4311`, white text), 2D | draw (`D.box`) |
| a | Observable 1 | `1. Query readout` / `⟨h(Z*, Z₀), q⟩` / `Expr, traits, PhyloG2P` | Soft blue card (`#E6F1F8`), 2D | draw (`D.box`) |
| a | Observable 2 | `2. Survival potential Φ` / `Δ²Φ (SL) · κ (Buf)` / `Viab, EvoAtlas, SLB` | Soft plum card (`#F3ECF7`, `#7B4B94` border), 2D | draw (`D.box`) |
| a | Signed epistasis output | `Signed epistasis` with `SL` / `0` / `Buf` pills | Tri-colour pills: Crimson `#C0392B` (`SL`), Grey `#6E7781` (`0`), Green `#1E8465` (`Buf`), 2D | draw (`D.box`) |
| a→b | Zoom link | (unlabelled neutral-grey dashed wedge) | Dashed `#9BA3AE` trapezoid/lines from one `CellStateBlock` in Panel a to Panel b border (P9), 2D | draw (`L.line` / `L.polygon`) |
| b | Input pills | `Z⁽ᵏ⁻¹⁾`, `P_clamp`, `Z₀`, `u_k` | Slate pill (`Z⁽ᵏ⁻¹⁾`), Blue pill (`P_clamp`), Green pill (`Z₀`), Blue/Amber pill (`u_k`), 2D | draw (`D.box`) |
| b | Norm + AdaLN-Zero (×2) | `RMSNorm + AdaLN` | Neutral cool-grey boxes (`#ECEFF4`) tapped on right by `u_k` bus (`sc₁, sh₁` and `sc₂, sh₂`), 2D | draw (`D.box`, `D.bus`) |
| b | QK-Norm SDPA | `QK-Norm SDPA` / `[P_clamp; h] → K, V` | Soft blue box (`#E6F1F8`) receiving dashed blue `P_clamp` tap, 2D | draw (`D.box`, `D.route`) |
| b | Entropy precision gate | `Entropy precision gate` / `H(A) → prec` | Warm amber box (`#FDEEE3`, `#C85A17` border) feeding `⊙` / `×` gate after SDPA, 2D | draw (`D.box`, `D.opNode`) |
| b | Residual gates & adds | `×` (`r_s g₁`), `×` (`r_s g₂`), `+` | Clean `D.opNode` circles with left-rail residual bypasses (`D.residual`), 2D | draw (`D.opNode`, `D.residual`) |
| b | SwiGLU FFN | `SiLU(W₁)`, `W₂`, `W₃`, `SwiGLU` | Grouped light-grey container with split branch `SiLU(W₁) ⊙ W₂ → W₃`, 2D | draw (`D.repeatFrame`, `D.box`, `D.opNode`) |
| b | Homeostatic contraction | `Homeostatic Z₀` / `+ β₀(Z₀ − Z)` | Soft green box/node (`#E6F5EF`, `#1E8465`) tapped by green `Z₀` rail and `u_k` gate, 2D | draw (`D.box`, `D.opNode`) |
| b | Loop-exit cooling noise | `+ (τ_k/√K) ε_k` (`per loop, τ_K = 0`) | Dashed outer amber node below the `CellStateBlock` frame before `Z⁽ᵏ⁾` (explicitly distinguishing per-block vs per-loop noise!), 2D | draw (`D.opNode`, `D.route`) |
| b | Output pill | `Z⁽ᵏ⁾` | Dark slate pill (`#24292F`, white bold text), 2D | draw (`D.box`) |

---

## Relations (Declared with `F.relate` & Checked by Gate)
| From | To | Kind | Drawn as |
|---|---|---|---|
| `genes.bottom` | `fuse.top` | flow | Solid blue arrow |
| `fuse.bottom` | `pclamp.top` | flow | Solid blue arrow |
| `cellx0.bottom` | `ecell.top` | flow | Solid green arrow |
| `ecell.bottom` | `partinit.top` | flow | Solid green arrow |
| `partinit.right` | `loop1.left` | flow | Solid dark-ink arrow |
| `loop1.right` | `loop2.left` | flow | Solid ink arrow (through cooling noise node) |
| `loop2.right` | `loopK.left` | flow | Solid ink arrow (through ellipsis + cooling noise) |
| `loopK.right` | `boltz.left` | flow | Solid ink arrow |
| `boltz.bottom` | `obs1.top` | flow | Solid ink arrow |
| `boltz.bottom` | `obs2.top` | flow | Solid ink arrow |
| `obs2.bottom` | `signed.top` | flow | Solid plum arrow |
| `b_zin.bottom` | `b_norm1.top` | flow | Solid ink arrow |
| `b_norm1.bottom` | `b_sdpa.top` | flow | Solid ink arrow |
| `b_sdpa.bottom` | `b_prec.top` | flow | Solid amber arrow |
| `b_prec.bottom` | `b_add1.top` | flow | Solid ink arrow (via `× r_s g₁`) |
| `b_add1.bottom` | `b_norm2.top` | flow | Solid ink arrow |
| `b_norm2.bottom` | `b_swiglu.top` | flow | Solid ink arrow |
| `b_swiglu.bottom` | `b_add2.top` | flow | Solid ink arrow (via `× r_s g₂`) |
| `b_add2.bottom` | `b_homeo.top` | flow | Solid ink arrow |
| `b_homeo.bottom` | `b_zout.top` | flow | Solid ink arrow (via per-loop noise node) |
| `b_pclamp.bottom` | `b_sdpa.right` | conditioning | Dashed blue arrow |
| `b_z0.bottom` | `b_homeo.right` | homeostasis | Solid green arrow |

---

## Conventions
- **Single font family:** Arial (`L.STYLE.font.sans`) across the entire figure (zero mixed-font warnings, clean Unicode Greek/math symbols `τ, Φ, Δ, β, ε, κ, σ, ⊙, ⊕, ×, →, ⟨, ⟩`, subscript/superscript markup `_{}` / `^{}`).
- **Colour key (carried identically in Panels a & b):**
  - Perturbation / Clamp (`u, q, P_clamp`): Blue `#1D6FA5` (fill `#E6F1F8`)
  - Basal Cell State / Homeostasis (`X₀, Z₀, β₀`): Green `#1E8465` (fill `#E6F5EF`)
  - Annealing / Thermal Cooling & Entropy Precision Gate (`τ_k, H(A), E_s`): Amber-Vermillion `#C85A17` (fill `#FDEEE3`)
  - Survival Potential (`Φ`, Observable 2): Plum `#7B4B94` (fill `#F3ECF7`)
  - Signed Epistasis: SL `#C0392B` (vermillion/red), Null `0` `#6E7781` (neutral), Buf `#1E8465` (green)
  - Structural Backbone / Norms / SwiGLU: Neutral greys `#F6F7F9`, `#EBEEF2`, ink `#1F2328`
- **Reading order:** Left→right for pipeline causality (Panel a), top→bottom for block layers (Panel b), consistent stroke hierarchy (`0.4 pt` subtle containers, `0.6–0.75 pt` boxes/connectors, `0.9–1.0 pt` persistent rails & active paths).
- **Text economy:** Every label is a concise noun phrase or compact mathematical expression (2–4 words); detailed descriptions and hyperparameters go in `docs/caption.md`.

## Negative constraints (must not appear)
- No inter-loop `entropy gate` bars between loops.
- No `Masked Cross-Attn`, `Clamped P (mu, sigma)`, or `[SURV]` slot token.
- No ASCII arrows (`->`) or ASCII underscores (`d2_Phi`, `tau_1`, `Z0`, `P_clamp` unformatted — use real Unicode/subscripts `→`, `Δ²Φ`, `τ₁`, `Z₀`, `P_{clamp}`).
- No sentence-style headings or caption explanations on the canvas.
- No overlapping text, no leader crossing shapes, no stroke thinner than `0.25 pt`, no text smaller than `5 pt`.
