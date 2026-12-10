# Facts Ledger — Principia Architecture (`abiome/sl`)

Every on-screen string, symbol, count, equation, and connection is verified directly against `/home/abiome/projects/sl/models/principia.py`, `/home/abiome/projects/sl/README.md`, and `/home/abiome/projects/sl/results/principia_ttc_scaling.json`.

## Model Identity & Scale
- Model name: `Principia` — Annealed Energy-Relaxation World Model (`README.md:6,13`, `principia.py:1061`)
- Variants (`README.md:23-27`, `principia.py:154-170`):
  - `principia_xs`: `2.31M` params, `M = 16` slots, `d = 128`, `L = 1` layer, `K = 4` train steps
  - `principia_s`: `11.62M` params, `M = 32` slots, `d = 320`, `L = 2` layers, `K = 4` train steps
  - `principia_m`: `32.10M` params, `M = 32` slots, `d = 512`, `L = 3` layers, `K = 4` train steps
- General slot count: `M = 16–32` slots (`32` slots in S/M) (`README.md:19,25-27`)
- Test-time compute grid (`results/principia_ttc_scaling.json:2-13`, `principia.py:117`):
  - Cooling steps `K = 2…12` (`k_grid = [2, 4, 6, 8, 12]`, `K = 4` training horizon)
  - Antithetic particles `S = 1…8` (`s_grid = [1, 4, 8]`; general `S` antithetic particles, `1…16` supported)
  - 2D test-time compute: `K × S` (`K` cooling steps × `S` particles)
- Bit-exact pair symmetry: `max |s(A,B) − s(B,A)| = 0` (`README.md:21`, `principia_ttc_scaling.json:730-734`)

## Prelude (`encode_genes`, `compose_double_op`, `basal_state`, `rollout_particles`)
- Gene inputs (`README.md:19`, `principia.py:1204-1240`):
  - `Genes`: universal (`X_univ`, `1,581`-d) + species-specific (`X_spec`, `1,296`-d) features, ID-free
  - `Precision fusion`: `h = univ_enc(X_univ) · (1 − 0.3 g_s) + g_s · spec_enc(X_spec)` with `g_s = σ(spec_precision(X_spec))`
  - `Dosage FiLM`: `7`-d cell-line dosage & delta modulation (`dosage_film`) applied to operator `u`
  - Outputs: perturbation operator `u` (`op_proj`) and readout query `q` (`readout_proj`)
  - Double-perturbation symmetric composition (`compose_double_op`, `principia.py:1188-1202`): `(u_A + u_B)/√2 + 0.35 · op_interact(u_A ⊙ u_B, |u_A − u_B|) + e_double + 0.35 · e_mode` (modes: `KO / KD / Drug`)
  - Persistent clamped intervention token (`principia.py:1105,1363,1480`): `P_clamp = clamp_proj(u_op)` (`[B, 1, d]`)
- Cell state inputs (`README.md:19`, `principia.py:228-269, 1242-1270`):
  - `Cell X₀`: basal cell-state vector `X_0` + lineage (`1,186` cell contexts)
  - `E_cell → Z₀`: `CellStateEncoder` encodes `X_0` + lineage into global FiLM + low-rank per-slot modulation on `M` learnable latent slots (`z0_slots`, `M = 16–32`)
  - `S` antithetic particles (`principia.py:1285-1344, 1455-1475`): `Z^{(0)} = Z_0 + τ_0 ε_0` (antithetic `±ε_0`, `τ_0 = τ_prelude = 0.015`, plus orthogonal antithetic operator stencil `τ_u = 0.050`)

## Persistent Rails & Step Conditioning
- Persistent clamped intervention rail: `P_clamp` prepended to slot KV memory `[P_clamp, h]` in every block at every step `k` (`principia.py:274,322`)
- Basal homeostatic rail: `Z_0` fed into every block for contraction `Z + β_0(Z_0 − Z)` (`principia.py:276,337-338`)
- Continuous step/temperature conditioning (`principia.py:1142-1149, 1272-1283, 1488`):
  - `s_k = k / K`, `τ_k = τ_max (1 − k/K)^{1.5}` (`τ_max = 0.045`, `γ = 1.5`)
  - `u_k = u + StepMLP(s_k, cos πs_k, sin πs_k, τ_k)`

## Weight-Tied Cooling Loops (`rollout_particles`, `principia.py:1481-1499`)
- Shared `L`-layer denoising operator (`self.blocks`, `L = 1–3`, e.g., `2` layers in Principia-S), looped `K×`
- Residual step scaling: `r_s = (K · L)^{-1/2}` (`res_scale`, `principia.py:1482`)
- Per-loop Langevin cooling noise (`principia.py:1491-1494`): added once after all `L` blocks in loop `k`: `Z ← Z + (τ_k / √K) ε_k`
- Cooling schedule across loops:
  - Loop 1: high `τ_1` (`τ_1 > τ_2 > … > τ_K = 0`)
  - Loop 2: cooling `τ_2 < τ_1`
  - Loop K: `τ_K = 0` (attractor lock; terminal drift `‖Z_K − Z_{K-1}‖²` minimized, followed by `RMSNorm` → `Z*`)
- Real Principia-S terminal drift MSE across `K` (`results/principia_ttc_scaling.json:737-800`):
  - `K = 2`: `0.1269`
  - `K = 4`: `0.0213`
  - `K = 6`: `0.0135`
  - `K = 8`: `0.0110`
- Exact cooling curve `τ_k / τ_max = (1 − k/K)^{1.5}` for `K = 4`: `k=0: 1.00`, `k=1: 0.65`, `k=2: 0.35`, `k=3: 0.125`, `k=4: 0.00`.

## Annealed Cell Block (`CellStateBlock`, `principia.py:271-339`)
- Inputs: `Z^{(k−1)}` (slot state `[B, M, d]`), `P_clamp` (`[B, 1, d]`), `Z_0` (`[B, M, d]`), `u_k` (`[B, d]`)
- `AdaLN-Zero FiLM(u_k)` (`principia.py:286,315-317`): emits 6 vectors `(sc_1, sh_1, g_1, sc_2, sh_2, g_2)` with `g_i = 2 tanh(g_i^{raw})`
- Sub-block 1 (Attention + Entropy Precision Gate):
  1. `RMSNorm + AdaLN` (`h = Norm(Z) · (1 + 0.5 tanh sc_1) + 0.5 tanh sh_1`)
  2. `QK-Norm SDPA`: `Q = QNorm(W_Q h)`, `K, V = KNorm(W_{KV}[P_clamp; h])`, `A = softmax(Q K^T / √d_h)`
  3. `Entropy Precision Gate` (`principia.py:328-333`): `H = −∑ A log A / log(M+1)`, `prec = 2σ(W_p z_n + α_H H)`, output `(A V) ⊙ prec`
  4. `W_O` projection, gated by `r_s g_1`, residual add `⊕` with `Z^{(k−1)}`
- Sub-block 2 (SwiGLU FFN):
  1. `RMSNorm + AdaLN` (`sc_2, sh_2`)
  2. `SwiGLU`: `W_3(SiLU(W_1 h_2) ⊙ W_2 h_2)` (`principia.py:216-225`)
  3. Gated by `r_s g_2`, residual add `⊕`
- Sub-block 3 (Homeostatic `Z_0` Contraction, `principia.py:337-338`):
  - `β_0 = 0.2 r_s σ(W_h u_k)`
  - `Z ← Z + β_0 ⊙ (Z_0 − Z)`
- Outer loop exit (after `L` blocks): `+ (τ_k / √K) ε_k` (`τ_K = 0`) → `Z^{(k)}`

## Coda — Boltzmann Consensus & 2 Observables (`principia.py:341-843, 1501-1532, 1743-1799`)
- `Boltzmann consensus` (`BoltzmannFreeEnergy`): `E_s = E_θ(Z*[s], Z_0, u) + drift_s`, weights `w_s = softmax(−β E_s)` (`β = 2.0`), aggregating across `S` particles
- Exactly **2 parallel observables** tapped from `(Z*, Z_0)`:
  1. `1. Query readout` (`ObservableQueryReadout`): bilinear probe `⟨h(Z*, Z_0), q⟩` → `Expr, Comp, 1,536 traits` (`PhyloG2P`, mutant phenotypes)
  2. `2. Survival potential Φ(Z*, Z_0)` (`ObservableSurvivalPotential`, `Φ(Z_0, Z_0) = 0`):
     - `Δ²Φ`: 2nd-order collapse curvature (`Φ_AB − Φ_A − Φ_B`) → `SL` (synthetic lethality)
     - `κ`: 1st-order state phenocopy (`cos(ΔZ_A, ΔZ_B)`, subadditivity) → `Buf` (buffering)
     - Trained on `Viab + EvoAtlas + Combo` (`29` viability, `8` monotherapy, `6` combo, `96` evo-KO cohorts)
- Final signed epistasis output (`SLB`, `gi_class ∈ {+1, 0, −1}`): `Signed epistasis`: `SL / 0 / Buf`

## On-screen strings (verbatim as rendered; each is backed by a section above)
- Panel a: `Principia world model`, `Encode`, `Anneal`, `Read out`, `Cell line X0`, `Cellencoder`, `Gene pair A, B`, `Geneencoder`, `Z0`, `M slots`, `noise τk = τmax(1 − k/K)1.5`, `S particles`, `step`, `0`, `1`, `…`, `k−1`, `k`, `K`, `One step, weights shared`, `Cell block× L`, `b`, `Z(k−1)`, `Z(k)`, `(τk/√K) εk`, `Pclamp, uk`, `query q`, `Boltzmann consensussoftmax(−βEs)`, `Z∗`, `Query readout⟨h(Z∗, Z0), q⟩`, `Survival ΦΦ(Z∗, Z0)`, `Expression,traits`, `Signed epistasis`, `SL`, `0`, `Buf`, `Δ2Φ`, `κ`
- Panel b: `Cell block`, `Zin`, `Zout`, `uk`, `Pclamp`, `Z0`, `RMSNorm+ AdaLN`, `AttentionK, V = [Pclamp; h]`, `Entropy gateH(A) → prec`, `WO`, `SwiGLU`, `Z + β0(Z0 − Z)`, `scale, shift`, `rsg1`, `rsg2`, `β0`
- `Zin` and `Zout` are the block's input and output slot state (`z` in `CellStateBlock.forward`); `scale, shift` are the AdaLN pairs `(sc_1, sh_1)` and `(sc_2, sh_2)`.

## Pair readout, inference path and test-time scaling (Figures 1 and 2)
- Each gene pair is relaxed three times from the same `Z_0`, under `u_A`, `u_B` and the symmetric composition `u_AB` (`rollout_pair_particles`, `principia.py:1743-1798`); observables are read per particle and combined with Boltzmann weights from the joint energy `E_AB + ½(E_A + E_B)`.
- Gene operators are cell-line specific: per-gene dosage in the cell line (`cell_bank.lookup_dosage`) enters the gene encoder's dosage FiLM.
- Per-step particle noise exists only with `S > 1`; with `S = 1` the rollout is deterministic (`rollout_particles`, `principia.py:1428-1441`). The default evaluation uses `S = 1`, `K = 4`.
- Noise s.d. per particle for `K = 4`: `τ_0 = 0.015` at start, then `τ_k/√K = 0.0146, 0.0080, 0.0028, 0` after steps 1–4.
- `Δ²Φ = Φ_AB − (Φ_A + Φ_B)` (`d2_phi`, `principia.py:688`). `κ = cos(ΔZ_A, ΔZ_B)` with `ΔZ = Z* − Z_0` (`cos_dz`, `principia.py:702`). The latent non-additive part is `Z_AB + Z_0 − Z_A − Z_B` (`dz_epi`, `principia.py:655`).
- The pair head reads 36 dynamic invariants plus 112 pair features and the latents (`INV_DYN_DIM`, `PAIR_FEAT_DIM`) and outputs the SL score.
- Worked example (`data/example.json`, from `data/extract_example.py`; `principia_s_post.pt`, `K = 4`, `S = 8`): `NXT1`–`NXT2`, `A549`, screen `chou2025`, held-out test split, measured `gi_class = 1` (SL, screen score `-5.47`).
  - Distances from `Z_0` after the final RMSNorm: NXT1 `76.9`, NXT2 `75.2`, both `73.8`; `κ = 0.831`; non-additive part `78.6`, of which `21.3` lies outside the plane of the two single responses.
  - Boltzmann-weighted `Φ`: NXT1 `-0.293`, NXT2 `0.263`, both `0.140`; `Δ²Φ = 0.171`.
  - Particle equilibria differ by at most 0.25 in the plane, against distances near 75.
  - Default-setting score `2.532`, the median of the 21 SL pairs; rank 63 of 447 pairs.
- All held-out `A549` pairs of `chou2025`: 21 SL, 343 neutral, 83 buffering; AUROC of SL against the rest 0.838 at default settings.
- Terminal drift MSE at `S = 1` for `K = 2, 4, 6, 8, 12` (`results/principia_ttc_scaling.json`, `world_model_ks`): XS `0.3793, 0.0284, 0.0158, 0.0113, 0.0073`; S `0.1269, 0.0213, 0.0135, 0.0110, 0.0083`; M `0.2257, 0.0536, 0.0308, 0.0214, 0.0127`. Models are trained at `K = 4`.
- Cross-species AUROC of model S (`xspecies_ks`) for `K = 2…12`: `S = 1` `0.6758 → 0.6829`; `S = 4` `0.6759 → 0.6830`; `S = 8` `0.6758 → 0.6831`.
- Figure 1 on-screen strings: `Principia`, `S particles`, `× K steps, same weights`, `Gene A`, `Gene B`, `Cell line X0`, `Gene encoderfeature fusion, dosage FiLM`, `Cell encoderM slots, FiLM by X0`, `dosage`, `uA`, `uB`, `Symmetriccomposition`, `uAB`, `one rolloutper operator u`, `Pclamp`, `uk`, `⋯`, `Z0`, `S particlesZ0 + τ0εs`, `Z(0)s`, `Block 1`, `Attention ⊙ entropy gate`, `SwiGLU`, `Pull toward Z0`, `Block 2`, `Block L`, `(τk/√K) εk`, `Z∗s`, `Query readout⟨h(Z∗, Z0), q⟩`, `Survival ΦΦ(Z∗, Z0)`, `query q`, `Expression,traits`, `Pair featuresΔ2Φ, κ from A, B, A + BBoltzmann mean over S`, `Pair head`, `SL`, `0`, `Buf`, `Cell block`, `Zin`, `RMSNorm, AdaLN`, `AttentionK, V from [Pclamp; h]`, `Entropy gateH(A) → prec`, `WO`, `SwiGLUW3(SiLU(W1h) ⊙ W2h)`, `Z + β0(Z0 − Z)`, `Zout`, `sc1, sh1`, `rsg1`, `sc2, sh2`, `rsg2`, `β0`, `Noise schedule, K = 4`, `0.005`, `0.01`, `0.015`, `1`, `2`, `3`, `4`, `step k`, `noise s.d.`, `τ0`, `τk/√K`
- Figure 2 on-screen strings: `One held-out pair: NXT1 and NXT2 knocked out in A549 cells, measured synthetic lethal`, `All held-out pairs of the screen; test-time compute`, `Equilibria in the response plane`, `Z0`, `NXT1`, `NXT2`, `both`, `additive`, `non-additive part`, `θ`, `κ = cos θ = 0.83`, `25`, `Relaxation over steps`, `1`, `2`, `3`, `4`, `10−2`, `102`, `step k`, `mean squared change`, `Survival readout`, `−0.2`, `0`, `0.2`, `survival potential Φ`, `ΦA + ΦB`, `Δ2Φ0.17`, `Pair head`, `Δ2Φ, κ, …`, `score 2.53`, `Held-out A549 pairs`, `−2`, `predicted SL score`, `SL(n = 21)`, `neutral(n = 343)`, `buffering(n = 83)`, `NXT1–NXT2`, `AUROC, SL vs rest: 0.84`, `Test-time steps`, `6`, `8`, `12`, `0.01`, `0.1`, `steps K`, `terminal drift`, `trained at K = 4`, `XS`, `M`, `S`, `Test-time particles`, `0.676`, `0.68`, `0.684`, `AUROC, cross-species`, `S = 1, 4, 8(overlapping)`
