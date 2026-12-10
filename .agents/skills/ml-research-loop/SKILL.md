---
name: ml-research-loop
description: Discipline for running real ML experiments and avoiding proxy reward hacking, gate-check theater, and idle GPUs. Use whenever planning, launching, or reviewing model training in Principia or any ML repo.
---

# ML Research Loop

Please keep every work cycle centered on training and evaluating real models that improve genuine generalization, rather than maximizing internal check counts or polishing single-seed noise.

## Hard Rules

1. **Train first, check fast.** CPU checks exist only to catch NaNs, data leaks, and shape bugs in under 60 seconds. Passing a check script is step zero, never a milestone or deliverable.
2. **Audit parameter balance before scaling.** Every training run must record `encoder_params`, `core_params`, `head_params`, and `peak_vram` in `$UR_METRICS`. If scaling up adds more parameters to input projections than to the core model, stop and fix the architecture before running a sweep.
3. **Evaluate on the tracks that matter.** Always score clinically relevant validation tracks (`human`, `xspecies`, `loao`) alongside `main`, with paired orthogroup bootstrap CIs. Never tune solely on a 2/3-yeast aggregate split.
4. **Ignore single-seed noise.** On SLB `val`, single-seed gaps under 0.04 sit inside noise. Spend GPU hours on 2-seed runs along real scientific axes (modality additions, core scale, zero-human pretraining, clean neural post-training) instead of micro-ablations.
5. **Keep the GPU moving via `ur`.** Launch all training and GPU eval through `ur submit -r gpu` so jobs stay detached and pinned to immutable snapshots. Queue the next run before writing up the last one.
6. **Seal `test` until final promotion.** Keep `--split test` untouched during development. Unlock it once at the end after an independent audit of code SHA, split integrity, and parameter accounting.
