# Agent Rules

- Comments should explain non-obvious decisions. Keep task history and conversations out of code and documentation. Update documentation where users need it to understand changed usage. Small features or fixes do not automatically need a headline! New documents need a clear purpose beyond recording the current task or "provenance"; never create superfluous documentation.
- Always run every test, build, or measurement needed to validate a change rather than skipping it and adding a caveat that it was not run.
- Never add any placeholder data or copy to a paper, document, or code unless specifically instructed.
- When the documentation and existing code conflict, follow the code's conventions, and in your final reply, list all the inconsistencies you found.
- New test files are opt-in. Don't create unit, integration, end-to-end, or spec files, or new test-only helpers unless the user specifically requests their creation or approves it. Assume "no" by default, and ask only when creating them has a concrete benefit. Where test creation is in scope, prefer observable behaviour rather than asserting source-code strings, implementation shapes, or simply that tests exist.
- Don't preserve backward compatibility: remove obsolete paths instead of adding compatibility layers, fallbacks, migrations, etc.
- Choose the simplest implementation that fully meets the current requirements.
- Prefer established, well-maintained libraries when they reduce overall complexity or improve reliability. Don't reimplement without a clear reason; if in doubt, ask the user.
- Never write a stopgap that only works for now and is meant to be replaced later without permission. Make architectural decisions for the long term.
- You are in command of your changes, are trusted, and have a massive degree of autonomy! These rules are designed for your, the user's, and everyone else's benefit. If you think one conflicts with a task, you can flag it to the user, but don't do this without a concrete reason.

## Principia Research & `ur` Workflow

- This repository uses `ur` for experiment branching and GPU scheduling (`ur fork`, `ur submit -r gpu`, `ur jobs`, `ur wait`, `ur save`, `ur apply`, `ur log`). Submit all GPU training and eval jobs through `ur` so runs stay detached, pinned to an immutable code snapshot, and free of slot collisions on the RTX 3090.
- The goal is a scientifically honest, clinically relevant synthetic lethality model that generalizes OOD (`human`, `xspecies`, `loao`, alongside `main`), transfers even with zero human pretraining data, learns from non-SL biological modalities, and scales cleanly with model and data size.
- Train the actual model instead of optimizing proxy checks. CPU checks exist to catch NaNs, leaks, and shape bugs quickly; passing a gate check is step zero, never the deliverable.
- Always report `encoder_params`, `core_params`, `head_params`, and `peak_vram` alongside metrics (`$UR_METRICS`). If scaling up adds capacity to input projections instead of the world-model core, fix the architecture before running a sweep.
- Single-seed `val` differences under `0.04` sit inside noise. Spend GPU budget on 2-seed comparisons along real scientific axes (modality additions, core scale, zero-human transfer, clean neural post-training) rather than chasing micro-ablations on `main/val`.
- Keep `--split test` sealed until the final locked promotion pass. Never evaluate on `test` during model or hyperparameter selection.
