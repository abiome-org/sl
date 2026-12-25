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

## Workflow

- Submit GPU training and evaluation jobs through `ur` (`ur submit -r gpu`) so runs stay detached and avoid slot collisions on the GPU.
- Wait for a run with `ur wait <run>`. Do not poll with `pgrep -f <script>`: the pattern also matches the shell running the check, so it reports the job as running forever.
