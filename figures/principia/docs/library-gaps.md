# Library Gaps (`engine/lib.js` & `engine/cs.js`)

> This document describes the archived particle-based schematic. For the current model, see [Principia architecture](facts.md).

No custom parts module (`figure/parts.js`) was required; the entire schematic was built directly with `engine/cs.js` (`D.box`, `D.link`, `D.route`, `D.wire`, `D.bus`, `D.residual`, `D.opNode`, `D.ellipsis`) and `engine/lib.js` (`L.rect`, `L.text`, `L.circle`, `L.line`, `L.path`, `L.smooth`, `L.polygon`, `L.linearGradient`).

## Minor observations / potential future helpers
1. **`D.box` internal vertical sub-band helper:** Multi-band module cards (e.g., an attention sub-band stacked over an FFN sub-band inside a rounded block outline) had to be composed from `L.rect` + `L.text` calls. A compact `D.splitBox(p, x, y, w, bands, opts)` helper in `engine/cs.js` would streamline repeated transformer/world-model blocks.
2. **Linux long `TMPDIR` handling in `tools/lib/cdp.mjs`:** When an outer harness sets `TMPDIR` to a deep directory (>90 chars), Chromium aborts with `Socket path too long` on `SingletonSocket` because `mkdtempSync(join(tmpdir(), 'schem-cdp-'))` exceeds the 108-byte Unix socket limit. Falling back to `/tmp` when `tmpdir().length > 60` inside `cdp.mjs` would prevent silent headless startup timeouts.
