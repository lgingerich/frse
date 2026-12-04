# AGENTS.md

`scripts/ci.sh` is what CI runs; it must pass before work is done. Rules it already enforces (lints, test layout, module tiers, dependency allowlist, spec vectors) are not repeated here.

- Ask before changing a public API or the wire format, adding a dependency, restructuring, or weakening a lint or CI check. Otherwise stay in scope and list unrelated follow-ups instead of doing them.
- Reject invalid input with a typed error where the value is constructed; never clamp, default, or repair it. Change internal semantics in place and migrate every caller; no compatibility shims.
- Untrusted bytes never panic and allocate at most `O(wire_bytes)`. Per-row calls return `RowError`, never panic. `might_contain*` pruning never returns a false negative. Every row decodes in at most one anchor hop.
- Measure a release build before optimizing. Mark a deliberate shortcut with a comment naming its ceiling.
- Before fixing a reproducible bug, add a failing behavior-named test; use property tests for parsers and round-trips.
