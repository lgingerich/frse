# Tiger Style remediation tracker

Work list for bringing `crates/frse` and `crates/frse-arrow` in line with
[TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md).
Every finding from the Dec 6, 2026 audit is an item below.

- **Baseline:** commit `b29d4ab` (Dec 6, 2026). Line numbers are as of that commit and will drift;
  find code by the symbol name, and treat the line number as a hint.
- **Paths** are relative to `crates/frse/src/` unless they start with `frse-arrow/` (meaning
  `crates/frse-arrow/src/`) or `crates/`/`docs/`.
- **Scope audited:** library code only (`src/`, excluding `#[cfg(test)]` modules). Tests, benches,
  fuzz targets, and the Python reference are not yet audited; see [Not yet audited](#not-yet-audited).

## How to use this file

1. Work top to bottom. Phases are ordered so that later phases build on earlier ones: bugs first,
   then assertions (which make later refactors safe), then the type, naming, and shape refactors
   that churn the most lines.
2. **Commit granularity:** group work into cohesive thematic commits (~25–40 commits total, not one
   commit per item). Each phase lists a suggested commit split (typically 1–4 commits per phase;
   file-wide sweeps are batched by subsystem: `util`, `codecs`, `block`, `frse-arrow`). Put the
   covered item IDs or range in the commit subject or body, e.g.
   `fix(frse): enforce wire and encoder invariants [P1.01-P1.03]`.
3. When an item is done, tick it and append the short commit hash: `- [x] **P1.03** ... (a1b2c3d)`.
   Multiple items may share one commit hash. If an item turns out wrong or not worth doing, tick it
   and write `WONTFIX: <reason>`.
4. Each piece of work has one canonical item ID. Cross-references in other phases are informational
   and do not have duplicate checkboxes.
5. New findings discovered while working go into the matching phase with the next free ID. Never
   renumber existing IDs.
6. For a reproducible bug, write the behavior-named regression test before the fix (`AGENTS.md`).
7. Every commit runs the `AGENTS.md` verification commands. Performance-sensitive items (Phase 10,
   and any assert added inside a SIMD kernel or per-row loop) need a release-with-symbols bench
   before and after; note the numbers in the commit message.
8. Update the [Progress metrics](#progress-metrics) table at the end of each phase.

## Agreed policy

These decisions are finalized where Tiger Style and this repo's rules meet. Apply them without
re-asking.

| Topic | Rule |
|---|---|
| `usize` & target width | Require 64-bit `usize` (`const _: () = assert!(usize::BITS >= 64)`). `usize` is fine for locals, parameters, slicing, and indexing, and **never in a struct field we define** (use `u8`–`u64`). |
| Assertions | Internal invariants (programmer errors) get always-on `assert!` or `.expect("why")` with a message saying why the property must hold. Remove `expect_used = "warn"` from `Cargo.toml`; keep `unwrap_used = "warn"`. Untrusted or caller input keeps returning typed errors, never a panic. |
| `debug_assert!` | Only for checks that cost O(n) or more on a hot path; each one carries a comment saying why it is debug-only. |
| Overflow checks | Keep `[profile.release]` at default (`overflow-checks = false`) since Cargo ignores library profiles in downstream builds and benchmarks should match real consumer builds. Rely on compiler `overflow-checks = true` in `dev` (`cargo test`) and `fuzz/Cargo.toml` (`cargo fuzz`), plus `checked_*` / always-on invariant `assert!` at boundaries. |
| Silent fallbacks | `unwrap_or`, `saturating_*`, `.ok()`, `let _ =`, and `.max(1)` used to paper over an invariant are replaced by an assert (invariant) or a typed error (input). Each one that stays gets a comment saying why the fallback is the correct behavior. |
| Casts | Retype first. Where a `Result` already exists, use `try_from(..)?`. Otherwise, use one panicking helper that asserts the value fits (or a single `u64 -> usize` helper backed by the 64-bit const assert). No silent `as` truncation. |
| Allocation | Tiger's "static allocation at startup" applies to hot paths only (per-row and per-word loops, and per-call scratch on query paths). Owned outputs and encode-time sample buffers are acceptable. |
| Padding contract | Bulk decode (`decode_all_into`) zeroes `output[total_raw_bytes..+DECODE_BUFFER_PADDING]`. Single-row decode (`decode_row_into_slice`) documents `[len..+DECODE_BUFFER_PADDING]` as undefined SIMD scratch space. |
| Control flow | Split complex compound `if` conditions (`&&`/`||` mixing unrelated checks). Keep Rust-idiomatic `else if` chains (avoids `clippy::collapsible_else_if`) and early-return `if !` guard clauses; every `if`/`else if` chain ends in a considered `else` or becomes an exhaustive `match`. |
| Function shape & lints | Max 70 lines (`too-many-lines-threshold = 70`), max 6 parameters (`too-many-arguments-threshold = 6`). Enable `clippy::shadow_unrelated` (not `shadow_reuse`). Audit `integer_division` in P4.03; do not enable it workspace-wide. |
| Public API | Not live. Breaking renames and signature changes are allowed and expected. |
| Naming | Qualifier last (`rows_max`, `BLOCK_ROWS_MAX`, `value_min`). No abbreviations except `len` (Rust std vocabulary). |

## Progress metrics

Baseline is commit `b29d4ab`. "Target" is the end state. "After P1" is `main` after the Phase 1
commits, measured with the commands below; the function-length, parameter, `shadow_reuse`, and library
long-line rows re-measure at `b29d4ab` as 58 / 43 / 50 / 107 with these exact commands, so compare
"After P1" against those rather than the original Baseline column for those rows. "—" means not
re-measured. "After P2" is commit `82baf60`. Its assert count leaves out `const` asserts; the same
script counts 23 at the After-P1 commit. The new `MAX_*` constant is `MAX_SYMBOLS_DEFAULT`, named to
match `MAX_SYMBOLS_RANGE` and left for Phase 5. "After P3" is commit `af5be1b` (P1.23 and Phase 3),
measured the same way; its fallback rows count code sites only (two doc comments that mention `.ok()`
are left out), and every remaining site carries a comment or propagates with `?`. "After P4" is
commit `956f6ce` (Phase 4), measured the same way; the struct count uses a script that scans
`struct`/`enum` bodies outside test modules, and the new `#[allow]` is `f64_to_usize`'s cast.
"After P5" is `main` after the Phase 5 commits (through the tracker commit), measured the same
way; the same long-line command gives 111 at the pre-P5 commit `0e97642`. The `MAX_*` regex also
matches qualifier-last names with a suffix, so its 16 hits are all `SYMBOLS_MAX_RANGE` and
`SYMBOLS_MAX_DEFAULT`; the remaining `max_*` hits quote the `WIRE_FORMAT.md` field `max_len`.
"After P6" is `main` after the Phase 6 commits (through the tracker commit), measured the same
way. The two `usize`-field structs are new findings (P4.10) that P4.01 missed, not regressions;
the `#[allow]` count is unchanged.
"After P7" is `main` after the Phase 7 commits, the deferred P2.09 `codecs`/`block` passes, and
P4.10/P6.12/P6.13 (through the tracker commit), measured the same way. The assert script (test
modules cut at `#[cfg(test)]\nmod`) counts 259 (4 debug-only) + 33 `.expect` at the pre-P7 commit
`56c6568`. The two remaining `#[allow]`s are `f64_to_usize`'s cast and the frse-arrow one.
"After P8" is `main` after the Phase 8 commits and P6.14/P6.15 (through the tracker commit),
measured the same way (the control-flow rows count lines in library code above `#[cfg(test)]`).
The same commands give 156 / 68 / 100 at the pre-P8 commit `1abd58e`. `if !` is flat: guards
removed or flipped to positive `if`/`else` were offset by new early-return guards on named
predicates (`if !any_candidate`, `if !byte_allowed`, `if !(range).contains(..)`). The remaining
compound `if` lines are 2-term guards, commented short-circuit bounds checks or prefilters, and
commented hot-path guards kept as they are (radix nibble SIMD tails, mini-block word path).
"After P9" is `main` after the Phase 9 commits (through the tracker commit), measured the same
way. The shadowing row counts warnings by lint name (`shadow_unrelated` / `shadow_reuse`) in
`--lib` code; the same count is 6 / 65 at the pre-P9 commit `0d27bb8`, and `--all-targets`
`shadow_unrelated` went 38 -> 0 (P9.05). The function-length count was not re-measured after P7;
the six functions over 70 lines came back after P7 and were already there at `0d27bb8` (P7.05).
`if !` is up 2 from `needle_len > 0` becoming `!needle.is_empty()`.
"After P10" is `main` after the Phase 10 commits and P7.05 (through the tracker commit). The assert
row comes from a script that stops each file at its first `#[cfg(test)]` and skips comment lines and
`const _` asserts. It is not comparable with the After-P7 count; the same script gives 358 + 32
`.expect` at the pre-P10 commit `995cd8a`. With the `metrics.sh`-style greps, the other rows read
the same at `995cd8a` except: `else if` +1 (the extracted `symbol_row_nfa_verdict` ends in `else`),
library long lines +1 (a re-indented `.expect` message), and no added `#[allow]`. The
`max_*`/`MAX_*` rows were not re-measured, since the deduplicating greps used here do not match
the earlier method. The `saturating_*` and integer-division rows are plain counts with the listed
commands.
"After P12/13" is `main` after the Phase 12 and 13 commits (through the tracker commit), measured
with the same scripts as After P10. Every library and test line now fits 100 columns, and the
`line_width` integration test keeps it that way. The same scripts give the same counts at the pre-P12
commit `129c098` except: `if` lines with `&&`/`||` -1 (`packed_u8_group_eq_mask` was extracted to keep
`filter_id_eq_whole_dictionary_u8` under 70 lines), and integer divisions +1 (the new
`BIGRAM_FILTER_BITS / 64` array length). The assert script counts 364 at `129c098` as well, so the
After-P10 value of 359 came from a slightly different script. The `#[allow]` and `max_*`/`MAX_*`
rows were not re-measured: the deduplicating greps used here do not match the earlier method.
"Final" is commit `b0f1ef9` (P2.10 and P14.01), measured with the same scripts as After P12/13.
The clippy rows now come from plain `cargo clippy` (P14.01 turned the lints and thresholds on in
`Cargo.toml`/`clippy.toml`, and P14.02 deleted `.clippy-strict/`); `integer_division` and
`shadow_reuse` are still passed with `-W` for the audit only. The assert row is +1 from P2.10. The
`usize`-field struct is `Radix64Estimate` (P4.11, added by P7.01). The deduplicated naming greps
list 3 names each: `max_len` (quoted wire-spec field) and the `min_slice`/`max_slice` locals in
`block/query/prune.rs` (P5.07); `SYMBOLS_MAX_RANGE`/`SYMBOLS_MAX_DEFAULT` (qualifier-last, matched
by the regex) and `MAX_INLINE_VIEW_LEN` (quotes `arrow_data`'s constant in a doc comment).
"Cleanup" is `main` after the post-audit cleanup commits (P4.07, P4.11, P5.07, the P2.09
`config.rs`/`errors.rs` rows, and P10.10, through the tracker commit), measured with the same
scripts as Final. The assert row is +1 from P4.11 (`collect_aligned_chunks` asserts a full spread
sample). The struct script now finds no `usize` field, including `Range<usize>`. The naming
greps list only `max_len` (quoted wire-spec field) and the same 3 constant names as Final.

| Metric | Baseline | After P1 | After P2 | After P3 | After P4 | After P5 | After P6 | After P7 | After P8 | After P9 | After P10 | After P12/13 | Final | Cleanup | Target | How to measure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Runtime asserts in library code | 6 (5 debug-only) | 22 (6 debug-only) + 11 `.expect` | 136 (4 debug-only) + 19 `.expect` | 149 (4 debug-only) + 30 `.expect` | — | — | — | 463 (3 debug-only) + 35 `.expect` | — | — | 359 (3 debug-only) + 33 `.expect` | 364 (3 debug-only) + 33 `.expect` | 365 (3 debug-only) + 33 `.expect` | 366 (3 debug-only) + 33 `.expect` | ≥ 2 × non-trivial fn count, on average | `grep -rcE '\b(debug_)?assert(_eq\|_ne)?!'`, excluding test modules |
| Library functions | 758 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | |
| Functions over 70 lines | 68 | 57 | 61 | 61 | — | — | 56 | 0 | — | 6 (P7.05) | 0 | 0 | 0 | 0 | 0 | `cargo clippy -p frse -p frse-arrow --lib` (on since P14.01) |
| Functions with ≥ 7 parameters | 26 | 43 | 43 | 43 | — | — | 0 | 0 | — | 0 | 0 | 0 | 0 | 0 | 0 | `cargo clippy -p frse -p frse-arrow --lib` (on since P14.01) |
| Structs with `usize` fields | 25 | — (P4.01) | — | — | 0 | — | 2 (P4.10) | 0 | — | — | — | — | 1 (P4.11) | 0 | 0 | P4.01 list |
| Possibly truncating, wrapping, or sign-losing casts | 269 | 266 | 261 | 260 | 0 | — | 0 | — | — | 0 | 0 | 0 | 0 | 0 | 0 | `cargo clippy -p frse -p frse-arrow --lib` (on since P14.01) |
| Integer divisions without stated intent | 57 | 57 | — | — | 62 (audited) | — | — | — | — | — | 56 | 57 | 57 | 57 | 0 (audited in P4.03) | `-W clippy::integer_division` |
| Shadowed bindings (`unrelated` / `reuse`) | 6 / 44 | 6 / 47 | — | — | — | — | — | — | — | 0 / 44 | 0 / 44 | 0 / 44 | 0 / 44 | 0 / 44 | 0 / confusing sites cleaned | `clippy::shadow_unrelated` on since P14.01 (`-W clippy::shadow_reuse` for audit only) |
| `if` lines with `&&` or `\|\|` | 185 | 186 | — | — | — | — | — | — | 124 | 124 | 124 | 123 | 123 | 123 | Only commented short-circuit bounds checks or simple 2-term guards | P8 table |
| `else if` | 75 | 75 | 76 | 76 | — | — | — | — | 46 | 46 | 47 | 47 | 47 | 47 | Every chain ends in a considered `else` (or `match`) | P8 table |
| `if !` | 105 | 105 | — | — | — | — | — | — | 100 | 102 | 102 | 102 | 102 | 102 | Early-return guards and justified checks only | P8 table |
| `saturating_*` calls | 37 | 37 | 36 | 11 (all commented) | — | — | — | — | — | — | 7 | 7 | 7 | 7 | Each one commented, or 0 | P3 list |
| `unwrap_or*` / `.ok()` / `let _ =` | 40 | 33 | 32 | 23 (all commented or `?`) | — | — | — | — | — | — | 24 | 24 | 24 | 24 | Each one commented, or 0 | P3 list |
| Bare `unreachable!()` (no message) | 22 | 22 | 0 | 0 | — | — | 0 | — | — | 0 | 0 | 0 | 0 | 0 | 0 | `grep -rn 'unreachable!()'` |
| Lines over 100 columns (library) | 112 (99 comments, 13 code) | 107 | 108 | 106 | — | 84 | 82 | — | — | — | 76 | 0 | 0 | 0 | 0 | `awk 'length > 100'` |
| Lines over 100 columns (tests) | 71 | 71 | 71 | 71 | — | 70 | 70 | — | — | — | 70 | 0 | 0 | 0 | 0 | Same |
| Qualifier-first `max_*`/`min_*` identifiers | 50 | 48 | — | — | — | 4 (all wire-spec `max_len` in `detail:` strings) | — | — | — | — | — | — | 2 (P5.07) + 1 wire-spec `max_len` | 0 + 1 wire-spec `max_len` | 0 | `grep -oE '\b(max\|min)_[a-z0-9_]+'` |
| Qualifier-first `MAX_*`/`MIN_*` constants | 15 | 15 | 16 | 16 | — | 0 (the regex reports 16, all `SYMBOLS_MAX_RANGE` / `SYMBOLS_MAX_DEFAULT`) | — | — | — | — | — | — | 0 (the regex reports 3: two qualifier-last names and a quoted Arrow constant) | 0 (the regex reports the same 3) | 0 | `grep -oE '\b[A-Z0-9_]*(MAX\|MIN)_[A-Z0-9_]+'` |
| `#[allow(..)]` in library code | 3 | 3 | 3 | 3 | 4 | 5 (unchanged; the command counts 5 at `0e97642`) | 5 | 2 | — | — | 2 | — | 0 (`f64_to_usize` uses `#[expect]`) | 0 | 0 | `grep -rn '#\[allow'` |

---

## Phase 0: Setup and guardrails

*Suggested commits: 1 commit (P0.01–P0.04).*

- [x] **P0.01** Commit this finalized tracker. (7b7428c)
- [x] **P0.02** Write the agreed policy into the repo's rules and config. (7b7428c)
  - Update `AGENTS.md` ("Rust & API Rules") and Core Invariant 1 in `docs/ARCHITECTURE.md`, which
    currently says "Zero `.unwrap()` / `.expect()` in non-test library code". Rewrite it as:
    internal-invariant `assert!`/`.expect("why")` is allowed and must carry a message; untrusted
    input returns typed errors; per-row calls never panic on caller-supplied ids or buffers.
  - Remove `expect_used = "warn"` from `[workspace.lints.clippy]` in `Cargo.toml` (keep
    `unwrap_used = "warn"`).
  - Add `const _: () = assert!(usize::BITS >= 64);` in `crates/frse/src/config.rs` (replacing the
    `>= 32` check) and document the 64-bit `usize` requirement.
  - Add the cast rule and the `usize`-in-struct-fields rule from [Agreed policy](#agreed-policy).
- [x] **P0.03** Pin `debug-assertions = true` and `overflow-checks = true` in `fuzz/Cargo.toml`
  (`[profile.release]`) so fuzzing always catches integer overflow/underflow regardless of
  `cargo-fuzz` flags. Leave workspace `[profile.release]` at default (`overflow-checks = false`)
  because Cargo ignores dependency profiles for downstream consumers, and `cargo bench` should
  measure the same codegen consumers actually get. (7b7428c)
- [x] **P0.04** Add `.clippy-strict/clippy.toml` (`too-many-lines-threshold = 70` and
  `too-many-arguments-threshold = 6`) so progress metrics can be measured with
  `CLIPPY_CONF_DIR=.clippy-strict` before turning the lints on in CI. Delete it in P14.02 once the
  real thresholds match. (7b7428c) Deleted in P14.02.

## Phase 1: Latent bugs and wrong behavior

*Suggested commits: 4 commits — (1) wire/serializer bugs: P1.01–P1.03, P1.13–P1.16; (2) encoder/codec
bugs: P1.06–P1.08, P1.12, P1.18–P1.19, P1.22; (3) decode/query bugs: P1.04–P1.05, P1.09–P1.11,
P1.17; (4) `frse-arrow` errors & doc contradictions: P1.20–P1.21.*

Each item: write the regression test first (where reproducible), then fix.

- [x] **P1.01** `write_anchor_table` (front-coded raw branch) swallows errors three ways.
  - Where: `block/wire.rs:940-958`: `.ok().and_then(..ok()).unwrap_or(0)` (943-947), `if let Ok(packed)`
    with no `else` (955), and `let _ = packed.for_each_group(..)` (957).
  - Problem: on failure, the counting sink still counts `suffix_bytes` (952) while the real sink writes
    nothing, so `compressed_bytes() != to_bytes().len()` and the output is corrupt.
  - Fix: these are encoder-produced bytes, so failure is a programmer error. Replace all three
    with `expect("encoder-produced LCP stream is valid")`, or better, keep the decoded LCPs in the
    in-memory `AnchorTable` so no re-parse is needed. (e94e2d1)
- [x] **P1.02** `write_wire_body` writes `SymbolTable::empty()` when a table is required but missing.
  - Where: `block/wire.rs:383-385`. The reader rejects an empty table (`block/wire.rs:731`), so this
    "repair" produces unreadable bytes.
  - Fix: `expect("needs_symbol_table implies symbol_table.is_some()")`, or make the type carry the
    table so the `None` case cannot be built. (e94e2d1)
- [x] **P1.03** `to_bytes` never checks its documented postcondition.
  - Where: `block/wire.rs:310-320` documents `to_bytes().len() == compressed_bytes()`.
  - Fix: always-on `assert_eq!(out.len() as u64, self.wire_bytes)` before returning (O(1)). This is the
    write-side pair of the read-side `debug_assert_eq!` at `block/wire.rs:525/551`. (e94e2d1)
- [x] **P1.04** Zone-map pruning returns empty bounds on a cache/layout mismatch.
  - Where: `block/query/prune.rs:56-85` `resolve_zone_map_cache` returns `(&[], &[])` in both `else` arms
    (66, 80). Every non-empty `might_contain*` would then return `false`, wrongly pruning blocks
    that do hold the value. That breaks the ARCHITECTURE.md promise that pruning never misses a match.
  - Fix: `unreachable!("ZoneMapCache variant is built from, and must match, BlockData")`, or make the
    cache variant carry what it needs so the mismatch can't be represented. (13c6744)
- [x] **P1.05** A `selection_mask` shorter than `ceil(num_rows / 64)` silently deselects rows.
  - Where: `block/query/filter/mod.rs:63-64` (`.get(i).copied().unwrap_or(0)`), `util/bitmap.rs:128`,
    `util/bitmap.rs:141-144` (`ActiveRows::word` / `contains`). No public filter doc mentions it.
  - Fix: validate the length once at the public boundary (`ActiveRows::new`) and return a typed error
    (`RowError::BufferTooSmall`). The `filter_*` methods become fallible, which is an accepted
    breaking change. Then index directly in `word`/`contains`. (13c6744)
- [x] **P1.06** The symbol encoder uses `u16::MAX` for two meanings and never checks the codes it emits.
  - Where: `codecs/symbol/encode.rs:227, 232, 282-290`. `self.single[byte] == u16::MAX` means "byte not
    covered", and in U12 mode `pending_code == u16::MAX` means "no pending code". So an uncovered
    byte silently drops a token while `token_count` still increments; in U8 mode it emits `0xFF`.
    Coverage is checked only far away (`block/encode/residual.rs:215`, `block/encode/anchor.rs:650`,
    `block/encode/select.rs:511`). The readers reject `code >= symbol_count` (`codecs/symbol/wire.rs:252,287`).
  - Fix: make `pending_code` an `Option<u16>`, and `assert!(code < symbol_count)` in
    `push_u12_pair` and `encode_u8_with` (the write-side pair of the reader check). (6dc6655)
- [x] **P1.07** The radix encoders use `inverse[byte]` without a check.
  - Where: `codecs/radix/encode.rs:16-22, 33-36, 67-75`. `255` means "absent" and corrupts the
    neighbouring nibble or 6-bit slot. The reader checks canonical digits (`codecs/radix/mod.rs:119-179`).
  - Fix: `assert_ne!(digit, 255, "row was admitted to the alphabet")`. (6dc6655)
- [x] **P1.08** Probe loops have no fixed bound.
  - `codecs/symbol/index.rs:91` (`Short2Map::build`) and `:106` (`get`): `loop` linear probing ends only
    if an empty slot exists. Capacity is `.clamp(64, 8192)` (`:84`), and only `MAX_SYMS = 4096` keeps
    it from filling. Fix: `assert!(entries.len() < capacity)` in `build`, and probe with
    `for _ in 0..capacity` plus a post-loop `unreachable!`.
  - `codecs/symbol/train.rs:109` (`FlatPhraseSet::insert_if_new`): same unbounded probe. Also, hash `0` is
    the empty-slot sentinel, so a phrase whose hash is 0 is never deduplicated. Fix: bounded `for`,
    a load-factor assert, and a separate occupancy marker (or force hash 0 to 1).
  - `codecs/symbol/query.rs:770` (`symbol_streams_eq`): `loop` ends only because phrases are non-empty
    (checked on the wire). Fix: `assert!(common_len > 0)` per iteration, or bound the loop by
    `total_tokens * MAX_PHRASE_LEN`. (6dc6655)
- [x] **P1.09** Stale thread-local scratch may leak into decode output padding.
  - Where: `block/decode/framed.rs:1122-1129` `stitch_prefix_batch` copies 32 or 64 bytes from the reused
    `PREFIX_SYM_SCRATCH`, past `residual_len`. Tail rows go through `copy_prefix_simd` (writes nothing when
    `prefix_len == 0`, `:1549`) and 16 B symbol stores, so bytes from a previously decoded block can
    remain in `output[total_raw_bytes..+64]`, which `decode_all_into` hands back to the caller.
  - Not yet confirmed by a test. Step 1: a test that decodes block A, then block B (short trailing
    rows, prefix frame + symbol), on the same thread, and checks that B's padding holds no bytes of A.
    Step 2: fix per P11.01.
  - Step 1 done (13c6744): confirmed. `bulk_decode_padding_holds_no_bytes_from_a_previous_block` reproduces the leak (`r=QQQ` from the earlier block lands in the padding) and is `#[ignore]`d until P11.01 lands the fix; un-ignore it there.
  - Step 2 done (3df2501): fixed by P11.01's padding fill; the test is un-ignored and passes.
- [x] **P1.10** Decode results are computed and then thrown away.
  - `block/decode/columnar.rs:386-395`: the return value of `decode_whole_dictionary_range` (bytes
    written) is discarded. Assert it equals the pass-1 `total` (also see P2.04 item h).
  - `block/decode/columnar.rs:136`: pass 1 computes `total` and pass 2 produces `write_pos`, but they
    are never compared. (13c6744)
- [x] **P1.11** Some branches silently decode nothing.
  - `block/radix_residual.rs:256-271`: an `else if` chain with an implicit final `else` that writes
    nothing to `dst`. Add an explicit `else` that asserts the reason (`residual_len == 0`, or the
    exception patch comes later).
  - `block/decode/framed.rs:1533` and `block/decode/columnar.rs:181`: `if let Some(regs) = radix_regs`
    leaves row bytes undecoded when `None`. Pass the registers non-optionally from the Radix arm.
  - `block/query/filter/prefix_suffix.rs:483-492`: `let .. else { return; }` silently no-ops after the
    caller already matched `SkeletonNibble16`. Pass the destructured `SkeletonResidual` in. (13c6744) The Radix-arm registers use `.expect` on the preloaded `Option` rather than a new non-optional type.
- [x] **P1.12** The encoder hides a broken invariant behind a silent fallback.
  - Where: `block/encode/residual.rs:422-424`, which says "Unreachable since `radix64_beats_ceiling`
    matches `encode_with_pfor_exceptions`, but fall through cleanly to `Raw`".
  - Fix: `unreachable!` with that message, or have both use one shared function so they can't disagree. (6dc6655) Reachable, not unreachable: the `[0, max]` range estimate undercounted exception groups with a non-zero base, so the encoder rejected the block and the fallback emitted `Raw`. The pre-check now sizes exceptions with the writer's code; regression test `radix64_ceiling_check_agrees_with_encoder_at_every_ceiling`.
- [x] **P1.13** `util/wire.rs` packed-array writers truncate `payload_len` with `as u32`.
  - Where: `util/wire.rs:617, 655, 704`. With 2³² values the payload can exceed 4 GiB.
  - Fix: `u32::try_from(payload_len)` plus an assert (block limits make it unreachable); see also P2.04 item d. (e94e2d1)
- [x] **P1.14** `BorrowedPackedU32::get` doesn't check `idx < count`.
  - Where: `util/wire.rs:1110`. On a sparse group with `count <= 64`, `lane as u8` (`:1124`) truncates and
    returns a wrong value. With `count > 64`, `self.count - group_idx * 64` underflows. Today's callers
    (`block/block_ref.rs:576`) do check first.
  - Fix: `assert!(idx < self.count)` at the top. (e94e2d1)
- [x] **P1.15** `unpack_deltas_checked` can leave stale values in the reused group buffer.
  - Where: `util/wire.rs:827`. The `8`/`16`/`32` arms (`:844, 852, 863`) use `zip`, which stops quietly if
    `packed` is short, leaving the previous group's values in `group_buf`.
  - Fix: `assert_eq!(packed.len(), (count * bw).div_ceil(8))`. (e94e2d1)
- [x] **P1.16** `WireSink::skip_bytes` is a silent no-op for `Vec<u8>`.
  - Where: `util/wire.rs:32`. A caller that forgets to check `is_counting()` produces bytes that drift
    from the counted size.
  - Fix: move `skip_bytes` to `CountingSink` only, or assert `self.is_counting()` in the default.
    See also P6.08. (e94e2d1)
- [x] **P1.17** `decode_indices` leaves partial output on error.
  - Where: `block/decode/columnar.rs:469-481` mutates `row_offsets` while validating, so an out-of-bounds
    index returns an error after writing some output.
  - Fix: validate all indices first, then decode. (13c6744)
- [x] **P1.18** Symbol-table eviction has no postcondition.
  - Where: `codecs/symbol/train.rs:1275` `while to_drop > 0 && pos > 0`. If it exits with `to_drop > 0`,
    `symbol_count > table_cap`: indexing panics at `:1293`, or `symbol_count as u16` (`:1309`) is wrong.
  - Fix: `assert_eq!(to_drop, 0)` after the loop. (6dc6655)
- [x] **P1.19** `coprime_stride` overflows on huge inputs.
  - Where: `util/bytes.rs:46-55`. `usize::MAX` is divisible by 3 and 5, so `stride += 2` overflows
    (it panics in debug and wraps to 1 in release). Callers pass sample sizes, so this is latent.
  - Fix: assert an upper bound on `raw_stride`, and replace the `while` with
    `for _ in 0..3` plus `unreachable!` (at most 3 steps are needed). (6dc6655)
- [x] **P1.20** `frse-arrow` misclassifies errors.
  - Where: about 10 `map_err(|_| ..)` sites (`frse-arrow/lib.rs:236, 249, 285, 321, 347, 410, 429, 486`)
    discard the Arrow error and report "invalid UTF-8" as `CodecError::InvalidInput`, which is documented
    as an encode-input error. `CorruptBlock` is used for "Arrow construction failed" (`:263, 276, 296, 330`).
  - Fix: give `frse-arrow` its own error enum (`leaf -> domain -> boundary`, per AGENTS.md) that wraps
    `CodecError` and `ArrowError` with `From` impls and hand-written `Display`.
  - Blocked: `ArrowError` lives in `arrow-schema`, which `arrow-array` does not re-export, so wrapping it needs a direct `arrow-schema = "58"` dependency (already in the lockfile transitively). Needs sign-off per `AGENTS.md`.
  - (a5a1c08) Signed off; added `arrow-schema`. `FrseArrowError::{Codec, Arrow}` with `source()` chaining is returned by every `FrseBlockArrowExt` method; `encode_arrow*` keeps `CodecError` (encode fails only in the codec).
- [x] **P1.21** Documentation contradicts behavior.
  - `block/block_ref.rs` module doc (lines 5-7) and `from_bytes_checksummed` (line 130) promise a
    zero-allocation parse, but `parse_direct_borrowed_metadata` calls `Box::new` (`:761, 770, 779-780`).
    Either store the alphabets inline (`Alphabet16` is small; check `SkeletonTemplate`'s size) or fix
    the doc.
  - `frse-arrow/lib.rs:205-206, 221` claim "zero string-byte copying", but the WholeDictionary
    dictionary is copied into a new Arrow buffer on every call (`:318, 383, 459, 572`). Fix the doc,
    or fix the copy (P10).
  - Public infallible `decode_all`, `decode_row`, and `decode_range` can panic
    (`block/decode/mod.rs:197, 200, 207, 417`; `block/decode/columnar.rs:79`) and have no `# Panics`
    section. With 64-bit `usize` enforced in P0.02, `u32::MAX + DECODE_BUFFER_PADDING` provably fits
    in `usize` (const-assert it to eliminate the impossible overflow panics), and add `# Panics` to
    any public function that can still panic. (26b5e3c) Fixed the docs (no inline alphabets); decode overflow panics replaced by a const assert.
- [x] **P1.22** The radix sample size can silently disagree with the sample count.
  - Where: `block/encode/select.rs:813`. `sample_valid_len = sample.radix.rows.len()` sits next to
    `sample.sampled_valid`, and the two diverge after the radix backfill. Find out which one the
    estimators should use, add a regression test if this changes mode selection, then keep one. (6dc6655) Investigated, not a bug: `sampled_valid` pairs with `unique_rows` (chunk rows, WholeDictionary fast path) and `radix.rows.len()` is the post-backfill set the estimators mine and evaluate. Both are right for their row sets; documented both instead of merging.

- [x] **P1.23** `estimate_packed_u32_range` (`util/wire.rs`) is documented as a "conservative/exact"
  upper bound, but a 64-value group whose local minimum is non-zero and whose local range needs the
  full bit width costs up to 4 base bytes more than the `[min_val, max_val]` estimate (found in P1.12).
  Remaining callers are mode-selection estimators (`block/encode/select.rs`). Fix the doc to say
  "estimate", or make it a true upper bound if a caller relies on it being one. (aace714) Now a
  true, tight upper bound: each group is charged its worst local minimum (`min_val` or a base-width
  tier start inside the range). Regression test
  `packed_u32_range_estimate_is_an_upper_bound_on_written_bytes`. No caller change; compression
  ratios and selected modes are unchanged on official_synth.

## Phase 2: Assertions

*Suggested commits: 5–6 commits — (1) P2.01–P2.03 (`debug_assert!` and const asserts/constants);
(2) P2.04–P2.08 (pair assertions, preconditions, exhaustive matches, `# Panics` docs);
(3–6) P2.09 batched by subsystem (`util`, `codecs`, `block`, `frse-arrow`). Note: you may run P2.09
after P6/P7 so assertions added to split functions aren't churned twice.*

Tiger target: an average of 2 or more assertions per non-trivial function, covering arguments,
return values, invariants, and both the positive and negative space (do not pad trivial 1-line
getters). Do the specific items first, then the per-file density pass (P2.09).

- [x] **P2.01** Make `debug_assert!` always-on, or justify it. (492170a)
  - [x] `codecs/symbol/index.rs:178`: compound and debug-only. Split into
    `assert!(bucket_count.is_power_of_two())` and `assert!(bucket_count >= 64)`.
  - [x] `codecs/mini_block.rs:975` `debug_assert_eq!(packed_offset, raw_packed.len())`: this is on the
    untrusted parse path, so turn it into a typed `CodecError`.
  - [x] `util/wire.rs:501`: runs once per 64 values, so make it `assert_eq!`.
  - [x] `block/decode/mod.rs:456` `debug_assert_eq!(written, residual_len)`: single-row path, so make
    it `assert_eq!`.
  - [x] `block/wire.rs:525, 551`: O(wire) recomputation, so keep it debug-only with a comment saying why.
- [x] **P2.02** Fix the compile-time asserts. (492170a)
  - [x] Split the compound const asserts: `config.rs:64` (`STREAM_BATCH_ROWS > 0 && ..`), `config.rs:65`,
    `config.rs:69-72`.
  - [x] `config.rs:63` asserts `DECODE_BUFFER_PADDING >= 64` against its own literal. Keep the meaningful
    use-site asserts (`codecs/symbol/mod.rs:56`, `block/decode/framed.rs:23`,
    `block/decode/whole_dictionary.rs:12`), and delete this one or say what property it guards.
- [x] **P2.03** Add missing compile-time asserts and named constants. (492170a)
  - [x] `config.rs:98-105`: assert the default `max_symbols` (4096) and `train_rounds` (4) are inside
    `MAX_SYMBOLS_RANGE` / `TRAIN_ROUNDS_RANGE`.
  - [x] PrefixDictionary cardinality: name the 255 cap once (e.g. `PREFIX_DICTIONARY_PREFIXES_MAX`).
    It is used as a comment at `block/encode/anchor.rs:474` (relied on by `idx as u8` at 479, 483, 515),
    as a literal at `block/encode/select.rs:1012`, and as `> 256` at `block/wire.rs:1155`. Add a runtime
    `assert!(sorted_prefixes.len() <= ..)` and assert that every prefix is non-empty.
  - [x] `block/encode/select.rs:958-996`: `row[0..4]` (964) and `depth - 4` (996) depend on `min_len >= 4`.
    Make it a const with `const _: () = assert!(..)`.
  - [x] Residual padding is the literal `32` (`block/wire.rs:1347`; `block/encode/residual.rs:390, 432, 451`),
    while anchors use `DECODE_BUFFER_PADDING = 64`. Name it (e.g. `RESIDUAL_PADDING_BYTES`) and
    const-assert it against the widest SIMD store used on residuals.
  - [x] `STRIDE8_ROWS = 8`: the literal `8` and `>> 3` / `& 7` appear at `block/mod.rs:793, 828`;
    `block/wire.rs:277, 882`; `block/encode/anchor.rs:366, 375`; `block/encode/select.rs:97, 122`;
    `block/decode/framed.rs:328, 368`; `block/query/filter/compare.rs:308`;
    `block/query/filter/prefix_suffix.rs:100`.
  - [x] The 4-byte packed-array payload-length header is a bare `4 +` repeated 6 times in `util/wire.rs`.
    Name it.
- [x] **P2.04** Pair assertions: check on the write side the same rules the reader enforces. (637e88c)
  - a. `to_bytes` length: covered by P1.03.
  - [x] b. Byte totals in the encoder. `block/encode/anchor.rs:271-302` accumulates `running_bytes` with
    unchecked `+=`, while the reader (`block/wire.rs:742-861`) recomputes it with `checked_add`. Assert
    `running_bytes == total_raw` after the loop, and assert `row_out_offsets.last() == total_raw_bytes`
    in `finish_direct` and `encode_stride8_prefix`.
  - [x] c. Packed groups. `write_packed_group` (`util/wire.rs:509`) asserts none of the canonical-form
    rules that `parse_group` (`:775`) and `unpack_group_checked` (`:899`) enforce. Extract one
    `sparse_is_canonical(..)` predicate (today written as a 4-term `&&` at `:527-530` and a 4-term
    `||` at `:788`). The writer asserts it and the reader errors on it. Also assert in the writer:
    `1 <= vals.len() <= 64`, that `min_val`/`max_val` are the actual min and max, and `bw <= 32`.
  - [x] d. `write_packed_*` (`util/wire.rs:591-716`): assert the sink grew by exactly
    `4 + payload_len` bytes.
  - [x] e. Symbol table writer. `build_final_table` (`codecs/symbol/train.rs:1285-1311`) and
    `SymbolTable::write_wire` (`codecs/symbol/wire.rs:102`) should assert the reader's rules
    (`codecs/symbol/wire.rs:131-177`): U8 has at most 256 symbols, at most 4096 overall, no
    zero-length phrase, and `max_len` equals the real maximum.
  - [x] f. `SkeletonTemplate::from_parts` (`codecs/radix/mod.rs:325`) should assert the reader's rules
    (`:373-396`): `total_len` in `1..=64`, no `const_mask` bits past `total_len`, and `var_len > 0`.
    Discovery passes `len as u8` (`codecs/radix/encode.rs:611`).
  - [x] g. `MiniBlockIds::encode` (`codecs/mini_block.rs:530`) should assert `id < distinct` for every
    id, which `read_wire` checks.
  - [x] h. Decode-side totals.
    - `block/decode/columnar.rs:136`: `write_pos == total` (covered by P1.10).
    - The `whole_dictionary` decode should return its final `write_pos`, and
      `block/decode/mod.rs:149-160` should assert it equals `total_raw_bytes`. Today
      `offsets_slice[num_rows] = total_raw_bytes` is written before the decode and never checked.
    - `block/decode/framed.rs` quarter hand-offs: assert
      `pos_k == row_out_offsets[row_k] - quarter_k.base` where the 4-way loops hand over to the tail
      loops (`:1008` → `:1446` and `:1313` → `:1446`).
  - [x] i. Arrow offsets. `u32_offsets_to_i32` (`frse-arrow/lib.rs:620`) is safe only if
    `offsets.last() == data_len`, so assert it. Do the same at `:314` against
    `dictionary_data().len()`. `extract_arrow_validity` (`:594`): assert `nulls.len() == len`.
- [x] **P2.05** Preconditions and loop progress. (637e88c)
  - [x] `block/mod.rs:302-350` `unpack_ids_range`: assert `take > 0` after line 306 (the loop only
    progresses if it is).
  - [x] `block/encode/anchor.rs:477-484`: assert `idx` advanced, or rewrite with
    `chunk_by(|a, b| a[0] == b[0])`.
  - [x] `block/encode/select.rs:989`: the `while let .. stack.last()` pop loop. Add a comment stating its
    bound (≤ `sample_len` pushes).
  - [x] `block/decode/framed.rs:1315` `decode_prefix_symbol_batched`: assert
    `batch_end >= row` and that total rows strictly increase on each iteration.
  - [x] `block/radix_residual.rs:167-182`: assert `dst.len() >= residual_len + 32`. Done as
    `>= residual_len`: exact single-row decode passes an exact-size `dst`, so `+ 32` only keeps a row on
    the SIMD store path. The docs on `decode_row_simd` and `decode_nibble16_simd` now say so.
    `PackedResidual::row_eq` (`:418`) and `row_matches_suffix` (`:458`): assert the caller's
    `remaining` / `start_offset` length checks.
  - [x] `block/mod.rs:1055` `valid_count = num_rows - null_count`: assert `null_count <= num_rows`
    wherever a block is constructed (`finish_direct`, `encode_*`, and the wire reader).
  - [x] `block/query/filter/compare.rs:507, 562`: `bound[0]`, so assert `!bound.is_empty()`.
  - [x] Skeleton row buffers `[0u8; 64]` assume `total_len <= 64`: `block/query/filter/compare.rs:582`,
    `block/query/filter/prefix_suffix.rs:406, 498`, `block/query/filter/contains.rs:304`. Assert it.
  - [x] `block/query/filter/whole_dictionary.rs:34, 166-167, 240-241`: `as u8` truncation of
    `target_id` / `lo` / `hi - 1` is safe only if `bit_width() == 8` implies fewer than 256 anchors.
    Assert it, or use `u8::try_from`.
  - [x] `[_; 256]` verdict tables use `.take(anchors.count())`, which silently ignores anchors past 256:
    `block/query/filter/eq.rs:118`, `block/query/filter/compare.rs:350`,
    `block/query/filter/prefix_suffix.rs:122`. Assert `count <= 256`.
  - [x] `block/decode/framed.rs:787` `offsets.as_deref().unwrap_or(row_out_offsets)`: assert that a
    prefix frame implies `Raw.offsets.is_some()`. `block/decode/framed.rs:519` (Direct+Raw ignores
    `offsets`): assert `offsets.is_none()`.
  - [x] `codecs/symbol/decode.rs:245`: assert `dst.len() >= decoded_len + 16`.
  - [x] `codecs/radix/decode.rs:210`: assert the documented buffer precondition. In
    `decode_radix64_simd` the packed-length equality is a commented `debug_assert_eq!`: always-on, it
    cost ~7% decode on `6_UuidsHashes`, and `from_bytes` derives the offsets from residual lengths. The
    buffer-bound asserts stay always-on.
  - [x] `codecs/symbol/wire.rs:219-220`: assert "payload length already verified".
  - [x] `codecs/symbol/query.rs:697, 735`: `token_end - 1` assumes `precheck` excluded empty rows.
    Assert it.
  - [x] `codecs/radix/mod.rs:58` `Alphabet::from_mask`: `&& digit < N` silently drops bytes past N.
    Assert `popcount <= N` instead.
  - [x] `util/bytes.rs:222` `find_substring_two_way`: assert `2 <= needle.len() <= haystack.len()`
    (`:224` would underflow otherwise).
  - [x] `util/bytes.rs:191` `two_way_max_suffix`: the loop condition is not monotonic. Add an iteration
    counter and assert it stays `<= 2 * needle_len`.
  - [x] `util/bitmap.rs:39` `word_tail_mask(count)`: assert `count <= 64` (larger values silently return
    `u64::MAX`).
  - [x] `util/bitmap.rs:51` `is_valid_bit` and `util/bitmap.rs:284` `copy_validity_indices`: assert
    `index < num_rows`. `is_valid_bit` has no `num_rows`, so the check sits with the owners of
    `num_rows`: `ActiveRows::contains`, the `RowSource::is_valid` impls, and `copy_validity_indices`
    (new `num_rows` parameter). `ActiveRows::contains` is a commented `debug_assert!`: always-on, it cost
    ~10% `starts_with` on `2_SortedUrls`.
  - [x] `util/bitmap.rs:83`: `saturating_sub(byte_offset)` zero-fills a short validity buffer. Assert the
    validity length once in `ActiveRows::new` (`:104`). Validity is internal, unlike the
    selection mask in P1.05. The `saturating_sub` is now plain subtraction. The length assert sits where
    validity is built (`validate_borrowed_validity`; `normalize_validity` and `from_bytes` build exact
    lengths), not in `ActiveRows::new`: there it cost ~30% `starts_with` on `7_Utf8Multibyte` through
    inlining.
  - [x] `util/wire.rs:240` `min_code_bytes` `_ => 4`: make it `3 => 4` plus `unreachable!`, and assert
    `min_code <= 3`.
  - [x] Checks that live far from their use: `block/wire.rs:1018-1019` (`anchor_count - 1`, `offsets[1]`)
    relies on the `>= 2` check at `block/wire.rs:1141`, and `block/wire.rs:596`
    `FramedLayout::residual_len` relies on `read_prefix_frame`. Assert at the use site.
- [x] **P2.06** Replace wildcard arms that hide future variants. (637e88c)
  - `_ => true` at `block/radix_residual.rs:94, 118, 142` and `block/block_ref.rs:496, 531, 563`.
    Make the matches exhaustive.
  - U12 tier dispatch `_ => MAX_SYMS` catch-alls: `codecs/symbol/decode.rs:118, 468-518, 680` and
    `codecs/symbol/query.rs:184`. Use an explicit `4096` arm plus `unreachable!` (and see P6.07).
- [x] **P2.07** `unreachable!()` without a message: make the impossible case unrepresentable, or add a reason. (637e88c)
  - [x] Filter prologue pattern `if let WholeDictionary {..} { return } let Framed{..} = .. else { unreachable!() }`
    (10 sites): `block/query/filter/eq.rs:73, 310`; `block/query/filter/compare.rs:270`;
    `block/query/filter/prefix_suffix.rs:67, 348`; `block/query/filter/contains.rs:64`;
    `block/query/filter/ascii_ci.rs:50, 156, 229`; `block/block_ref.rs:326`. Use one exhaustive `match`.
  - [x] `GroupKind::Constant(_) => unreachable!()` inside a `kind @ (Packed | Sparse)` arm (4 sites):
    `block/decode/whole_dictionary.rs:469`, `block/decode/columnar.rs:67, 117`, `block/query/scalar.rs:807`.
    Restructure the `match`, or split `GroupKind` so the packed variants are their own type.
  - [x] `block/wire.rs:926, 1161, 1457, 1539, 1553, 1607, 1634`. Several are
    `let Some(offsets) = offsets_opt else { unreachable!() }`. Have `read_residual_offsets_and_len`
    return a mode-specific enum, and pass a framed-only anchor enum to `read_anchor_table`. Done as
    reasons only. Making these unrepresentable means merging `read_residual_offsets_and_len` into
    `build_validated_residuals`; P6/P7 restructure `block/wire.rs`, so do it there.
  - [x] `block/query/filter/compare.rs:434` `CompareOp::Eq | Ne => unreachable!()` and the dead Eq/Ne
    arms in `filter_compare_inner` (`:209-214, 245-252`): give the function a narrower `RangeOp` enum.
  - [x] `codecs/symbol/query.rs:81-83, 133-135, 203-205`: `else { return true; }` handles a broken
    table-size invariant silently. Use `unreachable!` with a message, matching
    `codecs/symbol/mod.rs:251-256`.
- [x] **P2.08** Audit every remaining `panic!` for a clear message and `# Panics` doc on reachable
  public functions (`block/query/prune.rs:148`, `block/query/scalar.rs:355`, plus any decode panics
  not eliminated by the 64-bit const assert in P1.21). (637e88c) Both sites are now `.expect` with a
  message saying why the range is in bounds. No public function panics on caller input (row ids,
  ranges, selection masks and output buffers all return `RowError`), so there are no `# Panics`
  sections. The remaining panics are internal invariants with messages.
- [x] **P2.09** Per-file assertion density pass (batch by subsystem: `util`, `codecs`, `block`,
  `frse-arrow`). `util` (196e80f) and `frse-arrow` (82baf60) are done. `codecs` (5357006, 61 → 152
  asserts) and `block` (9b63649, 77 → 178) are done after Phase 7. WONTFIX rows: asserts in
  `codecs/symbol/query.rs` (even once-per-query NFA setup asserts cost 10-19% on `ct`) and in
  `block/query/filter/{compare,prefix_suffix,whole_dictionary}.rs` (entry asserts cost 9-14% on
  6_UuidsHashes `lt`) were measured as code-layout regressions and dropped; `ascii_ci.rs` is thin
  dispatch. `config.rs` and `errors.rs` sit outside the four subsystems and were checked last
  (e18c83a): neither has a runtime invariant to assert. `config.rs` holds its invariants in 14
  compile-time `const _` asserts, and its setters reject caller input with `InvalidConfig`;
  `errors.rs` is `Display`/`From` impls and constructors, and `check_range` returns a typed error
  for caller ranges. **Deferred (user
  decision): the `codecs` and `block` rows wait until Phase 7 is finished**, because P6/P7 split or
  reshape most functions in both subsystems (`block/wire.rs`, `block/decode/framed.rs`,
  `codecs/mini_block.rs`, `codecs/symbol/train.rs`, ...). P2.09 stays unticked until those rows
  are done; Phase 7 carries a reminder. P2.04–P2.07 already added the specific asserts there.
  - For each file: list each non-trivial function's preconditions, postconditions, and invariants;
    assert the positive space (what must hold) and the negative space (what must not); use the
    single-line implication form `if a { assert!(b) }`; split compound asserts. Target an average
    of ≥ 2 per non-trivial function.
  - Kernels (SIMD and per-row loops): put asserts at batch or group boundaries, not per element.
    Bench any assert added inside a loop.
  - Function counts are from the baseline (non-test).

  | Done | File | Functions | Asserts at baseline |
  |---|---|---:|---:|
  | [x] | `block/mod.rs` | 76 | 0 |
  | [x] | `util/wire.rs` | 57 | 1 |
  | WONTFIX | `codecs/symbol/query.rs` | 43 | 0 |
  | [x] | `block/wire.rs` | 37 | 2 |
  | [x] | `block/block_ref.rs` | 35 | 0 |
  | [x] | `codecs/symbol/train.rs` | 29 | 0 |
  | [x] | `block/decode/framed.rs` | 28 | 0 |
  | [x] | `block/query/scalar.rs` | 28 | 0 |
  | [x] | `codecs/radix/mod.rs` | 28 | 0 |
  | [x] | `codecs/mini_block.rs` | 26 | 1 |
  | [x] | `frse-arrow/lib.rs` | 25 | 0 |
  | [x] | `util/input.rs` | 22 | 0 |
  | [x] | `block/encode/anchor.rs` | 19 | 0 |
  | [x] | `codecs/symbol/index.rs` | 19 | 1 |
  | [x] | `util/bytes.rs` | 19 | 0 |
  | [x] | `block/decode/mod.rs` | 17 | 1 |
  | [x] | `block/radix_residual.rs` | 17 | 0 |
  | [x] | `util/bitmap.rs` | 17 | 0 |
  | [x] | `codecs/symbol/decode.rs` | 16 | 0 |
  | [x] | `codecs/symbol/encode.rs` | 16 | 0 |
  | [x] | `block/encode/residual.rs` | 14 | 0 |
  | [x] | `codecs/symbol/mod.rs` | 14 | 0 |
  | [x] | `block/encode/select.rs` | 13 | 0 |
  | [x] | `block/query/prune.rs` | 13 | 0 |
  | [x] | `codecs/radix/encode.rs` | 13 | 0 |
  | [x] | `config.rs` | 13 | 0 |
  | [x] | `codecs/symbol/wire.rs` | 12 | 0 |
  | WONTFIX | `block/query/filter/compare.rs` | 11 | 0 |
  | [x] | `block/query/filter/eq.rs` | 10 | 0 |
  | WONTFIX | `block/query/filter/prefix_suffix.rs` | 10 | 0 |
  | [x] | `block/decode/columnar.rs` | 9 | 0 |
  | [x] | `codecs/radix/decode.rs` | 9 | 0 |
  | [x] | `block/decode/whole_dictionary.rs` | 5 | 0 |
  | [x] | `block/encode/mod.rs` | 5 | 0 |
  | [x] | `block/query/filter/contains.rs` | 5 | 0 |
  | [x] | `block/query/filter/mod.rs` | 5 | 0 |
  | WONTFIX | `block/query/filter/whole_dictionary.rs` | 5 | 0 |
  | [x] | `errors.rs` | 5 | 0 |
  | WONTFIX | `block/query/filter/ascii_ci.rs` | 4 | 0 |
  | [x] | `codecs/radix/query.rs` | 3 | 0 |
  | [x] | `util/crc32c.rs` | 3 | 0 |
  | [x] | `block/query/mod.rs` | 2 | 0 |
  | [x] | `util/mod.rs` | 1 | 0 |
- [x] **P2.10** *(Found in P12)* `SymbolTable::decode_checked` (`codecs/symbol/decode.rs`) returns
  `CorruptBlock` "symbol payload decoded length does not match row length" when
  `target.len() < expected_len`. Its only caller (`block/wire.rs`, compressed anchor tables) sizes
  `target` to `expected_len + DECODE_BUFFER_PADDING`, so the branch is an internal invariant
  reported as a wire error, and its text names the wrong cause. Make it an `assert!` with a reason.
  (f062cc8) No other caller exists, so no typed error is needed. No bench: the check runs once per
  compressed anchor table at block load, not per row.

## Phase 3: Silent fallbacks

*Suggested commits: 2 commits — (1) P3.01 + P3.05–P3.09 (`saturating_*`, `.max(1)`, TLS scratch,
clamps, masks); (2) P3.02–P3.04 (`unwrap_or*`, `.ok()`, `let _ =`).*

For each site, decide: **invariant** (replace with an assert and plain arithmetic), **input**
(typed error), or **intended** (keep it, with a comment saying why).
Tick each file when every site in it is resolved.

- [x] **P3.01** `saturating_*` (37 sites). (272311a, af5be1b) 11 remain, each commented as intended.
  - [x] `codecs/symbol/query.rs:58, 556, 921`
  - [x] `codecs/symbol/mod.rs:237`
  - [x] `codecs/symbol/train.rs:1034, 1050, 1052, 1185` (`:1050-1052` are counts with no comment on how
    underflow could happen)
  - [x] `codecs/radix/decode.rs:389`: `bits_buffered.saturating_sub(6)` decodes missing input as digit 0.
    Assert `bits_buffered >= 6`.
  - [x] `util/mod.rs:24`
  - `util/bitmap.rs:83` (covered by P2.05)
  - [x] `util/input.rs:121, 239` (provably unreachable; use plain `+` with an assert)
  - [x] `util/wire.rs:340, 668`
  - [x] `block/encode/anchor.rs:123, 218`
  - [x] `block/encode/residual.rs:355`
  - [x] `block/encode/select.rs:209` (`saturating_add` on a u16 incidence counter), `574, 589, 614, 966`
  - [x] `block/decode/whole_dictionary.rs:494`
  - [x] `block/mod.rs:229` (`saturating_sub(1) as u32`), `674`
  - [x] `block/query/scalar.rs:345` and `block/query/prune.rs:138` (`row_out_offsets[..].saturating_sub(base_offset)`
    on offsets that are monotonic by invariant, which would hide corruption)
  - [x] `block/query/mod.rs:48, 71`, `block/query/filter/eq.rs:424`, `block/query/filter/contains.rs:389`
    (`row_len.saturating_add(PADDING)`: use `checked_add` plus an assert)
  - [x] `block/query/filter/contains.rs:100`
  - `block/wire.rs:940` (covered by P1.01)
  - [x] `frse-arrow/lib.rs:372, 534, 561`
- [x] **P3.02** `unwrap_or*` (16 sites). (7bed174) Invariants index or `.expect`; the radix
  half-byte reads, validity tail byte, and empty-list `max()` keep `unwrap_or(0)` with a comment.
  - [x] `codecs/symbol/train.rs:1262` `usage.get(idx).copied().unwrap_or(0)`: index directly.
  - [x] `codecs/radix/mod.rs:148, 176` `compressed.get(byte_idx + 1).unwrap_or(0)`: probably the
    intended odd-length trailing half-byte. Confirm, and comment it.
  - [x] `util/bitmap.rs:262` (`:128, 144` covered by P1.05)
  - [x] `util/input.rs:290-291` `to_usize_checked().unwrap_or(0)` / `.unwrap_or(start)`: the invariant
    is proven in `FlatRows::new`. Store the offsets already converted, or assert.
  - [x] `block/encode/select.rs:727`
  - `block/decode/framed.rs:787` (covered by P2.05)
  - [x] `block/mod.rs:710` `offsets.last().copied().unwrap_or(0)`, `858`, `1190`
  - `block/query/filter/mod.rs:64` (covered by P1.05)
  - [x] `block/wire.rs:1233` (`:947` covered by P1.01)
- [x] **P3.03** `.ok()` (9 sites). Review each one; the `?`-propagating ones are fine. (7bed174)
  All stay: `?`-propagating (`symbol/wire.rs`, `mini_block.rs`), or documented as the intended
  mapping (`ColumnOffset::to_usize_checked`, `RadixExceptions::get`).
  - [x] `codecs/symbol/wire.rs:76`, `codecs/mini_block.rs:587, 605`, `codecs/radix/mod.rs:247`,
    `util/input.rs:28, 35, 42` (`block/wire.rs:945-946` covered by P1.01)
- [x] **P3.04** `let _ =` (15 sites). (7bed174) `OnceLock::from`; single-byte insert asserted;
  `seed_single_byte_symbols` split out; validate-and-skip sites commented rather than wrapped in
  new `skip_*` helpers.
  - [x] `OnceLock::set` on a fresh lock, which cannot fail: `block/mod.rs:658, 991`;
    `block/block_ref.rs:231, 235`. Construct with `OnceLock::from(value)`.
  - [x] `codecs/symbol/train.rs:965` `let _ = scratch.dedup.insert_if_new(..)`: the first insert must
    return `true`, so assert it. `:1014`: duplicates are ignored on purpose, so add a comment.
  - [x] `codecs/symbol/train.rs:443` `let (_, _, _) = init_single_byte_generation(..)`: called only for its
    side effect. Split the function so the side effect has its own name.
  - `block/wire.rs:957` (covered by P1.01)
  - [x] `util/wire.rs:990, 1095`, `block/block_ref.rs:688, 704, 707, 708, 711, 715` (validate-and-skip
    with `?`): acceptable. Consider `skip_*` helpers so the intent is in the name.
- [x] **P3.05** `.max(1)` / `.max(1.0)` guards that hide an invariant. (272311a) Also resolved the
  unlisted sites in `codecs/symbol/train.rs`, `codecs/radix/encode.rs`, and the mini-block id
  widths (`id_byte_width`); `to_bytes` now sizes its buffer exactly.
  - [x] `block/encode/select.rs:266, 818, 864` (divide-by-zero guards)
  - [x] `util/wire.rs:381, 436` (`.max(1)` on a value that cannot be 0), `util/wire.rs:393, 447` (`.max(1.0)`)
  - [x] `block/wire.rs:313` `.max(64)` in `to_bytes` capacity (comment why)
- [x] **P3.06** Thread-local scratch borrow failures are ignored. (272311a)
  - No user callback runs while `PREFIX_SYM_SCRATCH` (`block/decode/framed.rs:51, 70-73`) or
    `SYM_SCRATCH` (`codecs/symbol/train.rs:59, 68`) is borrowed.
  - Fix: use `borrow_mut()` in `with_prefix_decode_scratch` and `with_symbol_scratch` and delete
    the silent fallback allocations; keep `try_borrow_mut()` in `release_*_thread_scratch` with a
    comment explaining it avoids double-panic if called during unwind.
- [x] **P3.07** Computed and discarded: `block/wire.rs:1504-1508` `_padded_len` is a checked add that is
  thrown away, and then `copy_padded_payload` (`:1347`) does an unchecked `len + 32`. Pass the checked
  value through. (272311a) Deleted the dead check instead: the length was read as a `u32`, so
  the add cannot overflow on 64-bit `usize` (commented in `copy_padded_payload`).
- [x] **P3.08** Clamps that are correct but unexplained: the `.min(u16::MAX)` prefix-length clamps (a
  shorter prefix is still valid) at `block/encode/anchor.rs:394` and `block/encode/select.rs:128, 138, 668, 672`.
  Add a "why" comment. (272311a)
- [x] **P3.09** `codecs/symbol/decode.rs:27-36` and `codecs/symbol/query.rs:218-221, 257` mask codes with
  `& (N - 1)` to elide bounds checks. That is fine on validated streams, but it becomes silent repair
  if any path skips validation. Trace every caller (including `FrseBlockRef::from_bytes_trusted`),
  then document the trust requirement at each mask. (272311a) Every path is validated:
  `from_bytes` runs `validate_rows_stream`, anchors use `decode_checked`, and `FrseBlockRef`
  (including `from_bytes_trusted`) reaches symbol payloads only through `as_block` -> `from_bytes`.
  Documented in the `decode.rs` module docs; each mask points there.

## Phase 4: Types

*Suggested commits: 4–5 commits — (1) P4.01 (remove `usize` from struct fields); (2–3) P4.02
(casts, batched `util`+`codecs` and `block`+`frse-arrow`); (4) P4.03 (division intent);
(5) P4.04–P4.06 (sentinels, tuples, index vs count).*

- [x] **P4.01** Remove `usize` from struct fields (agreed policy). (9acad28, 155cfd5) Every struct
  below is done, and `array_len` is deleted. Retype to the fixed width the
  domain bounds: rows are `u32` (`MAX_BLOCK_ROWS`), bytes are `u32` within a block, and `u64` when they
  can exceed 4 GiB.
  - [x] `block/decode/framed.rs:78` `Quarter`: `range`, `base`
  - [x] `block/decode/framed.rs:306` `Stride8Cursor32`: `current_group` (also P4.04: `usize::MAX` sentinel)
  - [x] `block/decode/framed.rs:342` `Stride8CursorGeneral`: `current_group`, `anchor_offset`
  - [x] `block/decode/framed.rs:1173` `StitchQuarter`: `range`, `pos`
  - [x] `block/decode/whole_dictionary.rs:15` `WholeDictionaryQuarter`: `groups`, `base`, `write_pos`, `row_index`
  - [x] `block/encode/anchor.rs:112` `WholeDictionaryDedup`: `max_anchor_len`
  - [x] `block/encode/select.rs:41` `AnchorSample`: 12 fields (`sampled_slots`, `sampled_valid`,
    `sampled_bytes`, `chunk_count`, `constant_chunks`, `unique_bytes`, `singleton_count`,
    `doubleton_count`, `singleton_bytes`, `stride8_groups`, `stride8_non_anchor_lcp`, `stride8_max_prefix_len`)
  - [x] `block/encode/select.rs:331` `ResidualEstimate`: `wire_bytes`
  - [x] `block/encode/select.rs:523` `MdlProbeContext`: `num_rows`, `row_lens_wire`
  - [x] `block/wire.rs:585` `FramedLayout`: `num_rows`
  - [x] `block/query/scalar.rs:18` `ResidualSuffixTarget::Tail`: `start_offset` (enum field)
  - [x] `codecs/mini_block.rs:209` `ParsedMiniBlockWire`: `group_count`, `id_bytes`
  - [x] `codecs/symbol/index.rs:65` `Short2Map`: `mask`
  - [x] `codecs/symbol/index.rs:152` `PhraseIndex`: `hash_mask`
  - [x] `codecs/symbol/query.rs:34` `NfaFilter`: `pattern_len`
  - [x] `codecs/symbol/train.rs:75` `FlatPhraseSet`: `mask`, `touched`
  - [x] `codecs/symbol/train.rs:176` `SymbolTrainScratch`: `pair_touched`, `symbol_slices`
    (`Vec<(usize, usize)>`, also P4.05), `next_slices`, `u8_slices`
  - [x] `codecs/symbol/train.rs:255` `TrainingRoundParams`: `max_phrase_len`, `round_cap`, `total_raw`
  - [x] `codecs/symbol/train.rs:421` `TrainContext`: `distinct_bytes`, `rounds`, `total_raw`
  - [x] `codecs/symbol/train.rs:595` `TrainingSplit`: `train_bytes`, `val_bytes`
  - [x] `codecs/symbol/train.rs:621` `SampleCollector`: `long_rows`, `taken`
  - [x] `util/bitmap.rs:96` `ActiveRows`: `num_rows`
  - [x] `util/input.rs:93` `SliceRows`: `null_count`
  - [x] `util/input.rs:174` `FlatRows`: `num_rows`, `null_count`
  - [x] `util/wire.rs:94` `WireReader`: `pos`
  - [x] `util/wire.rs:1007` `BorrowedPackedU32`: `count`
  - [x] Public API: `ArrowByteArray::array_len() -> usize` (`frse-arrow/lib.rs:57`): return `u32` or `u64`.
    Done with (c) (155cfd5): the sealed trait now has `Array` as a supertrait, so callers use
    `Array::len`.
    Skipped as a design decision (a trait method, not a struct field, so the struct count is already
    0). Options: (a) `u64`, lossless for any Arrow array; (b) `u32`, which must become fallible
    because Arrow arrays can exceed `MAX_BLOCK_ROWS`; (c) delete it from the sealed trait, since its
    one caller can use the null buffer or offsets length. Recommended: (c), else (a).
- [x] **P4.02** Casts: zero possibly-truncating, wrapping, or sign-losing `as` casts. (781abf2, adc29ac)
  0 hits remain. Helpers in `util/mod.rs`: `narrow` (asserting `try_from`), `u64_to_usize`,
  `f64_to_usize` (the one new `#[allow]`), and `low_u32` for masked bit-unpacking.
  - Baseline clippy hits per file (the `cast_possible_truncation` + `cast_possible_wrap` +
    `cast_sign_loss` command in Progress metrics). Many disappear after P4.01. Fix the rest per the
    cast rule. Because 64-bit `usize` is enforced by const assert (P0.02), route the 18
    `u64 → usize` sites through one helper (`u64_to_usize`) instead of per-site `as`.

  | Done | File | Cast hits |
  |---|---|---:|
  | [x] | `block/encode/select.rs` | 39 |
  | [x] | `util/wire.rs` | 29 |
  | [x] | `block/encode/anchor.rs` | 28 |
  | [x] | `block/decode/whole_dictionary.rs` | 23 |
  | [x] | `block/wire.rs` | 19 |
  | [x] | `codecs/symbol/train.rs` | 18 |
  | [x] | `codecs/mini_block.rs` | 14 |
  | [x] | `codecs/symbol/encode.rs` | 11 |
  | [x] | `block/query/filter/whole_dictionary.rs` | 10 |
  | [x] | `codecs/symbol/index.rs` | 9 |
  | [x] | `codecs/radix/mod.rs` | 9 |
  | [x] | `codecs/radix/encode.rs` | 9 |
  | [x] | `block/encode/residual.rs` | 7 |
  | [x] | `block/query/prune.rs` | 6 |
  | [x] | `codecs/symbol/query.rs` | 5 |
  | [x] | `block/decode/columnar.rs` | 5 |
  | [x] | `block/query/filter/compare.rs` | 4 |
  | [x] | `codecs/symbol/wire.rs` | 3 |
  | [x] | `codecs/symbol/decode.rs` | 3 |
  | [x] | `block/query/scalar.rs` | 3 |
  | [x] | `block/query/filter/prefix_suffix.rs` | 3 |
  | [x] | `block/mod.rs` | 2 |
  | [x] | `block/decode/mod.rs` | 2 |
  | [x] | `block/block_ref.rs` | 2 |
  | [x] | `frse-arrow/lib.rs` | 2 |
  | [x] | `util/crc32c.rs` | 1 |
  | [x] | `codecs/symbol/mod.rs` | 1 |
  | [x] | `block/query/filter/eq.rs` | 1 |
  | [x] | `block/encode/mod.rs` | 1 |

  Notable sites to fix on purpose, not mechanically:
  - `block/encode/anchor.rs:211` and `block/encode/mod.rs:192` `total_raw += row.len() as u32`, and
    `block/encode/residual.rs:177-180` `num_rows as u32` / `null_count as u32`: safe only because
    `SliceRows`/`FlatRows` enforce the `MAX_BLOCK_*` limits upstream. Convert once at that boundary and
    carry `u32` from there. Done: the sources carry `u32` row and NULL counts (`checked_row_count`), and
    the per-row length sites use `narrow`, which asserts the same limit.
  - `codecs/radix/mod.rs:247` `row_id as u32` in `RadixExceptions::get` could match the wrong row.
    Take `u32` in the signature.
  - `codecs/symbol/mod.rs:224`: update the stale "overflow-safe on 32-bit" doc comment now that
    64-bit `usize` is required (P0.02), and use `u64_to_usize`.
  - `codecs/symbol/train.rs:112, 846, 962` (ids `as u16`), `codecs/mini_block.rs:826, 849, 1053, 1075`,
    `codecs/radix/encode.rs:160, 176, 178, 181`, `codecs/symbol/encode.rs:187, 192` (offsets `as u32`;
    `mini_block.rs:587/605` uses `try_from` for the same job).
  - `block/decode/whole_dictionary.rs:212-215`, `block/decode/columnar.rs:98, 120, 136` (offsets `as u32`),
    `block/query/filter/compare.rs:171-172, 257-258`, `block/query/filter/prefix_suffix.rs:54-55`
    (partition points `as u32`), `block/query/prune.rs:421-422`.
  - `util/wire.rs:325, 333` (`u64 as usize`), `util/wire.rs:461, 468` (`delta as u8/u16`, relies on `bw`).
  - `frse-arrow/lib.rs:314, 626` (`as i32`; P2.04 item i).
- [x] **P4.03** Division intent (57 `clippy::integer_division` hits, plus shifts used as division). (24f68ca)
  - Rule: `div_ceil` for ceiling; `/` means floor, so add a comment where floor is surprising; for
    exact division, `assert!(x.is_multiple_of(d))` first. Shifts are allowed only for bit
    manipulation with a named `*_SHIFT` constant (e.g. `BITMAP_WORD_SHIFT`).
  - [x] `(token_idx * 3) >> 1` (U12 packing, 1.5 bytes per token): `codecs/symbol/decode.rs:340, 387,
    535, 870, 928`; `codecs/symbol/query.rs:211, 1034`; `codecs/symbol/wire.rs:295`. Use one named helper
    such as `u12_byte_offset(token_index)`. Done (`codecs/symbol/mod.rs`).
  - [ ] Stride-8 `>> 3` / `& 7`: P2.03 (`STRIDE8_ROWS`).
  - [x] Byte/bit `>> 3` / `& 7`: `util/bitmap.rs:54, 252, 301-302`; `util/mod.rs:23`; `util/bytes.rs:33`;
    `util/wire.rs:1160`; `codecs/mini_block.rs:679`; `codecs/radix/mod.rs:145`; `frse-arrow/lib.rs:608`.
    Done: `BYTE_SHIFT` / `BYTE_BIT_MASK` in `util/bitmap.rs`; the non-bit shifts became `/`.
  - [x] The rest of the 57 `integer_division` hits: run the lint and resolve file by file. 62 now
    (shifts became `/`). Floors that could surprise carry a comment; the rest are index/chunk
    math or heuristic budget fractions. The U12 quarter decoder's exact `/ 6` is commented, not
    asserted, because the assert cost ~18% on an unrelated benchmark through code layout (P4.08).
  - [x] `util/wire.rs:391` uses `ceil()` while `:396` uses `round()` on the same kind of estimate, with no
    reason given. Make them consistent, or comment why. Commented (781abf2): one partial group is
    written in whole bytes, so it rounds up; many groups average out, so they round to nearest.
- [x] **P4.04** Sentinels become `Option` or enums. (956f6ce)
  - [x] `block/decode/framed.rs:319, 357` `current_group: usize::MAX` (9acad28: group 0 loads eagerly in
    `new()`, so there is no sentinel and no per-row `Option` compare)
  - [x] `block/query/filter/contains.rs:112` `usize::MAX` meaning "not found": kept as the named
    `NO_MATCH_END`, because it orders above every prefix length and keeps `Option` out of the row loop
  - [x] `block/query/prune.rs:338-340` `min_id = u32::MAX` plus a `found` flag (now `Option<(u32, u32)>`)
  - `codecs/symbol/encode.rs` `pending_code == u16::MAX` (covered by P1.06)
  - `codecs/symbol/train.rs:109` hash `0` meaning "empty" (covered by P1.08)
  - [x] `codecs/symbol/index.rs:21` `has_overflow: u8` used as a bool (keep the `u8` if the cache-line
    layout needs it, but name and comment it). Now `bool`, also one byte, so the slot stays 16 bytes.
  - [x] Magic `!= 255` sentinel: `block/query/filter/prefix_suffix.rs:399, 460`; `block/query/filter/contains.rs:299`
    (now `radix::NO_DIGIT`)
- [x] **P4.05** Unnamed tuples become named structs. (9acad28, 781abf2, 956f6ce)
  - [x] `block/mod.rs:935-936` `ZoneMapCache::{WholeDictAnchors(u32, u32), RawSpans((u32, u32), (u32, u32))}`
    (same-typed and easy to swap)
  - [x] `block/encode/select.rs:763` `estimate_whole_dictionary_prefilter` returns a 5-tuple of `usize`;
    the caller discards one element at `:825`
  - [x] `block/encode/anchor.rs:105` `PrefixFramePayload` 4-tuple; `compress_anchors_standalone` 3-tuple
  - [x] `block/encode/select.rs:68` `SampledChunks`
  - [x] `block/radix_residual.rs:310` the 6-tuple in `row_pair_eq`
  - [x] `util/wire.rs` `CountingSink(pub(crate) u64)` gets a named field (e.g. `bytes_count`)
  - [x] `codecs/symbol/train.rs:184` `symbol_slices: Vec<(usize, usize)>` (P4.01)
  - [x] `block/query/filter/eq.rs:385` `(usize, usize, bool)` parameter tuple
  - [x] **P4.07** `codecs/symbol/index.rs` `PhraseIndex::overflow_span: Vec<(u16, u16)>` is a
    same-typed `(start, count)` tuple on the phrase-index lookup path. Name it (found in P4.05; left
    for a benchmarked change because the lookup path is hot). (17ff2c1) Now
    `Vec<OverflowSpan { start, count }>` (still 4 bytes per bucket), and `OverflowSpan::range`
    replaces the two copies of the range arithmetic. Interleaved best of 5 against P4.11 alone:
    `official_synth` + `queries` geomean +0.14%, `enc` within ±1.5%.
- [x] **P4.06** Index vs count. The rename is done (956f6ce); the name audit is done in P5.03.
  - [x] `max_id` (`codecs/mini_block.rs:237, 457, 893, 1021`) is an exclusive count. The caller passes
    `anchor_count` (`block/wire.rs:750`), and `encode` calls it `distinct`: three names for one
    quantity. Rename to `id_count` everywhere. Done in `mini_block.rs`; callers keep `anchor_count`,
    which names the same quantity from the block side.
  - [x] Audit `*_idx`, `*_id`, `*_count`, `*_len`, `*_size` names as part of P5.03, so index (0-based),
    count (1-based), and size (count × unit) are never mixed. Done (4ed3041, c01d18c, cdd0b72,
    ff591fe): `*_idx` is now `*_index` (0 left), `num_*` is now `*_count`, and byte totals are
    `*_len`.
- [x] **P4.08** (Finding, perf) `7_Utf8Multibyte` `starts_with` swings 20-30% with unrelated code changes
  (an assert in the U12 quarter decoder; `narrow` calls in `filter_starts_with`), which points to code
  layout or alignment, not work done. Also: one shared quad counter in that decoder, instead of four
  lane byte counters, measured +13% `rb` on `4_JsonLogs` and +5% on `5_NaturalText` but hit this
  benchmark. Find what makes the `starts_with` loop layout-sensitive, then take the counter.
  Phase 5 renames and hoisted `let`s in `block/query/filter/whole_dictionary.rs` changed no logic,
  but no benchmark was run after them.
  - (e883a16) PrefixDictionary `starts_with` loop rebuilt around per-anchor verdict bits (+25% to
    +151% faster, no longer swings).
  - (368cde1) Landed the U12 shared `quad_count` in `decode_four_quarter_u12_tier` (drops 3
    loop-carried byte counters and `(byte / 6)` division). Bench before → after (`official_synth` +
    `queries`): `4_JsonLogs` `rb` 8.93 → 9.22 GB/s (+3.2%), `5_NaturalText` `rb` 10.05 → 10.47
    GB/s (+4.2%), `7_Utf8Multibyte` `rb` 10.31 → 10.99 GB/s (+6.6%), geomean `rb` 9.76 → 9.86 GB/s
    (+1.0%), `ra` 26.7 → 25.8 ns (-3.4%); `7_Utf8Multibyte` `starts_with` 332.4 → 341.8 GB/s (+2.8%,
    no regression); `1_LowCardEnums` `lt`/`sw` 71.2 → 72.1 / 4234.8 → 4240.3 GB/s. Remaining
    `1_LowCardEnums` CPU front-end alignment jitter closed as WONTFIX.
- [x] **P4.09** (Finding, API) `ArrowByteArray::null_buffer` duplicates `Array::nulls` now that
  `Array` is a supertrait (P4.01). Drop it from the sealed trait and call `Array::nulls`. (9b88787)
- [x] **P4.10** (Finding) Structs with `usize` fields that P4.01 missed: `WholeDictionaryPrefilter`
  (`block/encode/select.rs`, four fields) and `NeedleLenBounds` (`block/query/filter/eq.rs`).
  (58bbe1f) Both are `u64`; consumers widen once (`NeedleLenBounds::len_range`). A per-row `u64`
  compare in the `IN` filters cost Symbol `eq` 5-17% through code layout, so the loops keep `usize`.
- [x] **P4.11** (Finding, from P14.03) `Radix64Estimate::wire_len: usize`
  (`block/encode/select.rs`) is a `usize` struct field added by the P7.01 split. Retype it to
  `u64` like `ResidualEstimate::wire_bytes` (encode-time only, no bench needed). Also decide
  whether the `Range<usize>` slice-range fields (`PackedRowPair::{left, right}` in
  `block/radix_residual.rs`, `SampledChunks::chunk_bounds` in `block/encode/select.rs`) fall under
  the rule; the metric script counts them too.
  (17ff2c1) They do fall under it ("never `usize` in a struct field"), so all four fields went,
  and no library struct carries a `usize` now. `wire_len` is `u64`, widened once by the caller.
  `chunk_bounds` is deleted: both sampling branches lay chunks out as `slots.chunks(CHUNK_ROWS)`,
  so the caller iterates that, and the spread-out branch asserts it sampled exactly
  `CHUNK_ROWS * CHUNKS_MAX` slots. `PackedRowPair::{left, right}` hold the two rows' packed bytes
  (`&[u8]`) instead of spans into the payload. Nothing was kept. Bench (interleaved, best of 5):
  `official_synth` + `queries` geomean -0.42%, `apis` `row_eq` -1.4% to +0.2% (the code it runs).
  `enc` measured -3.1% on UnsortedUrls and -3.4% on Utf8Multibyte (best of 7). That is layout, not
  work: a build with only the `radix_residual.rs` change, which runs no encode code, moved `enc`
  as much (-5% Utf8Multibyte, -7% JsonLogs), and the `select.rs` code runs once per block.

## Phase 5: Naming

*Suggested commits: 5–6 commits — (1) P5.01 (public API renames + docs/tests/benches/fuzz/python);
(2) P5.02 + P5.04 (internal constants & overloaded terms); (3–6) P5.03 batched by subsystem
(`util`, `codecs`, `block`, `frse-arrow`).*

Do this as a clean sweep after Phases 1–4, so it doesn't fight the logic changes.
Every later phase uses the new names; IDs above keep the old names, so look them up in this table.

- [x] **P5.01** Public API renames (qualifier last). (5096baf) Breaking changes are agreed. Update the docs,
  README, `docs/ARCHITECTURE.md`, `docs/WIRE_FORMAT.md`, tests, benches, fuzz, and the Python
  reference in the same commit.

  | Old | New |
  |---|---|
  | `MAX_BLOCK_ROWS` | `BLOCK_ROWS_MAX` |
  | `MAX_BLOCK_UNCOMPRESSED_BYTES` | `BLOCK_UNCOMPRESSED_BYTES_MAX` |
  | `CodecConfig::MAX_SYMBOLS_RANGE` | `CodecConfig::SYMBOLS_MAX_RANGE` (it is the valid range of `symbols_max`) |
  | `CodecConfig::max_symbols` / `with_max_symbols` | `symbols_max` / `with_symbols_max` |
  | `DecodeLimits::max_rows` / `with_max_rows` | `rows_max` / `with_rows_max` |
  | `DecodeLimits::max_decoded_bytes` / `with_max_decoded_bytes` | `decoded_bytes_max` / `with_decoded_bytes_max` |
  | `FrseBlock::min_value` / `max_value` | `value_min` / `value_max` |
  | `FrseBlock::max_row_len` | `row_len_max` |
  | `RowError::OutOfBounds { index }` | Split: `RowError::IdOutOfBounds { id }` (row or dictionary id) and `RowError::RangeOutOfBounds { start, end }` |
  | `ArrowByteArray::array_len` | Deleted per P4.01 (155cfd5) |

  `ReadOptions` setters follow `DecodeLimits` (`rows_max`, `decoded_bytes_max`).

- [x] **P5.02** Internal constants (qualifier last). (8922e14) `SYMBOLS_MAX` is now derived from
  `CodecConfig::SYMBOLS_MAX_RANGE`, so the separate assert that kept them equal is gone.

  | Old | New |
  |---|---|
  | `MAX_SYMS` | `SYMBOLS_MAX` (merge with the public range end) |
  | `MAX_PHRASE_LEN` | `PHRASE_LEN_MAX` |
  | `MAX_CHUNKS` | `CHUNKS_MAX` |
  | `MAX_ROWS` (`block/decode/framed.rs:1069`) | `BATCH_ROWS_MAX` |
  | `MAX_INLINE_VIEW_LEN` (`frse-arrow`) | `VIEW_INLINE_LEN_MAX` (cite the Arrow view spec, P12.01) |
  | `MAX_TRAINING_SAMPLE_CHUNK_BYTES` | `TRAINING_SAMPLE_CHUNK_BYTES_MAX` |
  | `U12_MIN_PAYLOAD_BYTES` / `U12_MIN_RAW_BYTES` | `U12_PAYLOAD_BYTES_MIN` / `U12_RAW_BYTES_MIN` |
  | `WHOLE_DICT_FALLBACK_MIN_ROWS` | `WHOLE_DICTIONARY_FALLBACK_ROWS_MIN` |
  | `WHOLE_DICT_MAX_ANCHOR_BYTES` | `WHOLE_DICTIONARY_ANCHOR_BYTES_MAX` |
  | `WHOLE_DICT_MAX_DISTINCT_PCT` | `WHOLE_DICTIONARY_DISTINCT_PERCENT_MAX` |
  | `WIRE_MIN_CHECKSUMMED_BYTES` | `WIRE_CHECKSUMMED_BYTES_MIN` |
  | `LINEAR_IN_MAX`, `STACK_ROW_MAX` | Already qualifier-last; check that the nouns read well |

- [x] **P5.03** Internal identifier glossary. Batch by subsystem (4 commits: `util`, `codecs`,
  `block`, `frse-arrow`). (4ed3041, c01d18c, cdd0b72, ff591fe) Error `detail:` strings and comments
  that name a `WIRE_FORMAT.md` field keep the spec name (`num_rows`, `max_len`, `exc_mask`),
  because they quote the wire format, and tests assert on them. `Quarter::base` stays (the
  quarter's output byte base); a longer name pushed `decode_prefix_rows_four_quarter` past the
  120-line lint, and P9.03 replaces the numbered quarter names anyway. Locals in the Python
  reference (`row_idx`, ...) are untouched; only the names that mirror the public API changed.

  | Old | New | Notes |
  |---|---|---|
  | `min_val` / `max_val` | `value_min` / `value_max` | 169 uses |
  | `max_len` / `min_len` | `len_max` / `len_min` | |
  | `max_id` / `min_id` | `id_count` (P4.06) / `id_min` | |
  | `max_<x>` / `min_<x>` (the other 40-odd) | `<x>_max` / `<x>_min` | e.g. `max_decoded_bytes`, `max_delta`, `max_anchor_len`, `max_exception_rows`, `min_merge_count` |
  | `num_rows`, `num_rows_usize`, `num_tiles` | `row_count`, `tile_count` | `num_rows_usize` disappears with P4.01 |
  | `est_*` | `*_estimate` | 12 identifiers in `block/encode/select.rs` |
  | `idx`, `*_idx` | `index`, `*_index` | |
  | `buf`, `*_buf`, `buf0..3` | `buffer`, ... | Also the sibling suffix mismatch `eq_valid_buf` vs `compare_bound_valid_buffer` |
  | `pos`, `*_pos` | `position` or `offset` | Choose by meaning |
  | `src` / `dst` | `source` / `target` | Tiger's equal-length rule; 231 `dst` uses |
  | `exc`, `exc_*` | `exception_*` | |
  | `bw` | `bit_width` | |
  | `val`, `vals` | `value`, `values` | `val` meaning "validation" in `codecs/symbol/train.rs:595-599` becomes `validation` |
  | `ctx` | `context` | |
  | `regs`, `nib_regs`, `skel_regs` | `registers`, `nibble_registers`, `skeleton_registers` | |
  | `sym`, `syms`, `uses_sym`, `residuals_use_sym` | `symbol`, ... | |
  | `hdr`, `rem`, `cand(s)`, `cur*`, `prev*` | `header`, `remainder`, `candidate(s)`, `current*`, `previous*` | |
  | `maj_cand` / `maj_bal`, `p_bytes`, `k` | Descriptive names | `block/encode/select.rs:179-180, 599/619, 781` |
  | `suf`, `suf_pos`, `suf_len`, `suf_padded`, `suffix_src` | `suffix_*` | `block/wire.rs:1041-1093` |
  | `stride8_max_pfx` | `stride8_prefix_len_max` | `block/encode/select.rs:842` |
  | `q0..q3`, `grp0..3`, `cur0`, `tok_start0` | Per-quarter struct array (P9.03), so the numbered names go away | |
  | `lo` / `hi` | `low` / `high`, or a `Range<u32>` (P6.02) | |
  | `g` | `group` | `codecs/mini_block.rs:855, 869` |
  | `prefix_len_u8` bound to a `u16` | `prefix_len` | `block/query/filter/compare.rs:310`, `block/query/filter/prefix_suffix.rs:103` |
  | `avg_chunk`, `*_cap` | `chunk_average`, `*_capacity` | |
  | `len` | **keep** | Rust std vocabulary; kept by policy |

  Per-file checklist:
  - [x] `block/mod.rs`  - [x] `block/wire.rs`  - [x] `block/block_ref.rs`  - [x] `block/radix_residual.rs`
  - [x] `block/encode/mod.rs`  - [x] `block/encode/select.rs`  - [x] `block/encode/anchor.rs`  - [x] `block/encode/residual.rs`
  - [x] `block/decode/mod.rs`  - [x] `block/decode/framed.rs`  - [x] `block/decode/whole_dictionary.rs`  - [x] `block/decode/columnar.rs`
  - [x] `block/query/mod.rs`  - [x] `block/query/scalar.rs`  - [x] `block/query/prune.rs`
  - [x] `block/query/filter/mod.rs`  - [x] `filter/whole_dictionary.rs`  - [x] `filter/eq.rs`  - [x] `filter/compare.rs`
  - [x] `filter/prefix_suffix.rs`  - [x] `filter/contains.rs`  - [x] `filter/ascii_ci.rs`
  - [x] `codecs/mini_block.rs`  - [x] `codecs/radix/mod.rs`  - [x] `codecs/radix/encode.rs`  - [x] `codecs/radix/decode.rs`  - [x] `codecs/radix/query.rs`
  - [x] `codecs/symbol/mod.rs`  - [x] `codecs/symbol/index.rs`  - [x] `codecs/symbol/train.rs`  - [x] `codecs/symbol/encode.rs`
  - [x] `codecs/symbol/decode.rs`  - [x] `codecs/symbol/wire.rs`  - [x] `codecs/symbol/query.rs`
  - [x] `util/bitmap.rs`  - [x] `util/bytes.rs`  - [x] `util/crc32c.rs`  - [x] `util/input.rs`  - [x] `util/wire.rs`  - [x] `util/mod.rs`
  - [x] `config.rs`  - [x] `errors.rs`  - [x] `frse-arrow/lib.rs`
- [x] **P5.04** Overloaded terms: give each meaning its own word. (8922e14, 4ed3041, c01d18c,
  cdd0b72)
  - [x] "dict" has three meanings: `SymbolTable` (`dict`, `final_dict`, `SymbolStream.dict`,
    `sym_dict`), WholeDictionary (`whole_dict_*`), and PrefixDictionary prefixes (`dict_raw_bytes`,
    `block/encode/select.rs:722`). Use `symbol_table`, `whole_dictionary`, `prefix_dictionary`.
    ARCHITECTURE.md already warns about this confusion.
  - [x] "table": `SymbolTable` vs alphabet, NFA, and Short2 tables (`SeedDictionary.table`). Rename
    the non-symbol ones (`alphabet_lut`, `nfa_masks`, ...). Now `SeedDictionary.symbol_table`,
    `Alphabet.digit_bytes`, `nfa_masks`, and `Short2Map.slots`.
  - [x] "wire_bytes": `FrseBlock.wire_bytes` (u64 total) vs `SymbolTable::wire_bytes()` vs
    `AnchorTable::raw_wire_bytes()`. Byte counts are now `wire_len`; `wire_bytes` names byte slices.
  - [x] "offsets": token offsets (symbol) vs byte offsets (radix, mini-block) vs row output offsets vs
    bit offsets. Prefix each one with what it indexes. Done for the ambiguous ones: symbol
    `token_offsets` and output `row_out_offsets`; bare `offsets` now means byte offsets. The
    rest moves to P5.06.
  - [x] "prefix_len": the anchor prefix length (`block/query/filter/prefix_suffix.rs:110`) vs the needle
    length (`:141, 170`).
  - [x] "count": rows in a group vs number of anchors. "base" vs `base_id` vs `base_row`. Mini-block
    uses `group_row_count`, `group_start`, and `base_group`; row bases are `base_row`.
  - [x] `row_idx` vs `row_id` (`block/radix_residual.rs` uses both in sibling methods): pick one.
  - [x] `valid_rows` / `valid_count` / `sampled_valid`: pick one. Now
    `valid_count` / `sampled_valid_count`.
  - [x] Stale "Sym" naming: `BorrowedMetadata::DirectSym`, the error text "Sym residual mode"
    (`block/wire.rs:1366, 1534`), and `Sym8`/`Sym12` in docs (`codecs/symbol/decode.rs:433, 454, 581, 667`).
    The code says `Symbol` and `U8`/`U12`. Library and docs are done; test case labels
    (`"Direct/Sym"`, ...) still say `Sym`.
  - [x] `start_a`/`end_a`/`start_b`/`end_b` and `len_a`/`row_a` against parameters
    `left_row_id`/`right_row_id` (`block/query/scalar.rs:174, 223`): use `left_*`/`right_*` throughout.
- [x] **P5.05** Helper naming: prefix private single-caller helpers with the calling function's
  name (`read_sector` → `read_sector_callback`), leaving shared utilities unprefixed. Apply while
  splitting functions in P7. Deferred to P7: the helpers this targets are created by the P7 splits.
  (0a8350c, cb42c4f, 90cf375, 0d82b8f) Every P7 helper with one caller carries its caller's name
  (`decode_row_simd_unpacked`, `run_generation_round_keep_pair`, ...); helpers shared by two
  callers (`four_quarter_chunks`, `read_constant_id`, `GroupTablesBuilder`) are unprefixed.
- [x] **P5.06** (Finding, from P5.04) Generic `offsets` parameters and locals (453 word hits in
  library code) are still unprefixed. Bare `offsets` now means byte offsets by convention; prefix
  the rest by what they index (`byte_offsets`, `bit_offset`) when touching those functions.
  (1cf7de9) Qualified all remaining bare `offsets` fields, parameters, and locals across all 27
  library files (`token_offsets`, `group_offsets`/`group_byte_offsets`, `prefix_offsets`,
  `byte_offsets`; 0 bare `offsets` left in library code outside Arrow's `.offsets()` method).
- [x] **P5.07** (Finding, from P14.03) `compute_zone_map_direct_raw` (`block/query/prune.rs`) binds
  qualifier-first locals `min_slice` / `max_slice` (the bytes of the least and greatest row).
  Rename them qualifier-last (for example `row_min` / `row_max`). (e18c83a) Now
  `(span_min, row_min)` / `(span_max, row_max)`. The library grep finds no other qualifier-first
  `min_*`/`max_*` name, only the quoted wire-spec field `max_len`.

## Phase 6: Function shape and parameters

*Suggested commits: 3–4 commits — (1) P6.01–P6.05 (parameter structs, ranges, enums, callback
order, explicit options); (2) P6.06–P6.07 (control flow hoisting & deduplication); (3) P6.08–P6.11
(counting branch removal, single-phase init, private fields, module-level items).*

- [x] **P6.01** Functions with ≥ 7 parameters become options structs, or are narrowed (matches
  `too-many-arguments-threshold = 6`). (9b88787) Strict clippy now reports 0. Mostly narrowed (pass
  `&ParsedHeader`, `&SkeletonResidual`, `StitchQuarter`, `TrainContext`, `FramedLayout`, token
  `Range`s); new structs where nothing grouped the data (`WholeDictionaryRows`, `AnchorBytes`,
  `SymbolChoice`, `MdlProbeContext`, `ResidualCodecs`, `MiniBlockShape`, `GroupTables`, `PforSizes`,
  `RangeQuery`, `FramedRows`, `PrefixDictionaryView`, `NeedleSet`, `ByteScan`), all with `u32`/`u64`
  fields. `decode_radix64_simd` takes `(payload, packed: Range, ..)`: deriving the packed length per
  row cost 3.6% `rb` on `6_UuidsHashes`. Public: `filter_between(lower: Bound<&[u8]>, upper:
  Bound<&[u8]>, ..)` and `might_contain_range(Bound, Bound)`.
  - [x] `block/decode/columnar.rs:26` `decode_whole_dictionary_range`
  - [x] `block/decode/columnar.rs:145` `decode_framed_residual_hoisted`
  - [x] `block/decode/framed.rs:837` `decode_prefix_skeleton_entry`
  - [x] `block/decode/framed.rs:1106` `stitch_prefix_batch`
  - [x] `block/decode/framed.rs:1142` `decode_one_prefix_symbol_row`
  - [x] `block/decode/whole_dictionary.rs:403` `decode_whole_group`
  - [x] `block/encode/anchor.rs:579` `encode_prefix_frame_payload`
  - [x] `block/encode/select.rs:341` `estimate_framed_residuals_wire`
  - [x] `block/encode/select.rs:804` `select_anchor_mode`
  - [x] `block/encode/residual.rs:369` `encode_symbol_or_radix64_or_raw`
  - [x] `block/query/filter/compare.rs:117` `filter_between`
  - [x] `block/query/filter/compare.rs:293` `filter_compare_prefix`
  - [x] `block/query/filter/compare.rs:398` `filter_compare_direct`
  - [x] `block/query/filter/compare.rs:487` `filter_compare_direct_radix_first_byte`
  - [x] `block/query/filter/contains.rs:86` `filter_contains_prefix`
  - [x] `block/query/filter/eq.rs:107` `filter_eq_prefix_dictionary`
  - [x] `block/query/filter/eq.rs:380` `filter_in_direct_symbol`
  - [x] `block/query/filter/whole_dictionary.rs:151` `match_sparse_id_range_u8`
  - [x] `block/query/filter/whole_dictionary.rs:186` `match_sparse_id_range_general`
  - [x] `block/query/scalar.rs:531` `residual_matches_suffix`
  - [x] `block/wire.rs:600` `read_framed_body`
  - [x] `block/wire.rs:1123` `read_anchor_table`
  - [x] `block/wire.rs:1521` `build_validated_residuals`
  - [x] `codecs/mini_block.rs:452` `precheck_sparse_meta`
  - [x] `codecs/mini_block.rs:1249` `validate_raw_packed_groups`
  - [x] `codecs/symbol/decode.rs:858` `finish_u12_quarter_tier`
  - [x] `codecs/symbol/index.rs:327` `match_overflow_fast8`
  - [x] `codecs/symbol/train.rs:740` `collect_training_and_val_samples`
  - [x] `codecs/symbol/train.rs:1064` `measure_wide_candidate`
- [x] **P6.02** Same-typed parameters that could be swapped: Tiger says use an options struct or a
  `Range`. (9b88787) `Range`/`RangeInclusive` for token, id, row, and min..=max pairs;
  `PackedWidth::{U16, U32}`; `ExceptionBudget` for the `/16` and `/10` PFOR budgets;
  `Alphabet*::WIRE_LEN` and `SkeletonTemplate::wire_len()` for the magic `16`/`64`;
  `Quarter::safe_end`; `decode_framed` derives its byte total; `encode_byte_view(data, Range<u32>)`.
  - [x] `block/encode/residual.rs:253-261, 287-295, 320-328` `encode_with_pfor_exceptions(rows,
    total_raw_bytes, valid_count * per_row, meta_bytes, total_raw_bytes, ..)`: four positional
    `usize`s
    with the magic literals `16`/`64`
  - [x] `codecs/radix/encode.rs:140` (4 consecutive `usize` budgets; also the PFOR budgets `/16` and
    `/10`
    duplicated at `:96-97` and `:150-151`)
  - [x] `block/encode/select.rs` `select_anchor_mode(num_rows, valid_rows)`,
    `extrapolate_whole_dictionary_cardinality`, and
    `estimate_whole_dictionary_wire(est_distinct, est_unique_bytes, mini_ids_wire)`
  - [x] `block/decode/framed.rs:223` `safe_quarter_end(_, start, end, base, buf_len, pad)` (5
    `usize`s)
  - [x] `block/decode/framed.rs:486` `decode_framed(.., num_rows: usize, total_raw_bytes: usize,
    ..)`
  - [x] `block/decode/framed.rs:1062` `next_prefix_batch_end(start, end, max_residual_bytes)`
  - [x] `block/decode/mod.rs:25` `split_quarters(split1, split2, split3)`
  - [x] `block/query/filter/whole_dictionary.rs:151, 218` take `(lo: u32, hi: u32)` while the
    sibling at
    `:186` takes `Range<u32>`. Use `Range` everywhere.
  - [x] `codecs/symbol/train.rs:740` (`scanned_raw`, `total_raw`, `valid_nonempty`, `rounds`) and
    `codecs/symbol/train.rs:1064` (`train_samples`/`eval_samples`, `train_scale`/`eval_scale`)
  - [x] `codecs/mini_block.rs:452, 1163, 1249` (5-7 params, many `usize`)
  - [x] `codecs/radix/decode.rs:312` (`compressed_len`, `decoded_len`)
  - [x] `codecs/symbol/query.rs:760` (4 `usize`s, which should be two `Range`s)
  - [x] `token_start, token_end` pairs throughout (`codecs/symbol/decode.rs:248, 288, 457`;
    `codecs/symbol/query.rs:174, 1015-1252`). `codecs/symbol/decode.rs:675` already takes a
    `Range<usize>`; use that everywhere.
  - [x] `util/wire.rs:277` `packed_or_sparse_group_wire_bytes(usize, u32, u32, usize)`;
    `write_packed_group` and `estimate_packed_u32_range` (`min_val, max_val`)
  - [x] `util/wire.rs:775` `parse_group(.., max_bw, max_val_limit)`, two parameters encoding one
    choice
    (and `read_canonical_min_val` at `:756` uses `max_val_limit` to tell u16 from u32). Use one
    `PackedWidth::{U16, U32}` enum.
  - [x] `frse-arrow/lib.rs:503` `encode_byte_view(data, buf_index: u32, start: u32, end: u32)`:
    `buf_index` is always 0, so drop it and take `Range<u32>`.
- [x] **P6.03** Boolean flags become enums (two-variant enums read better at the call site).
  (9b88787, db253e3) `WholeDictionaryCandidate`, `ResidualFraming`, `AnchorPayload`,
  `ExceptionRows`, `SuffixPlacement` (`exact`), `U12ByteCoverage` (an enum, not a
  `TrainingRoundParams` field), `ProbeToken`, `CaseMatch`, `StrideDomain`, `TokenizeTable`.
  - [x] `select_anchor_mode(.., true)` / `(.., false)` (`block/encode/mod.rs:102, 118`)
  - [x] `encode_symbol_or_radix64_or_raw(.., is_direct)` (`block/encode/residual.rs:143`,
    `block/encode/anchor.rs:638`)
  - [x] Adjacent `wire_compressed: bool, front_coded: bool` (`block/wire.rs:1127-1128`)
  - [x] `copy_exception` (`block/radix_residual.rs:181`), `exact` (`block/radix_residual.rs:387`)
  - [x] `codecs/symbol/train.rs:271` `train_impl(&rows, &[], 0, config, true, None)` (extend the
    existing
    `TrainingRoundParams` options pattern)
  - [x] `use_last_token` (`codecs/symbol/query.rs:674`), `ignore_ascii_case` (`:554`),
    `dense_rows` (`codecs/symbol/train.rs:688`), `use_next` (`:230`)
- [x] **P6.04** Callbacks go last in the parameter list. (9b88787) Public: `hash_all_with(output,
  hasher)`, `filter_predicate(mask, out, predicate)`.
  - [x] `block/wire.rs:1319-1327` `validate_radix_rows` takes `detail: &str` after its two closures
  - [x] `block/decode/columnar.rs:292` (`out_pos_at` before `out`)
  - [x] Public: `FrseBlock::hash_all_with(hasher, output)` (`block/query/scalar.rs:276`) and
    `filter_predicate(predicate, ..)` (`block/query/filter/mod.rs:112`)
- [x] **P6.05** Positional `Option`/default arguments become explicit options. (9b88787, 4bd24ba)
  Public `EncodeOptions` (`new().with_seed(..).with_scratch(..)`) replaces `encode_with_scratch`,
  `encode_with_seed`, `encode_with_seed_and_scratch`, and the `Option`-taking
  `encode_{nullable,offsets}_with_seed_and_scratch` with `encode{,_nullable,_offsets}_with_options`;
  frse-arrow `encode_arrow_with_seed(array, Option)` became `encode_arrow_with_options(array,
  options)`.
  - [x] `encode_source(rows, &config, None, None)` ×6 (`block/mod.rs:468-473`)
  - [x] `frse-arrow/lib.rs:134-140` `encode_offsets_with_seed_and_scratch(.., seed, None)`
  - `CodecConfig` `pub(crate)` fields (`config.rs:93-95`, `block/encode/select.rs:869`): covered by
    P6.10.
- [x] **P6.06** Push ifs up, fors down. (9b88787, 6d5303d, adea5fc)
  - [x] Per-row `match` on the residual kind inside loops: `block/decode/framed.rs:1508`, and
    `block/decode/columnar.rs:154` (`decode_framed_residual_hoisted`, which isn't actually hoisted).
    Match once and run one loop per kind.
  - [x] Hot per-row closures call `&self` methods (`compare_bound_valid_buffer`, `eq_valid_buf`):
    `block/query/filter/compare.rs:325, 384`, `block/query/filter/eq.rs:100, 146`. Extract free
    functions that take primitives. WONTFIX: the fallback decodes the row, which needs the whole
    block.
  - [x] Side effects inside conditions: `if !init_bitmap(output_bitmap, ..) || self.valid_count() ==
    0`
    (14 sites, e.g. `block/query/filter/eq.rs:55`, `compare.rs:126`, `contains.rs:36`);
    `block/query/filter/eq.rs:87` `} else if self.filter_eq_direct(..)`;
    `block/query/filter/prefix_suffix.rs:350` `prefix.is_none() && filter_ends_with_direct(..)`.
    Call first, then branch on the result.
  - [x] `block/query/filter/ascii_ci.rs:186, 259` initialize the bitmap, then call
    `filter_predicate`,
    which initializes it again.
- [x] **P6.07** Deduplicate control flow. (9b88787, 6d5303d)
  - [x] Filter prologue (`init_bitmap`, `ActiveRows::new`, the WholeDictionary branch,
    `let Framed else`) ×12 across `block/query/filter/*` (together with P2.07). `begin_filter`; the
    WholeDictionary branch stays per filter because each operator does different work there.
  - [x] `active_bits` computation ×5 (`block/query/filter/whole_dictionary.rs:39, 99, 244, 285,
    342`).
  - [x] `(num_rows - group_idx * MINI_BLOCK_ROWS).min(..)` ×11: one helper
    (`mini_block::group_row_count`, 16 sites).
  - [x] Streaming batch loop duplicated: `block/query/prune.rs:133-174` and
    `block/query/scalar.rs:340-368`.
  - [x] Bound comparison logic `max < lower || (!incl && max == lower)` duplicated:
    `block/query/prune.rs:237-238, 261, 266` and `block/query/filter/compare.rs:141, 144`.
  - [x] `write_packed_u32_slice`, `write_packed_u16_slice`, `write_packed_u32_lens`
    (`util/wire.rs:591-716`) repeat the same `count == 0` / `<= 64` / `is_counting` structure.
  - [x] `estimate_packed_u32_lens_scaled` and `..._slice_scaled` (`util/wire.rs:339-451`): about 55
    nearly identical lines.
  - [x] `u32_group_stats` and `u16_group_stats` (`util/wire.rs:558-588`).
  - [x] Each `write_packed_*` computes group stats twice (once for `payload_len`, once to write).
    Now once per pass; two passes remain because the length header precedes the groups.
  - [x] `SliceRows::new` and `FlatRows::new` share the same limit-check loop.
  - [x] U12 tier dispatch written 4 ways (`codecs/symbol/decode.rs:118, 468-518, 680`;
    `codecs/symbol/query.rs:184`).
  - [x] Sparse-entry decode ×3 (`codecs/mini_block.rs:477, 944, 1066`).
  - [x] `full_power_of_two` computed at `codecs/mini_block.rs:977` and again at `:1125`; the
    `has_sparse || (!full_power_of_two && width != 8)` condition (`:1010`) duplicates `check_packed`
    (`:1125`).
  - [x] Nibble SIMD block ×5 (`codecs/radix/decode.rs:221-295`).
  - [x] Masked and unmasked `scan_symbol_verdicts` bodies (`codecs/symbol/query.rs:687-709` vs
    `722-747`).
    WONTFIX: one shared row closure measured `8_HeteroMix` eq/sw/lt -28% to -34%.
  - Per-quarter blocks duplicated in `block/decode/framed.rs:957-998` and `:1272-1313`: covered by
    P9.03.
  - [x] Wire-size literals in the estimators (`16 + 9 + popcount`, `64 + 4`, `16 + 4`, `8 +`, `9 +`
    at
    `block/encode/select.rs:383, 398, 423, 648, 789`; `block/encode/residual.rs:248`). The doc says
    they
    match `to_bytes` byte for byte, but nothing ties them together. Derive them from `write_wire`
    via
    `CountingSink`, or share named constants.
  - [x] The 128-byte training threshold is duplicated (`block/encode/select.rs:503`,
    `block/encode/anchor.rs:813`).
  - [x] `frse-arrow`: the WholeDictionary view-building block ×3 (`lib.rs:360-385, 437-461,
    548-574`);
    the "empty buffer → `Vec::new()`" idiom ×6.
- [x] **P6.08** `write_anchor_table` branches on `out.is_counting()` (`block/wire.rs:951`), so
  counting
  and writing take different code paths, which undermines the "single source of truth" claim.
  Remove the branch (follows from P1.01 / P1.16). (db253e3) One path writes and counts; it asserts
  the written bytes equal `suffix_bytes`.
- [x] **P6.09** Two-phase init: blocks are built with `wire_bytes: 0` and patched afterwards
  (`block/encode/mod.rs:179`; `block/encode/anchor.rs:351, 446, 570`;
  `block/encode/residual.rs:190`).
  Use one constructor that computes it. (db253e3) `FrseBlock::assemble(rows, has_checksum,
  BlockContents)` computes `wire_len` in one counting pass; `empty_block` is gone (0 rows take the
  all-NULL path, same block).
- [x] **P6.10** Invariant-bearing types with `pub(crate)` fields and no checking constructor:
  `SymbolTable`, `RadixExceptions`, `SkeletonTemplate`, `Alphabet` (and `CodecConfig`, P6.05). Make
  the fields private and add one constructor that asserts the invariants (pairs with P2.04 e/f).
  (465b8d8) Private fields and one asserting constructor each (`SymbolTable::new`,
  `Alphabet::from_parts`, `RadixExceptions::new`, `SkeletonTemplate::from_parts`; `CodecConfig`
  setters). Constructors assert O(1)/O(table) rules once per block; per-phrase and ascending-id
  scans stay in the reader (typed errors) and writer asserts. Code inside `codecs/symbol` and
  `codecs/radix` still reads the fields directly (Rust allows descendants).
- [x] **P6.11** Items defined inside function bodies move to module level:
  `codecs/symbol/train.rs:347` `TrainShort2Guard`, `codecs/symbol/encode.rs:160` `Short2Guard`,
  `codecs/radix/encode.rs:238` `push_sample`. (db253e3)
- [x] **P6.12** (Finding) `radix64_beats_ceiling(rows, total_raw_bytes, ceiling_bytes, alphabet)`
  (`codecs/radix/encode.rs`) keeps an adjacent same-typed `usize` pair; take the `&PforSizes` the
  encoder already uses. (58bbe1f) `encode_radix64_with_alphabet` takes the same `&PforSizes`.
- [x] **P6.13** (Finding) frse-arrow `range_to_*` / `take_to_*` repeat the validity block four times
  (copy the validity range, check `has_nulls`, call `build_arrow_nulls`). One helper. (58bbe1f)
  `exported_nulls`.
- [x] **P6.14** (Finding, from P2.09) `SkeletonTemplate::from_parts` requires at least one variable
  position, so three zero checks are always false: `skeleton_packed_len == 0` in
  `block_ref::decode_row_exact`, `variable_len() == 0` in
  `wire::read_residual_offsets_and_len_skeleton`, and `packed_len == 0` in
  `radix_residual::decode_row_simd`. Delete them (or assert), benching the decode paths. (8252a81)
  Deleted, plus the same dead branch in both `block/decode/framed.rs` skeleton decoders; the
  `radix_residual` template path and `RadixSimdRegisters::Skeleton::total_len` went with it.
- [x] **P6.15** (Finding, from P6.14) The skeleton filters (`eq`, `starts_with`, `ends_with`,
  `contains`, `compare` in `block/query/filter/`) carried the same always-false
  `packed_variable_len == 0` all-constant-row branch. (51361c0) Deleted in four filters, whose scans
  drop the then-unused `row_out_offsets` parameter. The `compare` copy stays with a comment:
  deleting it cost `3_UnsortedUrls` `lt` 8-9% through code layout in three A/B runs.

## Phase 7: Functions at most 70 lines

*Suggested commits: 4 subsystem commits — **P7.01** `block/encode` & `block/wire`; **P7.02**
`block/decode`; **P7.03** `block/query`, `block/radix_residual`, & `block/block_ref`; **P7.04**
`codecs` & `util`.*

Split each one around its control flow: the parent keeps the `if`/`match` and holds state in locals,
helpers compute, and leaf functions are pure. While a function is open, also fix its P8 conditions,
P9 scope issues, and P5 names. Tick it when it is ≤ 70 lines.

**Reminder:** once P7.01–P7.04 are done, run the deferred P2.09 assertion density pass on the
`codecs` and `block` rows (one commit per subsystem), then tick P2.09.

- [x] **P7.01** Split functions over 70 lines in `block/encode/*` and `block/wire.rs`. (0a8350c)
- [x] **P7.02** (cb42c4f) Split functions over 70 lines in `block/decode/*` (also remove `#[allow(clippy::too_many_lines)]`
  at `block/decode/whole_dictionary.rs:90` and `block/decode/framed.rs:1255`).
- [x] **P7.03** Split functions over 70 lines in `block/query/*`, `block/radix_residual.rs`, and
  `block/block_ref.rs`; also `block/mod.rs` `unpack_ids_range`. (90cf375) The Stride8 loops stay
  inline in `filter_{starts_with,compare}_prefix`: moving them into a method cost 2_SortedUrls
  `lt`/`sw` ~4% even with `#[inline(always)]`.
- [x] **P7.04** Split functions over 70 lines in `codecs/*` and `util/*` (also remove
  `#[allow(clippy::type_complexity)]` at `codecs/symbol/wire.rs:123` by naming the type). (0d82b8f)
  `WireSlices` names the type. No function in frse or frse-arrow is over 70 lines.
- [x] **P7.05** (Finding) Commits after P7 (Phase 8, P6.14-P6.15) pushed six functions back over
  70 lines (`.clippy-strict` command; CI's `clippy.toml` allows 120 until P14.01):
  `unpack_group_checked` 82 (`util/wire.rs`), `read_prefix_frame` 73 (`block/wire.rs`),
  `deduplicate_whole_dictionary_rows` 72 (`block/encode/anchor.rs`), `filter_starts_with_prefix`
  71 (`block/query/filter/prefix_suffix.rs`), `decode_prefix_symbol_batched` 71
  (`block/decode/framed.rs`; layout-sensitive, see P9.03), and `symbol_streams_eq` 71
  (`codecs/symbol/query.rs`). Split them before P14.01 lowers the threshold. (6a4eef1, 9b8b268)
  Five split in 6a4eef1 (`check_group_delta_max`, `read_stride8_prefix_lens`,
  `read_prefix_dictionary_row_anchors`, `whole_dictionary_distinct_max`, `next_phrase`, and a
  tuple cursor update in `decode_prefix_symbol_batched`). Extracting the PrefixDictionary arm of
  `filter_starts_with_prefix` cost 3_UnsortedUrls `sw` 5%, so it stayed inline and dropped under
  70 when 9b8b268 removed its row buffer.

Full baseline checklist (68 functions):

| Done | Lines | Function | Location |
|---|---:|---:|---|---|
| [x] | 309 | `decode_whole_dictionary_simd` | `block/decode/whole_dictionary.rs:92` |
| [x] | 144 | `select_anchor_mode` | `block/encode/select.rs:804` |
| [x] | 132 | `estimate_framed_residuals_wire` | `block/encode/select.rs:341` |
| [x] | 127 | `collect_anchor_sample` | `block/encode/select.rs:152` |
| [x] | 125 | `MiniBlockIds::read_wire` | `codecs/mini_block.rs:890` |
| [x] | 123 | `encode_prefix_dictionary` | `block/encode/anchor.rs:452` |
| [x] | 122 | `read_anchor_table` | `block/wire.rs:1123` |
| [x] | 122 | `filter_id_eq_whole_dictionary` | `block/query/filter/whole_dictionary.rs:25` |
| [x] | 121 | `read_whole_dictionary_body` | `block/wire.rs:742` |
| [x] | 118 | `read_front_coded_anchor_table` | `block/wire.rs:1004` |
| [x] | 118 | `train_impl` | `codecs/symbol/train.rs:299` |
| [x] | 116 | `build_validated_residuals` | `block/wire.rs:1521` |
| [x] | 114 | `decode_whole_dictionary_range` | `block/decode/columnar.rs:26` |
| [x] | 111 | `encode_whole_dictionary` | `block/encode/anchor.rs:245` |
| [x] | 110 | `validate_rows_stream` | `codecs/symbol/wire.rs:221` |
| [x] | 108 | `decode_checked` | `codecs/symbol/decode.rs:135` |
| [x] | 107 | `filter_in` | `block/query/filter/eq.rs:272` |
| [x] | 106 | `from_bytes` | `block/wire.rs:448` |
| [x] | 106 | `read_residual_offsets_and_len` | `block/wire.rs:1354` |
| [x] | 106 | `decode_framed_direct` | `block/decode/framed.rs:509` |
| [x] | 106 | `decode_framed_prefix` | `block/decode/framed.rs:692` |
| [x] | 105 | `filter_id_range_whole_dictionary` | `block/query/filter/whole_dictionary.rs:218` |
| [x] | 104 | `write_wire_body` | `block/wire.rs:333` |
| [x] | 104 | `encode_source` | `block/encode/mod.rs:59` |
| [x] | 104 | `filter_compare_prefix` | `block/query/filter/compare.rs:293` |
| [x] | 103 | `build_nfa_filter_inner` | `codecs/symbol/query.rs:554` |
| [x] | 102 | `MiniBlockIds::encode` | `codecs/mini_block.rs:530` |
| [x] | 102 | `decode_row_simd` | `block/radix_residual.rs:174` |
| [x] | 99 | `parse_sparse_wire` | `codecs/mini_block.rs:352` |
| [x] | 99 | `sum_wire_lengths` | `codecs/mini_block.rs:1018` |
| [x] | 99 | `encode_prefix_frame_payload` | `block/encode/anchor.rs:579` |
| [x] | 99 | `filter_eq_ignore_ascii_case` | `block/query/filter/ascii_ci.rs:20` |
| [x] | 99 | `filter_starts_with_direct` | `block/query/filter/prefix_suffix.rs:162` |
| [x] | 99 | `filter_compare_inner` | `block/query/filter/compare.rs:193` |
| [x] | 99 | `filter_contains_prefix` | `block/query/filter/contains.rs:86` |
| [x] | 97 | `decode_nibble16_simd` | `codecs/radix/decode.rs:212` |
| [x] | 96 | `estimate_whole_dictionary_wire` | `block/encode/select.rs:555` |
| [x] | 96 | `hash_all_with` | `block/query/scalar.rs:276` |
| [x] | 94 | `parse_borrowed_from_header` | `block/block_ref.rs:159` |
| [x] | 94 | `collect_training_and_val_samples` | `codecs/symbol/train.rs:740` |
| [x] | 94 | `encode_stride8_prefix` | `block/encode/anchor.rs:357` |
| [x] | 94 | `compress_whole_dictionary_anchors` | `block/encode/anchor.rs:689` |
| [x] | 93 | `filter_eq_direct` | `block/query/filter/eq.rs:157` |
| [x] | 92 | `mine_frequent_prefixes` | `block/encode/select.rs:952` |
| [x] | 90 | `filter_compare_direct_skeleton` | `block/query/filter/compare.rs:540` |
| [x] | 88 | `parse_classic_wire` | `codecs/mini_block.rs:263` |
| [x] | 88 | `filter_compare_direct` | `block/query/filter/compare.rs:398` |
| [x] | 88 | `filter_contains_direct` | `block/query/filter/contains.rs:187` |
| [x] | 87 | `decode_framed_range_bytes` | `block/decode/columnar.rs:202` |
| [x] | 86 | `discover_skeleton` | `codecs/radix/encode.rs:571` |
| [x] | 85 | `encode_symbol_or_radix64_or_raw` | `block/encode/residual.rs:369` |
| [x] | 85 | `filter_ends_with_direct` | `block/query/filter/prefix_suffix.rs:539` |
| [x] | 84 | `RadixSample::discover` | `codecs/radix/encode.rs:332` |
| [x] | 83 | `sum_packed_slice_lengths` | `codecs/mini_block.rs:1163` |
| [x] | 82 | `scan_symbol_verdicts` | `codecs/symbol/query.rs:670` |
| [x] | 81 | `decode_radix64_simd` | `codecs/radix/decode.rs:312` |
| [x] | 81 | `decode_indices` | `block/decode/columnar.rs:463` |
| [x] | 79 | `filter_contains_direct_skeleton` | `block/query/filter/contains.rs:276` |
| [x] | 78 | `encode_direct` | `block/encode/residual.rs:83` |
| [x] | 76 | `deduplicate_whole_dictionary_rows` | `block/encode/anchor.rs:168` |
| [x] | 75 | `RadixSample::from_source` | `codecs/radix/encode.rs:222` |
| [x] | 74 | `scan_u12_tier` | `codecs/symbol/query.rs:196` |
| [x] | 74 | `decode_direct_symbol` | `block/decode/framed.rs:616` |
| [x] | 73 | `FlatRows::new` | `util/input.rs:183` |
| [x] | 73 | `filter_starts_with_prefix` | `block/query/filter/prefix_suffix.rs:88` |
| [x] | 73 | `filter_between` | `block/query/filter/compare.rs:117` |
| [x] | 72 | `decode_valid_row_impl` | `block/decode/mod.rs:256` |
| [x] | 71 | `precheck_sparse_meta` | `codecs/mini_block.rs:452` |

Functions with about 20 or more mutable locals in scope (`collect_anchor_sample`,
`select_anchor_mode`) should come out of the split with that state grouped into structs.

## Phase 8: Conditions and control flow

*Suggested commits: 2–3 commits — (1) P8.01 (notable sites); (2–3) P8.02 batched by subsystem
(`util`+`codecs`, `block`+`frse-arrow`).*

Rules:
- Split complex compound conditions (`&&`/`||` mixing unrelated checks) into nested `if`s or named
  predicates. Simple short-circuit bounds checks (`i < len && buf[i] == x`) and clear 2-term guards
  may stay (comment non-obvious short-circuit invariants).
- Keep Rust-idiomatic `else if` chains (do **not** convert them into `else { if .. }` pyramids,
  which trip `clippy::collapsible_else_if` and raise `cognitive_complexity`); ensure every
  `if`/`else if` chain either ends in a considered `else` (handle or assert) or becomes an
  exhaustive `match`.
- Keep early-return `if !cond { return ...; }` guard clauses; prefer the positive form
  (`if index < count { .. } else { .. }`) whenever an `if` has both arms.

- [x] **P8.01** Notable sites (do these first). (5822787) All sites done. Kept as they were, with a
  comment: the `codecs/radix/decode.rs` loop guards. The nibble loop's capacity terms are implied
  by its asserts, but looping on `decoded_len` alone cost `lt` 8-14% (`3_UnsortedUrls`,
  `5_NaturalText`) through layout; the `Radix64` loops and the SIMD tails have no capacity to
  assert up front, because single-row callers may pass unpadded targets. `framed.rs`'s 4-term
  single-row test became a named predicate; setting a flag per quarter instead cost `2_SortedUrls`
  `rb` ~6%. The Stride8 `compare` enum reads `2_SortedUrls` `lt` 1.5-2.8% slower across runs
  (within noise of the 2% bar, kept). Split validation checks keep their `CodecError` variants and
  get their own `detail`s.
  - [x] `block/encode/select.rs:582-586` `a && (b || (c && d && e))` (the worst one); also `:236, 829-831,
    838-841, 929, 938`.
  - [x] `block/decode/whole_dictionary.rs:205-288`: a 4-way `else if` with 5-term `&&` conditions
    mixing the `max_len` class with padding checks. Compute the width class once, then nest the padding check.
  - [x] `block/query/filter/compare.rs:318-341`: a 3-level `if/else if` with `&&` inside another
    `if/else if`. Use nested ifs plus a small enum, as the Dictionary arm does.
  - [x] `block/query/filter/prefix_suffix.rs:111-117`: a 3-way `else if` with compound conditions and a
    `continue` in the middle arm.
  - [x] `block/query/filter/eq.rs:349` vs `:363`: the same range written positively in one place and
    negatively in the other. Use the positive form.
  - [x] `block/query/scalar.rs:778`: `&&` and `||` mixed without parentheses.
  - [x] `block/query/prune.rs:198-213`: an `if let .. else if let` chain. Use a `match`.
  - [x] `block/decode/framed.rs:1325`: a 4-term `||` whose terms are re-tested one by one in the body.
  - [x] `codecs/radix/mod.rs:291`: `a >= n || (idx > 0 && b <= prev)`.
  - [x] `codecs/radix/decode.rs:220, 231, 247-250, 265-269, 280-284`: loop guards that mix the real bound
    with buffer-capacity checks. Assert the capacity once, then loop on the real bound.
  - [x] `block/radix_residual.rs:352` `!x || (a && b)`.
  - [x] Validation conditions in `block/wire.rs`: `:177` (`a && !b && c`), `:212` (`len < N || magic != M`),
    `:620-621, 773, 795, 820, 840, 883, 1024, 1100, 1255-1256, 1395`. Splitting them also lets each
    failure get its own error detail.
  - [x] `util/wire.rs:788` (a 4-term `||` with one error for four different faults), `:289, 835, 919, 938, 950`.
  - [x] `block/encode/anchor.rs:216-219, 648-650`.
  - [x] Negative-space conditions: `block/wire.rs:481` (`if anchor_mode != Direct {Some} else {None}`),
    `block/block_ref.rs:782` (`!has_exceptions && !has_nulls`), `block/mod.rs:287`
    (`start > end || end > num_rows`).
  - [x] `else if` chains with no final `else`: `codecs/symbol/encode.rs:79-86` (silently ignores
    `len == 0`), `codecs/symbol/query.rs:804-816`, `codecs/mini_block.rs:151-170` (7-arm Misra-Gries),
    `codecs/symbol/mod.rs:81-95` (capacity ladder), `block/radix_residual.rs:204, 231, 265`,
    `block/wire.rs:380-386, 951-964`, `block/encode/anchor.rs:603-619`, `block/encode/select.rs:496-509`,
    `util/bitmap.rs:40-46`, `util/wire.rs:222-230`, `util/bytes.rs:199-215` (algorithmic; comment it).
  - [x] `util/bytes.rs:312-314, 375-377`: deliberate short-circuit prefilters. Keep them and add a comment.
  - [x] `frse-arrow/lib.rs:355`.
- [x] **P8.02** Per-file sweep (baseline counts of lines with a compound `if`, `else if`, and `if !`).
  (16f8056 `util` + `codecs`, 51361c0 `block` + `frse-arrow`) Every file checked; files with no
  change needed are ticked too. Splitting `decode_four_quarter_u8`'s empty-input guard into two
  early returns cost Symbol `eq` 7-19% through layout, so it is one guard on a named predicate.

  | Done | File | compound `if` | `else if` | `if !` |
  |---|---|---:|---:|---:|
  | [x] | `codecs/mini_block.rs` | 19 | 10 | 4 |
  | [x] | `block/wire.rs` | 18 | 3 | 6 |
  | [x] | `block/encode/select.rs` | 15 | 3 | 6 |
  | [x] | `codecs/symbol/query.rs` | 13 | 8 | 6 |
  | [x] | `codecs/symbol/train.rs` | 12 | 1 | 11 |
  | [x] | `block/query/filter/compare.rs` | 9 | 7 | 3 |
  | [x] | `codecs/radix/encode.rs` | 8 | 0 | 10 |
  | [x] | `block/query/filter/whole_dictionary.rs` | 7 | 2 | 0 |
  | [x] | `codecs/symbol/wire.rs` | 7 | 0 | 1 |
  | [x] | `block/query/filter/prefix_suffix.rs` | 6 | 3 | 5 |
  | [x] | `codecs/symbol/decode.rs` | 6 | 0 | 0 |
  | [x] | `util/wire.rs` | 6 | 2 | 1 |
  | [x] | `block/decode/framed.rs` | 5 | 3 | 0 |
  | [x] | `codecs/radix/mod.rs` | 5 | 1 | 0 |
  | [x] | `codecs/radix/query.rs` | 5 | 0 | 2 |
  | [x] | `block/encode/anchor.rs` | 4 | 2 | 5 |
  | [x] | `block/decode/whole_dictionary.rs` | 4 | 3 | 0 |
  | [x] | `block/query/filter/eq.rs` | 4 | 5 | 3 |
  | [x] | `block/query/filter/ascii_ci.rs` | 4 | 0 | 4 |
  | [x] | `block/decode/columnar.rs` | 4 | 0 | 0 |
  | [x] | `block/radix_residual.rs` | 3 | 4 | 1 |
  | [x] | `codecs/symbol/index.rs` | 3 | 5 | 0 |
  | [x] | `block/block_ref.rs` | 3 | 0 | 7 |
  | [x] | `block/query/filter/contains.rs` | 3 | 0 | 3 |
  | [x] | `block/query/filter/mod.rs` | 3 | 0 | 3 |
  | [x] | `codecs/radix/decode.rs` | 3 | 0 | 0 |
  | [x] | `block/encode/residual.rs` | 2 | 0 | 0 |
  | [x] | `codecs/symbol/encode.rs` | 1 | 3 | 0 |
  | [x] | `block/query/scalar.rs` | 1 | 0 | 7 |
  | [x] | `block/mod.rs` | 1 | 0 | 0 |
  | [x] | `frse-arrow/lib.rs` | 1 | 0 | 0 |
  | [x] | `codecs/symbol/mod.rs` | 0 | 5 | 0 |
  | [x] | `block/decode/mod.rs` | 0 | 2 | 3 |
  | [x] | `block/query/prune.rs` | 0 | 1 | 7 |
  | [x] | `util/bitmap.rs` | 0 | 1 | 3 |
  | [x] | `util/bytes.rs` | 0 | 1 | 0 |
  | [x] | `config.rs` | 0 | 0 | 2 |
  | [x] | `util/input.rs` | 0 | 0 | 2 |

## Phase 9: Scope, shadowing, and aliases

*Suggested commits: 1–2 commits (P9.01–P9.04).*

- [x] **P9.01** Shadowing: fix all 6 `shadow_unrelated` clippy hits (enforced in P14) and clean up
  confusing or re-typed `shadow_reuse` sites (44 baseline hits; idiomatic clear rebinds may stay).
  Known sites: `block/mod.rs:241`; `block/radix_residual.rs:252-253` (re-typed `packed_len`/`total_len`);
  `block/encode/anchor.rs:497-498`; `block/encode/mod.rs:74, 104`; `let row_id = row_id as usize;`
  (`block/decode/mod.rs:347`; `block/query/scalar.rs:240, 729, 750`; these disappear with u32
  indexing helpers); `codecs/symbol/train.rs:355/358` (`sym_scratch`); `codecs/symbol/encode.rs:174/183`
  (`lut`); `util/crc32c.rs:8/26` (`byte_idx`); `util/wire.rs:1116` (`lane`); `block/decode/columnar.rs:87`
  (`mut row_pos`); `frse-arrow/lib.rs:368/385` (`raw_views`, `buffers`).
  (dd15074) The 6 library `shadow_unrelated` hits are gone, by a rename or by removing the first
  binding (`decode_packed_groups4` borrows `quarters` in place; the training split is built inside
  its collector); with P9.05, `--all-targets` has 0 too. `shadow_reuse` went 65 -> 44 (P6-P8
  destructures had grown it from 47). Re-typed or far-from-origin rebinds got their own names:
  `row_index` for a widened `row_id` (the four known sites; the helpers keep taking `usize`, as
  `eq`/`byte_len` already called them), `dictionary_index`, `row_range` (`decode_range`),
  `row_bounds` (`make_quarters`), `anchor_start`, the bucket bounds, `new_total` (`add_row_len`);
  `encode_source` maps `options.scratch` once and matches on `select_anchor_mode` directly. Kept as
  idiomatic: `let Some(x) = x else`, enum payload bindings (`Bound::Included(bound)`), borrowed
  views right after a destructure (`let payload = payload.as_slice()`, 24 in the filter scans and
  one in `framed.rs`), checked or normalized values (`checked_code`, the `hash` 0 -> 1 remap,
  `u32::try_from`), and the `rows` that `encode_whole_dictionary` hands back on failure. The other
  known sites (`radix_residual.rs`, `crc32c.rs`, `lane`, `row_pos`, frse-arrow) no longer shadow.
- [x] **P9.02** Aliases and duplicated state. (dd15074)
  - [x] `let x_len = x.len()` alongside repeated `x.len()`: `codecs/symbol/encode.rs:223, 249`;
    `codecs/symbol/train.rs:238`; `block/decode/mod.rs:121` (`num_rows` alongside `self.num_rows` at `:128`);
    `block/query/filter/compare.rs:373` (`bound_len` in one arm, with `bound.len()` ×6 in the other,
    `:318-332`); `block/query/filter/eq.rs:96` (`needle_len`); `block/encode/select.rs:292` (`sampled_slots`);
    `block/wire.rs:609-610`; `frse-arrow/lib.rs:444, 556` (`row_count()` vs `num_rows`), `:338-343`
    (`range.clone()` ×3), `:601, 604` (`len.div_ceil(8)` computed twice).
    All `source_len`s, all five `needle_len`s in `eq.rs`, `bound_len`, and `sampled_slots` are gone;
    `decode_all_into_impl` tests its `row_count` local; `read_framed_body` drops `flags` and keeps
    `row_count`, the one widening of `header.row_count`. frse-arrow: the `row_count()`/`num_rows`
    pair went with 6d5303d; the validity closures take `range` by move (one clone left per call,
    for `decode_range`); `extract_arrow_validity` computes `byte_len` once.
  - [x] Three names for the same `N - 1` mask: `codecs/symbol/decode.rs:383-384, 531-532`; `codecs/symbol/query.rs:206-208`.
    One `mask = N - 1` per tier; the code words widen to `usize` before masking.
  - [x] `codecs/symbol/wire.rs:221-229`: `num_rows` is passed alongside `offsets`, which already has
    `num_rows + 1` entries. Drop the parameter, or assert they agree. `validate_rows_stream`
    asserts they agree (637e88c); kept as a pair assertion against the caller's layout.
  - `block/encode/select.rs:813` (covered by P1.22).
- [x] **P9.03** Too many variables in scope: in `block/decode/framed.rs:957-998` (and the copy at
  `:1272-1313`), 12 parallel locals (`safe_endN`, `curN`, `rowN`, `posN`) are in scope at once. Use a
  per-quarter state struct array `[QuarterState; 4]`. (6d2c8c9) `decode_prefix_rows_four_quarter`
  keeps per-lane arrays (`safe_ends`, `rows`, `offsets`, `cursors`) and one lane loop; arrays rather
  than a struct because the state is `usize`, which struct fields may not hold. Bench neutral
  (geomean -0.01%). The copy in `decode_prefix_symbol_batched` keeps its 12 locals with a comment:
  the same change there cost `1_LowCardEnums` `starts_with` 16-18% (three A/B runs) and `lt` 4-8%
  across regimes through code layout (see P4.08).
- [x] **P9.04** Values computed or checked far from their use (the place-of-check to place-of-use gap):
  - [x] `block/block_ref.rs:451` `len() - 4` relies on the constructor check and duplicates
    `parse_header_and_verify_checksum` (`block/wire.rs:258-266`). Reuse that function. (dd15074)
  - [x] `block/encode/select.rs:485` `raw_full` is computed before the early-return guard at `:486`.
    (dd15074) Also `flat` is now built only where it is encoded, after the early return.
  - [x] `codecs/mini_block.rs:977` `full_power_of_two` is first used 33 lines later. (6d5303d; the
    name is gone with the P6.07 dedupe.)
  - [x] `frse-arrow/lib.rs:362 → 380` and `:439 → 456`: `dict_bytes` is length-checked about 18 lines
    before its use. (6d5303d; `dictionary_view_parts` checks and uses it together.)
  - (`block/wire.rs:596, 1018-1019` are in P2.05.)
- [x] **P9.05** (Finding) `shadow_unrelated` outside the audited library code: 32 hits in library
  test modules (`codecs/mini_block.rs`, `codecs/symbol/wire.rs`, `util/wire.rs`), integration
  tests (`wire_golden.rs`, `wire_safety.rs`), and the bench harness (`benches/frse/main.rs`), which
  would fail P14.01 once the lint is on workspace-wide. (dd15074) Single-use readers are inlined,
  repeated test buffers get per-case names, and the bench timing loops are scoped blocks.

## Phase 10: Allocation on hot paths

*Suggested commits: 3 commits — (1) P10.01–P10.02 (query scratch); (2) P10.03–P10.05 (scratch
construction, algorithmic, cached clones); (3) P10.06 (`frse-arrow` copies).*

Bench each change (`AGENTS.md`). Encode-time sample buffers are acceptable under the agreed policy
and deferred (P10.07).

- [x] **P10.01** Per-row allocation. (9b8b268) Thread-local reusable slots (`util/scratch.rs`,
  take/use/put-back, so a nested use from a user predicate gets its own buffer) instead of
  threading `CodecScratch` through the query API; `release_thread_scratch` frees them.
  - [x] `block/query/mod.rs:47` `with_decoded_valid_row` allocates a `Vec` per call for rows over 256 B
    (used by `row_eq`, `compare_rows`, `hash_row`, `contains`). Thread `CodecScratch` through.
  - [x] `block/query/scalar.rs:77, 385, 466, 599` wrappers create a fresh `Vec::new()` scratch per call.
  - [x] `codecs/symbol/query.rs:889, 922-924`: `row_buf = Vec::new()` grows with `resize` inside the
    per-row filter loop. Pre-size it, or take it from scratch.
  - The long-row path is a `#[cold]` out-of-line function: inlining the thread-local access into
    the per-row filter loops cost prefix-frame `eq`/`lt` 4-7%.
- [x] **P10.02** Per-predicate-call allocation. (9b8b268)
  - [x] `codecs/symbol/query.rs:280-524` (9 `build_*_verdicts`) and `:555` (NFA table): `vec![..; table_cap()]`,
    up to 4096 entries. Use a scratch-owned buffer.
  - [x] `block/query/filter/whole_dictionary.rs:334` `vec![false; anchors.count()]` on every
    WholeDictionary predicate, IN, ends_with, and contains call.
  - [x] `block/query/filter/contains.rs:102-104`: three Vecs per call, bounded by 256 for
    PrefixDictionary. Use stack arrays. Thread-local slots instead: Stride8 frames are not bounded
    by 256.
  - [x] `block/query/filter/compare.rs:178` `filter_between` allocates `lower_mask`. WONTFIX: a
    thread-local mask measured 4-8% slower than the per-call `Vec` on prefix-frame blocks
    (micro-bench); the site carries a comment.
  - [x] `block/query/scalar.rs:290, 337-338` `hash_all_with` buffers.
  - [x] `block/query/filter/eq.rs:33`: a `HashSet` per `filter_in`. WONTFIX: one allocation per
    call, and a sorted binary-search lookup that could live in scratch is -24% to -37% at 200
    needles on most regimes (+12% to +78% at 16 needles; see P10.09).
  - [x] `util/bytes.rs:390` `next_prefix_upper_bound` returns a `Vec`. Write into a caller buffer.
- [x] **P10.03** Scratch construction. (0df1b87)
  - [x] `block/decode/framed.rs:62, 68, 71` `Box::new(PrefixDecodeScratch::new())` builds a 32 KiB array on
    the stack and then moves it to the heap. Allocate it directly on the heap.
  - `codecs/symbol/train.rs:59` reentrant fallback allocation: covered by P3.06.
- [x] **P10.04** Algorithmic. (0df1b87)
  - [x] `codecs/symbol/train.rs:1278` `ordered.remove(pos)` inside a loop is O(n²). Also `:1240` collects
    `(0..n)` only to pass indices, and `:1261` copies with `to_vec`.
  - [x] `codecs/symbol/wire.rs:96` `fingerprint` builds the whole wire image in a Vec before hashing.
    Hash through a streaming `WireSink`. `SipHasher24` replaces `siphash24_128(_keyed)`.
- [x] **P10.05** Cached values cloned on every access. WONTFIX: `CodecError` holds only `Copy`
  data (`&'static str`, integers, `RowError`), so both clones copy a few words and never allocate.
  - [x] `block/block_ref.rs:300` `total_raw_bytes()` clones the cached `Result` on every call.
  - [x] `util/wire.rs:1010, 1083` `OnceLock<Result<Vec<u32>, CodecError>>` clones the error on every access.
- [x] **P10.06** `frse-arrow` copies. (c18994b)
  - [x] `extract_arrow_validity` allocates (`lib.rs:602, 605`), then `normalize_validity` copies again
    (`util/bitmap.rs:217`). The offset ≠ 0 path builds it bit by bit (`:606-610`); use
    `BooleanBuffer::sliced()`.
  - [x] `build_arrow_nulls` (`lib.rs:616`) copies `validity_bytes` with `Buffer::from_slice_ref` even
    though the callers own the `Vec`. Move it with `Buffer::from_vec`.
  - [x] The WholeDictionary dictionary is copied into a new Arrow buffer on every call (`lib.rs:318,
    383, 459, 572`); see P1.21. WONTFIX: sharing the block's bytes needs shared ownership, which means
    `unsafe` `Buffer::from_custom_allocation` or a new dependency. P1.21 documents the copy.
- [x] **P10.07** *(Deferred / optional)* Encode-time allocation that could use scratch (not required to
  close this audit). WONTFIX: encode-time dynamic allocation is allowed by policy, and any savings
  are smaller than the ±1.5% run-to-run noise in the `enc` benchmark.
  - HashMaps at `block/encode/select.rs:165` and `block/encode/anchor.rs:180`; `Vec::new()` growth at
    `block/encode/anchor.rs:177, 367, 462` and `block/encode/select.rs:980, 1010`; temporary
    `anchor_slices` collects at `block/encode/anchor.rs:305, 589`; the sort copy at
    `block/encode/anchor.rs:138-164`; MDL probe buffers at `block/encode/select.rs:449-450, 490, 512, 571`
    (clone) and `977` (`to_vec`); `Box<SymbolEncoder>`.
  - Lazily allocated state that stays as-is under the policy: `AnchorTable::hashes` and
    `FrseBlock::zone_map` (`OnceLock`); `FrseBlockRef::{owned, total_raw_bytes, null_count}`;
    the thread-local scratch at `codecs/symbol/train.rs:36` and in `block/decode/framed.rs`; the
    `SeedDictionary` `OnceLock` encoder at `codecs/symbol/mod.rs:153`; the `vec![..; 1]` empty tables at
    `codecs/symbol/index.rs:74, 168-170`.
  - Left deferred: all of this is encode-time. The official bench's `enc` column moves ±1.5% from
    run to run, so savings this small are not measurable with it.
- [x] **P10.08** (Finding) Radix filters still build the packed needle in a per-call `Vec`:
  `block/query/filter/eq.rs:269, 287` (`packed_buffer`), `:634` (`packed`), and
  `block/query/filter/prefix_suffix.rs:275, 650` (`packed_prefix`). Each is one small allocation
  per call, bounded by the needle length. Use a stack array or `BOUND_SCRATCH`-style slot, and
  bench it.
  (70e65ce) The five packed paths pack into the thread-local `PACKED_NEEDLE_SCRATCH` (a stack
  array would need a fallback for long needles) and are `#[inline(never)]`, since inlining the
  thread-local access cost `filter_eq`'s `PrefixDictionary` loop 4-7%. `apis --block-kb 4`:
  6_UuidsHashes `filter_eq` +10%, `filter_starts_with` +7.7%; flat at 1 MiB.
- [x] **P10.09** (Finding) `filter_in` above `LINEAR_IN_NEEDLES_MAX` (8) hashes every candidate
  row with SipHash. A sorted binary-search lookup measured +12% to +78% at 16 needles on five of
  eight regimes (-6% to -14% on UnsortedUrls and UuidsHashes) but -24% to -37% at 200 on five of eight regimes. Consider a mid-size tier (binary
  search or a higher linear cutoff) up to a measured crossover.
  (bcfca28) `SORTED_IN_NEEDLES_MAX` = 64: lists of 9-64 needles binary-search a stack array of
  `(length, last 8 bytes)` keys; 8 or fewer stay linear, more than 64 keep the `HashSet`.
  `filter_in` at 1 MiB: +13% to +128% at 16 needles, +8% to +117% at 32, -2% to +99% at 64;
  4 KiB: +16% to +88% at 16. Tested by a tier proptest and a 2-200 needle integration test.
- [x] **P10.10** (Finding) The official bench does not cover the scalar row APIs (`row_eq`,
  `compare_rows`, `hash_row`, `contains`, `eq`, `lt`), `filter_between`, `filter_in`,
  `filter_ends_with`, `filter_contains_ignore_ascii_case`, `hash_all`, `might_contain_prefix`, or
  any `frse-arrow` path. Phase 10 measured them with an ad hoc micro-bench, where cells on
  unchanged source moved ±9% between builds. Add a bench group for them, with enough repeats to
  separate layout noise.
  (ee20836) `cargo bench --bench frse -- apis [--block-kb N]` (`benches/frse/apis.rs`, also run by
  `all`): the 8 synthetic regimes at 4 MiB, 1 MiB blocks by default, each cell the best of 5
  timed rounds. Tables: scalar calls in M calls/s over every row (`eq`, `lt`, `contains`,
  `row_eq` and `compare_rows` against the mirrored row, `hash_row`, `might_contain_prefix`); block
  filters in effective GB/s (`filter_eq`, `filter_starts_with`, `filter_ends_with`,
  `filter_between`, `filter_contains_ignore_ascii_case`, `hash_all`); and `filter_in` at 4, 8, 16,
  32, 64, and 200 needles (P10.09). `--block-kb 4` exposes per-call costs such as P10.08's. Best
  rounds still differ between builds through code layout, so compare builds with interleaved runs.
  First numbers (e18c83a, best of 3 runs, 1 MiB): scalar `eq` 201-690, `lt` 95-353, `contains`
  5.5-19, `row_eq` 201-637, `compare_rows` 20-207, `hash_row` 4.8-345, `might_contain_prefix`
  9.9-54 M calls/s; `filter_eq` 33-380, `starts_with` 17-4013, `ends_with` 6.2-65, `between`
  4.9-375, `contains_ignore_ascii_case` 0.77-31, `hash_all` 0.90-39 GB/s; `filter_in` from 8 to 16
  needles drops 4.6 -> 2.3 (SortedUrls), 7.0 -> 2.7 (NaturalText), and 6.9 -> 2.3
  (Utf8Multibyte) GB/s, and 200 needles run 0.74-40.5 GB/s. The `frse-arrow` part is split out
  as P10.11.
- [x] **P10.11** (Finding, from P10.10) No bench covers `frse-arrow`. The `frse` bench target
  cannot call it without adding `frse-arrow` as a dev-dependency of `frse`, and `frse-arrow` has
  no bench target. Either one needs sign-off (a new dependency edge or a new bench target).
  (f46e7f7) New bench target, no new dependency: `cargo bench -p frse-arrow --bench arrow
  [-- --block-kb N]` (`crates/frse-arrow/benches/arrow.rs`, reusing `corpus.rs`) times
  `encode_arrow`, `decode_all`, and every `FrseBlockArrowExt` decode on the 8 regimes. First
  numbers (1 MiB): `decode_all` 8.2-18.7, `to_string_array` 5.8-10.2 GB/s, except
  7_Utf8Multibyte at 1.46 against 12.3 for `to_binary_array` (UTF-8 validation of multibyte
  rows); at 4 KiB `encode_arrow` runs 0.005-0.12 GB/s (per-block training).
- [x] **P10.12** (Finding, from P10.10) Per-call setup dominates small blocks. With
  `apis --block-kb 4`, `filter_eq` on 5_NaturalText falls from 183 GB/s (1 MiB blocks) to 6.3
  (about 0.65 µs per call), `filter_ends_with` on 8_HeteroMix from 65 to 3.7, and `filter_in`
  at 200 needles to 0.02-0.9 GB/s (the per-call needle `HashSet` that P10.02 kept was measured
  at 1 MiB only). Profile which setup costs (Symbol verdict tables, the needle set, P10.08's
  packed needles) matter at page sizes such as 4-64 KiB before changing any of them.
  (ed2dfb7) Profiled at 4 KiB: Symbol-block filters spent nearly all their time building the
  first-token verdict tables (one memcmp per symbol, and symbols x needles for `IN`). The
  eq/prefix/suffix builders now compare phrases as masked big-endian `u128`s, and
  `build_in_verdicts` binary-searches sorted needle heads. `apis --block-kb 4`: `filter_eq`
  +42% to +133% and `filter_starts_with` +20% to +136% on JsonLogs, NaturalText,
  Utf8Multibyte, and HeteroMix; `filter_in` +25% to +950% there; 1 MiB HeteroMix +19% to +207%.
  The same masking in the `lt`/`le`/`gt`/`ge` builders was dropped: HeteroMix `filter_between`
  +29%, but NaturalText -11% to -15% at 4 KiB. The decoded-path `filter_in` cost left is P10.13.
- [x] **P10.13** (Finding, from P10.12) On decoded blocks (Urls, Uuids), `filter_in` at 200
  needles spends most of each 4 KiB call (about 10 µs) building the needle `HashSet`, once per
  block. Fixing it needs a public API change: a prepared `IN` set (or prepared predicate) built
  once per query and passed to every block's filter, which would also carry the sorted tier and
  the Symbol needle heads. Recommended if small-page `IN` lists matter; measure with
  `apis --block-kb 4`. (53ed1c7) Added `InSet<'a>` (`Send + Sync`, carrying `NeedleLookup`,
  `NeedleLenBounds`, and lazy `OnceLock<NeedleHeads>`) and `FrseBlock::filter_in_set` (`filter_in`
  delegates to it), with integration tests across all layouts/tiers and `apis` bench coverage.
  `apis --block-kb 4` (`filter_in_set` vs `filter_in`): at 200 needles, 2.1×–15.5× faster across
  all 8 regimes (`1_LowCardEnums` 0.95 → 14.7, `2_SortedUrls` 0.41 → 1.72, `3_UnsortedUrls` 0.41 →
  1.59, `4_JsonLogs` 0.31 → 1.75, `5_NaturalText` 0.26 → 0.98, `6_UuidsHashes` 0.53 → 1.13,
  `7_Utf8Multibyte` 0.37 → 1.61, `8_HeteroMix` 0.20 → 0.73 GB/s); at 64 needles, +30% to +233%.

## Phase 11: Buffer bleeds and the padding contract

*Suggested commits: 1 commit (P11.01).*

- [x] **P11.01** Implement and document the finalized padding contract:
  - **Bulk decode** (`decode_all_into_impl`, `block/decode/mod.rs:115`): zero
    `output[total_raw_bytes..total_raw_bytes + DECODE_BUFFER_PADDING]` after decoding (deterministic,
    prevents stale-scratch leaks, one 64-byte fill per block).
  - **Single-row decode** (`decode_row_into_slice`): explicitly document that `[len..len +
    DECODE_BUFFER_PADDING]` is undefined SIMD scratch space (avoids per-row zeroing overhead on
    short-string random access).
  - Update the `DECODE_BUFFER_PADDING` doc (`config.rs:24-27`) and the `decode_all_into` doc
    (`block/decode/mod.rs:60-63`).
  - Covers: P1.09 (stale thread-local scratch); SIMD radix stores writing neighbour rows' characters past
    `decoded_len` (`codecs/radix/decode.rs:220-296, 332-378`); anchor-table bytes of neighbouring anchors
    written into padding (`block/decode/mod.rs:482-491`; `block/decode/whole_dictionary.rs:34-70`;
    `block/decode/framed.rs:333, 415`).
  - Add an invariant test: decode every fixture with dirty (`0xAA`-filled) output buffers and check that
    `decode_all_into` padding is all zeros afterwards.
  - (3df2501) All parts done. The dirty-buffer check lives in `verify_block_roundtrip_and_queries`
    (`tests/integration/roundtrip.rs`), so it runs on every block the roundtrip tests build; nullable
    fixtures are not routed through it, but the fill is unconditional in `decode_all_into_impl`.
    Bench (official_synth, best of 3): geomean readback 10.51 -> 10.42 GB/s, within noise.
- Latent stale data in the reused `group_buf` (`util/wire.rs:844, 852, 863`): covered by P1.15.

## Phase 12: Comments and documentation

*Suggested commits: 2 commits — (1) P12.01–P12.03, P12.05 (magic numbers, stale docs, comment style,
`# Panics` docs); (2) P12.04 (100-column line wrapping + integration test).*

- [x] **P12.01** Magic numbers: name each one and comment why it has that value. (6d059ee)
  - [x] `0x9E37_79B1` (Fibonacci hashing): `block/encode/select.rs:965`, `codecs/symbol/index.rs:47, 90`.
    Use one named const.
  - [x] `block/encode/select.rs`: `.min(256)` (`:984`); holdout sizes 32 / 96 / 6 KiB / 8 / 16 (`:533-545`);
    the 95% ceiling (`:909`); front-coding thresholds `* 3` / `< 128` (`:583-584`; also
    `block/encode/anchor.rs:735`).
  - [x] `codecs/radix/encode.rs`: 92% (`:352`), 48 (`:355`), 95% (`:407`), 98% (`:584`), `< 3` and
    `len - 4` (`:607`), 24 / 256 / 3000 / 55 (`:472-474`), PFOR budgets `/16` and `/10` (`:96-97, 150-151`; P6.02).
  - [x] `codecs/symbol/train.rs`: `4 + 256 + 256 + total_raw` (`:457`), 1.2 (`:1007-1008`), 1.5 (`:1034`),
    6.0 (`:1094, 1099`), scratch capacities 48_000 / 8192 / 16_384 / 2048 (`:199-215`).
  - [x] `codecs/symbol/decode.rs:47` `lens & 31`.
  - [x] `block/decode/framed.rs`: thresholds of 32 vs 16 rows (`:169` vs `:625`), `total_tokens >= 64` (`:276`),
    and why the scratch limit leaves `2 × PADDING` of slack (`:1265`).
  - [x] `block/query/filter/contains.rs:100` (16); `block/query/filter/whole_dictionary.rs:158` (why the last
    group is excluded: `quarter3.groups.start + 1 < end`); `block/query/scalar.rs:185-225` (why it falls back
    to a full decode when prefixes differ).
    - The `quarter3.groups.start + 1 < end` check lives in `block/decode/whole_dictionary.rs`; the
      comment went there.
  - [x] `0x0F` / `0x3F` masks (`block/query/filter/prefix_suffix.rs:399, 460`; `block/query/filter/contains.rs:299`).
  - [x] `block/query/filter/compare.rs:349` uses raw verdict codes 0/1/2/3 plus a comment, though a
    `Verdict` enum already exists. Extend the enum.
    - Done differently (6d059ee): the codes are named `ANCHOR_VERDICT_*` `u8` constants. An enum
      version cost `5_NaturalText` `lt` 7% (25.6 vs 27.5 GB/s, best of 7); with the named codes it
      matches baseline.
  - [x] `util/bytes.rs:308, 371` (the `<= 4` and `<= 8` cutoffs); `util/bytes.rs:187` (`// represents -1`
    should be a full sentence explaining the wrapping trick).
  - [x] `util/crc32c.rs:4, 37` (`REVERSED_POLYNOMIAL` and `TABLES` have no docs).
  - [x] `frse-arrow/lib.rs:498` `MAX_INLINE_VIEW_LEN = 12`: cite the Arrow view spec.
- [x] **P12.02** Stale or wrong comments and error messages. (6d059ee)
  - [x] `docs/ARCHITECTURE.md:83` lists `validate_borrowed_validity` under `util/bitmap.rs`, but it lives
    in `block/wire.rs:271`. `copy_validity_range` exists in both `util/bitmap.rs` and
    `block/decode/columnar.rs`: deduplicate the function, then the doc.
    - Not a duplicate: the `FrseBlock` method in `columnar.rs` wraps the `util/bitmap.rs` function.
      Only the doc was wrong; `ARCHITECTURE.md` now lists each helper where it lives. The same pass
      fixed the lib re-export list, `config.rs` contents, `util/wire.rs` names, `query/mod.rs` helper
      names, and the `PrefixDictionary` row layout.
  - [x] `block/query/filter/compare.rs:139` says zone maps are "cached or wire-loaded", but they are never
    on the wire.
  - [x] `sym_dict` in comments (`block/mod.rs:980`, `block/encode/select.rs:334`).
  - [x] Anchor-table errors say "symbol payload decoded length does not match row length" for a `>` bound
    (`block/wire.rs:1048, 1197`).
  - [x] `Sym8`/`Sym12` in docs (P5.04).
- [x] **P12.03** Comment style: full sentences, a capital letter, and a trailing period. (6d059ee)
  - [x] Missing periods: `CompareOp` variant docs (`block/mod.rs:359-369`) and several field docs (sweep each file).
  - [x] Exclamation marks and informal fragments: `block/decode/columnar.rs:141` "(no per-row dispatch!)",
    `block/query/prune.rs:196-197`, `block/decode/framed.rs:1181` "(~1 ns)".
- [x] **P12.04** Lines over 100 columns. rustfmt doesn't wrap comments on stable, so wrap them by hand.
  (2e409ab) Every library and test line fits; `tests/integration/line_width.rs` checks `src`, `tests`
  and `frse-arrow/src` (benches stay out of scope, per NA.02).
  - Library code lines (13): `errors.rs:107`; `block/decode/columnar.rs:232, 252, 312`;
    `block/query/filter/whole_dictionary.rs:37, 55, 56, 57, 58, 59, 84`; `block/query/filter/contains.rs:389`;
    `codecs/radix/mod.rs:675` (test module). Break up the expressions; rustfmt gives up on them.
  - Library comment lines (99), per file: `block/mod.rs` 10, `block/query/scalar.rs` 8, `util/wire.rs` 6,
    `block/decode/mod.rs` 6, `codecs/symbol/train.rs` 5, `codecs/symbol/query.rs` 5, `codecs/symbol/mod.rs` 4,
    `block/radix_residual.rs` 4, `block/decode/columnar.rs` 4, `block/block_ref.rs` 4,
    `codecs/symbol/index.rs` 3, `codecs/radix/mod.rs` 3, `codecs/radix/decode.rs` 3, `block/wire.rs` 3,
    `block/encode/anchor.rs` 3, `block/decode/framed.rs` 3, `util/bytes.rs` 2, `util/bitmap.rs` 2,
    `codecs/symbol/encode.rs` 2, `codecs/mini_block.rs` 2, `block/query/mod.rs` 2,
    `filter/whole_dictionary.rs` 2, `filter/mod.rs` 2, `block/encode/select.rs` 2, `block/encode/mod.rs` 2,
    `config.rs` 1, `codecs/symbol/decode.rs` 1, `codecs/radix/encode.rs` 1, `codecs/mod.rs` 1,
    `block/query/prune.rs` 1, `filter/compare.rs` 1, `block/decode/whole_dictionary.rs` 1.
  - Test lines (71): `codec_invariants.rs` 20, `wire_safety.rs` 12, `memory_bounds.rs` 9, `roundtrip.rs` 7,
    `wire_golden.rs` 5, `columnar_io.rs` 5, `query_surface.rs` 4, `nullability.rs` 4,
    `property_differential.rs` 3, `row_bounds.rs` 1, `main.rs` 1 (all under `crates/frse/tests/integration/`).
    Long string fixtures can use `concat!` or `\` continuation.
  - [x] Add a CI check as a submodule under `crates/frse/tests/integration/` (wired from
    `tests/integration/main.rs` per `AGENTS.md`), since rustfmt cannot wrap comments on stable.
- [x] **P12.05** Public functions that can panic after Phase 2 get a `# Panics` section. Enable
  `clippy::missing_panics_doc` in P14.01. (6d059ee) All 12 functions the lint flagged are
  documented; the lint has no hits left.

## Phase 13: File and type layout

*Suggested commits: 1 commit (P13.01).*

Order: the main public types and entry points come first; within a type, fields, then nested
types, then methods; helpers sit below their callers.

- [x] **P13.01** Reorder definitions to match top-down layout: (0a95e7e) Pure moves; bench geomean
  -0.15% (`7_Utf8Multibyte` `sw` is bimodal in both builds; best of 12 is 374.3 base vs 393.4).
  - [x] `block/mod.rs`: `FrseBlock` (`:966`) comes after about 600 lines of helper types.
  - [x] `block/encode/select.rs`: the entry point `select_anchor_mode` (`:804`) is near the bottom.
  - [x] `block/block_ref.rs`: `FrseBlockRef` comes after the private `BorrowedMetadata`.
  - [x] `block/decode/framed.rs`: `decode_framed` (`:486`) comes after about 480 lines of helpers;
    `StitchQuarter` (`:1173`) is far from `Quarter` (`:78`).
  - [x] `block/decode/columnar.rs`: the public `impl FrseBlock` is at `:349`.
  - [x] `codecs/mini_block.rs`: the `MiniBlockIds` struct is at `:50` but its `impl` starts at `:524`.
  - [x] `codecs/symbol/train.rs`: the entry points (`:263`) come after helpers; `TrainContext` (`:421`) is
    defined after its use (`:338`).
  - [x] `codecs/symbol/decode.rs`: private helpers (`:13-130`) come before the public `impl`.
  - [x] `codecs/symbol/index.rs`: the main type `PhraseIndex` (`:152`) is last.
  - [x] `util/wire.rs`: `SPARSE_GROUP_BW_TAG` (`:255`) is defined mid-file, not with `PACKED_GROUP_SIZE`.
  - [x] `util/bytes.rs`: the public entry `find_substring_pos` (`:296`) comes after private helpers.
  - [x] `config.rs`: private tuning constants come before the public `CodecConfig`.
- WONTFIX **P13.02** *(Deferred / optional)* `SkeletonTemplate` (about 400 bytes) is returned by value and
  then boxed (`codecs/radix/encode.rs:360-364`); the 16-field `AnchorSample` is returned by value.
  Both are built once per block on the encode path (`discover_skeleton` and `collect_anchor_sample`),
  so the copy is a few hundred bytes next to a full-block sample scan. Boxing earlier would not remove
  it either: `Box::new` still builds the value on the stack and moves it. Nothing to measure.

## Phase 14: Turn on the lints and verify

*Suggested commits: 1 commit (or enable each lint in the commit that finishes its phase, with P14 as
the final cleanup & verification commit).*

Turn each lint on in `[workspace.lints.clippy]` / `clippy.toml` once its phase has no hits left, so the
codebase can't regress.

- [x] **P14.01** Enable finalized Clippy lints and thresholds: (b0f1ef9)
  - [x] `too-many-lines-threshold = 70` (after P7)
  - [x] `too-many-arguments-threshold = 6` (after P6.01)
  - [x] `clippy::cast_possible_truncation`, `cast_possible_wrap`, `cast_sign_loss` (after P4.02)
  - [x] `clippy::shadow_unrelated` (after P9.01; `shadow_reuse` stays off)
  - [x] `clippy::fn_params_excessive_bools`, `clippy::struct_excessive_bools` (after P6.03)
  - [x] `clippy::missing_panics_doc` (after P12.05)
  - [x] `clippy::allow_attributes_without_reason` (after P7 removes library `#[allow]`s and NA.04 audits `frse-arrow` tests)
  - *(Finalized off: `clippy::integer_division` stays off workspace-wide after P4.03 audit; `clippy::shadow_reuse` stays off.)*
  - Library code had no hits. The `--all-targets` hits were fixed in place: unit-test casts use
    `util::narrow`, integration tests and bench setup use `try_from`, and three unit tests over
    70 lines were split. Scoped `#[expect]`s, each with a reason: the three cast lints on
    `benches/frse/parquet_codecs.rs` (the timed reference codecs truncate on purpose for
    varint/zigzag), `f64 -> usize` in `corpus.rs` `zipf_idx` and in one `real.rs` statement, and
    `too_many_arguments` on three `real.rs` bench drivers. Every other `#[allow]` became
    `#[expect]`, so no `#[allow]` is left in `crates/`. The dev-only `official_baselines` crate
    keeps its own `[lints]` (it needs `unsafe` for FFI) and dropped `expect_used = "warn"` to
    match the workspace. CI runs the same `cargo clippy --workspace --all-targets --all-features
    -- -D warnings`, so it enforces this lint set unchanged.
- [x] **P14.02** Remove `.clippy-strict/` (P0.04). Its thresholds now live in `clippy.toml`, and the
  Progress metrics commands use plain `cargo clippy`.
- [x] **P14.03** Re-run a full audit, update [Progress metrics](#progress-metrics), and record what
  remains. Measured at `b0f1ef9` (the "Final" column); new findings P4.11 and P5.07.

### What remains

Open items after Phase 14 and the cleanup commits (P2.09's last rows, P4.07, P4.11, P5.07,
and P10.08-P10.12 are done). None of them breaks the enabled lints.

- **P4.08** Find why `7_Utf8Multibyte` `starts_with` is layout-sensitive; then take the counter.
- **P5.06** Prefix the remaining generic `offsets` names when touching those functions.
- **P10.07** Encode-time allocation that could use scratch (deferred, optional).
- **P10.13** A prepared `IN` set / predicate so `filter_in` stops rebuilding its needle set on
  every block (public API change; needs sign-off).
- **Not yet audited:** integration tests (NA.01), benches (NA.02, where the cast `#[expect]`s
  above live), fuzz targets (NA.03), and `frse-arrow` tests (NA.04). Clippy now checks the first
  two and the last for the enabled lints (`fuzz/` is its own workspace and only gets
  `cargo check`), but none of the four has had the Tiger Style review.

## Accepted deviations (no work)

- **64-bit `usize` required** (`const _: () = assert!(usize::BITS >= 64)`): 32-bit targets (e.g.
  `wasm32`) are not supported.
- **`usize` for internal indexing, locals, and parameters** (never in struct fields we define).
- **Dynamic allocation** for owned outputs and encode-time sample buffers (P10.07 deferred).
- **Single-row decode padding** (`decode_row_into_slice`): tail bytes past `len` remain documented
  undefined SIMD scratch space; only bulk decode (`decode_all_into`) zeroes padding.
- **Rust-idiomatic control flow**: `else if` chains stay `else if` (avoiding
  `clippy::collapsible_else_if`) and early-return `if !` guard clauses stay flat.
- **Lints left off**: `clippy::shadow_reuse` and `clippy::integer_division` (audited in P4.03/P9.01,
  not enforced workspace-wide).
- **Workspace `[profile.release]` `overflow-checks = false`**: Cargo ignores dependency profiles in
  downstream builds, so enabling it in the workspace would only skew `cargo bench` away from real
  consumer codegen. Overflow checking is enforced automatically in `cargo test` (`dev`) and pinned
  on in `fuzz/Cargo.toml` (`P0.03`), while untrusted boundaries use `checked_*` and structural
  invariants use always-on `assert!`.
- **Dependencies**: `fearless_simd` replaces `unsafe` SIMD in `frse`; `frse-arrow` exists to depend
  on Arrow.
- **Tooling**: Rust is the primary tool. The Python reference (`docs/python_reference/`) is
  documentation, not tooling. The CI YAML shell steps and `benches/ffi/build.rs` are outside library
  scope.
- **`len` as an abbreviation**: kept as Rust std vocabulary.

## Not yet audited

*Suggested commits: 1–2 commits after Phase 14 (or audit alongside relevant phases).*

These were outside the Dec 6 audit. Audit them before calling this done.

- [x] **NA.01** `crates/frse/tests/integration/*` (about 9k lines): Tiger wants each test to state its goal
  and method in a top comment, and to cover valid data, invalid data, and the transition between
  them. Also check line widths (P12.04). (a03d0d9) Audited all 75 integration tests: added
  goal-and-method top doc comments to all 22 remaining tests (`baselines_roundtrip.rs`,
  `line_width.rs`, `memory_bounds.rs`, `roundtrip.rs`, `row_bounds.rs`, `wire_safety.rs`),
  verified zero `#[allow]` attributes (all remaining `#[expect]`s carry reasons), and kept
  100-column line widths enforced by `line_width.rs`.
- [x] **NA.02** `crates/frse/benches/` (bench harness and corpus code). (a03d0d9) Audited
  `benches/frse/` and `benches/ffi/src/`: all `#[expect]` attributes carry reasons and pass
  `cargo clippy --all-targets -- -D warnings`; wrapped all >100-column lines in `corpus.rs`,
  `main.rs`, `parquet_codecs.rs`, and `real.rs`; extended `tests/integration/line_width.rs` to
  enforce 100 columns across `benches/frse`, `benches/ffi/src`, and `fuzz/fuzz_targets`.
- [x] **NA.03** `fuzz/fuzz_targets/*` (4 targets): check that every wire-reading entry point has a
  target, and that the round-trip target exercises the pair assertions added in P2.04. (8f144f0)
  Audited all 4 targets against every public wire-reading entry point (`FrseBlock::from_bytes`,
  `FrseBlockRef::from_bytes_checksummed`/`from_bytes_trusted`, `SeedDictionary::from_bytes`,
  `verify_block_checksum`) and P2.04/P11.01 invariants: added `verify_block_checksum`,
  `DecodeLimits` rejection, and `filter_in_set` to `frse_block_from_bytes`; added
  `verify_checksum`, `decoded_buffer_len`, `valid_count`, `is_null`, `is_materialized`, OOB row-id
  checks, `to_owned_block`, and external-seed lazy open to `frse_block_ref_from_bytes`; added
  `compressed_bytes()` check to `seed_dictionary_from_bytes`; added `verify_block_checksum`,
  `block_ref.verify_checksum`/`to_owned_block`, and dirty-buffer `decode_all_into` zeroed-padding
  check (P11.01) to `roundtrip`. Verified `fmt`, 100-col width, and `clippy -- -D warnings` on
  `fuzz/`.
- [x] **NA.04** `crates/frse-arrow` tests (`lib.rs:635+`, including the `#[allow(..)]` at `:636`).
  (a03d0d9) Split the 173-line roundtrip test into focused ≤70-line tests with top doc comments,
  removed the module-level `#[expect(clippy::too_many_lines, clippy::cognitive_complexity)]`
  completely, and added boundary tests for empty arrays, all-NULL arrays, the 12B/13B inline view
  cutoff, `encode_arrow_with_options`, and OOB take errors.
