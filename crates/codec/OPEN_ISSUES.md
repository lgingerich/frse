# `crates/codec` open issues

Findings from the December 2026 thermo review of `42130e9` that were **not** fixed in the follow-up,
because each one needs a product decision, a benchmark, a dependency or lint change, or a
restructuring that AGENTS.md says to ask about first. Every finding with a clear fix was fixed
in the same change.

## Decisions needed

### 1. `WholeDict` deserialization allocates far more than its input (trust boundary)

- **Where:** `src/block/wire.rs`, `VectraBlock::from_bytes`, `WholeDict` branch.
- **Problem:**
  - A constant 64-row mini-block group costs about 1 wire byte.
  - `from_bytes` still builds `row_lens` and `row_out_offsets`, which take 8 bytes per row.
  - Measured: a 1.18 MB wire declaring 67M rows allocated 545 MB, about 462×. A wire declaring `num_rows = u32::MAX` would need about 34 GB.
  - This breaks ARCHITECTURE.md invariant 4 ("no unbounded allocation"). The `from_bytes` docs now state the ceiling.
- **Options:**
  - (a) **Row cap.** Add a `MAX_ROWS_PER_BLOCK` constant that `from_bytes` enforces, and that `encode` enforces too (with a documented panic). This needs a number; 64 KB pages suggest something like 2^20.
  - (b) **Lazy metadata.** Stop storing per-row metadata for `WholeDict`:
    - `byte_len` becomes the anchor length of `mini.get(row)`.
    - Offsets are computed inside `decode_all`.
    - This falls out of item 4.
- **Recommendation:** (a) now, (b) as part of item 4.

### 2. `SeedDictionary` persistence, identity and sharing

- **Where:** `src/sym/mod.rs` (`SeedDictionary`), plus `src/block/wire.rs` and `src/block/encode.rs`.
- **Persistence (introduced by `42130e9`):**
  - The commit made the dictionary fields crate-private and removed every way to serialize them.
  - A seeded block leaves its dictionary out of the wire.
  - A `SeedDictionary` can only come from `WarehouseProfiler::analyze` in the same process.
  - Result: saved seeded blocks cannot be decoded after a restart.
- **Identity:**
  - The wire does not record which seed a block was encoded with.
  - Decoding with a wrong seed that happens to be compatible returns `Ok` with corrupted rows. This was reproduced with a case-swapped JSON seed.
- **Sharing:** both `encode_with_seed` and `from_bytes` deep-copy the seed tables for every page, about 140–400 KB per 64 KB page. That defeats the purpose of a shared seed.
- **Proposed fix, if cross-process use is intended:**
  - Add `SeedDictionary::to_bytes` and `SeedDictionary::from_bytes` (rebuilding the encoder from the dictionary).
  - Write an 8-byte fingerprint of the seed into the block header when flag bit 3 is set (a wire format change), and add a `CodecError::SeedMismatch` variant.
  - Hold the dictionary in an `Arc` instead of cloning it per page.
- **Proposed fix, if not:** document that external-seed blocks only work within one process, and still add the `Arc`.

### 3. `row_eq` on crafted `Sym` payloads

- **Where:** `src/block/query.rs`, `row_eq`.
- **How `row_eq` works:** when two rows share a prefix and residual mode, it compares their compressed payload bytes.
- **What is now guaranteed:**
  - `from_bytes` now rejects every non-canonical radix payload, U12 tail and bit-packed tail.
  - So for radix payloads, equal rows have equal bytes.
- **What can still go wrong:** a crafted wire can spell the same `Sym` residual with different code sequences, for example `"ab"` as one code in one row and `"a" + "b"` in another. `row_eq` then returns `false` for rows that decode equal.
- **Why it isn't fixed:** checking for this means re-running the encoder's parse inside `from_bytes`.
- **Options:**
  - (a) Document that `row_eq` is exact only for blocks produced by this encoder.
  - (b) Compare decoded rows for `Sym` rows (slower).
  - (c) Re-encode during validation (expensive).
- **Recommendation:** (a). Blocks produced by the encoder are always correct, and an attacker who controls the wire already controls the content.

## Restructuring (AGENTS.md: ask first)

### 4. One `AnchorFrame` enum instead of mode-specific fields spread through the struct

- **Where:** `src/block/mod.rs:129-168`, with mode logic in all five `block/` files.
- **Evidence:**
  - About 50 `anchor_mode` branches.
  - 21 `Option` checks on `whole_ids`.
  - A `u8::MAX` "no anchor" marker tested at 7 sites.
  - The prefix lookup written 3 times: `prefix_slice`, `copy_prefix_simd`, `copy_prefix_fast`.
  - 7 full struct literals.
- **Proposal:**
  - `enum AnchorFrame { WholeDict { table, ids, hashes }, Stride8 { table, prefix_len }, Mined { table, row_anchor, prefix_len }, Direct }`.
  - `AnchorTable::get(i)`.
  - `enum DictRef { Inline, External(Arc) }`.
  - Each frame owns its `prefix`, `write_wire` and `read_wire` in `block/anchor.rs`.
  - Estimated −300 to −400 lines.

### 5. Generic symbol-decode kernels

- **Where:** `src/block/decode.rs` (1,446 lines) and `src/sym/decode.rs` (674 lines).
- **Evidence:**
  - About 45 hand-written decode loops, one per combination of code width (U8/U12/U16), table width (16 or 32 bytes) and lane count (1 or 4).
  - `unpack_u12_*` is defined twice, with 15 more inline copies of the unpack expression.
  - 8 copies of the bit-reader loop.
- **Dead fallbacks:**
  - The `if let Ok(t) = <&[_; 256]>::try_from(&x[..256])` fallbacks can never run, because the `[..256]` slice panics first.
  - If they did run, they would skip decoding but still advance the output cursors.
- **Proposal:**
  - A code-reader trait with one implementation per code format.
  - Table entries as `&[[u8; W]]`, with `W` a const generic.
  - One generic single-stream decoder, one generic 4-lane decoder, and fixed 256-entry U8 tables checked when the dictionary is built.
  - Estimated −1,300 lines.
- **Precondition:** this is the decode hot path, so keep a benchmark showing no regression (AGENTS.md "Performance").

### 6. Each wire section owns its serialization

- **Where:** `src/block/wire.rs`.
- **Problem:**
  - The layout is spelled out three times: `to_bytes`, `compute_wire_bytes` and `from_bytes`.
  - The skeleton template is written in `block/wire.rs` but parsed in `radix.rs`.
  - Header flag bits are bare shifts, repeated in the writer and the reader.
  - The `Stride8Prefix` prefix-length table hand-codes what `write_compact_u32_slice` already produces.
- **What is already done:** drift between `to_bytes` and `compute_wire_bytes` is now caught when parsing (the `into_canonical` check) and by tests.
- **Proposal:**
  - Give `RadixModel`, `AnchorFrame` and `Residuals` their own `write_wire`/`read_wire`.
  - Add a `HeaderFlags` type implementing `TryFrom<u8>`.
  - Count bytes by serializing into a counting sink, so `compute_wire_bytes` can be deleted.

### 7. One phrase index and one greedy parser

- **Where:** `src/sym/train.rs` (1,155 lines) and `src/sym/encode.rs`.
- **Evidence:**
  - `TrainIndex::match_hash3_fast8` and `TrainIndex::match_tail` copy `SymEncoder`'s versions.
  - The bucket and overflow build is written twice.
  - The greedy loop is written about 8 times.
- **Proposal:** a `sym/index.rs` `PhraseIndex` plus `greedy_parse(src, &index, sink)`. This would bring `train.rs` back under 1k lines.

### 8. One filter driver

- **Where:** `src/block/query.rs`.
- **Evidence:**
  - Function sizes: `filter_contains` 246 lines, `filter_starts_with` 197, `filter_eq` 137.
  - Three-way verdicts are stored as bare `0/1/2` bytes.
  - `filter_eq` re-implements `broadcast_whole_dict_hits`.
  - The fast-path ladders are duplicated.
- **Proposal:** an `enum Verdict { Reject, Accept, Undecided }` and one driver over a predicate trait.

### 9. Error types

- **Where:** `src/config.rs`.
- **Problem:** `CodecError::CorruptBlock { detail: &'static str }` carries 59 different messages under one variant.
- **Proposal:**
  - Per-section leaf errors (dictionary, mini-block, anchors, residuals, header), each carrying the bad value.
  - Lift them into `CodecError` with `#[from]`.
  - Move them to `error.rs`.
- **Note:** this changes the public API.

### 10. One mode planner shared by encoder and profiler

- **Problem:** `WarehouseProfiler` (`src/profiler.rs`) re-derives the encoder's anchor-mode choice with different thresholds. For WholeDict the encoder uses a distinct ratio below 0.25, or below 0.45 when a byte-weighted test also passes; the profiler uses below 0.45 alone. For prefix modes they use different LCP tests.
- **Effect:** its `rationale` can name a layout the encoder won't pick.
- **Proposal:** one shared sampling and planning function, with named thresholds on `CodecConfig`.

### 11. Helper placement and internal encapsulation

- **Helper placement:**
  - `coprime_stride` lives in `sym/mod.rs` and creates a radix→sym dependency.
  - `lcp_len` lives in `block/mod.rs` and creates a profiler→block dependency.
  - There are 3 naive O(n·m) substring searches. One is on the `filter_contains` fallback path and has no comment noting its cost ceiling.
  - Proposal: move them into a shared `bytes.rs`.
- **Encapsulation:**
  - The `PACKED_GROUP` marker leaks to 21 call sites; a `for_each_group` method would hide it.
  - The `has_alpha16` flag plus about 20 `inv16[b] != 255` checks should become `Option<Alphabet<N>>` with a `covers()` method.

## Needs measurement

### 12. `SymWidth::BitPacked`

- **Problem:**
  - The trainer only emits general bit-packed widths 9–11; 12 is the U12 fast path.
  - Every other width falls into inconsistent catch-all arms: silent no-ops, `None` or `false`.
- **Proposal:**
  - Measure the HighRatio compression loss on the real92 corpus if general bit-packing is removed. If it is small, delete it, which removes about 200 lines.
  - Otherwise, add a `SymWidth::U12` variant. This is a public enum change.

### 13. `#[inline(always)]` and documented performance claims

- **Inlining:** there are 95 `#[inline(always)]`. They are justified on SIMD-generic code called through `dispatch!`. On scalar helpers and on 150–260-line functions they need the benchmark AGENTS.md requires.
- **Doc claims:** performance claims in doc comments have no kept benchmark behind them:
  - `encode.rs` "< 0.08 ms"
  - `query.rs` "< 5 us"
  - The radix ratios.

## Needs approval (lints, dependencies, public API)

### 14. Clippy size limits

- **Problem:**
  - `clippy.toml` sets `too-many-lines-threshold = 80` and `cognitive-complexity-threshold = 15`.
  - Those lints are in the pedantic and nursery groups, which the workspace doesn't enable, so the limits are never checked.
  - 27 production functions are over 80 lines.
- **Proposal:** enable those two lints after items 4, 5 and 8.

### 15. Property tests

AGENTS.md asks for property tests on parsers and round-trips. That needs a `proptest` dev-dependency.

### 16. Research knobs in the public API

- **Problem:** `AblationFlags` and the public fields of `CodecConfig` exist only for the benchmarks.
- **What was already done:** this change made the decode-time toggles explicitly in-memory only.
- **Proposal:** move them behind a `research` cargo feature.

### 17. Profiler report types

- **Problem:**
  - `ColumnTelemetry` has 14 public fields and `CalibrationReport` has 5. AGENTS.md requires private fields with accessors.
  - `profile_time_us` makes the report nondeterministic.
  - `SeedDictionary::wire_bytes` vs `VectraBlock::compressed_bytes` is the one remaining accessor-naming mismatch between sibling types.
