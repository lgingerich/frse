# `frse` open issues

Tracking items from the December 2026 architecture and production-readiness reviews (`PRODUCTION_REVIEW.md` Sections 1–3). All structural, wire-safety, streamlining, and data-ecosystem readiness items (`1.A`–`1.H`, `2.A`–`2.D`, `3.A`–`3.E`) have been completed.

## Resolved

- **#1 `WholeDict` `O(wire_bytes)` deserialization:** `BlockData::WholeDict` replaced per-row `row_lens` / `row_out_offsets` with per-64-row `group_out_offsets`, bounding deserialization memory strictly to `O(wire_bytes)`.
- **#2 `SeedDictionary` persistence, 128-bit identity, and `Arc` sharing:** `SeedDictionary::to_bytes` / `from_bytes` (`FSD1`), 128-bit SipHash-2-4-128 `fingerprint()` stored in the `FRSE` v1 header, `CodecError::SeedMismatch`, universal 256-byte coverage for `U12` seeds, lazy `OnceLock<SymEncoder>`, and `Arc<SymDict>` sharing across pages.
- **#4 Typed `BlockData` / `PrefixFrame` / `ResidualData`:** Eliminated 50+ `anchor_mode` branches, `u8::MAX` sentinel checks, and mode-specific `Option`/`Vec` fields via typed `BlockData::{WholeDict, Framed}`, unified `PrefixFrame` (`PrefixIndex::{Stride8, Dict}`), and uniform block-level `ResidualData`.
- **#5 Simplified `Sym` decode kernels:** Dropped `SymWidth::U16`, general `BitPacked`, and `table32` (`16B = u8x16` single-register phrases only); unified 4-quarter decoders and 4-token 128B-window SIMD helpers.
- **#6 Single-source-of-truth wire serialization & canonical v1 spec:** Added `WireSink` (`Vec<u8>` + `CountingSink`), `HeaderFlags`, `ext_flags` (`EXT_HAS_NULLS`, `EXT_HAS_CHECKSUM` CRC32C), zero-copy `FrseBlockRef<'a>`, `WIRE_FORMAT.md`, and 6 pinned cross-language golden binary vectors.
- **#7 Unified phrase index & single greedy parser:** Extracted shared `sym/index.rs` (`PhraseIndex` + `Short2Map`) and unified `sym/encode.rs` into one generic `encode_with<L: Short2Lookup>`.
- **#8 Typed `Verdict`, `in_mask` pushdown & full SQL query surface:** Added `enum Verdict { Reject, Accept, Undecided }`, active selection-mask pushdown (`in_mask: Option<&[u64]>`), SQL 3-valued nullability, full comparison/range/IN/ends-with/ASCII-CI/pluggable-collation filters, lazily cached zone-map + `O(1)` alphabet block pruning, and pluggable batch hashing (`hash_all` / `hash_all_with`).
- **#10–#12 & #17 API & Ecosystem Readiness:** Removed `WarehouseProfiler`, removed `AblationFlags`, added fallible `Result<FrseBlock, CodecError>` encode APIs, flat-buffer `i32`/`u32`/`i64` offset inputs, range/indices late materialization, dedicated zero-`unsafe` `crates/frse-arrow` workspace crate (`FrseCodecArrowExt` / `FrseBlockArrowExt` for `StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, `DictionaryArray`), `cargo-fuzz` targets, `proptest` differential suites, and relaxed MSRV to Rust `1.89.0` with a CI check.
- **Streaming `row_eq` on `Sym` blocks:** Replaced raw compressed-token comparison in `FrseBlock::row_eq` with zero-allocation streaming `sym_streams_eq`, fast-skipping identical aligned tokens while resolving differing token boundaries by decoded phrase bytes (exact even on non-greedy / adversarially crafted `U8` and `U12` wires).
- **Function-size & cognitive-complexity clippy lints:** Enabled `too_many_lines` (`120` lines) and `cognitive_complexity` (`20`) in `Cargo.toml` / `clippy.toml` and decomposed large dispatch/wire/filter/selection functions into focused helpers, retaining only two narrowly-justified `#[allow(clippy::too_many_lines)]` attributes on 4-quarter unrolled SIMD decode kernels (`decode_whole_dict_simd`, `decode_prefix_sym_batched`).

## Remaining Open Items

### 1. Blocks exceeding 4 GiB uncompressed (`u32::MAX`)

- **Where:** `src/util/input.rs`, `src/block/mod.rs` (`CodecError::LimitExceeded`), `src/codecs/mini_block.rs`.
- **Note:** Individual `FRSE` blocks cap `num_rows` and `total_raw_bytes` at `u32::MAX` (4 GiB) so in-memory row offsets remain 4 bytes/row (`Vec<u32>`). Inputs exceeding 4 GiB are cleanly rejected with `CodecError::LimitExceeded` (covered by integration tests in `tests/integration/columnar_io.rs`), and `MiniBlockIds::encode` guards against packed-ID `u32` overflow by falling back to `Direct`. Callers with multi-gigabyte columns should partition into standard 64 KB–16 MB columnar pages framed by their host container format.
- **Status:** Under review / design boundary for columnar page compression.
