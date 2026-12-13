# Architecture

Project-specific architecture and invariants for `frse`. Universal Rust workflow lives in [AGENTS.md](../AGENTS.md). The normative binary specification lives in [WIRE_FORMAT.md](WIRE_FORMAT.md). For visual pipeline walkthroughs and SIMD decode internals, see [FUNDAMENTALS.md](FUNDAMENTALS.md); for a readable pure-Python implementation of the core two-stage algorithms, see [python_reference/](python_reference).

## Purpose

The `frse` library (`crates/frse/`) implements **FRSE** (*Framed Residual String Encoding*), a self-describing, portable-SIMD columnar string codec (`FRSE` v1 80-byte directory-indexed wire format) designed for analytical databases and data warehouses (Arrow, Parquet, Vortex, Lance, DataFusion, DuckDB, Polars, Velox). It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, first-class SQL `NULL` validity bitmaps, zero-copy `FrsePage` / `FrseBuf` handles, direct-to-wire emission via reusable `FrseEncoder` (zero hidden encoder TLS), and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. Core `src/` does **not** perform file/network I/O, carry Arrow dependencies, or contain unsafe/architecture-specific FFI (Apache Arrow integration lives in the separate `crates/frse-arrow` workspace crate so `arrow-rs` major bumps never break `frse` SemVer).

## Two-Stage Layout Summary

Every `FRSE` page factors each row into two orthogonal, block-uniform stages (`row[i] = AnchorPrefix(i) || Residual(i)`). For the full algorithm walkthrough, MDL selection, worked examples, and SIMD decode internals, see [FUNDAMENTALS.md](FUNDAMENTALS.md); for exact bit layouts, section slots, and canonical invariants, see [WIRE_FORMAT.md](WIRE_FORMAT.md).

On the wire and in [`ValidatedLayout`](../crates/frse/src/block/layout.rs), every page uses an 80-byte fixed header + 8-slot section directory (`Copy`, `O(1)` open) enforcing valid stage combinations via two physical layouts:
- **`ValidatedLayout::WholeDictionary`**: Stage 1 is `WholeDictionary` (lexicographically sorted `AnchorView` in `[3] ANCHOR_TABLE`—`Flat`, `FrontCoded16`, `SymbolFlat`, or `FrontCodedSymbol16`—plus `O(1)` 64-row `MiniBlockIds` in `[5] AUX_IDS`), and Stage 2 is always `Empty`.
- **`ValidatedLayout::Framed { prefix, row_lens, residuals }`**: Stage 1 is `Stride8Prefix`, `PrefixDictionary`, or `Direct` (`prefix: None`), `[4] ROW_LENS` stores `IndexedPackedU32` decoded byte lengths, and Stage 2 is one uniform residual family (`SkeletonNibble16`, `Nibble16`, or `Radix64` with optional PFOR `RadixExceptions` in `[6] EXCEPTIONS`, `Symbol` `U8`/`U12`, `Raw`, or `Empty`).

> **Disambiguating the three "dictionaries":** `WholeDictionary` (Stage 1) deduplicates *entire repeated rows*; `PrefixDictionary` (Stage 1) deduplicates *shared leading prefixes* across unsorted rows; `Symbol` (Stage 2) is a *substring phrase table* applied within individual rows.

## Encode Pipeline (`Inspect → Plan → Execute & Emit`)

1. **Inspect (`block/encode/inspect.rs`):** Single unified byte-budgeted sampler (`<= 128 KiB`). Uses exact full-block inspection when `N <= 512 && total_raw <= 128 KiB`, and otherwise collects `C_eff(N, avg_len)` golden-ratio-jittered 64-row strata (bitmap-guided over non-zero `u64` validity words when `valid_count * 2 < N`), yielding Chao2 cardinality estimates, 64-row `MiniBlockIds` stats, 8-row `Stride8` stats, and a valid-only `RadixSample` (with uncorrected Shannon bigram `H1` + 8-gram uniqueness).
2. **Plan (`block/encode/{select,estimate}.rs` + `block/wire_cost.rs`):** Pure MDL selection priced by single-source-of-truth wire-cost functions (`wire_cost.rs`), with exact algebraic pruning for `Radix64` (`sum(L / 4)`), `Nibble16` (`sum(L / 2)`), `Stride8`, and `WholeDictionary`, plus an 8 KiB L1d bigram-bitset fast-reject for incompressible 256-byte binary. `FrseEncoder::estimate` runs the identical anchor selector and sizes the winning mode over a block-wide coprime-strided sample (`<= 64 * symbols_max + 2 * VALIDATION_BUDGET_MAX`) with byte-proportional long-row tiling and strictly out-of-sample validation holdout scoring, returning `SizeEstimate` without emitting payloads.
3. **Execute & Emit (`block/page/encode.rs` + `block/encode/{anchor,residual}.rs` + `block/layout.rs`):** Streams sections directly into `WireBlockBuilder` (`begin_section` / `buf_mut` / `finish_section` with LIFO `checkpoint` / `rollback`), eliminating intermediate residual payload copies and tail padding. `WholeDictionary` probes `SymbolFlat` vs `FrontCodedSymbol16` directly over `FlatRows` in scratch via `probe_and_materialize_if` (zero re-training of the winning candidate); `Stride8Prefix` writes `prefix_lens` directly from `&[u16]` (`write_indexed_packed_u16`) and reuses the live Stage 2 `SymbolEncoder` for shared anchor encoding; `all_ascii` is fused into the existing anchor/residual passes.

## Module Boundaries

Workspace members are `crates/frse` (`frse`), `crates/frse-arrow` (`frse-arrow`, Apache Arrow adapter), and `crates/frse/benches/ffi` (`official_baselines`, dev-only, excluded from `default-members`). `fuzz/` is a standalone `cargo-fuzz` package excluded from the workspace. Unless prefixed with `crates/`, paths below (`src/`, `tests/`, `benches/`) are relative to `crates/frse/`. Dependency direction is strictly acyclic:

```text
benches/frse (bench target) ──▶ frse (src/)
                            ──▶ official_baselines (benches/ffi; C++ FFI isolated here only)
                            ──▶ corpus.rs, baselines.rs, parquet_codecs.rs (bench modules)
crates/frse-arrow           ──▶ frse (Apache Arrow adapter isolated outside core `frse`)
tests/integration           ──▶ frse, plus the same bench modules via #[path]
```

Inside `src/`, all internal modules are crate-private (`lib.rs` re-exports the curated public API) and organized into three strict dependency tiers (`block` → `codecs` → `util`), sharing standalone `config.rs` and `errors.rs`:

- **Top-level:**
  - `lib.rs`: Crate docs, module tree, and curated public API re-exports (`FrseEncoder`, `FrseCodec`, `FrseBuf`, `FrsePage`, `CodecConfig`, `CompressionLevel`, `EncodeInput`, `DecodeOptions`, `SizeEstimate`, `FrseError`, `PageDecoder`, `PageFilter`, `PagePruner`, `PageRows`, `WholeDictView`, `ColumnOffset`), the `BLOCK_ROWS_MAX` / `BLOCK_UNCOMPRESSED_BYTES_MAX` constants, plus `#[doc(hidden)]` inspection enums (`AnchorMode`, `ResidualMode`, `SymbolWidth`).
  - `config.rs`: `CompressionLevel` (`Fast` / `Balanced` / `Best`), `CodecConfig` (`with_level`, `with_whole_dictionary`, `with_checksum`, `with_store_validity`, plus `#[cfg(feature = "ablation")]` overrides), and block-size ceilings. Depends only on `errors.rs`.
  - `errors.rs`: Standalone public `FrseError` enum shared across all tiers (zero internal dependencies).
  - `crates/frse-arrow/`: Separate workspace crate exposing idiomatic extension traits (`ArrowByteArray`, `FrseEncoderArrowExt`, `FrseCodecArrowExt`, `FrsePageArrowExt`) and `FrseArrowError` for `arrow-array` / `arrow-buffer` encode/decode (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, range/indices/mask decode, and `WholeDictionary` `DictionaryArray<UInt32Type>` export, including sliced `NullBuffer` handling; isolates audited `new_unchecked` constructors behind single-pass UTF-8/view validation).
- **Tier 0 — `util/`** (pure utilities; zero codec or block dependencies):
  - `util/mod.rs`: Module facade and checked integer narrowing/widening helpers (`narrow`, `u64_to_usize`, `f64_to_usize`, `shrink_if_oversized`).
  - `util/bytes.rs`: Byte primitives (`lcp_len`, `coprime_stride`, `fnv1a_64`, `fnv64_parts`, `mask_popcount`, linear-time Crochemore-Perrin Two-Way substring search, `next_prefix_upper_bound`).
  - `util/bitmap.rs`: 64-bit output bitmap & Arrow LSB-first validity / `selection_mask` active-row helpers (`init_bitmap`, `ActiveRows`, `is_valid_bit`, `normalize_validity_at`, `copy_validity_range`, `copy_validity_indices`, etc.).
  - `util/wire.rs`: `WireSink` (`Vec<u8>`, `CountingSink`), checked `WireReader` cursor, and 64-element Frame-of-Reference packed `u32` group primitives.
  - `util/indexed_packed.rs`: Zero-copy directory-indexed 64-element FoR `IndexedPackedU32<'a>` view (`O(1)` open, `O(1)` `value_at` / `offset_at` / `group_cum`) and direct writers (`write_indexed_packed`, `write_indexed_packed_u32_constant`, `write_indexed_packed_u32_lens`).
  - `util/input.rs`: Sealed `ColumnOffset` (`i32`/`u32`/`i64`), zero-copy `RowSource<'a>` trait, `SliceRows`, `FlatRows`, and `ViewRows` (`EncodeInput::views`, 16-byte German-string views).
  - `util/sample.rs`: Shared Tier-0 deterministic strided row sampling (`visit_strided_rows`, `for_each_coprime_phase`, `golden_coprime_step`, bitmap-guided sparse-NULL Bresenham + fallback) and byte-proportional `LongRowTiler`.
- **Tier 1 — `codecs/`** (self-contained compression building blocks; depend only on `util/` and `config.rs`):
  - `codecs/mod.rs`: Codec tier facade.
  - `codecs/mini_block.rs`: 64-row `O(1)` `MiniBlockIds` / zero-copy `MiniBlockIdsView<'a>` with inline sparse masks (bit 31 of `group_constant[g]`) and validated canonical wire deserialization.
  - `codecs/radix/`: Fixed-width alphabet/template micro-codecs (`SkeletonNibble16`, `Nibble16`, `Radix64`):
    - `codecs/radix/mod.rs`: `Alphabet<const N: usize>` (`Alphabet16`, `Alphabet64`), `SkeletonTemplate`, `RadixExceptions` PFOR patch table, and wire serialization/validation.
    - `codecs/radix/encode.rs`: Byte-budgeted `RadixSample` discovery, uncorrected Shannon bigram `H1` + 8-gram entropy gate, `DirectPforSink` / `encode_with_pfor_exceptions_into` direct-to-wire PFOR emission, and zero-allocation `CountingPforSink` sizing.
    - `codecs/radix/decode.rs`: Preloaded `fearless_simd` LUT decoders (`NibbleSimdRegisters`, `Radix64SimdRegisters`, `SkeletonSimdRegisters`, `decode_nibble16_simd`, `decode_radix64_simd`).
    - `codecs/radix/query.rs`: Compressed-domain SIMD nibble `CONTAINS` (`NibbleNeedleSimd`, `nibble16_compressed_contains_simd`).
  - `codecs/symbol/`: Zero-escape dual-width (`U8` / `U12`) 16B-phrase engine:
    - `codecs/symbol/mod.rs`: `SymbolWidth`, `SymbolTable`, and fixed-size padded `table16`/`lens_pad` tables.
    - `codecs/symbol/index.rs`: Shared `O(1)` lossless 4-way cache-line `PhraseIndex` + 2-byte LUT (`short2`) phrase matcher.
    - `codecs/symbol/train/`: Modular symbol dictionary trainer (`U8` `TokBPE` + `U12` `Geo-LPM-BPE`) with caller-owned `EncodeScratch` (`BpeWorkspace` + `Short2Scratch`):
      - `train/mod.rs`: Two-stage `U8`-native-first vs `U12` tournament (including `<= 256`-symbol `U8` promotion when `U12` coalesces cleanly), exact `u12_wire_floor` skip, 8 KiB incompressible-binary bitset fast-reject, and zero-allocation `SymbolTable::probe_wire_sizes`.
      - `train/sample.rs`: Single-pass `ByteScan`, proportional `extra` budgeting, evenly-strided long-row tiling, unbiased sub-striding, and zero-allocation golden-coprime progressive traversal (`for_each_train_budget`).
      - `train/bpe.rs`: Shared `BpeWorkspace` / `CandidateTable` / `PairTable` and `U8` flat in-place token-stream BPE (`TokBPE`).
      - `train/lpm_bpe.rs`: `U12` progressive geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`) aligned with `PhraseIndex` + `Short2Scratch` greedy encoding, with Round-0 byte-bigram and Round-1 `short2`-only fast paths.
    - `codecs/symbol/encode.rs`: Greedy longest-match encoder (`SymbolEncoder`) appending directly into wire buffers.
    - `codecs/symbol/decode.rs`: Fixed-size 16B-stride `fearless_simd` decoders (4-quarter ILP `U8`/`U12`, single-stream, branchless RA, exact-slice RA).
    - `codecs/symbol/wire.rs`: `SymbolTable` serialization, deserialization, and bounded stream validation.
    - `codecs/symbol/query.rs`: First-token `Verdict` tables, word-skipping `selection_mask`+`validity` verdict scanners, backward `O(suffix_len)` `ends_with` early exits, ASCII-CI NFA & early-exit helpers, and homomorphic Shift-And `NfaFilter`.
- **Tier 2 — `block/`** (core `FrseEncoder`, `FrseCodec`, `FrseBuf`, & `FrsePage` orchestration):
  - `block/mod.rs`: `AnchorMode`, `ResidualMode`, `FrseCodec`, `EncodeInput` (`slices`, `offsets`, `views`), and stage constants.
  - `block/layout.rs`: 80-byte `FRSE` (`version = 1`) header + 8-slot section directory, `DecodeOptions`, `ValidatedLayout`, and `WireBlockBuilder` (direct section emission + LIFO `BuilderCheckpoint` rollback).
  - `block/wire_cost.rs`: Single source of truth for exact wire-size formulas shared by the MDL planner and direct emitters.
  - `block/anchor_view.rs`: Zero-copy borrowed `AnchorView<'a>` (`Flat`, `FrontCoded16`, `SymbolFlat`, `FrontCodedSymbol16`) and direct wire writers.
  - `block/encode/`:
    - `block/encode/mod.rs`: Shared anchor compaction thresholds and small-block config adjustment (`effective_block_config`).
    - `block/encode/inspect.rs`: Unified 64-row jittered stratified sampler (`AnchorSample`, bitmap-guided sparse-NULL discovery) and Chao2 cardinality extrapolation.
    - `block/encode/select.rs`: Holdout MDL mode selection across Stage 1 and Stage 2, shared wire estimators, and LCP-interval prefix mining.
    - `block/encode/estimate.rs`: Block-wide strided wire-size estimation (`estimate_block_mode`) powering `FrseEncoder::estimate`.
    - `block/encode/anchor.rs`: **Stage 1** cross-row builders (`WholeDictionary` dedup/sort with wire-divergence abort, `Stride8Prefix`, `PrefixDictionary`, with fused `all_ascii`).
    - `block/encode/residual.rs`: **Stage 2** direct-to-`WireBlockBuilder` residual emitters (`SkeletonNibble16`, `Nibble16`, `Radix64`, `Symbol`, `Raw`, `Empty`) with checkpoint rollback.
  - `block/page/`:
    - `block/page/mod.rs`: Zero-copy `FrsePage<'a>`, generic buffer owner `FrseBuf<B>`, `WholeDictView<'a>`, and borrowed view facades.
    - `block/page/encode.rs`: `FrseEncoder` (`encode`, `encode_into`, `estimate`), stateless `FrseCodec::encode` / `encode_with`, and direct-to-`WireBlockBuilder` page emitters.
    - `block/page/validate.rs`: Panic-free `O(wire_bytes)` untrusted page validator (`FrsePage::open`).
    - `block/page/decode.rs`: `PageDecoder` (`all`, `all_into`, `row`, `row_into`, `range`, `append_range`, `indices`, `mask`, `mask_range`, validity slice/gather).
    - `block/page/filter.rs`: `PageFilter` vectorized 64-bit bitmap filters with `selection_mask` / `row_range` pushdown.
    - `block/page/prune.rs`: `PagePruner` (`might_contain*`) and `FrsePage::compute_min_max`.
    - `block/page/rows.rs`: `PageRows` `O(1)` / early-exit single-row predicates (`is_valid`, `byte_len`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `starts_with`, `ends_with`, `contains`, `compare_rows`, `hash_all_with`).
  - `block/like.rs`: Shared SQL `LIKE` / `ILIKE` pattern parser and linear-time matcher.

## Design Tradeoffs

- **External zone maps vs. wire-embedded zone maps:** `FrsePage::compute_min_max()` computes exact `(min, max)` bounds on demand and does **not** serialize them inside the `FRSE` wire block header. Columnar container formats (Parquet, Vortex, Iceberg, Lance) persist page-level statistics in their external footer/page-index so queries prune pages before fetching them; embedding raw `(min, max)` strings in every block would bloat long-string blocks and require an `O(N)` decode check during untrusted `open` to reject forged bounds. Clean radix and `WholeDictionary` pages still get `O(1)` / `O(log D)` zero-copy pruning via `PagePruner`.
- **Zero-copy `FrsePage` without payload `+64B` wire padding:** Wire sections carry zero trailing SIMD padding; decoders handle the final SIMD tail safely via stack buffers, enabling `O(1)` `FrsePage::open_trusted` directly over `mmap`'d or `Arc<[u8]>` buffers.

## Core Invariants

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `crates/frse/src/` (`crates/frse-arrow` isolates audited `new_unchecked` Arrow constructors behind single-pass validation). Non-test library code has no `.unwrap()`. Internal invariants use always-on `assert!` or `.expect("why")`; untrusted input returns typed `FrseError`. Requires a 64-bit `usize` (`const _: () = assert!(usize::BITS >= 64)` in `config.rs`).
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`PageDecoder::row` / `row_into`). `PageRows::byte_len(row_id)` and `is_valid(row_id)` are `O(1)`.
3. **Honest Byte Accounting**: `FrseBuf::compressed_bytes()` equals `FrseBuf::as_bytes().len()` by construction, covering the 80-byte header/directory, validity bitmap, symbol/radix/anchor tables, row lengths, aux IDs, sparse radix exceptions, payloads, and optional trailing checksum.
4. **Exact Roundtrip, SQL Nullability & Hardened Wire Safety**: Encode/decode and all query APIs are byte-exact for arbitrary byte sequences (empty blocks, empty rows vs SQL `NULL`, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted `FrsePage::open` returns typed `FrseError` without panicking, with allocation strictly bounded by `O(wire_bytes)`. `PagePruner::might_contain*` maintains a strict zero-false-negative invariant.
5. **Isolated Benchmark Baselines & Ecosystem Crates**: Official upstream C++ baselines live exclusively in `benches/ffi` (`official_baselines`, dev-dependency only), and Apache Arrow adapters live in `crates/frse-arrow`.

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` code or `official_baselines`; they may only be dev-dependencies or bench/test modules.
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside an `FRSE` page.
