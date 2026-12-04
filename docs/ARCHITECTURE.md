# Architecture

Project-specific architecture and invariants for `FrseCodec`. Universal Rust workflow lives in [AGENTS.md](../AGENTS.md). The normative binary specification and golden test vectors live in [WIRE_FORMAT.md](WIRE_FORMAT.md).

## Purpose

The `frse` library (`crates/frse/`) implements **FRSE** (*Framed Residual String Encoding*), a self-describing, portable-SIMD columnar string codec (`FRSE` wire format) designed for analytical databases and data warehouses (Arrow, Parquet, Vortex, Lance, DataFusion, DuckDB, Polars, Velox). It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, first-class SQL `NULL` validity bitmaps, zero-copy lazy page views (`FrseBlockRef`), and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. Core `src/` does **not** perform file/network I/O, carry Arrow dependencies, or contain unsafe/architecture-specific FFI (zero-`unsafe` Apache Arrow integration lives in the separate `crates/frse-arrow` workspace crate so `arrow-rs` major bumps never break `frse` SemVer).

## Two-Stage Algebraic Architecture (`AnchorFrame × UniformResidualCodec`)

Every `FrseBlock` is the composition of two orthogonal, block-uniform layers plus optional canonical extension sections (`ext_flags`):

1. **Stage 1 — 1-Hop Anchor Frame (`AnchorMode`, 2 bits):**
   - `WholeDictionary = 0`: Whole-value dictionary (strictly lexicographically sorted, wire-only front-coded + optionally `Symbol`-compressed anchor table kept flat in memory) + `O(1)` 64-row RLE/bit-packed `MiniBlockIds`. Residual mode is always `Empty`. Sorted anchors enable zero-allocation wire validation, `O(1)` ID-based `compare_rows`, `O(log D)` exact dictionary pruning and ID-range filtering, and zero-copy direct dictionary export (`WholeDictionaryExport`) for Arrow `DictionaryArray` and `StringViewArray` construction in `frse-arrow`.
   - `Stride8Prefix = 1`: Local/sorted prefix frame (`anchor_id = row >> 3`, compact `u16` per-row prefix length).
   - `PrefixDictionary = 2`: Global/unsorted prefix dictionary mined via exact LCP intervals on a contiguous block sample (up to 255 prefix-free prefixes; anchor `0 = ""`, exact full-anchor match in `1B/row` with zero sentinel or `prefix_lens` array).
   - `Direct = 3`: Identity frame (zero prefix framing overhead).
   Both prefix modes share a single unified `PrefixFrame` (`AnchorTable` + `PrefixIndex::{Stride8, Dictionary}`), so 4-quarter SIMD decoding, `O(1)` random access, range/take late materialization, and compressed-domain queries execute over one code path.

2. **Stage 2 — Uniform Block Residual Codec (`ResidualMode`, 3 bits, ordered by code rate):**
   - `Empty = 0`: Zero-length residuals (`0 bits/char`).
   - `SkeletonNibble16 = 1`: Fixed-length constant-delimiter 64-bit mask + 4-bit variable alphabet (`< 4 bits/char`; UUIDs, ISO timestamps, structured IDs).
   - `Nibble16 = 2`: Variable-length 4-bit alphabet (`|Σ| <= 16`, `4 bits/char` = `2.0x`; hex, numeric, DNA).
   - `Radix64 = 3`: Variable-length 6-bit alphabet (`|Σ| <= 64`, `6 bits/char` = `1.33x`; Base64/Base62/ULID/JWT tokens), MDL-selected against `Symbol` with a fast bigram-entropy bypass.
   - `Sym = 4`: Zero-escape two-tier fixed-width phrase coding (`SymbolWidth::U8` 256-entry L1d / `SymbolWidth::U12` 4096-entry L2, `16B = u8x16` single-register SIMD phrases, 4-round conflict-aware pair-merge trainer since `2^4 = 16`, optional cross-page `SeedDictionary` with 128-bit SipHash-2-4-128 fingerprint verification).
   - `Raw = 5`: Contiguous uncompressed fallback (`8 bits/char`).
   - **PFOR-Style Sparse Radix Exceptions (`HeaderFlags` bit 7 = `has_exceptions`):** On `SkeletonNibble16`, `Nibble16`, and `Radix64`, an optional `Option<Box<RadixExceptions>>` sidecar stores out-of-alphabet or wrong-skeleton sentinel rows (`"N/A"`, `"null"`, `""`, malformed tokens) as sorted `(row_id, raw_residual)` entries with `offsets[r] == offsets[r + 1]` in the compressed stream. Clean blocks pay `0` wire bytes and zero branches in SIMD/RA hot loops; SQL `NULL` rows are skipped during radix discovery/encoding and never consume the 6.25% PFOR exception budget.

3. **Canonical Wire Extensions (`ext_flags` in `FRSE` v1 header):**
   - `EXT_HAS_NULLS` (`0x01`): Arrow-compatible LSB-first validity bitmap (`ceil(num_rows / 8)` bytes; zero overhead when all rows are valid). All predicates obey SQL three-valued logic (`NULL` distinct from `""`).
   - `EXT_HAS_CHECKSUM` (`0x02`): Trailing 4-byte little-endian Castagnoli CRC32C checksum (pure safe Rust slicing-by-8).
   - Bits `2..=7` are reserved (`0`). Framing envelopes and persisted zone maps belong to the host container format (see Design Tradeoffs below).

## Module Boundaries

Workspace members are `crates/frse` (`frse`), `crates/frse-arrow` (`frse-arrow`, zero-`unsafe` Apache Arrow adapter), and `crates/frse/benches/ffi` (`official_baselines`, dev-only, excluded from `default-members`). `fuzz/` is a standalone `cargo-fuzz` package excluded from the workspace. Unless prefixed with `crates/`, paths below (`src/`, `tests/`, `benches/`) are relative to `crates/frse/`. Dependency direction is strictly acyclic:

```text
benches/frse (bench target) ──▶ frse (src/)
                            ──▶ official_baselines (benches/ffi; C++ FFI isolated here only)
                            ──▶ corpus.rs, baselines.rs, parquet_codecs.rs (bench modules)
crates/frse-arrow           ──▶ frse (zero-unsafe Apache Arrow adapter isolated outside core `frse`)
tests/integration           ──▶ frse, plus the same bench modules via #[path]
```

Inside `src/`, all internal modules are crate-private (`lib.rs` re-exports the curated public API) and organized into three strict dependency tiers (`block` → `codecs` → `util`), sharing standalone `config.rs` and `errors.rs`:

- **Top-level:**
  - `lib.rs`: Crate docs, module tree, and public API re-exports (`FrseCodec`, `FrseBlock`, `FrseBlockRef`, `SeedDictionary`, `CodecConfig`, `CodecError`, `RowError`, `CodecScratch`, `AnchorMode`, `ResidualMode`, `SymbolWidth`, `WholeDictionaryExport`, `ColumnOffset`, `CompareOp`, `Collation`, `BinaryCollation`, `AsciiCaseInsensitiveCollation`, `verify_block_checksum`, and `release_thread_scratch`).
  - `config.rs`: Numerical & wire-extension knobs (`CodecConfig`, validated when set; out-of-range values are rejected, never clamped). Depends only on `errors.rs`.
  - `errors.rs`: Standalone public `CodecError` enum shared across all tiers, plus the compact `RowError` returned by per-row calls, sized so their results fit in registers (zero internal dependencies).
  - `crates/frse-arrow/`: Separate zero-`unsafe` workspace crate exposing idiomatic extension traits (`ArrowByteArray`, `FrseCodecArrowExt`, `FrseBlockArrowExt`) for `arrow-array` / `arrow-buffer` encode/decode (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, range/indices decode, and `WholeDictionary` `DictionaryArray<UInt32Type>` export, including sliced `NullBuffer` handling).
- **Tier 0 — `util/`** (pure utilities; zero codec or block dependencies):
  - `util/mod.rs`: Module facade.
  - `util/bytes.rs`: Byte primitives (`lcp_len`, `coprime_stride`, `fnv1a_64`, `fnv64_parts`, deterministic `siphash24_128`, `mask_popcount`, linear-time Crochemore-Perrin Two-Way `find_substring_pos`, ASCII case-insensitive helpers, `next_prefix_upper_bound`).
  - `util/crc32c.rs`: Pure safe Rust slicing-by-8 Castagnoli CRC32C (`0x82F63B78`).
  - `util/bitmap.rs`: 64-bit output bitmap & Arrow LSB-first validity / `selection_mask` active-word helpers (`init_bitmap`, `active_word`, `is_valid_bit`, `normalize_validity`, `validate_borrowed_validity`, `invert_within_active`, etc.).
  - `util/wire.rs`: `WireSink` (`Vec<u8>` + `CountingSink`), checked `WireReader` cursor, and compact `u16`/`u32` serialization + zero-copy borrowed random-access helpers (`borrow_compact_u16/u32_slice`, `read_compact_u32_at`).
  - `util/input.rs`: Sealed `ColumnOffset` (`i32`/`u32`/`i64`), zero-copy `RowSource<'a>` trait, `SliceRows`, and `FlatRows` (flat-buffer offset-array encode inputs avoiding a 16 B/row `Vec<&[u8]>` staging allocation).
- **Tier 1 — `codecs/`** (self-contained compression building blocks; depend only on `util/` and `config.rs`):
  - `codecs/mod.rs`: Codec tier facade.
  - `codecs/mini_block.rs`: 64-row `O(1)` `MiniBlockIds` array (`GroupKind::{Constant, Packed}`) with validated canonical wire deserialization.
  - `codecs/radix/`: Fixed-width alphabet/template micro-codecs (`SkeletonNibble16`, `Nibble16`, `Radix64`):
    - `codecs/radix/mod.rs`: `Alphabet<const N: usize>` (`Alphabet16`, `Alphabet64`), `SkeletonTemplate`, `RadixExceptions` PFOR patch table, and wire serialization/validation.
    - `codecs/radix/encode.rs`: NULL-skipping `RadixSample` discovery, `encode_with_pfor_exceptions`, and bit-packing encoders.
    - `codecs/radix/decode.rs`: Preloaded `fearless_simd` LUT register structs and SIMD decoders (`decode_nibble16_simd`, `SkeletonTemplate::decode_row_simd`, `decode_radix64_simd`).
    - `codecs/radix/query.rs`: Compressed-domain SIMD nibble `CONTAINS` (`NibbleNeedleSimd`, `nibble16_compressed_contains_simd`).
  - `codecs/symbol/`: Zero-escape dual-width (`U8` / `U12`) 16B-phrase engine:
    - `codecs/symbol/mod.rs`: `SymbolWidth`, `SymbolTable`, `SeedDictionary` (128-bit SipHash fingerprint + lazy `OnceLock<SymbolEncoder>`), and fixed-size padded `table16`/`lens_pad` tables.
    - `codecs/symbol/index.rs`: Shared `O(1)` lossless 4-way cache-line `PhraseIndex` + `Short2Map`.
    - `codecs/symbol/train.rs`: 4-round conflict-aware pair-merge trainer with reusable `SymbolScratchSlot`, universal 256-byte coverage for `U12` seeds, and out-of-sample `U8`/`U12` wire-byte gating.
    - `codecs/symbol/encode.rs`: Single generic greedy longest-match encoder (`SymbolEncoder`) parameterized over `Short2Lookup`.
    - `codecs/symbol/decode.rs`: Fixed-size 16B-stride `fearless_simd` decoders (4-quarter ILP `U8`/`U12`, single-stream, branchless RA, exact-slice RA).
    - `codecs/symbol/wire.rs`: `SymbolTable` / `SeedDictionary` (`FSD1`) serialization, deserialization, and bounded stream validation.
    - `codecs/symbol/query.rs`: First-token `Verdict` tables, word-skipping `selection_mask`+`validity` verdict scanners, backward `O(suffix_len)` `ends_with` early exits, ASCII-CI NFA & early-exit helpers, and homomorphic Shift-And `NfaFilter`.
- **Tier 2 — `block/`** (core `FrseCodec`, `FrseBlock`, & `FrseBlockRef` orchestration):
  - `block/mod.rs`: `AnchorMode`, `ResidualMode`, `WholeDictionaryExport`, `CompareOp`, `Collation` + built-in collations (`BinaryCollation`, `AsciiCaseInsensitiveCollation`), fallible `FrseCodec::encode*` / `encode_nullable*` / `encode_offsets*`, `FrseBlock`, `AnchorTable`, unified `PrefixFrame`, typed `ResidualData`, and `BlockData::{WholeDictionary, Framed}`.
  - `block/encode/`:
    - `block/encode/mod.rs`: Top-level `FrseBlock::encode_source` and per-mode NULL-aware encoders (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, `Direct`, and residual encoders).
    - `block/encode/select.rs`: Contiguous block sampling, Chao2 cardinality estimation, holdout split-sample MDL mode selection, and exact 4-byte-prefiltered LCP-interval prefix mining.
  - `block/wire.rs`: Single-source-of-truth `FRSE` v1 serialization (`WireSink` + `HeaderFlags` + CRC32C) and hardened, panic-free untrusted deserialization (`O(wire_bytes)` memory even on huge `WholeDictionary` constant runs).
  - `block/block_ref.rs`: Borrowed zero-copy `FrseBlockRef<'a>` view (`from_bytes_checksummed`, `from_bytes_trusted`; untrusted unchecksummed bytes use `FrseBlock::from_bytes`) with `O(1) + O(|dict|)` open on verified/trusted pages. Exposes only what the borrowed slice can answer: metadata, non-materializing clean `Direct` radix pruning (`might_contain*` return `bool`), `byte_len`, and clean `SkeletonNibble16` RA. Decodes, filters, and zone-map statistics live on `FrseBlock`, reached through the explicit `as_block()` boundary (lazy `OnceLock<FrseBlock>` materialization).
  - `block/decode/`:
    - `block/decode/mod.rs`: `FrseBlock::{decode_all, decode_row_into_slice, decode_row, decode_row_exact}` and shared quarter-split/padded-copy helpers.
    - `block/decode/whole_dictionary.rs`: 4-quarter SIMD `WholeDictionary` decoder writing bytes and `row_offsets` in one pass.
    - `block/decode/framed.rs`: 4-quarter ILP `fearless_simd` decoders for `Direct` and `PrefixFrame` blocks (hoisted `PrefixCursor`, L1-batched two-pass `Prefix + Symbol`, post-SIMD PFOR exception patching).
    - `block/decode/columnar.rs`: Vectorized range decode (`decode_range`), hoisted-SIMD late materialization (`decode_indices`), and validity slice/gather helpers (`copy_validity_range`, `copy_validity_indices`).
  - `block/query/`:
    - `block/query/mod.rs`: Shared stack-buffered row fallback (`with_decoded_row`).
    - `block/query/scalar.rs`: SQL 3-valued scalar predicates (`byte_len`, `eq`, `ne`, `row_eq`, `hash_row`, `hash_all`, `hash_all_with`, `starts_with`, `ends_with`, `compare_bound`, `lt`, `le`, `gt`, `ge`, `compare_rows`, `contains`).
    - `block/query/filter.rs`: Vectorized 64-bit bitmap filters with `selection_mask: Option<&[u64]>` pushdown (`filter_is_null`, `filter_is_not_null`, `filter_eq`, `filter_ne`, `filter_in`, `filter_starts_with`, `filter_ends_with`, `filter_lt`, `filter_le`, `filter_gt`, `filter_ge`, `filter_between`, `filter_contains`, ASCII case-insensitive variants, `filter_with_collation`, `filter_predicate`).
    - `block/query/prune.rs`: Block-level pruning (`min_value`, `max_value`, `might_contain`, `might_contain_range`, `might_contain_prefix`, `might_contain_substring`) combining lazily cached in-memory zone maps with `O(1)` `Alphabet16`/`Alphabet64`/`SkeletonTemplate` alphabet rejection.

## Design Tradeoffs

- **Metadata-only zone maps vs. wire-embedded zone maps (self-contained `mmap` pages tradeoff):**
  `FrseBlock::min_value()` and `FrseBlock::max_value()` compute and cache exact `(min, max)` bounds lazily in memory (`OnceLock`), and are **not** serialized inside the `FRSE` wire block header. In columnar storage engines (Parquet, Vortex, Iceberg, Lance), page-level min/max statistics live in an external footer/page-index so queries prune pages *before* reading or fetching them; storing raw `(min, max)` strings inside every block would duplicate that metadata, bloat blocks with long strings, and require an `O(N)` decode check during untrusted `from_bytes` to prevent forged bounds from causing pruning false negatives.
  The tradeoff is that standalone, self-contained `mmap`'d `FRSE` pages with no external footer cannot perform `O(1)` zero-decode `(min, max)` range pruning (clean `Direct` radix blocks still get `O(1)` zero-copy alphabet/skeleton pruning on `FrseBlockRef`). If standalone self-contained `mmap` page pruning becomes a primary use case, reserved `ext_flags` bit `2` (`0x04`) can cleanly host an opt-in wire zone-map section (optionally with prefix-truncated bounds) without breaking existing `FRSE` v1 decoders.

## Core Invariants

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `src/` or `crates/frse-arrow/`. Zero `.unwrap()` / `.expect()` in non-test library code.
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`decode_row_into_slice` / `decode_row` / `decode_row_exact`). `byte_len(row_id)` and `is_valid(row_id)` are `O(1)`.
3. **Honest Byte Accounting**: `FrseBlock::compressed_bytes()` equals `FrseBlock::to_bytes().len()` by construction (both run `write_wire_body` via `WireSink` plus 4B when CRC32C is enabled), covering headers, validity bitmaps, dictionaries (or 16-byte 128-bit external seed fingerprint), anchor tables, row lengths, sparse radix exceptions, payloads, and trailing checksums.
4. **Exact Roundtrip, SQL Nullability & Hardened Wire Safety**: `to_bytes()` / `from_bytes()` and all decode/query APIs are byte-exact for arbitrary byte sequences (empty blocks, empty rows vs SQL `NULL`, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted wire deserialization returns typed `CodecError` without panicking, with allocation strictly bounded by `O(wire_bytes)`. Block-level pruning (`might_contain*`) maintains a strict zero-false-negative invariant. Per-row calls (`byte_len`, `eq`, `decode_row`, and the rest) never panic on a caller-supplied row id or output buffer; they return `RowError`.
5. **Isolated Benchmark Baselines & Ecosystem Crates**: Official upstream C++ baselines live exclusively in `benches/ffi` (`official_baselines`, dev-dependency only), and Apache Arrow adapters live in `crates/frse-arrow`.

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` code or `official_baselines`; they may only be dev-dependencies or bench/test modules.
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside `FrseBlock`.
