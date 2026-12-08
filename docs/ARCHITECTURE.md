# Architecture

Project-specific architecture and invariants for `FrseCodec`. Universal Rust workflow lives in [AGENTS.md](../AGENTS.md). The normative binary specification and golden test vectors live in [WIRE_FORMAT.md](WIRE_FORMAT.md). For visual pipeline walkthroughs and SIMD decode internals, see [FUNDAMENTALS.md](FUNDAMENTALS.md); for a readable pure-Python implementation of the core two-stage algorithms, see [python_reference/](python_reference).

## Purpose

The `frse` library (`crates/frse/`) implements **FRSE** (*Framed Residual String Encoding*), a self-describing, portable-SIMD columnar string codec (`FRSE` wire format) designed for analytical databases and data warehouses (Arrow, Parquet, Vortex, Lance, DataFusion, DuckDB, Polars, Velox). It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, first-class SQL `NULL` validity bitmaps, zero-copy lazy page views (`FrseBlockRef`), and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. Core `src/` does **not** perform file/network I/O, carry Arrow dependencies, or contain unsafe/architecture-specific FFI (Apache Arrow integration lives in the separate `crates/frse-arrow` workspace crate so `arrow-rs` major bumps never break `frse` SemVer).

## Two-Stage Layout Summary

Every `FrseBlock` factors each row into two orthogonal, block-uniform stages (`row[i] = AnchorPrefix(i) || Residual(i)`). For the full algorithm walkthrough, MDL selection, worked examples, and SIMD decode internals, see [FUNDAMENTALS.md](FUNDAMENTALS.md); for exact bit layouts, `ext_flags`, and golden vectors, see [WIRE_FORMAT.md](WIRE_FORMAT.md).

In memory, [`BlockData`](../crates/frse/src/block/mod.rs) enforces valid stage combinations via two physical layouts:
- **`BlockData::WholeDictionary`**: Stage 1 is `WholeDictionary` (strictly sorted anchor table + `O(1)` 64-row `MiniBlockIds`), and Stage 2 is always `Empty`.
- **`BlockData::Framed { prefix, row_out_offsets, residuals }`**: Stage 1 is `Stride8Prefix`, `PrefixDictionary`, or `Direct` (`prefix: None`), and Stage 2 is one uniform `ResidualData` family (`Radix` with optional PFOR `RadixExceptions`, `Symbol` `U8`/`U12`, `Raw`, or `Empty`).

> **Disambiguating the three "dictionaries":** `WholeDictionary` (Stage 1) deduplicates *entire repeated rows*; `PrefixDictionary` (Stage 1) deduplicates *shared leading prefixes* across unsorted rows; `Symbol` (Stage 2) is a *substring phrase table* applied within individual rows.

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
  - `lib.rs`: Crate docs, module tree, and public API re-exports (`FrseCodec`, `FrseBlock`, `FrseBlockRef`, `SeedDictionary`, `CodecConfig`, `EncodeInput`, `EncodeOptions`, `ReadOptions`, `CodecError`, `RowError`, `CodecScratch`, `BlockDecoder`, `BlockFilter`, `AsciiCiBlockFilter`, `RowQueries`, `BlockPruner`, `AnchorMode`, `ResidualMode`, `SymbolWidth`, `WholeDictionaryExport`, `ColumnOffset`, `InSet`, the `BLOCK_ROWS_MAX` / `BLOCK_UNCOMPRESSED_BYTES_MAX` constants, `verify_block_checksum`, and `release_thread_scratch`).
  - `config.rs`: Numerical & wire-extension knobs (`CodecConfig`, validated when set; out-of-range values are rejected, never clamped) and the block-size ceilings. Depends only on `errors.rs`.
  - `errors.rs`: Standalone public `CodecError` enum shared across all tiers, plus the compact `RowError` returned by per-row calls, sized so their results fit in registers (zero internal dependencies).
  - `crates/frse-arrow/`: Separate workspace crate exposing idiomatic extension traits (`ArrowByteArray`, `FrseCodecArrowExt`, `FrseBlockArrowExt`) and the `FrseArrowError` decode error (wraps `CodecError` and `arrow-schema`'s `ArrowError`, exposed via `source()`) for `arrow-array` / `arrow-buffer` encode/decode (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, range/indices decode, and `WholeDictionary` `DictionaryArray<UInt32Type>` export, including sliced `NullBuffer` handling; isolates two audited `new_unchecked` array constructors behind single-pass UTF-8/view validation).
- **Tier 0 — `util/`** (pure utilities; zero codec or block dependencies):
  - `util/mod.rs`: Module facade.
  - `util/bytes.rs`: Byte primitives (`lcp_len`, `coprime_stride`, `fnv1a_64`, `fnv64_parts`, deterministic streaming `SipHasher24` (a `WireSink`), `mask_popcount`, linear-time Crochemore-Perrin Two-Way `find_substring_position`, ASCII case-insensitive helpers, `next_prefix_upper_bound`).
  - `util/scratch.rs`: Thread-local reusable query buffers (`with_scratch` take/use/put-back slots, re-entrancy safe), freed by `release_thread_scratch`.
  - `util/crc32c.rs`: Hardware-accelerated Castagnoli CRC32C (`0x82F63B78`) wrapper over `::crc32c`.
  - `util/bitmap.rs`: 64-bit output bitmap & Arrow LSB-first validity / `selection_mask` active-row helpers (`init_bitmap`, `ActiveRows` (`selection_mask` ∧ validity view: `word`, `contains`, `for_each`, `fill`, `invert_within`), `is_valid_bit`, `normalize_validity`, `copy_validity_range`, `copy_validity_indices`, etc.). Borrowed wire validity is checked by `validate_borrowed_validity` in `block/wire.rs`.
  - `util/wire.rs`: `WireSink` (`Vec<u8>`, `CountingSink`, and `SipHasher24` in `util/bytes.rs`), checked `WireReader` cursor, and packed `u16`/`u32` serialization in 64-element Frame-of-Reference groups (including sparse groups) + the zero-copy `BorrowedPackedU32` view (`O(1)` open, bulk `unpack_into` and per-group `unpack_group`).
  - `util/input.rs`: Sealed `ColumnOffset` (`i32`/`u32`/`i64`), zero-copy `RowSource<'a>` trait, `SliceRows`, and `FlatRows` (flat-buffer offset-array encode inputs avoiding a 16 B/row `Vec<&[u8]>` staging allocation).
- **Tier 1 — `codecs/`** (self-contained compression building blocks; depend only on `util/` and `config.rs`):
  - `codecs/mod.rs`: Codec tier facade.
  - `codecs/mini_block.rs`: 64-row `O(1)` `MiniBlockIds` array (`GroupKind::{Constant, Packed, Sparse}`) with validated canonical wire deserialization.
  - `codecs/radix/`: Fixed-width alphabet/template micro-codecs (`SkeletonNibble16`, `Nibble16`, `Radix64`):
    - `codecs/radix/mod.rs`: `Alphabet<const N: usize>` (`Alphabet16`, `Alphabet64`), shared `PackedAlphabet` trait, `SkeletonTemplate` (with `matches_row`, `matches_prefix`, `might_contain_substring`), `RadixExceptions` PFOR patch table, and wire serialization/validation.
    - `codecs/radix/encode.rs`: NULL-skipping `RadixSample` discovery, `encode_with_pfor_exceptions`, and bit-packing encoders.
    - `codecs/radix/decode.rs`: Preloaded `fearless_simd` LUT decoders (`NibbleSimdRegisters`, `Radix64SimdRegisters`, `SkeletonSimdRegisters`, `decode_nibble16_simd`, `SkeletonTemplate::decode_row_simd`, `decode_radix64_simd`).
    - `codecs/radix/query.rs`: Compressed-domain SIMD nibble `CONTAINS` (`NibbleNeedleSimd`, `nibble16_compressed_contains_simd`).
  - `codecs/symbol/`: Zero-escape dual-width (`U8` / `U12`) 16B-phrase engine:
    - `codecs/symbol/mod.rs`: `SymbolWidth`, `SymbolTable`, `SeedDictionary` (128-bit SipHash fingerprint + lazy `OnceLock<SymbolEncoder>`), and fixed-size padded `table16`/`lens_pad` tables.
    - `codecs/symbol/index.rs`: Shared `O(1)` lossless 4-way cache-line `PhraseIndex` + 2-byte LUT (`short2`) phrase matcher.
    - `codecs/symbol/train.rs`: 4-round conflict-aware pair-merge trainer with reusable `SymbolScratchSlot`, universal 256-byte coverage for `U12` seeds, and out-of-sample `U8`-native-first wire-byte gating.
    - `codecs/symbol/encode.rs`: Greedy longest-match encoder (`SymbolEncoder`) over `PhraseIndex` and a flat 64K 2-byte LUT.
    - `codecs/symbol/decode.rs`: Fixed-size 16B-stride `fearless_simd` decoders (4-quarter ILP `U8`/`U12`, single-stream, branchless RA, exact-slice RA).
    - `codecs/symbol/wire.rs`: `SymbolTable` / `SeedDictionary` (`FSD1`) serialization, deserialization, and bounded stream validation.
    - `codecs/symbol/query.rs`: First-token `Verdict` tables, word-skipping `selection_mask`+`validity` verdict scanners, backward `O(suffix_len)` `ends_with` early exits, ASCII-CI NFA & early-exit helpers, and homomorphic Shift-And `NfaFilter`.
- **Tier 2 — `block/`** (core `FrseCodec`, `FrseBlock`, & `FrseBlockRef` orchestration, mirroring Stage 1 × Stage 2):
  - `block/mod.rs`: `AnchorMode`, `ResidualMode`, `WholeDictionaryExport`, fallible `FrseCodec::encode` / `encode_with`, `EncodeInput`, `EncodeOptions`, `FrseBlock`, `AnchorTable`, unified `PrefixFrame`, 3-family `ResidualData` (`Radix` / `Symbol` / `Raw` / `Empty`), and `BlockData::{WholeDictionary, Framed}`.
  - `block/radix_residual.rs`: Unified `RadixResidual` enum (`SkeletonNibble16`, `Nibble16`, `Radix64`) centralizing alphabet/template pruning, preloaded SIMD row decoding, and `PackedAlphabet`-generic scalar queries.
  - `block/encode/` (explicitly mirrors Stage 1 → Stage 2):
    - `block/encode/mod.rs`: Thin top-level `FrseBlock::encode_source` orchestrator (`select` → Stage 1 `anchor` / Stage 2 `residual`) and `OwnedRowSource`.
    - `block/encode/select.rs`: Contiguous 32-row chunk sampling, Chao2 cardinality estimation, holdout split-sample MDL mode selection, and exact 4-byte-prefiltered LCP-interval prefix mining.
    - `block/encode/anchor.rs`: **Stage 1** cross-row encoders (`WholeDictionary` dedup/sort/front-coding, `Stride8Prefix`, `PrefixDictionary`, and `encode_prefix_frame_payload`).
    - `block/encode/residual.rs`: **Stage 2** within-row encoders (`Direct`, `try_encode_radix4`, `try_encode_radix64`, `select_symbol_table*`, and `encode_symbol_or_radix64_or_raw`).
  - `block/wire.rs`: Single-source-of-truth `FRSE` v1 serialization (`WireSink` + `HeaderFlags` + CRC32C) and hardened, panic-free untrusted deserialization (`O(wire_bytes)` memory even on huge `WholeDictionary` constant runs).
  - `block/block_ref.rs`: Zero-copy cold-page `FrseBlockRef<'a>` handle (`from_bytes_checksummed`, `from_bytes_trusted`; untrusted unchecksummed bytes use `FrseBlock::from_bytes`) with `O(1) + O(|dict|)` open on verified/trusted pages. Exposes only genuinely non-materializing operations: metadata, validity queries, `total_raw_bytes`, and clean `Direct` radix pruning (`might_contain*`). Full decodes, filters, and zone-map statistics live on `FrseBlock`, reached through the explicit `as_block()` / `to_owned_block()` boundary without re-running CRC32C verification.
  - `block/decode/`:
    - `block/decode/mod.rs`: `FrseBlock::{decode_all, decode_row_into_slice, decode_row, decode_row_exact}` and shared quarter-split/padded-copy helpers.
    - `block/decode/whole_dictionary.rs`: 4-quarter SIMD `WholeDictionary` decoder writing bytes and `row_offsets` in one pass.
    - `block/decode/framed.rs`: 4-quarter ILP `fearless_simd` decoders for `Direct` and `PrefixFrame` blocks (hoisted `PrefixCursor`, L1-batched two-pass `Prefix + Symbol`, post-SIMD PFOR exception patching).
    - `block/decode/columnar.rs`: Vectorized range decode (`decode_range`), hoisted-SIMD late materialization (`decode_indices`), and validity slice/gather helpers (`copy_validity_range`, `copy_validity_indices`).
  - `block/query/`:
    - `block/query/mod.rs`: Shared decoded-row fallbacks over a stack buffer or reused thread-local scratch (`with_decoded_valid_row`, `with_decoded_valid_row_pair`) and batched row streaming (`for_each_row_batched`).
    - `block/query/scalar.rs`: SQL 3-valued scalar predicates (`byte_len`, `eq`, `ne`, `row_eq`, `hash_all_with`, `starts_with`, `ends_with`, `compare_bound`, `lt`, `le`, `gt`, `ge`, `compare_rows`, `contains`).
    - `block/query/prune.rs`: Block-level pruning (`value_min`, `value_max`, `might_contain`, `might_contain_range`, `might_contain_prefix`, `might_contain_substring`) combining lazily cached in-memory zone maps with `O(1)` `RadixResidual` alphabet/template rejection.
    - `block/query/filter/`: Vectorized 64-bit bitmap filters with `selection_mask: Option<&[u64]>` pushdown:
      - `filter/mod.rs`: Shared active-row & PFOR exception helpers, `filter_is_null`, `filter_is_not_null`, `filter_predicate`.
      - `filter/whole_dictionary.rs`: Stage 1 `WholeDictionary` ID-equality, sorted ID-range, and hit-broadcast bitmap filters.
      - `filter/eq.rs`: `filter_eq`, `filter_ne`, `filter_in`, `filter_in_set`.
      - `filter/compare.rs`: `filter_lt`, `filter_le`, `filter_gt`, `filter_ge`, `filter_between`.
      - `filter/prefix_suffix.rs`: `filter_starts_with`, `filter_ends_with`.
      - `filter/contains.rs`: `filter_contains`.
      - `filter/ascii_ci.rs`: `filter_eq_ignore_ascii_case`, `filter_starts_with_ignore_ascii_case`, `filter_ends_with_ignore_ascii_case`, `filter_contains_ignore_ascii_case`.

## Design Tradeoffs

- **Metadata-only zone maps vs. wire-embedded zone maps (self-contained `mmap` pages tradeoff):**
  `FrseBlock::value_min()` and `FrseBlock::value_max()` compute and cache exact `(min, max)` bounds lazily in memory (`OnceLock`), and are **not** serialized inside the `FRSE` wire block header. In columnar storage engines (Parquet, Vortex, Iceberg, Lance), page-level min/max statistics live in an external footer/page-index so queries prune pages *before* reading or fetching them; storing raw `(min, max)` strings inside every block would duplicate that metadata, bloat blocks with long strings, and require an `O(N)` decode check during untrusted `from_bytes` to prevent forged bounds from causing pruning false negatives.
  The tradeoff is that standalone, self-contained `mmap`'d `FRSE` pages with no external footer cannot perform `O(1)` zero-decode `(min, max)` range pruning (clean `Direct` radix blocks still get `O(1)` zero-copy alphabet/skeleton pruning on `FrseBlockRef`). If standalone self-contained `mmap` page pruning becomes a primary use case, a reserved `ext_flags` bit (`3..=7`) can cleanly host an opt-in wire zone-map section (optionally with prefix-truncated bounds) without breaking existing `FRSE` v1 decoders.
- **Owned `+64B`-padded input payloads vs. refcounted zero-copy payload slicing (`Arc<[u8]>`):**
  `FrseBlock::from_bytes` copies residual payloads into owned `Vec<u8>`s padded with `+64B` (`DECODE_BUFFER_PADDING`, crate-private) so SIMD decoders can issue fixed-width vector loads without tail-bounds checks. Meanwhile, `FrseBlockRef<'a>` serves as a zero-allocation cold-page header/pruning handle that materializes into an owned `FrseBlock` when a page survives pruning. If future engine integrations (e.g. Vortex-style `ByteBuffer` / `Arc<[u8]>` page caches) want zero-copy payload reads without a payload `memcpy` on page open, the upgrade path is to handle the final `<= 64B` SIMD input tail via a stack buffer in the decoders and back `ResidualData` payloads with an internal `ByteSlice` (`Owned(Vec<u8>) | Shared { buf: Arc<[u8]>, range: Range<usize> }`) while keeping `FrseBlock` `'static + Send + Sync`.

## Core Invariants

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `crates/frse/src/` (`crates/frse-arrow` isolates two audited `new_unchecked` Arrow array constructors behind single-pass validation). Non-test library code has no `.unwrap()`. Internal invariants (programmer errors) are checked with always-on `assert!` or `.expect("why")`, each carrying a message that says why the property must hold; untrusted input (wire bytes, encode input, caller-supplied ids and buffers) returns typed errors instead, and per-row calls never panic on a caller-supplied row id or output buffer. The crate requires a 64-bit `usize` (`const _: () = assert!(usize::BITS >= 64)` in `config.rs`).
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`decode_row_into_slice` / `decode_row` / `decode_row_exact`). `byte_len(row_id)` and `is_valid(row_id)` are `O(1)`.
3. **Honest Byte Accounting**: `FrseBlock::compressed_bytes()` equals `FrseBlock::to_bytes().len()` by construction (both run `write_wire_body` via `WireSink` plus 4B when CRC32C is enabled), covering headers, validity bitmaps, dictionaries (or 16-byte 128-bit external seed fingerprint), anchor tables, row lengths, sparse radix exceptions, payloads, and trailing checksums.
4. **Exact Roundtrip, SQL Nullability & Hardened Wire Safety**: `to_bytes()` / `from_bytes()` and all decode/query APIs are byte-exact for arbitrary byte sequences (empty blocks, empty rows vs SQL `NULL`, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted wire deserialization returns typed `CodecError` without panicking, with allocation strictly bounded by `O(wire_bytes)`. Block-level pruning (`might_contain*`) maintains a strict zero-false-negative invariant. Per-row calls (`byte_len`, `eq`, `decode_row`, and the rest) never panic on a caller-supplied row id or output buffer; they return `RowError`.
5. **Isolated Benchmark Baselines & Ecosystem Crates**: Official upstream C++ baselines live exclusively in `benches/ffi` (`official_baselines`, dev-dependency only), and Apache Arrow adapters live in `crates/frse-arrow`.

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` code or `official_baselines`; they may only be dev-dependencies or bench/test modules.
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside `FrseBlock`.
