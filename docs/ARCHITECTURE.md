# Architecture

Project-specific architecture and invariants for `FrseCodec`. Universal Rust workflow lives in [AGENTS.md](../AGENTS.md). The normative binary specification and golden test vectors live in [WIRE_FORMAT.md](WIRE_FORMAT.md). For visual pipeline walkthroughs and SIMD decode internals, see [FUNDAMENTALS.md](FUNDAMENTALS.md); for a readable pure-Python implementation of the core two-stage algorithms, see [python_reference/](python_reference).

## Purpose

The `frse` library (`crates/frse/`) implements **FRSE** (*Framed Residual String Encoding*), a self-describing, portable-SIMD columnar string codec (`FRSE` wire format) designed for analytical databases and data warehouses (Arrow, Parquet, Vortex, Lance, DataFusion, DuckDB, Polars, Velox). It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, first-class SQL `NULL` validity bitmaps, zero-copy lazy page views (`FrseBlockRef`), and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. Core `src/` does **not** perform file/network I/O, carry Arrow dependencies, or contain unsafe/architecture-specific FFI (zero-`unsafe` Apache Arrow integration lives in the separate `crates/frse-arrow` workspace crate so `arrow-rs` major bumps never break `frse` SemVer).

## Two-Stage Algebraic Architecture (`AnchorMode × ResidualMode`)

Every `FrseBlock` represents each row as the concatenation of two orthogonal, block-uniform stages plus optional wire extensions (`ext_flags`):

```text
row[i]  =  Stage 1: AnchorPrefix(i)  ||  Stage 2: Residual(i)
           ────────────────────────      ────────────────────
           cross-row redundancy          within-row redundancy
           (<= 1 lookup hop -> O(1) RA)  (3 residual families)
```

In memory, [`BlockData`](../crates/frse/src/block/mod.rs) makes the valid combinations explicit via two physical layouts:
- `BlockData::WholeDictionary`: Stage 1 is `WholeDictionary` and Stage 2 is always `Empty` (no residual payload at all).
- `BlockData::Framed { prefix, row_out_offsets, residuals }`: Stage 1 is `Stride8Prefix`, `PrefixDictionary`, or `Direct` (`prefix: None`), and Stage 2 is one uniform `ResidualData` family (`Radix`, `Symbol`, `Raw`, or `Empty`).

| Stage 1 (`AnchorMode`) | Stage 2 (`ResidualData` family) | Typical columns |
|---|---|---|
| `WholeDictionary = 0` | `Empty` *(anchor table itself can be front-coded + `Symbol`-compressed)* | Repeated categories, countries, status codes, foreign keys |
| `Stride8Prefix = 1` | `Radix` / `Symbol` / `Raw` | Sorted URLs, file paths, timestamps, log keys |
| `PrefixDictionary = 2` | `Radix` / `Symbol` / `Raw` | Unsorted URLs, ARNs, paths, namespaces |
| `Direct = 3` | `Radix` (`SkeletonNibble16`, `Nibble16`, `Radix64`) | UUIDs, ISO timestamps, hex hashes, Base58/Base62/Base64 keys & tokens |
| `Direct = 3` | `Symbol` (`U8` / `U12`) | Free text, JSON, HTML, logs |
| `Direct = 3` | `Raw` | Incompressible binary / arbitrary high-entropy UTF-8 |

> **Disambiguating the three "dictionaries":** `WholeDictionary` (Stage 1) deduplicates *entire repeated rows* (like Parquet `RLE_DICTIONARY`). `PrefixDictionary` (Stage 1) deduplicates *shared leading prefixes* across unsorted rows. `Symbol` (Stage 2) is a *substring phrase table* (like FSST / OnPair) applied inside individual rows.

### Stage 1 — 1-Hop Anchor Frame (`AnchorMode`, 2 bits)
- `WholeDictionary = 0`: Whole-value dictionary (strictly lexicographically sorted, wire-only front-coded + optionally `Symbol`-compressed anchor table kept flat in memory) + `O(1)` 64-row RLE/bit-packed/sparse `MiniBlockIds`. Residual mode is always `Empty`. Sorted anchors enable zero-allocation wire validation, `O(1)` ID-based `compare_rows`, `O(log D)` exact dictionary pruning and ID-range filtering, and zero-copy direct dictionary export (`WholeDictionaryExport`) for Arrow `DictionaryArray` and `StringViewArray` construction in `frse-arrow`.
- `Stride8Prefix = 1`: Local/sorted prefix frame (`anchor_id = row >> 3`, compact `u16` per-row prefix length).
- `PrefixDictionary = 2`: Global/unsorted prefix dictionary mined via exact LCP intervals on a contiguous block sample (up to 255 prefix-free prefixes; each row stores a `u8` anchor id and its prefix is that whole anchor, with anchor `0 = ""` for rows matching none).
- `Direct = 3`: Identity frame (zero prefix framing overhead).
- Both prefix modes share a single unified `PrefixFrame` (`AnchorTable` + `PrefixIndex::{Stride8, Dictionary}`), so 4-quarter SIMD decoding, `O(1)` random access, range/take late materialization, and compressed-domain queries execute over one code path.

### Stage 2 — Uniform Block Residual Codec (`ResidualMode`, 3 bits, ordered by code rate)
Grouped in code under [`ResidualData`](../crates/frse/src/block/mod.rs) into **3 families** (+ `Empty`):
1. **Bounded-alphabet SIMD bit-packing — `ResidualData::Radix(RadixResidual)`** ([`block/radix_residual.rs`](../crates/frse/src/block/radix_residual.rs)):
   - `SkeletonNibble16 = 1`: Fixed-length constant-delimiter 64-bit mask + 4-bit variable alphabet (`< 4 bits/char`; UUIDs, ISO timestamps, structured IDs).
   - `Nibble16 = 2`: Variable-length 4-bit alphabet (`|Σ| <= 16`, `4 bits/char` = `2.0x`; hex, numeric, DNA).
   - `Radix64 = 3`: Variable-length 6-bit alphabet (`|Σ| <= 64`, `6 bits/char` = `1.33x`; Base58/Base62/Base64/ULID/JWT tokens), MDL-selected against `Symbol` with a fast bigram-entropy bypass.
   - **PFOR-Style Sparse Radix Exceptions (`HeaderFlags` bit 7 = `has_exceptions`):** All three radix variants share an optional `Option<Box<RadixExceptions>>` sidecar storing out-of-alphabet or wrong-skeleton outlier rows (`"N/A"`, `"null"`, `""`, malformed tokens) as sorted `(row_id, raw_residual)` entries with `offsets[r] == offsets[r + 1]` in the compressed stream. Clean blocks pay `0` wire bytes and zero branches in SIMD/RA hot loops; SQL `NULL` rows are skipped during radix discovery/encoding and never consume the 6.25% PFOR exception budget.
2. **Learned phrase compression — `ResidualData::Symbol` (`Symbol = 4`):**
   - Zero-escape two-tier fixed-width phrase coding (`SymbolWidth::U8` 256-entry L1d / `SymbolWidth::U12` 4096-entry L2, `16B = u8x16` single-register SIMD phrases, 4-round conflict-aware pair-merge trainer since `2^4 = 16`, optional cross-page `SeedDictionary` with 128-bit SipHash-2-4-128 fingerprint verification).
3. **Trivial — `ResidualData::Empty` (`Empty = 0`) & `ResidualData::Raw` (`Raw = 5`):**
   - Zero-length residuals (`0 bits/char`) or contiguous uncompressed literal fallback (`8 bits/char`).

### Canonical Wire Extensions (`ext_flags` in `FRSE` v1 header)
- `EXT_HAS_NULLS` (`0x01`): Arrow-compatible LSB-first validity bitmap (`ceil(num_rows / 8)` bytes; zero overhead when all rows are valid). All predicates obey SQL three-valued logic (`NULL` distinct from `""`).
- `EXT_HAS_CHECKSUM` (`0x02`): Trailing 4-byte little-endian Castagnoli CRC32C checksum (pure safe Rust slicing-by-8).
- `EXT_ANCHOR_FRONT_CODED` (`0x04`): Wire-only adjacent LCP front-coding on strictly sorted `WholeDictionary` anchor tables (reconstructed flat on load).
- Bits `3..=7` are reserved (`0`). Framing envelopes and persisted zone maps belong to the host container format (see Design Tradeoffs below).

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
  - `lib.rs`: Crate docs, module tree, and public API re-exports (`FrseCodec`, `FrseBlock`, `FrseBlockRef`, `SeedDictionary`, `CodecConfig`, `DecodeLimits`, `EncodeInput`, `EncodeOptions`, `ReadOptions`, `CodecError`, `RowError`, `CodecScratch`, `BlockDecoder`, `BlockFilter`, `AsciiCiBlockFilter`, `RowQueries`, `BlockPruner`, `AnchorMode`, `ResidualMode`, `SymbolWidth`, `WholeDictionaryExport`, `ColumnOffset`, `CompareOp`, `InSet`, `Collation`, `BinaryCollation`, `AsciiCaseInsensitiveCollation`, the `BLOCK_ROWS_MAX` / `BLOCK_UNCOMPRESSED_BYTES_MAX` constants, `verify_block_checksum`, and `release_thread_scratch`).
  - `config.rs`: Numerical & wire-extension knobs (`CodecConfig`, validated when set; out-of-range values are rejected, never clamped), read-side `DecodeLimits`, and the block-size ceilings. Depends only on `errors.rs`.
  - `errors.rs`: Standalone public `CodecError` enum shared across all tiers, plus the compact `RowError` returned by per-row calls, sized so their results fit in registers (zero internal dependencies).
  - `crates/frse-arrow/`: Separate zero-`unsafe` workspace crate exposing idiomatic extension traits (`ArrowByteArray`, `FrseCodecArrowExt`, `FrseBlockArrowExt`) and the `FrseArrowError` decode error (wraps `CodecError` and `arrow-schema`'s `ArrowError`, exposed via `source()`) for `arrow-array` / `arrow-buffer` encode/decode (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, range/indices decode, and `WholeDictionary` `DictionaryArray<UInt32Type>` export, including sliced `NullBuffer` handling).
- **Tier 0 — `util/`** (pure utilities; zero codec or block dependencies):
  - `util/mod.rs`: Module facade.
  - `util/bytes.rs`: Byte primitives (`lcp_len`, `coprime_stride`, `fnv1a_64`, `fnv64_parts`, deterministic streaming `SipHasher24` (a `WireSink`), `mask_popcount`, linear-time Crochemore-Perrin Two-Way `find_substring_position`, ASCII case-insensitive helpers, `next_prefix_upper_bound`).
  - `util/scratch.rs`: Thread-local reusable query buffers (`with_scratch` take/use/put-back slots, re-entrancy safe), freed by `release_thread_scratch`.
  - `util/crc32c.rs`: Pure safe Rust slicing-by-8 Castagnoli CRC32C (`0x82F63B78`).
  - `util/bitmap.rs`: 64-bit output bitmap & Arrow LSB-first validity / `selection_mask` active-row helpers (`init_bitmap`, `ActiveRows` (`selection_mask` ∧ validity view: `word`, `contains`, `for_each`, `fill`, `invert_within`), `is_valid_bit`, `normalize_validity`, `copy_validity_range`, `copy_validity_indices`, etc.). Borrowed wire validity is checked by `validate_borrowed_validity` in `block/wire.rs`.
  - `util/wire.rs`: `WireSink` (`Vec<u8>`, `CountingSink`, and `SipHasher24` in `util/bytes.rs`), checked `WireReader` cursor, and packed `u16`/`u32` serialization in 64-element Frame-of-Reference groups (including sparse groups) + the zero-copy `BorrowedPackedU32` view (`O(1)` open, random-access `get`).
  - `util/input.rs`: Sealed `ColumnOffset` (`i32`/`u32`/`i64`), zero-copy `RowSource<'a>` trait, `SliceRows`, and `FlatRows` (flat-buffer offset-array encode inputs avoiding a 16 B/row `Vec<&[u8]>` staging allocation).
- **Tier 1 — `codecs/`** (self-contained compression building blocks; depend only on `util/` and `config.rs`):
  - `codecs/mod.rs`: Codec tier facade.
  - `codecs/mini_block.rs`: 64-row `O(1)` `MiniBlockIds` array (`GroupKind::{Constant, Packed, Sparse}`) with validated canonical wire deserialization.
  - `codecs/radix/`: Fixed-width alphabet/template micro-codecs (`SkeletonNibble16`, `Nibble16`, `Radix64`):
    - `codecs/radix/mod.rs`: `Alphabet<const N: usize>` (`Alphabet16`, `Alphabet64`), shared `PackedAlphabet` trait, `SkeletonTemplate` (with `matches_row`, `matches_prefix`, `might_contain_substring`), `RadixExceptions` PFOR patch table, and wire serialization/validation.
    - `codecs/radix/encode.rs`: NULL-skipping `RadixSample` discovery, `encode_with_pfor_exceptions`, and bit-packing encoders.
    - `codecs/radix/decode.rs`: Unified `RadixSimdRegisters` bundle and preloaded `fearless_simd` LUT decoders (`decode_nibble16_simd`, `SkeletonTemplate::decode_row_simd`, `decode_radix64_simd`).
    - `codecs/radix/query.rs`: Compressed-domain SIMD nibble `CONTAINS` (`NibbleNeedleSimd`, `nibble16_compressed_contains_simd`).
  - `codecs/symbol/`: Zero-escape dual-width (`U8` / `U12`) 16B-phrase engine:
    - `codecs/symbol/mod.rs`: `SymbolWidth`, `SymbolTable`, `SeedDictionary` (128-bit SipHash fingerprint + lazy `OnceLock<SymbolEncoder>`), and fixed-size padded `table16`/`lens_pad` tables.
    - `codecs/symbol/index.rs`: Shared `O(1)` lossless 4-way cache-line `PhraseIndex` + `Short2Map`.
    - `codecs/symbol/train.rs`: 4-round conflict-aware pair-merge trainer with reusable `SymbolScratchSlot`, universal 256-byte coverage for `U12` seeds, and out-of-sample `U8`-native-first wire-byte gating.
    - `codecs/symbol/encode.rs`: Single generic greedy longest-match encoder (`SymbolEncoder`) parameterized over `Short2Lookup`.
    - `codecs/symbol/decode.rs`: Fixed-size 16B-stride `fearless_simd` decoders (4-quarter ILP `U8`/`U12`, single-stream, branchless RA, exact-slice RA).
    - `codecs/symbol/wire.rs`: `SymbolTable` / `SeedDictionary` (`FSD1`) serialization, deserialization, and bounded stream validation.
    - `codecs/symbol/query.rs`: First-token `Verdict` tables, word-skipping `selection_mask`+`validity` verdict scanners, backward `O(suffix_len)` `ends_with` early exits, ASCII-CI NFA & early-exit helpers, and homomorphic Shift-And `NfaFilter`.
- **Tier 2 — `block/`** (core `FrseCodec`, `FrseBlock`, & `FrseBlockRef` orchestration, mirroring Stage 1 × Stage 2):
  - `block/mod.rs`: `AnchorMode`, `ResidualMode`, `WholeDictionaryExport`, `CompareOp`, `Collation` + built-in collations (`BinaryCollation`, `AsciiCaseInsensitiveCollation`), fallible `FrseCodec::encode*` / `encode_nullable*` / `encode_offsets*`, `FrseBlock`, `AnchorTable`, unified `PrefixFrame`, 3-family `ResidualData` (`Radix` / `Symbol` / `Raw` / `Empty`), and `BlockData::{WholeDictionary, Framed}`.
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
    - `block/query/scalar.rs`: SQL 3-valued scalar predicates (`byte_len`, `eq`, `ne`, `row_eq`, `hash_row`, `hash_all`, `hash_all_with`, `starts_with`, `ends_with`, `compare_bound`, `lt`, `le`, `gt`, `ge`, `compare_rows`, `contains`).
    - `block/query/prune.rs`: Block-level pruning (`value_min`, `value_max`, `might_contain`, `might_contain_range`, `might_contain_prefix`, `might_contain_substring`) combining lazily cached in-memory zone maps with `O(1)` `RadixResidual` alphabet/template rejection.
    - `block/query/filter/`: Vectorized 64-bit bitmap filters with `selection_mask: Option<&[u64]>` pushdown:
      - `filter/mod.rs`: Shared active-row & PFOR exception helpers, `filter_is_null`, `filter_is_not_null`, `filter_with_collation`, `filter_predicate`.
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

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `src/` or `crates/frse-arrow/`. Non-test library code has no `.unwrap()`. Internal invariants (programmer errors) are checked with always-on `assert!` or `.expect("why")`, each carrying a message that says why the property must hold; untrusted input (wire bytes, encode input, caller-supplied ids and buffers) returns typed errors instead, and per-row calls never panic on a caller-supplied row id or output buffer. The crate requires a 64-bit `usize` (`const _: () = assert!(usize::BITS >= 64)` in `config.rs`).
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`decode_row_into_slice` / `decode_row` / `decode_row_exact`). `byte_len(row_id)` and `is_valid(row_id)` are `O(1)`.
3. **Honest Byte Accounting**: `FrseBlock::compressed_bytes()` equals `FrseBlock::to_bytes().len()` by construction (both run `write_wire_body` via `WireSink` plus 4B when CRC32C is enabled), covering headers, validity bitmaps, dictionaries (or 16-byte 128-bit external seed fingerprint), anchor tables, row lengths, sparse radix exceptions, payloads, and trailing checksums.
4. **Exact Roundtrip, SQL Nullability & Hardened Wire Safety**: `to_bytes()` / `from_bytes()` and all decode/query APIs are byte-exact for arbitrary byte sequences (empty blocks, empty rows vs SQL `NULL`, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted wire deserialization returns typed `CodecError` without panicking, with allocation strictly bounded by `O(wire_bytes)`. Block-level pruning (`might_contain*`) maintains a strict zero-false-negative invariant. Per-row calls (`byte_len`, `eq`, `decode_row`, and the rest) never panic on a caller-supplied row id or output buffer; they return `RowError`.
5. **Isolated Benchmark Baselines & Ecosystem Crates**: Official upstream C++ baselines live exclusively in `benches/ffi` (`official_baselines`, dev-dependency only), and Apache Arrow adapters live in `crates/frse-arrow`.

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` code or `official_baselines`; they may only be dev-dependencies or bench/test modules.
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside `FrseBlock`.
