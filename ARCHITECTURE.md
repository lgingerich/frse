# Architecture

Project-specific architecture and invariants for `FrseCodec`. Universal Rust workflow lives in [AGENTS.md](AGENTS.md).

## Purpose

The `frse` library (`src/`) implements **FRSE** (*Framed Residual String Encoding*), a self-describing, portable-SIMD columnar string codec (`FRSE` wire format) designed for analytical databases and data warehouses. It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. It does **not** perform file/network I/O, framing/container multiplexing, or unsafe/architecture-specific FFI.

## Two-Stage Algebraic Architecture (`AnchorFrame × UniformResidualCodec`)

Every `FrseBlock` is the composition of two orthogonal, block-uniform layers:

1. **Stage 1 — 1-Hop Anchor Frame (`AnchorMode`, 2 bits):**
   - `WholeDict = 0`: Whole-value dictionary (optionally `Sym`-compressed anchor table) + `O(1)` 64-row RLE/bit-packed `MiniBlockIds`. Residual mode is always `Empty`.
   - `Stride8Prefix = 1`: Local/sorted prefix frame (`anchor_id = row >> 3`, compact `u16` per-row prefix length).
   - `PrefixDict = 2`: Global/unsorted prefix dictionary mined via exact LCP intervals on a contiguous block sample (up to 255 prefix-free prefixes; anchor `0 = ""`, exact full-anchor match in `1B/row` with zero sentinel or `prefix_lens` array).
   - `Direct = 3`: Identity frame (zero prefix framing overhead).
   Both prefix modes share a single unified `PrefixFrame` (`AnchorTable` + `PrefixIndex::{Stride8, Dict}`), so 4-quarter SIMD decoding, `O(1)` random access, and compressed-domain queries execute over one code path.

2. **Stage 2 — Uniform Block Residual Codec (`ResidualMode`, 3 bits, ordered by code rate):**
   - `Empty = 0`: Zero-length residuals (`0 bits/char`).
   - `SkeletonNibble16 = 1`: Fixed-length constant-delimiter 64-bit mask + 4-bit variable alphabet (`< 4 bits/char`; UUIDs, ISO timestamps, structured IDs).
   - `Nibble16 = 2`: Variable-length 4-bit alphabet (`|Σ| <= 16`, `4 bits/char` = `2.0x`; hex, numeric, DNA).
   - `Radix64 = 3`: Variable-length 6-bit alphabet (`|Σ| <= 64`, `6 bits/char` = `1.33x`; Base64/Base62/ULID/JWT tokens), MDL-selected against `Sym` with a fast bigram-entropy bypass.
   - `Sym = 4`: Zero-escape two-tier fixed-width phrase coding (`SymWidth::U8` 256-entry L1d / `SymWidth::U12` 4096-entry L2, `16B = u8x16` single-register SIMD phrases, 4-round conflict-aware pair-merge trainer since `2^4 = 16`, optional cross-page `SeedDictionary` with 64-bit fingerprint verification).
   - `Raw = 5`: Contiguous uncompressed fallback (`8 bits/char`).
   - **PFOR-Style Sparse Radix Exceptions (`HeaderFlags` bit 7 = `has_exceptions`):** On `SkeletonNibble16`, `Nibble16`, and `Radix64`, an optional `Option<Box<RadixExceptions>>` sidecar stores out-of-alphabet or wrong-skeleton sentinel rows (`"N/A"`, `"null"`, `""`, malformed tokens) as sorted `(row_id, raw_residual)` entries with `offsets[r] == offsets[r + 1]` in the compressed stream. Clean blocks pay `0` wire bytes and zero branches in SIMD/RA hot loops; dirty blocks patch sparse exceptions after the uniform SIMD decode pass (or via `O(log k)` lookup only when `ps == pe` on RA).

## Module Boundaries

One package (`frse`) plus one dev-only crate. Dependency direction is strictly acyclic:

```
benches/frse (bench target) ──▶ frse (src/)
                            ──▶ official_baselines (benches/ffi; C++ FFI isolated here only)
                            ──▶ corpus.rs, baselines.rs, parquet_codecs.rs (bench modules)
tests/integration           ──▶ frse, plus the same bench modules via #[path]
```

Inside `src/` (all internal modules are crate-private; `lib.rs` re-exports the curated public API):
- `bytes.rs`: Leaf byte primitives (`coprime_stride`, `lcp_len`, `fnv1a_64`, `find_substring_pos`, `slice_contains`). Zero internal dependencies.
- `config.rs`: Leaf numerical configuration and error types (`CodecConfig`, `CodecError`). Depends only on `thiserror`.
- `wire.rs`: `WireSink` (`Vec<u8>` + `CountingSink`), checked `WireReader` cursor, and compact `u16`/`u32` array/offset serialization helpers (all bounds checked before allocation). Depends only on `config.rs`.
- `mini_block.rs`: 64-row `O(1)` `MiniBlockIds` array (`GroupKind::{Constant, Packed}`) with validated canonical wire deserialization. Depends on `config.rs` and `wire.rs`.
- `radix.rs`: Generic `Alphabet<const N: usize>` (`Alpha16`, `Alpha64`), `SkeletonTemplate`, `RadixExceptions` PFOR patch table, fused `RadixSample` discovery, pure `fearless_simd` micro-codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`), preloaded SIMD register structs, and compressed-domain nibble `contains` filter. Depends on `bytes.rs`, `config.rs`, `wire.rs`, and `fearless_simd`.
- `sym/`: Zero-escape two-tier (`U8` / `U12`) 16B-phrase engine, split cleanly into:
  - `sym/mod.rs`: `SymWidth`, `SymDict`, `SeedDictionary` (with `to_bytes` / `from_bytes` / 64-bit `fingerprint` / `Arc` sharing), `Verdict`, `table16` fixed-stride tables, validated wire deserialization, and first-token query verdict tables.
  - `sym/index.rs`: Shared O(1) lossless 4-way cache-line `PhraseIndex` + `Short2Map` used by both training and encoding.
  - `sym/train.rs`: 4-round conflict-aware pair-merge trainer with thread-local zero-alloc workspace and out-of-sample `U8`/`U12` wire-byte gating.
  - `sym/encode.rs`: Single generic greedy longest-match encoder (`SymEncoder`) parameterized over `Short2Lookup`.
  - `sym/decode.rs`: Power-of-2 padded `table16` `fearless_simd` decoders (4-quarter ILP `U8`, single-stream `U8`/`U12`, branchless RA) and bounded wire payload validation.
  - `sym/nfa.rs`: Homomorphic compressed-symbol Shift-And `NfaFilter` for exact compressed-domain `CONTAINS` (with 64-row super-block monotonic skipping on `U8`).
- `block/`: `FrseCodec` & `FrseBlock` orchestration, split cleanly into:
  - `block/mod.rs`: `AnchorMode`, `ResidualMode`, `FrseCodec`, `FrseBlock`, `AnchorTable`, unified `PrefixFrame`, typed `ResidualData`, and `BlockData::{WholeDict, Framed}`.
  - `block/encode.rs`: Contiguous block sampling, sample-based MDL 1-hop anchor frame selection (`WholeDict`, `Stride8Prefix`, `PrefixDict`, `Direct`) with exact pre-filters and holdout split-sample validation, exact 4-byte-prefiltered LCP-interval prefix mining, and MDL-gated uniform residual coding with PFOR exception budgeting.
  - `block/wire.rs`: Single-source-of-truth `FRSE` serialization (`WireSink` + `HeaderFlags`) and hardened, panic-free untrusted deserialization (`O(wire_bytes)` memory even on huge `WholeDict` constant runs).
  - `block/decode.rs`: Unified 4-quarter ILP `fearless_simd` sequential decoders (`run_4quarter_rows`, `decode_sym_rows_4quarter`, `WholeDict` 4-quarter, L1-batched `PrefixFrame + Sym` 4-quarter) with post-SIMD sparse exception patching and strict `O(1)` random access (`decode_row_into_slice`, `decode_row`).
  - `block/query.rs`: Compressed-domain scalar operations (`byte_len`, `eq`, `row_eq`, `hash_row`, `starts_with`, `cmp_bound`, `lt`, `gt`, `cmp_rows`, `contains`) and vectorized bitmap filters (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`).

## Core Invariants

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `src/`.
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDict`, `Stride8Prefix`, `PrefixDict`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`decode_row_into_slice` / `decode_row`). `byte_len(row_id)` is `O(1)`.
3. **Honest Byte Accounting**: `FrseBlock::compressed_bytes()` equals `FrseBlock::to_bytes().len()` by construction (both run `write_wire` via `WireSink`), covering headers, dictionaries (or 8-byte external seed fingerprint), anchor tables, row lengths, sparse radix exceptions, and payloads.
4. **Exact Roundtrip & Hardened Wire Safety**: `to_bytes()` / `from_bytes()` and `decode_all()` / `decode_row()` are byte-exact for arbitrary byte sequences (empty blocks, empty rows, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted wire deserialization returns typed `CodecError` without panicking, with allocation strictly bounded by `O(wire_bytes)`. All compressed-domain predicates (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`, `row_eq`, `cmp_rows`, `hash_row`) match uncompressed ground truth identically on encoder-produced blocks.
5. **Isolated Benchmark Baselines**: Official upstream C++ baselines live exclusively in the `official_baselines` crate (`benches/ffi`), a dev-dependency linked only by the `frse` bench (never by the `frse` library).

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` code or `official_baselines`; they may only be dev-dependencies or bench/test modules.
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside `FrseBlock`.
