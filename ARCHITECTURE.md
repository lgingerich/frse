# Architecture

Project-specific architecture and invariants for `VectraCodec`. Universal Rust workflow lives in [AGENTS.md](AGENTS.md).

## Purpose

The `vectra` library (`src/`) implements **Vectra**, a self-describing, portable-SIMD columnar string codec (`VCT1` wire format) designed for analytical databases and data warehouses. It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. It does **not** perform file/network I/O, framing/container multiplexing, or unsafe/architecture-specific FFI.

## Module Boundaries

One package (`vectra`) plus one dev-only crate. Dependency direction is strictly acyclic:

```
benches/vectra (bench target) ──▶ vectra (src/)
                              ──▶ official_baselines (benches/ffi; C++ FFI isolated here only)
                              ──▶ corpus.rs, baselines.rs, parquet_codecs.rs (bench modules)
tests/integration             ──▶ vectra, plus the same bench modules via #[path]
```

Inside `src/` (all internal modules are crate-private; `lib.rs` re-exports the curated public API):
- `config.rs`: Leaf configuration types (`CodecConfig`, `Preset`, `SlaObjective`, `AblationFlags`, `CodecError`). Depends only on `thiserror`.
- `wire.rs`: Checked `WireReader` cursor and compact `u32` array/offset serialization helpers (all bounds checked before allocation). Depends only on `config.rs`.
- `mini_block.rs`: 64-row `O(1)` `MiniBlockIds` array (constant-run RLE or bit-packed IDs) with validated wire deserialization. Depends on `config.rs` and `wire.rs`.
- `sym/`: Zero-escape triple-width phrase engine (`Sym8`, `Sym12`, `Sym16Wide`/`BitPacked`), split cleanly into:
  - `sym/mod.rs`: `SymWidth`, `SymDict`, `SeedDictionary`, padded fixed-stride tables, validated wire deserialization, and first-token query state tables.
  - `sym/train.rs`: OptFSST-inspired multi-round trainer with thread-local zero-alloc workspace.
  - `sym/encode.rs`: Lossless 4-way cache-line Hash3 + L1d Short2 greedy and DP/Viterbi encoders.
  - `sym/decode.rs`: Power-of-2 padded fixed-stride `table16`/`table32` `fearless_simd` decoders, branchless random-access decode, and bounded wire payload validation.
  - `sym/nfa.rs`: Homomorphic compressed-symbol Shift-And `NfaFilter` for exact compressed-domain `CONTAINS`.
- `radix.rs`: Algebraic `fearless_simd` micro-codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`), preloaded SIMD register structs (`RadixSimdRegs`, `SkeletonSimdRegs`, `NibbleNeedleSimd`), and compressed-domain nibble `contains` filter. Depends on `config.rs`, `wire.rs`, `sym::coprime_stride`, and `fearless_simd`.
- `block/`: `VectraCodec` & `VectraBlock` orchestration, split cleanly into:
  - `block/mod.rs`: `AnchorMode`, `ResidualMode`, `VectraCodec`, `VectraBlock` (encapsulated fields + accessors), and shared byte helpers.
  - `block/encode.rs`: Fast structural sampling, 1-hop anchor frame selection (`WholeDict`, `Stride8Prefix`, `MinedPrefix`, `Direct`), dictionary/radix ROI gating, and residual encoding.
  - `block/wire.rs`: Exact `VCT1` serialization and hardened, panic-free untrusted deserialization with full structural and payload validation.
  - `block/decode.rs`: 4-quarter disjoint-slice ILP `fearless_simd` sequential decoders and strict `O(1)` random access (`decode_row_into_slice`, `decode_row`).
  - `block/query.rs`: Compressed-domain scalar operations (`byte_len`, `eq`, `row_eq`, `hash_row`, `starts_with`, `cmp_bound`, `lt`, `gt`, `cmp_rows`, `contains`) and vectorized bitmap filters (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`).
- `profiler.rs`: Optional single-pass `WarehouseProfiler` (`ColumnTelemetry`, `CalibrationReport`) and column-level `SeedDictionary` generation. Depends on `block::lcp_len`, `config`, and `sym`.

## Core Invariants

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `src/`.
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDict`, `Stride8Prefix`, `MinedPrefix`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`decode_row_into_slice` / `decode_row`). `byte_len(row_id)` is `O(1)`.
3. **Honest Byte Accounting**: `VectraBlock::compressed_bytes()` must always equal `VectraBlock::to_bytes().len()`, covering headers, dictionaries (unless externally shared via `SeedDictionary`), anchor tables, row offsets/lengths, and payloads.
4. **Exact Roundtrip & Query Semantics**: `to_bytes()` / `from_bytes()` and `decode_all()` / `decode_row()` are byte-exact for arbitrary byte sequences (empty blocks, empty rows, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted wire deserialization returns typed `CodecError` without panicking or unbounded allocation. All compressed-domain predicates (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`, `row_eq`, `cmp_rows`, `hash_row`) must match uncompressed ground truth identically.
5. **Isolated Benchmark Baselines**: Official upstream C++ baselines live exclusively in the `official_baselines` crate (`benches/ffi`), a dev-dependency linked only by the `vectra` bench (never by the `vectra` library).

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` code or `official_baselines`; they may only be dev-dependencies or bench/test modules.
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside `VectraBlock`.
