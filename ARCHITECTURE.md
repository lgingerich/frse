# Architecture

Project-specific architecture and invariants for `VectraCodec`. Universal Rust workflow lives in [AGENTS.md](AGENTS.md).

## Purpose

`crates/codec` implements **Vectra**, a self-describing, portable-SIMD columnar string codec (`VCT1` wire format) designed for analytical databases and data warehouses. It provides high compression ratios, multi-GB/s sequential decoding, strict `O(1)` random access, and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. It does **not** perform file/network I/O, framing/container multiplexing, or unsafe/architecture-specific FFI.

## Module Boundaries

Workspace dependency direction is strictly acyclic:

```
crates/benchmarks ──▶ crates/codec
                  ──▶ crates/official_baselines (C++ FFI isolated here only)
                  ──▶ crates/baselines          (synthetic corpus + Parquet/block baselines)
```

Inside `crates/codec/src/`:
- `config.rs`: Leaf configuration types (`CodecConfig`, `Preset`, `SlaObjective`, `AblationFlags`, `CodecError`). Depends only on `thiserror`.
- `sym_engine.rs`: Zero-escape triple-width phrase engine (`Sym8`, `U12`, `Sym16Wide`/`BitPacked`), OptFSST-inspired trainer, lossless Hash3+Short2 encoder, power-of-2 padded fixed-stride `table16`/`table32` SIMD decoders, `SeedDictionary`, and Shift-And `NfaFilter`. Depends on `config.rs` and `fearless_simd`.
- `radix.rs`: Algebraic `fearless_simd` micro-codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`) and compressed-domain nibble `contains` filter. Depends on `sym_engine::coprime_stride` and `fearless_simd`.
- `block.rs`: `VectraCodec` & `VectraBlock` orchestration — 1-hop Anchor Frame (`WholeDict` + `MiniBlockIds`, `Stride8Prefix`, `MinedPrefix`, `Direct`), per-row `ResidualMode` selection, 4-quarter disjoint-slice ILP SIMD decoding, zero-alloc `decode_row_into_slice`, `VCT1` wire serialization, and compressed-domain query APIs. Depends on `config`, `sym_engine`, `radix`, `fearless_simd`.
- `profiler.rs`: Optional single-pass `WarehouseProfiler` (`ColumnTelemetry`, `CalibrationReport`) and column-level `SeedDictionary` generation. Depends on `block::lcp_len`, `config`, `sym_engine`.

## Core Invariants

1. **100% Safe, Portable SIMD in `crates/codec`**: `#![deny(unsafe_code)]` is enforced at both crate and workspace level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `crates/codec`.
2. **Strict `O(1)` Random Access**: Every `AnchorMode` (`WholeDict`, `Stride8Prefix`, `MinedPrefix`, `Direct`) resolves any row in at most 1 anchor hop plus decoding that single row's residual (`decode_row_into_slice` / `decode_row`). `byte_len(row_id)` is `O(1)`.
3. **Honest Byte Accounting**: `VectraBlock::compressed_bytes()` must always equal `VectraBlock::to_bytes().len()`, covering headers, dictionaries (unless externally shared via `SeedDictionary`), anchor tables, row offsets/lengths, and payloads.
4. **Exact Roundtrip & Query Semantics**: `to_bytes()` / `from_bytes()` and `decode_all()` / `decode_row()` are byte-exact for arbitrary byte sequences (empty blocks, empty rows, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). All compressed-domain predicates (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`, `row_eq`, `cmp_rows`, `hash_row`) must match uncompressed ground truth identically.
5. **Isolated Benchmark Baselines**: Official upstream C++ baselines live exclusively in `crates/official_baselines` and are only linked by `crates/benchmarks` (never by `crates/codec`).

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `crates/codec`.
- Never couple `crates/codec` to `crates/official_baselines` or `crates/baselines` (other than `baselines` as a `dev-dependency` for synthetic corpus tests).
- Never break `O(1)` random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside `VectraBlock`.
