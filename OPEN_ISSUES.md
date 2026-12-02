# `frse` open issues

Tracking items from the December 2026 architecture review. Most structural, wire-safety, and duplication items were resolved in the `FRSE` two-stage (`AnchorFrame × UniformResidualCodec`) simplification.

## Resolved in `FRSE`

- **#1 `WholeDict` `O(wire_bytes)` deserialization:** `BlockData::WholeDict` replaced per-row `row_lens` / `row_out_offsets` with per-64-row `group_out_offsets`, bounding deserialization memory strictly to `O(wire_bytes)`.
- **#2 `SeedDictionary` persistence, identity, and `Arc` sharing:** Added `SeedDictionary::to_bytes` / `from_bytes` (`FSD1`), 64-bit `fingerprint()` stored in the `FRSE` header, `CodecError::SeedMismatch`, and `Arc<SymDict>` sharing across pages.
- **#4 Typed `BlockData` / `PrefixFrame` / `ResidualData`:** Eliminated 50+ `anchor_mode` branches, `u8::MAX` sentinel checks, and mode-specific `Option`/`Vec` fields via typed `BlockData::{WholeDict, Framed}`, unified `PrefixFrame` (`PrefixIndex::{Stride8, Dict}`), and uniform block-level `ResidualData`.
- **#5 Simplified `Sym` decode kernels:** Dropped `SymWidth::U16`, general `BitPacked`, and `table32` (`16B = u8x16` single-register phrases only); added `SymDict::tables_u8()` to remove dead `try_from` fallbacks; unified 4-quarter decoders (`run_4quarter_rows`, `decode_sym_rows_4quarter`).
- **#6 Single-source-of-truth wire serialization:** Added `WireSink` (`Vec<u8>` + `CountingSink`), `HeaderFlags`, and section-owned `write_wire` / `read_wire` methods (`SymDict`, `MiniBlockIds`, `Alphabet<N>`, `SkeletonTemplate`).
- **#7 Unified phrase index & single greedy parser:** Extracted shared `sym/index.rs` (`PhraseIndex` + `Short2Map`) and unified `sym/encode.rs` into one generic `encode_with<L: Short2Lookup>`.
- **#8 Typed `Verdict` & factored filter helpers:** Added `enum Verdict { Reject, Accept, Undecided }` and shared `scan_sym_verdicts` / `broadcast_whole_dict_hits`.
- **#10 & #17 Removed `WarehouseProfiler`:** Replaced the redundant profiler and its 19 public-field report types with direct `SeedDictionary::train` (and unified `compressed_bytes()` naming).
- **#11 Shared `bytes.rs` & encapsulated types:** Moved `coprime_stride`, `lcp_len`, `fnv1a_64`, and substring helpers to leaf `bytes.rs`; hid `PACKED_GROUP` behind `GroupKind::{Constant, Packed}`; unified `Alphabet<const N: usize>` with `covers()`.
- **#12 Removed `SymWidth::BitPacked`:** Replaced with exact two-tier `SymWidth::{U8, U12}`.

## Remaining Open Items

### 1. `row_eq` on adversarially crafted `Sym` payloads

- **Where:** `src/block/query.rs` (`FrseBlock::row_eq`).
- **Note:** On `Sym` blocks, `row_eq` compares compressed byte slices when prefixes match. Blocks produced by `FrseCodec::encode` use deterministic greedy longest-match encoding so equal residuals always have identical wire bytes; an adversarially crafted `FRSE` wire could spell the same residual with two different valid symbol sequences.
- **Status:** Accepted tradeoff (checking canonical greedy parses in `from_bytes` would require re-encoding every row on load).

### 2. Granular per-section error types

- **Where:** `src/config.rs` (`CodecError::CorruptBlock { detail: &'static str }`).
- **Note:** Splitting `CorruptBlock` into per-section error enums carrying offending values would be a public API change; deferred until the `FRSE` API freezes.

### 3. Clippy function-size lints & property tests (`proptest`)

- **Where:** `clippy.toml`, `Cargo.toml`.
- **Note:** Enabling pedantic `too_many_lines` / `cognitive_complexity` lints and adding a `proptest` dev-dependency remain optional follow-ups.

### 4. Research knobs behind a Cargo feature

- **Where:** `src/config.rs` (`AblationFlags`).
- **Note:** `AblationFlags` currently lives on `CodecConfig` for the ablation benchmark harness; gating it behind a `research` Cargo feature is a clean pre-1.0 API polish step.
