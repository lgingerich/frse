# FRSE Production & Architecture Review

Comprehensive review of `src/` (~12.2k LOC across 35 files) organized into three tracks:

1. **Architectural Issues & Bugs** — correctness, wire-accounting, memory amplification, load latency, `SeedDictionary`, wire versioning, TLS memory retention, and encoding redundancy.
2. **Streamlining & Simplification Opportunities** — cutting codegen/monomorphization bloat, duplicated SIMD/query loops, and boilerplate while preserving or improving performance.
3. **Production & Broader Data Ecosystem Readiness** — nullability, Arrow/columnar engine I/O, Wire v2/zero-copy lazy loading, expanded query surface, and operational/packaging polish.

---

## 1. Architectural Issues & Bugs

### 1.A. In-Memory RAM Amplification (`FrseBlock` Larger in RAM Than Uncompressed Data)
- [x] **Drop `row_lens: Vec<u32>` from `BlockData::Framed` (`src/block/mod.rs`):** `row_lens[r]` is strictly `row_out_offsets[r + 1] - row_out_offsets[r]` (same L1 cache line). Eliminates 4 B/row across all framed blocks and keeps a single source of truth across `encode`, `wire`, `decode`, and `query`.
- [x] **Eliminate redundant residual `offsets: Vec<u32>` (`src/block/mod.rs`):**
  - `Direct + Raw`: `residuals.offsets` is an exact duplicate of `row_out_offsets` (`offsets: Option<Vec<u32>>`, `None` when `Direct`).
  - Clean `SkeletonNibble16` (`exceptions.is_none()`): every row has constant packed byte length `skel_plen = ceil(var_len / 2)`, so `offsets[r] == r * skel_plen` (`offsets: Option<Vec<u32>>`, `None` when clean).
- [x] **Eliminate uncompressed `AnchorTable::wire_payload` duplication (`src/block/mod.rs`):** replace `(wire_payload: Vec<u8>, wire_compressed: bool)` with `wire_compressed: Option<Vec<u8>>`; uncompressed anchors serialize straight from `&data[..raw_len]`, cutting anchor RAM in half.
- [x] **Eliminate redundant `bytes`/`offsets`/`lens` on `SymDict` (`src/codecs/sym/mod.rs`, `src/codecs/sym/index.rs`, `src/codecs/sym/encode.rs`):** every phrase is `<= 16` bytes and already stored in `table16: Vec<[u8; 16]>` + `lens_pad: Vec<u8>`. Drop `bytes`, `offsets`, and `lens` from `SymDict`, derive `phrase(i)` directly from `table16[i][..lens_pad[i]]`, and share `Arc<SymDict>` in `SymEncoder` instead of cloning `dict.bytes`.

### 1.B. `O(N)` Load Latency & Redundant Validation Passes in `FrseBlock::from_bytes`
- [x] **Fix double validation of compressed anchors in `read_anchor_table` (`src/block/wire.rs`, `src/codecs/sym/decode.rs`):** `read_anchor_table` calls `dict.validate_payload(...)` and then `dict.decode_checked(...)`, which calls `validate_payload` a second time. Bound `raw_anc_len <= max_possible_decoded(wire_payload.len())` in `O(1)` before allocation, then validate and decode in a single pass.
- [x] **Eliminate `into_canonical` full-block re-traversal (`src/block/wire.rs`, `src/util/wire.rs`):** verify minimal compact integer widths inline while reading (`read_compact_u16_slice`, `read_compact_u32_slice`, `read_compact_u32_lens`) via `acc_or |= v`, and verify `SymDict::max_len == actual_max_len` during `SymDict::read_wire`, guaranteeing canonical wire length by construction without a second full-block `CountingSink` walk.
- [x] **Skip redundant `MiniBlockIds` validation unpack (`src/codecs/mini_block.rs`):** skip unpacking packed groups when `max_id == (1usize << bw)` (every `bw`-bit value is mathematically `< max_id`), and scan `raw_packed` bytes directly when `bw == 8`.
- [x] **Defer `WholeDict` anchor FNV-1a hashing lazily (`src/block/mod.rs`, `src/block/wire.rs`, `src/block/query/scalar.rs`):** compute `AnchorTable::hashes` lazily via `OnceLock<Vec<u64>>` so `from_bytes` and `encode_whole_dict` pay zero hashing cost unless `hash_row` is actually called.

### 1.C. Wire-Accounting Bugs in Residual & Prefix Encoding Selection
- [x] **Include `Sym` token-offset wire cost in `encode_sym_or_radix64_or_raw` (`src/block/encode/mod.rs`):** `sym_wire` omitted `write_compact_u32_lens(offsets)` (1 + 1–4 B/row), disagreeing with `select.rs` and allowing `Sym` to be selected even when larger on the wire than `Raw` or `Radix64`. Share a single exact offset-wire helper between `select.rs` and `encode/mod.rs`.
- [x] **Include `SymDict` wire cost for anchor compression in `finish_prefix_frame` (`src/block/encode/mod.rs`):** `comp_anchors.len() < anchor_data.len()` enabled `wire_compressed = true` before knowing whether residuals use `Sym`, forcing a multi-KB `SymDict` onto the wire to save a few bytes on `anchor_data` for non-`Sym` residual blocks. Gate anchor compression on `dict_cost + comp_anchors.len() < anchor_data.len()` after residual selection.

### 1.D. `SeedDictionary` Architectural Gaps
- [x] **Universal 256-byte coverage for `U12` `SeedDictionary` (`src/codecs/sym/mod.rs`, `src/codecs/sym/train.rs`):** ensure `U12` seed dictionaries include single-byte fallback entries for all 256 byte values (`0..=255`) so rare unseen bytes on later pages never trigger silent fallback to per-page dictionary training.
- [x] **Lazy `SymEncoder` construction on `SeedDictionary::from_bytes` (`src/codecs/sym/mod.rs`, `src/codecs/sym/wire.rs`):** store `encoder: Arc<OnceLock<SymEncoder>>` (pre-populated by `train`, lazy on `from_bytes`) so read-only query engines never pay CPU or ~100–200 KB/dictionary building unused encoders.
- [x] **Support external `SeedDictionary` in `WholeDict` (`src/block/encode/mod.rs`, `src/block/encode/select.rs`):** pass `seed` into `encode_whole_dict` and WholeDict MDL estimation so `WholeDict` anchor tables can share column-level seeds across pages.
- [x] **Strengthen `SeedDictionary::fingerprint` (`src/codecs/sym/wire.rs`, `src/util/bytes.rs`):** replace weak 64-bit FNV-1a with deterministic SipHash-2-4 (pure safe Rust, zero dependencies, full 64-bit avalanche) while preserving the `u64` API (128-bit fingerprint upgrade tracked in Section 3).

### 1.E. Wire Format Versioning & Extensibility Headroom
- [x] **Add explicit version byte + reserved extension flags to `FRSE` block header (`src/block/mod.rs`, `src/block/wire.rs`, `tests/integration/wire_safety.rs`):** evolve the header from `[FRSE (4B), flags (1B), num_rows (4B)]` to `[FRSE (4B), version = 1 (1B), flags (1B), ext_flags = 0 (1B), num_rows (4B)]` (11B total), rejecting unknown versions and non-zero `ext_flags` with `CodecError::InvalidHeader`.

### 1.F. Hidden Per-Thread TLS Bloat (~1 MB/thread Pinned Forever)
- [x] **Unify & bound scratch allocations (`src/codecs/sym/train.rs`, `src/codecs/sym/encode.rs`, `src/block/decode/framed.rs`, `src/lib.rs`):**
  - Merge `ENC_SHORT2` (128 KB) into `TrainScratch` (eliminating the duplicate 64K `u16` LUT) and store TLS buffers behind `RefCell<Option<Box<...>>>` with `try_borrow_mut()` everywhere (eliminating re-entrancy panic hazards).
  - Expose `CodecScratch` (explicit reusable workspace) + `FrseCodec::encode_with_scratch` / `encode_with_seed_and_scratch` / `FrseBlock::decode_all_with_scratch` and `release_thread_scratch()` so production multi-tenant / async runtimes can keep TLS usage at 0 bytes and account scratch inside their own memory pools.

### 1.G. Encoding Pipeline Multi-Pass & Multi-Training Overhead
- [x] **Avoid training `SymDict` in `finish_prefix_frame` before checking `Empty`/`Radix4` (`src/block/encode/mod.rs`):** check `Empty` and `Radix4` residuals first; only train a dictionary for `anchor_data` when `anchor_data` is large enough to amortize it.
- [x] **Eliminate redundant `Sym` probes in `select_anchor_mode` (`src/block/encode/select.rs`):** in `estimate_framed_residuals_wire`, mirror `encode_direct` by skipping `Radix64`/`Sym` training when `Radix4` (or high-entropy `Radix64`) already wins, and reuse the trained `(SymDict, SymEncoder)` from `select_anchor_mode` when the probe already ran on the full block with the final `CodecConfig`.
- [x] **O(1) first-byte bucket lookup in `encode_prefix_dict` (`src/block/encode/mod.rs`):** build a 512-byte stack table `[ (u8, u8); 256 ]` indexing `sorted_prefixes` by first byte so non-matching rows take 0 slice comparisons and matching rows search a tiny subrange instead of full `O(log 255)` binary search.

### 1.H. Correctness & Subtle Edge-Case Hazards
- [x] **Fix `Ord`/`Eq` inconsistency on `HeapCand` (`src/codecs/sym/train.rs`):** implement deterministic total ordering over `(gain, kind)` so `a.cmp(b) == Equal <=> a == b`.
- [x] **Reject `rows.len() > u32::MAX` explicitly (`src/block/encode/mod.rs`, `src/block/mod.rs`):** validate `u32::try_from(rows.len())` at the start of `encode_internal` (preventing silent `as u32` truncation in `write_wire` and `encode_with_pfor_exceptions`) and document it in `# Panics`.
- [x] **32-bit (`wasm32`) checked arithmetic audit (`src/codecs/sym/mod.rs`, `src/codecs/radix/mod.rs`, `src/block/decode/mod.rs`, `src/block/wire.rs`):** use `u64` / `checked_add` / `checked_mul` for `total_tokens * 3`, `n * 6`, `total_raw_bytes + 64`, `num_rows + 1`, `plen + 32`, and `raw_anc_len + 64`.
- [x] **Replace `O(n * m)` `find_substring_pos` (`src/util/bytes.rs`):** implement linear-time `O(n + m)`, `O(1)`-space Crochemore-Perrin Two-Way substring search for `needle.len() > 4` (keeping the fast guarded scan for `<= 4` bytes) to eliminate quadratic DoS on adversarial needles.
- [x] **Align `U8` vs `U12` sample evaluation windows (`src/codecs/sym/train.rs`):** evaluate `evaluate_u8_candidate` over the same `samples` set as `measure_wide_candidate` so `U8`/`U12` wire estimates compare apples to apples on skewed blocks.

---

## 2. Streamlining & Simplification Opportunities (Retaining or Improving Performance)

*Intended for a dedicated follow-up session after Section 1.*

### 2.A. Eliminate Double SIMD Dispatch & Combinatorial Monomorphization in `src/block/decode/framed.rs`
- [x] Remove the outer `dispatch!(Level::new(), ...)` for `BlockData::Framed` in `src/block/decode/mod.rs` (currently `decode_framed_simd` is monomorphized per SIMD level and then calls 5 `*_entry` functions that each re-run `dispatch!(Level::new(), ...)`).
- [x] Collapse the 6 `PrefixCursor` structs (`Stride8Cursor{32,64,General}`, `DictCursor{32,64,General}`) into 2 (`Stride8Cursor`, `DictCursor`) or at most 4 (drop `*Cursor64`—identical to `*General` except 1 predicted-not-taken cold branch). Cuts 30 monomorphized 4-quarter kernels × N SIMD targets by 33–67% with zero hot-loop penalty.
- [x] Factor the 3× duplicated `Direct` radix 4-quarter runners (`Nibble16`, `SkeletonNibble16`, `Radix64`) into one shared helper.

### 2.B. Deduplicate `Sym` Decode & Query Kernels
- [x] Extract `#[inline(always)]` 4-token 128B-window helpers in `src/codecs/sym/decode.rs` to eliminate the 4× copy-pasted `U12` loop (`decode_ra_u12`, `decode_u12_tokens_simd`, `finish_u12_quarter`, `decode_4quarter_u12`) and 2× copy-pasted `U8` loop.
- [x] Unify the duplicated `SymWidth::U8` and `SymWidth::U12` loops in `filter_contains_direct_sym` (`src/codecs/sym/query.rs`) via a closure-parameterized helper.

### 2.C. Deduplicate Wire Offset/Validation Loops & Simplify Error Layering
- [x] Unify the 3× repeated radix offset-accumulation and validation loops in `read_residuals` (`src/block/wire.rs`) into a single parameterized helper.
- [x] Consolidate or enrich the 6-file error wrapper hierarchy (`util/errors.rs`, `codecs/errors.rs`, `radix/errors.rs`, `sym/errors.rs`, `block/errors.rs`, `errors.rs`, ~230 LOC) which currently erases all layers back into `CodecError::CorruptBlock { detail: &'static str }`: either collapse to a single error enum or carry structured section/value diagnostics in each layer.

### 2.D. Unify & Fix Query/RA Fast Paths
- [x] Extract a single `SkeletonTemplate::decode_row_simd` helper using padded `&payload[ps..]` and `decode_fast_simd` when `skel_regs.fast`; use it across `framed.rs`, `decode_row_into_slice`, `filter_starts_with`, `filter_lt`, and `filter_contains` (fixes scalar fallback when `var_len <= 30`).
- [x] Generalize `nibble16_compressed_contains_simd` (`src/codecs/radix/query.rs`) from `comp.len() == 16 || comp.len() == 32` to a chunked 16B SIMD loop covering all lengths `>= 16`.
- [x] Fix `filter_eq_whole_dict` (`src/block/query/filter.rs`) to compare `id == tid` directly when `bit_width != 8` instead of re-scanning all anchors and allocating `Vec<bool>` in `broadcast_whole_dict_hits`.
- [x] Add fast anchor/first-token verdict paths for `filter_eq` on `PrefixDict` and `Direct + Sym`, and for `filter_lt` on `Stride8Prefix`.

---

## 3. Production & Broader Data Ecosystem Readiness

*Intended for a dedicated follow-up session targeting Arrow / Parquet / Vortex / Lance / DataFusion / DuckDB / Polars / Velox integration.*

### 3.A. First-Class Nullability (`NULL` Validity Bitmaps)
- [ ] Add optional validity-bitmap support to encode, wire format (`ext_flags` bit), decode, and all query predicates so SQL `NULL`s are distinct from `""`, never consume the 6.25% `SkeletonNibble16` / `Nibble16` / `Radix64` PFOR exception budget, and obey SQL three-valued predicate semantics.

### 3.B. Zero-Copy Columnar Engine I/O & Late Materialization
- [ ] Add flat-buffer offset-array encode inputs (`data: &[u8], offsets: &[i32/u32/i64], validity: Option<&[u8]>`) so Arrow / DuckDB / Polars callers avoid allocating a 16 B/row `Vec<&[u8]>` staging vector.
- [ ] Add decode targets for Arrow `Utf8` (`i32` offsets), `LargeUtf8` (`i64` offsets), and `Utf8View` / German Strings (`16B` views; zero-copy string bytes for `WholeDict`), plus direct Arrow `DictionaryArray` export for `WholeDict`.
- [ ] Add range/batch decode (`decode_range(start..end, ...)`) for 1024/2048-row vectorized execution engines.
- [ ] Add vectorized late materialization (`decode_indices(&[u32], ...)` / `take`) hoisting `Level::new()` SIMD dispatch, LUT registers, and prefix cursors once across a selection vector, and provide exact-slice `decode_row_exact` without mandatory `+64B` caller padding.

### 3.C. Wire Format v2: Framing, Integrity & Zero-Copy Lazy Loading
- [ ] Add optional block integrity checksum (CRC32C / XXH3) via `ext_flags` and a self-framing length-prefixed envelope for streaming/concatenated storage.
- [ ] Design a borrowed/zero-copy `FrseBlockRef<'a>` (or `bytes::Bytes`-backed) view with `O(1) + O(|dict|)` load on checksum-verified trusted pages (separating header/checksum verification from full-payload untrusted canonical scan so `O(1)` random access on cold/mmap pages is truly `O(1)`).
- [ ] Upgrade `SeedDictionary` fingerprint to 128-bit (XXH3-128 / BLAKE3-128) in v2 and publish a formal wire specification + cross-language golden binary test vectors.

### 3.D. Expanded Compressed-Domain Query & Pruning Surface
- [ ] Add active selection-mask pushdown (`in_mask: Option<&[u64]>`) to all `filter_*` methods for conjunctive predicate evaluation.
- [ ] Add missing SQL operators: `filter_le`, `filter_gt`, `filter_ge`, `filter_between`, `filter_ne`, `filter_in(&[&[u8]])`, `filter_ends_with`, and case-insensitive / UTF-8 collation hooks.
- [ ] Add block-level pruning metadata/APIs: `min_value()`, `max_value()`, `might_contain()` (zone maps + `Alpha16`/`Alpha64` character-set rejection).
- [ ] Add pluggable / vectorized batch hashing (`hash_all` with caller-chosen hasher or XXH3/AHash) alongside `hash_row`.

### 3.E. Operational, API & Ecosystem Packaging
- [ ] Provide fallible non-panicking `try_encode` / `try_encode_with_seed` (or `Result`-returning `encode` in pre-1.0 break) and support `> 4 GB` blocks if needed via `u64` offsets.
- [ ] Add `cargo-fuzz` targets (`FrseBlock::from_bytes`, `SeedDictionary::from_bytes`) and differential `proptest` suites covering all modes, SIMD boundary lengths, and PFOR + `PrefixFrame` interactions.
- [ ] Evaluate relaxing MSRV from `1.100.0` for wider Rust data-ecosystem compatibility (`arrow-rs` / `datafusion` / `vortex`), add crates.io package metadata (`description`, `keywords`, `categories`, `exclude`), optional `arrow` / C-ABI integration crates, and sync `OPEN_ISSUES.md` (currently references removed `AblationFlags` and old `src/block/query.rs` path).
