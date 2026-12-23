# Architecture

Project-specific architecture and invariants for `frse`. Universal Rust workflow lives in [AGENTS.md](../AGENTS.md). The normative binary specification lives in [WIRE_FORMAT.md](WIRE_FORMAT.md). For visual pipeline walkthroughs and SIMD decode internals, see [FUNDAMENTALS.md](FUNDAMENTALS.md).

## Purpose

The `frse` library (`crates/frse/`) implements **FRSE** (*Framed Residual String Encoding*), a self-describing, portable-SIMD columnar string codec (`FRSE` v1 compact `16 + 4*k`-byte directory-indexed wire format) designed for analytical databases and data warehouses (Arrow, Parquet, Vortex, Lance, DataFusion, DuckDB, Polars, Velox). It provides high compression ratios, multi-GB/s sequential decoding, `O(1)` / bounded-group random access, first-class SQL `NULL` validity bitmaps, zero-copy `FrsePage` / `FrseBuf` handles, direct-to-wire emission via reusable `FrseEncoder` (zero hidden encoder TLS), and compressed-domain predicate evaluation without sacrificing memory safety or CPU portability. Core `src/` does **not** perform file/network I/O, carry Arrow dependencies, or contain unsafe/architecture-specific FFI (Apache Arrow integration lives in the separate `crates/frse-arrow` workspace crate so `arrow-rs` major bumps never break `frse` SemVer).

## Two-Layer Orthogonal Layout Summary

Every `FRSE` page uses a compact `16 + 4*k`-byte header + bitmask section directory (`Copy`, `O(1)` open; `k = popcount(section_mask) <= 8`) exposing three physical layouts in [`ValidatedLayout`](../crates/frse/src/page/layout.rs):

- **`ValidatedLayout::Constant`** (`FLAG_CONSTANT`, bit 12): Zero-ID constant page storing the single repeated value in `[3] CONST_PREFIX` (with optional `[0] VALIDITY`, flat or per-64-row folded via `FLAG_FOLDED_VALIDITY` bit 14).
- **`ValidatedLayout::WholeDictionary`**: Deduplicates repeated rows into a recursive sorted-unique `Framed` [`FrsePage`](../crates/frse/src/page/mod.rs) in `[1] DICT_PAGE` (`FLAG_SORTED_UNIQUE`, nesting depth `<= 1`, no inner validity/checksum) paired with `O(1)` 64-row `MiniBlockIds` in `[2] DICT_IDS`. Small or incompressible dictionaries stay zero-copy flat `Direct + Raw` (preserving `WholeDictView::flat_bytes_range()` and zero-expansion `all_views`/`range_views`); larger structured dictionaries recursively reuse the full framed codec (`const_prefix`, `Delta16`, `Radix`, `Symbol` with `LongPrefix`) with zero duplicate anchor codec code.
- **`ValidatedLayout::Framed`**: Encodes rows via orthogonal prefix framing plus one block-uniform residual codec:
  - **Prefix framing:** Optional global `[3] CONST_PREFIX` (`Direct` or `Delta16`, with optional `FLAG_CONST_PREFIX_ALLOWS_EMPTY` bit 13) and in-stream 16-row `Delta16` prefix lengths in `[5] AUX` (4 independent quarters per 64-row SIMD group; backward-skip `O(|row_r|)` random access within 16 rows).
  - **Uniform residual codec (`[7] RESIDUALS`):** `SkeletonNibble16`, `Nibble16`, or `Radix64` (with `[2] RADIX_META` and optional PFOR `RadixExceptions` in `[6] EXCEPTIONS`), `Symbol` (`U8`/`U12` 16B-phrase table in `[1] SYMBOL_TABLE`, with optional Token-0 `LongPrefix` tier `17..=272 B` on `Direct` pages, `SHARED_POOL_FLAG` shared phrase pool, `FLAG_LEX_SORTED_SYMS` bit 15 for `O(log M)` lex eq/prefix plans, and 4-quarter block-indexed `SymbolTokIndexView`), `RowLz` (strict-`O(1)` random-access preset-dictionary row-local LZ77 for long JSON/HTML/blob strings), `Raw`, or `Empty`.
  - **Decoded lengths:** `[4] ROW_LENS` (`IndexedPackedU32`) gives `O(1)` `byte_len(row_id)` and exact byte-offset sums on every framed page.

> **Disambiguating the prefix mechanisms:** `WholeDictionary` deduplicates *entire repeated rows* into a recursive `DICT_PAGE`; `const_prefix` strips one *page-wide* shared prefix; `Delta16` strips *local adjacent* shared prefixes within 16-row groups; `LongPrefix` embeds *hot unsorted prefixes* (`17..=272 B`) at Token 0 inside `SymbolTable`; `Symbol` body entries (`1..=16 B`) compress *arbitrary interior substrings*.

## Encode Pipeline (`Inspect → Zero-BPE Plan → Execute & Emit`)

Every framed page trains **at most one** `SymbolTable` (zero trial BPE tournaments):

1. **Inspect (`page/encode/inspect.rs`):** Single unified byte-budgeted sampler (`<= 128 KiB`). Uses exact full-block inspection when `N <= 512 && total_raw <= 128 KiB`, and otherwise collects `C_eff(N, avg_len)` golden-ratio-jittered 64-row strata (bitmap-guided over non-zero `u64` validity words when `valid_count * 2 < N`). Computes in a single pass over the sampled chunks: Chao2 cross-chunk cardinality, 64-row `MiniBlockIds` constant/sparse stats, candidate `sample_const_prefix`, post-`const_prefix` unigram Shannon entropy `H_0` and alphabet size `|Sigma|`, exact post-`const_prefix` `Delta16` savings and `prefix_lens` wire estimate, and a valid-only `RadixSample` (including `tail_byte_mask` for tail-filtered Radix gating).
2. **Zero-BPE 3-Tier Algebraic Plan (`page/encode/plan.rs` + `page/encode/wire_cost.rs`):** Runs in `< 50 µs` over `AnchorSample` without touching `EncodeScratch` or BPE:
   - **Tier 0 (`WholeDictionary`):** Hard cardinality/byte/uniqueness caps plus an algebraic wire comparison between recursive `WholeDictionary(MiniBlockIds + sorted dict_page)` (pricing flat, post-`const_prefix` `Direct`, and post-`const_prefix` sorted `Delta16`) and the post-`const_prefix` `Framed` wire floor (bounded by Shannon's `8 / H_0` ceiling on small near-uniform alphabets and irreducible `Symbol` framing overhead). Mid-encode budget aborts fall cleanly through to Tier 1/2.
   - **Tier 1 (Tail-Filtered Prefix-Aware `Radix`):** When `tail_admits_radix()`, prices `(const_prefix +) Direct + Radix` and `(const_prefix +) Delta16 + Radix` via zero-allocation `CountingPforSink`. High-entropy winners (passing the Shannon bigram `H1` + 8-gram uniqueness gate) emit immediately at 500–1,000 MB/s without touching BPE; low-entropy Radix bounds are forwarded to Tier 2 as `DeferredRadix` so structured fixed-length templates (e.g., `SkeletonNibble16`) compete cleanly against `Delta16 + Symbol`.
   - **Tier 2 (`Delta16` vs `Direct`):** Compares post-`const_prefix` `Delta16` savings against zero-BPE `< 50 µs` `LongPrefix` savings estimation (`long_prefix::estimate_sample_savings`) and any deferred Tier-1 Radix bounds, plus an exact full-block wire-floor guard (`skip_symbol`) skipping `SymbolTable::train` on tiny blocks that provably cannot amortize it.
3. **Unified Estimate (`page/encode/estimate.rs`):** `FrseEncoder::estimate` runs the identical zero-BPE `plan_block`, then recursively estimates `WholeDictionary`'s sorted `dict_page`, returns Tier-1 `RadixFast` directly from `CountingPforSink`, or sizes Tier-2 `Direct`/`Delta16` via one bounded coprime-strided block-wide sample (`visit_strided_rows` + `LongRowTiler`) and at most one out-of-sample `SymbolTable::probe_wire_sizes` call plus an untiled strided `RowLz` probe when rows admit `RowLz`.
4. **Execute & Emit (`page/encode/{mod,plan,residual}.rs` + `page/layout.rs`):** Streams sections directly into `WireBlockBuilder` via `#[must_use]` `SectionWriter` typestate guards (`start_section` / `buf_mut` / `finish` with auto-truncate on early drop and LIFO `BuilderCheckpoint` rollback). Tier-2 pages run at most one `SymbolTable::train` (or reuse `FrseEncoder`'s in-memory cached `SymbolTable` across pages while still embedding `[1] SYMBOL_TABLE` for 100% self-contained pages, retraining automatically on unseen bytes or >15% ratio drift), comparing exact emitted bytes against any `DeferredRadix`, `RowLz` (gated by a 5% margin over `Symbol` to preserve SIMD decode speed), and `Raw` via checkpoint rollback; `all_ascii` is fused into the framing/emission passes.

## Module Boundaries

Workspace members are `crates/frse` (`frse`), `crates/frse-arrow` (`frse-arrow`, Apache Arrow adapter), and `xtask` (`cargo xtask` bench/profile/asm/arch-check runner). `fuzz/` is a standalone `cargo-fuzz` package excluded from the workspace. Unless prefixed with `crates/`, paths below (`src/`, `tests/`, `benches/`) are relative to `crates/frse/`. Dependency direction is strictly acyclic and **mechanically enforced in CI via `cargo xtask arch-check`** ([`xtask/src/arch.rs`](../xtask/src/arch.rs)):

```text
benches/{decode,filter}     ──▶ frse (src/)
crates/frse-arrow           ──▶ frse (Apache Arrow adapter isolated outside core `frse`)
tests/integration           ──▶ frse
```

Inside `src/`, all internal modules are crate-private (`lib.rs` re-exports the curated public API) and organized into three strict dependency tiers (`page` → `codecs` → `util`), sharing standalone `config.rs` and `errors.rs`:

- **Top-level:**
  - `lib.rs`: Crate docs, module tree, and curated public API re-exports (`FrseEncoder`, `FrseCodec`, `FrseBuf`, `FrsePage`, `FrsePinnedPage`, `CodecConfig`, `EncodeInput`, `DecodeOptions`, `SizeEstimate`, `FrseError`, `PageDecoder`, `PageFilter`, `PagePruner`, `PageRows`, `WholeDictView`, `ColumnOffset`), the `BLOCK_ROWS_MAX` / `BLOCK_UNCOMPRESSED_BYTES_MAX` constants, plus `#[doc(hidden)]` inspection enums (`AnchorMode`, `ResidualMode`, `SymbolWidth`).
  - `config.rs`: `CodecConfig` (`with_whole_dictionary`, `with_checksum`, `with_store_validity`, plus `#[cfg(feature = "ablation")]` overrides) and block-size / dictionary ceilings. Depends only on `errors.rs`.
  - `errors.rs`: Standalone public `FrseError` enum shared across all tiers (zero internal dependencies).
  - `crates/frse-arrow/`: Separate workspace crate with strict internal DAG (`errors.rs` ← `decode.rs` ← `lib.rs`): `errors.rs` defines `FrseArrowError`; `decode.rs` implements validated Arrow array/ByteView/`WholeDictionary` `DictionaryArray<UInt32Type>` decoding (isolating audited `new_unchecked` constructors behind single-pass UTF-8/view validation); `lib.rs` exposes the extension traits (`ArrowByteArray`, `FrseEncoderArrowExt`, `FrseCodecArrowExt`, `FrsePageArrowExt`) and zero-copy Arrow encode adapters (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, including sliced `NullBuffer` handling).
- **Tier 0 — `util/`** (pure utilities; zero codec or block dependencies):
  - `util/mod.rs`: Module facade and checked integer narrowing/widening helpers (`narrow`, `u64_to_usize`, `f64_to_usize`, `shrink_if_oversized`).
  - `util/bytes.rs`: Byte primitives (`lcp_len`, `coprime_stride`, `fnv1a_64`, `fnv64_parts`, `ByteMask`, `PrefixHashMatcher`, `mine_branch_intervals` / `BranchInterval`, `mask_popcount`, linear-time Crochemore-Perrin Two-Way substring search, `next_prefix_upper_bound`).
  - `util/bitmap.rs`: 64-bit output bitmap & Arrow LSB-first validity / `selection_mask` active-row helpers (`init_bitmap`, `ActiveRows`, `is_valid_bit`, `normalize_validity_at`, `extract_validity_range`, etc.).
  - `util/wire.rs`: `WireSink` (`Vec<u8>`, `CountingSink`), checked `WireReader` cursor, and 64-element Frame-of-Reference packed `u32` group primitives.
  - `util/indexed_packed.rs`: Zero-copy directory-indexed 64-element FoR `IndexedPackedU32<'a>` view (`O(1)` open, `O(1)` `value_at` / `offset_at` / `group_cum`) and direct writers (`write_indexed_packed`, `write_indexed_packed_u32_constant`, `write_indexed_packed_u32_lens`).
  - `util/input.rs`: Sealed `ColumnOffset` (`i32`/`u32`/`i64`), zero-copy `RowSource<'a>` trait, `SliceRows`, `FlatRows`, and `ViewRows` (`EncodeInput::views`, 16-byte German-string views).
  - `util/sample.rs`: Shared Tier-0 deterministic strided row sampling (`visit_strided_rows`, `for_each_coprime_phase`, `golden_coprime_step`, bitmap-guided sparse-NULL Bresenham + fallback) and byte-proportional `LongRowTiler`.
  - `util/slop.rs`: Safe SIMD tail-slop helpers (`SIMD_SLOP`, `SIMD_INLINE_COPY_MAX`, `PreloadedPrefix`, `with_slop_vec`, `padded_tail_copy`, `copy_simd_inline`).
  - `util/tok_index.rs`: 64-row block-indexed linear-slope `SymbolTokIndexView` cumulative token-offset directory (`SYMBOL_WIRE_TAIL_PAD = 16 B`).
- **Tier 1 — `codecs/`** (self-contained compression building blocks; depend only on `util/` and `config.rs`):
  - `codecs/mod.rs`: Codec tier facade (`mini_block`, `radix`, `row_lz`, `symbol`) plus shared compressed-domain `Verdict` and `BetweenVerdict` enums.
  - `codecs/mini_block.rs`: 64-row `O(1)` `MiniBlockIds` / zero-copy `MiniBlockIdsView<'a>` with `Constant`, intra-group `Rle`, `Sparse` (bit 31 of `group_constant[g]`), and `Packed` group modes, `ALL_CONST`/`CONST_U16`/`OFFSET_U16` compact directories, `for_each_range_runs`, and validated canonical wire deserialization.
  - `codecs/row_lz.rs`: Strict-`O(1)` random-access preset-dictionary row-local LZ77 (`ResidualMode::RowLz`) with two-occurrence bidirectional preset dictionary mining, 2-way dual-hash encoder, safe-Rust 16B wildcard decoder, early-exit prefix decoder, and zero-alloc canonical validator.
  - `codecs/radix/`: Fixed-width alphabet/template micro-codecs (`SkeletonNibble16`, `Nibble16`, `Radix64`):
    - `codecs/radix/mod.rs`: `Alphabet<const N: usize>` (`Alphabet16`, `Alphabet64`), `SkeletonTemplate`, `RadixExceptions` PFOR patch table, and wire serialization/validation.
    - `codecs/radix/encode.rs`: Byte-budgeted `RadixSample` discovery (with `tail_byte_mask`), uncorrected Shannon bigram `H1` + 8-gram entropy gate, `DirectPforSink` / `encode_with_pfor_exceptions_into` direct-to-wire PFOR emission, and zero-allocation `CountingPforSink` sizing.
    - `codecs/radix/decode.rs`: Preloaded `fearless_simd` LUT decoders (`NibbleSimdRegisters`, `Radix64SimdRegisters`, `SkeletonSimdRegisters`, `decode_nibble16_simd`, `decode_radix64_simd`).
    - `codecs/radix/query.rs`: Compressed-domain SIMD nibble `CONTAINS` (`NibbleNeedleSimd`, `nibble16_compressed_contains_simd`).
  - `codecs/symbol/`: Zero-escape dual-width (`U8` / `U12`) 16B-phrase engine with Token-0 `LongPrefix` tier (`17..=272 B`):
    - `codecs/symbol/mod.rs`: `SymbolWidth`, `SymbolTable`, and fixed-size padded `table16`/`lens_pad` + `prefix_offsets`/`prefix_bytes` tables.
    - `codecs/symbol/index.rs`: Shared `O(1)` lossless 4-way cache-line `PhraseIndex` + 2-byte LUT (`short2`) phrase matcher.
    - `codecs/symbol/train/`: Modular symbol dictionary trainer (unified `U8`/`U12` `Geo-LPM-BPE` + Token-0 `LongPrefix`) with caller-owned `EncodeScratch` (`BpeWorkspace` + `Short2Scratch`):
      - `train/mod.rs`: Single-call `SymbolTable::train` (`U8`-native-first vs `U12` tournament, `<= 256`-symbol `U8` promotion, exact `u12_wire_floor` skip, 8 KiB incompressible-binary bitset fast-reject) plus `SymbolTable::probe_wire_sizes` for `estimate.rs`.
      - `train/long_prefix.rs`: `< 50 µs` 4-byte prefilter + sorted LCP-interval Token-0 `LongPrefix` miner (`17..=272 B`), `LongPrefixMatcher`, and zero-BPE `estimate_sample_savings`.
      - `train/sample.rs`: Single-pass `ByteScan`, proportional `extra` budgeting, evenly-strided long-row tiling, unbiased sub-striding, and zero-allocation golden-coprime progressive traversal (`for_each_strided_budget`).
      - `train/workspace.rs`: Reusable `BpeWorkspace` / `CandidateTable` / `FlatPhraseSet` / `PairTable` and Good-Turing symbol pruning primitives.
      - `train/lpm_bpe.rs`: Unified `U8`/`U12` progressive geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`) aligned with `PhraseIndex` + `Short2Scratch` greedy encoding, with Round-0 byte-bigram and Round-1 `short2`-only fast paths.
    - `codecs/symbol/encode.rs`: Greedy longest-match encoder (`SymbolEncoder`) with Token-0 `LongPrefix` fast-path appending directly into wire buffers.
    - `codecs/symbol/decode.rs`: Fixed-size `fearless_simd` / 8B GPR decoders (0-spill 2-half interleaved `U8`/`U12`, compact L1d-resident packed `U12` tables, single-stream, branchless RA, exact-slice RA) handling optional Token-0 `LongPrefix` expansion.
    - `codecs/symbol/wire.rs`: `SymbolTable` serialization (`HAS_LONG_PREFIXES_FLAG = 0x80`, `SHARED_POOL_FLAG = 0x40`), deserialization, and bounded stream validation.
    - `codecs/symbol/query/` (`mod.rs`, `nfa.rs`, `tests.rs`): First-token `Verdict` tables, word-skipping `selection_mask`+`validity` verdict scanners, backward `O(suffix_len)` `ends_with` early exits, ASCII-CI NFA & early-exit helpers, and homomorphic Shift-And `NfaFilter` (for both `Direct + Symbol` and compressed-domain `Delta16 + Symbol` via `step_tokens_prefix`).
- **Tier 2 — `page/`** (core `FrseEncoder`, `FrseCodec`, `FrseBuf`, `FrsePage`, & `FrsePinnedPage` orchestration — strictly acyclic intra-`page/` layers `P0:{layout, pattern} ← P1:repr ← P2:{encode, decode} ← P3:{rows, prune, validate} ← P4:filter`):
  - `page/mod.rs`: Thin page-tier facade re-exporting public page types (`FrsePage`, `FrsePinnedPage`, `FrseBuf`, `WholeDictView`, `FrseCodec`, `FrseEncoder`, `EncodeInput`, `DecodeOptions`, `SizeEstimate`, `PageDecoder`, `PageFilter`, `PagePruner`, `PageRows`, `AnchorMode`, `ResidualMode`) and `FrsePage` / `FrseBuf` entrypoints.
  - `page/layout.rs`: Compact `16 + 4*k`-byte `FRSE` (`version = 1`) wire header, bitmask section directory, `AnchorMode`, `ResidualMode`, `DELTA16_GROUP_SIZE = 16`, `DecodeOptions`, `ValidatedLayout`, and `WireBlockBuilder` / `SectionWriter` (typestate direct section emission + LIFO `BuilderCheckpoint` rollback).
  - `page/pattern.rs`: SQL `LIKE` / `ILIKE` pattern parser, block-level pruning, multi-segment prefilter chaining, and non-backtracking candidate verification shared by `prune.rs` and `filter/`.
  - `page/repr.rs`: Zero-copy `FrsePage<'a>`, generic buffer owner `FrseBuf<B>`, `WholeDictView<'a>`, `RawPayloadView<'a>`, internal section/group views, TLS `SymbolTable` / decode-scratch caches, `O(1)` `byte_len`, and `O(log D)` sorted-unique binary search for embedded `DICT_PAGE` lookups.
  - `page/validate.rs`: Panic-free `O(wire_bytes)` untrusted page validator (`FrsePage::open`, with `O(1)` fast paths for constant-length pages), including recursive `DICT_PAGE` depth `<= 1` and `FLAG_SORTED_UNIQUE` verification.
  - `page/decode/` (strictly acyclic sibling DAG `{framed, whole_dict, single_row} ← gather ← views ← pinned` + `mod.rs` facade + `tests.rs`): `PageDecoder` and `FrsePinnedPage` (`all`, `all_into`, `all_views`, `row`, `row_into`, `range`, `append_range`, `indices`, `indices_views`, `mask`, `mask_range`, `range_views`, zero-expansion `WholeDictionary` views, validity slice/gather), including `Delta16` backward-skip `O(|row_r|)` RA and shared 2-half `Symbol` / SIMD `Radix` tile decode kernels.
  - `page/rows.rs`: `PageRows` `O(1)` / early-exit single-row predicates (`is_valid`, `byte_len`, `byte_lengths`, `byte_lengths_range`, `eq`, `ne`).
  - `page/prune.rs`: `PagePruner` (`might_contain*`) and `FrsePage::compute_min_max`.
  - `page/encode/` (7 strictly acyclic pipeline modules: `{wire_cost, scratch} ← {inspect, residual} ← plan ← estimate ← mod`):
    - `page/encode/wire_cost.rs`: Leaf single source of truth for exact wire-size formulas, small-block config adjustment (`effective_block_config`), `whole_dict_compaction_beats_flat`, and shared `Delta16` framing helpers (`delta16_const_prefix_worthwhile`, `for_each_delta16_group_row_stripped`).
    - `page/encode/scratch.rs`: Leaf reusable per-encoder heap workspaces (`PageEncodeScratch`, `WholeDictScratch`).
    - `page/encode/inspect.rs`: Unified 64-row jittered stratified sampler (`AnchorSample`, bitmap-guided sparse-NULL discovery, post-`const_prefix` entropy & `Delta16` telemetry) and Chao2 cardinality extrapolation.
    - `page/encode/residual.rs`: Stage 2 direct-to-`WireBlockBuilder` residual emitters (`SkeletonNibble16`, `Nibble16`, `Radix64`, embedded/cached `Symbol`, `RowLz`, `Raw`, `Empty`) with checkpoint rollback and shared `estimate_best_radix_count`.
    - `page/encode/plan.rs`: Zero-BPE 3-tier orthogonal algebraic planner (`plan_block`, `plan_block_scaled`, `plan_block_for_encode`).
    - `page/encode/estimate.rs`: Unified block-wide wire-size estimation (`SizeEstimate`, `estimate_source`) built directly on `plan_block`, powering `FrseEncoder::estimate`.
    - `page/encode/mod.rs`: Public encoder facade (`FrseCodec`, `EncodeInput`, `FrseEncoder`), Stage 1 anchor builders (`WholeDictionary` dedup/sort with budget-divergence abort, exact `const_prefix` verification, single-pass `Delta16` prefix-length encoding with fused `all_ascii`), and direct-to-`WireBlockBuilder` page-emission orchestration.
  - `page/filter/`: `PageFilter` vectorized 64-bit bitmap filters with `selection_mask` / `row_range` pushdown (`mod.rs` facade, `scan.rs` for `FilterScope`/`PageScan`/`FramedScan`/`LenRange`/per-thread `QueryScratch`, `needle_set.rs` for `IN`-list membership sets and 16B prefix indices, plus `eq_in.rs`, `range.rs`, `prefix_suffix.rs`, `contains.rs`, `like.rs`, `delta16.rs`, `radix/` [`mod.rs`, `fixed_stride.rs`, `contains.rs`], and `fallback.rs`).

## Design Tradeoffs

- **External zone maps vs. wire-embedded zone maps:** `FrsePage::compute_min_max()` computes exact `(min, max)` bounds on demand and does **not** serialize them inside the `FRSE` wire block header. Columnar container formats (Parquet, Vortex, Iceberg, Lance) persist page-level statistics in their external footer/page-index so queries prune pages before fetching them; embedding raw `(min, max)` strings in every block would bloat long-string blocks and require an `O(N)` decode check during untrusted `open` to reject forged bounds. Clean radix, `const_prefix`, and `WholeDictionary` pages still get `O(1)` / `O(log D)` zero-copy pruning via `PagePruner`.
- **Zero-copy `FrsePage` without payload `+64B` wire padding:** Wire sections carry zero trailing SIMD padding; decoders handle the final SIMD tail safely via stack buffers, enabling `O(1)` `FrsePage::open_trusted` directly over `mmap`'d or `Arc<[u8]>` buffers.
- **Zero-BPE algebraic planning vs. multi-trial MDL:** Pricing Tier 0 (`WholeDictionary`), Tier 1 (prefix-aware `Radix`), and Tier 2 (`Delta16` vs `Direct + LongPrefix`) algebraically over a single `< 50 µs` sample eliminates redundant BPE trials (`<= 1` `SymbolTable::train` per framed page) while preserving exact checkpoint-rollback verification between `Symbol`, `DeferredRadix`, and `Raw`.

## Core Invariants

1. **100% Safe, Portable SIMD in `src/`**: `#![deny(unsafe_code)]` is enforced at both crate and package level. All vectorization goes exclusively through `fearless_simd` (`dispatch!(Level::new(), ...)`). Zero `unsafe`, `core::arch`, `std::arch`, `asm!`, `global_asm!`, or FFI in `crates/frse/src/` (`crates/frse-arrow` isolates audited `new_unchecked` Arrow constructors behind single-pass validation). Non-test library code has no `.unwrap()`. Internal invariants use always-on `assert!` or `.expect("why")`; untrusted input returns typed `FrseError`. Requires a 64-bit `usize` (`const _: () = assert!(usize::BITS >= 64)` in `config.rs`).
2. **Fast `O(1)` / Bounded-Group Random Access**: `Direct` and `WholeDictionary` (with flat `DICT_PAGE`) resolve any row in `O(1)`; `Delta16` resolves any row within its 16-row restart group in `O(|row_r|)` via backward-skip reconstruction without decoding unneeded bytes. `PageRows::byte_len(row_id)` and `is_valid(row_id)` are always `O(1)`.
3. **Honest Byte Accounting**: `FrseBuf::compressed_bytes()` equals `FrseBuf::as_bytes().len()` by construction, covering the `16 + 4*k`-byte header/directory, validity bitmap, symbol/radix tables, constant-prefix metadata, row lengths, `Delta16` / `WholeDictionary` aux sections, sparse radix exceptions, payloads, and optional trailing checksum.
4. **Exact Roundtrip, SQL Nullability & Hardened Wire Safety**: Encode/decode and all query APIs are byte-exact for arbitrary byte sequences (empty blocks, empty rows vs SQL `NULL`, `0x00`/`0xFF`, multibyte UTF-8, 64 KB+ blobs). Untrusted `FrsePage::open` returns typed `FrseError` without panicking, enforces nesting depth `<= 1`, and bounds allocations by `O(wire_bytes)`. `PagePruner::might_contain*` maintains a strict zero-false-negative invariant.
5. **Isolated Ecosystem Crates**: Apache Arrow adapters live exclusively in `crates/frse-arrow` so `arrow-rs` major bumps never break core `frse` SemVer.

## Forbidden Patterns / Dependencies

- Never introduce `unsafe`, `core::arch`, `std::arch`, inline assembly, or C/C++ FFI in `src/`.
- Never make `src/` depend on `benches/` or Arrow crates.
- Never break `O(1)` / bounded-16-row random access with unbounded prefix chains or whole-block LZ/entropy wrappers inside an `FRSE` page.
- Never violate the module layering DAG or add unreasoned lint suppressions (`#[allow]` is denied; use `#[expect(..., reason = "...")]`).

## Mechanical Enforcement & Verification Philosophy

- **Architecture & TigerStyle Gate (`cargo xtask arch-check`):** Runs in PR CI to enforce the crate-tier DAG, inter-codec isolation, intra-`page/` / `page/encode/` / `page/decode/` DAGs, `frse-arrow` DAG, explicit `unsafe` allowlist, and reasoned lint suppressions.
- **Explicit State Machines & Cohesive Encapsulation:** Prefer enums/typestates (e.g., `SectionWriter`, `SymbolCacheState`, `WholeDictValidity`, `LexPlan`, `ZeroTokAction`) over correlated `bool`/`Option` pairs, and encapsulate repeated parameter clusters onto cohesive structs/methods (zero-cost `Copy` views on hot paths).
- **Testing Philosophy:** See [TESTING_PHILOSOPHY.md](TESTING_PHILOSOPHY.md) for the 6-layer differential oracle, `proptest`, wire-mutation fuzzing, Miri, and Kani verification suite.
