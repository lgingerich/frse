# FRSE Codebase Performance & Redundancy Audit

Read-only structural audit of `crates/frse` and `crates/frse-arrow` (~41.8k LOC across 47 Rust source files). Documented architectural tradeoffs in `docs/ARCHITECTURE.md` (owned `+64B`-padded SIMD payloads on `FrseBlock::from_bytes`, non-wire zone maps, and untrusted wire-boundary validation) are respected and excluded unless unintended multiplicative overhead sits on top of them.

---

## 1. Coverage Map

| Track | Scope | Key Entry Points & Modules Traced |
|---|---|---|
| **1. Encode & Training Pipeline** | End-to-end block encoding & MDL selection | `FrseCodec::encode*` → `block/encode/{mod,select,anchor,residual}.rs`, `codecs/radix/{mod,encode}.rs`, `codecs/symbol/{mod,index,train,encode}.rs`, `codecs/mini_block.rs`, `util/input.rs` |
| **2. Decode & Materialization Pipeline** | Full, range, gather, mask & point decodes | `FrseBlock::decode_*` / `BlockDecoder` → `block/decode/{mod,whole_dictionary,framed,columnar}.rs`, `block/views.rs`, `block/radix_residual.rs`, `codecs/radix/decode.rs`, `codecs/symbol/decode.rs`, `codecs/mini_block.rs` |
| **3. Query, Filter & Pruning Pipeline** | Pruning, scalar predicates & bitmap filters | `BlockPruner`, `RowQueries`, `BlockFilter`, `AsciiCiBlockFilter` → `block/query/{mod,scalar,prune}.rs`, `block/query/filter/*.rs`, `block/radix_residual.rs`, `codecs/radix/query.rs`, `codecs/symbol/query.rs`, `util/{bitmap,scratch,bytes}.rs` |
| **4. Wire, Cold-Page Ref & Arrow Boundary** | Serialization, deserialization, `FrseBlockRef` & Arrow adapter | `block/{wire,block_ref}.rs`, `codecs/symbol/wire.rs`, `codecs/radix/mod.rs`, `codecs/mini_block.rs`, `util/{wire,crc32c,bitmap}.rs`, `crates/frse-arrow/src/lib.rs` |
| **5. Cross-Cutting Duplication Sweep** | Parallel/drifted implementations across all modules | Cross-flow comparison of `decode/*`, `query/filter/*` vs `scalar.rs`, `wire.rs` vs `block_ref.rs`, `encode/*`, `codecs/symbol/*`, `codecs/radix/*`, `frse-arrow` |
| **6. Shared Infrastructure & Boundaries** | Core utilities, memory layout & tier boundaries | `util/*`, `codecs/mini_block.rs`, `block/{mod,views,radix_residual}.rs`, `config.rs`, `errors.rs`, and hot callers across `block/` and `frse-arrow` |

**Intentionally Skipped / Out of Scope:** `crates/frse/benches/` (including `benches/ffi`), `crates/frse/tests/`, `fuzz/`, and `docs/python_reference/`.

**Areas Inspected & Found Well-Unified:** `crates/frse-arrow` core type traits (`ArrowByteArray`, `ByteArrayType`, `ByteViewType`), `block/radix_residual.rs` (`PackedResidual<A: PackedAlphabet>`), `codecs/symbol/decode.rs` (`PhraseEmitter` / `emit_four_tokens_*`), and `block/query/filter/whole_dictionary.rs` (`WholeDictionaryMatcher`).

---

## 2. Executive Summary Table

Ranked by **Impact-to-Effort**:

| # | Scope | Category | Summary | Impact | Effort | Primary Locations |
|---|---|---|---|---|---|---|
| **S1** | Systemic (Decode / Arrow) | Memory & Bandwidth | `Vec::resize(n, 0)` on fresh buffers performs `malloc + memset(0)` (2× DRAM write bandwidth) across all 8 decode sites | **H** | **L** | `block/decode/mod.rs:222,251`, `block/decode/columnar.rs:147,443,829,911,973,1259` |
| **S2** | Systemic (Query / Filter) | Boundary Overhead | 28 hot filter loops use per-hit `set_bit` RMWs instead of `ActiveRows::filter_into`; streaming `for_each_row_batched` rebuilds offsets, re-zeroes tails, and re-dispatches per 64 KiB batch | **H** | **L** | `block/query/mod.rs:41-88`, `block/query/filter/mod.rs:241-269`, `block/query/filter/*.rs` |
| **S3** | Systemic (Encode / Wire) | Allocation & TLS | Throwaway 42–280 KiB `SymbolEncoder`/`PhraseIndex` allocated on every unseeded `Symbol` block & deserialized re-serialize; anchor encode/probe bypasses `CodecScratch` into ~900 KiB TLS | **H** | **M** | `codecs/symbol/train.rs:2149`, `block/encode/anchor.rs:932,1087,1106`, `block/encode/select.rs:1153`, `block/wire.rs:1441-1453` |
| **S4** | Systemic (Arrow Boundary) | Boundary & Re-Validation | Per-row `&mut dyn FnMut` virtual dispatch in `whole_dictionary_views`, missing `O(\|dict\|)` UTF-8 fast path in `range`/`take`, and redundant `O(N)` Arrow offset/key/null re-validation | **H** | **M** | `crates/frse-arrow/src/lib.rs:318-436,707-778,804-847,990-1031` |
| **S5** | Systemic (Decode / Filter) | Dispatch & Code Bloat | Per-row 7-way `U12` tier dispatch + 14×5 monomorphization explosion in `dispatch_residual_decoder!`; per-row SIMD dispatch in `decode_single_row` & unbatched filters | **H** | **M** | `block/decode/framed.rs:998-1085,1522`, `block/radix_residual.rs:238-338`, `block/query/filter/{ascii_ci.rs:87,eq.rs:669}` |
| **S6** | Systemic (Query / Filter) | Dual Paths & Drift | Exact vs ASCII-CI filters and `PrefixDictionary`/`Stride8Prefix` loops duplicated 4–6× with proven two-way drift (`Stride8` `eq`, `any_possible`, `all_verdicts_rejected`, per-row `ResidualData` dispatch, `O(log E)` exception search) | **H** | **M** | `block/query/filter/{eq,compare,prefix_suffix,ascii_ci}.rs`, `block/query/scalar.rs:126-653` |
| **S7** | Systemic (Wire / Cold Ref) | Dual Parser & Layout | `FrseBlockRef` duplicates wire parsing (`wire.rs`), discards all state and re-parses from byte 0 on `as_block()`, and embeds ~450–500B of inline `OnceLock` + 48B `CodecError` | **H** | **M** | `block/block_ref.rs:73-225,569-586,628-796`, `block/wire.rs:695-776,1961-1996`, `errors.rs:13-92` |
| **S8** | Systemic (WholeDict / MiniBlock) | Multi-Pass & Dual Paths | `MiniBlockIds` runs 4 passes on encode, 3–4 passes on wire deserialize, duplicates `sum_wire_lengths`, and has 4 divergent `WholeDictionary` decode copy kernels | **H** | **M** | `codecs/mini_block.rs:95-218,572-851,1274-1478`, `block/decode/{whole_dictionary,columnar}.rs` |
| **S9** | Systemic (Wire Primitives) | Multi-Pass Codec | `PackedU32`/`PackedU16` runs 5 passes per 64-element group on both write and read and unpacks 1 element per 8B load | **M** | **M** | `util/wire.rs:394-415,675-797,1077-1214,1448-1500` |
| **Q1** | Flow: Query / Prune | Wasteful Data Flow | Cold `BlockPruner` calls trigger full-block `O(N)` decodes on framed blocks; `Direct + Symbol` range/prefix pruning misses joint symbol rejection | **H** | **L** | `block/query/prune.rs:136-176,191-356` |
| **Q2** | Flow: Query / Filter | Wasteful Scheduling | Eager per-query NFA, verdict-table, and anchor scans ignore empty or ultra-sparse `selection_mask`s | **H** | **L** | `block/query/filter/{mod.rs:76,whole_dictionary.rs:613,contains.rs:169,582}` |
| **E1** | Flow: Encode | Redundant Passes | Up to 5 full-block byte scans on deferred `Radix64` vs `Symbol` residuals (discarded `ByteScan`, re-scan alphabet, count-only scan, encode scan) | **H** | **L** | `block/encode/residual.rs:94-122,538-585`, `codecs/radix/encode.rs:937-968` |
| **Q3** | Flow: Query / Filter | Redundant Passes | `filter_between_impl` runs two full passes + temp mask for `Direct + Symbol`, `Direct + Radix`, and `Stride8Prefix` | **H** | **M** | `block/query/filter/compare.rs:254-387` |
| **D1** | Flow: Decode | Wasteful Data Flow | `decode_mask_impl` double-scans `selection_mask`, materializes `Vec<u32>`, and loses all bulk/contiguous fast paths below 100% selectivity | **H** | **M** | `block/decode/columnar.rs:282-355,948-984,1234-1419` |
| **D2** | Flow: Decode | Dual Paths & Dead Code | `decode_symbol_tokens` falls off SIMD cliff to scalar `finish_*_safe`; `decode_indices_impl` carries dead duplicate `is_identity` plumbing | **M** | **L** | `block/decode/framed.rs:1811-1842`, `codecs/symbol/decode.rs:591-613`, `block/decode/columnar.rs:209-267,738-903` |
| **Q4** | Flow: Query / Filter | Redundant Work | Per-row needle re-encoding (`O(N * \|needle\|)`) in `nibble16_compressed_contains_covered`; `WholeDictionary` `IN` cliff at `K = 65` | **M** | **L** | `codecs/radix/query.rs:71-151`, `block/query/filter/{contains.rs:443,eq.rs:864,whole_dictionary.rs:554}` |
| **E2** | Flow: Encode | Redundant Passes | `RowSource` (`SliceRows`/`FlatRows`) discards `total_bytes` forcing a second `O(N)` `collect_row_offsets` pass; `Radix4` discovery/encoding double-scans clean blocks and duplicates count/encode drivers | **M** | **L** | `util/input.rs:186-296`, `block/encode/{mod.rs:222,residual.rs:93,235-466}`, `codecs/radix/encode.rs:785-1136` |
| **E3** | Flow: Encode | Redundant Passes & Drift | Redundant `PhraseIndex` rebuilds, `next_*` repacking, and repeated Round 0 in `symbol/train.rs`; copy-pasted matcher in `index.rs` vs `encode.rs` | **M** | **M** | `codecs/symbol/{train.rs:157-292,410-512,1488-1575,index.rs:298-355,encode.rs:401-447}` |
| **E4** | Flow: Encode | Wasteful Scheduling | Unpruned eager MDL tournament evaluations (`Stride8`/`PrefixDict` don't short-circuit on fixed metadata > ceiling) & seed-miss double scans | **M** | **L** | `block/encode/select.rs:348-414,855-908,1338-1439` |
| **D3** | Flow: Decode | Multi-Pass & ILP Loss | `Prefix + Symbol` (`decode_prefix_symbol_batched`) rescans metadata, stitches Pass 2 sequentially, wastes lookahead on oversized rows, and drops early to 1-quarter tail | **M** | **M** | `block/decode/framed.rs:1163-1726` |
| **D4** | Flow: Decode | Redundant Work | General `SkeletonNibble16` (`>48B` / `>32` var) performs 64B stack zero + store-to-load reload + unhoisted `use_fast_path` per row | **M** | **L** | `block/decode/framed.rs:164-205`, `codecs/radix/decode.rs:84-243` |
| **W1** | Flow: Wire | Multi-Pass & Drift | Framed `from_bytes` runs 3–5 per-row passes (`layout.residual_len` called 2–3×/row) and skips flat nibble scan on odd `SkeletonNibble16` | **M** | **L** | `block/wire.rs:885-935,2021-2244,2406-2529` |
| **W2** | Flow: Wire | Redundant Passes | Calling `compressed_bytes()` before `to_bytes()` runs `write_wire_body` and all 64-element `GroupStats` scans twice | **L** | **L** | `block/mod.rs:328-330`, `block/wire.rs:461-480,538-547,1516-1522` |

---

## 3. Detailed Findings

### Part A: Systemic / Cross-Cutting Findings

#### S1. Fresh-`Vec` Decodes Eagerly `malloc + memset(0)` Output Buffers (`2×` DRAM Write Bandwidth)
- **Category:** Memory / Allocation & Boundary Overhead
- **Evidence & Call Chain:**
  - `crates/frse/src/block/decode/mod.rs:221-224` (`decode_all_impl`: `output.resize(needed_bytes, 0)`), `mod.rs:251` (`row_offsets.resize(row_count + 1, 0)`), `mod.rs:447-450` (`decode_valid_row`).
  - `crates/frse/src/block/decode/columnar.rs:147-149` (`decode_framed_range_bytes`), `443-447` (`decode_whole_dictionary_range`), `829-832` (`decode_whole_dictionary_indices`), `911-914` (`decode_framed_indices`), `973-976` (`decode_framed_mask`), `1259-1262` (`decode_whole_dictionary_mask`).
  - Amplified by **every** `frse-arrow` decode entry point (`crates/frse-arrow/src/lib.rs:339-342, 374-377, 393-396, 420-423, 586-588, 944-946`), which passes a fresh `Vec::new()`.
- **Why It Matters:** In Rust `std`, `Vec::resize(n, 0)` on an empty `Vec::new()` calls `Global::allocate` followed by an eager userspace `memset(0)`—**not** `calloc` / `allocate_zeroed`. Every fresh-`Vec` decode of a 1–16 MiB block faults and writes every cache line twice (once to zero, once to decode), doubling DRAM write traffic. Growing a non-empty `Vec` via `resize` also `memcpy`s stale bytes during `realloc`.
- **Recommended Fix:** Introduce one crate-private helper `ensure_decode_buf<T: Copy + Default>(buf: &mut Vec<T>, needed: usize)` used at all 8 decode sites: when `buf.capacity() < needed`, drop the old allocation (`*buf = Vec::new()`) and replace with `vec![T::default(); needed]` (invokes `Global::allocate_zeroed` / OS demand-zero pages in 100% safe Rust).
- **Risks / Behavioral Drift:** Zero `unsafe` needed. Dropping the old allocation before allocating the new one prevents a temporary 2× peak RAM spike when growing an existing large buffer.

#### S2. Streaming Batch Engine (`for_each_row_batched` / `try_filter_framed_batched`) Multi-Pass Overhead & 28 Per-Hit `set_bit` Filter Loops
- **Category:** Redundant Passes & Boundary Overhead
- **Evidence & Call Chain:**
  - `crates/frse/src/block/query/mod.rs:41-88` (`for_each_row_batched`) → `block/decode/columnar.rs:52-161` (`decode_range_impl`, `decode_framed_range_bytes`) → `block/decode/framed.rs:46-78, 1377-1398`.
  - `crates/frse/src/block/query/filter/mod.rs:241-269` (`try_filter_framed_batched`), called by 8+ flows (`hash_all_with_impl`, `compute_zone_map_framed`, `filter_predicate_framed`, `filter_in_decoded`, `filter_contains_prefix_rows`, ASCII-CI fallbacks).
  - 28 hot filter loops call `active_rows.for_each` + `set_bit(output_bitmap, row_index)` instead of `ActiveRows::filter_into`: `filter/eq.rs:810,816,913,944,1000`, `filter/prefix_suffix.rs:273,355,457,494,575,619,712,806,891,943,980,1076`, `filter/compare.rs:617,803`, `filter/contains.rs:372,479,539,678`, `filter/ascii_ci.rs:538,735,805`, `filter/mod.rs:212,289`.
- **Why It Matters:**
  1. Every 64 KiB batch in `for_each_row_batched` copies & rebases `row_out_offsets` into TLS `batch_offsets` (up to 8 KiB/batch) despite already holding `row_out_offsets: &[u32]`.
  2. `decode_framed_range_bytes` truncates the `+64B` padding on every batch (`columnar.rs:158`), causing `output.resize(needed, 0)` to re-zero the tail delta on virtually every subsequent batch.
  3. `PrefixDecodeScratch` TLS take/set and `dispatch!(Level::new(), ...)` repeat on every 64 KiB batch.
  4. All 28 `for_each` + `set_bit` loops perform up to 64 bounds-checked memory RMWs per `u64` word instead of 1 register-accumulated store via `ActiveRows::filter_into`.
- **Recommended Fix:**
  - Have `for_each_row_batched` call `decode_framed` directly into a persistent `>= STREAM_BATCH_BYTES + DECODE_BUFFER_PADDING` buffer (no `truncate`, no `batch_offsets`), hoisting `with_prefix_decode_scratch` once around the batch loop.
  - Accumulate 64-row words in `try_filter_framed_batched` and migrate the 28 `for_each` + `set_bit` loops to `ActiveRows::filter_into` (skipping `*slot = 0` when `active == 0` on pre-zeroed `output_bitmap`).
- **Risks / Behavioral Drift:** Handle single rows larger than `STREAM_BATCH_BYTES` by growing `decoded_buffer`. Keep `patch_filter_exceptions` after `filter_into` on PFOR Radix filters (returns `false` on `payload_start == payload_end`, leaving exception bits `0` for patching).

#### S3. Throwaway 42–280 KiB `SymbolEncoder`/`PhraseIndex` Allocations & Silent ~900 KiB TLS `SYM_SCRATCH` Bypass
- **Category:** Boundary Overhead & Wasteful Data Flow
- **Evidence & Call Chain:**
  - **Encode throwaway `SymbolEncoder`:** `block/encode/residual.rs:112`, `block/encode/anchor.rs:894,1103` → `SymbolTable::train_impl` (`codecs/symbol/train.rs:216-292`) → `build_final_table` (`train.rs:2149`) → `SymbolEncoder::from_symbol_table` (`codecs/symbol/encode.rs:42-84`) → `PhraseIndex::with_buckets` (`codecs/symbol/index.rs:41-58`). Used once and dropped (never stored on `FrseBlock`).
  - **Wire re-serialize throwaway `SymbolEncoder`:** `block/wire.rs:1441-1453` (`write_symbol_encoded_bytes`) constructs a fresh `SymbolEncoder::from_symbol_table` + staging `Vec<u8>` whenever serializing a deserialized block with compressed anchors (also hit on every `from_bytes` in debug/test builds via `debug_assert_eq!(block.compute_wire_len(), bytes.len() as u64)` at `wire.rs:774`).
  - **`CodecScratch` bypass into TLS:** `block/encode/anchor.rs:932,1087,1106` and `block/encode/select.rs:1153` call `encoder.encode(...)` / `count_slice_tokens(&flat, None)` without passing `scratch`, which calls `with_symbol_scratch(None, ...)` (`train.rs:584-594`) and lazily allocates a ~900 KiB `SymbolTrainScratch` in thread-local `SYM_SCRATCH`. `anchor.rs:930` also runs a redundant full `covers_all_bytes(anchor_data)` scan even when the table was just trained on `(residuals, &anchors)`.
- **Why It Matters:** Every unseeded `Symbol` block allocates and zeroes 42 KiB (`U8`), 144 KiB (`<=1024 U12`), or 280 KiB (`>1024 U12`) for a single-use `PhraseIndex` even though `SymbolTrainScratch` already owns a reusable `PhraseIndex` + `Short2Map`. Bypassing `CodecScratch` violates the zero-TLS contract (`block/mod.rs:539-543`) for every worker thread encoding `WholeDictionary` or `PrefixFrame` blocks.
- **Recommended Fix:**
  - Keep `SymbolEncoder::from_symbol_table` for long-lived `SeedDictionary` (and optional `OnceLock<SymbolEncoder>` on `SymbolTable` if re-serializing deserialized blocks is hot); for ephemeral per-block encode, populate `scratch.index` / `scratch.index_scratch.short2` in place and encode directly against `scratch`.
  - Thread `scratch: Option<&mut SymbolScratchSlot>` into `encode_prefix_frame_payload_anchors`, `compress_anchors_standalone`, and `encode_anchor_sample_with_choice`, and skip redundant `covers_all_bytes(anchor_data)` when coverage is guaranteed by training/seed verification.
- **Risks / Behavioral Drift:** `PhraseIndex::with_buckets` uses 4096 buckets for `>1024` symbols vs 2048 in `SymbolTrainScratch::new`; overflow is lossless (bit-exact output), though probe depth on >2048-symbol tables should be benchmarked (or size `scratch.index` to 4096 once). Preserve `TrainShort2Guard` sparse cleanup on unwind.

#### S4. `frse-arrow` Boundary Amplification: Per-Row Virtual Dispatch, Missing `O(|dict|)` UTF-8 Fast Path, & Redundant `O(N)` Re-Validation
- **Category:** Boundary & Abstraction Overhead / Redundant Passes
- **Evidence & Call Chain:**
  - **Per-row `&mut dyn FnMut`:** `whole_dictionary_views` (`crates/frse-arrow/src/lib.rs:707-751`) takes `for_each_id: impl FnOnce(&mut dyn FnMut(u32) -> Result<(), FrseArrowError>)`. Inside `for_each_dictionary_id_in_range` (`679-703`) and `whole_dictionary_take_views` (`767-778`), every row executes an indirect vtable call + `Result` branch even on the infallible non-compacted path (`744-747`); constant runs are expanded into `[0u32; 1024]` and gathered element-by-element; compacted mode uses an unreserved `HashMap<u32, u128>`.
  - **Missing `O(|dict|)` UTF-8 fast path on `range`/`take`:** `decode_to_byte_array` (`lib.rs:937-943`) validates `export.dictionary_data()` once, but `range_to_string_array` (`338-357`) and `take_to_string_array` (`392-411`) call `StringArray::try_new` on expanded output (`O(selected_bytes)` UTF-8 + `is_char_boundary` scans).
  - **Redundant `O(N)` Arrow re-validation & double allocations:** `to_dictionary_array` (`318-336`) zeroes `vec![0u32; row_count]`, unpacks IDs, then `DictionaryArray::try_new` re-validates every key `< values.len()` (already guaranteed by `MiniBlockIds`). `u32_offsets_to_i32_*` / `u32_offsets_to_i64` (`990, 1017, 1030`) run `O(N)` monotonicity scans in `OffsetBuffer::new`; `Large*` arrays allocate both `Vec<u32>` and `Vec<i64>`. `arrow_nulls` (`835-847`) re-popcounts `NullBuffer` even when `block.null_count()` is `O(1)`. `encode_arrow_with_options` (`171-183, 804-821`) slices/copies Arrow `NullBuffer` into a `Buffer`, which `FlatRows::new` → `normalize_validity` re-popcounts and copies into another `Vec<u8>`.
  - **Throwaway flat decode on all-inline `StringViewArray`:** `build_block_views` (`580-596, 782-800`) materializes full `data: Vec<u8>` + `byte_offsets: Vec<u32>` and drops `data` whenever all strings are `<= 12B`.
- **Recommended Fix:**
  - Replace `&mut dyn FnMut` in `whole_dictionary_views` with static dispatch (chunk-level `raw_views.extend(...)` on the non-compacted path; pre-sized `HashMap` or direct `Vec<Option<u128>>` on compacted).
  - Validate unique selected dictionary entries once in `range_to_string_array` / `take_to_string_array` when output exceeds dictionary size.
  - Extend `frse-arrow`'s existing audited constructor boundary (`lib.rs:545, 904`) to `OffsetBuffer::new_unchecked`, `NullBuffer::new_unchecked` (using `block.null_count()`), and `DictionaryArray::new_unchecked` (after sign-off per `AGENTS.md`).
  - Add `EncodeInput::with_validity_at(bytes, bit_offset)` so `normalize_validity` shifts unaligned Arrow `NullBuffer` slices directly into its owned `Vec<u8>` in one pass.
- **Risks / Behavioral Drift:** For `range`/`take` on a `WholeDictionary` with an unreferenced non-UTF-8 entry, validating the *entire* dictionary would reject a valid selection—only validate referenced entries (or whole dictionary when `selected_len == row_count`). Reconcile `docs/ARCHITECTURE.md:7,141` ("zero-`unsafe`") with `frse-arrow`'s two existing `#[allow(unsafe_code)]` helpers before adding more.

#### S5. Per-Row `U12` Tier Dispatch & Monomorphization Explosion in `dispatch_residual_decoder!`, Plus Per-Row SIMD Dispatch in Point/Unbatched Paths
- **Category:** Boundary & Abstraction Overhead
- **Evidence & Call Chain:**
  - `crates/frse/src/block/decode/framed.rs:998-1085` (`dispatch_residual_decoder!`, invoked by `decode_framed_indices_bytes` at `columnar.rs:1040-1084` and `decode_prefix_general` at `framed.rs:1749-1775`): in the `U12` arm (`1047-1072`), every row checks `target.len() >= residual_len + 16` and calls `#[inline(always)]` `decode_u12_tokens_simd` / `finish_u12_quarter` (`codecs/symbol/decode.rs:364-377, 570-589`), inlining 14 monomorphized copies (7 table-capacity tiers × 2 `EXACT` modes) across 5 `PrefixCursor` types × SIMD levels—even though `decode_framed_indices_bytes` always guarantees `+64B` slack. Similarly, `decode_prefix_symbol_batched` (`framed.rs:1522-1546, 1678-1696`) re-dispatches `width()` + `dispatch_u12_tier!` on every ~8 KiB batch.
  - `block/radix_residual.rs:238-338` (`RadixResidual::decode_single_row`): executes `dispatch!(Level::new(), ...)` + loads up to 8 SIMD registers per row. On exact-slice `Nibble16` (`17..=31` B), `decode_nibble16_simd` (`codecs/radix/decode.rs:326-387`) fails all 5 SIMD guards, spills `self.lut` to `[u8; 16]` on the stack, and runs scalar.
  - `block/query/filter/ascii_ci.rs:87-95` (`filter_eq_ignore_ascii_case_impl`) and `block/query/filter/eq.rs:669` (`filter_in_prefix_dictionary`) invoke `with_decoded_valid_row` inside tight loops, hitting `decode_single_row` per row on Radix blocks.
- **Why It Matters:** Per-row 7-way branch + massive I-cache bloat in gather/mask decodes; per-row SIMD dispatch + register reloads + wasted stack spill on Radix point lookups and unbatched filters.
- **Recommended Fix:**
  - Hoist `dispatch_u12_tier!` into `dispatch_residual_decoder!` (and outside `decode_prefix_symbol_batched`), parameterizing `dispatch_residual_decoder!` with `const PADDED: bool` so gather paths compile only `EXACT = false` with zero per-row slack check.
  - Route `Nibble16` with `target.len() < 32 && residual_len > 16` in `decode_single_row` directly to `decode_packed_row_scalar`, and pass `&alphabet.digit_bytes` to `decode_nibble16_simd` so scalar tails avoid spilling SIMD registers.
  - Route dense fallbacks in `filter_eq_ignore_ascii_case_impl` and `filter_in_prefix_dictionary` through `try_filter_framed_batched` (and add `Stride8Prefix` support to ASCII-CI `eq`).
- **Risks / Behavioral Drift:** `decode_prefix_general` (used for `< 32`-row exact-sized `all_into`) must pass `PADDED = false`. Preserve exact-slice bounds in `row_into` and PFOR exception inline-copy semantics.

#### S6. Duplicated & Two-Way-Drifted `PrefixFrame` / `ASCII-CI` Filter Engines and Per-Row `ResidualData` / `O(log E)` Exception Dispatch
- **Category:** Dual Implementations & Divergent Paths / Boundary Overhead
- **Evidence & Call Chain:**
  - **Exact vs ASCII-CI duplication (~450–500 LOC) with two-way drift:**
    - `filter_eq_stride8` (`filter/eq.rs:298-354`) has **no** ASCII-CI counterpart (`ascii_ci.rs:32-97` decodes every length-matching row).
    - `filter_starts_with_prefix_dictionary` (`prefix_suffix.rs:198-256`) lacks `ascii_ci.rs:586-590`'s `!any_possible` early exit.
    - `filter_ends_with_ignore_ascii_case_prefix_symbol` (`ascii_ci.rs:521-569`) lacks `prefix_suffix.rs:470-523`'s `all_verdicts_rejected` short-circuit, `scan_symbol_verdicts`, and zero-decode boundary check.
    - 6 near-identical `Direct + Symbol` verdict wrappers (`eq.rs:931`, `prefix_suffix.rs:734,763`, `ascii_ci.rs:239,752,791`).
  - **Duplicated `PrefixDictionary` (6×) & `Stride8Prefix` (4×) scan loops:** `compare.rs:558-594` and `prefix_suffix.rs:198-256` omit `!any_possible`; none check `all_accept`; `eq`/`compare` miss `starts_with`'s branch-free 64-row word accumulation.
  - **Per-row `ResidualData` dispatch & `O(log E)` binary search:** Prefix-framed filters (`eq.rs:341,401`, `compare.rs:368,541,584`, `prefix_suffix.rs:181,243,456`, `ascii_ci.rs:471,624`) call `scalar.rs`'s `residual_*` inside row loops, re-matching `ResidualData` -> `RadixResidual` per row, decoding `SkeletonResidual` scalarly into `[0u8; 64]` per row (`radix_residual.rs:476-525`), and calling `RadixExceptions::get` (`binary_search`, `codecs/radix/mod.rs:462-467`) on every exception *and* every empty residual during strictly sequential `0..N` scans. Also `RadixResidual::{row_eq, row_starts_with, row_matches_suffix}` return a dead `Option<bool>` that is always `Some(...)`.
- **Why It Matters:** Every optimization lands in only a subset of predicates while others silently regress; sequential scans pay `O(log E)` per empty/exception row and scalar skeleton decodes.
- **Recommended Fix:**
  - Parameterize shared `eq`, `starts_with`, and `ends_with` prefix/symbol filters over `const IGNORE_ASCII_CASE: bool` (matching `codecs/symbol/query.rs:1478-1639`).
  - Extract `scan_stride8_groups` and `scan_prefix_dictionary_verdicts` (with `all_reject`/`all_accept` early exits and branch-free 64-row accumulation) in `filter/mod.rs`.
  - Hoist `match residuals` above the row loop in prefix-framed filters, use a monotonic `ExceptionCursor<'a>` (or deferred `patch_filter_exceptions`) instead of `binary_search`, and remove the dead `Option` wrapper on `RadixResidual`.
- **Risks / Behavioral Drift:** Gate lexicographic zone-map pruning, sorted `WholeDictionary` binary search, and single-packed-needle `Direct + Radix` equality strictly on `!IGNORE_ASCII_CASE`. Re-benchmark `PrefixDictionary` `lt` (`compare.rs:848-850` notes `u8` vs `Verdict` enum affected codegen by 5–7%).

#### S7. `FrseBlockRef` Parallel Wire Parser, Byte-0 Re-Parse on `as_block()`, and Struct / `CodecError` ABI Bloat
- **Category:** Dual Implementations / Redundant Passes / Memory Layout
- **Evidence & Call Chain:**
  - `crates/frse/src/block/block_ref.rs:100-225, 628-796` duplicates `block/wire.rs:695-776, 837-848, 1033-1055, 1961-1996` (already drifted: `block_ref.rs:686,694` hardcode `8` and `256` instead of `STRIDE8_ROWS` and `PREFIX_DICTIONARY_PREFIXES_MAX + 1`, with divergent error strings).
  - `materialize_block` (`block_ref.rs:569-586`) discards `ParsedHeader`, section offsets, and `DirectSkeleton`'s boxed `Alphabet16` + `SkeletonTemplate` scatter tables, re-parsing from byte 0 via `ParsedHeader::parse(self.bytes)?.assume_trusted()` → `FrseBlock::from_verified_header`.
  - `CodecError::SeedMismatch { expected: u128, actual: u128 }` (`errors.rs:13-92`) inflates `size_of::<CodecError>()` to **48B**, pushing `WireReader` `Result<T, CodecError>` (`util/wire.rs:164-266`) out of registers.
  - `FrseBlockRef` (`block_ref.rs:73-87`) embeds `OnceLock<Result<FrseBlock, CodecError>>` inline plus `BorrowedPackedU32`'s 72B `OnceLock<Result<Vec<u32>, CodecError>>` (`util/wire.rs:1246-1250`, only ever touched when `anchor_count > 65_536` at `block_ref.rs:336`), bloating cold-page handles to ~450–500B.
- **Why It Matters:** Every page surviving pruning pays double header/radix/anchor parsing (and double SIMD scatter-table construction on `DirectSkeleton`), wire changes must be kept in sync across two parsers, and stack/register traffic is inflated across wire deserialization.
- **Recommended Fix:**
  - Share a single `ParsedWirePrefix<'a>` + `wire::check_anchor_count` + `RadixWireHeader::skip_wire` between `FrseBlockRef` and `FrseBlock::from_verified_header`, letting `materialize_block` resume from recorded offsets and reuse parsed radix headers.
  - Remove `group_offsets: OnceLock<...>` from `BorrowedPackedU32` (making it a 24B `Copy` view; build a local `Vec<u32>` in the rare `> 65_536` anchor fallback), box `FrseBlock` inside `FrseBlockRef::owned: OnceLock<Result<Box<FrseBlock>, CodecError>>`, and use a compact internal `WireError` inside `util/wire.rs` converted to `CodecError` at `from_bytes` boundaries.
- **Risks / Behavioral Drift:** `materialize_block` must still execute full untrusted per-row validation (`validate_borrowed_validity`, anchor sorting/LCP checks, residual validation) so `as_block()` preserves `FrseBlock` invariants even on corrupt `from_bytes_trusted` buffers.

#### S8. `WholeDictionary` / `MiniBlockIds`: 4-Pass Encode, 3–4-Pass Wire Deserialize, & 4 Divergent Decode Copy Kernels
- **Category:** Redundant Passes & Dual Implementations
- **Evidence & Call Chain:**
  - **Encode (4 extra passes over `ids`):** `block/encode/anchor.rs:299-340` → `codecs/mini_block.rs:95-100` (max-check `assert!`), `173-218` (`encode_plan_groups`), `114-140` (packing, byte-at-a-time `pack_ids_into` at `969-993`), and `anchor.rs:510-566` (`encode_whole_dictionary_group_offsets`).
  - **Wire Deserialize (3–4 passes + duplicate decoder):** `MiniBlockIds::read_wire_with` (`mini_block.rs:572-612`) walks group tags in `parse_sparse_wire_kind_counts` (`1458-1478`), `precheck_sparse_meta` (`1345-1417`), `read_wire_group_tables` (`627-701`, re-decoding `SparseEntry`), and `validate_and_visit_groups` (`790-851`). `MiniBlockIds::sum_wire_lengths` (`706-785`, used by `FrseBlockRef`) duplicates this unpacking/validation logic. `unpack_group` (`357-369`) drops to byte-at-a-time for `17..=32`-bit IDs, and `unpack_sparse_group` (`388-408`) zeroes a second 256B `exception_buffer`.
  - **Decode (4 divergent copy kernels):** `decode_whole_dictionary_simd` (`whole_dictionary.rs:415-476`: 4-quarter ILP + hoisted SIMD width + `Constant` doubling, though `251-275` drops *all 4 quarters* to sequential whenever *any* quarter hits a `Constant`/empty-base `Sparse` group) vs `decode_whole_dictionary_group_slice` (`columnar.rs:561-609`: single-stream `copy_padded_slice`, double-unpacks partial edge groups from Pass 1 at `613-650`, and loops over interior groups instead of O(1) `group_out_offsets` subtraction) vs `copy_whole_dictionary_resolved_ids` (`columnar.rs:764-863`: per-row `ids.get()`, no run-coalescing) vs `whole_dictionary_mask_copy` (`columnar.rs:1234-1419`: expands `Constant` groups into `Vec<u32>` only to re-detect runs).
- **Why It Matters:** `WholeDictionary` is the flagship low-cardinality path; multi-pass `ids` scans hurt cache bandwidth on encode/deserialize, and `range`/`indices`/`mask` decodes forfeit 4-quarter ILP, hoisted SIMD copy widths, and group caching.
- **Recommended Fix:**
  - **Encode:** Fold the `id < id_count` check into `encode_plan_groups`, fuse `group_out_offsets` into `MiniBlockIds::encode`, and flush `pack_ids_into` through a `[u8; 256]` stack buffer.
  - **Deserialize:** Fuse `read_wire_group_tables` + `validate_and_visit_groups` (after `parse_and_precheck_wire` ensures `O(wire_bytes)` safety), share group-unpacking with `sum_wire_lengths`, extend `unpack_word_lanes` to `<2>`/`<1>` for `17..=32`-bit IDs, and scatter `unpack_sparse_group` in-place MSB-to-LSB.
  - **Decode:** Unify `copy_whole_dictionary_resolved_ids` and `whole_dictionary_mask_copy` into one hoisted-SIMD 4-quarter copy kernel (draining `Constant`/empty-base `Sparse` quarters independently in `whole_dictionary.rs:251-275`), cache the ≤2 edge partial groups + use O(1) `group_out_offsets` in `decode_whole_dictionary_range`, and cache the active mini-block group in `decode_whole_dictionary_indices`.
- **Risks / Behavioral Drift:** Preserve `O(wire_bytes)` pre-allocation validation before allocating `GroupTablesBuilder`/`packed_data`, transactional `row_offsets` on `RowError::IdOutOfBounds`, and in-place MSB-to-LSB scatter gap filling on partial final groups.

#### S9. `PackedU32` / `PackedU16` Wire Codec Runs 5 Passes per 64-Element Group & Unpacks 1 Element per 8B Load
- **Category:** Redundant Passes & Repeated Work
- **Evidence & Call Chain:**
  - `crates/frse/src/util/wire.rs:394-415` (`GroupStats::of`), `565-578` (`PackedLens::group`), `675-797` (`write_packed_deltas`, `write_packed_group`), `1077-1107` (`unpack_deltas_bit_packed`), `1139-1214` (`unpack_group_checked`), `1448-1500` (`read_packed_u32_lens`).
  - Called for every `row_out_offsets`, `token_offsets`, `prefix_lens`, `anchors.byte_offsets`, `lcp_lens`, and `RadixExceptions` array in `block/wire.rs`.
- **Why It Matters:** On deserialize, every 64-element group runs 5 loops (bit-unpack with a branch + 8B unaligned load *per individual element* → add `value_min` → sum `u64` for overflow → prefix-sum → `extend_from_slice`). On serialize, every group runs 5 passes (`diff` → min/max → count exceptions → subtract `value_min` into `dense_deltas[64]` → pack into `buffer[256]`).
- **Recommended Fix:**
  - Fuse add-min + overflow-check + prefix-sum into one `running: u64` loop per group in `read_packed_u32_lens`.
  - Unroll `unpack_deltas_bit_packed` to extract 4 elements per 64-bit load for `bit_width <= 12` (matching `MiniBlockIds::unpack_word_lanes::<4>`) and 2 for `13..=28`, hoisting the tail check.
  - Fold `value - value_min` directly into `write_packed_deltas` (eliminating `dense_deltas[64]`) and skip the exception-count scan when `bit_width == 0`.
- **Risks / Behavioral Drift:** Preserve all canonical wire checks (zero trailing padding bits, top-bit check, strict `u32`/`u16` overflow checks) and `CountingSink` byte-exact parity.

---

### Part B: Flow-Specific Findings

#### Encode Flow

##### E1. Up to 5 Full-Block Byte Scans on Deferred `Radix64` vs `Symbol` Residuals
- **Category:** Redundant Passes & Repeated Work
- **Evidence & Call Chain:** `block/encode/residual.rs:94-122` (`encode_direct`) & `block/encode/anchor.rs:882-903` (`encode_prefix_frame_payload`): (1) `select_symbol_table` → `scan_present_bytes` (`codecs/symbol/train.rs:1030-1069`) scans 100% of bytes and discards `ByteScan`; (2) `encode_rows_uniform` (`residual.rs:538-540`) scans 100%; (3) `refine_radix64_alphabet` (`residual.rs:570`, `codecs/radix/encode.rs:937-968`) re-scans 100% whenever `sample.distinct_bytes < 64`; (4) `radix64_beats_ceiling` (`residual.rs:582`) scans + bit-packs 100% into `CountingPforSink`; (5) `encode_radix64_with_alphabet` (`residual.rs:584`) scans + packs 100% again.
- **Why It Matters:** 3× redundant full-block scans on every Base58/Base62/ULID/alphanumeric `Radix64` candidate where `Symbol` fails to beat `6/8`.
- **Recommended Fix:** Return `Option<ByteScan>` (tracking `residuals_present` separately from `extra` anchors) from `select_symbol_table`. When `mask_popcount(residuals_present) <= 64`, build `Alphabet64::from_mask` in `O(1)` (eliminates Scan 3) and compute the zero-exception `Radix64` wire length directly from row lengths without touching payload bytes (eliminates Scan 4).
- **Risks / Behavioral Drift:** Preserve exact PFOR budget and `< ceiling` tie-breaking when `popcount > 64`.

##### E2. Discarded `RowSource` Stats, Redundant `Radix4` Full-Block Scans, & Duplicated Count/Encode Radix Drivers
- **Category:** Redundant Passes & Dual Implementations
- **Evidence & Call Chain:**
  - `util/input.rs:186-202` (`SliceRows::new`) and `252-296` (`FlatRows::new`) scan all `N` rows/offsets to compute `total_bytes`, discard it, and `encode_direct` (`block/encode/residual.rs:93`) re-scans all `N` rows via `collect_row_offsets` (`block/encode/mod.rs:222-233`) calling checked `FlatRows::row_opt` per row.
  - Clean `< 16`-byte `Nibble16` / `SkeletonNibble16` (`codecs/radix/encode.rs:785-838, 984-1029, 1126-1136`) scans 100% of rows in discovery and 100% again in `encode_with_pfor_exceptions`; `distinct_bytes == 16` triggers a dedicated `O(N)` `resolve_nibble16_nonempty_count` pass (`residual.rs:235-248`).
  - `try_encode_radix4`/`count_radix4_wire` (`residual.rs:253-386`) and `try_encode_radix64`/`count_radix64_wire` (`411-466`) duplicate all policy/gating logic; `CountingPforSink` (`codecs/radix/encode.rs:143-176`) executes full bit-shifting/packing only to discard every byte.
- **Why It Matters:** 2× full-block scans on the fastest symbol-free `Direct + Radix` path plus MDL-vs-encode drift risk.
- **Recommended Fix:** Store `total_raw_bytes` + `nonempty_count` on `SliceRows`/`FlatRows`; add `RowSource::collect_row_offsets` with a direct offset-rebase fast path on non-null `FlatRows`; unify `try_encode_*` / `count_*` over `PforSink` with `const IS_COUNTING: bool` (skipping bit-packing when counting); use a non-PFOR encoder when `all_fit == true`.
- **Risks / Behavioral Drift:** On nullable `FlatRows`, `collect_row_offsets` must still collapse `NULL` spans to `0`; keep `radix64_beats_ceiling` bit-exact with `encode_with_pfor_exceptions`.

##### E3. Redundant `PhraseIndex` Rebuilds, `next_*` Repacking, Repeated Round 0 in `symbol/train.rs`, & Copy-Pasted Matcher in `index.rs`/`encode.rs`
- **Category:** Redundant Passes & Copy-Pasted Logic
- **Evidence & Call Chain:**
  - `probe_wire_sizes` (`codecs/symbol/train.rs:157-214`) and `train_impl` (`216-292`) duplicate ~45 lines of setup; `select_winning_candidate_in_scratch` (`460-490`) duplicates `train_u12_or_u8` (`410-440`).
  - In `probe_wire_sizes`, `measure_wide_candidate` (`1928-1947`) packs `next_*` and calls `rebuild_sparse`, then `select_winning_candidate_in_scratch` (`475-485`) repacks the exact same `next_*`, and `measure_probe_targets` (`510-512`) calls `rebuild_sparse` again. When `allow_u12` is true, Stage 1 (`887`) and Stage 2 (`418, 469`) both run Round 0 pair counting (`accumulate_sample_pair_counts_round0`, `1488-1529`) twice on identical inputs.
  - `SymbolEncoder::match_fast8`/`match_tail` (`codecs/symbol/encode.rs:401-447`) copy-pastes `PhraseIndex::match_fast8_lut`/`match_tail_lut` (`codecs/symbol/index.rs:298-355`) solely because `index.rs:302` takes `&[u8]` instead of `&(impl PhraseTail + ?Sized)`.
- **Why It Matters:** `probe_wire_sizes` runs up to 4× per block during MDL selection; duplicate Round 0 + double `rebuild_sparse` inflate training time and risk trainer/encoder divergence.
- **Recommended Fix:** Unify `train_impl` and `probe_wire_sizes` behind one driver that tracks live `scratch.index` state and reuses Round 0's sorted gain heap (slicing `u8_round0_cap` for Stage 1); generalize `PhraseIndex::match_fast8_lut` over `PhraseTail` and delegate `SymbolEncoder` to it.
- **Risks / Behavioral Drift:** Verify Round 0 tie-break determinism when slicing a wider Round 0 heap.

##### E4. Unpruned Eager MDL Tournament Evaluations & Seed-Miss Double Scans in `select.rs`
- **Category:** Wasteful Data Flow & Scheduling
- **Evidence & Call Chain:** `block/encode/select.rs:348-414` (`select_anchor_mode_tournament`) computes `prefix_ceiling = (direct_wire * 95) / 100`, then calls `estimate_stride8_wire` (`1338-1392`) and `estimate_prefix_dictionary_wire` (`1394-1439`) without checking whether fixed framing metadata alone already exceeds `prefix_ceiling.min(best_framed_wire)` before launching full `SymbolTable::probe_wire_sizes`. On seed miss in `estimate_framed_residuals_wire_symbol_stage` (`855-908`), `covers_all_source` + `covers_all_bytes` scans the sample, discards the result, and `probe_wire_sizes` immediately re-scans via `scan_present_bytes`.
- **Why It Matters:** Runs 1–2 wasted full `Symbol` training probes (`U8` + `U12`) on structured/radix columns with coincidental prefixes whose framing metadata alone exceeds the ceiling.
- **Recommended Fix:** Pass `wire_ceiling` into both estimators and short-circuit before `estimate_framed_residuals_wire` (and before `estimate_anchor_payload_wire`) when lower bounds exceed `wire_ceiling`; forward `ByteScan` on seed miss.
- **Risks / Behavioral Drift:** Preserve exact tie-breaking (`stride8_wire <= prefix_ceiling && stride8_wire < best_framed_wire`).

---

#### Decode Flow

##### D1. `decode_mask_impl` Double-Scans `selection_mask`, Materializes `Vec<u32>`, & Loses Bulk/Contiguous Fast Paths Below 100% Selectivity
- **Category:** Wasteful Data Flow & Redundant Passes
- **Evidence & Call Chain:** `block/decode/columnar.rs:282-355` (`decode_mask_impl`) scans `selection_mask` in `count_selected_rows` (`294, 710-718`), scans it again in `decode_framed_mask` (`948-962`) or `whole_dictionary_mask_offsets` (`1291-1336`), materializes `selected_ids: Vec<u32>` (4 B/row) for `Framed`, and routes everything `< 100%` selectivity through per-row gather `decode_framed_indices_bytes` (with `O(log E)` `RadixExceptions::get` binary searches on sorted IDs).
- **Why It Matters:** Common OLAP high-selectivity or contiguous range masks (50%–99% selectivity) drop out of `Direct + Raw` bulk memcpy, `Direct + Symbol` continuous 4-quarter decode, `Prefix + Symbol` L1-batched decode, and `WholeDictionary` 4-quarter SIMD decode.
- **Recommended Fix:** Track `(first_set_row, last_set_row)` during `count_selected_rows` so any contiguous mask (`selected_rows == last - first + 1`) routes directly to `decode_range_impl`; coalesce contiguous bit runs on `Direct + Raw`, bulk-decode `u64::MAX` words on `WholeDictionary`, and use a monotonic exception cursor on sorted mask IDs.
- **Risks / Behavioral Drift:** Mask trailing bits past `row_count` with `word_tail_mask` and preserve 0-based `row_offsets` / empty-mask output.

##### D2. `decode_symbol_tokens` Falls Off SIMD Cliff to Scalar `finish_*_safe`, & Dead Duplicate `is_identity` Plumbing in `decode_indices_impl`
- **Category:** Dual Implementations & Dead Redundant Work
- **Evidence & Call Chain:**
  - `block/decode/framed.rs:1811-1842` (`decode_symbol_tokens`, called by `< 16`-row `Direct + Symbol` and oversized `> 8 KB` `Prefix + Symbol` rows) calls byte-by-byte `finish_u8_safe` / `finish_u12_safe` (`codecs/symbol/decode.rs:591-613`) whenever `target.len() < residual_len + 16`, whereas `dispatch_residual_decoder!` (`framed.rs:1038-1068`) uses SIMD `finish_u8_quarter` / `finish_u12_quarter`.
  - `block/decode/columnar.rs:209-221` (`decode_indices_impl`) already checks for `0..row_count` identity and returns via `decode_all_impl`, making the per-element `is_identity` tracking in `decode_whole_dictionary_indices` (`799-820`), `decode_framed_indices` (`884-903`), `with_transactional_offsets` (`738-759`), and the `if decode_*_indices(...)` branches (`234-266`) completely unreachable.
- **Why It Matters:** Exact-sized `all_into` buffers decode oversized `Prefix + Symbol` rows 100% scalar; `decode_indices` carries dead per-element work and `bool` plumbing across 4 functions.
- **Recommended Fix:** Replace `finish_*_safe` with `finish_*_quarter` and delete `finish_u8_safe` / `finish_u12_safe`; remove the dead `is_identity` tracking and `bool` return from `with_transactional_offsets` and `decode_*_indices`.
- **Risks / Behavioral Drift:** `finish_*_quarter` already guards exact-sized slices (`first_chunk_mut::<128>()` / `position + 16 <= target.len()`). Preserve transactional `row_offsets` on error.

##### D3. `Prefix + Symbol` (`decode_prefix_symbol_batched`) Multi-Pass Metadata Rescan, Sequential Pass-2 Stitching, & Divergent 4-Quarter Tail Handoff
- **Category:** Redundant Passes & ILP Loss
- **Evidence & Call Chain:** `block/decode/framed.rs:1163-1726`: (1) `next_prefix_batch_end` (`1238-1282`) scans `row_out_offsets` + prefix metadata for all 4 quarters, discarding lengths that `stitch_prefix_batch` (`1305-1342`) re-reads sequentially (`q0 -> q1 -> q2 -> q3`, no 4-way ILP); (2) hitting one oversized `> 8 KB` row (`1442-1462`) discards the other 3 quarters' lookahead and ignores `cursors[lane]`; (3) `decode_prefix_symbol_quarter_tail` (`1652-1726`) and `decode_prefix_rows_four_quarter_tail` (`1180-1232`) drop all 4 quarters to single-quarter / non-cursor fallback as soon as the *shortest* quarter finishes (diverging from `columnar.rs:1182-1196`, which drains each quarter's remaining safe rows with its hoisted `PrefixCursor`). Also `Quarter::safe_end` (`framed.rs:531`) duplicates `quarter_safe_end` (`columnar.rs:1090`), and `direct_symbol_quarter_splits` (`framed.rs:264`) duplicates `make_token_balanced_prefix_quarters` (`framed.rs:757`).
- **Why It Matters:** `Prefix + Symbol` is the primary URL/path/log encoding; skewed quarters lose 4-way ILP and hoisted `PrefixCursor` caching early.
- **Recommended Fix:** Recompute `next_prefix_batch_end` only for quarters that advanced; keep `cursors[lane]` active up to each quarter's own `safe_end` (matching `columnar.rs:1182-1196`); share `quarter_safe_end` and `token_balanced_splits`; hoist `dispatch_prefix_cursor!` outside `for q in 0..3` in `finish_quarter_tails` (`columnar.rs:1202-1229`).
- **Risks / Behavioral Drift:** Maintain `SCRATCH_LIMIT = PREFIX_SCRATCH_CAPACITY - 2 * DECODE_BUFFER_PADDING` and `assert_quarter_handoff`.

##### D4. General `SkeletonNibble16` (`> 48B` or `> 32` Variable Bytes) Stack Round-Trip & Unhoisted `use_fast_path`
- **Category:** Redundant Work / Boundary Overhead
- **Evidence & Call Chain:** `block/decode/framed.rs:164-205` (`dispatch_radix_decoder!`) → `codecs/radix/decode.rs:84-99, 148-243` (`SkeletonSimdRegisters::load`, `decode_row_simd`, `decode_simd`). Every row checks block-invariant `use_fast_path && compressed_padded.len() >= 16`; on the general path (`200-243`), every row zeroes `[0u8; 64]`, writes unpacked nibbles to stack, reloads `u8x32` (store-to-load stall), and reloads block-invariant shuffle tables from memory per chunk.
- **Why It Matters:** Inflates decode latency on 49–64B skeleton columns (long structured keys/tokens).
- **Recommended Fix:** Hoist `use_fast_path` in `dispatch_radix_decoder!` and unpack `<= 32` compressed bytes directly into two SIMD registers (`variable_low`, `variable_high`) with all 4 chunk shuffle masks preloaded outside the loop.
- **Risks / Behavioral Drift:** Add `const _: () = assert!(RESIDUAL_PADDING_BYTES >= 32)` and keep the exact-slice stack-scratch fallback when `target.len() < required_len`.

---

#### Query, Filter & Pruning Flow

##### Q1. Cold `BlockPruner` Calls Trigger Full-Block `O(N)` Decodes on Framed Blocks & `Direct + Symbol` Misses Joint Rejection
- **Category:** Redundant Passes & Wasteful Data Flow
- **Evidence & Call Chain:** `block/query/prune.rs:191-238` (`might_contain_impl`), `248-318` (`might_contain_range_impl`), `327-356` (`might_contain_prefix_impl`) → `54-59` (`zone_map_bounds`) → `136-176` (`compute_zone_map_framed`) → `for_each_row_batched`. `Direct + Symbol` (`275-311`) checks `lower` and `upper` verdicts independently rather than intersecting per symbol; `might_contain_prefix_impl` delegates to `might_contain_range_impl` without calling `build_prefix_verdicts`; `PrefixDictionary` has no `O(<=256)` anchor check before calling `zone_map_bounds()`.
- **Why It Matters:** In a standard `if block.prune().might_contain*(...) { block.filter()... }` pipeline, pruning a cold framed block decodes 100% of rows *before* the filter runs (often 5–20× slower than skipping `prune()`).
- **Recommended Fix:** (1) Check `build_prefix_verdicts` on `Direct + Symbol` in `might_contain_prefix_impl`; (2) intersect lower & upper verdicts per symbol in `might_contain_range_impl`; (3) add `O(<=256)` `PrefixDictionary` anchor pruning; (4) consult only `cached_zone_map_bounds()` in `might_contain*` (matching `WholeDictionary` at `prune.rs:195-206`), or narrow `compute_zone_map_framed` using anchor/first-token bounds.
- **Risks / Behavioral Drift:** Preserve zero-false-negative invariant (empty-row `zone_map_excludes(b"", b"", lower, upper)` guard and `Verdict::Undecided` handling). Check existing pruning tests before changing cold `zone_map_bounds()` population behavior.

##### Q2. Eager Per-Query Setup (NFA, Verdict Tables, Anchor Scans) Ignores Empty or Ultra-Sparse `selection_mask`s
- **Category:** Wasteful Data Flow & Scheduling
- **Evidence & Call Chain:** `block/query/filter/mod.rs:76-88` (`begin_filter`) never checks for an empty/sparse `selection_mask`. `broadcast_whole_dictionary_hits` (`whole_dictionary.rs:613-664`), `filter_contains_prefix` / `filter_contains_prefix_anchor_ends` (`contains.rs:169-222, 582-631`), and `Direct + Symbol` filters (`contains.rs:382`, `ascii_ci.rs:320`, `eq.rs:711,931`, `compare.rs:897`, `prefix_suffix.rs:734`) eagerly build 4,096-entry NFAs/verdict tables or scan all `D` / `N/8` anchors even when `selection_mask` has 0 or 1–16 active bits.
- **Why It Matters:** Conjunctive queries (`WHERE a = 'rare' AND b LIKE '%foo%'`) pay 10–100× overhead building tables for blocks with 0 or a handful of active rows.
- **Recommended Fix:** When `selection_mask.is_some()`, count active bits (`O(N/64)`) before heavy setup: return immediately on `0`, and bypass table/NFA/anchor precomputation in favor of direct per-row evaluation when `active_count <= 16 && active_count * 4 < table_size`.
- **Risks / Behavioral Drift:** Keep `ActiveRows::new` validation (`RowError::BufferTooSmall`) and `init_bitmap` before returning; add zero overhead to the unmasked fast path.

##### Q3. `filter_between_impl` Runs Two Full Passes for `Direct + Symbol`, `Direct + Radix`, and `Stride8Prefix`
- **Category:** Redundant Passes & Repeated Work
- **Evidence & Call Chain:** `block/query/filter/compare.rs:254-312` (`filter_between_impl`) → `316-387` (`filter_between_fused`, covers only `Direct + Raw` and `PrefixDictionary`) → fallback (`304-310`) allocates `lower_mask`, runs `filter_compare_inner(lower_query)`, scans `lower_mask`, then runs `filter_compare_inner(upper_query, Some(&lower_mask))`.
- **Why It Matters:** Doubles verdict-table builds, anchor LCP scans, SIMD register setup, and full-row decodes (especially on `Direct + SkeletonNibble16` when `lower[0] == upper[0]`, the common date/timestamp/UUID range case).
- **Recommended Fix:** Extend `filter_between_fused` to `Direct + Symbol` (combined per-symbol verdict + single `scan_symbol_verdicts`), `Stride8Prefix` (evaluate both `AnchorBoundOrder`s once per 8-row group), and `Direct + Radix` (single-pass byte-0 / single SIMD decode comparing both bounds + single exception patch).
- **Risks / Behavioral Drift:** Preserve `Included`/`Excluded` strictness, empty-row handling, and SQL `NULL` exclusion.

##### Q4. Per-Row Needle Re-Encoding in `nibble16_compressed_contains_covered` & `WholeDictionary` `IN` Cliff at `K = 65`
- **Category:** Redundant Work / Wasteful Scheduling
- **Evidence & Call Chain:**
  - `codecs/radix/query.rs:71-151` (`nibble16_compressed_contains_simd` → `nibble16_compressed_contains_covered`): whenever `compressed.len() < 16` (`decoded_len < 32` B) or `needle.len() < 3`, SIMD is skipped and **every row** allocates `[0u8; 64]` and maps every needle byte through `alphabet.inverse`. On short `SkeletonNibble16` (`contains.rs:443-511`), this runs as a scalar "prefilter" before SIMD decoding + Two-Way search.
  - `block/query/filter/eq.rs:864-894` + `whole_dictionary.rs:554-609`: gates `WholeDictionary` binary search on `needle_count <= 64` (fixed `[0u32; 64]` stack array); at `K = 65`, falls back to `O(D)` `HashSet` probing across all `D` anchors (similar `<= 64` cliff for `PrefixDictionary` at `eq.rs:620`).
- **Why It Matters:** `O(N * |needle|)` wasted needle re-encoding on short hex/timestamp/ID blocks; 5–30× latency cliff on `IN` lists with 65–500 values.
- **Recommended Fix:** Precompute `digits: [u8; 64]` once inside `NibbleNeedleSimd::prepare` and gate `SkeletonNibble16`'s `compressed_prefilter` on `packed_variable_len >= 16`. In `filter_in_whole_dictionary_binary_search`, record hits directly in `QueryScratch::anchor_flag` (free `O(1)` dedup) with a cost-based threshold `K * (ilog2(D) + 1) < D`.
- **Risks / Behavioral Drift:** Only populate `digits` when `possible == true` (no `NO_DIGIT` leaks); preserve `needle.len() > 64` fallback and exact `match_count` tracking on duplicate needles.

---

#### Wire Flow

##### W1. Multi-Pass Per-Row Validation & Radix Canonical-Validation Drift in `block/wire.rs`
- **Category:** Redundant Passes & Divergent Paths
- **Evidence & Call Chain:** `read_framed_body` (`block/wire.rs:885-935`) runs 3–5 separate `O(N)` passes (`read_packed_u32_lens` → `read_prefix_frame` → `accumulate_radix_offsets` calling `layout.residual_len(row)` 2–3×/row at `2149-2244` → `validate_radix_rows` at `2406-2529`). `build_validated_nibble16_residual` (`2415-2442`) still runs `validate_radix_rows` when all rows are even-length; `build_validated_residuals_skeleton` (`2511-2521`) skips the flat `raw_payload` nibble scan for odd `variable_len`; `build_validated_packed_residual<A: PackedAlphabet>` (`2452-2486`) hardcodes a Radix64-only `digits >= 64 && (residual_len & 3) == 0` check inside a generic function; `validate_borrowed_validity` (`427`) popcounts byte-by-byte instead of `u64` words.
- **Why It Matters:** Multiplies per-row work during `from_bytes` and leaves a latent generic footgun.
- **Recommended Fix:** Cache `res_len` + `any_odd_row` in `accumulate_radix_offsets` (skipping `validate_radix_rows` on even `Nibble16`), share `validate_nibble_digits` across `Nibble16` and odd/even `SkeletonNibble16`, de-generalize `build_validated_packed_residual` to `Alphabet64`, and share word-wise `count_null_bits` in `util/bitmap.rs`.
- **Risks / Behavioral Drift:** Preserve non-zero high-nibble padding rejection on odd-length rows even when `digits == 16`, and preserve NULL/PFOR validation.

##### W2. Double Serialization on `compressed_bytes()` → `to_bytes()`
- **Category:** Redundant Passes
- **Evidence & Call Chain:** `FrseBlock::compressed_bytes()` (`block/mod.rs:328-330`) and `FrseBlock::to_bytes()` (`block/wire.rs:461-480`) both run `write_wire_body` (`538-547`), repeating every 64-element `GroupStats::of` scan and unpacking `lcp_wire` via `lcps.sum()` (`1516-1522`).
- **Why It Matters:** Callers checking `compressed_bytes()` to size/budget buffers before `to_bytes()` pay 2× `O(N)` group-analysis overhead.
- **Recommended Fix:** Store `total_lcp: u32` alongside `cached_lcp` in `AnchorWireState::FrontCoded` (making `CountingSink` `O(1)` there) and expose `to_bytes_into(&self, out: &mut Vec<u8>)` (or document calling `to_bytes()` before `compressed_bytes()`).
- **Risks / Behavioral Drift:** Maintain `compressed_bytes() == to_bytes().len()` identically.

---

## 4. Suggested Execution Order

### (a) High-Leverage Quick Wins (Low Effort, Immediate Measurable Gains)
1. **S1 (`ensure_decode_buf` via `vec![0; n]` / `calloc`):** Isolated 1-helper change across 8 decode sites; eliminates `2×` DRAM write bandwidth on every fresh-`Vec` and `frse-arrow` decode.
2. **S2 (`for_each_row_batched` direct `decode_framed` + 28 `ActiveRows::filter_into` migrations):** Removes per-batch offset copies/tail re-zeroing and per-hit bitmap RMWs across 8+ streaming callers and 28 filter loops.
3. **Q1 & Q2 (`BlockPruner` joint symbol/prefix pruning + `selection_mask` empty/sparse short-circuit):** Prevents 10–100× pathological slowdowns on cold pruning and selective conjunctive queries.
4. **D2 & Q4 (Delete `finish_*_safe` + dead `is_identity` plumbing; hoist `NibbleNeedleSimd` digits + raise `WholeDictionary` `IN` cliff):** Small localized edits removing dead code and glaring latency cliffs.
5. **E1, E4, W1 & W2 (Forward `ByteScan` to `Radix64`, prune MDL estimators on fixed metadata, unify `validate_nibble_digits`, store `total_lcp`):** Cuts 2–3 redundant full-block passes on encode and wire deserialization.

### (b) Foundational Refactors (Medium Effort, Structural & Maintenance Leverage)
1. **S3 (Eliminate throwaway `SymbolEncoder` & thread `CodecScratch` through anchor/select paths) → unlocks E3 (`train.rs` unification + `PhraseIndex::match_fast8_lut` sharing):** Removes 42–280 KiB/block heap churn and ~900 KiB silent TLS allocations while unifying training and encoding.
2. **S5 & D3 (`dispatch_residual_decoder!` `U12` tier hoisting + `const PADDED`, `decode_single_row` scalar cutoff, and `Prefix + Symbol` tail/cursor cleanup):** Shrinks decode binary/I-cache footprint and restores 4-way ILP on `Prefix + Symbol` and gather paths.
3. **S6 & Q3 (Unified `IGNORE_ASCII_CASE` / `PrefixDictionary` / `Stride8Prefix` filter engines, hoisted `ResidualData` + `ExceptionCursor`, and fused `BETWEEN`):** Deletes ~500+ LOC of drifted filter code while fixing `Stride8` ASCII-CI `eq`, `O(log E)` exception searches, and two-pass `BETWEEN`. *(Depends on S2's `ActiveRows::filter_into` convention.)*
4. **S7 (Shared `ParsedWirePrefix<'a>` for `FrseBlockRef`/`FrseBlock`, `Copy` `BorrowedPackedU32`, boxed `FrseBlockRef::owned`, compact internal `WireError`):** Eliminates dual wire parser drift and double parsing on surviving cold pages.
5. **S8 & D1 (`MiniBlockIds` fused encode/deserialize + unified 4-quarter `WholeDictionary` copy kernel + contiguous-range `decode_mask` fast path):** Consolidates 4 divergent `WholeDictionary` decoders and eliminates multi-pass `ids` scans. *(Benefits from S1's `ensure_decode_buf`.)*
6. **S4 & S9 (`frse-arrow` static-dispatch views, `range`/`take` `O(|dict|)` UTF-8, `with_validity_at`, and `PackedU32` 4-lane unpack / fused prefix-sum):** Removes cross-crate boundary overhead and accelerates all wire offset arrays. *(S4's `new_unchecked` additions require sign-off per `AGENTS.md`.)*
