# FRSE Predicate Pushdown & Filtering Optimization Tracker

Systematic, profile-driven optimization log covering every predicate-pushdown, filtering, and pruning module in `frse`. We work through every component **in order** — no blind micro-tweaks, no skipped modules.

## Methodology (Per Item)

1. **Snapshot baseline:** `cargo xtask snapshot <step>-before` and `cargo xtask asm --save <step>-before`
2. **Baseline measurement:** `cargo xtask bench --entry <group> --save <step>-base`
3. **Hotspot profiling:** `cargo xtask profile --entry <group> --workload <wl> --breakdown --save <step>-prof` (and `samply` when call-graph / flamegraph inspection is needed)
4. **Assembly inspection:** `cargo xtask asm <symbol>` (and `--rust`) to inspect generated AArch64/x86-64 code (bounds checks, register spills, branch mispredicts, unvectorized loops, redundant loads)
5. **Optimize & verify:**
   - Implement root-cause architectural or algorithmic improvement
   - Verify correctness across all unit/integration/proptest suites (`cargo nextest run --lib --tests --all-features`)
   - Diff assembly: `cargo xtask asm <symbol> --diff <step>-before`
   - Diff profile: `cargo xtask profile --entry <group> --workload <wl> --breakdown --diff <step>-prof`
   - Paired A/B benchmark: `cargo xtask bench --entry <group> --against <step>-before --save <step>-ab`
6. **Record results** in this document and commit the verified increment.

---

## Master Checklist

| # | Component / Module | Primary Files | Benchmark Groups | Status | Baseline | After | Verified Delta |
|---:|---|---|---|---|---:|---:|---:|
| 1 | **Scan infrastructure, Scope, `LenRange`, `is_null`/`is_not_null`** | `page/filter/mod.rs`, `page/filter/scan.rs` | `scope/*` | `done` | `317 ns / 336 ns / 17.7 µs` | `12.7 ns / 18.1 ns / 14.2 µs` | **`-96.0%` / `-94.6%` / `-19.9%`** |
| 2 | **Equality & Inequality (`eq`, `eq_ci`, `ne`)** | `page/filter/eq_in.rs`, `page/filter/radix.rs`, `page/filter/scan.rs`, `codecs/mini_block.rs` | `eq/*`, `eq_ci/*`, `ne/*` | `done` | `122.8 µs / 99.7 µs / 45.9 µs / 21.4 µs` | `8.66 µs / 11.2 µs / 13.7 µs / 6.62 µs` | **`-93.0%` / `-88.7%` / `-70.2%` / `-69.1%`** |
| 3 | **`IN`-List Membership & `NeedleSet` (`in_values` small/large)** | `page/filter/eq_in.rs`, `page/filter/needle_set.rs`, `codecs/mini_block.rs`, `codecs/symbol/decode.rs` | `in_small/*`, `in_large/*` | `done` | `185.2 µs / 172.0 µs / 170.9 µs / 21.9 µs` | `24.9 µs / 31.0 µs / 35.1 µs / 8.27 µs` | **`-86.6%` / `-82.0%` / `-79.5%` / `-62.3%`** |
| 4 | **Range Comparisons (`lt`, `le`, `gt`, `ge`, `between`)** | `page/filter/range.rs`, `page/filter/radix.rs`, `page/filter/fallback.rs`, `codecs/mini_block.rs`, `codecs/symbol/decode.rs` | `range_lt/*`, `range_between/*` | `done` | `118.6 µs / 160.9 µs / 66.9 µs / 25.6 µs` | `9.79 µs / 26.4 µs / 10.7 µs / 17.4 µs` | **`-91.7%` / `-83.6%` / `-84.0%` / `-32.0%`** |
| 5 | **Prefix & Suffix (`starts_with`, `ends_with`)** | `page/filter/prefix_suffix.rs`, `page/filter/radix.rs`, `page/filter/fallback.rs`, `codecs/symbol/query.rs` | `starts_with/*`, `ends_with/*` | `done` | `115.1 µs / 47.8 µs / 110.1 µs / 22.7 µs` | `9.54 µs / 8.99 µs / 14.29 µs / 12.66 µs` | **`-91.7%` / `-81.2%` / `-87.0%` / `-44.1%`** |
| 6 | **Substring `contains` (short `<=16B` & long `>16B`)** | `page/filter/contains.rs`, `page/filter/radix.rs`, `codecs/radix/query.rs`, `util/bytes.rs` | `contains_short/*`, `contains_long/*` | `done` | `373.6 µs / 137.6 µs / 115.1 µs / 228.8 µs / 36.5 µs` | `9.86 µs / 17.4 µs / 11.7 µs / 82.5 µs / 20.1 µs` | **`-97.4%` / `-87.3%` / `-89.8%` / `-63.9%` / `-44.8%`** |
| 7 | **SQL `LIKE` / `ILIKE` & Pattern Engine** | `page/filter/like.rs`, `page/pattern.rs` | `like_simple/*`, `like_complex/*` | `done` | `350.7 µs / 1.23 ms / 256.8 µs / 17.7 µs` | `7.20 µs / 346.6 µs / 71.7 µs / 12.8 µs` | **`-97.9%` / `-71.8%` / `-72.1%` / `-27.9%`** |
| 8 | **`Delta16` Compressed-Domain Scans** | `page/filter/delta16.rs`, `page/filter/eq_in.rs`, `page/filter/contains.rs`, `codecs/symbol/query.rs` | `*/delta16_symbol` | `done` | `35.7 µs / 169.9 µs / 52.6 µs / 72.6 µs / 194.2 µs` | `10.9 µs / 61.3 µs / 23.4 µs / 36.1 µs / 144.7 µs` | **`-69.6%` / `-63.9%` / `-55.5%` / `-50.3%` / `-25.5%`** |
| 9 | **`Radix` Compressed-Domain Scans & SIMD Primitives** | `page/filter/radix.rs`, `codecs/radix/query.rs`, `page/filter/{eq_in,fallback,like}.rs` | `*/radix_*` | `done` | `357.6 µs / 85.1 µs / 52.1 µs / 87.1 µs / 117.3 µs` | `81.7 µs / 32.5 µs / 24.4 µs / 43.0 µs / 63.1 µs` | **`-77.1%` / `-61.8%` / `-53.1%` / `-50.6%` / `-46.1%`** |
| 10 | **`Symbol` Codec Query Primitives (Verdicts, `NfaFilter`, `U8`/`U12`)** | `codecs/symbol/query.rs`, `codecs/symbol/decode.rs`, `page/filter/{contains,eq_in,scan,prefix_suffix}.rs` | `*/direct_symbol`, `scope/selection_mask_50pct_contains` | `done` | `96.8 µs / 82.2 µs / 202.7 µs / 67.9 µs / 24.7 µs` | `46.6 µs / 41.7 µs / 152.6 µs / 56.1 µs / 22.7 µs` | **`-51.9%` / `-49.3%` / `-24.7%` / `-17.4%` / `-7.9%`** |
| 11 | **Decoded Fallback & `RowLz` / `Raw` Scanners** | `page/filter/{fallback,contains,eq_in,like}.rs`, `codecs/row_lz.rs`, `util/bytes.rs` | `*/row_lz`, `*/raw` | `done` | `63.5 µs / 26.4 µs / 72.9 µs / 29.4 µs` | `34.8 µs / 16.6 µs / 46.4 µs / 23.7 µs` | **`-45.2%` / `-37.3%` / `-36.4%` / `-19.4%`** |
| 12 | **Page-Level Pruning (`PagePruner`) & `compute_min_max`** | `page/prune.rs`, `page/repr.rs`, `page/pattern.rs`, `codecs/symbol/{mod,query}.rs`, `util/{indexed_packed,wire,bytes}.rs` | `prune/*` | `done` | `391.8 ns / 575.5 ns / 192.3 ns / 210.7 ns / 150.6 ns` | `87.1 ns / 199.9 ns / 88.6 ns / 176.0 ns / 126.9 ns` | **`-77.8%` / `-65.3%` / `-53.9%` / `-16.5%` / `-15.7%`** |

---

## Detailed Logs

### 1. Scan Infrastructure, Scope, `LenRange`, `is_null` / `is_not_null`
- **Files:** `crates/frse/src/page/filter/mod.rs`, `crates/frse/src/page/filter/scan.rs`, `crates/frse/src/util/bitmap.rs`, `crates/frse/src/util/indexed_packed.rs`, `crates/frse/src/page/repr.rs`, `crates/frse/src/page/filter/{eq_in,like,range}.rs`
- **Status:** Done
- **Baseline (`item1-base` / paired `item1-ab.a`, 6 rounds, `--allow-noisy` due to macOS `StorageManagementService`):**
  - `scope/is_null_50pct`: `232.28 GB/s (317.4 ns)`
  - `scope/is_not_null_50pct`: `219.52 GB/s (335.9 ns)`
  - `scope/row_range_unaligned_eq`: `59.16 GB/s (17.73 us)`
  - `scope/selection_mask_1pct_contains`: `103.89 GB/s (10.09 us)`
  - `scope/selection_mask_50pct_contains`: `12.25 GB/s (85.63 us)`
  - `eq/direct_symbol`: `59.07 GB/s (17.75 us)` | `ne/direct_symbol`: `58.70 GB/s (17.87 us)`
- **Profile / Hotspots:**
  - `scope/is_null_50pct`: inlined into harness with `_platform_memset` (`_bzero`) visible from redundant `out.resize(out_words, 0)` prior to overwriting every word.
  - `scope/row_range_unaligned_eq`: `40.6%` `<FramedScan>::filter_eq_direct_residual` (scalar bit-extraction `LenRange::filter_active` + per-word scope checks), `37.1%` `ROW_LENS` unpacking (`unpack_deltas_checked` 23.7%, `unpack_group_checked` 6.0%, `IndexedPackedU32::unpack_group` 4.4%, `parse_group` 3.0%), `15.5%` `unpack_group_tok_offsets`.
  - `scope/selection_mask_50pct_contains`: `78.2%` `NfaFilter::scan_tokens_find` (Item #10), `8.7%` `util::wire`, `6.8%` `filter::scan`.
- **Assembly Findings:**
  - `PageFilter::is_null` (589 instr, 73 branches) called `bl _bzero` before the loop, branched per 64-row word on `selection_mask`, `bit_shift`, `start_word`/`end_word`, `PageValidity` variant, and `remaining >= 64`, and emitted 8 separate `panic_bounds_check` landing pads for `validity_bytes[byte_offset..byte_offset+7]`.
  - `PageFilter::is_not_null` spilled the 180-byte `PageScan` struct onto the stack (10 `stp q` stores) to call `PageScan::all_active_valid`.
  - `shift_window_bitmap_in_place` emitted a per-iteration bounds check and `i + 1 < src_len` branch preventing unrolling/vectorization.
- **Changes & Verified Delta (`item1-ab`, `item1-eq-ab`, `item1-ne-ab`, 6 rounds paired A/B):**
  - Replaced `validity_bytes[o..o+7]` with `validity_word_raw` using `first_chunk::<8>()` (single bounds check) and `PageValidity::word_in_range` (no redundant `row_count` tail mask when intersected with `selected_word`).
  - Added bulk `FilterScope::{write_nulls, write_active_valid, fill_active_valid, invert_within_active}` splitting full 8-byte validity chunks (`as_chunks::<8>()`) from boundary masks, avoiding `_bzero` via `Vec::extend`, and passing `FilterScope` + `PageValidity` in registers.
  - Eliminated per-iteration bounds check and branch in `shift_window_bitmap_in_place` by splitting `0..pair_words` over `&mut bitmap[..=pair_words]`.
  - Vectorized `LenRange::filter_active` with `fearless_simd` `u32x4` (`simd_eq` / `(v - lo_v).simd_le(span_v)`), keeping scalar bit-extraction for sparse `<= 4`-active-lane groups.
  - Added `IndexedPackedU32::unpack_group_for_range` (`GroupRangeMatch`) for O(1) constant-mode and FoR `[value_min, max_val]` group pruning/all-match skips, plus `FramedScan::filter_by_len_range` wired into `eq_in`, `like`, `range`, and `scan_direct_symbol_verdicts`.
  - **Paired A/B deltas vs `item1-before`:**
    - `scope/is_null_50pct`: `317.4 ns → 12.7 ns` (**`-96.0%`**, 25.0× faster, `5,805.85 GB/s`)
    - `scope/is_not_null_50pct`: `335.9 ns → 18.1 ns` (**`-94.6%`**, 18.6× faster, `4,083.02 GB/s`)
    - `scope/row_range_unaligned_eq`: `17.73 us → 14.19 us` (**`-19.9%`**, `73.89 GB/s`)
    - `scope/selection_mask_1pct_contains`: `10.09 us → 10.05 us` (`-0.4% ~`)
    - `scope/selection_mask_50pct_contains`: `85.63 us → 85.71 us` (`+0.1% ~`)
    - `eq/direct_symbol`: `17.75 us → 14.20 us` (**`-20.0%`**, `73.86 GB/s`)
    - `ne/direct_symbol`: `17.87 us → 14.23 us` (**`-20.3%`**, `73.67 GB/s`)

---

### 2. Equality & Inequality (`eq`, `eq_ci`, `ne`)
- **Files:** `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/page/filter/scan.rs`, `crates/frse/src/page/filter/fallback.rs`, `crates/frse/src/page/repr.rs`, `crates/frse/src/codecs/mini_block.rs`
- **Status:** Done
- **Baseline (`item2-eq-ab.a`, `item2-eqci-ab.a`, `item2-ne-ab.a`, 6 rounds paired A/B, `--allow-noisy`):**
  - `eq/radix_multi_prefix`: `8.54 GB/s (122.81 us)` | `eq_ci`: `8.55 GB/s (122.59 us)` | `ne`: `8.51 GB/s (123.16 us)`
  - `eq/radix_nibble16`: `10.52 GB/s (99.67 us)` | `eq_ci`: `10.55 GB/s (99.37 us)` | `ne`: `10.53 GB/s (99.61 us)`
  - `eq/radix_radix64`: `8.60 GB/s (121.89 us)` | `eq_ci`: `10.44 GB/s (100.40 us)` | `ne`: `8.59 GB/s (122.14 us)`
  - `eq/radix_skeleton`: `11.75 GB/s (89.21 us)` | `eq_ci`: `11.73 GB/s (89.37 us)` | `ne`: `11.76 GB/s (89.18 us)`
  - `eq/raw`: `22.86 GB/s (45.87 us)` | `eq_ci`: `28.31 GB/s (37.03 us)` | `ne`: `22.81 GB/s (45.97 us)`
  - `eq/whole_dict`: `137.47 GB/s (7.63 us)` | `eq_ci`: `48.91 GB/s (21.44 us)` | `ne`: `136.64 GB/s (7.67 us)`
- **Profile / Hotspots:**
  - `eq/radix_nibble16` & `eq/radix_radix64`: `25–31%` `RadixGroupCtx::compute_group_spans` + `25–30%` libc `_platform_memcmp` + `DYLD-STUB$$memcmp` + `31%` per-lane span loop, unpacking `ROW_LENS` and spans on every group even for constant-length clean pages.
  - `eq/radix_multi_prefix`: `26.6%` `RadixMultiPrefixView::fill_res_lens` + `17.3%` `compute_group_spans` + `39.2%` `scan_rmp_radix_groups` decoding tails via `row_starts_with_case` instead of packing the tail and pre-filtering prefix IDs via `MiniBlockIdsView`.
  - `eq/raw`: `56.0%` in out-of-line `FramedScan::filter_eq::{closure#3}`; `eq_ci/raw`: `49.8%` in out-of-line `<[u8]>::eq_ignore_ascii_case_chunks::<16>`.
  - `eq_ci/whole_dict`: `76.0%` in `MiniBlockIdsView::filter_hit_set` even when `DICT_PAGE` returned a single matching dictionary ID (where `filter_id_eq` is SIMD 16-wide).
  - `eq/whole_dict`: `90.6%` in `MiniBlockIdsView::filter_id_eq` (matching `bit_width` per group and zeroing a 72-byte `padded` stack buffer on interior groups).
- **Assembly Findings:**
  - `FramedScan::filter_eq::{closure#3}` (234 instructions) emitted 8 separate bounds-check branches + 8 `ldrb` + 7 `orr ... lsl` for `[row[0], ..., row[7]]`, preventing inlining into `filter_rows` and making exact `eq/raw` slower than `eq_ci/raw`.
  - `filter_eq_direct_radix` called `bl _memcmp` per matching-length lane instead of inline fixed-width `u128`/`u64`/`u32` compares.
- **Changes & Verified Delta (`item2-eq-ab`, `item2-eqci-ab`, `item2-ne-ab`, 6 rounds paired A/B):**
  - Replaced `[row[0], ..., row[7]]` with `split_first_chunk::<8>()` for exact `eq` and an exact 8-byte SWAR ASCII CI head compare (`(u64::from_ne_bytes(c) | alpha_mask) == target_head`) for `eq_ci` in `page/filter/eq_in.rs`, eliminating the out-of-line closures and per-row `eq_ignore_ascii_case_chunks::<16>` calls.
  - Added `DictHitShape` classification (`Empty`, `All`, `Single`, `Range`, `Set`) in `PageScan::filter_whole_dict_delegated` (`page/filter/scan.rs`) to dispatch single-ID and contiguous-range `DICT_PAGE` hits to SIMD `filter_id_eq` / `filter_id_range` (or bulk `fill_active_valid` when all IDs match).
  - Hoisted `dispatch_u8_width!` outside `filter_groups_with` in `MiniBlockIdsView::filter_id_eq` and moved the 72-byte `padded` stack buffer into the tail-only branch in `codecs/mini_block.rs`.
  - Added fixed-stride `const_len` fast paths (with `chunks_exact(step)` + zero-`memcmp` inline `u128`/`u64`/`u32` matching) to `scan_eq_direct_radix_packed`, `scan_eq_direct_radix_ambiguous_ci`, and `filter_eq_radix_multi_prefix` (pre-filtering prefix IDs via `MiniBlockIdsView` before checking packed tails), plus `unpack_group_and_filter_len` on variable-length radix and `RowLz` scans.
  - **Paired A/B deltas vs `item2-before`:**
    - `eq/radix_multi_prefix`: `122.81 us → 8.66 us` (**`-93.0%`**, 14.2× faster, `121.12 GB/s`) | `eq_ci`: **`-92.9%`** | `ne`: **`-93.0%`**
    - `eq/radix_skeleton`: `89.21 us → 9.97 us` (**`-88.8%`**, 8.9× faster, `105.17 GB/s`) | `eq_ci`: **`-88.8%`** | `ne`: **`-88.8%`**
    - `eq/radix_nibble16`: `99.67 us → 11.21 us` (**`-88.7%`**, 8.9× faster, `93.50 GB/s`) | `eq_ci`: **`-88.6%`** | `ne`: **`-88.7%`**
    - `eq/radix_radix64`: `121.89 us → 18.17 us` (**`-85.1%`**, 6.7× faster, `57.72 GB/s`) | `eq_ci`: `100.40 us → 52.22 us` (**`-48.0%`**) | `ne`: **`-85.1%`**
    - `eq/raw`: `45.87 us → 13.69 us` (**`-70.2%`**, 3.35× faster, `76.59 GB/s`) | `eq_ci`: `37.03 us → 14.64 us` (**`-60.5%`**) | `ne`: **`-70.1%`**
    - `eq/whole_dict`: `7.63 us → 6.36 us` (**`-16.7%`**, `164.97 GB/s`) | `eq_ci`: `21.44 us → 6.62 us` (**`-69.1%`**, 3.24× faster) | `ne`: **`-16.6%`**
    - `eq/delta16_symbol`, `eq/direct_symbol`, `eq/row_lz`: noise-floor (`-1.2%` to `+0.6% ~`)

---

### 3. `IN`-List Membership & `NeedleSet` (`in_values` small/large)
- **Files:** `crates/frse/src/page/filter/needle_set.rs`, `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/page/filter/scan.rs`, `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/codecs/mini_block.rs`, `crates/frse/src/codecs/symbol/decode.rs`
- **Status:** Done
- **Baseline (`item3-insmall-ab.a`, `item3-inlarge-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to sandboxed `ps`):**
  - `in_small/radix_radix64`: `5.66 GB/s (185.16 us)` | `in_large`: `5.56 GB/s (188.55 us)`
  - `in_small/radix_nibble16`: `7.60 GB/s (137.89 us)` | `in_large`: `7.47 GB/s (140.37 us)`
  - `in_small/radix_skeleton`: `8.46 GB/s (123.94 us)` | `in_large`: `8.28 GB/s (126.65 us)`
  - `in_small/radix_multi_prefix`: `6.13 GB/s (170.94 us)` | `in_large`: `7.69 GB/s (136.31 us)`
  - `in_small/raw`: `6.10 GB/s (172.02 us)` | `in_large`: `10.84 GB/s (96.76 us)`
  - `in_small/whole_dict`: `47.84 GB/s (21.92 us)` | `in_large`: `35.07 GB/s (29.90 us)`
  - `in_small/direct_symbol`: `34.55 GB/s (30.35 us)` | `in_large`: `10.52 GB/s (99.63 us)`
  - `in_small/delta16_symbol`: `5.47 GB/s (191.63 us)` | `in_large`: `5.16 GB/s (203.35 us)`
  - `in_small/row_lz`: `135.62 GB/s (7.74 us)` | `in_large`: `29.64 GB/s (35.40 us)`
- **Profile / Hotspots:**
  - `in_small/raw`: `35.3%` `<NeedleSet<false>>::contains` + `44.2%` `_platform_memcmp` + `DYLD-STUB$$memcmp` (linear 4-needle scan had `WordBloom::DISABLED`, invoking `memcmp` up to 4× per row).
  - `in_large/raw` (`85.4%` `<NeedleSet<false>>::contains`) and `in_small`/`in_large` `radix_*` (`76.6–86.6%` `<PackedNeedleSet>::contains`): out-of-line 302–334 instruction `contains` calls with 6 callee-saved register pairs spilled per row.
  - `in_large/whole_dict`: `72.0%` `<MiniBlockIdsView>::filter_hit_set` running a 64-iteration scalar bit-test loop with per-group `bit_width` dispatch for `bw in 5..=8`.
  - `in_large/direct_symbol`: `25.5%` `filter_in_direct_symbol::{closure#4}` + `19.5%` `SymbolTable::decode_prefix_exact` + `15.5%` `_platform_memmove` (passed `LenRange::ANY` and decoded 32 bytes via `decode_prefix_exact` tail loop when only `<= 16` bytes were needed for `pack_head16`).
- **Assembly Findings:**
  - `read_window_word` in `needle_set.rs` indexed `bytes[off..off+7]` element-by-element, emitting **8 separate bounds checks + 8 `ldrb` + 7 `orr ... lsl`** per row in both `NeedleSet::contains` and `PackedNeedleSet::contains`, preventing inlining.
- **Changes & Verified Delta (`item3-insmall-ab`, `item3-inlarge-ab`, 6 rounds paired A/B):**
  - Replaced byte-by-byte `read_window_word` with `bytes.get(off..)?.first_chunk::<8>()` / `<4>()` (single `ldr`), simplified `mix64` to one full-avalanche `fmix64` round, and optimized `pack_head16` with `first_chunk::<16>()`.
  - Added register-resident 4-word `WordPrefilter::Small` for `1..=4` needles (zero heap allocation, zero hashing, zero `memcmp` on misses) alongside `WordPrefilter::Bloom`, split `contains` into `#[inline(always)]` prefilter + `#[inline(never)]` `contains_after_prefilter`, and hoisted prefilter kind + byte offset out of constant-stride radix (`scan_const_stride_64`) and raw row loops (`Fast8Prefilter`).
  - Vectorized `MiniBlockIdsView::filter_hit_set` for `bw in 0..=8` with `fearless_simd` `u8x16` (`swizzle_dyn` 128-bit and 256-bit LUTs + hoisted `dispatch_u8_width!`), and reused `QUERY_SCRATCH.dict_hits` + `DictHitShape` dispatch (`project_whole_dict_hits`) for `WholeDict` `in_values`.
  - Added prefix-ID prefiltering (`fill_rmp_prefix_matches`) and `chunks_exact(step)` to `try_scan_in_rmp_radix_const_len`, `unpack_group_and_filter_len` to variable-length radix and `delta16_symbol` `in_values`, `in_needles_len_range` to `filter_in_direct_symbol`, and wild-copy `SymbolTable::decode_head16` (eliminating bytes 17..32 and `_platform_memmove`).
  - **Paired A/B deltas vs `item3-before` (`in_small` / `in_large`):**
    - `radix_radix64`: `185.16 → 24.85 us` (**`-86.6%`**, 7.45×) / `188.55 → 45.67 us` (**`-75.8%`**, 4.13×)
    - `radix_nibble16`: `137.89 → 18.58 us` (**`-86.5%`**, 7.42×) / `140.37 → 34.30 us` (**`-75.6%`**, 4.09×)
    - `radix_skeleton`: `123.94 → 16.83 us` (**`-86.4%`**, 7.36×) / `126.65 → 31.52 us` (**`-75.1%`**, 4.02×)
    - `raw`: `172.02 → 30.98 us` (**`-82.0%`**, 5.55×) / `96.76 → 35.51 us` (**`-63.3%`**, 2.72×)
    - `radix_multi_prefix`: `170.94 → 35.05 us` (**`-79.5%`**, 4.88×) / `136.31 → 75.79 us` (**`-44.4%`**, 1.80×)
    - `whole_dict`: `21.92 → 8.27 us` (**`-62.3%`**, 2.65×) / `29.90 → 16.21 us` (**`-45.8%`**, 1.84×)
    - `direct_symbol`: `30.35 → 25.13 us` (**`-17.2%`**) / `99.63 → 68.48 us` (**`-31.3%`**)
    - `delta16_symbol`: `191.63 → 172.33 us` (**`-10.1%`**) / `203.35 → 192.71 us` (**`-5.2%`**)
    - `row_lz`: `7.74 → 7.70 us` (**`-0.5%`**) / `35.40 → 33.29 us` (**`-6.0%`**)

---

### 4. Range Comparisons (`lt`, `le`, `gt`, `ge`, `between`)
- **Files:** `crates/frse/src/page/filter/range.rs`, `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/page/filter/fallback.rs`, `crates/frse/src/codecs/mini_block.rs`, `crates/frse/src/codecs/symbol/decode.rs`
- **Status:** Done
- **Baseline (`item4-lt-ab.a`, `item4-between-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to sandboxed `ps`):**
  - `range_lt/radix_multi_prefix`: `8.84 GB/s (118.62 us)` | `range_between`: `8.16 GB/s (128.50 us)`
  - `range_lt/radix_radix64`: `6.52 GB/s (160.93 us)` | `range_between`: `6.46 GB/s (162.44 us)`
  - `range_lt/radix_nibble16`: `9.94 GB/s (105.52 us)` | `range_between`: `10.02 GB/s (104.63 us)`
  - `range_lt/radix_skeleton`: `10.23 GB/s (102.53 us)` | `range_between`: `10.43 GB/s (100.55 us)`
  - `range_lt/raw`: `26.17 GB/s (40.07 us)` | `range_between`: `15.67 GB/s (66.92 us)`
  - `range_lt/direct_symbol`: `41.04 GB/s (25.55 us)` | `range_between`: `36.11 GB/s (29.04 us)`
  - `range_lt/whole_dict`: `135.50 GB/s (7.74 us)` | `range_between`: `131.01 GB/s (8.00 us)`
  - `range_lt/row_lz`: `295.10 GB/s (3.56 us)` | `range_between`: `236.80 GB/s (4.43 us)`
  - `range_lt/delta16_symbol`: `16.60 GB/s (63.19 us)` | `range_between`: `14.38 GB/s (72.91 us)`
- **Profile / Hotspots:**
  - `range_between/raw`: `65.4%` in out-of-line `<FramedScan>::filter_between_rows::{closure#0}` + `15.3%` `filter_rows`.
  - `range_between/radix_nibble16` & `radix_radix64`: `58–59%` `filter_between_direct_radix` + `21–24%` `compute_group_spans`, unpacking `ROW_LENS` and spans on every group and branching per lane on `RadixFirstProbe` / `Verdict`.
  - `range_between/radix_multi_prefix`: `21.1%` `fill_res_lens` + `16.2%` `compute_group_spans` + `8.8%` `clean_row_cmp_lcp` + scalar per-lane prefix verdict loop in `scan_rmp_radix_groups`.
  - `range_between/direct_symbol`: `49.5%` `filter_between_two_sided_direct_symbol` + `23.5%` `ROW_LENS`/`TOK_LENS` unpacking (`unpack_deltas_checked` 17.8%) + `8.2%` `unpack_group_tok_offsets`.
  - `range_lt/whole_dict`: `76.7%` `<MiniBlockIdsView>::filter_id_range` (last caller of runtime-width `eval_packed_u8_64`).
- **Assembly Findings:**
  - `<FramedScan>::filter_between_rows::{closure#0}` (234 instructions) was never inlined into `filter_rows` because `FastBound` had 4 `bl _memcmp` calls, saved/restored 8 callee-saved registers (`x19..x24, x29, x30`) per row, branched on `FastBound` enum discriminant, and loaded+byte-reversed `row[..8]` twice.
  - `<MiniBlockIdsView>::filter_id_range` (5,607 instructions) dispatched `bit_width` inside the per-group loop via `eval_packed_u8_64`.
- **Changes & Verified Delta (`item4-lt-ab`, `item4-between-ab`, 6 rounds paired A/B):**
  - Replaced `FastBound` with `FastRangeHead` (`possible_lo..=possible_hi` / `accept_lo..=accept_hi` 64-bit big-endian head intervals + `#[cold] #[inline(never)] matches_bounds_cold`) using a single `row.first_chunk::<8>()` load per row so the hot predicate inlines directly into `filter_rows`, plus `chunks_exact(step)` in `scan_raw_const_len` (`page/filter/fallback.rs`).
  - Added 4-way unrolled, branchless fixed-stride `RadixFirstProbe` LUT scanning (`scan_fixed_stride_first_probe_groups` / `scan_fixed_stride_lut_groups`) to `filter_between_direct_radix` and `try_filter_between_rmp_const_len` (which pre-filters `Accept` and `Undecided` prefix IDs via `MiniBlockIdsView` SIMD before checking fixed-stride packed tails).
  - Replaced `Direct + Symbol` one-sided and two-sided range scans with branchless `scan_symbol_range_verdicts` hoisting `SymbolWidth::U8` vs `U12` (`SymbolTable::token_at_u12`) and skipping `ROW_LENS` unpacking except lazily on groups with ambiguous 0-token rows (`ZeroTokAction`).
  - Migrated `MiniBlockIdsView::filter_id_range` to `bw == 1` bitword fast path + hoisted `dispatch_u8_width!` + `eval_packed_u8_64_const`, deleting now-dead `eval_packed_u8_64` and `unpack_packed_u8_slice` (-48 net lines).
  - **Paired A/B deltas vs `item4-before` (`range_lt` / `range_between`):**
    - `radix_multi_prefix`: `118.62 → 9.79 us` (**`-91.7%`**, 12.1×, `107.11 GB/s`) / `128.50 → 10.76 us` (**`-91.6%`**, 11.9×, `97.44 GB/s`)
    - `radix_skeleton`: `102.53 → 15.54 us` (**`-84.8%`**, 6.6×, `67.49 GB/s`) / `100.55 → 17.30 us` (**`-82.8%`**, 5.8×, `60.63 GB/s`)
    - `radix_radix64`: `160.93 → 26.44 us` (**`-83.6%`**, 6.1×, `39.66 GB/s`) / `162.44 → 29.29 us` (**`-82.0%`**, 5.5×, `35.80 GB/s`)
    - `radix_nibble16`: `105.52 → 17.38 us` (**`-83.5%`**, 6.1×, `60.34 GB/s`) / `104.63 → 19.86 us` (**`-81.0%`**, 5.3×, `52.80 GB/s`)
    - `raw`: `40.07 → 9.87 us` (**`-75.4%`**, 4.1×, `106.25 GB/s`) / `66.92 → 10.69 us` (**`-84.0%`**, 6.3×, `98.08 GB/s`)
    - `direct_symbol`: `25.55 → 17.36 us` (**`-32.0%`**, `60.39 GB/s`) / `29.04 → 20.72 us` (**`-28.6%`**, `50.60 GB/s`)
    - `whole_dict`: `7.74 → 6.74 us` (**`-12.9%`**, `155.62 GB/s`) / `8.00 → 7.02 us` (**`-12.3%`**, `149.33 GB/s`)
    - `row_lz`: `3.56 → 3.10 us` (**`-12.7%`**, `338.09 GB/s`) / `4.43 → 3.96 us` (**`-10.7%`**, `265.03 GB/s`)
    - `delta16_symbol`: noise floor (`+0.1% ~` / `+0.4% ~`)

---

### 5. Prefix & Suffix (`starts_with`, `ends_with`)
- **Files:** `crates/frse/src/page/filter/prefix_suffix.rs`, `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/page/filter/fallback.rs`, `crates/frse/src/page/filter/scan.rs`, `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/codecs/symbol/query.rs`
- **Status:** Done
- **Baseline (`item5-sw-ab.a`, `item5-ew-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to macOS `StorageManagementService` / `ApplicationsStorageExtension`):**
  - `starts_with/radix_multi_prefix`: `9.11 GB/s (115.08 us)` | `ends_with`: `9.53 GB/s (110.06 us)`
  - `starts_with/radix_radix64`: `8.87 GB/s (118.21 us)` | `ends_with`: `8.81 GB/s (119.05 us)`
  - `starts_with/radix_nibble16`: `12.81 GB/s (81.85 us)` | `ends_with`: `13.22 GB/s (79.31 us)`
  - `starts_with/radix_skeleton`: `14.73 GB/s (71.18 us)` | `ends_with`: `14.89 GB/s (70.45 us)`
  - `starts_with/raw`: `21.93 GB/s (47.81 us)` | `ends_with`: `21.89 GB/s (47.91 us)`
  - `starts_with/direct_symbol`: `52.66 GB/s (19.91 us)` | `ends_with`: `46.30 GB/s (22.65 us)`
  - `starts_with/row_lz`: `616.94 GB/s (1.70 us)` | `ends_with`: `104.44 GB/s (10.05 us)`
  - `starts_with/whole_dict`: `153.15 GB/s (6.85 us)` | `ends_with`: `119.08 GB/s (8.81 us)`
  - `starts_with/delta16_symbol`: `21.93 GB/s (47.82 us)` | `ends_with`: `21.26 GB/s (49.33 us)`
- **Profile / Hotspots:**
  - `starts_with/raw` & `ends_with/raw`: `54.9–58.8%` `_platform_memcmp` + `11.1–14.1%` `DYLD-STUB$$memcmp` (**69–70% in libc `memcmp`**) on `< 8`-byte affixes, plus `[row[0], ..., row[7]]` 8-bounds-check pattern on `>= 8`-byte affixes.
  - `starts_with/radix_nibble16`, `radix_radix64`, `ends_with/radix_*`: `58–63%` per-lane `RadixFirstProbe`/`RadixLastProbe` loops + `33–35%` `RadixGroupCtx::compute_group_spans` (unpacking `ROW_LENS` and spans on clean constant-length pages).
  - `starts_with/radix_multi_prefix` & `ends_with/radix_multi_prefix`: `34–35%` `scan_rmp_radix_groups` / `filter_ends_with_direct_radix` + `30–34%` `RadixMultiPrefixView::fill_res_lens` + `22%` `compute_group_spans`.
  - `starts_with/direct_symbol` & `ends_with/direct_symbol`: `44–48%` `scan_direct_symbol_verdicts` + `31–37%` `util::wire` (`ROW_LENS` + `TOK_LENS` unpacking) + `11–12%` `unpack_group_tok_offsets` + `5–6%` `indexed_packed`.
  - `ends_with/row_lz` (mixed-page `Symbol` undecided tail): `44.0%` `_platform_memcmp` + `31.0%` `early_exit_ends_with` comparing `1..=16`-byte phrases via libc `memcmp`.
- **Assembly Findings:**
  - Initial length-specialized closures passed directly to `FramedScan::filter_rows` triggered 22 monomorphizations of `filter_delta16_symbol_tiled_in_place` (~19k instructions each); routing length-specialized matchers exclusively through `FramedScan::try_filter_direct_raw_nocp` while keeping single-monomorphization `ExactPrefix`/`CiPrefix`/`ExactSuffix`/`CiSuffix` enums for general `filter_rows` eliminated all `Delta16` bloat and delivered `117–120 GB/s` on `Direct + Raw`.
- **Changes & Verified Delta (`item5-sw-ab`, `item5-ew-ab`, 6 rounds paired A/B):**
  - Added 4-way unrolled fixed-stride `scan_fixed_stride_last_probe_groups` (`RadixLastProbe` with hoisted `Nibble16` parity and `Radix64` `res_len & 3`) and clean `const_len` fast paths to `filter_starts_with_direct_radix`, `filter_ends_with_direct_radix` (covering both plain `Direct + Radix` and `RadixMultiPrefix` when `res_len >= suffix.len()`), and `filter_starts_with_radix_multi_prefix` (SIMD `MiniBlockIdsView` prefix pre-filter + single fixed-stride `RadixFirstProbe` pass), plus `unpack_group_and_filter_len` in general variable-length paths.
  - Added branchless, width-hoisted (`SymbolWidth::U8` vs `U12`), zero-`ROW_LENS` `scan_symbol_token_verdicts` for `Direct + Symbol` `starts_with` and non-straddling `ends_with` (`!cp_can_straddle_suffix`), keeping `scan_direct_symbol_verdicts` precheck only when `const_prefix` can straddle `suffix`.
  - Added inline zero-`memcmp` `ExactPrefix`/`CiPrefix`/`ExactSuffix`/`CiSuffix` matchers (using `first_chunk`/`last_chunk` and shared SWAR `ascii_ci_word4`/`ascii_ci_word8` in `scan.rs`) dispatched via `FramedScan::try_filter_direct_raw_nocp` for plain `Direct + Raw` and single-monomorphization `filter_rows` otherwise.
  - Added inline `short_slice_eq` for `1..=16`-byte symbol phrases in `SymbolTable::{early_exit_eq, early_exit_starts_with, early_exit_ends_with}` (`codecs/symbol/query.rs`) and reused `QUERY_SCRATCH.packed_needle` for `WholeDict::starts_with` upper-bound computation.
  - **Paired A/B deltas vs `item5-before` (`starts_with` / `ends_with`):**
    - `radix_multi_prefix`: `115.08 → 9.54 us` (**`-91.7%`**, 12.1×, `109.92 GB/s`) / `110.06 → 14.29 us` (**`-87.0%`**, 7.7×, `73.39 GB/s`)
    - `raw`: `47.81 → 8.99 us` (**`-81.2%`**, 5.3×, `116.64 GB/s`) / `47.91 → 8.74 us` (**`-81.8%`**, 5.5×, `120.02 GB/s`)
    - `radix_nibble16`: `81.85 → 17.14 us` (**`-79.1%`**, 4.8×, `61.17 GB/s`) / `79.31 → 16.01 us` (**`-79.8%`**, 5.0×, `65.49 GB/s`)
    - `radix_skeleton`: `71.18 → 15.55 us` (**`-78.2%`**, 4.6×, `67.45 GB/s`) / `70.45 → 14.69 us` (**`-79.1%`**, 4.8×, `71.39 GB/s`)
    - `radix_radix64`: `118.21 → 26.80 us` (**`-77.3%`**, 4.4×, `39.12 GB/s`) / `119.05 → 25.06 us` (**`-79.0%`**, 4.8×, `41.84 GB/s`)
    - `direct_symbol`: `19.91 → 12.34 us` (**`-38.0%`**, 1.6×, `84.97 GB/s`) / `22.65 → 12.66 us` (**`-44.1%`**, 1.8×, `82.86 GB/s`)
    - `row_lz`: `1.70 → 1.24 us` (**`-27.3%`**, `849.14 GB/s`) / `10.05 → 6.90 us` (**`-31.3%`**, `152.11 GB/s`)
    - `whole_dict`: `6.85 → 6.81 us` (`-0.6% ~`, `154.05 GB/s`) / `8.81 → 8.68 us` (**`-1.5%`**, `120.86 GB/s`)
    - `delta16_symbol`: `47.82 → 47.64 us` (`-0.4% ~`) / `49.33 → 50.26 us` (`+1.9%`, untouched layout; Item #8)

---

### 6. Substring `contains` (short `<=16B` & long `>16B`)
- **Files:** `crates/frse/src/page/filter/contains.rs`, `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/codecs/radix/query.rs`, `crates/frse/src/codecs/radix/decode.rs`, `crates/frse/src/codecs/radix/mod.rs`, `crates/frse/src/util/bytes.rs`
- **Status:** Done
- **Baseline (`item6-short-ab.a`, `item6-long-ab.a`, `item6-scope-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to sandboxed `ps`):**
  - `contains_short/radix_multi_prefix`: `7.62 GB/s (137.64 us)` | `contains_long`: `2.81 GB/s (373.60 us)`
  - `contains_short/radix_nibble16`: `9.70 GB/s (108.13 us)` | `contains_long`: `9.39 GB/s (111.71 us)`
  - `contains_short/radix_skeleton`: `7.96 GB/s (131.73 us)` | `contains_long`: `9.11 GB/s (115.09 us)`
  - `contains_short/radix_radix64`: `4.58 GB/s (228.79 us)` | `contains_long`: `4.59 GB/s (228.64 us)`
  - `contains_short/raw`: `28.72 GB/s (36.51 us)` | `contains_long`: `29.06 GB/s (36.09 us)`
  - `contains_short/direct_symbol`: `10.63 GB/s (98.62 us)` | `contains_long`: `5.75 GB/s (182.46 us)`
  - `contains_short/row_lz`: `9.77 GB/s (107.45 us)` | `contains_long`: `15.74 GB/s (66.67 us)`
  - `contains_short/delta16_symbol`: `5.21 GB/s (201.36 us)` | `contains_long`: `3.45 GB/s (304.27 us)`
  - `contains_short/whole_dict`: `114.99 GB/s (9.12 us)` | `contains_long`: `123.10 GB/s (8.52 us)`
  - `scope/selection_mask_1pct_contains`: `104.23 GB/s (10.06 us)` | `50pct`: `12.25 GB/s (85.58 us)`
- **Profile / Hotspots:**
  - `contains_short/raw` (`96.6%` `SimdSubstringScanner::find_multi`): 9 per-chunk bounds checks + per-iteration SIMD register spills (`ldp q4, q3`, `stp q7, q16`, `str q2`) + 4-instruction `to_bitmask()` inside the 64-byte hot loop.
  - `contains_long/radix_multi_prefix`: `can_use_direct_radix_contains` bailed out on any prefix-overlapping needle (e.g. `"ord_0123..."`), decoding all rows (`39.1%` `filter_radix` + `27.2%` `find_multi` + `13.0%` `memmove`/`memcpy` + `9.3%` `fill_res_lens` + `6.9%` `compute_group_spans`).
  - `contains_short/radix_nibble16` (`60.0%` `filter_contains_direct_radix` + `27.8%` `compute_group_spans`) & `radix_skeleton` (`75.6%` + `19.9%`): unpacked `ROW_LENS` and spans on clean fixed-stride pages, ran per-16B-row SIMD on `Nibble16`, and loaded 16 bytes individually in `SkeletonContainsPlan::matches_packed`.
  - `contains_short/radix_radix64`: `56.2%` `decode_radix64_group_into_buf` (full 64-byte LUT decode to `group_buf`) + `19.3%` `find_multi` + `17.9%` `compute_group_spans`.
  - `contains_long/direct_symbol` & `contains_long/row_lz`: `16.0%` / `65.0%` in `NfaScanCfg::matches_verified` (`1729` instr, `315` branches) using `decode_random_access_tokens::<true>`, per-row `row_buf.resize(rlen, 0)` (`_bzero`), per-row `cp` copies, and per-row SIMD dispatch; `contains_short/direct_symbol` unpacked `ROW_LENS` and `TOK_LENS` on every group even on non-hitting groups.
- **Assembly Findings:**
  - `SimdSubstringScanner<Neon, false>::find_multi` dropped from `439 instr, 66 branches, 23 calls, 54 loads, 18 stores` to `318 instr, 43 branches, 13 calls, 42 loads, 15 stores` after slicing `as_chunks::<64>()` pairs, switching loop checks to `mask_any`, and isolating hit verification into `#[cold] #[inline(never)] verify_block64`.
- **Changes & Verified Delta (`item6-short-ab`, `item6-long-ab`, `item6-scope-ab`, 6 rounds paired A/B):**
  - Eliminated 64B/16B hot-loop bounds checks and SIMD spills in `SimdSubstringScanner::{find_multi, find_single}` (`util/bytes.rs`) via paired `as_chunks::<64>()` / `as_chunks::<16>()`, `mask_any`, and `#[cold] #[inline(never)]` hit verification.
  - Added whole-buffer 64B-unrolled `NibbleNeedleSimd::find_candidate_byte` (2-byte consecutive pair prefilter for `needle.len() >= 5` with `2/65536` FP rate; 1-byte pair for `3..=4`) + fixed-stride fallback for clean constant-length `Nibble16` pages (`codecs/radix/query.rs`, `page/filter/radix.rs`).
  - Added `first_chunk::<16>()` load in `SkeletonContainsPlan::matches_packed` and clean fixed-stride `scan_fixed_stride_skeleton_u128` (specialized 1..=4 register-resident `(mask, expected)` pairs) + flat `Nibble16` prefilter for `> 4` delimiter-free alignments.
  - Added register-only 6-bit digit SIMD scan (`scan_radix64_digits_flat_const_len` via `Radix64Unpack::indices` + adjacent 2-digit `concat_swizzle_dyn_precise` `1/4096` prefilter, decoding only hitting rows) for clean `res_len % 4 == 0` `Radix64` pages, plus fixed-stride `const_len` tiled scan otherwise.
  - Added prefix-aware `filter_contains_radix_multi_prefix` classifying prefixes into `Accept` / `Overlap` / `BodyOnly`, pruning `BodyOnly` rows when the radix alphabet cannot cover `needle`, and prefiltering `Accept`/`Overlap` rows via SIMD `MiniBlockIdsView` + compressed-domain `RadixFirstProbe` / `starts_with` (handling both clean and exception rows).
  - Rewrote `Direct + Symbol` NFA verification (`page/filter/contains.rs`) to use `decode_random_access_tokens::<false>` with `PHRASE_LEN_MAX` headroom, monotonic `row_buf` with one-time `cp` copy, and hoisted `SimdSubstringScanner`; skipped `ROW_LENS` completely on exact (`<= 16B`) NFA scans and pre-scanned interior groups via O(1) `tok_counts.group_cum` to skip `TOK_LENS` & `ROW_LENS` unpacking on non-hitting groups.
  - **Paired A/B deltas vs `item6-before` (`contains_short` / `contains_long`):**
    - `radix_multi_prefix`: `137.64 → 17.43 us` (**`-87.3%`**, 7.9×, `60.14 GB/s`) / `373.60 → 9.86 us` (**`-97.4%`**, 37.9×, `106.37 GB/s`)
    - `radix_skeleton`: `131.73 → 30.13 us` (**`-77.1%`**, 4.4×, `34.80 GB/s`) / `115.09 → 11.69 us` (**`-89.8%`**, 9.8×, `89.71 GB/s`)
    - `radix_nibble16`: `108.13 → 19.09 us` (**`-82.3%`**, 5.7×, `54.92 GB/s`) / `111.71 → 19.31 us` (**`-82.7%`**, 5.8×, `54.31 GB/s`)
    - `radix_radix64`: `228.79 → 82.50 us` (**`-63.9%`**, 2.8×, `12.71 GB/s`) / `228.64 → 84.85 us` (**`-62.9%`**, 2.7×, `12.36 GB/s`)
    - `raw`: `36.51 → 20.14 us` (**`-44.8%`**, 1.8×, `52.07 GB/s`) / `36.09 → 19.54 us` (**`-45.9%`**, 1.8×, `53.67 GB/s`)
    - `direct_symbol`: `98.62 → 96.13 us` (**`-2.5%`**, `10.91 GB/s`) / `182.46 → 144.27 us` (**`-20.9%`**, `7.27 GB/s`)
    - `row_lz`: `107.45 → 107.60 us` (`+0.1% ~`) / `66.67 → 62.33 us` (**`-6.5%`**, `16.84 GB/s`)
    - `delta16_symbol`: `201.36 → 195.17 us` (`-3.1% ~`) / `304.27 → 287.47 us` (**`-5.5%`**)
    - `whole_dict`: `9.12 → 9.15 us` (`+0.3% ~`) / `8.52 → 8.50 us` (`-0.3% ~`)
    - `scope/selection_mask_1pct_contains`: `10.06 → 6.97 us` (**`-30.8%`**, `150.51 GB/s`) | `50pct`: `85.58 → 81.48 us` (**`-4.8%`**)

---

### 7. SQL `LIKE` / `ILIKE` & Pattern Engine
- **Files:** `crates/frse/src/page/filter/like.rs`, `crates/frse/src/page/pattern.rs`
- **Status:** Done
- **Baseline (`item7-simple-ab.a`, `item7-complex-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to sandboxed `ps` / macOS daemons):**
  - `like_simple/row_lz`: `2.99 GB/s (350.66 us)` | `like_complex`: `6.20 GB/s (169.14 us)`
  - `like_simple/direct_symbol`: `59.24 GB/s (17.70 us)` | `like_complex`: `4.68 GB/s (224.28 us)`
  - `like_simple/delta16_symbol`: `17.27 GB/s (60.72 us)` | `like_complex`: `2.18 GB/s (481.34 us)`
  - `like_simple/radix_nibble16`: `50.00 GB/s (20.97 us)` | `like_complex`: `0.85 GB/s (1.23 ms)`
  - `like_simple/radix_skeleton`: `56.08 GB/s (18.70 us)` | `like_complex`: `7.79 GB/s (134.62 us)`
  - `like_simple/radix_radix64`: `41.74 GB/s (25.12 us)` | `like_complex`: `9.22 GB/s (113.72 us)`
  - `like_simple/radix_multi_prefix`: `79.58 GB/s (13.18 us)` | `like_complex`: `21.62 GB/s (48.51 us)`
  - `like_simple/raw`: `99.46 GB/s (10.54 us)` | `like_complex`: `4.08 GB/s (256.78 us)`
  - `like_simple/whole_dict`: `123.15 GB/s (8.51 us)` | `like_complex`: `104.61 GB/s (10.02 us)`
- **Profile / Hotspots:**
  - `like_simple/row_lz` (`{"document_id":"doc-%CONFIRMED"}`): `83.7%` `like_tokens_match::<false>` + `11.3%` `filter_symbol` because unescaped `_` in `document_id` routed to `like_complex`, `like_prefilter_worthwhile` disabled `EndsWith` on `RowLz`, and `strip_const_prefix_tokens` did not simplify anchored `_` prefixes against `const_prefix`.
  - `like_complex/radix_nibble16` (`%de_d%ef%`): `91.1%` `nibble16_compressed_contains_covered` running scalar nibble search on 2-byte needles (`needle.len() < 3` skips `NibbleNeedleSimd`).
  - `like_complex/raw` (`%a_b%c%`, non-ASCII random binary): `66.3%` `SimdLikeMatcher::matches` + `25.8%` `like_tokens_match::<false>` because `like_prefilter_worthwhile` disabled `Contains` on `Raw` (bypassing 52 GB/s `filter_contains_direct_raw`).
  - `like_complex/radix_skeleton` (`32.3%` `like_tokens_match`), `like_complex/direct_symbol` (`16.5%` `like_tokens_match`), `like_complex/radix_multi_prefix` (`14.4%` `like_tokens_match`): `_`-containing patterns on all-ASCII pages fell back to UTF-8 two-pointer `like_tokens_match`.
  - `like_complex/row_lz`: `7.0%` `SymbolTable::build_nfa_filter_inner` from `contains_prefilter_is_high_selectivity` invoking full `pscan.contains` (rebuilding `NfaFilter` 2× per `Contains` prefilter just to probe 128 rows).
- **Assembly Findings:**
  - `like_tokens_match::<false>` saved 6 callee-saved register pairs (`sub sp, sp, #128`) and called `bl core::str::converts::from_utf8` inside the hot loop; isolating `next_multibyte_char_len` as `#[cold] #[inline(never)]` shrank `like_tokens_match::<false>` from `213 instr, 55 branches` to `162 instr, 39 branches` (`sub sp, sp, #96`).
  - Initial `find_masked_simd` left a 13-iteration scalar tail on 32-byte rows (`radix_nibble16` 632 µs); adding an overlapping final 16-byte SIMD check + `as_chunks::<16>()` + `#[cold] #[inline(never)] verify_masked_block16` cut `like_complex/radix_nibble16` in half again (`632 µs → 346.6 µs`).
- **Changes & Verified Delta (`item7-simple-ab`, `item7-complex-ab`, 6 rounds paired A/B):**
  - Added `AsciiSegSpec` / `AsciiSegments` + `SimdAsciiSeg` (`find_masked_simd` with 16-byte dual-anchor `fearless_simd`, overlapping tail, and cold verifier) plus `ConstPrefixAsciiOutcome` (`simplify_with_const_prefix_ascii`) in `page/pattern.rs` so `_`-containing patterns on all-ASCII pages run greedy fixed-length SIMD matching and collapse `const_prefix`-matched `prefix_with_underscore%suffix` directly to zero-decode `ends_with`.
  - Added inline `bytes_eq_inline` for short segment affixes and `#[cold] #[inline(never)] next_multibyte_char_len` in `page/pattern.rs`.
  - Optimized `like_starts_and_ends` in `page/filter/like.rs`: skip redundant `starts_with` when `const_prefix` already covers `pre`, run the longer/more selective affix first on non-prefix-indexed layouts, skip the 3rd `ROW_LENS` pass whenever `!affixes_can_overlap(pre, suf)`, and use `unpack_group_for_range` when overlap is possible.
  - Updated `like_prefilter_worthwhile` and `contains_prefilter_is_high_selectivity` in `page/filter/like.rs`: re-enabled `EndsWith` on `RowLz`, enabled `Contains` on `Direct + Raw` (`cp.is_empty()`), skipped slow scalar `Nibble16` `Contains` for covered `lit.len() < 3` needles, and replaced double `NfaFilter` builds during 128-row selectivity probes with a `<= 64 KiB` bounded decoded `PreparedSubstring` probe.
  - **Paired A/B deltas vs `item7-before` (`like_simple` / `like_complex`):**
    - `row_lz`: `350.66 → 7.20 us` (**`-97.9%`**, 48.7×, `145.75 GB/s`) / `169.14 → 158.96 us` (**`-6.0%`**, `6.60 GB/s`)
    - `raw`: `10.54 → 10.55 us` (`+0.1% ~`) / `256.78 → 71.71 us` (**`-72.1%`**, 3.58×, `14.62 GB/s`)
    - `radix_nibble16`: `20.97 → 20.98 us` (`+0.0% ~`) / `1.23 ms → 346.58 us` (**`-71.8%`**, 3.55×, `3.03 GB/s`)
    - `direct_symbol`: `17.70 → 12.77 us` (**`-27.9%`**, `82.12 GB/s`) / `224.28 → 200.10 us` (**`-10.8%`**, `5.24 GB/s`)
    - `radix_skeleton`: `18.70 → 18.76 us` (`+0.3% ~`) / `134.62 → 111.02 us` (**`-17.5%`**, `9.44 GB/s`)
    - `delta16_symbol`: `60.72 → 60.67 us` (`-0.1% ~`) / `481.34 → 411.40 us` (**`-14.5%`**, `2.55 GB/s`)
    - `radix_multi_prefix`: `13.18 → 12.96 us` (**`-1.7%`**, `80.93 GB/s`) / `48.51 → 44.36 us` (**`-8.6%`**, `23.64 GB/s`)
    - `radix_radix64`: `25.12 → 25.15 us` (`+0.1% ~`) / `113.72 → 109.74 us` (**`-3.5%`**, `9.56 GB/s`)
    - `whole_dict`: `8.51 → 8.48 us` (`-0.4% ~`) / `10.02 → 10.21 us` (`+1.9%`, 190 ns compile overhead on tiny dict)

---

### 8. `Delta16` Compressed-Domain Scans
- **Files:** `crates/frse/src/page/filter/delta16.rs`, `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/page/filter/contains.rs`, `crates/frse/src/codecs/symbol/query.rs`, `crates/frse/src/codecs/symbol/mod.rs`
- **Status:** Done
- **Baseline (`item8-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to sandboxed `ps`):**
  - `eq/delta16_symbol`: `29.36 GB/s (35.71 us)` | `eq_ci`: `28.88 GB/s (36.31 us)` | `ne`: `29.48 GB/s (35.57 us)`
  - `in_small/delta16_symbol`: `6.17 GB/s (169.93 us)` | `in_large`: `5.77 GB/s (181.87 us)`
  - `ends_with/delta16_symbol`: `19.92 GB/s (52.64 us)` | `starts_with`: `21.99 GB/s (47.70 us)`
  - `range_lt/delta16_symbol`: `16.62 GB/s (63.08 us)` | `range_between`: `14.44 GB/s (72.64 us)`
  - `like_simple/delta16_symbol`: `17.29 GB/s (60.65 us)` | `like_complex`: `2.57 GB/s (408.64 us)`
  - `contains_short/delta16_symbol`: `5.40 GB/s (194.19 us)` | `contains_long`: `3.62 GB/s (289.56 us)`
- **Profile / Hotspots:**
  - `eq` / `starts_with` / `range_between`: unpacked `ROW_LENS`, `PREFIX_LENS`, and `TOK_LENS` unconditionally per 64-row group, called `early_exit_lcp` / `early_exit_compare_lcp` (hitting `_platform_memcmp` + `lcp_len`) on every quarter anchor row, and iterated all 15 trailing lanes scalarly even when every trailing lane inherited row 0's outcome.
  - `ends_with`: `52.5%` in `filter_ends_with_delta16_symbol::<false>` branching on `SymbolWidth::U8` vs `U12` per lane and unpacking both `ROW_LENS` and `PREFIX_LENS` on every group even when the suffix tokens alone decided `Match`/`Mismatch`.
  - `in_small` & `in_large`: `60.7%` / `69.0%` decoding entire quarters (`scan_delta16_symbol_padded` or tiled decode) whenever any single lane survived length/tail filters, with zero quarter-level prefix rejection.
  - `contains_short` & `contains_long`: `59.6%` / `39.5%` in `scan_delta16_nfa_quarter` stepping `step_tokens_prefix` byte-by-byte across `0..nplen` (including bytes below `min(plen[1..q_len])` never read by any later row), re-dispatching `SymbolWidth`/`U12` tier per row, plus `14%` `_platform_memmove`/`_platform_memset` in `contains_long` verification (`RowMatcher::scan_delta16_word` + `decode_random_access_tokens::<true>`).
- **Assembly Findings:**
  - `filter_ends_with_delta16_symbol::<false>`: `2252 instr, 438 branches, 59 calls, 519 loads` → `1571 instr, 212 branches, 50 calls, 306 loads` (**-30% instr, -52% branches, -41% loads**).
  - `dispatch_prefix_delta16`: `5906 instr, 898 branches, 159 calls, 1077 loads` → `3926 instr, 551 branches, 146 calls, 747 loads` (**-34% instr, -39% branches, -31% loads**).
- **Changes & Verified Delta (`item8-ab`, 6 rounds paired A/B vs `item8-before`):**
  - Added 1-byte-per-symbol first-token lookup tables (`build_prefix_tok0_lcp`, `build_range_tok0_ord_lcp`, `build_in_tok0_max_lcp`), LCP-tracked zero-`memcmp` binary search (`max_lcp_in_sorted`), `SuffixMatch` (`early_exit_ends_with_status`), and `short_slice_eq` in `early_exit_compare_lcp`/`early_exit_lcp` (`codecs/symbol/query.rs`).
  - Added `fearless_simd` `u32x4` `quarter_min_plen_tail` quarter-wide accept/reject fast paths, hoisted `SymbolWidth::U8` vs `U12`, and `unpack_group_and_filter_len` group skipping for `Delta16` `eq`/`eq_ci`/`ne`/`starts_with`/`range_lt`/`range_between` (`page/filter/delta16.rs`).
  - Rewrote `filter_ends_with_delta16_symbol` to hoist `SymbolWidth`, scan last-token `Verdict`s + `early_exit_ends_with_status` without unpacking `ROW_LENS` or `PREFIX_LENS` unless `SuffixMatch::NeedPrefix` (or 0-token row) occurs (`page/filter/delta16.rs`).
  - Rewrote `filter_in_delta16_symbol` to strip `const_prefix`, reject whole 16-row quarters via `tok0_max_lcp` and row-0 `max_lcp_in_sorted` + `quarter_min_plen_tail` without decoding trailing rows (`page/filter/eq_in.rs`).
  - Added `PHRASE_HAS_FIRST_BYTE_BIT` (bit 57 of `nfa_masks`), homomorphic `NfaFilter::step` fast-stepping below `min_read_pos` with quarter-wide early accept, `dirty_hi` zero-write elision, hoisted `U8`/`U12` tier dispatch, and padded `scan_delta16_symbol_padded` verification for `Delta16 + Symbol` `contains` (`codecs/symbol/query.rs`, `page/filter/contains.rs`).
  - **Paired A/B deltas vs `item8-before`:**
    - `eq/delta16_symbol`: `35.71 → 10.87 us` (**`-69.6%`**, 3.29×, `96.45 GB/s`)
    - `ne/delta16_symbol`: `35.57 → 10.89 us` (**`-69.4%`**, 3.27×, `96.32 GB/s`)
    - `eq_ci/delta16_symbol`: `36.31 → 11.66 us` (**`-67.9%`**, 3.11×, `89.97 GB/s`)
    - `in_small/delta16_symbol`: `169.93 → 61.30 us` (**`-63.9%`**, 2.77×, `17.11 GB/s`)
    - `ends_with/delta16_symbol`: `52.64 → 23.44 us` (**`-55.5%`**, 2.25×, `44.74 GB/s`)
    - `range_lt/delta16_symbol`: `63.08 → 30.55 us` (**`-51.6%`**, 2.06×, `34.32 GB/s`)
    - `range_between/delta16_symbol`: `72.64 → 36.11 us` (**`-50.3%`**, 2.01×, `29.04 GB/s`)
    - `like_simple/delta16_symbol`: `60.65 → 32.15 us` (**`-47.0%`**, 1.89×, `32.62 GB/s`)
    - `starts_with/delta16_symbol`: `47.70 → 26.92 us` (**`-43.6%`**, 1.77×, `38.96 GB/s`)
    - `contains_long/delta16_symbol`: `289.56 → 191.56 us` (**`-33.8%`**, 1.51×, `5.47 GB/s`)
    - `contains_short/delta16_symbol`: `194.19 → 144.71 us` (**`-25.5%`**, 1.34×, `7.25 GB/s`)
    - `in_large/delta16_symbol`: `181.87 → 144.42 us` (**`-20.6%`**, 1.26×, `7.26 GB/s`)
    - `like_complex/delta16_symbol`: `408.64 → 345.47 us` (**`-15.5%`**, 1.18×, `3.04 GB/s`)

---

### 9. `Radix` Compressed-Domain Scans & SIMD Primitives
- **Files:** `crates/frse/src/codecs/radix/query.rs`, `crates/frse/src/codecs/radix/mod.rs`, `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/page/filter/fallback.rs`, `crates/frse/src/page/filter/like.rs`
- **Status:** Done
- **Baseline (`item9-r64-ab.a`, `item9-n16-ab.a`, `item9-skel-ab.a`, `item9-rmp-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to macOS `StorageManagementService` / `ApplicationsStorageExtension`):**
  - `like_complex/radix_nibble16`: `2.93 GB/s (357.62 us)` | `radix_skeleton`: `8.94 GB/s (117.25 us)` | `radix_radix64`: `9.50 GB/s (110.40 us)` | `radix_multi_prefix`: `22.25 GB/s (47.12 us)`
  - `contains_long/radix_radix64`: `12.05 GB/s (87.05 us)` | `contains_short/radix_radix64`: `12.08 GB/s (86.78 us)` | `contains_short/radix_skeleton`: `34.58 GB/s (30.32 us)`
  - `in_large/radix_multi_prefix`: `12.32 GB/s (85.14 us)` | `in_small/radix_multi_prefix`: `29.38 GB/s (35.69 us)`
  - `eq_ci/radix_radix64`: `20.12 GB/s (52.12 us)` | `starts_with/radix_radix64`: `39.35 GB/s (26.65 us)` | `ends_with/radix_radix64`: `41.95 GB/s (24.99 us)`
  - `in_large/radix_radix64`: `22.94 GB/s (45.71 us)` | `radix_nibble16`: `30.92 GB/s (33.92 us)` | `radix_skeleton`: `33.50 GB/s (31.30 us)`
- **Profile / Hotspots:**
  - `contains_short/radix_radix64`: `87.4%` `scan_radix64_digits_flat_const_len` + `10.5%` `verify_radix64_digit_block` (unpacking all 64 6-bit digits via `Radix64Unpack` `tbl`+shifts+`concat_swizzle` per 48B chunk).
  - `like_complex/radix_nibble16` (`%de_d%ef%`): `51.8%` `SimdLikeMatcher::matches` + `35.5%` `filter_radix` + `8.3%` `compute_group_spans` (2-byte literals `"de"`/`"ef"` bypassed `NibbleNeedleSimd`, decoding 100% of rows).
  - `like_complex/radix_skeleton` (`%-%-%-a_c-%`): `43.3%` `scan_direct_skeleton_const_len` + `25.0%` `compute_group_spans` + `13.8%` `SimdLikeMatcher::matches` + `9.8%` `filter_radix`.
  - `in_large/radix_multi_prefix`: `86.6%` `try_scan_in_rmp_radix_const_len` + `7.6%` `MiniBlockIdsView` (indexing `sets[id_buf[lane]]` per row without hoisting `scan_const_stride_64`).
  - `eq_ci/radix_radix64`: `73.4%` `scan_fixed_stride_ambiguous_ci_groups` + `7.1%` `clean_row_starts_with_case::<true>` (per-row `RadixFirstProbe::probe` enum dispatch + 6-bit 1-digit check leaving 3.1% undecided).
  - `contains_short/radix_skeleton`: `98.2%` `scan_direct_skeleton_const_len` (3-alignment `u128` short-circuit `||` checks spilling 12 64-bit constants).
- **Assembly Findings:**
  - Initial 4-phase direct-compare `Radix64NeedleSimd` inlined into `scan_radix64_packed_flat_const_len` emitted a `sub sp, sp, #720` stack frame spilling 8 NEON pattern registers per iteration (`55 us`); replacing it with a 5-register 2-nibble-LUT `Radix64NeedleSimd` (`#[inline(never)] find_candidate_byte` + `#[cold] first_nonzero_in_64`) eliminated the spills and cut runtime to `43 us` (`-50.6%` vs baseline).
- **Changes & Verified Delta (`item9-{r64,n16,skel,rmp}-ab`, 6 rounds paired A/B vs `item9-before`):**
  - Added 4-phase 2-nibble-LUT `Radix64NeedleSimd` (`codecs/radix/query.rs`) scanning raw packed bytes for `needle.len() >= 3` across **any** `res_len` (not just `res_len % 4 == 0`), keeping exact `scan_radix64_len2_flat_const_len` for 2-byte needles on `res_len % 4 == 0`.
  - Added exact 2-byte SIMD matching (`NibbleNeedleSimd::contains_len2_simd` in `codecs/radix/query.rs`) and re-enabled 2-byte `Nibble16` `Contains` prefiltering in `like_prefilter_worthwhile` (`page/filter/like.rs`).
  - Added 4-way unrolled branchless `scan_fixed_stride_cand_groups`: 2-digit (`<= 4`-value `row[0]` + `row[1] & 0x0F`) `Radix64` ambiguous ASCII-CI `eq` and 2-byte (`u16`) exact-prefix/suffix `starts_with` & `ends_with` fast paths for clean constant-length `Radix64` and `Nibble16` (`page/filter/radix.rs`).
  - Added branchless half-`u64` specialized `try_scan_fixed_stride_skeleton_halves` + 4-way unrolled `as_chunks::<64>()` in `scan_fixed_stride_skeleton_u128` (`page/filter/radix.rs`).
  - Added combined-tail `PackedNeedleSet` (`scan_in_rmp_const_len_combined` in `page/filter/eq_in.rs`) for `RadixMultiPrefix` `in_values` when `> 25%` of prefixes match, hoisting `scan_const_stride_64` and unpacking prefix IDs only on hitting groups.
  - Added clean constant-length fixed-stride `try_scan_radix_const_len` in `FramedScan::filter_radix` (`page/filter/fallback.rs`), skipping `ROW_LENS` unpacking and `compute_group_spans` during decoded `like_complex` verification.
  - **Paired A/B deltas vs `item9-before` (zero regressions across all 52 `radix_*` benchmarks):**
    - `like_complex/radix_nibble16`: `357.62 → 81.74 us` (**`-77.1%`**, 4.38×, `12.83 GB/s`)
    - `in_large/radix_multi_prefix`: `85.14 → 32.51 us` (**`-61.8%`**, 2.62×, `32.25 GB/s`)
    - `like_complex/radix_multi_prefix`: `47.12 → 18.52 us` (**`-60.7%`**, 2.54×, `56.61 GB/s`)
    - `eq_ci/radix_radix64`: `52.12 → 24.42 us` (**`-53.1%`**, 2.13×, `42.94 GB/s`)
    - `in_small/radix_multi_prefix`: `35.69 → 16.93 us` (**`-52.6%`**, 2.11×, `61.92 GB/s`)
    - `contains_long/radix_radix64`: `87.05 → 43.04 us` (**`-50.6%`**, 2.02×, `24.37 GB/s`)
    - `ends_with/radix_radix64`: `24.99 → 12.39 us` (**`-50.4%`**, 2.02×, `84.64 GB/s`)
    - `contains_short/radix_radix64`: `86.78 → 43.31 us` (**`-50.1%`**, 2.00×, `24.21 GB/s`)
    - `like_complex/radix_skeleton`: `117.25 → 63.14 us` (**`-46.1%`**, 1.86×, `16.61 GB/s`)
    - `starts_with/radix_radix64`: `26.65 → 14.92 us` (**`-44.0%`**, 1.79×, `70.27 GB/s`)
    - `contains_short/radix_skeleton`: `30.32 → 19.53 us` (**`-35.6%`**, 1.55×, `53.69 GB/s`)
    - `like_complex/radix_radix64`: `110.40 → 93.50 us` (**`-15.3%`**, 1.18×, `11.21 GB/s`)
    - `like_simple/radix_multi_prefix`: `13.19 → 11.30 us` (**`-14.3%`**, `92.79 GB/s`)
    - `in_large/radix_{radix64,nibble16,skeleton}`: **`-14.1%`** / **`-11.9%`** / **`-10.9%`**
    - `starts_with/radix_nibble16`: `17.71 → 15.66 us` (**`-11.6%`**, `66.97 GB/s`)

---

### 10. `Symbol` Codec Query Primitives (Verdicts, `NfaFilter`, `U8`/`U12`)
- **Files:** `crates/frse/src/codecs/symbol/query.rs`, `crates/frse/src/codecs/symbol/decode.rs`, `crates/frse/src/page/filter/contains.rs`, `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/page/filter/scan.rs`, `crates/frse/src/page/filter/prefix_suffix.rs`
- **Status:** Done
- **Baseline (`item10-ab.a`, `item10-scope-ab.a`, `item10-d16-ab4.a`, 6 rounds paired A/B, `--allow-noisy` due to macOS background daemons / sandboxed `ps`):**
  - `contains_short/direct_symbol`: `10.83 GB/s (96.81 us)` | `contains_long`: `7.14 GB/s (146.82 us)`
  - `scope/selection_mask_50pct_contains`: `12.76 GB/s (82.21 us)` | `scope/row_range_unaligned_eq`: `72.63 GB/s (14.44 us)`
  - `like_complex/direct_symbol`: `5.17 GB/s (202.66 us)` | `like_simple`: `81.70 GB/s (12.83 us)`
  - `in_large/direct_symbol`: `15.43 GB/s (67.94 us)` | `in_small`: `42.51 GB/s (24.67 us)`
  - `eq/direct_symbol`: `73.21 GB/s (14.32 us)` | `eq_ci`: `73.38 GB/s (14.29 us)` | `ne`: `72.98 GB/s (14.37 us)`
  - `starts_with/direct_symbol`: `82.03 GB/s (12.78 us)` | `ends_with`: `81.43 GB/s (12.88 us)`
  - `range_lt/direct_symbol`: `62.53 GB/s (16.77 us)` | `range_between`: `54.14 GB/s (19.37 us)`
  - `contains_short/delta16_symbol`: `7.31 GB/s (143.38 us)`
- **Profile / Hotspots:**
  - `contains_short/direct_symbol` (`82.5%`), `contains_long/direct_symbol` (`53.6%`), `like_complex/direct_symbol` (`53.3%`), and `scope/selection_mask_50pct_contains` (`78.2%`): dominated by `<NfaFilter>::scan_tokens_find`, which dynamically dispatched `SymbolWidth` + `U12` tier on every group/row call and triggered `START_EMIT` on common first bytes (e.g., `'"'` in `"status":500` occurring every 3–5 JSON tokens, defeating forward `start_flags` chunk-skipping).
  - `in_large/direct_symbol`: `22.8%` `filter_in_direct_symbol::{closure#3}` + `20.1%` `filter_in_values` + `14.8%` `SymbolTable::decode_head16` (per-row `SymbolWidth` + `dispatch_u12_tier!` + re-reading token 0).
  - `eq/direct_symbol`: `30.7%` `util::wire` (`ROW_LENS` + `TOK_LENS` unpacking) + `13.9%` `unpack_group_tok_offsets` + `13.3%` `filter_eq_direct_residual` (unhoisted `SymbolWidth` in `scan_direct_symbol_verdicts`).
- **Assembly Findings:**
  - Baseline `<NfaFilter>::scan_tokens_find` (`1,821` instructions, `310` branches) dispatched `SymbolWidth` + `U12` tier per call. Replacing it in production with width/tier-hoisted `<NfaFilter>::scan_u8_find_simd::<Neon>` (`1,870` bytes across `One`/`Two`/`Four`/`Bitset` specialized 32B/16B SIMD loops) and out-of-line `<NfaFilter>::verify_u8_anchor` (`146` bytes) / `<NfaFilter>::verify_u12_anchor::<N>` (`161–171` bytes) kept the 32B SIMD anchor-skip loop spill-free and branch-light.
  - Keeping `scan_u8_find` and `scan_u12_tier_short_find` separate for short `Delta16` per-row tails preserved branchless 4/2/1-token execution with zero regression on `delta16_symbol`.
- **Changes & Verified Delta (`item10-ab`, `item10-scope-ab`, `item10-d16-ab4`, 6 rounds paired A/B vs `item10-before`):**
  - Added rarest-position anchor selection (`nfa_cover_mask` + `populate_nfa_anchors`, packing `ANCHOR_FLAG` into `start_flags` bit 2 and building `u8_anchor_bitset`/`u8_anchors`) to `NfaFilter` (`codecs/symbol/query.rs`), pruning impossible patterns when any position has 0 covering symbols.
  - Added `U8NfaSimd` (`One`/`Two`/`Four` `simd_eq` + 256-bit `concat_swizzle_dyn`/`swizzle_dyn` `Bitset`) with 32B/16B + overlapping-16B-tail `scan_u8_find_simd` and aligned 8-token (12B) `scan_u12_tier_aligned8`, plus out-of-line `[anchor - k .. anchor + m - k)` window verifiers with early exit on `pos >= anchor_idx && state == 0`.
  - Hoisted `SymbolWidth` (`U8NfaSimd` / `dispatch_u12_tier!`) outside the group loop in `run_direct_nfa_group_loop` (`page/filter/contains.rs`), added exact-token intra-row proof (`hit_tok >= toks.start + pattern_len - 1 || is_start_hit`), and raised dense-group bailout from 4 to 16 hits.
  - Added width-hoisted `scan_symbol_eq_verdicts` (retaining `ROW_LENS` `LenRange::exact` prefilter) and `scan_in_direct_symbol_width` + `SymbolTable::decode_head16_from_first::<IS_U8>` (`codecs/symbol/decode.rs`, `page/filter/eq_in.rs`), deleting dead `decode_head16`, `decode_head16_u12`, and `TokenProbe` (`page/filter/scan.rs`, `prefix_suffix.rs`).
  - **Paired A/B deltas vs `item10-before` (zero regressions across all 13 `direct_symbol`, 5 `scope`, and `delta16_symbol` benchmarks):**
    - `contains_short/direct_symbol`: `96.81 → 46.55 us` (**`-51.9%`**, 2.08×, `22.53 GB/s`)
    - `scope/selection_mask_50pct_contains`: `82.21 → 41.70 us` (**`-49.3%`**, 1.97×, `25.15 GB/s`)
    - `like_complex/direct_symbol`: `202.66 → 152.59 us` (**`-24.7%`**, 1.33×, `6.87 GB/s`)
    - `in_large/direct_symbol`: `67.94 → 56.12 us` (**`-17.4%`**, 1.21×, `18.69 GB/s`)
    - `in_small/direct_symbol`: `24.67 → 22.72 us` (**`-7.9%`**, `46.16 GB/s`)
    - `contains_long/direct_symbol`: `146.82 → 137.99 us` (**`-6.0%`**, `7.60 GB/s`)
    - `scope/row_range_unaligned_eq`: `14.44 → 14.15 us` (**`-2.0%`**, `74.08 GB/s`)
    - `ne/direct_symbol`: `14.37 → 14.11 us` (**`-1.8%`**, `74.31 GB/s`) | `eq`: `14.32 → 14.11 us` (`-1.5% ~`) | `eq_ci`: `14.29 → 14.14 us` (`-1.0% ~`)
    - `contains_short/delta16_symbol`: `143.38 → 148.15 us` (`+3.3% ~`, noise floor)

---

### 11. Decoded Fallback & `RowLz` / `Raw` Scanners
- **Files:** `crates/frse/src/page/filter/fallback.rs`, `crates/frse/src/codecs/row_lz.rs`, `crates/frse/src/page/filter/{contains,eq_in,like}.rs`, `crates/frse/src/util/bytes.rs`
- **Status:** Done
- **Baseline (`item11-rowlz-ab.a`, `item11-raw-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to macOS `StorageManagementService` / `ApplicationsStorageExtension`):**
  - `contains_long/row_lz`: `16.52 GB/s (63.51 us)` | `contains_short`: `68.03 GB/s (15.43 us)`
  - `like_complex/row_lz`: `23.37 GB/s (44.91 us)` | `like_simple`: `143.23 GB/s (7.33 us)`
  - `in_large/row_lz`: `40.19 GB/s (26.11 us)` | `in_small`: `187.43 GB/s (5.60 us)`
  - `ends_with/row_lz`: `147.76 GB/s (7.10 us)` | `starts_with`: `825.22 GB/s (1.27 us)`
  - `eq/row_lz`: `615.90 GB/s (1.70 us)` | `range_between`: `295.58 GB/s (3.55 us)` | `range_lt`: `367.11 GB/s (2.86 us)`
  - `like_complex/raw`: `14.38 GB/s (72.90 us)` | `like_simple`: `97.72 GB/s (10.73 us)`
  - `in_large/raw`: `35.67 GB/s (29.40 us)` | `in_small`: `39.70 GB/s (26.42 us)`
  - `contains_short/raw`: `50.48 GB/s (20.77 us)` | `contains_long`: `52.46 GB/s (19.99 us)`
  - `eq/raw`: `114.46 GB/s (9.16 us)` | `range_between`: `93.17 GB/s (11.25 us)`
- **Profile / Hotspots:**
  - `contains_long/row_lz` (benchmark fixture encodes to `Direct + Symbol` with ~481 × 2.2 KB rows): `65.7%` in `<FramedScan>::run_direct_nfa_group_loop_verified::<Neon, false>::{closure#0}` — `scan_u8_find_simd` returned the exact hitting token `hit_tok`, which was discarded before decoding the entire ~2.2 KB row (~700 tokens) to verify a 35-byte needle.
  - `like_complex/raw` (`%a_b%c%` on 48B random non-ASCII rows): `48.6%` `filter_contains_direct` + `14.7%` `find_single_in_block64` + `13.8%` `filter_contains_rows_simd` + `16.9%` `like_tokens_match::<false>`. Single-byte `Contains("a")` exited `find_single` on ~22% of 64B blocks (~3,735 times), calling `#[cold] find_single_in_block64` (re-loading 64B), dividing by 48 (`udiv`), and restarting the loop; then `run_like_prefilters` stopped before `Contains("c")` at `hits * 32 < total_rows`, sending 639 non-ASCII rows to slow UTF-8 `like_tokens_match`.
  - `in_small/raw`: `99.1%` in `<FramedScan>::filter_rows::<filter_rows_needle_set<false>::{closure#1}>` running per-row `set.may_match_len(row.len())` and `row.get(pos..)?.first_chunk::<8>()?` on constant-48B rows.
  - `fallback.rs` & `codecs/row_lz.rs`: `RowMatcher::{scan_direct_word, scan_delta16_word}` and `filter_{eq,starts_with,between}_direct_row_lz` called `row_buf.resize(rlen, 0)` (`_bzero`) per row; `filter_row_lz` unpacked `comp_offs` even when `len_range` eliminated all rows and decoded without 16B tail headroom.
- **Assembly Findings:**
  - `filter_rows_needle_set` generated 41 monomorphizations across `filter_rows` (`4,991` lines), `filter_symbol` (`~8.5 KB` × 10), `filter_radix` (`~7.5 KB` × 10), and `filter_delta16_symbol_tiled_in_place` (`~19k` instr × 10). Routing `Fast8Prefilter` exclusively through `Direct + Raw` (`filter_raw_const_len_needle_set` / `try_filter_direct_raw_nocp`) eliminated 8 of 10 `filter_delta16_symbol_tiled_in_place` monomorphizations (~150k instructions removed) and hoisted `pos` and `may_match_len` out of `const_len` `Raw` loops.
- **Changes & Verified Delta (`item11-rowlz-ab`, `item11-raw-ab`, 6 rounds paired A/B vs `item11-before`):**
  - Added `ROW_LZ_DECODE_PAD` (`16`) + `RowLzPayloadView::decode_span_padded` (`codecs/row_lz.rs`), monotonic `row_buf` sizing (eliminating per-row `_bzero`) in `RowMatcher::{scan_direct_word, scan_delta16_word}` and `filter_{eq,starts_with,between}_direct_row_lz`, plus `scan_direct_row_lz_word` with `unpack_group_and_filter_len` and one-time `const_prefix` copy (`page/filter/fallback.rs`).
  - Routed `Fast8Prefilter` in `filter_rows_needle_set` (`page/filter/eq_in.rs`) through `filter_raw_const_len_needle_set` / `scan_raw_const_len_pred` (hoisting `may_match_len` and `pos`, removing per-row `Option` checks) and `try_filter_direct_raw_nocp`, collapsing non-`Raw` fallback to a single `filter_rows` monomorphization.
  - Added continuous 64B NEON `SimdSubstringScanner::scan_single_blocks64` (`util/bytes.rs`) + `scan_contains_direct_raw_const_single` (`page/filter/contains.rs`) with incremental `cur_row`/`cur_row_end` tracking (zero `udiv`, zero loop restarts, in-chunk intra-row bitmask skipping), and kept selective `Contains` prefilters active on plain non-ASCII `Direct + Raw` in `run_like_prefilters` (`page/filter/like.rs`).
  - Added local-window NFA verification in `run_direct_nfa_group_loop_verified` (`page/filter/contains.rs`): passes `hit_tok` into `verify_row`, decodes only `[hit_tok - nlen .. hit_tok + 1 + nlen]` first on long rows (`toks.len() > 2 * nlen + 1`, accounting for `has_long_prefixes()`), short-circuiting on match and falling back to full-row decode on miss.
  - **Paired A/B deltas vs `item11-before` (zero regressions across all 26 `row_lz` + `raw` benchmarks):**
    - `contains_long/row_lz`: `63.51 → 34.83 us` (**`-45.2%`**, 1.82×, `30.13 GB/s`)
    - `in_small/raw`: `26.42 → 16.57 us` (**`-37.3%`**, 1.59×, `63.29 GB/s`)
    - `like_complex/raw`: `72.90 → 46.38 us` (**`-36.4%`**, 1.57×, `22.61 GB/s`)
    - `in_large/raw`: `29.40 → 23.71 us` (**`-19.4%`**, 1.24×, `44.22 GB/s`)
    - `range_between/raw`: `11.25 → 10.14 us` (**`-9.9%`**, `103.44 GB/s`)
    - `contains_short/raw`: `20.77 → 20.30 us` (**`-2.3%`**, `51.66 GB/s`)
    - Remaining `row_lz` and `raw` benchmarks: noise floor (`-1.9%` to `+1.5% ~`)

---

### 12. Page-Level Pruning (`PagePruner`) & `compute_min_max`
- **Files:** `crates/frse/src/page/prune.rs`, `crates/frse/src/page/repr.rs`, `crates/frse/src/page/pattern.rs`, `crates/frse/src/codecs/symbol/{mod,query}.rs`, `crates/frse/src/util/{indexed_packed,wire,bytes}.rs`
- **Status:** Done
- **Baseline (`item12-ab.a`, 6 rounds paired A/B, `--allow-noisy` due to sandboxed `ps` / macOS daemons):**
  - `prune/direct_symbol_might_contain_like`: `391.8 ns`
  - `prune/whole_dict_might_contain_range`: `575.5 ns`
  - `prune/direct_symbol_might_contain`: `192.3 ns`
  - `prune/whole_dict_might_contain_hit`: `210.7 ns`
  - `prune/whole_dict_might_contain_miss`: `150.6 ns`
- **Profile / Hotspots:**
  - `prune/direct_symbol_might_contain`: `51.7%` `_platform_memcmp` + `6.8%` `DYLD-STUB$$memcmp` + `33.8%` `framed_body_might_match` — `symbol_any_first_token_matches` called `bl _memcmp` on every symbol (`0..symbol_count()`) without first-byte filtering, and `with_page_symbol_table` inlined its cold cache-miss/reload path (`sub sp, sp, #608`).
  - `prune/direct_symbol_might_contain_like`: `35.7%` `_platform_memcmp` (3× `with_page_symbol_table` full `SYMBOL_TABLE` comparisons, once per literal segment) + `24.8%` heap allocator (`_xzm_free`, `xzm_realloc`, `_xzm_xzone_malloc`, `RawVecInner::finish_grow`) + `11.3%` `LikePattern::parse` / `build_prefilters` allocating `Vec<Vec<u8>>` and `Vec<LikePreFilter>` on every call.
  - `prune/whole_dict_might_contain_{hit,miss,range}`: `32.9–46.0%` `frse::util::wire` (`unpack_deltas_checked` 16.7–28.5%, `unpack_group_checked` 9.3–12.6%, `parse_group` 3.6–5.1%) + `31.0–32.2%` `frse::page::repr` (`unpack_group_tok_offsets` 8.7–13.7%, `sorted_bsearch_delta16_symbol` 6.3–12.7%) + `12.7–19.4%` out-of-line `SymbolTable::early_exit_compare_lcp::{closure#0}` + `5.0%` `lcp_len`. `might_contain_range` ran two separate `sorted_binary_search` calls (re-opening `SYMBOL_TABLE`, `ROW_LENS`, `TOK_COUNTS`, and `PREFIX_LENS` twice), `IndexedPackedU32::value_at(0)` unpacked all 64 elements just to read lane 0, and `unpack_group_checked` re-ran a 64-element canonicality scan on already-validated views.
- **Assembly Findings:**
  - `framed_body_might_match` dropped from `568 instr, 77 branches, 34 calls, 121 loads, 92 stores` (`sub sp, sp, #608`) to `381 instr, 56 branches, 26 calls, 83 loads, 46 stores` (`sub sp, sp, #416`, `-33%` instructions, `-50%` stores) after moving `with_page_symbol_table`'s cold reload path into `#[cold] #[inline(never)] reload_page_symbol_table` and replacing `symbol_any_first_token_matches` with first-byte-filtered `SymbolTable::any_first_token_matches` (zero bounds checks, zero `memcmp`).
  - `read_dir_entry` in `util/indexed_packed.rs` previously emitted 8 separate bounds checks + 8 `ldrb` instructions; switching to `first_chunk::<8>()` collapsed it to a single bounds check.
  - `might_contain_like` eliminated `bl LikePattern::parse`, all heap allocations, and per-segment `might_contain_substring` calls.
- **Changes & Verified Delta (`item12-ab`, 6 rounds paired A/B vs `item12-before`):**
  - Added `O(1)` single-lane `read_group_lane` (`util/wire.rs`), single-chunk `read_dir_entry`, `O(1)` `IndexedPackedU32::value_at` and `lane == 0` `offset_and_len_at`, and `const VALIDATE: bool` parameterization on `unpack_group_checked`/`unpack_deltas_checked` (`util/indexed_packed.rs`, `util/wire.rs`) so already-validated views skip redundant 64-element canonicality scans.
  - Added single-search `FrsePage::{sorted_range_overlaps, sorted_prefix_overlaps}` (`page/repr.rs`) with `O(1)` unbounded-bound checks, `lane == 0` leader lookup without 64-element `tok_counts` unpacking, `Delta16` prefix-sharing algebra (`entry[start][..plen] == lo[..plen]`) avoiding a second binary search or prefix reconstruction, and group-cached `Direct+Raw` search.
  - Added `SymbolTable::any_first_token_matches` (`codecs/symbol/mod.rs`), inline `cmp_phrase_lcp` inside `SymbolTable::early_exit_compare_lcp` (`codecs/symbol/query.rs`), cold-split `with_page_symbol_table` (`page/repr.rs`), `ByteMask::union` (`util/bytes.rs`), and zero-allocation streaming `eval_like_prune` (`page/pattern.rs`) + single-open `framed_symbol_might_contain_like` (`page/prune.rs`).
  - Optimized `compute_min_max` (`page/prune.rs`) with `MinMaxTracker` 8-byte big-endian head fast-reject, 64-bit `validity_word` bit-iteration on `WholeDict`, zero-decode `Direct + Raw` scan, and token-0 compressed-domain `Direct + Symbol` scan (skipping row decode on >95% of rows).
  - **Paired A/B deltas vs `item12-before` (zero regressions across all 5 `prune/*` benchmarks):**
    - `prune/direct_symbol_might_contain_like`: `391.8 → 87.1 ns` (**`-77.8%`**, 4.50× faster)
    - `prune/whole_dict_might_contain_range`: `575.5 → 199.9 ns` (**`-65.3%`**, 2.88× faster)
    - `prune/direct_symbol_might_contain`: `192.3 → 88.6 ns` (**`-53.9%`**, 2.17× faster)
    - `prune/whole_dict_might_contain_hit`: `210.7 → 176.0 ns` (**`-16.5%`**, 1.20× faster)
    - `prune/whole_dict_might_contain_miss`: `150.6 → 126.9 ns` (**`-15.7%`**, 1.19× faster)
