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
| 3 | **`IN`-List Membership & `NeedleSet` (`in_values` small/large)** | `page/filter/eq_in.rs`, `page/filter/needle_set.rs` | `in_small/*`, `in_large/*` | `pending` | — | — | — |
| 4 | **Range Comparisons (`lt`, `le`, `gt`, `ge`, `between`)** | `page/filter/range.rs` | `range_lt/*`, `range_between/*` | `pending` | — | — | — |
| 5 | **Prefix & Suffix (`starts_with`, `ends_with`)** | `page/filter/prefix_suffix.rs` | `starts_with/*`, `ends_with/*` | `pending` | — | — | — |
| 6 | **Substring `contains` (short `<=16B` & long `>16B`)** | `page/filter/contains.rs` | `contains_short/*`, `contains_long/*` | `pending` | — | — | — |
| 7 | **SQL `LIKE` / `ILIKE` & Pattern Engine** | `page/filter/like.rs`, `page/pattern.rs` | `like_simple/*`, `like_complex/*` | `pending` | — | — | — |
| 8 | **`Delta16` Compressed-Domain Scans** | `page/filter/delta16.rs` | `*/delta16_symbol` | `pending` | — | — | — |
| 9 | **`Radix` Compressed-Domain Scans & SIMD Primitives** | `page/filter/radix.rs`, `codecs/radix/query.rs` | `*/radix_*` | `pending` | — | — | — |
| 10 | **`Symbol` Codec Query Primitives (Verdicts, `NfaFilter`, `U8`/`U12`)** | `codecs/symbol/query.rs` | `*/direct_symbol` | `pending` | — | — | — |
| 11 | **Decoded Fallback & `RowLz` / `Raw` Scanners** | `page/filter/fallback.rs` | `*/row_lz`, `*/raw` | `pending` | — | — | — |
| 12 | **Page-Level Pruning (`PagePruner`) & `compute_min_max`** | `page/prune.rs` | `prune/*` | `pending` | — | — | — |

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
- **Files:** `crates/frse/src/page/filter/eq_in.rs`, `crates/frse/src/page/filter/needle_set.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 4. Range Comparisons (`lt`, `le`, `gt`, `ge`, `between`)
- **Files:** `crates/frse/src/page/filter/range.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 5. Prefix & Suffix (`starts_with`, `ends_with`)
- **Files:** `crates/frse/src/page/filter/prefix_suffix.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 6. Substring `contains` (short `<=16B` & long `>16B`)
- **Files:** `crates/frse/src/page/filter/contains.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 7. SQL `LIKE` / `ILIKE` & Pattern Engine
- **Files:** `crates/frse/src/page/filter/like.rs`, `crates/frse/src/page/pattern.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 8. `Delta16` Compressed-Domain Scans
- **Files:** `crates/frse/src/page/filter/delta16.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 9. `Radix` Compressed-Domain Scans & SIMD Primitives
- **Files:** `crates/frse/src/page/filter/radix.rs`, `crates/frse/src/codecs/radix/query.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 10. `Symbol` Codec Query Primitives (Verdicts, `NfaFilter`, `U8`/`U12`)
- **Files:** `crates/frse/src/codecs/symbol/query.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 11. Decoded Fallback & `RowLz` / `Raw` Scanners
- **Files:** `crates/frse/src/page/filter/fallback.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

---

### 12. Page-Level Pruning (`PagePruner`) & `compute_min_max`
- **Files:** `crates/frse/src/page/prune.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_
