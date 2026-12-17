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
| 2 | **Equality & Inequality (`eq`, `eq_ci`, `ne`)** | `page/filter/eq_in.rs` | `eq/*`, `eq_ci/*`, `ne/*` | `pending` | — | — | — |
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
- **Files:** `crates/frse/src/page/filter/eq_in.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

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
