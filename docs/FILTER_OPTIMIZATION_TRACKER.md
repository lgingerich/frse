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
| 1 | **Scan infrastructure, Scope, `LenRange`, `is_null`/`is_not_null`** | `page/filter/mod.rs`, `page/filter/scan.rs` | `scope/*` | `pending` | — | — | — |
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
- **Files:** `crates/frse/src/page/filter/mod.rs`, `crates/frse/src/page/filter/scan.rs`
- **Status:** Pending
- **Baseline:** _TBD_
- **Profile / Hotspots:** _TBD_
- **Assembly Findings:** _TBD_
- **Changes & Verified Delta:** _TBD_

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
