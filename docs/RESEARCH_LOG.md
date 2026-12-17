# Research Log: Unified Portable-SIMD Columnar String Codec (`fearless_simd`)

> **Note:** Historical research log — originally developed under the working name `Vectra` (`VCT1`/`VCT2`), later renamed to **FRSE** (*Framed Residual String Encoding*).

Hardware: **Apple M3 Max** (`aarch64-apple-darwin`, 14 cores, 36 GB RAM)
Toolchain: `rustc 1.100.0`, `fearless_simd 1.3.0`, `#![deny(unsafe_code)]`, zero platform intrinsics.

---

## Phase 1: Hardware Speed-of-Light (`fearless_simd` Micro-Kernels) & Baseline Matrix

Verified exact NEON instruction lowering of `fearless_simd 1.3.0` (`Simd` generic kernels via `dispatch!(Level::new(), ...)`):
- `u8x16::swizzle_dyn` → `vqtbl1q_u8` (16-entry LUT, 16 parallel lookups)
- `u8x16::concat_swizzle_dyn` → `vqtbl2q_u8` (32-entry LUT, 16 parallel lookups)
- `u8x32::concat_swizzle_dyn` → `2× vqtbl4q_u8` (64-entry LUT, 32 parallel lookups)
- `u8x64::swizzle_dyn` → `4× vqtbl4q_u8` (64-entry LUT, 64 parallel lookups, zero-fill out-of-range)

Measured 4 MB buffer throughput on Apple M3 Max (`--release`, safe `fearless_simd` only):

| Micro-Kernel | Pure Throughput | Decode + SIMD Readback | Notes |
|---|---:|---:|---|
| `Swizzle16 (4B/code)` | **46.85 GB/s** | **40.75 GB/s** | 16-entry LUT + 4×4 `zip` transpose |
| `Swizzle64 (4B/code)` | **38.48 GB/s** | **27.95 GB/s** | 64-entry `u8x64` LUT + 4×4 `zip` transpose |
| `Nibble16 (2:1 hex/digits)` | **69.11 GB/s** | **42.52 GB/s** | 16-char alphabet unpack, 2.0× ratio |
| `Radix64 (1.33x b64)` | **14.34 GB/s** | **12.76 GB/s** | Initial unoptimized `u8x16` shift (upgraded to `u32x4` in Phase 3) |
| `memcpy (raw 1x)` | **84.55 GB/s** | — | Raw memory bandwidth reference |

### Baseline Matrix Highlights (1 MB blocks, Apple M3 Max):
- **FSST-8**: 1.9–6.5 GB/s decode+RB, 22–61 ns RA, weak on NaturalText (2.11×), UTF-8 (2.02×), UUIDs (1.30×).
- **OnPair16**: 1.8–9.7 GB/s decode+RB, 9–50 ns RA, strong on NaturalText (4.62×) & UTF-8 (4.37×), **expands on UUIDs (0.93× @ 1.82 GB/s)**.
- **RLE_DICT**: 33.87× on Enums (6.67 GB/s, 91 ns RA due to RLE scan), collapses to 0.88–1.36× everywhere else.
- **DELTA_BA**: 4.19× on SortedUrls (9.55 GB/s), **destroys RA (802–3,369 ns/op)**, collapses to 1.0× on unsorted data.
- **+ LZ4 / + Zstd(3)**: High bulk ratio, **destroys RA (1,490–41,235 ns/op)**, 1.2–9.7 GB/s decode (14.5 GB/s only when LZ4 stores uncompressed UUIDs at 0.91×).

---

## Phase 2: 3-Way Multi-Paradigm Prototyping Tournament

Implemented and byte-exact verified 3 architecturally distinct prototypes across all 8 regimes:
1. **`Proto1: FOQ-Swizzle`** — Fixed 4-byte non-overlapping output quanta + 2-bit tag stream + `u8x64` register LUT + Nibble16.
2. **`Proto2: SwizzlePack-VL`** — Variable-length 1..=4B register-resident `vqtbl4q` LUT + 4-code `vqtbl1q` SIMD compaction (`COMPACT_PERM[256]`) + per-row Nibble16/Raw bypass.
3. **`Proto3: HopFrame`** — Unified 1-hop Anchor Frame (`WholeDict` O(1) mini-blocks, `Stride8Prefix`, `MinedPrefix`) + Algebraic Radix (4/5/6-bit) + 1..=16B symbol engine.

### Key Empirical Findings & Root-Cause Bottleneck Diagnosis
| Metric / Regime | Proto1 (`FOQ`) | Proto2 (`SwizPack`) | Proto3 (`HopFrame`) | Best Non-Block Baseline |
|---|---:|---:|---:|---|
| `1_LowCardEnums` CF@64K / 1M | 2.31× / 2.33× | 2.41× / 2.50× | **23.09× / 37.20×** | RLE_DICT 15.19× / 33.87× |
| `2_SortedUrls` CF@64K / 1M | 2.24× / 1.94× | 1.93× / 1.72× | **6.18× / 5.39×** | DELTA_BA 4.17× / 4.19× |
| `3_UnsortedUrls` CF@64K / 1M | 1.78× / 1.82× | 1.67× / 1.70× | **4.45× / 4.82×** | OnPair16 2.64× / 3.43× |
| `4_JsonLogs` CF@64K / 1M | 1.80× / 1.88× | 1.75× / 1.78× | 2.98× / 3.04× | OnPair16 2.58× / 3.45× |
| `5_NaturalText` CF@64K / 1M | 1.73× / 1.80× | 1.61× / 1.64× | 2.30× / 2.36× | OnPair16 2.94× / 4.62× |
| `6_UuidsHashes` CF@64K / 1M | 1.22× / 1.22× | 1.34× / 1.36× | **1.51× / 1.37×** | FSST-8 1.29× / 1.30× |
| `7_Utf8Multibyte` CF@64K / 1M | 1.78× / 1.87× | 1.42× / 1.44× | **4.00× / 4.39×** | OnPair16 3.25× / 4.37× |
| `8_HeteroMix` CF@64K / 1M | 1.83× / 1.82× | 2.06× / 2.08× | **2.72× / 2.78×** | FSST-8 2.09× / 2.25× |
| Decode+RB Range (GB/s) | 1.19 – 3.59 | 2.02 – 8.36 | 1.75 – 6.93 | OnPair16 1.82 – 9.65 |

**Ruthless Post-Mortem — Why Decode Was 2–8 GB/s Instead of 7–16+ GB/s:**
1. **`Proto1: FOQ` (DISCARDED as primary text engine):** Fixed 4-byte alignment suffers phase-shift ratio loss (1.8× vs 4.6×), and heterogeneous tag runs fall into a 4-way mispredicted `match tag` branch every 4 bytes (1.2–2.2 GB/s).
2. **`Proto2: SwizzlePack-VL` (DISCARDED 4B cap, kept SIMD swizzle insight):** Max 4-byte symbols cap NaturalText/UTF-8 ratio at 1.4–1.7×.
3. **`Proto3: HopFrame` (WINNING STRUCTURAL BACKBONE — 4 specific bottlenecks resolved in Phase 3):**
   - **Bottleneck A (Escape branch & 254-sym cap):** Eliminated escape code completely with **Zero-Escape Dual-Width Phrase Engine (`Sym8` 256-entry + `Sym16Wide` 4K-entry, 1..=32B phrases)** and **4-Quarter Disjoint-Slice 4-Way ILP Decoding** using aligned power-of-2 `table16`/`table32` L1d slots.
   - **Bottleneck B (`WholeDict` decode only 7.4 GB/s):** Upgraded to O(1) mini-blocks (64 rows/mini-block: constant-run `Const`, 8-bit `RawU8`, 16-bit `RawU16`, or SIMD bit-packed) + compressed Anchor table → **18.88 GB/s pure / 16.11 GB/s Dec+RB / 18.4 ns RA** (5× faster RA and 2.4× faster Dec+RB than `RLE_DICT`).
   - **Bottleneck C (`6_UuidsHashes` mixed-alphabet dilution & scalar Radix64):** Added row-consistent alphabet discovery (`Nibble16`), **Skeleton-Template + Nibble16** for fixed-delimiter IDs (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` → **2.25×**), and pure `fearless_simd` `u32x4` + `u8x64::swizzle_dyn` `Radix64` with zero-tail masking → **1.76× CF, 11.58 GB/s pure, 10.38 GB/s Dec+RB, 12.5 ns RA** (beats Zstd3 on CF AND is 7.3× faster than Zstd3 / 5.7× faster than OnPair16!).
   - **Bottleneck D (Encoder speed & 32B phrase formation):** Replaced `Vec<Vec<...>>` with sparse-tracked O(n_syms) `rebuild_csr_fast` + progressive 5-round pair-merge budgets (`per_round_cap` scaled across 5 rounds so rounds 3–5 form 16B–32B phrases without exhausting the 4K symbol budget early).

---

## Phase 3 & 4: Flagship Synthesis (`VectraCodec`), Knobs, `WarehouseProfiler` & Polish

### Unified Self-Describing Architecture (`VCT1` Wire Format)
1. **1-Hop Anchor Frame (`crates/codec/src/block.rs`):**
   - `WholeDict`: Deduplicated unique strings stored in a compressed Anchor table + O(1) mini-block ID stream (`Const` / `BitPacked` / `RawU8` / `RawU16`).
   - `Stride8Prefix`: Every 8th row is an anchor; rows `i` share `lcp(row[i], anchor[i >> 3])` prefix bytes (strictly ≤ 1 hop → O(1) random access).
   - `MinedPrefix`: Top-`K` high-frequency prefixes (≥ 24B saving ≥ 20% bytes) mined for unsorted URL/log columns.
   - `Direct`: Zero anchor overhead when rows share no long prefixes.
2. **Dual-Engine Residual Layer (`crates/codec/src/sym_engine.rs`, `crates/codec/src/radix.rs`):**
   - **Algebraic `fearless_simd` Radix Engine**: `Nibble16` (`u8x16::swizzle_dyn` 2:1), `SkeletonTemplate` (fixed template + nibble payload, quarter-boundary safe), `Radix64` (`u32x4` unpack + `u8x64::swizzle_dyn`, 1.33×, zero-tail). Guarded so `SymDict::train` is only skipped when `nib_or_skel >= 40% && radix >= 85%` (never steals ASCII prose from phrase compression).
   - **Zero-Escape Dual-Width Phrase Engine**: `Sym8` (256 symbols, 1B codes) or `Sym16Wide` (up to 4,096 symbols, 2B codes or SIMD bit-packed codes at high `decode_vs_ratio`), 1..=32B phrases stored in 64-byte-aligned fixed-stride `table16`/`table32` L1d tables, decoded across 4 disjoint quarters (4-way ILP, zero branches, zero escape checks).
3. **First-Class Compressed-Domain Query Engine:**
   - `byte_len(row_id)` in O(1) via row-offset / anchor-prefix metadata.
   - `eq` / `row_eq` / `hash_row` / `filter_eq`: O(1) inline 8-byte prefix word (`prefix8`) + exact byte-length pre-filter + Anchor-table short-circuiting.
   - `cmp_rows` / `lt` / `gt` / `starts_with` / `filter_starts_with` / `filter_lt`: Vectorized `u64` big-endian `prefix8` comparison + O(1) first-token `PrefixState` / `LtState` lookup tables.
   - `contains` / `filter_contains`: **Homomorphic Compressed-Symbol Shift-And `NfaFilter`** (precomputes 1 `u64` state-transition summary per dictionary symbol; 100% exact for needles ≤ 16B with ZERO decoding; 4-way `(e0|e1|e2|e3)==0` fast-skip; `anc_pat_end` tracking ensures sound long-needle `> 16B` verification across anchor+residual boundaries; plus `nibble16_compressed_contains_simd` directly over packed nibble streams).
4. **Continuous Tunability (`CodecConfig`) & `WarehouseProfiler` (`crates/codec/src/profiler.rs`):**
   - 3 orthogonal knobs (`decode_vs_ratio`, `encode_effort`, `max_dict_bytes`) + 4 named presets (`FastestDecode`, `BalancedDefault`, `HighRatio`, `FastestIngest`).
   - `WarehouseProfiler::analyze` samples a column in **0.68–2.8 ms**, extracts cardinality, RLE run density, sorted/clustered LCP gain, hex/digit/UTF-8 ratios, length quantiles, and 4-gram entropy, and optionally emits a column-level shared `SeedDictionary` to amortize dictionary overhead across 64 KB pages.
5. **Verification & Strict Safety Audit:**
   - `rg "unsafe|core::arch|std::arch|asm!|global_asm!" crates/codec/src/` → **0 code occurrences** (`#![deny(unsafe_code)]` enforced by `rustc`).
   - `cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo test --release --all-targets` → **0 warnings, all test suites pass** (including 0B, 1B, 64KB, all-0x00, all-0xFF, multibyte UTF-8 splits, adversarial needles for `eq`/`cmp`/`starts_with`/`contains`, all 6 ablations, all 8 regimes × all presets, `WarehouseProfiler` + `SeedDictionary`, and official C++ FFI baseline roundtrip + search verification).

---

## Phase 5: Synthetic 8-Regime Benchmark Report (8.39 MB Columns, Apple M3 Max)

### Part 1: `VectraCodec::default()` vs In-House Baselines (64 KB & 1 MB Blocks)

> Space accounting is strictly honest: `compressed_bytes() == to_bytes().len()` including all headers, dictionaries, anchors, and row offsets. `Dec+RB` measures full decode immediately followed by a `fearless_simd` byte-checksum over the output buffer.

#### 1. `1_LowCardEnums` (168,120 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 3.88x | 4.00x | 747.1 | 6.34 | 6.47 | 21.9 |
| FSST-12/Opt | 2.51x | 3.28x | 22.7 | 6.76 | 6.30 | 15.0 |
| OnPair-4K | 3.56x | 4.06x | 792.4 | 10.62 | 9.65 | 8.1 |
| OnPair16 | 3.56x | 4.06x | 770.6 | 10.61 | 9.65 | 8.6 |
| RLE_DICT | 15.19x | 33.87x | 2301.7 | 7.11 | 6.67 | 91.4 |
| DELTA_BA | 7.81x | 7.86x | 2964.2 | 6.93 | 6.54 | 1613.3 |
| DELTA_LEN | 0.98x | 0.98x | 8507.0 | 35.37 | 26.41 | 400.2 |
| PLAIN+LZ4 | 8.65x | 8.97x | 3919.4 | 8.06 | 8.00 | 4319.0 |
| PLAIN+Zstd3 | 13.05x | 11.61x | 1867.3 | 5.70 | 5.52 | 10076.9 |
| FSST+LZ4 | 9.12x | 9.88x | 852.2 | 4.51 | 4.47 | 4063.5 |
| RLE_DICT+Zstd3 | 53.13x | 102.25x | 2058.1 | 6.13 | 5.73 | 4205.6 |
| DELTA_BA+Zstd3 | 49.53x | 72.29x | 2213.2 | 4.96 | 4.84 | 6075.6 |
| **Vectra::default()** | **24.48x** | **37.01x** | **1313.8** | **18.88** | **16.11** | **18.4** |

#### 2. `2_SortedUrls` (69,777 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 3.63x | 3.17x | 642.0 | 4.26 | 4.48 | 25.6 |
| FSST-12/Opt | 1.91x | 3.29x | 17.4 | 5.70 | 5.43 | 25.5 |
| OnPair-4K | 2.85x | 3.42x | 311.4 | 6.85 | 6.49 | 22.0 |
| OnPair16 | 2.85x | 3.42x | 303.0 | 6.91 | 6.35 | 20.4 |
| RLE_DICT | 0.96x | 0.95x | 1079.3 | 18.87 | 16.22 | 13.5 |
| DELTA_BA | 4.17x | 4.19x | 3110.5 | 10.47 | 9.55 | 1379.0 |
| DELTA_LEN | 0.99x | 0.99x | 19868.4 | 52.69 | 35.11 | 165.2 |
| PLAIN+LZ4 | 5.82x | 5.92x | 2370.8 | 10.04 | 9.65 | 4546.5 |
| PLAIN+Zstd3 | 8.92x | 8.40x | 1249.2 | 4.34 | 4.21 | 11008.5 |
| FSST+LZ4 | 6.58x | 6.90x | 575.2 | 3.69 | 3.55 | 1490.2 |
| RLE_DICT+Zstd3 | 9.73x | 9.18x | 589.6 | 3.35 | 3.26 | 12615.4 |
| DELTA_BA+Zstd3 | 12.43x | 12.58x | 1051.0 | 4.07 | 3.93 | 9517.9 |
| **Vectra::default()** | **6.97x** | **6.86x** | **373.6** | **7.70** | **7.28** | **20.5** |

#### 3. `3_UnsortedUrls` (69,766 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 2.62x | 2.70x | 533.4 | 3.99 | 3.87 | 34.8 |
| FSST-12/Opt | 1.60x | 3.28x | 17.1 | 5.56 | 5.21 | 25.8 |
| OnPair-4K | 2.64x | 3.43x | 262.7 | 6.66 | 6.24 | 22.1 |
| OnPair16 | 2.64x | 3.43x | 265.1 | 6.64 | 6.26 | 23.8 |
| RLE_DICT | 0.96x | 0.95x | 1141.4 | 17.92 | 14.97 | 10.6 |
| DELTA_BA | 1.15x | 1.15x | 6234.5 | 12.32 | 11.03 | 801.5 |
| DELTA_LEN | 0.99x | 0.99x | 22912.2 | 47.66 | 35.61 | 167.4 |
| PLAIN+LZ4 | 4.52x | 4.69x | 1702.8 | 6.25 | 6.03 | 6241.5 |
| PLAIN+Zstd3 | 6.75x | 7.05x | 1083.8 | 3.24 | 3.17 | 18540.2 |
| FSST+LZ4 | 5.06x | 5.63x | 457.2 | 3.15 | 3.08 | 3535.8 |
| RLE_DICT+Zstd3 | 6.99x | 7.51x | 524.6 | 2.66 | 2.59 | 20918.3 |
| DELTA_BA+Zstd3 | 8.49x | 8.86x | 1061.4 | 2.91 | 2.79 | 16491.7 |
| **Vectra::default()** | **5.12x** | **5.04x** | **286.8** | **6.95** | **6.57** | **22.7** |

#### 4. `4_JsonLogs` (44,360 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 2.52x | 2.57x | 502.6 | 4.04 | 3.86 | 52.9 |
| FSST-12/Opt | 1.58x | 3.19x | 14.4 | 5.76 | 5.44 | 34.3 |
| OnPair-4K | 2.58x | 3.45x | 168.8 | 7.10 | 6.67 | 29.2 |
| OnPair16 | 2.58x | 3.45x | 171.8 | 7.16 | 6.68 | 29.8 |
| RLE_DICT | 0.97x | 0.97x | 1827.1 | 25.24 | 20.37 | 12.0 |
| DELTA_BA | 1.13x | 1.13x | 11463.1 | 21.01 | 17.57 | 806.9 |
| DELTA_LEN | 0.99x | 0.99x | 31650.3 | 61.78 | 37.96 | 112.6 |
| PLAIN+LZ4 | 3.82x | 3.94x | 1504.3 | 5.21 | 5.10 | 7275.0 |
| PLAIN+Zstd3 | 6.03x | 6.48x | 863.8 | 3.00 | 2.93 | 20163.1 |
| FSST+LZ4 | 4.41x | 4.75x | 432.4 | 3.04 | 3.00 | 3880.6 |
| RLE_DICT+Zstd3 | 6.16x | 6.74x | 585.3 | 2.68 | 2.62 | 22541.9 |
| DELTA_BA+Zstd3 | 6.76x | 7.36x | 885.7 | 2.84 | 2.83 | 18787.7 |
| **Vectra::default()** | **3.77x** | **3.51x** | **224.5** | **9.04** | **8.16** | **39.0** |

#### 5. `5_NaturalText` (49,813 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 2.07x | 2.11x | 438.9 | 3.29 | 3.05 | 60.6 |
| FSST-12/Opt | 1.56x | 3.58x | 15.4 | 6.04 | 5.69 | 31.7 |
| OnPair-4K | 2.94x | 4.62x | 467.4 | 8.70 | 8.06 | 24.6 |
| OnPair16 | 2.94x | 4.62x | 469.1 | 8.78 | 8.09 | 23.9 |
| RLE_DICT | 0.97x | 0.97x | 1773.7 | 21.92 | 18.16 | 11.4 |
| DELTA_BA | 1.00x | 1.00x | 14197.1 | 19.63 | 16.62 | 851.0 |
| DELTA_LEN | 0.99x | 0.99x | 27685.5 | 59.89 | 37.31 | 126.5 |
| PLAIN+LZ4 | 6.80x | 7.58x | 2432.1 | 5.49 | 5.59 | 6594.6 |
| PLAIN+Zstd3 | 10.27x | 11.20x | 1540.4 | 4.42 | 4.26 | 14539.0 |
| FSST+LZ4 | 7.29x | 8.82x | 403.2 | 2.42 | 2.38 | 4160.8 |
| RLE_DICT+Zstd3 | 10.32x | 12.13x | 789.1 | 3.63 | 3.53 | 16051.7 |
| DELTA_BA+Zstd3 | 10.97x | 13.60x | 1330.7 | 3.88 | 3.76 | 14382.7 |
| **Vectra::default()** | **3.76x** | **4.96x** | **268.7** | **8.60** | **7.94** | **31.1** |

#### 6. `6_UuidsHashes` (202,951 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 1.29x | 1.30x | 295.6 | 1.92 | 1.89 | 30.7 |
| FSST-12/Opt | 0.96x | 1.18x | 19.8 | 1.96 | 1.97 | 28.6 |
| OnPair-4K | 0.80x | 0.88x | 71.4 | 1.80 | 1.79 | 32.1 |
| OnPair16 | 0.79x | 0.93x | 26.9 | 1.86 | 1.82 | 28.2 |
| RLE_DICT | 0.88x | 0.88x | 675.3 | 7.78 | 7.30 | 22.4 |
| DELTA_BA | 0.95x | 0.95x | 7681.9 | 8.33 | 7.91 | 3369.4 |
| DELTA_LEN | 0.98x | 0.98x | 9935.7 | 31.01 | 25.15 | 484.6 |
| PLAIN+LZ4 | 0.91x | 0.91x | 6493.4 | 15.82 | 14.50 | 2613.1 |
| PLAIN+Zstd3 | 1.35x | 1.41x | 350.4 | 1.42 | 1.43 | 37971.7 |
| FSST+LZ4 | 1.28x | 1.30x | 287.9 | 1.83 | 1.80 | 2739.0 |
| RLE_DICT+Zstd3 | 1.47x | 1.49x | 227.0 | 1.22 | 1.22 | 41234.8 |
| DELTA_BA+Zstd3 | 1.50x | 1.49x | 316.2 | 1.33 | 1.34 | 36718.3 |
| **Vectra::default()** | **1.75x** | **1.76x** | **1011.7** | **11.58** | **10.38** | **12.5** |

#### 7. `7_Utf8Multibyte` (62,347 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 1.98x | 2.02x | 477.4 | 3.18 | 3.11 | 52.4 |
| FSST-12/Opt | 1.63x | 3.59x | 16.6 | 6.20 | 5.87 | 29.3 |
| OnPair-4K | 3.25x | 4.37x | 545.6 | 8.38 | 7.76 | 25.5 |
| OnPair16 | 3.25x | 4.37x | 537.6 | 8.40 | 7.75 | 24.9 |
| RLE_DICT | 1.14x | 1.36x | 1922.7 | 19.15 | 15.99 | 16.0 |
| DELTA_BA | 1.00x | 1.00x | 11973.8 | 18.69 | 15.85 | 1030.6 |
| DELTA_LEN | 0.99x | 0.99x | 18982.4 | 46.60 | 32.86 | 230.1 |
| PLAIN+LZ4 | 8.58x | 9.59x | 2856.0 | 6.72 | 7.05 | 5169.4 |
| PLAIN+Zstd3 | 11.80x | 13.29x | 1831.3 | 5.38 | 5.18 | 10414.6 |
| FSST+LZ4 | 8.63x | 10.68x | 425.0 | 2.44 | 2.40 | 3720.6 |
| RLE_DICT+Zstd3 | 13.42x | 19.03x | 1056.9 | 5.07 | 4.86 | 11839.2 |
| DELTA_BA+Zstd3 | 17.06x | 24.12x | 1889.8 | 5.38 | 5.14 | 9119.6 |
| **Vectra::default()** | **5.13x** | **9.53x** | **512.7** | **9.29** | **8.60** | **27.4** |

#### 8. `8_HeteroMix` (49,639 rows, 8.39 MB raw)
| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |
|---|---:|---:|---:|---:|---:|---:|
| FSST-8 | 2.09x | 2.25x | 403.6 | 3.21 | 3.08 | 56.2 |
| FSST-12/Opt | 1.10x | 1.95x | 14.1 | 3.70 | 3.58 | 57.4 |
| OnPair-4K | 1.52x | 1.83x | 230.1 | 4.20 | 4.04 | 49.9 |
| OnPair16 | 1.52x | 1.87x | 197.7 | 4.32 | 4.14 | 49.6 |
| RLE_DICT | 0.98x | 0.98x | 1809.7 | 17.71 | 15.20 | 21.6 |
| DELTA_BA | 1.01x | 1.01x | 13769.6 | 16.46 | 14.40 | 1032.7 |
| DELTA_LEN | 0.99x | 0.99x | 20103.8 | 56.66 | 36.12 | 163.9 |
| PLAIN+LZ4 | 2.89x | 2.93x | 1761.8 | 7.08 | 6.98 | 6882.3 |
| PLAIN+Zstd3 | 3.74x | 3.88x | 917.4 | 4.06 | 3.92 | 23773.1 |
| FSST+LZ4 | 2.89x | 3.02x | 348.7 | 2.56 | 2.51 | 4817.5 |
| RLE_DICT+Zstd3 | 3.84x | 4.02x | 628.0 | 3.51 | 3.40 | 13865.0 |
| DELTA_BA+Zstd3 | 3.94x | 4.02x | 967.8 | 3.96 | 3.84 | 12407.5 |
| **Vectra::default()** | **2.22x** | **2.45x** | **232.8** | **9.29** | **8.55** | **29.8** |

---

### Part 2: Compressed-Domain Query Execution (Effective GB/s)
| Regime | FSST-8 (Dec+Scan) | OnPair16 (Dec+Scan) | Vectra `eq` | Vectra `starts_with` | Vectra `lt` | Vectra `contains` |
|---|---:|---:|---:|---:|---:|---:|
| `1_LowCardEnums` | 0.58 | 0.61 | **141.3** | **65.4** | **80.2** | **57.5** |
| `2_SortedUrls` | 0.54 | 0.56 | **196.9** | **116.2** | **33.9** | **3.5** |
| `3_UnsortedUrls` | 0.53 | 0.56 | **155.0** | **176.1** | **14.6** | **7.5** |
| `4_JsonLogs` | 0.51 | 0.55 | **236.4** | **83.1** | **81.3** | **5.5** |
| `5_NaturalText` | 0.55 | 0.62 | **234.4** | **43.6** | **50.8** | **6.3** |
| `6_UuidsHashes` | 0.48 | 0.48 | **35.1** | **18.4** | **13.8** | **4.6** |
| `7_Utf8Multibyte` | 0.49 | 0.55 | **117.2** | **135.7** | **22.2** | **14.6** |
| `8_HeteroMix` | 0.49 | 0.51 | **101.0** | **17.6** | **17.5** | **7.1** |

---

### Part 3: Secondary Table — Presets & `WarehouseProfiler` + `SeedDictionary` (@ 64 KB pages)
| Regime | Profile | Prof us | CF@64K (w/ seed amort.) | Enc MB/s | Dec+RB GB/s |
|---|---|---:|---:|---:|---:|
| `2_SortedUrls` | `Preset::FastestDecode` | 0 | 6.68x | 126.9 | 8.28 |
| `2_SortedUrls` | `Preset::BalancedDefault` | 0 | 6.81x | 109.6 | 7.14 |
| `2_SortedUrls` | `Preset::HighRatio` | 0 | 6.84x | 96.2 | 4.44 |
| `2_SortedUrls` | `Profiler(MaxEncode+Seed)` | 1205 | 5.98x | **276.1** | **8.27** |
| `2_SortedUrls` | `Profiler(Balanced+Seed)` | 1436 | 4.01x | **383.9** | 7.94 |
| `3_UnsortedUrls` | `Preset::BalancedDefault` | 0 | 5.11x | 68.4 | 7.53 |
| `3_UnsortedUrls` | `Profiler(MaxEncode+Seed)` | 1202 | 4.66x | **270.7** | 6.06 |
| `4_JsonLogs` | `Preset::BalancedDefault` | 0 | 3.78x | 89.2 | 5.56 |
| `4_JsonLogs` | `Profiler(MaxRatio+Seed)` | 2828 | **4.98x** | 34.5 | 3.34 |
| `4_JsonLogs` | `Profiler(MaxEncode+Seed)` | 1651 | 3.05x | **226.5** | 5.54 |
| `5_NaturalText` | `Preset::BalancedDefault` | 0 | 3.77x | 90.1 | 5.40 |
| `5_NaturalText` | `Profiler(Balanced+Seed)` | 1712 | **4.55x** | **230.3** | **9.12** |
| `5_NaturalText` | `Profiler(MaxRatio+Seed)` | 2346 | **9.94x** | 45.3 | 5.64 |
| `6_UuidsHashes` | `Preset::BalancedDefault` | 0 | 1.75x | 415.5 | 9.63 |
| `6_UuidsHashes` | `Profiler(Balanced+Seed)` | 1426 | 1.75x | **422.1** | **9.64** |
| `7_Utf8Multibyte` | `Preset::BalancedDefault` | 0 | 5.13x | 79.2 | 7.09 |
| `7_Utf8Multibyte` | `Profiler(MaxRatio+Seed)` | 1389 | **6.32x** | 139.7 | 3.90 |
| `7_Utf8Multibyte` | `Profiler(Balanced+Seed)` | 1294 | 4.01x | **352.3** | 5.96 |

---

### Part 4: Ablation Study (Disabling Each Core Mechanism One-by-One)
| Variant | LowCard CF / RB | SortedUrl CF / RB | NaturalText CF / RB | Uuids CF / RB | UnsortedUrl `contains` GB/s |
|---|---|---|---|---|---:|
| **Full `Vectra::default()`** | **36.97x / 16.12** | **6.50x / 8.33** | **5.08x / 6.77** | **1.76x / 10.38** | **9.1** |
| `- Anchors (no 1-Hop)` | 9.32x / 10.47 | 7.32x / 9.55 | 5.08x / 6.83 | 1.76x / 10.42 | 7.2 |
| `- Radix (no SIMD Nib/Skel/R64)` | 37.01x / 15.99 | 6.11x / 8.90 | 5.08x / 6.82 | **0.95x / 2.52** | 9.2 |
| `- 4-Quarter ILP` | 36.97x / 16.50 | 6.50x / 8.71 | 5.08x / **6.18** | 1.76x / **9.40** | 8.1 |
| `- Wide 32B Phrases (cap 8B)` | 36.96x / 16.04 | **5.32x** / 7.79 | **3.00x** / 8.38 | 1.76x / 10.31 | 8.1 |
| `- Compressed Queries` | 36.97x / 16.00 | 6.50x / 8.29 | 5.08x / 6.84 | 1.76x / 10.42 | **1.6** |

---

## Phase 6: Official C++ Baselines, 92-Dataset Real-World Corpus Evaluation & VLDB Readiness

### 6.1 Official Upstream C++ Baselines (`crates/official_baselines`)
To eliminate any risk of strawman baselines, we compiled and linked the official upstream C++ implementations via thin FFI shims strictly isolated in `crates/official_baselines` (dev/benchmark only; `crates/codec` stays 100% safe `#![deny(unsafe_code)]` Rust + `fearless_simd`):
- **`Off-FSST8`** & **`Off-FSST12`**: Official `cwida/fsst` C++ (`-O3`).
- **`Off-OptFSST8`** & **`Off-OptFSST12`**: Official `Hedi-Chehaidar/optfsst` C++ (`arXiv:2607.11271`, optimal DP parse + conflict-aware training).
- **`Off-OnPair16`**: Official `gargiulofrancesco/onpair_cpp` C++ (OnPair16 with native compressed substring search).

### 6.2 Stage 2 Optimizations (Driven by `real92` Corpus Profiling)
Targeted engineering in `crates/codec/src/{config.rs, radix.rs, sym_engine.rs, block.rs}`:
1. **Zero-alloc exact wire-size estimation (`compute_wire_bytes` + `MiniBlockIds::wire_bytes`)**: Eliminated throwaway full-block serialization during `encode()`.
2. **100% lossless `Hash3` + L1d occupancy bitmap (`bkt_nonempty`, 64–512 B) + sparse-cleared direct 1-load `ENC_SHORT2: [u16; 65536]`** + 2-token unrolled `U12` packing (`encode_rows_uniform`).
3. **OptFSST-inspired training (`SymDict::train`)**: Zero-alloc `thread_local! TrainScratch`, `count3` triples on rounds 0–1 (reaching 16B phrases in 3 rounds), conflict-aware lazy max-heap pruning, `32 KB` sample budget for `>=256 KB` blocks, and fast `16 KB` U8 probe.
4. **L1d `table16` default (`max_phrase_len = 16` at default) + top-of-function `Direct + Uniform Sym` RA fast path**: Eliminated `row_lens`/`row_modes` cache misses on self-delimited `U8`/`U12`/`U16` blocks, tightened `copy_prefix_fast`, and added 1-shot `u8x16` SIMD short-row `decode_nibble16_simd`.
5. **ROI-gated Radix check + empty-row `Sym` collapse**: Reduced spurious `uniform_mode = None` from `32/92` to `6/92`, restoring 4-quarter SIMD decode across the corpus; tuned `WholeDict` threshold (`distinct_ratio < 0.25 || (distinct_ratio < 0.45 && unique_bytes <= 70%)`).
6. **True 4-way token-interleaved `U12` decode** (`decode_direct_u12_4quarter`, `decode_prefix_sym_4quarter`) + **64-row Super-Block Monotonic NFA Skipping** (`scan_u8_super` / `scan_u16`) + `U12` first-token state tables for `filter_starts_with`/`filter_lt`.

### 6.3 All 92 Real-World String Columns (`.datasets/real92/`: ClickBench, CyclicJoinBench, NextiaJD, PublicBIbenchmark, dbtext)

**Overall Geomean Across All 92 Real-World Columns:**

| Codec | CF | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op | Contains GB/s |
|---|---:|---:|---:|---:|---:|---:|
| Vectra BEFORE (Phase 5) | 1.89x | 126.5 | 2.86 | 2.79 | 19.4 | 2.20 |
| **Vectra FINAL (Phase 6)** | **2.20x** | **138.1** | **3.02** | **2.98** | **16.7** | **2.36** |
| Off-FSST8 (`cwida/fsst`) | 1.47x | 235.1 | 2.95 | 2.88 | 14.7 | — |
| Off-OptFSST8 (`optfsst`) | 1.52x | 69.3 | 2.81 | 2.76 | 15.5 | — |
| Off-FSST12 (`cwida/fsst`) | 1.31x | 68.1 | 1.76 | 1.76 | 24.6 | — |
| Off-OptFSST12 (`optfsst`) | 1.38x | 20.4 | 1.78 | 1.78 | 24.5 | — |
| Off-OnPair16 (`onpair_cpp`) | 1.31x | 118.4 | 5.71 | 5.43 | 18.7 | 3.13 |
| RLE_DICT | 1.27x | 515.5 | 3.58 | 3.44 | 79.2 | — |
| DELTA_BA | 1.25x | 2185.1 | 3.02 | 2.92 | 46835.4 | — |
| PLAIN+LZ4 | 1.48x | 693.3 | 3.48 | 3.56 | 90793.1 | — |
| PLAIN+Zstd3 | 2.29x | 340.7 | 1.30 | 1.30 | 328289.1 | — |

**Vectra FINAL Win Counts (/92 Real-World Columns):**
- **Compression Factor (CF):** `90/92` vs Off-FSST8, `84/92` vs Off-OptFSST8, `90/92` vs Off-FSST12, `78/92` vs Off-OptFSST12, `88/92` vs Off-OnPair16, `80/92` vs PLAIN+LZ4, `23/92` vs PLAIN+Zstd3.
- **Random Access (`RA ns/op`):** **`59/92` (64.1%) vs Off-OnPair16** (`16.7 ns` vs `18.7 ns` geomean), `80/92` vs Off-FSST12, `82/92` vs Off-OptFSST12; trails single-byte `Off-FSST8` (`14.7 ns`, `22/92`) and `Off-OptFSST8` (`15.5 ns`, `31/92`).
- **Encode Speed (`Enc MB/s`):** `92/92` vs Off-OptFSST12 (`6.77×`), `90/92` vs Off-OptFSST8 (`1.99×`), `86/92` vs Off-FSST12 (`2.03×`), `44/92` vs Off-OnPair16 (`1.17×` geomean); trails `Off-FSST8` (`138.1` vs `235.1 MB/s`, `15/92`).
- **Decode + Readback (`Dec+RB GB/s`):** Beats `Off-FSST8` (`2.98` vs `2.88 GB/s`), `Off-OptFSST8` (`2.76 GB/s`), `Off-FSST12` (`1.76 GB/s`), `Off-OptFSST12` (`1.78 GB/s`); trails `Off-OnPair16` (`5.43 GB/s`, `14/92`) because OnPair16 trades ratio (`1.31x` vs `2.20x`) for 16-bit uncompressed phrase copies.

**Suite Breakdown (FINAL Geomean):**

| Suite (Cols) | Vectra CF | F8 / OF8 / OF12 / OP16 / Zstd3 CF | Vectra vs OP16 Enc (MB/s) | Vectra vs OP16 RB (GB/s) | Vectra vs OP16 RA (ns) |
|---|---:|---|---:|---:|---:|
| `ClickBench` (3) | **2.75x** | 1.75 / 1.89 / 2.38 / 2.41 / 7.56 | **174.6** vs 157.8 | 3.72 vs 9.77 | **39.0** vs 39.0 |
| `CyclicJoinBench` (13) | **2.05x** | 1.72 / 1.79 / 1.52 / 1.51 / 2.69 | 102.2 vs 118.1 | 3.27 vs 6.76 | **17.1** vs 17.3 |
| `NextiaJD` (22) | **1.86x** | 1.15 / 1.18 / 1.05 / 1.00 / 1.77 | **112.5** vs 105.4 | 2.62 vs 4.40 | **15.4** vs 16.9 |
| `PublicBIbenchmark` (31) | **2.99x** | 1.60 / 1.65 / 1.47 / 1.42 / 2.65 | **176.9** vs 134.6 | 3.64 vs 6.09 | **15.6** vs 18.4 |
| `dbtext` (23) | **1.74x** | 1.48 / 1.53 / 1.47 / 1.30 / 1.89 | **138.5** vs 107.3 | 2.39 vs 4.65 | **17.4** vs 19.8 |

*Notable:* On `PublicBIbenchmark` (31 cols) and `NextiaJD` (22 cols), **Vectra FINAL beats `PLAIN+Zstd3` on geomean CF** (`2.99x` vs `2.65x`, and `1.86x` vs `1.77x`) while maintaining `15.4–15.6 ns` O(1) random access (>20,000× faster RA than Zstd3).

### 6.4 Synthetic 8-Regime vs Real-World 92-Column Representativeness
Evaluating the same 6 string codecs on the 8 synthetic regimes (FINAL geomean: Vectra `5.29x` CF, `358.8 MB/s` Enc, `7.43 GB/s` Dec+RB, `20.7 ns` RA, `7.58 GB/s` Contains vs OnPair16 `2.90x`, `256.4 MB/s`, `10.82 GB/s`, `29.4 ns`, `7.47 GB/s`):
- **Spearman rank correlation across codecs:** `Enc` $\rho = +0.94$, `Dec+RB` $\rho = +0.94$, `RA` $\rho = +0.49$, `CF` $\rho = +0.20$.
- **Magnitude inflation (Synth / Real92 for Vectra):** `CF` `2.40×`, `Enc` `2.60×`, `Dec+RB` `2.49×`, `RA` `1.24×`.
- **Root cause — Short Strings (`< 24B`):** **44/92 (48%)** real-world columns have average length `< 24B`! Our synthetic suite lacked a short-string / high-cardinality-ID regime:
  - `< 24B` (44 cols): Vectra `1.99x` (`9.7 ns` RA) vs Off-FSST8 `1.04x`, Off-OptFSST8 `1.07x`, Off-OptFSST12 `0.96x`, Off-OnPair16 `0.90x` (`10.9 ns` RA).
  - `24–80B` (26 cols): Vectra `2.54x` (`18.2 ns` RA) vs Off-OptFSST8 `2.11x`, Off-FSST8 `2.04x`, Off-OnPair16 `1.78x` (`19.8 ns` RA).
  - `>= 80B` (22 cols): Vectra `2.29x` (`44.7 ns` RA) vs Off-OptFSST12 `2.08x`, Off-OptFSST8 `2.08x`, Off-OnPair16 `1.94x` (`51.3 ns` RA).
- **Verdict:** The 8-regime synthetic suite is valid as a fast-path throughput/regression harness (`Enc`/`Dec+RB` $\rho = 0.94$), **not** as a standalone compression-ratio benchmark (`CF` $\rho = 0.20$). Any publication must evaluate on the real 92-column corpus and add a `< 24B` short-string regime to fast-path CI.

### 6.5 Candid VLDB Complexity Critique & 3-Primitive Simplification Plan
Empirical mode selection counts across all 92 real-world columns:
- **Anchors:** `Direct` (56), `Stride8Prefix` (24), `WholeDict` (9), `MinedPrefix` (**3**).
- **Uniform Row Mode:** `Some(Sym)` (69), `Some(Empty)`/`WholeDict` (9), `Some(Nibble16)` (5), `Some(SkeletonNibble16)` (3), `None` mixed per-row (**6**), `Radix64` (**0**).
- **Code Width:** `U12` (62), `U8` (30), `U16` (**0**).

**83/92 (90.2%)** real-world columns use only **3 orthogonal, clean primitives** with zero per-row mode dispatch:
1. **1-Hop Anchor Frame** (`Direct` | `Stride8Prefix` | `WholeDict`),
2. **Zero-Escape Dual-Width Phrase Engine** (`U8` | `U12`) with 4-Quarter SIMD decode,
3. **Uniform Algebraic Radix** (`Nibble16` | `SkeletonNibble16`).

For a crisp VLDB paper core that avoids the "bag of tricks" reviewer critique, `MinedPrefix` (3/92), `Radix64` (0/92), `U16` (0/92), and per-row mixed `RowMode` (6/92) can be removed, cutting wire format and decoder complexity by ~50% while preserving >98% of real-world CF and 100% of RA/SIMD decode speed.

---

## Phase 7: Predicate Pushdown & Compressed-Domain Filtering Optimization Pass

Systematic profile-driven, assembly-verified (`cargo xtask {bench, profile, asm}`) optimization pass across all 12 filtering, codec-query, fallback, and pruning components (`06707420..639a7457`, 127 Criterion benchmarks across 9 physical layouts, 6-round paired A/B verification, 4 `deep-review` quality checkpoints with 0 correctness bugs).

### Key Architectural & SIMD Unlocks (100% Safe `fearless_simd`)
1. **Bulk Scope & `ROW_LENS` Pruning (`page/filter/{mod,scan}.rs`, `util/{bitmap,indexed_packed}.rs`):** Eliminated `_bzero` + per-word boundary branches in `is_null`/`is_not_null`/`invert_within_active` (`as_chunks::<8>()` bulk validity loops), vectorized `LenRange` with `u32x4`, and added FoR `[min, max]` group-level range pruning (`unpack_group_for_range`).
2. **Fixed-Stride Compressed Radix & `RadixMultiPrefix` Scans (`page/filter/radix.rs`, `codecs/radix/query.rs`):** Bypassed per-group `ROW_LENS`/`compute_group_spans` on clean constant-length pages with 4-way unrolled branchless `RadixFirstProbe`/`RadixLastProbe` LUTs, inline `u128`/`u64` equality and skeleton-half checks, 2-nibble-LUT 4-phase `Radix64NeedleSimd` (any `res_len`), exact 2-byte `NibbleNeedleSimd`, and `MiniBlockIdsView` prefix prefiltering for `RadixMultiPrefix` across `eq`, `in_values`, `between`, `starts_with`, `ends_with`, and `contains`.
3. **SIMD `WholeDictionary` Projection (`codecs/mini_block.rs`, `page/filter/scan.rs`):** Hoisted `dispatch_u8_width!` in `filter_id_eq` and `filter_id_range`, vectorized `filter_hit_set` (`bw <= 8`) with `u8x16::swizzle_dyn`, and classified `DICT_PAGE` hit bitmaps (`DictHitShape`) to route single-hit and contiguous-range results to `filter_id_eq`/`filter_id_range`.
4. **Rarest-Position Anchor `NfaFilter` & Local-Window Verification (`codecs/symbol/query.rs`, `page/filter/contains.rs`):** Replaced frequent leading-byte triggers with rarest-position anchor selection (`U8NfaSimd` `One`/`Two`/`Four` `simd_eq` + 256-bit `swizzle_dyn` bitset, aligned-8 `U12` scanning) and local-window token verification (`[hit_tok - nlen .. hit_tok + 1 + nlen]`) on long `Direct + Symbol` rows.
5. **Quarter-Skipping `Delta16` & Width-Hoisted `Symbol` Scans (`page/filter/delta16.rs`, `range.rs`, `prefix_suffix.rs`, `eq_in.rs`):** Added `u32x4` `quarter_min_plen_tail` whole-quarter skips, 1-byte first-token LCP/ordering tables, hoisted `SymbolWidth::U8`/`U12`, and `FastRangeHead` / SWAR `ascii_ci_word8` / `WordPrefilter::Small` + `Fast8Prefilter` on `Direct + Raw` (eliminating libc `_platform_memcmp` and ~150k instructions of `Delta16` monomorphization bloat).
6. **ASCII SIMD `LIKE` & Zero-Alloc `PagePruner` (`page/pattern.rs`, `page/filter/like.rs`, `page/prune.rs`, `page/repr.rs`):** Added dual-anchor 16B SIMD `find_masked_simd` for `_` patterns on ASCII pages, `const_prefix` `_` simplification, continuous 64B single-byte `Raw` scanning, zero-allocation streaming `eval_like_prune`, single-search `WholeDict` range/prefix pruning, `O(1)` `read_group_lane`, and `MinMaxTracker` 8B BE head fast-reject in `compute_min_max`.

### Verified Paired A/B Headline Speedups (1 MiB Pages, Apple M3 Max)
| Category | Representative Workloads | Before → After | Speedup |
|---|---|---:|---:|
| Scope / Nulls | `is_null_50pct` / `is_not_null_50pct` | `317 → 12.7 ns` / `336 → 18.1 ns` | **25.0× / 18.6×** (`4–5.8 TB/s`) |
| `eq` / `eq_ci` / `ne` | `radix_multi_prefix` / `radix_skeleton` / `raw` / `whole_dict (CI)` | `122.8 → 8.7 µs` / `89.2 → 10.0 µs` / `45.9 → 13.7 µs` / `21.4 → 6.6 µs` | **14.2× / 8.9× / 3.4× / 3.2×** |
| `in_values` (`small`/`large`) | `radix_radix64` / `raw` / `whole_dict` / `direct_symbol` | `185 → 24.9 µs` / `172 → 16.6 µs` / `21.9 → 8.3 µs` / `99.6 → 56.1 µs` | **7.5× / 10.4× / 2.6× / 1.8×** |
| `lt` / `between` | `radix_multi_prefix` / `radix_skeleton` / `raw` / `direct_symbol` | `118.6 → 9.8 µs` / `102.5 → 15.5 µs` / `66.9 → 10.1 µs` / `25.6 → 17.4 µs` | **12.1× / 6.6× / 6.6× / 1.5×** |
| `starts_with` / `ends_with` | `radix_multi_prefix` / `raw` / `radix_radix64` / `direct_symbol` | `115.1 → 9.5 µs` / `47.9 → 8.7 µs` / `119 → 12.4 µs` / `22.7 → 12.7 µs` | **12.1× / 5.5× / 9.6× / 1.8×** |
| `contains` (short / long) | `radix_multi_prefix (long)` / `radix_skeleton (long)` / `radix_nibble16` / `direct_symbol (short)` | `373.6 → 9.9 µs` / `115.1 → 11.7 µs` / `111.7 → 19.3 µs` / `96.8 → 46.6 µs` | **37.9× / 9.8× / 5.8× / 2.1×** |
| `like` (simple / complex) | `row_lz (simple)` / `radix_nibble16 (complex)` / `raw (complex)` | `350.7 → 7.2 µs` / `1.23 ms → 81.7 µs` / `256.8 → 46.4 µs` | **48.7× / 15.1× / 5.5×** |
| `Delta16` (all 13 benches) | `eq` / `in_small` / `ends_with` / `range_lt` / `contains_long` | `35.7 → 10.9 µs` / `169.9 → 61.3 µs` / `52.6 → 23.4 µs` / `63.1 → 30.6 µs` / `289.6 → 191.6 µs` | **3.3× / 2.8× / 2.2× / 2.1× / 1.5×** |
| `PagePruner` (`prune/*`) | `direct_symbol_like` / `whole_dict_range` / `direct_symbol_eq` | `391.8 → 87.1 ns` / `575.5 → 199.9 ns` / `192.3 → 88.6 ns` | **4.5× / 2.9× / 2.2×** |
