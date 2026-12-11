# Sampler, Mode-Selector & Trainer Redesign (`Inspect → Plan → Execute & Emit`)

**Branch:** `redesign/sampler-trainer`  
**Status:** Design specification (red-teamed, pre-implementation)  
**Goal:** Replace FRSE's accreted v1/v2 sampling, MDL mode-selection, and symbol-training pipeline with a clean-slate, mathematically grounded, zero-drift architecture that excels across the entire 4D string domain and integrates cleanly into Parquet, Vortex, Lance, DuckDB, Polars, Velox, and Arrow.

---

## 1. Domain & File-Format Requirements

Every design decision in this document is stress-tested against the full 4D input space:

| Dimension | Range Covered |
|---|---|
| **Block size** | 1 row (10 B) → 10 rows (100 KiB) → 4–64 KiB pages → 1 MiB Parquet pages → 122K-row DuckDB groups (10 MiB) → 10M+ rows / 4 GiB (`BLOCK_UNCOMPRESSED_BYTES_MAX`) |
| **Row length & skew** | 0 B (all-empty) → 1–3 B codes → 16–128 B strings → 64 KiB JSON/HTML → 10 MiB+ single blobs → bimodal (99% 8 B + 1% 1 MiB outliers) |
| **Nullability** | 0% NULL → 1 NULL in 1M+ rows → 50% scattered → 99.9% clustered at start/middle/end → 100% NULL; under both `store_validity(true)` and `store_validity(false)` |
| **Distribution & entropy** | Constant, low-cardinality enum, sorted/clustered runs, periodic (stride-8/32/64), bimodal (30% hot + 70% unique), adversarial distribution shift (first half ≠ second half), structured (UUID, timestamp, URL, log, JSON, SQL, CJK/multibyte UTF-8), high-entropy (hex, zero-padded hex, ULID/Base32, Base36, Base64 with `"=="`, 3K-token binary vocabularies, random/encrypted/compressed 256-byte binary) |
| **File-format integration** | **Parquet** (64 KiB–1 MiB pages, tight page-writer memory, `with_whole_dictionary(false)` after dict fallback), **Vortex/Lance** (`estimate()` on full chunk, `store_validity(false)`, fast reject on incompressible data, zero-copy `FrsePage`), **DuckDB/Polars/Velox/Arrow** (122K-row groups, 100 MiB–1 GiB+ arrays, sliced `NullBuffer`s, ~1.05× output peak RAM, zero hidden encoder TLS) |

---

## 2. Hard-Won Learnings from Git History (Invariants to Preserve)

| Commit | Core Change | Lesson That Must Survive the Redesign |
|---|---|---|
| `923de37` | Chao2 cardinality & adaptive sampling | Never pre-clamp `unseen_upper_bound` before computing `discovery_prob` (caps high-cardinality estimates at ~63.2% N). Scale sampled chunks with block size to avoid the `Q2 = 0 → 1` cliff. Guard fallback-less `WholeDictionary` fast-paths on bimodal hot+unique columns. |
| `6e39367` | Byte-budgeted sampling & small-block tier | Long rows (16–64 KiB) cannot use unbounded row-count sampling without scanning/hashing tens of MB. |
| `c0a2b93` | Zero-copy `FrsePage`/`FrseBuf` v2 wire layout | Every v2 section uses `IndexedPackedU32` (+8 B/group), flat `u32` offsets, `MiniBlockIds`, and `4 * G` residual group offsets. Estimators must price exact wire bytes, never stale v1 layouts. |
| `dde0d93` | `FrontCodedSymbol16` ratio gate | Require `>= 10%` wire savings over `SymbolFlat` to justify two-stage front-coded splicing overhead. |
| `82611b7` | `TokBPE-64B-10r-reclaim` | Flat in-place token-stream BPE with dead stepping-stone reclamation massively outperforms iterative greedy-retokenizing trainers. |
| `d560fdd` | `Nibble16` entropy gate, row-disjoint validation, slot refill | Fixed 4-bit `Nibble16` must compete against `Symbol` on low-entropy alphabets (base-10 decimals, skewed hex). U12 validation must be strictly **row-disjoint** (`>= 8` rows) to prevent intra-row pattern leakage. |

---

## 3. Concrete Bugs & Architectural Fractures in the Current Codebase

### Correctness & Wire-Cost Bugs
1. **`store_validity(false)` breaks Radix on nullable Vortex/Parquet columns** (`crates/frse/src/block/page/encode.rs:105-149`): `ExternalValidityRows` lies that `has_nulls() == false` and returns `Some(&[])` for every `NULL`, breaking `SkeletonNibble16` fixed-length checks and blowing the `1/16` PFOR exception budget whenever NULLs > 6.25%.
2. **64× under-priced `MiniBlockIds` sparse gate** (`crates/frse/src/codecs/mini_block.rs:246-247` vs `621-644`): `encode_plan_groups` gates `use_sparse` on v1's `G/8` bytes while emitting v2's `8 * G`-byte `group_sparse_mask`.
3. **8 active v1-vs-v2 wire-cost drifts** (`select.rs`, `residual.rs`, `page/encode.rs`): Estimators still price legacy unindexed `PackedU32`, legacy `MiniBlockIds`, legacy `AnchorTable` (`ANCHOR_TRAINING_BYTES_MIN = 128` vs `COMPACT_ANCHOR_MIN_BYTES = 512`), omit `4 * G` residual group offsets (`Radix`, `PrefixDictionary + Raw`), omit the `4 B` `tok_wire_len` prefix, and credit `PrefixDictionary` with phantom symbol-compressed anchors (polluting `full_block_eval`'s reused `TrainedSymbol`).
4. **`Radix64` bigram bloom filter fails in both directions** (`crates/frse/src/codecs/radix/encode.rs:878-899`):
   - *False negative on ULIDs/Base32/Base36:* Threshold `1650` > $32^2 = 1024$ and $36^2 = 1296$—ULIDs can never pass.
   - *False positive on prose/URLs/JSON:* Loop never stops at `3000`, so 1,650 distinct bigrams out of 50,000 triggers `high_entropy = true` and skips `Symbol`.
5. **2×–3× U12 under-credit in `multi_byte_net_gain`** (`crates/frse/src/codecs/symbol/train.rs:58-61, 1018-1022`): Credits `(L - 1.5).max(0.5)` instead of `1.5 * (L - 1)`, under-crediting 2-byte phrases by 3× and 3-byte CJK UTF-8 chars by 2×.
6. **NULL backfill split-brain & `Stride8` misalignment** (`select.rs:156-166, 200-218, 241-253, 1506-1538, 1704-1706`).
7. **`extra` (Stride8 anchor) training starvation** (`symbol/train.rs:1782-1786`).
8. **`u32` narrowing panic on valid >2.86 GiB U12 inputs** (`symbol/train.rs:562, 588`).
9. **Long-row sampling blind spot & single-NULL O(N) cliff** (`symbol/train.rs:1526, 1757`).

### Performance & Memory Fractures
1. **Four independent samplers** (`select.rs`, unbounded `radix/encode.rs` with 7× cliff at `1023→1024` rows, `estimate_whole_dictionary_wire_probe`, and `symbol/train.rs` run twice for U8 then U12).
2. **Peak RAM 2.3–3.3× input at 1 GiB + unshrunk Parquet page bloat** (`page/encode.rs:719-817`): `WireBlockBuilder` pre-allocates to uncompressed `total_residual_bytes` and never shrinks; `residuals.payload` → `res_wire` → `builder.buf` keeps 3 simultaneous copies of payloads; `prefix_lens` widens `&[u16]` to `Vec<u32>`.
3. **Random/encrypted 256-byte binary burns full 10–14 round U12 BPE + 6 full-block passes** (`train.rs:396`, `page/encode.rs:620, 703`).
4. **Double `SymbolTable` training/encoding in `select_whole_dict_anchor_wire`** (`page/encode.rs:323-411`) and **redundant `PhraseIndex` rebuilds** (`page/encode.rs:451-452`, `train.rs:536-538`).
5. **~4.5 MiB/thread permanently pinned TLS** (`SYM_SCRATCH` ~3.2 MiB + `PAGE_SYMBOL_TABLE` ~1.3 MiB).

---

## 4. First-Principles Derivations & Locked Invariants

Every eliminated magic number is replaced by an exact formula, a rationale comment in code, and a test/assertion locking it in place so it cannot drift:

| Replaced Heuristic | Exact Derived Formula / Invariant | Lock Mechanism (Test / Assert) |
|---|---|---|
| `Radix64` `avg_len >= 3` & loose `(raw*6)/8` floor | Row of length $L$ packs to $\lceil 6L/8 \rceil = L - \lfloor L/4 \rfloor$, saving **$\lfloor L/4 \rfloor$ B/row** ($L \le 3$ saves 0 B). Exact viability: $\sum \lfloor L_i/4 \rfloor > 64 + 4\lceil N/64 \rceil$. | Unit test verifying `L - ceil(6L/8) == floor(L/4)` for `L in 0..=1024`, plus tests on 1M 3-byte rows (instant reject) and bimodal 50% 1B + 50% 4B (admitted). |
| `Nibble16` `avg_len >= 6` guard | Exact saving is **$\lfloor L_i/2 \rfloor$ B/row**. Exact viability: $\sum \lfloor L_i/2 \rfloor > 16 + 4\lceil N/64 \rceil$. | Unit test verifying 4-byte hex compresses ~2× via `Nibble16` and 1-byte rows reject cleanly. |
| `Nibble16` $H_0 \ge 3.65$ & 5-constant `Radix64` bloom filter | **Uncorrected Shannon bigram entropy** over exact `(d0 << 6) \| d1` digit pairs in `[u16; 4096]` (skipping `NO_DIGIT`, variable digits only for `SkeletonNibble16`, capped at `16_384` bigrams): $\hat{h} = -\frac{1}{2}\sum \hat{p}_{ab}\log_2 \hat{p}_{ab}$ bpc. Require $N_{\text{bi}} \ge 256$ (`Nibble16`/`Skeleton`, gate $\hat{h} \ge 3.70$) or $N_{\text{bi}} \ge 2048$ (`Radix64`, gate $\hat{h} \ge 4.75$), **plus** an 8-gram uniqueness check (distinct/total 8-grams) to block `tok_A + tok_B` multi-token false positives. *(Why Shannon $H_1$ instead of Rényi $H_2$: $H_2$ is $L_2$-dominated so a single `"=="` padding bigram in 24-byte Base64 UUIDs drops $H_2$ from 5.87 to 4.44; uncorrected $H_1$ is immune to `"=="`/`"00"` spikes and naturally downward-biased on small $N$ with zero `0/0` blowup.)* | Table test covering: random Hex ($\approx 4.0$), zero-padded 16-byte `"00"` hex (fast-paths), repeating `"0123456789abcdef"` ($2.0$, no fast-path), `tok_A + tok_B` 100-token hex pool (blocked by 8-gram check), Base-10 ($\approx 3.32$), ULID/Base32 ($\approx 5.0$, fast-paths), Base36 ($\approx 5.17$, fast-paths), 24-byte Base64 with `"=="` ($5.87$, fast-paths), English prose/JSON ($\le 3.8$, no fast-path up to 1 MiB). |
| `U12_RAW_BYTES_MIN = 32 KiB`, `U12_PAYLOAD_BYTES_MIN = 24 KiB`, `projected_raw / 40`, `block_capacity > 256` | Each non-empty row emits $\ge 1$ token, and `PHRASE_LEN_MAX = 16`, so $P_{12}^{\min} = \lceil 1.5 \cdot \max(\text{valid\_nonempty}, \lceil B_{\text{raw}}/16 \rceil) \rceil$ (computed in `u64` as `(valid_nonempty.max(total_raw_bytes.div_ceil(16)) * 3).div_ceil(2)`) and $W_{12}^{\min} = 4 + 2D + 3(257 - D)$ (for $D \in [0, 256]$ distinct bytes). Skip U12 iff $P_8 + W_8 \le (1 + m)(P_{12}^{\min} + W_{12}^{\min})$. Zero false negatives; skips U12 on tiny blocks, 1–15 B short-row blocks where U8 $\le 1.5$ B/row, and 1 MiB+ blocks where U8 $> 10.35$ B/tok. | `const` assert tying `16` to `PHRASE_LEN_MAX`, plus tests verifying U12 skip on tiny blocks, 1M × 2 B blocks, and 1 MiB high-compression log blocks. |
| Incompressible 256-byte binary running 10-round U12 BPE | **8 KiB L1d-resident bitset** (`[u64; 1024]`, 65,536 bits) counting `distinct_bigrams` over `16_384` bigrams. Pure random 256-byte binary has $E[\text{distinct}] = 14,496 \pm 38$; even a 3,000-token random 16-byte binary vocabulary has $\approx 12,850$ ($43\sigma$ lower). Fast-reject to `Raw` iff `distinct_bytes == 256 && H0 > 7.85 && distinct_bigrams > 14_100`. | Unit tests verifying pure random/encrypted binary fast-rejects to `Raw`, while 1,000- and 3,000-token random 16-byte binary vocabularies still train U12 and compress ~10×. |
| `multi_byte_net_gain` `(L - 1.5).max(0.5)` & `SUBSAMPLE_SCALE_THRESHOLD = 1.05` | Exact marginal saving inside code-width-$w$ stream ($w \in \{1.0, 1.5\}$) is **$w \cdot (L - 1)$ B/hit**. Keep `hits >= 2` when `train_scale <= 1.0` (prevents 1-hit stray phrases with $L \ge 6$ in unsubsampled U12). Continuous Kneser-Ney/Good-Turing projection: `hits + (hits - 0.75).max(0.0) * (train_scale - 1.0)`. Merge selection ranks by **1-token merge gain** `expected * code_bytes - (1 + merged_len)`. | Unit tests asserting continuity at `train_scale == 1.0`, `hits == 1` rejection at `train_scale == 1.0`, and exact break-even for $L = 2, 3$ in U8 and U12. |
| `CHUNK_ROWS = 32` & `16/32/64` step cliffs | `CHUNK_ROWS = 64` (1:1 wire match with `MINI_BLOCK_ROWS`, `PACKED_GROUP_SIZE`, `8 * STRIDE8_ROWS`). Smooth Chao2 scaling capped to keep **full** 64-row chunks within $B_{\text{inspect}}$: with $\bar{L} = \text{total\_raw\_bytes}.\text{div\_ceil}(\text{valid\_count}).\text{clamp}(1, 512)$, $C_{\text{eff}} = \text{even\_clamp}(\min(\lceil \sqrt{N}/32 \rceil, \lfloor B_{\text{inspect}} / (64 \cdot \bar{L}) \rfloor), 2, 128)$ with golden-ratio jitter (and capped to `nonzero_word_count` when bitmap-guided). Never emit partial `< 64`-row chunks into `MiniBlockIds`/`Stride8`/Chao2. | `const` asserts on `CHUNK_ROWS == MINI_BLOCK_ROWS == PACKED_GROUP_SIZE`; tests on periodic stride-8/32/64, 10M-row $E[Q_2]$ health, $\bar{L}=1$ sparse-NULL safety, and 512 B JSON at 10M rows. |
| `N <= 512` exact, `valid * 2 >= len`, `< 64` backfill | **Full-block exact iff `N <= 512 && total_raw_bytes <= B_inspect`**. When `N <= 512 && total_raw_bytes > B_inspect` (e.g. `10 × 10 MiB` blobs), use a byte-capped small-block inspect path capping per-row payload scanning to `TILE_BYTES = 512 B` so total scanned bytes $\le B_{\text{inspect}}$ (never routing `N < 128` into 64-row strata). For `N > 512`: when **`valid_count * 2 < N`** (or blind pass hits `< C_eff / 2` valid-bearing strata), sample $\min(C_{\text{eff}}, \text{nonzero\_words})$ strata uniformly across non-zero `u64` words of the validity bitmap. | Regression tests: 10 × 10 KiB JSON (`WholeDict`), 10 × 10 MiB blobs (bounded inspect), 1 NULL in 1M rows (O(sample)), 99.5% clustered NULLs in 10M rows (100% strata hit valid rows), bimodal 99% 8 B + 1% 1 MiB outliers. |
| `MiniBlockIds` v1 `G/8` sparse gate & v2 `8 * G` mask array | **Pre-1.0 wire-format fix:** Put `SPARSE_FLAG = 1 << 31` on **`group_constant[g]` (bit 31)** — NOT `group_offsets[g]`! *Proof:* Under `BLOCK_UNCOMPRESSED_BYTES_MAX = 4 GiB`, max distinct strings $D \le 1.07 \times 10^9 < 2^{31}$, so bit 31 of `base_id` is **provably always 0** (`PACKED_GROUP = u32::MAX` stays distinct), while `group_offsets[g]` keeps its full 4 GiB unsigned range. Store the 8-byte sparse mask inline at `packed_data[group_offsets[g]..+8]`, delete `has_sparse` header byte, and gate each group locally: `8 + packed(exc, W) < packed(64, W)`. | `const` proof/assert on max distinct strings `< 0x7FFF_FFFF`; golden wire-parity test covering Constant/Sparse/Packed groups and `> 2 GiB` `packed_data` offset safety. |

### The Only 3 Irreducible Constants Remaining
1. **Hardware cache budgets:** $B_{\text{inspect}} \le 128\text{ KiB}$ (L2-resident), $B_{\text{eval}} \le 32\text{ KiB}$ (L1d-resident), `TILE_BYTES = 512 B`.
2. **Decode-speed vs. ratio Pareto margins:** Configured by `CompressionLevel` (default `Balanced`: ~3% for `Prefix`/`Stride8` vs `Direct` and `U12` vs `U8`; 10% for `FrontCodedSymbol16` vs `SymbolFlat`).
3. **Dictionary memory ceiling:** `16 MiB` max `WholeDictionary` anchor bytes (Parquet dictionary page / L3 bound; mid-encode abort triggers on wire divergence `unique_bytes + mini_ids_floor >= seen_raw_bytes`, not a fixed 65% count).

---

## 5. Ground-Up Architecture (`Inspect → Plan → Execute & Emit`)

### Pre-1.0 Public API & Wire-Format Upgrades (Fresh Slate)
1. **Replace `CodecConfig::sample_scale` with `FrseEncoder::estimate(&mut self, input: EncodeInput<'_>) -> Result<SizeEstimate, FrseError>`:**
   - Runs `Inspect + Plan` directly on the **full array** (Parquet, DuckDB, Polars, Velox, Lance, and Vortex all hold the full chunk/page in memory), avoiding contiguous-vs-strided subsample ambiguity and re-subsampling distortion.
   - `estimate()` must inspect via O(1) bounds/spot validation rather than O(N) full-array offset validation so 10M-row `StringViewArray` probing stays in microseconds.
   - Deletes `sample_scale` from `CodecConfig` and all 7 internal call sites.
2. **Reusable `FrseEncoder` + `encode_into` (zero hidden encoder TLS):**
   - `FrseEncoder` owns **only** `CodecConfig` + `EncodeScratch` (`BpeWorkspace` + `Short2Scratch`) — no owned output `Vec<u8>`.
   - `encode(&mut self, input) -> Result<FrseBuf<Vec<u8>>, FrseError>` allocates and shrinks (`shrink_if_oversized`) the returned `Vec<u8>`.
   - `encode_into<'a>(&mut self, input, out: &'a mut Vec<u8>) -> Result<FrsePage<'a>, FrseError>` clears and writes directly into caller's `out` (never shrinks caller's buffer).
   - **Delete all encoder `thread_local!`s completely.** Stateless `FrseCodec::encode` constructs a local `FrseEncoder` (or `FrseCodec` is retired if `FrseEncoder` + `FrsePage` covers the entire surface). Clean up `frse-arrow` by deleting the duplicate `encode_arrow_buf` and exposing `FrseEncoder` integration directly.
3. **`CompressionLevel` presets + explicit `with_whole_dictionary(bool)`:**
   - Keep `with_whole_dictionary(bool)` public on `CodecConfig` (Parquet falls back to FRSE after column-level dictionary fails; Vortex has parent `DictArray`).
   - Replace raw `train_rounds` / `symbols_max` on the primary public API with `CompressionLevel`:
     - `Fast`: U8-only (`256` symbols), 5 BPE rounds, skip `FrontCodedSymbol16`, 5% indirection margin.
     - `Balanced` *(default)*: U8+U12 (`4096` symbols), 10 BPE rounds, 3% indirection/U12 margin, 10% `FrontCodedSymbol16` margin.
     - `Best`: U8+U12 (`4096` symbols), 12 BPE rounds, 0% Pareto margins (pure minimum wire bytes).
   - Keep raw `symbols_max` / `train_rounds` overrides behind `#[cfg(feature = "ablation")]` for benchmarking/ablation.
4. **Two Pre-1.0 Wire-Format Cleanups (unlocking true zero-copy direct emission & local sparse groups):**
   - **`SLOT_RESIDUALS` for `Symbol`:** Flip `[tok_wire_len: u32][tok_wire][sym_stream]` → **`[stream_len: u32][sym_stream][tok_wire]`**. Because `tok_wire` is variable-width `IndexedPackedU32`, streaming `sym_stream` directly into `WireBlockBuilder` first, patching the 4-byte `stream_len`, and appending `tok_wire` eliminates `res_wire` and `memmove` completely while keeping strict `O(1)` open!
   - **`MiniBlockIds` inline sparse mask:** Move `SPARSE_FLAG = 1 << 31` onto `group_constant[g]`, store the 8-byte sparse mask inline at `packed_data[group_offsets[g]..+8]`, and delete `has_sparse` and the global `8 * G` `group_sparse_mask` directory.

### End-to-End Pipeline

```text
EncodeInput<'a>
  │
  ▼  1. INSPECT (Single unified sampler, O(1) payload bytes ≤ 128 KiB)
  │     • ValidatedInput: exact total_raw_bytes + ValidityRef::{Borrowed, Owned}
  │     • store_validity is Emit-only (ExternalValidityRows deleted; validate.rs & filter.rs
  │       treat res_len == 0 as canonical empty row across all 3 radix modes incl. SkeletonNibble16)
  │     • N == 0 or valid_count == 0 → O(1) Direct + Empty fast-path
  │     • N ≤ 512 && total_raw_bytes ≤ 128 KiB → exact full block
  │     • Otherwise → C_eff(N, avg_len) jittered 64-row strata
  │       (bitmap-guided over non-zero u64 words when valid_count * 2 < N)
  │     • Single fused pass → InspectReport:
  │         - NULL-preserving 64-row chunk slices (Chao2 + Good-Turing floor,
  │           exact 64-row MiniBlock stats, exact 8-row Stride8 stats)
  │         - Valid-only RadixSample (byte_mask, length_hist, Shannon bigram H1 + 8-gram)
  │         - Stratified 512 B tiles
  │
  ▼  2. PLAN (Pure MDL over single-source-of-truth block/wire_cost.rs)
  │     • Exact algebraic pruning (Radix64, Nibble16, Stride8, WholeDict)
  │     • Holdout split strictly for PrefixDictionary (even strata mine, odd strata eval ≤ 32 KiB)
  │     • Incompressible fast-reject (256 bytes + H0 > 7.85 + distinct_bigrams > 14_100 → Raw)
  │     • Outputs explicit BlockPlan<'a>:
  │         WholeDictFast | WholeDictWithFallback(FramedPlan<'a>) | Framed(FramedPlan<'a>)
  │     • NOTE: `FrseEncoder::estimate(...)` stops here and returns SizeEstimate!
  │
  ▼  3. EXECUTE & EMIT (Direct-to-WireBlockBuilder with LIFO Checkpoint rollback)
        • WireBlockBuilder::{checkpoint, rollback, begin_section, finish_section}
          - Symbol streams sym_stream directly, patches 4B stream_len, appends tok_wire
          - Radix & PrefixDict+Raw reserve 4*G zero bytes up front and back-patch group offsets
          - Failed Symbol encode rolls back BOTH SLOT_SYMBOL_TABLE + SLOT_RESIDUALS via Checkpoint
          - Deletes intermediate ResidualData, res_wire, +32B/+64B padding, Vec<u16>→Vec<u32>
        • Section emission order: emit residuals BEFORE Stride8 anchor finalization so
          select_stride8_anchor_wire reuses the live SymbolEncoder (0 PhraseIndex rebuilds)
        • Pre-sized from Plan's estimated compressed size; shrink_if_oversized on owned encode() only
        • Fuses all_ascii + ByteScan into existing encode/offset passes (eliminates 2 full scans)
        • WholeDictionary: scratch-probed Flat/FC16/SymbolFlat/FCSym16; materializes only 1 winner;
          returns Result<WholeDictOutcome<R>, FrseError> (no nested Result<Result<_,_>, R>)
        • PrefixDictionary: flat anchors only (never trains on prefixes)
        • Direct + Raw fast-path: streams raw rows directly into SLOT_RESIDUALS (2 passes, 1× RAM)
```

### Modular `codecs/symbol` Trainer (`train/{mod.rs, sample.rs, bpe.rs}`)
- **Owned `EncodeScratch`:** `BpeWorkspace` (dynamic pair table: 32K for U8, 128K for U12; capped retained `token_buffer`) + `Short2Scratch` (128 KiB `short2` LUT) live inside `FrseEncoder`, zero `thread_local!`s.
- **`CandidateTable` value type:** Replaces the 3 parallel `(bytes, spans, usage)` arenas and `TrainingSession` phantom typestate with two reusable `CandidateTable`s (`active`, `u8_stash`). Deletes dead `universal_present`, `evict_last_multi_byte_phrases`, and single-variant `SymbolChoice`.
- **Unbiased single-pass sampling (`train/sample.rs`):**
  - Collect up to the U12 budget once **only when `allow_u12` is true** (otherwise collect only the 16 KiB U8 budget). Use evenly-strided `coprime_stride` tiling for long rows including tail bytes, and skip `None`/empty slots without dropping to O(N) on 1 NULL.
  - Allocate a proportional budget slice of `combined_budget` to `extra` (Stride8 anchors) so anchors are never starved.
  - When `allow_u12` is true, sub-stride `rows` and `extra` **independently** from `train` (never `validation`) to build the 16 KiB U8 slice—zero spatial bias, zero `extra` starvation, strict row-disjointness.
- **Unified `PhraseIndex` builder + loaded-candidate tracking:** One generic builder shared by `SymbolEncoder` and trainer; track `LoadedCandidate::{None, U8, U12}` so `probe_wire_sizes` stops rebuilding `PhraseIndex` 2–3× per probe. Store `SymbolProbeResult` payload counts as `u64`.
- **Targeted TokBPE fixes (`train/bpe.rs`):**
  - Exact `w * (L - 1)` marginal net gain (with `hits >= 2` when `train_scale <= 1.0`).
  - Rank `pair_cands` by 1-token merge gain `expected * code_bytes - (1 + merged_len)`.
  - O(1) cross-boundary-only conflict avoidance (`used_as_right[a] == round || used_as_left[b] == round`) with widened `select_cap = add_budget * 8`.
  - Free greedy usage update during U12 `PhraseIndex` evaluation.

---

## 6. Irreducible Tradeoffs (Explicitly Accepted)

1. **Zero-escape `Symbol` `ByteScan` on multi-GiB blocks:** Keeping zero-escape is essential for branchless multi-GB/s SIMD decode. Fusing `present: [u64; 4]` (with early exit at `[u64::MAX; 4]`) into existing offset/anchor passes eliminates the standalone `scan_present_bytes` pass at zero wire cost.
2. **Adversarial distribution shift beyond sampled strata:** No $o(N)$ deterministic sampler can defeat an adversary who targets only unsampled rows. Golden-ratio jitter defeats accidental periodicity; streaming mid-encode safety valves (`WholeDictionary` wire-divergence abort with pre-computed `FramedPlan` fallback, and `PFOR` exact ceiling early-exit) bound worst-case wire bloat and encode time.
3. **Decode-speed vs. compression-ratio Pareto margins:** Centralized in `CompressionLevel` (`Fast` / `Balanced` / `Best`) rather than scattered magic numbers.
4. **Deferred `Radix` peak RAM vs. encode speed:** `AllocatingPforSink` storing only every 64th offset cuts temp offset RAM 64×; keep the count-only PFOR pre-pass only when `best_symbol` is live and large enough to matter for peak RAM.

---

## 7. Phased Execution & Verification Plan

Each commit on `redesign/sampler-trainer` is self-contained, verified with `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test`, and benchmark-gated against `main`:

1. **Commit 1 — Wire-Format Cleanups, Single-Source-of-Truth `wire_cost.rs` & Pre-1.0 API Foundations:**
   - `MiniBlockIds` inline sparse mask via `group_constant[g]` bit 31 + `SLOT_RESIDUALS` `Symbol` layout flip `[stream_len][sym_stream][tok_wire]` (updating reader/writer + golden vectors).
   - `block/wire_cost.rs` shared by all planners/emitters + byte-exact wire-cost parity test across all Stage 1 × Stage 2 × `AnchorEncoding` modes.
   - Delete `ExternalValidityRows` (`store_validity` becomes Emit-only); replace `sample_scale` with `CompressionLevel` (keeping `with_whole_dictionary(bool)`).
2. **Commit 2 — Modular `codecs/symbol` Trainer & `FrseEncoder` Ownership:**
   - Introduce `FrseEncoder` (`encode`, `encode_into`, `estimate`) owning `EncodeScratch` (`BpeWorkspace` + `Short2Scratch`), delete all encoder `thread_local!`s, clean up `frse-arrow`.
   - Split `train.rs` → `train/{mod,sample,bpe}.rs`; apply all TokBPE, U8→U12 break-even, 8 KiB incompressible bitset, proportional `extra`, independent U8/U12 sub-striding, and `u64` probe fixes.
3. **Commit 3 — Unified `Inspect` (`BlockSample`) & Shannon Bigram Radix Gate:**
   - 64-row jittered $C_{\text{eff}}(N, \bar{L})$ stratified sampling, bitmap-guided sparse-NULL discovery (`valid_count * 2 < N`), `N <= 512 && total_raw <= 128 KiB` exact gate, exact $\lfloor L/4 \rfloor$/$\lfloor L/2 \rfloor$ radix floors, uncorrected Shannon bigram $H_1$ + 8-gram gate, 64× smaller `AllocatingPforSink` offsets, full 4D domain regression test suite.
4. **Commit 4 — Unified `Plan` + Direct-to-`WireBlockBuilder` `Execute & Emit`:**
   - `WireBlockBuilder::{checkpoint, rollback, begin_section, finish_section}`, explicit `BlockPlan`, direct section emission (deleting `ResidualData`, `res_wire`, and 3× copies), scratch-probed `WholeDictionary` anchors, reused `SymbolEncoder` for `Stride8`, fused `all_ascii`/`ByteScan`, `shrink_if_oversized` on owned `encode()`, update `docs/ARCHITECTURE.md` and `docs/WIRE_FORMAT.md` (and delete this design doc in the final commit per `AGENTS.md`).
