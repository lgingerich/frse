# FRSE Fundamentals: Two-Stage Architecture, Encoding Pipeline & Decoding Internals

This guide explains **how FRSE (*Framed Residual String Encoding*) works from first principles**: the two-stage algebraic architecture, every mode available in each stage and how it is chosen, step-by-step visual walkthroughs of real strings moving through the pipeline, and the specialized SIMD / ILP techniques that make decoding far more than a simple reversal of encoding.

> For module boundaries, invariants, and crate layout, see [ARCHITECTURE.md](ARCHITECTURE.md). For the normative binary specification and golden test vectors, see [WIRE_FORMAT.md](WIRE_FORMAT.md).

---

## 1. The Core Idea: `AnchorMode × ResidualMode`

Every [`FrsePage`](../crates/frse/src/page/mod.rs) compresses a column of arbitrary byte strings (with optional SQL `NULL`s) by factoring the problem into **two orthogonal, block-uniform stages**:

1. **Stage 1 — Anchor & Prefix Framing (`AnchorMode` + prefix flags):** Removes *cross-row* redundancy (duplicate whole rows via `WholeDictionary`, local adjacent prefixes via 16-row `Delta16`, or page-wide `const_prefix`) while keeping random access `O(1)` or bounded to a 16-row restart group.
2. **Stage 2 — Uniform Block Residual Codec (`ResidualMode`):** Removes *within-row* redundancy from whatever bytes remain after Stage 1 (the *residuals*), using **one uniform codec for the entire page**.

```mermaid
flowchart LR
    Rows["Input String Rows<br/>rows[0..N] + optional NULL bitmap"] --> Sample["Stratified 64-Row Chunk Sample<br/>(&le; 128 KiB, bitmap-guided on sparse NULLs)"]
    Sample --> S1

    subgraph S1["Stage 1: Anchor & Prefix Framing (AnchorMode, 2 bits)"]
        direction TB
        DR["0: Direct<br/>Identity frame (+ optional const_prefix)"]
        D16["1: Delta16<br/>16-row restart-group prefix_lens (+ optional const_prefix)"]
        WD["2: WholeDictionary<br/>Recursive sorted-unique DICT_PAGE + 64-row MiniBlockIds"]
    end

    WD -->|"0 residual bytes"| E0["0: Empty (0 bits/char)"]

    DR -->|"Full rows or<br/>post-prefix tails"| S2
    D16 -->|"Suffixes<br/>row[cp+plen..]"| S2

    subgraph S2["Stage 2: Uniform Residual Codec (ResidualMode, 3 bits)"]
        direction TB
        SK["1: SkeletonNibble16 (&lt; 4 b/c)<br/>Fixed delimiters + 4-bit variable alphabet"]
        N16["2: Nibble16 (4 b/c = 2.0x)<br/>4-bit packed |&Sigma;| &le; 16 alphabet"]
        R64["3: Radix64 (6 b/c = 1.33x)<br/>6-bit packed |&Sigma;| &le; 64 alphabet"]
        SYM["4: Symbol (variable b/c)<br/>Zero-escape U8 / U12 16B phrases + Token-0 LongPrefix"]
        RAW["5: Raw (8 b/c)<br/>Uncompressed literal fallback"]
        RLZ["6: RowLz (variable b/c)<br/>Preset-dict row-local LZ77 (strict O(1) RA)"]
    end

    SK -.->|"FLAG_HAS_EXCEPTIONS"| PFOR["PFOR RadixExceptions<br/>Sorted (row_id, raw_residual) sidecar"]
    N16 -.->|"FLAG_HAS_EXCEPTIONS"| PFOR
    R64 -.->|"FLAG_HAS_EXCEPTIONS"| PFOR

    E0 --> Wire["FRSE v1 Wire Format<br/>16 + 4*k Header/Dir + Sections + Optional CRC32C"]
    S2 --> Wire
```

### Why This Design Works So Well

- **Block uniformity eliminates inner-loop branches:** Because every row in a page uses the same Stage 1 frame and the same Stage 2 codec, SIMD decode loops run straight-line vector instructions with zero per-row mode dispatch.
- **Fast `O(1)` / bounded-group random access:** `Direct` and `WholeDictionary` (with flat `DICT_PAGE`) resolve any row in `O(1)`, and `Delta16` reconstructs any row within its 16-row restart group in `O(|row_r|)` via backward-skip reconstruction without decoding unrelated bytes.
- **100% safe, portable SIMD:** The entire `frse` library enforces `#![deny(unsafe_code)]` and uses `fearless_simd` for portable vectorization across architectures.
- **Unified stratified sampling + zero-BPE 3-tier planning:** Before choosing modes, the encoder collects one byte-budgeted (`<= 128 KiB`) stratified 64-row sample (`Inspect`, bitmap-guided when `valid_count * 2 < N`). That single pass feeds Chao2 cardinality extrapolation, post-`const_prefix` entropy and `Delta16` telemetry, `RadixSample` discovery, and a `< 50 µs` zero-BPE 3-tier algebraic planner—training **at most one** `SymbolTable` per framed page.

---

## 2. Stage 1: Anchor & Prefix Framing (`AnchorMode`)

Stage 1 ([`src/page/encode/plan.rs`](../crates/frse/src/page/encode/plan.rs)) runs a `< 50 µs` zero-BPE 3-tier algebraic planner over [`AnchorSample`](../crates/frse/src/page/encode/inspect.rs): **Tier 0** (`WholeDictionary`), **Tier 1** (tail-filtered prefix-aware `Radix` across `Direct`, `const_prefix`, and `Delta16`), and **Tier 2** (`Delta16` vs `Direct` + exact wire-floor `skip_symbol`).

| Tag | Mode | Best For | Selection Tier | Per-Row Metadata | Residual Stage |
| :-: | :--- | :--- | :--- | :--- | :--- |
| `0` | **`Direct`** | Unsorted URLs/ARNs, UUIDs, hex/Base64 tokens, prose, JSON, short or unprefixed strings | Tier 1 (`RadixFast` with optional `const_prefix`) or Tier 2 (`Symbol` with Token-0 `LongPrefix` / `Raw`) | None (`0 B`) | Any Stage 2 mode |
| `1` | **`Delta16`** | Sorted / locally clustered keys, URLs, timestamps, file paths, recursive `dict_page`s | Tier 1 (`Delta16 + Radix`) or Tier 2 (`Delta16 + Symbol/Raw`, beating `Direct + LongPrefix` by margin) | `[5] AUX`: 16-row restart-group `prefix_lens` (`IndexedPackedU32`) | Any Stage 2 mode |
| `2` | **`WholeDictionary`** | Low-cardinality enums, status codes, countries, repeated tags, high-NULL columns | Tier 0: cardinality/byte/uniqueness caps + recursive `W_wd < W_framed * 0.96` | `[2] DICT_IDS`: 64-row `MiniBlockIds` (constant RLE, inline sparse, or bit-packed) | Always `Empty` |

### Details on Each Stage 1 Option

#### `0: Direct` — Identity Frame (+ Optional `const_prefix`)
- **How it works:** Passes rows straight into Stage 2 with zero per-row prefix metadata, optionally stripping a verified page-wide `[3] CONST_PREFIX` (`FLAG_HAS_CONST_PREFIX`, with `FLAG_CONST_PREFIX_ALLOWS_EMPTY` when valid-empty/NULL rows coexist).
- **Unsorted hot prefixes (`LongPrefix`):** When `Direct` pairs with `Symbol`, unsorted shared prefixes (`17..=272 B`, e.g. `https://api.example.com/v1/`, `arn:aws:s3:::`) are mined directly into `SymbolTable`'s Token-0 `LongPrefix` tier (`HAS_LONG_PREFIXES_FLAG = 0x80`) with zero separate anchor-ID section.

#### `1: Delta16` — 16-Row Restart-Group Prefix Frame (+ Optional `const_prefix`)
- **How it works:** Divides rows into independent 16-row groups (`DELTA16_GROUP_SIZE = 16`, 4 groups per 64-row SIMD quarter). Within each group, the first non-empty row is a standalone leader (`plen = 0`), and each subsequent valid row records `plen = lcp_len(prev_nonempty_body, cur_body)` in `[5] AUX` (`IndexedPackedU32`) while emitting only its suffix `cur_body[plen..]` to Stage 2.
- **Bounded-group random access (`O(|row_r|)`):** To decode row `r` inside group `[g0..g0+16)`, FRSE walks backward over `prefix_lens` within those `<= 16` rows, decoding only the minimal suffix slices that actually contribute bytes to `row[r]` (never materializing discarded tails of earlier rows).

#### `2: WholeDictionary` — Recursive Sorted-Unique `DICT_PAGE` + `MiniBlockIds`
- **How it works:** Every unique non-null string in the page is deduplicated and sorted into an embedded recursive `Framed` [`FrsePage`](../crates/frse/src/page/mod.rs) in `[1] DICT_PAGE` (`FLAG_SORTED_UNIQUE`, nesting depth `<= 1`, no inner validity/checksum), paired with 64-row `MiniBlockIds` in `[2] DICT_IDS`. (If `WholeDictionary` exceeds its cardinality or byte budget mid-encode, the encoder cleanly falls back to Tier 1/2 with `WholeDictionary` excluded.)
- **64-row `MiniBlockIds` ([`src/codecs/mini_block.rs`](../crates/frse/src/codecs/mini_block.rs)):** Row IDs are grouped into 64-row mini-blocks:
  - `GroupKind::Constant(id)` — all 64 rows share one ID (RLE in 1–4 bytes total),
  - `GroupKind::Sparse { base_id, exc_mask }` — most rows share `base_id` and only the lanes set in the inline 64-bit `exc_mask` store bit-packed exception IDs (selected canonically only when strictly smaller than `Packed`), or
  - `GroupKind::Packed` — bit-packed using the exact minimal `bit_width = ceil(log2(distinct))`.
- **Recursive dictionary compression:** Small or incompressible dictionaries (`< 512 B` or failing `anchor_compact_margin_percent()`) stay zero-copy flat `Direct + Raw` (enabling zero-copy `WholeDictView::flat_bytes_range()` and `O(log D)` binary search). Larger structured dictionaries recursively reuse the full `Framed` codec (`const_prefix`, `Delta16`, `Radix`, `Symbol` + `LongPrefix`) with zero duplicate anchor-codec code.

---

## 3. Stage 2: Uniform Block Residual Codec (`ResidualMode`)

Stage 2 ([`src/page/encode/residual.rs`](../crates/frse/src/page/encode/residual.rs)) encodes the stream of residuals (or full rows under `Direct`) using **one uniform codec** chosen in order of information-theoretic code rate (from `0 bits/char` up to `8 bits/char`).

| Tag | Mode | Code Rate | Compression | Target Data | Supports PFOR Exceptions? |
| :-: | :--- | :---: | :---: | :--- | :---: |
| `0` | **`Empty`** | `0 bits/char` | `∞` | `WholeDictionary`, empty/all-NULL blocks, or all-empty residuals | No |
| `1` | **`SkeletonNibble16`** | `< 4 bits/char` | `> 2.0x` | Fixed-length (`12..=64B`) strings with constant delimiters + `<= 16`-char variable positions (UUIDs, ISO timestamps, MAC addresses) | **Yes** |
| `2` | **`Nibble16`** | `4 bits/char` | `2.0x` | Variable-length strings over `<= 16` distinct bytes (hex hashes, numeric strings, DNA) | **Yes** |
| `3` | **`Radix64`** | `6 bits/char` | `1.33x` | Strings over `<= 64` distinct bytes (Base58, Base62, Base64, ULIDs, JWT tokens) | **Yes** |
| `4` | **`Symbol`** | Variable (`U8`: 1B/phrase, `U12`: 1.5B/phrase) | Typically `1.5x–4x+` | General text, prose, JSON, URLs, logs, SQL, arbitrary UTF-8/binary | No (zero-escape covers all 256 bytes) |
| `5` | **`Raw`** | `8 bits/char` | `1.0x` | Incompressible random binary / high-entropy bytes where no codec beats raw size | No |
| `6` | **`RowLz`** | Variable (literals + back-references) | Typically `2x–10x+` | Multi-kilobyte JSON/HTML payloads and heterogeneous structured blobs | No |

### Stage 2 Selection Flow (MDL + Entropy Bypass)

```mermaid
flowchart TD
    In["Residuals (total_res_bytes)"] --> Z{"total_res_bytes == 0?"}
    Z -->|Yes| Empty["0: Empty"]
    Z -->|No| R4{"Try 4-bit Radix<br/>(SkeletonNibble16, then Nibble16)<br/>within PFOR budget & beats Raw?"}
    R4 -->|Yes| OutR4["1: SkeletonNibble16 or 2: Nibble16"]
    R4 -->|No| R64Probe{"Radix64 sample candidate?<br/>(|&Sigma;| &le; 64 or top-64 &ge; 95%)"}
    R64Probe -->|"Yes + High Entropy<br/>(H1 + 8-gram gate)"| TryR64Fast{"Try Radix64<br/>(beats Raw?)"}
    TryR64Fast -->|Yes| OutR64["3: Radix64"]
    TryR64Fast -->|No| TrainSym
    R64Probe -->|"No, or Low Entropy<br/>(defer Radix)"| TrainSym["Train / Reuse SymbolTable (U8 vs U12)<br/>Encode rows & compute symbol wire bytes"]
    TrainSym --> MDL{"Compare exact wire bytes:<br/>Symbol vs deferred Radix vs RowLz (-5% margin) vs Raw"}
    MDL -->|"RowLz beats Symbol by >= 5% & beats Raw"| OutRlz["6: RowLz"]
    MDL -->|"deferred Radix < min(Symbol, Raw)"| OutR464["1/2/3: Deferred Radix"]
    MDL -->|"Symbol < Raw"| OutSym["4: Symbol (U8 or U12)"]
    MDL -->|"Otherwise"| OutRaw["5: Raw"]
```

### Details on Each Stage 2 Option

#### `0: Empty`
Used when every residual has length 0 (`WholeDictionary`, empty block, all-NULL tiny block, or every row exactly equaled its anchor). Emits zero residual payload bytes.

#### `1: SkeletonNibble16` — Constant Delimiters + 4-Bit Variable Packing
- **Discovery:** Triggered when a single length `L` in `12..=64` accounts for `>= 92%` of valid sampled rows. Positions where a byte repeats in `>= 98%` of length-matching sampled rows become constant template bytes (requiring `>= 3` constant positions and `>= 5` variable positions).
- **Encoding:** Constant bytes are stored **once** in a [`SkeletonTemplate`](../crates/frse/src/codecs/radix/mod.rs) (`total_len`, 64-bit `const_mask`, and the constant bytes). Only the `var_len` variable characters are extracted and packed 2-per-byte into 4-bit nibbles using [`Alphabet16`](../crates/frse/src/codecs/radix/mod.rs) (`n0 | (n1 << 4)`).
- **Result:** For a 36-byte UUID (`32` hex chars + `4` hyphens), every row compresses to **16 bytes** (`2.25x` compression, `3.56 bits/char`).

#### `2: Nibble16` — 4-Bit Alphabet Packing
- **Discovery:** Triggered when the block's byte alphabet has `<= 16` distinct bytes (or top-16 bytes cover `>= 95%` of valid sampled rows for PFOR dirty columns), with `total_raw_bytes >= nonempty_rows * 6`.
- **Encoding:** Stores the 16-byte `Alphabet16` table once, then packs every 2 input bytes into 1 output byte: `inv[c0] | (inv[c1] << 4)`. If a row has odd length, the upper nibble of the final byte is `0`.
- **Zero stored offsets:** Because each row's packed byte length is strictly `ceil(res_len / 2)` (or `0` if it is `NULL` or a PFOR exception), `Nibble16` does **not** serialize a residual offsets array on the wire.

#### `3: Radix64` — 6-Bit Alphabet Packing with Bigram-Entropy Bypass
- **Discovery:** Triggered when the valid sample has `<= 64` distinct bytes (or top-64 cover `>= 95%` of valid sampled rows).
- **Smart Bigram-Entropy Bypass:** ASCII prose often uses `<= 64` distinct characters, but `Symbol` compresses prose much better than `1.33x` (`Radix64`). Conversely, Base58/Base62/Base64/ULID/JWT tokens are high-entropy and `Symbol` wastes time training only to lose to `Radix64`. FRSE evaluates an uncorrected Shannon bigram entropy (`H1`) + 8-gram uniqueness gate on the sample:
  - **High entropy:** `Radix` runs *immediately* in Tier 1 (`RadixFast`), completely skipping `SymbolTable` training.
  - **Low entropy:** `Radix` is forwarded to Tier 2 as `DeferredRadix` and only chosen if its exact wire size beats both `Symbol` and `Raw` (MDL selection).
- **Encoding:** Packs every 4 characters (`4 × 6 = 24 bits`) into 3 bytes (little-endian bit order). Just like `Nibble16`, row payload offsets are deterministic (`ceil(res_len * 6 / 8)`) and omitted from the wire.

#### `4: Symbol` — Zero-Escape Dual-Width 16B Phrase Table
FRSE's general-purpose compressor ([`src/codecs/symbol/`](../crates/frse/src/codecs/symbol/mod.rs)), inspired by FSST/OptFSST but engineered around five key properties:

1. **Strictly Zero Escapes:** Before training starts, a single pass records every distinct byte present in the block into a 256-bit mask and guarantees a 1-byte symbol for each of them. Because *every* byte is representable as a symbol, there is **no escape code** and **no escape branch** in the encoder or decoder.
2. **16-Byte Phrases (`u8x16` Single-Register Loads/Stores):** Phrases grow up to 16 bytes so every phrase fits in a single 128-bit SIMD register.
3. **Progressive `Geo-LPM-BPE` Trainer ([`src/codecs/symbol/train/`](../crates/frse/src/codecs/symbol/train/mod.rs)):**
   - Starts with a fast 8 KiB L1d incompressible-binary bitset reject, then runs unified `U8`/`U12` progressive geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`, default `4` rounds via `CodecConfig::train_rounds`, valid range `1..=5`) aligned directly with the greedy `PhraseIndex` + `short2` encoder.
   - Round 0 counts byte bigrams directly; Round 1 uses a `short2`-only fast path; subsequent rounds tokenize with `PhraseIndex`, merge highest-savings adjacent pairs with Good-Turing symbol pruning, and sort surviving symbols by frequency so hot phrases cluster in the lowest cache lines of the decode table.
4. **Dual-Width Out-of-Sample Gating (`U8` vs `U12`):**
   - **`SymbolWidth::U8`** (`<= 256` symbols, `1 byte/token`): `table16` is `256 × 16B = 4 KB` (fits comfortably inside L1 data cache).
   - **`SymbolWidth::U12`** (`<= 4096` symbols, `1.5 bytes/token`): `table16` is `4096 × 16B = 64 KB` (L2-resident), packing 2 tokens into 3 bytes **continuously across row boundaries** with zero per-row alignment padding (`offsets` stores *token* indices, not byte offsets).
   - Trains `U8` natively first and skips `U12` entirely whenever `config.symbols_max() <= 256` or the exact `u12_wire_floor` proves `U12` cannot beat `U8`; otherwise selects `U12` only when it strictly beats `U8` on out-of-sample wire bytes (dictionary + payload).
5. **Token-0 `LongPrefix` Tier (`17..=272 B`):** On `Direct` pages with prefix framing enabled, [`src/codecs/symbol/train/long_prefix.rs`](../crates/frse/src/codecs/symbol/train/long_prefix.rs) mines frequent unsorted row-head prefixes via a 4-byte prefilter + sorted LCP monotone stack, strips them before body BPE runs, and validation-prunes them after BPE against actual body-token costs. Surviving prefixes occupy codes `body_count..symbol_count` and are valid only as Token 0 of a row, giving `Direct + Symbol` strong unsorted-URL/ARN compression with zero separate anchor-ID section.

#### `5: Raw` — Uncompressed Fallback
Stores literal residual bytes verbatim with zero compression overhead whenever no other mode strictly reduces wire size.

#### `6: RowLz` — Strict-`O(1)` Preset-Dictionary Row-Local LZ77
Used for long structured payloads (multi-kilobyte JSON/HTML documents, XML, logs) where within-row and cross-row repetition extends far beyond 16-byte `Symbol` phrases ([`src/codecs/row_lz.rs`](../crates/frse/src/codecs/row_lz.rs)):
- **Strict `O(1)` random access:** Every row is compressed independently against an optional shared preset dictionary mined via two-occurrence bidirectional extension—never referencing earlier rows—with `IndexedPackedU32` per-row compressed lengths in `[7] RESIDUALS`.
- **Decode-speed margin:** Selected only when its exact wire size beats `Symbol` by at least 5% (and beats `Raw`), preserving `Symbol`'s SIMD decode throughput when sizes are close.

#### Cross-Cutting: PFOR-Style Sparse Radix Exceptions (`RadixExceptions`)
Real-world structured columns are rarely 100% clean — a UUID column has occasional `"N/A"`, `"null"`, `""`, or malformed rows. Without patching, a single `"N/A"` would disqualify the entire block from `SkeletonNibble16`, `Nibble16`, or `Radix64`.

- **How it works:** If a radix candidate covers `>= 95%` of valid sampled rows, the encoder proceeds uniformly. Any non-null row violating the alphabet or skeleton is routed to [`RadixExceptions`](../crates/frse/src/codecs/radix/mod.rs) (sorted `row_ids`, `offsets`, and raw `data`), and receives **0 bytes** in the compressed stream. SQL `NULL` rows are skipped during radix discovery and encoding and never consume the exception budget.
- **Strict budget:** Exceptions are accepted only if they account for `<= 6.25%` of rows (`rows.len() / 16`), `<= 10%` of raw bytes, and total wire bytes (including exception sidecar) still strictly beat the ceiling.
- **Zero cost on clean blocks:** When there are no outliers, `flags` bit 7 (`has_exceptions`) is `0`, `exceptions` is `None`, and zero wire bytes or decode branches are paid.

### Mode Compatibility Matrix

| Stage 1 \ Stage 2 | `Empty` | `SkeletonNibble16` | `Nibble16` | `Radix64` | `Symbol (U8/U12)` | `Raw` | `RowLz` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Direct`** *(+ optional `const_prefix`)* | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+ `LongPrefix`) | Allowed | Allowed |
| **`Delta16`** *(+ optional `const_prefix`)* | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed | Allowed | Allowed |
| **`WholeDictionary`** | Always | — | — | — | *(recursive `DICT_PAGE`)* | — | — |

---

## 4. Visual Examples: Strings Going Through the Encoding Pipeline

### Example A: Unsorted URLs → `Direct` + `Symbol (U8 + Token-0 LongPrefix)`

Suppose a block contains unsorted API/CDN URLs (illustrative slice of a larger block):

```text
Row 0: "https://api.example.com/v1/users/42"    (35 B)
Row 1: "https://cdn.example.com/img/logo.png"   (36 B)
Row 2: "https://api.example.com/v1/orders/99"   (36 B)
Row 3: "http://localhost/health"                (23 B)
```

#### Step 1 — Stage 1 (`Direct`) + `LongPrefix` Mining

Adjacent rows diverge early (so `Delta16` does not win), and there is no single page-wide `const_prefix` covering all four rows (`https://` vs `http://`). Tier 2 selects `Direct`, and `SymbolTable::train` mines frequent `17..=272 B` row-head prefixes before running body BPE:

```text
Mined Token-0 LongPrefix Tier (codes body_count..symbol_count):
  LP 0: "https://api.example.com/v1/"  (27 B)
  LP 1: "https://cdn.example.com/"     (24 B)

Stripped Remainders Fed to Body BPE:
  Row 0 ──► [LP 0] + "users/42"                 (8 B)
  Row 1 ──► [LP 1] + "img/logo.png"             (12 B)
  Row 2 ──► [LP 0] + "orders/99"                (9 B)
  Row 3 ──►          "http://localhost/health"  (23 B — no LP match)
```

#### Step 2 — Stage 2 (`Symbol U8`): Train Body Phrase Table & Tokenize

Body BPE trains `1..=16 B` phrases on the stripped remainders (then validation-prunes `LongPrefix` entries against actual body-token costs):

```text
Trained SymbolTable (U8, illustrative subset — every present single byte also has a code):
  Body codes (0..body_count):
    0x00: "users/"    0x01: "orders/"   0x02: ".png"
    0x03: "http://localhost"  0x04: "42"  0x05: "99"  0x06: "img/" ... (+ all single bytes)
  Token-0 LongPrefix codes (body_count..symbol_count):
    0xF0: "https://api.example.com/v1/"
    0xF1: "https://cdn.example.com/"

Greedy Longest-Match Encoding (Token 0 checks LongPrefix first, then body phrases):
  Row 0 ──► [0xF0, 0x00, 0x04]                    (3 B, was 35 B)
  Row 1 ──► [0xF1, 0x06, 'l','o','g','o', 0x02]   (7 B, was 36 B)
  Row 2 ──► [0xF0, 0x01, 0x05]                    (3 B, was 36 B)
  Row 3 ──► [0x03, '/', 'h', ...]                 (8 B, was 23 B)

Continuous Token Stream & Offsets:
  payload: [0xF0, 0x00, 0x04 | 0xF1, 0x06, ..., 0x02 | 0xF0, 0x01, 0x05 | 0x03, ...]
  offsets: [0, 3, 10, 13, 21]   (stored on wire via IndexedPackedU32 counts: [3, 7, 3, 8])
```

No separate anchor table or per-row anchor-ID array is needed: every matched row pays a single token-0 code for its full `17..=272 B` prefix.

---

### Example B: UUIDs with a Dirty Sentinel → `Direct` + `SkeletonNibble16` + PFOR `RadixExceptions`

Suppose a block contains 36-byte lowercase UUIDs plus one dirty `"N/A"` row:

```text
Row 0: "550e8400-e29b-41d4-a716-446655440000"   (36 B)
Row 1: "N/A"                                    ( 3 B — dirty sentinel!)
Row 2: "6ba7b810-9dad-11d1-80b4-00c04fd430c8"   (36 B)
```

#### Step 1 — Stage 1 (`Direct`)
Unique values, no shared prefix → `Direct` (0 framing bytes).

#### Step 2 — Stage 2 (`SkeletonNibble16` + `RadixExceptions`)

1. **Skeleton discovery:** `len = 36` dominates (`>= 92%` of valid sample). Positions `8, 13, 18, 23` are `'-'` in `>= 98%` of length-36 rows:
   ```text
   Index:     01234567 8 9...12 13 14..17 18 19..22 23 24..........35
   Row 0:     550e8400 - e29b   -  41d4   -  a716   -  446655440000
   const_mask:00000000 1 0000   1  0000   1  0000   1  000000000000   (4 bits set)
   template:  ........ - ....   -  ....   -  ....   -  ............
   var_len = 32 variable hex positions
   ```
2. **4-bit alphabet discovery (`Alphabet16`):**
   ```text
   Alphabet16: ['0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f']
   Nibble:       0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
   ```
3. **Nibble packing (2 variable chars → 1 byte: `lo | (hi << 4)`):**
   ```text
   Row 0 variable chars:  '5' '5' | '0' 'e' | '8' '4' | '0' '0' | 'e' '2' | ... (32 chars)
   Nibbles (lo, hi):     ( 5,  5)  ( 0, 14)  ( 8,  4)  ( 0,  0)  (14,  2)
   Packed bytes (hex):     0x55      0xE0      0x48      0x00      0x2E     ... (16 bytes!)
   ```
4. **PFOR exception isolation for Row 1 (`"N/A"`):**
   `skeleton.matches_row("N/A", &alpha)` is `false`, so Row 1 emits **0 bytes** into the nibble payload and is recorded in `RadixExceptions`:
   ```text
   Compressed nibble payload (32 B total):
     [ Row 0: 16 bytes (0x55, 0xE0, ...) ] [ Row 1: 0 bytes! ] [ Row 2: 16 bytes (0xB6, 0x7A, ...) ]
     In-memory offsets: [0, 16, 16, 32]     <-- offsets[1] == offsets[2] flags exception/empty!

   RadixExceptions sidecar (flags bit 7 = 1):
     row_ids: [1]
     offsets: [0, 3]
     data:    b"N/A"
   ```

Every valid 36-byte UUID shrinks to **16 bytes** (`2.25x`), while `"N/A"` costs just a few bytes in the sidecar and **never slows down the clean SIMD decode loop**.

---

### Example C: Sorted Keys → `Delta16` + `Nibble16`

Suppose a sorted column contains timestamped hex event IDs:

```text
Row 0:  "2026-04-01T12:00:00Z/00a1f9"   (27 B)  <-- Group 0 leader (row 0 = group 0 * 16)
Row 1:  "2026-04-01T12:00:00Z/00a20b"   (27 B)
Row 2:  "2026-04-01T12:00:00Z/00a214"   (27 B)
...
Row 16: "2026-04-01T12:00:01Z/9f0012"   (27 B)  <-- Group 1 leader (row 16 = group 1 * 16)
```

#### Step 1 — Stage 1 (`Delta16` + optional `const_prefix`)
Adjacent rows share ~24 bytes of prefix (and if every row shares `"2026-04-01T12:00:"`, `[3] CONST_PREFIX` strips that globally first). Within each 16-row restart group, `Delta16` stores `plen = lcp_len(prev_row, cur_row)` in `[5] AUX`:

```text
Per-Row Split (group leader at row % 16 == 0 has plen = 0):
  Row 0:  plen = 0  ──► suffix = "2026-04-01T12:00:00Z/00a1f9" (27 B — group leader)
  Row 1:  plen = 24 ──► suffix = "20b"                         (3 B)
  Row 2:  plen = 24 ──► suffix = "214"                         (3 B)
```

#### Step 2 — Stage 2 (`Nibble16`)
Every remaining suffix character belongs to `0-9a-f` (after stripping any global `const_prefix`, or in `Radix64` across leaders + suffixes). `Nibble16` packs 2 hex digits per byte (`"20b"` → 2 bytes: `0x02, 0x0B`; `"214"` → 2 bytes: `0x12, 0x04`). Total residual size drops by **2.0x** on top of the prefix removal.

---

### Example D: Low-Cardinality Enum Column → `WholeDictionary` + `Empty`

Suppose a 128-row status column has only 3 distinct values (`"ERROR"`, `"OK"`, `"PENDING"` — sorted lexicographically), with rows `0..63` all `"OK"` and rows `64..127` mixed:

```text
DICT_PAGE (strictly sorted, distinct = 3, bit_width = ceil(log2(3)) = 2 bits):
  ID 0: "ERROR"
  ID 1: "OK"
  ID 2: "PENDING"

MiniBlockIds (64-row groups):
  Group 0 (rows   0..63):  GroupKind::Constant(1)  ──► 1 byte (just ID = 1!)
  Group 1 (rows  64..127): GroupKind::Packed       ──► 64 × 2 bits = 16 bytes!
                           [id64 | id65<<2 | id66<<4 | id67<<6, ...]

Stage 2: ResidualMode::Empty (0 bytes)
```

If Group 1 instead had 62 `"OK"` rows and only 2 `"ERROR"` rows, `MiniBlockIds` would emit `GroupKind::Sparse { base_id: 1, exc_mask }` whenever the sparse encoding is strictly smaller than `Packed`.

---

### Bit-Level Packing Reference: `Radix64` and Continuous `Symbol (U12)`

Two codecs pack sub-byte-aligned units continuously in little-endian bit order:

```text
1. Radix64: 4 characters (6 bits each = 24 bits) ──► 3 bytes (per row)

   Chars:   c0 (6b)    c1 (6b)    c2 (6b)    c3 (6b)
           [5..0]     [5..0]     [5..0]     [5..0]
              │       ┌──┴──┐    ┌──┴──┐       │
              ▼       ▼     ▼    ▼     ▼       ▼
   Bytes:  [ c1[1:0] | c0[5:0] ] [ c2[3:0] | c1[5:2] ] [ c3[5:0] | c2[5:4] ]
                  Byte 0                Byte 1                Byte 2

2. Symbol (U12): 2 tokens (12 bits each = 24 bits) ──► 3 bytes (continuous ACROSS rows!)

   Tokens:   t0 (12 bits: 0..4095)       t1 (12 bits: 0..4095)
            [11..8][7..0]               [11..4][3..0]
               │     │                     │     │
               │     ▼                     │     │
   Bytes:   [ t0[7:0] ]   [ t1[3:0] | t0[11:8] ]   [ t1[11:4] ]
              Byte 0             Byte 1               Byte 2

   Note: Row 0 may end at an ODD token index (t = 3), so Row 1 begins at the
   upper nibble of Byte 4! Zero alignment padding is wasted between rows.
```

---

## 5. Decoding: Why It Is Much More Than Reversing Encoding

*(For the exact `FRSE` v1 compact `16 + 4*k`-byte binary header, bitmask section directory, canonical validation rules, and golden vectors defined in [`src/page/layout.rs`](../crates/frse/src/page/layout.rs), see [WIRE_FORMAT.md](WIRE_FORMAT.md).)*

A naive decoder would simply invert Stage 2 then Stage 1 one row at a time. FRSE's decoder ([`src/page/layout.rs`](../crates/frse/src/page/layout.rs), [`src/page/decode/`](../crates/frse/src/page/decode/mod.rs), [`src/codecs/symbol/decode.rs`](../crates/frse/src/codecs/symbol/decode.rs), [`src/codecs/radix/decode.rs`](../crates/frse/src/codecs/radix/decode.rs)) is split into **zero-copy wire opening (`FrsePage::open` / `open_trusted`)** and **materialization (`decode().all` / `range` / `indices` / `row`)**, using several non-obvious techniques to reach multi-GB/s throughput in 100% safe Rust.

### A. What Happens Upfront in `FrsePage::open()` vs `open_trusted()`

Opening a page from wire bytes never copies payload sections:

1. **Zero-Copy `ValidatedLayout` (`O(1)` in `open_trusted`):** Parses the `16 + 4*k`-byte header and bitmask section directory into a `Copy` `ValidatedLayout` pointing directly into the borrowed wire slice (zero heap allocation, suitable for `mmap` and `Arc<[u8]>` page caches).
2. **Hardened Single-Pass Canonical Validation (`FrsePage::open`):** On untrusted wire bytes, [`src/page/validate.rs`](../crates/frse/src/page/validate.rs) verifies `DecodeOptions` ceilings, section bounds, nesting depth `<= 1` on `WholeDictionary`'s embedded `DICT_PAGE`, `FLAG_SORTED_UNIQUE` strict lexicographic ordering, every `IndexedPackedU32` group's minimal bit width, every symbol code (enforcing Token-0-only `LongPrefix` placement), decoded lengths, `MiniBlockIds`, radix digits/padding bits, and optional CRC32C—keeping validation memory strictly `O(wire_bytes)`.
3. **Directory-Indexed `O(1)` Offsets (`IndexedPackedU32` & Group Offsets):**
   - `[4] ROW_LENS` and `[5] AUX` (`Delta16` `prefix_lens`) use zero-copy `IndexedPackedU32<'a>` views with per-64-row cumulative group sums, giving `O(1)` `byte_len(row_id)` and `O(1)` group jumps without materializing an `O(N)` offset array on open.
   - `Radix` (`Nibble16`, `SkeletonNibble16`, `Radix64`) and `const_prefix + Raw` with empty/NULL rows store a compact `u32` per-64-row `group_offsets` directory at the start of `[7] RESIDUALS` so random access and 4-quarter SIMD splits jump straight to any 64-row group in `O(1)`.
4. **Power-of-2 Padded `table16` Decode Tables:** When materializing or filtering a `Symbol` page, `SymbolTable` expands body phrases into fixed-stride arrays (`table16: Vec<[u8; 16]>` and `lens_pad: Vec<u8>` of power-of-two capacity `256` for `U8`, `512`/`1024`/`2048`/`4096` for `U12`) so Rust/LLVM statically elides per-token bounds checks via `& (N - 1)`.

---

### B. Bulk Decode (`decode_all`): 6 Key Speed Tricks

#### 1. Four-Quarter ILP (Instruction-Level Parallelism)
Variable-length decoding has a fundamental serial bottleneck: you cannot know the output write address of token `k+1` until you load `lens[token[k]]` and add it to `pos`. On a modern out-of-order CPU, that serial dependency chain stalls the pipeline while waiting on cache/store-forwarding latency.

FRSE breaks that dependency chain **on a single core** by splitting the output buffer into **4 disjoint mutable quarters** (`q0, q1, q2, q3`) using safe Rust `split_at_mut`, anchored at `row_out_offsets[k1/k2/k3]` (or `group_out_offsets` for `WholeDictionary`):

```text
Output buffer `out`:
┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
│    Quarter 0     │    Quarter 1     │    Quarter 2     │    Quarter 3     │
│  rows 0 .. k1    │  rows k1 .. k2   │  rows k2 .. k3   │  rows k3 .. N    │
│    pos0 ──►      │    pos1 ──►      │    pos2 ──►      │    pos3 ──►      │
└──────────────────┴──────────────────┴──────────────────┴──────────────────┘
         ▲                  ▲                  ▲                  ▲
         └──────────────────┴──────────────────┴──────────────────┘
          Single loop advances all 4 independent streams in lockstep!
          (4x memory-level parallelism, zero data hazards between quarters)
```

This 4-quarter pattern runs across **all** major decode paths: `WholeDictionary`, `Direct + Symbol (U8/U12)`, `Direct + Nibble16 / SkeletonNibble16 / Radix64`, and `Delta16` (where each 64-row group splits cleanly into 4 independent 16-row restart groups).

#### 2. Overlapping Fixed-Width SIMD Over-Stores ("Store 16, Advance by `len`")
When decoding a `Symbol` token of length 1..16 (or copying a `WholeDictionary` anchor or prefix), branching on length or calling variable-size `memcpy` is slow. Instead, `out` is allocated with `+64B` (`DECODE_BUFFER_PADDING`) tail padding and every token executes a **single unconditional 16-byte SIMD store**:

```text
Suppose token 0 = "http" (len = 4), token 1 = "s://" (len = 4):

  Step 1: store all 16B of table16[tok0] at dst[0..16]:
          [ h  t  t  p | 0  0  0  0  0  0  0  0  0  0  0  0 ]
          pos += 4 ────▲

  Step 2: store all 16B of table16[tok1] at dst[4..20] (overwrites zero tail!):
          [ h  t  t  p | s  :  /  / | 0  0  0  0  0  0  0  0  0  0  0  0 ]
          pos += 4 ─────────────────▲
```

The same trick applies to `WholeDictionary` (`copy_anchor_simd16` / `simd32` / `simd64` selected once per 64-row group based on `max_len`) and `const_prefix` copies.

#### 3. Batched Safe Output Windows (Zero Bounds Checks Without `unsafe`)
In safe Rust, indexing `dst[p..p + 16]` inside an inner loop normally emits a bounds check on every token. FRSE eliminates those checks cleanly:
- Once every 4 tokens, the loop borrows a 4-token input chunk and a `128`-byte output chunk (`first_chunk_mut::<128>()`).
- Inside the 4-token batch, each length advance uses `lens[x] & 31`. Because the compiler knows `lp` increases by at most `31` per step (`3 * 31 + 16 = 109 <= 128`), LLVM proves every `d[lp..lp + 16]` write is in bounds and **elides every bounds check**.

#### 4. Branchless `Symbol (U12)` Word Unpacking with Parity Shift
Because `U12` tokens are packed continuously across row boundaries, a quarter or row may start on an **odd** token index `t` (starting at bit 4 of byte `(t * 3) >> 1`). Rather than branching on even/odd per token:
- Compute the parity shift **once**: `sh = (t & 1) * 4` (`0` for even, `4` for odd) and starting byte `b = (t * 3) >> 1`.
- Each iteration loads 8 bytes as a little-endian `u64`, shifts right by `sh`, and extracts **4 complete 12-bit tokens (`48 bits`) at once**:
  ```text
  w = u64::from_le_bytes(payload[b..b+8]) >> sh
  c0 = (w      ) & 0xFFF
  c1 = (w >> 12) & 0xFFF
  c2 = (w >> 24) & 0xFFF
  c3 = (w >> 36) & 0xFFF
  b += 6   // 4 tokens × 1.5 bytes = 6 bytes; parity never changes!
  ```

#### 5. In-Register SIMD Swizzles for Radix Modes (No Scalar Bit Loops)
Instead of unpacking nibbles or 6-bit fields character-by-character, all three radix codecs run pure `fearless_simd` register pipelines ([`src/codecs/radix/decode.rs`](../crates/frse/src/codecs/radix/decode.rs)):

- **`Nibble16` (`decode_nibble16_simd`):** Loads 16 packed bytes (`u8x16`), splits into low/high nibbles (`p & 0x0F`, `p >> 4`), translates both via 16-byte register table lookup (`lut.swizzle_dyn`), and interleaves them with `lo.zip_low(hi)` + `lo.zip_high(hi)` — producing **32 decoded bytes from 16 packed bytes** in a handful of instructions.
- **`SkeletonNibble16` (`SkeletonTemplate::decode_row_simd`):** For skeletons with `var_len <= 32` and `total_len <= 48` (like 36-byte UUIDs), unpacks the 32 variable bytes into `(v0, v1)`, then scatters them around the delimiter gaps and injects the constant bytes in 1–3 chunks using preloaded `SkeletonSimdRegisters`:
  ```text
  out_chunk[c] = v0.concat_swizzle_dyn_precise(v1, skel_regs.idx[c]) | skel_regs.cval[c]
  ```
  (Constant positions have `idx = 64` so `concat_swizzle_dyn_precise` outputs `0`, and `| cval` fills in the delimiter byte — zero branches.)
- **`Radix64` (`decode_radix64_simd`):** Shuffles 12 packed bytes into four 32-bit lanes (`u32x4`), bit-scatters the four 6-bit digits into four separate bytes (`(w & 0x3F) | ((w << 2) & 0x3F00) | ((w << 4) & 0x3F0000) | ((w << 6) & 0x3F000000)`), and looks up **32 output bytes at once** across the 64-byte alphabet split across two `u8x32` registers (`regs.lo.concat_swizzle_dyn(regs.hi, indices)`).

#### 6. Two-Pass PFOR Patching & Exponential Constant-Run Doubling
- **Deferred PFOR exception patching:** During the uniform SIMD decode loop of `Nibble16`, `SkeletonNibble16`, or `Radix64`, an exception or `NULL` row simply has `ps == pe` (0 compressed bytes) and is skipped without touching `RadixExceptions`. Once all rows finish, the post-pass iterates only the few outlier entries and copies their raw bytes into place.
- **`WholeDictionary` constant-run doubling:** When a 64-row mini-block is `GroupKind::Constant(c)`, [`src/page/decode/whole_dict.rs`](../crates/frse/src/page/decode/whole_dict.rs) copies the string once and then uses `copy_within` doubling (`1 → 2 → 4 → 8 → 16 → 32 → 64`), filling 64 rows in `6` vectorized copies instead of `64`.

---

### C. Fast `O(1)` / Bounded-Group Random Access & Vectorized Late Materialization

Random access takes a specialized low-latency path rather than reusing the bulk 4-quarter machinery:

1. **`WholeDictionary`:** 1 branchless `MiniBlockIdsView::get(row_id)` lookup (`g = row_id >> 6`; constant, inline-sparse `popcount`, or single `u64` shift-and-mask) + 1 lookup into the embedded `DICT_PAGE` (`O(1)` zero-copy slice when flat).
2. **`Direct + Symbol` ultra-fast path:** Reads `[tok_start..tok_end]` from the `SymbolTokIndexView` block-indexed token-offset directory and runs `symbol_table.decode_ra_tokens` directly into `dst` (handling optional `const_prefix` or Token-0 `LongPrefix`).
3. **`Delta16` backward-skip reconstruction (`O(|row_r|)`):** Within row `r`'s 16-row restart group, walks `prefix_lens` backward to find the minimal suffix segments contributing bytes to `row[r]` and decodes only those segments straight into their target spans in `dst`.
4. **Zero-overhead radix exceptions on clean rows:** Random access only performs the `O(log k)` binary search in `RadixExceptions` when `ps == pe` — non-exception rows never touch the exception table.
5. **Vectorized range & take (`range`, `indices`, `mask` in [`src/page/decode/`](../crates/frse/src/page/decode/mod.rs)):** Hoists `Level::new()` SIMD dispatch, LUT registers, and group cursors once across a batch or selection vector for Arrow/columnar late materialization.

---

### D. Skipping Decoding Altogether (Compressed-Domain Queries & Pruning)

Because Stage 1 and Stage 2 preserve algebraic structure, [`src/page/filter/`](../crates/frse/src/page/filter/mod.rs) evaluates analytical predicates directly on compressed pages without materializing rows (all obeying SQL three-valued logic for `NULL`s and accepting `selection_mask: Option<&[u64]>` pushdown):

- **Page-level pruning ([`src/page/prune.rs`](../crates/frse/src/page/prune.rs)):** `might_contain`, `might_contain_range`, and `might_contain_prefix` combine `O(log D)` `WholeDictionary` binary search with `O(1)` `Radix` alphabet/skeleton rejection (zero false negatives; exact `(min, max)` bounds are computed on demand via `FrsePage::compute_min_max()`).
- **`byte_len(row_id)` & `is_valid(row_id)`:** Strict `O(1)`.
- **`eq` / `ne` / `filter_eq` / `filter_ne` / `filter_in` / `filter_in_set`:** `O(1)` length reject → 1-hop anchor prefix short-circuit → compressed token/nibble comparison (or direct dictionary ID comparison on `WholeDictionary`), with a reusable `InSet` for repeated multi-needle queries.
- **`starts_with` / `ends_with` / `lt` / `le` / `gt` / `ge` / `filter_between`:** Evaluates anchor prefixes once per unique anchor, then uses precomputed 3-way first-token **`Verdict::{Accept, Reject, Undecided}`** tables on `Symbol` (and backward `O(suffix_len)` early exits for `ends_with`) so most rows are decided in a single table lookup.
- **`contains` / `filter_contains` (plus ASCII case-insensitive variants):**
  - On `Symbol`: compiles the needle into a homomorphic compressed-symbol **Shift-And NFA** ([`src/codecs/symbol/query/nfa.rs`](../crates/frse/src/codecs/symbol/query/nfa.rs)) that transitions directly over symbol codes (with 64-row super-block monotonic skipping on `U8`).
  - On `Nibble16`: runs a chunked 16B SIMD packed byte-pair pre-filter directly over the 4-bit stream (`nibble16_compressed_contains_simd` in [`src/codecs/radix/query.rs`](../crates/frse/src/codecs/radix/query.rs)).
  - On `WholeDictionary`: evaluates the predicate once per distinct dictionary entry (or binary-searches sorted anchors for range/`starts_with`/`eq`), then projects matches across `MiniBlockIds` (skipping entire 64-row `Constant` groups in 1 check).
