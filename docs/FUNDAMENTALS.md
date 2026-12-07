# FRSE Fundamentals: Two-Stage Architecture, Encoding Pipeline & Decoding Internals

This guide explains **how FRSE (*Framed Residual String Encoding*) works from first principles**: the two-stage algebraic architecture, every mode available in each stage and how it is chosen, step-by-step visual walkthroughs of real strings moving through the pipeline, and the specialized SIMD / ILP techniques that make decoding far more than a simple reversal of encoding.

> For module boundaries, invariants, and crate layout, see [ARCHITECTURE.md](ARCHITECTURE.md). For the normative binary specification and golden test vectors, see [WIRE_FORMAT.md](WIRE_FORMAT.md).

---

## 1. The Core Idea: `AnchorMode × ResidualMode`

Every [`FrseBlock`](../crates/frse/src/block/mod.rs) compresses a column of arbitrary byte strings (with optional SQL `NULL`s) by factoring the problem into **two orthogonal, block-uniform stages**:

1. **Stage 1 — 1-Hop Anchor Frame (`AnchorMode`):** Removes *cross-row* redundancy (duplicate whole rows, shared sorted prefixes, or shared global prefixes) while guaranteeing **at most 1 lookup hop** to reconstruct any row.
2. **Stage 2 — Uniform Block Residual Codec (`ResidualMode`):** Removes *within-row* redundancy from whatever bytes remain after Stage 1 (the *residuals*), using **one uniform codec for the entire block**.

```mermaid
flowchart LR
    Rows["Input String Rows<br/>rows[0..N] + optional NULL bitmap"] --> Sample["Contiguous 32-Row Chunk Sample<br/>(&le; 512 rows, 8-row aligned)"]
    Sample --> S1

    subgraph S1["Stage 1: 1-Hop Anchor Frame (AnchorMode, 2 bits)"]
        direction TB
        WD["0: WholeDictionary<br/>Sorted table + 64-row MiniBlockIds"]
        S8["1: Stride8Prefix<br/>Anchor every 8th row + per-row prefix_len"]
        PD["2: PrefixDictionary<br/>Up to 255 global prefixes + 1B anchor ID"]
        DR["3: Direct<br/>Identity frame (zero framing overhead)"]
    end

    WD -->|"0 residual bytes"| E0["0: Empty (0 bits/char)"]

    S8 -->|"Residuals<br/>row[plen..]"| S2
    PD -->|"Residuals<br/>row[anchor.len..]"| S2
    DR -->|"Full rows"| S2

    subgraph S2["Stage 2: Uniform Residual Codec (ResidualMode, 3 bits)"]
        direction TB
        SK["1: SkeletonNibble16 (&lt; 4 b/c)<br/>Fixed delimiters + 4-bit variable alphabet"]
        N16["2: Nibble16 (4 b/c = 2.0x)<br/>4-bit packed |&Sigma;| &le; 16 alphabet"]
        R64["3: Radix64 (6 b/c = 1.33x)<br/>6-bit packed |&Sigma;| &le; 64 alphabet"]
        SYM["4: Symbol (variable b/c)<br/>Zero-escape U8 / U12 16B phrase table"]
        RAW["5: Raw (8 b/c)<br/>Uncompressed literal fallback"]
    end

    SK -.->|"Optional bit 7"| PFOR["PFOR RadixExceptions<br/>Sorted (row_id, raw_residual) sidecar"]
    N16 -.->|"Optional bit 7"| PFOR
    R64 -.->|"Optional bit 7"| PFOR

    E0 --> Wire["FRSE v1 Wire Format<br/>11B Header + Optional NULLs + Anchors + Residuals + Optional CRC32C"]
    S2 --> Wire
```

### Why This Design Works So Well

- **Block uniformity eliminates inner-loop branches:** Because every row in a block uses the same Stage 1 frame and the same Stage 2 codec, SIMD decode loops run straight-line vector instructions with zero per-row mode dispatch.
- **Strict `O(1)` random access (`<= 1` hop):** Unlike delta chains (where row `i` depends on row `i-1`) or whole-block LZ/Zstd wrappers (where reading row `i` forces decompressing rows `0..i`), any row in FRSE is reconstructed by at most one anchor lookup plus decoding that single row's residual.
- **100% safe, portable SIMD:** The entire `frse` and `frse-arrow` library enforces `#![deny(unsafe_code)]` and uses `fearless_simd` for portable vectorization across architectures.
- **Contiguous chunk sampling + holdout MDL:** Before choosing modes, the encoder collects up to 512 rows as `<= 16` contiguous 32-row chunks (each containing 4 aligned 8-row `Stride8` groups). Contiguous chunks observe both local prefix correlation and constant/sparse mini-blocks faithfully, feeding Chao2 cardinality extrapolation, prefix mining, radix discovery, and a holdout split-sample MDL wire-byte tournament in a single pass.

---

## 2. Stage 1: 1-Hop Anchor Frame (`AnchorMode`)

Stage 1 ([`src/block/encode/select.rs`](../crates/frse/src/block/encode/select.rs)) runs exact zero-false-negative pre-filters over the chunk sample (for blocks with `num_rows >= 16`; smaller blocks go straight to `Direct`), then holds a **holdout MDL wire-byte tournament** between `Direct` and every viable anchor candidate (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`).

| Tag | Mode | Best For | Pre-Filter / Selection | Per-Row Metadata | Residual Stage |
| :-: | :--- | :--- | :--- | :--- | :--- |
| `0` | **`WholeDictionary`** | Low-cardinality enums, status codes, countries, repeated tags, high-NULL columns | Fast-path when values repeat and dictionary RAM `<= 25%` of raw bytes; otherwise enters MDL tournament when values repeat and either dictionary RAM `<= 65%` of raw or extrapolated `distinct * 2 <= num_rows` | 64-row `MiniBlockIds`: constant RLE, sparse (`base_id + exc_mask`), or `ceil(log2(distinct))`-bit packed ID | Always `Empty` |
| `1` | **`Stride8Prefix`** | Sorted / locally clustered keys, timestamps, file paths | Viable when observed 8-row non-anchor LCP bytes exceed the estimated `prefix_lens` + anchor-offset metadata; competes in MDL tournament | `prefix_lens`: 64-element FOR `packed_u16` | Any Stage 2 mode |
| `2` | **`PrefixDictionary`** | Unsorted URLs, ARNs, S3 URIs, namespaced identifiers | Mined on holdout-training chunks via 4-byte head pre-filter + LCP intervals (up to 255 prefix-free prefixes); competes in MDL tournament | `row_anchors`: `1B/row` (`u8` ID; `0 = ""`) | Any Stage 2 mode |
| `3` | **`Direct`** | High-entropy IDs, UUIDs, prose, JSON, short or unprefixed strings | Baseline in the MDL tournament (and default when `num_rows < 16` or no anchor candidate passes pre-filtering) | None (0 bytes) | Any Stage 2 mode |

### Details on Each Stage 1 Option

#### `0: WholeDictionary` — Whole-Value Dictionary + `MiniBlockIds`
- **How it works:** Every unique non-null string in the block is stored once in a strictly lexicographically sorted [`AnchorTable`](../crates/frse/src/block/mod.rs), and rows are represented by integer dictionary IDs. (If `WholeDictionary` exceeds its cardinality or byte budget mid-encode, the encoder cleanly falls back to re-running Stage 1 selection with `WholeDictionary` excluded.)
- **64-row `MiniBlockIds` ([`src/codecs/mini_block.rs`](../crates/frse/src/codecs/mini_block.rs)):** Row IDs are grouped into 64-row mini-blocks. Each group is stored as one of three kinds:
  - `GroupKind::Constant(id)` — all 64 rows share one ID (RLE in 1–4 bytes total),
  - `GroupKind::Sparse { base_id, exc_mask }` — most rows share `base_id` and only the lanes set in the 64-bit `exc_mask` store bit-packed exception IDs (selected canonically only when strictly smaller than `Packed`), or
  - `GroupKind::Packed` — bit-packed using the exact minimal `bit_width = ceil(log2(distinct))`.
- **Self-compressing sorted anchor table:** Because anchors are strictly sorted, `WholeDictionary` can optionally apply wire-only adjacent-LCP front-coding (`EXT_ANCHOR_FRONT_CODED`) and/or `Symbol` compression (including an external `SeedDictionary`) whenever doing so strictly shrinks wire bytes. On load, the table is reconstructed flat in memory for `O(1)` lookup and `O(log D)` binary search.

#### `1: Stride8Prefix` — Local Stride-8 Prefix Frame
- **How it works:** Every 8th row (`row 0, 8, 16, ...`) is stored in full inside the `AnchorTable`. Any row `r` references its local anchor `anchor_id = r >> 3` directly by bit-shift — no anchor-ID array is needed.
- **Per-row split:** Row `r` computes `plen = lcp_len(anchor, row).min(u16::MAX)`. The prefix `row[..plen]` is dropped, `plen` is recorded in `prefix_lens`, and the suffix `row[plen..]` becomes row `r`'s residual. (For the anchor row itself, `plen = anchor.len()` so its residual is empty unless `anchor.len() > 65535`.)
- **Shared dictionary compression:** Both the anchors and residuals share a single `SymbolTable` when Stage 2 uses `Symbol` (or when compressing the anchor table alone beats its own dictionary overhead).

#### `2: PrefixDictionary` — Global Prefix Dictionary
- **How it works:** Designed for *unsorted* columns where adjacent rows don't share prefixes, but a few dozen global prefixes dominate (e.g., `https://api.example.com/v1/`, `arn:aws:s3:::`, `/var/log/nginx/`).
- **Exact LCP-interval mining (`mine_frequent_prefixes` in [`src/block/encode/select.rs`](../crates/frse/src/block/encode/select.rs)):**
  1. **Zero-false-negative 4-byte head pre-filter:** Hashes the first 4 bytes of sampled rows into a small stack table; if no 4-byte bucket reaches the minimum support threshold, mining aborts in `O(m)` without sorting or allocating.
  2. **Monotone stack over sorted sample:** Sorts the mining slice and scans adjacent LCPs to enumerate maximal frequent prefix intervals.
  3. **Prefix-free greedy selection:** Picks up to **255** prefix-free strings (none is a prefix of another) and sorts them lexicographically. At encode time (`encode_prefix_dictionary` in [`src/block/encode/anchor.rs`](../crates/frse/src/block/encode/anchor.rs)), a 256-slot first-byte bucket table maps each row's leading byte directly to a tiny subrange of candidate prefixes.
- **Zero-sentinel indexing:** Anchor `0` is *always* the empty string `""`. Each row stores just 1 byte (`row_anchors[r] in 0..=255`). Because a row always matches the *entire* chosen prefix (never a partial slice of it), `PrefixDictionary` needs **no `prefix_lens` array**.

#### `3: Direct` — Identity Frame
- **How it works:** Does not split rows at all (`prefix = None`). Every full row passes straight into Stage 2 with zero anchor table and zero per-row prefix metadata.

> **Unified Runtime Abstraction:** Both `Stride8Prefix` and `PrefixDictionary` compile down to a single [`PrefixFrame`](../crates/frse/src/block/mod.rs) (`AnchorTable` + `PrefixIndex::{Stride8, Dictionary}`), so bulk SIMD decoding, `O(1)` random access, and compressed-domain queries all share one code path.

---

## 3. Stage 2: Uniform Block Residual Codec (`ResidualMode`)

Stage 2 ([`src/block/encode/residual.rs`](../crates/frse/src/block/encode/residual.rs)) encodes the stream of residuals (or full rows under `Direct`) using **one uniform codec** chosen in order of information-theoretic code rate (from `0 bits/char` up to `8 bits/char`).

| Tag | Mode | Code Rate | Compression | Target Data | Supports PFOR Exceptions? |
| :-: | :--- | :---: | :---: | :--- | :---: |
| `0` | **`Empty`** | `0 bits/char` | `∞` | `WholeDictionary`, empty/all-NULL blocks, or all-empty residuals | No |
| `1` | **`SkeletonNibble16`** | `< 4 bits/char` | `> 2.0x` | Fixed-length (`12..=64B`) strings with constant delimiters + `<= 16`-char variable positions (UUIDs, ISO timestamps, MAC addresses) | **Yes** |
| `2` | **`Nibble16`** | `4 bits/char` | `2.0x` | Variable-length strings over `<= 16` distinct bytes (hex hashes, numeric strings, DNA) | **Yes** |
| `3` | **`Radix64`** | `6 bits/char` | `1.33x` | Strings over `<= 64` distinct bytes (Base58, Base62, Base64, ULIDs, JWT tokens) | **Yes** |
| `4` | **`Symbol`** | Variable (`U8`: 1B/phrase, `U12`: 1.5B/phrase) | Typically `1.5x–4x+` | General text, prose, JSON, URLs, logs, SQL, arbitrary UTF-8/binary | No (zero-escape covers all 256 bytes) |
| `5` | **`Raw`** | `8 bits/char` | `1.0x` | Incompressible random binary / high-entropy bytes where no codec beats raw size | No |

### Stage 2 Selection Flow (MDL + Entropy Bypass)

```mermaid
flowchart TD
    In["Residuals (total_res_bytes)"] --> Z{"total_res_bytes == 0?"}
    Z -->|Yes| Empty["0: Empty"]
    Z -->|No| R4{"Try 4-bit Radix<br/>(SkeletonNibble16, then Nibble16)<br/>within PFOR budget & beats Raw?"}
    R4 -->|Yes| OutR4["1: SkeletonNibble16 or 2: Nibble16"]
    R4 -->|No| R64Probe{"Radix64 sample candidate?<br/>(|&Sigma;| &le; 64 or top-64 &ge; 95%)"}
    R64Probe -->|"Yes + High Bigram Entropy<br/>(Direct mode bypass)"| TryR64Fast{"Try Radix64<br/>(beats Raw?)"}
    TryR64Fast -->|Yes| OutR64["3: Radix64"]
    TryR64Fast -->|No| TrainSym
    R64Probe -->|"No, or Low Entropy<br/>(defer Radix64)"| TrainSym["Train / Reuse SymbolTable (U8 vs U12)<br/>Encode rows & compute symbol wire bytes"]
    TrainSym --> MDL{"Compare exact wire bytes:<br/>Symbol vs deferred Radix64 vs Raw"}
    MDL -->|"deferred Radix64 < min(Symbol, Raw)"| OutR464["3: Radix64"]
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
- **Smart Bigram-Entropy Bypass:** ASCII prose often uses `<= 64` distinct characters, but `Symbol` compresses prose much better than `1.33x` (`Radix64`). Conversely, Base58/Base62/Base64/ULID/JWT tokens are high-entropy and `Symbol` wastes time training only to lose to `Radix64`. FRSE hashes adjacent byte pairs (bigrams) into a 4096-bit Bloom filter on the sample:
  - **High entropy:** `Radix64` runs *immediately* on `Direct` blocks, completely skipping `SymbolTable` training.
  - **Low entropy:** `Radix64` is *deferred* and only chosen if its exact wire size beats both `Symbol` and `Raw` (MDL selection).
- **Encoding:** Packs every 4 characters (`4 × 6 = 24 bits`) into 3 bytes (little-endian bit order). Just like `Nibble16`, row payload offsets are deterministic (`ceil(res_len * 6 / 8)`) and omitted from the wire.

#### `4: Symbol` — Zero-Escape Dual-Width 16B Phrase Table
FRSE's general-purpose compressor ([`src/codecs/symbol/`](../crates/frse/src/codecs/symbol/mod.rs)), inspired by FSST/OptFSST but engineered around five key properties:

1. **Strictly Zero Escapes:** Before training starts, a single pass records every distinct byte present in the block into a 256-bit mask and guarantees a 1-byte symbol for each of them. Because *every* byte is representable as a symbol, there is **no escape code** and **no escape branch** in the encoder or decoder.
2. **16-Byte Phrases (`u8x16` Single-Register Loads/Stores):** Phrases grow up to 16 bytes so every phrase fits in a single 128-bit SIMD register.
3. **4-Round Conflict-Aware Pair-Merge Trainer ([`src/codecs/symbol/train.rs`](../crates/frse/src/codecs/symbol/train.rs)):**
   - Starts from present 1-byte symbols (`len = 1`). Each round can double maximum phrase length (`1 → 2 → 4 → 8 → 16`, hence `4` default rounds via `CodecConfig::train_rounds`, valid range `1..=5`).
   - Tokenizes a sample using a shared 4-way cache-line `PhraseIndex`, counts single-symbol and adjacent-pair occurrences, and ranks candidates by byte savings `count * (len - 1)` in a deterministic max-heap.
   - **Conflict-aware lazy revalidation:** When merging pair `(A, B)` with count `live`, `A` and `B`'s remaining counts are immediately decremented by `live`, preventing redundant sub-phrases from hogging dictionary slots.
   - **Frequency-sorted IDs:** Final symbols are ordered from most frequent to least frequent so hot phrases cluster in the lowest cache lines of the decode table.
4. **Dual-Width Out-of-Sample Gating (`U8` vs `U12`):**
   - **`SymbolWidth::U8`** (`<= 256` symbols, `1 byte/token`): `table16` is `256 × 16B = 4 KB` (fits comfortably inside L1 data cache).
   - **`SymbolWidth::U12`** (`<= 4096` symbols, `1.5 bytes/token`): `table16` is `4096 × 16B = 64 KB` (L2-resident), packing 2 tokens into 3 bytes **continuously across row boundaries** with zero per-row alignment padding (`offsets` stores *token* indices, not byte offsets).
   - `U8` is preferred (and `U12` is skipped entirely when `config.symbols_max() <= 256`) unless `U12` strictly beats `U8`'s estimated total wire bytes (dictionary + payload) by the gating margin.
5. **Optional Cross-Page `SeedDictionary`:** For many small pages (e.g., 64 KB Parquet pages), a single column-level `SeedDictionary` can be pretrained once and passed via `EncodeOptions::with_seed`. `U12` seeds include universal 256-byte coverage so unseen bytes on later pages never force fallback. On the wire, a seeded block writes only a **16-byte SipHash-2-4-128 fingerprint** instead of an inline dictionary.

#### `5: Raw` — Uncompressed Fallback
Stores literal residual bytes verbatim with zero compression overhead whenever no other mode strictly reduces wire size.

#### Cross-Cutting: PFOR-Style Sparse Radix Exceptions (`RadixExceptions`)
Real-world structured columns are rarely 100% clean — a UUID column has occasional `"N/A"`, `"null"`, `""`, or malformed rows. Without patching, a single `"N/A"` would disqualify the entire block from `SkeletonNibble16`, `Nibble16`, or `Radix64`.

- **How it works:** If a radix candidate covers `>= 95%` of valid sampled rows, the encoder proceeds uniformly. Any non-null row violating the alphabet or skeleton is routed to [`RadixExceptions`](../crates/frse/src/codecs/radix/mod.rs) (sorted `row_ids`, `offsets`, and raw `data`), and receives **0 bytes** in the compressed stream. SQL `NULL` rows are skipped during radix discovery and encoding and never consume the exception budget.
- **Strict budget:** Exceptions are accepted only if they account for `<= 6.25%` of rows (`rows.len() / 16`), `<= 10%` of raw bytes, and total wire bytes (including exception sidecar) still strictly beat the ceiling.
- **Zero cost on clean blocks:** When there are no outliers, `flags` bit 7 (`has_exceptions`) is `0`, `exceptions` is `None`, and zero wire bytes or decode branches are paid.

### Mode Compatibility Matrix

| Stage 1 \ Stage 2 | `Empty` | `SkeletonNibble16` | `Nibble16` | `Radix64` | `Symbol (U8/U12)` | `Raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WholeDictionary`** | Always | — | — | — | *(optional on anchors)* | — |
| **`Stride8Prefix`** | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (shared table) | Allowed |
| **`PrefixDictionary`** | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (shared table) | Allowed |
| **`Direct`** | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed | Allowed |

---

## 4. Visual Examples: Strings Going Through the Encoding Pipeline

### Example A: Unsorted URLs → `PrefixDictionary` + `Symbol (U8)`

Suppose a block contains unsorted API/CDN URLs (illustrative slice of a larger block):

```text
Row 0: "https://api.example.com/v1/users/42"    (35 B)
Row 1: "https://cdn.example.com/img/logo.png"   (36 B)
Row 2: "https://api.example.com/v1/orders/99"   (36 B)
Row 3: "http://localhost/health"                (23 B)
```

#### Step 1 — Stage 1 (`PrefixDictionary`): Mine Prefix-Free Anchors & Split Rows

Adjacent rows don't share long prefixes (Row 0 vs Row 1 diverges at char 8), so `Stride8Prefix` is outscored. `PrefixDictionary` sorts the mining sample, mines LCP intervals, and builds a prefix-free anchor table with **`anchor 0 = ""`**:

```text
AnchorTable (sorted, prefix-free):
  ID 0: ""                             (0 B — always empty, no sentinel needed)
  ID 1: "https://api.example.com/v1/"  (27 B)
  ID 2: "https://cdn.example.com/"     (24 B)

Per-Row Split (first-byte bucket + binary search over sorted anchors):
  Row 0 ──► anchor_id = 1 ──► residual = "users/42"                (8 B)
  Row 1 ──► anchor_id = 2 ──► residual = "img/logo.png"            (12 B)
  Row 2 ──► anchor_id = 1 ──► residual = "orders/99"               (9 B)
  Row 3 ──► anchor_id = 0 ──► residual = "http://localhost/health" (23 B)
```

Notice what we store for Stage 1: just `row_anchors = [1, 2, 1, 0]` (**1 byte per row** — no `prefix_lens` array).

#### Step 2 — Stage 2 (`Symbol U8`): Train Shared Phrase Table & Tokenize

Stage 2 trains one `SymbolTable` over *both* the residuals and the anchor strings (so the same table compresses the `AnchorTable` on the wire too):

```text
Trained SymbolTable (U8, illustrative subset — every present single byte also has a code):
  0x00: "users/"    0x01: "orders/"   0x02: "https://"
  0x03: ".example.com/"  0x04: ".png" 0x05: "http://localhost"
  0x06: "42"        0x07: "99"        0x08: "img/"  ... (+ all single bytes)

Greedy Longest-Match Encoding of Residuals:
  Row 0: "users/42"                ──► [0x00, 0x06]             (2 B, was 8 B)
  Row 1: "img/logo.png"            ──► [0x08, 'l','o','g','o', 0x04] (6 B, was 12 B)
  Row 2: "orders/99"               ──► [0x01, 0x07]             (2 B, was 9 B)
  Row 3: "http://localhost/health" ──► [0x05, '/', 'h', ...]    (8 B, was 23 B)

Continuous Token Stream & Offsets:
  payload: [0x00, 0x06 | 0x08, ..., 0x04 | 0x01, 0x07 | 0x05, ...]
  offsets: [0, 2, 8, 10, 18]   (stored on wire as FOR-packed counts: [2, 6, 2, 8])
```

And on the wire, `AnchorTable` (`"https://api.example.com/v1/https://cdn.example.com/"`) is **also** `Symbol`-encoded with the exact same `SymbolTable` (`flags` bit 2 `anchor_compressed = 1`).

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

### Example C: Sorted Keys → `Stride8Prefix` + `Nibble16`

Suppose a sorted column contains timestamped hex event IDs:

```text
Row 0: "2026-04-01T12:00:00Z/00a1f9"   (27 B)  <-- Anchor 0 (row 0 = group 0 * 8)
Row 1: "2026-04-01T12:00:00Z/00a20b"   (27 B)
Row 2: "2026-04-01T12:00:00Z/00a214"   (27 B)
...
Row 8: "2026-04-01T12:00:01Z/9f0012"   (27 B)  <-- Anchor 1 (row 8 = group 1 * 8)
```

#### Step 1 — Stage 1 (`Stride8Prefix`)
Adjacent rows share ~24 bytes of prefix, so `Stride8Prefix` wins the MDL tournament:

```text
AnchorTable:
  Anchor 0 (for rows 0..7):  "2026-04-01T12:00:00Z/00a1f9"
  Anchor 1 (for rows 8..15): "2026-04-01T12:00:01Z/9f0012"

Per-Row Split (anchor_id = row_id >> 3):
  Row 0: plen = 27 ──► residual = ""      (0 B — exact anchor!)
  Row 1: plen = 24 ──► residual = "20b"   (3 B)
  Row 2: plen = 24 ──► residual = "214"   (3 B)
```

#### Step 2 — Stage 2 (`Nibble16`)
Every residual character belongs to `0-9a-f` (`|Σ| <= 16`). `Nibble16` packs 2 hex digits per byte (`"20b"` → 2 bytes: `0x02, 0x0B`; `"214"` → 2 bytes: `0x12, 0x04`). Total residual size drops by **2.0x** on top of the prefix removal.

---

### Example D: Low-Cardinality Enum Column → `WholeDictionary` + `Empty`

Suppose a 128-row status column has only 3 distinct values (`"ERROR"`, `"OK"`, `"PENDING"` — sorted lexicographically), with rows `0..63` all `"OK"` and rows `64..127` mixed:

```text
AnchorTable (strictly sorted, distinct = 3, bit_width = ceil(log2(3)) = 2 bits):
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

## 5. `FRSE` v1 Wire Format Overview

Every [`FrseBlock::to_bytes()`](../crates/frse/src/block/wire.rs) writes a single self-describing byte stream (and `compressed_bytes()` runs the exact same `write_wire_body` method through a zero-alloc `CountingSink`, guaranteeing `compressed_bytes() == to_bytes().len()` by construction). See [WIRE_FORMAT.md](WIRE_FORMAT.md) for exact canonical validation rules and golden vectors.

```text
┌──────────────┬───────────┬───────────┬──────────────┬─────────────────┐
│ Magic "FRSE" │ version=1 │ flags (1B)│ ext_flags(1B)│ num_rows (4B LE)│  <-- 11-byte fixed header
└──────────────┴───────────┴───────────┴──────────────┴─────────────────┘
  flags bit layout:
    bits 0..=1 : AnchorMode (0=WholeDictionary, 1=Stride8Prefix, 2=PrefixDictionary, 3=Direct)
    bit  2     : anchor_compressed  (1 = AnchorTable wire bytes are Symbol-compressed)
    bit  3     : uses_external_seed (1 = 16B SipHash-2-4-128 seed fingerprint instead of inline SymbolTable)
    bits 4..=6 : ResidualMode (0=Empty, 1=SkeletonNibble16, 2=Nibble16, 3=Radix64, 4=Symbol, 5=Raw)
    bit  7     : has_exceptions     (1 = RadixExceptions sidecar present; radix modes only)

  ext_flags bit layout:
    bit  0     : EXT_HAS_NULLS          (1 = Arrow LSB-first validity bitmap follows header)
    bit  1     : EXT_HAS_CHECKSUM       (1 = trailing 4B LE Castagnoli CRC32C checksum)
    bit  2     : EXT_ANCHOR_FRONT_CODED (1 = WholeDictionary anchors are adjacent-LCP front-coded)
    bits 3..=7 : reserved (MUST be 0)

Followed sequentially by:
  1. Optional Validity Bitmap (iff EXT_HAS_NULLS): ceil(num_rows / 8) bytes
  2. Symbol Dictionary (iff uses_external_seed || anchor_compressed || ResidualMode::Symbol):
       - If uses_external_seed: 16B LE SipHash-2-4-128 fingerprint
       - Else: inline SymbolTable (n_syms, width_tag, max_len, phrase lengths, phrase bytes)
  3. Residual Metadata (radix modes only):
       - SkeletonNibble16: Alphabet16 (16B) + SkeletonTemplate (total_len + const_mask + const bytes)
       - Nibble16:         Alphabet16 (16B)
       - Radix64:          Alphabet64 (64B)
  4. Block Data (integer metadata uses 64-element FOR packed_u32 / packed_u16):
       - If WholeDictionary:
           AnchorTable (n_anchors, packed anchor_lens, [packed lcp_lens], wire_len, wire_bytes)
           MiniBlockIds (width_byte + SPARSE_MODE_FLAG, n_groups, group_kinds, const_ids, [sparse_meta], packed_data)
       - If Framed (Stride8Prefix / PrefixDictionary / Direct):
           [AnchorTable if Stride8Prefix or PrefixDictionary]
           row_lens (packed_u32)
           [prefix_lens (packed_u16) if Stride8Prefix | row_anchors (1B/row) if PrefixDictionary]
           [ResidualData]:
             - Empty:  (nothing)
             - Symbol: packed token counts + raw_len + packed token stream
             - Radix*: [RadixExceptions if has_exceptions] + raw_len + packed stream
             - Raw:    raw_len + raw bytes
  5. Optional Trailing Checksum (iff EXT_HAS_CHECKSUM): 4B LE CRC32C
```

---

## 6. Decoding: Why It Is Much More Than Reversing Encoding

A naive decoder would simply invert Stage 2 then Stage 1 one row at a time. FRSE's decoder ([`src/block/wire.rs`](../crates/frse/src/block/wire.rs), [`src/block/decode/`](../crates/frse/src/block/decode/mod.rs), [`src/codecs/symbol/decode.rs`](../crates/frse/src/codecs/symbol/decode.rs), [`src/codecs/radix/decode.rs`](../crates/frse/src/codecs/radix/decode.rs)) is split into **wire deserialization (`from_bytes` / `FrseBlockRef`)** and **materialization (`decode_all` / `decode_range` / `decode_indices` / `decode_row`)**, using several non-obvious techniques to reach multi-GB/s throughput in 100% safe Rust.

### A. What Happens Upfront in `FrseBlock::from_bytes()`

Deserializing from wire bytes does more than parse fields — it **validates untrusted input in a single pass** and **precomputes SIMD-friendly runtime tables**:

1. **Eager Anchor Materialization + `+64B` Tail Padding:** If `anchor_compressed` or `EXT_ANCHOR_FRONT_CODED` is set, the anchor table is validated and reconstructed once into flat `anchors.data` with `+64B` trailing zero bytes. That guarantees `decode_row` never has to decompress an anchor table per lookup, and SIMD loads (`u8x16`/`u8x32`) can safely over-read past short anchors. Uncompressed anchors keep no duplicate wire buffer; `WholeDictionary` anchor hashes and zone-map `(min, max)` bounds are computed lazily via `OnceLock`.
2. **Reconstructing Omitted Offset Tables (Without Redundant RAM):**
   - For `Framed` blocks, `row_out_offsets` is prefix-summed from `row_lens` (no separate `row_lens` vector is kept in RAM; `len(r) == row_out_offsets[r + 1] - row_out_offsets[r]`).
   - `Direct + Raw` reuses `row_out_offsets` directly (`offsets: None`), and clean `SkeletonNibble16` (`exceptions.is_none()`) computes `r * packed_len` arithmetically (`offsets: None`). For `Nibble16`, dirty `SkeletonNibble16`, and `Radix64`, per-row compressed offsets are reconstructed deterministically from `row_out_offsets`, prefix lengths, and `RadixExceptions` (saving wire space while giving `O(1)` random access).
   - For `WholeDictionary`, `from_bytes` computes `group_out_offsets` (1 `u32` per 64-row group, *not* per row) so memory stays strictly **`O(wire_bytes)`** even if an attacker crafts a tiny wire block with millions of constant-run rows.
3. **Power-of-2 Padded `table16` Decode Tables:** `SymbolTable` expands variable-length phrases into fixed-stride arrays:
   - `table16: Vec<[u8; 16]>` of length `256` (`U8`) or `4096` (`U12`)
   - `lens_pad: Vec<u8>` of length `256` (`U8`) or `4096` (`U12`)
   - Payload buffers are padded with trailing zeros.
   Because the table length matches the full bit-width of the code (`u8` → `256`, 12-bit mask `0xFFF` → `4096`), Rust/LLVM statically proves every table lookup is in bounds without emitting bounds checks.
4. **Hardened Single-Pass Canonical Validation:** Before allocating, `WireReader` checks buffer bounds, `ReadOptions` limits, and integer overflows. Every FOR group's minimal bit width, symbol code, decoded length, mini-block ID, radix digit, padding bit, and `WholeDictionary` strict-sortedness invariant is verified inline during reading, guaranteeing canonical wire length by construction. For checksum-verified or trusted pages, [`FrseBlockRef`](../crates/frse/src/block/block_ref.rs) defers full materialization behind an explicit `as_block()` boundary (`OnceLock<FrseBlock>`).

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

This 4-quarter pattern runs across **all** major decode paths: `WholeDictionary`, `Direct + Symbol (U8/U12)`, `Direct + Nibble16 / SkeletonNibble16 / Radix64`, and `PrefixFrame + Symbol (U8/U12)`.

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

The same trick applies to `WholeDictionary` (`copy_anchor_simd16` / `simd32` / `simd64` selected once per 64-row group based on `anchors.max_len`) and `PrefixFrame` (`copy_prefix_simd` writes 32 or 64 bytes in 1–2 `u8x32` stores).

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
- **`WholeDictionary` constant-run doubling:** When a 64-row mini-block is `GroupKind::Constant(c)`, [`src/block/decode/whole_dictionary.rs`](../crates/frse/src/block/decode/whole_dictionary.rs) copies the string once and then uses `copy_within` doubling (`1 → 2 → 4 → 8 → 16 → 32 → 64`), filling 64 rows in `6` vectorized copies instead of `64`.

---

### C. Strict `O(1)` Random Access & Vectorized Late Materialization

Random access takes a specialized low-latency path rather than reusing the bulk 4-quarter machinery:

1. **`WholeDictionary`:** 1 branchless `MiniBlockIds::get(row_id)` lookup (`g = row_id >> 6`; constant, sparse `popcount`, or single `u64` shift-and-mask) + 1 padded copy from `anchors.data`.
2. **`Direct + Symbol` ultra-fast path:** Reads `[offsets[row_id]..offsets[row_id + 1]]` and runs `symbol_table.decode_ra_tokens` directly into `dst`.
3. **`PrefixFrame + Residual`:** Copies the prefix in 1 hop (`anchor_id = row_id >> 3` or `row_anchors[row_id]`), then decodes only row `row_id`'s residual into `&mut dst[plen..]`.
4. **Zero-overhead radix exceptions on clean rows:** Random access only performs the `O(log k)` binary search in `RadixExceptions` when `ps == pe` — non-exception rows never touch the exception table.
5. **Vectorized range & take (`decode_range`, `decode_indices` in [`src/block/decode/columnar.rs`](../crates/frse/src/block/decode/columnar.rs)):** Hoists `Level::new()` SIMD dispatch, LUT registers, and prefix cursors once across a batch or selection vector for Arrow/columnar late materialization.

---

### D. Skipping Decoding Altogether (Compressed-Domain Queries & Pruning)

Because Stage 1 and Stage 2 preserve algebraic structure, [`src/block/query/`](../crates/frse/src/block/query/mod.rs) evaluates analytical predicates directly on compressed blocks without materializing rows (all obeying SQL three-valued logic for `NULL`s and accepting `selection_mask: Option<&[u64]>` pushdown):

- **Block-level pruning ([`src/block/query/prune.rs`](../crates/frse/src/block/query/prune.rs)):** `might_contain`, `might_contain_range`, `might_contain_prefix`, and `might_contain_substring` combine lazily cached `(value_min, value_max)` zone maps with `O(1)` `RadixResidual` alphabet/skeleton rejection (zero false negatives).
- **`byte_len(row_id)` & `is_valid(row_id)`:** Strict `O(1)`.
- **`eq` / `ne` / `filter_eq` / `filter_ne` / `filter_in` / `filter_in_set`:** `O(1)` length reject → 1-hop anchor prefix short-circuit → compressed token/nibble comparison (or direct dictionary ID comparison on `WholeDictionary`), with a reusable `InSet` for repeated multi-needle queries.
- **`starts_with` / `ends_with` / `lt` / `le` / `gt` / `ge` / `filter_between`:** Evaluates anchor prefixes once per unique anchor, then uses precomputed 3-way first-token **`Verdict::{Accept, Reject, Undecided}`** tables on `Symbol` (and backward `O(suffix_len)` early exits for `ends_with`) so most rows are decided in a single table lookup.
- **`contains` / `filter_contains` (plus ASCII case-insensitive variants):**
  - On `Symbol`: compiles the needle into a homomorphic compressed-symbol **Shift-And NFA** ([`src/codecs/symbol/query.rs`](../crates/frse/src/codecs/symbol/query.rs)) that transitions directly over symbol codes (with 64-row super-block monotonic skipping on `U8`).
  - On `Nibble16`: runs a chunked 16B SIMD packed byte-pair pre-filter directly over the 4-bit stream (`nibble16_compressed_contains_simd` in [`src/codecs/radix/query.rs`](../crates/frse/src/codecs/radix/query.rs)).
  - On `WholeDictionary`: evaluates the predicate once per distinct dictionary entry (or binary-searches sorted anchors for range/`starts_with`/`eq`), then projects matches across `MiniBlockIds` (skipping entire 64-row `Constant` groups in 1 check).
