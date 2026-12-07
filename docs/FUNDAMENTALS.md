# FRSE Fundamentals: Two-Phase Architecture, Encoding Pipeline & Decoding Internals

This guide explains **how FRSE (*Framed Residual String Encoding*) works from first principles**: the two-phase algebraic architecture, every mode available in each phase and how it is chosen, step-by-step visual walkthroughs of real strings moving through the pipeline, and the specialized SIMD / ILP techniques that make decoding far more than a simple reversal of encoding.

> For module boundaries, invariants, and crate layout, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. The Core Idea: `AnchorFrame × UniformResidualCodec`

Every [`FrseBlock`](../crates/frse/src/block/mod.rs) compresses a column of arbitrary byte strings by factoring the problem into **two orthogonal, block-uniform phases**:

1. **Phase 1 — 1-Hop Anchor Frame (`AnchorMode`):** Removes *inter-row* redundancy (duplicate whole rows, shared sorted prefixes, or shared global prefixes) while guaranteeing **at most 1 lookup hop** to reconstruct any row.
2. **Phase 2 — Uniform Block Residual Codec (`ResidualMode`):** Removes *intra-row* redundancy from whatever bytes remain after Phase 1 (the *residuals*), using **one uniform codec for the entire block**.

```mermaid
flowchart LR
    Rows["Input String Rows<br/>rows[0..N]"] --> Sample["Single Fused Coprime Sample<br/>(&le; 512 rows)"]
    Sample --> P1

    subgraph P1["Phase 1: 1-Hop Anchor Frame (AnchorMode, 2 bits)"]
        direction TB
        WD["0: WholeDict<br/>Deduplicated table + 64-row MiniBlockIds"]
        S8["1: Stride8Prefix<br/>Anchor every 8th row + per-row prefix_len"]
        PD["2: PrefixDict<br/>Up to 255 global prefixes + 1B anchor ID"]
        DR["3: Direct<br/>Identity frame (zero framing overhead)"]
    end

    WD -->|"0 residual bytes"| E0["0: Empty (0 bits/char)"]

    S8 -->|"Residuals<br/>row[plen..]"| P2
    PD -->|"Residuals<br/>row[anchor.len..]"| P2
    DR -->|"Full rows"| P2

    subgraph P2["Phase 2: Uniform Residual Codec (ResidualMode, 3 bits)"]
        direction TB
        SK["1: SkeletonNibble16 (&lt; 4 b/c)<br/>Fixed delimiters + 4-bit variable alphabet"]
        N16["2: Nibble16 (4 b/c = 2.0x)<br/>4-bit packed |&Sigma;| &le; 16 alphabet"]
        R64["3: Radix64 (6 b/c = 1.33x)<br/>6-bit packed |&Sigma;| &le; 64 alphabet"]
        SYM["4: Sym (variable b/c)<br/>Zero-escape U8 / U12 16B phrase dictionary"]
        RAW["5: Raw (8 b/c)<br/>Uncompressed literal fallback"]
    end

    SK -.->|"Optional bit 7"| PFOR["PFOR RadixExceptions<br/>Sorted (row_id, raw_residual) sidecar"]
    N16 -.->|"Optional bit 7"| PFOR
    R64 -.->|"Optional bit 7"| PFOR

    E0 --> Wire["FRSE Wire Format<br/>Header + Metadata + Anchors + Residuals"]
    P2 --> Wire
```

### Why This Design Works So Well

- **Block uniformity eliminates inner-loop branches:** Because every row in a block uses the same Phase 1 frame and the same Phase 2 codec, SIMD decode loops run straight-line vector instructions with zero per-row mode dispatch.
- **Strict `O(1)` random access (`<= 1` hop):** Unlike delta chains (where row `i` depends on row `i-1`) or whole-block LZ/Zstd wrappers (where reading row `i` forces decompressing rows `0..i`), any row in FRSE is reconstructed by at most one anchor lookup plus decoding that single row's residual.
- **100% safe, portable SIMD:** The entire `src/` library enforces `#![deny(unsafe_code)]` and uses `fearless_simd` for portable vectorization across architectures.
- **Single fused sampling pass:** Before choosing modes, the encoder collects one coprime-strided sample of at most 512 rows (`step = coprime_stride((N / 512).max(1))` so periodic multi-format columns never alias). That single sample feeds cardinality checks, adjacent LCP checks, global prefix mining, byte-presence masks, and length histograms simultaneously.

---

## 2. Phase 1: 1-Hop Anchor Frame (`AnchorMode`)

Phase 1 runs a **priority waterfall** over the sampled rows (when `enable_anchors` is true and `num_rows >= 16`). The first mode whose structural condition matches wins.

| Tag | Mode | Best For | Trigger Condition (on &le; 512-row sample) | Per-Row Metadata | Residual Phase |
| :-: | :--- | :--- | :--- | :--- | :--- |
| `0` | **`WholeDict`** | Low-cardinality enums, status codes, countries, repeated tags | `distinct_ratio < 0.25`, **or** (`distinct_ratio < 0.45` and `unique_bytes <= 70%` of `sampled_bytes`) | 64-row `MiniBlockIds`: constant RLE or `ceil(log2(distinct))`-bit packed ID | Always `Empty` |
| `1` | **`Stride8Prefix`** | Sorted / locally clustered keys, timestamps, file paths | Adjacent sampled rows have `avg_lcp >= 10.0` **and** `avg_lcp >= 0.25 * avg_len` | `prefix_lens`: compact `u16` (1B or 2B/row) | Any Phase 2 mode |
| `2` | **`PrefixDict`** | Unsorted URLs, ARNs, S3 URIs, namespaced identifiers | `avg_len >= 24.0` **and** mined prefixes (`len >= 20`, up to 255) cover `>= 40%` rows & `>= 25%` bytes, beating `4 * dict_bytes + 4 * m` | `row_anchors`: `1B/row` (`u8` ID; `0 = ""`) | Any Phase 2 mode |
| `3` | **`Direct`** | High-entropy IDs, UUIDs, prose, JSON, short or unprefixed strings | Fallback when none of the above trigger (or `num_rows < 16`) | None (0 bytes) | Any Phase 2 mode |

### Details on Each Phase 1 Option

#### `0: WholeDict` — Whole-Value Dictionary + `MiniBlockIds`
- **How it works:** Every unique string in the block is stored once in an [`AnchorTable`](../crates/frse/src/block/mod.rs), and rows are represented by integer dictionary IDs.
- **Exact early-reject during sampling:** Because distinct count is monotonic, sampling stops tracking unique rows as soon as `uniq.len() / expected_sampled >= 0.45`, avoiding hash-map overhead on high-cardinality columns.
- **64-row `MiniBlockIds` ([`src/mini_block.rs`](../crates/frse/src/mini_block.rs)):** Row IDs are grouped into 64-row mini-blocks. Each group is stored as either:
  - `GroupKind::Constant(id)` — all 64 rows share one ID (RLE in 1–4 bytes total!), or
  - `GroupKind::Packed` — bit-packed using the exact minimal `bit_width = ceil(log2(distinct))`.
- **Self-compressing anchor table:** If training a `SymDict` on the unique dictionary values shrinks the anchor table (including the dictionary's own wire cost), the anchor table is stored `Sym`-compressed on the wire and materialized once at load time.

#### `1: Stride8Prefix` — Local Stride-8 Prefix Frame
- **How it works:** Every 8th row (`row 0, 8, 16, ...`) is stored in full inside the `AnchorTable`. Any row `r` references its local anchor `anchor_id = r >> 3` directly by bit-shift — no anchor-ID array is needed.
- **Per-row split:** Row `r` computes `plen = lcp_len(anchor, row).min(u16::MAX)`. The prefix `row[..plen]` is dropped, `plen` is recorded in `prefix_lens`, and the suffix `row[plen..]` becomes row `r`'s residual. (For the anchor row itself, `plen = anchor.len()` so its residual is empty unless `anchor.len() > 65535`.)
- **Shared dictionary compression:** Both the anchors and residuals share a single `SymDict` when Phase 2 uses `Sym` (or when compressing the anchor table alone is profitable).

#### `2: PrefixDict` — Global Prefix Dictionary
- **How it works:** Designed for *unsorted* columns where adjacent rows don't share prefixes, but a few dozen global prefixes dominate (e.g., `https://api.example.com/v1/`, `arn:aws:s3:::`, `/var/log/nginx/`).
- **Exact LCP-interval mining (`mine_frequent_prefixes` in [`src/block/encode.rs`](../crates/frse/src/block/encode.rs)):**
  1. **Zero-false-negative 4-byte head pre-filter:** Hashes the first 4 bytes of every sampled row with `len >= 20` into a 256-slot stack array. If fewer than 40% of rows are `>= 20B` or no 4-byte bucket reaches `min_sup = max(4, m / 64)`, mining aborts in `O(m)` without sorting or allocating.
  2. **Monotone stack over sorted sample:** Sorts the sample and scans adjacent LCPs to enumerate every maximal frequent prefix interval (`len >= 20`, `count >= min_sup`), scored by `count * (len - 4)`.
  3. **Prefix-free greedy selection:** Picks up to **255** prefix-free strings (none is a prefix of another) and sorts them lexicographically so matching any row is a single binary search (`partition_point`).
- **Zero-sentinel indexing:** Anchor `0` is *always* the empty string `""`. Each row stores just 1 byte (`row_anchors[r] in 0..=255`). Because a row always matches the *entire* chosen prefix (never a partial slice of it), `PrefixDict` needs **no `prefix_lens` array**!

#### `3: Direct` — Identity Frame
- **How it works:** Does not split rows at all (`prefix = None`). Every full row passes straight into Phase 2 with zero anchor table and zero per-row prefix metadata.

> **Unified Runtime Abstraction:** Both `Stride8Prefix` and `PrefixDict` compile down to a single [`PrefixFrame`](../crates/frse/src/block/mod.rs) (`AnchorTable` + `PrefixIndex::{Stride8, Dict}`), so bulk SIMD decoding, `O(1)` random access, and compressed-domain queries all share one code path.

---

## 3. Phase 2: Uniform Block Residual Codec (`ResidualMode`)

Phase 2 encodes the stream of residuals (or full rows under `Direct`) using **one uniform codec** chosen in order of information-theoretic code rate (from `0 bits/char` up to `8 bits/char`).

| Tag | Mode | Code Rate | Compression | Target Data | Supports PFOR Exceptions? |
| :-: | :--- | :---: | :---: | :--- | :---: |
| `0` | **`Empty`** | `0 bits/char` | `∞` | `WholeDict`, empty blocks, or all-empty residuals | No |
| `1` | **`SkeletonNibble16`** | `< 4 bits/char` | `> 2.0x` | Fixed-length (`12..=64B`) strings with constant delimiters + `<= 16`-char variable positions (UUIDs, ISO timestamps, MAC addresses) | **Yes** |
| `2` | **`Nibble16`** | `4 bits/char` | `2.0x` | Variable-length strings over `<= 16` distinct bytes (hex hashes, numeric strings, DNA) | **Yes** |
| `3` | **`Radix64`** | `6 bits/char` | `1.33x` | Strings over `<= 64` distinct bytes (Base64, Base62, ULIDs, JWT tokens) | **Yes** |
| `4` | **`Sym`** | Variable (`U8`: 1B/phrase, `U12`: 1.5B/phrase) | Typically `1.5x–4x+` | General text, prose, JSON, URLs, logs, SQL, arbitrary UTF-8/binary | No (zero-escape covers all 256 bytes) |
| `5` | **`Raw`** | `8 bits/char` | `1.0x` | Incompressible random binary / high-entropy bytes where no codec beats raw size | No |

### Phase 2 Selection Flow (MDL + Entropy Bypass)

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
    R64Probe -->|"No, or Low Entropy<br/>(defer Radix64)"| TrainSym["Train / Reuse SymDict (U8 vs U12)<br/>Encode rows & compute sym_wire"]
    TrainSym --> MDL{"Compare wire bytes:<br/>Sym vs deferred Radix64 vs Raw"}
    MDL -->|"deferred Radix64 < min(Sym, Raw)"| OutR64
    MDL -->|"Sym < Raw"| OutSym["4: Sym (U8 or U12)"]
    MDL -->|"Otherwise"| OutRaw["5: Raw"]
```

### Details on Each Phase 2 Option

#### `0: Empty`
Used when every residual has length 0 (`WholeDict`, empty block, or every row exactly equaled its anchor). Emits zero residual payload bytes.

#### `1: SkeletonNibble16` — Constant Delimiters + 4-Bit Variable Packing
- **Discovery:** Triggered when a single length `L` in `12..=64` accounts for `>= 92%` of sampled rows. Positions where a byte repeats in `>= 98%` of length-matching sampled rows become constant template bytes (requiring `>= 3` constant positions and `>= 5` variable positions).
- **Encoding:** Constant bytes are stored **once** in a [`SkeletonTemplate`](../crates/frse/src/radix.rs) (`total_len`, 64-bit `const_mask`, and the constant bytes). Only the `var_len` variable characters are extracted and packed 2-per-byte into 4-bit nibbles using [`Alpha16`](../crates/frse/src/radix.rs) (`n0 | (n1 << 4)`).
- **Result:** For a 36-byte UUID (`32` hex chars + `4` hyphens), every row compresses to **16 bytes** (`2.25x` compression, `3.56 bits/char`)!

#### `2: Nibble16` — 4-Bit Alphabet Packing
- **Discovery:** Triggered when the block's byte alphabet has `<= 16` distinct bytes (or top-16 bytes cover `>= 95%` of sampled rows for PFOR dirty columns), with `total_raw_bytes >= nonempty_rows * 6`.
- **Encoding:** Stores the 16-byte `Alpha16` table once, then packs every 2 input bytes into 1 output byte: `inv[c0] | (inv[c1] << 4)`. If a row has odd length, the upper nibble of the final byte is `0`.
- **Zero stored offsets:** Because each row's packed byte length is strictly `ceil(res_len / 2)` (or `0` if it is a PFOR exception), `Nibble16` does **not** serialize a residual offsets array on the wire!

#### `3: Radix64` — 6-Bit Alphabet Packing with Bigram-Entropy Bypass
- **Discovery:** Triggered when the sample has `<= 64` distinct bytes (or top-64 cover `>= 95%` of sampled rows).
- **Smart Bigram-Entropy Bypass:** ASCII prose often uses `<= 64` distinct characters, but `Sym` compresses prose much better than `1.33x` (`Radix64`). Conversely, Base64/ULID/JWT tokens are high-entropy and `Sym` wastes time training only to lose to `Radix64`. FRSE hashes adjacent byte pairs (bigrams) into a 4096-bit Bloom filter on the sample:
  - **High entropy** (`alpha_size >= 24`, `bi_total >= 256`, `bi_distinct >= 55%` of `min(bi_total, 3000)`): `Radix64` runs *immediately* on `Direct` blocks, completely skipping `Sym` dictionary training.
  - **Low entropy:** `Radix64` is *deferred* and only chosen if its exact wire size beats both `Sym` and `Raw` (MDL selection).
- **Encoding:** Packs every 4 characters (`4 × 6 = 24 bits`) into 3 bytes (little-endian bit order). Just like `Nibble16`, row payload offsets are deterministic (`ceil(res_len * 6 / 8)`) and omitted from the wire.

#### `4: Sym` — Zero-Escape Dual-Width 16B Phrase Dictionary
FRSE's general-purpose compressor ([`src/codecs/symbol/`](../crates/frse/src/codecs/symbol/mod.rs)), inspired by FSST/OptFSST but engineered around four key properties:

1. **Strictly Zero Escapes:** Before training starts, a single pass records every distinct byte present in the block into a 256-bit mask and guarantees a 1-byte symbol for each of them. Because *every* byte is representable as a symbol, there is **no escape code** and **no escape branch** in the encoder or decoder.
2. **16-Byte Phrases (`u8x16` Single-Register Loads/Stores):** Phrases grow up to 16 bytes (`max_phrase_len = 16`, or `8` if `enable_wide_phrases` is ablated). Every phrase fits in a single 128-bit SIMD register.
3. **4-Round Conflict-Aware Pair-Merge Trainer ([`src/codecs/symbol/train.rs`](../crates/frse/src/codecs/symbol/train.rs)):**
   - Starts from present 1-byte symbols (`len = 1`). Each round can double maximum phrase length (`1 → 2 → 4 → 8 → 16`, hence `4` default rounds in `Preset::Balanced`).
   - Tokenizes a coprime sample using a shared 4-way cache-line `PhraseIndex`, counts single-symbol (`c1`) and adjacent-pair (`ht2`) occurrences, and ranks candidates by byte savings `count * (len - 1)` in a max-heap.
   - **Conflict-aware lazy revalidation:** When merging pair `(A, B)` with count `live`, `c1[A]` and `c1[B]` are immediately decremented by `live`, preventing redundant sub-phrases from hogging dictionary slots.
   - **Frequency-sorted IDs:** Final symbols are ordered from most frequent to least frequent so hot phrases cluster in the lowest cache lines of the decode table.
4. **Dual-Width Out-of-Sample Gating (`U8` vs `U12`):**
   - **`SymWidth::U8`** (`<= 256` symbols, `1 byte/token`): `table16` is `256 × 16B = 4 KB` (fits comfortably inside L1 data cache!).
   - **`SymWidth::U12`** (`<= 4096` symbols, `1.5 bytes/token`): `table16` is `4096 × 16B = 64 KB` (L2-resident), packing 2 tokens into 3 bytes **continuously across row boundaries** with zero per-row alignment padding (`offsets` stores *token* indices, not byte offsets).
   - `U8` is preferred unless `U12` beats `U8`'s estimated total wire bytes (dictionary + payload) by **more than 3%** (and `config.allow_u12` is true).
5. **Optional Cross-Page `SeedDictionary`:** For many small pages (e.g., 64 KB Parquet pages), a single column-level `SeedDictionary` can be pretrained once and passed via `EncodeOptions::with_seed`. If it covers every byte in the block, the block writes only an **8-byte FNV-1a fingerprint** instead of an inline dictionary.

#### `5: Raw` — Uncompressed Fallback
Stores literal residual bytes verbatim with zero compression overhead whenever no other mode strictly reduces wire size.

#### Cross-Cutting: PFOR-Style Sparse Radix Exceptions (`RadixExceptions`)
Real-world structured columns are rarely 100% clean — a UUID column has occasional `"N/A"`, `"null"`, `""`, or malformed rows. Without patching, a single `"N/A"` would disqualify the entire block from `SkeletonNibble16`, `Nibble16`, or `Radix64`.

- **How it works:** If a radix candidate covers `>= 95%` of sampled rows, the encoder proceeds uniformly. Any row violating the alphabet or skeleton is routed to [`RadixExceptions`](../crates/frse/src/radix.rs) (sorted `row_ids`, `offsets`, and raw `data`), and receives **0 bytes** in the compressed stream (`offsets[r] == offsets[r + 1]`).
- **Strict budget:** Exceptions are accepted only if they account for `<= 6.25%` of rows (`rows.len() / 16`), `<= 10%` of raw bytes, and total wire bytes (including exception sidecar) still strictly beat the ceiling.
- **Zero cost on clean blocks:** When there are no outliers, `HeaderFlags` bit 7 (`has_exceptions`) is `0`, `exceptions` is `None`, and zero wire bytes or decode branches are paid.

### Mode Compatibility Matrix

| Phase 1 \ Phase 2 | `Empty` | `SkeletonNibble16` | `Nibble16` | `Radix64` | `Sym (U8/U12)` | `Raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WholeDict`** | Always | — | — | — | *(optional on anchors)* | — |
| **`Stride8Prefix`** | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (shared dict) | Allowed |
| **`PrefixDict`** | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (shared dict) | Allowed |
| **`Direct`** | Allowed | Allowed (+PFOR) | Allowed (+PFOR) | Allowed (+PFOR) | Allowed | Allowed |

---

## 4. Visual Examples: Strings Going Through the Encoding Pipeline

### Example A: Unsorted URLs → `PrefixDict` + `Sym (U8)`

Suppose a block contains unsorted API/CDN URLs (illustrative slice of a larger block):

```text
Row 0: "https://api.example.com/v1/users/42"    (35 B)
Row 1: "https://cdn.example.com/img/logo.png"   (36 B)
Row 2: "https://api.example.com/v1/orders/99"   (36 B)
Row 3: "http://localhost/health"                (23 B)
```

#### Step 1 — Phase 1 (`PrefixDict`): Mine Prefix-Free Anchors & Split Rows

Adjacent rows don't share long prefixes (Row 0 vs Row 1 diverges at char 8), so `Stride8Prefix` is skipped. `PrefixDict` sorts the sample, mines LCP intervals of length `>= 20`, and builds a prefix-free anchor table with **`anchor 0 = ""`**:

```text
AnchorTable (sorted, prefix-free):
  ID 0: ""                             (0 B — always empty, no sentinel needed)
  ID 1: "https://api.example.com/v1/"  (27 B)
  ID 2: "https://cdn.example.com/"     (24 B)

Per-Row Split (binary search over sorted anchors):
  Row 0 ──► anchor_id = 1 ──► residual = "users/42"                (8 B)
  Row 1 ──► anchor_id = 2 ──► residual = "img/logo.png"            (12 B)
  Row 2 ──► anchor_id = 1 ──► residual = "orders/99"               (9 B)
  Row 3 ──► anchor_id = 0 ──► residual = "http://localhost/health" (23 B)
```

Notice what we store for Phase 1: just `row_anchors = [1, 2, 1, 0]` (**1 byte per row** — no `prefix_lens` array!).

#### Step 2 — Phase 2 (`Sym U8`): Train Shared Phrase Dictionary & Tokenize

Phase 2 trains one `SymDict` over *both* the residuals and the anchor strings (so the same dictionary compresses the `AnchorTable` on the wire too!):

```text
Trained SymDict (U8, illustrative subset — every single byte also has a code):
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
  offsets: [0, 2, 8, 10, 18]   (stored on wire as compact lengths: [2, 6, 2, 8])
```

And on the wire, `AnchorTable.wire_payload` (`"https://api.example.com/v1/https://cdn.example.com/"`) is **also** `Sym`-encoded with the exact same `SymDict` (`HeaderFlags` bit 2 `anchor_wire_compressed = 1`).

---

### Example B: UUIDs with a Dirty Sentinel → `Direct` + `SkeletonNibble16` + PFOR `RadixExceptions`

Suppose a block contains 36-byte lowercase UUIDs plus one dirty `"N/A"` row:

```text
Row 0: "550e8400-e29b-41d4-a716-446655440000"   (36 B)
Row 1: "N/A"                                    ( 3 B — dirty sentinel!)
Row 2: "6ba7b810-9dad-11d1-80b4-00c04fd430c8"   (36 B)
```

#### Step 1 — Phase 1 (`Direct`)
Unique values (`distinct_ratio = 1.0`), no shared prefix → `Direct` (0 framing bytes).

#### Step 2 — Phase 2 (`SkeletonNibble16` + `RadixExceptions`)

1. **Skeleton discovery:** `len = 36` dominates (`>= 92%` of sample). Positions `8, 13, 18, 23` are `'-'` in `>= 98%` of length-36 rows:
   ```text
   Index:     01234567 8 9...12 13 14..17 18 19..22 23 24..........35
   Row 0:     550e8400 - e29b   -  41d4   -  a716   -  446655440000
   const_mask:00000000 1 0000   1  0000   1  0000   1  000000000000   (4 bits set)
   template:  ........ - ....   -  ....   -  ....   -  ............
   var_len = 32 variable hex positions
   ```
2. **4-bit alphabet discovery (`Alpha16`):**
   ```text
   Alpha16: ['0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f']
   Nibble:    0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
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

   RadixExceptions sidecar (HeaderFlags bit 7 = 1):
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

#### Step 1 — Phase 1 (`Stride8Prefix`)
Adjacent rows share ~24 bytes of prefix (`avg_lcp >= 10` and `>= 25%` of `avg_len`), so `Stride8Prefix` wins:

```text
AnchorTable:
  Anchor 0 (for rows 0..7):  "2026-04-01T12:00:00Z/00a1f9"
  Anchor 1 (for rows 8..15): "2026-04-01T12:00:01Z/9f0012"

Per-Row Split (anchor_id = row_id >> 3):
  Row 0: plen = 27 ──► residual = ""      (0 B — exact anchor!)
  Row 1: plen = 24 ──► residual = "20b"   (3 B)
  Row 2: plen = 24 ──► residual = "214"   (3 B)
```

#### Step 2 — Phase 2 (`Nibble16`)
Every residual character belongs to `0-9a-f` (`|Σ| <= 16`). `Nibble16` packs 2 hex digits per byte (`"20b"` → 2 bytes: `0x02, 0x0B`; `"214"` → 2 bytes: `0x12, 0x04`). Total residual size drops by **2.0x** on top of the prefix removal!

---

### Example D: Low-Cardinality Enum Column → `WholeDict` + `Empty`

Suppose a 128-row status column has only 3 distinct values (`"OK"`, `"PENDING"`, `"ERROR"`), with rows `0..63` all `"OK"` and rows `64..127` mixed:

```text
AnchorTable (distinct = 3, bit_width = ceil(log2(3)) = 2 bits):
  ID 0: "OK"
  ID 1: "PENDING"
  ID 2: "ERROR"

MiniBlockIds (64-row groups):
  Group 0 (rows   0..63):  GroupKind::Constant(0)  ──► 1 byte (just ID = 0!)
  Group 1 (rows  64..127): GroupKind::Packed       ──► 64 × 2 bits = 16 bytes!
                           [id64 | id65<<2 | id66<<4 | id67<<6, ...]

Phase 2: ResidualMode::Empty (0 bytes)
```

---

### Bit-Level Packing Reference: `Radix64` and Continuous `Sym (U12)`

Two codecs pack sub-byte-aligned units continuously in little-endian bit order:

```text
1. Radix64: 4 characters (6 bits each = 24 bits) ──► 3 bytes (per row)

   Chars:   c0 (6b)    c1 (6b)    c2 (6b)    c3 (6b)
           [5..0]     [5..0]     [5..0]     [5..0]
              │       ┌──┴──┐    ┌──┴──┐       │
              ▼       ▼     ▼    ▼     ▼       ▼
   Bytes:  [ c1[1:0] | c0[5:0] ] [ c2[3:0] | c1[5:2] ] [ c3[5:0] | c2[5:4] ]
                  Byte 0                Byte 1                Byte 2

2. Sym (U12): 2 tokens (12 bits each = 24 bits) ──► 3 bytes (continuous ACROSS rows!)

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

## 5. Exact `FRSE` Wire Format Layout

Every [`FrseBlock::to_bytes()`](../crates/frse/src/block/wire.rs) writes a single self-describing byte stream (and `compressed_bytes()` runs the exact same `write_wire` method through a zero-alloc `CountingSink`, guaranteeing `compressed_bytes() == to_bytes().len()` by construction):

```text
┌───────────────────┬───────────────┬──────────────────┐
│ Magic: "FRSE" (4B)│ HeaderFlags(1B)│ num_rows (4B LE) │   <-- 9-byte fixed header
└───────────────────┴───────────────┴──────────────────┘
  HeaderFlags bit layout:
    bits 0..=1 : AnchorMode (0=WholeDict, 1=Stride8Prefix, 2=PrefixDict, 3=Direct)
    bit  2     : anchor_wire_compressed (1 = AnchorTable wire_payload is Sym-compressed)
    bit  3     : uses_external_seed     (1 = 8B seed fingerprint instead of inline SymDict)
    bits 4..=6 : ResidualMode (0=Empty, 1=SkeletonNibble16, 2=Nibble16, 3=Radix64, 4=Sym, 5=Raw)
    bit  7     : has_exceptions         (1 = RadixExceptions sidecar present; radix modes only)

Followed sequentially by:
  1. Symbol Dictionary (if uses_external_seed || anchor_wire_compressed || ResidualMode::Sym):
       - If uses_external_seed: 8B LE FNV-1a fingerprint
       - Else: inline SymDict (width tag, n_syms, phrase lengths, phrase bytes)
  2. Residual Metadata (radix modes only):
       - SkeletonNibble16: Alpha16 (16B) + SkeletonTemplate (total_len + const_mask + const bytes)
       - Nibble16:         Alpha16 (16B)
       - Radix64:          Alpha64 (64B)
  3. Block Data:
       - If WholeDict:
           AnchorTable (count, compact lengths, payload_len, wire_payload)
           MiniBlockIds (bit_width, n_groups, const-bitmap, const IDs, packed bytes)
       - If Framed (Stride8Prefix / PrefixDict / Direct):
           [AnchorTable if Stride8Prefix or PrefixDict]
           row_lens (compact 1B/2B/4B per row)
           [prefix_lens (compact 1B/2B) if Stride8Prefix | row_anchors (1B/row) if PrefixDict]
           [ResidualData]:
             - Empty:    (nothing)
             - Sym:      compact token counts + payload_len + packed token stream
             - Radix*:   [RadixExceptions if has_exceptions] + payload_len + packed stream
             - Raw:      payload_len + raw bytes
```

---

## 6. Decoding: Why It Is Much More Than Reversing Encoding

A naive decoder would simply invert Phase 2 then Phase 1 one row at a time. FRSE's decoder ([`src/block/wire.rs`](../crates/frse/src/block/wire.rs), [`src/block/decode.rs`](../crates/frse/src/block/decode.rs), [`src/codecs/symbol/decode.rs`](../crates/frse/src/codecs/symbol/decode.rs), [`src/radix.rs`](../crates/frse/src/radix.rs)) is split into **wire deserialization (`from_bytes`)** and **materialization (`decode_all` / `decode_row`)**, using several non-obvious techniques to reach multi-GB/s throughput in 100% safe Rust.

### A. What Happens Upfront in `FrseBlock::from_bytes()`

Deserializing from wire bytes does more than parse fields — it **validates untrusted input** and **precomputes SIMD-friendly runtime tables**:

1. **Eager Anchor Materialization + `+64B` Tail Padding:** If `anchor_wire_compressed` is set, the anchor table is validated and decompressed once into `anchors.data` with `+64B` trailing zero bytes. That guarantees `decode_row` never has to decompress an anchor table per lookup, and SIMD loads (`u8x16`/`u8x32`) can safely over-read past short anchors.
2. **Reconstructing Omitted Offset Tables:**
   - For `Framed` blocks, `row_out_offsets` is prefix-summed from `row_lens`.
   - For `Nibble16`, `SkeletonNibble16`, `Radix64`, and `Raw`, per-row compressed `offsets` are reconstructed deterministically from `row_lens`, `prefix_len`, and `RadixExceptions` (saving wire space while giving `O(1)` random access!).
   - For `WholeDict`, `from_bytes` computes `group_out_offsets` (1 `u32` per 64-row group, *not* per row!) so memory stays strictly **`O(wire_bytes)`** even if an attacker crafts a tiny wire block with millions of constant-run rows.
3. **Power-of-2 Padded `table16` Decode Tables:** `SymDict` expands variable-length phrases into fixed-stride arrays:
   - `table16: [[u8; 16]; 256]` (for `U8`) or `[[u8; 16]; 4096]` (for `U12`)
   - `lens_pad: [u8; 256]` or `[u8; 4096]`
   - Payload buffers are padded with `+32B` trailing zeros.
   Because the table length matches the full bit-width of the code (`u8` → `256`, 12-bit mask `0xFFF` → `4096`), Rust/LLVM statically proves every table lookup is in bounds without emitting bounds checks!
4. **Hardened Canonical Validation:** Before allocating, `WireReader` checks buffer bounds and integer overflows. Every symbol code, decoded length, mini-block ID, radix digit, padding bit, and `WholeDict` uniqueness invariant is verified, and `into_canonical()` rejects non-minimal integer widths so `to_bytes().len() == compressed_bytes()` always holds.

---

### B. Bulk Decode (`decode_all`): 6 Key Speed Tricks

#### 1. Four-Quarter ILP (Instruction-Level Parallelism)
Variable-length decoding has a fundamental serial bottleneck: you cannot know the output write address of token `k+1` until you load `lens[token[k]]` and add it to `pos`. On a modern out-of-order CPU, that serial dependency chain stalls the pipeline while waiting on cache/store-forwarding latency.

FRSE breaks that dependency chain **on a single core** by splitting the output buffer into **4 disjoint mutable quarters** (`q0, q1, q2, q3`) using safe Rust `split_at_mut`, anchored at `row_out_offsets[k1/k2/k3]` (or `group_out_offsets` for `WholeDict`):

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

This 4-quarter pattern runs across **all** major decode paths: `WholeDict`, `Direct + Symbol (U8/U12)`, `Direct + Nibble16 / SkeletonNibble16 / Radix64`, and `PrefixFrame + Symbol (U8/U12)`.

#### 2. Overlapping Fixed-Width SIMD Over-Stores ("Store 16, Advance by `len`")
When decoding a `Sym` token of length 1..16 (or copying a `WholeDict` anchor or prefix), branching on length or calling variable-size `memcpy` is slow. Instead, `out` is allocated with `+64B` tail padding and every token executes a **single unconditional 16-byte SIMD store**:

```text
Suppose token 0 = "http" (len = 4), token 1 = "s://" (len = 4):

  Step 1: store all 16B of table16[tok0] at dst[0..16]:
          [ h  t  t  p | 0  0  0  0  0  0  0  0  0  0  0  0 ]
          pos += 4 ────▲

  Step 2: store all 16B of table16[tok1] at dst[4..20] (overwrites zero tail!):
          [ h  t  t  p | s  :  /  / | 0  0  0  0  0  0  0  0  0  0  0  0 ]
          pos += 4 ─────────────────▲
```

The same trick applies to `WholeDict` (`copy_anchor_simd16` / `simd32` / `simd64` selected once per 64-row group based on `anchors.max_len`) and `PrefixFrame` (`copy_prefix_simd` writes 32 or 64 bytes in 1–2 `u8x32` stores).

#### 3. Batched Safe Output Windows (Zero Bounds Checks Without `unsafe`)
In safe Rust, indexing `dst[p..p + 16]` inside an inner loop normally emits a bounds check on every token. FRSE eliminates those checks cleanly:
- Once every 4 tokens, the loop borrows `c.get(i..).and_then(|s| s.first_chunk::<4>())` and `dst.get_mut(p..).and_then(|s| s.first_chunk_mut::<128>())`.
- Inside the 4-token batch, each length advance uses `lens[x] & 31`. Because the compiler knows `lp` increases by at most `31` per step (`3 * 31 + 16 = 109 <= 128`), LLVM proves every `d[lp..lp + 16]` write is in bounds and **elides every bounds check**!

#### 4. Branchless `Sym (U12)` Word Unpacking with Parity Shift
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
Instead of unpacking nibbles or 6-bit fields character-by-character, all three radix codecs run pure `fearless_simd` register pipelines:

- **`Nibble16` (`decode_nibble16_simd`):** Loads 16 packed bytes (`u8x16`), splits into low/high nibbles (`p & 0x0F`, `p >> 4`), translates both via 16-byte register table lookup (`lut.swizzle_dyn`), and interleaves them with `lo.zip_low(hi)` + `lo.zip_high(hi)` — producing **32 decoded bytes from 16 packed bytes** in a handful of instructions.
- **`SkeletonNibble16` (`decode_fast_simd`):** For skeletons with `var_len <= 32` and `total_len <= 48` (like 36-byte UUIDs), unpacks the 32 variable bytes into `(v0, v1)`, then scatters them around the delimiter gaps and injects the constant bytes in 1–3 chunks using preloaded `SkeletonSimdRegs`:
  ```text
  out_chunk[c] = v0.concat_swizzle_dyn_precise(v1, skel_regs.idx[c]) | skel_regs.cval[c]
  ```
  (Constant positions have `idx = 64` so `concat_swizzle_dyn_precise` outputs `0`, and `| cval` fills in the delimiter byte — zero branches!)
- **`Radix64` (`decode_radix64_simd`):** Shuffles 12 packed bytes into four 32-bit lanes (`u32x4`), bit-scatters the four 6-bit digits into four separate bytes (`(w & 0x3F) | ((w << 2) & 0x3F00) | ((w << 4) & 0x3F0000) | ((w << 6) & 0x3F000000)`), and looks up **32 output bytes at once** across the 64-byte alphabet split across two `u8x32` registers (`regs.lo.concat_swizzle_dyn(regs.hi, indices)`).

#### 6. Two-Pass PFOR Patching & Exponential Constant-Run Doubling
- **Deferred PFOR exception patching:** During the uniform SIMD decode loop of `Nibble16`, `SkeletonNibble16`, or `Radix64`, an exception row simply has `ps == pe` (0 compressed bytes) and is skipped without touching `RadixExceptions`. Once all rows finish, `patch_direct_exceptions` (or the prefix post-pass) iterates only the few outlier entries and copies their raw bytes into place.
- **`WholeDict` constant-run doubling:** When a 64-row mini-block is `GroupKind::Constant(c)`, `decode_whole_group` copies the string once and then uses `copy_within` doubling (`1 → 2 → 4 → 8 → 16 → 32 → 64`), filling 64 rows in `6` vectorized copies instead of `64`.

---

### C. Strict `O(1)` Random Access (`decode_row` / `decode_row_into_slice`)

Random access takes a specialized low-latency path rather than reusing the bulk 4-quarter machinery:

1. **`WholeDict`:** 1 branchless `MiniBlockIds::get(row_id)` lookup (`g = row_id >> 6`; either constant or single `u64` unaligned shift-and-mask) + 1 padded copy from `anchors.data`.
2. **`Direct + Symbol` ultra-fast path:** Skips even loading `row_lens`; reads `[offsets[row_id]..offsets[row_id + 1]]` and runs `dict.decode_ra_tokens` directly into `dst`.
3. **`PrefixFrame + Residual`:** Copies the prefix in 1 hop (`anchor_id = row_id >> 3` or `row_anchors[row_id]`), then decodes only `payload[offsets[row_id]..offsets[row_id + 1]]` into `&mut dst[plen..]`.
4. **Zero-overhead radix exceptions on clean rows:** Random access only performs the `O(log k)` binary search in `RadixExceptions` when `ps == pe` — non-exception rows never touch the exception table.

---

### D. Bonus: Skipping Decoding Altogether (Compressed-Domain Queries)

Because Phase 1 and Phase 2 preserve algebraic structure, [`src/block/query.rs`](../crates/frse/src/block/query.rs) evaluates analytical predicates directly on compressed blocks without materializing rows:

- **`byte_len(row_id)`:** Strict `O(1)` (`anchors.len_of(id)` or `row_lens[row_id]`).
- **`eq` / `filter_eq`:** `O(1)` length reject → 1-hop anchor prefix short-circuit → compressed token/nibble comparison (or direct dictionary ID comparison on `WholeDict`).
- **`starts_with` / `lt` / `gt` / `filter_starts_with` / `filter_lt`:** Evaluates anchor prefixes once per unique anchor, then uses a precomputed 3-way first-token **`Verdict::{Accept, Reject, Undecided}`** table on `Sym` so most rows are decided in a single 1-byte table lookup.
- **`contains` / `filter_contains`:**
  - On `Sym`: compiles the needle into a homomorphic compressed-symbol **Shift-And NFA** ([`src/codecs/symbol/nfa.rs`](../crates/frse/src/codecs/symbol/nfa.rs)) that transitions directly over symbol codes (with 64-row super-block monotonic skipping on `U8`).
  - On `Nibble16`: runs a SIMD packed byte-pair pre-filter directly over the 4-bit stream (`nibble16_compressed_contains_simd`).
  - On `WholeDict`: evaluates the predicate once per distinct dictionary entry, then projects matches across `MiniBlockIds` (skipping entire 64-row `Constant` groups in 1 check).
