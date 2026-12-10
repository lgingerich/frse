# FRSE: Ground-Up Zero-Copy Architecture & API Design

> **Status:** Design specification (pre-launch, full design freedom — wire format stays `magic = "FRSE"`, `version = 1` with no backwards-compatibility constraints; implementation on a dedicated branch before merging to `main`).
> **Goal:** Make FRSE a universal, self-contained columnar string encoding (for Parquet, Vortex, Arrow, Lance, DuckDB, and `mmap`) that opens in **`O(1)` with zero heap allocations and zero payload copies**, matching Vortex's zero-copy buffer model while keeping FRSE's single-blob portability and `#![deny(unsafe_code)]` safety invariant.

---

## 1. Executive Summary: Why We Are Redesigning From the Ground Up

Benchmarking FRSE across four real-world analytical suites (**TPC-H SF=10**, **ClickBench**, **SearchBench 100M**, and **Ethereum Blockchain**) and CPU-profiling `vortex-frse-forced` against plain `vortex` revealed two crucial facts:

1. **FRSE's core compute & decode kernels are already near hardware limits.**
   - Pure decode reaches **8.4 GB/s** on 4.04 GB of Ethereum transaction calldata (`input`).
   - Pure compressed equality filtering scans 4.13M Ethereum `from_address` rows in **4.1 ms**.
   - On Parquet (which has no native `FSST`/`OnPair`), FRSE already beats `parquet-snappy` and `parquet-zstd` across all 4 suites.
2. **In Vortex (and Parquet), 20%–88% of cold query CPU time is spent *opening* the FRSE block before the query even runs:**

| Real Column & Query (`vortex-frse-forced`) | `FrseBlockRef` (`O(1)`) | `FrseBlock::from_bytes` (eager open) | `LazyAnchorTable` decode (1st query) | Pure Query / Decode | Deser + Anchor Share | Max Zero-Copy Speedup |
|---|---:|---:|---:|---:|---:|---:|
| ETH `from_address` `eq` (4.13M rows) | 0.07 ms | 4.96 ms | **25.11 ms** | 4.11 ms | **88.0%** | **8.31×** |
| SearchBench `Body` `ilike` (3.28M rows) | 0.24 ms | 4.31 ms | **18.46 ms** | 10.39 ms | **68.7%** | **3.19×** |
| ETH `hash` `eq` (4.13M rows) | 0.17 ms | **29.86 ms** | 1.16 ms | 24.83 ms | **55.5%** | **2.25×** |
| ClickBench `URL` `like` (2.98M rows) | 0.33 ms | 9.22 ms | **14.59 ms** | 22.88 ms | **51.0%** | **2.04×** |
| ClickBench `URL` `decode` (2.98M rows) | 0.31 ms | 9.19 ms | 12.86 ms | 37.58 ms | **37.0%** | **1.59×** |
| ETH `input` `decode` (4.10M rows, 4.04 GB raw) | 0.20 ms | 77.62 ms | 98.57 ms | 478.15 ms | **26.9%** | **1.37×** |
| ETH `input` `like` (4.10M rows) | 0.21 ms | 78.26 ms | 112.71 ms | 815.31 ms | **19.0%** | **1.23×** |

**Core thesis of the zero-copy redesign:**
> *A serialized FRSE block on disk IS the in-memory data structure — both on read AND on encode.*
> Opening a block from a Vortex `ByteBuffer`, a Parquet `bytes::Bytes` page, or an `mmap` slice requires **0 heap allocations, 0 `memcpy`s, and 0 eager decompression** — just bounds-checking an 80-byte header/directory and constructing a `Copy` `ValidatedLayout`. Encoding writes directly to `FRSE` (`version = 1`) wire bytes (`FrseBuf<Vec<u8>>`), deleting the duplicate in-memory `BlockData` representation outright.

---

## 2. What Actually Happens Today When a Block Opens (Step-by-Step)

To see why v1 pays such a heavy tax, let's trace **one concrete 64K-row chunk** through both **Vortex** and **Parquet** today.

### Example Chunk A: `transactions.hash` (64K rows, `Stride8Prefix + Nibble16`, ~530 KiB on disk)
Suppose DataFusion executes `WHERE t.hash = '0xbc16...'` (Blockchain Q4).

#### Step 0 — Host engine hands FRSE a buffer
- **In Vortex:** `FileSegmentSource` reads a `~530 KiB` segment from disk into a refcounted `ByteBuffer` (`Arc`-backed, zero-copy). Vortex wraps it in `FrseData { wire_bytes: BufferHandle, block: OnceLock<Arc<FrseBlock>> }`. Cost: **~0 ns** (refcount bump).
- **In Parquet (`parquet-rs`):** Page reader hands over a `~1 MiB` page as `bytes::Bytes`, and `frse_decoder.rs` immediately calls untrusted `FrseBlock::from_bytes(&data, &options)`.

#### Step 1 — `FrseBlock::from_bytes` / `from_bytes_trusted` (What happens *before* the filter runs)
Even in Vortex's faster `from_bytes_trusted` path, opening that **530 KiB** chunk does ALL of the following:
1. **Sequential wire walk (no section directory):**
   Because v1 sections are laid out back-to-back with variable-length headers, FRSE must sequentially parse validity, symbol table, radix alphabet, anchor table, row lengths, prefix lengths, and residual payload just to find where each section starts.
2. **Eagerly unpacks `row_out_offsets` (`Vec<u32>`):**
   - Allocates a **256 KiB** `Vec<u32>` (`65,537 × 4 B`).
   - Unpacks all `1,024` bit-packed 64-row FoR groups from the wire into `Vec<u32>` and computes prefix sums.
   - *(On `Direct + Symbol` chunks, it ALSO allocates and unpacks a second **256 KiB** `Vec<u32>` for `token_offsets`.)*
3. **Eagerly unpacks `prefix_lens` (`Vec<u16>`):**
   - Allocates a **128 KiB** `Vec<u16>` (`65,536 × 2 B`) and unpacks all 64-row groups.
4. **Allocates and `memcpy`s the residual payload (`+64B` SIMD padding):**
   - Allocates a **~500 KiB** `Vec<u8>` (`raw_len + 64` bytes).
   - Copies (`memmove`) every single byte of the residual payload from Vortex's `ByteBuffer` into FRSE's owned `Vec<u8>` solely so `fearless_simd` fixed-width loads won't read past the end of the slice.
5. **Result for ONE 530 KiB chunk:**
   - **~884 KiB of fresh heap allocations** + **~500 KiB of `memcpy`** + **2,048 bit-unpack loops** — *before comparing a single byte of `'0xbc16...'`*.
   - Across 253 chunks of `transactions.hash` (131 MiB on disk), this burns **29.86 ms** of CPU — **more than the actual 24.83 ms equality filter**.
   - In **Parquet**, `from_bytes` (untrusted) runs full per-row canonical validation on top of all those allocations and copies.

---

### Example Chunk B: `transactions.from_address` (64K rows, `WholeDictionary`, ~300 KiB on disk)

#### What is an `AnchorTable` and what is `LazyAnchorTable`?
In FRSE, Stage 1 factors out shared strings across rows into an **`AnchorTable`**:
- For `WholeDictionary`, the `AnchorTable` is **the sorted list of unique strings** (the dictionary — e.g., ~10,000 unique 42-byte Ethereum addresses = ~420 KiB uncompressed).
- For `PrefixDictionary`, it's up to 255 shared prefixes.
- For `Stride8Prefix`, it's 1 shared prefix per 8 rows (`65,536 / 8 = 8,192` prefixes).

To make `WholeDictionary` tiny on disk, v1 encodes the `AnchorTable` in **two nested compression layers**:
1. **Front-coding (`EXT_ANCHOR_FRONT_CODED`):** Since the dictionary is sorted, entry `i` only stores its `lcp_len` (leading bytes shared with entry `i - 1`) plus the remaining suffix bytes.
2. **Symbol compression (`anchor_compressed`):** All those suffixes are then compressed with FRSE's `SymbolTable` phrase codec into one opaque byte stream.

In v1, **`LazyAnchorTable`** was an optimization so `FrseBlock::from_bytes` didn't decompress those two layers *at open time* — instead, it copied the compressed bytes into a `Vec<u8>` inside a `OnceLock` (`DeferredAnchorWire`), deferring decompression until the first query touched the dictionary.

#### Why `LazyAnchorTable` still killed performance (25.1 ms vs 4.1 ms)
**Every real query touches the dictionary.** When `WHERE from_address = '0x6872...'` runs on a `WholeDictionary` chunk:
1. It calls `anchors.get()` on `LazyAnchorTable`.
2. `OnceLock` misses → runs `decode_symbol_anchor_payload` (decompressing all 10,000 suffixes) → runs `read_front_coded_anchor_table` (reconstructing all 10,000 full 42-byte strings into a fresh **420 KiB** `Vec<u8>` + **40 KiB** `Vec<u32>` offsets).
3. **Only then** does it binary-search the 10,000 strings (~14 comparisons, **<0.001 ms**) and scan `MiniBlockIds` (**4.1 ms** across all 169 chunks).
4. **Total:** **25.11 ms** spent decompressing 10,000 dictionary strings per chunk just to check if **one** string exists in the dictionary.

---

## 3. Where FRSE Is Better vs. Worse Than Current Vortex

| Dimension | Current Vortex (`FSST` / `OnPair` / `Dict`) | Current FRSE v1 | FRSE v2 (Target) |
|---|---|---|---|
| **Chunk open cost** | **~0 ns/chunk (`O(1)`).** Each child buffer (`codes`, `values`, `offsets`, `symbols`) is a refcounted `ByteBuffer` slice. Zero `memcpy`, zero unpack. | **5–78 ms** per column (169–500 chunks). Sequential wire parse + `Vec` allocations + `+64B` payload `memcpy` + eager FoR offset unpack. | **~15–20 ns/chunk (`O(1)`, ~0.003 ms per 200 chunks — parity with Vortex).** Fixed section directory + borrowed slices from host `ByteBuffer`/`Bytes`/`&[u8]`. Zero `memcpy`, zero heap allocs. |
| **Dictionary lookup (`eq`/`range`)** | `DictLayout` (`DictStrategy`) shares one dictionary across many chunks; `VarBin` dictionary is already flat & searchable. | Per-chunk `WholeDictionary` decompresses entire symbol+front-coded `LazyAnchorTable` (**25 ms**). | **`Flat` zero-copy dictionary** directly on `&[u8]` (zero decompression ever; Vortex's `DictStrategy` handles cross-chunk sharing *above* FRSE). |
| **High-entropy strings (hex, UUID, Base58)** | **Weak.** `FSST`/`OnPair` struggle (Blockchain: `3.69 GiB`). | **Strong.** `Nibble16`/`SkeletonNibble16`/`Radix64` pack at 4–6 bits/char (Blockchain: **`3.26 GiB`**, 11–12% smaller). | **Strong + zero-copy** (keeps 11–12% size advantage AND beats Vortex on Q4 `hash = ...`). |
| **`LENGTH(col)` (`ByteLength`)** | `OnPair`/`FSST` often decode to get lengths (Blockchain Q11: `287–329 ms`). | **`O(1)` per row** without decoding payload (Q11: **`157 ms`**, 2.1× faster). | **`O(1)` per 64-row group** directly from `IndexedPackedU32` (zero `Vec<u32>` allocation). |
| **Portability** | Tied to Vortex's multi-segment array tree & layout engine. | **Universal single byte blob** (Parquet, Arrow, Vortex, Lance, DuckDB). | **Universal single byte blob** — *with Vortex-grade zero-copy open.* |
| **Free-text substring search (`LIKE`/`ILIKE`)** | `OnPair` NEON substring probe + `FSST` compiled DFA directly on zero-copy buffers. | Fast on `<= 16B` needles (SearchBench Q27 already **113 ms** vs Vortex **149 ms** after Unicode-exact ASCII `ILIKE` fix), but paid open tax and fell back to prefix decode on `> 16B` needles. | Zero-copy `NfaFilter` (exact for `<= 16B`, 16B-window prefilter + verify for `> 16B`) + `Flat` dictionary scan + Unicode-exact ASCII `ILIKE`. |

---

## 4. Ground-Up Redesign (`FRSE`, `version = 1`)

### 4.1 Wire Format (`magic = "FRSE"`, `version = 1`): Directory-Indexed, Zero-Copy, Unaligned-Safe

**Hard constraints honored by design:**
- **`#![deny(unsafe_code)]`**: Because `FrsePage::open_trusted(&[u8])` accepts arbitrary `align = 1` slices, safe Rust reads all `u32` directory/header fields via `u32::from_le_bytes(...)` (which compiles to a single unaligned load on little-endian CPUs). We deliberately **do not** pad sections to 8-byte alignment (saving up to 56 B/block for zero benefit).
- **`BLOCK_WIRE_BYTES_MAX = u32::MAX` (4 GiB)**: Enforced in `config.rs` and the encoder so all section offsets and lengths fit in `u32`.
- **Single-representation encode**: `FrseCodec::encode*` writes directly into `FRSE` (`version = 1`) wire bytes (`FrseBuf<Vec<u8>>` or `encode_into(&mut Vec<u8>)`), eliminating `BlockData` and `CountingSink`.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 0..16   Fixed Header (16 bytes, little-endian)                          │
│         magic: [u8; 4] = "FRSE"                                         │
│         version: u8    = 1                                              │
│         reserved: u8   = 0                                              │
│         flags: u16     (anchor_mode: 2b, residual_mode: 3b,             │
│                         has_nulls: 1b, all_null: 1b,                    │
│                         has_exceptions: 1b, all_ascii: 1b,              │
│                         has_checksum: 1b, reserved: 6b = 0)             │
│         num_rows: u32                                                   │
│         total_raw_bytes: u32   // O(1) without unpacking ROW_LENS       │
├─────────────────────────────────────────────────────────────────────────┤
│ 16..80  Section Directory (8 fixed slots × 8 bytes = 64 bytes)          │
│         Each slot is (offset: u32, len: u32); (0, 0) = absent.          │
│           [0] VALIDITY      Raw Arrow LSB-first bitmap (O(1) zero-copy) │
│           [1] SYMBOL_TABLE  Compact SymbolTable (U8 or U12)             │
│           [2] RADIX_META    Alphabet16/64 + optional SkeletonTemplate   │
│           [3] ANCHOR_TABLE  Flat zero-copy dictionary (offsets + bytes) │
│           [4] ROW_LENS      IndexedPackedU32 (decoded byte lengths)     │
│           [5] AUX_IDS       MiniBlockIds v2 / prefix_lens / row_anchors │
│           [6] EXCEPTIONS    RadixExceptions PFOR sidecar                │
│           [7] RESIDUALS     Per-group packed offsets + residual payload │
├─────────────────────────────────────────────────────────────────────────┤
│ 80..N   Disjoint, non-overlapping section payloads                      │
│         Optional trailing 4-byte LE CRC32C checksum (if has_checksum)   │
└─────────────────────────────────────────────────────────────────────────┘
```

#### Key wire simplifications over v1:
- **Validity (`[0] VALIDITY`)**: Only three states — absent (all valid), header flag `all_null = 1` (0 bytes), or raw Arrow LSB-first bitmap (`ceil(num_rows / 8)` bytes, 0.125 B/row). Drops v1's `Compact` validity bitmap (which required a `OnceLock<Vec<u8>>` to decode on `FrseBlockRef`).
- **No external seed hash**: `uses_external_seed` was already removed from v1; `[1] SYMBOL_TABLE` is always an inline compact `SymbolTable` when present.
- **Compact `SymbolTable` on wire**: A compact `U8` table (256 phrases, avg 3.5 B) is ~1.16 KiB vs 4.35 KiB padded (`+3.1 KiB/block` bloat just to save ~0.5 µs). Keep both `U8` and `U12` compact on the wire and unpack lazily on first `Symbol` decode/filter into a 4.25 KiB stack buffer (`U8`) or thread-local `SymbolScratch` (`U12`).

---

### 4.2 `IndexedPackedU32` (With `Constant` Fast Path) & Per-Group Packed Offsets

#### Fixing `row_lens` / `prefix_lens` / `tok_counts` without bloating fixed-length columns
In v1, `packed_u32` has no group directory, forcing an eager 256 KiB `Vec<u32>` unpack on open. Conversely, adding an unconditional 8 B/group directory would bloat fixed-length columns like `transactions.hash` (64K rows × 66 B) by **+2.02 MiB** (8,192 B/chunk vs 6 B/chunk).

`IndexedPackedU32` solves both with a **1-byte mode tag**:
- `mode = 0` (**`Constant(val: u32)`**, 5 bytes total): every element equals `val`; `value(r) = val`, `cumulative_sum(r) = r * val` in `O(1)` with **0 bytes of directory**.
- `mode = 1` (**`SingleGroup`**, `n <= 64`): 1 FoR group directly on wire, no directory (keeps tiny blocks compact).
- `mode = 2` (**`Indexed`**, `n > 64`): `G = ceil(n / 64)` directory entries of `(wire_byte_offset: u32, cumulative_sum: u32)` (8 B/group = 0.125 B/row) followed by the `G` FoR groups.
  - **Random access (`row(r)` / `byte_len(r)`):** `O(1)` lookup of group `g = r >> 6`, unpack only those 64 elements into a `[u32; 64]` stack array (~20 ns), add `cumulative_sum`.
  - **Streaming `filter()` / `decode()`:** Unpack 64 lengths at a time into `[u32; 65]` in L1 cache — zero `Vec<u32>` heap allocation.

#### Preserving `O(1)` random access & 4-quarter ILP for `Radix` and `Prefix + Raw`
`ROW_LENS.cumulative_sum` only equals the residual payload byte offset for `Direct + Raw`. For all other framed modes:
- **`Nibble16`, `Radix64`, and nullable/exception `SkeletonNibble16`**: packed byte length per row is `ceil(residual_len / 2)` or `ceil(residual_len * 6 / 8)` (and `0` for NULLs/PFOR exceptions), which is non-additive across rows. Therefore `[7] RESIDUALS` starts with a **`group_packed_offsets: [u32; G]`** table (`G × 4 B = 4 KiB` for 64K rows) giving the exact packed byte offset of row `g * 64`. Within a 64-row group, scanning at most 64 rows computes exact per-row offsets on the stack in `O(1)`.
- **`PrefixFrame + Raw`**: storing `prefix_lens` as `IndexedPackedU32` gives `raw_payload_offset(g * 64) = row_lens.cum(g) - prefix_lens.cum(g)` in `O(1)` for free.
- **`Symbol`**: `tok_counts` is stored as `IndexedPackedU32` at the start of `[7] RESIDUALS`, giving exact token and byte offsets per 64-row group in `O(1)`.

---

### 4.3 Zero-Copy `MiniBlockIds` v2

In v1, `MiniBlockIds` uses variable-length group tables and `RLE_GROUPS_FLAG` (`0x40`), requiring an `O(G)` scan to build `group_offsets: Vec<u32>` on open.

In **FRSE v2**, `[5] AUX_IDS` for `WholeDictionary` uses a **fixed-stride per-group directory** (dropping `RLE_GROUPS_FLAG` in v2):
- Header: `bit_width: u8`, `has_sparse: u8`, `reserved: u16`.
- Fixed group table (`G` entries):
  - `group_kind_or_const: [u32; G]` (dictionary ID for `Constant` / `Sparse` base, or `u32::MAX` for `Packed`).
  - `group_packed_offset: [u32; G]` (byte offset into `packed_data`, `O(1)` random access to any group!).
  - If `has_sparse != 0`: `group_sparse_mask: [u64; G]`.
- `packed_data: [u8]` (bit-packed IDs directly on wire).
- **Result:** `id_at(r)`, `unpack_group(g)`, `filter_id_eq`, and Parquet batched `decode().range()` are all `O(1)` directly on `&[u8]` with zero open scan and zero `Vec` allocations.

---

### 4.4 Eliminating `LazyAnchorTable`: Single `Flat` `AnchorView<'a>` & Cross-Chunk Sharing Boundary

To eliminate the 15–25 ms full-dictionary decompression tax **without** introducing dual paths (`AnchorTable` vs `LazyAnchorTable`, or `Flat` vs `FrontCoded16` vs `Symbol` encoder heuristics):

1. **One single `AnchorTable` wire layout in v2: `Flat` (`offsets` + `bytes`)**
   - `AnchorTable` is stored uncompressed as `offsets: [u32; n + 1]` (or `IndexedPackedU32`) followed by raw `bytes: [u8]`.
   - **`LazyAnchorTable` is deleted completely.** `AnchorView<'a>` directly borrows `&'a [u8]` from the wire buffer with **zero decompression ever**:
     - `eq` / `range` / `between`: `O(log D)` binary search directly on `&'a [u8]` (~0.001 ms).
     - `like` / `ilike` / `contains`: direct SIMD scan over `&'a [u8]`.
     - Bulk `decode().all()` / Parquet batched `decode().range()`: direct random-access gather with zero dictionary materialization or scratch buffers needed.
     - Vortex `WholeDictionary` export: zero-copy `wire_bytes.slice(flat_range)` into `CachedDictViews` (zero `ByteBuffer::copy_from`).
   - **Deferred future option (strictly benchmark-gated):** Front-coding (`FrontCoded16`, 16-entry uncompressed restart intervals) is *not* included in initial v2. Only consider adding it later if 4-suite measurements show a meaningful file-size regression from `Flat` on sorted URL/path-heavy columns (e.g., ClickBench `URL`).

2. **Cross-chunk dictionary sharing stays at the file-format layer, not inside FRSE:**
   - FRSE is a single-block string encoding, not a file format.
   - Container/file formats handle cross-chunk dictionary sharing *above* FRSE — e.g., Vortex's `DictStrategy` (`vortex-layout/src/layouts/dict/writer.rs`) already wraps `vortex.frse` for shared cross-chunk dictionary values + `fastlanes.bitpacked.v2` codes automatically (only disabled in `vortex-frse-forced` for testing).

### 4.5 Unified Substring Search (`NfaFilter` 16-Byte Prefilter for `> 16B` Needles)

FRSE's homomorphic Shift-And `NfaFilter` (`codecs/symbol/query.rs`) already improves on `vortex-fsst`'s compiled DFA in two key ways: it works identically on both `U8` (256 symbols, 2 KiB table) and `U12` (4,096 symbols, 32 KiB table — whereas a `needle_len × 4,096` DFA blows out L1 cache), and FRSE has zero escape bytes.

Its only gap in v1 was `NFA_PATTERN_LEN_MAX = 16`, which forced long needles (like Blockchain Q13's 40-byte USDC address) to fall back to `decode_trusted_prefix`:
- **`needle.len() <= 16`:** Run `NfaFilter` directly — returns the **exact** match bitmap in one compressed pass.
- **`needle.len() > 16`:** Run the **exact same `NfaFilter`** on a 16-byte window of the needle (e.g., `needle[..16]`) as a zero-false-negative compressed-domain prefilter, then decode and verify the full needle only on candidate rows where the 16-byte window hits.
- *(Optional future extension, orthogonal to v2):* A compact per-block n-gram Bloom filter (256–512 B, like ClickHouse's `ngrambf_v1`) behind a reserved `flags` bit could enable `O(1)` block-level `LIKE` skipping on unindexed columns at `<0.01 B/row`, without full trigram inverted-index overhead (Turbopuffer / ParadeDB).

---

### 4.6 Eliminating ALL Three SIMD Tail-Padding Copies (`+64B` / `+8B`) Safely

In v1, **three** buffers were copied solely to append SIMD over-read padding:
1. **Residual payloads (`+64B`)** in `ResidualData` / `RadixResidual`.
2. **`AnchorTable::data` (`+64B`)** — `copy_anchor_simd16/32/64` (`decode/whole_dictionary.rs:42-96`) unconditionally reads 16/32/64 bytes past `anchor_start`.
3. **`MiniBlockIds::packed_data` (`+8B`)** — `packed_u1_word` and `unpack_group_u8_const` (`mini_block.rs:320-322, 386`) unconditionally read 8 bytes past the group end.

**Zero-copy safe Rust fix for all three (zero `unsafe`, zero heap allocation):**
- **Residual payloads:** Run the fixed-width SIMD loop while `pos + 64 <= payload.len()`; copy the final `<= 64` bytes into `[0u8; 64]` on the stack for the last 1–2 rows.
- **`AnchorWire::Flat`:** In `copy_anchor_simd{16,32,64}`, fall back to `copy_anchor_exact` when `start + WIDTH > bytes.len()` (at most the last 1–2 anchors in the dictionary).
- **`MiniBlockIds`:** For any group where `group_start + group_bytes + 8 > packed_data.len()` (at most the final group), copy the remaining bytes into a `[0u8; 8]` stack buffer.

---

### 4.7 Public API & Explicit State Machine (`ValidatedLayout`)

#### No raw `[SectionSpan; 8]` on `FrsePage`
Keeping `[SectionSpan; 8]` on `FrsePage` would regress v1's compile-time invariants (overloading slot `[5]` for 3 unrelated types and allowing `WholeDictionary + RESIDUALS`). Instead, `open_*` parses the 80-byte wire header + directory in `O(1)` (~15 ns) into a **`Copy`, offset-only `ValidatedLayout` enum**:

```rust
#[derive(Clone, Copy)]
pub(crate) struct SectionSpan { offset: u32, len: u32 }

#[derive(Clone, Copy)]
pub(crate) enum ValidatedLayout {
    WholeDictionary {
        header: BlockHeader,
        validity: Option<SectionSpan>,
        anchors: SectionSpan,
        ids: SectionSpan,
    },
    Framed {
        header: BlockHeader,
        validity: Option<SectionSpan>,
        prefix: Option<PrefixLayout>,      // Stride8Prefix { anchors, prefix_lens } | PrefixDict { anchors, row_anchors }
        row_lens: SectionSpan,
        residuals: ResidualLayout,         // Empty | Raw | Symbol { symbol_table, payload } | Radix { meta, exceptions, payload }
    },
}
```

#### Two-Type Public API (`FrsePage<'a>` + `FrseBuf<B>`)

```rust
/// Zero-copy borrowed view over an FRSE v2 block (`&'a [u8]`).
/// Opens in O(1) (~15 ns) with ZERO heap allocations and ZERO memcpy.
#[derive(Clone, Copy)]
pub struct FrsePage<'a> {
    bytes: &'a [u8],
    layout: ValidatedLayout,
}

impl<'a> FrsePage<'a> {
    /// O(1) open for integrity-verified storage (Vortex ByteBuffer, checksummed Parquet/mmap).
    /// Enforces header invariants + disjoint non-overlapping sections >= 80.
    /// (Corrupt inner payloads passed to `open_trusted` may panic; never UB.)
    pub fn open_trusted(bytes: &'a [u8]) -> Result<Self, FrseError>;

    /// Checksummed open: O(wire_bytes) hardware CRC32C + O(1) layout validation.
    pub fn open_checksummed(bytes: &'a [u8]) -> Result<Self, FrseError>;

    /// Hardened untrusted open: zero-allocation O(wire_bytes) full canonical validation
    /// (section coverage, `header.total_raw_bytes == true_sum <= opts.decoded_bytes_max`,
    /// monotonic `IndexedPackedU32`, valid `FrontCoded16` LCPs/ordering, `Symbol` code bounds,
    /// `EXT_ALL_ASCII`) so all subsequent `FrsePage` operations are guaranteed panic-free.
    pub fn open_untrusted(bytes: &'a [u8], opts: &DecodeOptions) -> Result<Self, FrseError>;

    pub fn row_count(&self) -> u32;
    pub fn total_raw_bytes(&self) -> u32;          // O(1) from header
    pub fn is_ascii(&self) -> bool;                // O(1) from header
    pub fn filter(&self) -> PageFilter<'a>;        // eq, ne, lt..ge, in_set, like, ilike, contains
    pub fn decode(&self) -> PageDecoder<'a>;       // all, range, indices, mask, row
    pub fn rows(&self) -> PageRows<'a>;            // O(1) byte_len(i), is_valid(i), eq(i, v)
    pub fn prune(&self) -> PagePruner<'a>;         // Strictly O(1) non-materializing pruning
    pub fn compute_min_max(&self) -> Option<(Vec<u8>, Vec<u8>)>; // Explicit full-scan stats
    pub fn whole_dictionary(&self) -> Option<WholeDictView<'a>>;
}

/// Generic `'static + Send + Sync` owner backed by ANY refcounted or owned buffer:
/// `FrseBuf<Vec<u8>>` (encoder output), `FrseBuf<Arc<[u8]>>`, `FrseBuf<bytes::Bytes>` (Parquet),
/// `FrseBuf<vortex_buffer::ByteBuffer>` (Vortex).
pub struct FrseBuf<B: AsRef<[u8]> = Vec<u8>> {
    buf: B,
    layout: ValidatedLayout,
}

impl<B: AsRef<[u8]>> FrseBuf<B> {
    pub fn open_trusted(buf: B) -> Result<Self, FrseError>;
    pub fn open_checksummed(buf: B) -> Result<Self, FrseError>;
    pub fn open_untrusted(buf: B, opts: &DecodeOptions) -> Result<Self, FrseError>;

    #[inline(always)]
    pub fn as_page(&self) -> FrsePage<'_> {
        FrsePage { bytes: self.buf.as_ref(), layout: self.layout }
    }

    pub fn compressed_bytes(&self) -> usize { self.buf.as_ref().len() }
    pub fn into_inner(self) -> B { self.buf }
}
```

Internally, `open_trusted`, `open_checksummed`, and `open_untrusted` share one `ParsedHeader<'a, S>` typestate pipeline (`Trusted` / `ChecksumVerified` / `Untrusted`), guaranteeing all three construct the exact same `ValidatedLayout`.

---

### 4.8 Engine Integrations & Host-Side Caches

Because `FrsePage<'a>` is `Copy` (zero internal `OnceLock`s), host-specific caches live cleanly in the host adapter where they belong:

- **Vortex (`vortex-frse`):**
  - `FrseData` holds `page: FrseBuf<ByteBuffer>` + `dict_views: Arc<OnceLock<CachedDictViews>>` (for precomputed `BinaryView` descriptors over the zero-copy `Flat` dictionary bytes).
  - Deletes `block: Arc<OnceLock<Arc<FrseBlock>>>`, `FrsePruner`, `block_if_loaded`, `block_from_ref`, `block_ref`, `pruner`, and `block_unless_pruned` (~180 lines).
  - For `WholeDictionary`: `WholeDictView<'a>` exposes `flat_bytes_range() -> Range<usize>`, letting Vortex zero-copy slice `wire_bytes.slice(range)` into `CachedDictViews` with **zero `ByteBuffer::copy_from`**.
  - `VTable::with_buffers` re-opens `FrseBuf<ByteBuffer>` in `O(1)` and resets `dict_views`.
- **Parquet (`parquet-rs`):**
  - `FrseDecoder` holds `page: FrseBuf<bytes::Bytes>`. Because `AnchorTable` is `Flat` directly on wire, batched `get()` → `decode().range()` requires zero dictionary scratch or re-decompression across batches.
  - Calls `FrseBuf::open_trusted` when Parquet page CRC verification is enabled, or `FrseBuf::open_untrusted` otherwise (still eliminating all ~884 KiB of per-page heap allocations and `memcpy`s).
- **Apache Arrow (`frse-arrow`):**
  - Replaces sealed `FrseBlockArrowExt` with `FrsePageArrowExt` on `FrsePage<'_>` (forwarding on `FrseBuf<B>`), so `mmap` pages, Vortex `ByteBuffer`s, and Parquet `Bytes` decode straight to Arrow arrays without wrapping in `Vec<u8>`.

---

## 5. V1 Code Deleted by This Redesign

- `crates/frse/src/block/block_ref.rs` (**1,344 lines** — entire file).
- `crates/frse/src/block/mod.rs`: `LazyAnchorTable`, `DeferredAnchorWire`, `AnchorWireState`, `BlockData`, `AnchorTable`, `PrefixFrame`, `ResidualData`, `ZoneMapCache`, `compute_whole_dictionary_group_out_offsets` (**~1,000+ lines**).
- `crates/frse/src/block/wire.rs`: `CountingSink`, dual-pass serialization, and all eager `Vec<u32>`/`Vec<u16>`/`+64B` copy deserializers.
- `crates/frse/src/util/wire.rs`: `BorrowedPackedU32` and non-indexed `read_packed_u32_*`.
- `vortex/encodings/frse/src/array/mod.rs`: `OnceLock<Arc<FrseBlock>>` + `FrsePruner` scaffolding (**~180 lines**).

---

## 6. Projected Impact, Benchmark Gates & Rollout Roadmap

### Projected Performance (vs. current `vortex-frse-forced` & plain `vortex`)
- **ETH `from_address` `eq` (Blockchain Q5):** `35.3 ms` → **`~5–8 ms`** (beats plain Vortex's `20.7 ms` by **~3×**)
- **ETH `hash` `eq` (Blockchain Q4):** `38.4 ms` → **`~17–20 ms`** (beats plain Vortex's `27.9 ms` by **~1.5×**)
- **SearchBench `Body` `ilike` (Q27):** Already dropped `939 → 113 ms` with the Unicode-exact ASCII `ILIKE` fix (already faster than plain Vortex's `149 ms`); zero-copy + `FrontCoded16` pushes it under **`~70–85 ms`**.
- **ClickBench `URL` `like` (Q23):** `2,403 ms` → **`~1,200–1,400 ms`** (~3× faster than `vortex-frse` `OnPair`).
- **Parquet (`parquet-frse`):** Eliminates per-page `Vec` allocation + `memcpy` across all 4 suites.

### Benchmark-Gated Hot-Path Decisions
Before locking each hot-path change, measure across all 4 suites:
1. **Stack-tail SIMD guards** (`Residuals`, `Flat` `AnchorTable`, `MiniBlockIds`) — verify zero throughput regression on ETH `input` decode (8.4 GB/s) and `hash` `eq`.
2. **On-the-fly `IndexedPackedU32` 64-row FoR unpack** — gate on cold open, hot repeated queries, and random-access `take(indices)`.
3. **`Flat`-only `AnchorTable` file-size delta** — measure across all 4 suites; only add `FrontCoded16` if URL/path-heavy columns show a meaningful size regression.
4. **16-byte `NfaFilter` window prefilter** — measure speedup on Blockchain `Q13` (40-byte needle) and long-needle ClickBench/SearchBench queries.
5. **Parquet `open_untrusted` vs page-CRC-verified `open_trusted`** — measure exact validation cost on Parquet pages.

### 4-Phase Rollout
1. **Phase 1 — `FRS2` wire format + `ValidatedLayout` + `IndexedPackedU32` + `MiniBlockIds` v2 + per-group packed offsets + `Flat` `AnchorView<'a>` + stack-tail SIMD** (direct encode-to-wire `FrseBuf<Vec<u8>>`).
2. **Phase 2 — Unified `NfaFilter` 16-byte window prefilter for `> 16B` needles** (eliminates `decode_trusted_prefix` fallback on long needles like Blockchain Q13).
3. **Phase 3 — `FrsePage<'a>` + `FrseBuf<B>` + `FrsePageArrowExt` + Vortex & Parquet re-integration** (deletes `block_ref.rs`, `LazyAnchorTable`, `OnceLock<Arc<FrseBlock>>`, `FrsePruner`, and `BlockData`).
4. **Phase 4 — Full 4-suite benchmark & re-profile** (`tpch-sf10`, `clickbench`, `searchbench-100m`, `blockchain`) to verify all benchmark gates (including whether `Flat`-only dictionary size justifies ever adding `FrontCoded16`).
