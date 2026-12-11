# FRSE Canonical Wire Format Specification (`version = 1`)

This document specifies the canonical binary wire format for **`FRSE` (`version = 1`)** — a self-describing, 80-byte directory-indexed columnar string page supporting zero-copy `O(1)` open, strict `O(1)` random access, optional SQL `NULL` validity bitmaps, and optional CRC32C integrity checksums.

All multi-byte integers are **little-endian (LE)**. Every conforming decoder MUST reject non-canonical encodings, unknown flags/versions, overlapping or out-of-bounds section spans, invalid indices, and trailing bytes.

Page framing (length prefixes, page indices, row-group footers, and persisted page-level zone maps) is intentionally left to the host container or stream format (e.g., Parquet, Vortex, Lance, Iceberg, or an application-level framing header).

---

## 1. Primitive Encodings

### 1.1 64-Element Frame-of-Reference (FoR) Groups (`packed_group`)

Variable-length unsigned integer arrays share a unified 64-element FoR mini-block group (`group_len` in `1..=64`):

- `hdr: u8 = (min_code << 6) | tag`:
  - `tag = hdr & 0x3F`:
    - `0..=32`: **Dense FoR group** with bit width `bw = tag`.
    - `63` (`0x3F`): **Sparse FoR group** (emitted canonically iff strictly smaller than dense FoR).
    - All other values are invalid.
  - `min_code = hdr >> 6` (`0..=3`): LE byte width of group minimum `min`:
    - `0`: `min == 0` (`0` bytes)
    - `1`: `min: u8` (`1` byte, canonical `1..=255`)
    - `2`: `min: u16 LE` (`2` bytes, canonical `256..=65535`)
    - `3`: `min: u32 LE` (`4` bytes, canonical `>= 65536`)
- `min`: `0`, `1`, `2`, or `4` bytes (LE).
- **If dense (`tag <= 32`):**
  - `packed`: `ceil(group_len * bw / 8)` bytes of LSB-first bit-packed `(value - min)` deltas (`0` bytes when `bw == 0`).
- **If sparse (`tag == 63`):**
  - `k: u8`: count of lanes with `value > min` (`1 <= k < group_len`).
  - `bw: u8`: minimal bit width of non-zero `(value - min)` deltas (`1 <= bw <= 32`).
  - `indices: [u8; k]`: strictly ascending lane indices in `0..group_len`.
  - `packed`: `ceil(k * bw / 8)` bytes of LSB-first bit-packed non-zero `(value - min)` deltas.
- **Canonical rules:**
  1. `min` MUST use the minimal `min_code`.
  2. When `bw > 0`: at least one element in the group MUST have `delta == 0` (`min` is the true group minimum) and `max(delta) >= (1 << (bw - 1))` (`bw` is the exact minimal bit width).
  3. Unused high bits in the final byte of `packed` (when `(n_deltas * bw) % 8 != 0`) MUST be `0`.
  4. `min + max(delta)` MUST NOT overflow `u32::MAX`.
  5. For sparse groups (`tag == 63`): `1 <= k < group_len`, `indices` MUST be strictly ascending and `< group_len`, every unpacked delta MUST be `> 0`, and `2 + k + ceil(k * bw / 8) < ceil(group_len * bw / 8)`.

### 1.2 Directory-Indexed Packed Integer Arrays (`IndexedPackedU32`)

Used by `[4] ROW_LENS`, `[5] AUX_IDS` (`Stride8Prefix` `prefix_lens`), `SymbolFlat` anchor `tok_counts`, and `[7] RESIDUALS` (`Symbol` `tok_wire`) for strict `O(1)` random access to both individual values and prefix sums:

- **`count == 0`:** `0` bytes.
- **`count > 0`:** 1-byte mode tag:
  - **`mode = 0` (`Constant`):** `[0, val: u32 LE]` (`5` bytes total). Every element equals `val`, `offset_at(r) = r * val`, `total_sum = count * val` (must not overflow `u32`).
  - **`mode = 1` (`SingleGroup`, `1 <= count <= 64`):** `[1]` + 1 canonical FoR group (§1.1).
  - **`mode = 2` (`Indexed`, `count > 64`):** `[2]` + `G = ceil(count / 64)` directory entries of `(wire_byte_offset: u32 LE, cumulative_sum: u32 LE)` (`8 * G` bytes) + `G` consecutive canonical FoR groups (§1.1). Directory offsets and cumulative sums MUST match exact group byte positions and running sums without `u32` overflow.

### 1.3 Unindexed Packed Integer Arrays (`packed_u32`)

Used inside `RadixExceptions` (`row_ids` and `lens`):

- `count == 0`: `0` bytes.
- `1 <= count <= 64`: `1` canonical FoR group (§1.1).
- `count > 64`: `payload_len: u32 LE` (`4` bytes), followed by `ceil(count / 64)` consecutive canonical FoR groups occupying *exactly* `payload_len` bytes.

### 1.4 Validity Bitmap (`Arrow` LSB-First)

- Length: `ceil(num_rows / 8)` bytes.
- Bit `i` (row `i` is in byte `i >> 3`, bit `i & 7`): `1` = non-null (`VALID`), `0` = SQL `NULL`.
- **Canonical rules:**
  - `[0] VALIDITY` is present iff `FLAG_HAS_NULLS == 1 && FLAG_ALL_NULL == 0`.
  - Unused high bits in the final byte (`>= num_rows % 8` when `num_rows % 8 != 0`) MUST be `0`.
  - Every `NULL` row MUST have decoded byte length `0` and residual length `0`.

### 1.5 CRC32C Checksum (Castagnoli)

- Polynomial: `0x82F63B78` (bit-reflected Castagnoli CRC-32C, RFC 3720 / iSCSI / Parquet / RocksDB).
- Initial accumulator: `0xFFFFFFFF`; final XOR: `0xFFFFFFFF`.
- Computed over `bytes[0 .. body_len]` (everything before the trailing 4-byte checksum).
- Stored as trailing `u32 LE` (`4` bytes) iff `FLAG_HAS_CHECKSUM == 1`.

---

## 2. `FRSE` Page Format (`version = 1`)

### 2.1 Fixed 80-Byte Header + Section Directory

```text
0..16   Fixed Header (16 bytes, little-endian)
  0..4   magic: [u8; 4]         = "FRSE" (46 52 53 45)
  4..5   version: u8            = 1
  5..6   reserved: u8           = 0
  6..8   flags: u16 LE          (bit layout in §2.2)
  8..12  num_rows: u32 LE       total row count (including NULLs)
 12..16  total_raw_bytes: u32   total uncompressed valid bytes (O(1) lookup)

16..80  Section Directory (8 fixed slots × 8 bytes = 64 bytes)
        Each slot is (offset: u32 LE, len: u32 LE); (0, 0) = absent.
 16..24  [0] VALIDITY       Raw Arrow LSB-first bitmap
 24..32  [1] SYMBOL_TABLE   Compact SymbolTable (U8 or U12)
 32..40  [2] RADIX_META     Alphabet16/64 + optional SkeletonTemplate
 40..48  [3] ANCHOR_TABLE   AnchorView (Flat / FrontCoded16 / SymbolFlat / FrontCodedSymbol16)
 48..56  [4] ROW_LENS       IndexedPackedU32 decoded byte lengths
 56..64  [5] AUX_IDS        MiniBlockIds / Stride8 prefix_lens / PrefixDict row_anchors
 64..72  [6] EXCEPTIONS     RadixExceptions PFOR sidecar
 72..80  [7] RESIDUALS      Uniform Stage 2 residual payload

80..body_len       Disjoint, non-overlapping section payloads (any physical order)
body_len..+4       Optional trailing 4-byte LE CRC32C when FLAG_HAS_CHECKSUM == 1
```

Directory invariants:
- Absent slots MUST have `offset == 0 && len == 0`.
- Present slots MUST satisfy `offset >= 80`, `offset + len <= body_len` (no `u32` overflow), and be pairwise disjoint.
- Total serialized page size MUST NOT exceed `u32::MAX` (`4 GiB`).

### 2.2 `flags: u16` Bit Layout

| Bits | Mask | Field / Name | Description |
|---|---|---|---|
| `0..=1` | `0x0003` | `anchor_mode` | `0` = `WholeDictionary`, `1` = `Stride8Prefix`, `2` = `PrefixDictionary`, `3` = `Direct` |
| `2..=4` | `0x001C` | `residual_mode` | `0` = `Empty`, `1` = `SkeletonNibble16`, `2` = `Nibble16`, `3` = `Radix64`, `4` = `Symbol`, `5` = `Raw` (`6, 7` invalid) |
| `5` | `0x0020` | `FLAG_HAS_NULLS` | At least one row is `NULL` |
| `6` | `0x0040` | `FLAG_ALL_NULL` | Every row is `NULL` (`[0] VALIDITY` absent, `total_raw_bytes == 0`, `FLAG_ALL_ASCII == 1`) |
| `7` | `0x0080` | `FLAG_HAS_EXCEPTIONS` | `[6] EXCEPTIONS` present (valid ONLY for `SkeletonNibble16`, `Nibble16`, `Radix64`) |
| `8` | `0x0100` | `FLAG_ALL_ASCII` | Every valid byte is `<= 0x7F` (vacuously `1` for empty / all-`NULL` pages) |
| `9` | `0x0200` | `FLAG_HAS_CHECKSUM` | Trailing 4-byte LE CRC32C present |
| `10` | `0x0400` | `FLAG_ANCHOR_FRONT_CODED` | `FrontCoded16` restart groups in `[3] ANCHOR_TABLE` (`WholeDictionary` only) |
| `11` | `0x0800` | `FLAG_ANCHOR_SYMBOL` | Symbol-encoded `[3] ANCHOR_TABLE` (`WholeDictionary` or `Stride8Prefix` only) |
| `12..=15` | `0xF000` | *reserved* | MUST be `0` |

Additional header invariants:
- `FLAG_ALL_NULL == 1` requires `FLAG_HAS_NULLS == 1`, `num_rows > 0`, `total_raw_bytes == 0`, and `FLAG_ALL_ASCII == 1`.
- `num_rows == 0` requires `FLAG_HAS_NULLS == 0`, `FLAG_ALL_NULL == 0`, and `total_raw_bytes == 0`.
- `anchor_mode == WholeDictionary` requires `residual_mode == Empty`, `num_rows > 0`, and `FLAG_ALL_NULL == 0`.

### 2.3 Section Formats

#### `[1] SYMBOL_TABLE` (Inline `SymbolTable`)
- `n_syms: u16 LE` (`1..=256` for `U8`, `1..=4096` for `U12`)
- `width_tag: u8` (`0` = `SymbolWidth::U8`, `1` = `SymbolWidth::U12`)
- `max_len: u8` (`1..=16`; MUST equal `max(lens)`)
- `lens: [u8; n_syms]` (each in `1..=16`)
- `phrases: [u8; sum(lens)]` (concatenated raw phrase bytes)

When `Stride8Prefix` sets `FLAG_ANCHOR_SYMBOL` and `residual_mode == Symbol`, both `[3] ANCHOR_TABLE` and `[7] RESIDUALS` share the single `[1] SYMBOL_TABLE` section.

#### `[2] RADIX_META`
- **Canonical `Alphabet16` (`16` B) / `Alphabet64` (`64` B):** Let `digits` be the leading run of pairwise-distinct bytes; every entry at index `>= digits` MUST be `0x00`.
- `Nibble16`: `Alphabet16` (`16` B).
- `Radix64`: `Alphabet64` (`64` B).
- `SkeletonNibble16`: `Alphabet16` (`16` B) + `SkeletonTemplate` (`total_len: u8` in `1..=64`, `const_mask: u64 LE` with no bits `>= total_len` and `1 <= var_len = total_len - popcount(const_mask)`, `const_bytes: [u8; popcount(const_mask)]`).

#### `[3] ANCHOR_TABLE` (`AnchorView`, selected by `(FLAG_ANCHOR_FRONT_CODED, FLAG_ANCHOR_SYMBOL)`)
- **`Flat` (`00`):** `n_anchors: u32 LE`, `offsets: [u32 LE; n_anchors + 1]` (monotonic, `offsets[0] == 0`), `bytes: [u8; offsets[n_anchors]]`.
- **`FrontCoded16` (`01`, `WholeDictionary` only):** 16-entry restart groups: `n_anchors: u32 LE`, `group_offsets: [u32 LE; n_groups + 1]`, `payload: [u8]`. Each group begins with an uncompressed leader (`len: uvarint`, `bytes: [u8; len]`) followed by up to 15 deltas (`shared_prefix: uvarint`, `suffix_len: uvarint`, `suffix: [u8; suffix_len]`).
- **`SymbolFlat` (`10`):** `n_anchors: u32 LE`, `tok_counts_wire_len: u32 LE`, `tok_counts: IndexedPackedU32(n_anchors)`, `symbol_stream: [u8]`.
- **`FrontCodedSymbol16` (`11`, `WholeDictionary` only):** `n_anchors: u32 LE`, `total_materialized_bytes: u32 LE`, `quarter_fc_bytes: [u32 LE; 4]`, `group_token_offsets: [u32 LE; n_groups + 1]`, `symbol_stream: [u8]` (Symbol-encoded `FrontCoded16` groups).

For `WholeDictionary`, decoded anchors MUST be strictly ascending in unsigned byte lexicographic order (`anchor[0] < anchor[1] < ... < anchor[n - 1]`).

#### `[4] ROW_LENS` (`Framed` blocks with `num_rows > 0`)
- `IndexedPackedU32(num_rows)` storing each row's decoded byte length (`0` for `NULL` rows); `total_sum` MUST equal `total_raw_bytes`.

#### `[5] AUX_IDS`
- **`WholeDictionary` — `MiniBlockIds` (64-row groups, inline sparse mask):**
  - `bit_width: u8` (`0..=32`, minimal bit width for `n_anchors - 1`, `0` if `n_anchors <= 1`), followed by `reserved: [u8; 3]` (MUST be `[0, 0, 0]`).
  - `group_constant: [u32 LE; G]` where `G = ceil(num_rows / 64)`:
    - `0xFFFF_FFFF` (`PACKED_GROUP`): dense bit-packed group (`count` IDs at `packed_data[group_offsets[g]..]`, `ceil(count * bit_width / 8)` bytes).
    - Bit 31 set (`val != 0xFFFF_FFFF && (val & 0x8000_0000) != 0`): **`Sparse` group**. `base_id = val & 0x7FFF_FFFF` (`< n_anchors`). At `packed_data[group_offsets[g]..]` lies an **inline 8-byte `exc_mask: u64 LE`** followed immediately by `k = popcount(exc_mask)` bit-packed exception IDs (`ceil(k * bit_width / 8)` bytes, `1 <= k < count`, each `!= base_id`, gated locally by `8 + ceil(k * bit_width / 8) < ceil(count * bit_width / 8)`). *(Soundness: under `BLOCK_UNCOMPRESSED_BYTES_MAX = 4 GiB`, max distinct strings is `< 2^31`, so bit 31 of `base_id` is provably always `0` while `group_offsets[g]` retains its full 4 GiB unsigned range.)*
    - Bit 31 clear (`val < 0x8000_0000`): **`Constant` group** where every row in the group equals `val` (`< n_anchors`); `group_offsets[g]` is `0`.
  - `group_offsets: [u32 LE; G]`: byte offset into `packed_data` for each `Packed` or `Sparse` group (`0` for `Constant` groups).
  - `packed_data: [u8]`: concatenated `Packed` and `Sparse` (`[exc_mask: u64 LE][packed_exceptions]`) group payloads.
- **`Stride8Prefix`:** `prefix_lens: IndexedPackedU32(num_rows)` (each `<= u16::MAX` and `<= row_len`).
- **`PrefixDictionary`:** `row_anchors: [u8; num_rows]` (anchor `0` MUST be `""`, every ID `< n_anchors`, every `NULL` row MUST reference anchor `0`).

#### `[6] EXCEPTIONS` (`RadixExceptions`, present iff `FLAG_HAS_EXCEPTIONS == 1`)
- `count: u32 LE` (`1 <= count <= num_rows`)
- `row_ids: packed_u32(count)` — strictly increasing, `< num_rows`, never a `NULL` row
- `lens: packed_u32(count)` — exact raw residual byte length for each exception row
- `data: [u8; sum(lens)]`

#### `[7] RESIDUALS`
- **`Empty`:** section absent `(0, 0)`.
- **`Raw`:**
  - `Direct` / `Stride8Prefix`: concatenated raw residual bytes (group spans derived in `O(1)` from `[4] ROW_LENS` and `[5] AUX_IDS`).
  - `PrefixDictionary`: `group_offsets: [u32 LE; G]` (`4 * ceil(num_rows / 64)` bytes) + concatenated raw residual bytes.
- **`Symbol`:**
  - **`stream_len: u32 LE`** (`4` bytes)
  - **`sym_stream: [u8; stream_len]`** (continuous `U8` or packed `U12` stream; trailing odd `U12` high nibble MUST be `0`)
  - **`tok_wire: IndexedPackedU32(num_rows)`** (per-row token counts; `payload_byte_len(total_tokens)` MUST equal `stream_len`)
  *(Placing `[stream_len][sym_stream]` before `tok_wire` allows encoders to stream `sym_stream` directly into the wire buffer, patch `stream_len` in place, and append `tok_wire` with zero intermediate copy while preserving strict `O(1)` open.)*
- **`SkeletonNibble16` / `Nibble16` / `Radix64`:**
  - `group_offsets: [u32 LE; G]` (`4 * ceil(num_rows / 64)` bytes)
  - `packed_payload: [u8]` (4-bit LSB-first nibbles or 6-bit LSB-first packed digits per non-null non-exception row; trailing pad bits MUST be `0`; `NULL`, empty, and exception rows occupy `0` bytes)

---

## 3. Verification & Determinism

Canonical wire determinism, bit-flip CRC32C detection at every offset, `O(1)` zero-copy `FrsePage` fast paths, and hardened untrusted-input rejection are verified by `crates/frse/tests/integration/wire_golden.rs`, `crates/frse/tests/integration/wire_safety.rs`, and `crates/frse/src/block/wire_cost.rs::tests::golden_wire_cost_parity_across_all_modes_and_nullability`.
