# FRSE Canonical Wire Format Specification (`version = 1`)

This document specifies the canonical binary wire formats for **FRSE** (*Framed Residual String Encoding*):

1. **`FRSE` Block (`version = 1`)** — self-describing columnar string block supporting optional nullability, CRC32C integrity checksums, and external 128-bit seed dictionaries.
2. **`FSD1` Seed Dictionary** — portable serialized `SymbolTable` with a deterministic 128-bit SipHash-2-4-128 fingerprint.

All multi-byte integers are **little-endian (LE)**. Every conforming decoder MUST reject non-canonical encodings, unknown flags/versions, out-of-bounds indices, and trailing bytes.

Block framing (length prefixes, page indices, row-group footers, and persisted page-level zone maps) is intentionally left to the host container or stream format (e.g., Parquet, Vortex, Lance, Iceberg, or an application-level framing header).

---

## 1. Primitive Encodings

### 1.1 Packed Integer Arrays (`packed_u32` / `packed_u16`, 64-Element FOR Mini-Blocks)

All variable-length integer metadata arrays (`row_lens`, `tok_counts`, `prefix_lens`, `anchor_lens`, `lcp_lens`, and `RadixExceptions` row IDs / lengths) share one unified 64-element Frame-of-Reference (FOR) mini-block primitive:

- **`packed_u32(n)`** (and **`packed_u16(n)`** with maximum element value `0xFFFF`):
  - If `n == 0`: `0` bytes.
  - If `1 <= n <= 64`: `1` mini-block group directly on the wire.
  - If `n > 64`: `payload_len: u32 LE` (`4` bytes, MUST satisfy `payload_len >= ceil(n / 64)`), followed by `ceil(n / 64)` consecutive mini-block groups occupying *exactly* `payload_len` bytes (groups `0..G-1` have `64` elements; the final group has `n - (G - 1) * 64` elements in `1..=64`).
- **Mini-block group layout** (`group_len` in `1..=64`):
  - `hdr: u8 = (min_code << 6) | tag`:
    - `tag = hdr & 0x3F`:
      - `0..=32` (`0..=16` for `packed_u16`): **Dense FOR group** with bit width `bw = tag`.
      - `63` (`0x3F`): **Sparse FOR group** (emitted canonically iff strictly smaller than dense FOR).
      - All other values are invalid.
    - `min_code = hdr >> 6` (`0..=3`): LE byte width of group minimum `min`:
      - `0`: `min == 0` (`0` bytes)
      - `1`: `min: u8` (`1` byte, canonical `1..=255`)
      - `2`: `min: u16 LE` (`2` bytes, canonical `256..=65535`)
      - `3`: `min: u32 LE` (`4` bytes, canonical `>= 65536`; invalid for `packed_u16`)
  - `min`: `0`, `1`, `2`, or `4` bytes (LE).
  - **If dense (`tag <= 32`):**
    - `packed`: `ceil(group_len * bw / 8)` bytes of LSB-first bit-packed `(value - min)` deltas (`0` bytes when `bw == 0`).
  - **If sparse (`tag == 63`):**
    - `k: u8`: count of lanes with `value > min` (`1 <= k < group_len`).
    - `bw: u8`: minimal bit width of non-zero `(value - min)` deltas (`1 <= bw <= 32`, or `<= 16` for `packed_u16`).
    - `indices: [u8; k]`: strictly increasing lane indices in `0..group_len`.
    - `packed`: `ceil(k * bw / 8)` bytes of LSB-first bit-packed non-zero `(value - min)` deltas.
- **Canonical rules:**
  1. `min` MUST use the minimal `min_code`.
  2. When `bw > 0`: at least one element in the group MUST have `delta == 0` (`min` is the true group minimum) and `max(delta) >= (1 << (bw - 1))` (`bw` is the exact minimal bit width).
  3. Unused high bits in the final byte of `packed` (when `(n_deltas * bw) % 8 != 0`) MUST be `0`.
  4. `min + max(delta)` MUST NOT overflow `u32::MAX` (or `u16::MAX` for `packed_u16`).
  5. For sparse groups (`tag == 63`): `1 <= k < group_len`, `indices` MUST be strictly ascending and `< group_len`, every unpacked delta MUST be `> 0`, and `2 + k + ceil(k * bw / 8) < ceil(group_len * bw / 8)` (strictly smaller than dense FOR).
- **`packed_u32_lens(offsets)`**:
  - Encodes `n` per-element lengths `offsets[i + 1] - offsets[i]` as `packed_u32(n)`.
  - Sum of lengths MUST NOT overflow `u32`.

### 1.2 Validity Bitmap (`Arrow` LSB-First)

- Length: `ceil(num_rows / 8)` bytes.
- Bit `i` (row `i` is in byte `i >> 3`, bit `i & 7`): `1` = non-null (`VALID`), `0` = SQL `NULL`.
- **Canonical rules:**
  - `EXT_HAS_NULLS` MUST NOT be set when `num_rows == 0` or when `null_count == 0` (all rows valid).
  - Unused high bits in the final byte (bit positions `>= num_rows % 8` when `num_rows % 8 != 0`) MUST be `0`.
  - Every `NULL` row MUST have decoded byte length `0` and residual length `0`.

### 1.3 CRC32C Checksum (Castagnoli)

- Polynomial: `0x82F63B78` (bit-reflected Castagnoli CRC-32C, RFC 3720 / iSCSI / Parquet / RocksDB).
- Initial accumulator: `0xFFFFFFFF`; final XOR: `0xFFFFFFFF`.
- Computed over **all preceding bytes of the `FRSE` block** (`buf[0 .. buf.len() - 4]`, starting at `b"FRSE"`).
- Stored as trailing `u32 LE` (`4` bytes).

### 1.4 128-Bit Seed Fingerprint (`SipHash-2-4-128`)

- Standard Aumasson & Bernstein SipHash-2-4-128 (`v1 ^= 0xee` at initialization; first 64-bit word `h0` finalized with `v2 ^= 0xee` + 4 rounds; second 64-bit word `h1` finalized with `v1 ^= 0xdd` + 4 rounds; `fingerprint = u128::from(h0) | (u128::from(h1) << 64)`).
- Fixed FRSE domain keys:
  - `k0 = 0x4652_5345_5359_4D31` (ASCII `"FRSESYM1"`)
  - `k1 = 0x5345_4544_4449_4354` (ASCII `"SEEDDICT"`)
- Computed over the canonical `SymbolTable` wire bytes (§3.1, excluding the `FSD1` magic).
- Stored in `FRSE` blocks as `u128 LE` (`16` bytes).

---

## 2. `FRSE` Block Format (`version = 1`)

### 2.1 Fixed 11-Byte Header

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 4 | `magic` | ASCII `b"FRSE"` (`46 52 53 45`) |
| `4` | 1 | `version` | Format version: MUST be `1` (`0x01`) |
| `5` | 1 | `flags` | Bit-packed codec flags (see §2.2) |
| `6` | 1 | `ext_flags` | Extension flags (see §2.3) |
| `7` | 4 | `num_rows` | `u32 LE` row count (including `NULL`s) |

### 2.2 `flags` Byte Layout

| Bits | Mask | Field | Values |
|---|---|---|---|
| `0..2` | `0x03` | `anchor_mode` | `0` = `WholeDictionary`, `1` = `Stride8Prefix`, `2` = `PrefixDictionary`, `3` = `Direct` |
| `2` | `0x04` | `anchor_compressed` | `1` if `AnchorTable` bytes are `Symbol`-compressed (MUST be `0` for `Direct`) |
| `3` | `0x08` | `uses_external_seed` | `1` if block references an external 128-bit `SeedDictionary` |
| `4..7` | `0x70` | `residual_mode` | `0` = `Empty`, `1` = `SkeletonNibble16`, `2` = `Nibble16`, `3` = `Radix64`, `4` = `Symbol`, `5` = `Raw` (`6, 7` invalid) |
| `7` | `0x80` | `has_exceptions` | `1` if `RadixExceptions` PFOR sidecar is present (valid ONLY for `SkeletonNibble16`, `Nibble16`, `Radix64`) |

Additional header invariants:
- If `anchor_mode == WholeDictionary`: `residual_mode` MUST be `Empty`, and `has_exceptions` MUST be `0`.
- If `uses_external_seed == 1`: at least one of `anchor_compressed == 1` or `residual_mode == Symbol` MUST hold.

### 2.3 `ext_flags` Byte Layout

| Bit | Mask | Name | Description |
|---|---|---|---|
| `0` | `0x01` | `EXT_HAS_NULLS` | Validity bitmap follows header (`ceil(num_rows / 8)` bytes) |
| `1` | `0x02` | `EXT_HAS_CHECKSUM` | Trailing 4-byte LE CRC32C checksum at end of block |
| `2` | `0x04` | `EXT_ANCHOR_FRONT_CODED` | `WholeDictionary` `AnchorTable` wire payload is front-coded (§2.5); MUST be `0` for all other `AnchorMode`s |
| `3` | `0x08` | `EXT_ALL_ASCII` | Every valid (non-null) row consists solely of ASCII bytes (`<= 0x7F`); vacuously `1` for empty and all-`NULL` blocks |
| `4..8` | `0xF0` | *reserved* | MUST be `0`; any non-zero bit rejects with `InvalidHeader` |

> **Design note — Zone Maps & Self-Contained mmap Pages Tradeoff:**
> `FRSE` v1 intentionally omits serialized `(min, max)` zone-map strings from the wire block header.
> Columnar container formats (Parquet, Vortex, Iceberg, Lance) persist page-level statistics in their
> external footer/index so query engines can skip pages *before* reading or fetching them from disk or
> object storage; embedding raw variable-length `(min, max)` strings inside every block would duplicate
> footer metadata, bloat blocks containing long strings, and force untrusted `from_bytes` to scan every
> row to defend against forged bounds.
>
> The tradeoff is that standalone, self-contained `mmap`'d `FRSE` pages without an external footer
> cannot perform `O(1)` zero-decode `(min, max)` range pruning (though clean `Direct` radix blocks still
> perform `O(1)` zero-copy alphabet and skeleton pruning via `FrseBlockRef`). If standalone self-contained
> `mmap` page pruning is required in the future, a reserved `ext_flags` bit (e.g. bit `3`, `0x08`) can be allocated
> for an opt-in (possibly prefix-truncated) wire zone-map section without breaking existing v1 blocks.

> **Design note — Single-Block Capacity Limits (`BLOCK_ROWS_MAX` / `BLOCK_UNCOMPRESSED_BYTES_MAX` = `u32::MAX`):**
> Each `FRSE` v1 block caps `num_rows` and total valid uncompressed bytes at `u32::MAX` (~4 GiB),
> keeping in-memory row/residual offsets at 4 B/row (`Vec<u32>`) instead of doubling metadata to
> `u64` while remaining a strict superset of mainstream columnar page formats (Parquet/Arrow
> `StringArray`/ORC ≤ 2 GiB; Vortex/Lance/DuckDB/ClickHouse use `u32` offsets over 64 KiB–16 MiB
> pages). Multi-gigabyte columns should be partitioned across multiple blocks by the host container
> for multi-core parallelism and fine-grained zone-map pruning.

### 2.4 Block Body Sections (In Exact Wire Order)

1. **Optional Validity Bitmap** *(present iff `EXT_HAS_NULLS`)*:
   - `ceil(num_rows / 8)` bytes (§1.2).
2. **Symbol Dictionary Section** *(present iff `uses_external_seed || anchor_compressed || residual_mode == Symbol`)*:
   - If `uses_external_seed == 1`: `expected_fingerprint: u128 LE` (`16` bytes).
   - Else: inline `SymbolTable` (§3.1; MUST have `n_syms >= 1`).
3. **Residual Metadata** *(only when `anchor_mode != WholeDictionary`)*:
   - **Canonical `Alphabet16` (`16` bytes) / `Alphabet64` (`64` bytes) rule:** Let `digits` be the length of the leading run of pairwise-distinct bytes in `alpha`. Every entry at index `>= digits` MUST be `0x00` (so no duplicate non-zero byte or trailing garbage byte may appear past `digits`).
   - `SkeletonNibble16`: `Alphabet16` (`16` bytes) + `SkeletonTemplate` (`total_len: u8` in `1..=64`, `const_mask: u64 LE` with no bits `>= total_len` and `popcount(const_mask) < total_len` so `var_len = total_len - popcount(const_mask) >= 1`, `const_bytes: [u8; popcount(const_mask)]`).
   - `Nibble16`: `Alphabet16` (`16` bytes).
   - `Radix64`: `Alphabet64` (`64` bytes).
   - `Empty`, `Symbol`, `Raw`: `0` bytes.
4. **Anchor Table & Payload**:
   - **If `anchor_mode == WholeDictionary`:**
     - `AnchorTable` (§2.5).
     - `MiniBlockIds` (§2.6).
   - **Else (`Stride8Prefix`, `PrefixDictionary`, `Direct`):**
     - If `Stride8Prefix` or `PrefixDictionary`: `AnchorTable` (§2.5).
     - `row_lens`: `packed_u32_lens(row_out_offsets)` (`num_rows` lengths).
     - If `Stride8Prefix`: `prefix_lens`: `packed_u16(num_rows)`.
     - If `PrefixDictionary`: `row_anchors`: `[u8; num_rows]` (anchor `0` MUST be `""`, every ID `< n_anchors`, every `NULL` row MUST reference anchor `0`).
     - **Residual Payload:**
       - `Empty`: `0` bytes.
       - `Symbol`: `tok_counts: packed_u32_lens(offsets)`, `raw_len: u32 LE`, `payload: [u8; raw_len]` (continuous `U8` or packed `U12` stream; trailing odd `U12` high nibble MUST be `0`).
       - `SkeletonNibble16`: optional `RadixExceptions` (§2.7) if `has_exceptions == 1`, then `raw_len: u32 LE`, `payload: [u8; raw_len]` (4-bit LSB-first nibbles per row; trailing odd nibble MUST be `0`; `NULL` and exception rows occupy `0` bytes).
       - `Nibble16`: optional `RadixExceptions` (§2.7), `raw_len: u32 LE`, `payload: [u8; raw_len]`.
       - `Radix64`: optional `RadixExceptions` (§2.7), `raw_len: u32 LE`, `payload: [u8; raw_len]` (6-bit LSB-first packed digits per row; trailing pad bits MUST be `0`).
       - `Raw`: `raw_len: u32 LE`, `payload: [u8; raw_len]`.
5. **Optional Trailing Checksum** *(present iff `EXT_HAS_CHECKSUM`)*:
   - `crc32c: u32 LE` (§1.3).

### 2.5 `AnchorTable`

- `n_anchors: u32 LE`
- `anchor_lens: packed_u32(n_anchors)` (full uncompressed byte length of every anchor)
- **Optional `lcp_lens`** *(present iff `EXT_ANCHOR_FRONT_CODED == 1`; valid ONLY for `WholeDictionary` with `n_anchors >= 2`)*:
  - `lcp_lens: packed_u32(n_anchors - 1)` where `lcp_lens[i - 1]` is the exact longest common prefix length shared by `anchor[i - 1]` and `anchor[i]`.
  - Canonical invariants: `lcp_lens[i - 1] <= min(anchor_lens[i - 1], anchor_lens[i])`, `suffix_len = anchor_lens[i] - lcp_lens[i - 1] >= 1`, and whenever `lcp_lens[i - 1] < anchor_lens[i - 1]`, `anchor[i - 1][lcp] < suffix[0]` (proving both strict lexicographic sorting and exact LCP in `O(1)` per anchor).
- `wire_len: u32 LE`
- `wire_bytes: [u8; wire_len]`:
  - When `EXT_ANCHOR_FRONT_CODED == 0`: raw concatenation of full anchors if `anchor_compressed == 0`, else `Symbol`-encoded stream decoding to `sum(anchor_lens)` bytes.
  - When `EXT_ANCHOR_FRONT_CODED == 1`: raw concatenation of `anchor[0] || suffix[1] || ... || suffix[n - 1]` if `anchor_compressed == 0`, else `Symbol`-encoded stream decoding to `anchor_lens[0] + sum_{i=1..n}(anchor_lens[i] - lcp_lens[i - 1])` bytes.
- For `WholeDictionary`, anchor byte slices MUST be strictly sorted in unsigned byte lexicographic order (`anchor[0] < anchor[1] < ... < anchor[n - 1]`), which guarantees uniqueness.

### 2.6 `MiniBlockIds` (64-Row Groups)

`MiniBlockIds` stores `num_rows` dictionary IDs (`0 <= id < n_anchors`) partitioned into `n_groups = ceil(num_rows / 64)` groups of up to `64` rows each. Bit 7 (`0x80`, `SPARSE_MODE_FLAG`) of the leading `width_byte` selects between the compact 2-kind layout (`0`, zero sparse groups) and the extended 3-kind layout (`1`, supporting sparse `base_id + exc_mask` groups):

| Field | Type | Description |
|---|---|---|
| `width_byte` | `u8` | `bit_width = width_byte & 0x7F` (`0..=32`) MUST equal minimal bit width for `n_anchors - 1` (`0` if `n_anchors <= 1`). `has_sparse = (width_byte & 0x80) != 0` (invalid when `bit_width == 0`). |
| `n_groups` | `u32 LE` | MUST equal `ceil(num_rows / 64)`. |
| `group_kinds` | `[u8; ceil(n_groups / 8)]` *(if `!has_sparse`)* or `[u8; ceil(n_groups / 4)]` *(if `has_sparse`)* | When `!has_sparse`: 1 bit/group LSB-first (`0` = `Packed`, `1` = `Constant`). When `has_sparse`: 2 bits/group LSB-first (`0` = `Packed`, `1` = `Constant`, `2` = `Sparse`, `3` = invalid). Unused trailing high bits in the final byte MUST be `0`. If `bit_width == 0`, every group MUST be `Constant`. |
| `const_ids` | `[u8; n_const * id_bytes]` | One little-endian ID of `id_bytes = max(ceil(bit_width / 8), 1)` bytes per `Constant` group (ascending group order); every ID MUST be `< n_anchors` (and `!= u32::MAX`). |
| `sparse_meta` *(present iff `has_sparse`)* | `[SparseMeta; n_sparse]` | One `(base_id: [u8; id_bytes], exc_mask: u64 LE)` descriptor per `Sparse` group (ascending group order). `base_id < n_anchors` (`!= u32::MAX`); bits `>= count` in `exc_mask` MUST be `0`; `k = popcount(exc_mask)` MUST satisfy `1 <= k < count` and `id_bytes + 8 + ceil(k * bit_width / 8) < ceil(count * bit_width / 8)`. |
| `packed_wire_len` | `u32 LE` | Exact total byte length of all `Packed` groups (`count` IDs each) and `Sparse` exception payloads (`k` IDs each) concatenated. |
| `packed_data` | `[u8; packed_wire_len]` | Concatenation of each `Packed` (`n = count`) and `Sparse` (`n = k`, ascending set-lane order) payload in ascending group order. Each payload occupies `n` bytes when `bit_width == 8`, or `ceil(n * bit_width / 8)` LSB-first bit-packed bytes otherwise. Unused trailing high padding bits (`(n * bit_width) % 8 != 0`) MUST be `0`. Every unpacked ID MUST be `< n_anchors`, and every `Sparse` exception ID MUST be `!= base_id`. |

- **Canonical `has_sparse` rule:** `SPARSE_MODE_FLAG` (`0x80`) MUST be set iff `n_sparse >= 1` AND the sum of per-group byte savings `ceil(count * bit_width / 8) - (id_bytes + 8 + ceil(k * bit_width / 8))` over all `Sparse` groups strictly exceeds the extra kind-table overhead `ceil(n_groups / 4) - ceil(n_groups / 8)`.

### 2.7 `RadixExceptions` (PFOR Sparse Sidecar)

- `count: u32 LE` (`1 <= count <= num_rows`).
- `row_ids: packed_u32(count)` — strictly increasing, every `row_id < num_rows`, never a `NULL` row.
- `lens: packed_u32(count)` — exact raw residual byte length for each exception row.
- `data: [u8; sum(lens)]`.

---

## 3. `SymbolTable` & `FSD1` Seed Dictionary Format

### 3.1 Inline `SymbolTable`

- First field is `n_syms: u16 LE` (`0..=4096`).
- **If `n_syms == 0`:** encoding terminates immediately (`2` bytes total; valid only in standalone `FSD1` seed files — inline block dictionaries required by header flags MUST have `n_syms >= 1`).
- **If `n_syms > 0`:**

| Field | Type | Description |
|---|---|---|
| `n_syms` | `u16 LE` | Symbol count (`1..=256` for `U8`, `1..=4096` for `U12`) |
| `width_tag` | `u8` | `0` = `SymbolWidth::U8`, `1` = `SymbolWidth::U12` |
| `max_len` | `u8` | Maximum phrase length (`1..=16`; MUST equal `max(lens)`) |
| `lens` | `[u8; n_syms]` | Each length MUST be in `1..=16` |
| `phrases` | `[u8; sum(lens)]` | Concatenated raw phrase bytes |

### 3.2 `FSD1` Standalone Seed File

- `magic`: `b"FSD1"` (`46 53 44 31`)
- Followed immediately by an inline `SymbolTable` (§3.1).
- Fingerprint = `siphash24_128(&fsd1_bytes[4..])` (§1.4).

---

## 4. Cross-Language Golden Binary Test Vectors

All vectors below are verified byte-for-byte by `tests/integration/wire_golden.rs::golden_binary_wire_vectors_match_spec`.

### Vector 1 — Empty `FRSE` Block (`11` bytes)

- Input: `[]` (`0` rows), default `CodecConfig`.
- Hex:
  ```text
  46525345 01 03 08 00000000
  ```
- Breakdown: `FRSE` | `v1` | `flags=0x03 (Direct, Empty)` | `ext=0x08 (ALL_ASCII)` | `num_rows=0` (`row_lens` = `0` bytes).

### Vector 2 — `Direct + Raw` with `NULL`s & CRC32C (`28` bytes)

- Input: `["hi", NULL, "bye"]` (`validity = [0b101]`), `checksum = true`.
- Hex:
  ```text
  46525345 01 53 0b 03000000
  01 05
  02 32
  05000000 6869627965
  622965c4
  ```
- Breakdown:
  - Header: `FRSE` | `v1` | `flags=0x53 (Direct, Raw)` | `ext=0x0b (HAS_NULLS|HAS_CHECKSUM|ALL_ASCII)` | `num_rows=3`.
  - Validity: `01` (`VALIDITY_TAG_RAW`) + `05` (`0b0000_0101`: rows 0 and 2 valid, row 1 `NULL`).
  - `row_lens`: `packed_u32([2, 0, 3])` -> `hdr=0x02 (min_code=0, bw=2)`, `packed=0x32`.
  - Payload: `len=5`, `"hibye"`.
  - Trailing CRC32C: `0xC4652962` (`622965c4` LE).

### Vector 3 — `WholeDictionary` Single Packed Group (`43` bytes)

- Input: 16 alternating rows `["alpha", "beta", "alpha", "beta", ...]`.
- Hex:
  ```text
  46525345 01 00 08 10000000
  02000000 410401 09000000 616c70686162657461
  01 01000000 00 02000000 aaaa
  ```
- Breakdown: `FRSE` | `v1` | `flags=0x00 (WholeDictionary, Empty)` | `ext=0x08 (ALL_ASCII)` | `num_rows=16` | `n_anc=2`, `packed_u32([5, 4])` (`hdr=0x41, min=4, deltas=[1, 0]=0x01`), `"alphabeta"` | `MiniBlockIds`: `bit_width=1`, `n_groups=1`, `is_const_bitmap=0x00` (group 0 packed), `const_ids=[]`, `packed_wire_len=2`, `packed_data=aaaa`.

### Vector 4 — `Direct + SkeletonNibble16` (`125` bytes)

- Input: 10 rows `0123-abcd-0123-abcd`, `4567-ef01-4567-ef01`, ..., `8899-aabb-ccdd-eeff`.
- Hex:
  ```text
  46525345 01 13 08 0a000000
  30313233343536373839616263646566
  13 1042000000000000 2d2d2d
  40 13
  50000000
  1032badc1032badc 5476fe105476fe10 98ba325498ba3254 dcfe7698dcfe7698
  0123abcd0123abcd 4567ef014567ef01 89ab234589ab2345 cdef6789cdef6789
  0011223344556677 8899aabbccddeeff
  ```
- Breakdown: `FRSE` | `v1` | `flags=0x13 (Direct, SkeletonNibble16)` | `ext=0x08 (ALL_ASCII)` | `num_rows=10` | `Alphabet16="0123456789abcdef"` | `total_len=19`, `const_mask=0x4210`, `const_bytes="---"` | `row_lens=packed_u32([19; 10])` (`hdr=0x40, min=19, bw=0`) | `payload_len=80` + packed LSB-first nibbles.

### Vector 5 — `FSD1` Seed Dictionary & 128-Bit Fingerprint (`30` bytes)

- Input: `SeedDictionary::train(&["alpha_beta_gamma", "alpha_beta_delta", "alpha_beta_gamma"], &CodecConfig::default().with_symbols_max(256)?.with_train_rounds(2)?)`.
- Hex:
  ```text
  46534431 0b00 00 01 0101010101010101010101 615f656c6d746268706764
  ```
- `fingerprint()` (`u128`): `0xb34b3851_dc2e86bf_cafb049f_3f24ef7c`.

### Vector 6 — `WholeDictionary` Multi-Group (`Constant` + Partial `Packed`, `43` bytes)

- Input: `70` rows — rows `0..64` all `"alpha"`, rows `64..70` alternating `["alpha", "beta", "alpha", "beta", "alpha", "beta"]`.
- Hex:
  ```text
  46525345 01 00 08 46000000
  02000000 410401 09000000 616c70686162657461
  01 02000000 01 00 01000000 2a
  ```
- Breakdown: `FRSE` | `v1` | `flags=0x00 (WholeDictionary, Empty)` | `ext=0x08 (ALL_ASCII)` | `num_rows=70 (0x46)` | `AnchorTable`: `n_anc=2`, `lens=[5, 4]`, `"alphabeta"` | `MiniBlockIds`: `bit_width=1`, `n_groups=2`, `is_const_bitmap=0x01` (group 0 constant, group 1 packed), `const_ids=[0x00]` (1 byte since `id_bytes=1`), `packed_wire_len=1`, `packed_data=[0x2a]` (`0b0010_1010`, top 2 pad bits `0`).
