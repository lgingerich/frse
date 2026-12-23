# FRSE Canonical Wire Format Specification (`version = 1`)

This document specifies the canonical binary wire format for **`FRSE` (`version = 1`)** — a self-describing, compact `16 + 4*k`-byte directory-indexed columnar string page supporting zero-copy `O(1)` open, `O(1)` / bounded-group random access, optional SQL `NULL` validity bitmaps, and optional CRC32C integrity checksums.

All multi-byte integers are **little-endian (LE)**. Every conforming decoder MUST reject non-canonical encodings, unknown flags/versions, overlapping or out-of-bounds section spans, invalid indices, excessive nesting depth (`> 1`), and trailing bytes.

Page framing (length prefixes, page indices, row-group footers, and persisted page-level zone maps) is intentionally left to the host container or stream format (e.g., Parquet, Vortex, Lance, Iceberg, or an application-level framing header).

---

## 1. Primitive Encodings

### 1.1 64-Element Frame-of-Reference (FoR) Groups (`packed_group`)

Variable-length unsigned integer arrays share a unified 64-element FoR mini-block group (`group_len` in `1..=64`):

- `hdr: u8 = (min_code << 6) | tag`:
  - `tag = hdr & 0x3F`:
    - `0..=32`: **Dense FoR group** with bit width `bw = tag`.
    - `62` (`0x3E`): **Constant-group run** (`CONSTANT_RUN_BIT_WIDTH_TAG`, valid ONLY in multi-group `packed_u32` §1.3; forbidden in `IndexedPackedU32` §1.2 and single-group `packed_u32`). Collapses `run_groups >= 2` consecutive constant (`bw == 0`) groups sharing the same `min`.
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
- **If constant-group run (`tag == 62`, multi-group `packed_u32` only):**
  - `run_minus_2: leb128_u32` (`1..=5` bytes, canonical unsigned LEB128 encoding `run_groups - 2`, where `2 <= run_groups <= remaining_groups`).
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
  5. Let `k` be the count of lanes with `delta > 0`. Sparse (`tag == 63`) is canonical iff `bw > 0`, `1 <= k < group_len`, `indices` are strictly ascending and `< group_len`, every unpacked delta is `> 0`, and `2 + k + ceil(k * bw / 8) < ceil(group_len * bw / 8)`. Dense (`tag` in `1..=32`) MUST NOT satisfy `2 + k + ceil(k * bw / 8) < ceil(group_len * bw / 8)`.
  6. Constant-group run (`tag == 62`) is valid ONLY in multi-group `packed_u32` (§1.3), MUST use canonical minimal unsigned LEB128 (no overlong bytes), MUST satisfy `2 <= run_groups <= remaining_groups`, and MUST be strictly smaller than `run_groups` separate constant groups: `(1 + min_bytes) + leb128_len(run_groups - 2) < run_groups * (1 + min_bytes)`.

### 1.2 Directory-Indexed Packed Integer Arrays (`IndexedPackedU32`)

Used by `[4] ROW_LENS`, `[5] AUX` (`Delta16` `prefix_lens`), and `[7] RESIDUALS` (`RowLz` `comp_lens`; `Symbol` `tok_wire` uses `SymbolTokIndexView`, §2.4) for strict `O(1)` random access to both individual values and prefix sums:

- **`count == 0`:** `0` bytes.
- **`count > 0`:** 1-byte mode tag:
  - **`mode = 0` (`Constant`):** `[0, val: u32 LE]` (`5` bytes total). Every element equals `val`, `offset_at(r) = r * val`, `total_sum = count * val` (must not overflow `u32`).
  - **`mode = 1` (`SingleGroup`, `1 <= count <= 64`):** `[1]` + 1 canonical FoR group (§1.1, `tag != 62`). MUST contain at least two distinct values (constant arrays MUST use `mode = 0`).
  - **`mode = 2` (`Indexed`, `count > 64`):** `[2]` + `G = ceil(count / 64)` directory entries of `(wire_byte_offset: u32 LE, cumulative_sum: u32 LE)` (`8 * G` bytes) + `G` consecutive canonical FoR groups (§1.1, `tag != 62`). Directory offsets and cumulative sums MUST match exact group byte positions and running sums without `u32` overflow. MUST contain at least two distinct values across the array (constant arrays MUST use `mode = 0`).

### 1.3 Unindexed Packed Integer Arrays (`packed_u32`)

Used inside `RadixExceptions` (`row_ids` and `lens`):

- `count == 0`: `0` bytes.
- `1 <= count <= 64`: `1` canonical FoR group (§1.1, `tag != 62`).
- `count > 64`: `payload_len: u32 LE` (`4` bytes), followed by consecutive canonical FoR groups (§1.1) and constant-group runs (`tag == 62`, collapsing `>= 2` consecutive constant groups sharing the same `min` into `[(min_code << 6) | 62][min: 0/1/2/4 B][leb128_u32(run_groups - 2)]` iff strictly smaller than separate constant groups) covering `ceil(count / 64)` total groups and occupying *exactly* `payload_len` bytes.

### 1.4 64-Row Mini-Block IDs (`MiniBlockIds`)

Used by `WholeDictionary` (`[2] DICT_IDS`) for `O(1)` row-to-entry ID lookup with inline sparse masks and intra-group run-length encoding:

- Header (`4` bytes): `[bit_width: u8, flags: u8, reserved: [u8; 2]]`:
  - `bit_width`: `0..=32`, minimal bit width for `cardinality - 1` (`0` iff `cardinality <= 1`).
  - `flags` (`reserved` MUST be `[0, 0]`):
    - When `bit_width == 0`: `flags` MUST be `0`, and no directory or payload follows (`4` bytes total; every row equals ID `0`).
    - When `bit_width > 0`:
      - Bit `0` (`0x01`, `ALL_CONST`): set canonically iff `packed_data` is empty (every group is `Constant`), omitting `group_offsets`.
      - Bit `1` (`0x02`, `CONST_U16`): set canonically iff `cardinality <= 0x7FFE` (`32_766`), storing `group_constant` as `[u16 LE; G]` instead of `[u32 LE; G]`.
      - Bit `2` (`0x04`, `OFFSET_U16`): set canonically iff `!ALL_CONST && packed_data.len() <= u16::MAX`, storing `group_offsets` as `[u16 LE; G]` instead of `[u32 LE; G]`.
      - Bits `3..=7`: MUST be `0`.
- `group_constant` (`G = ceil(num_rows / 64)` entries, `u16` when `CONST_U16` else `u32`):
  - `MAX` (`0xFFFF` / `0xFFFF_FFFF`): **`Packed`** group (`count` bit-packed IDs at `packed_data[group_offsets[g]..]`).
  - `MAX - 1` (`0xFFFE` / `0xFFFF_FFFE`): **`Rle`** group at `packed_data[group_offsets[g]..]`: `[num_runs: u8]` (`2 <= num_runs < count`), `[run_lens_minus_1: u8; num_runs]` (summing to `count`), `[packed_run_ids: ceil(num_runs * bit_width / 8)]` (adjacent run IDs strictly distinct; emitted canonically iff strictly smaller than both `Packed` and `Sparse`).
  - Top bit set (`< MAX - 1`): **`Sparse`** group (`base_id = val & !TOP_BIT`, `< cardinality`). At `packed_data[group_offsets[g]..]` lies an inline 8-byte `exc_mask: u64 LE` followed by `k = popcount(exc_mask)` bit-packed exception IDs (`1 <= k < count`, each `!= base_id`, canonical iff strictly smaller than `Packed` and no larger than `Rle`).
  - Top bit clear: **`Constant`** group where every row equals `val` (`< cardinality`); `group_offsets[g]` MUST be `0` when present.
- `group_offsets` (omitted when `ALL_CONST`, else `G` entries of `u16` when `OFFSET_U16` else `u32`): byte offset into `packed_data` for each non-`Constant` group (`0` for `Constant`).
- `packed_data: [u8]`: concatenated `Packed`, `Rle`, and `Sparse` group payloads.

### 1.5 Validity Bitmap (`Arrow` LSB-First or Per-64-Row Folded)

- **Flat (`FLAG_FOLDED_VALIDITY == 0`):** `ceil(num_rows / 8)` bytes, LSB-first (`1` = `VALID`, `0` = `NULL`). Unused high bits in the final byte MUST be `0`.
- **Folded (`FLAG_FOLDED_VALIDITY == 1`, emitted iff strictly smaller than flat):** per-64-row 2-bit block tags (`0 = all_valid`, `1 = all_null`, `2 = 8B u64 LE bitmap`, `3` invalid) + raw `u64` bitmap words for tag-2 groups.
- **Canonical rules:**
  - `[0] VALIDITY` is present iff `FLAG_HAS_NULLS == 1 && FLAG_ALL_NULL == 0`.
  - Every `NULL` row MUST have decoded byte length `0` and residual length `0`.

### 1.6 CRC32C Checksum (Castagnoli)

- Polynomial: `0x82F63B78` (bit-reflected Castagnoli CRC-32C, RFC 3720 / iSCSI / Parquet / RocksDB).
- Initial accumulator: `0xFFFFFFFF`; final XOR: `0xFFFFFFFF`.
- Computed over `bytes[0 .. body_len]` (everything before the trailing 4-byte checksum).
- Stored as trailing `u32 LE` (`4` bytes) iff `FLAG_HAS_CHECKSUM == 1`.

---

## 2. `FRSE` Page Format (`version = 1`)

### 2.1 Compact `16 + 4*k`-Byte Header & Bitmask Section Directory

```text
0..16          Fixed Header (16 bytes, little-endian)
  0..4          magic: [u8; 4]         = "FRSE" (46 52 53 45)
  4..5          version: u8            = 1
  5..6          section_mask: u8       bit i set iff slot i is present (len > 0)
  6..8          flags: u16 LE          (bit layout in §2.2)
  8..12         num_rows: u32 LE       total row count (including NULLs)
 12..16         total_raw_bytes: u32   total uncompressed valid bytes (O(1) lookup)

16..16+4*k     Compact Section Directory (k = popcount(section_mask) <= 8)
                [len: u32 LE; k] in ascending slot order; every present len > 0.
                Payloads follow contiguously at 16 + 4*k in ascending slot order.

  Common:       [0] VALIDITY           Arrow LSB-first bitmap (or per-64-row folded if FLAG_FOLDED_VALIDITY, §1.5)
  WholeDict:    [1] DICT_PAGE          Embedded Framed FrsePage (depth <= 1)
                [2] DICT_IDS           MiniBlockIds (§1.4)
                [3..=7]                forbidden
  Framed:       [1] SYMBOL_TABLE       Compact SymbolTable (U8 or U12, optional LongPrefix)
                [2] RADIX_META         Alphabet16/64 + optional SkeletonTemplate
                [3] CONST_PREFIX       Constant prefix bytes (when FLAG_HAS_CONST_PREFIX)
                [4] ROW_LENS           IndexedPackedU32 decoded byte lengths
                [5] AUX                Delta16 prefix_lens
                [6] EXCEPTIONS         RadixExceptions PFOR sidecar
                [7] RESIDUALS          Uniform Stage 2 residual payload

body_len..+4   Optional trailing 4-byte LE CRC32C when FLAG_HAS_CHECKSUM == 1
```

Directory invariants:
- Every set bit `i` in `section_mask` MUST have `len > 0`; absent slots omit their directory entry.
- The contiguous sum `(16 + 4*k) + sum(lens)` MUST equal `body_len` without `u32` overflow, with zero gaps or trailing bytes.
- Total serialized page size MUST NOT exceed `u32::MAX` (`4 GiB`).

### 2.2 `flags: u16` Bit Layout

| Bits | Mask | Field / Name | Description |
|---|---|---|---|
| `0` | `0x0001` | `FLAG_IS_WHOLE_DICT` | `1` = `WholeDictionary` wrapper (`[1] DICT_PAGE` + `[2] DICT_IDS`), `0` = `Framed` page |
| `1` | `0x0002` | `FLAG_PREFIX_DELTA16` | `Framed` only: `0` = `Direct`, `1` = in-stream 16-row `Delta16` prefix coding (MUST be `0` if `IS_WHOLE_DICT == 1`) |
| `2..=4` | `0x001C` | `residual_mode` | `0` = `Empty`, `1` = `Raw`, `2` = `Symbol`, `3` = `SkeletonNibble16`, `4` = `Nibble16`, `5` = `Radix64`, `6` = `RowLz` (`7` invalid) |
| `5` | `0x0020` | `FLAG_HAS_NULLS` | At least one row is `NULL` |
| `6` | `0x0040` | `FLAG_ALL_NULL` | Every row is `NULL` (`[0] VALIDITY` absent, `total_raw_bytes == 0`, `FLAG_ALL_ASCII == 1`) |
| `7` | `0x0080` | `FLAG_HAS_EXCEPTIONS` | `[6] EXCEPTIONS` present (valid ONLY for `SkeletonNibble16`, `Nibble16`, `Radix64`) |
| `8` | `0x0100` | `FLAG_ALL_ASCII` | Every valid byte is `<= 0x7F` (vacuously `1` for empty / all-`NULL` pages) |
| `9` | `0x0200` | `FLAG_HAS_CHECKSUM` | Trailing 4-byte LE CRC32C present |
| `10` | `0x0400` | `FLAG_HAS_CONST_PREFIX` | `Framed` only: `[3] CONST_PREFIX` present |
| `11` | `0x0800` | `FLAG_SORTED_UNIQUE` | `Framed` only: valid rows are strictly ascending in unsigned byte lexicographic order (required on embedded `DICT_PAGE`) |
| `12` | `0x1000` | `FLAG_CONSTANT` | Zero-ID constant page: every valid row equals `[3] CONST_PREFIX` (absent if `""`) |
| `13` | `0x2000` | `FLAG_CONST_PREFIX_ALLOWS_EMPTY` | Valid ONLY with `FLAG_HAS_CONST_PREFIX`: valid non-null empty strings (`row_len == 0`) may appear alongside non-empty prefixed rows |
| `14` | `0x4000` | `FLAG_FOLDED_VALIDITY` | `[0] VALIDITY` uses per-64-row block-folded encoding (§1.5) instead of a flat bitmap |
| `15` | `0x8000` | `FLAG_LEX_SORTED_SYMS` | `Framed` + `Symbol` only: `[1] SYMBOL_TABLE` body phrases are strictly lexicographically sorted (`P[0] < P[1] < ... < P[M-1]`) |

Additional header invariants:
- `FLAG_ALL_NULL == 1` requires `FLAG_HAS_NULLS == 1`, `num_rows > 0`, `total_raw_bytes == 0`, `FLAG_ALL_ASCII == 1`, and `residual_mode == Empty`.
- `num_rows == 0` requires `FLAG_HAS_NULLS == 0`, `FLAG_ALL_NULL == 0`, `total_raw_bytes == 0`, `FLAG_ALL_ASCII == 1`, and `residual_mode == Empty`.
- `FLAG_IS_WHOLE_DICT == 1` requires `FLAG_PREFIX_DELTA16 == 0`, `residual_mode == Empty`, `num_rows > 0`, `FLAG_ALL_NULL == 0`, and bits `7, 10, 11, 12, 13` cleared.

### 2.3 Section Formats

#### `WholeDictionary` Sections (`FLAG_IS_WHOLE_DICT == 1`)
- **`[1] DICT_PAGE`:** A complete embedded `Framed` `FRSE` (`version = 1`) page with `FLAG_IS_WHOLE_DICT == 0`, `FLAG_SORTED_UNIQUE == 1`, `FLAG_HAS_NULLS == 0`, `FLAG_ALL_NULL == 0`, `FLAG_HAS_CHECKSUM == 0`, and `dict_num_rows >= 1`. Nesting depth MUST NOT exceed `1` (`DICT_PAGE` cannot itself be `WholeDictionary`). All decoded dictionary entries MUST be strictly ascending in unsigned byte lexicographic order (`entry[0] < entry[1] < ... < entry[D - 1]`).
- **`[2] DICT_IDS`:** `MiniBlockIds` (§1.4) mapping `num_rows` rows into `0..dict_num_rows`. When `FLAG_HAS_NULLS == 1`, `entry[0]` MUST be `""` and every `NULL` row MUST reference ID `0` (if an input has valid `""` rows alongside `NULL`, both share ID `0` and `[0] VALIDITY` distinguishes them).

#### `[1] SYMBOL_TABLE` (`Framed` + `Symbol`)
- `body_count: u16 LE` (`1..=256` for `U8`, `1..=4096` for `U12`)
- `width_tag: u8`:
  - bits `0..=5`: `0` = `SymbolWidth::U8`, `1` = `SymbolWidth::U12` (others invalid)
  - bit `6` (`0x40`, `SHARED_POOL_FLAG`): `1` iff body phrases are packed into a shared overlapping byte pool (`pool_len: u16 LE` + 2B/3B `(off, len)` descriptors + `pool_bytes`, emitted iff strictly smaller than flat `lens + phrases`)
  - bit `7` (`0x80`, `HAS_LONG_PREFIXES_FLAG`): `1` iff a token-0 `LongPrefix` tier follows immediately
- **If `HAS_LONG_PREFIXES_FLAG` is set:**
  - `prefix_count: u16 LE` (`>= 1`, `body_count + prefix_count <= 256` for `U8` or `<= 4096` for `U12`)
  - `prefix_lens_minus_17: [u8; prefix_count]` (each entry `d` encodes length `d + 17` in `17..=272`)
  - `prefix_bytes: [u8; sum(d + 17)]` (concatenated raw long-prefix bytes; token codes `body_count .. body_count + prefix_count` are valid ONLY at token index 0 of a row, and are forbidden when `FLAG_PREFIX_DELTA16 == 1`)
- `max_len: u8` (`1..=16`; MUST equal `max(lens)`)
- `lens: [u8; body_count]` (each in `1..=16`)
- `phrases: [u8; sum(lens)]` (concatenated raw body phrase bytes)

#### `[2] RADIX_META` (`Framed` + `Radix`)
- **Canonical `Alphabet16` (`16` B) / `Alphabet64` (`64` B):** Let `digits` be the leading run of pairwise-distinct bytes; every entry at index `>= digits` MUST be `0x00`.
- `Nibble16`: `Alphabet16` (`16` B).
- `Radix64`: `Alphabet64` (`64` B).
- `SkeletonNibble16`: `Alphabet16` (`16` B) + `SkeletonTemplate` (`total_len: u8` in `1..=64`, `const_mask: u64 LE` with no bits `>= total_len` and `1 <= var_len = total_len - popcount(const_mask)`, `const_bytes: [u8; popcount(const_mask)]`).

#### `[3] CONST_PREFIX` (`Framed`, present iff `FLAG_HAS_CONST_PREFIX == 1`)
- Raw byte slice `cp: [u8; len]` (`len >= 1`).
- Every non-null row with `row_len > 0` MUST satisfy `row_len >= cp.len()` and begins with `cp`; `row_len == 0` on a non-null row is permitted iff `FLAG_CONST_PREFIX_ALLOWS_EMPTY == 1`.

#### `[4] ROW_LENS` (`Framed` blocks with `num_rows > 0`)
- `IndexedPackedU32(num_rows)` storing each row's full decoded byte length (`0` for `NULL` rows); `total_sum` MUST equal `total_raw_bytes`.

#### `[5] AUX` (`Framed`, present iff `FLAG_PREFIX_DELTA16 == 1`)
- **`Delta16` (`FLAG_PREFIX_DELTA16 == 1`):** `prefix_lens: IndexedPackedU32(num_rows)` giving each row's shared prefix byte count copied from the immediately preceding valid non-empty row within the same 16-row restart group (`row / 16`), measured **after** `[3] CONST_PREFIX` (when present). Group leaders (the first non-empty valid row in each 16-row group), empty rows, and `NULL` rows MUST have `prefix_len == 0`; for every other valid row, `cp_len + prefix_len <= row_len` and `prefix_len <= prev_body_len`.

#### `[6] EXCEPTIONS` (`RadixExceptions`, present iff `FLAG_HAS_EXCEPTIONS == 1`)
- `count: u32 LE` (`1 <= count <= num_rows`)
- `row_ids: packed_u32(count)` — strictly increasing, `< num_rows`, never a `NULL` row
- `lens: packed_u32(count)` — exact non-zero raw residual byte length (`>= 1`) for each exception row
- `data: [u8; sum(lens)]`

#### `[7] RESIDUALS` (`Framed`)
- **`Empty`:** section absent.
- **`Raw`:**
  - When `total_residual_bytes == 0`: section absent.
  - When `FLAG_HAS_CONST_PREFIX == 1 && (FLAG_HAS_NULLS == 1 || FLAG_CONST_PREFIX_ALLOWS_EMPTY == 1)` (zero-length rows mix with prefixed rows, so residual byte sums cannot be derived in `O(1)` from `ROW_LENS` alone): `group_offsets: [u32 LE; G]` (`4 * ceil(num_rows / 64)` bytes) + concatenated raw residual bytes.
  - Otherwise: concatenated raw residual bytes (64-row group offsets derived in `O(1)` from `[4] ROW_LENS` and optional `[5] AUX` `prefix_lens`).
- **`Symbol`:**
  - **`stream_len: u32 LE`** (`4` bytes)
  - **`sym_stream: [u8; stream_len]`** (continuous `U8` or packed `U12` stream; trailing odd `U12` high nibble MUST be `0`)
  - **`tok_wire: SymbolTokIndexView(num_rows)`** (constant mode or 64-row `block_dir` + cumulative linear-slope `local_tok_ends` for `O(1)` 2-read `tok_start..tok_end` lookup; `payload_byte_len(total_tokens)` MUST equal `stream_len`)
  - **`tail_pad: [u8; 16]`** (`SYMBOL_WIRE_TAIL_PAD` zero bytes enabling branchless `u64` loads at stream/index tails)
- **`SkeletonNibble16` / `Nibble16` / `Radix64`:**
  - `group_offsets: [u32 LE; G]` (`4 * ceil(num_rows / 64)` bytes)
  - `packed_payload: [u8]` (4-bit LSB-first nibbles or 6-bit LSB-first packed digits per non-null non-exception row; trailing pad bits MUST be `0`; `NULL`, empty, and exception rows occupy `0` bytes)
- **`RowLz`:**
  - **`dict_len: u16 LE`** (`0..=32_768` bytes)
  - **`dict_bytes: [u8; dict_len]`** (optional static page-level preset dictionary)
  - **`stream_len: u32 LE`** (`4` bytes)
  - **`lz_stream: [u8; stream_len]`** (concatenated independent per-row byte-aligned LZ4 sequences; back-references with `offset <= out_pos` copy earlier bytes of the same row, `offset > out_pos` copy from `dict_bytes` ending at `dict_len` and optionally wrapping into `row[0..]`; `offset == 0` or `offset > out_pos + dict_len` is invalid; terminal literal-only sequences MUST have low match nibble `0` and non-zero literal length `lit_len >= 1`; decoded row length MUST equal exact residual length)
  - **`comp_lens: IndexedPackedU32(num_rows)`** (per-row compressed byte length; `total_sum` MUST equal `stream_len`, `0` for `NULL` and empty residuals)

---

## 3. Verification & Determinism

Canonical wire determinism, bit-flip CRC32C detection at every offset, `O(1)` zero-copy `FrsePage` fast paths, hardened untrusted-input rejection, and `RowLz` wire safety are verified by `crates/frse/tests/integration/wire_golden.rs`, `crates/frse/tests/integration/wire_safety.rs`, `crates/frse/tests/integration/row_lz.rs`, and `crates/frse/src/page/encode/wire_cost.rs::tests::golden_wire_cost_parity_across_all_modes_and_nullability`.
