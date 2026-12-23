//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, sparse base+exceptions,
//! or bit-packed).

use std::cmp::Ordering;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, mask8x16, prelude::*, u8x16, u16x8};

use crate::config::BLOCK_UNCOMPRESSED_BYTES_MAX;
use crate::errors::FrseError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BYTE_BIT_MASK, BYTE_SHIFT, pack_mask64_u8x16, word_tail_mask,
};
use crate::util::{low_u32, narrow, u64_to_usize};

/// Number of rows per [`MiniBlockIds`] group (`2^MINI_BLOCK_ROW_SHIFT == 64`).
///
/// Matches [`BITMAP_WORD_BITS`] (`64`) so whole-dictionary filters, hashes, and zone maps
/// process one mini-block group per `u64` bitmap word.
pub(crate) const MINI_BLOCK_ROWS: usize = 64;
/// Base-2 logarithm of [`MINI_BLOCK_ROWS`] (`row_id >> MINI_BLOCK_ROW_SHIFT` gives `group_index`).
const MINI_BLOCK_ROW_SHIFT: usize = 6;
/// Bitmask for a row's lane inside its [`MINI_BLOCK_ROWS`]-row group (`MINI_BLOCK_ROWS - 1`).
const MINI_BLOCK_ROW_MASK: usize = MINI_BLOCK_ROWS - 1;

const _: () = assert!(MINI_BLOCK_ROWS == (1usize << MINI_BLOCK_ROW_SHIFT));
const _: () = assert!(MINI_BLOCK_ROW_MASK == MINI_BLOCK_ROWS - 1);
const _: () = assert!(MINI_BLOCK_ROWS == BITMAP_WORD_BITS);
const _: () = assert!(MINI_BLOCK_ROWS.is_multiple_of(4));

/// Dispatch a runtime `bit_width` in `2..=8` to a compile-time `const $width: usize` so callers
/// monomorphize `MiniBlockIds::unpack_group_u8_const` / `unpack_group_u32_const` once outside their
/// per-group loop.
macro_rules! dispatch_u8_width {
    ($bit_width:expr, $width:ident => $body:expr) => {
        match $bit_width {
            2 => {
                const $width: usize = 2;
                $body
            }
            3 => {
                const $width: usize = 3;
                $body
            }
            4 => {
                const $width: usize = 4;
                $body
            }
            5 => {
                const $width: usize = 5;
                $body
            }
            6 => {
                const $width: usize = 6;
                $body
            }
            7 => {
                const $width: usize = 7;
                $body
            }
            8 => {
                const $width: usize = 8;
                $body
            }
            _ => unreachable!("dispatch_u8_width requires bit_width in 2..=8"),
        }
    };
}

/// Rows in group `group_index` of a `row_count`-row block: [`MINI_BLOCK_ROWS`], or fewer for the
/// last group.
#[inline]
#[must_use]
pub(crate) const fn group_row_count(row_count: usize, group_index: usize) -> usize {
    let group_start = group_index * MINI_BLOCK_ROWS;
    assert!(
        group_start < row_count,
        "every group holds at least one row"
    );
    let rows_left = row_count - group_start;
    if rows_left < MINI_BLOCK_ROWS {
        rows_left
    } else {
        MINI_BLOCK_ROWS
    }
}

/// Internal sentinel indicating a 64-row group is bit-packed in `packed_data`.
const PACKED_GROUP: u32 = u32::MAX;

/// Internal sentinel indicating a 64-row group is intra-group run-length encoded in `packed_data`.
const RLE_GROUP: u32 = u32::MAX - 1;

/// Bit 31 of `group_constant[g]` marks a `Sparse` group whose `base_id` is in bits `0..31` and
/// whose 8-byte `u64` exception bitmask is stored inline at `packed_data[group_offsets[g]..+8]`.
const SPARSE_FLAG: u32 = 1u32 << 31;

/// Narrow `u16` directory sentinels when `MINI_FLAG_CONST_U16` is set (`dict_count <= 0x7FFE`).
const PACKED_GROUP_U16: u16 = u16::MAX;
const RLE_GROUP_U16: u16 = u16::MAX - 1;
const SPARSE_FLAG_U16: u16 = 1u16 << 15;

/// Maximum dictionary cardinality eligible for compact `[u16 LE; G]` `group_constant` entries:
/// IDs are in `0..0x7FFE` (`0..=0x7FFD`), so `base_id | 0x8000` stays `<= 0xFFFD` and never
/// collides with `RLE_GROUP_U16` (`0xFFFE`) or `PACKED_GROUP_U16` (`0xFFFF`).
pub(crate) const MINI_CONST_U16_MAX_DICT: usize = 0x7FFE;

/// Header byte `1` flags for `MiniBlockIds` (`bytes[2..4]` remain reserved zero).
const MINI_FLAG_ALL_CONST: u8 = 1 << 0;
const MINI_FLAG_CONST_U16: u8 = 1 << 1;
const MINI_FLAG_OFFSET_U16: u8 = 1 << 2;
const MINI_FLAGS_KNOWN: u8 = MINI_FLAG_ALL_CONST | MINI_FLAG_CONST_U16 | MINI_FLAG_OFFSET_U16;

// Proof that bit 31 of every valid dictionary ID is 0 under `BLOCK_UNCOMPRESSED_BYTES_MAX` (4 GiB):
// Packing the maximum number of distinct byte strings into 4 GiB uses all strings of length 0..=3
// first (1 + 256 + 65_536 + 16_777_216 = 16_843_009 strings taking 50_462_976 bytes), then fills
// the remaining bytes with 4-byte strings (1_061_126_079 strings). Total distinct strings is
// 1_077_969_088 < 0x7FFF_FFFE (2_147_483_646), so `base_id | SPARSE_FLAG` never collides with
// `RLE_GROUP` (`u32::MAX - 1`) or `PACKED_GROUP` (`u32::MAX`).
const _: () = {
    let max_bytes = BLOCK_UNCOMPRESSED_BYTES_MAX as u64;
    let short_count: u64 = 1 + 256 + 65_536 + 16_777_216;
    let short_bytes: u64 = 256 + 2 * 65_536 + 3 * 16_777_216;
    let max_distinct = short_count + (max_bytes - short_bytes) / 4;
    assert!(max_distinct < (SPARSE_FLAG as u64) - 2);
};

/// Representation of a single 64-row group inside [`MiniBlockIds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    /// All rows in the group share a single dictionary ID.
    Constant(u32),
    /// Row IDs are bit-packed in `packed_data`.
    Packed,
    /// Intra-group run-length encoding: `[num_runs: u8][run_lens_minus_1: u8 * R][packed_ids]`.
    Rle,
    /// Majority of rows share `base_id`; lanes set in `exception_mask` store bit-packed exception
    /// IDs in `packed_data` (strictly distinct from `base_id`, indexed by `popcnt` of lower lanes).
    Sparse { base_id: u32, exception_mask: u64 },
}

/// Chunk yielded by [`MiniBlockIdsView::for_each_range_runs`] for fast `WholeDictionary` decode.
pub(crate) enum IdRangeRun<'a> {
    /// `count` consecutive rows all sharing dictionary ID `id`.
    Repeat { id: u32, count: usize },
    /// Unpacked slice of distinct/mixed row dictionary IDs.
    Slice(&'a [u32]),
}

/// 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, intra-group RLE,
/// sparse base+exceptions, or bit-packed).
#[derive(Debug, Clone)]
pub(crate) struct MiniBlockIds {
    bit_width: u8,
    dict_count: u32,
    /// Per-group constant ID (bit 31 = 0), sparse `base_id | SPARSE_FLAG` (bit 31 = 1,
    /// `< RLE_GROUP`), `RLE_GROUP`, or `PACKED_GROUP` (`u32::MAX`) for dense bit-packed groups.
    /// Empty when `bit_width == 0`.
    group_constant: Vec<u32>,
    /// Byte offsets into `packed_data` per group (empty when all groups are constant or
    /// `bit_width == 0`).
    group_offsets: Vec<u32>,
    /// Exact wire payload for `Packed`, `Rle`, and `Sparse` groups.
    packed_data: Vec<u8>,
}

impl MiniBlockIds {
    /// Encode dictionary IDs into 64-row mini-blocks (constant-run, intra-group RLE, sparse
    /// base+exceptions, or dense bit-packed).
    ///
    /// Returns `None` if the bit-packed payload would exceed the `u32::MAX` wire length limit.
    #[must_use]
    pub(crate) fn encode(ids: &[u32], id_count: usize) -> Option<Self> {
        assert!(
            id_count < (SPARSE_FLAG as usize) - 1,
            "distinct anchor count fits below RLE_GROUP and PACKED_GROUP"
        );
        let bit_width = id_bit_width(id_count);
        let dict_count = narrow(id_count);
        if bit_width == 0 {
            debug_assert!(
                ids.iter().all(|&id| id == 0),
                "width-0 mini-block contains only ID 0"
            );
            return Some(Self {
                bit_width: 0,
                dict_count,
                group_constant: Vec::new(),
                group_offsets: Vec::new(),
                packed_data: Vec::new(),
            });
        }
        Self::encode_nonzero(ids, id_count, bit_width, dict_count)
    }

    fn encode_nonzero(
        ids: &[u32],
        id_count: usize,
        bit_width: u8,
        dict_count: u32,
    ) -> Option<Self> {
        let width = usize::from(bit_width);
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);
        let (plans, packed_bytes) = Self::encode_plan_groups(ids, id_count, width);
        u32::try_from(packed_bytes).ok()?;
        let has_offsets = packed_bytes > 0;
        let mut tables = GroupTablesBuilder::new(group_count, has_offsets);
        let mut packed_data = Vec::with_capacity(packed_bytes);
        for (group_index, plan) in plans.into_iter().enumerate() {
            let start = group_index * MINI_BLOCK_ROWS;
            let group_ids = &ids[start..start + group_row_count(ids.len(), group_index)];
            let group_offset = u32::try_from(packed_data.len()).ok()?;
            match plan {
                GroupPlan::Const(first) => tables.push_constant(first),
                GroupPlan::Rle { num_runs } => {
                    tables.push_rle(group_offset);
                    write_rle_group(group_ids, num_runs, width, &mut packed_data);
                }
                GroupPlan::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    tables.push_sparse(base_id, group_offset);
                    packed_data.extend_from_slice(&exception_mask.to_le_bytes());
                    pack_ids_into(
                        group_ids.iter().enumerate().filter_map(|(lane, &id)| {
                            (((exception_mask >> lane) & 1) != 0).then_some(id)
                        }),
                        width,
                        &mut packed_data,
                    );
                }
                GroupPlan::Packed => {
                    tables.push_packed(group_offset);
                    pack_ids_into(group_ids.iter().copied(), width, &mut packed_data);
                }
            }
        }
        assert_eq!(packed_data.len(), packed_bytes, "packed_data matches plan");
        assert_eq!(tables.constant.len(), group_count, "one entry per group");
        assert_eq!(
            has_offsets,
            !packed_data.is_empty(),
            "offsets present iff packed_data is non-empty"
        );
        Some(Self {
            bit_width,
            dict_count,
            group_constant: tables.constant,
            group_offsets: tables.group_offsets,
            packed_data,
        })
    }

    /// Plans each 64-row group of `ids` (constant, intra-group RLE, sparse, or packed), verifies
    /// `id < id_count` in the same pass, gates each non-dense mode locally against the smallest
    /// alternative, and returns the exact packed payload byte count.
    fn encode_plan_groups(ids: &[u32], id_count: usize, width: usize) -> (Vec<GroupPlan>, usize) {
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);
        let mut plans = Vec::with_capacity(group_count);
        let mut packed_bytes = 0usize;
        for group_index in 0..group_count {
            let start = group_index * MINI_BLOCK_ROWS;
            let end = start + group_row_count(ids.len(), group_index);
            let slice = &ids[start..end];
            let first = slice[0];
            let mut prev = first;
            let mut num_runs = 1usize;
            let mut group_max = first;
            for &id in &slice[1..] {
                if id != prev {
                    num_runs += 1;
                    prev = id;
                }
                group_max = group_max.max(id);
            }
            assert!(
                (group_max as usize) < id_count,
                "every row id indexes the deduplicated anchors"
            );
            if width == 0 || num_runs == 1 {
                plans.push(GroupPlan::Const(first));
                continue;
            }
            let dense_bytes = packed_group_bytes(slice.len(), width);
            let sparse_cand = find_sparse_candidate(slice, width);
            let sparse_bytes = sparse_cand.map_or(usize::MAX, |(_, mask)| {
                sparse_group_wire_len(mask.count_ones() as usize, width)
            });
            let rle_bytes = if num_runs < slice.len() {
                rle_group_wire_len(num_runs, width)
            } else {
                usize::MAX
            };
            if rle_bytes < dense_bytes && rle_bytes < sparse_bytes {
                packed_bytes += rle_bytes;
                plans.push(GroupPlan::Rle {
                    num_runs: narrow(num_runs),
                });
            } else if let Some((base_id, exception_mask)) = sparse_cand {
                packed_bytes += sparse_bytes;
                plans.push(GroupPlan::Sparse {
                    base_id,
                    exception_mask,
                });
            } else {
                packed_bytes += dense_bytes;
                plans.push(GroupPlan::Packed);
            }
        }
        (plans, packed_bytes)
    }
}

#[inline]
const fn bit_mask(bit_width: u8) -> u32 {
    match bit_width {
        0 => 0,
        32 => u32::MAX,
        width => (1u32 << width) - 1,
    }
}

/// Load one little-endian `u64` from `data[off..off + 8]` with a single bounds check.
#[inline(always)]
fn read_le_u64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(
        *data[off..]
            .first_chunk::<8>()
            .expect("packed_data carries +8B tail padding past every group"),
    )
}

/// Unpack `count` `W`-bit IDs (`1 <= W <= 8`) from `data` (which carries `+8B` tail padding past
/// the group) into `dst`, extracting 8 byte-aligned lanes (`8 * W` bits = `W` bytes) per load.
#[inline(always)]
fn unpack_octets_u8<const W: usize>(data: &[u8], count: usize, dst: &mut [u8; MINI_BLOCK_ROWS]) {
    const {
        assert!(W >= 1 && W <= 8, "octet u8 unpack handles 1..=8 bit widths");
    }
    let octets = count.div_ceil(8);
    if octets == 0 {
        return;
    }
    if W == 1 {
        let (chunks, _) = dst.as_chunks_mut::<8>();
        for (chunk, &b) in chunks[..octets].iter_mut().zip(&data[..octets]) {
            chunk[0] = b & 1;
            chunk[1] = (b >> 1) & 1;
            chunk[2] = (b >> 2) & 1;
            chunk[3] = (b >> 3) & 1;
            chunk[4] = (b >> 4) & 1;
            chunk[5] = (b >> 5) & 1;
            chunk[6] = (b >> 6) & 1;
            chunk[7] = b >> 7;
        }
        return;
    }
    if W == 2 {
        let (chunks, _) = dst.as_chunks_mut::<4>();
        let byte_count = count.div_ceil(4);
        for (chunk, &b) in chunks[..byte_count].iter_mut().zip(&data[..byte_count]) {
            chunk[0] = b & 0x03;
            chunk[1] = (b >> 2) & 0x03;
            chunk[2] = (b >> 4) & 0x03;
            chunk[3] = b >> 6;
        }
        return;
    }
    if W == 4 {
        let (chunks, _) = dst.as_chunks_mut::<2>();
        let byte_count = count.div_ceil(2);
        for (chunk, &b) in chunks[..byte_count].iter_mut().zip(&data[..byte_count]) {
            chunk[0] = b & 0x0F;
            chunk[1] = b >> 4;
        }
        return;
    }
    let mask = narrow::<u8, u32>((1u32 << W) - 1);
    let (chunks, _) = dst.as_chunks_mut::<8>();
    for (octet_idx, chunk) in chunks[..octets].iter_mut().enumerate() {
        let word = read_le_u64(data, octet_idx * W);
        chunk[0] = ((word & 0xFF) as u8) & mask;
        chunk[1] = (((word >> W) & 0xFF) as u8) & mask;
        chunk[2] = (((word >> (W * 2)) & 0xFF) as u8) & mask;
        chunk[3] = (((word >> (W * 3)) & 0xFF) as u8) & mask;
        chunk[4] = (((word >> (W * 4)) & 0xFF) as u8) & mask;
        chunk[5] = (((word >> (W * 5)) & 0xFF) as u8) & mask;
        chunk[6] = (((word >> (W * 6)) & 0xFF) as u8) & mask;
        chunk[7] = (((word >> (W * 7)) & 0xFF) as u8) & mask;
    }
}

/// Unpack `out.len()` `W`-bit IDs (`W` in `{9, 10, 11, 12}`) with compile-time constant shifts
/// so `WholeDictionary` 512..4096-entry groups unpack without dynamic shifts.
#[inline(always)]
fn unpack_word_lanes_const<const W: usize>(data: &[u8], out: &mut [u32]) {
    const {
        assert!(
            W >= 9 && W <= 12,
            "constant-width wide unpack specializes 9..=12 bit widths"
        );
    }
    if out.is_empty() {
        return;
    }
    let mask = (1u32 << W) - 1;
    if W == 10 || W == 12 {
        // 4 * 10 = 40 bits (5 B), 4 * 12 = 48 bits (6 B): byte-aligned every 4 lanes (`shift == 0`).
        let stride = (4 * W) / 8;
        let (chunks, tail) = out.as_chunks_mut::<4>();
        for (idx, chunk) in chunks.iter_mut().enumerate() {
            let word = read_le_u64(data, idx * stride);
            chunk[0] = low_u32(word) & mask;
            chunk[1] = low_u32(word >> W) & mask;
            chunk[2] = low_u32(word >> (W * 2)) & mask;
            chunk[3] = low_u32(word >> (W * 3)) & mask;
        }
        if !tail.is_empty() {
            let mut word = read_le_u64(data, chunks.len() * stride);
            for slot in tail {
                *slot = low_u32(word) & mask;
                word >>= W;
            }
        }
        return;
    }
    // W == 9 (8 lanes = 9 B) or W == 11 (8 lanes = 11 B): byte-aligned every 8 lanes;
    // lanes 0..4 start at shift 0, lanes 4..8 start at byte `4*W/8` with shift 4.
    let half_byte = (4 * W) / 8;
    let (chunks, tail) = out.as_chunks_mut::<8>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        let base = idx * W;
        let w0 = read_le_u64(data, base);
        chunk[0] = low_u32(w0) & mask;
        chunk[1] = low_u32(w0 >> W) & mask;
        chunk[2] = low_u32(w0 >> (W * 2)) & mask;
        chunk[3] = low_u32(w0 >> (W * 3)) & mask;
        let w1 = read_le_u64(data, base + half_byte) >> 4;
        chunk[4] = low_u32(w1) & mask;
        chunk[5] = low_u32(w1 >> W) & mask;
        chunk[6] = low_u32(w1 >> (W * 2)) & mask;
        chunk[7] = low_u32(w1 >> (W * 3)) & mask;
    }
    if !tail.is_empty() {
        let mut bit_offset = chunks.len() * W * 8;
        for slot in tail {
            let b = bit_offset >> BYTE_SHIFT;
            let shift = bit_offset & BYTE_BIT_MASK;
            *slot = low_u32(read_le_u64(data, b) >> shift) & mask;
            bit_offset += W;
        }
    }
}

/// Unpack `out.len()` `width`-bit IDs from `data` (which carries `+8B` tail padding past the
/// group) by loading 64-bit words and extracting `LANES` IDs per load.
#[inline(always)]
fn unpack_word_lanes<const LANES: usize>(data: &[u8], width: usize, mask: u32, out: &mut [u32]) {
    if out.is_empty() {
        return;
    }
    let (chunks, tail) = out.as_chunks_mut::<LANES>();
    let mut bit_offset = 0usize;
    for chunk in chunks {
        let byte_offset = bit_offset >> BYTE_SHIFT;
        let shift = bit_offset & BYTE_BIT_MASK;
        let mut word = read_le_u64(data, byte_offset) >> shift;
        for slot in chunk {
            *slot = low_u32(word) & mask;
            word >>= width;
        }
        bit_offset += width * LANES;
    }
    if !tail.is_empty() {
        let byte_offset = bit_offset >> BYTE_SHIFT;
        let shift = bit_offset & BYTE_BIT_MASK;
        let mut word = read_le_u64(data, byte_offset) >> shift;
        for slot in tail {
            *slot = low_u32(word) & mask;
            word >>= width;
        }
    }
}

/// Minimal bit width able to address `id_count` IDs (`0` when there is at most one ID).
#[inline]
fn id_bit_width(id_count: usize) -> u8 {
    if id_count <= 1 {
        return 0;
    }
    let bit_width = usize::BITS - (id_count - 1).leading_zeros();
    assert!(
        bit_width <= 32,
        "ids are u32, so the largest id (id_count - 1) needs at most 32 bits"
    );
    assert_eq!(
        (id_count - 1) >> (bit_width - 1),
        1,
        "bit_width is minimal: the top bit of the largest id is set"
    );
    narrow(bit_width)
}

#[inline]
pub(crate) const fn packed_group_bytes(group_row_count: usize, bit_width: usize) -> usize {
    assert!(
        group_row_count <= MINI_BLOCK_ROWS,
        "a packed group or exception list holds at most one group of rows"
    );
    assert!(bit_width <= 32, "mini-block ids are at most 32 bits wide");
    if bit_width == 8 {
        group_row_count
    } else {
        (group_row_count * bit_width).div_ceil(8)
    }
}

/// Inline wire bytes for one `Sparse` group inside `packed_data`: 8-byte `u64` exception mask
/// followed immediately by `packed_group_bytes(exception_count, width)`.
#[inline]
pub(crate) const fn sparse_group_wire_len(exception_count: usize, width: usize) -> usize {
    size_of::<u64>() + packed_group_bytes(exception_count, width)
}

/// Inline wire bytes for one intra-group `Rle` group inside `packed_data`:
/// `[num_runs: u8][run_lens_minus_1: u8 * num_runs][packed_run_ids]`.
#[inline]
const fn rle_group_wire_len(num_runs: usize, width: usize) -> usize {
    1 + num_runs + packed_group_bytes(num_runs, width)
}

fn write_rle_group(group_ids: &[u32], num_runs: u8, width: usize, packed_data: &mut Vec<u8>) {
    let mut run_ids = [0u32; MINI_BLOCK_ROWS];
    let mut run_lens = [0u8; MINI_BLOCK_ROWS];
    let mut r = 0usize;
    let mut cur_id = group_ids[0];
    let mut cur_len = 1u8;
    for &id in &group_ids[1..] {
        if id == cur_id {
            cur_len += 1;
        } else {
            run_ids[r] = cur_id;
            run_lens[r] = cur_len - 1;
            r += 1;
            cur_id = id;
            cur_len = 1;
        }
    }
    run_ids[r] = cur_id;
    run_lens[r] = cur_len - 1;
    r += 1;
    assert_eq!(r, usize::from(num_runs), "RLE run count matches plan");
    packed_data.push(num_runs);
    packed_data.extend_from_slice(&run_lens[..r]);
    pack_ids_into(run_ids[..r].iter().copied(), width, packed_data);
}

fn pack_ids_into(ids: impl Iterator<Item = u32>, width: usize, packed_data: &mut Vec<u8>) {
    if width == 8 {
        packed_data.extend(ids.map(narrow::<u8, u32>));
        return;
    }
    let mut bit_buffer = 0u64;
    let mut bits = 0usize;
    for id in ids {
        bit_buffer |= u64::from(id) << bits;
        bits += width;
        while bits >= 8 {
            packed_data.push((bit_buffer & 0xFF) as u8);
            bit_buffer >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        packed_data.push((bit_buffer & 0xFF) as u8);
    }
}

/// Find the dominant ID in a 64-row non-constant group using a 3-slot Misra-Gries heavy-hitter
/// summary (guaranteed to find every ID occurring strictly more than 25% of the group in O(64)
/// register ops with zero heap allocation).
#[inline]
fn find_sparse_candidate(slice: &[u32], width: usize) -> Option<(u32, u64)> {
    let group_row_count = slice.len();
    assert!(
        group_row_count <= MINI_BLOCK_ROWS,
        "the exception mask has one bit per row of a single group"
    );
    let dense_bytes = packed_group_bytes(group_row_count, width);
    if group_row_count <= 1 || sparse_group_wire_len(1, width) >= dense_bytes {
        return None;
    }

    let mut candidates = [0u32; 3];
    let mut counts = [0u8; 3];
    // Misra-Gries heavy hitters with three counters: count a tracked id, else track it in a free
    // slot, else decrement every counter.
    for &id in slice {
        let tracked = (0..3).find(|&slot| counts[slot] > 0 && candidates[slot] == id);
        if let Some(slot) = tracked {
            counts[slot] += 1;
        } else if let Some(slot) = counts.iter().position(|&count| count == 0) {
            candidates[slot] = id;
            counts[slot] = 1;
        } else {
            for count in &mut counts {
                *count -= 1;
            }
        }
    }

    let mut exact_counts = [0usize; 3];
    for &id in slice {
        for slot in 0..3 {
            if counts[slot] > 0 && id == candidates[slot] {
                exact_counts[slot] += 1;
            }
        }
    }
    let mut best_id = 0u32;
    let mut best_frequency = 0usize;
    for slot in 0..3 {
        if counts[slot] == 0 {
            continue;
        }
        let candidate = candidates[slot];
        let frequency = exact_counts[slot];
        // The most frequent id wins; a tie goes to the smaller id.
        let better = match frequency.cmp(&best_frequency) {
            Ordering::Greater => true,
            Ordering::Equal => frequency > 0 && candidate < best_id,
            Ordering::Less => false,
        };
        if better {
            best_frequency = frequency;
            best_id = candidate;
        }
    }
    if best_frequency == 0 || best_frequency >= group_row_count {
        return None;
    }
    let exception_count = group_row_count - best_frequency;
    let sparse_bytes = sparse_group_wire_len(exception_count, width);
    if sparse_bytes >= dense_bytes {
        return None;
    }
    let mut exception_mask = 0u64;
    for (lane, &id) in slice.iter().enumerate() {
        if id != best_id {
            exception_mask |= 1u64 << lane;
        }
    }
    assert_eq!(
        exception_mask.count_ones() as usize,
        exception_count,
        "every row not holding best_id is an exception lane"
    );
    Some((best_id, exception_mask))
}

enum GroupPlan {
    Const(u32),
    Packed,
    Rle { num_runs: u8 },
    Sparse { base_id: u32, exception_mask: u64 },
}

/// Owned per-group tables of a [`MiniBlockIds`] under construction. `group_offsets` stays empty
/// unless some group is Packed, Rle, or Sparse.
struct GroupTablesBuilder {
    constant: Vec<u32>,
    group_offsets: Vec<u32>,
    has_offsets: bool,
}

impl GroupTablesBuilder {
    fn new(group_count: usize, has_offsets: bool) -> Self {
        Self {
            constant: Vec::with_capacity(group_count),
            group_offsets: Vec::with_capacity(if has_offsets { group_count } else { 0 }),
            has_offsets,
        }
    }

    fn push_constant(&mut self, id: u32) {
        assert!(
            id < SPARSE_FLAG,
            "constant ID must have bit 31 clear so it does not collide with SPARSE_FLAG"
        );
        self.constant.push(id);
        if self.has_offsets {
            self.group_offsets.push(0);
        }
    }

    fn push_sparse(&mut self, base_id: u32, offset: u32) {
        assert!(self.has_offsets, "a Sparse group needs the offset table");
        assert!(
            base_id < SPARSE_FLAG - 2,
            "sparse base_id must fit in 31 bits below RLE_GROUP and PACKED_GROUP"
        );
        self.constant.push(base_id | SPARSE_FLAG);
        self.group_offsets.push(offset);
    }

    fn push_rle(&mut self, offset: u32) {
        assert!(self.has_offsets, "an Rle group needs the offset table");
        self.constant.push(RLE_GROUP);
        self.group_offsets.push(offset);
    }

    fn push_packed(&mut self, offset: u32) {
        assert!(self.has_offsets, "a Packed group needs the offset table");
        self.constant.push(PACKED_GROUP);
        self.group_offsets.push(offset);
    }
}

/// Verify that a partial packed/sparse group at `group_offset` has zero trailing padding bits and
/// return its byte length in `raw_packed`.
#[inline]
fn check_packed_group_padding(
    raw_packed: &[u8],
    group_offset: usize,
    count: usize,
    width: usize,
) -> Result<usize, FrseError> {
    let bytes = packed_group_bytes(count, width);
    let trailing_bits = (count * width) & BYTE_BIT_MASK;
    if trailing_bits != 0 && (raw_packed[group_offset + bytes - 1] >> trailing_bits) != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block packed group has non-zero padding bits",
        });
    }
    Ok(bytes)
}

// ================================================================================================
// ZERO-COPY `MiniBlockIdsView<'a>` (fixed-stride indexed wire format)
// ================================================================================================

pub(crate) const INDEXED_HEADER_BYTES: usize = 4;

impl MiniBlockIds {
    /// Canonical header flags byte (`bytes[1]`) for this `MiniBlockIds`.
    #[inline]
    fn wire_flags(&self) -> u8 {
        if self.bit_width == 0 {
            return 0;
        }
        let mut flags = 0u8;
        if self.packed_data.is_empty() {
            flags |= MINI_FLAG_ALL_CONST;
        } else if self.packed_data.len() <= usize::from(u16::MAX) {
            flags |= MINI_FLAG_OFFSET_U16;
        }
        if (self.dict_count as usize) <= MINI_CONST_U16_MAX_DICT {
            flags |= MINI_FLAG_CONST_U16;
        }
        flags
    }

    /// Exact serialized byte length produced by [`Self::write_indexed_wire`].
    #[inline]
    #[must_use]
    pub(crate) fn indexed_wire_len(&self) -> usize {
        if self.bit_width == 0 {
            return INDEXED_HEADER_BYTES;
        }
        let flags = self.wire_flags();
        let group_count = self.group_constant.len();
        let const_stride = if (flags & MINI_FLAG_CONST_U16) != 0 {
            size_of::<u16>()
        } else {
            size_of::<u32>()
        };
        let off_stride = if (flags & MINI_FLAG_ALL_CONST) != 0 {
            0
        } else if (flags & MINI_FLAG_OFFSET_U16) != 0 {
            size_of::<u16>()
        } else {
            size_of::<u32>()
        };
        INDEXED_HEADER_BYTES + group_count * (const_stride + off_stride) + self.packed_data.len()
    }

    /// Serialize this `MiniBlockIds` array in the compact zero-copy indexed wire format:
    /// `[bit_width: u8][flags: u8][0, 0][group_constant][group_offsets][packed_data]`.
    pub(crate) fn write_indexed_wire(&self, out: &mut Vec<u8>) {
        let flags = self.wire_flags();
        out.push(self.bit_width);
        out.push(flags);
        out.extend_from_slice(&[0u8; 2]);
        if self.bit_width == 0 {
            return;
        }

        if (flags & MINI_FLAG_CONST_U16) != 0 {
            for &kind_or_const in &self.group_constant {
                let encoded: u16 = if kind_or_const == PACKED_GROUP {
                    PACKED_GROUP_U16
                } else if kind_or_const == RLE_GROUP {
                    RLE_GROUP_U16
                } else if (kind_or_const & SPARSE_FLAG) != 0 {
                    narrow::<u16, u32>(kind_or_const & !SPARSE_FLAG) | SPARSE_FLAG_U16
                } else {
                    narrow::<u16, u32>(kind_or_const)
                };
                out.extend_from_slice(&encoded.to_le_bytes());
            }
        } else {
            for &kind_or_const in &self.group_constant {
                out.extend_from_slice(&kind_or_const.to_le_bytes());
            }
        }

        if (flags & MINI_FLAG_ALL_CONST) == 0 {
            if (flags & MINI_FLAG_OFFSET_U16) != 0 {
                for &offset in &self.group_offsets {
                    out.extend_from_slice(&narrow::<u16, u32>(offset).to_le_bytes());
                }
            } else {
                for &offset in &self.group_offsets {
                    out.extend_from_slice(&offset.to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&self.packed_data);
    }
}

/// Zero-copy borrowed view over a compact fixed-stride indexed `MiniBlockIds` wire section.
///
/// Opens in strict `O(1)` with zero heap allocations and requires NO `+8B` trailing padding on
/// `packed_data`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MiniBlockIdsView<'a> {
    row_count: u32,
    bit_width: u8,
    flags: u8,
    group_kind_or_const: &'a [u8],
    group_packed_offset: &'a [u8],
    packed_data: &'a [u8],
    id_mask: u32,
}

impl<'a> MiniBlockIdsView<'a> {
    /// Open an indexed `MiniBlockIds` section in strict `O(1)` time (for trusted or CRC-verified
    /// wire buffers).
    pub(crate) fn open_trusted(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
    ) -> Result<Self, FrseError> {
        if bytes.len() < INDEXED_HEADER_BYTES {
            return Err(FrseError::Truncated {
                expected: INDEXED_HEADER_BYTES as u64,
                actual: bytes.len() as u64,
            });
        }
        let bit_width = bytes[0];
        let flags = bytes[1];
        if (flags & !MINI_FLAGS_KNOWN) != 0 || bytes[2] != 0 || bytes[3] != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "invalid mini-block header flags",
            });
        }
        if bit_width != id_bit_width(dict_count as usize) {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block bit_width does not match the anchor count",
            });
        }
        if bit_width == 0 {
            return Self::open_width_zero(bytes, row_count, flags);
        }
        Self::open_nonzero_width(bytes, row_count, dict_count, bit_width, flags)
    }

    fn open_width_zero(bytes: &'a [u8], row_count: u32, flags: u8) -> Result<Self, FrseError> {
        if flags != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block must have zero header flags",
            });
        }
        if bytes.len() != INDEXED_HEADER_BYTES {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block must carry no trailing bytes",
            });
        }
        Ok(Self {
            row_count,
            bit_width: 0,
            flags: 0,
            group_kind_or_const: &[],
            group_packed_offset: &[],
            packed_data: &[],
            id_mask: 0,
        })
    }

    fn open_nonzero_width(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
        bit_width: u8,
        flags: u8,
    ) -> Result<Self, FrseError> {
        let expect_const_u16 = (dict_count as usize) <= MINI_CONST_U16_MAX_DICT;
        if ((flags & MINI_FLAG_CONST_U16) != 0) != expect_const_u16 {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block const directory width",
            });
        }
        let all_const = (flags & MINI_FLAG_ALL_CONST) != 0;
        let offset_u16 = (flags & MINI_FLAG_OFFSET_U16) != 0;
        if all_const && offset_u16 {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block ALL_CONST cannot combine with OFFSET_U16",
            });
        }
        let group_count = (row_count as usize).div_ceil(MINI_BLOCK_ROWS);
        let const_stride = if expect_const_u16 {
            size_of::<u16>()
        } else {
            size_of::<u32>()
        };
        let off_stride = if all_const {
            0
        } else if offset_u16 {
            size_of::<u16>()
        } else {
            size_of::<u32>()
        };
        let offset_start = INDEXED_HEADER_BYTES + group_count * const_stride;
        let packed_start = offset_start + group_count * off_stride;
        if bytes.len() < packed_start {
            return Err(FrseError::Truncated {
                expected: packed_start as u64,
                actual: bytes.len() as u64,
            });
        }
        let packed_data = &bytes[packed_start..];
        if all_const != packed_data.is_empty() {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block ALL_CONST flag vs packed payload",
            });
        }
        if !all_const && (packed_data.len() <= usize::from(u16::MAX)) != offset_u16 {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block offset directory width",
            });
        }
        Ok(Self {
            row_count,
            bit_width,
            flags,
            group_kind_or_const: &bytes[INDEXED_HEADER_BYTES..offset_start],
            group_packed_offset: &bytes[offset_start..packed_start],
            packed_data,
            id_mask: bit_mask(bit_width),
        })
    }

    #[inline(always)]
    fn read_kind_or_const(&self, group_index: usize) -> u32 {
        if self.bit_width == 0 {
            return 0;
        }
        if (self.flags & MINI_FLAG_CONST_U16) != 0 {
            let off = group_index * 2;
            let raw = u16::from_le_bytes([
                self.group_kind_or_const[off],
                self.group_kind_or_const[off + 1],
            ]);
            if raw == PACKED_GROUP_U16 {
                PACKED_GROUP
            } else if raw == RLE_GROUP_U16 {
                RLE_GROUP
            } else if (raw & SPARSE_FLAG_U16) != 0 {
                u32::from(raw & !SPARSE_FLAG_U16) | SPARSE_FLAG
            } else {
                u32::from(raw)
            }
        } else {
            read_le_u32(self.group_kind_or_const, group_index)
        }
    }

    /// Validate an untrusted indexed `MiniBlockIds` section with zero heap allocations:
    /// checks header, directory widths/offsets, inline sparse masks, canonical RLE groups, zero
    /// trailing padding bits, exact packed payload coverage, and every dictionary ID `< dict_count`.
    pub(crate) fn validate(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
    ) -> Result<Self, FrseError> {
        let view = Self::open_trusted(bytes, row_count, dict_count)?;
        if row_count > 0 && dict_count == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "non-empty mini-block cannot reference empty dictionary",
            });
        }
        if view.bit_width == 0 {
            return Ok(view);
        }
        let width = usize::from(view.bit_width);
        let mut state = GroupValidateState {
            expected_offset: 0,
            dict_count,
            ids_fill_width: width > 0 && (1u64 << width) == u64::from(dict_count),
            buf: [0u32; MINI_BLOCK_ROWS],
        };

        for group_index in 0..view.group_count() {
            let kind_or_const = view.read_kind_or_const(group_index);
            let offset = view.group_offset(group_index);
            let count = group_row_count(row_count as usize, group_index);

            if kind_or_const == PACKED_GROUP {
                view.validate_packed_group(count, offset, &mut state)?;
            } else if kind_or_const == RLE_GROUP {
                view.validate_rle_group(count, offset, &mut state)?;
            } else if (kind_or_const & SPARSE_FLAG) != 0 {
                view.validate_sparse_group(
                    count,
                    kind_or_const & !SPARSE_FLAG,
                    offset,
                    &mut state,
                )?;
            } else {
                if kind_or_const >= dict_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block constant ID out of anchor bounds",
                    });
                }
                if offset != 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block constant group must have zero packed offset",
                    });
                }
            }
        }
        if u64_to_usize(state.expected_offset) != view.packed_data.len() {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed groups do not cover the packed payload",
            });
        }
        Ok(view)
    }

    fn validate_rle_group(
        &self,
        count: usize,
        offset: usize,
        state: &mut GroupValidateState,
    ) -> Result<(), FrseError> {
        let width = usize::from(self.bit_width);
        if width == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block cannot contain RLE groups",
            });
        }
        if offset != u64_to_usize(state.expected_offset) {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block RLE group offset mismatch",
            });
        }
        if offset >= self.packed_data.len() {
            return Err(FrseError::Truncated {
                expected: (offset + 1) as u64,
                actual: self.packed_data.len() as u64,
            });
        }
        let num_runs = usize::from(self.packed_data[offset]);
        if num_runs < 2 || num_runs >= count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block RLE run count out of canonical range",
            });
        }
        let rle_bytes = rle_group_wire_len(num_runs, width);
        if rle_bytes >= packed_group_bytes(count, width) {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block RLE group is not smaller than packed",
            });
        }
        let lens_start = offset + 1;
        let ids_start = lens_start + num_runs;
        if ids_start > self.packed_data.len() {
            return Err(FrseError::Truncated {
                expected: ids_start as u64,
                actual: self.packed_data.len() as u64,
            });
        }
        let mut total_rows = 0usize;
        for &len_m1 in &self.packed_data[lens_start..ids_start] {
            total_rows += usize::from(len_m1) + 1;
        }
        if total_rows != count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block RLE run lengths do not sum to group length",
            });
        }
        let end = self.check_packed_span(ids_start, num_runs, width)?;
        self.unpack_packed_lanes_at(ids_start, num_runs, &mut state.buf);
        for r in 0..num_runs {
            let id = state.buf[r];
            if !state.ids_fill_width && id >= state.dict_count {
                return Err(FrseError::CorruptBlock {
                    detail: "mini-block RLE ID out of anchor bounds",
                });
            }
            if r > 0 && id == state.buf[r - 1] {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical mini-block RLE has equal adjacent run IDs",
                });
            }
        }
        // RLE is canonical iff strictly smaller than Sparse as well (matching `encode_plan_groups`).
        check_rle_beats_sparse(
            &self.packed_data[lens_start..ids_start],
            &state.buf[..num_runs],
            count,
            width,
            rle_bytes,
        )?;
        state.expected_offset = narrow(end);
        Ok(())
    }

    fn validate_packed_group(
        &self,
        count: usize,
        offset: usize,
        state: &mut GroupValidateState,
    ) -> Result<(), FrseError> {
        let width = usize::from(self.bit_width);
        if width == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block cannot contain packed groups",
            });
        }
        let expected = u64_to_usize(state.expected_offset);
        if offset != expected {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed group offset mismatch",
            });
        }
        let end = self.check_packed_span(expected, count, width)?;
        if !state.ids_fill_width {
            self.unpack_packed_lanes_at(expected, count, &mut state.buf);
            if state.buf[..count].iter().any(|&id| id >= state.dict_count) {
                return Err(FrseError::CorruptBlock {
                    detail: "mini-block packed ID out of anchor bounds",
                });
            }
        }
        state.expected_offset = narrow(end);
        Ok(())
    }

    fn validate_sparse_group(
        &self,
        count: usize,
        base_id: u32,
        offset: usize,
        state: &mut GroupValidateState,
    ) -> Result<(), FrseError> {
        let width = usize::from(self.bit_width);
        if width == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block cannot contain sparse groups",
            });
        }
        if base_id >= state.dict_count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse base ID out of anchor bounds",
            });
        }
        if offset != u64_to_usize(state.expected_offset) {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse group offset mismatch",
            });
        }
        let (exc_start, sparse_mask, exception_count) = self.read_sparse_mask(count, offset)?;
        let sparse_bytes = sparse_group_wire_len(exception_count, width);
        if sparse_bytes >= packed_group_bytes(count, width) {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse group is not smaller than packed",
            });
        }
        let end = self.check_packed_span(exc_start, exception_count, width)?;
        self.unpack_packed_lanes_at(exc_start, exception_count, &mut state.buf);
        for &id in &state.buf[..exception_count] {
            if !state.ids_fill_width && id >= state.dict_count {
                return Err(FrseError::CorruptBlock {
                    detail: "mini-block sparse exception ID out of anchor bounds",
                });
            }
            if id == base_id {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical mini-block sparse exception equals base_id",
                });
            }
        }
        // Sparse is canonical iff no larger than RLE (Sparse wins ties in `encode_plan_groups`).
        let num_runs =
            count_sparse_runs(count, base_id, sparse_mask, &state.buf[..exception_count]);
        if num_runs < count && rle_group_wire_len(num_runs, width) < sparse_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse group is larger than RLE",
            });
        }
        state.expected_offset = narrow(end);
        Ok(())
    }

    fn read_sparse_mask(
        &self,
        count: usize,
        offset: usize,
    ) -> Result<(usize, u64, usize), FrseError> {
        let Some(exc_start) = offset.checked_add(size_of::<u64>()) else {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse mask offset overflow",
            });
        };
        if exc_start > self.packed_data.len() {
            return Err(FrseError::Truncated {
                expected: exc_start as u64,
                actual: self.packed_data.len() as u64,
            });
        }
        let sparse_mask = u64::from_le_bytes(
            *self.packed_data[offset..]
                .first_chunk::<8>()
                .expect("checked offset + 8 <= packed_data.len()"),
        );
        if sparse_mask == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse group has empty exception mask",
            });
        }
        if (sparse_mask & !word_tail_mask(count)) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse mask sets bit past group length",
            });
        }
        let exception_count = sparse_mask.count_ones() as usize;
        if exception_count >= count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse group has no base lanes",
            });
        }
        Ok((exc_start, sparse_mask, exception_count))
    }

    fn check_packed_span(
        &self,
        offset: usize,
        count: usize,
        width: usize,
    ) -> Result<usize, FrseError> {
        let group_bytes = packed_group_bytes(count, width);
        let Some(end) = offset.checked_add(group_bytes) else {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed offset overflow",
            });
        };
        if end > self.packed_data.len() {
            return Err(FrseError::Truncated {
                expected: end as u64,
                actual: self.packed_data.len() as u64,
            });
        }
        check_packed_group_padding(self.packed_data, offset, count, width)?;
        Ok(end)
    }

    #[cfg(test)]
    #[inline(always)]
    #[must_use]
    pub(crate) const fn row_count(&self) -> u32 {
        self.row_count
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn group_count(&self) -> usize {
        (self.row_count as usize).div_ceil(MINI_BLOCK_ROWS)
    }

    #[cfg(test)]
    #[inline(always)]
    #[must_use]
    pub(crate) const fn packed_data_len(&self) -> usize {
        self.packed_data.len()
    }

    #[inline(always)]
    #[must_use]
    fn group_kind(&self, group_index: usize) -> GroupKind {
        let kind_or_const = self.read_kind_or_const(group_index);
        if kind_or_const == PACKED_GROUP {
            GroupKind::Packed
        } else if kind_or_const == RLE_GROUP {
            GroupKind::Rle
        } else if (kind_or_const & SPARSE_FLAG) != 0 {
            let base_id = kind_or_const & !SPARSE_FLAG;
            let offset = self.group_offset(group_index);
            let exception_mask = u64::from_le_bytes(
                *self.packed_data[offset..]
                    .first_chunk::<8>()
                    .expect("validated sparse group starts with 8-byte exception mask"),
            );
            GroupKind::Sparse {
                base_id,
                exception_mask,
            }
        } else {
            GroupKind::Constant(kind_or_const)
        }
    }

    #[inline(always)]
    fn group_offset(&self, group_index: usize) -> usize {
        if self.group_packed_offset.is_empty() {
            return 0;
        }
        if (self.flags & MINI_FLAG_OFFSET_U16) != 0 {
            let off = group_index * 2;
            usize::from(u16::from_le_bytes([
                self.group_packed_offset[off],
                self.group_packed_offset[off + 1],
            ]))
        } else {
            read_le_u32(self.group_packed_offset, group_index) as usize
        }
    }

    /// Load a single packed lane starting at byte offset `data_start` inside `packed_data`, with
    /// safe stack-tail handling when within 8 bytes of the end of `packed_data`.
    #[inline(always)]
    fn read_packed_lane_at(&self, data_start: usize, packed_lane: usize) -> u32 {
        let width = usize::from(self.bit_width);
        if width == 8 {
            return u32::from(self.packed_data[data_start + packed_lane]);
        }
        let bit_offset = packed_lane * width;
        let byte_pos = data_start + (bit_offset >> BYTE_SHIFT);
        let shift = bit_offset & BYTE_BIT_MASK;
        let word = load_u64_le_tail_safe(self.packed_data, byte_pos);
        low_u32(word >> shift) & self.id_mask
    }

    /// Load the 64-lane 1-bit packed word for `group_index` (`bit_width() == 1`) with safe
    /// stack-tail handling.
    #[cfg(test)]
    #[inline(always)]
    fn packed_u1_word(&self, group_index: usize) -> u64 {
        assert_eq!(self.bit_width, 1, "packed_u1_word requires bit_width == 1");
        load_u64_le_tail_safe(self.packed_data, self.group_offset(group_index))
    }

    /// Look up the dictionary ID for `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub(crate) fn id_at(&self, row_id: usize) -> u32 {
        assert!(row_id < self.row_count as usize, "row_id out of bounds");
        let group_index = row_id >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_id & MINI_BLOCK_ROW_MASK;
        match self.group_kind(group_index) {
            GroupKind::Constant(constant_id) => constant_id,
            GroupKind::Rle => {
                let offset = self.group_offset(group_index);
                let num_runs = usize::from(self.packed_data[offset]);
                let lens = &self.packed_data[offset + 1..offset + 1 + num_runs];
                let mut pos = 0usize;
                for (r, &len_m1) in lens.iter().enumerate() {
                    pos += usize::from(len_m1) + 1;
                    if lane < pos {
                        return self.read_packed_lane_at(offset + 1 + num_runs, r);
                    }
                }
                unreachable!("validated RLE group runs sum to group length")
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let lane_bit = 1u64 << lane;
                if (exception_mask & lane_bit) == 0 {
                    base_id
                } else {
                    let packed_lane = (exception_mask & (lane_bit - 1)).count_ones() as usize;
                    let exc_start = self.group_offset(group_index) + size_of::<u64>();
                    self.read_packed_lane_at(exc_start, packed_lane)
                }
            }
            GroupKind::Packed => self.read_packed_lane_at(self.group_offset(group_index), lane),
        }
    }

    /// Unpack `count` bit-packed values starting at `group_start` into `dst[..count]` for
    /// compile-time `WIDTH` in `1..=8`, using a stack tail buffer on the final group when
    /// `packed_data` has no trailing `+8B` padding.
    #[inline(always)]
    fn unpack_packed_u8_const<const WIDTH: usize>(
        &self,
        group_start: usize,
        count: usize,
        dst: &mut [u8; MINI_BLOCK_ROWS],
    ) {
        const {
            assert!(
                WIDTH >= 1 && WIDTH <= 8,
                "unpack_packed_u8_const requires bit width in 1..=8"
            );
        }
        if count == 0 {
            return;
        }
        let group_bytes = packed_group_bytes(count, WIDTH);
        match WIDTH {
            8 => dst[..count].copy_from_slice(&self.packed_data[group_start..group_start + count]),
            1 => {
                let src = &self.packed_data[group_start..group_start + group_bytes];
                let (octets, _) = dst.as_chunks_mut::<8>();
                for (octet, &byte) in octets.iter_mut().zip(src) {
                    octet[0] = byte & 1;
                    octet[1] = (byte >> 1) & 1;
                    octet[2] = (byte >> 2) & 1;
                    octet[3] = (byte >> 3) & 1;
                    octet[4] = (byte >> 4) & 1;
                    octet[5] = (byte >> 5) & 1;
                    octet[6] = (byte >> 6) & 1;
                    octet[7] = byte >> 7;
                }
            }
            2 => {
                let src = &self.packed_data[group_start..group_start + group_bytes];
                let (quads, _) = dst.as_chunks_mut::<4>();
                for (quad, &byte) in quads.iter_mut().zip(src) {
                    quad[0] = byte & 0x03;
                    quad[1] = (byte >> 2) & 0x03;
                    quad[2] = (byte >> 4) & 0x03;
                    quad[3] = byte >> 6;
                }
            }
            4 => {
                let src = &self.packed_data[group_start..group_start + group_bytes];
                let (pairs, _) = dst.as_chunks_mut::<2>();
                for (pair, &byte) in pairs.iter_mut().zip(src) {
                    pair[0] = byte & 0x0F;
                    pair[1] = byte >> 4;
                }
            }
            _ => {
                if group_start + group_bytes + 8 <= self.packed_data.len() {
                    let data = &self.packed_data[group_start..group_start + group_bytes + 8];
                    unpack_octets_u8::<WIDTH>(data, count, dst);
                } else {
                    let mut padded = [0u8; MINI_BLOCK_ROWS + 8];
                    padded[..group_bytes]
                        .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
                    unpack_octets_u8::<WIDTH>(&padded[..group_bytes + 8], count, dst);
                }
            }
        }
    }

    #[inline(always)]
    fn unpack_packed_1bit_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        const BYTE_REPLICATE_IDX: [[u8; 16]; 4] = [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7],
        ];
        let group_bytes = packed_group_bytes(count, 1);
        let mut pad = [0u8; 16];
        pad[..group_bytes]
            .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
        let bytes = u8x16::from_slice(simd, &pad);
        let bit_masks = u8x16::from_slice(
            simd,
            &[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128],
        );
        let one = u8x16::splat(simd, 1);
        let zero = u8x16::splat(simd, 0);
        let (dst_chunks, _) = out.as_chunks_mut::<16>();
        // Replicate byte 0 across lanes 0..8 and byte 1 across lanes 8..16, then test bit
        // `lane % 8` in parallel to unpack 16 1-bit codes per iteration.
        for k in 0..count.div_ceil(16) {
            let replicated = bytes.swizzle_dyn(u8x16::from_slice(simd, &BYTE_REPLICATE_IDX[k]));
            let bits = (replicated & bit_masks)
                .simd_eq(bit_masks)
                .select(one, zero);
            store_u8x16_as_u32(bits, &mut dst_chunks[k]);
        }
    }

    #[inline(always)]
    fn unpack_packed_2bit_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let group_bytes = packed_group_bytes(count, 2);
        let p = if group_bytes == 16 {
            u8x16::from_slice(simd, &self.packed_data[group_start..group_start + 16])
        } else {
            let mut pad = [0u8; 16];
            pad[..group_bytes]
                .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
            u8x16::from_slice(simd, &pad)
        };
        let mask = u8x16::splat(simd, 0x03);
        let (b0, b1, b2, b3) = (p & mask, (p >> 2) & mask, (p >> 4) & mask, p >> 6);
        let (dst_chunks, _) = out.as_chunks_mut::<16>();
        // 4-way transpose of 2-bit bit-planes (b0..b3 = bits 0..1, 2..3, 4..5, 6..7 of each byte):
        // zip u8 pairs into (b0,b1)/(b2,b3), then zip u16 pairs into sequential row order 0..63.
        let lo01: u16x8<S> = b0.zip_low(b1).bitcast();
        let lo23: u16x8<S> = b2.zip_low(b3).bitcast();
        store_u8x16_as_u32(lo01.zip_low(lo23).bitcast(), &mut dst_chunks[0]);
        if count > 16 {
            store_u8x16_as_u32(lo01.zip_high(lo23).bitcast(), &mut dst_chunks[1]);
        }
        if count > 32 {
            let hi01: u16x8<S> = b0.zip_high(b1).bitcast();
            let hi23: u16x8<S> = b2.zip_high(b3).bitcast();
            store_u8x16_as_u32(hi01.zip_low(hi23).bitcast(), &mut dst_chunks[2]);
            if count > 48 {
                store_u8x16_as_u32(hi01.zip_high(hi23).bitcast(), &mut dst_chunks[3]);
            }
        }
    }

    #[inline(always)]
    fn unpack_packed_4bit_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let mask = u8x16::splat(simd, 0x0F);
        let (dst_chunks, _) = out.as_chunks_mut::<16>();
        let mut pad = [0u8; 32];
        let src: &[u8] = if count == MINI_BLOCK_ROWS {
            &self.packed_data[group_start..group_start + 32]
        } else {
            let group_bytes = packed_group_bytes(count, 4);
            pad[..group_bytes]
                .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
            &pad
        };
        let p0 = u8x16::from_slice(simd, &src[0..16]);
        let (lo0, hi0) = (p0 & mask, p0 >> 4);
        store_u8x16_as_u32(lo0.zip_low(hi0), &mut dst_chunks[0]);
        if count > 16 {
            store_u8x16_as_u32(lo0.zip_high(hi0), &mut dst_chunks[1]);
        }
        if count > 32 {
            let p1 = u8x16::from_slice(simd, &src[16..32]);
            let (lo1, hi1) = (p1 & mask, p1 >> 4);
            store_u8x16_as_u32(lo1.zip_low(hi1), &mut dst_chunks[2]);
            if count > 48 {
                store_u8x16_as_u32(lo1.zip_high(hi1), &mut dst_chunks[3]);
            }
        }
    }

    #[inline(always)]
    fn unpack_packed_8bit_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        if count == MINI_BLOCK_ROWS {
            let src = &self.packed_data[group_start..group_start + MINI_BLOCK_ROWS];
            let (src_chunks, _) = src.as_chunks::<16>();
            let (dst_chunks, _) = out.as_chunks_mut::<16>();
            for k in 0..4 {
                store_u8x16_as_u32(u8x16::from_slice(simd, &src_chunks[k]), &mut dst_chunks[k]);
            }
        } else {
            let mut pad = [0u8; MINI_BLOCK_ROWS];
            pad[..count].copy_from_slice(&self.packed_data[group_start..group_start + count]);
            widen_u8_64_to_u32(simd, &pad, count, out);
        }
    }

    #[inline(always)]
    fn unpack_packed_16bit_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        #[cfg(target_endian = "little")]
        {
            let (dst_chunks, _) = out.as_chunks_mut::<8>();
            if count == MINI_BLOCK_ROWS {
                let src = &self.packed_data[group_start..group_start + MINI_BLOCK_ROWS * 2];
                let (src_chunks, _) = src.as_chunks::<16>();
                for k in 0..8 {
                    store_u16x8_as_u32(
                        u8x16::from_slice(simd, &src_chunks[k]).bitcast(),
                        &mut dst_chunks[k],
                    );
                }
            } else {
                let mut pad = [0u8; MINI_BLOCK_ROWS * 2];
                pad[..count * 2]
                    .copy_from_slice(&self.packed_data[group_start..group_start + count * 2]);
                let (src_chunks, _) = pad.as_chunks::<16>();
                for k in 0..count.div_ceil(8) {
                    store_u16x8_as_u32(
                        u8x16::from_slice(simd, &src_chunks[k]).bitcast(),
                        &mut dst_chunks[k],
                    );
                }
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = simd;
            let bytes = &self.packed_data[group_start..group_start + count * 2];
            let (chunks, _) = bytes.as_chunks::<2>();
            for (dst, &chunk) in out.iter_mut().zip(chunks) {
                *dst = u32::from(u16::from_le_bytes(chunk));
            }
        }
    }

    /// Pure 128-bit `fearless_simd` unpack for hot power-of-two bit widths (`1, 2, 4, 8, 16`),
    /// compiled once per SIMD level without scalar-fallback SVE auto-vectorization or caller bloat.
    #[inline(never)]
    fn unpack_packed_pow2_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        simd.vectorize(
            #[inline(always)]
            || match self.bit_width {
                1 => self.unpack_packed_1bit_simd(simd, group_start, count, out),
                2 => self.unpack_packed_2bit_simd(simd, group_start, count, out),
                4 => self.unpack_packed_4bit_simd(simd, group_start, count, out),
                8 => self.unpack_packed_8bit_simd(simd, group_start, count, out),
                16 => self.unpack_packed_16bit_simd(simd, group_start, count, out),
                _ => unreachable!("unpack_packed_pow2_simd handles bit widths 1, 2, 4, 8, 16"),
            },
        );
    }

    #[inline(never)]
    fn unpack_packed_u8_odd(
        &self,
        bw: u8,
        group_start: usize,
        count: usize,
        u8_buf: &mut [u8; MINI_BLOCK_ROWS],
    ) {
        match bw {
            3 => self.unpack_packed_u8_const::<3>(group_start, count, u8_buf),
            5 => self.unpack_packed_u8_const::<5>(group_start, count, u8_buf),
            6 => self.unpack_packed_u8_const::<6>(group_start, count, u8_buf),
            7 => self.unpack_packed_u8_const::<7>(group_start, count, u8_buf),
            _ => unreachable!("unpack_packed_u8_odd handles bit widths 3, 5, 6, 7"),
        }
    }

    #[inline(never)]
    fn widen_u8_64_to_u32_simd<S: Simd>(
        simd: S,
        src: &[u8; MINI_BLOCK_ROWS],
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        simd.vectorize(
            #[inline(always)]
            || widen_u8_64_to_u32(simd, src, count, out),
        );
    }

    #[inline(never)]
    fn unpack_packed_wide_lanes_at(
        &self,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let width = usize::from(self.bit_width);
        let group_bytes = packed_group_bytes(count, width);
        let mask = self.id_mask;
        let target = &mut out[..count];
        if group_start + group_bytes + 8 <= self.packed_data.len() {
            let data = &self.packed_data[group_start..group_start + group_bytes + 8];
            unpack_wide_slice(data, width, mask, target);
        } else {
            let mut padded = [0u8; MINI_BLOCK_ROWS * 4 + 8];
            padded[..group_bytes]
                .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
            unpack_wide_slice(&padded[..group_bytes + 8], width, mask, target);
        }
    }

    /// Unpack `count` bit-packed lanes starting at byte offset `group_start` into `out[..count]`
    /// using explicit 128-bit `fearless_simd` widening for common bit widths (`1, 2, 4, 8, 16`
    /// plus `u8 -> u32` widening for `3, 5, 6, 7`), compiled once per SIMD level so caller loops
    /// never duplicate the 14-width unpack table.
    #[inline(never)]
    fn unpack_packed_lanes_at_simd<S: Simd>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        if count == 0 {
            return;
        }
        match self.bit_width {
            0 => out[..count].fill(0),
            1 | 2 | 4 | 8 | 16 => self.unpack_packed_pow2_simd(simd, group_start, count, out),
            bw @ (3 | 5 | 6 | 7) => {
                let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
                self.unpack_packed_u8_odd(bw, group_start, count, &mut u8_buf);
                Self::widen_u8_64_to_u32_simd(simd, &u8_buf, count, out);
            }
            _ => self.unpack_packed_wide_lanes_at(group_start, count, out),
        }
    }

    #[inline(never)]
    fn unpack_packed_lanes_at_level(
        &self,
        level: Level,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        dispatch!(level, simd => {
            self.unpack_packed_lanes_at_simd(simd, group_start, count, out);
        });
    }

    /// Unpack `count` bit-packed lanes starting at byte offset `group_start` into `out[..count]`
    /// with safe stack-tail handling.
    #[inline(never)]
    fn unpack_packed_lanes_at(
        &self,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        self.unpack_packed_lanes_at_level(Level::new(), group_start, count, out);
    }

    #[inline(never)]
    fn unpack_group_simd<S: Simd>(
        &self,
        simd: S,
        group_index: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) -> usize {
        let count = group_row_count(self.row_count as usize, group_index);
        match self.group_kind(group_index) {
            GroupKind::Constant(constant_id) => out[..count].fill(constant_id),
            GroupKind::Rle => {
                let offset = self.group_offset(group_index);
                let num_runs = usize::from(self.packed_data[offset]);
                let lens = &self.packed_data[offset + 1..offset + 1 + num_runs];
                let mut run_ids = [0u32; MINI_BLOCK_ROWS];
                self.unpack_packed_lanes_at_simd(
                    simd,
                    offset + 1 + num_runs,
                    num_runs,
                    &mut run_ids,
                );
                let mut pos = 0usize;
                for r in 0..num_runs {
                    let run_len = usize::from(lens[r]) + 1;
                    out[pos..pos + run_len].fill(run_ids[r]);
                    pos += run_len;
                }
            }
            GroupKind::Packed => {
                self.unpack_packed_lanes_at_simd(simd, self.group_offset(group_index), count, out);
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let mut exc_buf = [0u32; MINI_BLOCK_ROWS];
                let exc_count = exception_mask.count_ones() as usize;
                let exc_start = self.group_offset(group_index) + size_of::<u64>();
                self.unpack_packed_lanes_at_simd(simd, exc_start, exc_count, &mut exc_buf);
                out[..count].fill(base_id);
                let mut mask = exception_mask;
                let mut exc_idx = 0usize;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    out[lane] = exc_buf[exc_idx];
                    exc_idx += 1;
                    mask &= mask - 1;
                }
            }
        }
        count
    }

    #[inline(never)]
    fn unpack_group_at_level(
        &self,
        level: Level,
        group_index: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) -> usize {
        dispatch!(level, simd => self.unpack_group_simd(simd, group_index, out))
    }

    /// Materialize all dictionary IDs of 64-row group `group_index` (`Constant`, `Packed`, or
    /// `Sparse`) into `out[..count]` and return `count` (`1..=64`).
    #[inline]
    pub(crate) fn unpack_group(
        &self,
        group_index: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) -> usize {
        self.unpack_group_at_level(Level::new(), group_index, out)
    }

    /// Visit dictionary IDs for `range` (`range.end <= self.row_count()`) yielding
    /// [`IdRangeRun::Repeat`] for `Constant` and `Rle` runs (zero per-row ID unpacking) and
    /// [`IdRangeRun::Slice`] for `Packed` and `Sparse` groups.
    #[inline]
    pub(crate) fn for_each_range_runs(
        &self,
        range: Range<usize>,
        mut visit: impl FnMut(IdRangeRun<'_>),
    ) {
        assert!(
            range.start <= range.end && range.end <= self.row_count as usize,
            "for_each_range_runs out of bounds"
        );
        if range.start == range.end {
            return;
        }
        if self.bit_width == 0 {
            visit(IdRangeRun::Repeat {
                id: 0,
                count: range.end - range.start,
            });
            return;
        }
        let level = Level::new();
        let mut row = range.start;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let group_len = group_row_count(self.row_count as usize, group_index);
            let take = (group_len - lane).min(range.end - row);
            match self.group_kind(group_index) {
                GroupKind::Constant(id) => {
                    visit(IdRangeRun::Repeat { id, count: take });
                }
                GroupKind::Rle => {
                    let offset = self.group_offset(group_index);
                    let num_runs = usize::from(self.packed_data[offset]);
                    let lens = &self.packed_data[offset + 1..offset + 1 + num_runs];
                    self.unpack_packed_lanes_at_level(
                        level,
                        offset + 1 + num_runs,
                        num_runs,
                        &mut group_buf,
                    );
                    let end_lane = lane + take;
                    let mut pos = 0usize;
                    for r in 0..num_runs {
                        let run_len = usize::from(lens[r]) + 1;
                        let run_end = pos + run_len;
                        let overlap_start = pos.max(lane);
                        let overlap_end = run_end.min(end_lane);
                        if overlap_start < overlap_end {
                            visit(IdRangeRun::Repeat {
                                id: group_buf[r],
                                count: overlap_end - overlap_start,
                            });
                        }
                        pos = run_end;
                        if pos >= end_lane {
                            break;
                        }
                    }
                }
                GroupKind::Packed | GroupKind::Sparse { .. } => {
                    let _ = self.unpack_group_at_level(level, group_index, &mut group_buf);
                    visit(IdRangeRun::Slice(&group_buf[lane..lane + take]));
                }
            }
            row += take;
        }
    }

    /// Visit dictionary IDs for `range` (`range.end <= self.row_count()`) in 64-row group chunks.
    #[inline]
    pub(crate) fn for_each_range_chunk(&self, range: Range<usize>, mut visit: impl FnMut(&[u32])) {
        assert!(
            range.start <= range.end && range.end <= self.row_count as usize,
            "for_each_range_chunk out of bounds"
        );
        let level = Level::new();
        let mut row = range.start;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let group_len = self.unpack_group_at_level(level, group_index, &mut group_buf);
            let take = (group_len - lane).min(range.end - row);
            visit(&group_buf[lane..lane + take]);
            row += take;
        }
    }

    #[inline(never)]
    fn unpack_range_simd<S: Simd>(&self, simd: S, range: Range<usize>, out: &mut [u32]) {
        let mut row = range.start;
        let mut out_pos = 0usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let group_len = group_row_count(self.row_count as usize, group_index);
            let take = (group_len - lane).min(range.end - row);
            if lane == 0
                && take == MINI_BLOCK_ROWS
                && let Some(dst_chunk) = out[out_pos..].first_chunk_mut::<MINI_BLOCK_ROWS>()
            {
                let _ = self.unpack_group_simd(simd, group_index, dst_chunk);
            } else {
                let _ = self.unpack_group_simd(simd, group_index, &mut group_buf);
                out[out_pos..out_pos + take].copy_from_slice(&group_buf[lane..lane + take]);
            }
            out_pos += take;
            row += take;
        }
    }

    /// Unpack dictionary IDs for `range` (`range.end <= self.row_count()`) into
    /// `out[..range.len()]`.
    pub(crate) fn unpack_range(&self, range: Range<usize>, out: &mut [u32]) {
        assert!(
            range.start <= range.end && range.end <= self.row_count as usize,
            "unpack_range out of bounds"
        );
        assert!(
            out.len() >= range.len(),
            "unpack_range output buffer too small"
        );
        if range.start == range.end {
            return;
        }
        dispatch!(Level::new(), simd => {
            self.unpack_range_simd(simd, range, out);
        });
    }

    /// Evaluate `id == target_id` across all active rows, writing 64-bit mask words into
    /// `out_bitmap[..active_rows.group_range().len()]`.
    pub(crate) fn filter_id_eq(
        &self,
        target_id: u32,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        let bw = self.bit_width;
        if bw == 0 {
            self.filter_groups_with(
                active_rows,
                out_bitmap,
                true,
                |id| id == target_id,
                |_, _, _| if target_id == 0 { u64::MAX } else { 0 },
            );
            return;
        }
        if bw == 1 {
            if target_id > 1 {
                out_bitmap.fill(0);
                return;
            }
            let want_one = target_id == 1;
            self.filter_groups_with(
                active_rows,
                out_bitmap,
                true,
                |id| id == target_id,
                |off, _, _| {
                    let w = load_u64_le_tail_safe(self.packed_data, off);
                    if want_one { w } else { !w }
                },
            );
            return;
        }
        if bw <= 8 {
            let Ok(target_u8) = u8::try_from(target_id) else {
                out_bitmap.fill(0);
                return;
            };
            dispatch!(Level::new(), simd => {
                let target_v = u8x16::splat(simd, target_u8);
                dispatch_u8_width!(bw, W => {
                    self.filter_groups_with_simd(
                        simd,
                        (active_rows, true),
                        out_bitmap,
                        |id| id == target_id,
                        |off, count, _| {
                            self.eval_packed_u8_64_const::<_, W>(simd, off, count, |v| {
                                v.simd_eq(target_v)
                            })
                        },
                    );
                });
            });
            return;
        }
        self.filter_groups_with(
            active_rows,
            out_bitmap,
            true,
            |id| id == target_id,
            |off, count, buf| {
                self.unpack_packed_lanes_at(off, count, buf);
                eval_u32_64(buf, |v| v == target_id)
            },
        );
    }

    /// Evaluate `id_range.contains(&id)` across all active rows, writing 64-bit mask words into
    /// `out_bitmap[..active_rows.group_range().len()]`.
    pub(crate) fn filter_id_range(
        &self,
        id_range: Range<u32>,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        if id_range.start >= id_range.end {
            out_bitmap.fill(0);
            return;
        }
        let bw = self.bit_width;
        let pred = |id: u32| id >= id_range.start && id < id_range.end;
        if bw <= 8 {
            let domain = 1u32 << bw;
            let lo = id_range.start;
            let hi = id_range.end.min(domain);
            if lo >= hi {
                out_bitmap.fill(0);
                return;
            }
            if lo == 0 && hi == domain {
                self.filter_groups_with(active_rows, out_bitmap, false, pred, |_, _, _| u64::MAX);
                return;
            }
            if bw == 1 {
                let want_one = lo == 1;
                self.filter_groups_with(active_rows, out_bitmap, false, pred, |off, _, _| {
                    let w = load_u64_le_tail_safe(self.packed_data, off);
                    if want_one { w } else { !w }
                });
                return;
            }
            let lo_u8 = narrow::<u8, u32>(lo);
            let span_u8 = narrow::<u8, u32>(hi - lo);
            dispatch!(Level::new(), simd => {
                let lo_v = u8x16::splat(simd, lo_u8);
                let span_v = u8x16::splat(simd, span_u8);
                dispatch_u8_width!(bw, W => {
                    self.filter_groups_with_simd(
                        simd,
                        (active_rows, false),
                        out_bitmap,
                        pred,
                        |off, count, _| {
                            self.eval_packed_u8_64_const::<_, W>(simd, off, count, |v| {
                                (v - lo_v).simd_lt(span_v)
                            })
                        },
                    );
                });
            });
            return;
        }
        let lo_u32 = id_range.start;
        let span_u32 = id_range.end - id_range.start;
        self.filter_groups_with(active_rows, out_bitmap, false, pred, |off, count, buf| {
            self.unpack_packed_lanes_at(off, count, buf);
            eval_u32_64(buf, |v| v.wrapping_sub(lo_u32) < span_u32)
        });
    }

    /// SIMD 16-wide lookup for 5..=8-bit dictionary IDs against a 128- or 256-bit `hit_bits` table.
    fn filter_hit_set_5_to_8(
        &self,
        bw: u8,
        hit_bits: &[u64],
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        pred: impl Fn(u32) -> bool,
    ) {
        let mut hit_bytes = [0u8; 32];
        for (i, &w) in hit_bits.iter().take(4).enumerate() {
            hit_bytes[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        dispatch!(Level::new(), simd => {
            let tbl_lo = u8x16::from_slice(simd, &hit_bytes[0..16]);
            let bit_lut = u8x16::from_slice(simd, &BIT_LUT);
            let mask_7 = u8x16::splat(simd, 7);
            let zero = u8x16::splat(simd, 0);
            if bw < 8 {
                macro_rules! eval_lo {
                    ($W:literal) => {
                        self.filter_groups_with_simd(
                            simd,
                            (active_rows, false),
                            out_bitmap,
                            pred,
                            |off, count, _| {
                                self.eval_packed_u8_64_const::<_, $W>(simd, off, count, |v| {
                                    let byte_val = tbl_lo.swizzle_dyn(v >> 3);
                                    let bit_mask = bit_lut.swizzle_dyn(v & mask_7);
                                    !(byte_val & bit_mask).simd_eq(zero)
                                })
                            },
                        )
                    };
                }
                match bw {
                    5 => eval_lo!(5),
                    6 => eval_lo!(6),
                    7 => eval_lo!(7),
                    _ => unreachable!("filter_hit_set_5_to_8 requires bw in 5..=8, got {bw}"),
                }
            } else {
                let tbl_hi = u8x16::from_slice(simd, &hit_bytes[16..32]);
                self.filter_groups_with_simd(
                    simd,
                    (active_rows, false),
                    out_bitmap,
                    pred,
                    |off, count, _| {
                        self.eval_packed_u8_64_const::<_, 8>(simd, off, count, |v| {
                            let byte_val = tbl_lo.concat_swizzle_dyn(tbl_hi, v >> 3);
                            let bit_mask = bit_lut.swizzle_dyn(v & mask_7);
                            !(byte_val & bit_mask).simd_eq(zero)
                        })
                    },
                );
            }
        });
    }

    /// Broadcast a dictionary-ID hit bitset (`hit_bits`) across all active rows, writing 64-bit
    /// mask words into `out_bitmap[..active_rows.group_range().len()]`.
    pub(crate) fn filter_hit_set(
        &self,
        hit_bits: &[u64],
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        let pred = |id: u32| {
            let word_idx = (id as usize) >> 6;
            word_idx < hit_bits.len() && ((hit_bits[word_idx] >> (id & 63)) & 1) != 0
        };
        let bw = self.bit_width;
        if bw == 0 {
            let match_all = (hit_bits.first().copied().unwrap_or(0) & 1) != 0;
            self.filter_groups_with(active_rows, out_bitmap, false, pred, |_, _, _| {
                if match_all { u64::MAX } else { 0 }
            });
            return;
        }
        if bw == 1 {
            let h = hit_bits.first().copied().unwrap_or(0) & 3;
            self.filter_groups_with(active_rows, out_bitmap, false, pred, |off, _, _| match h {
                0 => 0,
                1 => !load_u64_le_tail_safe(self.packed_data, off),
                2 => load_u64_le_tail_safe(self.packed_data, off),
                _ => u64::MAX,
            });
            return;
        }
        if (2..=4).contains(&bw) {
            let hit0 = hit_bits.first().copied().unwrap_or(0);
            let mut lut = [0u8; 16];
            for (i, slot) in lut.iter_mut().enumerate() {
                if ((hit0 >> i) & 1) != 0 {
                    *slot = 0xFF;
                }
            }
            dispatch!(Level::new(), simd => {
                let lut_v = u8x16::from_slice(simd, &lut);
                let ff_v = u8x16::splat(simd, 0xFF);
                macro_rules! scan_u8_width_2_to_4 {
                    ($W:literal) => {
                        self.filter_groups_with_simd(
                            simd,
                            (active_rows, false),
                            out_bitmap,
                            pred,
                            |off, count, _| {
                                self.eval_packed_u8_64_const::<_, $W>(simd, off, count, |v| {
                                    lut_v.swizzle_dyn(v).simd_eq(ff_v)
                                })
                            },
                        )
                    };
                }
                match bw {
                    2 => scan_u8_width_2_to_4!(2),
                    3 => scan_u8_width_2_to_4!(3),
                    4 => scan_u8_width_2_to_4!(4),
                    _ => unreachable!("filter_hit_set 2..=4 branch requires bw in 2..=4, got {bw}"),
                }
            });
            return;
        }
        if (5..=8).contains(&bw) {
            self.filter_hit_set_5_to_8(bw, hit_bits, active_rows, out_bitmap, pred);
            return;
        }
        self.filter_groups_with(active_rows, out_bitmap, false, pred, |off, count, buf| {
            self.unpack_packed_lanes_at(off, count, buf);
            eval_u32_64(buf, pred)
        });
    }

    #[inline(never)]
    fn filter_rle_group(
        &self,
        group_index: usize,
        active_bits: u64,
        group_buf: &mut [u32; MINI_BLOCK_ROWS],
        pred: &impl Fn(u32) -> bool,
    ) -> u64 {
        let offset = self.group_offset(group_index);
        let num_runs = usize::from(self.packed_data[offset]);
        let lens = &self.packed_data[offset + 1..offset + 1 + num_runs];
        self.unpack_packed_lanes_at(offset + 1 + num_runs, num_runs, group_buf);
        let mut bits = 0u64;
        let mut pos = 0usize;
        for r in 0..num_runs {
            let run_len = usize::from(lens[r]) + 1;
            if pred(group_buf[r]) {
                bits |= word_tail_mask(run_len) << pos;
            }
            pos += run_len;
        }
        bits & active_bits
    }

    #[inline(never)]
    fn filter_sparse_group(
        &self,
        (group_index, active_bits): (usize, u64),
        (base_id, exception_mask, base_match_excludes_exceptions): (u32, u64, bool),
        group_buf: &mut [u32; MINI_BLOCK_ROWS],
        pred: &impl Fn(u32) -> bool,
    ) -> u64 {
        let base_matches = pred(base_id);
        if base_matches && base_match_excludes_exceptions {
            return active_bits & !exception_mask;
        }
        let mut bits = if base_matches { !exception_mask } else { 0 };
        if (active_bits & exception_mask) != 0 {
            let exc_count = exception_mask.count_ones() as usize;
            let exc_start = self.group_offset(group_index) + size_of::<u64>();
            self.unpack_packed_lanes_at(exc_start, exc_count, group_buf);
            let mut mask = exception_mask;
            let mut exc_idx = 0usize;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                if pred(group_buf[exc_idx]) {
                    bits |= 1u64 << lane;
                }
                exc_idx += 1;
                mask &= mask - 1;
            }
        }
        bits & active_bits
    }

    #[inline(always)]
    fn filter_groups_with_inner(
        &self,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_match_excludes_exceptions: bool,
        pred: impl Fn(u32) -> bool,
        mut eval_packed: impl FnMut(usize, usize, &mut [u32; MINI_BLOCK_ROWS]) -> u64,
    ) {
        let group_range = active_rows.group_range();
        let row_count = self.row_count as usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        for (group_index, out_word) in group_range.zip(out_bitmap.iter_mut()) {
            let count = group_row_count(row_count, group_index);
            let active_bits = if active_rows.is_masked() {
                active_rows.word(group_index)
            } else {
                word_tail_mask(count)
            };
            if active_bits == 0 {
                *out_word = 0;
                continue;
            }
            *out_word = match self.group_kind(group_index) {
                GroupKind::Constant(constant_id) => {
                    if pred(constant_id) {
                        active_bits
                    } else {
                        0
                    }
                }
                GroupKind::Rle => {
                    self.filter_rle_group(group_index, active_bits, &mut group_buf, &pred)
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => self.filter_sparse_group(
                    (group_index, active_bits),
                    (base_id, exception_mask, base_match_excludes_exceptions),
                    &mut group_buf,
                    &pred,
                ),
                GroupKind::Packed => {
                    eval_packed(self.group_offset(group_index), count, &mut group_buf) & active_bits
                }
            };
        }
    }

    #[inline(never)]
    fn filter_groups_with(
        &self,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_match_excludes_exceptions: bool,
        pred: impl Fn(u32) -> bool,
        eval_packed: impl FnMut(usize, usize, &mut [u32; MINI_BLOCK_ROWS]) -> u64,
    ) {
        self.filter_groups_with_inner(
            active_rows,
            out_bitmap,
            base_match_excludes_exceptions,
            pred,
            eval_packed,
        );
    }

    #[inline(never)]
    fn filter_groups_with_simd<S: Simd>(
        &self,
        simd: S,
        (active_rows, base_match_excludes_exceptions): (ActiveRows<'_>, bool),
        out_bitmap: &mut [u64],
        pred: impl Fn(u32) -> bool,
        eval_packed: impl FnMut(usize, usize, &mut [u32; MINI_BLOCK_ROWS]) -> u64,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                self.filter_groups_with_inner(
                    active_rows,
                    out_bitmap,
                    base_match_excludes_exceptions,
                    pred,
                    eval_packed,
                );
            },
        );
    }

    #[inline(always)]
    fn eval_packed_u8_64_const<S: Simd, const W: usize>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        mut eval16: impl FnMut(u8x16<S>) -> mask8x16<S>,
    ) -> u64 {
        if W == 2 && count == MINI_BLOCK_ROWS {
            let p = u8x16::from_slice(simd, &self.packed_data[group_start..group_start + 16]);
            let mask = u8x16::splat(simd, 0x03);
            let (b0, b1, b2, b3) = (p & mask, (p >> 2) & mask, (p >> 4) & mask, p >> 6);
            // 4-way transpose of 2-bit bit-planes into sequential row order 0..63 (same as unpack).
            let lo01: u16x8<S> = b0.zip_low(b1).bitcast();
            let lo23: u16x8<S> = b2.zip_low(b3).bitcast();
            let hi01: u16x8<S> = b0.zip_high(b1).bitcast();
            let hi23: u16x8<S> = b2.zip_high(b3).bitcast();
            return pack_mask64_u8x16(
                simd,
                eval16(lo01.zip_low(lo23).bitcast()),
                eval16(lo01.zip_high(lo23).bitcast()),
                eval16(hi01.zip_low(hi23).bitcast()),
                eval16(hi01.zip_high(hi23).bitcast()),
            );
        }
        if W == 4 && count == MINI_BLOCK_ROWS {
            let mask = u8x16::splat(simd, 0x0F);
            let p0 = u8x16::from_slice(simd, &self.packed_data[group_start..group_start + 16]);
            let p1 = u8x16::from_slice(simd, &self.packed_data[group_start + 16..group_start + 32]);
            let lo0 = p0 & mask;
            let hi0 = p0 >> 4;
            let lo1 = p1 & mask;
            let hi1 = p1 >> 4;
            return pack_mask64_u8x16(
                simd,
                eval16(lo0.zip_low(hi0)),
                eval16(lo0.zip_high(hi0)),
                eval16(lo1.zip_low(hi1)),
                eval16(lo1.zip_high(hi1)),
            );
        }
        if W == 8 && count == MINI_BLOCK_ROWS {
            let s = &self.packed_data[group_start..group_start + 64];
            return pack_mask64_u8x16(
                simd,
                eval16(u8x16::from_slice(simd, &s[0..16])),
                eval16(u8x16::from_slice(simd, &s[16..32])),
                eval16(u8x16::from_slice(simd, &s[32..48])),
                eval16(u8x16::from_slice(simd, &s[48..64])),
            );
        }
        let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
        self.unpack_packed_u8_const::<W>(group_start, count, &mut u8_buf);
        pack_mask64_u8x16(
            simd,
            eval16(u8x16::from_slice(simd, &u8_buf[0..16])),
            eval16(u8x16::from_slice(simd, &u8_buf[16..32])),
            eval16(u8x16::from_slice(simd, &u8_buf[32..48])),
            eval16(u8x16::from_slice(simd, &u8_buf[48..64])),
        )
    }
}

#[inline(always)]
fn store_u8x16_as_u32<S: Simd>(v: u8x16<S>, dst: &mut [u32; 16]) {
    let (lo16, hi16) = v.widen();
    let (a, b) = lo16.widen();
    let (c, d) = hi16.widen();
    a.store_slice(&mut dst[0..4]);
    b.store_slice(&mut dst[4..8]);
    c.store_slice(&mut dst[8..12]);
    d.store_slice(&mut dst[12..16]);
}

#[cfg(target_endian = "little")]
#[inline(always)]
fn store_u16x8_as_u32<S: Simd>(v: u16x8<S>, dst: &mut [u32; 8]) {
    let (lo32, hi32) = v.widen();
    lo32.store_slice(&mut dst[0..4]);
    hi32.store_slice(&mut dst[4..8]);
}

#[inline(always)]
fn widen_u8_64_to_u32<S: Simd>(
    simd: S,
    src: &[u8; MINI_BLOCK_ROWS],
    count: usize,
    out: &mut [u32; MINI_BLOCK_ROWS],
) {
    let (src_chunks, _) = src.as_chunks::<16>();
    let (dst_chunks, _) = out.as_chunks_mut::<16>();
    for k in 0..count.div_ceil(16) {
        store_u8x16_as_u32(u8x16::from_slice(simd, &src_chunks[k]), &mut dst_chunks[k]);
    }
}

#[inline(always)]
fn eval_u32_64(buf: &[u32; MINI_BLOCK_ROWS], pred: impl FnMut(u32) -> bool) -> u64 {
    crate::util::bitmap::pack_mask64_u32(buf, pred)
}

struct GroupValidateState {
    expected_offset: u64,
    dict_count: u32,
    ids_fill_width: bool,
    buf: [u32; MINI_BLOCK_ROWS],
}

fn check_rle_beats_sparse(
    lens_minus_1: &[u8],
    run_ids: &[u32],
    count: usize,
    width: usize,
    rle_bytes: usize,
) -> Result<(), FrseError> {
    if rle_bytes < sparse_group_wire_len(1, width) {
        return Ok(());
    }
    let mut expanded = [0u32; MINI_BLOCK_ROWS];
    let mut pos = 0usize;
    for (&len_m1, &id) in lens_minus_1.iter().zip(run_ids.iter()) {
        let run_len = usize::from(len_m1) + 1;
        expanded[pos..pos + run_len].fill(id);
        pos += run_len;
    }
    if let Some((_, mask)) = find_sparse_candidate(&expanded[..count], width)
        && sparse_group_wire_len(mask.count_ones() as usize, width) <= rle_bytes
    {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical mini-block RLE group is not smaller than sparse",
        });
    }
    Ok(())
}

fn count_sparse_runs(count: usize, base_id: u32, sparse_mask: u64, exc_ids: &[u32]) -> usize {
    let mut num_runs = 1usize;
    let first_is_exc = (sparse_mask & 1) != 0;
    let mut prev_id = if first_is_exc { exc_ids[0] } else { base_id };
    let mut exc_idx = usize::from(first_is_exc);
    for lane in 1..count {
        let cur_id = if ((sparse_mask >> lane) & 1) != 0 {
            let id = exc_ids[exc_idx];
            exc_idx += 1;
            id
        } else {
            base_id
        };
        if cur_id != prev_id {
            num_runs += 1;
            prev_id = cur_id;
        }
    }
    num_runs
}

#[inline(always)]
fn read_le_u32(slice: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

#[inline(always)]
fn load_u64_le_tail_safe(data: &[u8], byte_pos: usize) -> u64 {
    if let Some(chunk) = data[byte_pos..].first_chunk::<8>() {
        u64::from_le_bytes(*chunk)
    } else {
        let mut tail = [0u8; 8];
        let avail = data.len() - byte_pos;
        tail[..avail].copy_from_slice(&data[byte_pos..]);
        u64::from_le_bytes(tail)
    }
}

#[inline(always)]
fn unpack_wide_slice(data: &[u8], width: usize, mask: u32, target: &mut [u32]) {
    match width {
        9 => unpack_word_lanes_const::<9>(data, target),
        10 => unpack_word_lanes_const::<10>(data, target),
        11 => unpack_word_lanes_const::<11>(data, target),
        12 => unpack_word_lanes_const::<12>(data, target),
        13..=16 => unpack_word_lanes::<3>(data, width, mask, target),
        17..=28 => unpack_word_lanes::<2>(data, width, mask, target),
        _ => unpack_word_lanes::<1>(data, width, mask, target),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_indexed_view_filters(view: MiniBlockIdsView<'_>, ids: &[u32], dict_count: usize) {
        if ids.is_empty() {
            return;
        }
        let g = view.group_count();
        let active = ActiveRows::new(
            None,
            crate::util::bitmap::ValidityBits::AllValid,
            view.row_count(),
            0..view.row_count(),
        )
        .expect("active");
        let mut bitmap = vec![u64::MAX; g];

        let target = ids[ids.len() - 1];
        view.filter_id_eq(target, active, &mut bitmap);
        for (r, &id) in ids.iter().enumerate() {
            let bit = ((bitmap[r >> 6] >> (r & 63)) & 1) != 0;
            assert_eq!(bit, id == target, "filter_id_eq row={r}");
        }

        let lo = ids[0].min(target);
        let hi = ids[0].max(target).saturating_add(1);
        view.filter_id_range(lo..hi, active, &mut bitmap);
        for (r, &id) in ids.iter().enumerate() {
            let bit = ((bitmap[r >> 6] >> (r & 63)) & 1) != 0;
            assert_eq!(bit, id >= lo && id < hi, "filter_id_range row={r}");
        }

        let mut hit_bits = vec![0u64; dict_count.div_ceil(64)];
        for &v in &[ids[0], target] {
            hit_bits[(v as usize) >> 6] |= 1u64 << (v & 63);
        }
        view.filter_hit_set(&hit_bits, active, &mut bitmap);
        for (r, &id) in ids.iter().enumerate() {
            let bit = ((bitmap[r >> 6] >> (r & 63)) & 1) != 0;
            assert_eq!(bit, id == ids[0] || id == target, "filter_hit_set row={r}");
        }
    }

    fn verify_indexed_view_roundtrip(ids: &[u32], dict_count: usize) {
        let mini = MiniBlockIds::encode(ids, dict_count).expect("encode");
        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);

        let g = ids.len().div_ceil(MINI_BLOCK_ROWS);
        assert_eq!(
            wire.len(),
            mini.indexed_wire_len(),
            "wire length matches indexed_wire_len"
        );
        if dict_count <= 1 {
            assert_eq!(wire.len(), INDEXED_HEADER_BYTES, "width-0 is 4 bytes");
        }

        let row_count = narrow(ids.len());
        let dict_u32 = narrow(dict_count);
        let validated = MiniBlockIdsView::validate(&wire, row_count, dict_u32).expect("validate");
        let trusted =
            MiniBlockIdsView::open_trusted(&wire, row_count, dict_u32).expect("open_trusted");

        for view in [validated, trusted] {
            assert_eq!(view.row_count(), row_count);
            assert_eq!(view.bit_width(), mini.bit_width);
            assert_eq!(view.group_count(), g);

            for (r, &expected) in ids.iter().enumerate() {
                assert_eq!(view.id_at(r), expected, "id_at({r})");
            }

            let mut buf = [0u32; MINI_BLOCK_ROWS];
            for (group_idx, chunk) in ids.chunks(MINI_BLOCK_ROWS).enumerate() {
                let len = view.unpack_group(group_idx, &mut buf);
                assert_eq!(&buf[..len], chunk);
                if view.bit_width() == 1 && matches!(view.group_kind(group_idx), GroupKind::Packed)
                {
                    let word = view.packed_u1_word(group_idx);
                    for (lane, &expected) in chunk.iter().enumerate() {
                        assert_eq!(((word >> lane) & 1) as u32, expected);
                    }
                }
            }

            if ids.len() >= 10 {
                let start = 3;
                let end = ids.len() - 2;
                let mut range_out = vec![0u32; end - start];
                view.unpack_range(start..end, &mut range_out);
                assert_eq!(range_out, &ids[start..end]);
            }

            verify_indexed_view_filters(view, ids, dict_count);
        }
    }

    #[test]
    fn indexed_view_roundtrip_constant_packed_sparse_and_tail_safety() {
        verify_indexed_view_roundtrip(&[], 0);
        verify_indexed_view_roundtrip(&vec![0u32; 130], 1);
        verify_indexed_view_roundtrip(&vec![5u32; 130], 10);

        for dict_count in [
            2usize, 4, 7, 16, 25, 60, 100, 256, 300, 4096, 5000, 65536, 70000,
        ] {
            let last_id: u32 = narrow(dict_count - 1);
            for tail in [1usize, 3, 7, 63, 64] {
                let total = MINI_BLOCK_ROWS * 3 + tail;
                let mut ids = Vec::with_capacity(total);
                ids.extend(std::iter::repeat_n(1u32.min(last_id), MINI_BLOCK_ROWS));
                for lane in 0..MINI_BLOCK_ROWS {
                    ids.push(if lane == 5 || lane == 58 { last_id } else { 0 });
                }
                for lane in 0..MINI_BLOCK_ROWS {
                    ids.push(narrow((lane * 37 + 3) % dict_count));
                }
                for lane in 0..tail {
                    ids.push(narrow((lane * 19 + 1) % dict_count));
                }
                verify_indexed_view_roundtrip(&ids, dict_count);
            }
        }
    }

    #[test]
    fn indexed_view_untrusted_rejects_corrupt_inputs() {
        let mut ids = vec![0u32; 195];
        ids[..64].fill(7);
        ids[64 + 3] = 299;
        ids[64 + 40] = 150;
        for (i, slot) in ids.iter_mut().enumerate().take(192).skip(128) {
            *slot = narrow((i * 13) % 300);
        }
        ids[192] = 10;
        ids[193] = 20;
        ids[194] = 30;

        let mini = MiniBlockIds::encode(&ids, 300).expect("encode");
        assert!(
            (mini.group_constant[1] & SPARSE_FLAG) != 0,
            "group 1 must be Sparse with SPARSE_FLAG set"
        );
        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);

        // 1. Truncated header.
        assert!(matches!(
            MiniBlockIdsView::validate(&wire[..3], 195, 300),
            Err(FrseError::Truncated { .. })
        ));

        // 2. Non-zero reserved byte (byte 2 or byte 3) and unknown flag bit in byte 1.
        for (byte_idx, bad_val) in [(1usize, 0x80u8), (2, 1), (3, 1)] {
            let mut bad_res = wire.clone();
            bad_res[byte_idx] |= bad_val;
            assert!(matches!(
                MiniBlockIdsView::validate(&bad_res, 195, 300),
                Err(FrseError::CorruptBlock { .. })
            ));
        }

        // 3. Bit width mismatch.
        let mut bad_bw = wire.clone();
        bad_bw[0] = 8;
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_bw, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 4. OOB constant ID on group 0 (dict_count=300 uses u16 directory entries).
        let mut bad_const = wire.clone();
        bad_const[4..6].copy_from_slice(&300u16.to_le_bytes());
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_const, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 5. Non-zero packed offset on constant group 0 (u16 offsets start at 4 + 4*2 = 12).
        let mut bad_const_off = wire.clone();
        let off_start = 4 + 4 * 2;
        bad_const_off[off_start..off_start + 2].copy_from_slice(&1u16.to_le_bytes());
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_const_off, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn indexed_view_untrusted_rejects_corrupt_sparse_and_padding() {
        let mut ids = vec![0u32; 195];
        ids[..64].fill(7);
        ids[64 + 3] = 299;
        ids[64 + 40] = 150;
        for (i, slot) in ids.iter_mut().enumerate().take(192).skip(128) {
            *slot = narrow((i * 13) % 300);
        }
        ids[192] = 10;
        ids[193] = 20;
        ids[194] = 30;
        let mini = MiniBlockIds::encode(&ids, 300).expect("encode");
        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);
        // dict_count=300 <= 0x7FFE and packed_data <= 65535 -> u16 const + u16 offsets (4 B/group).
        let packed_start = 4 + 4 * 4;

        // 6. Sparse group 1 with zero inline exception mask.
        let mut bad_zero_mask = wire.clone();
        bad_zero_mask[packed_start..packed_start + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_zero_mask, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 7. Sparse group truncated inside its inline 8-byte mask.
        assert!(matches!(
            MiniBlockIdsView::validate(&wire[..packed_start + 4], 195, 300),
            Err(FrseError::Truncated { .. })
        ));

        // 8. Trailing byte in packed_data.
        let mut trailing = wire.clone();
        trailing.push(0);
        assert!(matches!(
            MiniBlockIdsView::validate(&trailing, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 9. Non-zero trailing padding bits on partial last group (3 * 9 = 27 bits -> 5 pad bits).
        let mut bad_pad = wire.clone();
        *bad_pad.last_mut().expect("non-empty") |= 0x80;
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_pad, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn rle_group_roundtrip_runs_and_validation() {
        let mut ids = Vec::with_capacity(128);
        // Group 0: 4 runs (20*1, 15*20, 19*50, 10*70) over 74 distinct IDs (width=7 -> packed 56B,
        // RLE = 1 + 4 + 4 = 9B!).
        ids.extend(std::iter::repeat_n(1u32, 20));
        ids.extend(std::iter::repeat_n(20u32, 15));
        ids.extend(std::iter::repeat_n(50u32, 19));
        ids.extend(std::iter::repeat_n(70u32, 10));
        // Group 1: constant 70.
        ids.extend(std::iter::repeat_n(70u32, 64));

        let mini = MiniBlockIds::encode(&ids, 74).expect("encode");
        assert_eq!(mini.group_constant[0], RLE_GROUP);
        verify_indexed_view_roundtrip(&ids, 74);

        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);
        let view = MiniBlockIdsView::validate(&wire, 128, 74).expect("validate");
        let mut reconstructed = Vec::new();
        view.for_each_range_runs(5..120, |run| match run {
            IdRangeRun::Repeat { id, count } => {
                reconstructed.extend(std::iter::repeat_n(id, count));
            }
            IdRangeRun::Slice(s) => reconstructed.extend_from_slice(s),
        });
        assert_eq!(reconstructed, ids[5..120]);

        // Corrupt RLE: change run 1 length so sum != 64.
        let packed_start = 4 + 2 * 4;
        let mut bad_sum = wire.clone();
        bad_sum[packed_start + 1] += 1;
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_sum, 128, 74),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn mini_block_validate_enforces_sparse_and_rle_canonicality() {
        // Helper to build a single-group 64-row MiniBlockIds with dict_count = 200 (width = 8,
        // CONST_U16 | OFFSET_U16, packed_group_bytes = 64).
        let build_single_group = |kind: u16, payload: &[u8]| -> Vec<u8> {
            let mut wire = Vec::new();
            wire.extend_from_slice(&[8u8, MINI_FLAG_CONST_U16 | MINI_FLAG_OFFSET_U16, 0, 0]);
            wire.extend_from_slice(&kind.to_le_bytes());
            wire.extend_from_slice(&0u16.to_le_bytes());
            wire.extend_from_slice(payload);
            wire
        };

        // 1. Non-canonical Sparse not strictly smaller than Packed: 56 exceptions at width=8
        //    takes 8 + 56 = 64 == packed_group_bytes(64, 8).
        let mut sparse_not_smaller_than_packed = Vec::new();
        let mask_56: u64 = (1u64 << 56) - 1;
        sparse_not_smaller_than_packed.extend_from_slice(&mask_56.to_le_bytes());
        sparse_not_smaller_than_packed.extend((0u8..56).map(|i| (i % 10) + 1));
        let wire1 = build_single_group(SPARSE_FLAG_U16, &sparse_not_smaller_than_packed);
        assert!(matches!(
            MiniBlockIdsView::validate(&wire1, 64, 200),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse group is not smaller than packed"
            })
        ));

        // 2. Non-canonical Sparse larger than RLE: 56 x ID 0 followed by 8 x ID 1.
        //    Sparse = 8 + 8 = 16 B (< 64 B), but RLE(2 runs) = 1 + 2 + 2 = 5 B < 16 B.
        let mut sparse_beaten_by_rle = Vec::new();
        let mask_tail8: u64 = 0xFF00_0000_0000_0000;
        sparse_beaten_by_rle.extend_from_slice(&mask_tail8.to_le_bytes());
        sparse_beaten_by_rle.extend([1u8; 8]);
        let wire2 = build_single_group(SPARSE_FLAG_U16, &sparse_beaten_by_rle);
        assert!(matches!(
            MiniBlockIdsView::validate(&wire2, 64, 200),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse group is larger than RLE"
            })
        ));

        // 3. Non-canonical RLE not strictly smaller than Sparse: 3 isolated exceptions at lanes
        //    0, 20, 63 (5 runs => RLE = 1 + 5 + 5 = 11 B, Sparse = 8 + 3 = 11 B -> tie goes to
        //    Sparse in `encode_plan_groups`).
        let mut tie_ids = vec![0u32; 64];
        tie_ids[0] = 1;
        tie_ids[20] = 2;
        tie_ids[63] = 3;
        let encoded_tie = MiniBlockIds::encode(&tie_ids, 200).expect("encode tie");
        assert!(
            (encoded_tie.group_constant[0] & SPARSE_FLAG) != 0,
            "Sparse must win RLE/Sparse tie"
        );
        let mut tie_wire = Vec::new();
        encoded_tie.write_indexed_wire(&mut tie_wire);
        assert!(MiniBlockIdsView::validate(&tie_wire, 64, 200).is_ok());

        // Forge the same tie group as RLE: 5 runs [1x1, 19x0, 1x2, 42x0, 1x3].
        let rle_tie_payload = [
            5u8, // num_runs
            0, 18, 0, 41, 0, // run_lens_minus_1
            1, 0, 2, 0, 3, // run IDs (width = 8)
        ];
        let wire3 = build_single_group(RLE_GROUP_U16, &rle_tie_payload);
        assert!(matches!(
            MiniBlockIdsView::validate(&wire3, 64, 200),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block RLE group is not smaller than sparse"
            })
        ));

        // 4. Non-canonical RLE strictly larger than Sparse: 6 isolated exceptions at even lanes
        //    0, 2, 4, 6, 8, 10 (12 runs => RLE = 25 B < 64 B, Sparse = 14 B < 25 B).
        let rle_beaten_by_sparse = [
            12u8, // num_runs
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 52, // sums to 64
            1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, // run IDs
        ];
        let wire4 = build_single_group(RLE_GROUP_U16, &rle_beaten_by_sparse);
        assert!(matches!(
            MiniBlockIdsView::validate(&wire4, 64, 200),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block RLE group is not smaller than sparse"
            })
        ));
    }

    #[test]
    fn simd_unpack_range_and_group_parity_all_bit_widths_and_partial_tails() {
        for bw in 0u32..=20 {
            let dict_count: u32 = if bw == 0 { 1 } else { 1u32 << bw };
            let mask = dict_count - 1;
            for n in [1usize, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 131] {
                let ids: Vec<u32> = (0..n)
                    .map(|i| {
                        if bw == 0 {
                            0
                        } else if i == n - 1 {
                            mask
                        } else {
                            let idx = narrow::<u32, _>(i);
                            (idx.wrapping_mul(2_654_435_761) ^ idx) & mask
                        }
                    })
                    .collect();
                let encoded = MiniBlockIds::encode(&ids, dict_count as usize).expect("encode");
                let mut wire = Vec::new();
                encoded.write_indexed_wire(&mut wire);
                let view =
                    MiniBlockIdsView::validate(&wire, narrow(n), dict_count).expect("validate");

                let mut full = vec![0xDEAD_BEEFu32; n];
                view.unpack_range(0..n, &mut full);
                assert_eq!(full, ids, "bw={bw} n={n} full unpack_range");

                let start = (n / 3).min(n);
                let end = (n - (n / 5)).max(start);
                let mut sub = vec![0xBEEF_CAFEu32; end - start];
                view.unpack_range(start..end, &mut sub);
                assert_eq!(sub, ids[start..end], "bw={bw} n={n} sub unpack_range");

                let mut runs_out = Vec::with_capacity(end - start);
                view.for_each_range_runs(start..end, |run| match run {
                    IdRangeRun::Repeat { id, count } => {
                        runs_out.extend(std::iter::repeat_n(id, count));
                    }
                    IdRangeRun::Slice(s) => runs_out.extend_from_slice(s),
                });
                assert_eq!(runs_out, ids[start..end], "bw={bw} n={n} range_runs");
            }
        }
    }
}
