//! 64-row O(1) mini-block array storing dictionary IDs (constant, run-length encoded, sparse
//! mode+exceptions, or bit-packed) with a trailing 8-byte zero pad on non-empty payloads for
//! branchless `u64` reads.

use std::cmp::Ordering;
use std::ops::Range;

use fearless_simd::{Simd, dispatch, mask8x16, prelude::*, u8x16, u16x8};

use crate::config::BLOCK_UNCOMPRESSED_BYTES_MAX;
use crate::errors::FrseError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BYTE_BIT_MASK, pack_mask64_u8x16, pack_mask64_u32, word_tail_mask,
};
use crate::util::slop::simd_level;
use crate::util::wire::{pack_lsb_u32, read_lsb_u32, unpack_lsb_u32};
use crate::util::{narrow, u64_to_usize};

/// Number of rows per mini-block group (`2^MINI_BLOCK_ROW_SHIFT == 64`).
///
/// Matches [`BITMAP_WORD_BITS`] (`64`) so whole-dictionary filters, hashes, and zone maps
/// process one mini-block group per `u64` bitmap word.
pub(crate) const MINI_BLOCK_ROWS: usize = 64;
const MINI_BLOCK_ROW_SHIFT: usize = 6;
const MINI_BLOCK_ROW_MASK: usize = MINI_BLOCK_ROWS - 1;

/// Trailing zero-byte pad appended to non-empty `packed_data` so every `u64` bit load is in bounds.
const MINI_TAIL_PAD: usize = 8;

const _: () = assert!(MINI_BLOCK_ROWS == (1usize << MINI_BLOCK_ROW_SHIFT));
const _: () = assert!(MINI_BLOCK_ROW_MASK == MINI_BLOCK_ROWS - 1);
const _: () = assert!(MINI_BLOCK_ROWS == BITMAP_WORD_BITS);

enum U8SimdPred {
    Empty,
    All,
    Eq(u8),
    Range { lo: u8, span: u8 },
    Lut16([u8; 16]),
    Bitset32([u8; 32]),
}

#[inline(always)]
const fn dir_strides(const_u16: bool, all_const: bool, offset_u16: bool) -> (usize, usize) {
    (
        if const_u16 { 2 } else { 4 },
        if all_const {
            0
        } else if offset_u16 {
            2
        } else {
            4
        },
    )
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

/// Directory sentinels (`u32` and compact `u16` forms).
const PACKED_GROUP: u32 = u32::MAX;
const RLE_GROUP: u32 = u32::MAX - 1;
const SPARSE_FLAG: u32 = 1u32 << 31;

const PACKED_GROUP_U16: u16 = u16::MAX;
const RLE_GROUP_U16: u16 = u16::MAX - 1;
const SPARSE_FLAG_U16: u16 = 1u16 << 15;

/// Maximum dictionary cardinality eligible for compact `[u16 LE; G]` `group_constant` entries:
/// IDs are in `0..0x7FFE`, so `base_id | SPARSE_FLAG_U16` never collides with `RLE_GROUP_U16`
/// (`0xFFFE`) or `PACKED_GROUP_U16` (`0xFFFF`).
pub(crate) const MINI_CONST_U16_MAX_DICT: usize = 0x7FFE;

pub(crate) const INDEXED_HEADER_BYTES: usize = 4;

const MINI_FLAG_ALL_CONST: u8 = 1 << 0;
const MINI_FLAG_CONST_U16: u8 = 1 << 1;
const MINI_FLAG_OFFSET_U16: u8 = 1 << 2;
const MINI_FLAGS_KNOWN: u8 = MINI_FLAG_ALL_CONST | MINI_FLAG_CONST_U16 | MINI_FLAG_OFFSET_U16;

// Proof that bit 31 of every valid dictionary ID is 0 under `BLOCK_UNCOMPRESSED_BYTES_MAX` (4 GiB).
const _: () = {
    let max_bytes = BLOCK_UNCOMPRESSED_BYTES_MAX as u64;
    let short_count: u64 = 1 + 256 + 65_536 + 16_777_216;
    let short_bytes: u64 = 256 + 2 * 65_536 + 3 * 16_777_216;
    let max_distinct = short_count + (max_bytes - short_bytes) / 4;
    assert!(max_distinct < (SPARSE_FLAG as u64) - 2);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    Constant(u32),
    Packed,
    Rle,
    Sparse { base_id: u32, exception_mask: u64 },
}

/// Chunk yielded by [`MiniBlockIdsView::for_each_range_runs`] for fast `WholeDictionary` decode.
pub(crate) enum IdRangeRun<'a> {
    /// `count` consecutive rows all sharing dictionary ID `id`.
    Repeat { id: u32, count: usize },
    /// Unpacked slice of distinct/mixed row dictionary IDs.
    Slice(&'a [u32]),
}

#[inline]
fn id_bit_width(id_count: usize) -> u8 {
    if id_count <= 1 {
        return 0;
    }
    let bit_width = usize::BITS - (id_count - 1).leading_zeros();
    assert!(bit_width <= 32, "dictionary IDs fit in u32");
    narrow(bit_width)
}

#[inline]
pub(crate) const fn packed_group_bytes(group_row_count: usize, bit_width: usize) -> usize {
    assert!(
        group_row_count <= MINI_BLOCK_ROWS,
        "a packed group holds at most one group of rows"
    );
    assert!(bit_width <= 32, "mini-block ids are at most 32 bits wide");
    (group_row_count * bit_width).div_ceil(8)
}

#[inline]
const fn rle_group_wire_len(num_runs: usize, width: usize) -> usize {
    1 + num_runs + packed_group_bytes(num_runs, width)
}

#[inline]
pub(crate) const fn sparse_group_wire_len(exception_count: usize, width: usize) -> usize {
    size_of::<u64>() + packed_group_bytes(exception_count, width)
}

/// Encode `ids` (each `< id_count`) directly into the indexed `MiniBlockIds` wire format:
/// `[bit_width: u8][flags: u8][0, 0][group_constant][group_offsets][packed_data (+ 8B zero pad)]`.
///
/// Returns `None` if the packed payload + tail pad would exceed `u32::MAX`.
pub(crate) fn encode_mini_block_ids(ids: &[u32], id_count: usize) -> Option<Vec<u8>> {
    assert!(
        id_count < (SPARSE_FLAG as usize) - 1,
        "distinct anchor count fits below SPARSE_FLAG, RLE_GROUP, and PACKED_GROUP"
    );
    let bit_width = id_bit_width(id_count);
    if bit_width == 0 {
        debug_assert!(
            ids.iter().all(|&id| id == 0),
            "width-0 mini-block contains only ID 0"
        );
        return Some(vec![0u8; INDEXED_HEADER_BYTES]);
    }
    let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);
    let (mut const_dir, mut off_dir, mut packed_buf) = (
        Vec::with_capacity(group_count),
        Vec::with_capacity(group_count),
        Vec::new(),
    );
    let (mut run_ids, mut run_lens) = ([0u32; MINI_BLOCK_ROWS], [0u8; MINI_BLOCK_ROWS]);
    for slice in ids.chunks(MINI_BLOCK_ROWS) {
        let (num_runs, group_max) = collect_group_runs(slice, &mut run_ids, &mut run_lens);
        assert!(
            (group_max as usize) < id_count,
            "every row id indexes the deduplicated anchors"
        );
        if num_runs == 1 {
            const_dir.push(run_ids[0]);
            off_dir.push(0);
            continue;
        }
        let group_offset = u32::try_from(packed_buf.len()).ok()?;
        let entry = encode_nonconst_group(
            slice,
            num_runs,
            bit_width,
            (&mut run_ids, &run_lens),
            &mut packed_buf,
        );
        const_dir.push(entry);
        off_dir.push(group_offset);
    }
    let padded_len = if packed_buf.is_empty() {
        0
    } else {
        packed_buf.len().checked_add(MINI_TAIL_PAD)?
    };
    u32::try_from(padded_len).ok()?;
    Some(assemble_mini_block_wire(
        bit_width,
        id_count <= MINI_CONST_U16_MAX_DICT,
        &const_dir,
        &off_dir,
        &packed_buf,
    ))
}

#[inline]
fn encode_nonconst_group(
    slice: &[u32],
    num_runs: usize,
    bit_width: u8,
    (run_ids, run_lens): (&mut [u32; MINI_BLOCK_ROWS], &[u8; MINI_BLOCK_ROWS]),
    packed_buf: &mut Vec<u8>,
) -> u32 {
    let width = usize::from(bit_width);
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
        packed_buf.push(narrow(num_runs));
        packed_buf.extend_from_slice(&run_lens[..num_runs]);
        pack_lsb_u32(&run_ids[..num_runs], bit_width, packed_buf);
        RLE_GROUP
    } else if let Some((base_id, exception_mask)) = sparse_cand {
        write_sparse_group(slice, exception_mask, bit_width, run_ids, packed_buf);
        base_id | SPARSE_FLAG
    } else {
        pack_lsb_u32(slice, bit_width, packed_buf);
        PACKED_GROUP
    }
}

#[inline]
fn write_sparse_group(
    slice: &[u32],
    exception_mask: u64,
    bit_width: u8,
    scratch: &mut [u32; MINI_BLOCK_ROWS],
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(&exception_mask.to_le_bytes());
    let mut exc_count = 0usize;
    for (lane, &id) in slice.iter().enumerate() {
        if ((exception_mask >> lane) & 1) != 0 {
            scratch[exc_count] = id;
            exc_count += 1;
        }
    }
    pack_lsb_u32(&scratch[..exc_count], bit_width, out);
}

/// Find a dominant mode ID in a 64-row non-constant group using a 3-slot Misra-Gries summary
/// (finds any ID occurring > 25% of the group in O(64) register ops) when Sparse beats Dense.
#[inline]
fn find_sparse_candidate(slice: &[u32], width: usize) -> Option<(u32, u64)> {
    let count = slice.len();
    let dense_bytes = packed_group_bytes(count, width);
    if count <= 1 || sparse_group_wire_len(1, width) >= dense_bytes {
        return None;
    }
    let (mut cands, mut counts) = ([0u32; 3], [0u8; 3]);
    for &id in slice {
        if let Some(s) = (0..3).find(|&s| counts[s] > 0 && cands[s] == id) {
            counts[s] += 1;
        } else if let Some(s) = counts.iter().position(|&c| c == 0) {
            (cands[s], counts[s]) = (id, 1);
        } else {
            counts.iter_mut().for_each(|c| *c -= 1);
        }
    }
    let mut exact = [0usize; 3];
    for &id in slice {
        for s in 0..3 {
            exact[s] += usize::from(counts[s] > 0 && id == cands[s]);
        }
    }
    let (mut best_id, mut best_freq) = (0u32, 0usize);
    for s in 0..3 {
        if counts[s] == 0 {
            continue;
        }
        let better = match exact[s].cmp(&best_freq) {
            Ordering::Greater => true,
            Ordering::Equal => exact[s] > 0 && cands[s] < best_id,
            Ordering::Less => false,
        };
        if better {
            (best_id, best_freq) = (cands[s], exact[s]);
        }
    }
    if best_freq == 0
        || best_freq >= count
        || sparse_group_wire_len(count - best_freq, width) >= dense_bytes
    {
        return None;
    }
    let mut exception_mask = 0u64;
    for (lane, &id) in slice.iter().enumerate() {
        if id != best_id {
            exception_mask |= 1u64 << lane;
        }
    }
    Some((best_id, exception_mask))
}

#[inline]
fn collect_group_runs(
    slice: &[u32],
    run_ids: &mut [u32; MINI_BLOCK_ROWS],
    run_lens: &mut [u8; MINI_BLOCK_ROWS],
) -> (usize, u32) {
    let mut cur_id = slice[0];
    let mut cur_len = 1u8;
    let mut num_runs = 0usize;
    let mut group_max = cur_id;
    for &id in &slice[1..] {
        if id == cur_id {
            cur_len += 1;
        } else {
            run_ids[num_runs] = cur_id;
            run_lens[num_runs] = cur_len - 1;
            num_runs += 1;
            cur_id = id;
            cur_len = 1;
        }
        group_max = group_max.max(id);
    }
    run_ids[num_runs] = cur_id;
    run_lens[num_runs] = cur_len - 1;
    (num_runs + 1, group_max)
}

fn assemble_mini_block_wire(
    bit_width: u8,
    const_u16: bool,
    const_dir: &[u32],
    off_dir: &[u32],
    packed_buf: &[u8],
) -> Vec<u8> {
    let all_const = packed_buf.is_empty();
    let padded_packed_len = if all_const {
        0
    } else {
        packed_buf.len() + MINI_TAIL_PAD
    };
    let offset_u16 = !all_const && padded_packed_len <= usize::from(u16::MAX);
    let flags = (u8::from(all_const) * MINI_FLAG_ALL_CONST)
        | (u8::from(offset_u16) * MINI_FLAG_OFFSET_U16)
        | (u8::from(const_u16) * MINI_FLAG_CONST_U16);
    let (const_stride, off_stride) = dir_strides(const_u16, all_const, offset_u16);
    let mut out = Vec::with_capacity(
        INDEXED_HEADER_BYTES + const_dir.len() * (const_stride + off_stride) + padded_packed_len,
    );
    out.extend_from_slice(&[bit_width, flags, 0, 0]);
    for &entry in const_dir {
        if const_u16 {
            let encoded: u16 = match entry {
                PACKED_GROUP => PACKED_GROUP_U16,
                RLE_GROUP => RLE_GROUP_U16,
                _ if (entry & SPARSE_FLAG) != 0 => {
                    narrow::<u16, u32>(entry & !SPARSE_FLAG) | SPARSE_FLAG_U16
                }
                _ => narrow(entry),
            };
            out.extend_from_slice(&encoded.to_le_bytes());
        } else {
            out.extend_from_slice(&entry.to_le_bytes());
        }
    }
    if !all_const {
        for &offset in off_dir {
            let bytes = offset.to_le_bytes();
            out.extend_from_slice(&bytes[..off_stride]);
        }
        out.extend_from_slice(packed_buf);
        out.extend_from_slice(&[0u8; MINI_TAIL_PAD]);
    }
    out
}

#[inline(always)]
fn read_le_u64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(
        *data[off..]
            .first_chunk::<8>()
            .expect("packed_data carries MINI_TAIL_PAD zero bytes past every group"),
    )
}

#[inline(always)]
fn read_le_u16(slice: &[u8], index: usize) -> u16 {
    u16::from_le_bytes(
        *slice[index * 2..]
            .first_chunk::<2>()
            .expect("u16 in bounds"),
    )
}

#[inline(always)]
fn read_le_u32(slice: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(
        *slice[index * 4..]
            .first_chunk::<4>()
            .expect("u32 in bounds"),
    )
}

/// Unpack `count` `W`-bit IDs (`W` in `{3, 5, 6, 7}`) from padded `data` into `dst`.
#[inline(always)]
fn unpack_octets_u8<const W: usize>(data: &[u8], count: usize, dst: &mut [u8; MINI_BLOCK_ROWS]) {
    let octets = count.div_ceil(8);
    if octets == 0 {
        return;
    }
    let mask = narrow::<u8, u32>((1u32 << W) - 1);
    let (chunks, _) = dst.as_chunks_mut::<8>();
    for (octet_idx, chunk) in chunks[..octets].iter_mut().enumerate() {
        let word = read_le_u64(data, octet_idx * W);
        for (j, slot) in chunk.iter_mut().enumerate() {
            *slot = (((word >> (W * j)) & 0xFF) as u8) & mask;
        }
    }
}

/// Zero-copy borrowed view over an indexed `MiniBlockIds` wire section (`O(1)` open, `Copy`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MiniBlockIdsView<'a> {
    row_count: u32,
    bit_width: u8,
    flags: u8,
    group_kind_or_const: &'a [u8],
    group_packed_offset: &'a [u8],
    packed_data: &'a [u8],
}

#[inline(always)]
fn ensure_len(actual: usize, expected: usize) -> Result<(), FrseError> {
    if actual < expected {
        return Err(FrseError::Truncated {
            expected: expected as u64,
            actual: actual as u64,
        });
    }
    Ok(())
}

impl<'a> MiniBlockIdsView<'a> {
    /// Open an indexed `MiniBlockIds` section in strict `O(1)` time (for trusted or CRC-verified
    /// wire buffers).
    pub(crate) fn open_trusted(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
    ) -> Result<Self, FrseError> {
        ensure_len(bytes.len(), INDEXED_HEADER_BYTES)?;
        let (bit_width, flags) = (bytes[0], bytes[1]);
        FrseError::ensure_corrupt(
            (flags & !MINI_FLAGS_KNOWN) == 0 && bytes[2] == 0 && bytes[3] == 0,
            "invalid mini-block header flags",
        )?;
        FrseError::ensure_corrupt(
            bit_width == id_bit_width(dict_count as usize),
            "mini-block bit_width does not match the anchor count",
        )?;
        if bit_width == 0 {
            FrseError::ensure_corrupt(
                flags == 0 && bytes.len() == INDEXED_HEADER_BYTES,
                "width-0 mini-block must have zero flags and no trailing bytes",
            )?;
            return Ok(Self {
                row_count,
                bit_width: 0,
                flags: 0,
                group_kind_or_const: &[],
                group_packed_offset: &[],
                packed_data: &[],
            });
        }
        Self::open_nonzero_width(bytes, row_count, dict_count, bit_width, flags)
    }

    fn open_nonzero_width(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
        bit_width: u8,
        flags: u8,
    ) -> Result<Self, FrseError> {
        let expect_const_u16 = (dict_count as usize) <= MINI_CONST_U16_MAX_DICT;
        let all_const = (flags & MINI_FLAG_ALL_CONST) != 0;
        let offset_u16 = (flags & MINI_FLAG_OFFSET_U16) != 0;
        FrseError::ensure_corrupt(
            ((flags & MINI_FLAG_CONST_U16) != 0) == expect_const_u16,
            "non-canonical mini-block const directory width",
        )?;
        FrseError::ensure_corrupt(
            !(all_const && offset_u16),
            "mini-block ALL_CONST cannot combine with OFFSET_U16",
        )?;
        let group_count = (row_count as usize).div_ceil(MINI_BLOCK_ROWS);
        let (const_stride, off_stride) = dir_strides(expect_const_u16, all_const, offset_u16);
        let offset_start = INDEXED_HEADER_BYTES + group_count * const_stride;
        let packed_start = offset_start + group_count * off_stride;
        ensure_len(bytes.len(), packed_start)?;
        let packed_data = &bytes[packed_start..];
        if all_const {
            FrseError::ensure_corrupt(
                packed_data.is_empty(),
                "non-canonical mini-block ALL_CONST flag vs packed payload",
            )?;
        } else {
            ensure_len(bytes.len(), packed_start + MINI_TAIL_PAD + 1)?;
            FrseError::ensure_corrupt(
                (packed_data.len() <= usize::from(u16::MAX)) == offset_u16,
                "non-canonical mini-block offset directory width",
            )?;
        }
        Ok(Self {
            row_count,
            bit_width,
            flags,
            group_kind_or_const: &bytes[INDEXED_HEADER_BYTES..offset_start],
            group_packed_offset: &bytes[offset_start..packed_start],
            packed_data,
        })
    }

    /// Validate an untrusted indexed `MiniBlockIds` section with zero heap allocations:
    /// checks header, directory widths/offsets, trailing zero pad, RLE structure, zero trailing
    /// padding bits, exact payload coverage, and every ID `< dict_count`.
    pub(crate) fn validate(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
    ) -> Result<Self, FrseError> {
        let view = Self::open_trusted(bytes, row_count, dict_count)?;
        FrseError::ensure_corrupt(
            row_count == 0 || dict_count != 0,
            "non-empty mini-block cannot reference empty dictionary",
        )?;
        if view.bit_width == 0 {
            return Ok(view);
        }
        let payload_len = if view.packed_data.is_empty() {
            0
        } else {
            let tail = view.packed_data.len() - MINI_TAIL_PAD;
            FrseError::ensure_corrupt(
                view.packed_data[tail..].iter().all(|&b| b == 0),
                "mini-block trailing pad bytes must be zero",
            )?;
            tail
        };
        let mut state = GroupValidateState {
            expected_offset: 0,
            payload_len: narrow(payload_len),
            dict_count,
            ids_fill_width: (1u64 << usize::from(view.bit_width)) == u64::from(dict_count),
            buf: [0u32; MINI_BLOCK_ROWS],
        };
        for group_index in 0..view.group_count() {
            let offset = view.group_offset(group_index);
            let count = group_row_count(row_count as usize, group_index);
            match view.group_kind(group_index) {
                GroupKind::Constant(id) => {
                    FrseError::ensure_corrupt(
                        id < dict_count && offset == 0,
                        "invalid mini-block constant group entry",
                    )?;
                }
                kind => {
                    FrseError::ensure_corrupt(
                        offset == u64_to_usize(state.expected_offset),
                        "mini-block non-constant group offset mismatch",
                    )?;
                    state.expected_offset = narrow(match kind {
                        GroupKind::Packed => {
                            view.validate_packed_ids(offset, count, &mut state, false)?
                        }
                        GroupKind::Rle => view.validate_rle_group(count, offset, &mut state)?,
                        GroupKind::Sparse { base_id, .. } => {
                            view.validate_sparse_group(base_id, count, offset, &mut state)?
                        }
                        GroupKind::Constant(_) => unreachable!(),
                    });
                }
            }
        }
        FrseError::ensure_corrupt(
            u64_to_usize(state.expected_offset) == payload_len,
            "mini-block packed groups do not cover the packed payload",
        )?;
        Ok(view)
    }

    fn validate_packed_ids(
        &self,
        offset: usize,
        count: usize,
        state: &mut GroupValidateState,
        always_unpack: bool,
    ) -> Result<usize, FrseError> {
        let end = self.check_packed_span(offset, count, state.payload_len as usize)?;
        if always_unpack || !state.ids_fill_width {
            unpack_lsb_u32(
                &self.packed_data[offset..],
                count,
                self.bit_width,
                &mut state.buf,
            );
            FrseError::ensure_corrupt(
                state.ids_fill_width || state.buf[..count].iter().all(|&id| id < state.dict_count),
                "mini-block packed ID out of anchor bounds",
            )?;
        }
        Ok(end)
    }

    fn validate_rle_group(
        &self,
        count: usize,
        offset: usize,
        state: &mut GroupValidateState,
    ) -> Result<usize, FrseError> {
        let payload_len = state.payload_len as usize;
        ensure_len(payload_len, offset + 1)?;
        let num_runs = usize::from(self.packed_data[offset]);
        let ids_start = offset + 1 + num_runs;
        FrseError::ensure_corrupt(
            num_runs >= 2 && num_runs < count,
            "mini-block RLE run count out of range",
        )?;
        ensure_len(payload_len, ids_start)?;
        let total_rows: usize = self.packed_data[offset + 1..ids_start]
            .iter()
            .map(|&len_m1| usize::from(len_m1) + 1)
            .sum();
        FrseError::ensure_corrupt(
            total_rows == count,
            "mini-block RLE run lengths do not sum to group length",
        )?;
        let end = self.validate_packed_ids(ids_start, num_runs, state, true)?;
        FrseError::ensure_corrupt(
            state.buf[..num_runs].windows(2).all(|w| w[0] != w[1]),
            "mini-block RLE has equal adjacent run IDs",
        )?;
        Ok(end)
    }

    fn validate_sparse_group(
        &self,
        base_id: u32,
        count: usize,
        offset: usize,
        state: &mut GroupValidateState,
    ) -> Result<usize, FrseError> {
        FrseError::ensure_corrupt(
            base_id < state.dict_count,
            "mini-block sparse base_id out of anchor bounds",
        )?;
        let exc_start = offset + size_of::<u64>();
        ensure_len(state.payload_len as usize, exc_start)?;
        let mask = read_le_u64(self.packed_data, offset);
        let exc_count = mask.count_ones() as usize;
        FrseError::ensure_corrupt(
            exc_count > 0
                && exc_count < count
                && (count == MINI_BLOCK_ROWS || (mask >> count) == 0),
            "mini-block sparse exception_mask invalid for group length",
        )?;
        let end = self.validate_packed_ids(exc_start, exc_count, state, true)?;
        FrseError::ensure_corrupt(
            state.buf[..exc_count].iter().all(|&id| id != base_id),
            "mini-block sparse exception ID duplicates base_id",
        )?;
        Ok(end)
    }

    fn check_packed_span(
        &self,
        offset: usize,
        count: usize,
        payload_len: usize,
    ) -> Result<usize, FrseError> {
        let width = usize::from(self.bit_width);
        let end = offset.checked_add(packed_group_bytes(count, width)).ok_or(
            FrseError::CorruptBlock {
                detail: "mini-block packed offset overflow",
            },
        )?;
        ensure_len(payload_len, end)?;
        let trailing_bits = (count * width) & BYTE_BIT_MASK;
        FrseError::ensure_corrupt(
            trailing_bits == 0 || (self.packed_data[end - 1] >> trailing_bits) == 0,
            "mini-block packed group has non-zero padding bits",
        )?;
        Ok(end)
    }

    #[inline(always)]
    fn group_kind(&self, group_index: usize) -> GroupKind {
        if self.bit_width == 0 {
            return GroupKind::Constant(0);
        }
        let raw = if (self.flags & MINI_FLAG_CONST_U16) != 0 {
            match read_le_u16(self.group_kind_or_const, group_index) {
                PACKED_GROUP_U16 => PACKED_GROUP,
                RLE_GROUP_U16 => RLE_GROUP,
                v if (v & SPARSE_FLAG_U16) != 0 => u32::from(v & !SPARSE_FLAG_U16) | SPARSE_FLAG,
                v => u32::from(v),
            }
        } else {
            read_le_u32(self.group_kind_or_const, group_index)
        };
        match raw {
            PACKED_GROUP => GroupKind::Packed,
            RLE_GROUP => GroupKind::Rle,
            v if (v & SPARSE_FLAG) != 0 => {
                let offset = self.group_offset(group_index);
                let exception_mask = if offset + size_of::<u64>() <= self.packed_data.len() {
                    read_le_u64(self.packed_data, offset)
                } else {
                    0
                };
                GroupKind::Sparse {
                    base_id: v & !SPARSE_FLAG,
                    exception_mask,
                }
            }
            v => GroupKind::Constant(v),
        }
    }

    #[inline(always)]
    fn group_offset(&self, group_index: usize) -> usize {
        if self.group_packed_offset.is_empty() {
            0
        } else if (self.flags & MINI_FLAG_OFFSET_U16) != 0 {
            usize::from(read_le_u16(self.group_packed_offset, group_index))
        } else {
            read_le_u32(self.group_packed_offset, group_index) as usize
        }
    }

    #[inline(always)]
    fn rle_group_parts(&self, group_index: usize) -> (&'a [u8], usize) {
        let offset = self.group_offset(group_index);
        let num_runs = usize::from(self.packed_data[offset]);
        let lens_start = offset + 1;
        let ids_start = lens_start + num_runs;
        (&self.packed_data[lens_start..ids_start], ids_start)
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
                let (lens, ids_start) = self.rle_group_parts(group_index);
                let mut pos = 0usize;
                for (r, &len_m1) in lens.iter().enumerate() {
                    pos += usize::from(len_m1) + 1;
                    if lane < pos {
                        return read_lsb_u32(&self.packed_data[ids_start..], self.bit_width, r);
                    }
                }
                unreachable!("validated RLE group runs sum to group length")
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                if ((exception_mask >> lane) & 1) == 0 {
                    base_id
                } else {
                    let rank = (exception_mask & ((1u64 << lane) - 1)).count_ones() as usize;
                    let exc_start = self.group_offset(group_index) + size_of::<u64>();
                    read_lsb_u32(&self.packed_data[exc_start..], self.bit_width, rank)
                }
            }
            GroupKind::Packed => {
                let start = self.group_offset(group_index);
                read_lsb_u32(&self.packed_data[start..], self.bit_width, lane)
            }
        }
    }

    #[inline(always)]
    fn for_each_rle_run(
        &self,
        group_index: usize,
        run_ids: &mut [u32; MINI_BLOCK_ROWS],
        mut visit: impl FnMut(usize, usize, u32),
    ) {
        let (lens, ids_start) = self.rle_group_parts(group_index);
        unpack_lsb_u32(
            &self.packed_data[ids_start..],
            lens.len(),
            self.bit_width,
            run_ids,
        );
        let mut pos = 0usize;
        for (r, &len_m1) in lens.iter().enumerate() {
            let run_len = usize::from(len_m1) + 1;
            visit(pos, run_len, run_ids[r]);
            pos += run_len;
        }
    }

    /// Materialize all dictionary IDs of 64-row group `group_index` into `out[..count]` and return
    /// `count` (`1..=64`).
    #[inline]
    pub(crate) fn unpack_group(
        &self,
        group_index: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) -> usize {
        let count = group_row_count(self.row_count as usize, group_index);
        match self.group_kind(group_index) {
            GroupKind::Constant(constant_id) => out[..count].fill(constant_id),
            GroupKind::Rle => {
                let mut run_ids = [0u32; MINI_BLOCK_ROWS];
                self.for_each_rle_run(group_index, &mut run_ids, |pos, run_len, id| {
                    out[pos..pos + run_len].fill(id);
                });
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                out[..count].fill(base_id);
                let exc_count = exception_mask.count_ones() as usize;
                let exc_start = self.group_offset(group_index) + size_of::<u64>();
                let mut exc_buf = [0u32; MINI_BLOCK_ROWS];
                unpack_lsb_u32(
                    &self.packed_data[exc_start..],
                    exc_count,
                    self.bit_width,
                    &mut exc_buf,
                );
                let (mut mask, mut idx) = (exception_mask, 0usize);
                while mask != 0 {
                    out[mask.trailing_zeros() as usize] = exc_buf[idx];
                    idx += 1;
                    mask &= mask - 1;
                }
            }
            GroupKind::Packed => {
                let start = self.group_offset(group_index);
                unpack_lsb_u32(&self.packed_data[start..], count, self.bit_width, out);
            }
        }
        count
    }

    /// Visit dictionary IDs for `range` yielding [`IdRangeRun::Repeat`] for `Constant` and `Rle`
    /// runs and [`IdRangeRun::Slice`] for `Packed` groups.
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
        let mut row = range.start;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let group_len = group_row_count(self.row_count as usize, group_index);
            let take = (group_len - lane).min(range.end - row);
            match self.group_kind(group_index) {
                GroupKind::Constant(id) => visit(IdRangeRun::Repeat { id, count: take }),
                GroupKind::Rle => {
                    let end_lane = lane + take;
                    self.for_each_rle_run(group_index, &mut group_buf, |pos, run_len, id| {
                        let overlap_start = pos.max(lane);
                        let overlap_end = (pos + run_len).min(end_lane);
                        if overlap_start < overlap_end {
                            visit(IdRangeRun::Repeat {
                                id,
                                count: overlap_end - overlap_start,
                            });
                        }
                    });
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } if ((exception_mask >> lane) & word_tail_mask(take)) == 0 => {
                    visit(IdRangeRun::Repeat {
                        id: base_id,
                        count: take,
                    });
                }
                GroupKind::Packed | GroupKind::Sparse { .. } => {
                    let _ = self.unpack_group(group_index, &mut group_buf);
                    visit(IdRangeRun::Slice(&group_buf[lane..lane + take]));
                }
            }
            row += take;
        }
    }

    /// Visit dictionary IDs for `range` in up-to-64-row chunks, short-circuiting on `Break`.
    #[inline]
    pub(crate) fn try_for_each_range_chunk<B>(
        &self,
        range: Range<usize>,
        mut visit: impl FnMut(&[u32]) -> std::ops::ControlFlow<B>,
    ) -> std::ops::ControlFlow<B> {
        assert!(
            range.start <= range.end && range.end <= self.row_count as usize,
            "for_each_range_chunk out of bounds"
        );
        let mut row = range.start;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let group_len = self.unpack_group(group_index, &mut group_buf);
            let take = (group_len - lane).min(range.end - row);
            if let std::ops::ControlFlow::Break(b) = visit(&group_buf[lane..lane + take]) {
                return std::ops::ControlFlow::Break(b);
            }
            row += take;
        }
        std::ops::ControlFlow::Continue(())
    }

    /// Visit dictionary IDs for `range` in up-to-64-row chunks.
    #[inline]
    pub(crate) fn for_each_range_chunk(&self, range: Range<usize>, mut visit: impl FnMut(&[u32])) {
        let _ = self.try_for_each_range_chunk(range, |chunk| {
            visit(chunk);
            std::ops::ControlFlow::<()>::Continue(())
        });
    }

    /// Unpack dictionary IDs for `range` into `out[..range.len()]`.
    pub(crate) fn unpack_range(&self, range: Range<usize>, out: &mut [u32]) {
        assert!(
            out.len() >= range.len(),
            "unpack_range output buffer too small"
        );
        if self.bit_width == 0 {
            out[..range.len()].fill(0);
            return;
        }
        let (mut row, mut out_pos) = (range.start, 0usize);
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let take =
                (group_row_count(self.row_count as usize, group_index) - lane).min(range.end - row);
            if lane == 0
                && take == MINI_BLOCK_ROWS
                && let Some(dst) = out[out_pos..].first_chunk_mut::<MINI_BLOCK_ROWS>()
            {
                let _ = self.unpack_group(group_index, dst);
            } else {
                let _ = self.unpack_group(group_index, &mut group_buf);
                out[out_pos..out_pos + take].copy_from_slice(&group_buf[lane..lane + take]);
            }
            out_pos += take;
            row += take;
        }
    }

    #[inline(always)]
    fn load_u8_4x16<S: Simd>(simd: S, src: &[u8]) -> [u8x16<S>; 4] {
        [
            u8x16::from_slice(simd, &src[0..16]),
            u8x16::from_slice(simd, &src[16..32]),
            u8x16::from_slice(simd, &src[32..48]),
            u8x16::from_slice(simd, &src[48..64]),
        ]
    }

    /// Unpack `count` packed `2..=8`-bit IDs into four `u8x16` SIMD vectors in row order `0..63`,
    /// with `W` hoisted as a compile-time constant outside the per-group filter loop.
    #[inline(always)]
    fn unpack_u8_4x16<S: Simd, const W: usize>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
    ) -> [u8x16<S>; 4] {
        if matches!(W, 2 | 4 | 8) {
            let full_bytes = (MINI_BLOCK_ROWS * W) / 8;
            let mut tail_buf = [0u8; MINI_BLOCK_ROWS];
            let src: &[u8] = if count == MINI_BLOCK_ROWS {
                &self.packed_data[group_start..group_start + full_bytes]
            } else {
                let group_bytes = packed_group_bytes(count, W);
                tail_buf[..group_bytes]
                    .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
                &tail_buf[..full_bytes]
            };
            return match W {
                2 => {
                    let p = u8x16::from_slice(simd, &src[0..16]);
                    let mask = u8x16::splat(simd, 0x03);
                    let (b0, b1, b2, b3) = (p & mask, (p >> 2) & mask, (p >> 4) & mask, p >> 6);
                    let lo01: u16x8<S> = b0.zip_low(b1).bitcast();
                    let lo23: u16x8<S> = b2.zip_low(b3).bitcast();
                    let hi01: u16x8<S> = b0.zip_high(b1).bitcast();
                    let hi23: u16x8<S> = b2.zip_high(b3).bitcast();
                    [
                        lo01.zip_low(lo23).bitcast(),
                        lo01.zip_high(lo23).bitcast(),
                        hi01.zip_low(hi23).bitcast(),
                        hi01.zip_high(hi23).bitcast(),
                    ]
                }
                4 => {
                    let mask = u8x16::splat(simd, 0x0F);
                    let p0 = u8x16::from_slice(simd, &src[0..16]);
                    let p1 = u8x16::from_slice(simd, &src[16..32]);
                    let (lo0, hi0) = (p0 & mask, p0 >> 4);
                    let (lo1, hi1) = (p1 & mask, p1 >> 4);
                    [
                        lo0.zip_low(hi0),
                        lo0.zip_high(hi0),
                        lo1.zip_low(hi1),
                        lo1.zip_high(hi1),
                    ]
                }
                _ => Self::load_u8_4x16(simd, src),
            };
        }
        let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
        let packed = &self.packed_data[group_start..];
        match W {
            3 => unpack_octets_u8::<3>(packed, count, &mut u8_buf),
            5 => unpack_octets_u8::<5>(packed, count, &mut u8_buf),
            6 => unpack_octets_u8::<6>(packed, count, &mut u8_buf),
            7 => unpack_octets_u8::<7>(packed, count, &mut u8_buf),
            _ => unreachable!("unpack_u8_4x16 handles bit_width 2..=8"),
        }
        Self::load_u8_4x16(simd, &u8_buf)
    }

    #[inline(always)]
    fn eval_packed_u8_64<S: Simd, const W: usize>(
        &self,
        simd: S,
        group_start: usize,
        count: usize,
        mut eval16: impl FnMut(u8x16<S>) -> mask8x16<S>,
    ) -> u64 {
        let [v0, v1, v2, v3] = self.unpack_u8_4x16::<S, W>(simd, group_start, count);
        pack_mask64_u8x16(simd, eval16(v0), eval16(v1), eval16(v2), eval16(v3))
    }

    #[inline]
    fn filter_groups_bit01(
        &self,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_excl: bool,
        pred: impl Fn(u32) -> bool + Copy,
    ) {
        if self.bit_width == 0 {
            let fill = if pred(0) { u64::MAX } else { 0 };
            self.filter_groups(active_rows, out_bitmap, base_excl, pred, |_, _, _| fill);
        } else {
            let h = u8::from(pred(0)) | (u8::from(pred(1)) << 1);
            self.filter_groups(
                active_rows,
                out_bitmap,
                base_excl,
                pred,
                |off, _, _| match h {
                    0 => 0,
                    1 => !read_le_u64(self.packed_data, off),
                    2 => read_le_u64(self.packed_data, off),
                    _ => u64::MAX,
                },
            );
        }
    }

    fn filter_dispatch(
        &self,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_excl: bool,
        pred: impl Fn(u32) -> bool + Copy,
        u8_pred: impl FnOnce(u8) -> U8SimdPred,
    ) {
        match self.bit_width {
            0..=1 => self.filter_groups_bit01(active_rows, out_bitmap, base_excl, pred),
            bw @ 2..=8 => match u8_pred(bw) {
                U8SimdPred::Empty => out_bitmap.fill(0),
                U8SimdPred::All => {
                    self.filter_groups(active_rows, out_bitmap, base_excl, pred, |_, _, _| {
                        u64::MAX
                    });
                }
                simd_pred => {
                    self.filter_u8_simd(simd_pred, active_rows, out_bitmap, base_excl, pred);
                }
            },
            _ => self.filter_groups(
                active_rows,
                out_bitmap,
                base_excl,
                pred,
                |off, count, buf| {
                    unpack_lsb_u32(&self.packed_data[off..], count, self.bit_width, buf);
                    pack_mask64_u32(buf, pred)
                },
            ),
        }
    }

    fn filter_u8_simd(
        &self,
        simd_pred: U8SimdPred,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_excl: bool,
        pred: impl Fn(u32) -> bool + Copy,
    ) {
        dispatch!(simd_level(), simd => {
            macro_rules! run_w {
                ($w:literal, $eval:expr) => {
                    self.filter_groups(active_rows, out_bitmap, base_excl, pred, |off, count, _| {
                        self.eval_packed_u8_64::<_, $w>(simd, off, count, $eval)
                    })
                };
            }
            macro_rules! run {
                ($eval:expr) => {
                    match self.bit_width {
                        2 => run_w!(2, $eval),
                        3 => run_w!(3, $eval),
                        4 => run_w!(4, $eval),
                        5 => run_w!(5, $eval),
                        6 => run_w!(6, $eval),
                        7 => run_w!(7, $eval),
                        8 => run_w!(8, $eval),
                        _ => unreachable!("filter_u8_simd handles bit_width 2..=8"),
                    }
                };
            }
            simd.vectorize(#[inline(always)] || match simd_pred {
                U8SimdPred::Empty | U8SimdPred::All => unreachable!("handled in filter_dispatch"),
                U8SimdPred::Eq(t) => {
                    let tv = u8x16::splat(simd, t);
                    run!(|v| v.simd_eq(tv));
                }
                U8SimdPred::Range { lo, span } => {
                    let (lv, sv) = (u8x16::splat(simd, lo), u8x16::splat(simd, span));
                    run!(|v| (v - lv).simd_lt(sv));
                }
                U8SimdPred::Lut16(lut) => {
                    let (lv, ff) = (u8x16::from_slice(simd, &lut), u8x16::splat(simd, 0xFF));
                    run!(|v| lv.swizzle_dyn(v).simd_eq(ff));
                }
                U8SimdPred::Bitset32(bytes) => {
                    const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
                    let tbl_lo = u8x16::from_slice(simd, &bytes[0..16]);
                    let tbl_hi = u8x16::from_slice(simd, &bytes[16..32]);
                    let bit_lut = u8x16::from_slice(simd, &BIT_LUT);
                    let (mask_7, zero) = (u8x16::splat(simd, 7), u8x16::splat(simd, 0));
                    run!(|v| {
                        !(tbl_lo.concat_swizzle_dyn(tbl_hi, v >> 3) & bit_lut.swizzle_dyn(v & mask_7))
                            .simd_eq(zero)
                    });
                }
            });
        });
    }

    /// Evaluate `id == target_id` across all active rows.
    pub(crate) fn filter_id_eq(
        &self,
        target_id: u32,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        self.filter_dispatch(
            active_rows,
            out_bitmap,
            true,
            |id| id == target_id,
            |_| u8::try_from(target_id).map_or(U8SimdPred::Empty, U8SimdPred::Eq),
        );
    }

    /// Evaluate `id_range.contains(&id)` across all active rows.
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
        let (lo, span) = (id_range.start, id_range.end - id_range.start);
        self.filter_dispatch(
            active_rows,
            out_bitmap,
            false,
            |id| id.wrapping_sub(lo) < span,
            |bw| {
                let hi = id_range.end.min(1u32 << bw);
                if lo >= hi {
                    U8SimdPred::Empty
                } else if lo == 0 && hi == (1u32 << bw) {
                    U8SimdPred::All
                } else {
                    U8SimdPred::Range {
                        lo: narrow(lo),
                        span: narrow(hi - lo),
                    }
                }
            },
        );
    }

    /// Broadcast a dictionary-ID hit bitset (`hit_bits`) across all active rows.
    pub(crate) fn filter_hit_set(
        &self,
        hit_bits: &[u64],
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        let pred = |id: u32| {
            hit_bits
                .get((id as usize) >> 6)
                .is_some_and(|&w| ((w >> (id & 63)) & 1) != 0)
        };
        self.filter_dispatch(active_rows, out_bitmap, false, pred, |bw| {
            if bw <= 4 {
                let hit0 = hit_bits.first().copied().unwrap_or(0);
                U8SimdPred::Lut16(std::array::from_fn(|i| {
                    if ((hit0 >> i) & 1) != 0 { 0xFF } else { 0 }
                }))
            } else {
                let mut bytes = [0u8; 32];
                for (i, &w) in hit_bits.iter().take(4).enumerate() {
                    bytes[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
                }
                U8SimdPred::Bitset32(bytes)
            }
        });
    }

    #[inline(never)]
    fn eval_sparse_group(
        &self,
        group_index: usize,
        (base_id, exception_mask, base_excl): (u32, u64, bool),
        active_bits: u64,
        group_buf: &mut [u32; MINI_BLOCK_ROWS],
        pred: &impl Fn(u32) -> bool,
    ) -> u64 {
        let base_matches = pred(base_id);
        if base_matches && base_excl {
            return active_bits & !exception_mask;
        }
        let mut bits = if base_matches { !exception_mask } else { 0 };
        if (active_bits & exception_mask) != 0 {
            let exc_count = exception_mask.count_ones() as usize;
            let exc_start = self.group_offset(group_index) + size_of::<u64>();
            unpack_lsb_u32(
                &self.packed_data[exc_start..],
                exc_count,
                self.bit_width,
                group_buf,
            );
            let (mut mask, mut exc_idx) = (exception_mask, 0usize);
            while mask != 0 {
                if pred(group_buf[exc_idx]) {
                    bits |= 1u64 << mask.trailing_zeros();
                }
                exc_idx += 1;
                mask &= mask - 1;
            }
        }
        bits & active_bits
    }

    #[inline(always)]
    fn filter_groups(
        &self,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_excl: bool,
        pred: impl Fn(u32) -> bool,
        mut eval_packed: impl FnMut(usize, usize, &mut [u32; MINI_BLOCK_ROWS]) -> u64,
    ) {
        let row_count = self.row_count as usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        for (group_index, out_word) in active_rows.group_range().zip(out_bitmap.iter_mut()) {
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
                GroupKind::Constant(id) => {
                    if pred(id) {
                        active_bits
                    } else {
                        0
                    }
                }
                GroupKind::Rle => {
                    let mut bits = 0u64;
                    self.for_each_rle_run(group_index, &mut group_buf, |pos, run_len, id| {
                        if pred(id) {
                            bits |= word_tail_mask(run_len) << pos;
                        }
                    });
                    bits & active_bits
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => self.eval_sparse_group(
                    group_index,
                    (base_id, exception_mask, base_excl),
                    active_bits,
                    &mut group_buf,
                    &pred,
                ),
                GroupKind::Packed => {
                    eval_packed(self.group_offset(group_index), count, &mut group_buf) & active_bits
                }
            };
        }
    }
}

struct GroupValidateState {
    expected_offset: u64,
    payload_len: u32,
    dict_count: u32,
    ids_fill_width: bool,
    buf: [u32; MINI_BLOCK_ROWS],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_wire(ids: &[u32], dict_count: usize) -> Vec<u8> {
        encode_mini_block_ids(ids, dict_count).expect("encode")
    }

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
        let wire = encode_wire(ids, dict_count);
        let g = ids.len().div_ceil(MINI_BLOCK_ROWS);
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
            assert_eq!(view.bit_width(), id_bit_width(dict_count));
            assert_eq!(view.group_count(), g);

            for (r, &expected) in ids.iter().enumerate() {
                assert_eq!(view.id_at(r), expected, "id_at({r})");
            }

            let mut buf = [0u32; MINI_BLOCK_ROWS];
            for (group_idx, chunk) in ids.chunks(MINI_BLOCK_ROWS).enumerate() {
                let len = view.unpack_group(group_idx, &mut buf);
                assert_eq!(&buf[..len], chunk);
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

        let wire = encode_wire(&ids, 300);
        let view = MiniBlockIdsView::validate(&wire, 195, 300).expect("valid");
        assert!(matches!(view.group_kind(1), GroupKind::Sparse { .. }));

        assert!(matches!(
            MiniBlockIdsView::validate(&wire[..3], 195, 300),
            Err(FrseError::Truncated { .. })
        ));
        for (byte_idx, bad_val) in [(1usize, 0x80u8), (2, 1), (3, 1)] {
            let mut bad_res = wire.clone();
            bad_res[byte_idx] |= bad_val;
            assert!(matches!(
                MiniBlockIdsView::validate(&bad_res, 195, 300),
                Err(FrseError::CorruptBlock { .. })
            ));
        }
        let mut bad_bw = wire.clone();
        bad_bw[0] = 8;
        assert!(MiniBlockIdsView::validate(&bad_bw, 195, 300).is_err());

        let mut bad_const = wire.clone();
        bad_const[4..6].copy_from_slice(&300u16.to_le_bytes());
        assert!(MiniBlockIdsView::validate(&bad_const, 195, 300).is_err());

        let mut bad_const_off = wire.clone();
        let off_start = 4 + 4 * 2;
        bad_const_off[off_start..off_start + 2].copy_from_slice(&1u16.to_le_bytes());
        assert!(MiniBlockIdsView::validate(&bad_const_off, 195, 300).is_err());

        let packed_start = 4 + 4 * 4;
        let mut bad_zero_mask = wire.clone();
        bad_zero_mask[packed_start..packed_start + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(MiniBlockIdsView::validate(&bad_zero_mask, 195, 300).is_err());

        assert!(matches!(
            MiniBlockIdsView::validate(&wire[..packed_start + 4], 195, 300),
            Err(FrseError::Truncated { .. })
        ));

        let mut trailing = wire.clone();
        trailing.push(0);
        assert!(MiniBlockIdsView::validate(&trailing, 195, 300).is_err());

        // Non-zero trailing tail-pad byte rejected.
        let mut bad_tail = wire.clone();
        *bad_tail.last_mut().expect("non-empty") = 1;
        assert!(MiniBlockIdsView::validate(&bad_tail, 195, 300).is_err());

        // Non-zero padding bits on partial last group (byte right before the 8-byte tail pad).
        let mut bad_pad = wire.clone();
        let last_payload_idx = bad_pad.len() - MINI_TAIL_PAD - 1;
        bad_pad[last_payload_idx] |= 0x80;
        assert!(MiniBlockIdsView::validate(&bad_pad, 195, 300).is_err());
    }

    #[test]
    fn rle_group_roundtrip_runs_and_validation() {
        let mut ids = Vec::with_capacity(128);
        ids.extend(std::iter::repeat_n(1u32, 20));
        ids.extend(std::iter::repeat_n(20u32, 15));
        ids.extend(std::iter::repeat_n(50u32, 19));
        ids.extend(std::iter::repeat_n(70u32, 10));
        ids.extend(std::iter::repeat_n(70u32, 64));

        let wire = encode_wire(&ids, 74);
        let view = MiniBlockIdsView::validate(&wire, 128, 74).expect("validate");
        assert_eq!(view.group_kind(0), GroupKind::Rle);
        verify_indexed_view_roundtrip(&ids, 74);

        let mut reconstructed = Vec::new();
        view.for_each_range_runs(5..120, |run| match run {
            IdRangeRun::Repeat { id, count } => {
                reconstructed.extend(std::iter::repeat_n(id, count));
            }
            IdRangeRun::Slice(s) => reconstructed.extend_from_slice(s),
        });
        assert_eq!(reconstructed, ids[5..120]);

        let packed_start = 4 + 2 * 4;
        let mut bad_sum = wire.clone();
        bad_sum[packed_start + 1] += 1;
        assert!(MiniBlockIdsView::validate(&bad_sum, 128, 74).is_err());
    }

    #[test]
    fn unpack_range_and_group_parity_all_bit_widths_and_partial_tails() {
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
                let wire = encode_wire(&ids, dict_count as usize);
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
            }
        }
    }
}
