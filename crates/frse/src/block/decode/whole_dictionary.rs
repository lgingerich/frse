//! `WholeDictionary` 4-quarter SIMD decoder writing decoded bytes and `row_offsets` in a single
//! pass.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use super::super::{AnchorTable, Sorted};
use super::{WholeDictionaryRows, split_quarters};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, group_row_count};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::narrow;

const _: () = assert!(DECODE_BUFFER_PADDING >= 64);

/// [`MINI_BLOCK_ROWS`] as a row-cursor step.
const GROUP_ROWS: u32 = 64;
const _: () = assert!(GROUP_ROWS as usize == MINI_BLOCK_ROWS);

/// One disjoint group quarter used by the 4-quarter `WholeDictionary` decoder.
///
/// Positions are `u32`: they stay within the block's decoded bytes and rows, which the block
/// limits capacity at `u32::MAX`, so the `u32` additions below cannot overflow.
struct WholeDictionaryQuarter<'a> {
    groups: Range<u32>,
    /// Block byte offset of `output[0]`.
    base: u32,
    output: &'a mut [u8],
    row_offsets_output: &'a mut [u32],
    /// Bytes written to `output` so far.
    write_offset: u32,
    /// Rows written to `row_offsets_output` so far.
    row_index: u32,
}

#[inline(always)]
fn copy_anchor_simd16<S: Simd>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    anchor_id: usize,
    target: &mut [u8],
    write_offset: u32,
) -> u32 {
    let anchor_start = anchors.byte_offsets[anchor_id];
    let len = anchors.byte_offsets[anchor_id + 1] - anchor_start;
    let (start, position) = (anchor_start as usize, write_offset as usize);
    u8x16::from_slice(simd, &anchors.data[start..start + 16])
        .store_slice(&mut target[position..position + 16]);
    write_offset + len
}

#[inline(always)]
fn copy_anchor_simd32<S: Simd>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    anchor_id: usize,
    target: &mut [u8],
    write_offset: u32,
) -> u32 {
    let anchor_start = anchors.byte_offsets[anchor_id];
    let len = anchors.byte_offsets[anchor_id + 1] - anchor_start;
    let (start, position) = (anchor_start as usize, write_offset as usize);
    u8x32::from_slice(simd, &anchors.data[start..start + 32])
        .store_slice(&mut target[position..position + 32]);
    write_offset + len
}

#[inline(always)]
fn copy_anchor_simd64<S: Simd>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    anchor_id: usize,
    target: &mut [u8],
    write_offset: u32,
) -> u32 {
    let anchor_start = anchors.byte_offsets[anchor_id];
    let len = anchors.byte_offsets[anchor_id + 1] - anchor_start;
    let (start, position, len_bytes) = (anchor_start as usize, write_offset as usize, len as usize);
    if len_bytes <= 64 {
        u8x32::from_slice(simd, &anchors.data[start..start + 32])
            .store_slice(&mut target[position..position + 32]);
        if len_bytes > 32 {
            u8x32::from_slice(simd, &anchors.data[start + 32..start + 64])
                .store_slice(&mut target[position + 32..position + 64]);
        }
    } else {
        target[position..position + len_bytes]
            .copy_from_slice(&anchors.data[start..start + len_bytes]);
    }
    write_offset + len
}

#[inline(always)]
fn copy_anchor_exact(
    anchors: &AnchorTable<Sorted>,
    anchor_id: usize,
    target: &mut [u8],
    write_offset: u32,
) -> u32 {
    let len = anchors.byte_offsets[anchor_id + 1] - anchors.byte_offsets[anchor_id];
    let slice = anchors.slice(anchor_id);
    let position = write_offset as usize;
    target[position..position + slice.len()].copy_from_slice(slice);
    write_offset + len
}

/// Exact anchor copy, selected by `WIDTH = COPY_EXACT` in [`copy_anchor`].
const COPY_EXACT: usize = 0;

/// Narrowest SIMD copy width (16, 32, or 64) that holds every anchor of at most `len_max` bytes.
/// Longer anchors also map to 64: [`copy_anchor_simd64`] copies them exactly.
#[inline(always)]
fn anchor_copy_width(len_max: u32) -> usize {
    if len_max <= 16 {
        16
    } else if len_max <= 32 {
        32
    } else {
        64
    }
}

/// Copy anchor `anchor_id` to `target[write_offset..]` and return the new write offset, with a
/// `WIDTH`-byte SIMD copy (16, 32, or 64) or an exact copy (`COPY_EXACT`). `WIDTH` is a
/// compile-time constant, so each caller's row loop compiles to one copy kernel.
#[inline(always)]
fn copy_anchor<S: Simd, const WIDTH: usize>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    anchor_id: usize,
    target: &mut [u8],
    write_offset: u32,
) -> u32 {
    match WIDTH {
        16 => copy_anchor_simd16(simd, anchors, anchor_id, target, write_offset),
        32 => copy_anchor_simd32(simd, anchors, anchor_id, target, write_offset),
        64 => copy_anchor_simd64(simd, anchors, anchor_id, target, write_offset),
        COPY_EXACT => copy_anchor_exact(anchors, anchor_id, target, write_offset),
        _ => unreachable!("copy_anchor widths are 16, 32, 64, or COPY_EXACT"),
    }
}

// Flat 4-quarter unrolled SIMD decode kernel specialized by `anchors.len_max` (16/32/64/exact).
// Returns the number of bytes written, which the caller checks against the block's total.
#[inline(always)]
pub(super) fn decode_whole_dictionary_simd<S: Simd>(
    simd: S,
    rows: WholeDictionaryRows<'_>,
    out: &mut [u8],
    row_offsets: &mut [u32],
) -> usize {
    let row_count = rows.row_count as usize;
    let group_count = rows.ids.group_count();
    assert_eq!(
        group_count,
        row_count.div_ceil(MINI_BLOCK_ROWS),
        "mini-block ids hold one group per 64 rows"
    );
    assert_eq!(
        rows.group_out_offsets.len(),
        group_count + 1,
        "group_out_offsets hold one output offset per group plus the end"
    );
    if group_count >= 8 {
        return decode_whole_dictionary_simd_quarters(simd, rows, out, row_offsets);
    }

    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    let mut quarter = WholeDictionaryQuarter {
        groups: 0..narrow(group_count),
        base: 0,
        output: out,
        row_offsets_output: row_offsets,
        write_offset: 0,
        row_index: 0,
    };
    for group_index in 0..group_count {
        let count = group_row_count(row_count, group_index);
        decode_whole_group(simd, rows, &mut quarter, group_index, count, &mut group_ids);
    }
    assert_eq!(
        quarter.row_index as usize, row_count,
        "the groups cover every row of the block"
    );
    quarter.write_offset as usize
}

/// Decode `group_count >= 8` groups as four disjoint quarters advanced in lockstep (4-way ILP),
/// then finish each quarter's remaining groups one at a time.
#[inline(always)]
fn decode_whole_dictionary_simd_quarters<S: Simd>(
    simd: S,
    rows: WholeDictionaryRows<'_>,
    out: &mut [u8],
    row_offsets: &mut [u32],
) -> usize {
    let WholeDictionaryRows { ids, .. } = rows;
    let row_count = rows.row_count as usize;
    let mut group_id_buffers = [[0u32; MINI_BLOCK_ROWS]; 4];
    let mut quarters = decode_whole_dictionary_simd_split(rows, out, row_offsets);
    let [quarter0, quarter1, quarter2, quarter3] = &mut quarters;
    let [ids0, ids1, ids2, ids3] = &mut group_id_buffers;

    // The lockstep loop decodes whole `MINI_BLOCK_ROWS`-row groups. Quarter 3 ends with the
    // block's last group, which may be partial, so it stops one group early and the tail loop
    // below decodes that group with its real row count.
    while quarter0.groups.start < quarter0.groups.end
        && quarter1.groups.start < quarter1.groups.end
        && quarter2.groups.start < quarter2.groups.end
        && quarter3.groups.start + 1 < quarter3.groups.end
    {
        let (current_group0, current_group1, current_group2, current_group3) = (
            quarter0.groups.start as usize,
            quarter1.groups.start as usize,
            quarter2.groups.start as usize,
            quarter3.groups.start as usize,
        );
        if matches!(
            (
                ids.group_kind(current_group0),
                ids.group_kind(current_group1),
                ids.group_kind(current_group2),
                ids.group_kind(current_group3),
            ),
            (
                GroupKind::Packed,
                GroupKind::Packed,
                GroupKind::Packed,
                GroupKind::Packed
            )
        ) {
            decode_packed_groups4(
                simd,
                rows,
                [
                    &mut *quarter0,
                    &mut *quarter1,
                    &mut *quarter2,
                    &mut *quarter3,
                ],
                [&mut *ids0, &mut *ids1, &mut *ids2, &mut *ids3],
            );
        } else {
            decode_whole_group(simd, rows, quarter0, current_group0, MINI_BLOCK_ROWS, ids0);
            decode_whole_group(simd, rows, quarter1, current_group1, MINI_BLOCK_ROWS, ids1);
            decode_whole_group(simd, rows, quarter2, current_group2, MINI_BLOCK_ROWS, ids2);
            decode_whole_group(simd, rows, quarter3, current_group3, MINI_BLOCK_ROWS, ids3);
        }
        quarter0.groups.start += 1;
        quarter1.groups.start += 1;
        quarter2.groups.start += 1;
        quarter3.groups.start += 1;
    }
    for (quarter, id_buffer) in quarters.iter_mut().zip(&mut group_id_buffers) {
        for group_index in quarter.groups.start as usize..quarter.groups.end as usize {
            let count = group_row_count(row_count, group_index);
            decode_whole_group(simd, rows, quarter, group_index, count, id_buffer);
        }
    }
    // Each quarter must end exactly where the next one's split starts.
    for pair in quarters.windows(2) {
        assert_eq!(
            pair[0].base + pair[0].write_offset,
            pair[1].base,
            "a quarter's groups decode to group_out_offsets at its split"
        );
    }
    (quarters[3].base + quarters[3].write_offset) as usize
}

/// Split the groups, `out`, and `row_offsets` into four quarters at group boundaries
/// `group_count / 4`, `/ 2`, and `* 3 / 4`.
#[inline(always)]
fn decode_whole_dictionary_simd_split<'a>(
    rows: WholeDictionaryRows<'_>,
    out: &'a mut [u8],
    row_offsets: &'a mut [u32],
) -> [WholeDictionaryQuarter<'a>; 4] {
    let group_out_offsets = rows.group_out_offsets;
    let group_count = rows.ids.group_count();
    let (group1, group2, group3) = (group_count / 4, group_count / 2, (group_count * 3) / 4);
    let (out_split1, out_split2, out_split3) = (
        group_out_offsets[group1],
        group_out_offsets[group2],
        group_out_offsets[group3],
    );
    let (buffer0, buffer1, buffer2, buffer3) = split_quarters(
        out,
        [
            out_split1 as usize,
            out_split2 as usize,
            out_split3 as usize,
        ],
    );
    let (rows0, rows1, rows2, rows3) = split_quarters(
        row_offsets,
        [
            group1 * MINI_BLOCK_ROWS,
            group2 * MINI_BLOCK_ROWS,
            group3 * MINI_BLOCK_ROWS,
        ],
    );
    // Group indices index `group_out_offsets` (one entry per group plus one), so they fit a
    // `u32`.
    let (group1_u32, group2_u32, group3_u32, group_count_u32): (u32, u32, u32, u32) = (
        narrow(group1),
        narrow(group2),
        narrow(group3),
        narrow(group_count),
    );
    let quarter = |groups, base, output, row_offsets_output| WholeDictionaryQuarter {
        groups,
        base,
        output,
        row_offsets_output,
        write_offset: 0,
        row_index: 0,
    };
    [
        quarter(0..group1_u32, 0, buffer0, rows0),
        quarter(group1_u32..group2_u32, out_split1, buffer1, rows1),
        quarter(group2_u32..group3_u32, out_split2, buffer2, rows2),
        quarter(group3_u32..group_count_u32, out_split3, buffer3, rows3),
    ]
}

/// Decode the current `Packed` group of all four quarters at once, specialized by
/// `anchors.len_max` (16/32/64/exact). The padding check is hoisted per group, so the 64-row
/// inner loop runs with no length or fallback branches.
#[inline(always)]
fn decode_packed_groups4<S: Simd>(
    simd: S,
    rows: WholeDictionaryRows<'_>,
    quarters: [&mut WholeDictionaryQuarter<'_>; 4],
    group_ids: [&mut [u32; MINI_BLOCK_ROWS]; 4],
) {
    let WholeDictionaryRows {
        anchors,
        ids,
        group_out_offsets,
        ..
    } = rows;
    let [quarter0, quarter1, quarter2, quarter3] = &quarters;
    let [ids0, ids1, ids2, ids3] = group_ids;
    let (group0, group1, group2, group3) = (
        quarter0.groups.start as usize,
        quarter1.groups.start as usize,
        quarter2.groups.start as usize,
        quarter3.groups.start as usize,
    );
    ids.unpack_group(group0, MINI_BLOCK_ROWS, ids0);
    ids.unpack_group(group1, MINI_BLOCK_ROWS, ids1);
    ids.unpack_group(group2, MINI_BLOCK_ROWS, ids2);
    ids.unpack_group(group3, MINI_BLOCK_ROWS, ids3);

    let end0 = (group_out_offsets[group0 + 1] - quarter0.base) as usize;
    let end1 = (group_out_offsets[group1 + 1] - quarter1.base) as usize;
    let end2 = (group_out_offsets[group2 + 1] - quarter2.base) as usize;
    let end3 = (group_out_offsets[group3 + 1] - quarter3.base) as usize;
    let output_lens = [
        quarter0.output.len(),
        quarter1.output.len(),
        quarter2.output.len(),
        quarter3.output.len(),
    ];
    let fits = |pad: usize| {
        end0 + pad <= output_lens[0]
            && end1 + pad <= output_lens[1]
            && end2 + pad <= output_lens[2]
            && end3 + pad <= output_lens[3]
    };
    let unpacked_ids = [&*ids0, &*ids1, &*ids2, &*ids3];
    // A wider copy only fits where a narrower one does, so an output too short for the width
    // class copies exactly.
    match anchor_copy_width(anchors.len_max) {
        16 if fits(16) => decode_packed_lanes4::<S, 16>(simd, anchors, quarters, unpacked_ids),
        32 if fits(32) => decode_packed_lanes4::<S, 32>(simd, anchors, quarters, unpacked_ids),
        64 if fits(64) => decode_packed_lanes4::<S, 64>(simd, anchors, quarters, unpacked_ids),
        _ => decode_packed_lanes4::<S, COPY_EXACT>(simd, anchors, quarters, unpacked_ids),
    }
}

/// Write the 64 row offsets and anchor bytes of one full group in each of the four quarters,
/// copying each anchor with [`copy_anchor::<S, WIDTH>`](copy_anchor).
#[inline(always)]
fn decode_packed_lanes4<S: Simd, const WIDTH: usize>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    quarters: [&mut WholeDictionaryQuarter<'_>; 4],
    group_ids: [&[u32; MINI_BLOCK_ROWS]; 4],
) {
    let [quarter0, quarter1, quarter2, quarter3] = quarters;
    let [ids0, ids1, ids2, ids3] = group_ids;
    let row_target0 = packed_row_target(quarter0.row_offsets_output, quarter0.row_index);
    let row_target1 = packed_row_target(quarter1.row_offsets_output, quarter1.row_index);
    let row_target2 = packed_row_target(quarter2.row_offsets_output, quarter2.row_index);
    let row_target3 = packed_row_target(quarter3.row_offsets_output, quarter3.row_index);
    for lane in 0..MINI_BLOCK_ROWS {
        // Quarter 0 starts the block, so its `base` is 0.
        row_target0[lane] = quarter0.write_offset;
        row_target1[lane] = quarter1.base + quarter1.write_offset;
        row_target2[lane] = quarter2.base + quarter2.write_offset;
        row_target3[lane] = quarter3.base + quarter3.write_offset;
        quarter0.write_offset = copy_anchor::<S, WIDTH>(
            simd,
            anchors,
            ids0[lane] as usize,
            quarter0.output,
            quarter0.write_offset,
        );
        quarter1.write_offset = copy_anchor::<S, WIDTH>(
            simd,
            anchors,
            ids1[lane] as usize,
            quarter1.output,
            quarter1.write_offset,
        );
        quarter2.write_offset = copy_anchor::<S, WIDTH>(
            simd,
            anchors,
            ids2[lane] as usize,
            quarter2.output,
            quarter2.write_offset,
        );
        quarter3.write_offset = copy_anchor::<S, WIDTH>(
            simd,
            anchors,
            ids3[lane] as usize,
            quarter3.output,
            quarter3.write_offset,
        );
    }
    quarter0.row_index += GROUP_ROWS;
    quarter1.row_index += GROUP_ROWS;
    quarter2.row_index += GROUP_ROWS;
    quarter3.row_index += GROUP_ROWS;
}

/// The 64 row-offset slots of a full group starting at `row_index`.
#[inline(always)]
fn packed_row_target(
    row_offsets_output: &mut [u32],
    row_index: u32,
) -> &mut [u32; MINI_BLOCK_ROWS] {
    row_offsets_output[row_index as usize..]
        .first_chunk_mut::<MINI_BLOCK_ROWS>()
        .expect("a packed whole-dictionary group always has MINI_BLOCK_ROWS rows")
}

/// Decode the `count` rows of group `group_index` into `quarter`.
#[inline(always)]
fn decode_whole_group<S: Simd>(
    simd: S,
    rows: WholeDictionaryRows<'_>,
    quarter: &mut WholeDictionaryQuarter<'_>,
    group_index: usize,
    count: usize,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) {
    let WholeDictionaryRows { anchors, ids, .. } = rows;
    match ids.group_kind(group_index) {
        GroupKind::Constant(constant_id) => {
            decode_whole_group_constant(anchors, quarter, constant_id as usize, count);
        }
        GroupKind::Sparse {
            base_id,
            exception_mask,
        } if anchors.byte_offsets[base_id as usize + 1]
            == anchors.byte_offsets[base_id as usize] =>
        {
            let exception_count = exception_mask.count_ones() as usize;
            ids.unpack_sparse_exceptions(group_index, exception_count, group_ids);
            decode_whole_group_sparse_empty(anchors, quarter, exception_mask, count, group_ids);
        }
        kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
            ids.unpack_group_ids(group_index, count, kind, group_ids);
            decode_whole_group_rows(simd, anchors, quarter, &group_ids[..count]);
        }
    }
    quarter.row_index += narrow::<u32, _>(count);
}

/// The `count` rows of `quarter`'s current group as offsets into `row_offsets_output`.
#[inline(always)]
fn group_offsets_target<'q>(
    quarter: &'q mut WholeDictionaryQuarter<'_>,
    count: usize,
) -> &'q mut [u32] {
    let row_index = quarter.row_index as usize;
    &mut quarter.row_offsets_output[row_index..row_index + count]
}

/// A constant group: every row is anchor `anchor_id`, copied by doubling `copy_within`.
#[inline(always)]
fn decode_whole_group_constant(
    anchors: &AnchorTable<Sorted>,
    quarter: &mut WholeDictionaryQuarter<'_>,
    anchor_id: usize,
    count: usize,
) {
    let len_u32 = anchors.byte_offsets[anchor_id + 1] - anchors.byte_offsets[anchor_id];
    let slice = anchors.slice(anchor_id);
    let len = slice.len();
    let mut abs_offset = quarter.base + quarter.write_offset;
    for slot in group_offsets_target(quarter, count) {
        *slot = abs_offset;
        abs_offset += len_u32;
    }
    if len > 0 && count > 0 {
        let write_offset = quarter.write_offset as usize;
        quarter.output[write_offset..write_offset + len].copy_from_slice(slice);
        let total = len * count;
        let mut filled = len;
        while filled < total {
            let step = filled.min(total - filled);
            quarter
                .output
                .copy_within(write_offset..write_offset + step, write_offset + filled);
            filled += step;
        }
        quarter.write_offset += narrow::<u32, _>(total);
    }
}

/// Fast path for empty/NULL-dominated sparse groups (empty base anchor): fill offsets directly and
/// copy only the non-empty exception anchors (`group_ids[..exception_mask.count_ones()]`).
#[inline(always)]
fn decode_whole_group_sparse_empty(
    anchors: &AnchorTable<Sorted>,
    quarter: &mut WholeDictionaryQuarter<'_>,
    exception_mask: u64,
    count: usize,
    group_ids: &[u32; MINI_BLOCK_ROWS],
) {
    let row_index = quarter.row_index as usize;
    let mut mask = exception_mask;
    let mut exception_index = 0usize;
    let mut previous_lane = 0usize;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        let current_offset = quarter.base + quarter.write_offset;
        quarter.row_offsets_output[row_index + previous_lane..=row_index + lane]
            .fill(current_offset);
        let index = group_ids[exception_index] as usize;
        quarter.write_offset =
            copy_anchor_exact(anchors, index, quarter.output, quarter.write_offset);
        previous_lane = lane + 1;
        exception_index += 1;
        mask &= mask - 1;
    }
    if previous_lane < count {
        let current_offset = quarter.base + quarter.write_offset;
        quarter.row_offsets_output[row_index + previous_lane..row_index + count]
            .fill(current_offset);
    }
}

/// A packed or general sparse group: copy each row's anchor, with the widest SIMD copy
/// `anchors.len_max` allows while the output has room for it.
#[inline(always)]
fn decode_whole_group_rows<S: Simd>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    quarter: &mut WholeDictionaryQuarter<'_>,
    group_ids: &[u32],
) {
    let output_len = quarter.output.len();
    match anchor_copy_width(anchors.len_max) {
        16 if output_len >= 16 => {
            decode_whole_group_copy_rows::<S, 16>(simd, anchors, quarter, group_ids, true);
        }
        32 if output_len >= 32 => {
            decode_whole_group_copy_rows::<S, 32>(simd, anchors, quarter, group_ids, true);
        }
        // The 64-byte kernel, with exact copies for an output too short for the width class or
        // anchors longer than 64 bytes.
        _ => {
            let use_fast = anchors.len_max <= 64 && output_len >= 64;
            decode_whole_group_copy_rows::<S, 64>(simd, anchors, quarter, group_ids, use_fast);
        }
    }
}

/// Copy each row's anchor with the `WIDTH`-byte SIMD copy while `use_fast` and the copy's
/// over-read stays inside the output (`write_offset <= output.len() - WIDTH`), and exactly after
/// that.
#[inline(always)]
fn decode_whole_group_copy_rows<S: Simd, const WIDTH: usize>(
    simd: S,
    anchors: &AnchorTable<Sorted>,
    quarter: &mut WholeDictionaryQuarter<'_>,
    group_ids: &[u32],
    use_fast: bool,
) {
    // With `use_fast` the output holds at least `WIDTH` bytes; otherwise the limit is unused.
    let safe_limit = if use_fast {
        quarter.output.len() - WIDTH
    } else {
        0
    };
    let row_index = quarter.row_index as usize;
    let offsets_target = &mut quarter.row_offsets_output[row_index..row_index + group_ids.len()];
    for (slot, &anchor_id) in offsets_target.iter_mut().zip(group_ids) {
        *slot = quarter.base + quarter.write_offset;
        let index = anchor_id as usize;
        quarter.write_offset = if use_fast && quarter.write_offset as usize <= safe_limit {
            copy_anchor::<S, WIDTH>(simd, anchors, index, quarter.output, quarter.write_offset)
        } else {
            copy_anchor_exact(anchors, index, quarter.output, quarter.write_offset)
        };
    }
}
