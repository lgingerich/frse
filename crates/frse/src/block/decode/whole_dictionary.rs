//! `WholeDictionary` 4-quarter SIMD decoder writing decoded bytes and `row_offsets` in a single pass.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use super::super::AnchorTable;
use super::split_quarters;
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::narrow;

const _: () = assert!(DECODE_BUFFER_PADDING >= 64);

/// [`MINI_BLOCK_ROWS`] as a row-cursor step.
const GROUP_ROWS: u32 = 64;
const _: () = assert!(GROUP_ROWS as usize == MINI_BLOCK_ROWS);

/// One disjoint group quarter used by the 4-quarter `WholeDictionary` decoder.
///
/// Positions are `u32`: they stay within the block's decoded bytes and rows, which the block
/// limits cap at `u32::MAX`, so the `u32` additions below cannot overflow.
struct WholeDictionaryQuarter<'a> {
    groups: Range<u32>,
    /// Block byte offset of `output[0]`.
    output_start: u32,
    output: &'a mut [u8],
    row_offsets_output: &'a mut [u32],
    /// Bytes written to `output` so far.
    write_pos: u32,
    /// Rows written to `row_offsets_output` so far.
    row_index: u32,
}

#[inline(always)]
fn copy_anchor_simd16<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: u32,
) -> u32 {
    let start = anchors.offsets[anchor_id];
    let len = anchors.offsets[anchor_id + 1] - start;
    let (start, pos) = (start as usize, write_pos as usize);
    u8x16::from_slice(simd, &anchors.data[start..start + 16]).store_slice(&mut dst[pos..pos + 16]);
    write_pos + len
}

#[inline(always)]
fn copy_anchor_simd32<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: u32,
) -> u32 {
    let start = anchors.offsets[anchor_id];
    let len = anchors.offsets[anchor_id + 1] - start;
    let (start, pos) = (start as usize, write_pos as usize);
    u8x32::from_slice(simd, &anchors.data[start..start + 32]).store_slice(&mut dst[pos..pos + 32]);
    write_pos + len
}

#[inline(always)]
fn copy_anchor_simd64<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: u32,
) -> u32 {
    let start = anchors.offsets[anchor_id];
    let len = anchors.offsets[anchor_id + 1] - start;
    let (start, pos, len_bytes) = (start as usize, write_pos as usize, len as usize);
    if len_bytes <= 64 {
        u8x32::from_slice(simd, &anchors.data[start..start + 32])
            .store_slice(&mut dst[pos..pos + 32]);
        if len_bytes > 32 {
            u8x32::from_slice(simd, &anchors.data[start + 32..start + 64])
                .store_slice(&mut dst[pos + 32..pos + 64]);
        }
    } else {
        dst[pos..pos + len_bytes].copy_from_slice(&anchors.data[start..start + len_bytes]);
    }
    write_pos + len
}

#[inline(always)]
fn copy_anchor_exact(
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: u32,
) -> u32 {
    let len = anchors.offsets[anchor_id + 1] - anchors.offsets[anchor_id];
    let slice = anchors.slice(anchor_id);
    let pos = write_pos as usize;
    dst[pos..pos + slice.len()].copy_from_slice(slice);
    write_pos + len
}

// Flat 4-quarter unrolled SIMD decode kernel specialized by `anchors.max_len` (16/32/64/exact).
// Returns the number of bytes written, which the caller checks against the block's total.
#[allow(clippy::too_many_lines)]
#[inline(always)]
pub(super) fn decode_whole_dictionary_simd<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    num_rows: usize,
    out: &mut [u8],
    row_offsets: &mut [u32],
) -> usize {
    let group_count = ids.group_count();
    let mut group_id_bufs = [[0u32; MINI_BLOCK_ROWS]; 4];

    if group_count >= 8 {
        let (group1, group2, group3) = (group_count / 4, group_count / 2, (group_count * 3) / 4);
        let (out_split1, out_split2, out_split3) = (
            group_out_offsets[group1],
            group_out_offsets[group2],
            group_out_offsets[group3],
        );
        let (buf0, buf1, buf2, buf3) = split_quarters(
            out,
            out_split1 as usize,
            out_split2 as usize,
            out_split3 as usize,
        );
        let (rows0, rows1, rows2, rows3) = split_quarters(
            row_offsets,
            group1 * MINI_BLOCK_ROWS,
            group2 * MINI_BLOCK_ROWS,
            group3 * MINI_BLOCK_ROWS,
        );
        // Group indices index `group_out_offsets` (one entry per group plus one), so they fit
        // a `u32`.
        let (group1_u32, group2_u32, group3_u32, group_count_u32): (u32, u32, u32, u32) = (
            narrow(group1),
            narrow(group2),
            narrow(group3),
            narrow(group_count),
        );
        let mut quarters = [
            WholeDictionaryQuarter {
                groups: 0..group1_u32,
                output_start: 0,
                output: buf0,
                row_offsets_output: rows0,
                write_pos: 0,
                row_index: 0,
            },
            WholeDictionaryQuarter {
                groups: group1_u32..group2_u32,
                output_start: out_split1,
                output: buf1,
                row_offsets_output: rows1,
                write_pos: 0,
                row_index: 0,
            },
            WholeDictionaryQuarter {
                groups: group2_u32..group3_u32,
                output_start: out_split2,
                output: buf2,
                row_offsets_output: rows2,
                write_pos: 0,
                row_index: 0,
            },
            WholeDictionaryQuarter {
                groups: group3_u32..group_count_u32,
                output_start: out_split3,
                output: buf3,
                row_offsets_output: rows3,
                write_pos: 0,
                row_index: 0,
            },
        ];
        let [quarter0, quarter1, quarter2, quarter3] = &mut quarters;
        let [ids0, ids1, ids2, ids3] = &mut group_id_bufs;

        while quarter0.groups.start < quarter0.groups.end
            && quarter1.groups.start < quarter1.groups.end
            && quarter2.groups.start < quarter2.groups.end
            && quarter3.groups.start + 1 < quarter3.groups.end
        {
            let (grp0, grp1, grp2, grp3) = (
                quarter0.groups.start as usize,
                quarter1.groups.start as usize,
                quarter2.groups.start as usize,
                quarter3.groups.start as usize,
            );
            if matches!(
                (
                    ids.group_kind(grp0),
                    ids.group_kind(grp1),
                    ids.group_kind(grp2),
                    ids.group_kind(grp3),
                ),
                (
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed
                )
            ) {
                ids.unpack_group(grp0, MINI_BLOCK_ROWS, ids0);
                ids.unpack_group(grp1, MINI_BLOCK_ROWS, ids1);
                ids.unpack_group(grp2, MINI_BLOCK_ROWS, ids2);
                ids.unpack_group(grp3, MINI_BLOCK_ROWS, ids3);

                let end0 = (group_out_offsets[grp0 + 1] - quarter0.output_start) as usize;
                let end1 = (group_out_offsets[grp1 + 1] - quarter1.output_start) as usize;
                let end2 = (group_out_offsets[grp2 + 1] - quarter2.output_start) as usize;
                let end3 = (group_out_offsets[grp3 + 1] - quarter3.output_start) as usize;

                let (Some(row_dst0), Some(row_dst1), Some(row_dst2), Some(row_dst3)) = (
                    quarter0.row_offsets_output[quarter0.row_index as usize..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                    quarter1.row_offsets_output[quarter1.row_index as usize..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                    quarter2.row_offsets_output[quarter2.row_index as usize..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                    quarter3.row_offsets_output[quarter3.row_index as usize..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                ) else {
                    unreachable!("packed whole-dictionary group always has MINI_BLOCK_ROWS rows");
                };

                // Hoist the per-group padding check and specialize by `anchors.max_len` so the
                // 64-row inner loop executes with zero length or fallback branches.
                if anchors.max_len <= 16
                    && end0 + 16 <= quarter0.output.len()
                    && end1 + 16 <= quarter1.output.len()
                    && end2 + 16 <= quarter2.output.len()
                    && end3 + 16 <= quarter3.output.len()
                {
                    for lane in 0..MINI_BLOCK_ROWS {
                        row_dst0[lane] = quarter0.write_pos;
                        row_dst1[lane] = quarter1.output_start + quarter1.write_pos;
                        row_dst2[lane] = quarter2.output_start + quarter2.write_pos;
                        row_dst3[lane] = quarter3.output_start + quarter3.write_pos;
                        quarter0.write_pos = copy_anchor_simd16(
                            simd,
                            anchors,
                            ids0[lane] as usize,
                            quarter0.output,
                            quarter0.write_pos,
                        );
                        quarter1.write_pos = copy_anchor_simd16(
                            simd,
                            anchors,
                            ids1[lane] as usize,
                            quarter1.output,
                            quarter1.write_pos,
                        );
                        quarter2.write_pos = copy_anchor_simd16(
                            simd,
                            anchors,
                            ids2[lane] as usize,
                            quarter2.output,
                            quarter2.write_pos,
                        );
                        quarter3.write_pos = copy_anchor_simd16(
                            simd,
                            anchors,
                            ids3[lane] as usize,
                            quarter3.output,
                            quarter3.write_pos,
                        );
                    }
                } else if anchors.max_len <= 32
                    && end0 + 32 <= quarter0.output.len()
                    && end1 + 32 <= quarter1.output.len()
                    && end2 + 32 <= quarter2.output.len()
                    && end3 + 32 <= quarter3.output.len()
                {
                    for lane in 0..MINI_BLOCK_ROWS {
                        row_dst0[lane] = quarter0.write_pos;
                        row_dst1[lane] = quarter1.output_start + quarter1.write_pos;
                        row_dst2[lane] = quarter2.output_start + quarter2.write_pos;
                        row_dst3[lane] = quarter3.output_start + quarter3.write_pos;
                        quarter0.write_pos = copy_anchor_simd32(
                            simd,
                            anchors,
                            ids0[lane] as usize,
                            quarter0.output,
                            quarter0.write_pos,
                        );
                        quarter1.write_pos = copy_anchor_simd32(
                            simd,
                            anchors,
                            ids1[lane] as usize,
                            quarter1.output,
                            quarter1.write_pos,
                        );
                        quarter2.write_pos = copy_anchor_simd32(
                            simd,
                            anchors,
                            ids2[lane] as usize,
                            quarter2.output,
                            quarter2.write_pos,
                        );
                        quarter3.write_pos = copy_anchor_simd32(
                            simd,
                            anchors,
                            ids3[lane] as usize,
                            quarter3.output,
                            quarter3.write_pos,
                        );
                    }
                } else if end0 + 64 <= quarter0.output.len()
                    && end1 + 64 <= quarter1.output.len()
                    && end2 + 64 <= quarter2.output.len()
                    && end3 + 64 <= quarter3.output.len()
                {
                    for lane in 0..MINI_BLOCK_ROWS {
                        row_dst0[lane] = quarter0.write_pos;
                        row_dst1[lane] = quarter1.output_start + quarter1.write_pos;
                        row_dst2[lane] = quarter2.output_start + quarter2.write_pos;
                        row_dst3[lane] = quarter3.output_start + quarter3.write_pos;
                        quarter0.write_pos = copy_anchor_simd64(
                            simd,
                            anchors,
                            ids0[lane] as usize,
                            quarter0.output,
                            quarter0.write_pos,
                        );
                        quarter1.write_pos = copy_anchor_simd64(
                            simd,
                            anchors,
                            ids1[lane] as usize,
                            quarter1.output,
                            quarter1.write_pos,
                        );
                        quarter2.write_pos = copy_anchor_simd64(
                            simd,
                            anchors,
                            ids2[lane] as usize,
                            quarter2.output,
                            quarter2.write_pos,
                        );
                        quarter3.write_pos = copy_anchor_simd64(
                            simd,
                            anchors,
                            ids3[lane] as usize,
                            quarter3.output,
                            quarter3.write_pos,
                        );
                    }
                } else {
                    for lane in 0..MINI_BLOCK_ROWS {
                        row_dst0[lane] = quarter0.write_pos;
                        row_dst1[lane] = quarter1.output_start + quarter1.write_pos;
                        row_dst2[lane] = quarter2.output_start + quarter2.write_pos;
                        row_dst3[lane] = quarter3.output_start + quarter3.write_pos;
                        quarter0.write_pos = copy_anchor_exact(
                            anchors,
                            ids0[lane] as usize,
                            quarter0.output,
                            quarter0.write_pos,
                        );
                        quarter1.write_pos = copy_anchor_exact(
                            anchors,
                            ids1[lane] as usize,
                            quarter1.output,
                            quarter1.write_pos,
                        );
                        quarter2.write_pos = copy_anchor_exact(
                            anchors,
                            ids2[lane] as usize,
                            quarter2.output,
                            quarter2.write_pos,
                        );
                        quarter3.write_pos = copy_anchor_exact(
                            anchors,
                            ids3[lane] as usize,
                            quarter3.output,
                            quarter3.write_pos,
                        );
                    }
                }
                quarter0.row_index += GROUP_ROWS;
                quarter1.row_index += GROUP_ROWS;
                quarter2.row_index += GROUP_ROWS;
                quarter3.row_index += GROUP_ROWS;
            } else {
                decode_whole_group(simd, anchors, ids, quarter0, grp0, MINI_BLOCK_ROWS, ids0);
                decode_whole_group(simd, anchors, ids, quarter1, grp1, MINI_BLOCK_ROWS, ids1);
                decode_whole_group(simd, anchors, ids, quarter2, grp2, MINI_BLOCK_ROWS, ids2);
                decode_whole_group(simd, anchors, ids, quarter3, grp3, MINI_BLOCK_ROWS, ids3);
            }
            quarter0.groups.start += 1;
            quarter1.groups.start += 1;
            quarter2.groups.start += 1;
            quarter3.groups.start += 1;
        }
        for (quarter, id_buf) in quarters.iter_mut().zip(&mut group_id_bufs) {
            for group_idx in quarter.groups.start as usize..quarter.groups.end as usize {
                let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                decode_whole_group(simd, anchors, ids, quarter, group_idx, count, id_buf);
            }
        }
        // Each quarter must end exactly where the next one's split starts.
        for pair in quarters.windows(2) {
            assert_eq!(
                pair[0].output_start + pair[0].write_pos,
                pair[1].output_start,
                "a quarter's groups decode to group_out_offsets at its split"
            );
        }
        return (quarters[3].output_start + quarters[3].write_pos) as usize;
    }

    let mut quarter = WholeDictionaryQuarter {
        groups: 0..narrow(group_count),
        output_start: 0,
        output: out,
        row_offsets_output: row_offsets,
        write_pos: 0,
        row_index: 0,
    };
    for group_idx in 0..group_count {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        decode_whole_group(
            simd,
            anchors,
            ids,
            &mut quarter,
            group_idx,
            count,
            &mut group_id_bufs[0],
        );
    }
    quarter.write_pos as usize
}

#[inline(always)]
fn decode_whole_group<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    quarter: &mut WholeDictionaryQuarter<'_>,
    group_idx: usize,
    count: usize,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) {
    let row_index = quarter.row_index as usize;
    let offsets_dst = &mut quarter.row_offsets_output[row_index..row_index + count];
    match ids.group_kind(group_idx) {
        GroupKind::Constant(const_id) => {
            let anchor_id = const_id as usize;
            let len_u32 = anchors.offsets[anchor_id + 1] - anchors.offsets[anchor_id];
            let slice = anchors.slice(anchor_id);
            let len = slice.len();
            let mut abs_offset = quarter.output_start + quarter.write_pos;
            for slot in offsets_dst.iter_mut() {
                *slot = abs_offset;
                abs_offset += len_u32;
            }
            if len > 0 && count > 0 {
                let write_pos = quarter.write_pos as usize;
                quarter.output[write_pos..write_pos + len].copy_from_slice(slice);
                let total = len * count;
                let mut filled = len;
                while filled < total {
                    let step = filled.min(total - filled);
                    quarter
                        .output
                        .copy_within(write_pos..write_pos + step, write_pos + filled);
                    filled += step;
                }
                quarter.write_pos += narrow::<u32, _>(total);
            }
        }
        GroupKind::Sparse {
            base_id,
            exception_mask,
        } if anchors.offsets[base_id as usize + 1] == anchors.offsets[base_id as usize] => {
            // Fast path for empty/NULL-dominated sparse groups: fill offsets directly and copy
            // only the `k` non-empty exception anchors.
            let exc_count = exception_mask.count_ones() as usize;
            ids.unpack_sparse_exceptions(group_idx, exc_count, group_ids);
            let mut mask = exception_mask;
            let mut exc_idx = 0usize;
            let mut prev_lane = 0usize;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                let cur_offset = quarter.output_start + quarter.write_pos;
                offsets_dst[prev_lane..=lane].fill(cur_offset);
                let idx = group_ids[exc_idx] as usize;
                quarter.write_pos =
                    copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos);
                prev_lane = lane + 1;
                exc_idx += 1;
                mask &= mask - 1;
            }
            if prev_lane < count {
                let cur_offset = quarter.output_start + quarter.write_pos;
                offsets_dst[prev_lane..count].fill(cur_offset);
            }
        }
        kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
            ids.unpack_group_ids(group_idx, count, kind, group_ids);
            if anchors.max_len <= 16 && quarter.output.len() >= 16 {
                let safe_limit = quarter.output.len() - 16;
                for (slot, &anchor_id) in offsets_dst.iter_mut().zip(group_ids.iter()).take(count) {
                    *slot = quarter.output_start + quarter.write_pos;
                    let idx = anchor_id as usize;
                    quarter.write_pos = if quarter.write_pos as usize <= safe_limit {
                        copy_anchor_simd16(simd, anchors, idx, quarter.output, quarter.write_pos)
                    } else {
                        copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos)
                    };
                }
            } else if anchors.max_len <= 32 && quarter.output.len() >= 32 {
                let safe_limit = quarter.output.len() - 32;
                for (slot, &anchor_id) in offsets_dst.iter_mut().zip(group_ids.iter()).take(count) {
                    *slot = quarter.output_start + quarter.write_pos;
                    let idx = anchor_id as usize;
                    quarter.write_pos = if quarter.write_pos as usize <= safe_limit {
                        copy_anchor_simd32(simd, anchors, idx, quarter.output, quarter.write_pos)
                    } else {
                        copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos)
                    };
                }
            } else {
                // Below 64 output bytes `use_fast` is false, so the saturated 0 is never consulted.
                let safe_limit = quarter.output.len().saturating_sub(64);
                let use_fast = anchors.max_len <= 64 && quarter.output.len() >= 64;
                for (slot, &anchor_id) in offsets_dst.iter_mut().zip(group_ids.iter()).take(count) {
                    *slot = quarter.output_start + quarter.write_pos;
                    let idx = anchor_id as usize;
                    quarter.write_pos = if use_fast && quarter.write_pos as usize <= safe_limit {
                        copy_anchor_simd64(simd, anchors, idx, quarter.output, quarter.write_pos)
                    } else {
                        copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos)
                    };
                }
            }
        }
    }
    quarter.row_index += narrow::<u32, _>(count);
}
