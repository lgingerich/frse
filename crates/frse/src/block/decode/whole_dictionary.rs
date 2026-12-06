//! `WholeDictionary` 4-quarter SIMD decoder writing decoded bytes and `row_offsets` in a single pass.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use super::super::AnchorTable;
use super::split_quarters;
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::config::DECODE_BUFFER_PADDING;

const _: () = assert!(DECODE_BUFFER_PADDING >= 64);

/// One disjoint group quarter used by the 4-quarter `WholeDictionary` decoder.
struct WholeDictionaryQuarter<'a> {
    groups: Range<usize>,
    base: usize,
    output: &'a mut [u8],
    row_offsets_output: &'a mut [u32],
    write_pos: usize,
    row_index: usize,
}

#[inline(always)]
fn copy_anchor_simd16<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: usize,
) -> usize {
    let start = anchors.offsets[anchor_id] as usize;
    let len = anchors.offsets[anchor_id + 1] as usize - start;
    u8x16::from_slice(simd, &anchors.data[start..start + 16])
        .store_slice(&mut dst[write_pos..write_pos + 16]);
    write_pos + len
}

#[inline(always)]
fn copy_anchor_simd32<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: usize,
) -> usize {
    let start = anchors.offsets[anchor_id] as usize;
    let len = anchors.offsets[anchor_id + 1] as usize - start;
    u8x32::from_slice(simd, &anchors.data[start..start + 32])
        .store_slice(&mut dst[write_pos..write_pos + 32]);
    write_pos + len
}

#[inline(always)]
fn copy_anchor_simd64<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: usize,
) -> usize {
    let start = anchors.offsets[anchor_id] as usize;
    let len = anchors.offsets[anchor_id + 1] as usize - start;
    if len <= 64 {
        u8x32::from_slice(simd, &anchors.data[start..start + 32])
            .store_slice(&mut dst[write_pos..write_pos + 32]);
        if len > 32 {
            u8x32::from_slice(simd, &anchors.data[start + 32..start + 64])
                .store_slice(&mut dst[write_pos + 32..write_pos + 64]);
        }
    } else {
        dst[write_pos..write_pos + len].copy_from_slice(&anchors.data[start..start + len]);
    }
    write_pos + len
}

#[inline(always)]
fn copy_anchor_exact(
    anchors: &AnchorTable,
    anchor_id: usize,
    dst: &mut [u8],
    write_pos: usize,
) -> usize {
    let slice = anchors.slice(anchor_id);
    dst[write_pos..write_pos + slice.len()].copy_from_slice(slice);
    write_pos + slice.len()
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
            group_out_offsets[group1] as usize,
            group_out_offsets[group2] as usize,
            group_out_offsets[group3] as usize,
        );
        let (buf0, buf1, buf2, buf3) = split_quarters(out, out_split1, out_split2, out_split3);
        let (rows0, rows1, rows2, rows3) = split_quarters(
            row_offsets,
            group1 * MINI_BLOCK_ROWS,
            group2 * MINI_BLOCK_ROWS,
            group3 * MINI_BLOCK_ROWS,
        );
        let mut quarters = [
            WholeDictionaryQuarter {
                groups: 0..group1,
                base: 0,
                output: buf0,
                row_offsets_output: rows0,
                write_pos: 0,
                row_index: 0,
            },
            WholeDictionaryQuarter {
                groups: group1..group2,
                base: out_split1,
                output: buf1,
                row_offsets_output: rows1,
                write_pos: 0,
                row_index: 0,
            },
            WholeDictionaryQuarter {
                groups: group2..group3,
                base: out_split2,
                output: buf2,
                row_offsets_output: rows2,
                write_pos: 0,
                row_index: 0,
            },
            WholeDictionaryQuarter {
                groups: group3..group_count,
                base: out_split3,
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
                quarter0.groups.start,
                quarter1.groups.start,
                quarter2.groups.start,
                quarter3.groups.start,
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

                let end0 = group_out_offsets[grp0 + 1] as usize - quarter0.base;
                let end1 = group_out_offsets[grp1 + 1] as usize - quarter1.base;
                let end2 = group_out_offsets[grp2 + 1] as usize - quarter2.base;
                let end3 = group_out_offsets[grp3 + 1] as usize - quarter3.base;

                let (Some(row_dst0), Some(row_dst1), Some(row_dst2), Some(row_dst3)) = (
                    quarter0.row_offsets_output[quarter0.row_index..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                    quarter1.row_offsets_output[quarter1.row_index..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                    quarter2.row_offsets_output[quarter2.row_index..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                    quarter3.row_offsets_output[quarter3.row_index..]
                        .first_chunk_mut::<MINI_BLOCK_ROWS>(),
                ) else {
                    unreachable!("packed whole-dict group always has MINI_BLOCK_ROWS rows");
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
                        row_dst0[lane] = quarter0.write_pos as u32;
                        row_dst1[lane] = (quarter1.base + quarter1.write_pos) as u32;
                        row_dst2[lane] = (quarter2.base + quarter2.write_pos) as u32;
                        row_dst3[lane] = (quarter3.base + quarter3.write_pos) as u32;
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
                        row_dst0[lane] = quarter0.write_pos as u32;
                        row_dst1[lane] = (quarter1.base + quarter1.write_pos) as u32;
                        row_dst2[lane] = (quarter2.base + quarter2.write_pos) as u32;
                        row_dst3[lane] = (quarter3.base + quarter3.write_pos) as u32;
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
                        row_dst0[lane] = quarter0.write_pos as u32;
                        row_dst1[lane] = (quarter1.base + quarter1.write_pos) as u32;
                        row_dst2[lane] = (quarter2.base + quarter2.write_pos) as u32;
                        row_dst3[lane] = (quarter3.base + quarter3.write_pos) as u32;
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
                        row_dst0[lane] = quarter0.write_pos as u32;
                        row_dst1[lane] = (quarter1.base + quarter1.write_pos) as u32;
                        row_dst2[lane] = (quarter2.base + quarter2.write_pos) as u32;
                        row_dst3[lane] = (quarter3.base + quarter3.write_pos) as u32;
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
                quarter0.row_index += MINI_BLOCK_ROWS;
                quarter1.row_index += MINI_BLOCK_ROWS;
                quarter2.row_index += MINI_BLOCK_ROWS;
                quarter3.row_index += MINI_BLOCK_ROWS;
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
            for group_idx in quarter.groups.clone() {
                let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                decode_whole_group(simd, anchors, ids, quarter, group_idx, count, id_buf);
            }
        }
        // Each quarter must end exactly where the next one's split starts.
        for pair in quarters.windows(2) {
            assert_eq!(
                pair[0].base + pair[0].write_pos,
                pair[1].base,
                "a quarter's groups decode to group_out_offsets at its split"
            );
        }
        return quarters[3].base + quarters[3].write_pos;
    }

    let mut quarter = WholeDictionaryQuarter {
        groups: 0..group_count,
        base: 0,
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
    quarter.write_pos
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
    let offsets_dst = &mut quarter.row_offsets_output[quarter.row_index..quarter.row_index + count];
    match ids.group_kind(group_idx) {
        GroupKind::Constant(const_id) => {
            let slice = anchors.slice(const_id as usize);
            let len = slice.len();
            let mut abs_offset = (quarter.base + quarter.write_pos) as u32;
            for slot in offsets_dst.iter_mut() {
                *slot = abs_offset;
                abs_offset += len as u32;
            }
            if len > 0 && count > 0 {
                quarter.output[quarter.write_pos..quarter.write_pos + len].copy_from_slice(slice);
                let total = len * count;
                let mut filled = len;
                while filled < total {
                    let step = filled.min(total - filled);
                    quarter.output.copy_within(
                        quarter.write_pos..quarter.write_pos + step,
                        quarter.write_pos + filled,
                    );
                    filled += step;
                }
                quarter.write_pos += total;
            }
        }
        GroupKind::Sparse { base_id, exc_mask }
            if anchors.offsets[base_id as usize + 1] == anchors.offsets[base_id as usize] =>
        {
            // Fast path for empty/NULL-dominated sparse groups: fill offsets directly and copy
            // only the `k` non-empty exception anchors.
            let exc_count = exc_mask.count_ones() as usize;
            ids.unpack_sparse_exceptions(group_idx, exc_count, group_ids);
            let mut mask = exc_mask;
            let mut exc_idx = 0usize;
            let mut prev_lane = 0usize;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                let cur_offset = (quarter.base + quarter.write_pos) as u32;
                offsets_dst[prev_lane..=lane].fill(cur_offset);
                let idx = group_ids[exc_idx] as usize;
                quarter.write_pos =
                    copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos);
                prev_lane = lane + 1;
                exc_idx += 1;
                mask &= mask - 1;
            }
            if prev_lane < count {
                let cur_offset = (quarter.base + quarter.write_pos) as u32;
                offsets_dst[prev_lane..count].fill(cur_offset);
            }
        }
        kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
            ids.unpack_group_ids(group_idx, count, kind, group_ids);
            if anchors.max_len <= 16 && quarter.output.len() >= 16 {
                let safe_limit = quarter.output.len() - 16;
                for (slot, &anchor_id) in offsets_dst.iter_mut().zip(group_ids.iter()).take(count) {
                    *slot = (quarter.base + quarter.write_pos) as u32;
                    let idx = anchor_id as usize;
                    quarter.write_pos = if quarter.write_pos <= safe_limit {
                        copy_anchor_simd16(simd, anchors, idx, quarter.output, quarter.write_pos)
                    } else {
                        copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos)
                    };
                }
            } else if anchors.max_len <= 32 && quarter.output.len() >= 32 {
                let safe_limit = quarter.output.len() - 32;
                for (slot, &anchor_id) in offsets_dst.iter_mut().zip(group_ids.iter()).take(count) {
                    *slot = (quarter.base + quarter.write_pos) as u32;
                    let idx = anchor_id as usize;
                    quarter.write_pos = if quarter.write_pos <= safe_limit {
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
                    *slot = (quarter.base + quarter.write_pos) as u32;
                    let idx = anchor_id as usize;
                    quarter.write_pos = if use_fast && quarter.write_pos <= safe_limit {
                        copy_anchor_simd64(simd, anchors, idx, quarter.output, quarter.write_pos)
                    } else {
                        copy_anchor_exact(anchors, idx, quarter.output, quarter.write_pos)
                    };
                }
            }
        }
    }
    quarter.row_index += count;
}
