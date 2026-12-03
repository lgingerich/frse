//! `WholeDict` 4-quarter SIMD decoder writing decoded bytes and `row_offsets` in a single pass.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use super::super::AnchorTable;
use super::split_quarters;
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};

/// One disjoint group quarter used by the 4-quarter `WholeDict` decoder.
struct WholeQuarter<'a> {
    groups: Range<usize>,
    base: usize,
    buf: &'a mut [u8],
    r_dst: &'a mut [u32],
    pos: usize,
    ri: usize,
}

#[inline(always)]
fn copy_anchor_simd16<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    id: usize,
    dst: &mut [u8],
    pos: usize,
) -> usize {
    let s = anchors.offsets[id] as usize;
    let len = anchors.offsets[id + 1] as usize - s;
    u8x16::from_slice(simd, &anchors.data[s..s + 16]).store_slice(&mut dst[pos..pos + 16]);
    pos + len
}

#[inline(always)]
fn copy_anchor_simd32<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    id: usize,
    dst: &mut [u8],
    pos: usize,
) -> usize {
    let s = anchors.offsets[id] as usize;
    let len = anchors.offsets[id + 1] as usize - s;
    u8x32::from_slice(simd, &anchors.data[s..s + 32]).store_slice(&mut dst[pos..pos + 32]);
    pos + len
}

#[inline(always)]
fn copy_anchor_simd64<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    id: usize,
    dst: &mut [u8],
    pos: usize,
) -> usize {
    let s = anchors.offsets[id] as usize;
    let len = anchors.offsets[id + 1] as usize - s;
    if len <= 64 {
        u8x32::from_slice(simd, &anchors.data[s..s + 32]).store_slice(&mut dst[pos..pos + 32]);
        if len > 32 {
            u8x32::from_slice(simd, &anchors.data[s + 32..s + 64])
                .store_slice(&mut dst[pos + 32..pos + 64]);
        }
    } else {
        dst[pos..pos + len].copy_from_slice(&anchors.data[s..s + len]);
    }
    pos + len
}

#[inline(always)]
fn copy_anchor_exact(anchors: &AnchorTable, id: usize, dst: &mut [u8], pos: usize) -> usize {
    let slice = anchors.slice(id);
    dst[pos..pos + slice.len()].copy_from_slice(slice);
    pos + slice.len()
}

// Flat 4-quarter unrolled SIMD decode kernel specialized by `anchors.max_len` (16/32/64/exact).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(always)]
pub(super) fn decode_whole_dict_simd<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    num_rows: usize,
    out: &mut [u8],
    row_offsets: &mut [u32],
) {
    let n_groups = ids.group_count();
    let mut grp_bufs = [[0u32; 64]; 4];

    if n_groups >= 8 {
        let (g1, g2, g3) = (n_groups / 4, n_groups / 2, (n_groups * 3) / 4);
        let (o1, o2, o3) = (
            group_out_offsets[g1] as usize,
            group_out_offsets[g2] as usize,
            group_out_offsets[g3] as usize,
        );
        let (b0, b1, b2, b3) = split_quarters(out, o1, o2, o3);
        let (r0, r1, r2, r3) = split_quarters(row_offsets, g1 * 64, g2 * 64, g3 * 64);
        let mut qs = [
            WholeQuarter {
                groups: 0..g1,
                base: 0,
                buf: b0,
                r_dst: r0,
                pos: 0,
                ri: 0,
            },
            WholeQuarter {
                groups: g1..g2,
                base: o1,
                buf: b1,
                r_dst: r1,
                pos: 0,
                ri: 0,
            },
            WholeQuarter {
                groups: g2..g3,
                base: o2,
                buf: b2,
                r_dst: r2,
                pos: 0,
                ri: 0,
            },
            WholeQuarter {
                groups: g3..n_groups,
                base: o3,
                buf: b3,
                r_dst: r3,
                pos: 0,
                ri: 0,
            },
        ];
        let [q0, q1, q2, q3] = &mut qs;
        let [ids0, ids1, ids2, ids3] = &mut grp_bufs;

        while q0.groups.start < q0.groups.end
            && q1.groups.start < q1.groups.end
            && q2.groups.start < q2.groups.end
            && q3.groups.start + 1 < q3.groups.end
        {
            let (cg0, cg1, cg2, cg3) = (
                q0.groups.start,
                q1.groups.start,
                q2.groups.start,
                q3.groups.start,
            );
            if matches!(
                (
                    ids.group_kind(cg0),
                    ids.group_kind(cg1),
                    ids.group_kind(cg2),
                    ids.group_kind(cg3),
                ),
                (
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed
                )
            ) {
                ids.unpack_group(cg0, 64, ids0);
                ids.unpack_group(cg1, 64, ids1);
                ids.unpack_group(cg2, 64, ids2);
                ids.unpack_group(cg3, 64, ids3);

                let end0 = group_out_offsets[cg0 + 1] as usize - q0.base;
                let end1 = group_out_offsets[cg1 + 1] as usize - q1.base;
                let end2 = group_out_offsets[cg2 + 1] as usize - q2.base;
                let end3 = group_out_offsets[cg3 + 1] as usize - q3.base;

                let (Some(rd0), Some(rd1), Some(rd2), Some(rd3)) = (
                    q0.r_dst[q0.ri..].first_chunk_mut::<64>(),
                    q1.r_dst[q1.ri..].first_chunk_mut::<64>(),
                    q2.r_dst[q2.ri..].first_chunk_mut::<64>(),
                    q3.r_dst[q3.ri..].first_chunk_mut::<64>(),
                ) else {
                    unreachable!("packed whole-dict group always has 64 rows");
                };

                // Hoist the per-group padding check and specialize by `anchors.max_len` so the
                // 64-row inner loop executes with zero length or fallback branches.
                if anchors.max_len <= 16
                    && end0 + 16 <= q0.buf.len()
                    && end1 + 16 <= q1.buf.len()
                    && end2 + 16 <= q2.buf.len()
                    && end3 + 16 <= q3.buf.len()
                {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos =
                            copy_anchor_simd16(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd16(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd16(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd16(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                } else if anchors.max_len <= 32
                    && end0 + 32 <= q0.buf.len()
                    && end1 + 32 <= q1.buf.len()
                    && end2 + 32 <= q2.buf.len()
                    && end3 + 32 <= q3.buf.len()
                {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos =
                            copy_anchor_simd32(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd32(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd32(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd32(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                } else if end0 + 64 <= q0.buf.len()
                    && end1 + 64 <= q1.buf.len()
                    && end2 + 64 <= q2.buf.len()
                    && end3 + 64 <= q3.buf.len()
                {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos =
                            copy_anchor_simd64(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd64(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd64(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd64(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                } else {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos = copy_anchor_exact(anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos = copy_anchor_exact(anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos = copy_anchor_exact(anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos = copy_anchor_exact(anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                }
                q0.ri += 64;
                q1.ri += 64;
                q2.ri += 64;
                q3.ri += 64;
            } else {
                decode_whole_group(simd, anchors, ids, q0, cg0, 64, ids0);
                decode_whole_group(simd, anchors, ids, q1, cg1, 64, ids1);
                decode_whole_group(simd, anchors, ids, q2, cg2, 64, ids2);
                decode_whole_group(simd, anchors, ids, q3, cg3, 64, ids3);
            }
            q0.groups.start += 1;
            q1.groups.start += 1;
            q2.groups.start += 1;
            q3.groups.start += 1;
        }
        for (q, id_buf) in qs.iter_mut().zip(&mut grp_bufs) {
            for g in q.groups.clone() {
                let count = (num_rows - g * 64).min(64);
                decode_whole_group(simd, anchors, ids, q, g, count, id_buf);
            }
        }
        return;
    }

    let mut q = WholeQuarter {
        groups: 0..n_groups,
        base: 0,
        buf: out,
        r_dst: row_offsets,
        pos: 0,
        ri: 0,
    };
    for g in 0..n_groups {
        let count = (num_rows - g * 64).min(64);
        decode_whole_group(simd, anchors, ids, &mut q, g, count, &mut grp_bufs[0]);
    }
}

#[inline(always)]
fn decode_whole_group<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    q: &mut WholeQuarter<'_>,
    g: usize,
    count: usize,
    grp_ids: &mut [u32; 64],
) {
    let r_dst = &mut q.r_dst[q.ri..q.ri + count];
    match ids.group_kind(g) {
        GroupKind::Constant(c) => {
            let slice = anchors.slice(c as usize);
            let len = slice.len();
            let mut abs = (q.base + q.pos) as u32;
            for slot in r_dst.iter_mut() {
                *slot = abs;
                abs += len as u32;
            }
            if len > 0 && count > 0 {
                q.buf[q.pos..q.pos + len].copy_from_slice(slice);
                let total = len * count;
                let mut filled = len;
                while filled < total {
                    let step = filled.min(total - filled);
                    q.buf.copy_within(q.pos..q.pos + step, q.pos + filled);
                    filled += step;
                }
                q.pos += total;
            }
        }
        GroupKind::Packed => {
            ids.unpack_group(g, count, grp_ids);
            if anchors.max_len <= 16 && q.buf.len() >= 16 {
                let lim = q.buf.len() - 16;
                for (slot, &id) in r_dst.iter_mut().zip(grp_ids.iter()).take(count) {
                    *slot = (q.base + q.pos) as u32;
                    let idx = id as usize;
                    q.pos = if q.pos <= lim {
                        copy_anchor_simd16(simd, anchors, idx, q.buf, q.pos)
                    } else {
                        copy_anchor_exact(anchors, idx, q.buf, q.pos)
                    };
                }
            } else if anchors.max_len <= 32 && q.buf.len() >= 32 {
                let lim = q.buf.len() - 32;
                for (slot, &id) in r_dst.iter_mut().zip(grp_ids.iter()).take(count) {
                    *slot = (q.base + q.pos) as u32;
                    let idx = id as usize;
                    q.pos = if q.pos <= lim {
                        copy_anchor_simd32(simd, anchors, idx, q.buf, q.pos)
                    } else {
                        copy_anchor_exact(anchors, idx, q.buf, q.pos)
                    };
                }
            } else {
                let lim = q.buf.len().saturating_sub(64);
                let fast = anchors.max_len <= 64 && q.buf.len() >= 64;
                for (slot, &id) in r_dst.iter_mut().zip(grp_ids.iter()).take(count) {
                    *slot = (q.base + q.pos) as u32;
                    let idx = id as usize;
                    q.pos = if fast && q.pos <= lim {
                        copy_anchor_simd64(simd, anchors, idx, q.buf, q.pos)
                    } else {
                        copy_anchor_exact(anchors, idx, q.buf, q.pos)
                    };
                }
            }
        }
    }
    q.ri += count;
}
