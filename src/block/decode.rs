//! Sequential 4-quarter ILP `fearless_simd` decoding and strict `O(1)` (`<= 1` hop) random access.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, ResidualData};
use crate::mini_block::{GroupKind, MiniBlockIds};
use crate::radix::{
    NibbleSimdRegs, Radix64SimdRegs, RadixExceptions, SkeletonSimdRegs, decode_nibble16_simd,
    decode_radix64_simd,
};
use crate::sym::{SymDict, SymWidth, read_u12_token};

/// One disjoint output quarter used by 4-quarter ILP decoders.
struct Quarter<'a> {
    range: Range<usize>,
    base: usize,
    buf: &'a mut [u8],
}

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
fn split_quarters<T>(
    slice: &mut [T],
    o1: usize,
    o2: usize,
    o3: usize,
) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    let (left, right) = slice.split_at_mut(o2);
    let (q0, q1) = left.split_at_mut(o1);
    let (q2, q3) = right.split_at_mut(o3 - o2);
    (q0, q1, q2, q3)
}

#[inline(always)]
fn make_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    num_rows: usize,
    k1: usize,
    k2: usize,
    k3: usize,
) -> [Quarter<'a>; 4] {
    let (o1, o2, o3) = (
        row_out_offsets[k1] as usize,
        row_out_offsets[k2] as usize,
        row_out_offsets[k3] as usize,
    );
    let (q0, q1, q2, q3) = split_quarters(out, o1, o2, o3);
    [
        Quarter {
            range: 0..k1,
            base: 0,
            buf: q0,
        },
        Quarter {
            range: k1..k2,
            base: o1,
            buf: q1,
        },
        Quarter {
            range: k2..k3,
            base: o2,
            buf: q2,
        },
        Quarter {
            range: k3..num_rows,
            base: o3,
            buf: q3,
        },
    ]
}

/// Interleave per-row decoding across four disjoint output quarters for 4-way memory-level ILP.
#[inline(always)]
fn run_4quarter_rows(
    [q0, q1, q2, q3]: [Quarter<'_>; 4],
    mut decode_row: impl FnMut(usize, usize, &mut [u8]),
) {
    let (mut i0, mut i1, mut i2, mut i3) = (
        q0.range.start,
        q1.range.start,
        q2.range.start,
        q3.range.start,
    );
    while i0 < q0.range.end && i1 < q1.range.end && i2 < q2.range.end && i3 < q3.range.end {
        decode_row(i0, q0.base, q0.buf);
        decode_row(i1, q1.base, q1.buf);
        decode_row(i2, q2.base, q2.buf);
        decode_row(i3, q3.base, q3.buf);
        i0 += 1;
        i1 += 1;
        i2 += 1;
        i3 += 1;
    }
    for (range, base, buf) in [
        (i0..q0.range.end, q0.base, q0.buf),
        (i1..q1.range.end, q1.base, q1.buf),
        (i2..q2.range.end, q2.base, q2.buf),
        (i3..q3.range.end, q3.base, q3.buf),
    ] {
        for r in range {
            decode_row(r, base, buf);
        }
    }
}

/// Patch PFOR sparse radix exceptions after the uniform SIMD pass completes.
#[inline]
fn patch_direct_exceptions(
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    out: &mut [u8],
) {
    if let Some(ex) = exceptions {
        for (r, raw) in ex.iter() {
            let s = row_out_offsets[r] as usize;
            out[s..s + raw.len()].copy_from_slice(raw);
        }
    }
}

#[inline(always)]
fn finish_u8_16<S: Simd>(
    simd: S,
    comp: &[u8],
    tbl: &[[u8; 16]; 256],
    lens: &[u8; 256],
    dst: &mut [u8],
) {
    let mut i = 0usize;
    let mut p = 0usize;
    while let Some(k) = comp.get(i..).and_then(|s| s.first_chunk::<4>()) {
        let Some(d) = dst.get_mut(p..).and_then(|s| s.first_chunk_mut::<128>()) else {
            break;
        };
        let x0 = usize::from(k[0]);
        u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut d[0..16]);
        let mut lp = usize::from(lens[x0] & 31);
        let x1 = usize::from(k[1]);
        u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut d[lp..lp + 16]);
        lp += usize::from(lens[x1] & 31);
        let x2 = usize::from(k[2]);
        u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut d[lp..lp + 16]);
        lp += usize::from(lens[x2] & 31);
        let x3 = usize::from(k[3]);
        u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut d[lp..lp + 16]);
        p += lp + usize::from(lens[x3] & 31);
        i += 4;
    }
    for &b in &comp[i..] {
        let x = usize::from(b);
        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[x]);
    }
}

#[inline(always)]
fn finish_u12_tokens_16<S: Simd>(
    simd: S,
    payload: &[u8],
    mut t: usize,
    te: usize,
    tbl: &[[u8; 16]; 4096],
    lens: &[u8; 4096],
    dst: &mut [u8],
) {
    if t == te {
        return;
    }
    let sh = (t & 1) * 4;
    let mut b = (t * 3) >> 1;
    let mut p = 0usize;
    while t + 4 <= te
        && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
        && let Some(d) = dst.get_mut(p..).and_then(|s| s.first_chunk_mut::<128>())
    {
        let w = u64::from_le_bytes(*chunk) >> sh;
        let a0 = (w & 0xFFF) as usize;
        let a1 = ((w >> 12) & 0xFFF) as usize;
        let a2 = ((w >> 24) & 0xFFF) as usize;
        let a3 = ((w >> 36) & 0xFFF) as usize;
        u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d[0..16]);
        let mut lp = usize::from(lens[a0] & 31);
        u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d[lp..lp + 16]);
        lp += usize::from(lens[a1] & 31);
        u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d[lp..lp + 16]);
        lp += usize::from(lens[a2] & 31);
        u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d[lp..lp + 16]);
        p += lp + usize::from(lens[a3] & 31);
        b += 6;
        t += 4;
    }
    while t + 2 <= te
        && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
    {
        let w = u32::from_le_bytes(*chunk) >> sh;
        let a0 = (w & 0xFFF) as usize;
        let a1 = ((w >> 12) & 0xFFF) as usize;
        u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[a0]);
        u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[a1]);
        b += 3;
        t += 2;
    }
    while t < te {
        let a = read_u12_token(payload, t);
        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[a]);
        t += 1;
    }
}

impl FrseBlock {
    // ============================================================================================
    // SEQUENTIAL DECODE (4-QUARTER ILP + PURE `fearless_simd` FAST PATHS)
    // ============================================================================================

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        if self.num_rows == 0 {
            out.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        let needed = self.total_raw_bytes + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }

        match &self.data {
            BlockData::WholeDict {
                anchors,
                ids,
                group_out_offsets,
            } => {
                row_offsets.resize(self.num_rows + 1, 0);
                row_offsets[self.num_rows] = self.total_raw_bytes as u32;
                dispatch!(Level::new(), simd => {
                    decode_whole_dict_simd(
                        simd,
                        anchors,
                        ids,
                        group_out_offsets,
                        self.num_rows,
                        self.ablations.enable_ilp4,
                        out,
                        &mut row_offsets[..self.num_rows],
                    );
                });
            }
            BlockData::Framed {
                prefix,
                row_lens,
                row_out_offsets,
                residuals,
            } => {
                row_offsets.clear();
                row_offsets.extend_from_slice(row_out_offsets);
                dispatch!(Level::new(), simd => {
                    decode_framed_simd(
                        simd,
                        prefix.as_ref(),
                        row_lens,
                        row_out_offsets,
                        residuals,
                        self.num_rows,
                        self.total_raw_bytes,
                        self.ablations.enable_ilp4,
                        out,
                    );
                });
            }
        }
        out.truncate(self.total_raw_bytes);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated `dst`.
    ///
    /// Returns the exact decoded byte length; bytes of `dst` past it are scratch space for
    /// fixed-width SIMD stores.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len() < self.byte_len(row_id) + 64` or `row_id >= self.num_rows()`.
    #[inline(always)]
    pub fn decode_row_into_slice(&self, row_id: usize, dst: &mut [u8]) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                let id = ids.get(row_id) as usize;
                let s = anchors.offsets[id] as usize;
                let len = anchors.offsets[id + 1] as usize - s;
                copy_padded_slice(&anchors.data[s..], len, dst);
                len
            }
            BlockData::Framed {
                prefix: None,
                residuals:
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    },
                ..
            } => {
                // Ultra-fast 1-hop Direct+Sym path: zero `row_lens` load.
                let ts = offsets[row_id] as usize;
                let te = offsets[row_id + 1] as usize;
                dict.decode_ra_tokens(payload, ts, te, dst)
            }
            BlockData::Framed {
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                let total_len = row_lens[row_id] as usize;
                if total_len == 0 {
                    return 0;
                }
                let plen = prefix
                    .as_ref()
                    .map_or(0, |p| copy_prefix_fast(p, row_id, dst));
                let rlen = total_len - plen;
                if rlen == 0 {
                    return total_len;
                }
                let rdst = &mut dst[plen..];
                match residuals {
                    ResidualData::Empty => {}
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => {
                        let ts = offsets[row_id] as usize;
                        let te = offsets[row_id + 1] as usize;
                        dict.decode_ra_tokens(payload, ts, te, rdst);
                    }
                    ResidualData::Raw { offsets, payload } => {
                        let ps = offsets[row_id] as usize;
                        let pe = offsets[row_id + 1] as usize;
                        rdst[..rlen].copy_from_slice(&payload[ps..pe]);
                    }
                    ResidualData::Nibble16 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = NibbleSimdRegs::load(simd, alpha);
                                decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                            });
                        }
                    }
                    ResidualData::SkeletonNibble16 {
                        alpha,
                        skeleton,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = NibbleSimdRegs::load(simd, alpha);
                                skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, rdst);
                            });
                        }
                    }
                    ResidualData::Radix64 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = Radix64SimdRegs::load(simd, alpha);
                                decode_radix64_simd(
                                    simd,
                                    &payload[ps..],
                                    pe - ps,
                                    rlen,
                                    regs,
                                    alpha,
                                    rdst,
                                );
                            });
                        }
                    }
                }
                total_len
            }
        }
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            out.clear();
            out.extend_from_slice(anchors.slice(ids.get(row_id) as usize));
            return;
        }
        let total_len = self.byte_len(row_id);
        if total_len == 0 {
            out.clear();
            return;
        }
        let needed = total_len + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }
        let len = self.decode_row_into_slice(row_id, out);
        out.truncate(len);
    }
}

// ================================================================================================
// WHOLE-DICT 4-QUARTER SIMD DECODER (WRITES `out` AND `row_offsets` IN ONE PASS)
// ================================================================================================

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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_whole_dict_simd<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    num_rows: usize,
    enable_ilp4: bool,
    out: &mut [u8],
    row_offsets: &mut [u32],
) {
    let n_groups = ids.group_count();
    let mut grp_bufs = [[0u32; 64]; 4];

    if enable_ilp4 && n_groups >= 8 {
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

// ================================================================================================
// FRAMED (`Direct` / `Stride8Prefix` / `PrefixDict`) 4-QUARTER SIMD DECODERS
// ================================================================================================

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_framed_simd<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    total_raw_bytes: usize,
    enable_ilp4: bool,
    out: &mut [u8],
) {
    match (prefix, residuals) {
        (None, ResidualData::Empty) => {}
        (None, ResidualData::Raw { payload, .. }) => {
            out[..total_raw_bytes].copy_from_slice(&payload[..total_raw_bytes]);
        }

        // Direct + Sym (flat continuous 4-quarter ILP for both `U8` and `U12`).
        (
            None,
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            },
        ) => {
            if enable_ilp4 && num_rows >= 16 {
                let (k1, k2, k3) = (num_rows / 4, num_rows / 2, (num_rows * 3) / 4);
                let (q0, q1, q2, q3) = split_quarters(
                    out,
                    row_out_offsets[k1] as usize,
                    row_out_offsets[k2] as usize,
                    row_out_offsets[k3] as usize,
                );
                match dict.width {
                    SymWidth::U8 => {
                        dict.decode_4quarter_u8(
                            simd,
                            &payload[0..offsets[k1] as usize],
                            q0,
                            &payload[offsets[k1] as usize..offsets[k2] as usize],
                            q1,
                            &payload[offsets[k2] as usize..offsets[k3] as usize],
                            q2,
                            &payload[offsets[k3] as usize..offsets[num_rows] as usize],
                            q3,
                        );
                    }
                    SymWidth::U12 => {
                        dict.decode_4quarter_u12(
                            simd,
                            payload,
                            0,
                            offsets[k1] as usize,
                            q0,
                            offsets[k1] as usize,
                            offsets[k2] as usize,
                            q1,
                            offsets[k2] as usize,
                            offsets[k3] as usize,
                            q2,
                            offsets[k3] as usize,
                            offsets[num_rows] as usize,
                            q3,
                        );
                    }
                }
                return;
            }
            for r in 0..num_rows {
                let s = row_out_offsets[r] as usize;
                let ts = offsets[r] as usize;
                let te = offsets[r + 1] as usize;
                decode_sym_tokens(
                    simd,
                    dict,
                    payload,
                    ts,
                    te,
                    &mut out[s..],
                    row_lens[r] as usize,
                );
            }
        }

        // Direct + Nibble16 (4-quarter preloaded LUT + optional PFOR exception post-pass).
        (
            None,
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            },
        ) => {
            let regs = NibbleSimdRegs::load(simd, alpha);
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let len = row_lens[r] as usize;
                    let local = row_out_offsets[r] as usize - base;
                    decode_nibble16_simd(
                        simd,
                        &payload[ps..],
                        len,
                        regs,
                        alpha,
                        &mut dst_q[local..],
                    );
                }
            };
            if enable_ilp4 && num_rows >= 32 {
                let qs = make_quarters(
                    out,
                    row_out_offsets,
                    num_rows,
                    num_rows / 4,
                    num_rows / 2,
                    (num_rows * 3) / 4,
                );
                run_4quarter_rows(qs, decode_row);
            } else {
                for r in 0..num_rows {
                    decode_row(r, 0, out);
                }
            }
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }

        // Direct + SkeletonNibble16 (4-quarter preloaded LUT + scatter + optional PFOR patch).
        (
            None,
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            },
        ) => {
            let regs = NibbleSimdRegs::load(simd, alpha);
            let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let local = row_out_offsets[r] as usize - base;
                    let dst = &mut dst_q[local..];
                    if skel_regs.fast && payload.len() - ps >= 16 {
                        skeleton.decode_fast_simd(simd, &payload[ps..], regs, skel_regs, dst);
                    } else {
                        skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, dst);
                    }
                }
            };
            if enable_ilp4 && num_rows >= 32 {
                let qs = make_quarters(
                    out,
                    row_out_offsets,
                    num_rows,
                    num_rows / 4,
                    num_rows / 2,
                    (num_rows * 3) / 4,
                );
                run_4quarter_rows(qs, decode_row);
            } else {
                for r in 0..num_rows {
                    decode_row(r, 0, out);
                }
            }
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }

        // Direct + Radix64 (4-quarter preloaded 64B LUT + optional PFOR exception post-pass).
        (
            None,
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            },
        ) => {
            let regs = Radix64SimdRegs::load(simd, alpha);
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let len = row_lens[r] as usize;
                    let local = row_out_offsets[r] as usize - base;
                    decode_radix64_simd(
                        simd,
                        &payload[ps..],
                        pe - ps,
                        len,
                        regs,
                        alpha,
                        &mut dst_q[local..],
                    );
                }
            };
            if enable_ilp4 && num_rows >= 32 {
                let qs = make_quarters(
                    out,
                    row_out_offsets,
                    num_rows,
                    num_rows / 4,
                    num_rows / 2,
                    (num_rows * 3) / 4,
                );
                run_4quarter_rows(qs, decode_row);
            } else {
                for r in 0..num_rows {
                    decode_row(r, 0, out);
                }
            }
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }

        // PrefixFrame (`Stride8Prefix` or `PrefixDict`) + Sym -> 4-quarter token-interleaved ILP.
        (
            Some(p),
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            },
        ) if enable_ilp4 && num_rows >= 32 => {
            let k1 = (num_rows / 4) & !7;
            let k2 = (num_rows / 2) & !7;
            let k3 = ((num_rows * 3) / 4) & !7;
            if k1 > 0 && k2 > k1 && k3 > k2 && k3 < num_rows {
                let qs = make_quarters(out, row_out_offsets, num_rows, k1, k2, k3);
                decode_prefix_sym_4quarter(
                    simd,
                    p,
                    dict,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    payload,
                    qs,
                );
                return;
            }
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }

        (Some(p), _) => {
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }
    }
}

/// 4-quarter token-interleaved `PrefixFrame + Sym` decoder shared by `Stride8Prefix+Sym` and
/// `PrefixDict+Sym`. Uses branchless parity shifts (`u32`/`u64 >> ((t & 1) * 4)`) and batched
/// safe output windows for zero per-token bounds checks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_prefix_sym_4quarter<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    dict: &SymDict,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    pay: &[u8],
    [q0, q1, q2, q3]: [Quarter<'_>; 4],
) {
    const PAD: usize = 64;

    let (mut i0, mut i1, mut i2, mut i3) = (
        q0.range.start,
        q1.range.start,
        q2.range.start,
        q3.range.start,
    );
    let (lim0, lim1, lim2, lim3) = (
        q0.buf.len().saturating_sub(PAD),
        q1.buf.len().saturating_sub(PAD),
        q2.buf.len().saturating_sub(PAD),
        q3.buf.len().saturating_sub(PAD),
    );
    let safe_q =
        q0.buf.len() >= PAD && q1.buf.len() >= PAD && q2.buf.len() >= PAD && q3.buf.len() >= PAD;

    if safe_q {
        while i0 < q0.range.end && i1 < q1.range.end && i2 < q2.range.end && i3 < q3.range.end {
            let mut p0 = row_out_offsets[i0] as usize - q0.base;
            let mut p1 = row_out_offsets[i1] as usize - q1.base;
            let mut p2 = row_out_offsets[i2] as usize - q2.base;
            let mut p3 = row_out_offsets[i3] as usize - q3.base;
            if row_out_offsets[i0 + 1] as usize - q0.base > lim0
                || row_out_offsets[i1 + 1] as usize - q1.base > lim1
                || row_out_offsets[i2 + 1] as usize - q2.base > lim2
                || row_out_offsets[i3 + 1] as usize - q3.base > lim3
            {
                break;
            }
            p0 += copy_prefix_simd(simd, prefix, i0, &mut q0.buf[p0..]);
            p1 += copy_prefix_simd(simd, prefix, i1, &mut q1.buf[p1..]);
            p2 += copy_prefix_simd(simd, prefix, i2, &mut q2.buf[p2..]);
            p3 += copy_prefix_simd(simd, prefix, i3, &mut q3.buf[p3..]);

            let (mut t0, te0) = (offsets[i0] as usize, offsets[i0 + 1] as usize);
            let (mut t1, te1) = (offsets[i1] as usize, offsets[i1 + 1] as usize);
            let (mut t2, te2) = (offsets[i2] as usize, offsets[i2 + 1] as usize);
            let (mut t3, te3) = (offsets[i3] as usize, offsets[i3 + 1] as usize);

            match dict.width {
                SymWidth::U8 => {
                    let (tbl256, lens256) = dict.tables_u8();
                    while t0 + 4 <= te0
                        && t1 + 4 <= te1
                        && t2 + 4 <= te2
                        && t3 + 4 <= te3
                        && let (Some(k0), Some(k1), Some(k2), Some(k3)) = (
                            pay.get(t0..).and_then(|s| s.first_chunk::<4>()),
                            pay.get(t1..).and_then(|s| s.first_chunk::<4>()),
                            pay.get(t2..).and_then(|s| s.first_chunk::<4>()),
                            pay.get(t3..).and_then(|s| s.first_chunk::<4>()),
                        )
                        && let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                            q0.buf
                                .get_mut(p0..)
                                .and_then(|s| s.first_chunk_mut::<128>()),
                            q1.buf
                                .get_mut(p1..)
                                .and_then(|s| s.first_chunk_mut::<128>()),
                            q2.buf
                                .get_mut(p2..)
                                .and_then(|s| s.first_chunk_mut::<128>()),
                            q3.buf
                                .get_mut(p3..)
                                .and_then(|s| s.first_chunk_mut::<128>()),
                        )
                    {
                        let (mut lp0, mut lp1, mut lp2, mut lp3) = (0usize, 0usize, 0usize, 0usize);
                        for step in 0..4 {
                            let (x0, x1, x2, x3) = (
                                usize::from(k0[step]),
                                usize::from(k1[step]),
                                usize::from(k2[step]),
                                usize::from(k3[step]),
                            );
                            u8x16::from_slice(simd, &tbl256[x0])
                                .store_slice(&mut d0[lp0..lp0 + 16]);
                            u8x16::from_slice(simd, &tbl256[x1])
                                .store_slice(&mut d1[lp1..lp1 + 16]);
                            u8x16::from_slice(simd, &tbl256[x2])
                                .store_slice(&mut d2[lp2..lp2 + 16]);
                            u8x16::from_slice(simd, &tbl256[x3])
                                .store_slice(&mut d3[lp3..lp3 + 16]);
                            lp0 += usize::from(lens256[x0] & 31);
                            lp1 += usize::from(lens256[x1] & 31);
                            lp2 += usize::from(lens256[x2] & 31);
                            lp3 += usize::from(lens256[x3] & 31);
                        }
                        p0 += lp0;
                        p1 += lp1;
                        p2 += lp2;
                        p3 += lp3;
                        t0 += 4;
                        t1 += 4;
                        t2 += 4;
                        t3 += 4;
                    }
                    while t0 < te0 && t1 < te1 && t2 < te2 && t3 < te3 {
                        let (x0, x1, x2, x3) = (
                            usize::from(pay[t0]),
                            usize::from(pay[t1]),
                            usize::from(pay[t2]),
                            usize::from(pay[t3]),
                        );
                        u8x16::from_slice(simd, &tbl256[x0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl256[x1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl256[x2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl256[x3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens256[x0]);
                        p1 += usize::from(lens256[x1]);
                        p2 += usize::from(lens256[x2]);
                        p3 += usize::from(lens256[x3]);
                        t0 += 1;
                        t1 += 1;
                        t2 += 1;
                        t3 += 1;
                    }
                    finish_u8_16(simd, &pay[t0..te0], tbl256, lens256, &mut q0.buf[p0..]);
                    finish_u8_16(simd, &pay[t1..te1], tbl256, lens256, &mut q1.buf[p1..]);
                    finish_u8_16(simd, &pay[t2..te2], tbl256, lens256, &mut q2.buf[p2..]);
                    finish_u8_16(simd, &pay[t3..te3], tbl256, lens256, &mut q3.buf[p3..]);
                }
                SymWidth::U12 => {
                    let (tbl, lens) = dict.tables_u12();
                    let (sh0, sh1, sh2, sh3) =
                        ((t0 & 1) * 4, (t1 & 1) * 4, (t2 & 1) * 4, (t3 & 1) * 4);
                    let (mut b0, mut b1, mut b2, mut b3) =
                        ((t0 * 3) >> 1, (t1 * 3) >> 1, (t2 * 3) >> 1, (t3 * 3) >> 1);
                    while t0 + 2 <= te0
                        && t1 + 2 <= te1
                        && t2 + 2 <= te2
                        && t3 + 2 <= te3
                        && let (Some(w0_b), Some(w1_b), Some(w2_b), Some(w3_b)) = (
                            pay.get(b0..).and_then(|s| s.first_chunk::<4>()),
                            pay.get(b1..).and_then(|s| s.first_chunk::<4>()),
                            pay.get(b2..).and_then(|s| s.first_chunk::<4>()),
                            pay.get(b3..).and_then(|s| s.first_chunk::<4>()),
                        )
                        && let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                            q0.buf.get_mut(p0..).and_then(|s| s.first_chunk_mut::<48>()),
                            q1.buf.get_mut(p1..).and_then(|s| s.first_chunk_mut::<48>()),
                            q2.buf.get_mut(p2..).and_then(|s| s.first_chunk_mut::<48>()),
                            q3.buf.get_mut(p3..).and_then(|s| s.first_chunk_mut::<48>()),
                        )
                    {
                        let w0 = u32::from_le_bytes(*w0_b) >> sh0;
                        let w1 = u32::from_le_bytes(*w1_b) >> sh1;
                        let w2 = u32::from_le_bytes(*w2_b) >> sh2;
                        let w3 = u32::from_le_bytes(*w3_b) >> sh3;
                        let (a0, a1, a2, a3) = (
                            (w0 & 0xFFF) as usize,
                            (w1 & 0xFFF) as usize,
                            (w2 & 0xFFF) as usize,
                            (w3 & 0xFFF) as usize,
                        );
                        let (c0, c1, c2, c3) = (
                            ((w0 >> 12) & 0xFFF) as usize,
                            ((w1 >> 12) & 0xFFF) as usize,
                            ((w2 >> 12) & 0xFFF) as usize,
                            ((w3 >> 12) & 0xFFF) as usize,
                        );
                        u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d0[0..16]);
                        u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d1[0..16]);
                        u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d2[0..16]);
                        u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d3[0..16]);
                        let lp0 = usize::from(lens[a0] & 31);
                        let lp1 = usize::from(lens[a1] & 31);
                        let lp2 = usize::from(lens[a2] & 31);
                        let lp3 = usize::from(lens[a3] & 31);
                        u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut d0[lp0..lp0 + 16]);
                        u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut d1[lp1..lp1 + 16]);
                        u8x16::from_slice(simd, &tbl[c2]).store_slice(&mut d2[lp2..lp2 + 16]);
                        u8x16::from_slice(simd, &tbl[c3]).store_slice(&mut d3[lp3..lp3 + 16]);
                        p0 += lp0 + usize::from(lens[c0] & 31);
                        p1 += lp1 + usize::from(lens[c1] & 31);
                        p2 += lp2 + usize::from(lens[c2] & 31);
                        p3 += lp3 + usize::from(lens[c3] & 31);
                        b0 += 3;
                        b1 += 3;
                        b2 += 3;
                        b3 += 3;
                        t0 += 2;
                        t1 += 2;
                        t2 += 2;
                        t3 += 2;
                    }
                    finish_u12_tokens_16(simd, pay, t0, te0, tbl, lens, &mut q0.buf[p0..]);
                    finish_u12_tokens_16(simd, pay, t1, te1, tbl, lens, &mut q1.buf[p1..]);
                    finish_u12_tokens_16(simd, pay, t2, te2, tbl, lens, &mut q2.buf[p2..]);
                    finish_u12_tokens_16(simd, pay, t3, te3, tbl, lens, &mut q3.buf[p3..]);
                }
            }
            i0 += 1;
            i1 += 1;
            i2 += 1;
            i3 += 1;
        }
    }

    for (range, base, buf) in [
        (i0..q0.range.end, q0.base, q0.buf),
        (i1..q1.range.end, q1.base, q1.buf),
        (i2..q2.range.end, q2.base, q2.buf),
        (i3..q3.range.end, q3.base, q3.buf),
    ] {
        for r in range {
            let local = row_out_offsets[r] as usize - base;
            let plen = copy_prefix_simd(simd, prefix, r, &mut buf[local..]);
            let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ts != te {
                let rlen = row_lens[r] as usize - plen;
                decode_sym_tokens(simd, dict, pay, ts, te, &mut buf[local + plen..], rlen);
            }
        }
    }
}

#[inline(always)]
fn decode_prefix_general<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    out: &mut [u8],
) {
    let nib_regs = match residuals {
        ResidualData::Nibble16 { alpha, .. } | ResidualData::SkeletonNibble16 { alpha, .. } => {
            Some(NibbleSimdRegs::load(simd, alpha))
        }
        _ => None,
    };
    let r64_regs = match residuals {
        ResidualData::Radix64 { alpha, .. } => Some(Radix64SimdRegs::load(simd, alpha)),
        _ => None,
    };
    for r in 0..num_rows {
        let start = row_out_offsets[r] as usize;
        let plen = copy_prefix_simd(simd, prefix, r, &mut out[start..]);
        let rlen = row_lens[r] as usize - plen;
        if rlen == 0 {
            continue;
        }
        let rdst = &mut out[start + plen..];
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                rdst[..rlen].copy_from_slice(&payload[ps..pe]);
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
                decode_sym_tokens(simd, dict, payload, ts, te, rdst, rlen);
            }
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                ..
            } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let Some(regs) = nib_regs else { unreachable!() };
                    decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                }
            }
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                ..
            } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let Some(regs) = nib_regs else { unreachable!() };
                    skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, rdst);
                }
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                ..
            } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let Some(regs) = r64_regs else { unreachable!() };
                    decode_radix64_simd(simd, &payload[ps..], pe - ps, rlen, regs, alpha, rdst);
                }
            }
        }
    }
    if let Some(ex) = residuals.exceptions() {
        for (r, raw) in ex.iter() {
            let s = row_out_offsets[r] as usize + prefix.prefix_len(r);
            out[s..s + raw.len()].copy_from_slice(raw);
        }
    }
}

#[inline(always)]
fn copy_prefix_simd<S: Simd>(simd: S, prefix: &PrefixFrame, r: usize, dst: &mut [u8]) -> usize {
    let (a_off, plen) = prefix.anchor_off_and_len(r);
    if plen == 0 {
        return 0;
    }
    if plen <= 64 && dst.len() >= 64 {
        u8x32::from_slice(simd, &prefix.anchors.data[a_off..a_off + 32])
            .store_slice(&mut dst[0..32]);
        if plen > 32 {
            u8x32::from_slice(simd, &prefix.anchors.data[a_off + 32..a_off + 64])
                .store_slice(&mut dst[32..64]);
        }
    } else {
        dst[..plen].copy_from_slice(&prefix.anchors.data[a_off..a_off + plen]);
    }
    plen
}

#[inline(always)]
fn copy_prefix_fast(prefix: &PrefixFrame, r: usize, dst: &mut [u8]) -> usize {
    let (a_off, plen) = prefix.anchor_off_and_len(r);
    if plen == 0 {
        return 0;
    }
    copy_padded_slice(&prefix.anchors.data[a_off..], plen, dst);
    plen
}

#[inline(always)]
fn decode_sym_tokens<S: Simd>(
    simd: S,
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    dst: &mut [u8],
    rlen: usize,
) {
    if dst.len() >= rlen + 16 {
        match dict.width {
            SymWidth::U8 => {
                dict.decode_u8_single(simd, &payload[ts..te], dst);
            }
            SymWidth::U12 => {
                dict.decode_u12_tokens_simd(simd, payload, ts, te, dst);
            }
        }
    } else {
        match dict.width {
            SymWidth::U8 => dict.finish_u8_safe(&payload[ts..te], dst, 0),
            SymWidth::U12 => dict.finish_u12_safe(payload, ts, te, dst, 0),
        }
    }
}

/// Fixed-width copy helper when both `src` and `dst` have at least `+64B` tail padding.
#[inline(always)]
fn copy_padded_slice(src: &[u8], len: usize, dst: &mut [u8]) {
    if len <= 16 {
        dst[..16].copy_from_slice(&src[..16]);
    } else if len <= 32 {
        dst[..32].copy_from_slice(&src[..32]);
    } else if len <= 64 {
        dst[..64].copy_from_slice(&src[..64]);
    } else {
        dst[..len].copy_from_slice(&src[..len]);
    }
}
