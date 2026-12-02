//! Sequential 4-quarter ILP `fearless_simd` decoding and strict `O(1)` (`<= 1` hop) random access.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, ResidualData};
use crate::mini_block::{GroupKind, MiniBlockIds};
use crate::radix::{
    NibbleSimdRegs, Radix64SimdRegs, RadixExceptions, SkeletonSimdRegs, decode_nibble16_simd,
    decode_radix64_simd,
};
use crate::sym::{SymDict, SymWidth, unpack_u12_pair, unpack_u12_single};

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
    let mut p = 0usize;
    for &b in comp {
        let x = usize::from(b);
        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[x]);
    }
}

#[inline(always)]
fn finish_u12_16<S: Simd>(
    simd: S,
    comp: &[u8],
    cap_mask: usize,
    tbl: &[[u8; 16]],
    lens: &[u8],
    dst: &mut [u8],
) {
    let mut p = 0usize;
    let (triples, rem) = comp.as_chunks::<3>();
    for ch in triples {
        let (a, b) = unpack_u12_pair(*ch, cap_mask);
        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[a]);
        u8x16::from_slice(simd, &tbl[b]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[b]);
    }
    if rem.len() >= 2 {
        let a = unpack_u12_single(rem[0], rem[1], cap_mask);
        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 16]);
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
                let ps = offsets[row_id] as usize;
                let pe = offsets[row_id + 1] as usize;
                dict.decode_ra_slice(&payload[ps..pe], dst)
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
                        let ps = offsets[row_id] as usize;
                        let pe = offsets[row_id + 1] as usize;
                        dict.decode_ra_slice(&payload[ps..pe], rdst);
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
        let lims = qs.each_ref().map(|q| q.buf.len().saturating_sub(64));
        let has_pad = qs.iter().all(|q| q.buf.len() >= 64);
        let [q0, q1, q2, q3] = &mut qs;
        let [ids0, ids1, ids2, ids3] = &mut grp_bufs;

        while q0.groups.start < q0.groups.end
            && q1.groups.start < q1.groups.end
            && q2.groups.start < q2.groups.end
            && q3.groups.start + 1 < q3.groups.end
        {
            if matches!(
                (
                    ids.group_kind(q0.groups.start),
                    ids.group_kind(q1.groups.start),
                    ids.group_kind(q2.groups.start),
                    ids.group_kind(q3.groups.start),
                ),
                (
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed
                )
            ) {
                ids.unpack_group(q0.groups.start, 64, ids0);
                ids.unpack_group(q1.groups.start, 64, ids1);
                ids.unpack_group(q2.groups.start, 64, ids2);
                ids.unpack_group(q3.groups.start, 64, ids3);
                for k in 0..64 {
                    q0.r_dst[q0.ri + k] = q0.pos as u32;
                    q1.r_dst[q1.ri + k] = (q1.base + q1.pos) as u32;
                    q2.r_dst[q2.ri + k] = (q2.base + q2.pos) as u32;
                    q3.r_dst[q3.ri + k] = (q3.base + q3.pos) as u32;
                    if has_pad
                        && q0.pos <= lims[0]
                        && q1.pos <= lims[1]
                        && q2.pos <= lims[2]
                        && q3.pos <= lims[3]
                    {
                        q0.pos =
                            copy_anchor_simd64(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd64(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd64(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd64(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    } else {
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
                decode_whole_group(simd, anchors, ids, q0, q0.groups.start, 64, ids0);
                decode_whole_group(simd, anchors, ids, q1, q1.groups.start, 64, ids1);
                decode_whole_group(simd, anchors, ids, q2, q2.groups.start, 64, ids2);
                decode_whole_group(simd, anchors, ids, q3, q3.groups.start, 64, ids3);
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

        // Direct + Sym (`U8` continuous 4-quarter / `U12` row-interleaved 4-quarter).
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
                match dict.width {
                    SymWidth::U8 => {
                        let (q0, q1, q2, q3) = split_quarters(
                            out,
                            row_out_offsets[k1] as usize,
                            row_out_offsets[k2] as usize,
                            row_out_offsets[k3] as usize,
                        );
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
                        return;
                    }
                    SymWidth::U12 => {
                        let qs = make_quarters(out, row_out_offsets, num_rows, k1, k2, k3);
                        decode_sym_rows_4quarter(
                            simd,
                            None,
                            dict,
                            row_lens,
                            row_out_offsets,
                            offsets,
                            payload,
                            qs,
                        );
                        return;
                    }
                }
            }
            for r in 0..num_rows {
                let s = row_out_offsets[r] as usize;
                let ps = offsets[r] as usize;
                let pe = offsets[r + 1] as usize;
                decode_sym_slice(
                    simd,
                    dict,
                    &payload[ps..pe],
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
                    if skel_regs.fast && dst.len() >= 48 && pe - ps >= 16 {
                        skeleton.decode_fast_simd(simd, &payload[ps..pe], regs, skel_regs, dst);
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
                decode_sym_rows_4quarter(
                    simd,
                    Some(p),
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

/// Unified 4-quarter token-interleaved `Sym` decoder shared by `Direct+U12`, `Stride8Prefix+Sym`,
/// and `PrefixDict+Sym`. Because `prefix` is passed as a compile-time `None`/`Some` to an
/// `#[inline(always)]` callee, the prefix branch folds out completely on `Direct+U12`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_sym_rows_4quarter<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    dict: &SymDict,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    pay: &[u8],
    [q0, q1, q2, q3]: [Quarter<'_>; 4],
) {
    let cap_mask = dict.cap_mask;
    let lens = &dict.lens_pad;
    let tbl = &dict.table16;
    let pad = if prefix.is_some() { 64 } else { 32 };

    let (mut i0, mut i1, mut i2, mut i3) = (
        q0.range.start,
        q1.range.start,
        q2.range.start,
        q3.range.start,
    );
    let (lim0, lim1, lim2, lim3) = (
        q0.buf.len().saturating_sub(pad),
        q1.buf.len().saturating_sub(pad),
        q2.buf.len().saturating_sub(pad),
        q3.buf.len().saturating_sub(pad),
    );
    let safe_q =
        q0.buf.len() >= pad && q1.buf.len() >= pad && q2.buf.len() >= pad && q3.buf.len() >= pad;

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
            if let Some(p) = prefix {
                p0 += copy_prefix_simd(simd, p, i0, &mut q0.buf[p0..]);
                p1 += copy_prefix_simd(simd, p, i1, &mut q1.buf[p1..]);
                p2 += copy_prefix_simd(simd, p, i2, &mut q2.buf[p2..]);
                p3 += copy_prefix_simd(simd, p, i3, &mut q3.buf[p3..]);
            }

            let (mut c0, ce0) = (offsets[i0] as usize, offsets[i0 + 1] as usize);
            let (mut c1, ce1) = (offsets[i1] as usize, offsets[i1 + 1] as usize);
            let (mut c2, ce2) = (offsets[i2] as usize, offsets[i2 + 1] as usize);
            let (mut c3, ce3) = (offsets[i3] as usize, offsets[i3 + 1] as usize);

            match dict.width {
                SymWidth::U8 => {
                    let (tbl256, lens256) = dict.tables_u8();
                    while c0 < ce0 && c1 < ce1 && c2 < ce2 && c3 < ce3 {
                        let (x0, x1, x2, x3) = (
                            usize::from(pay[c0]),
                            usize::from(pay[c1]),
                            usize::from(pay[c2]),
                            usize::from(pay[c3]),
                        );
                        u8x16::from_slice(simd, &tbl256[x0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl256[x1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl256[x2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl256[x3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens256[x0]);
                        p1 += usize::from(lens256[x1]);
                        p2 += usize::from(lens256[x2]);
                        p3 += usize::from(lens256[x3]);
                        c0 += 1;
                        c1 += 1;
                        c2 += 1;
                        c3 += 1;
                    }
                    finish_u8_16(simd, &pay[c0..ce0], tbl256, lens256, &mut q0.buf[p0..]);
                    finish_u8_16(simd, &pay[c1..ce1], tbl256, lens256, &mut q1.buf[p1..]);
                    finish_u8_16(simd, &pay[c2..ce2], tbl256, lens256, &mut q2.buf[p2..]);
                    finish_u8_16(simd, &pay[c3..ce3], tbl256, lens256, &mut q3.buf[p3..]);
                }
                SymWidth::U12 => {
                    while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                        let (a0, b0) =
                            unpack_u12_pair([pay[c0], pay[c0 + 1], pay[c0 + 2]], cap_mask);
                        let (a1, b1) =
                            unpack_u12_pair([pay[c1], pay[c1 + 1], pay[c1 + 2]], cap_mask);
                        let (a2, b2) =
                            unpack_u12_pair([pay[c2], pay[c2 + 1], pay[c2 + 2]], cap_mask);
                        let (a3, b3) =
                            unpack_u12_pair([pay[c3], pay[c3 + 1], pay[c3 + 2]], cap_mask);
                        u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens[a0]);
                        p1 += usize::from(lens[a1]);
                        p2 += usize::from(lens[a2]);
                        p3 += usize::from(lens[a3]);
                        u8x16::from_slice(simd, &tbl[b0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[b1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[b2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[b3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens[b0]);
                        p1 += usize::from(lens[b1]);
                        p2 += usize::from(lens[b2]);
                        p3 += usize::from(lens[b3]);
                        c0 += 3;
                        c1 += 3;
                        c2 += 3;
                        c3 += 3;
                    }
                    finish_u12_16(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                    finish_u12_16(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                    finish_u12_16(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                    finish_u12_16(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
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
            let plen = prefix.map_or(0, |p| copy_prefix_simd(simd, p, r, &mut buf[local..]));
            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ps != pe {
                let rlen = row_lens[r] as usize - plen;
                decode_sym_slice(simd, dict, &pay[ps..pe], &mut buf[local + plen..], rlen);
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
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                decode_sym_slice(simd, dict, &payload[ps..pe], rdst, rlen);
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
fn decode_sym_slice<S: Simd>(simd: S, dict: &SymDict, comp: &[u8], dst: &mut [u8], rlen: usize) {
    if dst.len() >= rlen + 16 {
        match dict.width {
            SymWidth::U8 => {
                dict.decode_u8_single(simd, comp, dst);
            }
            SymWidth::U12 => {
                dict.decode_u12_single(simd, comp, dst);
            }
        }
    } else {
        decode_sym_exact(dict, comp, dst);
    }
}

#[inline(always)]
fn decode_sym_exact(dict: &SymDict, comp: &[u8], dst: &mut [u8]) {
    let mut pos = 0usize;
    match dict.width {
        SymWidth::U8 => dict.finish_u8_safe(comp, dst, 0),
        SymWidth::U12 => {
            let mask = dict.cap_mask;
            let (triples, rem) = comp.as_chunks::<3>();
            for ch in triples {
                let (c0, c1) = unpack_u12_pair(*ch, mask);
                let p0 = dict.phrase(c0);
                dst[pos..pos + p0.len()].copy_from_slice(p0);
                pos += p0.len();
                let p1 = dict.phrase(c1);
                dst[pos..pos + p1.len()].copy_from_slice(p1);
                pos += p1.len();
            }
            if rem.len() >= 2 {
                let p0 = dict.phrase(unpack_u12_single(rem[0], rem[1], mask));
                dst[pos..pos + p0.len()].copy_from_slice(p0);
            }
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
