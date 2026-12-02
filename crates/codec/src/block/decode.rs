//! Sequential 4-quarter ILP `fearless_simd` decoding and strict `O(1)` (`<= 1` hop) random access.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

use super::{AnchorMode, ResidualMode, VectraBlock};
use crate::mini_block::{MiniBlockIds, PACKED_GROUP};
use crate::radix::{RadixSimdRegs, SkeletonSimdRegs, decode_nibble16_simd, decode_radix64_simd};
use crate::sym::SymWidth;

/// One disjoint output quarter used by 4-quarter ILP decoders.
struct Quarter<'a> {
    range: Range<usize>,
    base: usize,
    buf: &'a mut [u8],
}

#[inline(always)]
fn split_quarters(
    out: &mut [u8],
    o1: usize,
    o2: usize,
    o3: usize,
) -> (&mut [u8], &mut [u8], &mut [u8], &mut [u8]) {
    let (left, right) = out.split_at_mut(o2);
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
    let o1 = row_out_offsets[k1] as usize;
    let o2 = row_out_offsets[k2] as usize;
    let o3 = row_out_offsets[k3] as usize;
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

// ================================================================================================
// Inline tail helpers shared by 4-quarter lockstep Sym decoders
// ================================================================================================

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
fn finish_u8_32<S: Simd>(
    simd: S,
    comp: &[u8],
    tbl: &[[u8; 32]; 256],
    lens: &[u8; 256],
    dst: &mut [u8],
) {
    let mut p = 0usize;
    for &b in comp {
        let x = usize::from(b);
        u8x32::from_slice(simd, &tbl[x]).store_slice(&mut dst[p..p + 32]);
        p += usize::from(lens[x]);
    }
}

#[inline(always)]
fn unpack_u12_pair(pay: &[u8], c: usize, cap_mask: usize) -> (usize, usize) {
    let b0 = usize::from(pay[c]);
    let b1 = usize::from(pay[c + 1]);
    let b2 = usize::from(pay[c + 2]);
    let a = (b0 | ((b1 & 0x0F) << 8)) & cap_mask;
    let b = ((b1 >> 4) | (b2 << 4)) & cap_mask;
    (a, b)
}

#[inline(always)]
fn unpack_u12_single(pay: &[u8], c: usize, cap_mask: usize) -> usize {
    (usize::from(pay[c]) | ((usize::from(pay[c + 1]) & 0x0F) << 8)) & cap_mask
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
    let mut c = 0usize;
    let mut p = 0usize;
    while c + 3 <= comp.len() {
        let (a, b) = unpack_u12_pair(comp, c, cap_mask);
        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[a]);
        u8x16::from_slice(simd, &tbl[b]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[b]);
        c += 3;
    }
    if c + 2 <= comp.len() {
        let a = unpack_u12_single(comp, c, cap_mask);
        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 16]);
    }
}

#[inline(always)]
fn finish_u12_32<S: Simd>(
    simd: S,
    comp: &[u8],
    cap_mask: usize,
    tbl: &[[u8; 32]],
    lens: &[u8],
    dst: &mut [u8],
) {
    let mut c = 0usize;
    let mut p = 0usize;
    while c + 3 <= comp.len() {
        let (a, b) = unpack_u12_pair(comp, c, cap_mask);
        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 32]);
        p += usize::from(lens[a]);
        u8x32::from_slice(simd, &tbl[b]).store_slice(&mut dst[p..p + 32]);
        p += usize::from(lens[b]);
        c += 3;
    }
    if c + 2 <= comp.len() {
        let a = unpack_u12_single(comp, c, cap_mask);
        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut dst[p..p + 32]);
    }
}

#[inline(always)]
fn finish_u16_16<S: Simd>(
    simd: S,
    comp: &[u8],
    cap_mask: usize,
    tbl: &[[u8; 16]],
    lens: &[u8],
    dst: &mut [u8],
) {
    let mut p = 0usize;
    for pair in comp.as_chunks::<2>().0 {
        let x = (u16::from_le_bytes(*pair) as usize) & cap_mask;
        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut dst[p..p + 16]);
        p += usize::from(lens[x]);
    }
}

#[inline(always)]
fn finish_u16_32<S: Simd>(
    simd: S,
    comp: &[u8],
    cap_mask: usize,
    tbl: &[[u8; 32]],
    lens: &[u8],
    dst: &mut [u8],
) {
    let mut p = 0usize;
    for pair in comp.as_chunks::<2>().0 {
        let x = (u16::from_le_bytes(*pair) as usize) & cap_mask;
        u8x32::from_slice(simd, &tbl[x]).store_slice(&mut dst[p..p + 32]);
        p += usize::from(lens[x]);
    }
}

impl VectraBlock {
    // ============================================================================================
    // SEQUENTIAL DECODE (4-QUARTER ILP + PURE `fearless_simd` FAST PATHS)
    // ============================================================================================

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        row_offsets.clear();
        row_offsets.extend_from_slice(&self.row_out_offsets);
        if self.num_rows == 0 {
            out.clear();
            return;
        }
        let needed = self.total_raw_bytes + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }
        dispatch!(Level::new(), simd => self.decode_all_simd(simd, out));
        out.truncate(self.total_raw_bytes);
    }

    #[inline(always)]
    fn decode_all_simd<S: Simd>(&self, simd: S, out: &mut [u8]) {
        // FAST PATH 1: WholeDict -> 4-quarter disjoint-slice SIMD + constant-run doubling.
        if self.anchor_mode == AnchorMode::WholeDict {
            self.decode_whole_dict_simd(simd, out);
            return;
        }

        // FAST PATH 2a: Direct Sym12 (`BitPacked { bit_width: 12 }`) -> 4-quarter row-interleaved SIMD.
        if self.anchor_mode == AnchorMode::Direct
            && self.all_sym_or_empty()
            && self.ablations.enable_ilp4
            && self.num_rows >= 16
            && self.sym_dict.width == (SymWidth::BitPacked { bit_width: 12 })
        {
            let qs = make_quarters(
                out,
                &self.row_out_offsets,
                self.num_rows,
                self.num_rows / 4,
                self.num_rows / 2,
                (self.num_rows * 3) / 4,
            );
            self.decode_direct_u12_4quarter(simd, qs);
            return;
        }

        // FAST PATH 2b: Direct Sym8 / Sym16Wide -> 4-quarter continuous fixed-stride ILP.
        if self.anchor_mode == AnchorMode::Direct
            && self.all_sym_or_empty()
            && self.ablations.enable_ilp4
            && self.num_rows >= 16
            && matches!(self.sym_dict.width, SymWidth::U8 | SymWidth::U16)
        {
            let k1 = self.num_rows / 4;
            let k2 = self.num_rows / 2;
            let k3 = (self.num_rows * 3) / 4;
            let o1 = self.row_out_offsets[k1] as usize;
            let o2 = self.row_out_offsets[k2] as usize;
            let o3 = self.row_out_offsets[k3] as usize;

            let c0 = &self.payload[0..self.row_payload_offsets[k1] as usize];
            let c1 = &self.payload
                [self.row_payload_offsets[k1] as usize..self.row_payload_offsets[k2] as usize];
            let c2 = &self.payload
                [self.row_payload_offsets[k2] as usize..self.row_payload_offsets[k3] as usize];
            let c3 = &self.payload[self.row_payload_offsets[k3] as usize
                ..self.row_payload_offsets[self.num_rows] as usize];

            let (q0, q1, q2, q3) = split_quarters(out, o1, o2, o3);
            match self.sym_dict.width {
                SymWidth::U8 => self
                    .sym_dict
                    .decode_4quarter_u8(simd, c0, q0, c1, q1, c2, q2, c3, q3),
                SymWidth::U16 => self
                    .sym_dict
                    .decode_4quarter_u16(simd, c0, q0, c1, q1, c2, q2, c3, q3),
                SymWidth::BitPacked { .. } => {}
            }
            return;
        }

        // FAST PATH 3: Prefix (`Stride8Prefix` / `MinedPrefix`) + `Sym` -> 4-way token-interleaved ILP.
        if self.ablations.enable_ilp4
            && self.num_rows >= 32
            && matches!(
                self.anchor_mode,
                AnchorMode::Stride8Prefix | AnchorMode::MinedPrefix
            )
            && self.all_sym_or_empty()
            && matches!(
                self.sym_dict.width,
                SymWidth::U8 | SymWidth::U16 | SymWidth::BitPacked { bit_width: 12 }
            )
        {
            let k1 = (self.num_rows / 4) & !7;
            let k2 = (self.num_rows / 2) & !7;
            let k3 = ((self.num_rows * 3) / 4) & !7;
            if k1 > 0 && k2 > k1 && k3 > k2 && k3 < self.num_rows {
                let qs = make_quarters(out, &self.row_out_offsets, self.num_rows, k1, k2, k3);
                self.decode_prefix_sym_4quarter(simd, qs);
                return;
            }
        }

        let regs = RadixSimdRegs::load(simd, &self.radix);

        // FAST PATH 4: Direct Pure-Radix/Raw (`sym_dict.n_syms == 0`) -> 4-quarter preloaded SIMD.
        if self.anchor_mode == AnchorMode::Direct
            && self.sym_dict.n_syms == 0
            && self.ablations.enable_ilp4
            && self.num_rows >= 32
        {
            let qs = make_quarters(
                out,
                &self.row_out_offsets,
                self.num_rows,
                self.num_rows / 4,
                self.num_rows / 2,
                (self.num_rows * 3) / 4,
            );
            self.decode_direct_radix_4quarter(simd, qs, regs);
            return;
        }

        // FAST PATH 5: 4-quarter disjoint-slice mixed decoder (heterogeneous blocks).
        if self.ablations.enable_ilp4 && self.num_rows >= 32 {
            let k1 = (self.num_rows / 4) & !7;
            let k2 = (self.num_rows / 2) & !7;
            let k3 = ((self.num_rows * 3) / 4) & !7;
            if k1 > 0 && k2 > k1 && k3 > k2 && k3 < self.num_rows {
                let [q0, q1, q2, q3] =
                    make_quarters(out, &self.row_out_offsets, self.num_rows, k1, k2, k3);
                let (mut i0, mut i1, mut i2, mut i3) = (
                    q0.range.start,
                    q1.range.start,
                    q2.range.start,
                    q3.range.start,
                );
                while i0 < q0.range.end
                    && i1 < q1.range.end
                    && i2 < q2.range.end
                    && i3 < q3.range.end
                {
                    self.decode_mixed_row_in_q(simd, i0, q0.base, q0.buf, regs);
                    self.decode_mixed_row_in_q(simd, i1, q1.base, q1.buf, regs);
                    self.decode_mixed_row_in_q(simd, i2, q2.base, q2.buf, regs);
                    self.decode_mixed_row_in_q(simd, i3, q3.base, q3.buf, regs);
                    i0 += 1;
                    i1 += 1;
                    i2 += 1;
                    i3 += 1;
                }
                for i in i0..q0.range.end {
                    self.decode_mixed_row_in_q(simd, i, q0.base, q0.buf, regs);
                }
                for i in i1..q1.range.end {
                    self.decode_mixed_row_in_q(simd, i, q1.base, q1.buf, regs);
                }
                for i in i2..q2.range.end {
                    self.decode_mixed_row_in_q(simd, i, q2.base, q2.buf, regs);
                }
                for i in i3..q3.range.end {
                    self.decode_mixed_row_in_q(simd, i, q3.base, q3.buf, regs);
                }
                return;
            }
        }

        // General SIMD row loop.
        for r in 0..self.num_rows {
            let start = self.row_out_offsets[r] as usize;
            let end = self.row_out_offsets[r + 1] as usize;
            let safe_end = (end + 32).min(out.len());
            self.decode_row_into(simd, r, &mut out[start..safe_end], end - start, regs);
        }
    }

    #[inline(always)]
    fn decode_mixed_row_in_q<S: Simd>(
        &self,
        simd: S,
        row_id: usize,
        q_base: usize,
        q_buf: &mut [u8],
        regs: RadixSimdRegs<S>,
    ) {
        let s = self.row_out_offsets[row_id] as usize - q_base;
        let len = self.row_lens[row_id] as usize;
        let e = (s + len + 32).min(q_buf.len());
        self.decode_row_into(simd, row_id, &mut q_buf[s..e], len, regs);
    }

    #[inline(always)]
    fn copy_anchor_simd64<S: Simd>(
        &self,
        simd: S,
        anchor_id: usize,
        dst: &mut [u8],
        pos: usize,
    ) -> usize {
        let s = self.anchor_offsets[anchor_id] as usize;
        let len = self.anchor_offsets[anchor_id + 1] as usize - s;
        if len <= 64 {
            u8x32::from_slice(simd, &self.anchor_data[s..s + 32])
                .store_slice(&mut dst[pos..pos + 32]);
            if len > 32 {
                u8x32::from_slice(simd, &self.anchor_data[s + 32..s + 64])
                    .store_slice(&mut dst[pos + 32..pos + 64]);
            }
        } else {
            dst[pos..pos + len].copy_from_slice(&self.anchor_data[s..s + len]);
        }
        pos + len
    }

    /// 4-quarter disjoint-slice `WholeDict` SIMD decoder (zero store-forwarding stalls).
    #[inline(always)]
    fn decode_whole_dict_simd<S: Simd>(&self, simd: S, out: &mut [u8]) {
        let Some(mini) = &self.whole_ids else {
            return;
        };
        let n_groups = mini.group_count();
        let max_anc_len = self
            .anchor_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);

        if self.ablations.enable_ilp4 && n_groups >= 8 {
            let g1 = n_groups / 4;
            let g2 = n_groups / 2;
            let g3 = (n_groups * 3) / 4;
            let o1 = self.row_out_offsets[(g1 * 64).min(self.num_rows)] as usize;
            let o2 = self.row_out_offsets[(g2 * 64).min(self.num_rows)] as usize;
            let o3 = self.row_out_offsets[(g3 * 64).min(self.num_rows)] as usize;
            let (q0, q1, q2, q3) = split_quarters(out, o1, o2, o3);

            let (mut i0, mut i1, mut i2, mut i3) = (0usize, g1, g2, g3);
            let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);
            let mut ids0 = [0u32; 64];
            let mut ids1 = [0u32; 64];
            let mut ids2 = [0u32; 64];
            let mut ids3 = [0u32; 64];
            let consts = mini.group_consts();

            while i0 < g1 && i1 < g2 && i2 < g3 && i3 + 1 < n_groups {
                if consts[i0] == PACKED_GROUP
                    && consts[i1] == PACKED_GROUP
                    && consts[i2] == PACKED_GROUP
                    && consts[i3] == PACKED_GROUP
                {
                    mini.unpack_group(i0, 64, &mut ids0);
                    mini.unpack_group(i1, 64, &mut ids1);
                    mini.unpack_group(i2, 64, &mut ids2);
                    mini.unpack_group(i3, 64, &mut ids3);
                    let lim0 = q0.len().saturating_sub(64);
                    let lim1 = q1.len().saturating_sub(64);
                    let lim2 = q2.len().saturating_sub(64);
                    let lim3 = q3.len().saturating_sub(64);
                    let has_pad =
                        q0.len() >= 64 && q1.len() >= 64 && q2.len() >= 64 && q3.len() >= 64;
                    for k in 0..64 {
                        if has_pad && p0 <= lim0 && p1 <= lim1 && p2 <= lim2 && p3 <= lim3 {
                            p0 = self.copy_anchor_simd64(simd, ids0[k] as usize, q0, p0);
                            p1 = self.copy_anchor_simd64(simd, ids1[k] as usize, q1, p1);
                            p2 = self.copy_anchor_simd64(simd, ids2[k] as usize, q2, p2);
                            p3 = self.copy_anchor_simd64(simd, ids3[k] as usize, q3, p3);
                        } else {
                            p0 = self.copy_anchor_exact(ids0[k] as usize, q0, p0);
                            p1 = self.copy_anchor_exact(ids1[k] as usize, q1, p1);
                            p2 = self.copy_anchor_exact(ids2[k] as usize, q2, p2);
                            p3 = self.copy_anchor_exact(ids3[k] as usize, q3, p3);
                        }
                    }
                } else {
                    p0 = self.decode_whole_group(simd, mini, i0, max_anc_len, q0, p0, &mut ids0);
                    p1 = self.decode_whole_group(simd, mini, i1, max_anc_len, q1, p1, &mut ids1);
                    p2 = self.decode_whole_group(simd, mini, i2, max_anc_len, q2, p2, &mut ids2);
                    p3 = self.decode_whole_group(simd, mini, i3, max_anc_len, q3, p3, &mut ids3);
                }
                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
            for i in i0..g1 {
                p0 = self.decode_whole_group(simd, mini, i, max_anc_len, q0, p0, &mut ids0);
            }
            for i in i1..g2 {
                p1 = self.decode_whole_group(simd, mini, i, max_anc_len, q1, p1, &mut ids1);
            }
            for i in i2..g3 {
                p2 = self.decode_whole_group(simd, mini, i, max_anc_len, q2, p2, &mut ids2);
            }
            for i in i3..n_groups {
                p3 = self.decode_whole_group(simd, mini, i, max_anc_len, q3, p3, &mut ids3);
            }
            return;
        }

        let mut pos = 0usize;
        let mut grp_ids = [0u32; 64];
        for g in 0..n_groups {
            pos = self.decode_whole_group(simd, mini, g, max_anc_len, out, pos, &mut grp_ids);
        }
    }

    #[inline(always)]
    fn copy_anchor_exact(&self, idx: usize, dst: &mut [u8], pos: usize) -> usize {
        let s = self.anchor_offsets[idx] as usize;
        let e = self.anchor_offsets[idx + 1] as usize;
        let len = e - s;
        dst[pos..pos + len].copy_from_slice(&self.anchor_data[s..e]);
        pos + len
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_whole_group<S: Simd>(
        &self,
        simd: S,
        mini: &MiniBlockIds,
        g: usize,
        max_anc_len: usize,
        dst: &mut [u8],
        mut pos: usize,
        grp_ids: &mut [u32; 64],
    ) -> usize {
        let count = (self.num_rows - g * 64).min(64);
        let c = mini.group_consts()[g];
        if c != PACKED_GROUP {
            let idx = c as usize;
            let s = self.anchor_offsets[idx] as usize;
            let e = self.anchor_offsets[idx + 1] as usize;
            let len = e - s;
            if len > 0 && count > 0 {
                dst[pos..pos + len].copy_from_slice(&self.anchor_data[s..e]);
                let total = len * count;
                let mut filled = len;
                while filled < total {
                    let step = filled.min(total - filled);
                    dst.copy_within(pos..pos + step, pos + filled);
                    filled += step;
                }
                pos += total;
            }
            return pos;
        }
        mini.unpack_group(g, count, grp_ids);
        let lim = dst.len().saturating_sub(64);
        if max_anc_len <= 64 && dst.len() >= 64 {
            for &id in grp_ids.iter().take(count) {
                let idx = id as usize;
                if pos <= lim {
                    pos = self.copy_anchor_simd64(simd, idx, dst, pos);
                } else {
                    pos = self.copy_anchor_exact(idx, dst, pos);
                }
            }
        } else {
            for &id in grp_ids.iter().take(count) {
                pos = self.copy_anchor_exact(id as usize, dst, pos);
            }
        }
        pos
    }

    /// 4-quarter row-interleaved SIMD decoder for Direct `Sym12` (`BitPacked { bit_width: 12 }`).
    #[inline(always)]
    fn decode_direct_u12_4quarter<S: Simd>(&self, simd: S, [q0, q1, q2, q3]: [Quarter<'_>; 4]) {
        let stride16 = self.sym_dict.is_stride16();
        let cap_mask = self.sym_dict.cap_mask;
        let lens = &self.sym_dict.lens_pad;
        let pay = &self.payload;

        let (mut i0, mut i1, mut i2, mut i3) = (
            q0.range.start,
            q1.range.start,
            q2.range.start,
            q3.range.start,
        );
        let lim0 = q0.buf.len().saturating_sub(64);
        let lim1 = q1.buf.len().saturating_sub(64);
        let lim2 = q2.buf.len().saturating_sub(64);
        let lim3 = q3.buf.len().saturating_sub(64);
        let safe_q =
            q0.buf.len() >= 64 && q1.buf.len() >= 64 && q2.buf.len() >= 64 && q3.buf.len() >= 64;

        if safe_q {
            while i0 < q0.range.end && i1 < q1.range.end && i2 < q2.range.end && i3 < q3.range.end {
                let mut p0 = self.row_out_offsets[i0] as usize - q0.base;
                let mut p1 = self.row_out_offsets[i1] as usize - q1.base;
                let mut p2 = self.row_out_offsets[i2] as usize - q2.base;
                let mut p3 = self.row_out_offsets[i3] as usize - q3.base;
                let e_out0 = self.row_out_offsets[i0 + 1] as usize - q0.base;
                let e_out1 = self.row_out_offsets[i1 + 1] as usize - q1.base;
                let e_out2 = self.row_out_offsets[i2 + 1] as usize - q2.base;
                let e_out3 = self.row_out_offsets[i3 + 1] as usize - q3.base;
                if e_out0 > lim0 || e_out1 > lim1 || e_out2 > lim2 || e_out3 > lim3 {
                    break;
                }
                let mut c0 = self.row_payload_offsets[i0] as usize;
                let ce0 = self.row_payload_offsets[i0 + 1] as usize;
                let mut c1 = self.row_payload_offsets[i1] as usize;
                let ce1 = self.row_payload_offsets[i1 + 1] as usize;
                let mut c2 = self.row_payload_offsets[i2] as usize;
                let ce2 = self.row_payload_offsets[i2 + 1] as usize;
                let mut c3 = self.row_payload_offsets[i3] as usize;
                let ce3 = self.row_payload_offsets[i3 + 1] as usize;

                if stride16 {
                    let tbl = &self.sym_dict.table16;
                    while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                        let (a0, b0c) = unpack_u12_pair(pay, c0, cap_mask);
                        let (a1, b1c) = unpack_u12_pair(pay, c1, cap_mask);
                        let (a2, b2c) = unpack_u12_pair(pay, c2, cap_mask);
                        let (a3, b3c) = unpack_u12_pair(pay, c3, cap_mask);

                        u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens[a0]);
                        p1 += usize::from(lens[a1]);
                        p2 += usize::from(lens[a2]);
                        p3 += usize::from(lens[a3]);

                        u8x16::from_slice(simd, &tbl[b0c]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[b1c]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[b2c]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[b3c]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens[b0c]);
                        p1 += usize::from(lens[b1c]);
                        p2 += usize::from(lens[b2c]);
                        p3 += usize::from(lens[b3c]);

                        c0 += 3;
                        c1 += 3;
                        c2 += 3;
                        c3 += 3;
                    }
                    finish_u12_16(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                    finish_u12_16(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                    finish_u12_16(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                    finish_u12_16(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
                } else {
                    let tbl = &self.sym_dict.table32;
                    while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                        let (a0, b0c) = unpack_u12_pair(pay, c0, cap_mask);
                        let (a1, b1c) = unpack_u12_pair(pay, c1, cap_mask);
                        let (a2, b2c) = unpack_u12_pair(pay, c2, cap_mask);
                        let (a3, b3c) = unpack_u12_pair(pay, c3, cap_mask);

                        u8x32::from_slice(simd, &tbl[a0]).store_slice(&mut q0.buf[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[a1]).store_slice(&mut q1.buf[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[a2]).store_slice(&mut q2.buf[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[a3]).store_slice(&mut q3.buf[p3..p3 + 32]);
                        p0 += usize::from(lens[a0]);
                        p1 += usize::from(lens[a1]);
                        p2 += usize::from(lens[a2]);
                        p3 += usize::from(lens[a3]);

                        u8x32::from_slice(simd, &tbl[b0c]).store_slice(&mut q0.buf[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[b1c]).store_slice(&mut q1.buf[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[b2c]).store_slice(&mut q2.buf[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[b3c]).store_slice(&mut q3.buf[p3..p3 + 32]);
                        p0 += usize::from(lens[b0c]);
                        p1 += usize::from(lens[b1c]);
                        p2 += usize::from(lens[b2c]);
                        p3 += usize::from(lens[b3c]);

                        c0 += 3;
                        c1 += 3;
                        c2 += 3;
                        c3 += 3;
                    }
                    finish_u12_32(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                    finish_u12_32(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                    finish_u12_32(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                    finish_u12_32(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
                }
                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
        }
        for i in i0..q0.range.end {
            self.decode_u12_row_in_q(simd, i, q0.base, q0.buf);
        }
        for i in i1..q1.range.end {
            self.decode_u12_row_in_q(simd, i, q1.base, q1.buf);
        }
        for i in i2..q2.range.end {
            self.decode_u12_row_in_q(simd, i, q2.base, q2.buf);
        }
        for i in i3..q3.range.end {
            self.decode_u12_row_in_q(simd, i, q3.base, q3.buf);
        }
    }

    #[inline(always)]
    fn decode_u12_row_in_q<S: Simd>(&self, simd: S, r: usize, q_base: usize, q: &mut [u8]) {
        let len = self.row_lens[r] as usize;
        if len == 0 {
            return;
        }
        let local = self.row_out_offsets[r] as usize - q_base;
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let comp = &self.payload[ps..pe];
        let dst = &mut q[local..];
        if dst.len() >= len + 32 {
            self.sym_dict
                .decode_bitpacked_single(simd, comp, 12, len, dst);
        } else {
            self.decode_sym_exact(comp, len, dst);
        }
    }

    /// 4-way token-interleaved fixed-stride SIMD decoder for `Stride8Prefix` and `MinedPrefix`.
    #[inline(always)]
    fn decode_prefix_sym_4quarter<S: Simd>(&self, simd: S, [q0, q1, q2, q3]: [Quarter<'_>; 4]) {
        let is_u8 = self.sym_dict.width == SymWidth::U8;
        let is_u12 = self.sym_dict.width == (SymWidth::BitPacked { bit_width: 12 });
        let stride16 = self.sym_dict.is_stride16();
        let cap_mask = self.sym_dict.cap_mask;
        let lens = &self.sym_dict.lens_pad;
        let pay = &self.payload;

        let (mut i0, mut i1, mut i2, mut i3) = (
            q0.range.start,
            q1.range.start,
            q2.range.start,
            q3.range.start,
        );
        let lim0 = q0.buf.len().saturating_sub(64);
        let lim1 = q1.buf.len().saturating_sub(64);
        let lim2 = q2.buf.len().saturating_sub(64);
        let lim3 = q3.buf.len().saturating_sub(64);
        let safe_q =
            q0.buf.len() >= 64 && q1.buf.len() >= 64 && q2.buf.len() >= 64 && q3.buf.len() >= 64;

        if safe_q {
            while i0 < q0.range.end && i1 < q1.range.end && i2 < q2.range.end && i3 < q3.range.end {
                let mut p0 = self.row_out_offsets[i0] as usize - q0.base;
                let mut p1 = self.row_out_offsets[i1] as usize - q1.base;
                let mut p2 = self.row_out_offsets[i2] as usize - q2.base;
                let mut p3 = self.row_out_offsets[i3] as usize - q3.base;
                let e_out0 = self.row_out_offsets[i0 + 1] as usize - q0.base;
                let e_out1 = self.row_out_offsets[i1 + 1] as usize - q1.base;
                let e_out2 = self.row_out_offsets[i2 + 1] as usize - q2.base;
                let e_out3 = self.row_out_offsets[i3 + 1] as usize - q3.base;

                if e_out0 > lim0 || e_out1 > lim1 || e_out2 > lim2 || e_out3 > lim3 {
                    break;
                }

                // 1. Copy 4 prefixes in parallel.
                p0 += self.copy_prefix_simd(simd, i0, &mut q0.buf[p0..]);
                p1 += self.copy_prefix_simd(simd, i1, &mut q1.buf[p1..]);
                p2 += self.copy_prefix_simd(simd, i2, &mut q2.buf[p2..]);
                p3 += self.copy_prefix_simd(simd, i3, &mut q3.buf[p3..]);

                // 2. Lockstep 4-way token-interleaved decode with fixed-stride tables.
                let mut c0 = self.row_payload_offsets[i0] as usize;
                let ce0 = self.row_payload_offsets[i0 + 1] as usize;
                let mut c1 = self.row_payload_offsets[i1] as usize;
                let ce1 = self.row_payload_offsets[i1 + 1] as usize;
                let mut c2 = self.row_payload_offsets[i2] as usize;
                let ce2 = self.row_payload_offsets[i2 + 1] as usize;
                let mut c3 = self.row_payload_offsets[i3] as usize;
                let ce3 = self.row_payload_offsets[i3 + 1] as usize;

                if is_u8 {
                    if let Ok(lens256) = <&[u8; 256]>::try_from(&lens[..256]) {
                        if stride16 {
                            if let Ok(tbl) =
                                <&[[u8; 16]; 256]>::try_from(&self.sym_dict.table16[..256])
                            {
                                while c0 < ce0 && c1 < ce1 && c2 < ce2 && c3 < ce3 {
                                    let x0 = usize::from(pay[c0]);
                                    let x1 = usize::from(pay[c1]);
                                    let x2 = usize::from(pay[c2]);
                                    let x3 = usize::from(pay[c3]);
                                    u8x16::from_slice(simd, &tbl[x0])
                                        .store_slice(&mut q0.buf[p0..p0 + 16]);
                                    u8x16::from_slice(simd, &tbl[x1])
                                        .store_slice(&mut q1.buf[p1..p1 + 16]);
                                    u8x16::from_slice(simd, &tbl[x2])
                                        .store_slice(&mut q2.buf[p2..p2 + 16]);
                                    u8x16::from_slice(simd, &tbl[x3])
                                        .store_slice(&mut q3.buf[p3..p3 + 16]);
                                    p0 += usize::from(lens256[x0]);
                                    p1 += usize::from(lens256[x1]);
                                    p2 += usize::from(lens256[x2]);
                                    p3 += usize::from(lens256[x3]);
                                    c0 += 1;
                                    c1 += 1;
                                    c2 += 1;
                                    c3 += 1;
                                }
                                finish_u8_16(simd, &pay[c0..ce0], tbl, lens256, &mut q0.buf[p0..]);
                                finish_u8_16(simd, &pay[c1..ce1], tbl, lens256, &mut q1.buf[p1..]);
                                finish_u8_16(simd, &pay[c2..ce2], tbl, lens256, &mut q2.buf[p2..]);
                                finish_u8_16(simd, &pay[c3..ce3], tbl, lens256, &mut q3.buf[p3..]);
                            }
                        } else if let Ok(tbl) =
                            <&[[u8; 32]; 256]>::try_from(&self.sym_dict.table32[..256])
                        {
                            while c0 < ce0 && c1 < ce1 && c2 < ce2 && c3 < ce3 {
                                let x0 = usize::from(pay[c0]);
                                let x1 = usize::from(pay[c1]);
                                let x2 = usize::from(pay[c2]);
                                let x3 = usize::from(pay[c3]);
                                u8x32::from_slice(simd, &tbl[x0])
                                    .store_slice(&mut q0.buf[p0..p0 + 32]);
                                u8x32::from_slice(simd, &tbl[x1])
                                    .store_slice(&mut q1.buf[p1..p1 + 32]);
                                u8x32::from_slice(simd, &tbl[x2])
                                    .store_slice(&mut q2.buf[p2..p2 + 32]);
                                u8x32::from_slice(simd, &tbl[x3])
                                    .store_slice(&mut q3.buf[p3..p3 + 32]);
                                p0 += usize::from(lens256[x0]);
                                p1 += usize::from(lens256[x1]);
                                p2 += usize::from(lens256[x2]);
                                p3 += usize::from(lens256[x3]);
                                c0 += 1;
                                c1 += 1;
                                c2 += 1;
                                c3 += 1;
                            }
                            finish_u8_32(simd, &pay[c0..ce0], tbl, lens256, &mut q0.buf[p0..]);
                            finish_u8_32(simd, &pay[c1..ce1], tbl, lens256, &mut q1.buf[p1..]);
                            finish_u8_32(simd, &pay[c2..ce2], tbl, lens256, &mut q2.buf[p2..]);
                            finish_u8_32(simd, &pay[c3..ce3], tbl, lens256, &mut q3.buf[p3..]);
                        }
                    }
                } else if is_u12 {
                    if stride16 {
                        let tbl = &self.sym_dict.table16;
                        while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                            let (a0, b0c) = unpack_u12_pair(pay, c0, cap_mask);
                            let (a1, b1c) = unpack_u12_pair(pay, c1, cap_mask);
                            let (a2, b2c) = unpack_u12_pair(pay, c2, cap_mask);
                            let (a3, b3c) = unpack_u12_pair(pay, c3, cap_mask);
                            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                            p0 += usize::from(lens[a0]);
                            p1 += usize::from(lens[a1]);
                            p2 += usize::from(lens[a2]);
                            p3 += usize::from(lens[a3]);
                            u8x16::from_slice(simd, &tbl[b0c])
                                .store_slice(&mut q0.buf[p0..p0 + 16]);
                            u8x16::from_slice(simd, &tbl[b1c])
                                .store_slice(&mut q1.buf[p1..p1 + 16]);
                            u8x16::from_slice(simd, &tbl[b2c])
                                .store_slice(&mut q2.buf[p2..p2 + 16]);
                            u8x16::from_slice(simd, &tbl[b3c])
                                .store_slice(&mut q3.buf[p3..p3 + 16]);
                            p0 += usize::from(lens[b0c]);
                            p1 += usize::from(lens[b1c]);
                            p2 += usize::from(lens[b2c]);
                            p3 += usize::from(lens[b3c]);
                            c0 += 3;
                            c1 += 3;
                            c2 += 3;
                            c3 += 3;
                        }
                        finish_u12_16(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                        finish_u12_16(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                        finish_u12_16(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                        finish_u12_16(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
                    } else {
                        let tbl = &self.sym_dict.table32;
                        while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                            let (a0, b0c) = unpack_u12_pair(pay, c0, cap_mask);
                            let (a1, b1c) = unpack_u12_pair(pay, c1, cap_mask);
                            let (a2, b2c) = unpack_u12_pair(pay, c2, cap_mask);
                            let (a3, b3c) = unpack_u12_pair(pay, c3, cap_mask);
                            u8x32::from_slice(simd, &tbl[a0]).store_slice(&mut q0.buf[p0..p0 + 32]);
                            u8x32::from_slice(simd, &tbl[a1]).store_slice(&mut q1.buf[p1..p1 + 32]);
                            u8x32::from_slice(simd, &tbl[a2]).store_slice(&mut q2.buf[p2..p2 + 32]);
                            u8x32::from_slice(simd, &tbl[a3]).store_slice(&mut q3.buf[p3..p3 + 32]);
                            p0 += usize::from(lens[a0]);
                            p1 += usize::from(lens[a1]);
                            p2 += usize::from(lens[a2]);
                            p3 += usize::from(lens[a3]);
                            u8x32::from_slice(simd, &tbl[b0c])
                                .store_slice(&mut q0.buf[p0..p0 + 32]);
                            u8x32::from_slice(simd, &tbl[b1c])
                                .store_slice(&mut q1.buf[p1..p1 + 32]);
                            u8x32::from_slice(simd, &tbl[b2c])
                                .store_slice(&mut q2.buf[p2..p2 + 32]);
                            u8x32::from_slice(simd, &tbl[b3c])
                                .store_slice(&mut q3.buf[p3..p3 + 32]);
                            p0 += usize::from(lens[b0c]);
                            p1 += usize::from(lens[b1c]);
                            p2 += usize::from(lens[b2c]);
                            p3 += usize::from(lens[b3c]);
                            c0 += 3;
                            c1 += 3;
                            c2 += 3;
                            c3 += 3;
                        }
                        finish_u12_32(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                        finish_u12_32(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                        finish_u12_32(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                        finish_u12_32(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
                    }
                } else if stride16 {
                    let tbl = &self.sym_dict.table16;
                    while c0 + 1 < ce0 && c1 + 1 < ce1 && c2 + 1 < ce2 && c3 + 1 < ce3 {
                        let x0 = (u16::from_le_bytes([pay[c0], pay[c0 + 1]]) as usize) & cap_mask;
                        let x1 = (u16::from_le_bytes([pay[c1], pay[c1 + 1]]) as usize) & cap_mask;
                        let x2 = (u16::from_le_bytes([pay[c2], pay[c2 + 1]]) as usize) & cap_mask;
                        let x3 = (u16::from_le_bytes([pay[c3], pay[c3 + 1]]) as usize) & cap_mask;
                        u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0.buf[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1.buf[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2.buf[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3.buf[p3..p3 + 16]);
                        p0 += usize::from(lens[x0]);
                        p1 += usize::from(lens[x1]);
                        p2 += usize::from(lens[x2]);
                        p3 += usize::from(lens[x3]);
                        c0 += 2;
                        c1 += 2;
                        c2 += 2;
                        c3 += 2;
                    }
                    finish_u16_16(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                    finish_u16_16(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                    finish_u16_16(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                    finish_u16_16(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
                } else {
                    let tbl = &self.sym_dict.table32;
                    while c0 + 1 < ce0 && c1 + 1 < ce1 && c2 + 1 < ce2 && c3 + 1 < ce3 {
                        let x0 = (u16::from_le_bytes([pay[c0], pay[c0 + 1]]) as usize) & cap_mask;
                        let x1 = (u16::from_le_bytes([pay[c1], pay[c1 + 1]]) as usize) & cap_mask;
                        let x2 = (u16::from_le_bytes([pay[c2], pay[c2 + 1]]) as usize) & cap_mask;
                        let x3 = (u16::from_le_bytes([pay[c3], pay[c3 + 1]]) as usize) & cap_mask;
                        u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0.buf[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1.buf[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2.buf[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3.buf[p3..p3 + 32]);
                        p0 += usize::from(lens[x0]);
                        p1 += usize::from(lens[x1]);
                        p2 += usize::from(lens[x2]);
                        p3 += usize::from(lens[x3]);
                        c0 += 2;
                        c1 += 2;
                        c2 += 2;
                        c3 += 2;
                    }
                    finish_u16_32(simd, &pay[c0..ce0], cap_mask, tbl, lens, &mut q0.buf[p0..]);
                    finish_u16_32(simd, &pay[c1..ce1], cap_mask, tbl, lens, &mut q1.buf[p1..]);
                    finish_u16_32(simd, &pay[c2..ce2], cap_mask, tbl, lens, &mut q2.buf[p2..]);
                    finish_u16_32(simd, &pay[c3..ce3], cap_mask, tbl, lens, &mut q3.buf[p3..]);
                }

                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
        }
        for i in i0..q0.range.end {
            self.decode_prefix_sym_row(simd, i, q0.base, q0.buf);
        }
        for i in i1..q1.range.end {
            self.decode_prefix_sym_row(simd, i, q1.base, q1.buf);
        }
        for i in i2..q2.range.end {
            self.decode_prefix_sym_row(simd, i, q2.base, q2.buf);
        }
        for i in i3..q3.range.end {
            self.decode_prefix_sym_row(simd, i, q3.base, q3.buf);
        }
    }

    #[inline(always)]
    fn decode_prefix_sym_row<S: Simd>(&self, simd: S, r: usize, q_base: usize, q: &mut [u8]) {
        let local = self.row_out_offsets[r] as usize - q_base;
        let plen = self.copy_prefix_simd(simd, r, &mut q[local..]);
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        if ps == pe {
            return;
        }
        let dst = &mut q[local + plen..];
        let comp = &self.payload[ps..pe];
        let rlen = self.row_lens[r] as usize - plen;
        if dst.len() >= rlen + 32 {
            match self.sym_dict.width {
                SymWidth::U8 => {
                    self.sym_dict.decode_u8_single(simd, comp, dst);
                }
                SymWidth::U16 => {
                    self.sym_dict.decode_u16_single(simd, comp, dst);
                }
                SymWidth::BitPacked { bit_width } => {
                    self.sym_dict
                        .decode_bitpacked_single(simd, comp, bit_width, rlen, dst);
                }
            }
        } else {
            self.decode_sym_exact(comp, rlen, dst);
        }
    }

    /// 4-quarter disjoint-slice pure-SIMD Radix decoder with preloaded registers.
    #[inline(always)]
    fn decode_direct_radix_4quarter<S: Simd>(
        &self,
        simd: S,
        [q0, q1, q2, q3]: [Quarter<'_>; 4],
        regs: RadixSimdRegs<S>,
    ) {
        let skel_regs = SkeletonSimdRegs::load(simd, &self.radix.skeleton);
        let (mut i0, mut i1, mut i2, mut i3) = (
            q0.range.start,
            q1.range.start,
            q2.range.start,
            q3.range.start,
        );
        while i0 < q0.range.end && i1 < q1.range.end && i2 < q2.range.end && i3 < q3.range.end {
            self.decode_direct_radix_one(simd, i0, q0.base, q0.buf, regs, skel_regs);
            self.decode_direct_radix_one(simd, i1, q1.base, q1.buf, regs, skel_regs);
            self.decode_direct_radix_one(simd, i2, q2.base, q2.buf, regs, skel_regs);
            self.decode_direct_radix_one(simd, i3, q3.base, q3.buf, regs, skel_regs);
            i0 += 1;
            i1 += 1;
            i2 += 1;
            i3 += 1;
        }
        for i in i0..q0.range.end {
            self.decode_direct_radix_one(simd, i, q0.base, q0.buf, regs, skel_regs);
        }
        for i in i1..q1.range.end {
            self.decode_direct_radix_one(simd, i, q1.base, q1.buf, regs, skel_regs);
        }
        for i in i2..q2.range.end {
            self.decode_direct_radix_one(simd, i, q2.base, q2.buf, regs, skel_regs);
        }
        for i in i3..q3.range.end {
            self.decode_direct_radix_one(simd, i, q3.base, q3.buf, regs, skel_regs);
        }
    }

    #[inline(always)]
    fn decode_direct_radix_one<S: Simd>(
        &self,
        simd: S,
        r: usize,
        q_base: usize,
        q: &mut [u8],
        regs: RadixSimdRegs<S>,
        skel_regs: SkeletonSimdRegs<S>,
    ) {
        let local = self.row_out_offsets[r] as usize - q_base;
        let len = self.row_lens[r] as usize;
        if len == 0 {
            return;
        }
        let mode = self.row_mode(r);
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let dst = &mut q[local..];

        if mode == ResidualMode::SkeletonNibble16 {
            if skel_regs.fast && dst.len() >= 48 && pe - ps >= 16 {
                self.radix.skeleton.decode_32var_simd(
                    simd,
                    &self.payload[ps..pe],
                    regs,
                    skel_regs,
                    dst,
                );
            } else {
                let mut tmp = [0u8; 64];
                self.radix.skeleton.decode_simd(
                    simd,
                    &self.payload[ps..pe],
                    regs.nib_lut,
                    regs.mask_lo,
                    &self.radix.alpha16,
                    &mut tmp,
                );
                dst[..len].copy_from_slice(&tmp[..len]);
            }
        } else if mode == ResidualMode::Nibble16 {
            decode_nibble16_simd(
                simd,
                &self.payload[ps..],
                len,
                regs.nib_lut,
                regs.mask_lo,
                &self.radix.alpha16,
                dst,
            );
        } else if mode == ResidualMode::Radix64 {
            decode_radix64_simd(
                simd,
                &self.payload[ps..],
                pe - ps,
                len,
                regs.r64_lo,
                regs.r64_hi,
                &self.radix.alpha64,
                dst,
            );
        } else if mode == ResidualMode::Raw {
            dst[..len].copy_from_slice(&self.payload[ps..pe]);
        }
    }

    #[inline(always)]
    fn copy_prefix_simd<S: Simd>(&self, simd: S, r: usize, dst: &mut [u8]) -> usize {
        let (plen, a_off) = match self.anchor_mode {
            AnchorMode::Stride8Prefix => (
                usize::from(self.row_prefix_len[r]),
                self.anchor_offsets[r >> 3] as usize,
            ),
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[r];
                if aid == u8::MAX {
                    return 0;
                }
                (
                    usize::from(self.row_prefix_len[r]),
                    self.anchor_offsets[usize::from(aid)] as usize,
                )
            }
            AnchorMode::WholeDict | AnchorMode::Direct => return 0,
        };
        if plen == 0 {
            return 0;
        }
        if plen <= 64 && dst.len() >= 64 {
            u8x32::from_slice(simd, &self.anchor_data[a_off..a_off + 32])
                .store_slice(&mut dst[0..32]);
            if plen > 32 {
                u8x32::from_slice(simd, &self.anchor_data[a_off + 32..a_off + 64])
                    .store_slice(&mut dst[32..64]);
            }
        } else {
            dst[..plen].copy_from_slice(&self.anchor_data[a_off..a_off + plen]);
        }
        plen
    }

    #[inline(always)]
    pub(super) fn decode_row_into<S: Simd>(
        &self,
        simd: S,
        r: usize,
        dst: &mut [u8],
        total_len: usize,
        regs: RadixSimdRegs<S>,
    ) {
        let plen = self.copy_prefix_simd(simd, r, dst);
        let rlen = total_len - plen;
        let mode = self.row_mode(r);
        if mode == ResidualMode::Empty || rlen == 0 {
            return;
        }
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let comp = &self.payload[ps..pe];
        let rdst = &mut dst[plen..];

        match mode {
            ResidualMode::Raw => {
                rdst[..rlen].copy_from_slice(comp);
            }
            ResidualMode::Nibble16 => {
                decode_nibble16_simd(
                    simd,
                    &self.payload[ps..],
                    rlen,
                    regs.nib_lut,
                    regs.mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            }
            ResidualMode::SkeletonNibble16 => {
                self.radix.skeleton.decode_simd(
                    simd,
                    comp,
                    regs.nib_lut,
                    regs.mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            }
            ResidualMode::Radix64 => {
                decode_radix64_simd(
                    simd,
                    &self.payload[ps..],
                    pe - ps,
                    rlen,
                    regs.r64_lo,
                    regs.r64_hi,
                    &self.radix.alpha64,
                    rdst,
                );
            }
            ResidualMode::Sym | ResidualMode::Empty => {
                if rdst.len() >= rlen + 32 {
                    match self.sym_dict.width {
                        SymWidth::U8 => {
                            self.sym_dict.decode_u8_single(simd, comp, rdst);
                        }
                        SymWidth::U16 => {
                            self.sym_dict.decode_u16_single(simd, comp, rdst);
                        }
                        SymWidth::BitPacked { bit_width } => {
                            self.sym_dict
                                .decode_bitpacked_single(simd, comp, bit_width, rlen, rdst);
                        }
                    }
                } else {
                    self.decode_sym_exact(comp, rlen, rdst);
                }
            }
        }
    }

    #[inline(always)]
    fn decode_sym_exact(&self, comp: &[u8], rlen: usize, dst: &mut [u8]) {
        let mut pos = 0usize;
        match self.sym_dict.width {
            SymWidth::U8 => {
                for &c in comp {
                    let phrase = self.sym_dict.phrase(usize::from(c));
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let phrase = self.sym_dict.phrase(usize::from(u16::from_le_bytes(*pair)));
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let bw = usize::from(bit_width);
                let mask = (1u64 << bw) - 1;
                let mut bi = 0usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                while pos < rlen {
                    while bits < bw && bi < comp.len() {
                        bit_buf |= u64::from(comp[bi]) << bits;
                        bits += 8;
                        bi += 1;
                    }
                    let idx = (bit_buf & mask) as usize;
                    bit_buf >>= bw;
                    bits -= bw;
                    let phrase = self.sym_dict.phrase(idx);
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                }
            }
        }
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    #[inline(always)]
    fn copy_prefix_fast(&self, r: usize, dst: &mut [u8]) -> usize {
        let (plen, a_off) = match self.anchor_mode {
            AnchorMode::Direct | AnchorMode::WholeDict => return 0,
            AnchorMode::Stride8Prefix => (
                usize::from(self.row_prefix_len[r]),
                self.anchor_offsets[r >> 3] as usize,
            ),
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[r];
                if aid == u8::MAX {
                    return 0;
                }
                (
                    usize::from(self.row_prefix_len[r]),
                    self.anchor_offsets[usize::from(aid)] as usize,
                )
            }
        };
        if plen == 0 {
            return 0;
        }
        copy_padded_slice(&self.anchor_data[a_off..], plen, dst);
        plen
    }

    #[inline(always)]
    fn decode_radix_ra(
        &self,
        mode: ResidualMode,
        ps: usize,
        pe: usize,
        rlen: usize,
        rdst: &mut [u8],
    ) {
        dispatch!(Level::new(), simd => {
            if mode == ResidualMode::SkeletonNibble16 {
                let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
                let mask_lo = u8x16::splat(simd, 0x0F);
                self.radix.skeleton.decode_simd(
                    simd,
                    &self.payload[ps..pe],
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            } else if mode == ResidualMode::Nibble16 {
                let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
                let mask_lo = u8x16::splat(simd, 0x0F);
                decode_nibble16_simd(
                    simd,
                    &self.payload[ps..],
                    rlen,
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            } else if mode == ResidualMode::Radix64 {
                let r64_lo = u8x32::from_slice(simd, &self.radix.alpha64[0..32]);
                let r64_hi = u8x32::from_slice(simd, &self.radix.alpha64[32..64]);
                decode_radix64_simd(
                    simd,
                    &self.payload[ps..],
                    pe - ps,
                    rlen,
                    r64_lo,
                    r64_hi,
                    &self.radix.alpha64,
                    rdst,
                );
            }
        });
    }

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
        // Ultra-fast 1-hop Direct+Sym path: zero `row_lens` load, zero `row_modes` load.
        if self.anchor_mode == AnchorMode::Direct
            && self.uniform_mode == Some(ResidualMode::Sym)
            && self.sym_dict.ra_self_delimited()
        {
            let ps = self.row_payload_offsets[row_id] as usize;
            let pe = self.row_payload_offsets[row_id + 1] as usize;
            return self.sym_dict.decode_ra_slice(&self.payload[ps..pe], 0, dst);
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                let len = e - s;
                copy_padded_slice(&self.anchor_data[s..], len, dst);
                return len;
            }
            return 0;
        }
        let total_len = self.row_lens[row_id] as usize;
        if total_len == 0 {
            return 0;
        }
        let plen = if self.anchor_mode == AnchorMode::Direct {
            0
        } else {
            self.copy_prefix_fast(row_id, dst)
        };
        let rlen = total_len - plen;
        if rlen == 0 {
            return total_len;
        }
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];
        let rdst = &mut dst[plen..];

        if mode == ResidualMode::Sym {
            self.sym_dict.decode_ra_slice(comp, rlen, rdst);
        } else if mode == ResidualMode::Raw {
            rdst[..rlen].copy_from_slice(comp);
        } else if mode != ResidualMode::Empty {
            self.decode_radix_ra(mode, ps, pe, rlen, rdst);
        }
        total_len
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        if self.anchor_mode == AnchorMode::WholeDict {
            out.clear();
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                out.extend_from_slice(&self.anchor_data[s..e]);
            }
            return;
        }
        let total_len = self.row_lens[row_id] as usize;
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
