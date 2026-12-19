use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use super::fixed_stride::{
    clean_radix_const_res_len, scan_fixed_stride_groups_with, scan_fixed_stride_groups_with_simd,
    scan_fixed_stride_skeleton_u128,
};
use super::{alphabet_covers_ci, fill_cp_res_lens, fold_alphabet_needle, unpack_radix_cp_spans};
use crate::codecs::radix::{
    Alphabet64, NibbleNeedleSimd, NibbleSimdRegisters, Radix64NeedleSimd, Radix64SimdRegisters,
    Radix64Unpack, SkeletonContainsPlan, decode_nibble16_simd, decode_radix64_simd,
    nibble16_compressed_contains_simd,
};
use crate::errors::FrseError;
use crate::page::filter::scan::{
    FramedScan, LenRange, has_prefix_needle_overlap, with_query_scratch,
};
use crate::page::repr::{ParsedRadixMeta, RadixGroupCtx};
use crate::util::bitmap::pack_mask64_u8x16;
use crate::util::bytes::{PreparedSubstring, SimdSubstringScanner};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{SIMD_SLOP, padded_tail_copy};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{FastDivU32, narrow};

/// True iff `needle` can neither occur inside nor straddle `const_prefix`,
/// so `contains(prefix + body, needle) == contains(body, needle)`.
#[inline]
pub(in crate::page::filter) fn can_use_direct_radix_contains(
    cp: &[u8],
    needle: &[u8],
    ignore_ascii_case: bool,
) -> bool {
    cp.is_empty() || !has_prefix_needle_overlap(cp, needle, ignore_ascii_case)
}

#[inline(always)]
pub(super) fn unpack_direct_radix_res_lens<'a>(
    ctx: RadixGroupCtx<'_>,
    glen: usize,
    rlen_buf: &'a [u32; PACKED_GROUP_SIZE],
    res_lens: &'a mut [u32; PACKED_GROUP_SIZE],
) -> &'a [u32; PACKED_GROUP_SIZE] {
    if ctx.cp_len() == 0 {
        rlen_buf
    } else {
        fill_cp_res_lens(ctx.cp_len(), &rlen_buf[..glen], res_lens);
        res_lens
    }
}

/// Scan a single L1-hot group buffer of decoded rows with one flat SIMD substring search,
/// rejecting matches that straddle row boundaries.
#[inline(always)]
fn scan_tiled_group_contains(
    group_buf: &[u8],
    total_len: usize,
    nlen: usize,
    spans: &[(u8, usize, usize)],
    mut find_next: impl FnMut(&[u8]) -> Option<usize>,
) -> u64 {
    let mut bits = 0u64;
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos + nlen <= total_len {
        let Some(rel) = find_next(&group_buf[pos..total_len]) else {
            break;
        };
        let abs_off = pos + rel;
        while idx < spans.len() && spans[idx].2 <= abs_off {
            idx += 1;
        }
        if idx >= spans.len() {
            break;
        }
        let (lane, _, row_end) = spans[idx];
        if abs_off + nlen <= row_end {
            bits |= 1u64 << lane;
        }
        pos = row_end;
        idx += 1;
    }
    bits
}

/// Decode one clean `Radix64` row via `decode_radix64_simd`, using a 96-byte zero-padded stack
/// copy only when `span.start + SIMD_SLOP > payload.len()` so SIMD loads never fall back to scalar.
#[inline(always)]
fn decode_radix64_row_simd<S: Simd>(
    payload: &[u8],
    span: Range<usize>,
    res_len: usize,
    r64_regs: Radix64SimdRegisters<S>,
    alphabet: &Alphabet64,
    dst: &mut [u8],
) {
    if span.start + SIMD_SLOP <= payload.len() {
        decode_radix64_simd(payload, span, res_len, r64_regs, alphabet, dst);
    } else {
        let len = span.len();
        let padded = padded_tail_copy::<96>(&payload[span]);
        decode_radix64_simd(&padded, 0..len, res_len, r64_regs, alphabet, dst);
    }
}

#[inline(always)]
fn decode_radix64_group_into_buf<S: fearless_simd::Simd>(
    payload: &[u8],
    r64_regs: Radix64SimdRegisters<S>,
    alphabet: &Alphabet64,
    (mut active, rlen_buf, rspans): (
        u64,
        &[u32; PACKED_GROUP_SIZE],
        &[(u32, u32); PACKED_GROUP_SIZE],
    ),
    (row_spans, group_buf): (&mut [(u8, usize, usize); PACKED_GROUP_SIZE], &mut Vec<u8>),
) -> (usize, usize) {
    let (mut count, mut total_len) = (0usize, 0usize);
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let rlen = rlen_buf[lane] as usize;
        let (ps, pe) = (rspans[lane].0 as usize, rspans[lane].1 as usize);
        if ps >= pe {
            continue;
        }
        if group_buf.len() < total_len + rlen + SIMD_SLOP {
            group_buf.resize(total_len + rlen + SIMD_SLOP, 0);
        }
        decode_radix64_row_simd(
            payload,
            ps..pe,
            rlen,
            r64_regs,
            alphabet,
            &mut group_buf[total_len..],
        );
        row_spans[count] = (
            u8::try_from(lane).expect("lane < PACKED_GROUP_SIZE (64)"),
            total_len,
            total_len + rlen,
        );
        count += 1;
        total_len += rlen;
    }
    (count, total_len)
}

/// Inline byte-slice equality avoiding libc `memcmp` call/stub overhead for packed radix rows.
impl FramedScan<'_> {
    #[inline(always)]
    fn scan_direct_radix_clean_rows_inner(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_res_len: u32,
        out: &mut [u64],
        mut check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
    ) {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let lens_ref =
                unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let rlen = lens_ref[lane];
                let (ps, pe) = spans[lane];
                if rlen >= min_res_len
                    && ps < pe
                    && check_clean_row(rlen as usize, (ps as usize, pe as usize))
                {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    }

    /// Shared outer group + active-lane loop for compressed-domain `Direct + Radix` `contains`
    /// kernels (`Nibble16`, `SkeletonNibble16`, `Radix64`), supporting optional non-overlapping
    /// `const_prefix`.
    #[inline(never)]
    fn scan_direct_radix_clean_rows(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_res_len: u32,
        out: &mut [u64],
        check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
    ) {
        self.scan_direct_radix_clean_rows_inner(ctx, lens, min_res_len, out, check_clean_row);
    }

    #[inline(never)]
    fn scan_direct_radix_clean_rows_simd<S: Simd>(
        self,
        simd: S,
        (ctx, lens, min_res_len): (RadixGroupCtx<'_>, IndexedPackedU32<'_>, u32),
        out: &mut [u64],
        check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                self.scan_direct_radix_clean_rows_inner(
                    ctx,
                    lens,
                    min_res_len,
                    out,
                    check_clean_row,
                );
            },
        );
    }

    /// Whole-buffer 64B-unrolled SIMD prefilter over a clean, fixed-stride `Nibble16` payload
    /// (`needle.len() >= 3`, `selection_mask.is_none()`), avoiding per-row SIMD setup, `ROW_LENS`
    /// unpacking, and `compute_group_spans`.
    #[inline(never)]
    fn scan_nibble16_flat_const_len<S: Simd>(
        self,
        simd: S,
        (ctx, step): (RadixGroupCtx<'_>, usize),
        needle_simd: &NibbleNeedleSimd<S>,
        mut verify_row: impl FnMut(&[u8]) -> bool,
        out: &mut [u64],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let g_range = self.scope.group_range();
                let (g_start, g_end) = (g_range.start, g_range.end);
                if g_start >= g_end {
                    return;
                }
                let base_row = g_start * PACKED_GROUP_SIZE;
                let end_row = (g_end * PACKED_GROUP_SIZE).min(self.fp.num_rows() as usize);
                let num_rows = end_row.saturating_sub(base_row);
                if num_rows == 0 {
                    return;
                }
                let byte_start = ctx.radix_view.group_packed_offset(g_start);
                let byte_end = byte_start + num_rows * step;
                let payload = ctx.radix_view.payload;
                let step_div = FastDivU32::new(narrow(step));
                let mut pos = byte_start;
                while pos < byte_end {
                    let Some(rel) = needle_simd.find_candidate_byte(simd, &payload[pos..byte_end])
                    else {
                        break;
                    };
                    let abs_off = pos + rel;
                    let local_row = step_div.div_usize(abs_off - byte_start);
                    let row_start = byte_start + local_row * step;
                    let row_end = row_start + step;
                    let row_idx = base_row + local_row;
                    let g = row_idx / PACKED_GROUP_SIZE;
                    let lane = row_idx % PACKED_GROUP_SIZE;
                    if ((self.active_word(g) >> lane) & 1) != 0
                        && verify_row(&payload[row_start..row_end])
                    {
                        out[g - g_start] |= 1u64 << lane;
                    }
                    pos = row_end;
                }
            },
        );
    }

    fn filter_contains_direct_nibble16_ci_decode(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        (min_len, clean_const): (u32, Option<(usize, usize)>),
        (alphabet, needle): (&crate::codecs::radix::Alphabet16, &[u8]),
        out: &mut [u64],
    ) {
        let finder = PreparedSubstring::<true>::new(needle);
        dispatch!(Level::new(), simd => {
            let regs = NibbleSimdRegisters::load(simd, alphabet);
            let scanner = finder.scanner(simd);
            let mut row_buf = Vec::new();
            if let Some((res_len, step)) = clean_const {
                if res_len < needle.len() {
                    return;
                }
                row_buf.resize(res_len + 32, 0);
                scan_fixed_stride_groups_with_simd(simd, self, ctx, step, out, |row| {
                    decode_nibble16_simd(simd, row, res_len, regs, &mut row_buf);
                    scanner.contains(&row_buf[..res_len])
                });
            } else {
                self.scan_direct_radix_clean_rows_simd(
                    simd,
                    (ctx, lens, min_len),
                    out,
                    |rlen, (ps, _pe)| {
                        if row_buf.len() < rlen + 32 {
                            row_buf.resize(rlen + 32, 0);
                        }
                        decode_nibble16_simd(
                            simd,
                            &ctx.radix_view.payload[ps..],
                            rlen,
                            regs,
                            &mut row_buf,
                        );
                        scanner.contains(&row_buf[..rlen])
                    },
                );
            }
        });
    }

    fn filter_contains_direct_nibble16<const IGNORE_ASCII_CASE: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_len: u32,
        needle: &[u8],
        out: &mut [u64],
    ) {
        let ParsedRadixMeta::Nibble16 { alphabet } = ctx.meta else {
            unreachable!("filter_contains_direct_nibble16 requires Nibble16");
        };
        let clean_const = clean_radix_const_res_len(ctx, lens);
        let mut folded = Vec::new();
        if let Some(target) =
            fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded)
        {
            if let Some((res_len, step)) = clean_const {
                if res_len < target.len() {
                    return;
                }
                dispatch!(Level::new(), simd => {
                    let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet);
                    if target.len() >= 3 && self.scope.selection_mask.is_none() {
                        self.scan_nibble16_flat_const_len(
                            simd,
                            (ctx, step),
                            &needle_simd,
                            |row| needle_simd.verify_row(simd, row, res_len, target, alphabet),
                            out,
                        );
                    } else {
                        scan_fixed_stride_groups_with_simd(simd, self, ctx, step, out, |row| {
                            nibble16_compressed_contains_simd(
                                simd,
                                row,
                                res_len,
                                target,
                                alphabet,
                                &needle_simd,
                            )
                        });
                    }
                });
                return;
            }
            dispatch!(Level::new(), simd => {
                let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet);
                self.scan_direct_radix_clean_rows_simd(
                    simd,
                    (ctx, lens, min_len),
                    out,
                    |rlen, (ps, pe)| {
                        nibble16_compressed_contains_simd(
                            simd,
                            &ctx.radix_view.payload[ps..pe],
                            rlen,
                            target,
                            alphabet,
                            &needle_simd,
                        )
                    },
                );
            });
        } else if IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle) {
            self.filter_contains_direct_nibble16_ci_decode(
                ctx,
                lens,
                (min_len, clean_const),
                (alphabet, needle),
                out,
            );
        }
    }

    /// Whole-buffer 64B-unrolled 4-phase packed-byte SIMD prefilter over clean, fixed-stride
    /// `Radix64` pages (`target.len() >= 3`, any `res_len`, `selection_mask.is_none()`).
    ///
    /// Scans the raw compressed bytes directly without unpacking 6-bit digits, decoding only rows
    /// with a 2-byte phase hit.
    fn scan_radix64_packed_flat_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        (res_len, step): (usize, usize),
        (alphabet, target, finder): (&Alphabet64, &[u8], PreparedSubstring<'_, false>),
        out: &mut [u64],
    ) {
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        if g_start >= g_end {
            return;
        }
        let base_row = g_start * PACKED_GROUP_SIZE;
        let end_row = (g_end * PACKED_GROUP_SIZE).min(self.fp.num_rows() as usize);
        let num_rows = end_row.saturating_sub(base_row);
        if num_rows == 0 {
            return;
        }
        let byte_start = ctx.radix_view.group_packed_offset(g_start);
        let payload = &ctx.radix_view.payload[byte_start..byte_start + num_rows * step];
        let step_div = FastDivU32::new(narrow(step));
        with_query_scratch(
            |s| &s.decode_buf,
            |row_buf| {
                let need = res_len + SIMD_SLOP;
                if row_buf.len() < need {
                    row_buf.resize(need, 0);
                }
                dispatch!(Level::new(), simd => {
                    let needle_simd = Radix64NeedleSimd::prepare(simd, target, alphabet);
                    let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
                    let scanner = finder.scanner(simd);
                    let mut pos = 0usize;
                    while pos < payload.len() {
                        let Some(rel) = needle_simd.find_candidate_byte(simd, &payload[pos..]) else {
                            break;
                        };
                        let abs_off = pos + rel;
                        let local_row = step_div.div_usize(abs_off);
                        let row_start = local_row * step;
                        let row_end = row_start + step;
                        let row_idx = base_row + local_row;
                        let g = row_idx / PACKED_GROUP_SIZE;
                        let lane = row_idx % PACKED_GROUP_SIZE;
                        if ((self.active_word(g) >> lane) & 1) != 0 {
                            decode_radix64_row_simd(
                                payload,
                                row_start..row_end,
                                res_len,
                                r64_regs,
                                alphabet,
                                row_buf,
                            );
                            if scanner.contains(&row_buf[..res_len]) {
                                out[g - g_start] |= 1u64 << lane;
                            }
                        }
                        pos = row_end;
                    }
                });
            },
        );
    }

    /// Register-only 6-bit digit SIMD scan for 2-byte needles on clean `res_len % 4 == 0` `Radix64`
    /// pages (exact 2-digit match with zero false positives).
    fn scan_radix64_len2_flat_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        (res_len, step): (usize, usize),
        (alphabet, target, finder): (&Alphabet64, &[u8], PreparedSubstring<'_, false>),
        out: &mut [u64],
    ) {
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        if g_start >= g_end {
            return;
        }
        let base_row = g_start * PACKED_GROUP_SIZE;
        let end_row = (g_end * PACKED_GROUP_SIZE).min(self.fp.num_rows() as usize);
        let num_rows = end_row.saturating_sub(base_row);
        if num_rows == 0 {
            return;
        }
        let byte_start = ctx.radix_view.group_packed_offset(g_start);
        let payload = &ctx.radix_view.payload[byte_start..byte_start + num_rows * step];
        let d0_byte = alphabet.inverse()[usize::from(target[0])];
        let d1_byte = alphabet.inverse()[usize::from(target[1])];
        let res_len_div = FastDivU32::new(narrow(res_len));
        with_query_scratch(
            |s| &s.decode_buf,
            |row_buf| {
                let need = res_len + SIMD_SLOP;
                if row_buf.len() < need {
                    row_buf.resize(need, 0);
                }
                dispatch!(Level::new(), simd => {
                    self.scan_radix64_len2_flat_const_len_simd(
                        simd,
                        (payload, base_row, g_start, num_rows, res_len, step),
                        (d0_byte, d1_byte, res_len_div),
                        (alphabet, &finder.scanner(simd), row_buf),
                        out,
                    );
                });
            },
        );
    }

    #[inline(always)]
    fn scan_radix64_len2_flat_const_len_simd<S: Simd>(
        self,
        simd: S,
        (payload, base_row, g_start, num_rows, res_len, step): (
            &[u8],
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        (d0_byte, d1_byte, res_len_div): (u8, u8, FastDivU32),
        (alphabet, scanner, row_buf): (&Alphabet64, &SimdSubstringScanner<'_, S, false>, &mut [u8]),
        out: &mut [u64],
    ) {
        let unpack = Radix64Unpack::new(simd);
        let vd0 = u8x16::splat(simd, d0_byte);
        let vd1 = u8x16::splat(simd, d1_byte);
        let mut p = 0usize;
        if payload.len() >= 64 {
            let mut c0 = unpack.indices(&payload[0..16]);
            while p + 64 <= payload.len() {
                let c1 = unpack.indices(&payload[p + 12..p + 28]);
                let c2 = unpack.indices(&payload[p + 24..p + 40]);
                let c3 = unpack.indices(&payload[p + 36..p + 52]);
                let c4 = unpack.indices(&payload[p + 48..p + 64]);
                let m0 = c0.simd_eq(vd0) & c0.slide::<1>(c1).simd_eq(vd1);
                let m1 = c1.simd_eq(vd0) & c1.slide::<1>(c2).simd_eq(vd1);
                let m2 = c2.simd_eq(vd0) & c2.slide::<1>(c3).simd_eq(vd1);
                let m3 = c3.simd_eq(vd0) & c3.slide::<1>(c4).simd_eq(vd1);
                if ((m0 | m1) | (m2 | m3)).any_true() {
                    let mask = pack_mask64_u8x16(simd, m0, m1, m2, m3);
                    self.verify_radix64_digit_block(
                        simd,
                        (payload, (p / 3) * 4, base_row, g_start, res_len, step),
                        (mask, res_len_div),
                        (alphabet, scanner, row_buf),
                        out,
                    );
                }
                c0 = c4;
                p += 48;
            }
        }
        let tail_start_row = res_len_div.div_usize((p / 3) * 4);
        if tail_start_row < num_rows {
            let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
            for local_row in tail_start_row..num_rows {
                let row_idx = base_row + local_row;
                let g = row_idx / PACKED_GROUP_SIZE;
                let lane = row_idx % PACKED_GROUP_SIZE;
                if ((self.active_word(g) >> lane) & 1) == 0 {
                    continue;
                }
                let s = local_row * step;
                decode_radix64_row_simd(payload, s..s + step, res_len, r64_regs, alphabet, row_buf);
                if scanner.contains(&row_buf[..res_len]) {
                    out[g - g_start] |= 1u64 << lane;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn verify_radix64_digit_block<S: Simd>(
        self,
        simd: S,
        (payload, base_digit, base_row, g_start, res_len, step): (
            &[u8],
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        (mut bits, res_len_div): (u64, FastDivU32),
        (alphabet, scanner, row_buf): (&Alphabet64, &SimdSubstringScanner<'_, S, false>, &mut [u8]),
        out: &mut [u64],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
                let mut last_row: Option<usize> = None;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let digit_idx = base_digit + bit;
                    let local_row = res_len_div.div_usize(digit_idx);
                    if last_row == Some(local_row) {
                        continue;
                    }
                    last_row = Some(local_row);
                    let row_idx = base_row + local_row;
                    let g = row_idx / PACKED_GROUP_SIZE;
                    let lane = row_idx % PACKED_GROUP_SIZE;
                    if ((self.active_word(g) >> lane) & 1) == 0 {
                        continue;
                    }
                    let s = local_row * step;
                    decode_radix64_row_simd(
                        payload,
                        s..s + step,
                        res_len,
                        r64_regs,
                        alphabet,
                        row_buf,
                    );
                    if scanner.contains(&row_buf[..res_len]) {
                        out[g - g_start] |= 1u64 << lane;
                    }
                }
            },
        );
    }

    fn filter_contains_direct_radix64<const IGNORE_ASCII_CASE: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_len: u32,
        needle: &[u8],
        out: &mut [u64],
    ) {
        let ParsedRadixMeta::Radix64 { alphabet } = ctx.meta else {
            unreachable!("filter_contains_direct_radix64 requires Radix64");
        };
        let clean_const = clean_radix_const_res_len(ctx, lens);
        let mut folded = Vec::new();
        if let Some(target) =
            fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded)
        {
            let finder = PreparedSubstring::<false>::new(target);
            if let Some((res_len, step)) = clean_const {
                if res_len < target.len() {
                    return;
                }
                if target.len() >= 3 && self.scope.selection_mask.is_none() {
                    self.scan_radix64_packed_flat_const_len(
                        ctx,
                        (res_len, step),
                        (alphabet, target, finder),
                        out,
                    );
                    return;
                }
                if target.len() == 2
                    && res_len.is_multiple_of(4)
                    && self.scope.selection_mask.is_none()
                {
                    self.scan_radix64_len2_flat_const_len(
                        ctx,
                        (res_len, step),
                        (alphabet, target, finder),
                        out,
                    );
                    return;
                }
                self.scan_radix64_simd_contains_const_len(
                    ctx,
                    (res_len, step, target.len()),
                    (alphabet, finder),
                    out,
                );
                return;
            }
            self.scan_radix64_simd_contains(ctx, lens, min_len, (alphabet, finder), out);
        } else if IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle) {
            let finder = PreparedSubstring::<true>::new(needle);
            if let Some((res_len, step)) = clean_const {
                if res_len < needle.len() {
                    return;
                }
                self.scan_radix64_simd_contains_const_len(
                    ctx,
                    (res_len, step, needle.len()),
                    (alphabet, finder),
                    out,
                );
                return;
            }
            self.scan_radix64_simd_contains(ctx, lens, min_len, (alphabet, finder), out);
        }
    }

    fn scan_radix64_simd_contains_const_len<const CI: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        (res_len, step, nlen): (usize, usize, usize),
        (alphabet, finder): (&Alphabet64, PreparedSubstring<'_, CI>),
        out: &mut [u64],
    ) {
        let payload = ctx.radix_view.payload;
        with_query_scratch(
            |s| &s.decode_buf,
            |group_buf| {
                let need = PACKED_GROUP_SIZE * res_len + SIMD_SLOP;
                if group_buf.len() < need {
                    group_buf.resize(need, 0);
                }
                dispatch!(Level::new(), simd => {
                    let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
                    let scanner = finder.scanner(simd);
                    let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
                    for (g, out_word) in self.groups(out) {
                        let mut active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let base = ctx.radix_view.group_packed_offset(g);
                        let (mut count, mut total_len) = (0usize, 0usize);
                        while active != 0 {
                            let lane = active.trailing_zeros() as usize;
                            active &= active - 1;
                            let ps = base + lane * step;
                            let pe = ps + step;
                            decode_radix64_row_simd(
                                payload,
                                ps..pe,
                                res_len,
                                r64_regs,
                                alphabet,
                                &mut group_buf[total_len..],
                            );
                            row_spans[count] = (
                                u8::try_from(lane).expect("lane < PACKED_GROUP_SIZE (64)"),
                                total_len,
                                total_len + res_len,
                            );
                            count += 1;
                            total_len += res_len;
                        }
                        *out_word = scan_tiled_group_contains(
                            group_buf,
                            total_len,
                            nlen,
                            &row_spans[..count],
                            |s| scanner.find(s),
                        );
                    }
                });
            },
        );
    }

    fn scan_radix64_simd_contains<const CI: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_len: u32,
        (alphabet, finder): (&Alphabet64, PreparedSubstring<'_, CI>),
        out: &mut [u64],
    ) {
        let nlen = min_len as usize;
        let len_range = LenRange {
            min: min_len,
            max_incl: u32::MAX,
        };
        with_query_scratch(
            |s| &s.decode_buf,
            |group_buf| {
                dispatch!(Level::new(), simd => {
                    let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
                    let scanner = finder.scanner(simd);
                    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
                    let mut rspans = [(0u32, 0u32); PACKED_GROUP_SIZE];
                    let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
                    for (g, out_word) in self.groups(out) {
                        let mut active = self.active_word(g)
                            & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
                        if active == 0 {
                            continue;
                        }
                        let glen = lens.unpack_group(g, &mut rlen_buf);
                        let lens_ref =
                            unpack_direct_radix_res_lens(ctx, glen, &rlen_buf, &mut res_lens);
                        active = len_range.filter_active(active, lens_ref);
                        if active == 0 {
                            continue;
                        }
                        ctx.compute_group_spans(g, lens_ref, &mut rspans);
                        let (count, total_len) = decode_radix64_group_into_buf(
                            ctx.radix_view.payload,
                            r64_regs,
                            alphabet,
                            (active, lens_ref, &rspans),
                            (&mut row_spans, group_buf),
                        );
                        *out_word = scan_tiled_group_contains(
                            group_buf,
                            total_len,
                            nlen,
                            &row_spans[..count],
                            |s| scanner.find(s),
                        );
                    }
                });
            },
        );
    }

    fn fill_all_clean_radix_rows(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        out: &mut [u64],
    ) {
        let cp_len = ctx.cp_len() as usize;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            active &= !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if (rlen_buf[lane] as usize) > cp_len {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    }

    fn scan_direct_skeleton_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        (step, var_len): (usize, usize),
        (alphabet, plan, simd_needle): (
            &crate::codecs::radix::Alphabet16,
            &SkeletonContainsPlan,
            Option<&[u8]>,
        ),
        out: &mut [u64],
    ) {
        if let Some(target) = simd_needle {
            dispatch!(Level::new(), simd => {
                let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet);
                if target.len() >= 3 && self.scope.selection_mask.is_none() {
                    self.scan_nibble16_flat_const_len(
                        simd,
                        (ctx, step),
                        &needle_simd,
                        |row| plan.matches_packed(row),
                        out,
                    );
                } else {
                    scan_fixed_stride_groups_with(self, ctx, step, out, |row| {
                        nibble16_compressed_contains_simd(
                            simd,
                            row,
                            var_len,
                            target,
                            alphabet,
                            &needle_simd,
                        ) && plan.matches_packed(row)
                    });
                }
            });
            return;
        }
        if step == 16
            && let Some(pairs) = plan.exact_u128_pairs()
        {
            scan_fixed_stride_skeleton_u128(self, ctx, pairs, out);
            return;
        }
        scan_fixed_stride_groups_with(self, ctx, step, out, |row| plan.matches_packed(row));
    }

    fn filter_contains_direct_skeleton<const IGNORE_ASCII_CASE: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        needle: &[u8],
        out: &mut [u64],
    ) {
        let ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } = ctx.meta else {
            unreachable!("filter_contains_direct_skeleton requires SkeletonNibble16");
        };
        let plan = SkeletonContainsPlan::build::<IGNORE_ASCII_CASE>(skeleton, alphabet, needle);
        let clean_const = clean_radix_const_res_len(ctx, lens)
            .filter(|&(res_len, _)| res_len == usize::from(skeleton.total_len()));
        match plan {
            SkeletonContainsPlan::NoneClean => return,
            SkeletonContainsPlan::AllClean => {
                if clean_const.is_some() {
                    self.fill_all_active(out);
                } else {
                    self.fill_all_clean_radix_rows(ctx, lens, out);
                }
                return;
            }
            SkeletonContainsPlan::ExactU128(_)
            | SkeletonContainsPlan::ExactNibbles { .. }
            | SkeletonContainsPlan::MaskNibbles { .. } => {}
        }
        let has_delim = needle
            .iter()
            .any(|&b| skeleton.has_constant_byte_case::<IGNORE_ASCII_CASE>(b));
        let mut folded = Vec::new();
        // When `> 4` template alignments exist (short delimiter-free needle), a single SIMD
        // nibble scan over the packed payload beats looping over `> 4` per-alignment checks.
        let simd_needle: Option<&[u8]> = if !has_delim && plan.alignment_count() > 4 {
            fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded)
        } else {
            None
        };
        let var_len = usize::from(skeleton.variable_len());
        if let Some((_, step)) = clean_const {
            self.scan_direct_skeleton_const_len(
                ctx,
                (step, var_len),
                (alphabet, &plan, simd_needle),
                out,
            );
            return;
        }
        if let Some(target) = simd_needle {
            dispatch!(Level::new(), simd => {
                let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet);
                self.scan_direct_radix_clean_rows(ctx, lens, 0, out, |_, (ps, pe)| {
                    let packed = &ctx.radix_view.payload[ps..pe];
                    nibble16_compressed_contains_simd(
                        simd,
                        packed,
                        var_len,
                        target,
                        alphabet,
                        &needle_simd,
                    ) && plan.matches_packed(packed)
                });
            });
        } else {
            self.scan_direct_radix_clean_rows(ctx, lens, 0, out, |_, (ps, pe)| {
                plan.matches_packed(&ctx.radix_view.payload[ps..pe])
            });
        }
    }

    fn filter_contains_direct_radix_clean<const IGNORE_ASCII_CASE: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_len: u32,
        needle: &[u8],
        out: &mut [u64],
    ) {
        match ctx.meta {
            ParsedRadixMeta::Nibble16 { .. } => {
                self.filter_contains_direct_nibble16::<IGNORE_ASCII_CASE>(
                    ctx, lens, min_len, needle, out,
                );
            }
            ParsedRadixMeta::SkeletonNibble16 { .. } => {
                self.filter_contains_direct_skeleton::<IGNORE_ASCII_CASE>(ctx, lens, needle, out);
            }
            ParsedRadixMeta::Radix64 { .. } => {
                self.filter_contains_direct_radix64::<IGNORE_ASCII_CASE>(
                    ctx, lens, min_len, needle, out,
                );
            }
        }
    }

    pub(in crate::page::filter) fn filter_contains_direct_radix<const IGNORE_ASCII_CASE: bool>(
        self,
        needle: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Ok(min_len) = u32::try_from(needle.len()) else {
            return Ok(());
        };
        let lens = self.fp.row_lens()?;
        let exc_finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(needle);

        self.fp.with_radix_ctx(|ctx| {
            self.filter_contains_direct_radix_clean::<IGNORE_ASCII_CASE>(
                ctx, lens, min_len, needle, out,
            );
            if ctx.exceptions.is_some() {
                dispatch!(Level::new(), simd => {
                    let scanner = exc_finder.scanner(simd);
                    self.patch_page_exceptions(ctx.exceptions, out, |raw| scanner.contains(raw));
                });
            }
        })
    }
}
