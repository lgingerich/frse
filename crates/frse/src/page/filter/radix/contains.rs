use std::ops::Range;

use fearless_simd::{Simd, dispatch, prelude::*, u8x16};

use super::fixed_stride::{
    FixedStride, clean_radix_const_res_len, scan_fixed_stride_groups_with,
    scan_fixed_stride_skeleton_u128,
};
use super::{alphabet_covers_ci, fill_cp_res_lens, fold_alphabet_needle};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleNeedleSimd, NibbleSimdRegisters, RADIX_WIRE_TAIL_PAD,
    Radix64NeedleSimd, Radix64SimdRegisters, Radix64Unpack, SkeletonContainsPlan,
    decode_nibble16_simd, decode_radix64_simd,
};
use crate::errors::FrseError;
use crate::page::filter::scan::{
    FramedScan, LenRange, eval_lanes, has_prefix_needle_overlap, with_query_scratch,
};
use crate::page::repr::{ParsedRadixMeta, RadixGroupCtx};
use crate::util::bitmap::pack_mask64_u8x16;
use crate::util::bytes::PreparedSubstring;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{SIMD_SLOP, simd_level};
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

/// Contiguous packed-payload range for a clean fixed-stride `Direct + Radix` scan.
#[derive(Clone, Copy)]
struct FlatConstLenRange<'a> {
    /// Exact byte slice `[byte_start..byte_start + num_rows * step]` searched for candidates.
    payload: &'a [u8],
    /// Full padded payload slice `&ctx.radix_view.payload[byte_start..]` (retains trailing
    /// `RADIX_WIRE_TAIL_PAD` bytes for unconditional SIMD decode of any row in `0..num_rows`).
    padded_payload: &'a [u8],
    g_start: u32,
    base_row: u32,
}

impl FramedScan<'_> {
    #[inline(always)]
    fn flat_const_len_range<'a>(
        self,
        ctx: RadixGroupCtx<'a>,
        step: usize,
    ) -> Option<FlatConstLenRange<'a>> {
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        if g_start >= g_end {
            return None;
        }
        let base_row = g_start * PACKED_GROUP_SIZE;
        let end_row = (g_end * PACKED_GROUP_SIZE).min(self.fp.num_rows() as usize);
        let num_rows = end_row.saturating_sub(base_row);
        if num_rows == 0 {
            return None;
        }
        let byte_start = ctx.radix_view.group_packed_offset(g_start);
        let padded_payload = &ctx.radix_view.payload[byte_start..];
        let payload = &padded_payload[..num_rows * step];
        Some(FlatConstLenRange {
            payload,
            padded_payload,
            g_start: narrow(g_start),
            base_row: narrow(base_row),
        })
    }

    #[inline(always)]
    fn scan_radix_flat_const_len(
        self,
        flat: FlatConstLenRange<'_>,
        step: usize,
        mut find_candidate: impl FnMut(&[u8]) -> Option<usize>,
        mut verify_row: impl FnMut(&[u8], Range<usize>) -> bool,
        out: &mut [u64],
    ) {
        let g_start = flat.g_start as usize;
        let base_row = flat.base_row as usize;
        let payload = flat.payload;
        let step_div = FastDivU32::new(narrow(step));
        let mut pos = 0usize;
        while pos < payload.len() {
            let Some(rel) = find_candidate(&payload[pos..]) else {
                break;
            };
            let abs_off = pos + rel;
            let local_row = step_div.div_usize(abs_off);
            let row_start = local_row * step;
            let row_end = row_start + step;
            let row_idx = base_row + local_row;
            let g = row_idx / PACKED_GROUP_SIZE;
            let lane = row_idx % PACKED_GROUP_SIZE;
            if ((self.active_word(g) >> lane) & 1) != 0
                && verify_row(flat.padded_payload, row_start..row_end)
            {
                out[g - g_start] |= 1u64 << lane;
            }
            pos = row_end;
        }
    }
    #[inline(always)]
    fn mark_flat_row(self, flat: FlatConstLenRange<'_>, local_row: usize, out: &mut [u64]) {
        let row_idx = flat.base_row as usize + local_row;
        let g = row_idx / PACKED_GROUP_SIZE;
        let lane = row_idx % PACKED_GROUP_SIZE;
        if ((self.active_word(g) >> lane) & 1) != 0 {
            out[g - flat.g_start as usize] |= 1u64 << lane;
        }
    }

    /// Zero-decode 64B-unrolled SIMD scan for exact 2-byte needles on clean even-length fixed-stride
    /// `Nibble16` pages (`selection_mask.is_none()`): checks both even-aligned bytes (`d0 | d1<<4`)
    /// and odd-aligned cross-byte nibble pairs directly in registers.
    fn scan_nibble16_len2_flat_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        step: usize,
        (alphabet, target): (&Alphabet16, &[u8]),
        out: &mut [u64],
    ) {
        let Some(flat) = self.flat_const_len_range(ctx, step) else {
            return;
        };
        let d0 = alphabet.inverse()[usize::from(target[0])];
        let d1 = alphabet.inverse()[usize::from(target[1])];
        let even_byte = d0 | (d1 << 4);
        let step_div = FastDivU32::new(narrow(step));
        let payload = flat.payload;
        dispatch!(simd_level(), simd => {
            simd.vectorize(
                #[inline(always)]
                || {
                    let v_even = u8x16::splat(simd, even_byte);
                    let vd0 = u8x16::splat(simd, d0);
                    let vd1 = u8x16::splat(simd, d1);
                    let mask_f = u8x16::splat(simd, 0x0F);
                    let mut p = 0usize;
                    if payload.len() >= 80 {
                        let mut c0 = u8x16::from_slice(simd, &payload[0..16]);
                        while p + 80 <= payload.len() {
                            let c1 = u8x16::from_slice(simd, &payload[p + 16..p + 32]);
                            let c2 = u8x16::from_slice(simd, &payload[p + 32..p + 48]);
                            let c3 = u8x16::from_slice(simd, &payload[p + 48..p + 64]);
                            let c4 = u8x16::from_slice(simd, &payload[p + 64..p + 80]);
                            let e0 = c0.simd_eq(v_even);
                            let e1 = c1.simd_eq(v_even);
                            let e2 = c2.simd_eq(v_even);
                            let e3 = c3.simd_eq(v_even);
                            let o0 = (c0 >> 4).simd_eq(vd0) & (c0.slide::<1>(c1) & mask_f).simd_eq(vd1);
                            let o1 = (c1 >> 4).simd_eq(vd0) & (c1.slide::<1>(c2) & mask_f).simd_eq(vd1);
                            let o2 = (c2 >> 4).simd_eq(vd0) & (c2.slide::<1>(c3) & mask_f).simd_eq(vd1);
                            let o3 = (c3 >> 4).simd_eq(vd0) & (c3.slide::<1>(c4) & mask_f).simd_eq(vd1);
                            if (((e0 | o0) | (e1 | o1)) | ((e2 | o2) | (e3 | o3))).any_true() {
                                let mut eb = pack_mask64_u8x16(simd, e0, e1, e2, e3);
                                while eb != 0 {
                                    let bit = eb.trailing_zeros() as usize;
                                    eb &= eb - 1;
                                    self.mark_flat_row(flat, step_div.div_usize(p + bit), out);
                                }
                                let mut ob = pack_mask64_u8x16(simd, o0, o1, o2, o3);
                                while ob != 0 {
                                    let bit = ob.trailing_zeros() as usize;
                                    ob &= ob - 1;
                                    let byte_pos = p + bit;
                                    let local_row = step_div.div_usize(byte_pos);
                                    if byte_pos + 1 < (local_row + 1) * step {
                                        self.mark_flat_row(flat, local_row, out);
                                    }
                                }
                            }
                            c0 = c4;
                            p += 64;
                        }
                    }
                    let num_rows = payload.len() / step;
                    for local_row in step_div.div_usize(p)..num_rows {
                        let row = &payload[local_row * step..(local_row + 1) * step];
                        if row.contains(&even_byte)
                            || row.windows(2).any(|w| (w[0] >> 4) == d0 && (w[1] & 0x0F) == d1)
                        {
                            self.mark_flat_row(flat, local_row, out);
                        }
                    }
                },
            );
        });
    }

    /// Zero-decode 64-digit SIMD scan for exact 2-byte needles on clean `res_len % 4 == 0`
    /// fixed-stride `Radix64` pages (`selection_mask.is_none()`).
    fn scan_radix64_len2_flat_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        (res_len, step): (usize, usize),
        (alphabet, target, finder): (&Alphabet64, &[u8], PreparedSubstring<'_, false>),
        out: &mut [u64],
    ) {
        let Some(flat) = self.flat_const_len_range(ctx, step) else {
            return;
        };
        let d0 = alphabet.inverse()[usize::from(target[0])];
        let d1 = alphabet.inverse()[usize::from(target[1])];
        let res_len_div = FastDivU32::new(narrow(res_len));
        dispatch!(simd_level(), simd => {
            self.scan_radix64_len2_flat_const_len_simd(
                simd,
                (flat, res_len, step),
                (d0, d1, res_len_div),
                (alphabet, &finder.scanner(simd)),
                out,
            );
        });
    }

    #[inline(never)]
    fn scan_radix64_len2_flat_const_len_simd<S: Simd>(
        self,
        simd: S,
        (flat, res_len, step): (FlatConstLenRange<'_>, usize, usize),
        (d0, d1, res_len_div): (u8, u8, FastDivU32),
        (alphabet, scanner): (
            &Alphabet64,
            &crate::util::bytes::SimdSubstringScanner<'_, S, false>,
        ),
        out: &mut [u64],
    ) {
        assert!(
            res_len.is_multiple_of(4),
            "len2 Radix64 digit scan requires res_len % 4 == 0"
        );
        let payload = flat.payload;
        simd.vectorize(
            #[inline(always)]
            || {
                let unpack = Radix64Unpack::new(simd);
                let vd0 = u8x16::splat(simd, d0);
                let vd1 = u8x16::splat(simd, d1);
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
                            let base_digit = (p / 3) * 4;
                            let mut bits = pack_mask64_u8x16(simd, m0, m1, m2, m3);
                            while bits != 0 {
                                let bit = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let digit_idx = base_digit + bit;
                                let local_row = res_len_div.div_usize(digit_idx);
                                if digit_idx + 1 < (local_row + 1) * res_len {
                                    self.mark_flat_row(flat, local_row, out);
                                }
                            }
                        }
                        c0 = c4;
                        p += 48;
                    }
                }
                let num_rows = payload.len() / step;
                let tail_start = res_len_div.div_usize((p / 3) * 4);
                if tail_start < num_rows {
                    with_query_scratch(
                        |s| &s.decode_buf,
                        |row_buf| {
                            let need = res_len + SIMD_SLOP;
                            if row_buf.len() < need {
                                row_buf.resize(need, 0);
                            }
                            let regs = Radix64SimdRegisters::load(simd, alphabet);
                            for local_row in tail_start..num_rows {
                                let s = local_row * step;
                                decode_radix64_simd(
                                    flat.padded_payload,
                                    s..s + step,
                                    res_len,
                                    regs,
                                    alphabet,
                                    row_buf,
                                );
                                if scanner.contains(&row_buf[..res_len]) {
                                    self.mark_flat_row(flat, local_row, out);
                                }
                            }
                        },
                    );
                }
            },
        );
    }

    /// Whole-buffer 64B-unrolled packed-byte SIMD prefilter over clean, fixed-stride
    /// `Nibble16` or `Radix64` pages (`target.len() >= 3`, `selection_mask.is_none()`), verifying
    /// only rows with a packed-byte hit via single-row SIMD decode + substring scan.
    fn scan_packed_flat_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        (res_len, step): (usize, usize),
        (target, finder): (&[u8], PreparedSubstring<'_, false>),
        out: &mut [u64],
    ) {
        let Some(flat) = self.flat_const_len_range(ctx, step) else {
            return;
        };
        with_query_scratch(
            |s| &s.decode_buf,
            |row_buf| {
                let need = res_len + SIMD_SLOP;
                if row_buf.len() < need {
                    row_buf.resize(need, 0);
                }
                dispatch!(simd_level(), simd => {
                    let scanner = finder.scanner(simd);
                    macro_rules! scan_flat {
                        ($pat:expr, $decode:expr) => {
                            self.scan_radix_flat_const_len(
                                flat,
                                step,
                                |rem| $pat.find_candidate_byte(simd, rem),
                                |payload, span| {
                                    $decode(payload, span);
                                    scanner.contains(&row_buf[..res_len])
                                },
                                out,
                            )
                        };
                    }
                    match ctx.meta {
                        ParsedRadixMeta::Nibble16 { alphabet } => {
                            let pat = NibbleNeedleSimd::prepare(simd, target, alphabet);
                            let regs = NibbleSimdRegisters::load(simd, alphabet);
                            scan_flat!(pat, |payload: &[u8], span: Range<usize>| {
                                decode_nibble16_simd(simd, &payload[span.start..], res_len, regs, row_buf);
                            });
                        }
                        ParsedRadixMeta::Radix64 { alphabet } => {
                            let pat = Radix64NeedleSimd::prepare(simd, target, alphabet);
                            let regs = Radix64SimdRegisters::load(simd, alphabet);
                            scan_flat!(pat, |payload: &[u8], span: Range<usize>| {
                                decode_radix64_simd(payload, span, res_len, regs, alphabet, row_buf);
                            });
                        }
                        ParsedRadixMeta::SkeletonNibble16 { .. } => {
                            unreachable!("scan_packed_flat_const_len only handles Nibble16/Radix64")
                        }
                    }
                });
            },
        );
    }

    fn filter_contains_direct_packed_radix<const IGNORE_ASCII_CASE: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_len: u32,
        needle: &[u8],
        out: &mut [u64],
    ) {
        let clean_const = clean_radix_const_res_len(ctx, lens);
        let mut folded = Vec::new();
        let (target_opt, ci_covered) = match ctx.meta {
            ParsedRadixMeta::Nibble16 { alphabet } => (
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded),
                IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle),
            ),
            ParsedRadixMeta::Radix64 { alphabet } => (
                fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded),
                IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle),
            ),
            ParsedRadixMeta::SkeletonNibble16 { .. } => {
                unreachable!("filter_contains_direct_packed_radix handles Nibble16/Radix64")
            }
        };
        if let Some(target) = target_opt {
            let finder = PreparedSubstring::<false>::new(target);
            if let Some(stride) = clean_const {
                let (res_len, step) = (stride.res_len(), stride.step());
                if res_len < target.len() {
                    return;
                }
                if target.len() >= 3 && self.scope.selection_mask.is_none() {
                    self.scan_packed_flat_const_len(ctx, (res_len, step), (target, finder), out);
                    return;
                }
                if target.len() == 2 && self.scope.selection_mask.is_none() {
                    match ctx.meta {
                        ParsedRadixMeta::Nibble16 { alphabet } if res_len.is_multiple_of(2) => {
                            self.scan_nibble16_len2_flat_const_len(
                                ctx,
                                step,
                                (alphabet, target),
                                out,
                            );
                            return;
                        }
                        ParsedRadixMeta::Radix64 { alphabet } if res_len.is_multiple_of(4) => {
                            self.scan_radix64_len2_flat_const_len(
                                ctx,
                                (res_len, step),
                                (alphabet, target, finder),
                                out,
                            );
                            return;
                        }
                        _ => {}
                    }
                }
            }
            self.scan_radix_simd_contains_tiled(
                (ctx, lens),
                (clean_const, min_len),
                (target.len() >= 3).then_some(target),
                finder,
                out,
            );
        } else if ci_covered {
            let finder = PreparedSubstring::<true>::new(needle);
            if clean_const.is_some_and(|s| s.res_len() < needle.len()) {
                return;
            }
            self.scan_radix_simd_contains_tiled(
                (ctx, lens),
                (clean_const, min_len),
                None,
                finder,
                out,
            );
        }
    }

    fn scan_radix_simd_contains_tiled<const CI: bool>(
        self,
        (ctx, lens): (RadixGroupCtx<'_>, IndexedPackedU32<'_>),
        (const_len, min_len): (Option<FixedStride>, u32),
        packed_prefilter_target: Option<&[u8]>,
        finder: PreparedSubstring<'_, CI>,
        out: &mut [u64],
    ) {
        with_query_scratch(
            |s| &s.decode_buf,
            |group_buf| {
                dispatch!(simd_level(), simd => {
                    let scanner = finder.scanner(simd);
                    let payload = ctx.radix_view.payload;
                    match ctx.meta {
                        ParsedRadixMeta::Nibble16 { alphabet } => {
                            let regs = NibbleSimdRegisters::load(simd, alphabet);
                            let pat = packed_prefilter_target
                                .map(|t| NibbleNeedleSimd::prepare(simd, t, alphabet));
                            self.scan_radix_tiled_with(
                                (ctx, lens),
                                (const_len, min_len),
                                group_buf,
                                |slice| {
                                    pat.as_ref()
                                        .is_none_or(|p| p.find_candidate_byte(simd, slice).is_some())
                                },
                                |ps, _pe, rlen, dst| {
                                    decode_nibble16_simd(simd, &payload[ps..], rlen, regs, dst);
                                },
                                |s| scanner.find(s),
                                out,
                            );
                        }
                        ParsedRadixMeta::Radix64 { alphabet } => {
                            let regs = Radix64SimdRegisters::load(simd, alphabet);
                            let pat = packed_prefilter_target
                                .map(|t| Radix64NeedleSimd::prepare(simd, t, alphabet));
                            self.scan_radix_tiled_with(
                                (ctx, lens),
                                (const_len, min_len),
                                group_buf,
                                |slice| {
                                    pat.as_ref()
                                        .is_none_or(|p| p.find_candidate_byte(simd, slice).is_some())
                                },
                                |ps, pe, rlen, dst| {
                                    decode_radix64_simd(payload, ps..pe, rlen, regs, alphabet, dst);
                                },
                                |s| scanner.find(s),
                                out,
                            );
                        }
                        ParsedRadixMeta::SkeletonNibble16 { .. } => {
                            unreachable!("scan_radix_simd_contains_tiled handles Nibble16/Radix64")
                        }
                    }
                });
            },
        );
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "monomorphized L1-tiled radix SIMD decode + flat substring scan driver"
    )]
    fn scan_radix_tiled_with(
        self,
        (ctx, lens): (RadixGroupCtx<'_>, IndexedPackedU32<'_>),
        (const_len, min_len): (Option<FixedStride>, u32),
        group_buf: &mut Vec<u8>,
        may_match_packed: impl Fn(&[u8]) -> bool,
        mut decode_row: impl FnMut(usize, usize, usize, &mut [u8]),
        mut find_next: impl FnMut(&[u8]) -> Option<usize>,
        out: &mut [u64],
    ) {
        let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
        let (min_len_usize, len_range) = (min_len as usize, LenRange::at_least_u32(min_len));
        let (group_count, payload) = (lens.group_count(), ctx.radix_view.payload);
        let payload_body_end = payload.len().saturating_sub(RADIX_WIRE_TAIL_PAD);
        if let Some(stride) = const_len {
            group_buf.resize(
                group_buf
                    .len()
                    .max(PACKED_GROUP_SIZE * stride.res_len() + SIMD_SLOP),
                0,
            );
        }
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let (mut count, mut total_len) = (0usize, 0usize);
            let mut emit = |lane: usize, ps: usize, pe: usize, rlen: usize, buf: &mut [u8]| {
                if ps < pe && may_match_packed(&payload[ps..pe]) {
                    decode_row(ps, pe, rlen, &mut buf[total_len..]);
                    row_spans[count] = (narrow(lane), total_len, total_len + rlen);
                    count += 1;
                    total_len += rlen;
                }
            };
            if let Some(stride) = const_len {
                let (res_len, step) = (stride.res_len(), stride.step());
                let base = ctx.radix_view.group_packed_offset(g);
                let mut mask = active;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let ps = base + lane * step;
                    emit(lane, ps, ps + step, res_len, group_buf);
                }
            } else {
                let g_start = ctx.radix_view.group_packed_offset(g);
                let g_end = if g + 1 < group_count {
                    ctx.radix_view.group_packed_offset(g + 1)
                } else {
                    payload_body_end
                };
                let clean = active & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
                if clean == 0 || g_end <= g_start || !may_match_packed(&payload[g_start..g_end]) {
                    continue;
                }
                Self::decode_var_radix_group(
                    (ctx, lens, g, clean, len_range),
                    group_buf,
                    &mut emit,
                );
            }
            if count > 0 {
                *out_word = scan_tiled_group_contains(
                    group_buf,
                    total_len,
                    min_len_usize,
                    &row_spans[..count],
                    &mut find_next,
                );
            }
        }
    }

    #[inline(always)]
    fn decode_var_radix_group(
        (ctx, lens, g, clean, len_range): (
            RadixGroupCtx<'_>,
            IndexedPackedU32<'_>,
            usize,
            u64,
            LenRange,
        ),
        group_buf: &mut Vec<u8>,
        emit: &mut impl FnMut(usize, usize, usize, usize, &mut [u8]),
    ) {
        let (mut rlen_buf, mut res_lens, mut rspans) = (
            [0u32; PACKED_GROUP_SIZE],
            [0u32; PACKED_GROUP_SIZE],
            [(0u32, 0u32); PACKED_GROUP_SIZE],
        );
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let lr = unpack_direct_radix_res_lens(ctx, glen, &rlen_buf, &mut res_lens);
        let mut mask = len_range.filter_active(clean, lr);
        if mask == 0 {
            return;
        }
        let need = lr[..glen].iter().map(|&l| l as usize).sum::<usize>() + SIMD_SLOP;
        group_buf.resize(group_buf.len().max(need), 0);
        ctx.compute_group_spans(g, lr, &mut rspans);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (ps, pe) = (rspans[lane].0 as usize, rspans[lane].1 as usize);
            emit(lane, ps, pe, lr[lane] as usize, group_buf);
        }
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
            .filter(|s| s.res_len() == usize::from(skeleton.total_len()));
        match plan {
            SkeletonContainsPlan::NoneClean => return,
            SkeletonContainsPlan::AllClean if clean_const.is_some() => {
                self.fill_all_active(out);
                return;
            }
            SkeletonContainsPlan::AllClean => {
                self.scan_direct_radix_groups(
                    (ctx, lens),
                    (LenRange::at_least_u32(ctx.cp_len() + 1), true),
                    out,
                    |_, _, _| 0,
                );
                return;
            }
            SkeletonContainsPlan::ExactU128(_) | SkeletonContainsPlan::MaskNibbles { .. } => {}
        }
        if let Some(step) = clean_const.map(FixedStride::step) {
            let mut folded = Vec::new();
            // When `> 4` template alignments exist (short delimiter-free needle >= 3 B on clean
            // unmasked const-stride), a single flat SIMD nibble prefilter beats per-alignment checks.
            if !needle
                .iter()
                .any(|&b| skeleton.has_constant_byte_case::<IGNORE_ASCII_CASE>(b))
                && plan.alignment_count() > 4
                && self.scope.selection_mask.is_none()
                && let Some(target) =
                    fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded)
                && target.len() >= 3
                && let Some(flat) = self.flat_const_len_range(ctx, step)
            {
                dispatch!(simd_level(), simd => {
                    let pat = NibbleNeedleSimd::prepare(simd, target, alphabet);
                    self.scan_radix_flat_const_len(
                        flat,
                        step,
                        #[inline(always)]
                        |rem| pat.find_candidate_byte(simd, rem),
                        #[inline(always)]
                        |payload, span| plan.matches_packed(&payload[span]),
                        out,
                    );
                });
            } else if step == 16
                && let Some(pairs) = plan.exact_u128_pairs()
            {
                scan_fixed_stride_skeleton_u128(self, ctx, pairs, out);
            } else {
                scan_fixed_stride_groups_with::<0>(self, ctx, step, out, |r| {
                    plan.matches_packed(r)
                });
            }
            return;
        }
        self.scan_direct_radix_groups(
            (ctx, lens),
            (LenRange::ANY, false),
            out,
            |check, spans, _| {
                eval_lanes(check, |lane| {
                    let (ps, pe) = spans[lane];
                    ps < pe
                        && plan.matches_packed(&ctx.radix_view.payload[ps as usize..pe as usize])
                })
            },
        );
    }

    pub(in crate::page::filter) fn filter_contains_direct_radix<const IGNORE_ASCII_CASE: bool>(
        self,
        needle: &[u8],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let Ok(min_len) = u32::try_from(needle.len()) else {
            return Ok(true);
        };
        let lens = self.fp.row_lens()?;
        let exc_finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(needle);

        self.fp.with_radix_ctx(|ctx| {
            match ctx.meta {
                ParsedRadixMeta::Nibble16 { .. } | ParsedRadixMeta::Radix64 { .. } => {
                    self.filter_contains_direct_packed_radix::<IGNORE_ASCII_CASE>(
                        ctx, lens, min_len, needle, out,
                    );
                }
                ParsedRadixMeta::SkeletonNibble16 { .. } => {
                    self.filter_contains_direct_skeleton::<IGNORE_ASCII_CASE>(
                        ctx, lens, needle, out,
                    );
                }
            }
            if ctx.exceptions.is_some() {
                dispatch!(simd_level(), simd => {
                    let scanner = exc_finder.scanner(simd);
                    self.patch_page_exceptions(ctx.exceptions, out, |raw| scanner.contains(raw));
                });
            }
            true
        })
    }
}
