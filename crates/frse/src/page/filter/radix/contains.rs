use std::ops::Range;

use fearless_simd::dispatch;

use super::fixed_stride::{
    clean_radix_const_res_len, scan_fixed_stride_groups_with, scan_fixed_stride_skeleton_u128,
};
use super::{alphabet_covers_ci, fill_cp_res_lens, fold_alphabet_needle, unpack_radix_cp_spans};
use crate::codecs::radix::{
    NibbleNeedleSimd, NibbleSimdRegisters, Radix64NeedleSimd, Radix64SimdRegisters,
    SkeletonContainsPlan, decode_nibble16_simd, decode_radix64_simd,
};
use crate::errors::FrseError;
use crate::page::filter::scan::{
    FramedScan, LenRange, eval_lanes, has_prefix_needle_overlap, with_query_scratch,
};
use crate::page::repr::{ParsedRadixMeta, RadixGroupCtx};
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
        mut check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
    ) {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let lens_ref =
                unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
            *out_word = eval_lanes(active, |lane| {
                let rlen = lens_ref[lane];
                let (ps, pe) = spans[lane];
                rlen >= min_res_len
                    && ps < pe
                    && check_clean_row(rlen as usize, (ps as usize, pe as usize))
            });
        }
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
                    match ctx.meta {
                        ParsedRadixMeta::Nibble16 { alphabet } => {
                            let pat = NibbleNeedleSimd::prepare(simd, target, alphabet);
                            let regs = NibbleSimdRegisters::load(simd, alphabet);
                            self.scan_radix_flat_const_len(
                                flat,
                                step,
                                #[inline(always)]
                                |rem| pat.find_candidate_byte(simd, rem),
                                #[inline(always)]
                                |payload, span| {
                                    decode_nibble16_simd(simd, &payload[span.start..], res_len, regs, row_buf);
                                    scanner.contains(&row_buf[..res_len])
                                },
                                out,
                            );
                        }
                        ParsedRadixMeta::Radix64 { alphabet } => {
                            let pat = Radix64NeedleSimd::prepare(simd, target, alphabet);
                            let regs = Radix64SimdRegisters::load(simd, alphabet);
                            self.scan_radix_flat_const_len(
                                flat,
                                step,
                                #[inline(always)]
                                |rem| pat.find_candidate_byte(simd, rem),
                                #[inline(always)]
                                |payload, span| {
                                    decode_radix64_simd(payload, span, res_len, regs, alphabet, row_buf);
                                    scanner.contains(&row_buf[..res_len])
                                },
                                out,
                            );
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
            if let Some((res_len, step)) = clean_const {
                if res_len < target.len() {
                    return;
                }
                if target.len() >= 3 && self.scope.selection_mask.is_none() {
                    self.scan_packed_flat_const_len(ctx, (res_len, step), (target, finder), out);
                    return;
                }
            }
            self.scan_radix_simd_contains_tiled(ctx, lens, (clean_const, min_len), finder, out);
        } else if ci_covered {
            let finder = PreparedSubstring::<true>::new(needle);
            if clean_const.is_some_and(|(res_len, _)| res_len < needle.len()) {
                return;
            }
            self.scan_radix_simd_contains_tiled(ctx, lens, (clean_const, min_len), finder, out);
        }
    }

    fn scan_radix_simd_contains_tiled<const CI: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        (const_len, min_len): (Option<(usize, usize)>, u32),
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
                            self.scan_radix_tiled_with(
                                ctx,
                                lens,
                                (const_len, min_len),
                                group_buf,
                                |ps, _pe, rlen, dst| {
                                    decode_nibble16_simd(simd, &payload[ps..], rlen, regs, dst);
                                },
                                |s| scanner.find(s),
                                out,
                            );
                        }
                        ParsedRadixMeta::Radix64 { alphabet } => {
                            let regs = Radix64SimdRegisters::load(simd, alphabet);
                            self.scan_radix_tiled_with(
                                ctx,
                                lens,
                                (const_len, min_len),
                                group_buf,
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
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        (const_len, min_len): (Option<(usize, usize)>, u32),
        group_buf: &mut Vec<u8>,
        mut decode_row: impl FnMut(usize, usize, usize, &mut [u8]),
        mut find_next: impl FnMut(&[u8]) -> Option<usize>,
        out: &mut [u64],
    ) {
        let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
        let min_len_usize = min_len as usize;
        if let Some((res_len, step)) = const_len {
            let need = PACKED_GROUP_SIZE * res_len + SIMD_SLOP;
            group_buf.resize(group_buf.len().max(need), 0);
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
                    decode_row(ps, ps + step, res_len, &mut group_buf[total_len..]);
                    row_spans[count] = (narrow(lane), total_len, total_len + res_len);
                    count += 1;
                    total_len += res_len;
                }
                *out_word = scan_tiled_group_contains(
                    group_buf,
                    total_len,
                    min_len_usize,
                    &row_spans[..count],
                    &mut find_next,
                );
            }
            return;
        }
        let len_range = LenRange::at_least_u32(min_len);
        let (mut rlen_buf, mut res_lens) = ([0u32; PACKED_GROUP_SIZE], [0u32; PACKED_GROUP_SIZE]);
        let mut rspans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g) & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let lr = unpack_direct_radix_res_lens(ctx, glen, &rlen_buf, &mut res_lens);
            let mut active = len_range.filter_active(active, lr);
            if active == 0 {
                continue;
            }
            let need = lr[..glen].iter().map(|&l| l as usize).sum::<usize>() + SIMD_SLOP;
            group_buf.resize(group_buf.len().max(need), 0);
            ctx.compute_group_spans(g, lr, &mut rspans);
            let (mut count, mut total_len) = (0usize, 0usize);
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let (ps, pe) = (rspans[lane].0 as usize, rspans[lane].1 as usize);
                if ps < pe {
                    let rlen = lr[lane] as usize;
                    decode_row(ps, pe, rlen, &mut group_buf[total_len..]);
                    row_spans[count] = (narrow(lane), total_len, total_len + rlen);
                    count += 1;
                    total_len += rlen;
                }
            }
            *out_word = scan_tiled_group_contains(
                group_buf,
                total_len,
                min_len_usize,
                &row_spans[..count],
                &mut find_next,
            );
        }
    }

    fn fill_all_clean_radix_rows(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        out: &mut [u64],
    ) {
        let cp_len = ctx.cp_len();
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g) & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            *out_word = eval_lanes(active, |lane| rlen_buf[lane] > cp_len);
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
            SkeletonContainsPlan::ExactU128(_) | SkeletonContainsPlan::MaskNibbles { .. } => {}
        }
        let has_delim = needle
            .iter()
            .any(|&b| skeleton.has_constant_byte_case::<IGNORE_ASCII_CASE>(b));
        let mut folded = Vec::new();
        // When `> 4` template alignments exist (short delimiter-free needle >= 3 B on clean
        // unmasked const-stride), a single flat SIMD nibble prefilter beats per-alignment checks.
        if !has_delim
            && plan.alignment_count() > 4
            && self.scope.selection_mask.is_none()
            && let Some((_, step)) = clean_const
            && let Some(target) =
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, needle, &mut folded)
            && target.len() >= 3
        {
            if let Some(flat) = self.flat_const_len_range(ctx, step) {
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
            }
            return;
        }
        if let Some((_, step)) = clean_const {
            if step == 16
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
        self.scan_direct_radix_clean_rows(ctx, lens, 0, out, |_, (ps, pe)| {
            plan.matches_packed(&ctx.radix_view.payload[ps..pe])
        });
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
            ParsedRadixMeta::Nibble16 { .. } | ParsedRadixMeta::Radix64 { .. } => {
                self.filter_contains_direct_packed_radix::<IGNORE_ASCII_CASE>(
                    ctx, lens, min_len, needle, out,
                );
            }
            ParsedRadixMeta::SkeletonNibble16 { .. } => {
                self.filter_contains_direct_skeleton::<IGNORE_ASCII_CASE>(ctx, lens, needle, out);
            }
        }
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
            self.filter_contains_direct_radix_clean::<IGNORE_ASCII_CASE>(
                ctx, lens, min_len, needle, out,
            );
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
