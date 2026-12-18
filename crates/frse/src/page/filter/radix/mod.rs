//! Compressed-domain `Direct + Radix` (`Nibble16`, `SkeletonNibble16`, `Radix64`) bitmap filters.
//!
//! Submodules:
//! - [`fixed_stride`]: Fixed-stride clean-block group scanners (`u16`/skeleton/u128 fast paths).
//! - [`contains`]: Compressed-domain `contains` kernels for `Nibble16`, `Radix64`, and `SkeletonNibble16`.

mod contains;
mod fixed_stride;

pub(in crate::page::filter) use contains::can_use_direct_radix_contains;
use contains::unpack_direct_radix_res_lens;
use fixed_stride::{
    packed_slice_eq, scan_fixed_stride_ambiguous_ci_groups, scan_fixed_stride_eq_groups,
    scan_fixed_stride_first_probe_groups, scan_fixed_stride_group_eq,
    scan_fixed_stride_last_probe_groups, try_scan_fixed_stride_ends_with_u16,
    try_scan_fixed_stride_starts_with_u16,
};

use std::ops::Bound;

use super::scan::{
    FramedScan, LenRange, bytes_eq, cmp_matches_bounds, matches_bounds,
    unpack_group_and_filter_len, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::radix::{
    Alphabet, NO_DIGIT, PackedAlphabet, RadixExceptions, RadixFirstProbe, RadixLastProbe,
    eval_prefix_between, eval_prefix_eq_ci, eval_prefix_starts_with, eval_suffix_ends_with,
};
use crate::errors::FrseError;
use crate::page::repr::{PageValidity, ParsedRadixMeta, RadixGroupBuf, RadixGroupCtx};
use crate::util::bitmap::{BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, set_bit};
use crate::util::indexed_packed::{GroupRangeMatch, IndexedPackedU32};
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Compressed-domain `Direct + Radix` helpers
// ================================================================================================

#[inline]
pub(super) fn fill_cp_res_lens(
    cp_len: u32,
    rlens: &[u32],
    res_lens: &mut [u32; PACKED_GROUP_SIZE],
) {
    for (i, &rl) in rlens.iter().enumerate() {
        res_lens[i] = if rl == 0 { 0 } else { rl - cp_len };
    }
}

#[inline]
fn build_radix_first_probe(
    meta: &ParsedRadixMeta,
    eval: impl Fn(&[u8], bool, bool) -> Verdict,
) -> RadixFirstProbe {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => RadixFirstProbe::for_nibble16(alphabet, eval),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            RadixFirstProbe::for_skeleton(alphabet, skeleton, eval)
        }
        ParsedRadixMeta::Radix64 { alphabet } => RadixFirstProbe::for_radix64(alphabet, eval),
    }
}

#[inline]
fn build_radix_last_probe(
    meta: &ParsedRadixMeta,
    eval: impl Fn(&[u8], bool) -> Verdict,
) -> RadixLastProbe {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => RadixLastProbe::for_nibble16(alphabet, eval),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            RadixLastProbe::for_skeleton(alphabet, skeleton, eval)
        }
        ParsedRadixMeta::Radix64 { alphabet } => RadixLastProbe::for_radix64(alphabet, eval),
    }
}

#[inline]
pub(super) fn radix_clean_matches_bounds(
    meta: &ParsedRadixMeta,
    packed: &[u8],
    res_len: usize,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    cmp_matches_bounds(lower, upper, |bound| {
        meta.clean_row_cmp_lcp(packed, res_len, bound).0
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::page::filter) enum TryPackCi {
    Packed,
    Impossible,
    AmbiguousCase,
}

pub(in crate::page::filter) fn try_pack_radix_eq_needle(
    meta: &ParsedRadixMeta,
    needle: &[u8],
    packed: &mut Vec<u8>,
) -> bool {
    packed.clear();
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.try_pack_needle(needle, packed),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.try_pack_needle(needle, packed),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton.matches_row(needle, alphabet) && {
                skeleton.encode(needle, alphabet, packed);
                true
            }
        }
    }
}

pub(super) fn alphabet_covers_ci<const N: usize>(alphabet: &Alphabet<N>, needle: &[u8]) -> bool {
    let inv = alphabet.inverse();
    needle.iter().all(|&b| {
        inv[usize::from(b)] != NO_DIGIT
            || (b.is_ascii_alphabetic() && inv[usize::from(b ^ 0x20)] != NO_DIGIT)
    })
}

#[inline]
fn try_pack_alphabet_ci<const N: usize>(
    alphabet: &Alphabet<N>,
    needle: &[u8],
    folded: &mut Vec<u8>,
    packed: &mut Vec<u8>,
) -> TryPackCi
where
    Alphabet<N>: PackedAlphabet,
{
    if alphabet.try_fold_ascii_ci(needle, folded) {
        let ok = alphabet.try_pack_needle(folded, packed);
        debug_assert!(ok, "try_fold_ascii_ci guarantees alphabet coverage");
        TryPackCi::Packed
    } else if !alphabet_covers_ci(alphabet, needle) {
        TryPackCi::Impossible
    } else {
        TryPackCi::AmbiguousCase
    }
}

#[inline]
pub(super) fn fold_alphabet_needle<'a, const N: usize, const IGNORE_ASCII_CASE: bool>(
    alphabet: &Alphabet<N>,
    needle: &'a [u8],
    folded: &'a mut Vec<u8>,
) -> Option<&'a [u8]> {
    if !IGNORE_ASCII_CASE {
        alphabet.covers(needle).then_some(needle)
    } else if alphabet.try_fold_ascii_ci(needle, folded) {
        Some(folded.as_slice())
    } else {
        None
    }
}

pub(in crate::page::filter) fn try_pack_radix_eq_needle_ci(
    meta: &ParsedRadixMeta,
    needle: &[u8],
    packed: &mut Vec<u8>,
) -> TryPackCi {
    packed.clear();
    let mut folded = Vec::new();
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => {
            try_pack_alphabet_ci(alphabet, needle, &mut folded, packed)
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            try_pack_alphabet_ci(alphabet, needle, &mut folded, packed)
        }
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            let total_len = usize::from(skeleton.total_len());
            if needle.len() != total_len {
                return TryPackCi::Impossible;
            }
            let tmpl = skeleton.template_bytes();
            let mut vars = [0u8; 64];
            let mut vcount = 0usize;
            for (pos, &nb) in needle.iter().enumerate() {
                if skeleton.is_constant_pos(pos) {
                    if !tmpl[pos].eq_ignore_ascii_case(&nb) {
                        return TryPackCi::Impossible;
                    }
                } else {
                    vars[vcount] = nb;
                    vcount += 1;
                }
            }
            try_pack_alphabet_ci(alphabet, &vars[..vcount], &mut folded, packed)
        }
    }
}

#[inline(always)]
pub(super) fn eval_first_probe_lanes(
    ctx: RadixGroupCtx<'_>,
    probe: &RadixFirstProbe,
    spans: &[(u32, u32); PACKED_GROUP_SIZE],
    lens_ref: &[u32; PACKED_GROUP_SIZE],
    mut check: u64,
    mut verify_undecided: impl FnMut(&[u8], usize) -> bool,
) -> u64 {
    let mut bits = 0u64;
    while check != 0 {
        let lane = check.trailing_zeros() as usize;
        check &= check - 1;
        let (ps, pe) = spans[lane];
        if ps >= pe {
            continue;
        }
        let packed = &ctx.radix_view.payload[ps as usize..pe as usize];
        let res_len = lens_ref[lane] as usize;
        match probe.probe(packed, res_len) {
            Verdict::Reject => {}
            Verdict::Accept => bits |= 1u64 << lane,
            Verdict::Undecided => {
                if verify_undecided(packed, res_len) {
                    bits |= 1u64 << lane;
                }
            }
        }
    }
    bits
}

#[inline(always)]
pub(in crate::page::filter) fn unpack_radix_cp_spans<'a>(
    ctx: RadixGroupCtx<'_>,
    g: usize,
    glen: usize,
    rlen_buf: &'a [u32; PACKED_GROUP_SIZE],
    res_lens: &'a mut [u32; PACKED_GROUP_SIZE],
    spans: &mut [(u32, u32); PACKED_GROUP_SIZE],
) -> &'a [u32; PACKED_GROUP_SIZE] {
    let lens_ref = unpack_direct_radix_res_lens(ctx, glen, rlen_buf, res_lens);
    ctx.compute_group_spans(g, lens_ref, spans);
    lens_ref
}

#[inline(always)]
pub(super) fn eval_ends_with_radix_lanes<const IGNORE_ASCII_CASE: bool>(
    ctx: RadixGroupCtx<'_>,
    probe: &RadixLastProbe,
    rbuf: &RadixGroupBuf,
    base: usize,
    mut check: u64,
    suffix: &[u8],
) -> u64 {
    let mut bits = 0u64;
    while check != 0 {
        let lane = check.trailing_zeros() as usize;
        check &= check - 1;
        let res_len = rbuf.res_lens[lane] as usize;
        let (ps, pe) = rbuf.spans[lane];
        if res_len >= suffix.len() {
            if ps >= pe {
                continue;
            }
            let packed = &ctx.radix_view.payload[ps as usize..pe as usize];
            match probe.probe(packed, res_len) {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << lane,
                Verdict::Undecided => {
                    if ctx
                        .meta
                        .clean_row_ends_with_case::<IGNORE_ASCII_CASE>(packed, res_len, suffix)
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
        } else {
            let pref = ctx.cp;
            let pref_need = suffix.len() - res_len;
            if bytes_eq(
                &pref[pref.len() - pref_need..],
                &suffix[..pref_need],
                IGNORE_ASCII_CASE,
            ) && (res_len == 0
                || ctx.row_starts_with_case::<IGNORE_ASCII_CASE>(
                    base + lane,
                    (ps, pe),
                    &suffix[pref_need..],
                ))
            {
                bits |= 1u64 << lane;
            }
        }
    }
    bits
}

// ================================================================================================
// Compressed-domain `Direct + Radix` filters
// ================================================================================================

type ByteBounds<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

impl FramedScan<'_> {
    #[inline]
    pub(in crate::page::filter) fn patch_page_exceptions(
        self,
        exceptions: Option<&RadixExceptions>,
        out: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
    ) {
        let Some(ex) = exceptions else {
            return;
        };
        let (start_row, end_row) = self.row_range();
        let base_row = self.start_word() << BITMAP_WORD_SHIFT;
        for (row_idx, raw) in ex.iter_range(start_row, end_row) {
            let word_idx = row_idx >> BITMAP_WORD_SHIFT;
            let lane = row_idx & BITMAP_WORD_MASK;
            if ((self.active_word(word_idx) >> lane) & 1) != 0 && pred(raw) {
                set_bit(out, row_idx - base_row);
            }
        }
    }

    fn scan_eq_direct_radix_packed(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        target_rlen: u32,
        packed: &[u8],
        out: &mut [u64],
    ) {
        if ctx.exceptions.is_none()
            && matches!(ctx.validity, PageValidity::AllValid)
            && let Some(const_len) = lens.constant_value()
        {
            if const_len != target_rlen {
                return;
            }
            let expected_step = ctx
                .meta
                .packed_len_for_clean_row((const_len - ctx.cp_len()) as usize);
            assert_eq!(
                packed.len(),
                expected_step,
                "packed radix needle length must match clean row step"
            );
            scan_fixed_stride_eq_groups(self, ctx, packed, out);
            return;
        }
        self.scan_eq_direct_radix_general(ctx, lens, target_rlen, packed, out);
    }

    fn scan_eq_direct_radix_general(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        target_rlen: u32,
        packed: &[u8],
        out: &mut [u64],
    ) {
        let row_count = self.fp.num_rows() as usize;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = (row_count - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
            // Per-group fixed-stride fast path for nullable/mixed constant-length columns (e.g.
            // Ethereum `to_address` where >95% of 64-row groups have 0 NULLs and 0 exceptions).
            let mut matching_len = match lens.unpack_group_for_range(
                g,
                target_rlen,
                target_rlen,
                false,
                &mut rlen_buf,
            ) {
                GroupRangeMatch::None => continue,
                GroupRangeMatch::AllConst(_) | GroupRangeMatch::All
                    if glen == PACKED_GROUP_SIZE
                        && ctx.validity.word_in_range(g) == u64::MAX
                        && ctx.exceptions.is_none_or(|e| e.group_mask(g) == 0) =>
                {
                    let base = ctx.radix_view.group_packed_offset(g);
                    *out_word =
                        scan_fixed_stride_group_eq(ctx.radix_view.payload, base, active, packed);
                    continue;
                }
                GroupRangeMatch::AllConst(_) | GroupRangeMatch::All => {
                    rlen_buf[..glen].fill(target_rlen);
                    active
                }
                GroupRangeMatch::Partial => {
                    LenRange::exact(target_rlen).filter_active(active, &rlen_buf)
                }
            };
            if matching_len == 0 {
                continue;
            }
            let _ = unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
            let mut bits = 0u64;
            while matching_len != 0 {
                let lane = matching_len.trailing_zeros() as usize;
                matching_len &= matching_len - 1;
                let (ps, pe) = spans[lane];
                if ps < pe
                    && packed_slice_eq(&ctx.radix_view.payload[ps as usize..pe as usize], packed)
                {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    }

    fn scan_eq_direct_radix_ambiguous_ci(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        target_rlen: u32,
        body_needle: &[u8],
        out: &mut [u64],
    ) {
        let probe = build_radix_first_probe(ctx.meta, |p, _, _| eval_prefix_eq_ci(p, body_needle));
        if probe.is_all_reject() {
            return;
        }
        if ctx.exceptions.is_none()
            && matches!(ctx.validity, PageValidity::AllValid)
            && let Some(const_len) = lens.constant_value()
        {
            if const_len != target_rlen {
                return;
            }
            let res_len = (const_len - ctx.cp_len()) as usize;
            let step = ctx.meta.packed_len_for_clean_row(res_len);
            scan_fixed_stride_ambiguous_ci_groups(
                self,
                ctx,
                (&probe, step, res_len, body_needle),
                out,
            );
            return;
        }
        let target_range = LenRange::exact(target_rlen);
        let row_count = self.fp.num_rows() as usize;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let matching_len =
                unpack_group_and_filter_len(lens, target_range, g, active, &mut rlen_buf);
            if matching_len == 0 {
                continue;
            }
            let glen = (row_count - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
            let lens_ref =
                unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
            *out_word =
                eval_first_probe_lanes(ctx, &probe, &spans, lens_ref, matching_len, |p, _| {
                    ctx.meta.clean_row_starts_with_case::<true>(p, body_needle)
                });
        }
    }

    pub(in crate::page::filter) fn filter_eq_direct_radix(
        self,
        target_rlen: u32,
        body_needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        self.fp.with_radix_ctx(|ctx| {
            with_query_scratch(
                |s| &s.packed_needle,
                |packed| {
                    let state = if ignore_ascii_case {
                        try_pack_radix_eq_needle_ci(ctx.meta, body_needle, packed)
                    } else if try_pack_radix_eq_needle(ctx.meta, body_needle, packed) {
                        TryPackCi::Packed
                    } else {
                        TryPackCi::Impossible
                    };
                    match state {
                        TryPackCi::Packed => {
                            self.scan_eq_direct_radix_packed(ctx, lens, target_rlen, packed, out);
                        }
                        TryPackCi::AmbiguousCase => self.scan_eq_direct_radix_ambiguous_ci(
                            ctx,
                            lens,
                            target_rlen,
                            body_needle,
                            out,
                        ),
                        TryPackCi::Impossible => {}
                    }
                },
            );
            self.patch_page_exceptions(ctx.exceptions, out, |raw| {
                bytes_eq(raw, body_needle, ignore_ascii_case)
            });
        })
    }

    fn scan_between_direct_radix_general(
        self,
        (ctx, lens, probe): (RadixGroupCtx<'_>, IndexedPackedU32<'_>, &RadixFirstProbe),
        (body_lower, body_upper): ByteBounds<'_>,
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) {
        let cp_len = self.fp.cp_len();
        let (all_reject, all_accept) = (probe.is_all_reject(), probe.is_all_accept());
        if all_reject && !empty_matches && !exact_cp_matches {
            return;
        }
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut cand = self.active_word(g);
            if cand == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let exc_mask = if all_accept {
                ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g))
            } else {
                0u64
            };
            let (mut bits, mut check) = (0u64, 0u64);
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let rlen = rlen_buf[lane];
                if rlen == 0 {
                    bits |= u64::from(empty_matches) << lane;
                } else if cp_len > 0 && rlen == cp_len {
                    bits |= u64::from(exact_cp_matches) << lane;
                } else if all_accept {
                    bits |= u64::from(((exc_mask >> lane) & 1) == 0) << lane;
                } else if !all_reject {
                    check |= 1u64 << lane;
                }
            }
            if check != 0 {
                let lens_ref =
                    unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
                bits |=
                    eval_first_probe_lanes(ctx, probe, &spans, lens_ref, check, |packed, rlen| {
                        radix_clean_matches_bounds(ctx.meta, packed, rlen, body_lower, body_upper)
                    });
            }
            *out_word = bits;
        }
    }

    pub(in crate::page::filter) fn filter_between_direct_radix(
        self,
        (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp_len = self.fp.cp_len();
        self.fp.with_radix_ctx(|ctx| {
            if ctx.exceptions.is_none()
                && matches!(ctx.validity, PageValidity::AllValid)
                && let Some(const_len) = lens.constant_value()
            {
                if const_len == 0 {
                    if empty_matches {
                        self.fill_all_active(out);
                    }
                    return;
                }
                if cp_len > 0 && const_len == cp_len {
                    if exact_cp_matches {
                        self.fill_all_active(out);
                    }
                    return;
                }
                if const_len > cp_len {
                    let res_len = (const_len - cp_len) as usize;
                    let step = ctx.meta.packed_len_for_clean_row(res_len);
                    let probe = build_radix_first_probe(ctx.meta, |p, ex, sl| {
                        eval_prefix_between(p, ex, sl, body_lower, body_upper)
                    });
                    scan_fixed_stride_first_probe_groups(
                        self,
                        ctx,
                        &probe,
                        (step, res_len),
                        out,
                        |packed| {
                            radix_clean_matches_bounds(
                                ctx.meta, packed, res_len, body_lower, body_upper,
                            )
                        },
                    );
                    return;
                }
            }
            let probe = build_radix_first_probe(ctx.meta, |p, ex, sl| {
                eval_prefix_between(p, ex, sl, body_lower, body_upper)
            });
            self.scan_between_direct_radix_general(
                (ctx, lens, &probe),
                (body_lower, body_upper),
                (empty_matches, exact_cp_matches),
                out,
            );
            self.patch_page_exceptions(ctx.exceptions, out, |raw| {
                matches_bounds(raw, body_lower, body_upper)
            });
        })
    }

    fn scan_starts_with_direct_radix_general<const IGNORE_ASCII_CASE: bool>(
        self,
        (ctx, lens, probe): (RadixGroupCtx<'_>, IndexedPackedU32<'_>, &RadixFirstProbe),
        body_prefix: &[u8],
        min_rlen: u32,
        out: &mut [u64],
    ) {
        let all_accept = probe.is_all_accept();
        let len_range = LenRange::at_least_u32(min_rlen);
        let row_count = self.fp.num_rows() as usize;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let check = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
            if check == 0 {
                continue;
            }
            if all_accept {
                let exc_mask = ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
                *out_word = check & !exc_mask;
                continue;
            }
            let glen = (row_count - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
            let lens_ref =
                unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
            *out_word = eval_first_probe_lanes(ctx, probe, &spans, lens_ref, check, |packed, _| {
                ctx.meta
                    .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(packed, body_prefix)
            });
        }
    }

    pub(in crate::page::filter) fn filter_starts_with_direct_radix<
        const IGNORE_ASCII_CASE: bool,
    >(
        self,
        body_prefix: &[u8],
        min_rlen: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        self.fp.with_radix_ctx(|ctx| {
            let probe = build_radix_first_probe(ctx.meta, |p, ex, _| {
                eval_prefix_starts_with::<IGNORE_ASCII_CASE>(p, ex, body_prefix)
            });
            if ctx.exceptions.is_none()
                && matches!(ctx.validity, PageValidity::AllValid)
                && let Some(const_len) = lens.constant_value()
            {
                if const_len < min_rlen {
                    return;
                }
                let res_len = (const_len - ctx.cp_len()) as usize;
                let step = ctx.meta.packed_len_for_clean_row(res_len);
                if try_scan_fixed_stride_starts_with_u16::<IGNORE_ASCII_CASE>(
                    self,
                    ctx,
                    (step, body_prefix),
                    out,
                ) {
                    return;
                }
                scan_fixed_stride_first_probe_groups(
                    self,
                    ctx,
                    &probe,
                    (step, res_len),
                    out,
                    |packed| {
                        ctx.meta
                            .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(packed, body_prefix)
                    },
                );
                return;
            }
            if !probe.is_all_reject() {
                self.scan_starts_with_direct_radix_general::<IGNORE_ASCII_CASE>(
                    (ctx, lens, &probe),
                    body_prefix,
                    min_rlen,
                    out,
                );
            }
            self.patch_page_exceptions(ctx.exceptions, out, |raw| {
                raw.len() >= body_prefix.len()
                    && bytes_eq(&raw[..body_prefix.len()], body_prefix, IGNORE_ASCII_CASE)
            });
        })
    }

    fn scan_ends_with_direct_radix_general<const IGNORE_ASCII_CASE: bool>(
        self,
        (ctx, lens, probe): (RadixGroupCtx<'_>, IndexedPackedU32<'_>, &RadixLastProbe),
        (suffix, min_rlen, cp_len): (&[u8], u32, u32),
        out: &mut [u64],
    ) {
        let len_range = LenRange::at_least_u32(min_rlen);
        let row_count = self.fp.num_rows() as usize;
        let mut rbuf = RadixGroupBuf::new();
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let check =
                unpack_group_and_filter_len(lens, len_range, g, active, &mut rbuf.lens.rlens);
            if check == 0 {
                continue;
            }
            let glen = (row_count - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
            if cp_len == 0 {
                rbuf.res_lens[..glen].copy_from_slice(&rbuf.lens.rlens[..glen]);
            } else {
                fill_cp_res_lens(cp_len, &rbuf.lens.rlens[..glen], &mut rbuf.res_lens);
            }
            ctx.compute_group_spans(g, &rbuf.res_lens, &mut rbuf.spans);
            *out_word = eval_ends_with_radix_lanes::<IGNORE_ASCII_CASE>(
                ctx,
                probe,
                &rbuf,
                g * PACKED_GROUP_SIZE,
                check,
                suffix,
            );
        }
    }

    pub(in crate::page::filter) fn filter_ends_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
        self,
        suffix: &[u8],
        min_rlen: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp_len = self.fp.cp_len();
        self.fp.with_radix_ctx(|ctx| {
            let probe = build_radix_last_probe(ctx.meta, |tail, full| {
                eval_suffix_ends_with::<IGNORE_ASCII_CASE>(tail, full, suffix)
            });
            if ctx.exceptions.is_none()
                && matches!(ctx.validity, PageValidity::AllValid)
                && let Some(const_len) = lens.constant_value()
            {
                if const_len < min_rlen {
                    return;
                }
                let plen = cp_len as usize;
                if let Some(res_len) = (const_len as usize).checked_sub(plen)
                    && res_len >= suffix.len()
                {
                    let step = ctx.meta.packed_len_for_clean_row(res_len);
                    if try_scan_fixed_stride_ends_with_u16::<IGNORE_ASCII_CASE>(
                        self,
                        ctx,
                        (step, res_len, suffix),
                        out,
                    ) {
                        return;
                    }
                    scan_fixed_stride_last_probe_groups(
                        self,
                        ctx,
                        &probe,
                        (step, res_len),
                        out,
                        |packed| {
                            ctx.meta.clean_row_ends_with_case::<IGNORE_ASCII_CASE>(
                                packed, res_len, suffix,
                            )
                        },
                    );
                    return;
                }
            }
            if !probe.is_all_reject() || cp_len > 0 {
                self.scan_ends_with_direct_radix_general::<IGNORE_ASCII_CASE>(
                    (ctx, lens, &probe),
                    (suffix, min_rlen, cp_len),
                    out,
                );
            }
            self.patch_page_exceptions(ctx.exceptions, out, |raw| {
                raw.len() >= suffix.len()
                    && bytes_eq(&raw[raw.len() - suffix.len()..], suffix, IGNORE_ASCII_CASE)
            });
        })
    }
}
