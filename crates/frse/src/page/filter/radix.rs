use std::ops::Bound;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use super::scan::{
    DictHitShape, FramedScan, LenRange, bytes_contains, bytes_eq, classify_dict_hits,
    cmp_matches_bounds, has_prefix_needle_overlap, matches_bounds, unpack_group_and_filter_len,
    with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::radix::{
    Alphabet, Alphabet64, NO_DIGIT, NibbleNeedleSimd, NibbleSimdRegisters, PackedAlphabet,
    Radix64NeedleSimd, Radix64SimdRegisters, Radix64Unpack, RadixExceptions, RadixFirstProbe,
    RadixLastProbe, SkeletonContainsPlan, decode_nibble16_simd, decode_radix64_scalar,
    decode_radix64_simd, eval_prefix_between, eval_prefix_eq_ci, eval_prefix_starts_with,
    eval_suffix_ends_with, nibble16_compressed_contains_simd,
};
use crate::errors::FrseError;
use crate::page::prune::strip_prefix_from_bounds;
use crate::page::repr::{
    FramedPage, PageValidity, ParsedRadixMeta, RADIX_MULTI_PREFIX_MAX, RadixGroupBuf,
    RadixGroupCtx, RadixMultiPrefixView,
};
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, set_bit};
use crate::util::bytes::{PreparedSubstring, SimdSubstringScanner, mask8x16_any};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Compressed-domain `Direct + Radix` helpers
// ================================================================================================

#[inline]
fn fill_cp_res_lens(cp_len: u32, rlens: &[u32], res_lens: &mut [u32; PACKED_GROUP_SIZE]) {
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
fn radix_clean_matches_bounds(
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

#[inline]
fn radix_row_matches_bounds(
    ctx: RadixGroupCtx<'_>,
    row_id: usize,
    res_len: usize,
    span: (u32, u32),
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    cmp_matches_bounds(lower, upper, |bound| {
        ctx.row_cmp_lcp(row_id, res_len, span, bound).0
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TryPackCi {
    Packed,
    Impossible,
    AmbiguousCase,
}

pub(super) fn try_pack_radix_eq_needle(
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

fn alphabet_covers_ci<const N: usize>(alphabet: &Alphabet<N>, needle: &[u8]) -> bool {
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
fn fold_alphabet_needle<'a, const N: usize, const IGNORE_ASCII_CASE: bool>(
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

pub(super) fn try_pack_radix_eq_needle_ci(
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
fn eval_first_probe_lanes(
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
pub(super) fn unpack_radix_cp_spans<'a>(
    ctx: RadixGroupCtx<'_>,
    g: usize,
    glen: usize,
    rlen_buf: &'a [u32; PACKED_GROUP_SIZE],
    res_lens: &'a mut [u32; PACKED_GROUP_SIZE],
    spans: &mut [(u32, u32); PACKED_GROUP_SIZE],
) -> &'a [u32; PACKED_GROUP_SIZE] {
    let cp_len = ctx.cp_len();
    if cp_len == 0 {
        ctx.compute_group_spans(g, rlen_buf, spans);
        rlen_buf
    } else {
        fill_cp_res_lens(cp_len, &rlen_buf[..glen], res_lens);
        ctx.compute_group_spans(g, res_lens, spans);
        res_lens
    }
}

#[inline(always)]
fn eval_ends_with_radix_lanes<const IGNORE_ASCII_CASE: bool>(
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
            let pref = ctx.row_prefix(rbuf.ids[lane] as usize);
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

/// True iff `needle` can neither occur inside nor straddle any page prefix (`const_prefix` or
/// `RadixMultiPrefix`), so `contains(prefix + body, needle) == contains(body, needle)`.
pub(super) fn can_use_direct_radix_contains(
    fp: FramedPage<'_>,
    cp: &[u8],
    needle: &[u8],
    ignore_ascii_case: bool,
) -> Result<bool, FrseError> {
    if !cp.is_empty() && has_prefix_needle_overlap(cp, needle, ignore_ascii_case) {
        return Ok(false);
    }
    if let Some(rmp) = fp.radix_multi_prefix()? {
        for id in 0..rmp.prefix_count() {
            let p = rmp.prefix(id);
            if bytes_contains(p, needle, ignore_ascii_case)
                || has_prefix_needle_overlap(p, needle, ignore_ascii_case)
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[inline(always)]
fn unpack_direct_radix_res_lens<'a>(
    ctx: RadixGroupCtx<'_>,
    g: usize,
    glen: usize,
    rlen_buf: &'a [u32; PACKED_GROUP_SIZE],
    id_buf: &mut [u32; PACKED_GROUP_SIZE],
    res_lens: &'a mut [u32; PACKED_GROUP_SIZE],
) -> &'a [u32; PACKED_GROUP_SIZE] {
    if let Some(rmp) = ctx.rmp {
        let _ = rmp.unpack_ids_group(g, id_buf);
        rmp.fill_res_lens(&rlen_buf[..glen], id_buf, res_lens);
        res_lens
    } else if ctx.cp_len() == 0 {
        rlen_buf
    } else {
        fill_cp_res_lens(ctx.cp_len(), &rlen_buf[..glen], res_lens);
        res_lens
    }
}

/// Scan a single L1-hot group buffer of decoded rows with one flat SIMD substring search,
/// rejecting matches that straddle row boundaries.
#[inline]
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

#[inline]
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
    let payload_len = payload.len();
    let (mut count, mut total_len) = (0usize, 0usize);
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let rlen = rlen_buf[lane] as usize;
        let (ps, pe) = (rspans[lane].0 as usize, rspans[lane].1 as usize);
        if ps >= pe {
            continue;
        }
        if group_buf.len() < total_len + rlen + 64 {
            group_buf.resize(total_len + rlen + 64, 0);
        }
        if ps + 64 <= payload_len {
            decode_radix64_simd(
                payload,
                ps..pe,
                rlen,
                r64_regs,
                alphabet,
                &mut group_buf[total_len..],
            );
        } else {
            decode_radix64_scalar(
                &payload[ps..pe],
                rlen,
                alphabet,
                &mut group_buf[total_len..total_len + rlen],
            );
        }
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
#[inline(always)]
fn packed_slice_eq(a: &[u8], b: &[u8]) -> bool {
    let len = b.len();
    if a.len() != len {
        return false;
    }
    match len {
        16 => {
            u128::from_ne_bytes(*a.first_chunk::<16>().expect("len == 16"))
                == u128::from_ne_bytes(*b.first_chunk::<16>().expect("len == 16"))
        }
        17..=32 => {
            let tail = len - 16;
            u128::from_ne_bytes(*a.first_chunk::<16>().expect("len >= 17"))
                == u128::from_ne_bytes(*b.first_chunk::<16>().expect("len >= 17"))
                && u128::from_ne_bytes(*a[tail..].first_chunk::<16>().expect("tail >= 16"))
                    == u128::from_ne_bytes(*b[tail..].first_chunk::<16>().expect("tail >= 16"))
        }
        8..=15 => {
            let tail = len - 8;
            u64::from_ne_bytes(*a.first_chunk::<8>().expect("len >= 8"))
                == u64::from_ne_bytes(*b.first_chunk::<8>().expect("len >= 8"))
                && u64::from_ne_bytes(*a[tail..].first_chunk::<8>().expect("tail >= 8"))
                    == u64::from_ne_bytes(*b[tail..].first_chunk::<8>().expect("tail >= 8"))
        }
        4..=7 => {
            let tail = len - 4;
            u32::from_ne_bytes(*a.first_chunk::<4>().expect("len >= 4"))
                == u32::from_ne_bytes(*b.first_chunk::<4>().expect("len >= 4"))
                && u32::from_ne_bytes(*a[tail..].first_chunk::<4>().expect("tail >= 4"))
                    == u32::from_ne_bytes(*b[tail..].first_chunk::<4>().expect("tail >= 4"))
        }
        _ if len > 32 => {
            let (&ah, ar) = a.split_first_chunk::<16>().expect("len > 32");
            let (&bh, br) = b.split_first_chunk::<16>().expect("len > 32");
            u128::from_ne_bytes(ah) == u128::from_ne_bytes(bh) && ar == br
        }
        _ => a == b,
    }
}

#[inline(always)]
fn scan_fixed_stride_groups_with(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    use_out_as_cand: bool,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = if use_out_as_cand {
            *out_word
        } else {
            scan.active_word(g)
        };
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut bits = 0u64;
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            for (lane, row) in group_slice.chunks_exact(step).enumerate() {
                if pred(row) {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                if pred(&payload[s..s + step]) {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

fn scan_fixed_stride_eq_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    packed: &[u8],
    use_out_as_cand: bool,
    out: &mut [u64],
) {
    let step = packed.len();
    match step {
        16 => {
            let target = u128::from_ne_bytes(*packed.first_chunk::<16>().expect("len == 16"));
            scan_fixed_stride_groups_with(scan, ctx, 16, use_out_as_cand, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len == 16")) == target
            });
        }
        17..=32 => {
            let head = u128::from_ne_bytes(*packed.first_chunk::<16>().expect("len >= 17"));
            let tail_off = step - 16;
            let tail =
                u128::from_ne_bytes(*packed[tail_off..].first_chunk::<16>().expect("tail >= 16"));
            scan_fixed_stride_groups_with(scan, ctx, step, use_out_as_cand, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len >= 17")) == head
                    && u128::from_ne_bytes(
                        *s[tail_off..].first_chunk::<16>().expect("row tail >= 16"),
                    ) == tail
            });
        }
        8..=15 => {
            let head = u64::from_ne_bytes(*packed.first_chunk::<8>().expect("len >= 8"));
            let tail_off = step - 8;
            let tail =
                u64::from_ne_bytes(*packed[tail_off..].first_chunk::<8>().expect("tail >= 8"));
            scan_fixed_stride_groups_with(scan, ctx, step, use_out_as_cand, out, |s| {
                u64::from_ne_bytes(*s.first_chunk::<8>().expect("row len >= 8")) == head
                    && u64::from_ne_bytes(*s[tail_off..].first_chunk::<8>().expect("row tail >= 8"))
                        == tail
            });
        }
        4..=7 => {
            let head = u32::from_ne_bytes(*packed.first_chunk::<4>().expect("len >= 4"));
            let tail_off = step - 4;
            let tail =
                u32::from_ne_bytes(*packed[tail_off..].first_chunk::<4>().expect("tail >= 4"));
            scan_fixed_stride_groups_with(scan, ctx, step, use_out_as_cand, out, |s| {
                u32::from_ne_bytes(*s.first_chunk::<4>().expect("row len >= 4")) == head
                    && u32::from_ne_bytes(*s[tail_off..].first_chunk::<4>().expect("row tail >= 4"))
                        == tail
            });
        }
        _ if step > 32 => {
            let (&head_bytes, rest) = packed.split_first_chunk::<16>().expect("len > 32");
            let head = u128::from_ne_bytes(head_bytes);
            scan_fixed_stride_groups_with(scan, ctx, step, use_out_as_cand, out, |s| {
                let (&c, r) = s.split_first_chunk::<16>().expect("row len > 32");
                u128::from_ne_bytes(c) == head && r == rest
            });
        }
        _ => {
            scan_fixed_stride_groups_with(scan, ctx, step, use_out_as_cand, out, |s| s == packed);
        }
    }
}

#[inline(always)]
fn scan_fixed_stride_lut_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, cand_mask): (usize, Option<&[u64]>),
    out: &mut [u64],
    mut lookup: impl FnMut(&[u8]) -> Verdict,
    mut verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (idx, (g, out_word)) in scan.groups(out).enumerate() {
        let mut active = match cand_mask {
            Some(cand) => cand[idx],
            None => scan.active_word(g),
        };
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let (mut bits, mut undecided) = (0u64, 0u64);
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            let step2 = step * 2;
            let step3 = step * 3;
            for (chunk_idx, quad) in group_slice.chunks_exact(step * 4).enumerate() {
                let (a0, u0) = lookup(&quad[..step]).accept_undecided_bits();
                let (a1, u1) = lookup(&quad[step..step2]).accept_undecided_bits();
                let (a2, u2) = lookup(&quad[step2..step3]).accept_undecided_bits();
                let (a3, u3) = lookup(&quad[step3..]).accept_undecided_bits();
                let acc4 = a0 | (a1 << 1) | (a2 << 2) | (a3 << 3);
                let und4 = u0 | (u1 << 1) | (u2 << 2) | (u3 << 3);
                let shift = chunk_idx * 4;
                bits |= acc4 << shift;
                undecided |= und4 << shift;
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                let (acc, und) = lookup(&payload[s..s + step]).accept_undecided_bits();
                bits |= acc << lane;
                undecided |= und << lane;
            }
        }
        while undecided != 0 {
            let lane = undecided.trailing_zeros() as usize;
            undecided &= undecided - 1;
            let s = base + lane * step;
            if verify_undecided(&payload[s..s + step]) {
                bits |= 1u64 << lane;
            }
        }
        if cand_mask.is_some() {
            *out_word |= bits;
        } else {
            *out_word = bits;
        }
    }
}

fn scan_fixed_stride_first_probe_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    probe: &RadixFirstProbe,
    (step, res_len, cand_mask): (usize, usize, Option<&[u64]>),
    out: &mut [u64],
    verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    match probe {
        RadixFirstProbe::All(Verdict::Reject) => {}
        RadixFirstProbe::All(Verdict::Accept) => {
            if let Some(cand) = cand_mask {
                for (dst, &src) in out.iter_mut().zip(cand) {
                    *dst |= src;
                }
            } else {
                scan.fill_all_active(out);
            }
        }
        RadixFirstProbe::All(Verdict::Undecided) => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, cand_mask),
                out,
                |_| Verdict::Undecided,
                verify_undecided,
            );
        }
        RadixFirstProbe::Nibble16 { single, .. } if res_len == 1 => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, cand_mask),
                out,
                |row| single[usize::from(row[0] & 0x0F)],
                verify_undecided,
            );
        }
        RadixFirstProbe::Nibble16 { pair: lut, .. } | RadixFirstProbe::Skeleton { lut } => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, cand_mask),
                out,
                |row| lut[usize::from(row[0])],
                verify_undecided,
            );
        }
        RadixFirstProbe::Radix64 { lut } => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, cand_mask),
                out,
                |row| lut[usize::from(row[0] & 0x3F)],
                verify_undecided,
            );
        }
    }
}

fn scan_fixed_stride_radix64_last_probe(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lut: &[Verdict; 64],
    (step, res_len): (usize, usize),
    out: &mut [u64],
    verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    let last = step - 1;
    match res_len & 3 {
        0 => scan_fixed_stride_lut_groups(
            scan,
            ctx,
            (step, None),
            out,
            |row| lut[usize::from(row[last] >> 2)],
            verify_undecided,
        ),
        1 => scan_fixed_stride_lut_groups(
            scan,
            ctx,
            (step, None),
            out,
            |row| lut[usize::from(row[last] & 0x3F)],
            verify_undecided,
        ),
        2 => {
            let prev = step - 2;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, None),
                out,
                |row| lut[usize::from((row[prev] >> 6) | ((row[last] & 0x0F) << 2))],
                verify_undecided,
            );
        }
        _ => {
            let prev = step - 2;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, None),
                out,
                |row| lut[usize::from((row[prev] >> 4) | ((row[last] & 0x03) << 4))],
                verify_undecided,
            );
        }
    }
}

fn scan_fixed_stride_last_probe_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    probe: &RadixLastProbe,
    (step, res_len): (usize, usize),
    out: &mut [u64],
    verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    match probe {
        RadixLastProbe::All(Verdict::Reject) => {}
        RadixLastProbe::All(Verdict::Accept) => scan.fill_all_active(out),
        RadixLastProbe::All(Verdict::Undecided) => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, None),
                out,
                |_| Verdict::Undecided,
                verify_undecided,
            );
        }
        RadixLastProbe::Nibble16 { even, .. } if (res_len & 1) == 0 => {
            let last = step - 1;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, None),
                out,
                |row| even[usize::from(row[last])],
                verify_undecided,
            );
        }
        RadixLastProbe::Nibble16 { odd, .. } => {
            let last = step - 1;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, None),
                out,
                |row| odd[usize::from(row[last] & 0x0F)],
                verify_undecided,
            );
        }
        RadixLastProbe::Skeleton { lut } => {
            let last = step - 1;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                (step, None),
                out,
                |row| lut[usize::from(row[last])],
                verify_undecided,
            );
        }
        RadixLastProbe::Radix64 { lut } => {
            scan_fixed_stride_radix64_last_probe(
                scan,
                ctx,
                lut,
                (step, res_len),
                out,
                verify_undecided,
            );
        }
    }
}

#[inline(always)]
fn scan_fixed_stride_cand_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, use_out_as_cand): (usize, bool),
    out: &mut [u64],
    mut quick_pass: impl FnMut(&[u8]) -> bool,
    mut verify: impl FnMut(&[u8]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = if use_out_as_cand {
            *out_word
        } else {
            scan.active_word(g)
        };
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut cand = 0u64;
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            let step2 = step * 2;
            let step3 = step * 3;
            for (chunk_idx, quad) in group_slice.chunks_exact(step * 4).enumerate() {
                let c0 = u64::from(quick_pass(&quad[..step]));
                let c1 = u64::from(quick_pass(&quad[step..step2]));
                let c2 = u64::from(quick_pass(&quad[step2..step3]));
                let c3 = u64::from(quick_pass(&quad[step3..]));
                cand |= (c0 | (c1 << 1) | (c2 << 2) | (c3 << 3)) << (chunk_idx * 4);
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                if quick_pass(&payload[s..s + step]) {
                    cand |= 1u64 << lane;
                }
            }
        }
        let mut bits = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let s = base + lane * step;
            if verify(&payload[s..s + step]) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

/// Returns `(d_lo, d_hi)` of the 1 or 2 `Alphabet64` digits matching `byte` under ASCII CI,
/// or `None` if no digit matches.
#[inline]
fn radix64_ci_digit_pair(alphabet: &Alphabet64, byte: u8) -> Option<(u8, u8)> {
    let inv = alphabet.inverse();
    let d0 = inv[usize::from(byte)];
    let d1 = if byte.is_ascii_alphabetic() {
        inv[usize::from(byte ^ 0x20)]
    } else {
        NO_DIGIT
    };
    match (d0 != NO_DIGIT, d1 != NO_DIGIT) {
        (true, true) => Some((d0, d1)),
        (true, false) => Some((d0, d0)),
        (false, true) => Some((d1, d1)),
        (false, false) => None,
    }
}

fn scan_fixed_stride_ambiguous_ci_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (probe, step, res_len, needle): (&RadixFirstProbe, usize, usize, &[u8]),
    use_out_as_cand: bool,
    out: &mut [u64],
) {
    if let ParsedRadixMeta::Radix64 { alphabet } = ctx.meta
        && needle.len() >= 2
        && step >= 2
    {
        let (Some((d0a, d0b)), Some((d1a, d1b))) = (
            radix64_ci_digit_pair(alphabet, needle[0]),
            radix64_ci_digit_pair(alphabet, needle[1]),
        ) else {
            if use_out_as_cand {
                out.fill(0);
            }
            return;
        };
        let v0 = d0a | ((d1a & 0x03) << 6);
        let v1 = d0b | ((d1a & 0x03) << 6);
        let v2 = d0a | ((d1b & 0x03) << 6);
        let v3 = d0b | ((d1b & 0x03) << 6);
        let h0 = d1a >> 2;
        let h1 = d1b >> 2;
        scan_fixed_stride_cand_groups(
            scan,
            ctx,
            (step, use_out_as_cand),
            out,
            |row| {
                let b = row[0];
                (b == v0) | (b == v1) | (b == v2) | (b == v3)
            },
            |row| {
                let h = row[1] & 0x0F;
                (h == h0 || h == h1) && ctx.meta.clean_row_starts_with_case::<true>(row, needle)
            },
        );
        return;
    }
    scan_fixed_stride_groups_with(scan, ctx, step, use_out_as_cand, out, |row| {
        match probe.probe(row, res_len) {
            Verdict::Reject => false,
            Verdict::Accept => true,
            Verdict::Undecided => ctx.meta.clean_row_starts_with_case::<true>(row, needle),
        }
    });
}

/// Fast 2-byte (`u16`) fixed-stride prefilter for `starts_with` on clean constant-length
/// `Radix64` (`prefix.len() >= 3`) or `Nibble16` (`prefix.len() >= 4`) when the prefix folds
/// uniquely into the alphabet (exact or single-case ASCII-CI).
fn try_scan_fixed_stride_starts_with_u16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, body_prefix): (usize, &[u8]),
    out: &mut [u64],
) -> bool {
    let mut folded = Vec::new();
    match ctx.meta {
        ParsedRadixMeta::Radix64 { alphabet } if body_prefix.len() >= 3 && step >= 2 => {
            let Some(target) =
                fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, body_prefix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let (d0, d1, d2) = (
                inv[usize::from(target[0])],
                inv[usize::from(target[1])],
                inv[usize::from(target[2])],
            );
            let exp = u16::from_ne_bytes([d0 | ((d1 & 0x03) << 6), (d1 >> 2) | ((d2 & 0x0F) << 4)]);
            scan_fixed_stride_cand_groups(
                scan,
                ctx,
                (step, false),
                out,
                |row| u16::from_ne_bytes(*row.first_chunk::<2>().expect("step >= 2")) == exp,
                |row| {
                    ctx.meta
                        .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(row, body_prefix)
                },
            );
            true
        }
        ParsedRadixMeta::Nibble16 { alphabet } if body_prefix.len() >= 4 && step >= 2 => {
            let Some(target) =
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, body_prefix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let exp = u16::from_ne_bytes([
                inv[usize::from(target[0])] | (inv[usize::from(target[1])] << 4),
                inv[usize::from(target[2])] | (inv[usize::from(target[3])] << 4),
            ]);
            if body_prefix.len() == 4 {
                scan_fixed_stride_groups_with(scan, ctx, step, false, out, |row| {
                    u16::from_ne_bytes(*row.first_chunk::<2>().expect("step >= 2")) == exp
                });
            } else {
                scan_fixed_stride_cand_groups(
                    scan,
                    ctx,
                    (step, false),
                    out,
                    |row| u16::from_ne_bytes(*row.first_chunk::<2>().expect("step >= 2")) == exp,
                    |row| {
                        ctx.meta
                            .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(row, body_prefix)
                    },
                );
            }
            true
        }
        _ => false,
    }
}

/// Fast 2-byte (`u16`) fixed-stride prefilter for `ends_with` on clean constant-length
/// `Radix64` (`res_len % 4 == 0`, `suffix.len() >= 3`) or `Nibble16` (`res_len % 2 == 0`,
/// `suffix.len() >= 4`) when the suffix folds uniquely into the alphabet.
fn try_scan_fixed_stride_ends_with_u16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, res_len, suffix): (usize, usize, &[u8]),
    out: &mut [u64],
) -> bool {
    let mut folded = Vec::new();
    let tail_off = step.saturating_sub(2);
    let read_tail =
        |row: &[u8]| u16::from_ne_bytes(*row[tail_off..].first_chunk::<2>().expect("step >= 2"));
    let verify = |row: &[u8]| {
        ctx.meta
            .clean_row_ends_with_case::<IGNORE_ASCII_CASE>(row, res_len, suffix)
    };
    match ctx.meta {
        ParsedRadixMeta::Radix64 { alphabet }
            if res_len.is_multiple_of(4) && suffix.len() >= 3 && step >= 2 =>
        {
            let Some(t) =
                fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, suffix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let n = t.len();
            let (s0, s1, s2) = (
                inv[usize::from(t[n - 3])],
                inv[usize::from(t[n - 2])],
                inv[usize::from(t[n - 1])],
            );
            let exp = u16::from_ne_bytes([(s0 >> 2) | ((s1 & 0x0F) << 4), (s1 >> 4) | (s2 << 2)]);
            scan_fixed_stride_cand_groups(
                scan,
                ctx,
                (step, false),
                out,
                |r| read_tail(r) == exp,
                verify,
            );
            true
        }
        ParsedRadixMeta::Nibble16 { alphabet }
            if res_len.is_multiple_of(2) && suffix.len() >= 4 && step >= 2 =>
        {
            let Some(t) =
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, suffix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let n = t.len();
            let exp = u16::from_ne_bytes([
                inv[usize::from(t[n - 4])] | (inv[usize::from(t[n - 3])] << 4),
                inv[usize::from(t[n - 2])] | (inv[usize::from(t[n - 1])] << 4),
            ]);
            if suffix.len() == 4 {
                scan_fixed_stride_groups_with(scan, ctx, step, false, out, |r| read_tail(r) == exp);
            } else {
                scan_fixed_stride_cand_groups(
                    scan,
                    ctx,
                    (step, false),
                    out,
                    |r| read_tail(r) == exp,
                    verify,
                );
            }
            true
        }
        _ => false,
    }
}

// ================================================================================================
// Compressed-domain `RadixMultiPrefix` and `Direct + Radix` filters
// ================================================================================================

type ByteBounds<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

impl FramedScan<'_> {
    fn scan_rmp_radix_groups(
        self,
        rmp: RadixMultiPrefixView<'_>,
        out: &mut [u64],
        mut classify_lane: impl FnMut(u32, usize) -> Verdict,
        mut check_tail: impl FnMut(RadixGroupCtx<'_>, usize, usize, usize, (u32, u32)) -> bool,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        self.fp.with_radix_ctx(|ctx| {
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut id_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            for (g, out_word) in self.groups(out) {
                let mut active = self.active_word(g);
                if active == 0 {
                    continue;
                }
                let glen = lens.unpack_group(g, &mut rlen_buf);
                let _ = rmp.unpack_ids_group(g, &mut id_buf);
                let mut bits = 0u64;
                let mut need_tail = 0u64;
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    match classify_lane(rlen_buf[lane], id_buf[lane] as usize) {
                        Verdict::Reject => {}
                        Verdict::Accept => bits |= 1u64 << lane,
                        Verdict::Undecided => need_tail |= 1u64 << lane,
                    }
                }
                if need_tail != 0 {
                    rmp.fill_res_lens(&rlen_buf[..glen], &id_buf, &mut res_lens);
                    ctx.compute_group_spans(g, &res_lens, &mut spans);
                    let base = g * PACKED_GROUP_SIZE;
                    while need_tail != 0 {
                        let lane = need_tail.trailing_zeros() as usize;
                        need_tail &= need_tail - 1;
                        if check_tail(
                            ctx,
                            base + lane,
                            id_buf[lane] as usize,
                            res_lens[lane] as usize,
                            spans[lane],
                        ) {
                            bits |= 1u64 << lane;
                        }
                    }
                }
                *out_word = bits;
            }
        })
    }

    pub(super) fn fill_rmp_prefix_matches(
        self,
        rmp: RadixMultiPrefixView<'_>,
        hit_shape: DictHitShape,
        hit_bits: &[u64],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if matches!(hit_shape, DictHitShape::Empty) {
            return Ok(());
        }
        if matches!(hit_shape, DictHitShape::All) {
            self.fill_all_active(out);
            return Ok(());
        }
        let validity_bitmap = match self.fp.validity() {
            PageValidity::AllNull => return Ok(()),
            PageValidity::AllValid => None,
            PageValidity::Bitmap(b) => Some(b),
        };
        let active = ActiveRows::new(
            self.scope.selection_mask,
            validity_bitmap,
            self.fp.num_rows(),
            self.scope.start..self.scope.end,
        )?;
        let ids = rmp.ids();
        match hit_shape {
            DictHitShape::Single(id) => ids.filter_id_eq(id, active, out),
            DictHitShape::Range(lo, hi) => ids.filter_id_range(lo..hi, active, out),
            DictHitShape::Set => ids.filter_hit_set(hit_bits, active, out),
            DictHitShape::Empty | DictHitShape::All => unreachable!("handled above"),
        }
        Ok(())
    }

    fn try_filter_eq_rmp_const_len(
        self,
        rmp: RadixMultiPrefixView<'_>,
        (needle, plen, ignore_ascii_case): (&[u8], usize, bool),
        hit_shape: DictHitShape,
        hit_bits: &[u64],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        self.fp.with_radix_ctx(|ctx| {
            if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
                return Ok(false);
            }
            if needle.len() == plen {
                self.fill_rmp_prefix_matches(rmp, hit_shape, hit_bits, out)?;
                return Ok(true);
            }
            let tail_expected = &needle[plen..];
            let res_len = tail_expected.len();
            let step = ctx.meta.packed_len_for_clean_row(res_len);
            with_query_scratch(
                |s| &s.packed_needle,
                |packed| {
                    let state = if ignore_ascii_case {
                        try_pack_radix_eq_needle_ci(ctx.meta, tail_expected, packed)
                    } else if try_pack_radix_eq_needle(ctx.meta, tail_expected, packed) {
                        TryPackCi::Packed
                    } else {
                        TryPackCi::Impossible
                    };
                    match state {
                        TryPackCi::Impossible => Ok(true),
                        TryPackCi::Packed => {
                            assert_eq!(
                                packed.len(),
                                step,
                                "packed radix needle length must match clean row step"
                            );
                            self.fill_rmp_prefix_matches(rmp, hit_shape, hit_bits, out)?;
                            scan_fixed_stride_eq_groups(self, ctx, packed, true, out);
                            Ok(true)
                        }
                        TryPackCi::AmbiguousCase => {
                            let probe = build_radix_first_probe(ctx.meta, |p, _, _| {
                                eval_prefix_eq_ci(p, tail_expected)
                            });
                            if probe.is_all_reject() {
                                return Ok(true);
                            }
                            self.fill_rmp_prefix_matches(rmp, hit_shape, hit_bits, out)?;
                            scan_fixed_stride_ambiguous_ci_groups(
                                self,
                                ctx,
                                (&probe, step, res_len, tail_expected),
                                true,
                                out,
                            );
                            Ok(true)
                        }
                    }
                },
            )
        })?
    }

    fn scan_eq_rmp_radix_general(
        self,
        rmp: RadixMultiPrefixView<'_>,
        lens: IndexedPackedU32<'_>,
        (needle, target_len, ignore_ascii_case): (&[u8], u32, bool),
        prefix_ok: &[bool; RADIX_MULTI_PREFIX_MAX],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let target_range = LenRange::exact(target_len);
        self.fp.with_radix_ctx(|ctx| {
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut id_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            for (g, out_word) in self.groups(out) {
                let active = self.active_word(g);
                if active == 0 {
                    continue;
                }
                let mut cand =
                    unpack_group_and_filter_len(lens, target_range, g, active, &mut rlen_buf);
                if cand == 0 {
                    continue;
                }
                let glen = rmp.unpack_ids_group(g, &mut id_buf);
                let (mut bits, mut need_tail) = (0u64, 0u64);
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    let id = id_buf[lane] as usize;
                    if !prefix_ok[id] {
                        continue;
                    }
                    if rmp.prefix_len(id) == needle.len() {
                        bits |= 1u64 << lane;
                    } else {
                        need_tail |= 1u64 << lane;
                    }
                }
                if need_tail != 0 {
                    rmp.fill_res_lens(&rlen_buf[..glen], &id_buf, &mut res_lens);
                    ctx.compute_group_spans(g, &res_lens, &mut spans);
                    let base = g * PACKED_GROUP_SIZE;
                    while need_tail != 0 {
                        let lane = need_tail.trailing_zeros() as usize;
                        need_tail &= need_tail - 1;
                        let tail_expected = &needle[rmp.prefix_len(id_buf[lane] as usize)..];
                        let matched = if ignore_ascii_case {
                            ctx.row_starts_with_case::<true>(
                                base + lane,
                                spans[lane],
                                tail_expected,
                            )
                        } else {
                            ctx.row_starts_with_case::<false>(
                                base + lane,
                                spans[lane],
                                tail_expected,
                            )
                        };
                        if matched {
                            bits |= 1u64 << lane;
                        }
                    }
                }
                *out_word = bits;
            }
        })
    }

    pub(super) fn filter_eq_radix_multi_prefix(
        self,
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Ok(target_len) = u32::try_from(needle.len()) else {
            return Ok(());
        };
        let rmp = self
            .fp
            .radix_multi_prefix()?
            .expect("caller checked radix_multi_prefix");
        let pcount = rmp.prefix_count();
        let mut prefix_ok = [false; RADIX_MULTI_PREFIX_MAX];
        let mut hit_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
        for (id, slot) in prefix_ok.iter_mut().enumerate().take(pcount) {
            let p = rmp.prefix(id);
            let ok = needle.len() >= p.len() && bytes_eq(&needle[..p.len()], p, ignore_ascii_case);
            *slot = ok;
            if ok {
                hit_bits[id >> 6] |= 1u64 << (id & 63);
            }
        }
        let hit_shape = classify_dict_hits(
            &hit_bits,
            u32::try_from(pcount).expect("prefix count < 256 fits u32"),
        );
        if matches!(hit_shape, DictHitShape::Empty) {
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        if let (Some(const_len), Some(plen)) = (lens.constant_value(), rmp.uniform_prefix_len()) {
            if const_len != target_len {
                return Ok(());
            }
            if self.try_filter_eq_rmp_const_len(
                rmp,
                (needle, plen, ignore_ascii_case),
                hit_shape,
                &hit_bits,
                out,
            )? {
                return Ok(());
            }
        }
        self.scan_eq_rmp_radix_general(
            rmp,
            lens,
            (needle, target_len, ignore_ascii_case),
            &prefix_ok,
            out,
        )
    }

    fn try_filter_starts_with_rmp_const_len(
        self,
        rmp: RadixMultiPrefixView<'_>,
        (const_len, plen, tail_prefix, ignore_ascii_case): (u32, usize, &[u8], bool),
        (undecided_shape, undecided_bits): (DictHitShape, &[u64]),
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        self.fp.with_radix_ctx(|ctx| {
            if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
                return Ok(false);
            }
            let Some(res_len) = (const_len as usize).checked_sub(plen) else {
                return Ok(false);
            };
            let step = ctx.meta.packed_len_for_clean_row(res_len);
            let probe = build_radix_first_probe(ctx.meta, |p, ex, _| {
                if ignore_ascii_case {
                    eval_prefix_starts_with::<true>(p, ex, tail_prefix)
                } else {
                    eval_prefix_starts_with::<false>(p, ex, tail_prefix)
                }
            });
            if probe.is_all_reject() {
                return Ok(true);
            }
            with_query_scratch(
                |s| &s.dict_hits,
                |cand_buf| {
                    cand_buf.clear();
                    cand_buf.resize(out.len(), 0);
                    self.fill_rmp_prefix_matches(rmp, undecided_shape, undecided_bits, cand_buf)?;
                    scan_fixed_stride_first_probe_groups(
                        self,
                        ctx,
                        &probe,
                        (step, res_len, Some(cand_buf)),
                        out,
                        |packed| {
                            if ignore_ascii_case {
                                ctx.meta
                                    .clean_row_starts_with_case::<true>(packed, tail_prefix)
                            } else {
                                ctx.meta
                                    .clean_row_starts_with_case::<false>(packed, tail_prefix)
                            }
                        },
                    );
                    Ok(true)
                },
            )
        })?
    }

    pub(super) fn filter_starts_with_radix_multi_prefix(
        self,
        prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Ok(min_len) = u32::try_from(prefix.len()) else {
            return Ok(());
        };
        let rmp = self
            .fp
            .radix_multi_prefix()?
            .expect("caller checked radix_multi_prefix");
        let pcount = rmp.prefix_count();
        let pcount_u32 = u32::try_from(pcount).expect("prefix count < 256 fits u32");
        let mut verdicts = [Verdict::Reject; RADIX_MULTI_PREFIX_MAX];
        let mut accept_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
        let mut undecided_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
        let mut any_possible = false;
        for (id, slot) in verdicts.iter_mut().enumerate().take(pcount) {
            let p = rmp.prefix(id);
            let m = p.len().min(prefix.len());
            *slot = if !bytes_eq(&p[..m], &prefix[..m], ignore_ascii_case) {
                Verdict::Reject
            } else if p.len() >= prefix.len() {
                accept_bits[id >> 6] |= 1u64 << (id & 63);
                Verdict::Accept
            } else {
                undecided_bits[id >> 6] |= 1u64 << (id & 63);
                Verdict::Undecided
            };
            any_possible |= *slot != Verdict::Reject;
        }
        if !any_possible {
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        if let (Some(const_len), Some(plen)) = (lens.constant_value(), rmp.uniform_prefix_len()) {
            if const_len < min_len {
                return Ok(());
            }
            if plen >= prefix.len() {
                let shape = classify_dict_hits(&accept_bits, pcount_u32);
                return self.fill_rmp_prefix_matches(rmp, shape, &accept_bits, out);
            }
            let shape = classify_dict_hits(&undecided_bits, pcount_u32);
            if self.try_filter_starts_with_rmp_const_len(
                rmp,
                (const_len, plen, &prefix[plen..], ignore_ascii_case),
                (shape, &undecided_bits),
                out,
            )? {
                return Ok(());
            }
        }
        self.scan_rmp_radix_groups(
            rmp,
            out,
            |rlen, id| {
                if rlen < min_len {
                    Verdict::Reject
                } else {
                    verdicts[id]
                }
            },
            |ctx, row, id, _, span| {
                let tail_prefix = &prefix[rmp.prefix_len(id)..];
                if ignore_ascii_case {
                    ctx.row_starts_with_case::<true>(row, span, tail_prefix)
                } else {
                    ctx.row_starts_with_case::<false>(row, span, tail_prefix)
                }
            },
        )
    }

    fn scan_rmp_undecided_const_len(
        self,
        (rmp, ctx): (RadixMultiPrefixView<'_>, RadixGroupCtx<'_>),
        (res_len, undecided_ids): (usize, &[usize]),
        body_bounds: &[ByteBounds<'_>],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let step = ctx.meta.packed_len_for_clean_row(res_len);
        let active = ActiveRows::new(
            self.scope.selection_mask,
            None,
            self.fp.num_rows(),
            self.scope.start..self.scope.end,
        )?;
        let ids = rmp.ids();
        with_query_scratch(
            |s| &s.dict_hits,
            |cand_buf| {
                cand_buf.resize(out.len(), 0);
                let cand_slice = &mut cand_buf[..out.len()];
                for &uid in undecided_ids {
                    let (blo, bhi) = body_bounds[uid];
                    let probe = build_radix_first_probe(ctx.meta, |p, ex, sl| {
                        eval_prefix_between(p, ex, sl, blo, bhi)
                    });
                    if probe.is_all_reject() {
                        continue;
                    }
                    ids.filter_id_eq(
                        u32::try_from(uid).expect("prefix id < 256 fits u32"),
                        active,
                        cand_slice,
                    );
                    scan_fixed_stride_first_probe_groups(
                        self,
                        ctx,
                        &probe,
                        (step, res_len, Some(cand_slice)),
                        out,
                        |packed| radix_clean_matches_bounds(ctx.meta, packed, res_len, blo, bhi),
                    );
                }
            },
        );
        Ok(())
    }

    fn try_filter_between_rmp_const_len(
        self,
        rmp: RadixMultiPrefixView<'_>,
        (const_len, plen, empty_matches): (u32, usize, bool),
        (verdicts, exact_prefix_matches): (&[Verdict], &[bool]),
        body_bounds: &[ByteBounds<'_>],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let pcount = rmp.prefix_count();
        let pcount_u32 = u32::try_from(pcount).expect("prefix count < 256 fits u32");
        self.fp.with_radix_ctx(|ctx| {
            if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
                return Ok(false);
            }
            let clen = const_len as usize;
            if clen == 0 {
                if empty_matches {
                    self.fill_all_active(out);
                }
                return Ok(true);
            }
            if clen < plen {
                return Ok(false);
            }
            if clen == plen {
                let mut exact_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
                for (id, &ok) in exact_prefix_matches.iter().enumerate().take(pcount) {
                    if ok {
                        exact_bits[id >> 6] |= 1u64 << (id & 63);
                    }
                }
                let shape = classify_dict_hits(&exact_bits, pcount_u32);
                self.fill_rmp_prefix_matches(rmp, shape, &exact_bits, out)?;
                return Ok(true);
            }
            let mut accept_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
            let mut undecided_ids = [0usize; RADIX_MULTI_PREFIX_MAX];
            let mut undecided_count = 0usize;
            for (id, &v) in verdicts.iter().enumerate().take(pcount) {
                match v {
                    Verdict::Accept => accept_bits[id >> 6] |= 1u64 << (id & 63),
                    Verdict::Undecided => {
                        undecided_ids[undecided_count] = id;
                        undecided_count += 1;
                    }
                    Verdict::Reject => {}
                }
            }
            let accept_shape = classify_dict_hits(&accept_bits, pcount_u32);
            self.fill_rmp_prefix_matches(rmp, accept_shape, &accept_bits, out)?;
            if undecided_count > 0 {
                self.scan_rmp_undecided_const_len(
                    (rmp, ctx),
                    (clen - plen, &undecided_ids[..undecided_count]),
                    body_bounds,
                    out,
                )?;
            }
            Ok(true)
        })?
    }

    pub(super) fn filter_between_radix_multi_prefix(
        self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let rmp = self
            .fp
            .radix_multi_prefix()?
            .expect("caller checked radix_multi_prefix");
        let empty_matches = matches_bounds(b"", lower, upper);
        let mut verdicts = [Verdict::Reject; RADIX_MULTI_PREFIX_MAX];
        let mut body_bounds = [(Bound::Unbounded, Bound::Unbounded); RADIX_MULTI_PREFIX_MAX];
        let mut exact_prefix_matches = [false; RADIX_MULTI_PREFIX_MAX];
        let mut any_possible = empty_matches;
        for id in 0..rmp.prefix_count() {
            let p = rmp.prefix(id);
            exact_prefix_matches[id] = matches_bounds(p, lower, upper);
            verdicts[id] = match strip_prefix_from_bounds(p, lower, upper) {
                None => Verdict::Reject,
                Some((Bound::Unbounded, Bound::Unbounded)) => Verdict::Accept,
                Some(bounds) => {
                    body_bounds[id] = bounds;
                    Verdict::Undecided
                }
            };
            any_possible |= verdicts[id] != Verdict::Reject;
        }
        if !any_possible {
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        if let (Some(const_len), Some(plen)) = (lens.constant_value(), rmp.uniform_prefix_len())
            && self.try_filter_between_rmp_const_len(
                rmp,
                (const_len, plen, empty_matches),
                (&verdicts, &exact_prefix_matches),
                &body_bounds,
                out,
            )?
        {
            return Ok(());
        }
        self.scan_rmp_radix_groups(
            rmp,
            out,
            |rlen, id| {
                let rlen_usize = rlen as usize;
                if rlen_usize == 0 {
                    return if empty_matches {
                        Verdict::Accept
                    } else {
                        Verdict::Reject
                    };
                }
                match verdicts[id] {
                    Verdict::Undecided if rlen_usize == rmp.prefix_len(id) => {
                        if exact_prefix_matches[id] {
                            Verdict::Accept
                        } else {
                            Verdict::Reject
                        }
                    }
                    v => v,
                }
            },
            |ctx, row, id, tail_len, span| {
                let (blo, bhi) = body_bounds[id];
                radix_row_matches_bounds(ctx, row, tail_len, span, blo, bhi)
            },
        )
    }

    #[inline]
    pub(super) fn patch_page_exceptions(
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
            scan_fixed_stride_eq_groups(self, ctx, packed, false, out);
            return;
        }
        let target_range = LenRange::exact(target_rlen);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        let row_count = self.fp.num_rows() as usize;
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let mut matching_len =
                unpack_group_and_filter_len(lens, target_range, g, active, &mut rlen_buf);
            if matching_len == 0 {
                continue;
            }
            let glen = (row_count - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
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
                false,
                out,
            );
            return;
        }
        let target_range = LenRange::exact(target_rlen);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        let row_count = self.fp.num_rows() as usize;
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

    pub(super) fn filter_eq_direct_radix(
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

    pub(super) fn filter_between_direct_radix(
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
                        (step, res_len, None),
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

    pub(super) fn filter_starts_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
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
                    (step, res_len, None),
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
            if let Some(rmp) = ctx.rmp {
                let _ = rmp.unpack_ids_group(g, &mut rbuf.ids);
                rmp.fill_res_lens(&rbuf.lens.rlens[..glen], &rbuf.ids, &mut rbuf.res_lens);
            } else if cp_len == 0 {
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

    pub(super) fn filter_ends_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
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
                let pref_len = match ctx.rmp {
                    Some(rmp) => rmp.uniform_prefix_len(),
                    None => Some(cp_len as usize),
                };
                if let Some(plen) = pref_len
                    && let Some(res_len) = (const_len as usize).checked_sub(plen)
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
            let has_prefix = cp_len > 0 || ctx.rmp.is_some();
            if !probe.is_all_reject() || has_prefix {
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

    /// Shared outer group + active-lane loop for compressed-domain `Direct + Radix` `contains`
    /// kernels (`Nibble16`, `SkeletonNibble16`, `Radix64`), supporting optional non-overlapping
    /// `const_prefix` or `RadixMultiPrefix`.
    #[inline(always)]
    fn scan_direct_radix_clean_rows(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        min_res_len: u32,
        out: &mut [u64],
        mut check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
    ) {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let lens_ref =
                unpack_direct_radix_res_lens(ctx, g, glen, &rlen_buf, &mut id_buf, &mut res_lens);
            ctx.compute_group_spans(g, lens_ref, &mut spans);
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

    /// Whole-buffer 64B-unrolled SIMD prefilter over a clean, fixed-stride `Nibble16` payload
    /// (`needle.len() >= 3`, `selection_mask.is_none()`), avoiding per-row SIMD setup, `ROW_LENS`
    /// unpacking, and `compute_group_spans`.
    fn scan_nibble16_flat_const_len<S: Simd>(
        self,
        simd: S,
        (ctx, step): (RadixGroupCtx<'_>, usize),
        needle_simd: &NibbleNeedleSimd<S>,
        mut verify_row: impl FnMut(&[u8]) -> bool,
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
        let byte_end = byte_start + num_rows * step;
        let payload = ctx.radix_view.payload;
        let mut pos = byte_start;
        while pos < byte_end {
            let Some(rel) = needle_simd.find_candidate_byte(simd, &payload[pos..byte_end]) else {
                break;
            };
            let abs_off = pos + rel;
            let local_row = (abs_off - byte_start) / step;
            let row_start = byte_start + local_row * step;
            let row_end = row_start + step;
            let row_idx = base_row + local_row;
            let g = row_idx / PACKED_GROUP_SIZE;
            let lane = row_idx % PACKED_GROUP_SIZE;
            if ((self.active_word(g) >> lane) & 1) != 0 && verify_row(&payload[row_start..row_end])
            {
                out[g - g_start] |= 1u64 << lane;
            }
            pos = row_end;
        }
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
                scan_fixed_stride_groups_with(self, ctx, step, false, out, |row| {
                    decode_nibble16_simd(simd, row, res_len, regs, &mut row_buf);
                    scanner.contains(&row_buf[..res_len])
                });
            } else {
                self.scan_direct_radix_clean_rows(ctx, lens, min_len, out, |rlen, (ps, _pe)| {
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
                });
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
                            |row| needle_simd.verify_row(row, res_len, target, alphabet),
                            out,
                        );
                    } else {
                        scan_fixed_stride_groups_with(self, ctx, step, false, out, |row| {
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
                self.scan_direct_radix_clean_rows(ctx, lens, min_len, out, |rlen, (ps, pe)| {
                    nibble16_compressed_contains_simd(
                        simd,
                        &ctx.radix_view.payload[ps..pe],
                        rlen,
                        target,
                        alphabet,
                        &needle_simd,
                    )
                });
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
    /// `Radix64` pages (`target.len() >= 2`, any `res_len`, `selection_mask.is_none()`).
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
        dispatch!(Level::new(), simd => {
            let needle_simd = Radix64NeedleSimd::prepare(simd, target, alphabet);
            let scanner = finder.scanner(simd);
            let mut row_buf = vec![0u8; res_len];
            let mut pos = 0usize;
            while pos < payload.len() {
                let Some(rel) = needle_simd.find_candidate_byte(simd, &payload[pos..]) else {
                    break;
                };
                let abs_off = pos + rel;
                let local_row = abs_off / step;
                let row_start = local_row * step;
                let row_end = row_start + step;
                let row_idx = base_row + local_row;
                let g = row_idx / PACKED_GROUP_SIZE;
                let lane = row_idx % PACKED_GROUP_SIZE;
                if ((self.active_word(g) >> lane) & 1) != 0 {
                    decode_radix64_scalar(&payload[row_start..row_end], res_len, alphabet, &mut row_buf);
                    if scanner.contains(&row_buf) {
                        out[g - g_start] |= 1u64 << lane;
                    }
                }
                pos = row_end;
            }
        });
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
        dispatch!(Level::new(), simd => {
            let unpack = Radix64Unpack::new(simd);
            let scanner = finder.scanner(simd);
            let vd0 = u8x16::splat(simd, d0_byte);
            let vd1 = u8x16::splat(simd, d1_byte);
            let shift1 =
                u8x16::from_slice(simd, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
            let mut row_buf = vec![0u8; res_len];
            let mut p = 0usize;
            if payload.len() >= 64 {
                let mut c0 = unpack.indices(&payload[0..16]);
                while p + 64 <= payload.len() {
                    let c1 = unpack.indices(&payload[p + 12..p + 28]);
                    let c2 = unpack.indices(&payload[p + 24..p + 40]);
                    let c3 = unpack.indices(&payload[p + 36..p + 52]);
                    let c4 = unpack.indices(&payload[p + 48..p + 64]);
                    let m0 = c0.simd_eq(vd0) & c0.concat_swizzle_dyn_precise(c1, shift1).simd_eq(vd1);
                    let m1 = c1.simd_eq(vd0) & c1.concat_swizzle_dyn_precise(c2, shift1).simd_eq(vd1);
                    let m2 = c2.simd_eq(vd0) & c2.concat_swizzle_dyn_precise(c3, shift1).simd_eq(vd1);
                    let m3 = c3.simd_eq(vd0) & c3.concat_swizzle_dyn_precise(c4, shift1).simd_eq(vd1);
                    if mask8x16_any(m0 | m1 | m2 | m3) {
                        self.verify_radix64_digit_block(
                            (payload, p, base_row, g_start, res_len, step),
                            (unpack, shift1, vd0, vd1),
                            (alphabet, &scanner, &mut row_buf),
                            out,
                        );
                    }
                    c0 = c4;
                    p += 48;
                }
            }
            let tail_start_row = ((p / 3) * 4) / res_len;
            for local_row in tail_start_row..num_rows {
                let row_idx = base_row + local_row;
                let g = row_idx / PACKED_GROUP_SIZE;
                let lane = row_idx % PACKED_GROUP_SIZE;
                if ((self.active_word(g) >> lane) & 1) == 0 {
                    continue;
                }
                let s = local_row * step;
                decode_radix64_scalar(&payload[s..s + step], res_len, alphabet, &mut row_buf);
                if scanner.contains(&row_buf) {
                    out[g - g_start] |= 1u64 << lane;
                }
            }
        });
    }

    #[cold]
    #[inline(never)]
    fn verify_radix64_digit_block<S: Simd>(
        self,
        (payload, p, base_row, g_start, res_len, step): (&[u8], usize, usize, usize, usize, usize),
        (unpack, shift1, vd0, vd1): (Radix64Unpack<S>, u8x16<S>, u8x16<S>, u8x16<S>),
        (alphabet, scanner, row_buf): (&Alphabet64, &SimdSubstringScanner<'_, S, false>, &mut [u8]),
        out: &mut [u64],
    ) {
        let base_digit = (p / 3) * 4;
        let c = [
            unpack.indices(&payload[p..p + 16]),
            unpack.indices(&payload[p + 12..p + 28]),
            unpack.indices(&payload[p + 24..p + 40]),
            unpack.indices(&payload[p + 36..p + 52]),
            unpack.indices(&payload[p + 48..p + 64]),
        ];
        let mut last_row: Option<usize> = None;
        for chunk_i in 0..4usize {
            let m = c[chunk_i].simd_eq(vd0)
                & c[chunk_i]
                    .concat_swizzle_dyn_precise(c[chunk_i + 1], shift1)
                    .simd_eq(vd1);
            let mut bits = m.to_bitmask() & 0xFFFF;
            while bits != 0 {
                let lane_bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let digit_idx = base_digit + chunk_i * 16 + lane_bit;
                let local_row = digit_idx / res_len;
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
                decode_radix64_scalar(&payload[s..s + step], res_len, alphabet, row_buf);
                if scanner.contains(row_buf) {
                    out[g - g_start] |= 1u64 << lane;
                }
            }
        }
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
        let payload_len = payload.len();
        dispatch!(Level::new(), simd => {
            let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
            let scanner = finder.scanner(simd);
            let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
            let mut group_buf = vec![0u8; PACKED_GROUP_SIZE * res_len + 64];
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
                    if ps + 64 <= payload_len {
                        decode_radix64_simd(
                            payload,
                            ps..pe,
                            res_len,
                            r64_regs,
                            alphabet,
                            &mut group_buf[total_len..],
                        );
                    } else {
                        decode_radix64_scalar(
                            &payload[ps..pe],
                            res_len,
                            alphabet,
                            &mut group_buf[total_len..total_len + res_len],
                        );
                    }
                    row_spans[count] = (
                        u8::try_from(lane).expect("lane < PACKED_GROUP_SIZE (64)"),
                        total_len,
                        total_len + res_len,
                    );
                    count += 1;
                    total_len += res_len;
                }
                *out_word = scan_tiled_group_contains(
                    &group_buf,
                    total_len,
                    nlen,
                    &row_spans[..count],
                    |s| scanner.find(s),
                );
            }
        });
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
        dispatch!(Level::new(), simd => {
            let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
            let scanner = finder.scanner(simd);
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut id_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut rspans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
            let mut group_buf = Vec::new();
            for (g, out_word) in self.groups(out) {
                let mut active =
                    self.active_word(g) & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
                if active == 0 {
                    continue;
                }
                let glen = lens.unpack_group(g, &mut rlen_buf);
                let lens_ref = unpack_direct_radix_res_lens(
                    ctx,
                    g,
                    glen,
                    &rlen_buf,
                    &mut id_buf,
                    &mut res_lens,
                );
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
                    (&mut row_spans, &mut group_buf),
                );
                *out_word = scan_tiled_group_contains(
                    &group_buf,
                    total_len,
                    nlen,
                    &row_spans[..count],
                    |s| scanner.find(s),
                );
            }
        });
    }

    fn fill_all_clean_radix_rows(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        out: &mut [u64],
    ) {
        let cp_len = ctx.cp_len() as usize;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            if let Some(rmp) = ctx.rmp {
                let _ = rmp.unpack_ids_group(g, &mut id_buf);
            }
            active &= !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let plen = ctx
                    .rmp
                    .map_or(cp_len, |rmp| rmp.prefix_len(id_buf[lane] as usize));
                if (rlen_buf[lane] as usize) > plen {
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
                    scan_fixed_stride_groups_with(self, ctx, step, false, out, |row| {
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
        scan_fixed_stride_groups_with(self, ctx, step, false, out, |row| plan.matches_packed(row));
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

    pub(super) fn filter_contains_direct_radix<const IGNORE_ASCII_CASE: bool>(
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
            self.patch_page_exceptions(ctx.exceptions, out, |raw| exc_finder.contains(raw));
        })
    }

    /// Prefix-aware compressed-domain `contains` for `RadixMultiPrefix` pages.
    ///
    /// Classifies each prefix as `Accept` (contains `needle`), `Overlap` (a non-empty suffix of
    /// the prefix matches a prefix of `needle`), or `BodyOnly`. When the radix body alphabet
    /// cannot represent `needle` (e.g. `"ord_0123..."` on hex residuals), `BodyOnly` rows are
    /// skipped completely and `Overlap` rows are prefiltered via SIMD `MiniBlockIdsView` and
    /// checked in compressed domain with `RadixFirstProbe` / `starts_with`.
    pub(super) fn filter_contains_radix_multi_prefix<const IGNORE_ASCII_CASE: bool>(
        self,
        rmp: RadixMultiPrefixView<'_>,
        needle: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Ok(min_len) = u32::try_from(needle.len()) else {
            return Ok(());
        };
        let pcount = rmp.prefix_count();
        let mut accept_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
        let mut overlap_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
        let mut single_overlap_k: Option<usize> = None;
        let mut uniform_overlap = true;
        for id in 0..pcount {
            let p = rmp.prefix(id);
            if bytes_contains(p, needle, IGNORE_ASCII_CASE) {
                accept_bits[id >> 6] |= 1u64 << (id & 63);
            } else if has_prefix_needle_overlap(p, needle, IGNORE_ASCII_CASE) {
                overlap_bits[id >> 6] |= 1u64 << (id & 63);
                let max_k = p.len().min(needle.len() - 1);
                let mut found_k = 0usize;
                for k in 1..=max_k {
                    if bytes_eq(&p[p.len() - k..], &needle[..k], IGNORE_ASCII_CASE) {
                        if found_k != 0 {
                            uniform_overlap = false;
                        }
                        found_k = k;
                    }
                }
                if uniform_overlap {
                    match single_overlap_k {
                        None => single_overlap_k = Some(found_k),
                        Some(prev) if prev != found_k => uniform_overlap = false,
                        Some(_) => {}
                    }
                }
            }
        }
        let pcount_u32 = u32::try_from(pcount).expect("prefix count < 256 fits u32");
        let accept_shape = classify_dict_hits(&accept_bits, pcount_u32);
        let overlap_shape = classify_dict_hits(&overlap_bits, pcount_u32);
        if matches!(accept_shape, DictHitShape::Empty)
            && matches!(overlap_shape, DictHitShape::Empty)
        {
            return self.filter_contains_direct_radix::<IGNORE_ASCII_CASE>(needle, out);
        }

        let lens = self.fp.row_lens()?;
        let exc_finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(needle);
        self.fp.with_radix_ctx(|ctx| {
            let body_can_contain = radix_body_can_contain::<IGNORE_ASCII_CASE>(ctx.meta, needle);
            if body_can_contain {
                self.filter_contains_direct_radix_clean::<IGNORE_ASCII_CASE>(
                    ctx, lens, min_len, needle, out,
                );
            }
            if !matches!(accept_shape, DictHitShape::Empty) {
                self.or_rmp_accept_rows(rmp, lens, (accept_shape, &accept_bits), out)?;
            }
            if !matches!(overlap_shape, DictHitShape::Empty) {
                let uniform_tail = if uniform_overlap {
                    single_overlap_k.map(|k| &needle[k..])
                } else {
                    None
                };
                self.or_rmp_overlap_rows::<IGNORE_ASCII_CASE>(
                    ctx,
                    rmp,
                    lens,
                    (overlap_shape, &overlap_bits, needle, uniform_tail),
                    out,
                )?;
            }
            self.patch_page_exceptions(ctx.exceptions, out, |raw| exc_finder.contains(raw));
            Ok(())
        })?
    }

    fn or_rmp_accept_rows(
        self,
        rmp: RadixMultiPrefixView<'_>,
        lens: IndexedPackedU32<'_>,
        (accept_shape, accept_bits): (DictHitShape, &[u64]),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        with_query_scratch(
            |s| &s.dict_hits,
            |accept_buf| {
                accept_buf.clear();
                accept_buf.resize(out.len(), 0);
                self.fill_rmp_prefix_matches(rmp, accept_shape, accept_bits, accept_buf)?;
                if lens.constant_value().is_some_and(|c| c > 0) {
                    for (dst, &src) in out.iter_mut().zip(accept_buf.iter()) {
                        *dst |= src;
                    }
                    return Ok(());
                }
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                for ((g, out_word), &cand_word) in self.groups(out).zip(accept_buf.iter()) {
                    let mut cand = cand_word;
                    if cand == 0 {
                        continue;
                    }
                    let _ = lens.unpack_group(g, &mut rlen_buf);
                    let mut bits = 0u64;
                    while cand != 0 {
                        let lane = cand.trailing_zeros() as usize;
                        cand &= cand - 1;
                        if rlen_buf[lane] > 0 {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word |= bits;
                }
                Ok(())
            },
        )
    }

    fn or_rmp_overlap_rows<const IGNORE_ASCII_CASE: bool>(
        self,
        ctx: RadixGroupCtx<'_>,
        rmp: RadixMultiPrefixView<'_>,
        lens: IndexedPackedU32<'_>,
        (overlap_shape, overlap_bits, needle, uniform_tail): (
            DictHitShape,
            &[u64],
            &[u8],
            Option<&[u8]>,
        ),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        with_query_scratch(
            |s| &s.dict_hits,
            |cand_buf| {
                cand_buf.clear();
                cand_buf.resize(out.len(), 0);
                self.fill_rmp_prefix_matches(rmp, overlap_shape, overlap_bits, cand_buf)?;
                if let Some(tail) = uniform_tail
                    && let Some((res_len, step)) = clean_radix_const_res_len(ctx, lens)
                {
                    if res_len < tail.len() {
                        return Ok(());
                    }
                    let probe = build_radix_first_probe(ctx.meta, |pref, exact, _| {
                        eval_prefix_starts_with::<IGNORE_ASCII_CASE>(pref, exact, tail)
                    });
                    scan_fixed_stride_first_probe_groups(
                        self,
                        ctx,
                        &probe,
                        (step, res_len, Some(cand_buf)),
                        out,
                        |packed| {
                            ctx.meta
                                .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(packed, tail)
                        },
                    );
                    return Ok(());
                }
                let [mut rlen_buf, mut id_buf, mut res_lens] = [[0u32; PACKED_GROUP_SIZE]; 3];
                let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
                for ((g, out_word), &cand_word) in self.groups(out).zip(cand_buf.iter()) {
                    let mut cand = cand_word & !*out_word;
                    if cand == 0 {
                        continue;
                    }
                    let glen = lens.unpack_group(g, &mut rlen_buf);
                    let _ = rmp.unpack_ids_group(g, &mut id_buf);
                    rmp.fill_res_lens(&rlen_buf[..glen], &id_buf, &mut res_lens);
                    ctx.compute_group_spans(g, &res_lens, &mut spans);
                    let base = g * PACKED_GROUP_SIZE;
                    let mut bits = 0u64;
                    while cand != 0 {
                        let lane = cand.trailing_zeros() as usize;
                        cand &= cand - 1;
                        if (rlen_buf[lane] as usize) < needle.len() {
                            continue;
                        }
                        let p = rmp.prefix(id_buf[lane] as usize);
                        let res_len = res_lens[lane] as usize;
                        let max_k = p.len().min(needle.len() - 1);
                        if (1..=max_k).any(|k| {
                            let tail = &needle[k..];
                            res_len >= tail.len()
                                && bytes_eq(&p[p.len() - k..], &needle[..k], IGNORE_ASCII_CASE)
                                && ctx.row_starts_with_case::<IGNORE_ASCII_CASE>(
                                    base + lane,
                                    spans[lane],
                                    tail,
                                )
                        }) {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word |= bits;
                }
                Ok(())
            },
        )
    }
}

#[inline]
fn clean_radix_const_res_len(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
) -> Option<(usize, usize)> {
    if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
        return None;
    }
    let const_len = lens.constant_value()? as usize;
    let plen = match ctx.rmp {
        Some(rmp) => rmp.uniform_prefix_len()?,
        None => ctx.cp_len() as usize,
    };
    let res_len = const_len.checked_sub(plen)?;
    if res_len == 0 {
        return None;
    }
    Some((res_len, ctx.meta.packed_len_for_clean_row(res_len)))
}

#[inline]
fn radix_body_can_contain<const IGNORE_ASCII_CASE: bool>(
    meta: &ParsedRadixMeta,
    needle: &[u8],
) -> bool {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => {
            if IGNORE_ASCII_CASE {
                alphabet_covers_ci(alphabet, needle)
            } else {
                alphabet.covers(needle)
            }
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            if IGNORE_ASCII_CASE {
                alphabet_covers_ci(alphabet, needle)
            } else {
                alphabet.covers(needle)
            }
        }
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => !matches!(
            SkeletonContainsPlan::build::<IGNORE_ASCII_CASE>(skeleton, alphabet, needle),
            SkeletonContainsPlan::NoneClean
        ),
    }
}

#[inline(always)]
fn scan_fixed_stride_u16_chunks(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8; 16]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut bits = 0u64;
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * 16];
            for (chunk_idx, quad) in group_slice.as_chunks::<64>().0.iter().enumerate() {
                let c0 = u64::from(pred(quad[0..16].first_chunk::<16>().expect("len 16")));
                let c1 = u64::from(pred(quad[16..32].first_chunk::<16>().expect("len 16")));
                let c2 = u64::from(pred(quad[32..48].first_chunk::<16>().expect("len 16")));
                let c3 = u64::from(pred(quad[48..64].first_chunk::<16>().expect("len 16")));
                bits |= (c0 | (c1 << 1) | (c2 << 2) | (c3 << 3)) << (chunk_idx * 4);
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * 16;
                if pred(payload[s..s + 16].first_chunk::<16>().expect("len 16")) {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

/// Decompose a `(mask, expected)` `u128` pair into `(use_hi, mask64, exp64)` when it lies wholly
/// inside either the low or high 64-bit half of the 16-byte packed skeleton row.
#[inline]
const fn split_half_u64_pair((mask, exp): (u128, u128)) -> Option<(bool, u64, u64)> {
    let mb = mask.to_le_bytes();
    let eb = exp.to_le_bytes();
    let m_lo = u64::from_le_bytes([mb[0], mb[1], mb[2], mb[3], mb[4], mb[5], mb[6], mb[7]]);
    let m_hi = u64::from_le_bytes([mb[8], mb[9], mb[10], mb[11], mb[12], mb[13], mb[14], mb[15]]);
    let e_lo = u64::from_le_bytes([eb[0], eb[1], eb[2], eb[3], eb[4], eb[5], eb[6], eb[7]]);
    let e_hi = u64::from_le_bytes([eb[8], eb[9], eb[10], eb[11], eb[12], eb[13], eb[14], eb[15]]);
    if m_hi == 0 && e_hi == 0 {
        Some((false, m_lo, e_lo))
    } else if m_lo == 0 && e_lo == 0 {
        Some((true, m_hi, e_hi))
    } else {
        None
    }
}

fn try_scan_fixed_stride_skeleton_halves(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) -> bool {
    #[inline(always)]
    fn load_halves(row: &[u8; 16]) -> (u64, u64) {
        (
            u64::from_le_bytes(*row[0..8].first_chunk::<8>().expect("len 8")),
            u64::from_le_bytes(*row[8..16].first_chunk::<8>().expect("len 8")),
        )
    }
    #[inline(always)]
    fn check((lo, hi): (u64, u64), (use_hi, m, e): (bool, u64, u64)) -> bool {
        (if use_hi { hi } else { lo } & m) == e
    }
    match pairs {
        [p0] => {
            let Some((use_hi, m0, e0)) = split_half_u64_pair(*p0) else {
                return false;
            };
            let off = if use_hi { 8 } else { 0 };
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                (u64::from_le_bytes(*row[off..off + 8].first_chunk::<8>().expect("len 8")) & m0)
                    == e0
            });
            true
        }
        [p0, p1] => {
            let (Some(h0), Some(h1)) = (split_half_u64_pair(*p0), split_half_u64_pair(*p1)) else {
                return false;
            };
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let h = load_halves(row);
                check(h, h0) | check(h, h1)
            });
            true
        }
        [p0, p1, p2] => {
            let (Some(h0), Some(h1), Some(h2)) = (
                split_half_u64_pair(*p0),
                split_half_u64_pair(*p1),
                split_half_u64_pair(*p2),
            ) else {
                return false;
            };
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let h = load_halves(row);
                check(h, h0) | check(h, h1) | check(h, h2)
            });
            true
        }
        [p0, p1, p2, p3] => {
            let (Some(h0), Some(h1), Some(h2), Some(h3)) = (
                split_half_u64_pair(*p0),
                split_half_u64_pair(*p1),
                split_half_u64_pair(*p2),
                split_half_u64_pair(*p3),
            ) else {
                return false;
            };
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let h = load_halves(row);
                check(h, h0) | check(h, h1) | check(h, h2) | check(h, h3)
            });
            true
        }
        _ => false,
    }
}

fn scan_fixed_stride_skeleton_u128(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) {
    if try_scan_fixed_stride_skeleton_halves(scan, ctx, pairs, out) {
        return;
    }
    match pairs {
        [(m0, e0)] => {
            let (m0, e0) = (*m0, *e0);
            scan_fixed_stride_groups_with(scan, ctx, 16, false, out, |row| {
                (u128::from_le_bytes(*row.first_chunk::<16>().expect("fixed stride is 16")) & m0)
                    == e0
            });
        }
        [(m0, e0), (m1, e1)] => {
            let ((m0, e0), (m1, e1)) = ((*m0, *e0), (*m1, *e1));
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                ((w & m0) == e0) | ((w & m1) == e1)
            });
        }
        [(m0, e0), (m1, e1), (m2, e2)] => {
            let ((m0, e0), (m1, e1), (m2, e2)) = ((*m0, *e0), (*m1, *e1), (*m2, *e2));
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                ((w & m0) == e0) | ((w & m1) == e1) | ((w & m2) == e2)
            });
        }
        [(m0, e0), (m1, e1), (m2, e2), (m3, e3)] => {
            let ((m0, e0), (m1, e1), (m2, e2), (m3, e3)) =
                ((*m0, *e0), (*m1, *e1), (*m2, *e2), (*m3, *e3));
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                ((w & m0) == e0) | ((w & m1) == e1) | ((w & m2) == e2) | ((w & m3) == e3)
            });
        }
        _ => {
            scan_fixed_stride_u16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                pairs.iter().any(|&(m, e)| (w & m) == e)
            });
        }
    }
}
