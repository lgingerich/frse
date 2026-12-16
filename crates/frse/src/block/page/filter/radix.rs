use super::*;

// ================================================================================================
// Prefix-table prefiltering for `RadixMultiPrefix` (`eq`, `starts_with`, `between`)
// ================================================================================================

pub(super) fn scan_rmp_radix_groups(
    scan: FramedScan<'_>,
    rmp: RadixMultiPrefixView<'_>,
    out: &mut [u64],
    mut classify_lane: impl FnMut(u32, usize) -> Verdict,
    mut check_tail: impl FnMut(RadixGroupCtx<'_>, usize, usize, usize, (u32, u32)) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    scan.fp.with_radix_ctx(|ctx| {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in scan.groups(out) {
            let mut active = scan.active_word(g);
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
                fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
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

pub(super) fn filter_eq_radix_multi_prefix(
    scan: FramedScan<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(target_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let rmp = scan
        .fp
        .radix_multi_prefix()?
        .expect("caller checked radix_multi_prefix");
    let mut prefix_ok = [false; RADIX_MULTI_PREFIX_MAX];
    let mut any_ok = false;
    for (id, slot) in prefix_ok.iter_mut().enumerate().take(rmp.prefix_count()) {
        let p = rmp.prefix(id);
        let ok = needle.len() >= p.len() && bytes_eq(&needle[..p.len()], p, ignore_ascii_case);
        *slot = ok;
        any_ok |= ok;
    }
    if !any_ok {
        return Ok(());
    }
    scan_rmp_radix_groups(
        scan,
        rmp,
        out,
        |rlen, id| {
            if rlen != target_len || !prefix_ok[id] {
                Verdict::Reject
            } else if rmp.prefix_len(id) == needle.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        },
        |ctx, row, id, _, span| {
            let tail_expected = &needle[rmp.prefix_len(id)..];
            if ignore_ascii_case {
                radix_row_starts_with_case::<true>(ctx, row, span, tail_expected)
            } else {
                radix_row_starts_with_case::<false>(ctx, row, span, tail_expected)
            }
        },
    )
}

pub(super) fn filter_starts_with_radix_multi_prefix(
    scan: FramedScan<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(prefix.len()) else {
        return Ok(());
    };
    let rmp = scan
        .fp
        .radix_multi_prefix()?
        .expect("caller checked radix_multi_prefix");
    let mut verdicts = [Verdict::Reject; RADIX_MULTI_PREFIX_MAX];
    let mut any_possible = false;
    for (id, slot) in verdicts.iter_mut().enumerate().take(rmp.prefix_count()) {
        let p = rmp.prefix(id);
        let m = p.len().min(prefix.len());
        *slot = if !bytes_eq(&p[..m], &prefix[..m], ignore_ascii_case) {
            Verdict::Reject
        } else if p.len() >= prefix.len() {
            Verdict::Accept
        } else {
            Verdict::Undecided
        };
        any_possible |= *slot != Verdict::Reject;
    }
    if !any_possible {
        return Ok(());
    }
    scan_rmp_radix_groups(
        scan,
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
                radix_row_starts_with_case::<true>(ctx, row, span, tail_prefix)
            } else {
                radix_row_starts_with_case::<false>(ctx, row, span, tail_prefix)
            }
        },
    )
}

pub(super) fn filter_between_radix_multi_prefix(
    scan: FramedScan<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let rmp = scan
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
    scan_rmp_radix_groups(
        scan,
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

// ================================================================================================
// Compressed-domain `Direct + Radix` filters (`eq`, `between`, `starts_with`, `ends_with`, `contains`)
// ================================================================================================

#[inline]
pub(super) fn patch_page_exceptions(
    scan: FramedScan<'_>,
    exceptions: Option<&RadixExceptions>,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let Some(ex) = exceptions else {
        return;
    };
    let (start_row, end_row) = scan.row_range();
    let base_row = scan.start_word() << BITMAP_WORD_SHIFT;
    for (row_idx, raw) in ex.iter_range(start_row, end_row) {
        let word_idx = row_idx >> BITMAP_WORD_SHIFT;
        let lane = row_idx & BITMAP_WORD_MASK;
        if ((scan.active_word(word_idx) >> lane) & 1) != 0 && pred(raw) {
            set_bit(out, row_idx - base_row);
        }
    }
}

#[inline]
pub(super) fn build_radix_first_probe(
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
pub(super) fn build_radix_last_probe(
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
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => {
            radix_clean_row_cmp_lcp(meta, packed, res_len, lo).0 != Ordering::Less
        }
        Bound::Excluded(lo) => {
            radix_clean_row_cmp_lcp(meta, packed, res_len, lo).0 == Ordering::Greater
        }
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => {
                radix_clean_row_cmp_lcp(meta, packed, res_len, hi).0 != Ordering::Greater
            }
            Bound::Excluded(hi) => {
                radix_clean_row_cmp_lcp(meta, packed, res_len, hi).0 == Ordering::Less
            }
        }
}

#[inline]
pub(super) fn radix_row_matches_bounds(
    ctx: RadixGroupCtx<'_>,
    row_id: usize,
    res_len: usize,
    span: (u32, u32),
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => {
            radix_row_cmp_lcp(ctx, row_id, res_len, span, lo).0 != Ordering::Less
        }
        Bound::Excluded(lo) => {
            radix_row_cmp_lcp(ctx, row_id, res_len, span, lo).0 == Ordering::Greater
        }
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => {
                radix_row_cmp_lcp(ctx, row_id, res_len, span, hi).0 != Ordering::Greater
            }
            Bound::Excluded(hi) => {
                radix_row_cmp_lcp(ctx, row_id, res_len, span, hi).0 == Ordering::Less
            }
        }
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

pub(super) fn alphabet_covers_ci<const N: usize>(
    alphabet: &crate::codecs::radix::Alphabet<N>,
    needle: &[u8],
) -> bool {
    let inv = alphabet.inverse();
    needle.iter().all(|&b| {
        inv[usize::from(b)] != crate::codecs::radix::NO_DIGIT
            || (b.is_ascii_alphabetic()
                && inv[usize::from(b ^ 0x20)] != crate::codecs::radix::NO_DIGIT)
    })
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
            if alphabet.try_fold_ascii_ci(needle, &mut folded) {
                alphabet.encode(&folded, packed);
                TryPackCi::Packed
            } else if !alphabet_covers_ci(alphabet, needle) {
                TryPackCi::Impossible
            } else {
                TryPackCi::AmbiguousCase
            }
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            if alphabet.try_fold_ascii_ci(needle, &mut folded) {
                alphabet.encode(&folded, packed);
                TryPackCi::Packed
            } else if !alphabet_covers_ci(alphabet, needle) {
                TryPackCi::Impossible
            } else {
                TryPackCi::AmbiguousCase
            }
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
            if alphabet.try_fold_ascii_ci(&vars[..vcount], &mut folded) {
                alphabet.encode(&folded, packed);
                TryPackCi::Packed
            } else if !alphabet_covers_ci(alphabet, &vars[..vcount]) {
                TryPackCi::Impossible
            } else {
                TryPackCi::AmbiguousCase
            }
        }
    }
}

pub(super) fn scan_eq_direct_radix_packed(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    (cp_len, target_rlen): (u32, u32),
    packed: &[u8],
    out: &mut [u64],
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut cand = scan.active_word(g);
        if cand == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut matching_len = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            if rlen_buf[lane] == target_rlen {
                matching_len |= 1u64 << lane;
            }
        }
        if matching_len == 0 {
            continue;
        }
        if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
        } else {
            fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        }
        let mut bits = 0u64;
        while matching_len != 0 {
            let lane = matching_len.trailing_zeros() as usize;
            matching_len &= matching_len - 1;
            let (ps, pe) = spans[lane];
            if ps < pe && ctx.radix_view.payload[ps as usize..pe as usize] == *packed {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

pub(super) fn scan_eq_direct_radix_ambiguous_ci(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    (cp_len, target_rlen): (u32, u32),
    body_needle: &[u8],
    out: &mut [u64],
) {
    let probe = build_radix_first_probe(ctx.meta, |p, _, _| eval_prefix_eq_ci(p, body_needle));
    if probe.is_all_reject() {
        return;
    }
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    let res_len = body_needle.len();
    for (g, out_word) in scan.groups(out) {
        let mut cand = scan.active_word(g);
        if cand == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut matching_len = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            if rlen_buf[lane] == target_rlen {
                matching_len |= 1u64 << lane;
            }
        }
        if matching_len == 0 {
            continue;
        }
        if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
        } else {
            fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        }
        let mut bits = 0u64;
        while matching_len != 0 {
            let lane = matching_len.trailing_zeros() as usize;
            matching_len &= matching_len - 1;
            let (ps, pe) = spans[lane];
            if ps >= pe {
                continue;
            }
            let packed = &ctx.radix_view.payload[ps as usize..pe as usize];
            match probe.probe(packed, res_len) {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << lane,
                Verdict::Undecided => {
                    if radix_clean_row_starts_with_case::<true>(ctx.meta, packed, body_needle) {
                        bits |= 1u64 << lane;
                    }
                }
            }
        }
        *out_word = bits;
    }
}

pub(super) fn filter_eq_direct_radix(
    scan: FramedScan<'_>,
    target_rlen: u32,
    body_needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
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
                    TryPackCi::Packed => scan_eq_direct_radix_packed(
                        scan,
                        ctx,
                        lens,
                        (cp_len, target_rlen),
                        packed,
                        out,
                    ),
                    TryPackCi::AmbiguousCase => scan_eq_direct_radix_ambiguous_ci(
                        scan,
                        ctx,
                        lens,
                        (cp_len, target_rlen),
                        body_needle,
                        out,
                    ),
                    TryPackCi::Impossible => {}
                }
            },
        );
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            bytes_eq(raw, body_needle, ignore_ascii_case)
        });
    })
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
        compute_radix_group_spans(ctx, g, rlen_buf, spans);
        rlen_buf
    } else {
        fill_cp_res_lens(cp_len, &rlen_buf[..glen], res_lens);
        compute_radix_group_spans(ctx, g, res_lens, spans);
        res_lens
    }
}

pub(super) fn filter_between_direct_radix(
    scan: FramedScan<'_>,
    (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
    (empty_matches, exact_cp_matches): (bool, bool),
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
        let probe = build_radix_first_probe(ctx.meta, |p, ex, sl| {
            eval_prefix_between(p, ex, sl, body_lower, body_upper)
        });
        let (all_reject, all_accept) = (probe.is_all_reject(), probe.is_all_accept());
        if !(all_reject && !empty_matches && !exact_cp_matches) {
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            for (g, out_word) in scan.groups(out) {
                let mut cand = scan.active_word(g);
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
                    bits |= eval_first_probe_lanes(
                        ctx,
                        &probe,
                        &spans,
                        lens_ref,
                        check,
                        |packed, rlen| {
                            radix_clean_matches_bounds(
                                ctx.meta, packed, rlen, body_lower, body_upper,
                            )
                        },
                    );
                }
                *out_word = bits;
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            matches_bounds(raw, body_lower, body_upper)
        });
    })
}

pub(super) fn filter_starts_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    body_prefix: &[u8],
    min_rlen: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    scan.fp.with_radix_ctx(|ctx| {
        let probe = build_radix_first_probe(ctx.meta, |p, ex, _| {
            eval_prefix_starts_with::<IGNORE_ASCII_CASE>(p, ex, body_prefix)
        });
        if !probe.is_all_reject() {
            let all_accept = probe.is_all_accept();
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            for (g, out_word) in scan.groups(out) {
                let mut cand = scan.active_word(g);
                if cand == 0 {
                    continue;
                }
                let glen = lens.unpack_group(g, &mut rlen_buf);
                let mut check = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    if rlen_buf[lane] >= min_rlen {
                        check |= 1u64 << lane;
                    }
                }
                if check == 0 {
                    continue;
                }
                if all_accept {
                    let exc_mask = ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
                    *out_word = check & !exc_mask;
                    continue;
                }
                let lens_ref =
                    unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
                *out_word =
                    eval_first_probe_lanes(ctx, &probe, &spans, lens_ref, check, |packed, _| {
                        radix_clean_row_starts_with_case::<IGNORE_ASCII_CASE>(
                            ctx.meta,
                            packed,
                            body_prefix,
                        )
                    });
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            raw.len() >= body_prefix.len()
                && bytes_eq(&raw[..body_prefix.len()], body_prefix, IGNORE_ASCII_CASE)
        });
    })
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
                    if radix_clean_row_ends_with_case::<IGNORE_ASCII_CASE>(
                        ctx.meta, packed, res_len, suffix,
                    ) {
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
                || radix_row_starts_with_case::<IGNORE_ASCII_CASE>(
                    ctx,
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

pub(super) fn filter_ends_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    suffix: &[u8],
    min_rlen: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
        let probe = build_radix_last_probe(ctx.meta, |tail, full| {
            eval_suffix_ends_with::<IGNORE_ASCII_CASE>(tail, full, suffix)
        });
        let has_prefix = cp_len > 0 || ctx.rmp.is_some();
        if !probe.is_all_reject() || has_prefix {
            let mut rbuf = RadixGroupBuf::new();
            for (g, out_word) in scan.groups(out) {
                let mut cand = scan.active_word(g);
                if cand == 0 {
                    continue;
                }
                let glen = rbuf.lens.unpack(g, lens, None);
                let mut check = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    if rbuf.lens.rlens[lane] >= min_rlen {
                        check |= 1u64 << lane;
                    }
                }
                if check == 0 {
                    continue;
                }
                if let Some(rmp) = ctx.rmp {
                    let _ = rmp.unpack_ids_group(g, &mut rbuf.ids);
                    fill_rmp_res_lens(rmp, &rbuf.lens.rlens[..glen], &rbuf.ids, &mut rbuf.res_lens);
                } else if cp_len == 0 {
                    rbuf.res_lens[..glen].copy_from_slice(&rbuf.lens.rlens[..glen]);
                } else {
                    fill_cp_res_lens(cp_len, &rbuf.lens.rlens[..glen], &mut rbuf.res_lens);
                }
                compute_radix_group_spans(ctx, g, &rbuf.res_lens, &mut rbuf.spans);
                *out_word = eval_ends_with_radix_lanes::<IGNORE_ASCII_CASE>(
                    ctx,
                    &probe,
                    &rbuf,
                    g * PACKED_GROUP_SIZE,
                    check,
                    suffix,
                );
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            raw.len() >= suffix.len()
                && bytes_eq(&raw[raw.len() - suffix.len()..], suffix, IGNORE_ASCII_CASE)
        });
    })
}

/// True iff some non-empty suffix of `cp` equals a strict prefix of `needle`, so `needle` could
/// span across the `cp | body` boundary.
#[inline]
pub(super) fn has_prefix_needle_overlap(cp: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    let max_k = cp.len().min(needle.len().saturating_sub(1));
    (1..=max_k).any(|k| bytes_eq(&cp[cp.len() - k..], &needle[..k], ignore_ascii_case))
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

/// Shared outer group + active-lane loop for compressed-domain `Direct + Radix` `contains`
/// kernels (`Nibble16`, `SkeletonNibble16`, `Radix64`), supporting optional non-overlapping
/// `const_prefix` or `RadixMultiPrefix`.
#[inline(always)]
pub(super) fn scan_direct_radix_clean_rows(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_res_len: u32,
    out: &mut [u64],
    mut check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
) {
    let cp_len = ctx.cp_len();
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let lens_ref = if let Some(rmp) = ctx.rmp {
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            &res_lens
        } else if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
            &rlen_buf
        } else {
            fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            &res_lens
        };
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

pub(super) fn filter_contains_direct_nibble16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    needle: &[u8],
    out: &mut [u64],
) {
    let ParsedRadixMeta::Nibble16 { alphabet } = ctx.meta else {
        unreachable!("filter_contains_direct_nibble16 requires Nibble16");
    };
    let mut folded = Vec::new();
    let exact_needle: Option<&[u8]> = if !IGNORE_ASCII_CASE {
        alphabet.covers(needle).then_some(needle)
    } else if alphabet.try_fold_ascii_ci(needle, &mut folded) {
        Some(&folded)
    } else {
        None
    };
    if let Some(target) = exact_needle {
        dispatch!(Level::new(), simd => {
            let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet);
            scan_direct_radix_clean_rows(scan, ctx, lens, min_len, out, |rlen, (ps, pe)| {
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
        let finder = PreparedSubstring::<true>::new(needle);
        dispatch!(Level::new(), simd => {
            let regs = NibbleSimdRegisters::load(simd, alphabet);
            let scanner = finder.scanner(simd);
            let mut row_buf = Vec::new();
            scan_direct_radix_clean_rows(scan, ctx, lens, min_len, out, |rlen, (ps, _pe)| {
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
        });
    }
}

pub(super) fn filter_contains_direct_radix64<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    needle: &[u8],
    out: &mut [u64],
) {
    let ParsedRadixMeta::Radix64 { alphabet } = ctx.meta else {
        unreachable!("filter_contains_direct_radix64 requires Radix64");
    };
    let mut folded = Vec::new();
    let folded_exact: Option<&[u8]> = if !IGNORE_ASCII_CASE {
        alphabet.covers(needle).then_some(needle)
    } else if alphabet.try_fold_ascii_ci(needle, &mut folded) {
        Some(&folded)
    } else {
        None
    };
    if let Some(target) = folded_exact {
        let finder = PreparedSubstring::<false>::new(target);
        scan_radix64_simd_contains(scan, ctx, lens, min_len, (alphabet, finder), out);
    } else if IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle) {
        let finder = PreparedSubstring::<true>::new(needle);
        scan_radix64_simd_contains(scan, ctx, lens, min_len, (alphabet, finder), out);
    }
}

/// Scan a single L1-hot group buffer of decoded rows with one flat SIMD substring search,
/// rejecting matches that straddle row boundaries.
#[inline]
pub(super) fn scan_tiled_group_contains(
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
pub(super) fn decode_radix64_group_into_buf<S: fearless_simd::Simd>(
    payload: &[u8],
    r64_regs: Radix64SimdRegisters<S>,
    alphabet: &crate::codecs::radix::Alphabet64,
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

pub(super) fn scan_radix64_simd_contains<const CI: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    (alphabet, finder): (&crate::codecs::radix::Alphabet64, PreparedSubstring<'_, CI>),
    out: &mut [u64],
) {
    let nlen = min_len as usize;
    let cp_len = ctx.cp_len();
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
        for (g, out_word) in scan.groups(out) {
            let mut active = scan.active_word(g) & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let lens_ref = if let Some(rmp) = ctx.rmp {
                let _ = rmp.unpack_ids_group(g, &mut id_buf);
                fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
                &res_lens
            } else if cp_len == 0 {
                &rlen_buf
            } else {
                fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
                &res_lens
            };
            active = filter_active_by_len_range(active, lens_ref, len_range);
            if active == 0 {
                continue;
            }
            compute_radix_group_spans(ctx, g, lens_ref, &mut rspans);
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

pub(super) fn fill_all_clean_radix_rows(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    out: &mut [u64],
) {
    let cp_len = ctx.cp_len() as usize;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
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

pub(super) fn filter_contains_direct_skeleton<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    needle: &[u8],
    out: &mut [u64],
) {
    let ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } = ctx.meta else {
        unreachable!("filter_contains_direct_skeleton requires SkeletonNibble16");
    };
    let plan = SkeletonContainsPlan::build::<IGNORE_ASCII_CASE>(skeleton, alphabet, needle);
    match plan {
        SkeletonContainsPlan::NoneClean => return,
        SkeletonContainsPlan::AllClean => {
            fill_all_clean_radix_rows(scan, ctx, lens, out);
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
    let simd_needle: Option<&[u8]> = if !has_delim && plan.alignment_count() > 4 {
        if !IGNORE_ASCII_CASE {
            alphabet.covers(needle).then_some(needle)
        } else if alphabet.try_fold_ascii_ci(needle, &mut folded) {
            Some(&folded)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(target) = simd_needle {
        let var_len = usize::from(skeleton.variable_len());
        dispatch!(Level::new(), simd => {
            let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet);
            scan_direct_radix_clean_rows(scan, ctx, lens, 0, out, |_, (ps, pe)| {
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
        scan_direct_radix_clean_rows(scan, ctx, lens, 0, out, |_, (ps, pe)| {
            plan.matches_packed(&ctx.radix_view.payload[ps..pe])
        });
    }
}

pub(super) fn filter_contains_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    needle: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let lens = scan.fp.row_lens()?;
    let exc_finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(needle);

    scan.fp.with_radix_ctx(|ctx| {
        match ctx.meta {
            ParsedRadixMeta::Nibble16 { .. } => {
                filter_contains_direct_nibble16::<IGNORE_ASCII_CASE>(
                    scan, ctx, lens, min_len, needle, out,
                );
            }
            ParsedRadixMeta::SkeletonNibble16 { .. } => {
                filter_contains_direct_skeleton::<IGNORE_ASCII_CASE>(scan, ctx, lens, needle, out);
            }
            ParsedRadixMeta::Radix64 { .. } => {
                filter_contains_direct_radix64::<IGNORE_ASCII_CASE>(
                    scan, ctx, lens, min_len, needle, out,
                );
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| exc_finder.contains(raw));
    })
}
