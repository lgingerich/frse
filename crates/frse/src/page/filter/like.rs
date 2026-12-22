use fearless_simd::{Level, Simd, dispatch};

use super::fallback::{RowPredCase, RowPredForCase};
use super::radix::can_use_direct_radix_contains;
use super::scan::{
    FilterScope, FramedScan, LenRange, PageScan, bytes_contains, bytes_eq,
    has_prefix_needle_overlap, with_query_scratch,
};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::pattern::{
    CompiledLikeMatcher, ConstPrefixAsciiOutcome, LikePattern, LikePreFilter,
};
use crate::page::repr::{FramedPage, PageKind, ParsedRadixMeta};
use crate::util::bytes::PreparedSubstring;
use crate::util::indexed_packed::{GroupRangeMatch, IndexedPackedU32};
use crate::util::narrow;
use crate::util::wire::PACKED_GROUP_SIZE;

const LIKE_PREFILTER_STAGES_MAX: usize = 4;

/// Returns `true` iff some non-empty suffix of `pre` equals a prefix of `suf`, meaning a row of
/// length `< pre.len() + suf.len()` could simultaneously satisfy `starts_with(pre)` and
/// `ends_with(suf)`.
#[inline]
fn constant_matches_starts_and_ends(
    v: &[u8],
    (pre, suf): (&[u8], &[u8]),
    ignore_ascii_case: bool,
) -> bool {
    v.len() >= pre.len().saturating_add(suf.len())
        && bytes_eq(&v[..pre.len()], pre, ignore_ascii_case)
        && bytes_eq(&v[v.len() - suf.len()..], suf, ignore_ascii_case)
}

#[inline]
fn affixes_can_overlap(pre: &[u8], suf: &[u8], ignore_ascii_case: bool) -> bool {
    let max_k = pre.len().min(suf.len());
    (1..=max_k).any(|k| bytes_eq(&pre[pre.len() - k..], &suf[..k], ignore_ascii_case))
}

/// Mask out any set bits in `out` whose decoded row length is strictly less than `min_len`,
/// skipping groups in `O(1)` when `IndexedPackedU32` metadata proves all/no rows qualify.
fn filter_out_min_len(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    out: &mut [u64],
) {
    let min_range = LenRange::at_least_u32(min_len);
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        if *out_word == 0 {
            continue;
        }
        match lens.unpack_group_for_range(g, min_len, u32::MAX, false, &mut rlen_buf) {
            GroupRangeMatch::All | GroupRangeMatch::AllConst(_) => {}
            GroupRangeMatch::None => *out_word = 0,
            GroupRangeMatch::Partial => {
                *out_word = min_range.filter_active(*out_word, &rlen_buf);
            }
        }
    }
}

// ================================================================================================
// SQL LIKE / ILIKE
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn like(self, pattern: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        match LikePattern::parse(pattern) {
            LikePattern::Any => self.all_active_valid(out),
            LikePattern::Equals(lit) => self.eq(&lit, out),
            LikePattern::StartsWith(lit) => self.starts_with(&lit, out),
            LikePattern::EndsWith(lit) => self.ends_with(&lit, out),
            LikePattern::Contains(lit) => self.contains(&lit, out),
            LikePattern::StartsAndEnds(pre, suf) => {
                self.like_starts_and_ends(pattern, (&pre, &suf), out)
            }
            LikePattern::CharLen { min, exact } => self.like_char_len(pattern, min, exact, out),
            LikePattern::Complex(prefilters) => self.like_complex(pattern, &prefilters, out),
        }
    }

    fn like_starts_and_ends(
        self,
        pattern: &[u8],
        (pre, suf): (&[u8], &[u8]),
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        let fp = match self.page.kind() {
            PageKind::WholeDict(wd) => {
                return self.filter_whole_dict_delegated(wd, out, |s, hits| s.like(pattern, hits));
            }
            PageKind::Constant(c) => {
                if constant_matches_starts_and_ends(c.value(), (pre, suf), self.ignore_ascii_case) {
                    return self.all_active_valid(out);
                }
                return Ok(());
            }
            PageKind::Framed(fp) => fp,
        };
        if self.page.is_ascii() && (!pre.is_ascii() || !suf.is_ascii()) {
            return Ok(());
        }
        let Some(min_len) = pre
            .len()
            .checked_add(suf.len())
            .and_then(|n| u32::try_from(n).ok())
        else {
            return Ok(());
        };
        let lens = fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| c < min_len) {
            return Ok(());
        }
        let cp = fp.const_prefix();
        let need_len_check = lens.constant_value().is_none()
            && affixes_can_overlap(pre, suf, self.ignore_ascii_case);
        if !cp.is_empty() {
            if pre.len() <= cp.len() {
                if !bytes_eq(&cp[..pre.len()], pre, self.ignore_ascii_case) {
                    return Ok(());
                }
                // Every non-empty row starts with `pre`, and `suf` is non-empty so `ends_with`
                // already rejects empty rows; skip the redundant `starts_with` pass.
                self.ends_with(suf, out)?;
                if need_len_check {
                    filter_out_min_len(self.framed(fp), lens, min_len, out);
                }
                return Ok(());
            } else if !bytes_eq(&pre[..cp.len()], cp, self.ignore_ascii_case) {
                return Ok(());
            }
        }
        // Prefer the longer (more selective) affix first unless `starts_with` has a structural
        // prefix-index advantage (`Delta16` LCP).
        let ends_first = suf.len() > pre.len() && fp.layout.delta16_prefix_lens().is_none();
        with_query_scratch(
            |s| &s.like_cand,
            |cand| {
                if ends_first {
                    self.ends_with(suf, cand)?;
                    if cand.iter().all(|&w| w == 0) {
                        return Ok(());
                    }
                    self.with_aligned_mask(cand).starts_with(pre, out)?;
                } else {
                    self.starts_with(pre, cand)?;
                    if cand.iter().all(|&w| w == 0) {
                        return Ok(());
                    }
                    self.with_aligned_mask(cand).ends_with(suf, out)?;
                }
                if need_len_check {
                    filter_out_min_len(self.framed(fp), lens, min_len, out);
                }
                Ok(())
            },
        )
    }

    fn like_char_len(
        self,
        pattern: &[u8],
        min: u64,
        exact: bool,
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.page.is_ascii() {
            return self.like_complex(pattern, &[], out);
        }
        if !self.prepare_output(out) {
            return Ok(());
        }
        if let PageKind::WholeDict(wd) = self.page.kind() {
            return self.filter_whole_dict_delegated(wd, out, |s, hits| s.like(pattern, hits));
        }
        if let PageKind::Constant(c) = self.page.kind() {
            let len = c.value().len() as u64;
            let matches = if exact { len == min } else { len >= min };
            return if matches {
                self.all_active_valid(out)
            } else {
                Ok(())
            };
        }
        let Ok(min_u32) = u32::try_from(min) else {
            return Ok(());
        };
        let PageKind::Framed(fp) = self.page.kind() else {
            unreachable!("WholeDict handled above");
        };
        let scan = self.framed(fp);
        let len_range = if exact {
            LenRange::exact(min_u32)
        } else {
            LenRange {
                min: min_u32,
                max_incl: u32::MAX,
            }
        };
        scan.filter_by_len_range(len_range, out)
    }

    fn probe_contains_decoded<const IGNORE_ASCII_CASE: bool>(
        self,
        fp: FramedPage<'_>,
        lit: &[u8],
        windows: [(u32, u32); 2],
        scratch: &mut Vec<u64>,
    ) -> Result<(usize, usize), FrseError>
    where
        RowPredCase: RowPredForCase<IGNORE_ASCII_CASE>,
    {
        let Some(len_range) = LenRange::at_least(lit.len()) else {
            return Ok((0, 0));
        };
        let finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(lit);
        dispatch!(Level::new(), simd => {
            let scanner = finder.scanner(simd);
            self.run_probe_windows(fp, windows, scratch, |scan, out| {
                scan.filter_rows_simd(simd, out, len_range, RowPredCase::substring(&scanner))
            })
        })
    }

    fn run_probe_windows(
        self,
        fp: FramedPage<'_>,
        windows: [(u32, u32); 2],
        scratch: &mut Vec<u64>,
        mut eval: impl FnMut(FramedScan<'_>, &mut [u64]) -> Result<(), FrseError>,
    ) -> Result<(usize, usize), FrseError> {
        let mut probe_hits = 0usize;
        let mut probe_rows = 0usize;
        for (ps, pe) in windows {
            let pscan = PageScan {
                page: self.page,
                scope: FilterScope {
                    selection_mask: None,
                    start: ps,
                    end: pe,
                },
                ignore_ascii_case: self.ignore_ascii_case,
            };
            if pscan.prepare_output(scratch) {
                eval(pscan.framed(fp), scratch)?;
                probe_hits += scratch
                    .iter()
                    .map(|w| w.count_ones() as usize)
                    .sum::<usize>();
            }
            probe_rows += (pe - ps) as usize;
        }
        Ok((probe_hits, probe_rows))
    }

    /// Probe two 64-row groups (start and middle) with `Contains(lit)` before paying for a full-page
    /// compressed NFA/SIMD scan. Skipping a >75%-selective `Contains` prefilter is always sound
    /// because `SimdLikeMatcher` verifies every active row.
    fn contains_prefilter_is_high_selectivity(
        self,
        fp: FramedPage<'_>,
        lit: &[u8],
        scratch: &mut Vec<u64>,
    ) -> Result<bool, FrseError> {
        let span = self.scope.end - self.scope.start;
        // Only probe on pages with `>= 8` groups (`>= 512` rows) and no pre-existing aligned mask
        // (probing 128 rows costs `< 10%` of an 8-group scan and `< 1%` of a 1 MiB page).
        if span < 512 || self.scope.selection_mask.is_some() {
            return Ok(false);
        }
        let group_mask = u32::try_from(PACKED_GROUP_SIZE - 1).expect("PACKED_GROUP_SIZE == 64");
        let s0 = self.scope.start;
        let e0 = (s0 + 64).min(self.scope.end);
        let s1 = (self.scope.start + (span / 2)) & !group_mask;
        let e1 = (s1 + 64).min(self.scope.end);
        // Avoid building `NfaFilter` twice just to probe 128 rows on `Symbol` pages (or unpacking
        // full radix tables). When the 2 probe groups total `<= 64 KiB`, decode-and-scan those 128
        // rows directly via `PreparedSubstring` (~1–2 us, zero NFA builds).
        let use_decoded_probe = !matches!(fp.layout.residuals, ResidualLayout::Raw { .. }) && {
            let lens = fp.row_lens()?;
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut bytes = 0u64;
            for g in [
                (s0 as usize) / PACKED_GROUP_SIZE,
                (s1 as usize) / PACKED_GROUP_SIZE,
            ] {
                let glen = lens.unpack_group(g, &mut rlen_buf);
                for &l in &rlen_buf[..glen] {
                    bytes += u64::from(l);
                }
            }
            bytes <= 65_536
        };
        let (probe_hits, probe_rows) = if use_decoded_probe {
            if self.ignore_ascii_case {
                self.probe_contains_decoded::<true>(fp, lit, [(s0, e0), (s1, e1)], scratch)?
            } else {
                self.probe_contains_decoded::<false>(fp, lit, [(s0, e0), (s1, e1)], scratch)?
            }
        } else {
            let mut hits = 0usize;
            let mut rows = 0usize;
            for (ps, pe) in [(s0, e0), (s1, e1)] {
                let pscan = PageScan {
                    page: self.page,
                    scope: FilterScope {
                        selection_mask: None,
                        start: ps,
                        end: pe,
                    },
                    ignore_ascii_case: self.ignore_ascii_case,
                };
                pscan.contains(lit, scratch)?;
                hits += scratch
                    .iter()
                    .map(|w| w.count_ones() as usize)
                    .sum::<usize>();
                rows += (pe - ps) as usize;
            }
            (hits, rows)
        };
        Ok(probe_hits.saturating_mul(4) > probe_rows.saturating_mul(3))
    }

    fn run_like_prefilters(
        self,
        fp: FramedPage<'_>,
        prefilters: &[LikePreFilter],
        cand: &mut Vec<u64>,
        scratch: &mut Vec<u64>,
    ) -> Result<Option<bool>, FrseError> {
        let mut has_cand = false;
        let total_rows = (self.scope.end - self.scope.start) as usize;
        let mut prev_hits = self.scope.max_active_rows();
        for pf in prefilters.iter().take(LIKE_PREFILTER_STAGES_MAX) {
            if !like_prefilter_worthwhile(fp, pf, self.ignore_ascii_case)? {
                continue;
            }
            let cur_scan = if has_cand {
                self.with_aligned_mask(cand)
            } else {
                self
            };
            if let LikePreFilter::Contains(lit) = pf
                && !has_cand
                && cur_scan.contains_prefilter_is_high_selectivity(fp, lit, scratch)?
            {
                continue;
            }
            match pf {
                LikePreFilter::StartsWith(lit) => cur_scan.starts_with(lit, scratch)?,
                LikePreFilter::EndsWith(lit) => cur_scan.ends_with(lit, scratch)?,
                LikePreFilter::Contains(lit) => cur_scan.contains(lit, scratch)?,
            }
            let hits: usize = scratch.iter().map(|w| w.count_ones() as usize).sum();
            if hits == 0 {
                return Ok(None);
            }
            std::mem::swap(cand, scratch);
            has_cand = true;
            // Once candidates drop below `total_rows / 32` (< 3.1%), decoding the surviving rows into
            // `SimdLikeMatcher` is cheaper than another full-page compressed scan. On plain non-ASCII
            // `Direct + Raw`, however, `Contains` has zero decode overhead and runs ~5x faster than
            // UTF-8 `like_tokens_match`, so keep filtering while stages remain selective.
            let raw_non_ascii = !self.page.is_ascii()
                && matches!(fp.layout.residuals, ResidualLayout::Raw { .. })
                && fp.layout.delta16_prefix_lens().is_none()
                && fp.const_prefix().is_empty();
            if !raw_non_ascii && hits.saturating_mul(32) < total_rows {
                break;
            }
            if matches!(pf, LikePreFilter::Contains(_)) && hits.saturating_mul(2) > prev_hits {
                break;
            }
            prev_hits = hits;
        }
        Ok(Some(has_cand))
    }

    fn resolve_const_prefix_ascii<const IGNORE_ASCII_CASE: bool>(
        self,
        fp: FramedPage<'_>,
        matcher: &mut CompiledLikeMatcher<IGNORE_ASCII_CASE>,
        out: &mut Vec<u64>,
    ) -> Result<Option<usize>, FrseError> {
        let cp = fp.const_prefix();
        if !self.page.is_ascii() {
            return Ok(Some(matcher.strip_const_prefix_tokens(cp)));
        }
        match matcher.simplify_with_const_prefix_ascii(cp) {
            ConstPrefixAsciiOutcome::NoMatch => Ok(None),
            ConstPrefixAsciiOutcome::ExactLen(exact) => {
                self.framed(fp)
                    .filter_by_len_range(LenRange::exact(exact), out)?;
                Ok(None)
            }
            ConstPrefixAsciiOutcome::AllNonEmpty => {
                self.framed(fp).filter_nonempty_active(out)?;
                Ok(None)
            }
            ConstPrefixAsciiOutcome::EndsWith { prefix_len, suffix } => {
                let Some(min_len) = (prefix_len as usize)
                    .checked_add(suffix.len())
                    .and_then(|n| u32::try_from(n).ok())
                else {
                    return Ok(None);
                };
                let lens = fp.row_lens()?;
                if lens.constant_value().is_some_and(|c| c < min_len) {
                    return Ok(None);
                }
                self.ends_with(&suffix, out)?;
                if lens.constant_value().is_none()
                    && affixes_can_overlap(&cp[..prefix_len as usize], &suffix, IGNORE_ASCII_CASE)
                {
                    filter_out_min_len(self.framed(fp), lens, min_len, out);
                }
                Ok(None)
            }
            ConstPrefixAsciiOutcome::Continue { cp_skip } => Ok(Some(cp_skip as usize)),
        }
    }

    fn like_complex(
        self,
        pattern: &[u8],
        prefilters: &[LikePreFilter],
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if let PageKind::WholeDict(wd) = self.page.kind() {
            return self.filter_whole_dict_delegated(wd, out, |s, hits| s.like(pattern, hits));
        }
        if let PageKind::Constant(c) = self.page.kind() {
            let is_ascii = self.page.is_ascii();
            let v = c.value();
            let matches = if self.ignore_ascii_case {
                let matcher = CompiledLikeMatcher::<true>::compile(pattern);
                dispatch!(Level::new(), simd => matcher.scanner(simd, is_ascii).matches(v))
            } else {
                let matcher = CompiledLikeMatcher::<false>::compile(pattern);
                dispatch!(Level::new(), simd => matcher.scanner(simd, is_ascii).matches(v))
            };
            return if matches {
                self.all_active_valid(out)
            } else {
                Ok(())
            };
        }
        let PageKind::Framed(fp) = self.page.kind() else {
            unreachable!("WholeDict handled above");
        };
        if self.ignore_ascii_case {
            self.like_complex_framed::<true>(fp, pattern, prefilters, out)
        } else {
            self.like_complex_framed::<false>(fp, pattern, prefilters, out)
        }
    }

    fn like_complex_framed<const IGNORE_ASCII_CASE: bool>(
        self,
        fp: FramedPage<'_>,
        pattern: &[u8],
        prefilters: &[LikePreFilter],
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError>
    where
        RowPredCase: RowPredForCase<IGNORE_ASCII_CASE>,
    {
        let mut matcher = CompiledLikeMatcher::<IGNORE_ASCII_CASE>::compile(pattern);
        let cp = fp.const_prefix();
        if let Some((seg1_end, seg2)) = matcher.two_seg_after_const_prefix(cp) {
            if bytes_contains(&cp[seg1_end..], seg2, IGNORE_ASCII_CASE) {
                return self.framed(fp).filter_nonempty_active(out);
            }
            if !bytes_contains(&cp[..seg1_end], seg2, IGNORE_ASCII_CASE)
                && !has_prefix_needle_overlap(&cp[..seg1_end], seg2, IGNORE_ASCII_CASE)
            {
                return self.contains(seg2, out);
            }
        }
        let Some(cp_skip) = self.resolve_const_prefix_ascii(fp, &mut matcher, out)? else {
            return Ok(());
        };
        with_query_scratch(
            |s| &s.like_cand,
            |cand| {
                with_query_scratch(
                    |s| &s.like_scratch,
                    |scratch| {
                        let Some(has_cand) =
                            self.run_like_prefilters(fp, prefilters, cand, scratch)?
                        else {
                            return Ok(());
                        };
                        let Some(len_range) = LenRange::at_least(cp_skip + matcher.min_len())
                        else {
                            return Ok(());
                        };
                        let final_scan = if has_cand {
                            self.with_aligned_mask(cand)
                        } else {
                            self
                        };
                        final_scan.framed(fp).eval_like_complex_rows(
                            self.page.is_ascii(),
                            &matcher,
                            (cp_skip, len_range),
                            out,
                        )
                    },
                )
            },
        )
    }
}

/// Returns whether running `pf` as a compressed prefilter beats going straight to the exact
/// `SimdLikeMatcher` row scan for `fp`'s layout.
fn like_prefilter_worthwhile(
    fp: FramedPage<'_>,
    pf: &LikePreFilter,
    ignore_ascii_case: bool,
) -> Result<bool, FrseError> {
    let cp = fp.const_prefix();
    match pf {
        LikePreFilter::StartsWith(lit) => {
            // Skip a no-op `StartsWith` already guaranteed by `const_prefix` on non-empty rows
            // (`lit` is non-empty, and `eval_like_complex_rows` already filters out empty rows).
            Ok(!(!cp.is_empty()
                && lit.len() <= cp.len()
                && bytes_eq(&cp[..lit.len()], lit, ignore_ascii_case)))
        }
        LikePreFilter::EndsWith(_) => Ok(true),
        LikePreFilter::Contains(lit) => {
            if !cp.is_empty() && bytes_contains(cp, lit, ignore_ascii_case) {
                return Ok(false);
            }
            match fp.layout.residuals {
                ResidualLayout::Symbol { .. } => Ok(true),
                ResidualLayout::Radix { mode, meta, .. } => {
                    if fp.layout.delta16_prefix_lens().is_some()
                        || !can_use_direct_radix_contains(cp, lit, ignore_ascii_case)
                    {
                        return Ok(false);
                    }
                    // `NibbleNeedleSimd` accelerates `needle.len() >= 2`; for 1-byte needles
                    // covered by the alphabet, scalar `nibble16_contains_short` is slower than
                    // decoding + `SimdLikeMatcher` (and 1-byte hex needles have ~87% selectivity).
                    // Still run when uncovered (O(1) page reject).
                    if lit.len() < 2
                        && !ignore_ascii_case
                        && let ParsedRadixMeta::Nibble16 { alphabet } =
                            ParsedRadixMeta::parse(mode, fp.slice(meta))?
                        && alphabet.covers(lit)
                    {
                        return Ok(false);
                    }
                    Ok(true)
                }
                ResidualLayout::Raw { .. } => {
                    Ok(fp.layout.delta16_prefix_lens().is_none() && cp.is_empty())
                }
                ResidualLayout::Empty | ResidualLayout::RowLz { .. } => Ok(false),
            }
        }
    }
}

impl FramedScan<'_> {
    fn eval_like_trailing_underscores<S: Simd, const IGNORE_ASCII_CASE: bool>(
        self,
        simd: S,
        (lit, k): (&[u8], usize),
        (cp_skip, len_range): (usize, LenRange),
        out: &mut [u64],
    ) -> Result<(), FrseError>
    where
        RowPredCase: RowPredForCase<IGNORE_ASCII_CASE>,
    {
        let cp = self.fp.const_prefix();
        let cp_tail = &cp[cp_skip.min(cp.len())..];
        let finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(lit);
        if !cp_tail.is_empty()
            && let Some(pos) = finder.find_with_simd(simd, cp_tail)
        {
            let Some(min_rlen) = cp_skip
                .checked_add(pos)
                .and_then(|v| v.checked_add(lit.len()))
                .and_then(|v| v.checked_add(k))
                .and_then(|v| u32::try_from(v).ok())
            else {
                return Ok(());
            };
            assert!(min_rlen >= 2, "non-empty lit and k >= 1");
            return self.filter_by_len_range(LenRange::at_least_u32(min_rlen), out);
        }
        let scanner = finder.scanner(simd);
        if !has_prefix_needle_overlap(cp_tail, lit, IGNORE_ASCII_CASE)
            && self.fp.layout.delta16_prefix_lens().is_none()
            && let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            && self.should_use_tiled_symbol_scan()
        {
            return self.filter_direct_symbol_body_tiled(
                simd,
                (symbol_table, payload),
                lit.len() + k,
                out,
                |body| scanner.contains(&body[..body.len() - k]),
            );
        }
        self.filter_rows_simd(
            simd,
            out,
            len_range,
            RowPredCase::trailing_underscores(
                &scanner,
                narrow(cp_skip),
                narrow(k),
                narrow(lit.len() + k),
            ),
        )
    }

    fn eval_like_complex_rows<const IGNORE_ASCII_CASE: bool>(
        self,
        is_ascii: bool,
        matcher: &CompiledLikeMatcher<IGNORE_ASCII_CASE>,
        (cp_skip, len_range): (usize, LenRange),
        out: &mut [u64],
    ) -> Result<(), FrseError>
    where
        RowPredCase: RowPredForCase<IGNORE_ASCII_CASE>,
    {
        dispatch!(Level::new(), simd => {
            if is_ascii
                && let Some((lit, k)) = matcher.trailing_underscores_contains()
            {
                return self.eval_like_trailing_underscores::<_, IGNORE_ASCII_CASE>(
                    simd,
                    (&lit, k),
                    (cp_skip, len_range),
                    out,
                );
            }
            let cp = self.fp.const_prefix();
            let cp_tail = &cp[cp_skip.min(cp.len())..];
            if let Some(first_lit) = matcher.leading_anyseq_literal()
                && PreparedSubstring::<IGNORE_ASCII_CASE>::new(first_lit)
                    .find_with_simd(simd, cp_tail)
                    .is_none()
                && !has_prefix_needle_overlap(cp_tail, first_lit, IGNORE_ASCII_CASE)
                && self.fp.layout.delta16_prefix_lens().is_none()
                && let ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                } = self.fp.layout.residuals
                && self.should_use_tiled_symbol_scan()
            {
                let simd_matcher = matcher.scanner(simd, is_ascii);
                return self.filter_direct_symbol_body_tiled(
                    simd,
                    (symbol_table, payload),
                    matcher.min_len(),
                    out,
                    |body| simd_matcher.matches(body),
                );
            }
            let simd_matcher = matcher.scanner(simd, is_ascii);
            self.filter_rows_simd(
                simd,
                out,
                len_range,
                RowPredCase::like(&simd_matcher, narrow(cp_skip)),
            )
        })
    }
}
