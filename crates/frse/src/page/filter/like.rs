use fearless_simd::dispatch;

use super::radix::can_use_direct_radix_contains;
use super::scan::{LenRange, PageScan, bytes_contains, bytes_eq, with_query_scratch};
use crate::errors::FrseError;
use crate::page::decode::PageDecoder;
use crate::page::layout::ResidualLayout;
use crate::page::pattern::{
    CompiledLikeMatcher, ConstPrefixLikeOutcome, LikePattern, LikePreFilter,
    simplify_like_const_prefix,
};
use crate::page::repr::{FramedPage, PageKind};
use crate::util::bytes::PreparedSubstring;
use crate::util::slop::simd_level;

const LIKE_PREFILTER_STAGES_MAX: usize = 4;
const PROBE_SAMPLE_ROWS: usize = 8;
const PROBE_MAX_BYTES: u64 = 16 * 1024;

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

fn filter_affix_stage(
    scan: PageScan<'_>,
    is_end: bool,
    lit: &[u8],
    dst: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if is_end {
        scan.ends_with(lit, dst)
    } else {
        scan.starts_with(lit, dst)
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
                return self.fill_if(
                    constant_matches_starts_and_ends(c.value(), (pre, suf), self.ignore_ascii_case),
                    out,
                );
            }
            PageKind::Framed(fp) => fp,
        };
        if self.page.is_ascii() && (!pre.is_ascii() || !suf.is_ascii()) {
            return Ok(());
        }
        let Some(min_range) = pre
            .len()
            .checked_add(suf.len())
            .and_then(LenRange::at_least)
        else {
            return Ok(());
        };
        let lens = fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| c < min_range.min) {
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
                self.ends_with(suf, out)?;
                return if need_len_check {
                    self.framed(fp).filter_by_len_range::<true>(min_range, out)
                } else {
                    Ok(())
                };
            }
            if !bytes_eq(&pre[..cp.len()], cp, self.ignore_ascii_case) {
                return Ok(());
            }
        }
        let ends_first = suf.len() > pre.len() && fp.layout.delta16_prefix_lens().is_none();
        with_query_scratch(
            |s| &s.like_cand,
            |cand| {
                let (first, second) = if ends_first { (suf, pre) } else { (pre, suf) };
                filter_affix_stage(self, ends_first, first, cand)?;
                if cand.iter().all(|&w| w == 0) {
                    return Ok(());
                }
                filter_affix_stage(self.with_aligned_mask(cand), !ends_first, second, out)?;
                if need_len_check {
                    self.framed(fp)
                        .filter_by_len_range::<true>(min_range, out)?;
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.like(pattern, hits))
            }
            PageKind::Constant(c) => {
                let len = c.value().len() as u64;
                self.fill_if(if exact { len == min } else { len >= min }, out)
            }
            PageKind::Framed(fp) => {
                let Ok(min_u32) = u32::try_from(min) else {
                    return Ok(());
                };
                let len_range = if exact {
                    LenRange::exact(min_u32)
                } else {
                    LenRange::at_least_u32(min_u32)
                };
                self.framed(fp).filter_by_len_range::<false>(len_range, out)
            }
        }
    }

    fn sample_contains_hits(
        self,
        fp: FramedPage<'_>,
        prefilters: &[LikePreFilter],
        order: &[usize],
    ) -> Result<Option<(usize, [u16; LIKE_PREFILTER_STAGES_MAX])>, FrseError> {
        let span = self.scope.end - self.scope.start;
        if span < 512 || self.scope.selection_mask.is_some() {
            return Ok(None);
        }
        let lens = fp.row_lens()?;
        let validity = self.page.page_validity();
        let step = (span as usize / PROBE_SAMPLE_ROWS).max(1);
        let mut ids = [0u32; PROBE_SAMPLE_ROWS];
        let mut id_count = 0usize;
        let mut total_bytes = 0u64;
        for i in 0..PROBE_SAMPLE_ROWS {
            let row = self.scope.start + crate::util::narrow::<u32, _>(i * step);
            if !validity.is_valid(row as usize) {
                continue;
            }
            let rlen = u64::from(lens.value_at(row as usize));
            if total_bytes + rlen > PROBE_MAX_BYTES {
                if id_count >= 4 {
                    break;
                }
                return Ok(None);
            }
            total_bytes += rlen;
            ids[id_count] = row;
            id_count += 1;
        }
        if id_count == 0 {
            return Ok(None);
        }
        let mut hits = [0u16; LIKE_PREFILTER_STAGES_MAX];
        with_query_scratch(
            |s| &s.decode_buf,
            |buf| {
                with_query_scratch(
                    |s| &s.nfa_state,
                    |offs| {
                        PageDecoder::new(self.page).indices(&ids[..id_count], buf, offs)?;
                        dispatch!(simd_level(), simd => {
                            macro_rules! scan_lit {
                                ($ci:literal, $lit:expr) => {{
                                    let f = PreparedSubstring::<$ci>::new($lit);
                                    let sc = f.scanner(simd);
                                    offs.windows(2)
                                        .filter(|p| sc.contains(&buf[p[0] as usize..p[1] as usize]))
                                        .count()
                                }};
                            }
                            for (slot, &idx) in order.iter().enumerate() {
                                if let LikePreFilter::Contains(lit) = &prefilters[idx] {
                                    let n = if self.ignore_ascii_case {
                                        scan_lit!(true, lit)
                                    } else {
                                        scan_lit!(false, lit)
                                    };
                                    hits[slot] = crate::util::narrow(n);
                                }
                            }
                        });
                        Ok::<(), FrseError>(())
                    },
                )
            },
        )?;
        Ok(Some((id_count, hits)))
    }

    /// Sample up to `PROBE_SAMPLE_ROWS` evenly-strided valid rows (capped at `PROBE_MAX_BYTES`)
    /// to rank worthwhile `Contains` prefilters by selectivity and drop high-selectivity (`> 75%`)
    /// stages.
    fn order_contains_prefilters(
        self,
        fp: FramedPage<'_>,
        prefilters: &[LikePreFilter],
    ) -> Result<([usize; LIKE_PREFILTER_STAGES_MAX], usize), FrseError> {
        let mut order = [0usize; LIKE_PREFILTER_STAGES_MAX];
        let mut count = 0usize;
        for (idx, pf) in prefilters
            .iter()
            .take(LIKE_PREFILTER_STAGES_MAX)
            .enumerate()
        {
            if matches!(pf, LikePreFilter::Contains(_))
                && like_prefilter_worthwhile(fp, pf, self.ignore_ascii_case)
            {
                order[count] = idx;
                count += 1;
            }
        }
        if count == 0 || !matches!(fp.layout.residuals, ResidualLayout::Symbol { .. }) {
            return Ok((order, count));
        }
        let Some((tested, hits)) = self.sample_contains_hits(fp, prefilters, &order[..count])?
        else {
            return Ok((order, count));
        };
        let mut ranked = [(0u16, 0usize); LIKE_PREFILTER_STAGES_MAX];
        let mut kept = 0usize;
        for slot in 0..count {
            if usize::from(hits[slot]).saturating_mul(4) <= tested.saturating_mul(3) {
                ranked[kept] = (hits[slot], order[slot]);
                kept += 1;
            }
        }
        // Rank fewest hits first, tie-breaking by original longest-first index.
        ranked[..kept].sort_unstable_by_key(|&(h, idx)| (h, idx));
        for (slot, &(_, idx)) in ranked[..kept].iter().enumerate() {
            order[slot] = idx;
        }
        Ok((order, kept))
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
        // On plain non-ASCII `Direct + Raw` pages, `SimdLikeMatcher` must walk UTF-8 codepoints for
        // `_` wildcards, so chaining additional SIMD byte prefilters still pays off even below 1/32.
        let raw_non_ascii = !self.page.is_ascii()
            && matches!(fp.layout.residuals, ResidualLayout::Raw { .. })
            && fp.layout.delta16_prefix_lens().is_none()
            && fp.const_prefix().is_empty();
        let mut run_stage = |pf: &LikePreFilter,
                             hc: &mut bool,
                             ph: &mut usize|
         -> Result<std::ops::ControlFlow<Option<bool>>, FrseError> {
            let cur_scan = if *hc {
                self.with_aligned_mask(cand)
            } else {
                self
            };
            match pf {
                LikePreFilter::StartsWith(lit) => cur_scan.starts_with(lit, scratch)?,
                LikePreFilter::EndsWith(lit) => cur_scan.ends_with(lit, scratch)?,
                LikePreFilter::Contains(lit) => cur_scan.contains(lit, scratch)?,
            }
            let hits: usize = scratch.iter().map(|w| w.count_ones() as usize).sum();
            if hits == 0 {
                return Ok(std::ops::ControlFlow::Break(None));
            }
            std::mem::swap(cand, scratch);
            *hc = true;
            if (!raw_non_ascii && hits.saturating_mul(32) < total_rows)
                || (matches!(pf, LikePreFilter::Contains(_)) && hits.saturating_mul(2) > *ph)
            {
                return Ok(std::ops::ControlFlow::Break(Some(true)));
            }
            *ph = hits;
            Ok(std::ops::ControlFlow::Continue(()))
        };
        for pf in prefilters.iter().take(LIKE_PREFILTER_STAGES_MAX) {
            if !matches!(pf, LikePreFilter::Contains(_))
                && like_prefilter_worthwhile(fp, pf, self.ignore_ascii_case)
                && let std::ops::ControlFlow::Break(res) =
                    run_stage(pf, &mut has_cand, &mut prev_hits)?
            {
                return Ok(res);
            }
        }
        let (contains_order, contains_count) = self.order_contains_prefilters(fp, prefilters)?;
        for &idx in &contains_order[..contains_count] {
            if let std::ops::ControlFlow::Break(res) =
                run_stage(&prefilters[idx], &mut has_cand, &mut prev_hits)?
            {
                return Ok(res);
            }
        }
        Ok(Some(has_cand))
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.like(pattern, hits))
            }
            PageKind::Constant(c) => {
                let v = c.value();
                let is_ascii = self.page.is_ascii();
                let matches = if self.ignore_ascii_case {
                    let matcher = CompiledLikeMatcher::<true>::compile(pattern, is_ascii);
                    dispatch!(simd_level(), simd => matcher.scanner(simd).matches(v))
                } else {
                    let matcher = CompiledLikeMatcher::<false>::compile(pattern, is_ascii);
                    dispatch!(simd_level(), simd => matcher.scanner(simd).matches(v))
                };
                self.fill_if(matches, out)
            }
            PageKind::Framed(fp) => {
                if self.ignore_ascii_case {
                    self.like_complex_framed::<true>(fp, pattern, prefilters, out)
                } else {
                    self.like_complex_framed::<false>(fp, pattern, prefilters, out)
                }
            }
        }
    }

    fn like_complex_framed<const IGNORE_ASCII_CASE: bool>(
        self,
        fp: FramedPage<'_>,
        pattern: &[u8],
        prefilters: &[LikePreFilter],
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        let cp = fp.const_prefix();
        if self.page.is_ascii() && !cp.is_empty() {
            match simplify_like_const_prefix::<IGNORE_ASCII_CASE>(pattern, cp) {
                ConstPrefixLikeOutcome::NoMatch => return Ok(()),
                ConstPrefixLikeOutcome::ExactLen(exact) => {
                    return self
                        .framed(fp)
                        .filter_by_len_range::<false>(LenRange::exact(exact), out);
                }
                ConstPrefixLikeOutcome::AllNonEmpty => {
                    return self.framed(fp).filter_nonempty_active(out);
                }
                ConstPrefixLikeOutcome::EndsWith { prefix_len, suffix } => {
                    let Some(min_range) = (prefix_len as usize)
                        .checked_add(suffix.len())
                        .and_then(LenRange::at_least)
                    else {
                        return Ok(());
                    };
                    let lens = fp.row_lens()?;
                    if lens.constant_value().is_some_and(|c| c < min_range.min) {
                        return Ok(());
                    }
                    self.ends_with(&suffix, out)?;
                    if lens.constant_value().is_none()
                        && affixes_can_overlap(
                            &cp[..prefix_len as usize],
                            &suffix,
                            IGNORE_ASCII_CASE,
                        )
                    {
                        self.framed(fp)
                            .filter_by_len_range::<true>(min_range, out)?;
                    }
                    return Ok(());
                }
                ConstPrefixLikeOutcome::Continue => {}
            }
        }
        let matcher =
            CompiledLikeMatcher::<IGNORE_ASCII_CASE>::compile(pattern, self.page.is_ascii());
        let Some(len_range) = LenRange::at_least(matcher.min_len()) else {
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
                        let final_scan = if has_cand {
                            self.with_aligned_mask(cand)
                        } else {
                            self
                        };
                        dispatch!(simd_level(), simd => {
                            let simd_matcher = matcher.scanner(simd);
                            final_scan.framed(fp).filter_rows_simd(simd, out, len_range, |row| {
                                simd_matcher.matches(row)
                            })
                        })
                    },
                )
            },
        )
    }
}

fn like_prefilter_worthwhile(
    fp: FramedPage<'_>,
    pf: &LikePreFilter,
    ignore_ascii_case: bool,
) -> bool {
    let cp = fp.const_prefix();
    match pf {
        LikePreFilter::StartsWith(lit) => {
            !(!cp.is_empty()
                && lit.len() <= cp.len()
                && bytes_eq(&cp[..lit.len()], lit, ignore_ascii_case))
        }
        LikePreFilter::EndsWith(_) => true,
        LikePreFilter::Contains(lit) => {
            if !cp.is_empty() && bytes_contains(cp, lit, ignore_ascii_case) {
                return false;
            }
            match fp.layout.residuals {
                ResidualLayout::Symbol { .. } => true,
                ResidualLayout::Radix { .. } => {
                    fp.layout.delta16_prefix_lens().is_none()
                        && can_use_direct_radix_contains(cp, lit, ignore_ascii_case)
                }
                ResidualLayout::Raw { .. } => {
                    fp.layout.delta16_prefix_lens().is_none() && cp.is_empty()
                }
                ResidualLayout::Empty | ResidualLayout::RowLz { .. } => false,
            }
        }
    }
}
