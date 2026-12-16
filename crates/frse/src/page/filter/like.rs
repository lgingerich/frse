use fearless_simd::{Level, dispatch};

use super::super::{FramedPage, PageKind};
use super::fallback::LenRange;
use super::pattern::{CompiledLikeMatcher, LikePattern, LikePreFilter};
use super::radix::{can_use_direct_radix_contains, has_prefix_needle_overlap};
use super::{
    FilterScope, FramedScan, PageScan, bytes_contains, bytes_eq, filter_active_by_len_range,
    with_query_scratch,
};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::util::bytes::PreparedSubstring;
use crate::util::wire::PACKED_GROUP_SIZE;

const LIKE_PREFILTER_STAGES_MAX: usize = 4;

// ================================================================================================
// SQL LIKE / ILIKE
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn like(self, pattern: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if self.ignore_ascii_case {
            self.like_case::<true>(pattern, out)
        } else {
            self.like_case::<false>(pattern, out)
        }
    }

    fn like_case<const IGNORE_ASCII_CASE: bool>(
        self,
        pattern: &[u8],
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        match LikePattern::parse(pattern) {
            LikePattern::Any => self.all_active_valid(out),
            LikePattern::Equals(lit) => self.eq(&lit, out),
            LikePattern::StartsWith(lit) => self.starts_with(&lit, out),
            LikePattern::EndsWith(lit) => self.ends_with(&lit, out),
            LikePattern::Contains(lit) => self.contains(&lit, out),
            LikePattern::StartsAndEnds(pre, suf) => {
                self.like_starts_and_ends::<IGNORE_ASCII_CASE>(pattern, (&pre, &suf), out)
            }
            LikePattern::CharLen { min, exact } => {
                self.like_char_len::<IGNORE_ASCII_CASE>(pattern, min, exact, out)
            }
            LikePattern::Complex(prefilters) => {
                self.like_complex::<IGNORE_ASCII_CASE>(pattern, &prefilters, out)
            }
        }
    }

    fn like_starts_and_ends<const IGNORE_ASCII_CASE: bool>(
        self,
        pattern: &[u8],
        (pre, suf): (&[u8], &[u8]),
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if let PageKind::WholeDict(wd) = self.page.kind() {
            return self.filter_whole_dict_delegated(wd, out, |f, hits| {
                f.with_ignore_ascii_case(IGNORE_ASCII_CASE)
                    .like(pattern, hits)
            });
        }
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
        let PageKind::Framed(fp) = self.page.kind() else {
            unreachable!("WholeDict handled above");
        };
        let lens = fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| c < min_len) {
            return Ok(());
        }
        with_query_scratch(
            |s| &s.like_cand,
            |cand| {
                self.starts_with(pre, cand)?;
                if cand.iter().all(|&w| w == 0) {
                    return Ok(());
                }
                self.with_aligned_mask(cand).ends_with(suf, out)?;
                if lens.constant_value().is_none() {
                    let min_range = LenRange {
                        min: min_len,
                        max_incl: u32::MAX,
                    };
                    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                    for (g, out_word) in self.framed(fp).groups(out) {
                        if *out_word == 0 {
                            continue;
                        }
                        let _ = lens.unpack_group(g, &mut rlen_buf);
                        *out_word = filter_active_by_len_range(*out_word, &rlen_buf, min_range);
                    }
                }
                Ok(())
            },
        )
    }

    fn like_char_len<const IGNORE_ASCII_CASE: bool>(
        self,
        pattern: &[u8],
        min: u64,
        exact: bool,
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.page.is_ascii() {
            return self.like_complex::<IGNORE_ASCII_CASE>(pattern, &[], out);
        }
        if !self.prepare_output(out) {
            return Ok(());
        }
        if let PageKind::WholeDict(wd) = self.page.kind() {
            return self.filter_whole_dict_delegated(wd, out, |f, hits| f.like(pattern, hits));
        }
        let Ok(min_u32) = u32::try_from(min) else {
            return Ok(());
        };
        let PageKind::Framed(fp) = self.page.kind() else {
            unreachable!("WholeDict handled above");
        };
        let scan = self.framed(fp);
        if exact {
            scan.filter_by_row_len(out, |rlen| rlen == min_u32)
        } else {
            scan.filter_by_row_len(out, |rlen| rlen >= min_u32)
        }
    }

    /// Probe two 64-row groups (start and middle) with `Contains(lit)` before paying for a full-page
    /// compressed NFA/SIMD scan. Skipping a >75%-selective `Contains` prefilter is always sound
    /// because `SimdLikeMatcher` verifies every active row.
    fn contains_prefilter_is_high_selectivity(
        self,
        lit: &[u8],
        scratch: &mut Vec<u64>,
    ) -> Result<bool, FrseError> {
        let span = self.scope.end - self.scope.start;
        // Only probe on pages with `>= 8` groups (`>= 512` rows) and no pre-existing aligned mask
        // (probing 128 rows costs `< 10%` of an 8-group scan and `< 1%` of a 1 MiB page).
        if span < 512 || self.scope.selection_mask.is_some() {
            return Ok(false);
        }
        let s0 = self.scope.start;
        let e0 = (s0 + 64).min(self.scope.end);
        let s1 = self.scope.start + (span / 2);
        let e1 = (s1 + 64).min(self.scope.end);
        let mut probe_hits = 0usize;
        let mut probe_rows = 0usize;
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
            probe_hits += scratch
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum::<usize>();
            probe_rows += (pe - ps) as usize;
        }
        Ok(probe_hits.saturating_mul(4) > probe_rows.saturating_mul(3))
    }

    fn run_like_prefilters<const IGNORE_ASCII_CASE: bool>(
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
            if !like_prefilter_worthwhile(fp, pf, IGNORE_ASCII_CASE) {
                continue;
            }
            let cur_scan = if has_cand {
                self.with_aligned_mask(cand)
            } else {
                self
            };
            if let LikePreFilter::Contains(lit) = pf
                && !has_cand
                && ((!fp.const_prefix().is_empty()
                    && bytes_contains(fp.const_prefix(), lit, IGNORE_ASCII_CASE))
                    || cur_scan.contains_prefilter_is_high_selectivity(lit, scratch)?)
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
            // `SimdLikeMatcher` is cheaper than another full-page compressed scan. Conversely, if a
            // `Contains` prefilter eliminated `< 50%` of remaining rows (`hits * 2 > prev_hits`),
            // subsequent shorter `Contains` stages are unlikely to pay back their NFA scan cost.
            if hits.saturating_mul(32) < total_rows {
                break;
            }
            if matches!(pf, LikePreFilter::Contains(_)) && hits.saturating_mul(2) > prev_hits {
                break;
            }
            prev_hits = hits;
        }
        Ok(Some(has_cand))
    }

    fn like_complex<const IGNORE_ASCII_CASE: bool>(
        self,
        pattern: &[u8],
        prefilters: &[LikePreFilter],
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if let PageKind::WholeDict(wd) = self.page.kind() {
            return self.filter_whole_dict_delegated(wd, out, |f, hits| {
                f.with_ignore_ascii_case(IGNORE_ASCII_CASE)
                    .like(pattern, hits)
            });
        }
        let PageKind::Framed(fp) = self.page.kind() else {
            unreachable!("WholeDict handled above");
        };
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
        let cp_skip = matcher.strip_const_prefix_tokens(cp);
        with_query_scratch(
            |s| &s.like_cand,
            |cand| {
                with_query_scratch(
                    |s| &s.like_scratch,
                    |scratch| {
                        let Some(has_cand) = self.run_like_prefilters::<IGNORE_ASCII_CASE>(
                            fp, prefilters, cand, scratch,
                        )?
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
) -> bool {
    let cp = fp.const_prefix();
    let allows_empty = fp.layout.header.const_prefix_allows_empty();
    match pf {
        LikePreFilter::StartsWith(lit) => {
            // Skip a no-op `StartsWith` already guaranteed by `const_prefix` on non-empty rows.
            !(!cp.is_empty()
                && !allows_empty
                && lit.len() <= cp.len()
                && bytes_eq(&cp[..lit.len()], lit, ignore_ascii_case))
        }
        LikePreFilter::EndsWith(_) => !matches!(fp.layout.residuals, ResidualLayout::RowLz { .. }),
        LikePreFilter::Contains(lit) => {
            if !cp.is_empty() && !allows_empty && bytes_contains(cp, lit, ignore_ascii_case) {
                return false;
            }
            match fp.layout.residuals {
                ResidualLayout::Symbol { .. } => true,
                ResidualLayout::Radix { .. } => {
                    fp.layout.delta16_prefix_lens().is_none()
                        && can_use_direct_radix_contains(fp, cp, lit, ignore_ascii_case)
                            .unwrap_or(false)
                }
                ResidualLayout::Empty
                | ResidualLayout::Raw { .. }
                | ResidualLayout::RowLz { .. } => false,
            }
        }
    }
}

impl FramedScan<'_> {
    fn eval_like_complex_rows<const IGNORE_ASCII_CASE: bool>(
        self,
        is_ascii: bool,
        matcher: &CompiledLikeMatcher<IGNORE_ASCII_CASE>,
        (cp_skip, len_range): (usize, LenRange),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        dispatch!(Level::new(), simd => {
            if is_ascii
                && let Some((lit, k)) = matcher.trailing_underscores_contains()
            {
                let cp = self.fp.const_prefix();
                let cp_tail = &cp[cp_skip.min(cp.len())..];
                let finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(&lit);
                if !cp_tail.is_empty()
                    && let Some(pos) = finder.find(cp_tail)
                {
                    let Some(min_rlen) = cp_skip
                        .checked_add(pos)
                        .and_then(|v| v.checked_add(lit.len()))
                        .and_then(|v| v.checked_add(k))
                        .and_then(|v| u32::try_from(v).ok())
                    else {
                        return Ok(());
                    };
                    return self.filter_by_row_len(out, |rlen| rlen >= min_rlen && rlen > 0);
                }
                let scanner = finder.scanner(simd);
                if !has_prefix_needle_overlap(cp_tail, &lit, IGNORE_ASCII_CASE)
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
                self.filter_rows(out, len_range, |row| {
                    let tail = &row[cp_skip..];
                    tail.len() >= lit.len() + k && scanner.contains(&tail[..tail.len() - k])
                })
            } else {
                let simd_matcher = matcher.scanner(simd);
                let cp = self.fp.const_prefix();
                let cp_tail = &cp[cp_skip.min(cp.len())..];
                if let Some(first_lit) = matcher.leading_anyseq_literal()
                    && !bytes_contains(cp_tail, first_lit, IGNORE_ASCII_CASE)
                    && !has_prefix_needle_overlap(cp_tail, first_lit, IGNORE_ASCII_CASE)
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
                        matcher.min_len(),
                        out,
                        |body| simd_matcher.matches(body),
                    );
                }
                self.filter_rows(out, len_range, |row| {
                    simd_matcher.matches(&row[cp_skip..])
                })
            }
        })
    }
}
