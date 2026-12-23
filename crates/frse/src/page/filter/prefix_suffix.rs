use std::ops::Range;

use super::delta16::delta16_supports_lcp_scan;
use super::scan::{
    FramedScan, LenRange, PageScan, bytes_eq, has_prefix_needle_overlap, resolve_undecided_lanes,
};
use crate::codecs::Verdict;
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::PageKind;
use crate::util::bytes::next_prefix_upper_bound;

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn starts_with(self, prefix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if prefix.is_empty() {
            return self.all_active_valid(out);
        }
        if self.page.is_ascii() && !prefix.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) if !self.ignore_ascii_case => {
                let dict_page = wd.dict_page();
                let start = dict_page.sorted_partition_point_lt(prefix)?;
                let end = super::scan::with_query_scratch(
                    |s| &s.packed_needle,
                    |upper_buf| match next_prefix_upper_bound(prefix, upper_buf) {
                        Some(hi) => dict_page.sorted_partition_point_lt(hi),
                        None => Ok(wd.dict_count()),
                    },
                )?;
                if start >= end {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_range(start..end, active, out);
                })
            }
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.starts_with(prefix, hits))
            }
            PageKind::Constant(cp) => {
                let val = cp.value();
                let matched = val.len() >= prefix.len()
                    && bytes_eq(&val[..prefix.len()], prefix, self.ignore_ascii_case);
                self.fill_if(matched, out)
            }
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_starts_with(prefix, self.ignore_ascii_case, out)
            }
        }
    }

    pub(super) fn ends_with(self, suffix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if suffix.is_empty() {
            return self.all_active_valid(out);
        }
        if self.page.is_ascii() && !suffix.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.ends_with(suffix, hits))
            }
            PageKind::Constant(cp) => {
                let val = cp.value();
                let matched = val.len() >= suffix.len()
                    && bytes_eq(
                        &val[val.len() - suffix.len()..],
                        suffix,
                        self.ignore_ascii_case,
                    );
                self.fill_if(matched, out)
            }
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_ends_with(suffix, self.ignore_ascii_case, out)
            }
        }
    }
}

fn check_straddling_suffix_row(
    table: &SymbolTable,
    stream: &[u8],
    (cp, suffix, ignore_ascii_case): (&[u8], &[u8], bool),
    rlen: u32,
    toks: Range<usize>,
) -> bool {
    if (rlen as usize) >= cp.len().saturating_add(suffix.len()) {
        return if ignore_ascii_case {
            table.early_exit_ends_with::<true>(stream, toks, suffix)
        } else {
            table.early_exit_ends_with::<false>(stream, toks, suffix)
        };
    }
    let body_len = rlen as usize - cp.len();
    let cp_need = suffix.len() - body_len;
    let tail = &suffix[cp_need..];
    bytes_eq(
        &cp[cp.len() - cp_need..],
        &suffix[..cp_need],
        ignore_ascii_case,
    ) && (body_len == 0
        || if ignore_ascii_case {
            table.early_exit_eq::<true>(stream, toks, tail)
        } else {
            table.early_exit_eq::<false>(stream, toks, tail)
        })
}

fn cp_can_straddle_suffix(cp: &[u8], suffix: &[u8], ignore_ascii_case: bool) -> bool {
    if cp.is_empty() {
        return false;
    }
    (cp.len() >= suffix.len()
        && bytes_eq(&cp[cp.len() - suffix.len()..], suffix, ignore_ascii_case))
        || has_prefix_needle_overlap(cp, suffix, ignore_ascii_case)
}

impl FramedScan<'_> {
    fn filter_starts_with_direct_symbol(
        self,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        self.run_symbol_verdict_query::<false, true, false>(
            ((!ignore_ascii_case).then_some(body_prefix), None, true),
            out,
            |t, v| {
                let _ = t.build_prefix_verdicts(body_prefix, ignore_ascii_case, v);
            },
            |t, s, _, und, _, _, offs| {
                resolve_undecided_lanes(und, offs, |_, toks| {
                    if ignore_ascii_case {
                        t.early_exit_starts_with::<true>(s, toks, body_prefix)
                    } else {
                        t.early_exit_starts_with::<false>(s, toks, body_prefix)
                    }
                })
            },
        )
    }

    fn filter_starts_with_direct_residual(
        self,
        min_len: u32,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                self.filter_starts_with_direct_symbol(body_prefix, ignore_ascii_case, out)?;
            }
            ResidualLayout::Radix { .. } if ignore_ascii_case => {
                self.filter_starts_with_direct_radix::<true>(body_prefix, min_len, out)?;
            }
            ResidualLayout::Radix { .. } => {
                self.filter_starts_with_direct_radix::<false>(body_prefix, min_len, out)?;
            }
            ResidualLayout::RowLz { payload } => {
                self.filter_prefix_or_eq_direct_row_lz::<false>(
                    payload,
                    min_len,
                    body_prefix,
                    ignore_ascii_case,
                    out,
                )?;
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => return Ok(false),
        }
        Ok(true)
    }

    fn filter_starts_with(
        self,
        prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(prefix.len()) else {
            return Ok(());
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| c < len_range.min)
        {
            return Ok(());
        }
        let cp = self.fp.const_prefix();
        let body_prefix = if cp.is_empty() {
            prefix
        } else if prefix.len() <= cp.len() {
            if bytes_eq(&cp[..prefix.len()], prefix, ignore_ascii_case) {
                return self.filter_nonempty_active(out);
            }
            return Ok(());
        } else if bytes_eq(&prefix[..cp.len()], cp, ignore_ascii_case) {
            &prefix[cp.len()..]
        } else {
            return Ok(());
        };
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if delta16_supports_lcp_scan(self.fp.layout.residuals) {
                return self.dispatch_prefix_delta16(
                    plens,
                    len_range,
                    body_prefix,
                    ignore_ascii_case,
                    out,
                );
            }
        } else if self.filter_starts_with_direct_residual(
            len_range.min,
            body_prefix,
            ignore_ascii_case,
            out,
        )? {
            return Ok(());
        }
        self.filter_affix_fallback::<false>(prefix, ignore_ascii_case, len_range, out)
    }

    fn filter_ends_with_direct_symbol(
        self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        min_len: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        let build = |t: &SymbolTable, v: &mut Vec<Verdict>| {
            let _ = t.build_suffix_verdicts(suffix, ignore_ascii_case, v);
        };
        if !cp_can_straddle_suffix(cp, suffix, ignore_ascii_case) {
            return self.run_symbol_verdict_query::<true, false, false>(
                (None, None, true),
                out,
                build,
                |t, s, _, und, _, _, offs| {
                    resolve_undecided_lanes(und, offs, |_, toks| {
                        if ignore_ascii_case {
                            t.early_exit_ends_with::<true>(s, toks, suffix)
                        } else {
                            t.early_exit_ends_with::<false>(s, toks, suffix)
                        }
                    })
                },
            );
        }
        let len_range = LenRange::at_least_u32(min_len);
        let lens = self.fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| !len_range.matches(c)) {
            return Ok(());
        }
        let cp_ends_with = cp.len() >= suffix.len()
            && bytes_eq(&cp[cp.len() - suffix.len()..], suffix, ignore_ascii_case);
        self.run_symbol_verdict_query::<true, false, true>(
            (None, Some((lens, len_range)), !cp_ends_with),
            out,
            build,
            |t, s, _, und, zero, rlens, offs| {
                // `len_range` excludes empty rows (`min_len >= 1`), so any 0-token row is exact `cp`.
                let mut bits = if cp_ends_with { zero } else { 0 };
                bits |= resolve_undecided_lanes(und, offs, |lane, toks| {
                    check_straddling_suffix_row(
                        t,
                        s,
                        (cp, suffix, ignore_ascii_case),
                        rlens[lane],
                        toks,
                    )
                });
                bits
            },
        )
    }

    fn filter_ends_with(
        self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(suffix.len()) else {
            return Ok(());
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| c < len_range.min)
        {
            return Ok(());
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                return if ignore_ascii_case {
                    self.filter_ends_with_delta16_symbol::<true>(
                        (symbol_table, payload),
                        plens,
                        suffix,
                        len_range.min,
                        out,
                    )
                } else {
                    self.filter_ends_with_delta16_symbol::<false>(
                        (symbol_table, payload),
                        plens,
                        suffix,
                        len_range.min,
                        out,
                    )
                };
            }
        } else {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol { .. } => {
                    return self.filter_ends_with_direct_symbol(
                        suffix,
                        ignore_ascii_case,
                        len_range.min,
                        out,
                    );
                }
                ResidualLayout::Radix { .. } => {
                    return if ignore_ascii_case {
                        self.filter_ends_with_direct_radix::<true>(suffix, len_range.min, out)
                    } else {
                        self.filter_ends_with_direct_radix::<false>(suffix, len_range.min, out)
                    };
                }
                ResidualLayout::Empty
                | ResidualLayout::Raw { .. }
                | ResidualLayout::RowLz { .. } => {}
            }
        }
        self.filter_affix_fallback::<true>(suffix, ignore_ascii_case, len_range, out)
    }

    fn filter_affix_fallback<const IS_SUFFIX: bool>(
        self,
        affix: &[u8],
        ignore_ascii_case: bool,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let matches = |row: &[u8]| {
            let slice = if IS_SUFFIX {
                row.len().checked_sub(affix.len()).map(|s| &row[s..])
            } else {
                row.get(..affix.len())
            };
            slice.is_some_and(|s| {
                if ignore_ascii_case {
                    s.eq_ignore_ascii_case(affix)
                } else {
                    crate::util::bytes::fast_slice_eq(s, affix)
                }
            })
        };
        if !self.try_filter_direct_raw_nocp(len_range, out, matches)? {
            self.filter_rows(out, len_range, matches)?;
        }
        Ok(())
    }
}
