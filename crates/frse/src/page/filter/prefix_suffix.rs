use super::scan::{
    FramedScan, LenRange, PageScan, bytes_eq, has_prefix_needle_overlap, resolve_undecided_lanes,
    with_query_scratch,
};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::PageKind;
use crate::util::bytes::{fast_slice_eq, next_prefix_upper_bound, slices_eq_case};

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn starts_with(self, prefix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_byte_query(prefix, out)? {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) if !self.ignore_ascii_case => {
                let dict_page = wd.dict_page();
                let start = dict_page.sorted_partition_point_lt(prefix)?;
                let end = with_query_scratch(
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
                self.fill_if(
                    val.len() >= prefix.len()
                        && bytes_eq(&val[..prefix.len()], prefix, self.ignore_ascii_case),
                    out,
                )
            }
            PageKind::Framed(fp) if self.ignore_ascii_case => self
                .framed(fp)
                .filter_eq_or_starts_with::<true, true>(prefix, out),
            PageKind::Framed(fp) => self
                .framed(fp)
                .filter_eq_or_starts_with::<true, false>(prefix, out),
        }
    }

    pub(super) fn ends_with(self, suffix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_byte_query(suffix, out)? {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.ends_with(suffix, hits))
            }
            PageKind::Constant(cp) => {
                let val = cp.value();
                self.fill_if(
                    val.len() >= suffix.len()
                        && bytes_eq(
                            &val[val.len() - suffix.len()..],
                            suffix,
                            self.ignore_ascii_case,
                        ),
                    out,
                )
            }
            PageKind::Framed(fp) if self.ignore_ascii_case => {
                self.framed(fp).filter_ends_with::<true>(suffix, out)
            }
            PageKind::Framed(fp) => self.framed(fp).filter_ends_with::<false>(suffix, out),
        }
    }
}

fn cp_can_straddle_suffix(cp: &[u8], suffix: &[u8], ignore_ascii_case: bool) -> bool {
    !cp.is_empty()
        && ((cp.len() >= suffix.len()
            && bytes_eq(&cp[cp.len() - suffix.len()..], suffix, ignore_ascii_case))
            || has_prefix_needle_overlap(cp, suffix, ignore_ascii_case))
}

impl FramedScan<'_> {
    pub(super) fn filter_eq_or_prefix_direct_residual<
        const IS_PREFIX: bool,
        const IGNORE_ASCII_CASE: bool,
    >(
        self,
        len_bound: u32,
        body_target: &[u8],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                let len_filter = if IS_PREFIX {
                    None
                } else {
                    Some((self.fp.row_lens()?, LenRange::exact(len_bound)))
                };
                self.run_symbol_verdict_query::<false, IS_PREFIX, false>(
                    (
                        (!IGNORE_ASCII_CASE).then_some(body_target),
                        len_filter,
                        true,
                    ),
                    out,
                    |t, v| {
                        let _ = if IS_PREFIX {
                            t.build_prefix_verdicts(body_target, IGNORE_ASCII_CASE, v)
                        } else {
                            t.build_eq_verdicts(body_target, IGNORE_ASCII_CASE, v)
                        };
                    },
                    |t, s, _, und, _, _, offs| {
                        resolve_undecided_lanes(und, offs, |_, toks| {
                            if IS_PREFIX {
                                t.early_exit_cmp_lcp::<IGNORE_ASCII_CASE, true>(
                                    s,
                                    toks,
                                    body_target,
                                )
                                .1 == body_target.len()
                            } else {
                                t.early_exit_eq::<IGNORE_ASCII_CASE>(s, toks, body_target)
                            }
                        })
                    },
                )?;
            }
            ResidualLayout::Radix { .. } if IS_PREFIX => {
                self.filter_affix_direct_radix::<false, IGNORE_ASCII_CASE>(
                    body_target,
                    len_bound,
                    out,
                )?;
            }
            ResidualLayout::Radix { .. } => {
                self.filter_eq_direct_radix::<IGNORE_ASCII_CASE>(len_bound, body_target, out)?;
            }
            ResidualLayout::RowLz { payload } => {
                self.filter_prefix_or_eq_direct_row_lz::<IS_PREFIX, IGNORE_ASCII_CASE>(
                    payload,
                    len_bound,
                    body_target,
                    out,
                )?;
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn filter_eq_or_starts_with<const IS_PREFIX: bool, const IGNORE_ASCII_CASE: bool>(
        self,
        target: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        if !IS_PREFIX && target.is_empty() {
            if !cp.is_empty() && !self.fp.layout.header.const_prefix_allows_empty() {
                return Ok(());
            }
            return self.filter_by_len_range::<false>(LenRange::exact(0), out);
        }
        let Ok(target_len) = u32::try_from(target.len()) else {
            return Ok(());
        };
        let len_range = if IS_PREFIX {
            LenRange::at_least_u32(target_len)
        } else {
            LenRange::exact(target_len)
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| !len_range.matches(c))
        {
            return Ok(());
        }
        let body_target = if cp.is_empty() {
            target
        } else if target.len() <= cp.len() {
            if IS_PREFIX {
                if bytes_eq(&cp[..target.len()], target, IGNORE_ASCII_CASE) {
                    return self.filter_nonempty_active(out);
                }
            } else if target.len() == cp.len() && bytes_eq(target, cp, IGNORE_ASCII_CASE) {
                return self.filter_by_len_range::<false>(LenRange::exact(target_len), out);
            }
            return Ok(());
        } else if bytes_eq(&target[..cp.len()], cp, IGNORE_ASCII_CASE) {
            &target[cp.len()..]
        } else {
            return Ok(());
        };
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if self.dispatch_prefix_delta16::<IGNORE_ASCII_CASE>(
                plens,
                len_range,
                body_target,
                out,
            )? {
                return Ok(());
            }
        } else if self.filter_eq_or_prefix_direct_residual::<IS_PREFIX, IGNORE_ASCII_CASE>(
            target_len,
            body_target,
            out,
        )? {
            return Ok(());
        }
        self.filter_affix_fallback::<false, IGNORE_ASCII_CASE>(target, len_range, out)
    }

    fn filter_ends_with<const IGNORE_ASCII_CASE: bool>(
        self,
        suffix: &[u8],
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
            if matches!(self.fp.layout.residuals, ResidualLayout::Symbol { .. }) {
                return self.filter_ends_with_delta16_symbol::<IGNORE_ASCII_CASE>(
                    plens,
                    suffix,
                    len_range.min,
                    out,
                );
            }
        } else if !cp_can_straddle_suffix(self.fp.const_prefix(), suffix, IGNORE_ASCII_CASE) {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol { .. } => {
                    return self.run_symbol_verdict_query::<true, false, false>(
                        (None, None, true),
                        out,
                        |t, v| {
                            let _ = t.build_suffix_verdicts(suffix, IGNORE_ASCII_CASE, v);
                        },
                        |t, s, _, und, _, _, offs| {
                            resolve_undecided_lanes(und, offs, |_, toks| {
                                t.early_exit_ends_with_status::<IGNORE_ASCII_CASE>(s, toks, suffix)
                                    == crate::codecs::symbol::SuffixMatch::Match
                            })
                        },
                    );
                }
                ResidualLayout::Radix { .. } => {
                    let Some(min_rlen) = self.fp.cp_len().checked_add(len_range.min) else {
                        return Ok(());
                    };
                    return self.filter_affix_direct_radix::<true, IGNORE_ASCII_CASE>(
                        suffix, min_rlen, out,
                    );
                }
                ResidualLayout::Empty
                | ResidualLayout::Raw { .. }
                | ResidualLayout::RowLz { .. } => {}
            }
        }
        self.filter_affix_fallback::<true, IGNORE_ASCII_CASE>(suffix, len_range, out)
    }

    fn filter_affix_fallback<const IS_SUFFIX: bool, const IGNORE_ASCII_CASE: bool>(
        self,
        affix: &[u8],
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if affix.len() == 1 {
            let b = affix[0];
            return self.filter_rows(out, len_range, |row| {
                let actual = if IS_SUFFIX { row.last() } else { row.first() };
                actual.is_some_and(|&a| {
                    if IGNORE_ASCII_CASE {
                        a.eq_ignore_ascii_case(&b)
                    } else {
                        a == b
                    }
                })
            });
        }
        self.filter_rows(out, len_range, |row| {
            let slice = if IS_SUFFIX {
                row.len().checked_sub(affix.len()).map(|s| &row[s..])
            } else {
                row.get(..affix.len())
            };
            slice.is_some_and(|s| {
                if IGNORE_ASCII_CASE {
                    slices_eq_case::<true>(s, affix)
                } else {
                    fast_slice_eq(s, affix)
                }
            })
        })
    }
}
