use std::ops::Range;

use super::delta16::delta16_supports_lcp_scan;
use super::scan::{
    FramedScan, LenRange, PageScan, bytes_eq, has_prefix_needle_overlap, read_sym_tok,
    should_build_symbol_verdicts, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{PageKind, SymbolPayloadView};
use crate::util::bytes::next_prefix_upper_bound;
use crate::util::wire::PACKED_GROUP_SIZE;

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

/// Branchless first/last-token verdict scan for `Direct + Symbol` `starts_with` and non-straddling
/// `ends_with`: hoists `SymbolWidth::U8` vs `U12`, avoids `ROW_LENS` unpacking, and evaluates
/// full-active groups in a straight `0..64` loop.
#[inline(always)]
fn scan_symbol_token_verdicts<const IS_U8: bool, const PROBE_LAST: bool>(
    scan: FramedScan<'_>,
    (table, sym_view): (&SymbolTable, SymbolPayloadView<'_>),
    out: &mut [u64],
    mut classify: impl FnMut(usize) -> Verdict,
    mut check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
) {
    let stream = sym_view.stream;
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let (mut bits, mut undecided) = (0u64, 0u64);
        let mut eval_lane = |lane: usize| {
            let s = tok_offsets[lane];
            let e = tok_offsets[lane + 1];
            if s < e {
                let idx = if PROBE_LAST { e - 1 } else { s };
                let (acc, und) =
                    classify(read_sym_tok::<IS_U8>(stream, idx)).accept_undecided_bits();
                bits |= acc << lane;
                undecided |= und << lane;
            }
        };
        if active == u64::MAX {
            for lane in 0..PACKED_GROUP_SIZE {
                eval_lane(lane);
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                eval_lane(lane);
            }
        }
        while undecided != 0 {
            let lane = undecided.trailing_zeros() as usize;
            undecided &= undecided - 1;
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            if check_undecided(table, stream, toks) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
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
    fn scan_direct_symbol_affix<const PROBE_LAST: bool>(
        self,
        out: &mut [u64],
        build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
        mut check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("scan_direct_symbol_affix requires ResidualLayout::Symbol");
        };
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            if !should_build_symbol_verdicts(max_active, table.symbol_count()) {
                let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                for (g, out_word) in self.groups(out) {
                    let mut active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                    let mut bits = 0u64;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let s = tok_offsets[lane];
                        let e = tok_offsets[lane + 1];
                        if s < e && check_undecided(table, sym_view.stream, s..e) {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits;
                }
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    build_verdicts(table, vbuf);
                    if vbuf.iter().all(|&v| v == Verdict::Reject) {
                        return;
                    }
                    match table.width() {
                        SymbolWidth::U8 => scan_symbol_token_verdicts::<true, PROBE_LAST>(
                            self,
                            (table, sym_view),
                            out,
                            |tok| vbuf[tok],
                            check_undecided,
                        ),
                        SymbolWidth::U12 => scan_symbol_token_verdicts::<false, PROBE_LAST>(
                            self,
                            (table, sym_view),
                            out,
                            |tok| vbuf[tok],
                            check_undecided,
                        ),
                    }
                },
            );
        });
        Ok(())
    }

    fn filter_starts_with_direct_symbol(
        self,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if !ignore_ascii_case {
            let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            else {
                unreachable!("filter_starts_with_direct_symbol requires ResidualLayout::Symbol");
            };
            let sym_view = self.fp.symbol_view(payload)?;
            let mut handled = false;
            self.fp.with_symbol_table(symbol_table, |table| {
                if table.has_present_bytes() && !table.present_bytes().covers(body_prefix, false) {
                    handled = true;
                    return;
                }
                let plan = match table.build_lex_tok0_plan::<true>(body_prefix) {
                    crate::codecs::symbol::LexPlan::Empty => {
                        handled = true;
                        return;
                    }
                    crate::codecs::symbol::LexPlan::Overflowed => return,
                    crate::codecs::symbol::LexPlan::Ready(plan) => plan,
                };
                let check = |t: &SymbolTable, s: &[u8], toks: Range<usize>| {
                    t.early_exit_starts_with::<false>(s, toks, body_prefix)
                };
                let classify = |tok: usize| plan.classify_tok0(crate::util::narrow(tok));
                match table.width() {
                    SymbolWidth::U8 => scan_symbol_token_verdicts::<true, false>(
                        self,
                        (table, sym_view),
                        out,
                        classify,
                        check,
                    ),
                    SymbolWidth::U12 => scan_symbol_token_verdicts::<false, false>(
                        self,
                        (table, sym_view),
                        out,
                        classify,
                        check,
                    ),
                }
                handled = true;
            });
            if handled {
                return Ok(());
            }
        }
        self.scan_direct_symbol_affix::<false>(
            out,
            |t, v| {
                let _ = t.build_prefix_verdicts(body_prefix, ignore_ascii_case, v);
            },
            |t, s, toks| {
                if ignore_ascii_case {
                    t.early_exit_starts_with::<true>(s, toks, body_prefix)
                } else {
                    t.early_exit_starts_with::<false>(s, toks, body_prefix)
                }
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
        if !cp_can_straddle_suffix(cp, suffix, ignore_ascii_case) {
            return self.scan_direct_symbol_affix::<true>(
                out,
                |t, v| {
                    let _ = t.build_suffix_verdicts(suffix, ignore_ascii_case, v);
                },
                |t, s, toks| {
                    if ignore_ascii_case {
                        t.early_exit_ends_with::<true>(s, toks, suffix)
                    } else {
                        t.early_exit_ends_with::<false>(s, toks, suffix)
                    }
                },
            );
        }
        let cp_plus_suf = cp.len().saturating_add(suffix.len());
        self.scan_direct_symbol_last_verdicts(
            out,
            LenRange {
                min: min_len,
                max_incl: u32::MAX,
            },
            |t, v| {
                let _ = t.build_suffix_verdicts(suffix, ignore_ascii_case, v);
            },
            |table, stream, rlen, toks| {
                if (rlen as usize) < cp_plus_suf {
                    let body_len = rlen as usize - cp.len();
                    let cp_need = suffix.len() - body_len;
                    let matched = bytes_eq(
                        &cp[cp.len() - cp_need..],
                        &suffix[..cp_need],
                        ignore_ascii_case,
                    ) && (body_len == 0
                        || if ignore_ascii_case {
                            table.early_exit_eq::<true>(stream, toks, &suffix[cp_need..])
                        } else {
                            table.early_exit_eq::<false>(stream, toks, &suffix[cp_need..])
                        });
                    return Some(matched);
                }
                None
            },
            |t, s, _, toks| {
                if ignore_ascii_case {
                    t.early_exit_ends_with::<true>(s, toks, suffix)
                } else {
                    t.early_exit_ends_with::<false>(s, toks, suffix)
                }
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
