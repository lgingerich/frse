use std::ops::Range;

use super::delta16::delta16_supports_lcp_scan;
use super::scan::{
    FramedScan, LenRange, PageScan, bytes_eq, has_prefix_needle_overlap, read_sym_tok,
    should_build_symbol_verdicts, unpack_group_and_filter_len, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{PageKind, SymbolPayloadView};
use crate::util::bytes::next_prefix_upper_bound;
use crate::util::indexed_packed::IndexedPackedU32;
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
/// full-active groups in a straight `0..64` loop (`USE_CLASSIFY = false` evaluates
/// `check_undecided` directly on sparse windows).
#[inline(always)]
fn scan_symbol_token_verdicts<
    const IS_U8: bool,
    const PROBE_LAST: bool,
    const USE_CLASSIFY: bool,
>(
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
                if USE_CLASSIFY {
                    let idx = if PROBE_LAST { e - 1 } else { s };
                    let (acc, und) =
                        classify(read_sym_tok::<IS_U8>(stream, idx)).accept_undecided_bits();
                    bits |= acc << lane;
                    undecided |= und << lane;
                } else if check_undecided(table, stream, s..e) {
                    bits |= 1u64 << lane;
                }
            }
        };
        if USE_CLASSIFY && active == u64::MAX {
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
        while USE_CLASSIFY && undecided != 0 {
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

#[inline]
fn dispatch_symbol_token_verdicts<const PROBE_LAST: bool>(
    scan: FramedScan<'_>,
    views: (&SymbolTable, SymbolPayloadView<'_>),
    out: &mut [u64],
    classify: impl FnMut(usize) -> Verdict,
    check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
) {
    match views.0.width() {
        SymbolWidth::U8 => scan_symbol_token_verdicts::<true, PROBE_LAST, true>(
            scan,
            views,
            out,
            classify,
            check_undecided,
        ),
        SymbolWidth::U12 => scan_symbol_token_verdicts::<false, PROBE_LAST, true>(
            scan,
            views,
            out,
            classify,
            check_undecided,
        ),
    }
}

#[inline(never)]
fn scan_straddling_ends_with_width<const IS_U8: bool, const USE_VERDICTS: bool>(
    scan: FramedScan<'_>,
    (lens, sym_view, table, vbuf): (
        IndexedPackedU32<'_>,
        SymbolPayloadView<'_>,
        &SymbolTable,
        &[Verdict],
    ),
    len_range: LenRange,
    out: &mut [u64],
    mut precheck: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> Option<bool>,
    mut check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let mut cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
        if cand == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let (mut bits, mut undecided) = (0u64, 0u64);
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            match precheck(table, sym_view.stream, rlen_buf[lane], toks.clone()) {
                Some(decided) => bits |= u64::from(decided) << lane,
                None if USE_VERDICTS => {
                    // Hot inner loop: debug-only guard since `precheck` decides all 0-token rows.
                    debug_assert!(
                        !toks.is_empty(),
                        "precheck must decide all 0-token rows before last-token probe"
                    );
                    let (acc, und) = vbuf[read_sym_tok::<IS_U8>(sym_view.stream, toks.end - 1)]
                        .accept_undecided_bits();
                    bits |= acc << lane;
                    undecided |= und << lane;
                }
                None => bits |= u64::from(check_undecided(table, sym_view.stream, toks)) << lane,
            }
        }
        while USE_VERDICTS && undecided != 0 {
            let lane = undecided.trailing_zeros() as usize;
            undecided &= undecided - 1;
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            if check_undecided(table, sym_view.stream, toks) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

fn check_straddling_suffix_row(
    table: &SymbolTable,
    stream: &[u8],
    (cp, suffix, ignore_ascii_case): (&[u8], &[u8], bool),
    rlen: u32,
    toks: Range<usize>,
) -> Option<bool> {
    if (rlen as usize) >= cp.len().saturating_add(suffix.len()) {
        return None;
    }
    let body_len = rlen as usize - cp.len();
    let cp_need = suffix.len() - body_len;
    let tail = &suffix[cp_need..];
    Some(
        bytes_eq(
            &cp[cp.len() - cp_need..],
            &suffix[..cp_need],
            ignore_ascii_case,
        ) && (body_len == 0
            || if ignore_ascii_case {
                table.early_exit_eq::<true>(stream, toks, tail)
            } else {
                table.early_exit_eq::<false>(stream, toks, tail)
            }),
    )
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
        lex_prefix: Option<&[u8]>,
        build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
        check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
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
            if let Some(body_prefix) = lex_prefix {
                if table.has_present_bytes() && !table.present_bytes().covers(body_prefix, false) {
                    return;
                }
                match table.build_lex_tok0_plan::<true>(body_prefix) {
                    crate::codecs::symbol::LexPlan::Empty => return,
                    crate::codecs::symbol::LexPlan::Ready(plan) => {
                        dispatch_symbol_token_verdicts::<false>(
                            self,
                            (table, sym_view),
                            out,
                            |tok| plan.classify_tok0(crate::util::narrow(tok)),
                            check_undecided,
                        );
                        return;
                    }
                    crate::codecs::symbol::LexPlan::Overflowed => {}
                }
            }
            if !should_build_symbol_verdicts(max_active, table.symbol_count()) {
                scan_symbol_token_verdicts::<true, PROBE_LAST, false>(
                    self,
                    (table, sym_view),
                    out,
                    |_| Verdict::Undecided,
                    check_undecided,
                );
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    build_verdicts(table, vbuf);
                    if vbuf.iter().all(|&v| v == Verdict::Reject) {
                        return;
                    }
                    dispatch_symbol_token_verdicts::<PROBE_LAST>(
                        self,
                        (table, sym_view),
                        out,
                        |tok| vbuf[tok],
                        check_undecided,
                    );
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
        self.scan_direct_symbol_affix::<false>(
            out,
            (!ignore_ascii_case).then_some(body_prefix),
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
        let check_ends_with = |t: &SymbolTable, s: &[u8], toks: Range<usize>| {
            if ignore_ascii_case {
                t.early_exit_ends_with::<true>(s, toks, suffix)
            } else {
                t.early_exit_ends_with::<false>(s, toks, suffix)
            }
        };
        if !cp_can_straddle_suffix(cp, suffix, ignore_ascii_case) {
            return self.scan_direct_symbol_affix::<true>(
                out,
                None,
                |t, v| {
                    let _ = t.build_suffix_verdicts(suffix, ignore_ascii_case, v);
                },
                check_ends_with,
            );
        }
        self.filter_ends_with_direct_symbol_straddling(
            (cp, suffix, ignore_ascii_case, min_len),
            check_ends_with,
            out,
        )
    }

    fn filter_ends_with_direct_symbol_straddling(
        self,
        (cp, suffix, ignore_ascii_case, min_len): (&[u8], &[u8], bool, u32),
        check_ends_with: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_ends_with_direct_symbol requires ResidualLayout::Symbol");
        };
        let len_range = LenRange::at_least_u32(min_len);
        let lens = self.fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| !len_range.matches(c)) {
            return Ok(());
        }
        let sym_view = self.fp.symbol_view(payload)?;
        let precheck = |t: &SymbolTable, s: &[u8], rlen: u32, toks: Range<usize>| {
            check_straddling_suffix_row(t, s, (cp, suffix, ignore_ascii_case), rlen, toks)
        };
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            let run = |vbuf: &[Verdict], use_verdicts: bool| match (use_verdicts, table.width()) {
                (false, _) => scan_straddling_ends_with_width::<true, false>(
                    self,
                    (lens, sym_view, table, &[]),
                    len_range,
                    out,
                    precheck,
                    check_ends_with,
                ),
                (true, SymbolWidth::U8) => scan_straddling_ends_with_width::<true, true>(
                    self,
                    (lens, sym_view, table, vbuf),
                    len_range,
                    out,
                    precheck,
                    check_ends_with,
                ),
                (true, SymbolWidth::U12) => scan_straddling_ends_with_width::<false, true>(
                    self,
                    (lens, sym_view, table, vbuf),
                    len_range,
                    out,
                    precheck,
                    check_ends_with,
                ),
            };
            if !should_build_symbol_verdicts(max_active, table.symbol_count()) {
                run(&[], false);
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    let _ = table.build_suffix_verdicts(suffix, ignore_ascii_case, vbuf);
                    run(vbuf, true);
                },
            );
        });
        Ok(())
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
