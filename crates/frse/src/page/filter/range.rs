use std::ops::{Bound, Range};

use super::scan::{
    FramedScan, LenRange, PageScan, cmp_matches_bounds, dispatch_symbol_verdicts, matches_bounds,
    resolve_undecided_lanes, should_build_symbol_verdicts, with_query_scratch,
};
use crate::codecs::symbol::SymbolTable;
use crate::codecs::{BetweenVerdict, Verdict};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{PageKind, SymbolPayloadView};
use crate::util::bytes::{is_empty_range, strip_prefix_from_bounds};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Range comparisons (`lt`, `le`, `gt`, `ge`, `between`)
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn between(
        self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if !self.prepare_output(out) || is_empty_range(lower, upper) {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let dict_page = wd.dict_page();
                let start = match lower {
                    Bound::Unbounded => 0,
                    Bound::Included(lo) => dict_page.sorted_partition_point_lt(lo)?,
                    Bound::Excluded(lo) => dict_page.sorted_partition_point_le(lo)?,
                };
                let end = match upper {
                    Bound::Unbounded => wd.dict_count(),
                    Bound::Included(hi) => dict_page.sorted_partition_point_le(hi)?,
                    Bound::Excluded(hi) => dict_page.sorted_partition_point_lt(hi)?,
                };
                if start >= end {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_range(start..end, active, out);
                })
            }
            PageKind::Constant(c) => self.fill_if(matches_bounds(c.value(), lower, upper), out),
            PageKind::Framed(fp) => self.framed(fp).filter_between(lower, upper, out),
        }
    }
}

#[inline(always)]
fn resolve_zero_token_lanes(
    lens: IndexedPackedU32<'_>,
    g: usize,
    mut zero_mask: u64,
    (empty_matches, exact_cp_matches): (bool, bool),
    rlen_buf: &mut [u32; PACKED_GROUP_SIZE],
) -> u64 {
    let _ = lens.unpack_group(g, rlen_buf);
    let mut bits = 0u64;
    while zero_mask != 0 {
        let lane = zero_mask.trailing_zeros() as usize;
        zero_mask &= zero_mask - 1;
        if if rlen_buf[lane] == 0 {
            empty_matches
        } else {
            exact_cp_matches
        } {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[derive(Clone, Copy)]
enum ZeroTokAction {
    AlwaysReject,
    AlwaysAccept,
    EmptyOnly,
    ExactCpOnly,
}

impl ZeroTokAction {
    #[inline]
    fn new(cp_len: u32, allows_empty: bool, empty_matches: bool, exact_cp_matches: bool) -> Self {
        if cp_len > 0 && allows_empty && empty_matches != exact_cp_matches {
            if empty_matches {
                Self::EmptyOnly
            } else {
                Self::ExactCpOnly
            }
        } else if (cp_len == 0 && empty_matches) || (cp_len > 0 && exact_cp_matches) {
            Self::AlwaysAccept
        } else {
            Self::AlwaysReject
        }
    }

    #[inline]
    fn resolve_zero_mask(
        self,
        lens: IndexedPackedU32<'_>,
        g: usize,
        zero_mask: u64,
        rlen_buf: &mut [u32; PACKED_GROUP_SIZE],
    ) -> u64 {
        if zero_mask == 0 {
            return 0;
        }
        match self {
            Self::AlwaysReject => 0,
            Self::AlwaysAccept => zero_mask,
            Self::EmptyOnly => {
                resolve_zero_token_lanes(lens, g, zero_mask, (true, false), rlen_buf)
            }
            Self::ExactCpOnly => {
                resolve_zero_token_lanes(lens, g, zero_mask, (false, true), rlen_buf)
            }
        }
    }
}

impl FramedScan<'_> {
    fn run_symbol_between_verdicts(
        self,
        (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
        (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
        zero_action: ZeroTokAction,
        out: &mut [u64],
    ) {
        let all_reject_skip = matches!(zero_action, ZeroTokAction::AlwaysReject);
        let two_sided = match (body_lower, body_upper) {
            (Bound::Included(lo), Bound::Included(hi)) => Some(((lo, true), (hi, true))),
            (Bound::Included(lo), Bound::Excluded(hi)) => Some(((lo, true), (hi, false))),
            (Bound::Excluded(lo), Bound::Included(hi)) => Some(((lo, false), (hi, true))),
            (Bound::Excluded(lo), Bound::Excluded(hi)) => Some(((lo, false), (hi, false))),
            _ => None,
        };
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let stream = sym_view.stream;
        if let Some((lo_spec, hi_spec)) = two_sided {
            with_query_scratch(
                |s| &s.between_verdicts,
                |vbuf| {
                    let verdicts = table.build_between_verdicts(lo_spec, hi_spec, vbuf);
                    if all_reject_skip && verdicts.iter().all(|&b| b == BetweenVerdict::Reject) {
                        return;
                    }
                    dispatch_symbol_verdicts::<false, true>(
                        self,
                        (table, sym_view),
                        (None, true),
                        out,
                        |tok| verdicts[tok].accept_undecided_bits(),
                        |g, und, zero, _, offs| {
                            zero_action.resolve_zero_mask(lens, g, zero, &mut rlen_buf)
                                | resolve_undecided_lanes(und, offs, |_, toks| {
                                    let (lo, hi) = match verdicts
                                        [table.token_at(stream, toks.start)]
                                    {
                                        BetweenVerdict::CheckLower => {
                                            (body_lower, Bound::Unbounded)
                                        }
                                        BetweenVerdict::CheckUpper => {
                                            (Bound::Unbounded, body_upper)
                                        }
                                        BetweenVerdict::CheckBoth => (body_lower, body_upper),
                                        _ => unreachable!("only undecided verdicts enter verify"),
                                    };
                                    symbol_matches_bounds(table, stream, toks, lo, hi)
                                })
                        },
                    );
                },
            );
            return;
        }
        with_query_scratch(
            |s| &s.verdicts,
            |vbuf| {
                let verdicts = build_single_bound_verdicts(table, body_lower, body_upper, vbuf);
                if all_reject_skip && verdicts.iter().all(|&v| v == Verdict::Reject) {
                    return;
                }
                dispatch_symbol_verdicts::<false, true>(
                    self,
                    (table, sym_view),
                    (None, true),
                    out,
                    |tok| verdicts[tok].accept_undecided_bits(),
                    |g, und, zero, _, offs| {
                        zero_action.resolve_zero_mask(lens, g, zero, &mut rlen_buf)
                            | resolve_undecided_lanes(und, offs, |_, toks| {
                                symbol_matches_bounds(table, stream, toks, body_lower, body_upper)
                            })
                    },
                );
            },
        );
    }

    fn filter_between_direct_symbol(
        self,
        bounds: (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_between_direct_symbol requires ResidualLayout::Symbol");
        };
        let zero_action = ZeroTokAction::new(
            self.fp.cp_len(),
            self.fp.layout.header.const_prefix_allows_empty(),
            empty_matches,
            exact_cp_matches,
        );
        let (lens, sym_view) = (self.fp.row_lens()?, self.fp.symbol_view(payload)?);
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            if !should_build_symbol_verdicts(max_active, table.symbol_count()) {
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                dispatch_symbol_verdicts::<false, true>(
                    self,
                    (table, sym_view),
                    (None, false),
                    out,
                    |_| (0, 0),
                    |g, und, zero, _, offs| {
                        zero_action.resolve_zero_mask(lens, g, zero, &mut rlen_buf)
                            | resolve_undecided_lanes(und, offs, |_, toks| {
                                symbol_matches_bounds(
                                    table,
                                    sym_view.stream,
                                    toks,
                                    bounds.0,
                                    bounds.1,
                                )
                            })
                    },
                );
            } else {
                self.run_symbol_between_verdicts((table, sym_view, lens), bounds, zero_action, out);
            }
        });
        Ok(())
    }

    fn filter_between(
        self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        let empty_matches = matches_bounds(b"", lower, upper);
        let (body_lower, body_upper) = if cp.is_empty() {
            (lower, upper)
        } else {
            let allows_empty = self.fp.layout.header.const_prefix_allows_empty();
            let Some(bounds) = strip_prefix_from_bounds(cp, lower, upper) else {
                if empty_matches && allows_empty {
                    return self.filter_by_len_range(LenRange::exact(0), out);
                }
                return Ok(());
            };
            if matches!(bounds, (Bound::Unbounded, Bound::Unbounded)) {
                if empty_matches || !allows_empty {
                    self.fill_all_active(out);
                    return Ok(());
                }
                return self.filter_nonempty_active(out);
            }
            bounds
        };

        let exact_cp_matches = !cp.is_empty() && matches_bounds(cp, lower, upper);
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                return self.filter_between_delta16_symbol(
                    (symbol_table, payload),
                    plens,
                    (body_lower, body_upper),
                    (empty_matches, exact_cp_matches),
                    out,
                );
            }
        } else {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol { .. } => {
                    return self.filter_between_direct_symbol(
                        (body_lower, body_upper),
                        (empty_matches, exact_cp_matches),
                        out,
                    );
                }
                ResidualLayout::Radix { .. } => {
                    return self.filter_between_direct_radix(
                        (body_lower, body_upper),
                        (empty_matches, exact_cp_matches),
                        out,
                    );
                }
                ResidualLayout::RowLz { payload } => {
                    return self.filter_between_direct_row_lz(
                        payload,
                        (body_lower, body_upper),
                        (empty_matches, exact_cp_matches),
                        out,
                    );
                }
                ResidualLayout::Empty | ResidualLayout::Raw { .. } => {}
            }
        }
        self.filter_rows(out, LenRange::ANY, |row| matches_bounds(row, lower, upper))
    }
}

#[inline]
fn symbol_matches_bounds(
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    cmp_matches_bounds(lower, upper, |bound| {
        table.early_exit_compare(stream, toks.clone(), bound)
    })
}

fn build_single_bound_verdicts<'v>(
    table: &SymbolTable,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    vbuf: &'v mut Vec<Verdict>,
) -> &'v [Verdict] {
    match (lower, upper) {
        (Bound::Unbounded, Bound::Unbounded) => {
            vbuf.clear();
            vbuf.resize(table.table_capacity(), Verdict::Accept);
            vbuf
        }
        (Bound::Unbounded, Bound::Excluded(hi)) => {
            table.build_bound_verdicts(hi, true, false, vbuf)
        }
        (Bound::Unbounded, Bound::Included(hi)) => table.build_bound_verdicts(hi, true, true, vbuf),
        (Bound::Excluded(lo), Bound::Unbounded) => {
            table.build_bound_verdicts(lo, false, false, vbuf)
        }
        (Bound::Included(lo), Bound::Unbounded) => {
            table.build_bound_verdicts(lo, false, true, vbuf)
        }
        _ => unreachable!("two-sided bounds use build_between_verdicts"),
    }
}
