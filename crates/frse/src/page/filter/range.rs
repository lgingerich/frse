use std::ops::Bound;

use super::scan::{
    FramedScan, LenRange, PageScan, cmp_matches_bounds, eval_lanes, matches_bounds,
    resolve_undecided_lanes,
};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::PageKind;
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
            Self::EmptyOnly | Self::ExactCpOnly => {
                let want_empty = matches!(self, Self::EmptyOnly);
                let _ = lens.unpack_group(g, rlen_buf);
                eval_lanes(zero_mask, |lane| (rlen_buf[lane] == 0) == want_empty)
            }
        }
    }
}

impl FramedScan<'_> {
    fn filter_between_direct_symbol(
        self,
        (lower, upper): (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let zero_action = ZeroTokAction::new(
            self.fp.cp_len(),
            self.fp.layout.header.const_prefix_allows_empty(),
            empty_matches,
            exact_cp_matches,
        );
        let lens = self.fp.row_lens()?;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        self.run_symbol_verdict_query::<false, false, true>(
            (
                None,
                None,
                matches!(zero_action, ZeroTokAction::AlwaysReject),
            ),
            out,
            |table, vbuf| {
                let _ = table.build_range_verdicts(lower, upper, vbuf);
            },
            |table, stream, g, und, zero, _, offs| {
                zero_action.resolve_zero_mask(lens, g, zero, &mut rlen_buf)
                    | resolve_undecided_lanes(und, offs, |_, toks| {
                        cmp_matches_bounds(lower, upper, |bound| {
                            table
                                .early_exit_cmp_lcp::<false, false>(stream, toks.clone(), bound)
                                .0
                        })
                    })
            },
        )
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
                    return self.filter_by_len_range::<false>(LenRange::exact(0), out);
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
