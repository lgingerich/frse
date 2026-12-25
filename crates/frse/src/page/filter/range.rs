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

#[inline]
fn pad_zero_be(bytes: &[u8]) -> u64 {
    if let Some(&chunk) = bytes.first_chunk::<8>() {
        u64::from_be_bytes(chunk)
    } else {
        let mut buf = [0u8; 8];
        buf[..bytes.len()].copy_from_slice(bytes);
        u64::from_be_bytes(buf)
    }
}

#[cold]
#[inline(never)]
fn matches_bounds_cold(row: &[u8], lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    matches_bounds(row, lower, upper)
}

/// Precomputed 64-bit big-endian head intervals for branch-light lexicographic range checks on
/// rows of length `>= 8` (boundary ties and short rows take the `#[cold]` exact fallback).
#[derive(Clone, Copy)]
struct FastRangeHead<'a> {
    possible_lo: u64,
    possible_hi: u64,
    accept_lo: u64,
    accept_hi: u64,
    lower: Bound<&'a [u8]>,
    upper: Bound<&'a [u8]>,
}

impl<'a> FastRangeHead<'a> {
    #[inline]
    fn new(lower: Bound<&'a [u8]>, upper: Bound<&'a [u8]>) -> Self {
        let (lo_p, lo_a) = match lower {
            Bound::Unbounded => (0, Some(0)),
            Bound::Included(b) => {
                let h = pad_zero_be(b);
                (
                    h,
                    if b.len() <= 8 {
                        Some(h)
                    } else {
                        h.checked_add(1)
                    },
                )
            }
            Bound::Excluded(b) => {
                let h = pad_zero_be(b);
                (
                    h,
                    if b.len() < 8 {
                        Some(h)
                    } else {
                        h.checked_add(1)
                    },
                )
            }
        };
        let (hi_p, hi_a) = match upper {
            Bound::Unbounded => (Some(u64::MAX), Some(u64::MAX)),
            Bound::Included(b) => {
                let h = pad_zero_be(b);
                if b.len() < 8 {
                    let prev = h.checked_sub(1);
                    (prev, prev)
                } else {
                    (Some(h), h.checked_sub(1))
                }
            }
            Bound::Excluded(b) => {
                let h = pad_zero_be(b);
                if b.len() <= 8 {
                    let prev = h.checked_sub(1);
                    (prev, prev)
                } else {
                    (Some(h), h.checked_sub(1))
                }
            }
        };
        let (possible_lo, possible_hi) = hi_p
            .filter(|&hi| lo_p <= hi)
            .map_or((1, 0), |hi| (lo_p, hi));
        let (accept_lo, accept_hi) = lo_a
            .zip(hi_a)
            .filter(|&(lo, hi)| lo <= hi)
            .unwrap_or((1, 0));
        Self {
            possible_lo,
            possible_hi,
            accept_lo,
            accept_hi,
            lower,
            upper,
        }
    }

    #[inline(always)]
    fn matches(&self, row: &[u8]) -> bool {
        let Some(&chunk) = row.first_chunk::<8>() else {
            return matches_bounds_cold(row, self.lower, self.upper);
        };
        let w = u64::from_be_bytes(chunk);
        if w < self.possible_lo || w > self.possible_hi {
            return false;
        }
        if w >= self.accept_lo && w <= self.accept_hi {
            return true;
        }
        matches_bounds_cold(row, self.lower, self.upper)
    }
}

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
            |table, stream, g, und, _, offs| {
                let mut zero = 0u64;
                let hits = resolve_undecided_lanes(und, offs, |lane, toks| {
                    if toks.is_empty() {
                        zero |= 1u64 << lane;
                        return false;
                    }
                    cmp_matches_bounds(lower, upper, |bound| {
                        table
                            .early_exit_cmp_lcp::<false, false>(stream, toks.clone(), bound)
                            .0
                    })
                });
                hits | zero_action.resolve_zero_mask(lens, g, zero, &mut rlen_buf)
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
            if self.filter_between_delta16(
                plens,
                (body_lower, body_upper),
                (empty_matches, exact_cp_matches),
                out,
            )? {
                return Ok(());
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
        let fast = FastRangeHead::new(lower, upper);
        self.filter_rows(out, LenRange::ANY, |row| fast.matches(row))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_range_head_matches_exact_bounds_across_extremes_and_lengths() {
        let lo_zeros = [0u8; 8];
        let lo_zeros_long = [0u8; 9];
        let hi_ff = [0xFFu8; 8];
        let hi_ff_long = [0xFFu8; 9];
        let bounds: &[Bound<&[u8]>] = &[
            Bound::Unbounded,
            Bound::Included(b""),
            Bound::Excluded(b""),
            Bound::Included(b"abc"),
            Bound::Excluded(b"abc"),
            Bound::Included(b"abcdefgh"),
            Bound::Excluded(b"abcdefgh"),
            Bound::Included(b"abcdefgh_extra"),
            Bound::Excluded(b"abcdefgh_extra"),
            Bound::Included(&lo_zeros),
            Bound::Excluded(&lo_zeros),
            Bound::Excluded(&lo_zeros_long),
            Bound::Included(&hi_ff),
            Bound::Excluded(&hi_ff),
            Bound::Included(&hi_ff_long),
            Bound::Excluded(&hi_ff_long),
        ];
        let rows: &[&[u8]] = &[
            b"",
            b"\x00",
            &lo_zeros,
            &lo_zeros_long,
            b"abc",
            b"abc\x00",
            b"abcdefgg",
            b"abcdefgh",
            b"abcdefgh\x00",
            b"abcdefgh_extr`",
            b"abcdefgh_extra",
            b"abcdefgh_extrb",
            b"abcdefgi",
            &hi_ff,
            &hi_ff_long,
        ];
        for &lo in bounds {
            for &hi in bounds {
                let fast = FastRangeHead::new(lo, hi);
                for &row in rows {
                    assert_eq!(
                        fast.matches(row),
                        matches_bounds(row, lo, hi),
                        "lo={lo:?} hi={hi:?} row={row:?}"
                    );
                }
            }
        }
    }
}
