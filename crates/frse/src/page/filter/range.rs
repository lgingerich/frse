use std::cmp::Ordering;
use std::ops::{Bound, Range};

use super::super::prune::{is_empty_range, strip_prefix_from_bounds};
use super::super::{PageKind, sorted_partition_point_le, sorted_partition_point_lt};
use super::delta16::delta16_supports_lcp_scan;
use super::fallback::LenRange;
use super::{FramedScan, PageScan, TokenProbe, cmp_matches_bounds, with_query_scratch};
use crate::codecs::symbol::{BetweenVerdict, SymbolTable, Verdict, symbol_early_exit_compare};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Range comparisons (`lt`, `le`, `gt`, `ge`, `between`)
// ================================================================================================

/// Precomputed big-endian first-word bound for branch-light lexicographic row comparisons without
/// calling `memcmp` on the >99% of rows that diverge within the first 8 bytes.
#[derive(Clone, Copy)]
enum FastBound<'a> {
    Unbounded,
    Bounded {
        bytes: &'a [u8],
        head8: u64,
        inclusive: bool,
    },
}

impl<'a> FastBound<'a> {
    #[inline]
    fn from_bound(bound: Bound<&'a [u8]>) -> Self {
        let (bytes, inclusive) = match bound {
            Bound::Unbounded => return Self::Unbounded,
            Bound::Included(b) => (b, true),
            Bound::Excluded(b) => (b, false),
        };
        let head8 = if bytes.len() >= 8 {
            u64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        } else {
            0
        };
        Self::Bounded {
            bytes,
            head8,
            inclusive,
        }
    }

    #[inline(always)]
    fn matches_lower(&self, slice: &[u8]) -> bool {
        let Self::Bounded {
            bytes,
            head8,
            inclusive,
        } = *self
        else {
            return true;
        };
        if slice.len() >= 8 && bytes.len() >= 8 {
            let shead = u64::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            if shead != head8 {
                return shead > head8;
            }
            return if inclusive {
                slice[8..] >= bytes[8..]
            } else {
                slice[8..] > bytes[8..]
            };
        }
        if inclusive {
            slice >= bytes
        } else {
            slice > bytes
        }
    }

    #[inline(always)]
    fn matches_upper(&self, slice: &[u8]) -> bool {
        let Self::Bounded {
            bytes,
            head8,
            inclusive,
        } = *self
        else {
            return true;
        };
        if slice.len() >= 8 && bytes.len() >= 8 {
            let shead = u64::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            if shead != head8 {
                return shead < head8;
            }
            return if inclusive {
                slice[8..] <= bytes[8..]
            } else {
                slice[8..] < bytes[8..]
            };
        }
        if inclusive {
            slice <= bytes
        } else {
            slice < bytes
        }
    }
}

#[inline(always)]
pub(super) fn matches_bounds(slice: &[u8], lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(b) => slice >= b,
        Bound::Excluded(b) => slice > b,
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(b) => slice <= b,
            Bound::Excluded(b) => slice < b,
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
                    Bound::Included(lo) => sorted_partition_point_lt(dict_page, lo)?,
                    Bound::Excluded(lo) => sorted_partition_point_le(dict_page, lo)?,
                };
                let end = match upper {
                    Bound::Unbounded => wd.dict_count(),
                    Bound::Included(hi) => sorted_partition_point_le(dict_page, hi)?,
                    Bound::Excluded(hi) => sorted_partition_point_lt(dict_page, hi)?,
                };
                if start >= end {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_range(start..end, active, out);
                })
            }
            PageKind::Framed(fp) => self.framed(fp).filter_between(lower, upper, out),
        }
    }
}

#[inline]
fn symbol_matches_lower(
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    lower: Bound<&[u8]>,
) -> bool {
    match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => symbol_early_exit_compare(table, stream, toks, lo) != Ordering::Less,
        Bound::Excluded(lo) => {
            symbol_early_exit_compare(table, stream, toks, lo) == Ordering::Greater
        }
    }
}

#[inline]
fn symbol_matches_upper(
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    upper: Bound<&[u8]>,
) -> bool {
    match upper {
        Bound::Unbounded => true,
        Bound::Included(hi) => {
            symbol_early_exit_compare(table, stream, toks, hi) != Ordering::Greater
        }
        Bound::Excluded(hi) => symbol_early_exit_compare(table, stream, toks, hi) == Ordering::Less,
    }
}

#[inline(always)]
fn eval_between_symbol_lane(
    (table, stream, verdicts): (&SymbolTable, &[u8], Option<&[BetweenVerdict]>),
    (lower, upper): (Bound<&[u8]>, Bound<&[u8]>),
    (cp_len_u32, empty_matches, exact_cp_matches): (u32, bool, bool),
    rlen: u32,
    toks: Range<usize>,
) -> bool {
    if rlen == 0 {
        return empty_matches;
    }
    if cp_len_u32 > 0 && rlen == cp_len_u32 {
        return exact_cp_matches;
    }
    let Some(vbuf) = verdicts else {
        return symbol_matches_bounds(table, stream, toks, lower, upper);
    };
    match vbuf[table.token_at(stream, toks.start)] {
        BetweenVerdict::Reject => false,
        BetweenVerdict::Accept => true,
        BetweenVerdict::CheckLower => symbol_matches_lower(table, stream, toks, lower),
        BetweenVerdict::CheckUpper => symbol_matches_upper(table, stream, toks, upper),
        BetweenVerdict::CheckBoth => symbol_matches_bounds(table, stream, toks, lower, upper),
    }
}

impl FramedScan<'_> {
    fn filter_between_two_sided_direct_symbol(
        self,
        (lo_bytes, lo_incl): (&[u8], bool),
        (hi_bytes, hi_incl): (&[u8], bool),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_between_two_sided_direct_symbol requires ResidualLayout::Symbol");
        };
        let lower = if lo_incl {
            Bound::Included(lo_bytes)
        } else {
            Bound::Excluded(lo_bytes)
        };
        let upper = if hi_incl {
            Bound::Included(hi_bytes)
        } else {
            Bound::Excluded(hi_bytes)
        };
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        let meta = (self.fp.cp_len(), empty_matches, exact_cp_matches);
        self.fp.with_symbol_table(symbol_table, |table| {
            let use_verdicts = max_active.saturating_mul(2) >= usize::from(table.symbol_count());
            with_query_scratch(
                |s| &s.between_verdicts,
                |vbuf| {
                    let verdicts = use_verdicts.then(|| {
                        table.build_between_verdicts((lo_bytes, lo_incl), (hi_bytes, hi_incl), vbuf)
                    });
                    if !empty_matches
                        && !exact_cp_matches
                        && verdicts.is_some_and(|v| v.iter().all(|&b| b == BetweenVerdict::Reject))
                    {
                        return;
                    }
                    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                    for (g, out_word) in self.groups(out) {
                        let mut active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let _ = lens.unpack_group(g, &mut rlen_buf);
                        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                        let mut bits = 0u64;
                        while active != 0 {
                            let lane = active.trailing_zeros() as usize;
                            active &= active - 1;
                            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
                            if eval_between_symbol_lane(
                                (table, sym_view.stream, verdicts),
                                (lower, upper),
                                meta,
                                rlen_buf[lane],
                                toks,
                            ) {
                                bits |= 1u64 << lane;
                            }
                        }
                        *out_word = bits;
                    }
                },
            );
        });
        Ok(())
    }

    fn filter_between_direct_symbol(
        self,
        (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let two_sided = match (body_lower, body_upper) {
            (Bound::Included(lo), Bound::Included(hi)) => Some(((lo, true), (hi, true))),
            (Bound::Included(lo), Bound::Excluded(hi)) => Some(((lo, true), (hi, false))),
            (Bound::Excluded(lo), Bound::Included(hi)) => Some(((lo, false), (hi, true))),
            (Bound::Excluded(lo), Bound::Excluded(hi)) => Some(((lo, false), (hi, false))),
            _ => None,
        };
        if let Some((lo_spec, hi_spec)) = two_sided {
            return self.filter_between_two_sided_direct_symbol(
                lo_spec,
                hi_spec,
                (empty_matches, exact_cp_matches),
                out,
            );
        }
        let cp_len_u32 = self.fp.cp_len();
        self.scan_direct_symbol_verdicts(
            out,
            (
                TokenProbe::First,
                !empty_matches && !exact_cp_matches,
                LenRange::ANY,
            ),
            |t, v| {
                let _ = build_single_bound_verdicts(t, body_lower, body_upper, v);
            },
            |_, _, rlen, _| {
                if rlen == 0 {
                    Some(empty_matches)
                } else if cp_len_u32 > 0 && rlen == cp_len_u32 {
                    Some(exact_cp_matches)
                } else {
                    None
                }
            },
            |t, s, _, toks| symbol_matches_bounds(t, s, toks, body_lower, body_upper),
        )
    }

    fn filter_between(
        self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if self.fp.layout.radix_multi_prefix().is_some()
            && matches!(self.fp.layout.residuals, ResidualLayout::Radix { .. })
        {
            return self.filter_between_radix_multi_prefix(lower, upper, out);
        }
        let cp = self.fp.const_prefix();
        let empty_matches = matches_bounds(b"", lower, upper);
        let (body_lower, body_upper) = if cp.is_empty() {
            (lower, upper)
        } else {
            let allows_empty = self.fp.layout.header.const_prefix_allows_empty();
            let Some(bounds) = strip_prefix_from_bounds(cp, lower, upper) else {
                if empty_matches && allows_empty {
                    return self.filter_by_row_len(out, |rlen| rlen == 0);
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
            if delta16_supports_lcp_scan(self.fp.layout.residuals) {
                return self.filter_between_delta16(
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
        self.filter_between_rows(lower, upper, out)
    }

    fn filter_between_rows(
        self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let (fast_lo, fast_hi) = (FastBound::from_bound(lower), FastBound::from_bound(upper));
        self.filter_rows(out, LenRange::ANY, |row| {
            fast_lo.matches_lower(row) && fast_hi.matches_upper(row)
        })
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
        symbol_early_exit_compare(table, stream, toks.clone(), bound)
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
        (Bound::Unbounded, Bound::Excluded(hi)) => table.build_lt_verdicts(hi, vbuf),
        (Bound::Unbounded, Bound::Included(hi)) => table.build_le_verdicts(hi, vbuf),
        (Bound::Excluded(lo), Bound::Unbounded) => table.build_gt_verdicts(lo, vbuf),
        (Bound::Included(lo), Bound::Unbounded) => table.build_ge_verdicts(lo, vbuf),
        _ => unreachable!("two-sided bounds use build_between_verdicts"),
    }
}
