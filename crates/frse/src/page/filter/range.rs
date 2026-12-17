use std::cmp::Ordering;
use std::ops::{Bound, Range};

use super::delta16::delta16_supports_lcp_scan;
use super::scan::{
    FramedScan, LenRange, PageScan, cmp_matches_bounds, matches_bounds, with_query_scratch,
};
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::codecs::{BetweenVerdict, Verdict};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::prune::{is_empty_range, strip_prefix_from_bounds};
use crate::page::repr::{PageKind, SymbolPayloadView};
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

/// Precomputed 64-bit big-endian head intervals for branch-light lexicographic range comparisons.
///
/// For any `row` with `row.len() >= 8` and `w = u64::from_be_bytes(row[..8])`:
/// - `w < possible_lo || w > possible_hi` guarantees `false` (out of range).
/// - `w >= accept_lo && w <= accept_hi` guarantees `true` (strictly inside range).
/// - Only boundary ties (`w == lo_head` or `w == hi_head`) and short rows (`row.len() < 8`) call
///   the `#[cold]` exact fallback, keeping the hot loop inline with one `ldr + rev` per row.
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
        let (lo_possible, lo_accept) = match lower {
            Bound::Unbounded => (0u64, Some(0u64)),
            Bound::Included(b) => {
                let h = pad_zero_be(b);
                if b.len() <= 8 {
                    (h, Some(h))
                } else {
                    (h, h.checked_add(1))
                }
            }
            Bound::Excluded(b) => {
                let h = pad_zero_be(b);
                if b.len() < 8 {
                    (h, Some(h))
                } else {
                    (h, h.checked_add(1))
                }
            }
        };
        let (hi_possible, hi_accept) = match upper {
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
        let (possible_lo, possible_hi) = match hi_possible {
            Some(hi) if lo_possible <= hi => (lo_possible, hi),
            _ => (1, 0),
        };
        let (accept_lo, accept_hi) = match (lo_accept, hi_accept) {
            (Some(lo), Some(hi)) if lo <= hi => (lo, hi),
            _ => (1, 0),
        };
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
        Bound::Included(lo) => table.early_exit_compare(stream, toks, lo) != Ordering::Less,
        Bound::Excluded(lo) => table.early_exit_compare(stream, toks, lo) == Ordering::Greater,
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
        Bound::Included(hi) => table.early_exit_compare(stream, toks, hi) != Ordering::Greater,
        Bound::Excluded(hi) => table.early_exit_compare(stream, toks, hi) == Ordering::Less,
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
    Fixed(bool),
    CheckLen {
        empty_matches: bool,
        exact_cp_matches: bool,
    },
}

impl ZeroTokAction {
    #[inline]
    fn new(cp_len: u32, allows_empty: bool, empty_matches: bool, exact_cp_matches: bool) -> Self {
        if cp_len > 0 && allows_empty && empty_matches != exact_cp_matches {
            Self::CheckLen {
                empty_matches,
                exact_cp_matches,
            }
        } else {
            Self::Fixed(if cp_len == 0 {
                empty_matches
            } else {
                exact_cp_matches
            })
        }
    }

    #[inline]
    fn allows_all_reject_skip(self) -> bool {
        match self {
            Self::Fixed(m) => !m,
            Self::CheckLen {
                empty_matches,
                exact_cp_matches,
            } => !empty_matches && !exact_cp_matches,
        }
    }
}

#[inline(always)]
fn read_first_tok<const IS_U8: bool>(
    table: &SymbolTable,
    stream: &[u8],
    tok_start: usize,
) -> usize {
    if IS_U8 {
        usize::from(stream[tok_start])
    } else {
        table.token_at_u12(stream, tok_start)
    }
}

/// Branchless first-token verdict scan for `Direct + Symbol` range queries (`Verdict` or
/// `BetweenVerdict`), avoiding `ROW_LENS` unpacking except on groups with ambiguous 0-token rows.
#[inline(always)]
fn scan_symbol_range_verdicts<const IS_U8: bool, V: Copy>(
    scan: FramedScan<'_>,
    (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
    (vbuf, zero_action): (&[V], ZeroTokAction),
    out: &mut [u64],
    mut classify: impl FnMut(V) -> (u64, u64),
    mut verify_undecided: impl FnMut(V, Range<usize>) -> bool,
) {
    let stream = sym_view.stream;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let (mut bits, mut undecided, mut zero_mask) = (0u64, 0u64, 0u64);
        let mut step_lane = |lane: usize| {
            let s = tok_offsets[lane];
            if s < tok_offsets[lane + 1] {
                let (acc, und) = classify(vbuf[read_first_tok::<IS_U8>(table, stream, s)]);
                bits |= acc << lane;
                undecided |= und << lane;
            } else {
                match zero_action {
                    ZeroTokAction::Fixed(m) => bits |= u64::from(m) << lane,
                    ZeroTokAction::CheckLen { .. } => zero_mask |= 1u64 << lane,
                }
            }
        };
        if active == u64::MAX {
            for lane in 0..PACKED_GROUP_SIZE {
                step_lane(lane);
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                step_lane(lane);
            }
        }
        if zero_mask != 0
            && let ZeroTokAction::CheckLen {
                empty_matches,
                exact_cp_matches,
            } = zero_action
        {
            bits |= resolve_zero_token_lanes(
                lens,
                g,
                zero_mask,
                (empty_matches, exact_cp_matches),
                &mut rlen_buf,
            );
        }
        while undecided != 0 {
            let lane = undecided.trailing_zeros() as usize;
            undecided &= undecided - 1;
            let s = tok_offsets[lane];
            let v = vbuf[read_first_tok::<IS_U8>(table, stream, s)];
            if verify_undecided(v, s..tok_offsets[lane + 1]) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

#[inline]
fn dispatch_symbol_range_verdicts<V: Copy>(
    scan: FramedScan<'_>,
    ctx: (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
    verdicts_and_zero: (&[V], ZeroTokAction),
    out: &mut [u64],
    classify: impl FnMut(V) -> (u64, u64),
    verify_undecided: impl FnMut(V, Range<usize>) -> bool,
) {
    match ctx.0.width() {
        SymbolWidth::U8 => scan_symbol_range_verdicts::<true, _>(
            scan,
            ctx,
            verdicts_and_zero,
            out,
            classify,
            verify_undecided,
        ),
        SymbolWidth::U12 => scan_symbol_range_verdicts::<false, _>(
            scan,
            ctx,
            verdicts_and_zero,
            out,
            classify,
            verify_undecided,
        ),
    }
}

fn scan_symbol_range_no_verdicts(
    scan: FramedScan<'_>,
    (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
    (lower, upper): (Bound<&[u8]>, Bound<&[u8]>),
    zero_action: ZeroTokAction,
    out: &mut [u64],
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let (mut bits, mut zero_mask) = (0u64, 0u64);
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let s = tok_offsets[lane];
            let e = tok_offsets[lane + 1];
            if s < e {
                if symbol_matches_bounds(table, sym_view.stream, s..e, lower, upper) {
                    bits |= 1u64 << lane;
                }
            } else {
                match zero_action {
                    ZeroTokAction::Fixed(m) => bits |= u64::from(m) << lane,
                    ZeroTokAction::CheckLen { .. } => zero_mask |= 1u64 << lane,
                }
            }
        }
        if zero_mask != 0
            && let ZeroTokAction::CheckLen {
                empty_matches,
                exact_cp_matches,
            } = zero_action
        {
            bits |= resolve_zero_token_lanes(
                lens,
                g,
                zero_mask,
                (empty_matches, exact_cp_matches),
                &mut rlen_buf,
            );
        }
        *out_word = bits;
    }
}

#[inline(always)]
fn verify_between_verdict(
    v: BetweenVerdict,
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    (lower, upper): (Bound<&[u8]>, Bound<&[u8]>),
) -> bool {
    match v {
        BetweenVerdict::CheckLower => symbol_matches_lower(table, stream, toks, lower),
        BetweenVerdict::CheckUpper => symbol_matches_upper(table, stream, toks, upper),
        BetweenVerdict::CheckBoth => symbol_matches_bounds(table, stream, toks, lower, upper),
        BetweenVerdict::Reject | BetweenVerdict::Accept => {
            unreachable!("only undecided verdicts enter verify")
        }
    }
}

impl FramedScan<'_> {
    fn filter_between_two_sided_direct_symbol(
        self,
        (lo_bytes, lo_incl): (&[u8], bool),
        (hi_bytes, hi_incl): (&[u8], bool),
        zero_action: ZeroTokAction,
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
        let (lens, sym_view) = (self.fp.row_lens()?, self.fp.symbol_view(payload)?);
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            if max_active.saturating_mul(2) < usize::from(table.symbol_count()) {
                scan_symbol_range_no_verdicts(
                    self,
                    (table, sym_view, lens),
                    (lower, upper),
                    zero_action,
                    out,
                );
                return;
            }
            with_query_scratch(
                |s| &s.between_verdicts,
                |vbuf| {
                    let verdicts = table.build_between_verdicts(
                        (lo_bytes, lo_incl),
                        (hi_bytes, hi_incl),
                        vbuf,
                    );
                    if zero_action.allows_all_reject_skip()
                        && verdicts.iter().all(|&b| b == BetweenVerdict::Reject)
                    {
                        return;
                    }
                    dispatch_symbol_range_verdicts(
                        self,
                        (table, sym_view, lens),
                        (verdicts, zero_action),
                        out,
                        |v| {
                            let code = v as u8;
                            (
                                u64::from(code == BetweenVerdict::Accept as u8),
                                u64::from(code >= BetweenVerdict::CheckLower as u8),
                            )
                        },
                        |v, toks| {
                            verify_between_verdict(v, table, sym_view.stream, toks, (lower, upper))
                        },
                    );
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
        let zero_action = ZeroTokAction::new(
            self.fp.cp_len(),
            self.fp.layout.header.const_prefix_allows_empty(),
            empty_matches,
            exact_cp_matches,
        );
        let two_sided = match (body_lower, body_upper) {
            (Bound::Included(lo), Bound::Included(hi)) => Some(((lo, true), (hi, true))),
            (Bound::Included(lo), Bound::Excluded(hi)) => Some(((lo, true), (hi, false))),
            (Bound::Excluded(lo), Bound::Included(hi)) => Some(((lo, false), (hi, true))),
            (Bound::Excluded(lo), Bound::Excluded(hi)) => Some(((lo, false), (hi, false))),
            _ => None,
        };
        if let Some((lo_spec, hi_spec)) = two_sided {
            return self.filter_between_two_sided_direct_symbol(lo_spec, hi_spec, zero_action, out);
        }
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_between_direct_symbol requires ResidualLayout::Symbol");
        };
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            if max_active.saturating_mul(2) < usize::from(table.symbol_count()) {
                scan_symbol_range_no_verdicts(
                    self,
                    (table, sym_view, lens),
                    (body_lower, body_upper),
                    zero_action,
                    out,
                );
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    let verdicts = build_single_bound_verdicts(table, body_lower, body_upper, vbuf);
                    if zero_action.allows_all_reject_skip()
                        && verdicts.iter().all(|&v| v == Verdict::Reject)
                    {
                        return;
                    }
                    dispatch_symbol_range_verdicts(
                        self,
                        (table, sym_view, lens),
                        (verdicts, zero_action),
                        out,
                        |v| {
                            let code = v as u64;
                            (code & 1, code >> 1)
                        },
                        |_, toks| {
                            symbol_matches_bounds(
                                table,
                                sym_view.stream,
                                toks,
                                body_lower,
                                body_upper,
                            )
                        },
                    );
                },
            );
        });
        Ok(())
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
        let fast = FastRangeHead::new(lower, upper);
        self.filter_rows(out, LenRange::ANY, |row| fast.matches(row))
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
        (Bound::Unbounded, Bound::Excluded(hi)) => table.build_lt_verdicts(hi, vbuf),
        (Bound::Unbounded, Bound::Included(hi)) => table.build_le_verdicts(hi, vbuf),
        (Bound::Excluded(lo), Bound::Unbounded) => table.build_gt_verdicts(lo, vbuf),
        (Bound::Included(lo), Bound::Unbounded) => table.build_ge_verdicts(lo, vbuf),
        _ => unreachable!("two-sided bounds use build_between_verdicts"),
    }
}
