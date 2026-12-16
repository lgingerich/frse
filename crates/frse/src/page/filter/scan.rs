//! Shared scan context ([`FilterScope`], [`PageScan`], [`FramedScan`]), length-range prefilter
//! ([`LenRange`]), per-thread query scratch buffers, and byte comparison primitives for
//! [`super::PageFilter`] submodules.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::{Bound, Range};

use crate::codecs::mini_block::MiniBlockIdsView;
use crate::codecs::symbol::SymbolTable;
use crate::codecs::{BetweenVerdict, Verdict};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{FramedPage, FrsePage, PageValidity, WholeDictPage};
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, BITMAP_WORD_SHIFT, word_tail_mask};
use crate::util::bytes::PreparedSubstring;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

/// Per-thread reusable scratch buffers for [`super::PageFilter`] calls.
///
/// Every slot uses [`Cell::take`] / [`Cell::set`] so re-entrant and unwinding calls are safe.
pub(super) struct QueryScratch {
    pub(super) packed_needle: Cell<Vec<u8>>,
    pub(super) nfa_mask: Cell<Vec<u64>>,
    pub(super) nfa_start: Cell<Vec<u8>>,
    pub(super) verdicts: Cell<Vec<Verdict>>,
    pub(super) between_verdicts: Cell<Vec<BetweenVerdict>>,
    pub(super) like_cand: Cell<Vec<u64>>,
    pub(super) like_scratch: Cell<Vec<u64>>,
    pub(super) dict_hits: Cell<Vec<u64>>,
}

impl QueryScratch {
    const fn new() -> Self {
        Self {
            packed_needle: Cell::new(Vec::new()),
            nfa_mask: Cell::new(Vec::new()),
            nfa_start: Cell::new(Vec::new()),
            verdicts: Cell::new(Vec::new()),
            between_verdicts: Cell::new(Vec::new()),
            like_cand: Cell::new(Vec::new()),
            like_scratch: Cell::new(Vec::new()),
            dict_hits: Cell::new(Vec::new()),
        }
    }
}

thread_local! {
    static QUERY_SCRATCH: QueryScratch = const { QueryScratch::new() };
}

#[inline]
pub(super) fn with_query_scratch<T, R>(
    select: impl FnOnce(&QueryScratch) -> &Cell<Vec<T>>,
    body: impl FnOnce(&mut Vec<T>) -> R,
) -> R {
    QUERY_SCRATCH.with(|scratch| {
        let cell = select(scratch);
        let mut buffer = cell.take();
        let result = body(&mut buffer);
        cell.set(buffer);
        result
    })
}

/// Inclusive row-length range prefilter applied before touching compressed residual payloads.
#[derive(Clone, Copy)]
pub(super) struct LenRange {
    pub(super) min: u32,
    pub(super) max_incl: u32,
}

impl LenRange {
    pub(super) const ANY: Self = Self {
        min: 0,
        max_incl: u32::MAX,
    };

    #[inline(always)]
    pub(super) const fn exact(len: u32) -> Self {
        Self {
            min: len,
            max_incl: len,
        }
    }

    #[inline(always)]
    pub(super) fn at_least(min: usize) -> Option<Self> {
        Some(Self {
            min: u32::try_from(min).ok()?,
            max_incl: u32::MAX,
        })
    }

    #[inline(always)]
    pub(super) fn between(min: usize, max_incl: usize) -> Option<Self> {
        let min = u32::try_from(min).ok()?;
        let max_incl = u32::try_from(max_incl).unwrap_or(u32::MAX);
        (min <= max_incl).then_some(Self { min, max_incl })
    }

    #[inline(always)]
    pub(super) const fn is_any(self) -> bool {
        self.min == 0 && self.max_incl == u32::MAX
    }

    #[inline(always)]
    pub(super) const fn matches(self, rlen: u32) -> bool {
        rlen >= self.min && rlen <= self.max_incl
    }

    #[inline(always)]
    pub(super) fn filter_active(self, mut active: u64, rlen_buf: &[u32; PACKED_GROUP_SIZE]) -> u64 {
        if self.is_any() {
            return active;
        }
        let mut cand = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if self.matches(rlen_buf[lane]) {
                cand |= 1u64 << lane;
            }
        }
        cand
    }
}

/// Validated `start..end` row window plus optional caller `selection_mask` aligned to
/// `0..(end - start)`. Drives true `O(range.len())` scanning across all framed and dictionary
/// paths without allocating or zeroing full-page bitmaps.
#[derive(Clone, Copy)]
pub(super) struct FilterScope<'a> {
    pub(super) selection_mask: Option<&'a [u64]>,
    pub(super) start: u32,
    pub(super) end: u32,
}

impl<'a> FilterScope<'a> {
    #[inline(always)]
    pub(super) const fn start_word(self) -> usize {
        (self.start as usize) >> BITMAP_WORD_SHIFT
    }

    #[inline(always)]
    pub(super) const fn end_word(self) -> usize {
        (self.end as usize).div_ceil(BITMAP_WORD_BITS)
    }

    #[inline(always)]
    pub(super) const fn group_range(self) -> Range<usize> {
        self.start_word()..self.end_word()
    }

    #[inline(always)]
    pub(super) const fn out_words(self) -> usize {
        self.end_word() - self.start_word()
    }

    #[inline(always)]
    pub(super) const fn with_aligned_mask<'b>(self, mask: &'b [u64]) -> FilterScope<'b> {
        FilterScope {
            selection_mask: Some(mask),
            start: self.start & !(u64::BITS - 1),
            end: self.end,
        }
    }

    /// Upper bound on active rows in this window (exact popcount for small masked windows `<= 4`
    /// words so small-page and sparse-mask heuristics stay tight).
    #[inline]
    pub(super) fn max_active_rows(self) -> usize {
        let range_len = (self.end - self.start) as usize;
        let Some(m) = self.selection_mask else {
            return range_len;
        };
        let range_words = range_len.div_ceil(BITMAP_WORD_BITS);
        if range_words <= 4 {
            let mut total = 0usize;
            for (i, &w) in m.iter().enumerate().take(range_words) {
                let count = (range_len - i * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
                total += (w & word_tail_mask(count)).count_ones() as usize;
            }
            total
        } else {
            range_len
        }
    }

    /// 64-bit mask of rows in group `word_idx` enabled by `start..end` and `selection_mask`
    /// (ignoring NULL validity; used by `is_null`).
    #[inline(always)]
    pub(super) fn selected_word(self, word_idx: usize) -> u64 {
        crate::util::bitmap::selected_range_word(
            self.selection_mask,
            self.start,
            self.end,
            word_idx,
        )
    }

    #[inline(always)]
    pub(super) fn active_word(
        self,
        word_idx: usize,
        validity: PageValidity<'_>,
        row_count: usize,
    ) -> u64 {
        self.selected_word(word_idx) & validity.word(word_idx, row_count)
    }
}

/// Validated page-level filter context bundling [`FrsePage`], [`FilterScope`], and case mode.
#[derive(Clone, Copy)]
pub(super) struct PageScan<'a> {
    pub(super) page: FrsePage<'a>,
    pub(super) scope: FilterScope<'a>,
    pub(super) ignore_ascii_case: bool,
}

impl<'a> PageScan<'a> {
    #[inline]
    pub(super) fn prepare_output(self, out: &mut Vec<u64>) -> bool {
        out.clear();
        out.resize(self.scope.out_words(), 0);
        self.scope.start < self.scope.end && !self.page.all_null()
    }

    pub(super) fn all_active_valid(self, out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        let row_count = self.page.row_count() as usize;
        let validity = self.page.page_validity();
        for (word_idx, dst) in self.scope.group_range().zip(out.iter_mut()) {
            *dst = self.scope.active_word(word_idx, validity, row_count);
        }
        Ok(())
    }

    pub(super) fn invert_within_active(self, out: &mut [u64]) {
        let row_count = self.page.row_count() as usize;
        let validity = self.page.page_validity();
        for (word_idx, dst) in self.scope.group_range().zip(out.iter_mut()) {
            *dst = self.scope.active_word(word_idx, validity, row_count) & !*dst;
        }
    }

    #[inline(always)]
    pub(super) const fn with_aligned_mask<'b>(self, mask: &'b [u64]) -> PageScan<'b>
    where
        'a: 'b,
    {
        PageScan {
            page: self.page,
            scope: self.scope.with_aligned_mask(mask),
            ignore_ascii_case: self.ignore_ascii_case,
        }
    }

    #[inline(always)]
    pub(super) const fn framed(self, fp: FramedPage<'a>) -> FramedScan<'a> {
        FramedScan::new(fp, self.scope)
    }

    /// Open `MiniBlockIdsView` + `ActiveRows` for a `WholeDictionary` page and project matching IDs.
    pub(super) fn project_whole_dict(
        self,
        wd: WholeDictPage<'_>,
        project: impl FnOnce(MiniBlockIdsView<'_>, ActiveRows<'_>),
    ) -> Result<(), FrseError> {
        let ids = wd.ids_view()?;
        let active = ActiveRows::new(
            self.scope.selection_mask,
            wd.page.validity_bitmap(),
            wd.page.row_count(),
            self.scope.start..self.scope.end,
        )?;
        project(ids, active);
        Ok(())
    }

    /// Evaluate a filter on `WholeDictionary`'s embedded `Framed` `DICT_PAGE` to produce matching
    /// dictionary IDs, then project those hits through `MiniBlockIdsView`.
    pub(super) fn filter_whole_dict_delegated(
        self,
        wd: WholeDictPage<'_>,
        out: &mut [u64],
        eval_dict: impl FnOnce(PageScan<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
    ) -> Result<(), FrseError> {
        let dict_scan = PageScan {
            page: wd.dict_page(),
            scope: FilterScope {
                selection_mask: None,
                start: 0,
                end: wd.dict_count(),
            },
            ignore_ascii_case: self.ignore_ascii_case,
        };
        with_query_scratch(
            |s| &s.dict_hits,
            |hit_bits| {
                eval_dict(dict_scan, hit_bits)?;
                if hit_bits.iter().all(|&w| w == 0) {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_hit_set(hit_bits, active, out);
                })
            },
        )
    }
}

/// Borrowed `Copy` context bundling a `FramedPage` with its validated [`FilterScope`].
#[derive(Clone, Copy)]
pub(super) struct FramedScan<'a> {
    pub(super) fp: FramedPage<'a>,
    pub(super) scope: FilterScope<'a>,
}

impl<'a> FramedScan<'a> {
    #[inline(always)]
    pub(super) const fn new(fp: FramedPage<'a>, scope: FilterScope<'a>) -> Self {
        Self { fp, scope }
    }

    #[inline(always)]
    pub(super) const fn start_word(self) -> usize {
        self.scope.start_word()
    }

    #[inline(always)]
    pub(super) const fn group_count(self) -> usize {
        self.scope.out_words()
    }

    #[inline(always)]
    pub(super) const fn row_range(self) -> (u32, u32) {
        (self.scope.start, self.scope.end)
    }

    #[inline(always)]
    pub(super) fn max_active_rows(self) -> usize {
        self.scope.max_active_rows()
    }

    #[inline(always)]
    pub(super) fn groups(self, out: &mut [u64]) -> impl Iterator<Item = (usize, &mut u64)> {
        self.scope.group_range().zip(out.iter_mut())
    }

    #[inline(always)]
    pub(super) fn active_word(self, word_idx: usize) -> u64 {
        self.scope
            .active_word(word_idx, self.fp.validity(), self.fp.num_rows() as usize)
    }

    #[inline]
    pub(super) fn fill_all_active(self, out: &mut [u64]) {
        for (g, out_word) in self.groups(out) {
            *out_word = self.active_word(g);
        }
    }

    #[inline]
    pub(super) fn any_active_row_matches_len(
        self,
        lens: IndexedPackedU32<'_>,
        mut pred: impl FnMut(u32) -> bool,
    ) -> bool {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for g in self.scope.group_range() {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if pred(rlen_buf[lane]) {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn filter_by_row_len(
        self,
        out: &mut [u64],
        mut pred: impl FnMut(u32) -> bool,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let mut bits = 0u64;
            for (lane, &rlen) in rlen_buf[..glen].iter().enumerate() {
                if pred(rlen) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits & active;
        }
        Ok(())
    }

    pub(super) fn filter_nonempty_active(self, out: &mut [u64]) -> Result<(), FrseError> {
        if self.fp.layout.const_prefix.is_some()
            && !self.fp.layout.header.const_prefix_allows_empty()
        {
            self.fill_all_active(out);
            return Ok(());
        }
        self.filter_by_row_len(out, |rlen| rlen > 0)
    }

    pub(super) fn scan_direct_symbol_verdicts(
        self,
        out: &mut [u64],
        (probe, allow_all_reject_skip, len_range): (TokenProbe, bool, LenRange),
        build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
        mut precheck: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> Option<bool>,
        mut check_undecided: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> bool,
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("scan_direct_symbol_verdicts requires ResidualLayout::Symbol");
        };
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            // Skip `O(S)` verdict construction when `active_rows * 2 < S` (small 4 KiB pages, narrow
            // `with_row_range`, or sparse masks).
            let use_verdicts = max_active.saturating_mul(2) >= usize::from(table.symbol_count());
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    if use_verdicts {
                        build_verdicts(table, vbuf);
                        if allow_all_reject_skip && vbuf.iter().all(|&v| v == Verdict::Reject) {
                            return;
                        }
                    }
                    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                    for (g, out_word) in self.groups(out) {
                        let active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let _ = lens.unpack_group(g, &mut rlen_buf);
                        let mut cand = len_range.filter_active(active, &rlen_buf);
                        if cand == 0 {
                            continue;
                        }
                        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                        let mut bits = 0u64;
                        while cand != 0 {
                            let lane = cand.trailing_zeros() as usize;
                            cand &= cand - 1;
                            let rlen = rlen_buf[lane];
                            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
                            let matched = match precheck(table, sym_view.stream, rlen, toks.clone())
                            {
                                Some(decided) => decided,
                                None if !use_verdicts => {
                                    check_undecided(table, sym_view.stream, rlen, toks)
                                }
                                None => {
                                    let idx = match probe {
                                        TokenProbe::First => toks.start,
                                        TokenProbe::Last => toks.end - 1,
                                    };
                                    match vbuf[table.token_at(sym_view.stream, idx)] {
                                        Verdict::Reject => false,
                                        Verdict::Accept => true,
                                        Verdict::Undecided => {
                                            check_undecided(table, sym_view.stream, rlen, toks)
                                        }
                                    }
                                }
                            };
                            if matched {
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
}

#[derive(Clone, Copy)]
pub(super) enum TokenProbe {
    First,
    Last,
}

#[inline(always)]
pub(super) fn cmp_matches_bounds(
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    mut cmp: impl FnMut(&[u8]) -> Ordering,
) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => cmp(lo) != Ordering::Less,
        Bound::Excluded(lo) => cmp(lo) == Ordering::Greater,
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => cmp(hi) != Ordering::Greater,
            Bound::Excluded(hi) => cmp(hi) == Ordering::Less,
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

#[inline(always)]
pub(super) fn bytes_eq(a: &[u8], b: &[u8], ignore_ascii_case: bool) -> bool {
    if ignore_ascii_case {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[inline]
pub(super) fn bytes_contains(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    if ignore_ascii_case {
        PreparedSubstring::<true>::new(needle).contains(haystack)
    } else {
        PreparedSubstring::<false>::new(needle).contains(haystack)
    }
}

/// True iff some non-empty suffix of `cp` equals a strict prefix of `needle`, so `needle` could
/// span across the `cp | body` boundary.
#[inline]
pub(super) fn has_prefix_needle_overlap(cp: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    let max_k = cp.len().min(needle.len().saturating_sub(1));
    (1..=max_k).any(|k| bytes_eq(&cp[cp.len() - k..], &needle[..k], ignore_ascii_case))
}
