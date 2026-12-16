//! Zero-copy vectorized compressed-domain bitmap filter view ([`PageFilter`]) over [`FrsePage`].
//!
//! Features:
//! - Selection-mask pushdown ([`PageFilter::with_selection_mask`]) and row-range restriction
//!   ([`PageFilter::with_row_range`]).
//! - ASCII case-insensitive mode ([`PageFilter::ignore_ascii_case`]).
//! - `O(log D)` binary-search and recursive `DICT_PAGE`-delegated `WholeDictionary` filters.
//! - Unified `<= 16B` exact and `> 16B` 16-byte-window `NfaFilter` compressed-domain prefilter
//!   for `Direct + Symbol` residuals, compressed-domain SIMD filters for `Direct + Radix`, and
//!   quarter-skipping in-place chaining for `Delta16`.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::{Bound, ControlFlow, Range};

use fearless_simd::{Level, dispatch};

use super::prune::{is_empty_range, strip_prefix_from_bounds};
use super::{
    FramedPage, FrsePage, GroupLens, PageKind, PageValidity, ParsedRadixMeta,
    RADIX_MULTI_PREFIX_MAX, RadixGroupBuf, RadixGroupCtx, RadixMultiPrefixView, SymbolPayloadView,
    WholeDictPage, bitmap_words, compute_radix_group_spans, decode_radix_row_prefix,
    delta16_backward_walk, fill_cp_res_lens, fill_rmp_res_lens, radix_clean_row_cmp_lcp,
    radix_clean_row_ends_with_case, radix_clean_row_starts_with_case, radix_row_cmp_lcp,
    radix_row_lcp_case, radix_row_starts_with_case, slice_cmp_lcp, sorted_binary_search,
    sorted_partition_point_le, sorted_partition_point_lt,
};
use crate::codecs::mini_block::MiniBlockIdsView;
use crate::codecs::radix::{
    NibbleNeedleSimd, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters, RadixExceptions,
    RadixFirstProbe, RadixLastProbe, SkeletonContainsPlan, decode_nibble16_simd,
    decode_radix64_scalar, decode_radix64_simd, eval_prefix_between, eval_prefix_eq_ci,
    eval_prefix_starts_with, eval_suffix_ends_with, nibble16_compressed_contains_simd,
};
use crate::codecs::row_lz::{decode_row_lz, decode_row_lz_prefix};
use crate::codecs::symbol::query::{NFA_PATTERN_LEN_MAX, NfaFilter};
use crate::codecs::symbol::{
    BetweenVerdict, NeedleHeads, NeedleTails, PHRASE_LEN_MAX, SymbolTable, SymbolWidth, Verdict,
    symbol_early_exit_compare, symbol_early_exit_compare_lcp, symbol_early_exit_ends_with,
    symbol_early_exit_eq, symbol_early_exit_lcp, symbol_early_exit_starts_with,
};
use crate::errors::FrseError;
use crate::page::DELTA16_GROUP_SIZE;
use crate::page::layout::ResidualLayout;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, set_bit, word_tail_mask,
};
use crate::util::bytes::{
    NEEDLE_HASH_SET_MIN, NeedleSet, PackedNeedleSet, PrefixNeedleIndex, PreparedSubstring,
    lcp_len_case, next_prefix_upper_bound, pack_head16,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

mod contains;
mod delta16;
mod eq_in;
mod fallback;
mod like;
pub(super) mod pattern;
mod prefix_suffix;
mod radix;
mod range;

use contains::*;
use delta16::*;
use eq_in::*;
use fallback::*;
use like::*;
use pattern::{CompiledLikeMatcher, LikePattern, LikePreFilter};
use prefix_suffix::*;
use radix::*;
use range::*;

const LIKE_PREFILTER_STAGES_MAX: usize = 4;

/// Per-thread reusable scratch buffers for [`PageFilter`] calls.
///
/// Every slot uses [`Cell::take`] / [`Cell::set`] so re-entrant and unwinding calls are safe.
struct QueryScratch {
    packed_needle: Cell<Vec<u8>>,
    nfa_mask: Cell<Vec<u64>>,
    nfa_start: Cell<Vec<u8>>,
    verdicts: Cell<Vec<Verdict>>,
    between_verdicts: Cell<Vec<BetweenVerdict>>,
    like_cand: Cell<Vec<u64>>,
    like_scratch: Cell<Vec<u64>>,
    dict_hits: Cell<Vec<u64>>,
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
fn with_query_scratch<T, R>(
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

/// Vectorized compressed-domain bitmap filter view returned by [`FrsePage::filter`].
#[derive(Debug, Clone, Copy)]
pub struct PageFilter<'a> {
    page: FrsePage<'a>,
    selection_mask: Option<&'a [u64]>,
    row_range: Option<(u32, u32)>,
    ignore_ascii_case: bool,
}

impl<'a> PageFilter<'a> {
    #[inline(always)]
    pub(super) const fn new(page: FrsePage<'a>) -> Self {
        Self {
            page,
            selection_mask: None,
            row_range: None,
            ignore_ascii_case: false,
        }
    }

    /// Restrict evaluation to rows whose bit is set in `selection_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn with_selection_mask(mut self, selection_mask: &'a [u64]) -> Self {
        self.selection_mask = Some(selection_mask);
        self
    }

    /// Restrict evaluation to rows in `range`.
    #[inline(always)]
    #[must_use]
    pub const fn with_row_range(mut self, range: Range<u32>) -> Self {
        self.row_range = Some((range.start, range.end));
        self
    }

    /// Enable ASCII case-insensitive matching for `eq`, `ne`, `in_values`, `starts_with`,
    /// `ends_with`, `contains`, and `like`.
    #[inline(always)]
    #[must_use]
    pub const fn ignore_ascii_case(mut self) -> Self {
        self.ignore_ascii_case = true;
        self
    }

    #[inline(always)]
    const fn with_ignore_ascii_case(mut self, ignore: bool) -> Self {
        self.ignore_ascii_case = ignore;
        self
    }

    fn run_filter(
        &self,
        output_bitmap: &mut Vec<u64>,
        run: impl FnOnce(FilterScope<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
    ) -> Result<(), FrseError> {
        let row_count = self.page.row_count();
        let (start, end) = match self.row_range {
            None => (0, row_count),
            Some((s, e)) => {
                FrseError::check_range(&(s..e), row_count)?;
                (s, e)
            }
        };
        let range_len = (end - start) as usize;
        let range_words = bitmap_words(range_len);
        if let Some(mask) = self.selection_mask
            && mask.len() < range_words
        {
            return Err(FrseError::buffer_too_small(range_words as u64));
        }
        if range_len == 0 {
            output_bitmap.clear();
            return Ok(());
        }
        let scope = FilterScope {
            selection_mask: self.selection_mask,
            start,
            end,
        };
        run(scope, output_bitmap)?;
        let bit_shift = (start as usize) & BITMAP_WORD_MASK;
        if bit_shift != 0 {
            shift_window_bitmap_in_place(output_bitmap, bit_shift, range_len);
        }
        Ok(())
    }

    /// Vectorized `= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn eq(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_eq(self.page, needle, self.ignore_ascii_case, scope, out)
        })
    }

    /// Vectorized `!= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_eq(self.page, needle, self.ignore_ascii_case, scope, out)?;
            invert_within_active(self.page, scope, out);
            Ok(())
        })
    }

    /// Vectorized `< bound` filter (unsigned byte lexicographic order).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn lt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Unbounded, Bound::Excluded(bound), output_bitmap)
    }

    /// Vectorized `<= bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn le(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Unbounded, Bound::Included(bound), output_bitmap)
    }

    /// Vectorized `> bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn gt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Excluded(bound), Bound::Unbounded, output_bitmap)
    }

    /// Vectorized `>= bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ge(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Included(bound), Bound::Unbounded, output_bitmap)
    }

    /// Vectorized range filter (`lower..upper` with inclusive, exclusive, or unbounded endpoints).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn between(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_between(self.page, lower, upper, scope, out)
        })
    }

    /// Vectorized `IN (needles...)` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn in_values(
        &self,
        needles: &[&[u8]],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_in_values(self.page, needles, self.ignore_ascii_case, scope, out)
        })
    }

    /// Vectorized `LIKE 'prefix%'` prefix filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn starts_with(
        &self,
        prefix: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_starts_with(self.page, prefix, self.ignore_ascii_case, scope, out)
        })
    }

    /// Vectorized `LIKE '%suffix'` suffix filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_ends_with(self.page, suffix, self.ignore_ascii_case, scope, out)
        })
    }

    /// Vectorized `LIKE '%needle%'` substring filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// Uses `NfaFilter` directly for `<= 16B` needles on `Direct + Symbol` residuals, and runs
    /// `NfaFilter` on the rarest 16B window as a compressed-domain prefilter for `> 16B` needles
    /// before verifying candidate rows.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn contains(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_contains(self.page, needle, self.ignore_ascii_case, scope, out)
        })
    }

    /// Vectorized SQL `LIKE` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn like(&self, pattern: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            if self.ignore_ascii_case {
                filter_like::<true>(self.page, pattern, scope, out)
            } else {
                filter_like::<false>(self.page, pattern, scope, out)
            }
        })
    }

    /// Vectorized `IS NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn is_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            let row_count = self.page.row_count() as usize;
            out.clear();
            out.resize(scope.out_words(), 0);
            let validity = self.page.page_validity();
            for (word_idx, dst) in scope.group_range().zip(out.iter_mut()) {
                let sel = scope.selected_word(word_idx);
                *dst = sel & !validity.word(word_idx, row_count);
            }
            Ok(())
        })
    }

    /// Vectorized `IS NOT NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn is_not_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scope, out| {
            filter_all_active_valid(self.page, scope, out)
        })
    }
}

// ================================================================================================
// Shared active-row, WholeDictionary, and Direct+Symbol verdict helpers
// ================================================================================================

/// Validated `start..end` row window plus optional caller `selection_mask` aligned to
/// `0..(end - start)`. Drives true `O(range.len())` scanning across all framed and dictionary
/// paths without allocating or zeroing full-page bitmaps.
#[derive(Clone, Copy)]
struct FilterScope<'a> {
    selection_mask: Option<&'a [u64]>,
    start: u32,
    end: u32,
}

impl<'a> FilterScope<'a> {
    #[inline(always)]
    const fn start_word(self) -> usize {
        (self.start as usize) >> BITMAP_WORD_SHIFT
    }

    #[inline(always)]
    const fn end_word(self) -> usize {
        (self.end as usize).div_ceil(BITMAP_WORD_BITS)
    }

    #[inline(always)]
    const fn group_range(self) -> Range<usize> {
        self.start_word()..self.end_word()
    }

    #[inline(always)]
    const fn out_words(self) -> usize {
        self.end_word() - self.start_word()
    }

    #[inline(always)]
    const fn with_aligned_mask<'b>(self, mask: &'b [u64]) -> FilterScope<'b> {
        FilterScope {
            selection_mask: Some(mask),
            start: self.start & !(u64::BITS - 1),
            end: self.end,
        }
    }

    /// Upper bound on active rows in this window (exact popcount for small masked windows `<= 4`
    /// words so small-page and sparse-mask heuristics stay tight).
    #[inline]
    fn max_active_rows(self) -> usize {
        let range_len = (self.end - self.start) as usize;
        let Some(m) = self.selection_mask else {
            return range_len;
        };
        let range_words = bitmap_words(range_len);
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
    fn selected_word(self, word_idx: usize) -> u64 {
        crate::util::bitmap::selected_range_word(
            self.selection_mask,
            self.start,
            self.end,
            word_idx,
        )
    }

    #[inline(always)]
    fn active_word(self, word_idx: usize, validity: PageValidity<'_>, row_count: usize) -> u64 {
        self.selected_word(word_idx) & validity.word(word_idx, row_count)
    }
}

/// Borrowed `Copy` context bundling a `FramedPage` with its validated [`FilterScope`].
#[derive(Clone, Copy)]
struct FramedScan<'a> {
    fp: FramedPage<'a>,
    scope: FilterScope<'a>,
}

impl<'a> FramedScan<'a> {
    #[inline(always)]
    const fn new(fp: FramedPage<'a>, scope: FilterScope<'a>) -> Self {
        Self { fp, scope }
    }

    #[inline(always)]
    const fn start_word(self) -> usize {
        self.scope.start_word()
    }

    #[inline(always)]
    const fn group_count(self) -> usize {
        self.scope.out_words()
    }

    #[inline(always)]
    const fn row_range(self) -> (u32, u32) {
        (self.scope.start, self.scope.end)
    }

    #[inline(always)]
    fn max_active_rows(self) -> usize {
        self.scope.max_active_rows()
    }

    #[inline(always)]
    fn groups(self, out: &mut [u64]) -> impl Iterator<Item = (usize, &mut u64)> {
        self.scope.group_range().zip(out.iter_mut())
    }

    #[inline(always)]
    fn active_word(self, word_idx: usize) -> u64 {
        self.scope
            .active_word(word_idx, self.fp.validity(), self.fp.num_rows() as usize)
    }

    #[inline]
    fn fill_all_active(self, out: &mut [u64]) {
        for (g, out_word) in self.groups(out) {
            *out_word = self.active_word(g);
        }
    }
}

fn filter_all_active_valid(
    page: FrsePage<'_>,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    let row_count = page.row_count() as usize;
    let validity = page.page_validity();
    for (word_idx, dst) in scope.group_range().zip(out.iter_mut()) {
        *dst = scope.active_word(word_idx, validity, row_count);
    }
    Ok(())
}

fn invert_within_active(page: FrsePage<'_>, scope: FilterScope<'_>, out: &mut [u64]) {
    let row_count = page.row_count() as usize;
    let validity = page.page_validity();
    for (word_idx, dst) in scope.group_range().zip(out.iter_mut()) {
        *dst = scope.active_word(word_idx, validity, row_count) & !*dst;
    }
}

#[inline]
fn prepare_output(page: FrsePage<'_>, scope: FilterScope<'_>, out: &mut Vec<u64>) -> bool {
    out.clear();
    out.resize(scope.out_words(), 0);
    scope.start < scope.end && !page.all_null()
}

/// Open `MiniBlockIdsView` + `ActiveRows` for a `WholeDictionary` page and project matching IDs.
fn project_whole_dict(
    wd: WholeDictPage<'_>,
    scope: FilterScope<'_>,
    project: impl FnOnce(MiniBlockIdsView<'_>, ActiveRows<'_>),
) -> Result<(), FrseError> {
    let ids = wd.ids_view()?;
    let active = ActiveRows::new(
        scope.selection_mask,
        wd.page.validity_bitmap(),
        wd.page.row_count(),
        scope.start..scope.end,
    )?;
    project(ids, active);
    Ok(())
}

/// Evaluate a filter on `WholeDictionary`'s embedded `Framed` `DICT_PAGE` to produce matching
/// dictionary IDs, then project those hits through `MiniBlockIdsView`.
fn filter_whole_dict_delegated(
    wd: WholeDictPage<'_>,
    scope: FilterScope<'_>,
    out: &mut [u64],
    eval_dict: impl FnOnce(PageFilter<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    with_query_scratch(
        |s| &s.dict_hits,
        |hit_bits| {
            eval_dict(wd.dict_page().filter(), hit_bits)?;
            if hit_bits.iter().all(|&w| w == 0) {
                return Ok(());
            }
            project_whole_dict(wd, scope, |ids, active| {
                ids.filter_hit_set(hit_bits, active, out);
            })
        },
    )
}

#[derive(Clone, Copy)]
enum TokenProbe {
    First,
    Last,
}

#[inline]
fn any_active_row_matches_len(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    mut pred: impl FnMut(u32) -> bool,
) -> bool {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for g in scan.scope.group_range() {
        let mut active = scan.active_word(g);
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

#[inline(always)]
fn filter_active_by_len_range(
    mut active: u64,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    len_range: LenRange,
) -> u64 {
    if len_range.min == 0 && len_range.max_incl == u32::MAX {
        return active;
    }
    let mut cand = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        if len_range.matches(rlen_buf[lane]) {
            cand |= 1u64 << lane;
        }
    }
    cand
}

fn scan_direct_symbol_verdicts(
    scan: FramedScan<'_>,
    out: &mut [u64],
    (probe, allow_all_reject_skip, len_range): (TokenProbe, bool, LenRange),
    build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
    mut precheck: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> Option<bool>,
    mut check_undecided: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> bool,
) -> Result<(), FrseError> {
    let ResidualLayout::Symbol {
        symbol_table,
        payload,
    } = scan.fp.layout.residuals
    else {
        unreachable!("scan_direct_symbol_verdicts requires ResidualLayout::Symbol");
    };
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let max_active = scan.max_active_rows();
    scan.fp.with_symbol_table(symbol_table, |table| {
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
                for (g, out_word) in scan.groups(out) {
                    let active = scan.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let _ = lens.unpack_group(g, &mut rlen_buf);
                    let mut cand = filter_active_by_len_range(active, &rlen_buf, len_range);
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
                        let matched = match precheck(table, sym_view.stream, rlen, toks.clone()) {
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

#[inline(always)]
fn cmp_matches_bounds(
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
fn bytes_eq(a: &[u8], b: &[u8], ignore_ascii_case: bool) -> bool {
    if ignore_ascii_case {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[inline]
fn bytes_contains(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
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

fn filter_framed_by_row_len(
    scan: FramedScan<'_>,
    out: &mut [u64],
    mut pred: impl FnMut(u32) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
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

fn filter_framed_nonempty_active(scan: FramedScan<'_>, out: &mut [u64]) -> Result<(), FrseError> {
    if scan.fp.layout.const_prefix.is_some() && !scan.fp.layout.header.const_prefix_allows_empty() {
        scan.fill_all_active(out);
        return Ok(());
    }
    filter_framed_by_row_len(scan, out, |rlen| rlen > 0)
}

fn shift_window_bitmap_in_place(bitmap: &mut Vec<u64>, bit_shift: usize, range_len: usize) {
    let out_words = bitmap_words(range_len);
    let src_len = bitmap.len();
    for i in 0..out_words {
        let lo = bitmap[i] >> bit_shift;
        let hi = if i + 1 < src_len {
            bitmap[i + 1] << (BITMAP_WORD_BITS - bit_shift)
        } else {
            0
        };
        bitmap[i] = lo | hi;
    }
    bitmap.truncate(out_words);
    let tail_bits = range_len & BITMAP_WORD_MASK;
    if tail_bits != 0 {
        bitmap[out_words - 1] &= word_tail_mask(tail_bits);
    }
}
