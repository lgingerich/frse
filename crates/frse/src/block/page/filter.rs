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
use crate::block::DELTA16_GROUP_SIZE;
use crate::block::layout::ResidualLayout;
use crate::block::like::{CompiledLikeMatcher, LikePattern, LikePreFilter};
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
    symbol_early_exit_ends_with_ignore_ascii_case, symbol_early_exit_eq,
    symbol_early_exit_eq_ignore_ascii_case, symbol_early_exit_lcp, symbol_early_exit_starts_with,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::errors::FrseError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, set_bit, word_tail_mask,
};
use crate::util::bytes::{
    NEEDLE_HASH_SET_MIN, NeedleSet, PackedNeedleSet, PrefixNeedleIndex, PreparedSubstring,
    next_prefix_upper_bound, pack_head16,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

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
    /// `NfaFilter` on `needle[..16]` as a compressed-domain prefilter for `> 16B` needles before
    /// verifying candidate rows.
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
        let start_word = self.start_word();
        let end_word = self.end_word();
        let lo_mask = if word_idx == start_word {
            u64::MAX << (self.start & (u64::BITS - 1))
        } else {
            u64::MAX
        };
        let end_rem = (self.end as usize) & BITMAP_WORD_MASK;
        let hi_mask = if word_idx + 1 == end_word && end_rem != 0 {
            word_tail_mask(end_rem)
        } else {
            u64::MAX
        };
        let range_bits = lo_mask & hi_mask;
        let Some(m) = self.selection_mask else {
            return range_bits;
        };
        let rel = word_idx - start_word;
        let bit_shift = (self.start as usize) & BITMAP_WORD_MASK;
        if bit_shift == 0 {
            return range_bits & m[rel];
        }
        let range_words = bitmap_words((self.end - self.start) as usize);
        let lo = if rel < range_words {
            m[rel] << bit_shift
        } else {
            0
        };
        let hi = if rel > 0 {
            m[rel - 1] >> (BITMAP_WORD_BITS - bit_shift)
        } else {
            0
        };
        range_bits & (lo | hi)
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

// ================================================================================================
// Equality (`eq` exact & ASCII CI)
// ================================================================================================

fn filter_eq(
    page: FrsePage<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    // ASCII case folding only maps `A-Z <-> a-z` (`<= 0x7F`), so a non-ASCII byte can never match
    // any byte of an all-ASCII page under either exact or ASCII case-insensitive comparison.
    if page.is_ascii() && !needle.is_ascii() {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) if !ignore_ascii_case => {
            let Ok(target_id) = sorted_binary_search(wd.dict_page(), needle)? else {
                return Ok(());
            };
            project_whole_dict(wd, scope, |ids, active| {
                ids.filter_id_eq(target_id, active, out);
            })
        }
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.ignore_ascii_case().eq(needle, hits)
        }),
        PageKind::Framed(fp) => {
            filter_eq_framed(FramedScan::new(fp, scope), needle, ignore_ascii_case, out)
        }
    }
}

fn filter_eq_direct_symbol(
    scan: FramedScan<'_>,
    target_len: u32,
    body_needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    scan_direct_symbol_verdicts(
        scan,
        out,
        (TokenProbe::First, true, LenRange::exact(target_len)),
        |t, v| {
            let _ = if ignore_ascii_case {
                t.build_eq_ignore_ascii_case_verdicts(body_needle, v)
            } else {
                t.build_eq_verdicts(body_needle, v)
            };
        },
        |_, _, _, _| None,
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_eq_ignore_ascii_case(t, s, toks, body_needle)
            } else {
                symbol_early_exit_eq(t, s, toks, body_needle)
            }
        },
    )
}

fn filter_eq_direct_residual(
    scan: FramedScan<'_>,
    target_len: u32,
    (needle, body_needle): (&[u8], &[u8]),
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<bool, FrseError> {
    match scan.fp.layout.residuals {
        ResidualLayout::Symbol { .. } => {
            filter_eq_direct_symbol(scan, target_len, body_needle, ignore_ascii_case, out)?;
        }
        ResidualLayout::Radix { .. } if scan.fp.layout.radix_multi_prefix().is_some() => {
            filter_eq_radix_multi_prefix(scan, needle, ignore_ascii_case, out)?;
        }
        ResidualLayout::Radix { .. } => {
            filter_eq_direct_radix(scan, target_len, body_needle, ignore_ascii_case, out)?;
        }
        ResidualLayout::RowLz { payload } => {
            filter_eq_direct_row_lz(
                scan,
                payload,
                target_len,
                body_needle,
                ignore_ascii_case,
                out,
            )?;
        }
        ResidualLayout::Empty | ResidualLayout::Raw { .. } => return Ok(false),
    }
    Ok(true)
}

fn filter_eq_framed(
    scan: FramedScan<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    if needle.is_empty() {
        if !cp.is_empty() && !scan.fp.layout.header.const_prefix_allows_empty() {
            return Ok(());
        }
        return filter_framed_by_row_len(scan, out, |rlen| rlen == 0);
    }
    let Ok(target_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let lens = scan.fp.row_lens()?;
    if lens.constant_value().is_some_and(|c| c != target_len) {
        return Ok(());
    }
    if scan.group_count() <= 4 && !any_active_row_matches_len(scan, lens, |rlen| rlen == target_len)
    {
        return Ok(());
    }
    let body_needle = if cp.is_empty() {
        needle
    } else if needle.len() < cp.len() || !bytes_eq(&needle[..cp.len()], cp, ignore_ascii_case) {
        return Ok(());
    } else if needle.len() == cp.len() {
        return filter_framed_by_row_len(scan, out, |rlen| rlen == target_len);
    } else {
        &needle[cp.len()..]
    };

    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if delta16_supports_lcp_scan(scan.fp.layout.residuals) {
            return dispatch_prefix_delta16(
                scan,
                plens,
                LenRange::exact(target_len),
                body_needle,
                ignore_ascii_case,
                out,
            );
        }
    } else if filter_eq_direct_residual(
        scan,
        target_len,
        (needle, body_needle),
        ignore_ascii_case,
        out,
    )? {
        return Ok(());
    }
    if ignore_ascii_case {
        filter_framed_rows(scan, out, LenRange::exact(target_len), |row| {
            row.eq_ignore_ascii_case(needle)
        })
    } else if needle.len() >= 8 {
        let head = u64::from_ne_bytes([
            needle[0], needle[1], needle[2], needle[3], needle[4], needle[5], needle[6], needle[7],
        ]);
        filter_framed_rows(scan, out, LenRange::exact(target_len), |row| {
            let rhead = u64::from_ne_bytes([
                row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
            ]);
            rhead == head && row[8..] == needle[8..]
        })
    } else {
        filter_framed_rows(scan, out, LenRange::exact(target_len), |row| row == needle)
    }
}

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
fn matches_bounds(slice: &[u8], lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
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

fn filter_between(
    page: FrsePage<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) || is_empty_range(lower, upper) {
        return Ok(());
    }
    match page.kind() {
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
            project_whole_dict(wd, scope, |ids, active| {
                ids.filter_id_range(start..end, active, out);
            })
        }
        PageKind::Framed(fp) => {
            filter_between_framed(FramedScan::new(fp, scope), lower, upper, out)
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

fn filter_between_two_sided_direct_symbol(
    scan: FramedScan<'_>,
    (lo_bytes, lo_incl): (&[u8], bool),
    (hi_bytes, hi_incl): (&[u8], bool),
    (empty_matches, exact_cp_matches): (bool, bool),
    out: &mut [u64],
) -> Result<(), FrseError> {
    let ResidualLayout::Symbol {
        symbol_table,
        payload,
    } = scan.fp.layout.residuals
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
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let max_active = scan.max_active_rows();
    let meta = (scan.fp.cp_len(), empty_matches, exact_cp_matches);
    scan.fp.with_symbol_table(symbol_table, |table| {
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
                for (g, out_word) in scan.groups(out) {
                    let mut active = scan.active_word(g);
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
    scan: FramedScan<'_>,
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
        return filter_between_two_sided_direct_symbol(
            scan,
            lo_spec,
            hi_spec,
            (empty_matches, exact_cp_matches),
            out,
        );
    }
    let cp_len_u32 = scan.fp.cp_len();
    scan_direct_symbol_verdicts(
        scan,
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

fn filter_between_framed(
    scan: FramedScan<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if scan.fp.layout.radix_multi_prefix().is_some()
        && matches!(scan.fp.layout.residuals, ResidualLayout::Radix { .. })
    {
        return filter_between_radix_multi_prefix(scan, lower, upper, out);
    }
    let cp = scan.fp.const_prefix();
    let empty_matches = matches_bounds(b"", lower, upper);
    let (body_lower, body_upper) = if cp.is_empty() {
        (lower, upper)
    } else {
        let allows_empty = scan.fp.layout.header.const_prefix_allows_empty();
        let Some(bounds) = strip_prefix_from_bounds(cp, lower, upper) else {
            if empty_matches && allows_empty {
                return filter_framed_by_row_len(scan, out, |rlen| rlen == 0);
            }
            return Ok(());
        };
        if matches!(bounds, (Bound::Unbounded, Bound::Unbounded)) {
            if empty_matches || !allows_empty {
                scan.fill_all_active(out);
                return Ok(());
            }
            return filter_framed_nonempty_active(scan, out);
        }
        bounds
    };

    let exact_cp_matches = !cp.is_empty() && matches_bounds(cp, lower, upper);
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if delta16_supports_lcp_scan(scan.fp.layout.residuals) {
            return filter_between_delta16(
                scan,
                plens,
                (body_lower, body_upper),
                (empty_matches, exact_cp_matches),
                out,
            );
        }
    } else {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return filter_between_direct_symbol(
                    scan,
                    (body_lower, body_upper),
                    (empty_matches, exact_cp_matches),
                    out,
                );
            }
            ResidualLayout::Radix { .. } => {
                return filter_between_direct_radix(
                    scan,
                    (body_lower, body_upper),
                    (empty_matches, exact_cp_matches),
                    out,
                );
            }
            ResidualLayout::RowLz { payload } => {
                return filter_between_direct_row_lz(
                    scan,
                    payload,
                    (body_lower, body_upper),
                    (empty_matches, exact_cp_matches),
                    out,
                );
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => {}
        }
    }
    filter_between_rows(scan, lower, upper, out)
}

fn filter_between_rows(
    scan: FramedScan<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let (fast_lo, fast_hi) = (FastBound::from_bound(lower), FastBound::from_bound(upper));
    filter_framed_rows(scan, out, LenRange::ANY, |row| {
        fast_lo.matches_lower(row) && fast_hi.matches_upper(row)
    })
}

#[inline]
fn symbol_matches_bounds(
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => {
            symbol_early_exit_compare(table, stream, toks.clone(), lo) != Ordering::Less
        }
        Bound::Excluded(lo) => {
            symbol_early_exit_compare(table, stream, toks.clone(), lo) == Ordering::Greater
        }
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => {
                symbol_early_exit_compare(table, stream, toks, hi) != Ordering::Greater
            }
            Bound::Excluded(hi) => {
                symbol_early_exit_compare(table, stream, toks, hi) == Ordering::Less
            }
        }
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

// ================================================================================================
// IN values
// ================================================================================================

fn filter_in_values(
    page: FrsePage<'_>,
    needles: &[&[u8]],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) || needles.is_empty() {
        return Ok(());
    }
    if needles.len() == 1 {
        return filter_eq(page, needles[0], ignore_ascii_case, scope, out);
    }
    match page.kind() {
        PageKind::WholeDict(wd) if !ignore_ascii_case => {
            let dict_count = wd.dict_count() as usize;
            if dict_count == 0 {
                return Ok(());
            }
            // Binary-searching `K` needles against a sorted dictionary costs `~K * ceil(log2(D))`
            // row compares, whereas hashing `needles` and scanning `D` entries once costs `~D`.
            // Switch to a single dict-page pass once `K * bit_len(D) > 2 * D`.
            let bsearch_work = needles
                .len()
                .saturating_mul((usize::BITS - dict_count.leading_zeros()) as usize);
            if needles.len() >= NEEDLE_HASH_SET_MIN && bsearch_work > dict_count.saturating_mul(2) {
                return filter_whole_dict_delegated(wd, scope, out, |f, hits| {
                    f.in_values(needles, hits)
                });
            }
            let dict_page = wd.dict_page();
            let mut hit_bits = vec![0u64; bitmap_words(dict_count)];
            let mut any = false;
            for &needle in needles {
                if let Ok(id) = sorted_binary_search(dict_page, needle)? {
                    set_bit(&mut hit_bits, id as usize);
                    any = true;
                }
            }
            if !any {
                return Ok(());
            }
            project_whole_dict(wd, scope, |ids, active| {
                ids.filter_hit_set(&hit_bits, active, out);
            })
        }
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.ignore_ascii_case().in_values(needles, hits)
        }),
        PageKind::Framed(fp) => {
            let scan = FramedScan::new(fp, scope);
            if ignore_ascii_case {
                filter_in_values_framed::<true>(scan, needles, out)
            } else {
                filter_in_values_framed::<false>(scan, needles, out)
            }
        }
    }
}

fn filter_in_values_framed<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = scan.fp.layout.residuals
        {
            return filter_in_delta16_symbol::<IGNORE_ASCII_CASE>(
                scan,
                (symbol_table, payload),
                plens,
                needles,
                out,
            );
        }
    } else {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return filter_in_direct_symbol::<IGNORE_ASCII_CASE>(scan, needles, out);
            }
            ResidualLayout::Radix { .. } if scan.fp.layout.radix_multi_prefix().is_some() => {
                return filter_in_radix_multi_prefix::<IGNORE_ASCII_CASE>(scan, needles, out);
            }
            ResidualLayout::Radix { .. } => {
                return filter_in_direct_radix::<IGNORE_ASCII_CASE>(scan, needles, out);
            }
            ResidualLayout::RowLz { payload } => {
                return filter_in_direct_row_lz::<IGNORE_ASCII_CASE>(scan, payload, needles, out);
            }
            _ => {}
        }
    }
    let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
    let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) else {
        return Ok(());
    };
    filter_framed_rows(scan, out, len_range, |row| set.contains(row))
}

fn strip_in_body_needles<'n, const IGNORE_ASCII_CASE: bool>(
    fp: FramedPage<'_>,
    needles: &'n [&'n [u8]],
) -> (bool, bool, Vec<&'n [u8]>) {
    let cp = fp.const_prefix();
    let has_empty = (cp.is_empty() || fp.layout.header.const_prefix_allows_empty())
        && needles.iter().any(|n| n.is_empty());
    let has_exact_cp = !cp.is_empty()
        && needles
            .iter()
            .any(|&n| n.len() == cp.len() && bytes_eq(n, cp, IGNORE_ASCII_CASE));
    let stripped = if cp.is_empty() {
        Vec::new()
    } else {
        needles
            .iter()
            .filter(|&&n| n.len() > cp.len() && bytes_eq(&n[..cp.len()], cp, IGNORE_ASCII_CASE))
            .map(|&n| &n[cp.len()..])
            .collect()
    };
    (has_empty, has_exact_cp, stripped)
}

#[inline]
fn symbol_eq_case<const IGNORE_ASCII_CASE: bool>(
    t: &SymbolTable,
    s: &[u8],
    toks: Range<usize>,
    bn: &[u8],
) -> bool {
    if IGNORE_ASCII_CASE {
        symbol_early_exit_eq_ignore_ascii_case(t, s, toks, bn)
    } else {
        symbol_early_exit_eq(t, s, toks, bn)
    }
}

/// Build `Direct + Symbol` last-token suffix verdicts for `IN` lists; returns `true` when every
/// symbol is `Verdict::Reject` (proving no non-empty body can match).
fn build_in_symbol_tail_verdicts<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    body_needles: &[&[u8]],
    tail_verdicts: &mut Vec<Verdict>,
) -> bool {
    let ResidualLayout::Symbol { symbol_table, .. } = scan.fp.layout.residuals else {
        return false;
    };
    let tails = NeedleTails::new::<IGNORE_ASCII_CASE>(body_needles);
    let max_active = scan.max_active_rows();
    scan.fp.with_symbol_table(symbol_table, |table| {
        if max_active.saturating_mul(2) < usize::from(table.symbol_count()) {
            return false;
        }
        let tv = if IGNORE_ASCII_CASE {
            table.build_in_suffix_ignore_ascii_case_verdicts(&tails, tail_verdicts)
        } else {
            table.build_in_suffix_verdicts(&tails, tail_verdicts)
        };
        tv.iter().all(|&x| x == Verdict::Reject)
    })
}

#[inline]
fn eval_in_direct_symbol_row<const IGNORE_ASCII_CASE: bool>(
    (t, s, blen_u32, toks): (&SymbolTable, &[u8], u32, Range<usize>),
    body_needles: &[&[u8]],
    index: &PrefixNeedleIndex<'_, IGNORE_ASCII_CASE>,
    full_set: Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
    (head_buf, row_buf): (&mut [u8; 32], &mut Vec<u8>),
) -> bool {
    let blen = blen_u32 as usize;
    if let Some(set) = full_set {
        let pad = usize::from(PHRASE_LEN_MAX);
        if row_buf.len() < blen + pad {
            row_buf.resize(blen + pad, 0);
        }
        let _ = t.decode_random_access_tokens::<false>(s, toks, &mut row_buf[..blen + pad]);
        return set.contains(&row_buf[..blen]);
    }
    if !index.is_hashed() {
        return body_needles.iter().any(|&bn| {
            bn.len() == blen && symbol_eq_case::<IGNORE_ASCII_CASE>(t, s, toks.clone(), bn)
        });
    }
    let prefix_len = blen.min(16);
    let _ = t.decode_prefix_exact(s, toks.clone(), &mut head_buf[..prefix_len + 16]);
    let head16 = pack_head16::<IGNORE_ASCII_CASE>(&head_buf[..prefix_len]);
    index.probe_head16(head16, blen_u32, |bn| {
        symbol_eq_case::<IGNORE_ASCII_CASE>(t, s, toks.clone(), bn)
    })
}

fn filter_in_direct_symbol<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    let cp_len_u32 = scan.fp.cp_len();
    let (has_empty, has_exact_cp, stripped) =
        strip_in_body_needles::<IGNORE_ASCII_CASE>(scan.fp, needles);
    let body_needles: &[&[u8]] = if cp.is_empty() { needles } else { &stripped };
    if !cp.is_empty() && body_needles.is_empty() {
        if !has_empty && !has_exact_cp {
            return Ok(());
        }
        return filter_framed_by_row_len(scan, out, |rlen| {
            (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len_u32)
        });
    }
    let index = PrefixNeedleIndex::<IGNORE_ASCII_CASE>::new(body_needles);
    let full_set = index
        .has_colliding_heads()
        .then(|| NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles));
    let heads = NeedleHeads::new::<IGNORE_ASCII_CASE>(body_needles);
    let mut tail_verdicts = Vec::new();
    if build_in_symbol_tail_verdicts::<IGNORE_ASCII_CASE>(scan, body_needles, &mut tail_verdicts)
        && !has_empty
        && !has_exact_cp
    {
        return Ok(());
    }
    let (mut head_buf, mut row_buf) = ([0u8; 32], Vec::new());
    scan_direct_symbol_verdicts(
        scan,
        out,
        (
            TokenProbe::First,
            !has_empty && !has_exact_cp,
            LenRange::ANY,
        ),
        |t, v| {
            let _ = if IGNORE_ASCII_CASE {
                t.build_in_ignore_ascii_case_verdicts(&heads, v)
            } else {
                t.build_in_verdicts(&heads, v)
            };
        },
        |_, _, rlen, _| {
            if rlen == 0 {
                Some(has_empty)
            } else if cp_len_u32 > 0 && rlen == cp_len_u32 {
                Some(has_exact_cp)
            } else if rlen < cp_len_u32 || !index.may_match_len((rlen - cp_len_u32) as usize) {
                Some(false)
            } else {
                None
            }
        },
        |t, s, rlen, toks| {
            if !tail_verdicts.is_empty()
                && tail_verdicts[t.token_at(s, toks.end - 1)] == Verdict::Reject
            {
                return false;
            }
            eval_in_direct_symbol_row(
                (t, s, rlen - cp_len_u32, toks),
                body_needles,
                &index,
                full_set.as_ref(),
                (&mut head_buf, &mut row_buf),
            )
        },
    )
}

fn in_needles_len_range(
    cp_len: u32,
    has_empty: bool,
    has_exact_cp: bool,
    body_needles: &[&[u8]],
) -> Option<LenRange> {
    if has_empty {
        return Some(LenRange::ANY);
    }
    let (mut min_r, mut max_r) = (u32::MAX, 0u32);
    if has_exact_cp {
        min_r = min_r.min(cp_len);
        max_r = max_r.max(cp_len);
    }
    for &bn in body_needles {
        if let Ok(blen) = u32::try_from(bn.len())
            && let Some(rlen) = cp_len.checked_add(blen)
        {
            min_r = min_r.min(rlen);
            max_r = max_r.max(rlen);
        }
    }
    (min_r <= max_r).then_some(LenRange {
        min: min_r,
        max_incl: max_r,
    })
}

fn filter_in_direct_row_lz<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    payload: crate::block::layout::SectionSpan,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    let cp_len_u32 = scan.fp.cp_len();
    let (has_empty, has_exact_cp, stripped) =
        strip_in_body_needles::<IGNORE_ASCII_CASE>(scan.fp, needles);
    let body_needles: &[&[u8]] = if cp.is_empty() { needles } else { &stripped };
    if !cp.is_empty() && body_needles.is_empty() {
        if !has_empty && !has_exact_cp {
            return Ok(());
        }
        return filter_framed_by_row_len(scan, out, |rlen| {
            (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len_u32)
        });
    }
    let Some(len_range) = in_needles_len_range(cp_len_u32, has_empty, has_exact_cp, body_needles)
    else {
        return Ok(());
    };
    let index = PrefixNeedleIndex::<IGNORE_ASCII_CASE>::new(body_needles);
    let full_set = (!index.is_hashed()).then(|| NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles));
    let mut head_buf = [0u8; 16];
    let mut row_buf = Vec::new();
    scan_direct_row_lz_groups(scan, payload, len_range, out, |dict, comp, rlen| {
        if rlen == 0 {
            return has_empty;
        }
        if cp_len_u32 > 0 && rlen == cp_len_u32 {
            return has_exact_cp;
        }
        if rlen < cp_len_u32 {
            return false;
        }
        let blen_u32 = rlen - cp_len_u32;
        let blen = blen_u32 as usize;
        if !index.may_match_len(blen) {
            return false;
        }
        if let Some(ref set) = full_set {
            row_buf.resize(blen, 0);
            decode_row_lz(dict, comp, &mut row_buf[..blen]);
            return set.contains(&row_buf[..blen]);
        }
        let prefix_len = blen.min(16);
        let _ = decode_row_lz_prefix(dict, comp, &mut head_buf[..prefix_len]);
        let head16 = pack_head16::<IGNORE_ASCII_CASE>(&head_buf[..prefix_len]);
        index.probe_head16(head16, blen_u32, |bn| {
            row_buf.resize(blen, 0);
            decode_row_lz(dict, comp, &mut row_buf[..blen]);
            bytes_eq(&row_buf[..blen], bn, IGNORE_ASCII_CASE)
        })
    })
}

fn build_packed_radix_needle_set<const IGNORE_ASCII_CASE: bool>(
    meta: &ParsedRadixMeta,
    cp_len: u32,
    body_needles: &[&[u8]],
) -> Option<PackedNeedleSet> {
    let mut packed_buf = Vec::new();
    let mut entries = Vec::with_capacity(body_needles.len());
    let mut tmp = Vec::new();
    for &bn in body_needles {
        if bn.is_empty() {
            continue;
        }
        let Ok(bn_len_u32) = u32::try_from(bn.len()) else {
            continue;
        };
        let Some(rlen) = cp_len.checked_add(bn_len_u32) else {
            continue;
        };
        let packed = if IGNORE_ASCII_CASE {
            match try_pack_radix_eq_needle_ci(meta, bn, &mut tmp) {
                TryPackCi::Packed => true,
                TryPackCi::Impossible => false,
                TryPackCi::AmbiguousCase => return None,
            }
        } else {
            try_pack_radix_eq_needle(meta, bn, &mut tmp)
        };
        if packed {
            let start = u32::try_from(packed_buf.len()).ok()?;
            packed_buf.extend_from_slice(&tmp);
            let end = u32::try_from(packed_buf.len()).ok()?;
            entries.push((start, end, rlen));
        }
    }
    Some(PackedNeedleSet::new(packed_buf, entries))
}

fn scan_in_direct_radix_const_len(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (const_len, cp_len): (u32, u32),
    packed_set: &PackedNeedleSet,
    out: &mut [u64],
) {
    if !packed_set.may_match_rlen(const_len) {
        return;
    }
    let step = ctx
        .meta
        .packed_len_for_clean_row((const_len - cp_len) as usize);
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut bits = 0u64;
        if active == u64::MAX {
            for lane in 0..PACKED_GROUP_SIZE {
                let s = base + lane * step;
                if packed_set.contains(const_len, &payload[s..s + step]) {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                if packed_set.contains(const_len, &payload[s..s + step]) {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

fn scan_in_direct_radix_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    (cp_len, has_empty, has_exact_cp): (u32, bool, bool),
    packed_set: &PackedNeedleSet,
    out: &mut [u64],
) {
    if ctx.exceptions.is_none()
        && matches!(ctx.validity, super::PageValidity::AllValid)
        && let Some(const_len) = lens.constant_value()
        && const_len > cp_len
    {
        scan_in_direct_radix_const_len(scan, ctx, (const_len, cp_len), packed_set, out);
        return;
    }
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut cand = scan.active_word(g);
        if cand == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut bits = 0u64;
        let mut check_packed = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let rlen = rlen_buf[lane];
            if rlen == 0 {
                if has_empty {
                    bits |= 1u64 << lane;
                }
            } else if cp_len > 0 && rlen == cp_len {
                if has_exact_cp {
                    bits |= 1u64 << lane;
                }
            } else if packed_set.may_match_rlen(rlen) {
                check_packed |= 1u64 << lane;
            }
        }
        if check_packed != 0 {
            if cp_len == 0 {
                compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
            } else {
                fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            }
            while check_packed != 0 {
                let lane = check_packed.trailing_zeros() as usize;
                check_packed &= check_packed - 1;
                let (ps, pe) = spans[lane];
                if ps < pe
                    && packed_set.contains(
                        rlen_buf[lane],
                        &ctx.radix_view.payload[ps as usize..pe as usize],
                    )
                {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

fn filter_in_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    let cp_len = scan.fp.cp_len();
    let (has_empty, has_exact_cp, stripped) =
        strip_in_body_needles::<IGNORE_ASCII_CASE>(scan.fp, needles);
    let body_needles: &[&[u8]] = if cp.is_empty() { needles } else { &stripped };
    if !cp.is_empty() && body_needles.is_empty() {
        if !has_empty && !has_exact_cp {
            return Ok(());
        }
        return filter_framed_by_row_len(scan, out, |rlen| {
            (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len)
        });
    }
    let lens = scan.fp.row_lens()?;
    let fallback = scan.fp.with_radix_ctx(|ctx| {
        let Some(packed_set) =
            build_packed_radix_needle_set::<IGNORE_ASCII_CASE>(ctx.meta, cp_len, body_needles)
        else {
            return true;
        };
        if !packed_set.is_empty() || has_empty || has_exact_cp {
            scan_in_direct_radix_groups(
                scan,
                ctx,
                lens,
                (cp_len, has_empty, has_exact_cp),
                &packed_set,
                out,
            );
        }
        if ctx.exceptions.is_some() {
            let raw_set = NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles);
            patch_page_exceptions(scan, ctx.exceptions, out, |raw| raw_set.contains(raw));
        }
        false
    })?;
    if fallback {
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
        if let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) {
            filter_framed_rows(scan, out, len_range, |row| set.contains(row))?;
        }
    }
    Ok(())
}

/// Fast padded `Delta16 + Symbol` quarter scan using `decode_random_access_tokens::<false>`
/// (16B wild copies with `PHRASE_LEN_MAX` scratch headroom and zero per-row zero-fill).
#[inline]
fn scan_delta16_symbol_padded(
    (cand, glen, cp): (u64, usize, &[u8]),
    (table, stream): (&SymbolTable, &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    row_buf: &mut Vec<u8>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u64 {
    let cp_len = cp.len();
    let pad = usize::from(PHRASE_LEN_MAX);
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_cand = u16::try_from((cand >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        if row_buf.len() < cp_len + pad {
            row_buf.resize(cp_len + pad, 0);
        }
        if cp_len > 0 {
            row_buf[..cp_len].copy_from_slice(cp);
        }
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane] as usize;
            let is_cand = ((q_cand >> off) & 1) != 0;
            if rlen == 0 {
                if is_cand && pred(b"") {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if rlen == cp_len {
                if is_cand && pred(cp) {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if row_buf.len() < rlen + pad {
                row_buf.resize(rlen + pad, 0);
            }
            let dst_start = cp_len + gbuf.plens[lane] as usize;
            let _ = table.decode_random_access_tokens::<false>(
                stream,
                tok_offs[lane]..tok_offs[lane + 1],
                &mut row_buf[dst_start..rlen + pad],
            );
            if is_cand && pred(&row_buf[..rlen]) {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

/// Evaluate one 16-row `Delta16` quarter from pre-decoded `suf_scratch` by chaining `row_buf`
/// in-place in L1 cache, returning `(quarter_bits, consumed_suffix_bytes)`.
#[inline]
fn eval_delta16_tile_quarter<P: FnMut(&[u8]) -> bool>(
    (q_active, cp, len_range): (u16, &[u8], LenRange),
    (rlens, plens, suf_bytes): (&[u32], &[u32], &[u8]),
    row_buf: &mut Vec<u8>,
    pred: &mut P,
) -> (u16, usize) {
    let cp_len = cp.len();
    let cp_len_u32 = crate::util::narrow(cp_len);
    let q_cand = if len_range.is_any() || q_active == 0 {
        q_active
    } else {
        let mut mask = q_active;
        let mut cand = 0u16;
        while mask != 0 {
            let off = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if len_range.matches(rlens[off]) {
                cand |= 1u16 << off;
            }
        }
        cand
    };
    if q_cand == 0 {
        return (
            0,
            super::decode::delta16_slice_suffix_bytes(rlens, plens, cp_len_u32),
        );
    }
    let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
    if row_buf.len() < cp_len {
        row_buf.resize(cp_len, 0);
    }
    if cp_len > 0 {
        row_buf[..cp_len].copy_from_slice(cp);
    }
    let mut suf_off = 0usize;
    let mut bits = 0u16;
    for off in 0..=last_off {
        let rlen = rlens[off] as usize;
        let is_cand = ((q_cand >> off) & 1) != 0;
        if rlen == 0 {
            if is_cand && pred(b"") {
                bits |= 1u16 << off;
            }
            continue;
        }
        if rlen == cp_len {
            if is_cand && pred(cp) {
                bits |= 1u16 << off;
            }
            continue;
        }
        let keep = cp_len + plens[off] as usize;
        let res_len = rlen - keep;
        if row_buf.len() < rlen {
            row_buf.resize(rlen, 0);
        }
        row_buf[keep..rlen].copy_from_slice(&suf_bytes[suf_off..suf_off + res_len]);
        suf_off += res_len;
        if is_cand && pred(&row_buf[..rlen]) {
            bits |= 1u16 << off;
        }
    }
    if last_off + 1 < rlens.len() {
        suf_off += super::decode::delta16_slice_suffix_bytes(
            &rlens[last_off + 1..],
            &plens[last_off + 1..],
            cp_len_u32,
        );
    }
    (bits, suf_off)
}

fn eval_delta16_tile_groups<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    (row, next_row, g_range_start): (usize, usize, usize),
    (cp, len_range): (&[u8], LenRange),
    (tile_rlens, tile_plens, suf_scratch): (&[u32], &[u32], &[u8]),
    (row_buf, out): (&mut Vec<u8>, &mut [u64]),
    pred: &mut P,
) {
    let cp_len_u32 = crate::util::narrow(cp.len());
    let g_start = row / PACKED_GROUP_SIZE;
    let g_end = next_row.div_ceil(PACKED_GROUP_SIZE);
    let tile_len = next_row - row;
    let mut suf_off = 0usize;
    for cur_g in g_start..g_end {
        let base = (cur_g - g_start) * PACKED_GROUP_SIZE;
        let glen = (tile_len - base).min(PACKED_GROUP_SIZE);
        let active = scan.active_word(cur_g);
        if active == 0 {
            suf_off += super::decode::delta16_slice_suffix_bytes(
                &tile_rlens[base..base + glen],
                &tile_plens[base..base + glen],
                cp_len_u32,
            );
            continue;
        }
        let mut bits = 0u64;
        let mut q_start = 0usize;
        while q_start < glen {
            let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
            let q_active = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
                .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
            let lo = base + q_start;
            let hi = lo + q_len;
            let (q_bits, consumed) = eval_delta16_tile_quarter(
                (q_active, cp, len_range),
                (
                    &tile_rlens[lo..hi],
                    &tile_plens[lo..hi],
                    &suf_scratch[suf_off..],
                ),
                row_buf,
                pred,
            );
            bits |= u64::from(q_bits) << q_start;
            suf_off += consumed;
            q_start += DELTA16_GROUP_SIZE;
        }
        out[cur_g - g_range_start] = bits;
    }
}

/// Dense-scan L2-tiled 4-quarter SIMD suffix decode + in-place L1 chaining for `Delta16 + Symbol`.
fn filter_delta16_symbol_tiled_in_place<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    (symbol_table, payload): (
        crate::block::layout::SectionSpan,
        crate::block::layout::SectionSpan,
    ),
    plens: IndexedPackedU32<'_>,
    len_range: LenRange,
    out: &mut [u64],
    mut pred: P,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let cp = scan.fp.const_prefix();
    let cp_len_u32 = scan.fp.cp_len();
    let num_rows = scan.fp.num_rows() as usize;
    let g_range = scan.scope.group_range();
    let row_end = (g_range.end * PACKED_GROUP_SIZE).min(num_rows);
    scan.fp.with_symbol_table(symbol_table, |table| {
        dispatch!(Level::new(), simd => {
            let (mut tile_rlens, mut tile_plens) = (Vec::new(), Vec::new());
            let (mut suf_scratch, mut row_buf) = (Vec::new(), Vec::new());
            let mut row = g_range.start * PACKED_GROUP_SIZE;
            while row < row_end {
                let (next_row, tile_suf) = super::decode::unpack_delta16_tile_meta(
                    lens,
                    plens,
                    cp_len_u32,
                    row..row_end,
                    &mut tile_rlens,
                    &mut tile_plens,
                );
                if suf_scratch.len() < tile_suf {
                    suf_scratch.resize(tile_suf, 0);
                }
                super::decode::decode_symbol_4q_or_span(
                    simd,
                    table,
                    sym_view,
                    row..next_row,
                    &mut suf_scratch[..tile_suf],
                    |n| {
                        (n >= PACKED_GROUP_SIZE).then(|| {
                            let q1 = (n / 4) & !(DELTA16_GROUP_SIZE - 1);
                            let q2 = (n / 2) & !(DELTA16_GROUP_SIZE - 1);
                            let q3 = ((n * 3) / 4) & !(DELTA16_GROUP_SIZE - 1);
                            let s0 = super::decode::delta16_slice_suffix_bytes(
                                &tile_rlens[..q1],
                                &tile_plens[..q1],
                                cp_len_u32,
                            );
                            let s1 = super::decode::delta16_slice_suffix_bytes(
                                &tile_rlens[q1..q2],
                                &tile_plens[q1..q2],
                                cp_len_u32,
                            );
                            let s2 = super::decode::delta16_slice_suffix_bytes(
                                &tile_rlens[q2..q3],
                                &tile_plens[q2..q3],
                                cp_len_u32,
                            );
                            ([q1, q2, q3], [s0, s1, s2])
                        })
                    },
                );
                eval_delta16_tile_groups(
                    scan,
                    (row, next_row, g_range.start),
                    (cp, len_range),
                    (&tile_rlens, &tile_plens, &suf_scratch[..tile_suf]),
                    (&mut row_buf, out),
                    &mut pred,
                );
                row = next_row;
            }
        });
    });
    Ok(())
}

fn eval_direct_symbol_body_tile<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    (g, g_end, g_range_start): (usize, usize, usize),
    (tile_blens, body_buf, min_body_len): (&[usize], &[u8], usize),
    out: &mut [u64],
    pred: &mut P,
) {
    let mut pos = 0usize;
    for cur_g in g..g_end {
        let base = (cur_g - g) * PACKED_GROUP_SIZE;
        let glen = (tile_blens.len() - base).min(PACKED_GROUP_SIZE);
        let active = scan.active_word(cur_g);
        if active == 0 {
            pos += tile_blens[base..base + glen].iter().sum::<usize>();
            continue;
        }
        let mut bits = 0u64;
        for (lane, &blen) in tile_blens[base..base + glen].iter().enumerate() {
            if ((active >> lane) & 1) != 0
                && blen >= min_body_len
                && pred(&body_buf[pos..pos + blen])
            {
                bits |= 1u64 << lane;
            }
            pos += blen;
        }
        out[cur_g - g_range_start] = bits;
    }
}

/// Dense-scan L2-tiled 4-quarter SIMD body-only decode for `Direct + Symbol` (skips copying
/// `const_prefix` when the predicate depends only on the variable body).
fn filter_direct_symbol_body_tiled<S: fearless_simd::Simd, P: FnMut(&[u8]) -> bool>(
    simd: S,
    scan: FramedScan<'_>,
    (symbol_table, payload): (
        crate::block::layout::SectionSpan,
        crate::block::layout::SectionSpan,
    ),
    min_body_len: usize,
    out: &mut [u64],
    mut pred: P,
) -> Result<(), FrseError> {
    const TILE_GROUPS: usize = 16;
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let cp_len_u32 = scan.fp.cp_len();
    let num_rows = scan.fp.num_rows() as usize;
    let g_range = scan.scope.group_range();
    scan.fp.with_symbol_table(symbol_table, |table| {
        let mut tile_blens = Vec::with_capacity(TILE_GROUPS * PACKED_GROUP_SIZE);
        let mut body_buf = Vec::new();
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut g = g_range.start;
        while g < g_range.end {
            let g_end = (g + TILE_GROUPS).min(g_range.end);
            let tile_row_start = g * PACKED_GROUP_SIZE;
            let tile_row_end = (g_end * PACKED_GROUP_SIZE).min(num_rows);
            tile_blens.clear();
            let mut total_body = 0usize;
            for cur_g in g..g_end {
                let glen = lens.unpack_group(cur_g, &mut rlen_buf);
                for &rlen in &rlen_buf[..glen] {
                    let blen = if rlen > cp_len_u32 {
                        (rlen - cp_len_u32) as usize
                    } else {
                        0
                    };
                    tile_blens.push(blen);
                    total_body += blen;
                }
            }
            if body_buf.len() < total_body {
                body_buf.resize(total_body, 0);
            }
            super::decode::decode_symbol_4q_or_span(
                simd,
                table,
                sym_view,
                tile_row_start..tile_row_end,
                &mut body_buf[..total_body],
                |n| {
                    (n >= PACKED_GROUP_SIZE).then(|| {
                        let (q1, q2, q3) = (n / 4, n / 2, (n * 3) / 4);
                        let s0: usize = tile_blens[..q1].iter().sum();
                        let s1: usize = tile_blens[q1..q2].iter().sum();
                        let s2: usize = tile_blens[q2..q3].iter().sum();
                        ([q1, q2, q3], [s0, s1, s2])
                    })
                },
            );
            eval_direct_symbol_body_tile(
                scan,
                (g, g_end, g_range.start),
                (&tile_blens, &body_buf, min_body_len),
                out,
                &mut pred,
            );
            g = g_end;
        }
    });
    Ok(())
}

#[inline]
fn should_use_tiled_symbol_scan(scan: FramedScan<'_>) -> bool {
    let num_rows = scan.fp.num_rows() as usize;
    scan.scope.selection_mask.is_none()
        && scan.group_count() >= 4
        && num_rows > 0
        && (scan.fp.layout.header.total_raw_bytes as usize) <= num_rows.saturating_mul(512)
}

#[inline]
fn filter_delta16_in_candidates<const IGNORE_ASCII_CASE: bool>(
    mut active: u64,
    set: &NeedleSet<'_, IGNORE_ASCII_CASE>,
    tail_verdicts: &[Verdict],
    (table, stream): (&SymbolTable, &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
) -> u64 {
    let mut cand = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        if !set.may_match_len(gbuf.rlens[lane] as usize) {
            continue;
        }
        let (ts, te) = (tok_offs[lane], tok_offs[lane + 1]);
        if !tail_verdicts.is_empty()
            && ts < te
            && tail_verdicts[table.token_at(stream, te - 1)] == Verdict::Reject
        {
            continue;
        }
        cand |= 1u64 << lane;
    }
    cand
}

fn filter_in_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    (symbol_table, payload): (
        crate::block::layout::SectionSpan,
        crate::block::layout::SectionSpan,
    ),
    plens: IndexedPackedU32<'_>,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
    let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) else {
        return Ok(());
    };
    if needles.len() > 32 && should_use_tiled_symbol_scan(scan) {
        return filter_delta16_symbol_tiled_in_place(
            scan,
            (symbol_table, payload),
            plens,
            len_range,
            out,
            |row| set.contains(row),
        );
    }
    let mut tail_verdicts = Vec::new();
    if needles.len() <= 32 {
        let _ =
            build_in_symbol_tail_verdicts::<IGNORE_ASCII_CASE>(scan, needles, &mut tail_verdicts);
    }
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let cp = scan.fp.const_prefix();
    let mut row_buf = Vec::new();
    scan.fp.with_symbol_table(symbol_table, |table| {
        let mut gbuf = GroupLens::new();
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in scan.groups(out) {
            let active = scan.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = gbuf.unpack(g, lens, Some(plens));
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            let cand = filter_delta16_in_candidates(
                active,
                &set,
                &tail_verdicts,
                (table, sym_view.stream),
                (&gbuf, &tok_offs),
            );
            if cand == 0 {
                continue;
            }
            *out_word = scan_delta16_symbol_padded(
                (cand, glen, cp),
                (table, sym_view.stream),
                (&gbuf, &tok_offs),
                &mut row_buf,
                |row| set.contains(row),
            );
        }
    });
    Ok(())
}

fn build_rmp_packed_needle_sets<const IGNORE_ASCII_CASE: bool>(
    meta: &ParsedRadixMeta,
    rmp: RadixMultiPrefixView<'_>,
    needles: &[&[u8]],
) -> Option<(Vec<PackedNeedleSet>, [bool; RADIX_MULTI_PREFIX_MAX])> {
    let pcount = rmp.prefix_count();
    let mut exact_prefix = [false; RADIX_MULTI_PREFIX_MAX];
    let mut sets = Vec::with_capacity(pcount);
    let mut sub = Vec::new();
    for (id, exact_slot) in exact_prefix.iter_mut().enumerate().take(pcount) {
        let p = rmp.prefix(id);
        let plen_u32 = u32::try_from(p.len()).ok()?;
        sub.clear();
        for &n in needles {
            if n.len() >= p.len() && bytes_eq(&n[..p.len()], p, IGNORE_ASCII_CASE) {
                if n.len() == p.len() {
                    *exact_slot = true;
                } else {
                    sub.push(&n[p.len()..]);
                }
            }
        }
        let packed = build_packed_radix_needle_set::<IGNORE_ASCII_CASE>(meta, plen_u32, &sub)?;
        sets.push(packed);
    }
    Some((sets, exact_prefix))
}

#[inline]
fn patch_rmp_in_exceptions<const IGNORE_ASCII_CASE: bool>(
    rmp: RadixMultiPrefixView<'_>,
    ex: &RadixExceptions,
    rset: &NeedleSet<'_, IGNORE_ASCII_CASE>,
    (base, mut ex_mask, id_buf): (usize, u64, &[u32; PACKED_GROUP_SIZE]),
    ex_buf: &mut Vec<u8>,
) -> u64 {
    let mut bits = 0u64;
    while ex_mask != 0 {
        let lane = ex_mask.trailing_zeros() as usize;
        ex_mask &= ex_mask - 1;
        let row_id = u32::try_from(base + lane).expect("row_id < num_rows fits in u32");
        if let Some(tail) = ex.get(row_id) {
            ex_buf.clear();
            ex_buf.extend_from_slice(rmp.prefix(id_buf[lane] as usize));
            ex_buf.extend_from_slice(tail);
            if rset.contains(ex_buf) {
                bits |= 1u64 << lane;
            }
        }
    }
    bits
}

fn try_scan_in_rmp_radix_const_len(
    scan: FramedScan<'_>,
    (ctx, lens, rmp): (
        RadixGroupCtx<'_>,
        IndexedPackedU32<'_>,
        RadixMultiPrefixView<'_>,
    ),
    sets: &[PackedNeedleSet],
    out: &mut [u64],
) -> bool {
    let pcount = rmp.prefix_count();
    let uniform_plen = (pcount > 0)
        .then(|| rmp.prefix_len(0))
        .filter(|&p0| (1..pcount).all(|id| rmp.prefix_len(id) == p0));
    let (Some(const_len), Some(plen)) = (lens.constant_value(), uniform_plen) else {
        return false;
    };
    if ctx.exceptions.is_some()
        || !matches!(ctx.validity, super::PageValidity::AllValid)
        || (const_len as usize) <= plen
    {
        return false;
    }
    let step = ctx.meta.packed_len_for_clean_row(const_len as usize - plen);
    let payload = ctx.radix_view.payload;
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = rmp.unpack_ids_group(g, &mut id_buf);
        let base = ctx.radix_view.group_packed_offset(g);
        let mut bits = 0u64;
        if active == u64::MAX {
            for lane in 0..PACKED_GROUP_SIZE {
                let s = base + lane * step;
                if sets[id_buf[lane] as usize].contains(const_len, &payload[s..s + step]) {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                if sets[id_buf[lane] as usize].contains(const_len, &payload[s..s + step]) {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
    true
}

fn scan_in_rmp_radix_groups<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    (ctx, lens, rmp): (
        RadixGroupCtx<'_>,
        IndexedPackedU32<'_>,
        RadixMultiPrefixView<'_>,
    ),
    (sets, exact_prefix, has_empty): (&[PackedNeedleSet], &[bool; RADIX_MULTI_PREFIX_MAX], bool),
    raw_set: Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
    out: &mut [u64],
) {
    if try_scan_in_rmp_radix_const_len(scan, (ctx, lens, rmp), sets, out) {
        return;
    }
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    let mut ex_buf = Vec::new();
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let _ = rmp.unpack_ids_group(g, &mut id_buf);
        let ex_mask = ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g)) & active;
        let (mut bits, mut check_clean) = (0u64, 0u64);
        active &= !ex_mask;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let (rlen, id) = (rlen_buf[lane], id_buf[lane] as usize);
            if rlen == 0 {
                if has_empty {
                    bits |= 1u64 << lane;
                }
            } else if rlen as usize == rmp.prefix_len(id) {
                if exact_prefix[id] {
                    bits |= 1u64 << lane;
                }
            } else if sets[id].may_match_rlen(rlen) {
                check_clean |= 1u64 << lane;
            }
        }
        if check_clean != 0 {
            fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            while check_clean != 0 {
                let lane = check_clean.trailing_zeros() as usize;
                check_clean &= check_clean - 1;
                let (ps, pe) = spans[lane];
                if ps < pe
                    && sets[id_buf[lane] as usize].contains(
                        rlen_buf[lane],
                        &ctx.radix_view.payload[ps as usize..pe as usize],
                    )
                {
                    bits |= 1u64 << lane;
                }
            }
        }
        if ex_mask != 0
            && let (Some(ex), Some(rset)) = (ctx.exceptions, raw_set)
        {
            bits |= patch_rmp_in_exceptions(
                rmp,
                ex,
                rset,
                (g * PACKED_GROUP_SIZE, ex_mask, &id_buf),
                &mut ex_buf,
            );
        }
        *out_word = bits;
    }
}

fn filter_in_radix_multi_prefix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let rmp = scan
        .fp
        .radix_multi_prefix()?
        .expect("caller checked radix_multi_prefix");
    let has_empty = needles.iter().any(|n| n.is_empty());
    let lens = scan.fp.row_lens()?;
    let fallback = scan.fp.with_radix_ctx(|ctx| {
        let Some((sets, exact_prefix)) =
            build_rmp_packed_needle_sets::<IGNORE_ASCII_CASE>(ctx.meta, rmp, needles)
        else {
            return true;
        };
        let raw_set = ctx
            .exceptions
            .map(|_| NeedleSet::<IGNORE_ASCII_CASE>::new(needles));
        scan_in_rmp_radix_groups(
            scan,
            (ctx, lens, rmp),
            (&sets, &exact_prefix, has_empty),
            raw_set.as_ref(),
            out,
        );
        false
    })?;
    if fallback {
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
        if let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) {
            filter_framed_rows(scan, out, len_range, |row| set.contains(row))?;
        }
    }
    Ok(())
}

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

fn filter_starts_with(
    page: FrsePage<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if prefix.is_empty() {
        return filter_all_active_valid(page, scope, out);
    }
    if page.is_ascii() && !prefix.is_ascii() {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) if !ignore_ascii_case => {
            let dict_page = wd.dict_page();
            let mut upper_buf = Vec::new();
            let start = sorted_partition_point_lt(dict_page, prefix)?;
            let end = match next_prefix_upper_bound(prefix, &mut upper_buf) {
                Some(hi) => sorted_partition_point_lt(dict_page, hi)?,
                None => wd.dict_count(),
            };
            if start >= end {
                return Ok(());
            }
            project_whole_dict(wd, scope, |ids, active| {
                ids.filter_id_range(start..end, active, out);
            })
        }
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.ignore_ascii_case().starts_with(prefix, hits)
        }),
        PageKind::Framed(fp) => {
            filter_starts_with_framed(FramedScan::new(fp, scope), prefix, ignore_ascii_case, out)
        }
    }
}

fn filter_starts_with_direct_symbol(
    scan: FramedScan<'_>,
    body_prefix: &[u8],
    min_len: u32,
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    scan_direct_symbol_verdicts(
        scan,
        out,
        (
            TokenProbe::First,
            true,
            LenRange {
                min: min_len,
                max_incl: u32::MAX,
            },
        ),
        |t, v| {
            let _ = if ignore_ascii_case {
                t.build_prefix_ignore_ascii_case_verdicts(body_prefix, v)
            } else {
                t.build_prefix_verdicts(body_prefix, v)
            };
        },
        |_, _, _, _| None,
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_starts_with_ignore_ascii_case(t, s, toks, body_prefix)
            } else {
                symbol_early_exit_starts_with(t, s, toks, body_prefix)
            }
        },
    )
}

fn filter_starts_with_direct_residual(
    scan: FramedScan<'_>,
    min_len: u32,
    body_prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<bool, FrseError> {
    match scan.fp.layout.residuals {
        ResidualLayout::Symbol { .. } => {
            filter_starts_with_direct_symbol(scan, body_prefix, min_len, ignore_ascii_case, out)?;
        }
        ResidualLayout::Radix { .. } if ignore_ascii_case => {
            filter_starts_with_direct_radix::<true>(scan, body_prefix, min_len, out)?;
        }
        ResidualLayout::Radix { .. } => {
            filter_starts_with_direct_radix::<false>(scan, body_prefix, min_len, out)?;
        }
        ResidualLayout::RowLz { payload } => {
            filter_starts_with_direct_row_lz(
                scan,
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

fn filter_starts_with_framed(
    scan: FramedScan<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Some(len_range) = LenRange::at_least(prefix.len()) else {
        return Ok(());
    };
    if scan
        .fp
        .row_lens()?
        .constant_value()
        .is_some_and(|c| c < len_range.min)
    {
        return Ok(());
    }
    let cp = scan.fp.const_prefix();
    let body_prefix = if cp.is_empty() {
        prefix
    } else if prefix.len() <= cp.len() {
        if bytes_eq(&cp[..prefix.len()], prefix, ignore_ascii_case) {
            return filter_framed_nonempty_active(scan, out);
        }
        return Ok(());
    } else if bytes_eq(&prefix[..cp.len()], cp, ignore_ascii_case) {
        &prefix[cp.len()..]
    } else {
        return Ok(());
    };
    if scan.fp.layout.radix_multi_prefix().is_some()
        && matches!(scan.fp.layout.residuals, ResidualLayout::Radix { .. })
    {
        return filter_starts_with_radix_multi_prefix(scan, prefix, ignore_ascii_case, out);
    }
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if delta16_supports_lcp_scan(scan.fp.layout.residuals) {
            return dispatch_prefix_delta16(
                scan,
                plens,
                len_range,
                body_prefix,
                ignore_ascii_case,
                out,
            );
        }
    } else if filter_starts_with_direct_residual(
        scan,
        len_range.min,
        body_prefix,
        ignore_ascii_case,
        out,
    )? {
        return Ok(());
    }
    if ignore_ascii_case {
        filter_framed_rows(scan, out, len_range, |row| {
            row[..prefix.len()].eq_ignore_ascii_case(prefix)
        })
    } else if prefix.len() >= 8 {
        let head = u64::from_ne_bytes([
            prefix[0], prefix[1], prefix[2], prefix[3], prefix[4], prefix[5], prefix[6], prefix[7],
        ]);
        let plen = prefix.len();
        filter_framed_rows(scan, out, len_range, |row| {
            let rhead = u64::from_ne_bytes([
                row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
            ]);
            rhead == head && row[8..plen] == prefix[8..]
        })
    } else {
        filter_framed_rows(scan, out, len_range, |row| &row[..prefix.len()] == prefix)
    }
}

fn filter_ends_with_direct_symbol(
    scan: FramedScan<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    min_len: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    let cp_plus_suf = cp.len().saturating_add(suffix.len());
    scan_direct_symbol_verdicts(
        scan,
        out,
        (
            TokenProbe::Last,
            cp.is_empty(),
            LenRange {
                min: min_len,
                max_incl: u32::MAX,
            },
        ),
        |t, v| {
            if ignore_ascii_case {
                let _ = t.build_suffix_ignore_ascii_case_verdicts(suffix, v);
            } else {
                let _ = t.build_suffix_verdicts(suffix, v);
            }
        },
        |table, stream, rlen, toks| {
            if !cp.is_empty() && (rlen as usize) < cp_plus_suf {
                let body_len = rlen as usize - cp.len();
                let cp_need = suffix.len() - body_len;
                let matched = bytes_eq(
                    &cp[cp.len() - cp_need..],
                    &suffix[..cp_need],
                    ignore_ascii_case,
                ) && (body_len == 0
                    || if ignore_ascii_case {
                        symbol_early_exit_eq_ignore_ascii_case(
                            table,
                            stream,
                            toks,
                            &suffix[cp_need..],
                        )
                    } else {
                        symbol_early_exit_eq(table, stream, toks, &suffix[cp_need..])
                    });
                return Some(matched);
            }
            None
        },
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_ends_with_ignore_ascii_case(t, s, toks, suffix)
            } else {
                symbol_early_exit_ends_with(t, s, toks, suffix)
            }
        },
    )
}

fn filter_ends_with_framed(
    scan: FramedScan<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Some(len_range) = LenRange::at_least(suffix.len()) else {
        return Ok(());
    };
    if scan
        .fp
        .row_lens()?
        .constant_value()
        .is_some_and(|c| c < len_range.min)
    {
        return Ok(());
    }
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = scan.fp.layout.residuals
        {
            return if ignore_ascii_case {
                filter_ends_with_delta16_symbol::<true>(
                    scan,
                    (symbol_table, payload),
                    plens,
                    suffix,
                    len_range.min,
                    out,
                )
            } else {
                filter_ends_with_delta16_symbol::<false>(
                    scan,
                    (symbol_table, payload),
                    plens,
                    suffix,
                    len_range.min,
                    out,
                )
            };
        }
    } else {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return filter_ends_with_direct_symbol(
                    scan,
                    suffix,
                    ignore_ascii_case,
                    len_range.min,
                    out,
                );
            }
            ResidualLayout::Radix { .. } => {
                return if ignore_ascii_case {
                    filter_ends_with_direct_radix::<true>(scan, suffix, len_range.min, out)
                } else {
                    filter_ends_with_direct_radix::<false>(scan, suffix, len_range.min, out)
                };
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } | ResidualLayout::RowLz { .. } => {}
        }
    }
    filter_ends_with_rows(scan, len_range, suffix, ignore_ascii_case, out)
}

fn filter_ends_with_rows(
    scan: FramedScan<'_>,
    len_range: LenRange,
    suffix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if ignore_ascii_case {
        filter_framed_rows(scan, out, len_range, |row| {
            row[row.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
        })
    } else if suffix.len() >= 8 {
        let slen = suffix.len();
        let t = &suffix[slen - 8..];
        let tail = u64::from_ne_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
        filter_framed_rows(scan, out, len_range, |row| {
            let start = row.len() - slen;
            let rt = &row[row.len() - 8..];
            let rtail =
                u64::from_ne_bytes([rt[0], rt[1], rt[2], rt[3], rt[4], rt[5], rt[6], rt[7]]);
            rtail == tail && row[start..row.len() - 8] == suffix[..slen - 8]
        })
    } else {
        filter_framed_rows(scan, out, len_range, |row| {
            &row[row.len() - suffix.len()..] == suffix
        })
    }
}

fn filter_ends_with(
    page: FrsePage<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if suffix.is_empty() {
        return filter_all_active_valid(page, scope, out);
    }
    if page.is_ascii() && !suffix.is_ascii() {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.with_ignore_ascii_case(ignore_ascii_case)
                .ends_with(suffix, hits)
        }),
        PageKind::Framed(fp) => {
            filter_ends_with_framed(FramedScan::new(fp, scope), suffix, ignore_ascii_case, out)
        }
    }
}

// ================================================================================================
// Substring `contains` (Direct+Symbol NFA, Direct+Radix SIMD, Delta16 quarter-skip)
// ================================================================================================

fn filter_contains(
    page: FrsePage<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if needle.is_empty() {
        return filter_all_active_valid(page, scope, out);
    }
    // ASCII case folding only maps `A-Z <-> a-z` (`<= 0x7F`), so a non-ASCII byte can never match
    // any byte of an all-ASCII page under either exact or ASCII case-insensitive comparison.
    if page.is_ascii() && !needle.is_ascii() {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.with_ignore_ascii_case(ignore_ascii_case)
                .contains(needle, hits)
        }),
        PageKind::Framed(fp) => {
            filter_contains_framed(FramedScan::new(fp, scope), needle, ignore_ascii_case, out)
        }
    }
}

fn filter_contains_rows_simd<const CI: bool>(
    scan: FramedScan<'_>,
    len_range: LenRange,
    needle: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let finder = PreparedSubstring::<CI>::new(needle);
    dispatch!(Level::new(), simd => {
        let scanner = finder.scanner(simd);
        filter_framed_rows(scan, out, len_range, |row| scanner.contains(row))
    })
}

fn scan_contains_direct_raw_const(
    scan: FramedScan<'_>,
    data: &[u8],
    (byte_start, byte_end, nlen, step): (usize, usize, usize, usize),
    mut find_next: impl FnMut(&[u8]) -> Option<usize>,
    out: &mut [u64],
) {
    if step < nlen {
        return;
    }
    let g_range = scan.scope.group_range();
    let (g_start, g_end) = (g_range.start, g_range.end);
    let mut pos = byte_start;
    while pos + nlen <= byte_end {
        let Some(rel) = find_next(&data[pos..byte_end]) else {
            break;
        };
        let abs_off = pos + rel;
        let row_idx = abs_off / step;
        let row_end = (row_idx + 1) * step;
        if abs_off + nlen <= row_end {
            let g = row_idx / PACKED_GROUP_SIZE;
            let lane = row_idx % PACKED_GROUP_SIZE;
            if g >= g_start && g < g_end && ((scan.active_word(g) >> lane) & 1) != 0 {
                out[g - g_start] |= 1u64 << lane;
            }
        }
        pos = row_end;
    }
}

fn scan_contains_direct_raw_var(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    raw_view: super::RawPayloadView<'_>,
    (byte_start, byte_end, nlen): (usize, usize, usize),
    mut find_next: impl FnMut(&[u8]) -> Option<usize>,
    out: &mut [u64],
) {
    let g_range = scan.scope.group_range();
    let (g_start, g_end) = (g_range.start, g_range.end);
    let data = raw_view.data;
    let mut gbuf = GroupLens::new();
    let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
    let (mut cached_g, mut cur_g, mut glen, mut cur_active, mut cur_lane) =
        (usize::MAX, g_start, 0usize, 0u64, 0usize);
    let mut pos = byte_start;
    while pos + nlen <= byte_end {
        let Some(rel) = find_next(&data[pos..byte_end]) else {
            break;
        };
        let abs_off = pos + rel;
        if cached_g == usize::MAX || abs_off >= offs[glen] {
            let (mut lo, mut hi) = (cur_g, g_end);
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if (lens.group_cum(mid) as usize) <= abs_off {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            cur_g = lo;
            cached_g = lo;
            glen = raw_view.unpack_group_offsets(lo, lens, None, &mut gbuf, &mut offs);
            cur_active = scan.active_word(lo);
            cur_lane = 0;
        }
        while cur_lane < glen && offs[cur_lane + 1] <= abs_off {
            cur_lane += 1;
        }
        if cur_lane >= glen {
            break;
        }
        let row_end = offs[cur_lane + 1];
        if abs_off + nlen <= row_end && ((cur_active >> cur_lane) & 1) != 0 {
            out[cached_g - g_start] |= 1u64 << cur_lane;
        }
        pos = row_end;
        cur_lane += 1;
    }
}

/// Whole-buffer SIMD substring scan for plain `Direct + Raw` (`const_prefix == empty`).
///
/// Scans `raw_view.data[byte_start..byte_end]` once as a flat contiguous slice instead of paying
/// per-row SIMD setup across thousands of short rows, mapping only rare byte-offset hits back to
/// `(group, lane)` and rejecting matches that straddle a row boundary.
fn filter_contains_direct_raw<const CI: bool>(
    scan: FramedScan<'_>,
    payload: crate::block::layout::SectionSpan,
    needle: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let g_range = scan.scope.group_range();
    let (g_start, g_end) = (g_range.start, g_range.end);
    if g_start >= g_end {
        return Ok(());
    }
    let lens = scan.fp.row_lens()?;
    let raw_view = scan.fp.raw_view(payload)?;
    let total_groups = (scan.fp.num_rows() as usize).div_ceil(PACKED_GROUP_SIZE);
    let byte_start = raw_view.group_offset(g_start, lens, None);
    let byte_end = if g_end >= total_groups {
        raw_view.data.len()
    } else {
        raw_view.group_offset(g_end, lens, None)
    };
    let nlen = needle.len();
    if byte_end.saturating_sub(byte_start) < nlen {
        return Ok(());
    }
    let finder = PreparedSubstring::<CI>::new(needle);
    dispatch!(Level::new(), simd => {
        let scanner = finder.scanner(simd);
        if let Some(const_len) = lens.constant_value() {
            scan_contains_direct_raw_const(
                scan,
                raw_view.data,
                (byte_start, byte_end, nlen, const_len as usize),
                |s| scanner.find(s),
                out,
            );
        } else {
            scan_contains_direct_raw_var(
                scan,
                lens,
                raw_view,
                (byte_start, byte_end, nlen),
                |s| scanner.find(s),
                out,
            );
        }
    });
    Ok(())
}

fn filter_contains_framed(
    scan: FramedScan<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Some(len_range) = LenRange::at_least(needle.len()) else {
        return Ok(());
    };
    if scan
        .fp
        .row_lens()?
        .constant_value()
        .is_some_and(|c| c < len_range.min)
    {
        return Ok(());
    }
    let cp = scan.fp.const_prefix();
    if !cp.is_empty() && bytes_contains(cp, needle, ignore_ascii_case) {
        return filter_framed_nonempty_active(scan, out);
    }
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = scan.fp.layout.residuals
            && filter_contains_delta16_symbol_nfa(
                scan,
                (symbol_table, payload),
                plens,
                needle,
                ignore_ascii_case,
                out,
            )?
        {
            return Ok(());
        }
    } else {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return filter_contains_direct_symbol_nfa(scan, needle, ignore_ascii_case, out);
            }
            ResidualLayout::Radix { .. }
                if can_use_direct_radix_contains(scan.fp, cp, needle, ignore_ascii_case)? =>
            {
                return if ignore_ascii_case {
                    filter_contains_direct_radix::<true>(scan, needle, out)
                } else {
                    filter_contains_direct_radix::<false>(scan, needle, out)
                };
            }
            ResidualLayout::Raw { payload }
                if cp.is_empty() && scan.scope.selection_mask.is_none() =>
            {
                return if ignore_ascii_case {
                    filter_contains_direct_raw::<true>(scan, payload, needle, out)
                } else {
                    filter_contains_direct_raw::<false>(scan, payload, needle, out)
                };
            }
            _ => {}
        }
    }
    if let ResidualLayout::Symbol { symbol_table, .. } = scan.fp.layout.residuals
        && !scan.fp.with_symbol_table(symbol_table, |table| {
            symbol_table_covers_needle(table, cp, needle, ignore_ascii_case)
        })
    {
        return Ok(());
    }
    if ignore_ascii_case {
        filter_contains_rows_simd::<true>(scan, len_range, needle, out)
    } else {
        filter_contains_rows_simd::<false>(scan, len_range, needle, out)
    }
}

#[inline]
fn symbol_table_covers_needle(
    table: &SymbolTable,
    cp: &[u8],
    needle: &[u8],
    ignore_ascii_case: bool,
) -> bool {
    if needle.is_empty() {
        return true;
    }
    if cp.is_empty() {
        if ignore_ascii_case {
            table.might_contain_bytes_ignore_ascii_case(needle)
        } else {
            table.might_contain_bytes(needle)
        }
    } else {
        let mut mask = *table.present_bytes();
        mask.insert_slice(cp);
        mask.covers(needle, ignore_ascii_case)
    }
}

struct NfaScanCfg<'a> {
    table: &'a SymbolTable,
    nfa: &'a NfaFilter<'a>,
    cp: &'a [u8],
    init_state: u32,
    cp_contains_window: bool,
    min_row_len: u32,
    is_exact: bool,
    exact_full: Option<PreparedSubstring<'a, false>>,
    ci_full: Option<PreparedSubstring<'a, true>>,
}

fn run_delta16_nfa_verified<const CI: bool>(
    scan: FramedScan<'_>,
    cfg: (&SymbolTable, &NfaFilter<'_>, u32, u32, u32),
    views: (
        IndexedPackedU32<'_>,
        IndexedPackedU32<'_>,
        SymbolPayloadView<'_>,
    ),
    (cp, needle): (&[u8], &[u8]),
    out: &mut [u64],
) {
    let finder = PreparedSubstring::<CI>::new(needle);
    let table = cfg.0;
    let stream = views.2.stream;
    dispatch!(Level::new(), simd => {
        let scanner = finder.scanner(simd);
        let mut matcher = RowMatcher::new(LenRange::ANY, |row| scanner.contains(row));
        run_delta16_nfa_group_loop(scan, cfg, views, out, |glen, gbuf, tok_offsets, cand| {
            matcher.scan_delta16_word(cand, glen, cp, gbuf, |lane, dst| {
                let _ = table.decode_random_access_tokens::<true>(
                    stream,
                    tok_offsets[lane]..tok_offsets[lane + 1],
                    dst,
                );
            })
        });
    });
}

fn filter_contains_delta16_symbol_nfa(
    scan: FramedScan<'_>,
    (symbol_table, payload): (
        crate::block::layout::SectionSpan,
        crate::block::layout::SectionSpan,
    ),
    plens: IndexedPackedU32<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<bool, FrseError> {
    let Ok(min_row_len) = u32::try_from(needle.len()) else {
        return Ok(true);
    };
    let cp = scan.fp.const_prefix();
    let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;

    let mut handled = true;
    scan.fp.with_symbol_table(symbol_table, |table| {
        if !symbol_table_covers_needle(table, cp, needle, ignore_ascii_case) {
            return;
        }
        let nfa_window = if is_exact {
            needle
        } else {
            table.select_rarest_nfa_window(cp, needle, ignore_ascii_case)
        };
        if !is_exact && !cp.is_empty() && bytes_contains(cp, nfa_window, ignore_ascii_case) {
            handled = false;
            return;
        }
        with_query_scratch(
            |s| &s.nfa_mask,
            |masks| {
                with_query_scratch(
                    |s| &s.nfa_start,
                    |starts| {
                        let nfa = if ignore_ascii_case {
                            table.build_nfa_filter_ignore_ascii_case(nfa_window, masks, starts)
                        } else {
                            table.build_nfa_filter(nfa_window, masks, starts)
                        };
                        let cfg = (
                            table,
                            &nfa,
                            nfa.eval_tail_state(cp),
                            min_row_len,
                            scan.fp.cp_len(),
                        );
                        let views = (lens, plens, sym_view);
                        if is_exact {
                            run_delta16_nfa_group_loop(scan, cfg, views, out, |_, _, _, c| c);
                        } else if ignore_ascii_case {
                            run_delta16_nfa_verified::<true>(scan, cfg, views, (cp, needle), out);
                        } else {
                            run_delta16_nfa_verified::<false>(scan, cfg, views, (cp, needle), out);
                        }
                    },
                );
            },
        );
    });
    Ok(handled)
}

#[inline]
fn scan_delta16_nfa_quarter(
    (table, nfa, init_state, min_row_len, cp_len): (&SymbolTable, &NfaFilter<'_>, u32, u32, u32),
    stream: &[u8],
    (rlen_buf, plen_buf, tok_offsets): (
        &[u32; PACKED_GROUP_SIZE],
        &[u32; PACKED_GROUP_SIZE],
        &[usize; PACKED_GROUP_SIZE + 1],
    ),
    (q_start, q_stop, q_active): (usize, usize, u64),
    state_at: &mut Vec<u32>,
) -> u64 {
    let q_len = q_stop - q_start;
    let mut next_plen = [0u32; DELTA16_GROUP_SIZE];
    let mut following_plen = 0u32;
    for local in (0..q_len).rev() {
        let lane = q_start + local;
        // Delta16 chains strictly across rows with `body_len > 0` (`rlen > cp_len`); NULL, empty,
        // and exact `const_prefix` rows have `plen == 0` and do not update `prev`.
        if rlen_buf[lane] > cp_len {
            next_plen[local] = following_plen;
            following_plen = plen_buf[lane];
        }
    }
    state_at.clear();
    state_at.push(init_state);
    let mut match_end = usize::MAX;
    let mut bits = 0u64;
    for (local, &nplen_u32) in next_plen.iter().enumerate().take(q_len) {
        let lane = q_start + local;
        let rlen = rlen_buf[lane];
        if rlen <= cp_len {
            continue;
        }
        let plen = plen_buf[lane] as usize;
        let nplen = nplen_u32 as usize;
        let is_active = ((q_active >> lane) & 1) != 0;
        let mut row_matched = match_end <= plen;
        if !row_matched {
            match_end = usize::MAX;
        }
        let toks = tok_offsets[lane]..tok_offsets[lane + 1];
        if nplen > plen {
            if state_at.len() <= nplen {
                state_at.resize(nplen + 1, 0);
            }
            let (next_tok, end_state, hit_prefix) = nfa.step_tokens_prefix(
                table,
                stream,
                toks.clone(),
                (plen, nplen),
                (state_at[plen], state_at, &mut match_end),
            );
            row_matched |= hit_prefix;
            if is_active
                && rlen >= min_row_len
                && (row_matched
                    || (next_tok < toks.end
                        && nfa.scan_tokens(table, stream, next_tok..toks.end, end_state)))
            {
                bits |= 1u64 << lane;
            }
        } else if is_active
            && rlen >= min_row_len
            && (row_matched
                || (!toks.is_empty() && nfa.scan_tokens(table, stream, toks, state_at[plen])))
        {
            bits |= 1u64 << lane;
        }
    }
    bits
}

fn run_delta16_nfa_group_loop(
    scan: FramedScan<'_>,
    cfg: (&SymbolTable, &NfaFilter<'_>, u32, u32, u32),
    (lens, plens, sym_view): (
        IndexedPackedU32<'_>,
        IndexedPackedU32<'_>,
        SymbolPayloadView<'_>,
    ),
    out: &mut [u64],
    mut verify_group: impl FnMut(usize, &GroupLens, &[usize; PACKED_GROUP_SIZE + 1], u64) -> u64,
) {
    let mut gbuf = GroupLens::new();
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    let mut state_at = Vec::with_capacity(256);

    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = gbuf.unpack(g, lens, Some(plens));
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let mut bits = 0u64;
        for q in 0..4usize {
            let q_start = q * DELTA16_GROUP_SIZE;
            if q_start >= glen {
                break;
            }
            let q_active = active & (0xFFFFu64 << q_start);
            if q_active == 0 {
                continue;
            }
            let q_stop = ((63 - q_active.leading_zeros() as usize) + 1)
                .min((q_start + DELTA16_GROUP_SIZE).min(glen));
            bits |= scan_delta16_nfa_quarter(
                cfg,
                sym_view.stream,
                (&gbuf.rlens, &gbuf.plens, &tok_offsets),
                (q_start, q_stop, q_active),
                &mut state_at,
            );
        }
        if bits != 0 {
            bits = verify_group(glen, &gbuf, &tok_offsets, bits);
        }
        *out_word = bits;
    }
}

fn scan_direct_symbol_contains_rows<const CI: bool>(
    scan: FramedScan<'_>,
    (table, cp): (&SymbolTable, &[u8]),
    (lens, sym_view): (IndexedPackedU32<'_>, SymbolPayloadView<'_>),
    min_row_len: u32,
    needle: &[u8],
    out: &mut [u64],
) {
    let finder = PreparedSubstring::<CI>::new(needle);
    dispatch!(Level::new(), simd => {
        let scanner = finder.scanner(simd);
        let mut matcher = RowMatcher::new(LenRange { min: min_row_len, max_incl: u32::MAX }, |row| {
            scanner.contains(row)
        });
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in scan.groups(out) {
            let active = scan.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            *out_word = matcher.scan_direct_word(
                active,
                &rlen_buf,
                |_| cp,
                |lane, dst| {
                    let _ = table.decode_random_access_tokens::<true>(
                        sym_view.stream,
                        tok_offs[lane]..tok_offs[lane + 1],
                        dst,
                    );
                },
            );
        }
    });
}

fn run_direct_symbol_contains_nfa(
    scan: FramedScan<'_>,
    table: &SymbolTable,
    views: (IndexedPackedU32<'_>, SymbolPayloadView<'_>),
    query: (&[u8], bool, u32),
    out: &mut [u64],
) {
    let (lens, sym_view) = views;
    let (needle, ignore_ascii_case, min_row_len) = query;
    let cp = scan.fp.const_prefix();
    let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
    let nfa_window = if is_exact {
        needle
    } else {
        table.select_rarest_nfa_window(cp, needle, ignore_ascii_case)
    };
    let cp_contains_window =
        !is_exact && !cp.is_empty() && bytes_contains(cp, nfa_window, ignore_ascii_case);
    with_query_scratch(
        |s| &s.nfa_mask,
        |masks| {
            with_query_scratch(
                |s| &s.nfa_start,
                |starts| {
                    let nfa = if ignore_ascii_case {
                        table.build_nfa_filter_ignore_ascii_case(nfa_window, masks, starts)
                    } else {
                        table.build_nfa_filter(nfa_window, masks, starts)
                    };
                    let init_state = if cp_contains_window || cp.is_empty() {
                        0
                    } else {
                        nfa.eval_tail_state(cp)
                    };
                    let cfg = NfaScanCfg {
                        table,
                        nfa: &nfa,
                        cp,
                        init_state,
                        cp_contains_window,
                        min_row_len,
                        is_exact,
                        exact_full: (!is_exact && !ignore_ascii_case)
                            .then(|| PreparedSubstring::<false>::new(needle)),
                        ci_full: (!is_exact && ignore_ascii_case)
                            .then(|| PreparedSubstring::<true>::new(needle)),
                    };
                    run_direct_nfa_group_loop(scan, &cfg, lens, sym_view, out);
                },
            );
        },
    );
}

fn filter_contains_direct_symbol_nfa(
    scan: FramedScan<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let ResidualLayout::Symbol {
        symbol_table,
        payload,
    } = scan.fp.layout.residuals
    else {
        unreachable!("filter_contains_direct_symbol_nfa requires ResidualLayout::Symbol");
    };
    let Ok(min_row_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let cp = scan.fp.const_prefix();
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let max_active = scan.max_active_rows();

    scan.fp.with_symbol_table(symbol_table, |table| {
        // Building an `NfaFilter` walks every byte of all `S` symbols (~12 * S ops). When the
        // active row count is tiny (`active_rows * 16 < S`, e.g. 4 KiB pages or narrow
        // `with_row_range`), decoding only active rows + hoisted SIMD scan skips both
        // `present_bytes` materialization and the `O(S)` NFA build.
        if max_active.saturating_mul(16) < usize::from(table.symbol_count()) {
            if ignore_ascii_case {
                scan_direct_symbol_contains_rows::<true>(
                    scan,
                    (table, cp),
                    (lens, sym_view),
                    min_row_len,
                    needle,
                    out,
                );
            } else {
                scan_direct_symbol_contains_rows::<false>(
                    scan,
                    (table, cp),
                    (lens, sym_view),
                    min_row_len,
                    needle,
                    out,
                );
            }
            return;
        }
        if !symbol_table_covers_needle(table, cp, needle, ignore_ascii_case) {
            return;
        }
        run_direct_symbol_contains_nfa(
            scan,
            table,
            (lens, sym_view),
            (needle, ignore_ascii_case, min_row_len),
            out,
        );
    });
    Ok(())
}

impl NfaScanCfg<'_> {
    #[inline]
    fn verify_long_row(
        &self,
        stream: &[u8],
        rlen: usize,
        toks: Range<usize>,
        row_buf: &mut Vec<u8>,
    ) -> bool {
        row_buf.resize(rlen, 0);
        if !self.cp.is_empty() {
            row_buf[..self.cp.len()].copy_from_slice(self.cp);
        }
        if rlen > self.cp.len() {
            let _ = self.table.decode_random_access_tokens::<true>(
                stream,
                toks,
                &mut row_buf[self.cp.len()..rlen],
            );
        }
        if let Some(f) = self.ci_full.as_ref() {
            f.contains(&row_buf[..rlen])
        } else {
            self.exact_full
                .as_ref()
                .is_some_and(|f| f.contains(&row_buf[..rlen]))
        }
    }
}

#[inline]
fn scan_direct_nfa_group_resumable(
    cfg: &NfaScanCfg<'_>,
    stream: &[u8],
    (rlen_buf, tok_offsets): (&[u32; PACKED_GROUP_SIZE], &[usize; PACKED_GROUP_SIZE + 1]),
    (active, glen): (u64, usize),
    row_buf: &mut Vec<u8>,
) -> u64 {
    let group_end = tok_offsets[glen];
    let chunk_max = match cfg.table.width() {
        SymbolWidth::U8 => 8,
        SymbolWidth::U12 => 4,
    };
    let mut bits = 0u64;
    let mut hits_in_group = 0u32;
    let mut start_lane = active.trailing_zeros() as usize;
    while start_lane < glen {
        let scan_start = tok_offsets[start_lane];
        if scan_start >= group_end {
            break;
        }
        let Some(hit_tok) = cfg
            .nfa
            .scan_tokens_find(cfg.table, stream, scan_start..group_end, 0)
        else {
            break;
        };
        let lane =
            start_lane + tok_offsets[start_lane + 1..=glen].partition_point(|&off| off <= hit_tok);
        if ((active >> lane) & 1) != 0 && rlen_buf[lane] >= cfg.min_row_len {
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            // `scan_tokens_find` steps up to `chunk_max` tokens per chunk and returns the chunk
            // start. Only when `scan_start == toks.start` AND `hit_tok + chunk_max <= toks.end`
            // is the hitting chunk guaranteed to lie strictly inside this row with zero cross-row
            // state.
            let nfa_ok = (scan_start == toks.start && hit_tok + chunk_max <= toks.end)
                || cfg.nfa.scan_tokens(cfg.table, stream, toks.clone(), 0);
            if nfa_ok
                && (cfg.is_exact
                    || cfg.verify_long_row(stream, rlen_buf[lane] as usize, toks, row_buf))
            {
                bits |= 1u64 << lane;
                hits_in_group += 1;
            }
        }
        if lane + 1 >= glen {
            break;
        }
        let mut next_mask = active & (u64::MAX << (lane + 1));
        if next_mask == 0 {
            break;
        }
        // Dense-group bailout: after 4 hits in one 64-row group, the group is high-selectivity
        // (> 6%), so per-row `scan_tokens` avoids repeated `partition_point` + chunk re-scans.
        if hits_in_group >= 4 {
            while next_mask != 0 {
                let l = next_mask.trailing_zeros() as usize;
                next_mask &= next_mask - 1;
                if rlen_buf[l] < cfg.min_row_len {
                    continue;
                }
                let toks = tok_offsets[l]..tok_offsets[l + 1];
                if !toks.is_empty()
                    && cfg.nfa.scan_tokens(cfg.table, stream, toks.clone(), 0)
                    && (cfg.is_exact
                        || cfg.verify_long_row(stream, rlen_buf[l] as usize, toks, row_buf))
                {
                    bits |= 1u64 << l;
                }
            }
            break;
        }
        start_lane = next_mask.trailing_zeros() as usize;
    }
    bits
}

fn run_direct_nfa_group_loop(
    scan: FramedScan<'_>,
    cfg: &NfaScanCfg<'_>,
    lens: IndexedPackedU32<'_>,
    sym_view: SymbolPayloadView<'_>,
    out: &mut [u64],
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    let mut row_buf = Vec::new();
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        // Group-wide resumable scan assumes each row enters from `state == 0` and `cp` does not
        // already contain the 16-byte NFA window.
        if cfg.init_state == 0 && !cfg.cp_contains_window && active.count_ones() > 4 {
            *out_word = scan_direct_nfa_group_resumable(
                cfg,
                sym_view.stream,
                (&rlen_buf, &tok_offsets),
                (active, glen),
                &mut row_buf,
            );
            continue;
        }
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if rlen_buf[lane] < cfg.min_row_len {
                continue;
            }
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            if !cfg.cp_contains_window
                && (toks.is_empty()
                    || !cfg.nfa.scan_tokens(
                        cfg.table,
                        sym_view.stream,
                        toks.clone(),
                        cfg.init_state,
                    ))
            {
                continue;
            }
            if cfg.is_exact
                || cfg.verify_long_row(sym_view.stream, rlen_buf[lane] as usize, toks, &mut row_buf)
            {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

// ================================================================================================
// SQL LIKE / ILIKE
// ================================================================================================

fn filter_like_starts_and_ends<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    (pre, suf): (&[u8], &[u8]),
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if let PageKind::WholeDict(wd) = page.kind() {
        return filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.with_ignore_ascii_case(IGNORE_ASCII_CASE)
                .like(pattern, hits)
        });
    }
    if page.is_ascii() && (!pre.is_ascii() || !suf.is_ascii()) {
        return Ok(());
    }
    let Some(min_len) = pre
        .len()
        .checked_add(suf.len())
        .and_then(|n| u32::try_from(n).ok())
    else {
        return Ok(());
    };
    let PageKind::Framed(fp) = page.kind() else {
        unreachable!("WholeDict handled above");
    };
    let lens = fp.row_lens()?;
    if lens.constant_value().is_some_and(|c| c < min_len) {
        return Ok(());
    }
    with_query_scratch(
        |s| &s.like_cand,
        |cand| {
            filter_starts_with(page, pre, IGNORE_ASCII_CASE, scope, cand)?;
            if cand.iter().all(|&w| w == 0) {
                return Ok(());
            }
            filter_ends_with(
                page,
                suf,
                IGNORE_ASCII_CASE,
                scope.with_aligned_mask(cand),
                out,
            )?;
            if lens.constant_value().is_none_or(|c| c < min_len) {
                let min_range = LenRange {
                    min: min_len,
                    max_incl: u32::MAX,
                };
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                for (g, out_word) in FramedScan::new(fp, scope).groups(out) {
                    if *out_word == 0 {
                        continue;
                    }
                    let _ = lens.unpack_group(g, &mut rlen_buf);
                    *out_word = filter_active_by_len_range(*out_word, &rlen_buf, min_range);
                }
            }
            Ok(())
        },
    )
}

fn filter_like_char_len<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    min: u64,
    exact: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !page.is_ascii() {
        return filter_like_complex::<IGNORE_ASCII_CASE>(page, pattern, &[], scope, out);
    }
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if let PageKind::WholeDict(wd) = page.kind() {
        return filter_whole_dict_delegated(wd, scope, out, |f, hits| f.like(pattern, hits));
    }
    let Ok(min_u32) = u32::try_from(min) else {
        return Ok(());
    };
    let PageKind::Framed(fp) = page.kind() else {
        unreachable!("WholeDict handled above");
    };
    let scan = FramedScan::new(fp, scope);
    if exact {
        filter_framed_by_row_len(scan, out, |rlen| rlen == min_u32)
    } else {
        filter_framed_by_row_len(scan, out, |rlen| rlen >= min_u32)
    }
}

fn filter_like<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    match LikePattern::parse(pattern) {
        LikePattern::Any => filter_all_active_valid(page, scope, out),
        LikePattern::Equals(lit) => filter_eq(page, &lit, IGNORE_ASCII_CASE, scope, out),
        LikePattern::StartsWith(lit) => {
            filter_starts_with(page, &lit, IGNORE_ASCII_CASE, scope, out)
        }
        LikePattern::EndsWith(lit) => filter_ends_with(page, &lit, IGNORE_ASCII_CASE, scope, out),
        LikePattern::Contains(lit) => filter_contains(page, &lit, IGNORE_ASCII_CASE, scope, out),
        LikePattern::StartsAndEnds(pre, suf) => filter_like_starts_and_ends::<IGNORE_ASCII_CASE>(
            page,
            pattern,
            (&pre, &suf),
            scope,
            out,
        ),
        LikePattern::CharLen { min, exact } => {
            filter_like_char_len::<IGNORE_ASCII_CASE>(page, pattern, min, exact, scope, out)
        }
        LikePattern::Complex(prefilters) => {
            filter_like_complex::<IGNORE_ASCII_CASE>(page, pattern, &prefilters, scope, out)
        }
    }
}

/// Returns whether running `pf` as a compressed prefilter beats going straight to the exact
/// `SimdLikeMatcher` row scan for `fp`'s layout.
fn like_prefilter_worthwhile(
    fp: FramedPage<'_>,
    pf: &LikePreFilter,
    ignore_ascii_case: bool,
) -> bool {
    let cp = fp.const_prefix();
    let allows_empty = fp.layout.header.const_prefix_allows_empty();
    match pf {
        LikePreFilter::StartsWith(lit) => {
            // Skip a no-op `StartsWith` already guaranteed by `const_prefix` on non-empty rows.
            !(!cp.is_empty()
                && !allows_empty
                && lit.len() <= cp.len()
                && bytes_eq(&cp[..lit.len()], lit, ignore_ascii_case))
        }
        LikePreFilter::EndsWith(_) => !matches!(fp.layout.residuals, ResidualLayout::RowLz { .. }),
        LikePreFilter::Contains(lit) => {
            if !cp.is_empty() && !allows_empty && bytes_contains(cp, lit, ignore_ascii_case) {
                return false;
            }
            match fp.layout.residuals {
                ResidualLayout::Symbol { .. } => true,
                ResidualLayout::Radix { .. } => {
                    fp.layout.delta16_prefix_lens().is_none()
                        && can_use_direct_radix_contains(fp, cp, lit, ignore_ascii_case)
                            .unwrap_or(false)
                }
                ResidualLayout::Empty
                | ResidualLayout::Raw { .. }
                | ResidualLayout::RowLz { .. } => false,
            }
        }
    }
}

/// Probe two 64-row groups (start and middle) with `Contains(lit)` before paying for a full-page
/// compressed NFA/SIMD scan. Skipping a >75%-selective `Contains` prefilter is always sound
/// because `SimdLikeMatcher` verifies every active row.
fn contains_prefilter_is_high_selectivity<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    lit: &[u8],
    scope: FilterScope<'_>,
    scratch: &mut Vec<u64>,
) -> Result<bool, FrseError> {
    let span = scope.end - scope.start;
    // Only probe on pages with `>= 8` groups (`>= 512` rows) and no pre-existing aligned mask
    // (probing 128 rows costs `< 10%` of an 8-group scan and `< 1%` of a 1 MiB page).
    if span < 512 || scope.selection_mask.is_some() {
        return Ok(false);
    }
    let s0 = scope.start;
    let e0 = (s0 + 64).min(scope.end);
    let s1 = scope.start + (span / 2);
    let e1 = (s1 + 64).min(scope.end);
    let mut probe_hits = 0usize;
    let mut probe_rows = 0usize;
    for (ps, pe) in [(s0, e0), (s1, e1)] {
        let pscope = FilterScope {
            selection_mask: None,
            start: ps,
            end: pe,
        };
        filter_contains(page, lit, IGNORE_ASCII_CASE, pscope, scratch)?;
        probe_hits += scratch
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>();
        probe_rows += (pe - ps) as usize;
    }
    Ok(probe_hits.saturating_mul(4) > probe_rows.saturating_mul(3))
}

fn run_like_prefilters<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    fp: FramedPage<'_>,
    prefilters: &[LikePreFilter],
    scope: FilterScope<'_>,
    cand: &mut Vec<u64>,
    scratch: &mut Vec<u64>,
) -> Result<Option<bool>, FrseError> {
    let mut has_cand = false;
    let total_rows = (scope.end - scope.start) as usize;
    let mut prev_hits = scope.max_active_rows();
    for pf in prefilters.iter().take(LIKE_PREFILTER_STAGES_MAX) {
        if !like_prefilter_worthwhile(fp, pf, IGNORE_ASCII_CASE) {
            continue;
        }
        let cur_scope = if has_cand {
            scope.with_aligned_mask(cand)
        } else {
            scope
        };
        if let LikePreFilter::Contains(lit) = pf
            && !has_cand
            && ((!fp.const_prefix().is_empty()
                && bytes_contains(fp.const_prefix(), lit, IGNORE_ASCII_CASE))
                || contains_prefilter_is_high_selectivity::<IGNORE_ASCII_CASE>(
                    page, lit, cur_scope, scratch,
                )?)
        {
            continue;
        }
        match pf {
            LikePreFilter::StartsWith(lit) => {
                filter_starts_with(page, lit, IGNORE_ASCII_CASE, cur_scope, scratch)?;
            }
            LikePreFilter::EndsWith(lit) => {
                filter_ends_with(page, lit, IGNORE_ASCII_CASE, cur_scope, scratch)?;
            }
            LikePreFilter::Contains(lit) => {
                filter_contains(page, lit, IGNORE_ASCII_CASE, cur_scope, scratch)?;
            }
        }
        let hits: usize = scratch.iter().map(|w| w.count_ones() as usize).sum();
        if hits == 0 {
            return Ok(None);
        }
        std::mem::swap(cand, scratch);
        has_cand = true;
        // Once candidates drop below `total_rows / 32` (< 3.1%), decoding the surviving rows into
        // `SimdLikeMatcher` is cheaper than another full-page compressed scan. Conversely, if a
        // `Contains` prefilter eliminated `< 50%` of remaining rows (`hits * 2 > prev_hits`),
        // subsequent shorter `Contains` stages are unlikely to pay back their NFA scan cost.
        if hits.saturating_mul(32) < total_rows {
            break;
        }
        if matches!(pf, LikePreFilter::Contains(_)) && hits.saturating_mul(2) > prev_hits {
            break;
        }
        prev_hits = hits;
    }
    Ok(Some(has_cand))
}

fn eval_like_complex_rows<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    scan: FramedScan<'_>,
    matcher: &CompiledLikeMatcher<IGNORE_ASCII_CASE>,
    (cp_skip, len_range): (usize, LenRange),
    out: &mut [u64],
) -> Result<(), FrseError> {
    dispatch!(Level::new(), simd => {
        if page.is_ascii()
            && let Some((lit, k)) = matcher.trailing_underscores_contains()
        {
            let cp = scan.fp.const_prefix();
            let cp_tail = &cp[cp_skip.min(cp.len())..];
            let finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(&lit);
            if !cp_tail.is_empty()
                && let Some(pos) = finder.find(cp_tail)
            {
                let Some(min_rlen) = cp_skip
                    .checked_add(pos)
                    .and_then(|v| v.checked_add(lit.len()))
                    .and_then(|v| v.checked_add(k))
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    return Ok(());
                };
                return filter_framed_by_row_len(scan, out, |rlen| rlen >= min_rlen && rlen > 0);
            }
            let scanner = finder.scanner(simd);
            if !has_prefix_needle_overlap(cp_tail, &lit, IGNORE_ASCII_CASE)
                && scan.fp.layout.delta16_prefix_lens().is_none()
                && let ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                } = scan.fp.layout.residuals
                && should_use_tiled_symbol_scan(scan)
            {
                return filter_direct_symbol_body_tiled(
                    simd,
                    scan,
                    (symbol_table, payload),
                    lit.len() + k,
                    out,
                    |body| scanner.contains(&body[..body.len() - k]),
                );
            }
            filter_framed_rows(scan, out, len_range, |row| {
                let tail = &row[cp_skip..];
                tail.len() >= lit.len() + k && scanner.contains(&tail[..tail.len() - k])
            })
        } else {
            let simd_matcher = matcher.scanner(simd);
            let cp = scan.fp.const_prefix();
            let cp_tail = &cp[cp_skip.min(cp.len())..];
            if let Some(first_lit) = matcher.leading_anyseq_literal()
                && !bytes_contains(cp_tail, first_lit, IGNORE_ASCII_CASE)
                && !has_prefix_needle_overlap(cp_tail, first_lit, IGNORE_ASCII_CASE)
                && scan.fp.layout.delta16_prefix_lens().is_none()
                && let ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                } = scan.fp.layout.residuals
                && should_use_tiled_symbol_scan(scan)
            {
                return filter_direct_symbol_body_tiled(
                    simd,
                    scan,
                    (symbol_table, payload),
                    matcher.min_len(),
                    out,
                    |body| simd_matcher.matches(body),
                );
            }
            filter_framed_rows(scan, out, len_range, |row| {
                simd_matcher.matches(&row[cp_skip..])
            })
        }
    })
}

fn filter_like_complex<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    prefilters: &[LikePreFilter],
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if let PageKind::WholeDict(wd) = page.kind() {
        return filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.with_ignore_ascii_case(IGNORE_ASCII_CASE)
                .like(pattern, hits)
        });
    }
    let PageKind::Framed(fp) = page.kind() else {
        unreachable!("WholeDict handled above");
    };
    let mut matcher = CompiledLikeMatcher::<IGNORE_ASCII_CASE>::compile(pattern);
    let cp = fp.const_prefix();
    if let Some((seg1_end, seg2)) = matcher.two_seg_after_const_prefix(cp) {
        if bytes_contains(&cp[seg1_end..], seg2, IGNORE_ASCII_CASE) {
            return filter_framed_nonempty_active(FramedScan::new(fp, scope), out);
        }
        if !bytes_contains(&cp[..seg1_end], seg2, IGNORE_ASCII_CASE)
            && !has_prefix_needle_overlap(&cp[..seg1_end], seg2, IGNORE_ASCII_CASE)
        {
            return filter_contains(page, seg2, IGNORE_ASCII_CASE, scope, out);
        }
    }
    let cp_skip = matcher.strip_const_prefix_tokens(cp);
    with_query_scratch(
        |s| &s.like_cand,
        |cand| {
            with_query_scratch(
                |s| &s.like_scratch,
                |scratch| {
                    let Some(has_cand) = run_like_prefilters::<IGNORE_ASCII_CASE>(
                        page, fp, prefilters, scope, cand, scratch,
                    )?
                    else {
                        return Ok(());
                    };
                    let Some(len_range) = LenRange::at_least(cp_skip + matcher.min_len()) else {
                        return Ok(());
                    };
                    let final_scope = if has_cand {
                        scope.with_aligned_mask(cand)
                    } else {
                        scope
                    };
                    eval_like_complex_rows(
                        page,
                        FramedScan::new(fp, final_scope),
                        &matcher,
                        (cp_skip, len_range),
                        out,
                    )
                },
            )
        },
    )
}

// ================================================================================================
// Compressed-domain LCP-propagating `Delta16` filters (`between`, `starts_with`, `eq`, `ends_with`)
// ================================================================================================

#[inline(always)]
fn lcp_len_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> usize {
    if IGNORE_ASCII_CASE {
        a.iter()
            .zip(b.iter())
            .take_while(|(x, y)| x.eq_ignore_ascii_case(y))
            .count()
    } else {
        crate::util::bytes::lcp_len(a, b)
    }
}

/// Advance `(prev_ord, prev_lcp)` for one non-empty `Delta16` row (`rlen > cp_len`) against
/// `bound` using only `plen` and the compressed suffix. When `plen > prev_lcp`, the previous row's
/// ordering and LCP are inherited in `O(1)` with zero suffix reads.
#[inline(always)]
fn delta16_step_bound(
    state: &mut (Ordering, usize),
    plen: usize,
    s_len: usize,
    bound: &[u8],
    cmp_suffix: impl FnOnce(&[u8]) -> (Ordering, usize),
) -> Ordering {
    if plen > state.1 {
        return state.0;
    }
    if plen == bound.len() {
        let ord = if s_len == 0 {
            Ordering::Equal
        } else {
            Ordering::Greater
        };
        *state = (ord, bound.len());
        return ord;
    }
    let (s_ord, s_lcp) = cmp_suffix(&bound[plen..]);
    *state = (s_ord, plen + s_lcp);
    s_ord
}

/// Advance `prev_lcp` for one non-empty `Delta16` row (`rlen > cp_len`) against `target`
/// (`eq` or `starts_with`). Inherits in `O(1)` when `plen > prev_lcp` or `plen >= target.len()`.
#[inline(always)]
fn delta16_step_lcp(
    prev_lcp: &mut usize,
    plen: usize,
    target: &[u8],
    lcp_suffix: impl FnOnce(&[u8]) -> usize,
) -> usize {
    if plen > *prev_lcp {
        return *prev_lcp;
    }
    if plen >= target.len() {
        *prev_lcp = target.len();
        return target.len();
    }
    let s_lcp = lcp_suffix(&target[plen..]);
    *prev_lcp = plen + s_lcp;
    *prev_lcp
}

#[inline]
fn delta16_between_word(
    (active, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
    (empty_matches, exact_cp_matches): (bool, bool),
    mut cmp_suffix: impl FnMut(usize, usize, &[u8]) -> (Ordering, usize),
) -> u64 {
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_active = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= 16 fits in u16");
        if q_active == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_active.leading_zeros()) as usize;
        let mut lo_state = (Ordering::Equal, 0usize);
        let mut hi_state = (Ordering::Equal, 0usize);
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane];
            if rlen == 0 {
                if ((q_active >> off) & 1) != 0 && empty_matches {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if cp_len > 0 && rlen == cp_len {
                if ((q_active >> off) & 1) != 0 && exact_cp_matches {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            let plen = gbuf.plens[lane] as usize;
            let s_len = (rlen - cp_len) as usize - plen;
            let lo_ok = match body_lower {
                Bound::Unbounded => true,
                Bound::Included(lo) => {
                    delta16_step_bound(&mut lo_state, plen, s_len, lo, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) != Ordering::Less
                }
                Bound::Excluded(lo) => {
                    delta16_step_bound(&mut lo_state, plen, s_len, lo, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) == Ordering::Greater
                }
            };
            let hi_ok = match body_upper {
                Bound::Unbounded => true,
                Bound::Included(hi) => {
                    delta16_step_bound(&mut hi_state, plen, s_len, hi, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) != Ordering::Greater
                }
                Bound::Excluded(hi) => {
                    delta16_step_bound(&mut hi_state, plen, s_len, hi, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) == Ordering::Less
                }
            };
            if ((q_active >> off) & 1) != 0 && lo_ok && hi_ok {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

#[inline(always)]
const fn delta16_supports_lcp_scan(residuals: ResidualLayout) -> bool {
    matches!(
        residuals,
        ResidualLayout::Symbol { .. } | ResidualLayout::Raw { .. } | ResidualLayout::Radix { .. }
    )
}

fn dispatch_prefix_delta16(
    scan: FramedScan<'_>,
    plens: IndexedPackedU32<'_>,
    len_range: LenRange,
    target: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if ignore_ascii_case {
        filter_prefix_delta16::<true>(scan, plens, len_range, target, out)
    } else {
        filter_prefix_delta16::<false>(scan, plens, len_range, target, out)
    }
}

trait Delta16GroupOps {
    fn cmp_suffix_lcp(&self, lane: usize, s_len: usize, rem: &[u8]) -> (Ordering, usize);
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        rem: &[u8],
    ) -> usize;
}

struct Delta16SymbolGroup<'a> {
    table: &'a SymbolTable,
    stream: &'a [u8],
    tok_offs: [usize; PACKED_GROUP_SIZE + 1],
}

impl Delta16GroupOps for Delta16SymbolGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, _: usize, rem: &[u8]) -> (Ordering, usize) {
        symbol_early_exit_compare_lcp(
            self.table,
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        _: usize,
        rem: &[u8],
    ) -> usize {
        symbol_early_exit_lcp::<IGNORE_ASCII_CASE>(
            self.table,
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }
}

struct Delta16RawGroup<'a> {
    data: &'a [u8],
    offs: [usize; PACKED_GROUP_SIZE + 1],
}

impl Delta16GroupOps for Delta16RawGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, _: usize, rem: &[u8]) -> (Ordering, usize) {
        slice_cmp_lcp(&self.data[self.offs[lane]..self.offs[lane + 1]], rem)
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        _: usize,
        rem: &[u8],
    ) -> usize {
        lcp_len_case::<IGNORE_ASCII_CASE>(&self.data[self.offs[lane]..self.offs[lane + 1]], rem)
    }
}

struct Delta16RadixGroup<'a> {
    ctx: RadixGroupCtx<'a>,
    base: usize,
    spans: &'a [(u32, u32); PACKED_GROUP_SIZE],
}

impl Delta16GroupOps for Delta16RadixGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, s_len: usize, rem: &[u8]) -> (Ordering, usize) {
        radix_row_cmp_lcp(self.ctx, self.base + lane, s_len, self.spans[lane], rem)
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        rem: &[u8],
    ) -> usize {
        radix_row_lcp_case::<IGNORE_ASCII_CASE>(
            self.ctx,
            self.base + lane,
            s_len,
            self.spans[lane],
            rem,
        )
    }
}

trait Delta16WordEval {
    fn eval_word<O: Delta16GroupOps>(
        &self,
        active: u64,
        glen: usize,
        cp_len: u32,
        gbuf: &GroupLens,
        ops: &O,
    ) -> u64;
}

fn scan_delta16_lcp_groups<E: Delta16WordEval>(
    scan: FramedScan<'_>,
    plens: IndexedPackedU32<'_>,
    eval: E,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    match scan.fp.layout.residuals {
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = scan.fp.symbol_view(payload)?;
            scan.fp.with_symbol_table(symbol_table, |table| {
                let mut gbuf = GroupLens::new();
                let mut grp = Delta16SymbolGroup {
                    table,
                    stream: sym_view.stream,
                    tok_offs: [0usize; PACKED_GROUP_SIZE + 1],
                };
                for (g, out_word) in scan.groups(out) {
                    let active = scan.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let glen = gbuf.unpack(g, lens, Some(plens));
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut grp.tok_offs);
                    *out_word = eval.eval_word(active, glen, cp_len, &gbuf, &grp);
                }
            });
            Ok(())
        }
        ResidualLayout::Raw { payload } => {
            let raw_view = scan.fp.raw_view(payload)?;
            let mut gbuf = GroupLens::new();
            let mut grp = Delta16RawGroup {
                data: raw_view.data,
                offs: [0usize; PACKED_GROUP_SIZE + 1],
            };
            for (g, out_word) in scan.groups(out) {
                let active = scan.active_word(g);
                if active == 0 {
                    continue;
                }
                let glen =
                    raw_view.unpack_group_offsets(g, lens, Some(plens), &mut gbuf, &mut grp.offs);
                *out_word = eval.eval_word(active, glen, cp_len, &gbuf, &grp);
            }
            Ok(())
        }
        ResidualLayout::Radix { .. } => scan.fp.with_radix_ctx(|ctx| {
            let mut rbuf = RadixGroupBuf::new();
            for (g, out_word) in scan.groups(out) {
                let active = scan.active_word(g);
                if active == 0 {
                    continue;
                }
                let glen = rbuf.unpack(ctx, g, lens, Some(plens));
                let grp = Delta16RadixGroup {
                    ctx,
                    base: g * PACKED_GROUP_SIZE,
                    spans: &rbuf.spans,
                };
                *out_word = eval.eval_word(active, glen, cp_len, &rbuf.lens, &grp);
            }
        }),
        ResidualLayout::Empty | ResidualLayout::RowLz { .. } => {
            unreachable!("caller checked delta16_supports_lcp_scan")
        }
    }
}

struct Delta16BetweenEval<'a> {
    bounds: (Bound<&'a [u8]>, Bound<&'a [u8]>),
    specials: (bool, bool),
}

impl Delta16WordEval for Delta16BetweenEval<'_> {
    #[inline(always)]
    fn eval_word<O: Delta16GroupOps>(
        &self,
        active: u64,
        glen: usize,
        cp_len: u32,
        gbuf: &GroupLens,
        ops: &O,
    ) -> u64 {
        delta16_between_word(
            (active, glen, cp_len),
            gbuf,
            self.bounds,
            self.specials,
            |l, sl, rem| ops.cmp_suffix_lcp(l, sl, rem),
        )
    }
}

fn filter_between_delta16(
    scan: FramedScan<'_>,
    plens: IndexedPackedU32<'_>,
    bounds: (Bound<&[u8]>, Bound<&[u8]>),
    specials: (bool, bool),
    out: &mut [u64],
) -> Result<(), FrseError> {
    scan_delta16_lcp_groups(scan, plens, Delta16BetweenEval { bounds, specials }, out)
}

#[inline]
fn delta16_prefix_word(
    (active, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    len_range: LenRange,
    target: &[u8],
    mut lcp_suffix: impl FnMut(usize, usize, &[u8]) -> usize,
) -> u64 {
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let mut q_active = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= 16 fits in u16");
        let q_cand = if len_range.is_any() || q_active == 0 {
            q_active
        } else {
            let mut cand = 0u16;
            while q_active != 0 {
                let off = q_active.trailing_zeros() as usize;
                q_active &= q_active - 1;
                if len_range.matches(gbuf.rlens[q_start + off]) {
                    cand |= 1u16 << off;
                }
            }
            cand
        };
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        let mut prev_lcp = 0usize;
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane];
            if rlen <= cp_len {
                continue;
            }
            let plen = gbuf.plens[lane] as usize;
            let s_len = (rlen - cp_len) as usize - plen;
            let cur_lcp = delta16_step_lcp(&mut prev_lcp, plen, target, |rem| {
                lcp_suffix(lane, s_len, rem)
            });
            if ((q_cand >> off) & 1) != 0 && cur_lcp == target.len() {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

struct Delta16PrefixEval<'a, const IGNORE_ASCII_CASE: bool> {
    len_range: LenRange,
    target: &'a [u8],
}

impl<const IGNORE_ASCII_CASE: bool> Delta16WordEval for Delta16PrefixEval<'_, IGNORE_ASCII_CASE> {
    #[inline(always)]
    fn eval_word<O: Delta16GroupOps>(
        &self,
        active: u64,
        glen: usize,
        cp_len: u32,
        gbuf: &GroupLens,
        ops: &O,
    ) -> u64 {
        delta16_prefix_word(
            (active, glen, cp_len),
            gbuf,
            self.len_range,
            self.target,
            |l, sl, rem| ops.suffix_lcp::<IGNORE_ASCII_CASE>(l, sl, rem),
        )
    }
}

fn filter_prefix_delta16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    plens: IndexedPackedU32<'_>,
    len_range: LenRange,
    target: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    scan_delta16_lcp_groups(
        scan,
        plens,
        Delta16PrefixEval::<IGNORE_ASCII_CASE> { len_range, target },
        out,
    )
}

#[inline]
fn delta16_symbol_ends_with_across_prefix<const IGNORE_ASCII_CASE: bool>(
    (table, stream, cp, suffix): (&SymbolTable, &[u8], &[u8], &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    lane: usize,
    walk_buf: &mut Vec<u8>,
) -> bool {
    let rlen = gbuf.rlens[lane] as usize;
    let cp_len = cp.len();
    let body_len = rlen - cp_len;
    let plen = gbuf.plens[lane] as usize;
    let s_len = body_len - plen;
    if body_len < suffix.len() {
        let cp_need = suffix.len() - body_len;
        if !bytes_eq(
            &cp[cp_len - cp_need..],
            &suffix[..cp_need],
            IGNORE_ASCII_CASE,
        ) {
            return false;
        }
    }
    let suf_end = suffix.len() - s_len;
    if s_len > 0
        && !symbol_eq_case::<IGNORE_ASCII_CASE>(
            table,
            stream,
            tok_offs[lane]..tok_offs[lane + 1],
            &suffix[suf_end..],
        )
    {
        return false;
    }
    let need_from_prefix = suf_end.min(plen);
    if need_from_prefix == 0 {
        return true;
    }
    let check_start = plen - need_from_prefix;
    delta16_backward_walk(
        &gbuf.rlens,
        &gbuf.plens,
        crate::util::narrow(cp_len),
        lane,
        plen,
        |k, pk, needed| {
            let lo = pk.max(check_start);
            let hi = needed;
            if lo < hi {
                let dec_len = hi - pk;
                walk_buf.resize(dec_len, 0);
                let _ = table.decode_prefix_exact(
                    stream,
                    tok_offs[k]..tok_offs[k + 1],
                    &mut walk_buf[..dec_len],
                );
                let suf_lo = suf_end - (plen - lo);
                let suf_hi = suf_end - (plen - hi);
                if !bytes_eq(
                    &walk_buf[lo - pk..hi - pk],
                    &suffix[suf_lo..suf_hi],
                    IGNORE_ASCII_CASE,
                ) {
                    return ControlFlow::Break(false);
                }
            }
            if pk <= check_start {
                ControlFlow::Break(true)
            } else {
                ControlFlow::Continue(())
            }
        },
    )
}

#[inline(always)]
fn eval_ends_with_delta16_symbol_group<const IGNORE_ASCII_CASE: bool>(
    (table, stream, verdicts, cp, suffix): (&SymbolTable, &[u8], &[Verdict], &[u8], &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    mut cand: u64,
    walk_buf: &mut Vec<u8>,
) -> u64 {
    let cp_len = cp.len();
    let mut bits = 0u64;
    while cand != 0 {
        let lane = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        let body_len = gbuf.rlens[lane] as usize - cp_len;
        let s_len = body_len - gbuf.plens[lane] as usize;
        let matched = if s_len >= suffix.len() {
            let toks = tok_offs[lane]..tok_offs[lane + 1];
            match verdicts[table.token_at(stream, toks.end - 1)] {
                Verdict::Reject => false,
                Verdict::Accept => true,
                Verdict::Undecided => {
                    if IGNORE_ASCII_CASE {
                        symbol_early_exit_ends_with_ignore_ascii_case(table, stream, toks, suffix)
                    } else {
                        symbol_early_exit_ends_with(table, stream, toks, suffix)
                    }
                }
            }
        } else {
            delta16_symbol_ends_with_across_prefix::<IGNORE_ASCII_CASE>(
                (table, stream, cp, suffix),
                (gbuf, tok_offs),
                lane,
                walk_buf,
            )
        };
        if matched {
            bits |= 1u64 << lane;
        }
    }
    bits
}

fn filter_ends_with_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    (symbol_table, payload): (
        crate::block::layout::SectionSpan,
        crate::block::layout::SectionSpan,
    ),
    plens: IndexedPackedU32<'_>,
    suffix: &[u8],
    min_rlen: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;
    let cp = scan.fp.const_prefix();
    scan.fp.with_symbol_table(symbol_table, |table| {
        with_query_scratch(
            |s| &s.verdicts,
            |vbuf| {
                let verdicts = if IGNORE_ASCII_CASE {
                    table.build_suffix_ignore_ascii_case_verdicts(suffix, vbuf)
                } else {
                    table.build_suffix_verdicts(suffix, vbuf)
                };
                let mut gbuf = GroupLens::new();
                let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
                let mut walk_buf = Vec::new();
                for (g, out_word) in scan.groups(out) {
                    let mut active = scan.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let _ = gbuf.unpack(g, lens, Some(plens));
                    let mut cand = 0u64;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        if gbuf.rlens[lane] >= min_rlen {
                            cand |= 1u64 << lane;
                        }
                    }
                    if cand == 0 {
                        continue;
                    }
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                    *out_word = eval_ends_with_delta16_symbol_group::<IGNORE_ASCII_CASE>(
                        (table, sym_view.stream, verdicts, cp, suffix),
                        (&gbuf, &tok_offs),
                        cand,
                        &mut walk_buf,
                    );
                }
            },
        );
    });
    Ok(())
}

// ================================================================================================
// General Framed row scanner (`Direct` and in-place-chaining `Delta16`)
// ================================================================================================

#[derive(Clone, Copy)]
struct LenRange {
    min: u32,
    max_incl: u32,
}

impl LenRange {
    const ANY: Self = Self {
        min: 0,
        max_incl: u32::MAX,
    };

    #[inline(always)]
    const fn exact(len: u32) -> Self {
        Self {
            min: len,
            max_incl: len,
        }
    }

    #[inline(always)]
    fn at_least(min: usize) -> Option<Self> {
        Some(Self {
            min: u32::try_from(min).ok()?,
            max_incl: u32::MAX,
        })
    }

    #[inline(always)]
    fn between(min: usize, max_incl: usize) -> Option<Self> {
        let min = u32::try_from(min).ok()?;
        let max_incl = u32::try_from(max_incl).unwrap_or(u32::MAX);
        (min <= max_incl).then_some(Self { min, max_incl })
    }

    #[inline(always)]
    const fn is_any(self) -> bool {
        self.min == 0 && self.max_incl == u32::MAX
    }

    #[inline(always)]
    const fn matches(self, rlen: u32) -> bool {
        rlen >= self.min && rlen <= self.max_incl
    }
}

struct RowMatcher<P> {
    lens: LenRange,
    row_buf: Vec<u8>,
    pred: P,
}

impl<P: FnMut(&[u8]) -> bool> RowMatcher<P> {
    #[inline]
    fn new(lens: LenRange, pred: P) -> Self {
        Self {
            lens,
            row_buf: Vec::new(),
            pred,
        }
    }

    /// Bitmask (`u16`) of lanes in 16-row quarter `q_start..q_start + q_len` that are active and
    /// satisfy `self.lens`.
    #[inline(always)]
    fn delta16_quarter_candidates(
        &self,
        active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        q_start: usize,
        q_len: usize,
    ) -> u16 {
        let q_mask = (1u64 << q_len) - 1;
        let mut q_active = u16::try_from((active >> q_start) & q_mask)
            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
        if self.lens.is_any() || q_active == 0 {
            return q_active;
        }
        let mut cand = 0u16;
        while q_active != 0 {
            let off = q_active.trailing_zeros() as usize;
            q_active &= q_active - 1;
            if self.lens.matches(rlens[q_start + off]) {
                cand |= 1u16 << off;
            }
        }
        cand
    }

    /// Scan up to 4 independent 16-row `Delta16` quarters inside one 64-row group by chaining
    /// `prev` in-place inside `self.row_buf`, skipping inactive quarters and stopping at the last
    /// candidate lane of each active quarter.
    #[inline]
    fn scan_delta16_word(
        &mut self,
        active: u64,
        glen: usize,
        cp: &[u8],
        gbuf: &GroupLens,
        mut decode_suffix: impl FnMut(usize, &mut [u8]),
    ) -> u64 {
        let cp_len = cp.len();
        let mut bits = 0u64;
        let mut q_start = 0usize;
        while q_start < glen {
            let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
            let q_cand = self.delta16_quarter_candidates(active, &gbuf.rlens, q_start, q_len);
            if q_cand == 0 {
                q_start += DELTA16_GROUP_SIZE;
                continue;
            }
            let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
            self.row_buf.clear();
            self.row_buf.extend_from_slice(cp);
            for off in 0..=last_off {
                let lane = q_start + off;
                let rlen = gbuf.rlens[lane] as usize;
                if rlen == 0 {
                    if ((q_cand >> off) & 1) != 0 && (self.pred)(b"") {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                if rlen == cp_len {
                    if ((q_cand >> off) & 1) != 0 && (self.pred)(cp) {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                let keep = cp_len + gbuf.plens[lane] as usize;
                self.row_buf.truncate(keep);
                if rlen > keep {
                    self.row_buf.resize(rlen, 0);
                    decode_suffix(lane, &mut self.row_buf[keep..rlen]);
                }
                if ((q_cand >> off) & 1) != 0 && (self.pred)(self.row_buf.as_slice()) {
                    bits |= 1u64 << lane;
                }
            }
            q_start += DELTA16_GROUP_SIZE;
        }
        bits
    }

    /// Scan active lanes of a `Direct` 64-row group into `self.row_buf` (`Raw` with `const_prefix`,
    /// `Symbol`, or `Radix`).
    #[inline]
    fn scan_direct_word<'p>(
        &mut self,
        mut active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        mut row_prefix: impl FnMut(usize) -> &'p [u8],
        mut decode_tail: impl FnMut(usize, &mut [u8]),
    ) -> u64 {
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let rlen_u32 = rlens[lane];
            if !self.lens.matches(rlen_u32) {
                continue;
            }
            let rlen = rlen_u32 as usize;
            let matched = if rlen == 0 {
                (self.pred)(b"")
            } else {
                let pref = row_prefix(lane);
                if rlen == pref.len() {
                    (self.pred)(pref)
                } else {
                    self.row_buf.resize(rlen, 0);
                    if !pref.is_empty() {
                        self.row_buf[..pref.len()].copy_from_slice(pref);
                    }
                    decode_tail(lane, &mut self.row_buf[pref.len()..rlen]);
                    (self.pred)(&self.row_buf[..rlen])
                }
            };
            if matched {
                bits |= 1u64 << lane;
            }
        }
        bits
    }

    /// Fast padded `Direct + Symbol` scan using `decode_random_access_tokens::<false>` (16B
    /// unrolled wild copies with `PHRASE_LEN_MAX` scratch headroom and one-time `cp` copy).
    #[inline]
    fn scan_direct_symbol_word(
        &mut self,
        mut active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        cp: &[u8],
        (table, stream): (&SymbolTable, &[u8]),
        tok_offs: &[usize; PACKED_GROUP_SIZE + 1],
    ) -> u64 {
        let pad = usize::from(PHRASE_LEN_MAX);
        if !cp.is_empty() {
            if self.row_buf.len() < cp.len() + pad {
                self.row_buf.resize(cp.len() + pad, 0);
            }
            self.row_buf[..cp.len()].copy_from_slice(cp);
        }
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let rlen_u32 = rlens[lane];
            if !self.lens.matches(rlen_u32) {
                continue;
            }
            let rlen = rlen_u32 as usize;
            let matched = if rlen == 0 {
                (self.pred)(b"")
            } else if rlen == cp.len() {
                (self.pred)(cp)
            } else {
                if self.row_buf.len() < rlen + pad {
                    self.row_buf.resize(rlen + pad, 0);
                    if !cp.is_empty() {
                        self.row_buf[..cp.len()].copy_from_slice(cp);
                    }
                }
                let _ = table.decode_random_access_tokens::<false>(
                    stream,
                    tok_offs[lane]..tok_offs[lane + 1],
                    &mut self.row_buf[cp.len()..rlen + pad],
                );
                (self.pred)(&self.row_buf[..rlen])
            };
            if matched {
                bits |= 1u64 << lane;
            }
        }
        bits
    }

    /// Zero-copy direct scan for plain `Direct + Raw` (`const_prefix == empty`).
    #[inline]
    fn scan_direct_raw_nocp(
        &mut self,
        mut active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        raw: &[u8],
        offs: &[usize; PACKED_GROUP_SIZE + 1],
    ) -> u64 {
        let mut bits = 0u64;
        if active == u64::MAX {
            if self.lens.is_any() {
                for lane in 0..PACKED_GROUP_SIZE {
                    if (self.pred)(&raw[offs[lane]..offs[lane + 1]]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                for lane in 0..PACKED_GROUP_SIZE {
                    if self.lens.matches(rlens[lane])
                        && (self.pred)(&raw[offs[lane]..offs[lane + 1]])
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            return bits;
        }
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if self.lens.matches(rlens[lane]) && (self.pred)(&raw[offs[lane]..offs[lane + 1]]) {
                bits |= 1u64 << lane;
            }
        }
        bits
    }
}

fn filter_framed_rows(
    scan: FramedScan<'_>,
    out: &mut [u64],
    len_range: LenRange,
    pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let plens = scan.fp.delta16_prefix_lens()?;
    let mut matcher = RowMatcher::new(len_range, pred);
    match scan.fp.layout.residuals {
        ResidualLayout::Empty => {
            if matcher.lens.matches(0) && (matcher.pred)(b"") {
                scan.fill_all_active(out);
            }
            Ok(())
        }
        ResidualLayout::Raw { payload } => {
            filter_framed_raw(scan, lens, plens, payload, out, &mut matcher)
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => filter_framed_symbol(
            scan,
            lens,
            plens,
            (symbol_table, payload),
            out,
            &mut matcher,
        ),
        ResidualLayout::Radix { .. } => filter_framed_radix(scan, lens, plens, out, &mut matcher),
        ResidualLayout::RowLz { payload } => {
            filter_framed_row_lz(scan, lens, plens, payload, out, &mut matcher)
        }
    }
}

fn filter_framed_symbol<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    (symbol_table, payload): (
        crate::block::layout::SectionSpan,
        crate::block::layout::SectionSpan,
    ),
    out: &mut [u64],
    matcher: &mut RowMatcher<P>,
) -> Result<(), FrseError> {
    if let Some(plens) = plens
        && should_use_tiled_symbol_scan(scan)
    {
        return filter_delta16_symbol_tiled_in_place(
            scan,
            (symbol_table, payload),
            plens,
            matcher.lens,
            out,
            &mut matcher.pred,
        );
    }
    let sym_view = scan.fp.symbol_view(payload)?;
    let cp = scan.fp.const_prefix();
    scan.fp.with_symbol_table(symbol_table, |table| {
        let mut gbuf = GroupLens::new();
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in scan.groups(out) {
            let active = scan.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = gbuf.unpack(g, lens, plens);
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            *out_word = if plens.is_some() {
                matcher.scan_delta16_word(active, glen, cp, &gbuf, |lane, dst| {
                    let _ = table.decode_random_access_tokens::<true>(
                        sym_view.stream,
                        tok_offs[lane]..tok_offs[lane + 1],
                        dst,
                    );
                })
            } else {
                matcher.scan_direct_symbol_word(
                    active,
                    &gbuf.rlens,
                    cp,
                    (table, sym_view.stream),
                    &tok_offs,
                )
            };
        }
    });
    Ok(())
}

fn filter_framed_row_lz<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    payload: crate::block::layout::SectionSpan,
    out: &mut [u64],
    matcher: &mut RowMatcher<P>,
) -> Result<(), FrseError> {
    let lz_view = scan.fp.row_lz_view(payload)?;
    let cp = scan.fp.const_prefix();
    let mut gbuf = GroupLens::new();
    let mut clen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = gbuf.unpack(g, lens, plens);
        let _ = lz_view.comp_lens.unpack_group(g, &mut clen_buf);
        comp_offs[0] = lz_view.comp_lens.group_cum(g) as usize;
        for i in 0..glen {
            comp_offs[i + 1] = comp_offs[i] + clen_buf[i] as usize;
        }
        *out_word = if plens.is_some() {
            matcher.scan_delta16_word(active, glen, cp, &gbuf, |lane, dst| {
                decode_row_lz(
                    lz_view.dict,
                    &lz_view.stream[comp_offs[lane]..comp_offs[lane + 1]],
                    dst,
                );
            })
        } else {
            matcher.scan_direct_word(
                active,
                &gbuf.rlens,
                |_| cp,
                |lane, dst| {
                    decode_row_lz(
                        lz_view.dict,
                        &lz_view.stream[comp_offs[lane]..comp_offs[lane + 1]],
                        dst,
                    );
                },
            )
        };
    }
    Ok(())
}

fn scan_direct_row_lz_groups(
    scan: FramedScan<'_>,
    payload: crate::block::layout::SectionSpan,
    len_range: LenRange,
    out: &mut [u64],
    mut eval_row: impl FnMut(&[u8], &[u8], u32) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let lz_view = scan.fp.row_lz_view(payload)?;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut clen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut active = filter_active_by_len_range(active, &rlen_buf, len_range);
        if active == 0 {
            continue;
        }
        let _ = lz_view.comp_lens.unpack_group(g, &mut clen_buf);
        comp_offs[0] = lz_view.comp_lens.group_cum(g) as usize;
        for i in 0..glen {
            comp_offs[i + 1] = comp_offs[i] + clen_buf[i] as usize;
        }
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let comp = &lz_view.stream[comp_offs[lane]..comp_offs[lane + 1]];
            if eval_row(lz_view.dict, comp, rlen_buf[lane]) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
    Ok(())
}

fn filter_eq_direct_row_lz(
    scan: FramedScan<'_>,
    payload: crate::block::layout::SectionSpan,
    target_len: u32,
    body_needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let probe_len = body_needle.len().min(64);
    let mut prefix_buf = [0u8; 64];
    let mut full_buf = Vec::new();
    scan_direct_row_lz_groups(
        scan,
        payload,
        LenRange::exact(target_len),
        out,
        |dict, comp, _| {
            let _ = decode_row_lz_prefix(dict, comp, &mut prefix_buf[..probe_len]);
            if !bytes_eq(
                &prefix_buf[..probe_len],
                &body_needle[..probe_len],
                ignore_ascii_case,
            ) {
                return false;
            }
            if body_needle.len() <= probe_len {
                return true;
            }
            full_buf.resize(body_needle.len(), 0);
            decode_row_lz(dict, comp, &mut full_buf);
            bytes_eq(&full_buf, body_needle, ignore_ascii_case)
        },
    )
}

fn filter_starts_with_direct_row_lz(
    scan: FramedScan<'_>,
    payload: crate::block::layout::SectionSpan,
    min_len: u32,
    body_prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let probe_len = body_prefix.len().min(64);
    let mut probe_buf = [0u8; 64];
    let mut full_buf = Vec::new();
    scan_direct_row_lz_groups(
        scan,
        payload,
        LenRange {
            min: min_len,
            max_incl: u32::MAX,
        },
        out,
        |dict, comp, _| {
            let _ = decode_row_lz_prefix(dict, comp, &mut probe_buf[..probe_len]);
            if !bytes_eq(
                &probe_buf[..probe_len],
                &body_prefix[..probe_len],
                ignore_ascii_case,
            ) {
                return false;
            }
            if body_prefix.len() <= probe_len {
                return true;
            }
            full_buf.resize(body_prefix.len(), 0);
            let _ = decode_row_lz_prefix(dict, comp, &mut full_buf);
            bytes_eq(&full_buf, body_prefix, ignore_ascii_case)
        },
    )
}

#[inline(always)]
fn eval_probe_bound(
    pref: &[u8],
    full_len: usize,
    bound: Bound<&[u8]>,
    is_lower: bool,
) -> Option<bool> {
    let (b, incl) = match bound {
        Bound::Unbounded => return Some(true),
        Bound::Included(b) => (b, true),
        Bound::Excluded(b) => (b, false),
    };
    let m = pref.len().min(b.len());
    let ord = match pref[..m].cmp(&b[..m]) {
        Ordering::Equal if pref.len() < b.len() && pref.len() < full_len => return None,
        Ordering::Equal => full_len.cmp(&b.len()),
        other => other,
    };
    Some(if is_lower {
        if incl {
            ord != Ordering::Less
        } else {
            ord == Ordering::Greater
        }
    } else if incl {
        ord != Ordering::Greater
    } else {
        ord == Ordering::Less
    })
}

fn filter_between_direct_row_lz(
    scan: FramedScan<'_>,
    payload: crate::block::layout::SectionSpan,
    (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
    (empty_matches, exact_cp_matches): (bool, bool),
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp_len = scan.fp.cp_len();
    let lo_len = match body_lower {
        Bound::Included(b) | Bound::Excluded(b) => b.len(),
        Bound::Unbounded => 0,
    };
    let hi_len = match body_upper {
        Bound::Included(b) | Bound::Excluded(b) => b.len(),
        Bound::Unbounded => 0,
    };
    let max_need = lo_len.max(hi_len);
    let mut probe_buf = [0u8; 64];
    let mut full_buf = Vec::new();
    scan_direct_row_lz_groups(scan, payload, LenRange::ANY, out, |dict, comp, rlen| {
        if rlen == 0 {
            return empty_matches;
        }
        if cp_len > 0 && rlen == cp_len {
            return exact_cp_matches;
        }
        let body_len = (rlen - cp_len) as usize;
        let probe = max_need.min(body_len).min(probe_buf.len());
        let _ = decode_row_lz_prefix(dict, comp, &mut probe_buf[..probe]);
        let lo_res = eval_probe_bound(&probe_buf[..probe], body_len, body_lower, true);
        if lo_res == Some(false) {
            return false;
        }
        let hi_res = eval_probe_bound(&probe_buf[..probe], body_len, body_upper, false);
        if hi_res == Some(false) {
            return false;
        }
        if lo_res == Some(true) && hi_res == Some(true) {
            return true;
        }
        let want = max_need.min(body_len);
        full_buf.resize(want, 0);
        if want == body_len {
            decode_row_lz(dict, comp, &mut full_buf);
        } else {
            let _ = decode_row_lz_prefix(dict, comp, &mut full_buf);
        }
        let lo_ok = lo_res.unwrap_or_else(|| {
            eval_probe_bound(&full_buf, body_len, body_lower, true).expect("full prefix decides lo")
        });
        lo_ok
            && hi_res.unwrap_or_else(|| {
                eval_probe_bound(&full_buf, body_len, body_upper, false)
                    .expect("full prefix decides hi")
            })
    })
}

fn filter_framed_raw<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    payload: crate::block::layout::SectionSpan,
    out: &mut [u64],
    matcher: &mut RowMatcher<P>,
) -> Result<(), FrseError> {
    let raw_view = scan.fp.raw_view(payload)?;
    let cp = scan.fp.const_prefix();
    if plens.is_none()
        && cp.is_empty()
        && let Some(const_len) = lens.constant_value()
    {
        if !matcher.lens.matches(const_len) {
            return Ok(());
        }
        let step = const_len as usize;
        let data = raw_view.data;
        for (g, out_word) in scan.groups(out) {
            let mut active = scan.active_word(g);
            if active == 0 {
                continue;
            }
            let base = g * PACKED_GROUP_SIZE * step;
            let mut bits = 0u64;
            if active == u64::MAX {
                for lane in 0..PACKED_GROUP_SIZE {
                    let s = base + lane * step;
                    if (matcher.pred)(&data[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if (matcher.pred)(&data[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
        return Ok(());
    }
    let mut gbuf = GroupLens::new();
    let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = raw_view.unpack_group_offsets(g, lens, plens, &mut gbuf, &mut offs);
        *out_word = if plens.is_some() {
            matcher.scan_delta16_word(active, glen, cp, &gbuf, |lane, dst| {
                dst.copy_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]);
            })
        } else if cp.is_empty() {
            matcher.scan_direct_raw_nocp(active, &gbuf.rlens, raw_view.data, &offs)
        } else {
            matcher.scan_direct_word(
                active,
                &gbuf.rlens,
                |_| cp,
                |lane, dst| dst.copy_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]),
            )
        };
    }
    Ok(())
}

fn filter_framed_radix<P: FnMut(&[u8]) -> bool>(
    scan: FramedScan<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    out: &mut [u64],
    matcher: &mut RowMatcher<P>,
) -> Result<(), FrseError> {
    scan.fp.with_radix_ctx(|ctx| {
        let mut rbuf = RadixGroupBuf::new();
        if plens.is_some() {
            for (g, out_word) in scan.groups(out) {
                let active = scan.active_word(g);
                if active == 0 {
                    continue;
                }
                let glen = rbuf.unpack(ctx, g, lens, plens);
                let base = g * PACKED_GROUP_SIZE;
                *out_word =
                    matcher.scan_delta16_word(active, glen, ctx.cp, &rbuf.lens, |lane, dst| {
                        decode_radix_row_prefix(ctx, base + lane, rbuf.spans[lane], dst);
                    });
            }
            return;
        }
        dispatch!(Level::new(), simd => {
            let regs = super::decode::RadixRegs::load(simd, ctx.meta);
            for (g, out_word) in scan.groups(out) {
                let mut active = scan.active_word(g);
                if active == 0 {
                    continue;
                }
                let _ = rbuf.unpack(ctx, g, lens, None);
                let base = g * PACKED_GROUP_SIZE;
                let mut bits = 0u64;
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let rlen_u32 = rbuf.lens.rlens[lane];
                    if !matcher.lens.matches(rlen_u32) {
                        continue;
                    }
                    let rlen = rlen_u32 as usize;
                    let matched = if rlen == 0 {
                        (matcher.pred)(b"")
                    } else {
                        let pref = ctx.row_prefix(rbuf.ids[lane] as usize);
                        if rlen == pref.len() {
                            (matcher.pred)(pref)
                        } else {
                            if matcher.row_buf.len() < rlen + 64 {
                                matcher.row_buf.resize(rlen + 64, 0);
                            }
                            if !pref.is_empty() {
                                matcher.row_buf[..pref.len()].copy_from_slice(pref);
                            }
                            let row = super::decode::RadixRow {
                                id: u32::try_from(base + lane)
                                    .expect("row_id < num_rows fits in u32"),
                                span: rbuf.spans[lane],
                                res_len: rlen_u32 - u32::try_from(pref.len())
                                    .expect("prefix len fits in u32"),
                            };
                            regs.decode_row(simd, ctx, row, &mut matcher.row_buf[pref.len()..]);
                            (matcher.pred)(&matcher.row_buf[..rlen])
                        }
                    };
                    if matched {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits;
            }
        });
    })
}

// ================================================================================================
// Prefix-table prefiltering for `RadixMultiPrefix` (`eq`, `starts_with`, `between`)
// ================================================================================================

fn scan_rmp_radix_groups(
    scan: FramedScan<'_>,
    rmp: RadixMultiPrefixView<'_>,
    out: &mut [u64],
    mut classify_lane: impl FnMut(u32, usize) -> Verdict,
    mut check_tail: impl FnMut(RadixGroupCtx<'_>, usize, usize, usize, (u32, u32)) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    scan.fp.with_radix_ctx(|ctx| {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in scan.groups(out) {
            let mut active = scan.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            let mut bits = 0u64;
            let mut need_tail = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                match classify_lane(rlen_buf[lane], id_buf[lane] as usize) {
                    Verdict::Reject => {}
                    Verdict::Accept => bits |= 1u64 << lane,
                    Verdict::Undecided => need_tail |= 1u64 << lane,
                }
            }
            if need_tail != 0 {
                fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
                let base = g * PACKED_GROUP_SIZE;
                while need_tail != 0 {
                    let lane = need_tail.trailing_zeros() as usize;
                    need_tail &= need_tail - 1;
                    if check_tail(
                        ctx,
                        base + lane,
                        id_buf[lane] as usize,
                        res_lens[lane] as usize,
                        spans[lane],
                    ) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    })
}

fn filter_eq_radix_multi_prefix(
    scan: FramedScan<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(target_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let rmp = scan
        .fp
        .radix_multi_prefix()?
        .expect("caller checked radix_multi_prefix");
    let mut prefix_ok = [false; RADIX_MULTI_PREFIX_MAX];
    let mut any_ok = false;
    for (id, slot) in prefix_ok.iter_mut().enumerate().take(rmp.prefix_count()) {
        let p = rmp.prefix(id);
        let ok = needle.len() >= p.len() && bytes_eq(&needle[..p.len()], p, ignore_ascii_case);
        *slot = ok;
        any_ok |= ok;
    }
    if !any_ok {
        return Ok(());
    }
    scan_rmp_radix_groups(
        scan,
        rmp,
        out,
        |rlen, id| {
            if rlen != target_len || !prefix_ok[id] {
                Verdict::Reject
            } else if rmp.prefix_len(id) == needle.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        },
        |ctx, row, id, _, span| {
            let tail_expected = &needle[rmp.prefix_len(id)..];
            if ignore_ascii_case {
                radix_row_starts_with_case::<true>(ctx, row, span, tail_expected)
            } else {
                radix_row_starts_with_case::<false>(ctx, row, span, tail_expected)
            }
        },
    )
}

fn filter_starts_with_radix_multi_prefix(
    scan: FramedScan<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(prefix.len()) else {
        return Ok(());
    };
    let rmp = scan
        .fp
        .radix_multi_prefix()?
        .expect("caller checked radix_multi_prefix");
    let mut verdicts = [Verdict::Reject; RADIX_MULTI_PREFIX_MAX];
    let mut any_possible = false;
    for (id, slot) in verdicts.iter_mut().enumerate().take(rmp.prefix_count()) {
        let p = rmp.prefix(id);
        let m = p.len().min(prefix.len());
        *slot = if !bytes_eq(&p[..m], &prefix[..m], ignore_ascii_case) {
            Verdict::Reject
        } else if p.len() >= prefix.len() {
            Verdict::Accept
        } else {
            Verdict::Undecided
        };
        any_possible |= *slot != Verdict::Reject;
    }
    if !any_possible {
        return Ok(());
    }
    scan_rmp_radix_groups(
        scan,
        rmp,
        out,
        |rlen, id| {
            if rlen < min_len {
                Verdict::Reject
            } else {
                verdicts[id]
            }
        },
        |ctx, row, id, _, span| {
            let tail_prefix = &prefix[rmp.prefix_len(id)..];
            if ignore_ascii_case {
                radix_row_starts_with_case::<true>(ctx, row, span, tail_prefix)
            } else {
                radix_row_starts_with_case::<false>(ctx, row, span, tail_prefix)
            }
        },
    )
}

fn filter_between_radix_multi_prefix(
    scan: FramedScan<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let rmp = scan
        .fp
        .radix_multi_prefix()?
        .expect("caller checked radix_multi_prefix");
    let empty_matches = matches_bounds(b"", lower, upper);
    let mut verdicts = [Verdict::Reject; RADIX_MULTI_PREFIX_MAX];
    let mut body_bounds = [(Bound::Unbounded, Bound::Unbounded); RADIX_MULTI_PREFIX_MAX];
    let mut exact_prefix_matches = [false; RADIX_MULTI_PREFIX_MAX];
    let mut any_possible = empty_matches;
    for id in 0..rmp.prefix_count() {
        let p = rmp.prefix(id);
        exact_prefix_matches[id] = matches_bounds(p, lower, upper);
        verdicts[id] = match strip_prefix_from_bounds(p, lower, upper) {
            None => Verdict::Reject,
            Some((Bound::Unbounded, Bound::Unbounded)) => Verdict::Accept,
            Some(bounds) => {
                body_bounds[id] = bounds;
                Verdict::Undecided
            }
        };
        any_possible |= verdicts[id] != Verdict::Reject;
    }
    if !any_possible {
        return Ok(());
    }
    scan_rmp_radix_groups(
        scan,
        rmp,
        out,
        |rlen, id| {
            let rlen_usize = rlen as usize;
            if rlen_usize == 0 {
                return if empty_matches {
                    Verdict::Accept
                } else {
                    Verdict::Reject
                };
            }
            match verdicts[id] {
                Verdict::Undecided if rlen_usize == rmp.prefix_len(id) => {
                    if exact_prefix_matches[id] {
                        Verdict::Accept
                    } else {
                        Verdict::Reject
                    }
                }
                v => v,
            }
        },
        |ctx, row, id, tail_len, span| {
            let (blo, bhi) = body_bounds[id];
            radix_row_matches_bounds(ctx, row, tail_len, span, blo, bhi)
        },
    )
}

// ================================================================================================
// Compressed-domain `Direct + Radix` filters (`eq`, `between`, `starts_with`, `ends_with`, `contains`)
// ================================================================================================

#[inline]
fn patch_page_exceptions(
    scan: FramedScan<'_>,
    exceptions: Option<&RadixExceptions>,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let Some(ex) = exceptions else {
        return;
    };
    let (start_row, end_row) = scan.row_range();
    let base_row = scan.start_word() << BITMAP_WORD_SHIFT;
    for (row_idx, raw) in ex.iter_range(start_row, end_row) {
        let word_idx = row_idx >> BITMAP_WORD_SHIFT;
        let lane = row_idx & BITMAP_WORD_MASK;
        if ((scan.active_word(word_idx) >> lane) & 1) != 0 && pred(raw) {
            set_bit(out, row_idx - base_row);
        }
    }
}

#[inline]
fn build_radix_first_probe(
    meta: &ParsedRadixMeta,
    eval: impl Fn(&[u8], bool, bool) -> Verdict,
) -> RadixFirstProbe {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => RadixFirstProbe::for_nibble16(alphabet, eval),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            RadixFirstProbe::for_skeleton(alphabet, skeleton, eval)
        }
        ParsedRadixMeta::Radix64 { alphabet } => RadixFirstProbe::for_radix64(alphabet, eval),
    }
}

#[inline]
fn build_radix_last_probe(
    meta: &ParsedRadixMeta,
    eval: impl Fn(&[u8], bool) -> Verdict,
) -> RadixLastProbe {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => RadixLastProbe::for_nibble16(alphabet, eval),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            RadixLastProbe::for_skeleton(alphabet, skeleton, eval)
        }
        ParsedRadixMeta::Radix64 { alphabet } => RadixLastProbe::for_radix64(alphabet, eval),
    }
}

#[inline]
fn radix_clean_matches_bounds(
    meta: &ParsedRadixMeta,
    packed: &[u8],
    res_len: usize,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => {
            radix_clean_row_cmp_lcp(meta, packed, res_len, lo).0 != Ordering::Less
        }
        Bound::Excluded(lo) => {
            radix_clean_row_cmp_lcp(meta, packed, res_len, lo).0 == Ordering::Greater
        }
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => {
                radix_clean_row_cmp_lcp(meta, packed, res_len, hi).0 != Ordering::Greater
            }
            Bound::Excluded(hi) => {
                radix_clean_row_cmp_lcp(meta, packed, res_len, hi).0 == Ordering::Less
            }
        }
}

#[inline]
fn radix_row_matches_bounds(
    ctx: RadixGroupCtx<'_>,
    row_id: usize,
    res_len: usize,
    span: (u32, u32),
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => {
            radix_row_cmp_lcp(ctx, row_id, res_len, span, lo).0 != Ordering::Less
        }
        Bound::Excluded(lo) => {
            radix_row_cmp_lcp(ctx, row_id, res_len, span, lo).0 == Ordering::Greater
        }
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => {
                radix_row_cmp_lcp(ctx, row_id, res_len, span, hi).0 != Ordering::Greater
            }
            Bound::Excluded(hi) => {
                radix_row_cmp_lcp(ctx, row_id, res_len, span, hi).0 == Ordering::Less
            }
        }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TryPackCi {
    Packed,
    Impossible,
    AmbiguousCase,
}

fn try_pack_radix_eq_needle(meta: &ParsedRadixMeta, needle: &[u8], packed: &mut Vec<u8>) -> bool {
    packed.clear();
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.try_pack_needle(needle, packed),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.try_pack_needle(needle, packed),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton.matches_row(needle, alphabet) && {
                skeleton.encode(needle, alphabet, packed);
                true
            }
        }
    }
}

fn alphabet_covers_ci<const N: usize>(
    alphabet: &crate::codecs::radix::Alphabet<N>,
    needle: &[u8],
) -> bool {
    let inv = alphabet.inverse();
    needle.iter().all(|&b| {
        inv[usize::from(b)] != crate::codecs::radix::NO_DIGIT
            || (b.is_ascii_alphabetic()
                && inv[usize::from(b ^ 0x20)] != crate::codecs::radix::NO_DIGIT)
    })
}

fn try_pack_radix_eq_needle_ci(
    meta: &ParsedRadixMeta,
    needle: &[u8],
    packed: &mut Vec<u8>,
) -> TryPackCi {
    packed.clear();
    let mut folded = Vec::new();
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => {
            if alphabet.try_fold_ascii_ci(needle, &mut folded) {
                alphabet.encode(&folded, packed);
                TryPackCi::Packed
            } else if !alphabet_covers_ci(alphabet, needle) {
                TryPackCi::Impossible
            } else {
                TryPackCi::AmbiguousCase
            }
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            if alphabet.try_fold_ascii_ci(needle, &mut folded) {
                alphabet.encode(&folded, packed);
                TryPackCi::Packed
            } else if !alphabet_covers_ci(alphabet, needle) {
                TryPackCi::Impossible
            } else {
                TryPackCi::AmbiguousCase
            }
        }
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            let total_len = usize::from(skeleton.total_len());
            if needle.len() != total_len {
                return TryPackCi::Impossible;
            }
            let tmpl = skeleton.template_bytes();
            let mut vars = [0u8; 64];
            let mut vcount = 0usize;
            for (pos, &nb) in needle.iter().enumerate() {
                if skeleton.is_constant_pos(pos) {
                    if !tmpl[pos].eq_ignore_ascii_case(&nb) {
                        return TryPackCi::Impossible;
                    }
                } else {
                    vars[vcount] = nb;
                    vcount += 1;
                }
            }
            if alphabet.try_fold_ascii_ci(&vars[..vcount], &mut folded) {
                alphabet.encode(&folded, packed);
                TryPackCi::Packed
            } else if !alphabet_covers_ci(alphabet, &vars[..vcount]) {
                TryPackCi::Impossible
            } else {
                TryPackCi::AmbiguousCase
            }
        }
    }
}

fn scan_eq_direct_radix_packed(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    (cp_len, target_rlen): (u32, u32),
    packed: &[u8],
    out: &mut [u64],
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut cand = scan.active_word(g);
        if cand == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut matching_len = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            if rlen_buf[lane] == target_rlen {
                matching_len |= 1u64 << lane;
            }
        }
        if matching_len == 0 {
            continue;
        }
        if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
        } else {
            fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        }
        let mut bits = 0u64;
        while matching_len != 0 {
            let lane = matching_len.trailing_zeros() as usize;
            matching_len &= matching_len - 1;
            let (ps, pe) = spans[lane];
            if ps < pe && ctx.radix_view.payload[ps as usize..pe as usize] == *packed {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

fn scan_eq_direct_radix_ambiguous_ci(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    (cp_len, target_rlen): (u32, u32),
    body_needle: &[u8],
    out: &mut [u64],
) {
    let probe = build_radix_first_probe(ctx.meta, |p, _, _| eval_prefix_eq_ci(p, body_needle));
    if probe.is_all_reject() {
        return;
    }
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    let res_len = body_needle.len();
    for (g, out_word) in scan.groups(out) {
        let mut cand = scan.active_word(g);
        if cand == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut matching_len = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            if rlen_buf[lane] == target_rlen {
                matching_len |= 1u64 << lane;
            }
        }
        if matching_len == 0 {
            continue;
        }
        if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
        } else {
            fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        }
        let mut bits = 0u64;
        while matching_len != 0 {
            let lane = matching_len.trailing_zeros() as usize;
            matching_len &= matching_len - 1;
            let (ps, pe) = spans[lane];
            if ps >= pe {
                continue;
            }
            let packed = &ctx.radix_view.payload[ps as usize..pe as usize];
            match probe.probe(packed, res_len) {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << lane,
                Verdict::Undecided => {
                    if radix_clean_row_starts_with_case::<true>(ctx.meta, packed, body_needle) {
                        bits |= 1u64 << lane;
                    }
                }
            }
        }
        *out_word = bits;
    }
}

fn filter_eq_direct_radix(
    scan: FramedScan<'_>,
    target_rlen: u32,
    body_needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
        with_query_scratch(
            |s| &s.packed_needle,
            |packed| {
                let state = if ignore_ascii_case {
                    try_pack_radix_eq_needle_ci(ctx.meta, body_needle, packed)
                } else if try_pack_radix_eq_needle(ctx.meta, body_needle, packed) {
                    TryPackCi::Packed
                } else {
                    TryPackCi::Impossible
                };
                match state {
                    TryPackCi::Packed => scan_eq_direct_radix_packed(
                        scan,
                        ctx,
                        lens,
                        (cp_len, target_rlen),
                        packed,
                        out,
                    ),
                    TryPackCi::AmbiguousCase => scan_eq_direct_radix_ambiguous_ci(
                        scan,
                        ctx,
                        lens,
                        (cp_len, target_rlen),
                        body_needle,
                        out,
                    ),
                    TryPackCi::Impossible => {}
                }
            },
        );
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            bytes_eq(raw, body_needle, ignore_ascii_case)
        });
    })
}

#[inline(always)]
fn eval_first_probe_lanes(
    ctx: RadixGroupCtx<'_>,
    probe: &RadixFirstProbe,
    spans: &[(u32, u32); PACKED_GROUP_SIZE],
    lens_ref: &[u32; PACKED_GROUP_SIZE],
    mut check: u64,
    mut verify_undecided: impl FnMut(&[u8], usize) -> bool,
) -> u64 {
    let mut bits = 0u64;
    while check != 0 {
        let lane = check.trailing_zeros() as usize;
        check &= check - 1;
        let (ps, pe) = spans[lane];
        if ps >= pe {
            continue;
        }
        let packed = &ctx.radix_view.payload[ps as usize..pe as usize];
        let res_len = lens_ref[lane] as usize;
        match probe.probe(packed, res_len) {
            Verdict::Reject => {}
            Verdict::Accept => bits |= 1u64 << lane,
            Verdict::Undecided => {
                if verify_undecided(packed, res_len) {
                    bits |= 1u64 << lane;
                }
            }
        }
    }
    bits
}

#[inline(always)]
fn unpack_radix_cp_spans<'a>(
    ctx: RadixGroupCtx<'_>,
    g: usize,
    glen: usize,
    rlen_buf: &'a [u32; PACKED_GROUP_SIZE],
    res_lens: &'a mut [u32; PACKED_GROUP_SIZE],
    spans: &mut [(u32, u32); PACKED_GROUP_SIZE],
) -> &'a [u32; PACKED_GROUP_SIZE] {
    let cp_len = ctx.cp_len();
    if cp_len == 0 {
        compute_radix_group_spans(ctx, g, rlen_buf, spans);
        rlen_buf
    } else {
        fill_cp_res_lens(cp_len, &rlen_buf[..glen], res_lens);
        compute_radix_group_spans(ctx, g, res_lens, spans);
        res_lens
    }
}

fn filter_between_direct_radix(
    scan: FramedScan<'_>,
    (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
    (empty_matches, exact_cp_matches): (bool, bool),
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
        let probe = build_radix_first_probe(ctx.meta, |p, ex, sl| {
            eval_prefix_between(p, ex, sl, body_lower, body_upper)
        });
        let (all_reject, all_accept) = (probe.is_all_reject(), probe.is_all_accept());
        if !(all_reject && !empty_matches && !exact_cp_matches) {
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            for (g, out_word) in scan.groups(out) {
                let mut cand = scan.active_word(g);
                if cand == 0 {
                    continue;
                }
                let glen = lens.unpack_group(g, &mut rlen_buf);
                let exc_mask = if all_accept {
                    ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g))
                } else {
                    0u64
                };
                let (mut bits, mut check) = (0u64, 0u64);
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    let rlen = rlen_buf[lane];
                    if rlen == 0 {
                        bits |= u64::from(empty_matches) << lane;
                    } else if cp_len > 0 && rlen == cp_len {
                        bits |= u64::from(exact_cp_matches) << lane;
                    } else if all_accept {
                        bits |= u64::from(((exc_mask >> lane) & 1) == 0) << lane;
                    } else if !all_reject {
                        check |= 1u64 << lane;
                    }
                }
                if check != 0 {
                    let lens_ref =
                        unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
                    bits |= eval_first_probe_lanes(
                        ctx,
                        &probe,
                        &spans,
                        lens_ref,
                        check,
                        |packed, rlen| {
                            radix_clean_matches_bounds(
                                ctx.meta, packed, rlen, body_lower, body_upper,
                            )
                        },
                    );
                }
                *out_word = bits;
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            matches_bounds(raw, body_lower, body_upper)
        });
    })
}

fn filter_starts_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    body_prefix: &[u8],
    min_rlen: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    scan.fp.with_radix_ctx(|ctx| {
        let probe = build_radix_first_probe(ctx.meta, |p, ex, _| {
            eval_prefix_starts_with::<IGNORE_ASCII_CASE>(p, ex, body_prefix)
        });
        if !probe.is_all_reject() {
            let all_accept = probe.is_all_accept();
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
            for (g, out_word) in scan.groups(out) {
                let mut cand = scan.active_word(g);
                if cand == 0 {
                    continue;
                }
                let glen = lens.unpack_group(g, &mut rlen_buf);
                let mut check = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    if rlen_buf[lane] >= min_rlen {
                        check |= 1u64 << lane;
                    }
                }
                if check == 0 {
                    continue;
                }
                if all_accept {
                    let exc_mask = ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
                    *out_word = check & !exc_mask;
                    continue;
                }
                let lens_ref =
                    unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
                *out_word =
                    eval_first_probe_lanes(ctx, &probe, &spans, lens_ref, check, |packed, _| {
                        radix_clean_row_starts_with_case::<IGNORE_ASCII_CASE>(
                            ctx.meta,
                            packed,
                            body_prefix,
                        )
                    });
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            raw.len() >= body_prefix.len()
                && bytes_eq(&raw[..body_prefix.len()], body_prefix, IGNORE_ASCII_CASE)
        });
    })
}

#[inline(always)]
fn eval_ends_with_radix_lanes<const IGNORE_ASCII_CASE: bool>(
    ctx: RadixGroupCtx<'_>,
    probe: &RadixLastProbe,
    rbuf: &RadixGroupBuf,
    base: usize,
    mut check: u64,
    suffix: &[u8],
) -> u64 {
    let mut bits = 0u64;
    while check != 0 {
        let lane = check.trailing_zeros() as usize;
        check &= check - 1;
        let res_len = rbuf.res_lens[lane] as usize;
        let (ps, pe) = rbuf.spans[lane];
        if res_len >= suffix.len() {
            if ps >= pe {
                continue;
            }
            let packed = &ctx.radix_view.payload[ps as usize..pe as usize];
            match probe.probe(packed, res_len) {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << lane,
                Verdict::Undecided => {
                    if radix_clean_row_ends_with_case::<IGNORE_ASCII_CASE>(
                        ctx.meta, packed, res_len, suffix,
                    ) {
                        bits |= 1u64 << lane;
                    }
                }
            }
        } else {
            let pref = ctx.row_prefix(rbuf.ids[lane] as usize);
            let pref_need = suffix.len() - res_len;
            if bytes_eq(
                &pref[pref.len() - pref_need..],
                &suffix[..pref_need],
                IGNORE_ASCII_CASE,
            ) && (res_len == 0
                || radix_row_starts_with_case::<IGNORE_ASCII_CASE>(
                    ctx,
                    base + lane,
                    (ps, pe),
                    &suffix[pref_need..],
                ))
            {
                bits |= 1u64 << lane;
            }
        }
    }
    bits
}

fn filter_ends_with_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    suffix: &[u8],
    min_rlen: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
        let probe = build_radix_last_probe(ctx.meta, |tail, full| {
            eval_suffix_ends_with::<IGNORE_ASCII_CASE>(tail, full, suffix)
        });
        let has_prefix = cp_len > 0 || ctx.rmp.is_some();
        if !probe.is_all_reject() || has_prefix {
            let mut rbuf = RadixGroupBuf::new();
            for (g, out_word) in scan.groups(out) {
                let mut cand = scan.active_word(g);
                if cand == 0 {
                    continue;
                }
                let glen = rbuf.lens.unpack(g, lens, None);
                let mut check = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    if rbuf.lens.rlens[lane] >= min_rlen {
                        check |= 1u64 << lane;
                    }
                }
                if check == 0 {
                    continue;
                }
                if let Some(rmp) = ctx.rmp {
                    let _ = rmp.unpack_ids_group(g, &mut rbuf.ids);
                    fill_rmp_res_lens(rmp, &rbuf.lens.rlens[..glen], &rbuf.ids, &mut rbuf.res_lens);
                } else if cp_len == 0 {
                    rbuf.res_lens[..glen].copy_from_slice(&rbuf.lens.rlens[..glen]);
                } else {
                    fill_cp_res_lens(cp_len, &rbuf.lens.rlens[..glen], &mut rbuf.res_lens);
                }
                compute_radix_group_spans(ctx, g, &rbuf.res_lens, &mut rbuf.spans);
                *out_word = eval_ends_with_radix_lanes::<IGNORE_ASCII_CASE>(
                    ctx,
                    &probe,
                    &rbuf,
                    g * PACKED_GROUP_SIZE,
                    check,
                    suffix,
                );
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| {
            raw.len() >= suffix.len()
                && bytes_eq(&raw[raw.len() - suffix.len()..], suffix, IGNORE_ASCII_CASE)
        });
    })
}

/// True iff some non-empty suffix of `cp` equals a strict prefix of `needle`, so `needle` could
/// span across the `cp | body` boundary.
#[inline]
fn has_prefix_needle_overlap(cp: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    let max_k = cp.len().min(needle.len().saturating_sub(1));
    (1..=max_k).any(|k| bytes_eq(&cp[cp.len() - k..], &needle[..k], ignore_ascii_case))
}

/// True iff `needle` can neither occur inside nor straddle any page prefix (`const_prefix` or
/// `RadixMultiPrefix`), so `contains(prefix + body, needle) == contains(body, needle)`.
fn can_use_direct_radix_contains(
    fp: FramedPage<'_>,
    cp: &[u8],
    needle: &[u8],
    ignore_ascii_case: bool,
) -> Result<bool, FrseError> {
    if !cp.is_empty() && has_prefix_needle_overlap(cp, needle, ignore_ascii_case) {
        return Ok(false);
    }
    if let Some(rmp) = fp.radix_multi_prefix()? {
        for id in 0..rmp.prefix_count() {
            let p = rmp.prefix(id);
            if bytes_contains(p, needle, ignore_ascii_case)
                || has_prefix_needle_overlap(p, needle, ignore_ascii_case)
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Shared outer group + active-lane loop for compressed-domain `Direct + Radix` `contains`
/// kernels (`Nibble16`, `SkeletonNibble16`, `Radix64`), supporting optional non-overlapping
/// `const_prefix` or `RadixMultiPrefix`.
#[inline(always)]
fn scan_direct_radix_clean_rows(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_res_len: u32,
    out: &mut [u64],
    mut check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
) {
    let cp_len = ctx.cp_len();
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let lens_ref = if let Some(rmp) = ctx.rmp {
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            &res_lens
        } else if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
            &rlen_buf
        } else {
            fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            &res_lens
        };
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let rlen = lens_ref[lane];
            let (ps, pe) = spans[lane];
            if rlen >= min_res_len
                && ps < pe
                && check_clean_row(rlen as usize, (ps as usize, pe as usize))
            {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

fn filter_contains_direct_nibble16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    needle: &[u8],
    out: &mut [u64],
) {
    let ParsedRadixMeta::Nibble16 { alphabet } = ctx.meta else {
        unreachable!("filter_contains_direct_nibble16 requires Nibble16");
    };
    let mut folded = Vec::new();
    let exact_needle: Option<&[u8]> = if !IGNORE_ASCII_CASE {
        alphabet.covers(needle).then_some(needle)
    } else if alphabet.try_fold_ascii_ci(needle, &mut folded) {
        Some(&folded)
    } else {
        None
    };
    if let Some(target) = exact_needle {
        dispatch!(Level::new(), simd => {
            let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet, true);
            scan_direct_radix_clean_rows(scan, ctx, lens, min_len, out, |rlen, (ps, pe)| {
                nibble16_compressed_contains_simd(
                    simd,
                    &ctx.radix_view.payload[ps..pe],
                    rlen,
                    target,
                    alphabet,
                    &needle_simd,
                )
            });
        });
    } else if IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle) {
        let finder = PreparedSubstring::<true>::new(needle);
        dispatch!(Level::new(), simd => {
            let regs = NibbleSimdRegisters::load(simd, alphabet);
            let scanner = finder.scanner(simd);
            let mut row_buf = Vec::new();
            scan_direct_radix_clean_rows(scan, ctx, lens, min_len, out, |rlen, (ps, _pe)| {
                if row_buf.len() < rlen + 32 {
                    row_buf.resize(rlen + 32, 0);
                }
                decode_nibble16_simd(
                    simd,
                    &ctx.radix_view.payload[ps..],
                    rlen,
                    regs,
                    &mut row_buf,
                );
                scanner.contains(&row_buf[..rlen])
            });
        });
    }
}

fn filter_contains_direct_radix64<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    needle: &[u8],
    out: &mut [u64],
) {
    let ParsedRadixMeta::Radix64 { alphabet } = ctx.meta else {
        unreachable!("filter_contains_direct_radix64 requires Radix64");
    };
    let mut folded = Vec::new();
    let folded_exact: Option<&[u8]> = if !IGNORE_ASCII_CASE {
        alphabet.covers(needle).then_some(needle)
    } else if alphabet.try_fold_ascii_ci(needle, &mut folded) {
        Some(&folded)
    } else {
        None
    };
    if let Some(target) = folded_exact {
        let finder = PreparedSubstring::<false>::new(target);
        scan_radix64_simd_contains(scan, ctx, lens, min_len, (alphabet, finder), out);
    } else if IGNORE_ASCII_CASE && alphabet_covers_ci(alphabet, needle) {
        let finder = PreparedSubstring::<true>::new(needle);
        scan_radix64_simd_contains(scan, ctx, lens, min_len, (alphabet, finder), out);
    }
}

/// Scan a single L1-hot group buffer of decoded rows with one flat SIMD substring search,
/// rejecting matches that straddle row boundaries.
#[inline]
fn scan_tiled_group_contains(
    group_buf: &[u8],
    total_len: usize,
    nlen: usize,
    spans: &[(u8, usize, usize)],
    mut find_next: impl FnMut(&[u8]) -> Option<usize>,
) -> u64 {
    let mut bits = 0u64;
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos + nlen <= total_len {
        let Some(rel) = find_next(&group_buf[pos..total_len]) else {
            break;
        };
        let abs_off = pos + rel;
        while idx < spans.len() && spans[idx].2 <= abs_off {
            idx += 1;
        }
        if idx >= spans.len() {
            break;
        }
        let (lane, _, row_end) = spans[idx];
        if abs_off + nlen <= row_end {
            bits |= 1u64 << lane;
        }
        pos = row_end;
        idx += 1;
    }
    bits
}

#[inline]
fn decode_radix64_group_into_buf<S: fearless_simd::Simd>(
    payload: &[u8],
    r64_regs: Radix64SimdRegisters<S>,
    alphabet: &crate::codecs::radix::Alphabet64,
    (mut active, rlen_buf, rspans): (
        u64,
        &[u32; PACKED_GROUP_SIZE],
        &[(u32, u32); PACKED_GROUP_SIZE],
    ),
    (row_spans, group_buf): (&mut [(u8, usize, usize); PACKED_GROUP_SIZE], &mut Vec<u8>),
) -> (usize, usize) {
    let payload_len = payload.len();
    let (mut count, mut total_len) = (0usize, 0usize);
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let rlen = rlen_buf[lane] as usize;
        let (ps, pe) = (rspans[lane].0 as usize, rspans[lane].1 as usize);
        if ps >= pe {
            continue;
        }
        if group_buf.len() < total_len + rlen + 64 {
            group_buf.resize(total_len + rlen + 64, 0);
        }
        if ps + 64 <= payload_len {
            decode_radix64_simd(
                payload,
                ps..pe,
                rlen,
                r64_regs,
                alphabet,
                &mut group_buf[total_len..],
            );
        } else {
            decode_radix64_scalar(
                &payload[ps..pe],
                rlen,
                alphabet,
                &mut group_buf[total_len..total_len + rlen],
            );
        }
        row_spans[count] = (
            u8::try_from(lane).expect("lane < PACKED_GROUP_SIZE (64)"),
            total_len,
            total_len + rlen,
        );
        count += 1;
        total_len += rlen;
    }
    (count, total_len)
}

fn scan_radix64_simd_contains<const CI: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    (alphabet, finder): (&crate::codecs::radix::Alphabet64, PreparedSubstring<'_, CI>),
    out: &mut [u64],
) {
    let nlen = min_len as usize;
    let cp_len = ctx.cp_len();
    let len_range = LenRange {
        min: min_len,
        max_incl: u32::MAX,
    };
    dispatch!(Level::new(), simd => {
        let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
        let scanner = finder.scanner(simd);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut rspans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        let mut row_spans = [(0u8, 0usize, 0usize); PACKED_GROUP_SIZE];
        let mut group_buf = Vec::new();
        for (g, out_word) in scan.groups(out) {
            let mut active = scan.active_word(g) & !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let lens_ref = if let Some(rmp) = ctx.rmp {
                let _ = rmp.unpack_ids_group(g, &mut id_buf);
                fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
                &res_lens
            } else if cp_len == 0 {
                &rlen_buf
            } else {
                fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
                &res_lens
            };
            active = filter_active_by_len_range(active, lens_ref, len_range);
            if active == 0 {
                continue;
            }
            compute_radix_group_spans(ctx, g, lens_ref, &mut rspans);
            let (count, total_len) = decode_radix64_group_into_buf(
                ctx.radix_view.payload,
                r64_regs,
                alphabet,
                (active, lens_ref, &rspans),
                (&mut row_spans, &mut group_buf),
            );
            *out_word = scan_tiled_group_contains(
                &group_buf,
                total_len,
                nlen,
                &row_spans[..count],
                |s| scanner.find(s),
            );
        }
    });
}

fn fill_all_clean_radix_rows(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    out: &mut [u64],
) {
    let cp_len = ctx.cp_len() as usize;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = lens.unpack_group(g, &mut rlen_buf);
        if let Some(rmp) = ctx.rmp {
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
        }
        active &= !ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g));
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let plen = ctx
                .rmp
                .map_or(cp_len, |rmp| rmp.prefix_len(id_buf[lane] as usize));
            if (rlen_buf[lane] as usize) > plen {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

fn filter_contains_direct_skeleton<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    needle: &[u8],
    out: &mut [u64],
) {
    let ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } = ctx.meta else {
        unreachable!("filter_contains_direct_skeleton requires SkeletonNibble16");
    };
    let plan = SkeletonContainsPlan::build::<IGNORE_ASCII_CASE>(skeleton, alphabet, needle);
    match plan {
        SkeletonContainsPlan::NoneClean => return,
        SkeletonContainsPlan::AllClean => {
            fill_all_clean_radix_rows(scan, ctx, lens, out);
            return;
        }
        SkeletonContainsPlan::ExactU128(_)
        | SkeletonContainsPlan::ExactNibbles { .. }
        | SkeletonContainsPlan::MaskNibbles { .. } => {}
    }
    let has_delim = needle
        .iter()
        .any(|&b| skeleton.has_constant_byte_case::<IGNORE_ASCII_CASE>(b));
    let mut folded = Vec::new();
    let simd_needle: Option<&[u8]> = if !has_delim && plan.alignment_count() > 4 {
        if !IGNORE_ASCII_CASE {
            alphabet.covers(needle).then_some(needle)
        } else if alphabet.try_fold_ascii_ci(needle, &mut folded) {
            Some(&folded)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(target) = simd_needle {
        let var_len = usize::from(skeleton.variable_len());
        dispatch!(Level::new(), simd => {
            let needle_simd = NibbleNeedleSimd::prepare(simd, target, alphabet, true);
            scan_direct_radix_clean_rows(scan, ctx, lens, 0, out, |_, (ps, pe)| {
                let packed = &ctx.radix_view.payload[ps..pe];
                nibble16_compressed_contains_simd(
                    simd,
                    packed,
                    var_len,
                    target,
                    alphabet,
                    &needle_simd,
                ) && plan.matches_packed(packed)
            });
        });
    } else {
        scan_direct_radix_clean_rows(scan, ctx, lens, 0, out, |_, (ps, pe)| {
            plan.matches_packed(&ctx.radix_view.payload[ps..pe])
        });
    }
}

fn filter_contains_direct_radix<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    needle: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let lens = scan.fp.row_lens()?;
    let exc_finder = PreparedSubstring::<IGNORE_ASCII_CASE>::new(needle);

    scan.fp.with_radix_ctx(|ctx| {
        match ctx.meta {
            ParsedRadixMeta::Nibble16 { .. } => {
                filter_contains_direct_nibble16::<IGNORE_ASCII_CASE>(
                    scan, ctx, lens, min_len, needle, out,
                );
            }
            ParsedRadixMeta::SkeletonNibble16 { .. } => {
                filter_contains_direct_skeleton::<IGNORE_ASCII_CASE>(scan, ctx, lens, needle, out);
            }
            ParsedRadixMeta::Radix64 { .. } => {
                filter_contains_direct_radix64::<IGNORE_ASCII_CASE>(
                    scan, ctx, lens, min_len, needle, out,
                );
            }
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| exc_finder.contains(raw));
    })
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
