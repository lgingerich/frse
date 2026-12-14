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
use std::ops::{Bound, Range};

use fearless_simd::{Level, dispatch};

use super::{
    FrsePage, ParsedRadixMeta, RADIX_MULTI_PREFIX_MAX, RadixGroupCtx, RadixMultiPrefixView,
    RadixPayloadView, RawPayloadView, SymbolPayloadView, bitmap_words, compute_radix_group_spans,
    decode_radix_row_prefix, radix_row_starts_with, sorted_binary_search,
    sorted_partition_point_le, sorted_partition_point_lt, with_page_radix_exceptions,
    with_page_symbol_table,
};
use crate::block::DELTA16_GROUP_SIZE;
use crate::block::layout::{FramedLayout, ResidualLayout, SectionSpan, ValidatedLayout};
use crate::block::like::{CompiledLikeMatcher, LikePattern, LikePreFilter};
use crate::codecs::mini_block::MiniBlockIdsView;
use crate::codecs::radix::{
    NibbleNeedleSimd, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters, RadixExceptions,
    SkeletonSimdRegisters, decode_radix64_scalar, decode_radix64_simd,
    nibble16_compressed_contains_simd,
};
use crate::codecs::symbol::query::{NFA_PATTERN_LEN_MAX, NfaFilter};
use crate::codecs::symbol::{
    NeedleHeads, SymbolTable, Verdict, symbol_early_exit_compare, symbol_early_exit_ends_with,
    symbol_early_exit_ends_with_ignore_ascii_case, symbol_early_exit_eq,
    symbol_early_exit_eq_ignore_ascii_case, symbol_early_exit_starts_with,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::errors::FrseError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, init_bitmap, set_bit,
    word_tail_mask,
};
use crate::util::bytes::{PreparedSubstring, next_prefix_upper_bound};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::PACKED_GROUP_SIZE;

const LIKE_PREFILTER_STAGES_MAX: usize = 4;

/// Per-thread reusable scratch buffers for [`PageFilter`] calls.
///
/// Every slot uses [`Cell::take`] / [`Cell::set`] so re-entrant and unwinding calls are safe.
struct QueryScratch {
    packed_needle: Cell<Vec<u8>>,
    nfa_mask: Cell<Vec<u64>>,
    nfa_start: Cell<Vec<u8>>,
    range_mask: Cell<Vec<u64>>,
    verdicts: Cell<Vec<Verdict>>,
}

impl QueryScratch {
    const fn new() -> Self {
        Self {
            packed_needle: Cell::new(Vec::new()),
            nfa_mask: Cell::new(Vec::new()),
            nfa_start: Cell::new(Vec::new()),
            range_mask: Cell::new(Vec::new()),
            verdicts: Cell::new(Vec::new()),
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

    fn run_filter(
        &self,
        output_bitmap: &mut Vec<u64>,
        run: impl FnOnce(Option<&[u64]>, &mut Vec<u64>) -> Result<(), FrseError>,
    ) -> Result<(), FrseError> {
        let Some((start, end)) = self.row_range else {
            return run(self.selection_mask, output_bitmap);
        };
        let row_count = self.page.row_count();
        FrseError::check_range(&(start..end), row_count)?;
        if start == 0 && end == row_count {
            return run(self.selection_mask, output_bitmap);
        }
        let start_usize = start as usize;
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
        with_query_scratch(
            |scratch| &scratch.range_mask,
            |block_mask| {
                build_range_selection_mask(
                    block_mask,
                    row_count as usize,
                    start_usize,
                    range_len,
                    self.selection_mask,
                );
                run(Some(block_mask.as_slice()), output_bitmap)?;
                extract_range_bitmap_in_place(output_bitmap, start_usize, range_len);
                Ok(())
            },
        )
    }

    /// Vectorized `= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn eq(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            if self.ignore_ascii_case {
                filter_eq_ci(self.page, needle, mask, out)
            } else {
                filter_eq_exact(self.page, needle, mask, out)
            }
        })
    }

    /// Vectorized `!= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            if self.ignore_ascii_case {
                filter_eq_ci(self.page, needle, mask, out)?;
            } else {
                filter_eq_exact(self.page, needle, mask, out)?;
            }
            invert_within_active(self.page, mask, out);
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
        self.run_filter(output_bitmap, |mask, out| {
            filter_between(self.page, lower, upper, mask, out)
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
        self.run_filter(output_bitmap, |mask, out| {
            filter_in_values(self.page, needles, self.ignore_ascii_case, mask, out)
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
        self.run_filter(output_bitmap, |mask, out| {
            filter_starts_with(self.page, prefix, self.ignore_ascii_case, mask, out)
        })
    }

    /// Vectorized `LIKE '%suffix'` suffix filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            filter_ends_with(self.page, suffix, self.ignore_ascii_case, mask, out)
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
        self.run_filter(output_bitmap, |mask, out| {
            filter_contains(self.page, needle, self.ignore_ascii_case, mask, out)
        })
    }

    /// Vectorized SQL `LIKE` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn like(&self, pattern: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            if self.ignore_ascii_case {
                filter_like::<true>(self.page, pattern, mask, out)
            } else {
                filter_like::<false>(self.page, pattern, mask, out)
            }
        })
    }

    /// Vectorized `IS NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn is_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            let row_count = self.page.row_count() as usize;
            let words = bitmap_words(row_count);
            if let Some(m) = mask
                && m.len() < words
            {
                return Err(FrseError::buffer_too_small(words as u64));
            }
            init_bitmap(out, row_count);
            let validity = self.page.page_validity();
            for (word_idx, dst) in out.iter_mut().enumerate().take(words) {
                let count = (row_count - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
                let tail = word_tail_mask(count);
                let sel = mask.map_or(tail, |m| m[word_idx] & tail);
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
        self.run_filter(output_bitmap, |mask, out| {
            filter_all_active_valid(self.page, mask, out)
        })
    }
}

// ================================================================================================
// Shared active-row, WholeDictionary, and Direct+Symbol verdict helpers
// ================================================================================================

fn filter_all_active_valid(
    page: FrsePage<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    let row_count = page.row_count() as usize;
    let words = bitmap_words(row_count);
    if let Some(m) = selection_mask
        && m.len() < words
    {
        return Err(FrseError::buffer_too_small(words as u64));
    }
    init_bitmap(out, row_count);
    if page.all_null() {
        return Ok(());
    }
    let validity = page.page_validity();
    for (word_idx, dst) in out.iter_mut().enumerate().take(words) {
        let valid = validity.word(word_idx, row_count);
        *dst = selection_mask.map_or(valid, |m| m[word_idx] & valid);
    }
    Ok(())
}

fn invert_within_active(page: FrsePage<'_>, selection_mask: Option<&[u64]>, out: &mut [u64]) {
    let row_count = page.row_count() as usize;
    let words = bitmap_words(row_count);
    let validity = page.page_validity();
    for (word_idx, dst) in out.iter_mut().enumerate().take(words) {
        let valid = validity.word(word_idx, row_count);
        let active = selection_mask.map_or(valid, |m| m[word_idx] & valid);
        *dst = active & !*dst;
    }
}

#[inline(always)]
fn active_word(page: FrsePage<'_>, selection_mask: Option<&[u64]>, word_idx: usize) -> u64 {
    let valid = page
        .page_validity()
        .word(word_idx, page.row_count() as usize);
    selection_mask.map_or(valid, |m| m[word_idx] & valid)
}

fn prepare_output(
    page: FrsePage<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<bool, FrseError> {
    let row_count = page.row_count() as usize;
    let words = bitmap_words(row_count);
    if let Some(m) = selection_mask
        && m.len() < words
    {
        return Err(FrseError::buffer_too_small(words as u64));
    }
    init_bitmap(out, row_count);
    Ok(row_count > 0 && !page.all_null())
}

/// Evaluate a filter on `WholeDictionary`'s embedded `Framed` `DICT_PAGE` to produce matching
/// dictionary IDs, then project those hits through `MiniBlockIdsView`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal WholeDictionary delegation helper"
)]
fn filter_whole_dict_delegated(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    eval_dict: impl FnOnce(FrsePage<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let dict_page = page.dict_page(dict_span, dict_layout);
    let mut hit_bits = Vec::new();
    eval_dict(dict_page, &mut hit_bits)?;
    if hit_bits.iter().all(|&w| w == 0) {
        return Ok(());
    }
    let ids = MiniBlockIdsView::open_trusted(
        ids_span.slice(page.bytes),
        page.row_count(),
        dict_layout.header.num_rows,
    )?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), page.row_count())?;
    ids.filter_hit_set(&hit_bits, active, out);
    Ok(())
}

#[derive(Clone, Copy)]
enum TokenProbe {
    First,
    Last,
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared Direct+Symbol verdict scanner across eq/range/in/prefix/suffix"
)]
fn scan_direct_symbol_verdicts(
    page: FrsePage<'_>,
    row_lens_span: SectionSpan,
    symbol_table_span: SectionSpan,
    payload_span: SectionSpan,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    probe: TokenProbe,
    build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
    mut precheck: impl FnMut(u32) -> Option<bool>,
    mut check_undecided: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> bool,
) -> Result<(), FrseError> {
    let num_rows = page.row_count();
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let sym_view = SymbolPayloadView::open_trusted(payload_span.slice(page.bytes), num_rows)?;
    with_page_symbol_table(symbol_table_span.slice(page.bytes), |table| {
        with_query_scratch(
            |s| &s.verdicts,
            |vbuf| {
                build_verdicts(table, vbuf);
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
                for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
                    let mut active = active_word(page, selection_mask, g);
                    if active == 0 {
                        continue;
                    }
                    let glen = lens.unpack_group(g, &mut rlen_buf);
                    let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
                    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                    tok_offsets[0] = sym_view.tok_counts.group_cum(g) as usize;
                    for i in 0..glen {
                        tok_offsets[i + 1] = tok_offsets[i] + tcnt_buf[i] as usize;
                    }
                    let mut bits = 0u64;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let rlen = rlen_buf[lane];
                        if let Some(decided) = precheck(rlen) {
                            if decided {
                                bits |= 1u64 << lane;
                            }
                            continue;
                        }
                        let tstart = tok_offsets[lane];
                        let tend = tok_offsets[lane + 1];
                        let probe_idx = match probe {
                            TokenProbe::First => tstart,
                            TokenProbe::Last => tend - 1,
                        };
                        let code = table.token_at(sym_view.stream, probe_idx);
                        let matched = match vbuf[code] {
                            Verdict::Reject => false,
                            Verdict::Accept => true,
                            Verdict::Undecided => {
                                check_undecided(table, sym_view.stream, rlen, tstart..tend)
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

#[inline]
fn slice_byte_mask(bytes: &[u8]) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for &b in bytes {
        mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    mask
}

#[inline]
fn mask_covers_needle(mask: &[u64; 4], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if !ignore_ascii_case {
        return needle
            .iter()
            .all(|&b| (mask[usize::from(b >> 6)] & (1u64 << (b & 63))) != 0);
    }
    needle.iter().all(|&b| {
        if b.is_ascii_alphabetic() {
            let lo = b.to_ascii_lowercase();
            let hi = b.to_ascii_uppercase();
            ((mask[usize::from(lo >> 6)] & (1u64 << (lo & 63))) != 0)
                || ((mask[usize::from(hi >> 6)] & (1u64 << (hi & 63))) != 0)
        } else {
            (mask[usize::from(b >> 6)] & (1u64 << (b & 63))) != 0
        }
    })
}

type ByteBounds<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

/// Strip a known non-empty (or empty) leading `prefix` from `(lower, upper)` bounds.
///
/// Returns `None` if no string `prefix || body` (`body: &[u8]`) can satisfy `(lower, upper)`.
/// Otherwise returns `Some((body_lower, body_upper))` such that for every `body: &[u8]`,
/// `matches_bounds(prefix || body, lower, upper) == matches_bounds(body, body_lower, body_upper)`.
#[inline]
fn strip_prefix_from_bounds<'b>(
    prefix: &[u8],
    lower: Bound<&'b [u8]>,
    upper: Bound<&'b [u8]>,
) -> Option<ByteBounds<'b>> {
    let body_lower = match lower {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(lo) => {
            let m = prefix.len().min(lo.len());
            match prefix[..m].cmp(&lo[..m]) {
                Ordering::Less => return None,
                Ordering::Greater => Bound::Unbounded,
                Ordering::Equal if lo.len() <= prefix.len() => Bound::Unbounded,
                Ordering::Equal => Bound::Included(&lo[prefix.len()..]),
            }
        }
        Bound::Excluded(lo) => {
            let m = prefix.len().min(lo.len());
            match prefix[..m].cmp(&lo[..m]) {
                Ordering::Less => return None,
                Ordering::Greater => Bound::Unbounded,
                Ordering::Equal if lo.len() < prefix.len() => Bound::Unbounded,
                Ordering::Equal if lo.len() == prefix.len() => Bound::Excluded(b"".as_slice()),
                Ordering::Equal => Bound::Excluded(&lo[prefix.len()..]),
            }
        }
    };
    let body_upper = match upper {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(hi) => {
            let m = prefix.len().min(hi.len());
            match prefix[..m].cmp(&hi[..m]) {
                Ordering::Greater => return None,
                Ordering::Less => Bound::Unbounded,
                Ordering::Equal if hi.len() < prefix.len() => return None,
                Ordering::Equal if hi.len() == prefix.len() => Bound::Included(b"".as_slice()),
                Ordering::Equal => Bound::Included(&hi[prefix.len()..]),
            }
        }
        Bound::Excluded(hi) => {
            let m = prefix.len().min(hi.len());
            match prefix[..m].cmp(&hi[..m]) {
                Ordering::Greater => return None,
                Ordering::Less => Bound::Unbounded,
                Ordering::Equal if hi.len() <= prefix.len() => return None,
                Ordering::Equal => Bound::Excluded(&hi[prefix.len()..]),
            }
        }
    };
    Some((body_lower, body_upper))
}

fn filter_framed_len_eq(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens: SectionSpan,
    target_len: u32,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = IndexedPackedU32::open_trusted(row_lens.slice(page.bytes), num_rows)?;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut bits = 0u64;
        for (lane, &rlen) in rlen_buf[..glen].iter().enumerate() {
            if rlen == target_len {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits & active;
    }
    Ok(())
}

fn filter_framed_nonempty_active(
    page: FrsePage<'_>,
    framed: FramedLayout,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let row_count = page.row_count() as usize;
    let words = bitmap_words(row_count);
    if framed.const_prefix.is_some() && !framed.header.const_prefix_allows_empty() {
        for (g, out_word) in out.iter_mut().enumerate().take(words) {
            *out_word = active_word(page, selection_mask, g);
        }
        return Ok(());
    }
    let lens =
        IndexedPackedU32::open_trusted(framed.row_lens.slice(page.bytes), framed.header.num_rows)?;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut bits = 0u64;
        for (lane, &rlen) in rlen_buf[..glen].iter().enumerate() {
            if rlen > 0 {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits & active;
    }
    Ok(())
}

// ================================================================================================
// Equality (`eq` exact & ASCII CI)
// ================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "internal whole-dictionary exact equality filter"
)]
fn filter_whole_dict_eq(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let dict_page = page.dict_page(dict_span, dict_layout);
    let Ok(target_id) = sorted_binary_search(dict_page, needle)? else {
        return Ok(());
    };
    let ids_view = MiniBlockIdsView::open_trusted(
        ids_span.slice(page.bytes),
        page.row_count(),
        dict_layout.header.num_rows,
    )?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), page.row_count())?;
    ids_view.filter_id_eq(target_id, active, out);
    Ok(())
}

fn filter_eq_exact(
    page: FrsePage<'_>,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? || !page.prune().might_contain(needle) {
        return Ok(());
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_eq(
            page,
            dict_page,
            dict_layout,
            ids,
            needle,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed(framed) => {
            filter_eq_framed(page, framed, needle, false, selection_mask, out)
        }
    }
}

fn filter_eq_framed(
    page: FrsePage<'_>,
    framed: FramedLayout,
    needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = framed.const_prefix_slice(page.bytes);
    if needle.is_empty() {
        if !cp.is_empty() && !framed.header.const_prefix_allows_empty() {
            return Ok(());
        }
        return filter_framed_len_eq(
            page,
            framed.header.num_rows,
            framed.row_lens,
            0,
            selection_mask,
            out,
        );
    }
    let Ok(target_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let body_needle = if cp.is_empty() {
        needle
    } else if needle.len() < cp.len() || !bytes_eq(&needle[..cp.len()], cp, ignore_ascii_case) {
        return Ok(());
    } else if needle.len() == cp.len() {
        return filter_framed_len_eq(
            page,
            framed.header.num_rows,
            framed.row_lens,
            target_len,
            selection_mask,
            out,
        );
    } else {
        &needle[cp.len()..]
    };
    filter_eq_framed_body(
        page,
        framed,
        needle,
        body_needle,
        target_len,
        ignore_ascii_case,
        selection_mask,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal framed equality residual dispatcher"
)]
fn filter_eq_framed_body(
    page: FrsePage<'_>,
    framed: FramedLayout,
    needle: &[u8],
    body_needle: &[u8],
    target_len: u32,
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if framed.delta16_prefix_lens().is_none() {
        match framed.residuals {
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => {
                return filter_eq_direct_symbol(
                    page,
                    framed.row_lens,
                    symbol_table,
                    payload,
                    target_len,
                    body_needle,
                    ignore_ascii_case,
                    selection_mask,
                    out,
                );
            }
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions,
                payload,
            } => {
                if let Some(rmp_span) = framed.radix_multi_prefix() {
                    return filter_eq_radix_multi_prefix(
                        page,
                        framed.header.num_rows,
                        framed.row_lens,
                        rmp_span,
                        mode,
                        meta,
                        exceptions,
                        payload,
                        needle,
                        ignore_ascii_case,
                        selection_mask,
                        out,
                    );
                }
                if !ignore_ascii_case {
                    return filter_eq_direct_radix(
                        page,
                        framed.header.num_rows,
                        framed.row_lens,
                        framed.const_prefix.map_or(0u32, |s| s.len),
                        mode,
                        meta,
                        exceptions,
                        payload,
                        target_len,
                        body_needle,
                        selection_mask,
                        out,
                    );
                }
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => {}
        }
    }
    filter_framed_rows(
        page,
        selection_mask,
        out,
        Some(needle.len()..needle.len() + 1),
        |row| bytes_eq(row, needle, ignore_ascii_case),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol equality verdict scanner"
)]
fn filter_eq_direct_symbol(
    page: FrsePage<'_>,
    row_lens: SectionSpan,
    symbol_table: SectionSpan,
    payload: SectionSpan,
    target_len: u32,
    body_needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    scan_direct_symbol_verdicts(
        page,
        row_lens,
        symbol_table,
        payload,
        selection_mask,
        out,
        TokenProbe::First,
        |t, v| {
            if ignore_ascii_case {
                let _ = t.build_eq_ignore_ascii_case_verdicts(body_needle, v);
            } else {
                let _ = t.build_eq_verdicts(body_needle, v);
            }
        },
        |rlen| (rlen != target_len).then_some(false),
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_eq_ignore_ascii_case(t, s, toks, body_needle)
            } else {
                symbol_early_exit_eq(t, s, toks, body_needle)
            }
        },
    )
}

fn filter_eq_ci(
    page: FrsePage<'_>,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_delegated(
            page,
            dict_page,
            dict_layout,
            ids,
            selection_mask,
            out,
            |dp, hits| dp.filter().ignore_ascii_case().eq(needle, hits),
        ),
        ValidatedLayout::Framed(framed) => {
            filter_eq_framed(page, framed, needle, true, selection_mask, out)
        }
    }
}

// ================================================================================================
// Range comparisons (`lt`, `le`, `gt`, `ge`, `between`)
// ================================================================================================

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

#[expect(
    clippy::too_many_arguments,
    reason = "internal whole-dictionary range filter"
)]
fn filter_whole_dict_between(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let dict_page = page.dict_page(dict_span, dict_layout);
    let dict_count = dict_layout.header.num_rows;
    let start = match lower {
        Bound::Unbounded => 0,
        Bound::Included(lo) => sorted_partition_point_lt(dict_page, lo)?,
        Bound::Excluded(lo) => sorted_partition_point_le(dict_page, lo)?,
    };
    let end = match upper {
        Bound::Unbounded => dict_count,
        Bound::Included(hi) => sorted_partition_point_le(dict_page, hi)?,
        Bound::Excluded(hi) => sorted_partition_point_lt(dict_page, hi)?,
    };
    if start >= end {
        return Ok(());
    }
    let ids_view =
        MiniBlockIdsView::open_trusted(ids_span.slice(page.bytes), page.row_count(), dict_count)?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), page.row_count())?;
    ids_view.filter_id_range(start..end, active, out);
    Ok(())
}

fn filter_between(
    page: FrsePage<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)?
        || !page.prune().might_contain_range(lower, upper)
    {
        return Ok(());
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_between(
            page,
            dict_page,
            dict_layout,
            ids,
            lower,
            upper,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed(framed) => {
            filter_between_framed(page, framed, lower, upper, selection_mask, out)
        }
    }
}

fn filter_between_framed(
    page: FrsePage<'_>,
    framed: FramedLayout,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = framed.const_prefix_slice(page.bytes);
    if !cp.is_empty() {
        return filter_between_const_prefix(page, framed, cp, (lower, upper), selection_mask, out);
    }
    if let Some(rmp_span) = framed.radix_multi_prefix()
        && let ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } = framed.residuals
    {
        return filter_between_radix_multi_prefix(
            page,
            framed.header.num_rows,
            framed.row_lens,
            rmp_span,
            mode,
            meta,
            exceptions,
            payload,
            lower,
            upper,
            selection_mask,
            out,
        );
    }
    let empty_matches = matches_bounds(b"", lower, upper);
    if framed.delta16_prefix_lens().is_none()
        && let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = framed.residuals
    {
        return scan_direct_symbol_verdicts(
            page,
            framed.row_lens,
            symbol_table,
            payload,
            selection_mask,
            out,
            TokenProbe::First,
            |t, v| {
                let _ = build_between_verdicts(t, lower, upper, v);
            },
            |rlen| (rlen == 0).then_some(empty_matches),
            |t, s, _, toks| symbol_matches_bounds(t, s, toks, lower, upper),
        );
    }
    filter_framed_rows(page, selection_mask, out, None, |row| {
        matches_bounds(row, lower, upper)
    })
}

fn filter_between_const_prefix(
    page: FrsePage<'_>,
    framed: FramedLayout,
    cp: &[u8],
    bounds: ByteBounds<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let (lower, upper) = bounds;
    let empty_matches = matches_bounds(b"", lower, upper);
    let Some((body_lower, body_upper)) = strip_prefix_from_bounds(cp, lower, upper) else {
        if empty_matches && framed.header.const_prefix_allows_empty() {
            return filter_framed_len_eq(
                page,
                framed.header.num_rows,
                framed.row_lens,
                0,
                selection_mask,
                out,
            );
        }
        return Ok(());
    };
    if matches!(
        (body_lower, body_upper),
        (Bound::Unbounded, Bound::Unbounded)
    ) {
        if empty_matches || !framed.header.const_prefix_allows_empty() {
            let words = bitmap_words(page.row_count() as usize);
            for (g, out_word) in out.iter_mut().enumerate().take(words) {
                *out_word = active_word(page, selection_mask, g);
            }
            return Ok(());
        }
        return filter_framed_nonempty_active(page, framed, selection_mask, out);
    }
    if framed.delta16_prefix_lens().is_none()
        && let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = framed.residuals
    {
        let cp_len_u32: u32 = narrow(cp.len());
        let exact_cp_matches = matches_bounds(cp, lower, upper);
        return scan_direct_symbol_verdicts(
            page,
            framed.row_lens,
            symbol_table,
            payload,
            selection_mask,
            out,
            TokenProbe::First,
            |t, v| {
                let _ = build_between_verdicts(t, body_lower, body_upper, v);
            },
            |rlen| {
                if rlen == 0 {
                    Some(empty_matches)
                } else if rlen == cp_len_u32 {
                    Some(exact_cp_matches)
                } else {
                    None
                }
            },
            |t, s, _, toks| symbol_matches_bounds(t, s, toks, body_lower, body_upper),
        );
    }
    filter_framed_rows(page, selection_mask, out, None, |row| {
        matches_bounds(row, lower, upper)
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

fn build_between_verdicts<'v>(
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
        (Bound::Included(lo), Bound::Included(hi)) => {
            let _ = table.build_ge_verdicts(lo, vbuf);
            table.intersect_upper_verdicts(hi, true, vbuf);
            vbuf
        }
        (Bound::Included(lo), Bound::Excluded(hi)) => {
            let _ = table.build_ge_verdicts(lo, vbuf);
            table.intersect_upper_verdicts(hi, false, vbuf);
            vbuf
        }
        (Bound::Excluded(lo), Bound::Included(hi)) => {
            let _ = table.build_gt_verdicts(lo, vbuf);
            table.intersect_upper_verdicts(hi, true, vbuf);
            vbuf
        }
        (Bound::Excluded(lo), Bound::Excluded(hi)) => {
            let _ = table.build_gt_verdicts(lo, vbuf);
            table.intersect_upper_verdicts(hi, false, vbuf);
            vbuf
        }
    }
}

// ================================================================================================
// IN values
// ================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "internal whole-dictionary exact IN-set filter"
)]
fn filter_whole_dict_in_exact(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    needles: &[&[u8]],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let dict_page = page.dict_page(dict_span, dict_layout);
    let dict_count = dict_layout.header.num_rows;
    let mut hit_bits = vec![0u64; bitmap_words(dict_count as usize)];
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
    let ids_view =
        MiniBlockIdsView::open_trusted(ids_span.slice(page.bytes), page.row_count(), dict_count)?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), page.row_count())?;
    ids_view.filter_hit_set(&hit_bits, active, out);
    Ok(())
}

fn filter_in_values(
    page: FrsePage<'_>,
    needles: &[&[u8]],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? || needles.is_empty() {
        return Ok(());
    }
    if needles.len() == 1 {
        return if ignore_ascii_case {
            filter_eq_ci(page, needles[0], selection_mask, out)
        } else {
            filter_eq_exact(page, needles[0], selection_mask, out)
        };
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } if !ignore_ascii_case => filter_whole_dict_in_exact(
            page,
            dict_page,
            dict_layout,
            ids,
            needles,
            selection_mask,
            out,
        ),
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_delegated(
            page,
            dict_page,
            dict_layout,
            ids,
            selection_mask,
            out,
            |dp, hits| dp.filter().ignore_ascii_case().in_values(needles, hits),
        ),
        ValidatedLayout::Framed(framed) => filter_in_values_framed(
            page,
            framed,
            needles,
            ignore_ascii_case,
            selection_mask,
            out,
        ),
    }
}

fn filter_in_values_framed(
    page: FrsePage<'_>,
    framed: FramedLayout,
    needles: &[&[u8]],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if !ignore_ascii_case
        && framed.delta16_prefix_lens().is_none()
        && let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = framed.residuals
    {
        let cp = framed.const_prefix_slice(page.bytes);
        if cp.is_empty() {
            return filter_in_direct_symbol(
                page,
                framed.row_lens,
                symbol_table,
                payload,
                needles,
                selection_mask,
                out,
            );
        }
        return filter_in_direct_symbol_const_prefix(
            page,
            framed,
            cp,
            symbol_table,
            payload,
            needles,
            selection_mask,
            out,
        );
    }
    let min_len = needles.iter().map(|n| n.len()).min().unwrap_or(0);
    let max_len = needles.iter().map(|n| n.len()).max().unwrap_or(0);
    filter_framed_rows(
        page,
        selection_mask,
        out,
        Some(min_len..max_len.saturating_add(1)),
        |row| {
            if ignore_ascii_case {
                needles
                    .iter()
                    .any(|&n| row.len() == n.len() && row.eq_ignore_ascii_case(n))
            } else {
                needles.contains(&row)
            }
        },
    )
}

fn filter_framed_empty_or_cp_len(
    page: FrsePage<'_>,
    framed: FramedLayout,
    match_empty: bool,
    match_cp_len: Option<u32>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if !match_empty && match_cp_len.is_none() {
        return Ok(());
    }
    let lens =
        IndexedPackedU32::open_trusted(framed.row_lens.slice(page.bytes), framed.header.num_rows)?;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut bits = 0u64;
        for (lane, &rlen) in rlen_buf[..glen].iter().enumerate() {
            if (match_empty && rlen == 0) || match_cp_len == Some(rlen) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits & active;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol const_prefix IN helper"
)]
fn filter_in_direct_symbol_const_prefix(
    page: FrsePage<'_>,
    framed: FramedLayout,
    cp: &[u8],
    symbol_table: SectionSpan,
    payload: SectionSpan,
    needles: &[&[u8]],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp_len_u32: u32 = narrow(cp.len());
    let has_empty =
        framed.header.const_prefix_allows_empty() && needles.iter().any(|n| n.is_empty());
    let has_exact_cp = needles.contains(&cp);
    let body_needles: Vec<&[u8]> = needles
        .iter()
        .filter_map(|&n| n.strip_prefix(cp))
        .filter(|b| !b.is_empty())
        .collect();
    if body_needles.is_empty() {
        return filter_framed_empty_or_cp_len(
            page,
            framed,
            has_empty,
            has_exact_cp.then_some(cp_len_u32),
            selection_mask,
            out,
        );
    }
    let heads = NeedleHeads::new(&body_needles);
    let min_rlen = body_needles
        .iter()
        .map(|b| cp.len() + b.len())
        .min()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(u32::MAX);
    let max_rlen = body_needles
        .iter()
        .map(|b| cp.len() + b.len())
        .max()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(u32::MAX);
    scan_direct_symbol_verdicts(
        page,
        framed.row_lens,
        symbol_table,
        payload,
        selection_mask,
        out,
        TokenProbe::First,
        |t, v| {
            let _ = t.build_in_verdicts(&heads, v);
        },
        |rlen| {
            if rlen == 0 {
                Some(has_empty)
            } else if rlen == cp_len_u32 {
                Some(has_exact_cp)
            } else if rlen < min_rlen || rlen > max_rlen {
                Some(false)
            } else {
                None
            }
        },
        |t, s, rlen, toks| {
            let blen = (rlen - cp_len_u32) as usize;
            body_needles
                .iter()
                .any(|&bn| bn.len() == blen && symbol_early_exit_eq(t, s, toks.clone(), bn))
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol IN helper"
)]
fn filter_in_direct_symbol(
    page: FrsePage<'_>,
    row_lens: SectionSpan,
    symbol_table: SectionSpan,
    payload: SectionSpan,
    needles: &[&[u8]],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let heads = NeedleHeads::new(needles);
    let has_empty = needles.iter().any(|n| n.is_empty());
    let min_len = needles
        .iter()
        .map(|n| n.len())
        .min()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(u32::MAX);
    let max_len = needles
        .iter()
        .map(|n| n.len())
        .max()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(u32::MAX);
    scan_direct_symbol_verdicts(
        page,
        row_lens,
        symbol_table,
        payload,
        selection_mask,
        out,
        TokenProbe::First,
        |t, v| {
            let _ = t.build_in_verdicts(&heads, v);
        },
        |rlen| {
            if rlen < min_len || rlen > max_len {
                Some(false)
            } else if rlen == 0 {
                Some(has_empty)
            } else {
                None
            }
        },
        |t, s, rlen, toks| {
            needles
                .iter()
                .any(|&n| n.len() == rlen as usize && symbol_early_exit_eq(t, s, toks.clone(), n))
        },
    )
}

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "internal whole-dictionary prefix filter"
)]
fn filter_whole_dict_starts_with_exact(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    prefix: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let dict_page = page.dict_page(dict_span, dict_layout);
    let dict_count = dict_layout.header.num_rows;
    let mut upper_buf = Vec::new();
    let start = sorted_partition_point_lt(dict_page, prefix)?;
    let end = match next_prefix_upper_bound(prefix, &mut upper_buf) {
        Some(hi) => sorted_partition_point_lt(dict_page, hi)?,
        None => dict_count,
    };
    if start >= end {
        return Ok(());
    }
    let ids_view =
        MiniBlockIdsView::open_trusted(ids_span.slice(page.bytes), page.row_count(), dict_count)?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), page.row_count())?;
    ids_view.filter_id_range(start..end, active, out);
    Ok(())
}

fn filter_starts_with(
    page: FrsePage<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    if prefix.is_empty() {
        return filter_all_active_valid(page, selection_mask, out);
    }
    if !ignore_ascii_case && !page.prune().might_contain_prefix(prefix) {
        return Ok(());
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } if !ignore_ascii_case => filter_whole_dict_starts_with_exact(
            page,
            dict_page,
            dict_layout,
            ids,
            prefix,
            selection_mask,
            out,
        ),
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_delegated(
            page,
            dict_page,
            dict_layout,
            ids,
            selection_mask,
            out,
            |dp, hits| dp.filter().ignore_ascii_case().starts_with(prefix, hits),
        ),
        ValidatedLayout::Framed(framed) => {
            filter_starts_with_framed(page, framed, prefix, ignore_ascii_case, selection_mask, out)
        }
    }
}

fn filter_starts_with_framed(
    page: FrsePage<'_>,
    framed: FramedLayout,
    prefix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = framed.const_prefix_slice(page.bytes);
    let body_prefix = if cp.is_empty() {
        prefix
    } else if prefix.len() <= cp.len() {
        if bytes_eq(&cp[..prefix.len()], prefix, ignore_ascii_case) {
            return filter_framed_nonempty_active(page, framed, selection_mask, out);
        }
        return Ok(());
    } else if bytes_eq(&prefix[..cp.len()], cp, ignore_ascii_case) {
        &prefix[cp.len()..]
    } else {
        return Ok(());
    };
    if let Some(rmp_span) = framed.radix_multi_prefix()
        && let ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } = framed.residuals
    {
        return filter_starts_with_radix_multi_prefix(
            page,
            framed.header.num_rows,
            framed.row_lens,
            rmp_span,
            mode,
            meta,
            exceptions,
            payload,
            prefix,
            ignore_ascii_case,
            selection_mask,
            out,
        );
    }
    if framed.delta16_prefix_lens().is_none()
        && let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = framed.residuals
    {
        return filter_starts_with_direct_symbol(
            page,
            framed.row_lens,
            symbol_table,
            payload,
            prefix.len(),
            body_prefix,
            ignore_ascii_case,
            selection_mask,
            out,
        );
    }
    filter_framed_rows(
        page,
        selection_mask,
        out,
        Some(prefix.len()..usize::MAX),
        |row| {
            if ignore_ascii_case {
                row[..prefix.len()].eq_ignore_ascii_case(prefix)
            } else {
                row.starts_with(prefix)
            }
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol starts_with helper"
)]
fn filter_starts_with_direct_symbol(
    page: FrsePage<'_>,
    row_lens: SectionSpan,
    symbol_table: SectionSpan,
    payload: SectionSpan,
    full_prefix_len: usize,
    body_prefix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(full_prefix_len) else {
        return Ok(());
    };
    scan_direct_symbol_verdicts(
        page,
        row_lens,
        symbol_table,
        payload,
        selection_mask,
        out,
        TokenProbe::First,
        |t, v| {
            if ignore_ascii_case {
                let _ = t.build_prefix_ignore_ascii_case_verdicts(body_prefix, v);
            } else {
                let _ = t.build_prefix_verdicts(body_prefix, v);
            }
        },
        |rlen| (rlen < min_len).then_some(false),
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_starts_with_ignore_ascii_case(t, s, toks, body_prefix)
            } else {
                symbol_early_exit_starts_with(t, s, toks, body_prefix)
            }
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-symbol suffix filter"
)]
fn filter_ends_with_direct_symbol(
    page: FrsePage<'_>,
    row_lens: SectionSpan,
    cp: &[u8],
    symbol_table: SectionSpan,
    payload: SectionSpan,
    suffix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(suffix.len()) else {
        return Ok(());
    };
    if cp.is_empty() {
        return scan_direct_symbol_verdicts(
            page,
            row_lens,
            symbol_table,
            payload,
            selection_mask,
            out,
            TokenProbe::Last,
            |t, v| {
                if ignore_ascii_case {
                    let _ = t.build_suffix_ignore_ascii_case_verdicts(suffix, v);
                } else {
                    let _ = t.build_suffix_verdicts(suffix, v);
                }
            },
            |rlen| (rlen < min_len).then_some(false),
            |t, s, _, toks| {
                if ignore_ascii_case {
                    symbol_early_exit_ends_with_ignore_ascii_case(t, s, toks, suffix)
                } else {
                    symbol_early_exit_ends_with(t, s, toks, suffix)
                }
            },
        );
    }
    filter_ends_with_direct_symbol_cp(
        page,
        row_lens,
        cp,
        symbol_table,
        payload,
        suffix,
        min_len,
        ignore_ascii_case,
        selection_mask,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol const_prefix suffix filter"
)]
fn filter_ends_with_direct_symbol_cp(
    page: FrsePage<'_>,
    row_lens: SectionSpan,
    cp: &[u8],
    symbol_table: SectionSpan,
    payload: SectionSpan,
    suffix: &[u8],
    min_len: u32,
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let num_rows = page.row_count();
    let lens = IndexedPackedU32::open_trusted(row_lens.slice(page.bytes), num_rows)?;
    let sym_view = SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    with_page_symbol_table(symbol_table.slice(page.bytes), |table| {
        with_query_scratch(
            |s| &s.verdicts,
            |vbuf| {
                if ignore_ascii_case {
                    let _ = table.build_suffix_ignore_ascii_case_verdicts(suffix, vbuf);
                } else {
                    let _ = table.build_suffix_verdicts(suffix, vbuf);
                }
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
                let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
                    let mut active = active_word(page, selection_mask, g);
                    if active == 0 {
                        continue;
                    }
                    let glen = lens.unpack_group(g, &mut rlen_buf);
                    let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
                    tok_offsets[0] = sym_view.tok_counts.group_cum(g) as usize;
                    for i in 0..glen {
                        tok_offsets[i + 1] = tok_offsets[i] + tcnt_buf[i] as usize;
                    }
                    let mut bits = 0u64;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let rlen = rlen_buf[lane];
                        if rlen < min_len {
                            continue;
                        }
                        if ends_with_direct_symbol_cp_row(
                            table,
                            sym_view.stream,
                            vbuf,
                            cp,
                            suffix,
                            rlen as usize - cp.len(),
                            tok_offsets[lane]..tok_offsets[lane + 1],
                            ignore_ascii_case,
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol const_prefix suffix row matcher"
)]
#[inline]
fn ends_with_direct_symbol_cp_row(
    table: &SymbolTable,
    stream: &[u8],
    verdicts: &[Verdict],
    cp: &[u8],
    suffix: &[u8],
    body_len: usize,
    toks: Range<usize>,
    ignore_ascii_case: bool,
) -> bool {
    if body_len >= suffix.len() {
        let code = table.token_at(stream, toks.end - 1);
        return match verdicts[code] {
            Verdict::Reject => false,
            Verdict::Accept => true,
            Verdict::Undecided if ignore_ascii_case => {
                symbol_early_exit_ends_with_ignore_ascii_case(table, stream, toks, suffix)
            }
            Verdict::Undecided => symbol_early_exit_ends_with(table, stream, toks, suffix),
        };
    }
    // Suffix spans `cp | body`: check `cp` tail, then exact body match.
    let cp_need = suffix.len() - body_len;
    bytes_eq(
        &cp[cp.len() - cp_need..],
        &suffix[..cp_need],
        ignore_ascii_case,
    ) && (body_len == 0
        || if ignore_ascii_case {
            symbol_early_exit_eq_ignore_ascii_case(table, stream, toks, &suffix[cp_need..])
        } else {
            symbol_early_exit_eq(table, stream, toks, &suffix[cp_need..])
        })
}

fn filter_ends_with(
    page: FrsePage<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    if suffix.is_empty() {
        return filter_all_active_valid(page, selection_mask, out);
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_delegated(
            page,
            dict_page,
            dict_layout,
            ids,
            selection_mask,
            out,
            |dp, hits| {
                let f = dp.filter();
                let f = if ignore_ascii_case {
                    f.ignore_ascii_case()
                } else {
                    f
                };
                f.ends_with(suffix, hits)
            },
        ),
        ValidatedLayout::Framed(framed)
            if framed.delta16_prefix_lens().is_none()
                && matches!(framed.residuals, ResidualLayout::Symbol { .. }) =>
        {
            let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = framed.residuals
            else {
                unreachable!("matched ResidualLayout::Symbol above");
            };
            filter_ends_with_direct_symbol(
                page,
                framed.row_lens,
                framed.const_prefix_slice(page.bytes),
                symbol_table,
                payload,
                suffix,
                ignore_ascii_case,
                selection_mask,
                out,
            )
        }
        ValidatedLayout::Framed(_) => filter_framed_rows(
            page,
            selection_mask,
            out,
            Some(suffix.len()..usize::MAX),
            |row| {
                if ignore_ascii_case {
                    row[row.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
                } else {
                    row.ends_with(suffix)
                }
            },
        ),
    }
}

// ================================================================================================
// Substring `contains` (Direct+Symbol NFA, Direct+Radix SIMD, Delta16 quarter-skip)
// ================================================================================================

fn filter_contains(
    page: FrsePage<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    if needle.is_empty() {
        return filter_all_active_valid(page, selection_mask, out);
    }
    if !ignore_ascii_case && page.is_ascii() && !needle.is_ascii() {
        return Ok(());
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => filter_whole_dict_delegated(
            page,
            dict_page,
            dict_layout,
            ids,
            selection_mask,
            out,
            |dp, hits| {
                let f = dp.filter();
                let f = if ignore_ascii_case {
                    f.ignore_ascii_case()
                } else {
                    f
                };
                f.contains(needle, hits)
            },
        ),
        ValidatedLayout::Framed(framed) => {
            filter_contains_framed(page, framed, needle, ignore_ascii_case, selection_mask, out)
        }
    }
}

fn filter_contains_framed(
    page: FrsePage<'_>,
    framed: FramedLayout,
    needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = framed.const_prefix_slice(page.bytes);
    if !cp.is_empty() && bytes_contains(cp, needle, ignore_ascii_case) {
        return filter_framed_nonempty_active(page, framed, selection_mask, out);
    }
    if framed.delta16_prefix_lens().is_none() {
        match framed.residuals {
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => {
                return filter_contains_direct_symbol_nfa(
                    page,
                    framed.header.num_rows,
                    framed.row_lens,
                    cp,
                    symbol_table,
                    payload,
                    needle,
                    ignore_ascii_case,
                    selection_mask,
                    out,
                );
            }
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions,
                payload,
            } if !ignore_ascii_case && cp.is_empty() && framed.radix_multi_prefix().is_none() => {
                return filter_contains_direct_radix(
                    page,
                    framed.header.num_rows,
                    framed.row_lens,
                    mode,
                    meta,
                    exceptions,
                    payload,
                    needle,
                    selection_mask,
                    out,
                );
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } | ResidualLayout::Radix { .. } => {}
        }
    }
    if let ResidualLayout::Symbol { symbol_table, .. } = framed.residuals
        && !symbol_table_might_contain_bytes(
            symbol_table.slice(page.bytes),
            cp,
            needle,
            ignore_ascii_case,
        )
    {
        return Ok(());
    }
    let len_filter = Some(needle.len()..usize::MAX);
    if ignore_ascii_case {
        let finder = PreparedSubstring::<true>::new(needle);
        filter_framed_rows(page, selection_mask, out, len_filter, |row| {
            finder.contains(row)
        })
    } else {
        let finder = PreparedSubstring::<false>::new(needle);
        filter_framed_rows(page, selection_mask, out, len_filter, |row| {
            finder.contains(row)
        })
    }
}

fn symbol_table_might_contain_bytes(
    symbol_table: &[u8],
    cp: &[u8],
    needle: &[u8],
    ignore_ascii_case: bool,
) -> bool {
    with_page_symbol_table(symbol_table, |table| {
        if cp.is_empty() {
            if ignore_ascii_case {
                table.might_contain_bytes_ignore_ascii_case(needle)
            } else {
                table.might_contain_bytes(needle)
            }
        } else {
            let mut mask = *table.present_bytes();
            let cp_mask = slice_byte_mask(cp);
            for (dst, src) in mask.iter_mut().zip(cp_mask) {
                *dst |= src;
            }
            mask_covers_needle(&mask, needle, ignore_ascii_case)
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol NFA contains kernel"
)]
fn filter_contains_direct_symbol_nfa(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    cp: &[u8],
    symbol_table_span: SectionSpan,
    payload_span: SectionSpan,
    needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_row_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let sym_view = SymbolPayloadView::open_trusted(payload_span.slice(page.bytes), num_rows)?;
    let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
    let nfa_window = &needle[..needle.len().min(NFA_PATTERN_LEN_MAX)];
    let cp_contains_window =
        !is_exact && !cp.is_empty() && bytes_contains(cp, nfa_window, ignore_ascii_case);
    let exact_full =
        (!is_exact && !ignore_ascii_case).then(|| PreparedSubstring::<false>::new(needle));
    let ci_full = (!is_exact && ignore_ascii_case).then(|| PreparedSubstring::<true>::new(needle));

    with_page_symbol_table(symbol_table_span.slice(page.bytes), |table| {
        let bytes_ok = if cp.is_empty() {
            if ignore_ascii_case {
                table.might_contain_bytes_ignore_ascii_case(needle)
            } else {
                table.might_contain_bytes(needle)
            }
        } else {
            let mut mask = *table.present_bytes();
            let cp_mask = slice_byte_mask(cp);
            for (dst, src) in mask.iter_mut().zip(cp_mask) {
                *dst |= src;
            }
            mask_covers_needle(&mask, needle, ignore_ascii_case)
        };
        if !bytes_ok {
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
                        let init_state = if cp_contains_window || cp.is_empty() {
                            0
                        } else {
                            nfa.eval_tail_state(cp)
                        };
                        run_direct_nfa_group_loop(
                            page,
                            table,
                            &nfa,
                            cp,
                            init_state,
                            cp_contains_window,
                            lens,
                            sym_view,
                            min_row_len,
                            is_exact,
                            exact_full.as_ref(),
                            ci_full.as_ref(),
                            selection_mask,
                            out,
                        );
                    },
                );
            },
        );
    });
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Symbol NFA group loop"
)]
fn run_direct_nfa_group_loop(
    page: FrsePage<'_>,
    table: &SymbolTable,
    nfa: &NfaFilter<'_>,
    cp: &[u8],
    init_state: u32,
    cp_contains_window: bool,
    lens: IndexedPackedU32<'_>,
    sym_view: SymbolPayloadView<'_>,
    min_row_len: u32,
    is_exact: bool,
    exact_full: Option<&PreparedSubstring<'_, false>>,
    ci_full: Option<&PreparedSubstring<'_, true>>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let mut row_buf = Vec::new();
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
        let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
        tok_offsets[0] = sym_view.tok_counts.group_cum(g) as usize;
        for i in 0..glen {
            tok_offsets[i + 1] = tok_offsets[i] + tcnt_buf[i] as usize;
        }
        // Group-wide scan assumes each row enters from `state >= 0`, which is only sound when
        // `init_state == 0` and `cp` itself does not already contain the 16-byte NFA window.
        let first_hit_token = if init_state == 0 && !cp_contains_window && active.count_ones() > 4 {
            let group_toks = tok_offsets[0]..tok_offsets[glen];
            if group_toks.is_empty() {
                continue;
            }
            let Some(hit_tok) = nfa.scan_tokens_find(table, sym_view.stream, group_toks, 0) else {
                continue;
            };
            hit_tok
        } else {
            0
        };
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if rlen_buf[lane] < min_row_len {
                continue;
            }
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            if !cp_contains_window
                && (toks.is_empty()
                    || toks.end <= first_hit_token
                    || !nfa.scan_tokens(table, sym_view.stream, toks.clone(), init_state))
            {
                continue;
            }
            let matched = if is_exact {
                true
            } else {
                let rlen = rlen_buf[lane] as usize;
                row_buf.resize(rlen, 0);
                if !cp.is_empty() {
                    row_buf[..cp.len()].copy_from_slice(cp);
                }
                if rlen > cp.len() {
                    let _ = table.decode_random_access_tokens::<true>(
                        sym_view.stream,
                        toks,
                        &mut row_buf[cp.len()..rlen],
                    );
                }
                if let Some(f) = ci_full {
                    f.contains(&row_buf[..rlen])
                } else {
                    exact_full.is_some_and(|f| f.contains(&row_buf[..rlen]))
                }
            };
            if matched {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

// ================================================================================================
// SQL LIKE / ILIKE
// ================================================================================================

fn filter_like<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    match LikePattern::parse(pattern) {
        LikePattern::Any => filter_all_active_valid(page, selection_mask, out),
        LikePattern::Equals(lit) => {
            if IGNORE_ASCII_CASE {
                filter_eq_ci(page, &lit, selection_mask, out)
            } else {
                filter_eq_exact(page, &lit, selection_mask, out)
            }
        }
        LikePattern::StartsWith(lit) => {
            filter_starts_with(page, &lit, IGNORE_ASCII_CASE, selection_mask, out)
        }
        LikePattern::EndsWith(lit) => {
            filter_ends_with(page, &lit, IGNORE_ASCII_CASE, selection_mask, out)
        }
        LikePattern::Contains(lit) => {
            filter_contains(page, &lit, IGNORE_ASCII_CASE, selection_mask, out)
        }
        LikePattern::Complex(prefilters) => filter_like_complex::<IGNORE_ASCII_CASE>(
            page,
            pattern,
            &prefilters,
            selection_mask,
            out,
        ),
    }
}

fn filter_like_complex<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    prefilters: &[LikePreFilter],
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    if let ValidatedLayout::WholeDictionary {
        dict_page,
        dict_layout,
        ids,
        ..
    } = page.layout
    {
        return filter_whole_dict_delegated(
            page,
            dict_page,
            dict_layout,
            ids,
            selection_mask,
            out,
            |dp, hits| {
                let f = dp.filter();
                let f = if IGNORE_ASCII_CASE {
                    f.ignore_ascii_case()
                } else {
                    f
                };
                f.like(pattern, hits)
            },
        );
    }
    let matcher = CompiledLikeMatcher::<IGNORE_ASCII_CASE>::compile(pattern);
    let mut candidate_mask: Option<Vec<u64>> = None;
    let mut scratch_mask = Vec::new();
    for pf in prefilters.iter().take(LIKE_PREFILTER_STAGES_MAX) {
        let current_sel = candidate_mask.as_deref().or(selection_mask);
        match pf {
            LikePreFilter::StartsWith(lit) => {
                filter_starts_with(page, lit, IGNORE_ASCII_CASE, current_sel, &mut scratch_mask)?;
            }
            LikePreFilter::EndsWith(lit) => {
                filter_ends_with(page, lit, IGNORE_ASCII_CASE, current_sel, &mut scratch_mask)?;
            }
            LikePreFilter::Contains(lit) => {
                filter_contains(page, lit, IGNORE_ASCII_CASE, current_sel, &mut scratch_mask)?;
            }
        }
        if scratch_mask.iter().all(|&w| w == 0) {
            return Ok(());
        }
        let mut next = candidate_mask.take().unwrap_or_default();
        std::mem::swap(&mut next, &mut scratch_mask);
        candidate_mask = Some(next);
    }
    let final_sel = candidate_mask.as_deref().or(selection_mask);
    filter_framed_rows(
        page,
        final_sel,
        out,
        Some(matcher.min_len()..usize::MAX),
        |row| matcher.matches(row),
    )
}

// ================================================================================================
// General Framed row scanner (`Direct` and in-place-chaining `Delta16`)
// ================================================================================================

fn filter_framed_rows(
    page: FrsePage<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let ValidatedLayout::Framed(framed) = page.layout else {
        unreachable!("filter_framed_rows called on WholeDictionary")
    };
    let num_rows = framed.header.num_rows;
    let lens = IndexedPackedU32::open_trusted(framed.row_lens.slice(page.bytes), num_rows)?;
    let cp = framed.const_prefix_slice(page.bytes);
    let plens = match framed.delta16_prefix_lens() {
        Some(span) => Some(IndexedPackedU32::open_trusted(
            span.slice(page.bytes),
            num_rows,
        )?),
        None => None,
    };
    match framed.residuals {
        ResidualLayout::Empty => {
            filter_framed_empty(page, lens, selection_mask, out, len_filter, pred);
            Ok(())
        }
        ResidualLayout::Raw { payload } => filter_framed_raw(
            page,
            framed,
            lens,
            plens,
            cp,
            payload,
            selection_mask,
            out,
            len_filter,
            pred,
        ),
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => filter_framed_symbol(
            page,
            lens,
            plens,
            cp,
            symbol_table.slice(page.bytes),
            payload.slice(page.bytes),
            selection_mask,
            out,
            len_filter,
            pred,
        ),
        ResidualLayout::Radix { .. } => filter_framed_radix(
            page,
            framed,
            lens,
            plens,
            cp,
            selection_mask,
            out,
            len_filter,
            pred,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "internal framed raw dispatcher")]
fn filter_framed_raw(
    page: FrsePage<'_>,
    framed: FramedLayout,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    payload: SectionSpan,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let raw_view = RawPayloadView::open_trusted(framed, page.bytes, payload)?;
    if let Some(p) = plens {
        filter_delta16_raw(
            page,
            lens,
            p,
            cp,
            raw_view,
            selection_mask,
            out,
            len_filter,
            pred,
        );
    } else {
        filter_direct_raw(
            page,
            lens,
            cp,
            raw_view,
            selection_mask,
            out,
            len_filter,
            pred,
        );
    }
    Ok(())
}

#[inline(always)]
fn len_matches(len_filter: &Option<Range<usize>>, rlen: usize) -> bool {
    match len_filter {
        None => true,
        Some(r) => rlen >= r.start && rlen < r.end,
    }
}

/// Bitmask (`u16`) of lanes in 16-row quarter `q_start..q_start + q_len` that are both active and
/// pass `len_filter`.
#[inline(always)]
fn delta16_quarter_candidates(
    active: u64,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    q_start: usize,
    q_len: usize,
    len_filter: &Option<Range<usize>>,
) -> u16 {
    let q_mask = (1u64 << q_len) - 1;
    let mut q_active = u16::try_from((active >> q_start) & q_mask)
        .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
    if len_filter.is_none() || q_active == 0 {
        return q_active;
    }
    let mut cand = 0u16;
    while q_active != 0 {
        let off = q_active.trailing_zeros() as usize;
        q_active &= q_active - 1;
        if len_matches(len_filter, rlen_buf[q_start + off] as usize) {
            cand |= 1u16 << off;
        }
    }
    cand
}

/// Scan up to 4 independent 16-row `Delta16` quarters inside one 64-row group by chaining `prev`
/// in-place inside `row_buf` (`row_buf.truncate(cp.len() + body_plen)` + decode suffix), skipping
/// inactive quarters, skipping `body_len == 0` rows without mutating `prev`, and stopping at the
/// last candidate lane of each active quarter.
#[expect(
    clippy::too_many_arguments,
    reason = "shared Delta16 in-place chaining scanner"
)]
#[inline]
fn scan_delta16_group_word(
    active: u64,
    glen: usize,
    cp: &[u8],
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    len_filter: &Option<Range<usize>>,
    row_buf: &mut Vec<u8>,
    mut decode_suffix: impl FnMut(usize, &mut [u8]),
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u64 {
    let cp_len = cp.len();
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_cand = delta16_quarter_candidates(active, rlen_buf, q_start, q_len, len_filter);
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        row_buf.clear();
        row_buf.extend_from_slice(cp);
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = rlen_buf[lane] as usize;
            if rlen == 0 {
                if ((q_cand >> off) & 1) != 0 && pred(b"") {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if rlen == cp_len {
                if ((q_cand >> off) & 1) != 0 && pred(cp) {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            let keep = cp_len + plen_buf[lane] as usize;
            row_buf.truncate(keep);
            if rlen > keep {
                row_buf.resize(rlen, 0);
                decode_suffix(lane, &mut row_buf[keep..rlen]);
            }
            if ((q_cand >> off) & 1) != 0 && pred(row_buf.as_slice()) {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

fn filter_framed_empty(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    if !len_matches(&len_filter, 0) || !pred(b"") {
        return;
    }
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        *out_word = active_word(page, selection_mask, g);
    }
}

#[expect(clippy::too_many_arguments, reason = "internal direct raw scanner")]
fn filter_direct_raw(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    cp: &[u8],
    raw_view: RawPayloadView<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let cp_len: u32 = narrow(cp.len());
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut row_buf = Vec::new();
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
        offs[0] = raw_view.group_offset(g, lens, None);
        for i in 0..glen {
            offs[i + 1] = offs[i] + RawPayloadView::row_res_len(rlen_buf[i], cp_len, 0);
        }
        let mut bits = 0u64;
        if cp.is_empty() {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if len_matches(&len_filter, rlen_buf[lane] as usize)
                    && pred(&raw_view.data[offs[lane]..offs[lane + 1]])
                {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let rlen = rlen_buf[lane] as usize;
                if !len_matches(&len_filter, rlen) {
                    continue;
                }
                let matched = if rlen == 0 {
                    pred(b"")
                } else if rlen == cp.len() {
                    pred(cp)
                } else {
                    row_buf.clear();
                    row_buf.extend_from_slice(cp);
                    row_buf.extend_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]);
                    pred(&row_buf)
                };
                if matched {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

#[expect(clippy::too_many_arguments, reason = "internal Delta16 raw scanner")]
fn filter_delta16_raw(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    raw_view: RawPayloadView<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let cp_len: u32 = narrow(cp.len());
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut row_buf = Vec::new();
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let _ = plens.unpack_group(g, &mut plen_buf);
        raw_offs[0] = raw_view.group_offset(g, lens, Some(plens));
        for i in 0..glen {
            raw_offs[i + 1] =
                raw_offs[i] + RawPayloadView::row_res_len(rlen_buf[i], cp_len, plen_buf[i]);
        }
        *out_word = scan_delta16_group_word(
            active,
            glen,
            cp,
            &rlen_buf,
            &plen_buf,
            &len_filter,
            &mut row_buf,
            |lane, dst| dst.copy_from_slice(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]]),
            &mut pred,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal direct symbol group scanner"
)]
#[inline]
fn scan_direct_symbol_group_word(
    mut active: u64,
    table: &SymbolTable,
    stream: &[u8],
    cp: &[u8],
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    tok_offsets: &[usize; PACKED_GROUP_SIZE + 1],
    len_filter: &Option<Range<usize>>,
    row_buf: &mut Vec<u8>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u64 {
    let mut bits = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let rlen = rlen_buf[lane] as usize;
        if !len_matches(len_filter, rlen) {
            continue;
        }
        let matched = if rlen == 0 {
            pred(b"")
        } else if rlen == cp.len() {
            pred(cp)
        } else {
            row_buf.resize(rlen, 0);
            if !cp.is_empty() {
                row_buf[..cp.len()].copy_from_slice(cp);
            }
            let _ = table.decode_random_access_tokens::<true>(
                stream,
                tok_offsets[lane]..tok_offsets[lane + 1],
                &mut row_buf[cp.len()..rlen],
            );
            pred(&row_buf[..rlen])
        };
        if matched {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[expect(clippy::too_many_arguments, reason = "internal framed symbol scanner")]
fn filter_framed_symbol(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    symbol_table_section: &[u8],
    payload_section: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let sym_view = SymbolPayloadView::open_trusted(payload_section, page.row_count())?;
    with_page_symbol_table(symbol_table_section, |table| {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
        let mut row_buf = Vec::new();
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
            tok_offsets[0] = sym_view.tok_counts.group_cum(g) as usize;
            for i in 0..glen {
                tok_offsets[i + 1] = tok_offsets[i] + tcnt_buf[i] as usize;
            }
            *out_word = if let Some(p) = plens {
                let _ = p.unpack_group(g, &mut plen_buf);
                scan_delta16_group_word(
                    active,
                    glen,
                    cp,
                    &rlen_buf,
                    &plen_buf,
                    &len_filter,
                    &mut row_buf,
                    |lane, dst| {
                        let _ = table.decode_random_access_tokens::<true>(
                            sym_view.stream,
                            tok_offsets[lane]..tok_offsets[lane + 1],
                            dst,
                        );
                    },
                    &mut pred,
                )
            } else {
                scan_direct_symbol_group_word(
                    active,
                    table,
                    sym_view.stream,
                    cp,
                    &rlen_buf,
                    &tok_offsets,
                    &len_filter,
                    &mut row_buf,
                    &mut pred,
                )
            };
        }
    });
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal framed radix group scanner"
)]
#[inline]
fn scan_direct_radix_group_word(
    mut active: u64,
    ctx: RadixGroupCtx<'_>,
    base: usize,
    cp: &[u8],
    rmp: Option<(RadixMultiPrefixView<'_>, &[u32; PACKED_GROUP_SIZE])>,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    spans: &[(usize, usize); PACKED_GROUP_SIZE],
    len_filter: &Option<Range<usize>>,
    row_buf: &mut Vec<u8>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u64 {
    let mut bits = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let rlen = rlen_buf[lane] as usize;
        if !len_matches(len_filter, rlen) {
            continue;
        }
        let matched = if rlen == 0 {
            pred(b"")
        } else {
            let pref = match rmp {
                Some((rmp_view, id_buf)) => rmp_view.prefix(id_buf[lane] as usize),
                None => cp,
            };
            if rlen == pref.len() {
                pred(pref)
            } else {
                row_buf.resize(rlen, 0);
                if !pref.is_empty() {
                    row_buf[..pref.len()].copy_from_slice(pref);
                }
                decode_radix_row_prefix(
                    ctx,
                    base + lane,
                    spans[lane],
                    &mut row_buf[pref.len()..rlen],
                );
                pred(&row_buf[..rlen])
            }
        };
        if matched {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[expect(clippy::too_many_arguments, reason = "internal framed radix scanner")]
fn filter_framed_radix(
    page: FrsePage<'_>,
    framed: FramedLayout,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let ResidualLayout::Radix {
        mode,
        meta,
        exceptions,
        payload,
    } = framed.residuals
    else {
        unreachable!("filter_framed_radix called on non-Radix layout");
    };
    let num_rows = page.row_count();
    let rmp = match framed.radix_multi_prefix() {
        Some(span) => Some(RadixMultiPrefixView::open_trusted(
            span.slice(page.bytes),
            num_rows,
        )?),
        None => None,
    };
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        scan_framed_radix_groups(
            page,
            ctx,
            lens,
            plens,
            cp,
            rmp,
            selection_mask,
            out,
            len_filter,
            pred,
        );
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal framed radix group loop"
)]
fn scan_framed_radix_groups(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    rmp: Option<RadixMultiPrefixView<'_>>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let cp_len: u32 = narrow(cp.len());
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
    let mut row_buf = Vec::new();

    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let base = g * PACKED_GROUP_SIZE;
        if let Some(p) = plens {
            let _ = p.unpack_group(g, &mut plen_buf);
            for i in 0..glen {
                res_lens[i] = narrow(RawPayloadView::row_res_len(
                    rlen_buf[i],
                    cp_len,
                    plen_buf[i],
                ));
            }
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            *out_word = scan_delta16_group_word(
                active,
                glen,
                cp,
                &rlen_buf,
                &plen_buf,
                &len_filter,
                &mut row_buf,
                |lane, dst| decode_radix_row_prefix(ctx, base + lane, spans[lane], dst),
                &mut pred,
            );
            continue;
        }
        if let Some(rmp_view) = rmp {
            let _ = rmp_view.unpack_ids_group(g, &mut id_buf);
            super::fill_rmp_res_lens(rmp_view, &rlen_buf[..glen], &id_buf, &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        } else if cp_len == 0 {
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
        } else {
            super::fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        }
        *out_word = scan_direct_radix_group_word(
            active,
            ctx,
            base,
            cp,
            rmp.map(|v| (v, &id_buf)),
            &rlen_buf,
            &spans,
            &len_filter,
            &mut row_buf,
            &mut pred,
        );
    }
}

// ================================================================================================
// Prefix-table prefiltering for `RadixMultiPrefix` (`eq`, `starts_with`, `between`)
// ================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "shared RadixMultiPrefix group scanner with prefix-table prefiltering"
)]
fn scan_rmp_radix_groups(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    rmp: RadixMultiPrefixView<'_>,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    mut classify_lane: impl FnMut(u32, usize) -> Verdict,
    mut check_tail: impl FnMut(
        RadixGroupCtx<'_>,
        usize,
        usize,
        usize,
        (usize, usize),
        &mut Vec<u8>,
    ) -> bool,
) -> Result<(), FrseError> {
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        let mut tail_buf = Vec::new();
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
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
                super::fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
                let base = g * PACKED_GROUP_SIZE;
                while need_tail != 0 {
                    let lane = need_tail.trailing_zeros() as usize;
                    need_tail &= need_tail - 1;
                    let id = id_buf[lane] as usize;
                    if check_tail(
                        ctx,
                        base + lane,
                        id,
                        res_lens[lane] as usize,
                        spans[lane],
                        &mut tail_buf,
                    ) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal RadixMultiPrefix equality filter"
)]
fn filter_eq_radix_multi_prefix(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    rmp_span: SectionSpan,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(target_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let rmp = RadixMultiPrefixView::open_trusted(rmp_span.slice(page.bytes), num_rows)?;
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
        page,
        num_rows,
        row_lens_span,
        rmp,
        mode,
        meta,
        exceptions,
        payload,
        selection_mask,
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
        |ctx, row, id, _, span, tail_buf| {
            let tail_expected = &needle[rmp.prefix_len(id)..];
            tail_buf.resize(tail_expected.len(), 0);
            decode_radix_row_prefix(ctx, row, span, &mut tail_buf[..tail_expected.len()]);
            bytes_eq(
                &tail_buf[..tail_expected.len()],
                tail_expected,
                ignore_ascii_case,
            )
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal RadixMultiPrefix starts_with filter"
)]
fn filter_starts_with_radix_multi_prefix(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    rmp_span: SectionSpan,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    prefix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(prefix.len()) else {
        return Ok(());
    };
    let rmp = RadixMultiPrefixView::open_trusted(rmp_span.slice(page.bytes), num_rows)?;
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
        page,
        num_rows,
        row_lens_span,
        rmp,
        mode,
        meta,
        exceptions,
        payload,
        selection_mask,
        out,
        |rlen, id| {
            if rlen < min_len {
                Verdict::Reject
            } else {
                verdicts[id]
            }
        },
        |ctx, row, id, _, span, tail_buf| {
            let tail_prefix = &prefix[rmp.prefix_len(id)..];
            if !ignore_ascii_case {
                radix_row_starts_with(ctx, row, span, tail_prefix)
            } else {
                tail_buf.resize(tail_prefix.len(), 0);
                decode_radix_row_prefix(ctx, row, span, &mut tail_buf[..tail_prefix.len()]);
                tail_buf[..tail_prefix.len()].eq_ignore_ascii_case(tail_prefix)
            }
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal RadixMultiPrefix range filter"
)]
fn filter_between_radix_multi_prefix(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    rmp_span: SectionSpan,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let rmp = RadixMultiPrefixView::open_trusted(rmp_span.slice(page.bytes), num_rows)?;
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
        page,
        num_rows,
        row_lens_span,
        rmp,
        mode,
        meta,
        exceptions,
        payload,
        selection_mask,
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
        |ctx, row, id, tail_len, span, tail_buf| {
            tail_buf.resize(tail_len, 0);
            decode_radix_row_prefix(ctx, row, span, &mut tail_buf[..tail_len]);
            let (blo, bhi) = body_bounds[id];
            matches_bounds(&tail_buf[..tail_len], blo, bhi)
        },
    )
}

// ================================================================================================
// Compressed-domain `Direct + Radix` `eq` and `contains`
// ================================================================================================

#[inline]
fn patch_page_exceptions(
    page: FrsePage<'_>,
    selection_mask: Option<&[u64]>,
    exceptions: Option<&RadixExceptions>,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let Some(ex) = exceptions else {
        return;
    };
    for (row_idx, raw) in ex.iter() {
        let word_idx = row_idx >> BITMAP_WORD_SHIFT;
        let lane = row_idx & BITMAP_WORD_MASK;
        if ((active_word(page, selection_mask, word_idx) >> lane) & 1) != 0 && pred(raw) {
            set_bit(out, row_idx);
        }
    }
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal compressed-domain Direct+Radix equality filter"
)]
fn filter_eq_direct_radix(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    cp_len: u32,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    target_rlen: u32,
    body_needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;

    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        with_query_scratch(
            |s| &s.packed_needle,
            |packed| {
                if !try_pack_radix_eq_needle(ctx.meta, body_needle, packed) {
                    return;
                }
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let mut res_lens = [0u32; PACKED_GROUP_SIZE];
                let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
                for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
                    let mut cand = active_word(page, selection_mask, g);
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
                        for i in 0..glen {
                            res_lens[i] = if rlen_buf[i] == 0 {
                                0
                            } else {
                                rlen_buf[i] - cp_len
                            };
                        }
                        compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
                    }
                    let mut bits = 0u64;
                    while matching_len != 0 {
                        let lane = matching_len.trailing_zeros() as usize;
                        matching_len &= matching_len - 1;
                        let (pstart, pend) = spans[lane];
                        if pstart < pend && ctx.radix_view.payload[pstart..pend] == packed[..] {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits;
                }
            },
        );
        patch_page_exceptions(page, selection_mask, ctx.exceptions, out, |raw| {
            raw == body_needle
        });
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal compressed-domain Direct+Radix contains filter"
)]
fn filter_contains_direct_radix(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens_span: SectionSpan,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    let finder = PreparedSubstring::<false>::new(needle);

    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        match ctx.meta {
            ParsedRadixMeta::Nibble16 { alphabet } => {
                if alphabet.covers(needle) {
                    filter_contains_direct_nibble16(
                        page,
                        ctx,
                        lens,
                        alphabet,
                        needle,
                        min_len,
                        selection_mask,
                        out,
                    );
                }
            }
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                filter_contains_direct_skeleton(
                    page,
                    ctx,
                    lens,
                    alphabet,
                    skeleton,
                    needle,
                    &finder,
                    selection_mask,
                    out,
                );
            }
            ParsedRadixMeta::Radix64 { alphabet } => {
                if alphabet.covers(needle) {
                    filter_contains_direct_radix64(
                        page,
                        ctx,
                        lens,
                        alphabet,
                        &finder,
                        min_len,
                        selection_mask,
                        out,
                    );
                }
            }
        }
        patch_page_exceptions(page, selection_mask, ctx.exceptions, out, |raw| {
            finder.contains(raw)
        });
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Nibble16 SIMD contains kernel"
)]
fn filter_contains_direct_nibble16(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    alphabet: &crate::codecs::radix::Alphabet16,
    needle: &[u8],
    min_len: u32,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    dispatch!(Level::new(), simd => {
        let needle_simd = NibbleNeedleSimd::prepare(simd, needle, alphabet, true);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if rlen_buf[lane] < min_len {
                    continue;
                }
                let (pstart, pend) = spans[lane];
                if pstart < pend
                    && nibble16_compressed_contains_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..pend],
                        rlen_buf[lane] as usize,
                        needle,
                        alphabet,
                        &needle_simd,
                    )
                {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+SkeletonNibble16 SIMD contains kernel"
)]
fn filter_contains_direct_skeleton(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    alphabet: &crate::codecs::radix::Alphabet16,
    skeleton: &crate::codecs::radix::SkeletonTemplate,
    needle: &[u8],
    finder: &PreparedSubstring<'_, false>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let total_len = usize::from(skeleton.total_len());
    let has_delim = needle.iter().any(|&b| skeleton.has_constant_byte(b));
    let nibble_covered = alphabet.covers(needle);
    if needle.len() > total_len || (!has_delim && !nibble_covered) {
        return;
    }
    let compressed_prefilter = !has_delim && nibble_covered;
    let var_len = usize::from(skeleton.variable_len());
    dispatch!(Level::new(), simd => {
        let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
        let skel_regs = SkeletonSimdRegisters::load(simd, skeleton);
        let needle_simd = NibbleNeedleSimd::prepare(simd, needle, alphabet, nibble_covered);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        let mut row_buf = [0u8; 64];
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let (pstart, pend) = spans[lane];
                if pstart == pend {
                    continue;
                }
                if compressed_prefilter
                    && !nibble16_compressed_contains_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..pend],
                        var_len,
                        needle,
                        alphabet,
                        &needle_simd,
                    )
                {
                    continue;
                }
                if pstart + 64 <= ctx.radix_view.payload.len() {
                    skeleton.decode_row_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        nibble_regs,
                        skel_regs,
                        &mut row_buf,
                    );
                } else {
                    skeleton.decode_row_scalar(
                        &ctx.radix_view.payload[pstart..pend],
                        alphabet,
                        &mut row_buf[..total_len],
                    );
                }
                if finder.contains(&row_buf[..total_len]) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Radix64 SIMD contains kernel"
)]
fn filter_contains_direct_radix64(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    alphabet: &crate::codecs::radix::Alphabet64,
    finder: &PreparedSubstring<'_, false>,
    min_len: u32,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    dispatch!(Level::new(), simd => {
        let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        let mut row_buf = Vec::new();
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if rlen_buf[lane] < min_len {
                    continue;
                }
                let (pstart, pend) = spans[lane];
                if pstart == pend {
                    continue;
                }
                let rlen = rlen_buf[lane] as usize;
                if row_buf.len() < rlen + 64 {
                    row_buf.resize(rlen + 64, 0);
                }
                if pstart + 64 <= ctx.radix_view.payload.len() {
                    decode_radix64_simd(
                        ctx.radix_view.payload,
                        pstart..pend,
                        rlen,
                        r64_regs,
                        alphabet,
                        &mut row_buf,
                    );
                } else {
                    decode_radix64_scalar(
                        &ctx.radix_view.payload[pstart..pend],
                        rlen,
                        alphabet,
                        &mut row_buf[..rlen],
                    );
                }
                if finder.contains(&row_buf[..rlen]) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    });
}

fn build_range_selection_mask(
    block_mask: &mut Vec<u64>,
    row_count: usize,
    start: usize,
    range_len: usize,
    selection_mask: Option<&[u64]>,
) {
    let block_words = bitmap_words(row_count);
    block_mask.clear();
    block_mask.resize(block_words, 0);
    let range_words = bitmap_words(range_len);
    let base_word = start >> BITMAP_WORD_SHIFT;
    let bit_shift = start & BITMAP_WORD_MASK;
    for i in 0..range_words {
        let count = (range_len - i * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        let tail = word_tail_mask(count);
        let word = selection_mask.map_or(tail, |m| m[i] & tail);
        if word == 0 {
            continue;
        }
        if bit_shift == 0 {
            block_mask[base_word + i] = word;
        } else {
            block_mask[base_word + i] |= word << bit_shift;
            let hi = word >> (BITMAP_WORD_BITS - bit_shift);
            if hi != 0 {
                block_mask[base_word + i + 1] |= hi;
            }
        }
    }
}

fn extract_range_bitmap_in_place(bitmap: &mut Vec<u64>, start: usize, range_len: usize) {
    let out_words = bitmap_words(range_len);
    let base_word = start >> BITMAP_WORD_SHIFT;
    let bit_shift = start & BITMAP_WORD_MASK;
    let src_len = bitmap.len();
    if bit_shift == 0 {
        if base_word != 0 {
            bitmap.copy_within(base_word..base_word + out_words, 0);
        }
        bitmap.truncate(out_words);
    } else {
        for i in 0..out_words {
            let lo = bitmap[base_word + i] >> bit_shift;
            let hi = if base_word + i + 1 < src_len {
                bitmap[base_word + i + 1] << (BITMAP_WORD_BITS - bit_shift)
            } else {
                0
            };
            bitmap[i] = lo | hi;
        }
        bitmap.truncate(out_words);
    }
    let tail_bits = range_len & BITMAP_WORD_MASK;
    if tail_bits != 0 {
        bitmap[out_words - 1] &= word_tail_mask(tail_bits);
    }
}
