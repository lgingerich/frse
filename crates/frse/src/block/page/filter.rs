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
    FramedPage, FrsePage, GroupLens, PageKind, ParsedRadixMeta, RADIX_MULTI_PREFIX_MAX,
    RadixGroupBuf, RadixGroupCtx, RadixMultiPrefixView, SymbolPayloadView, WholeDictPage,
    bitmap_words, compute_radix_group_spans, decode_radix_row_prefix, fill_cp_res_lens,
    fill_rmp_res_lens, radix_row_starts_with, sorted_binary_search, sorted_partition_point_le,
    sorted_partition_point_lt,
};
use crate::block::DELTA16_GROUP_SIZE;
use crate::block::layout::ResidualLayout;
use crate::block::like::{CompiledLikeMatcher, LikePattern, LikePreFilter};
use crate::codecs::mini_block::MiniBlockIdsView;
use crate::codecs::radix::{
    NibbleNeedleSimd, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters, RadixExceptions,
    SkeletonSimdRegisters, decode_radix64_scalar, decode_radix64_simd,
    nibble16_compressed_contains_simd,
};
use crate::codecs::row_lz::decode_row_lz;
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

    #[inline(always)]
    const fn with_ignore_ascii_case(mut self, ignore: bool) -> Self {
        self.ignore_ascii_case = ignore;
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
            filter_eq(self.page, needle, self.ignore_ascii_case, mask, out)
        })
    }

    /// Vectorized `!= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            filter_eq(self.page, needle, self.ignore_ascii_case, mask, out)?;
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

/// Borrowed `Copy` context bundling a `FramedPage` with its optional caller `selection_mask`.
#[derive(Clone, Copy)]
struct FramedScan<'a> {
    fp: FramedPage<'a>,
    selection_mask: Option<&'a [u64]>,
}

impl<'a> FramedScan<'a> {
    #[inline(always)]
    const fn new(fp: FramedPage<'a>, selection_mask: Option<&'a [u64]>) -> Self {
        Self { fp, selection_mask }
    }

    #[inline(always)]
    fn active_word(self, word_idx: usize) -> u64 {
        let valid = self
            .fp
            .validity()
            .word(word_idx, self.fp.num_rows() as usize);
        self.selection_mask.map_or(valid, |m| m[word_idx] & valid)
    }

    #[inline]
    fn fill_all_active(self, out: &mut [u64]) {
        let words = bitmap_words(self.fp.num_rows() as usize);
        for (g, out_word) in out.iter_mut().enumerate().take(words) {
            *out_word = self.active_word(g);
        }
    }
}

fn filter_all_active_valid(
    page: FrsePage<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    let row_count = page.row_count() as usize;
    let validity = page.page_validity();
    for (word_idx, dst) in out.iter_mut().enumerate().take(bitmap_words(row_count)) {
        let valid = validity.word(word_idx, row_count);
        *dst = selection_mask.map_or(valid, |m| m[word_idx] & valid);
    }
    Ok(())
}

fn invert_within_active(page: FrsePage<'_>, selection_mask: Option<&[u64]>, out: &mut [u64]) {
    let row_count = page.row_count() as usize;
    let validity = page.page_validity();
    for (word_idx, dst) in out.iter_mut().enumerate().take(bitmap_words(row_count)) {
        let valid = validity.word(word_idx, row_count);
        let active = selection_mask.map_or(valid, |m| m[word_idx] & valid);
        *dst = active & !*dst;
    }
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

/// Open `MiniBlockIdsView` + `ActiveRows` for a `WholeDictionary` page and project matching IDs.
fn project_whole_dict(
    wd: WholeDictPage<'_>,
    selection_mask: Option<&[u64]>,
    project: impl FnOnce(MiniBlockIdsView<'_>, ActiveRows<'_>),
) -> Result<(), FrseError> {
    let ids = wd.ids_view()?;
    let active = ActiveRows::new(
        selection_mask,
        wd.page.validity_bitmap(),
        wd.page.row_count(),
    )?;
    project(ids, active);
    Ok(())
}

/// Evaluate a filter on `WholeDictionary`'s embedded `Framed` `DICT_PAGE` to produce matching
/// dictionary IDs, then project those hits through `MiniBlockIdsView`.
fn filter_whole_dict_delegated(
    wd: WholeDictPage<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    eval_dict: impl FnOnce(PageFilter<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let mut hit_bits = Vec::new();
    eval_dict(wd.dict_page().filter(), &mut hit_bits)?;
    if hit_bits.iter().all(|&w| w == 0) {
        return Ok(());
    }
    project_whole_dict(wd, selection_mask, |ids, active| {
        ids.filter_hit_set(&hit_bits, active, out);
    })
}

#[derive(Clone, Copy)]
enum TokenProbe {
    First,
    Last,
}

fn scan_direct_symbol_verdicts(
    scan: FramedScan<'_>,
    out: &mut [u64],
    probe: TokenProbe,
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
    scan.fp.with_symbol_table(symbol_table, |table| {
        with_query_scratch(
            |s| &s.verdicts,
            |vbuf| {
                build_verdicts(table, vbuf);
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
                        let rlen = rlen_buf[lane];
                        let toks = tok_offsets[lane]..tok_offsets[lane + 1];
                        let matched = match precheck(table, sym_view.stream, rlen, toks.clone()) {
                            Some(decided) => decided,
                            None => {
                                let probe_idx = match probe {
                                    TokenProbe::First => toks.start,
                                    TokenProbe::Last => toks.end - 1,
                                };
                                match vbuf[table.token_at(sym_view.stream, probe_idx)] {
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

type ByteBounds<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

/// Strip a known non-empty (or empty) leading `prefix` from `(lower, upper)` bounds.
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

fn filter_framed_by_row_len(
    scan: FramedScan<'_>,
    out: &mut [u64],
    mut pred: impl FnMut(u32) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, selection_mask, out)? {
        return Ok(());
    }
    if !ignore_ascii_case && !page.prune().might_contain(needle) {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) if !ignore_ascii_case => {
            let Ok(target_id) = sorted_binary_search(wd.dict_page(), needle)? else {
                return Ok(());
            };
            project_whole_dict(wd, selection_mask, |ids, active| {
                ids.filter_id_eq(target_id, active, out);
            })
        }
        PageKind::WholeDict(wd) => {
            filter_whole_dict_delegated(wd, selection_mask, out, |f, hits| {
                f.ignore_ascii_case().eq(needle, hits)
            })
        }
        PageKind::Framed(fp) => filter_eq_framed(
            FramedScan::new(fp, selection_mask),
            needle,
            ignore_ascii_case,
            out,
        ),
    }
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
    let body_needle = if cp.is_empty() {
        needle
    } else if needle.len() < cp.len() || !bytes_eq(&needle[..cp.len()], cp, ignore_ascii_case) {
        return Ok(());
    } else if needle.len() == cp.len() {
        return filter_framed_by_row_len(scan, out, |rlen| rlen == target_len);
    } else {
        &needle[cp.len()..]
    };

    if scan.fp.layout.delta16_prefix_lens().is_none() {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return scan_direct_symbol_verdicts(
                    scan,
                    out,
                    TokenProbe::First,
                    |t, v| {
                        if ignore_ascii_case {
                            let _ = t.build_eq_ignore_ascii_case_verdicts(body_needle, v);
                        } else {
                            let _ = t.build_eq_verdicts(body_needle, v);
                        }
                    },
                    |_, _, rlen, _| (rlen != target_len).then_some(false),
                    |t, s, _, toks| {
                        if ignore_ascii_case {
                            symbol_early_exit_eq_ignore_ascii_case(t, s, toks, body_needle)
                        } else {
                            symbol_early_exit_eq(t, s, toks, body_needle)
                        }
                    },
                );
            }
            ResidualLayout::Radix { .. } => {
                if scan.fp.layout.radix_multi_prefix().is_some() {
                    return filter_eq_radix_multi_prefix(scan, needle, ignore_ascii_case, out);
                }
                if !ignore_ascii_case {
                    return filter_eq_direct_radix(scan, target_len, body_needle, out);
                }
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } | ResidualLayout::RowLz { .. } => {}
        }
    }
    filter_framed_rows(scan, out, LenRange::exact(target_len), |row| {
        bytes_eq(row, needle, ignore_ascii_case)
    })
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
            project_whole_dict(wd, selection_mask, |ids, active| {
                ids.filter_id_range(start..end, active, out);
            })
        }
        PageKind::Framed(fp) => {
            filter_between_framed(FramedScan::new(fp, selection_mask), lower, upper, out)
        }
    }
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

    if scan.fp.layout.delta16_prefix_lens().is_none()
        && matches!(scan.fp.layout.residuals, ResidualLayout::Symbol { .. })
    {
        let cp_len_u32 = scan.fp.cp_len();
        let exact_cp_matches = !cp.is_empty() && matches_bounds(cp, lower, upper);
        return scan_direct_symbol_verdicts(
            scan,
            out,
            TokenProbe::First,
            |t, v| {
                let _ = build_between_verdicts(t, body_lower, body_upper, v);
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
        );
    }
    filter_framed_rows(scan, out, LenRange::ANY, |row| {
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
        return filter_eq(page, needles[0], ignore_ascii_case, selection_mask, out);
    }
    match page.kind() {
        PageKind::WholeDict(wd) if !ignore_ascii_case => {
            let dict_page = wd.dict_page();
            let mut hit_bits = vec![0u64; bitmap_words(wd.dict_count() as usize)];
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
            project_whole_dict(wd, selection_mask, |ids, active| {
                ids.filter_hit_set(&hit_bits, active, out);
            })
        }
        PageKind::WholeDict(wd) => {
            filter_whole_dict_delegated(wd, selection_mask, out, |f, hits| {
                f.ignore_ascii_case().in_values(needles, hits)
            })
        }
        PageKind::Framed(fp) => filter_in_values_framed(
            FramedScan::new(fp, selection_mask),
            needles,
            ignore_ascii_case,
            out,
        ),
    }
}

fn filter_in_values_framed(
    scan: FramedScan<'_>,
    needles: &[&[u8]],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if !ignore_ascii_case
        && scan.fp.layout.delta16_prefix_lens().is_none()
        && matches!(scan.fp.layout.residuals, ResidualLayout::Symbol { .. })
    {
        return filter_in_direct_symbol(scan, needles, out);
    }
    let min_len = needles.iter().map(|n| n.len()).min().unwrap_or(0);
    let max_len = needles.iter().map(|n| n.len()).max().unwrap_or(0);
    let Some(len_range) = LenRange::between(min_len, max_len) else {
        return Ok(());
    };
    filter_framed_rows(scan, out, len_range, |row| {
        if ignore_ascii_case {
            needles
                .iter()
                .any(|&n| row.len() == n.len() && row.eq_ignore_ascii_case(n))
        } else {
            needles.contains(&row)
        }
    })
}

fn filter_in_direct_symbol(
    scan: FramedScan<'_>,
    needles: &[&[u8]],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    let cp_len_u32 = scan.fp.cp_len();
    let has_empty = (cp.is_empty() || scan.fp.layout.header.const_prefix_allows_empty())
        && needles.iter().any(|n| n.is_empty());
    let has_exact_cp = !cp.is_empty() && needles.contains(&cp);
    let stripped: Vec<&[u8]>;
    let body_needles: &[&[u8]] = if cp.is_empty() {
        needles
    } else {
        stripped = needles
            .iter()
            .filter_map(|&n| n.strip_prefix(cp))
            .filter(|b| !b.is_empty())
            .collect();
        &stripped
    };
    if !cp.is_empty() && body_needles.is_empty() {
        if !has_empty && !has_exact_cp {
            return Ok(());
        }
        return filter_framed_by_row_len(scan, out, |rlen| {
            (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len_u32)
        });
    }
    let heads = NeedleHeads::new(body_needles);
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
        scan,
        out,
        TokenProbe::First,
        |t, v| {
            let _ = t.build_in_verdicts(&heads, v);
        },
        |_, _, rlen, _| {
            if rlen == 0 {
                Some(has_empty)
            } else if cp_len_u32 > 0 && rlen == cp_len_u32 {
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

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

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
            project_whole_dict(wd, selection_mask, |ids, active| {
                ids.filter_id_range(start..end, active, out);
            })
        }
        PageKind::WholeDict(wd) => {
            filter_whole_dict_delegated(wd, selection_mask, out, |f, hits| {
                f.ignore_ascii_case().starts_with(prefix, hits)
            })
        }
        PageKind::Framed(fp) => filter_starts_with_framed(
            FramedScan::new(fp, selection_mask),
            prefix,
            ignore_ascii_case,
            out,
        ),
    }
}

fn filter_starts_with_framed(
    scan: FramedScan<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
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
    let Some(len_range) = LenRange::at_least(prefix.len()) else {
        return Ok(());
    };
    if scan.fp.layout.delta16_prefix_lens().is_none()
        && matches!(scan.fp.layout.residuals, ResidualLayout::Symbol { .. })
    {
        let min_len = len_range.min;
        return scan_direct_symbol_verdicts(
            scan,
            out,
            TokenProbe::First,
            |t, v| {
                if ignore_ascii_case {
                    let _ = t.build_prefix_ignore_ascii_case_verdicts(body_prefix, v);
                } else {
                    let _ = t.build_prefix_verdicts(body_prefix, v);
                }
            },
            |_, _, rlen, _| (rlen < min_len).then_some(false),
            |t, s, _, toks| {
                if ignore_ascii_case {
                    symbol_early_exit_starts_with_ignore_ascii_case(t, s, toks, body_prefix)
                } else {
                    symbol_early_exit_starts_with(t, s, toks, body_prefix)
                }
            },
        );
    }
    filter_framed_rows(scan, out, len_range, |row| {
        bytes_eq(&row[..prefix.len()], prefix, ignore_ascii_case)
    })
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
        TokenProbe::Last,
        |t, v| {
            if ignore_ascii_case {
                let _ = t.build_suffix_ignore_ascii_case_verdicts(suffix, v);
            } else {
                let _ = t.build_suffix_verdicts(suffix, v);
            }
        },
        |table, stream, rlen, toks| {
            if rlen < min_len {
                return Some(false);
            }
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
    match page.kind() {
        PageKind::WholeDict(wd) => {
            filter_whole_dict_delegated(wd, selection_mask, out, |f, hits| {
                f.with_ignore_ascii_case(ignore_ascii_case)
                    .ends_with(suffix, hits)
            })
        }
        PageKind::Framed(fp) => {
            let scan = FramedScan::new(fp, selection_mask);
            let Some(len_range) = LenRange::at_least(suffix.len()) else {
                return Ok(());
            };
            if fp.layout.delta16_prefix_lens().is_none()
                && matches!(fp.layout.residuals, ResidualLayout::Symbol { .. })
            {
                return filter_ends_with_direct_symbol(
                    scan,
                    suffix,
                    ignore_ascii_case,
                    len_range.min,
                    out,
                );
            }
            filter_framed_rows(scan, out, len_range, |row| {
                bytes_eq(&row[row.len() - suffix.len()..], suffix, ignore_ascii_case)
            })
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
    match page.kind() {
        PageKind::WholeDict(wd) => {
            filter_whole_dict_delegated(wd, selection_mask, out, |f, hits| {
                f.with_ignore_ascii_case(ignore_ascii_case)
                    .contains(needle, hits)
            })
        }
        PageKind::Framed(fp) => filter_contains_framed(
            FramedScan::new(fp, selection_mask),
            needle,
            ignore_ascii_case,
            out,
        ),
    }
}

fn filter_contains_framed(
    scan: FramedScan<'_>,
    needle: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    if !cp.is_empty() && bytes_contains(cp, needle, ignore_ascii_case) {
        return filter_framed_nonempty_active(scan, out);
    }
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = scan.fp.layout.residuals
            && needle.len() <= NFA_PATTERN_LEN_MAX
        {
            return filter_contains_delta16_symbol_nfa(
                scan,
                (symbol_table, payload),
                plens,
                needle,
                ignore_ascii_case,
                out,
            );
        }
    } else {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return filter_contains_direct_symbol_nfa(scan, needle, ignore_ascii_case, out);
            }
            ResidualLayout::Radix { .. }
                if !ignore_ascii_case
                    && cp.is_empty()
                    && scan.fp.layout.radix_multi_prefix().is_none() =>
            {
                return filter_contains_direct_radix(scan, needle, out);
            }
            ResidualLayout::Empty
            | ResidualLayout::Raw { .. }
            | ResidualLayout::Radix { .. }
            | ResidualLayout::RowLz { .. } => {}
        }
    }
    if let ResidualLayout::Symbol { symbol_table, .. } = scan.fp.layout.residuals
        && !scan.fp.with_symbol_table(symbol_table, |table| {
            symbol_table_covers_needle(table, cp, needle, ignore_ascii_case)
        })
    {
        return Ok(());
    }
    let Some(len_range) = LenRange::at_least(needle.len()) else {
        return Ok(());
    };
    if ignore_ascii_case {
        let finder = PreparedSubstring::<true>::new(needle);
        filter_framed_rows(scan, out, len_range, |row| finder.contains(row))
    } else {
        let finder = PreparedSubstring::<false>::new(needle);
        filter_framed_rows(scan, out, len_range, |row| finder.contains(row))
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
) -> Result<(), FrseError> {
    let Ok(min_row_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let cp = scan.fp.const_prefix();
    let lens = scan.fp.row_lens()?;
    let sym_view = scan.fp.symbol_view(payload)?;

    scan.fp.with_symbol_table(symbol_table, |table| {
        if !symbol_table_covers_needle(table, cp, needle, ignore_ascii_case) {
            return;
        }
        with_query_scratch(
            |s| &s.nfa_mask,
            |masks| {
                with_query_scratch(
                    |s| &s.nfa_start,
                    |starts| {
                        let nfa = if ignore_ascii_case {
                            table.build_nfa_filter_ignore_ascii_case(needle, masks, starts)
                        } else {
                            table.build_nfa_filter(needle, masks, starts)
                        };
                        let init_state = nfa.eval_tail_state(cp);
                        run_delta16_nfa_group_loop(
                            scan,
                            (table, &nfa, init_state, min_row_len, scan.fp.cp_len()),
                            (lens, plens, sym_view),
                            out,
                        );
                    },
                );
            },
        );
    });
    Ok(())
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
                && (row_matched
                    || (rlen >= min_row_len
                        && next_tok < toks.end
                        && nfa.scan_tokens(table, stream, next_tok..toks.end, end_state)))
            {
                bits |= 1u64 << lane;
            }
        } else if is_active
            && (row_matched
                || (rlen >= min_row_len
                    && !toks.is_empty()
                    && nfa.scan_tokens(table, stream, toks, state_at[plen])))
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
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    let mut state_at = Vec::with_capacity(256);

    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let _ = plens.unpack_group(g, &mut plen_buf);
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
                (&rlen_buf, &plen_buf, &tok_offsets),
                (q_start, q_stop, q_active),
                &mut state_at,
            );
        }
        *out_word = bits;
    }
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
    let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
    let nfa_window = &needle[..needle.len().min(NFA_PATTERN_LEN_MAX)];
    let cp_contains_window =
        !is_exact && !cp.is_empty() && bytes_contains(cp, nfa_window, ignore_ascii_case);
    let exact_full =
        (!is_exact && !ignore_ascii_case).then(|| PreparedSubstring::<false>::new(needle));
    let ci_full = (!is_exact && ignore_ascii_case).then(|| PreparedSubstring::<true>::new(needle));

    scan.fp.with_symbol_table(symbol_table, |table| {
        if !symbol_table_covers_needle(table, cp, needle, ignore_ascii_case) {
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
                        let cfg = NfaScanCfg {
                            table,
                            nfa: &nfa,
                            cp,
                            init_state,
                            cp_contains_window,
                            min_row_len,
                            is_exact,
                            exact_full,
                            ci_full,
                        };
                        run_direct_nfa_group_loop(scan, &cfg, lens, sym_view, out);
                    },
                );
            },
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
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        // Group-wide scan assumes each row enters from `state >= 0`, which is only sound when
        // `init_state == 0` and `cp` itself does not already contain the 16-byte NFA window.
        let first_hit_token =
            if cfg.init_state == 0 && !cfg.cp_contains_window && active.count_ones() > 4 {
                let group_toks = tok_offsets[0]..tok_offsets[glen];
                if group_toks.is_empty() {
                    continue;
                }
                let Some(hit_tok) =
                    cfg.nfa
                        .scan_tokens_find(cfg.table, sym_view.stream, group_toks, 0)
                else {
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
            if rlen_buf[lane] < cfg.min_row_len {
                continue;
            }
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            if !cfg.cp_contains_window
                && (toks.is_empty()
                    || toks.end <= first_hit_token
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

fn filter_like<const IGNORE_ASCII_CASE: bool>(
    page: FrsePage<'_>,
    pattern: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    match LikePattern::parse(pattern) {
        LikePattern::Any => filter_all_active_valid(page, selection_mask, out),
        LikePattern::Equals(lit) => filter_eq(page, &lit, IGNORE_ASCII_CASE, selection_mask, out),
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
    if let PageKind::WholeDict(wd) = page.kind() {
        return filter_whole_dict_delegated(wd, selection_mask, out, |f, hits| {
            f.with_ignore_ascii_case(IGNORE_ASCII_CASE)
                .like(pattern, hits)
        });
    }
    let matcher = CompiledLikeMatcher::<IGNORE_ASCII_CASE>::compile(pattern);
    let Some(len_range) = LenRange::at_least(matcher.min_len()) else {
        return Ok(());
    };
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
    let PageKind::Framed(fp) = page.kind() else {
        unreachable!("WholeDict handled above");
    };
    let final_sel = candidate_mask.as_deref().or(selection_mask);
    filter_framed_rows(FramedScan::new(fp, final_sel), out, len_range, |row| {
        matcher.matches(row)
    })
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
        } => {
            let sym_view = scan.fp.symbol_view(payload)?;
            let cp = scan.fp.const_prefix();
            scan.fp.with_symbol_table(symbol_table, |table| {
                let mut gbuf = GroupLens::new();
                let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
                for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
                        matcher.scan_direct_word(
                            active,
                            &gbuf.rlens,
                            |_| cp,
                            |lane, dst| {
                                let _ = table.decode_random_access_tokens::<true>(
                                    sym_view.stream,
                                    tok_offs[lane]..tok_offs[lane + 1],
                                    dst,
                                );
                            },
                        )
                    };
                }
            });
            Ok(())
        }
        ResidualLayout::Radix { .. } => filter_framed_radix(scan, lens, plens, out, &mut matcher),
        ResidualLayout::RowLz { payload } => {
            filter_framed_row_lz(scan, lens, plens, payload, out, &mut matcher)
        }
    }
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
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
    let mut gbuf = GroupLens::new();
    let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let active = scan.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = rbuf.unpack(ctx, g, lens, plens);
            let base = g * PACKED_GROUP_SIZE;
            *out_word = if plens.is_some() {
                matcher.scan_delta16_word(active, glen, ctx.cp, &rbuf.lens, |lane, dst| {
                    decode_radix_row_prefix(ctx, base + lane, rbuf.spans[lane], dst);
                })
            } else {
                matcher.scan_direct_word(
                    active,
                    &rbuf.lens.rlens,
                    |lane| ctx.row_prefix(rbuf.ids[lane] as usize),
                    |lane, dst| decode_radix_row_prefix(ctx, base + lane, rbuf.spans[lane], dst),
                )
            };
        }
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
    mut check_tail: impl FnMut(RadixGroupCtx<'_>, usize, usize, usize, (u32, u32), &mut Vec<u8>) -> bool,
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    scan.fp.with_radix_ctx(|ctx| {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        let mut tail_buf = Vec::new();
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
    scan: FramedScan<'_>,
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
        if ((scan.active_word(word_idx) >> lane) & 1) != 0 && pred(raw) {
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

fn filter_eq_direct_radix(
    scan: FramedScan<'_>,
    target_rlen: u32,
    body_needle: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = scan.fp.row_lens()?;
    let cp_len = scan.fp.cp_len();
    scan.fp.with_radix_ctx(|ctx| {
        with_query_scratch(
            |s| &s.packed_needle,
            |packed| {
                if !try_pack_radix_eq_needle(ctx.meta, body_needle, packed) {
                    return;
                }
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let mut res_lens = [0u32; PACKED_GROUP_SIZE];
                let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
                for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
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
                        if ps < pe && ctx.radix_view.payload[ps as usize..pe as usize] == packed[..]
                        {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits;
                }
            },
        );
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| raw == body_needle);
    })
}

/// Shared outer group + active-lane loop for compressed-domain `Direct + Radix` SIMD `contains`
/// kernels (`Nibble16`, `SkeletonNibble16`, `Radix64`).
#[inline(always)]
fn scan_direct_radix_clean_rows(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    min_len: u32,
    out: &mut [u64],
    mut check_clean_row: impl FnMut(usize, (usize, usize)) -> bool,
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = lens.unpack_group(g, &mut rlen_buf);
        compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let rlen = rlen_buf[lane];
            let (ps, pe) = spans[lane];
            if rlen >= min_len
                && ps < pe
                && check_clean_row(rlen as usize, (ps as usize, pe as usize))
            {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

fn filter_contains_direct_radix(
    scan: FramedScan<'_>,
    needle: &[u8],
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(needle.len()) else {
        return Ok(());
    };
    let lens = scan.fp.row_lens()?;
    let finder = PreparedSubstring::<false>::new(needle);

    scan.fp.with_radix_ctx(|ctx| {
        match ctx.meta {
            ParsedRadixMeta::Nibble16 { alphabet } if alphabet.covers(needle) => {
                dispatch!(Level::new(), simd => {
                    let needle_simd = NibbleNeedleSimd::prepare(simd, needle, alphabet, true);
                    scan_direct_radix_clean_rows(scan, ctx, lens, min_len, out, |rlen, (ps, pe)| {
                        nibble16_compressed_contains_simd(
                            simd,
                            &ctx.radix_view.payload[ps..pe],
                            rlen,
                            needle,
                            alphabet,
                            &needle_simd,
                        )
                    });
                });
            }
            ParsedRadixMeta::SkeletonNibble16 { .. } => {
                filter_contains_direct_skeleton(scan, ctx, lens, needle, &finder, out);
            }
            ParsedRadixMeta::Radix64 { alphabet } if alphabet.covers(needle) => {
                dispatch!(Level::new(), simd => {
                    let r64_regs = Radix64SimdRegisters::load(simd, alphabet);
                    let mut row_buf = Vec::new();
                    scan_direct_radix_clean_rows(scan, ctx, lens, min_len, out, |rlen, (ps, pe)| {
                        if row_buf.len() < rlen + 64 {
                            row_buf.resize(rlen + 64, 0);
                        }
                        if ps + 64 <= ctx.radix_view.payload.len() {
                            decode_radix64_simd(
                                ctx.radix_view.payload,
                                ps..pe,
                                rlen,
                                r64_regs,
                                alphabet,
                                &mut row_buf,
                            );
                        } else {
                            decode_radix64_scalar(
                                &ctx.radix_view.payload[ps..pe],
                                rlen,
                                alphabet,
                                &mut row_buf[..rlen],
                            );
                        }
                        finder.contains(&row_buf[..rlen])
                    });
                });
            }
            ParsedRadixMeta::Nibble16 { .. } | ParsedRadixMeta::Radix64 { .. } => {}
        }
        patch_page_exceptions(scan, ctx.exceptions, out, |raw| finder.contains(raw));
    })
}

fn filter_contains_direct_skeleton(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    needle: &[u8],
    finder: &PreparedSubstring<'_, false>,
    out: &mut [u64],
) {
    let ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } = ctx.meta else {
        unreachable!("filter_contains_direct_skeleton requires SkeletonNibble16");
    };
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
        let mut row_buf = [0u8; 64];
        scan_direct_radix_clean_rows(scan, ctx, lens, 0, out, |_, (ps, pe)| {
            if compressed_prefilter
                && !nibble16_compressed_contains_simd(
                    simd,
                    &ctx.radix_view.payload[ps..pe],
                    var_len,
                    needle,
                    alphabet,
                    &needle_simd,
                )
            {
                return false;
            }
            if ps + 64 <= ctx.radix_view.payload.len() {
                skeleton.decode_row_simd(
                    simd,
                    &ctx.radix_view.payload[ps..],
                    nibble_regs,
                    skel_regs,
                    &mut row_buf,
                );
            } else {
                skeleton.decode_row_scalar(
                    &ctx.radix_view.payload[ps..pe],
                    alphabet,
                    &mut row_buf[..total_len],
                );
            }
            finder.contains(&row_buf[..total_len])
        });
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
