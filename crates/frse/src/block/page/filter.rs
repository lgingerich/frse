//! Zero-copy vectorized compressed-domain bitmap filter view ([`PageFilter`]) over [`FrsePage`].
//!
//! Features:
//! - Selection-mask pushdown ([`PageFilter::with_selection_mask`]) and row-range restriction
//!   ([`PageFilter::with_row_range`]).
//! - ASCII case-insensitive mode ([`PageFilter::ignore_ascii_case`]).
//! - `O(log D)` binary-search / `O(D)` dictionary-evaluated `WholeDictionary` filters.
//! - Unified `<= 16B` exact and `> 16B` 16-byte-window `NfaFilter` compressed-domain prefilter
//!   for `Symbol` residuals.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::{Bound, Range};

use fearless_simd::{Level, dispatch};

use super::{
    FramedPrefixView, FrsePage, ParsedRadixMeta, PrefixCursor, RadixGroupCtx, RadixPayloadView,
    RawPayloadView, SymbolPayloadView, bitmap_words, compute_radix_group_spans,
    with_optional_page_symbol_table, with_page_radix_exceptions, with_page_symbol_table,
};
use crate::block::anchor_view::{AnchorView, FlatAnchorView};
use crate::block::layout::{
    AnchorEncoding, BlockHeader, PrefixLayout, ResidualLayout, SectionSpan, ValidatedLayout,
};
use crate::block::like::{CompiledLikeMatcher, LikePattern, LikePreFilter};
use crate::codecs::mini_block::MiniBlockIdsView;
use crate::codecs::radix::{
    NibbleNeedleSimd, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters, RadixExceptions,
    SkeletonSimdRegisters, decode_nibble16_scalar, decode_radix64_scalar, decode_radix64_simd,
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
    /// Uses `NfaFilter` directly for `<= 16B` needles on `Symbol` residuals, and runs `NfaFilter`
    /// on `needle[..16]` as a compressed-domain prefilter for `> 16B` needles before verifying
    /// candidate rows.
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal WholeDictionary anchor filter"
)]
fn filter_whole_dict_by_anchor_pred(
    page: FrsePage<'_>,
    encoding: AnchorEncoding,
    symbol_table: Option<SectionSpan>,
    anchors_span: SectionSpan,
    ids_span: SectionSpan,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let anchors = AnchorView::open_trusted(
        encoding,
        anchors_span.slice(page.bytes),
        symbol_table.map(|s| s.slice(page.bytes)),
    )?;
    let ids = MiniBlockIdsView::open_trusted(
        ids_span.slice(page.bytes),
        page.row_count(),
        anchors.len(),
    )?;
    let mut hit_bits = vec![0u64; bitmap_words(anchors.len() as usize)];
    let mut any_hit = false;
    anchors.for_each_entry(|id, entry| {
        if pred(entry) {
            set_bit(&mut hit_bits, id as usize);
            any_hit = true;
        }
    });
    if !any_hit {
        return Ok(());
    }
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

// ================================================================================================
// Equality (`eq` exact & ASCII CI)
// ================================================================================================

fn filter_framed_eq_empty(
    page: FrsePage<'_>,
    num_rows: u32,
    row_lens: SectionSpan,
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
            if rlen == 0 {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits & active;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal whole-dictionary exact equality filter"
)]
fn filter_whole_dict_eq(
    page: FrsePage<'_>,
    header: BlockHeader,
    symbol_table: Option<SectionSpan>,
    anchors: SectionSpan,
    ids: SectionSpan,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let anchor_view = page.open_anchors(header.anchor_encoding(), symbol_table, anchors)?;
    let Ok(target_id) = anchor_view.binary_search(needle) else {
        return Ok(());
    };
    let ids_view =
        MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, anchor_view.len())?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), header.num_rows)?;
    ids_view.filter_id_eq(target_id, active, out);
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "layout dispatcher across WholeDictionary and Framed residual paths"
)]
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
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_eq(
            page,
            header,
            symbol_table,
            anchors,
            ids,
            needle,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed {
            header, row_lens, ..
        } if needle.is_empty() => {
            filter_framed_eq_empty(page, header.num_rows, row_lens, selection_mask, out)
        }
        ValidatedLayout::Framed {
            prefix: None,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } => {
            let Ok(target_len) = u32::try_from(needle.len()) else {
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
                    let _ = t.build_eq_verdicts(needle, v);
                },
                |rlen| (rlen != target_len).then_some(false),
                |t, s, _, toks| symbol_early_exit_eq(t, s, toks, needle),
            )
        }
        ValidatedLayout::Framed {
            header,
            prefix,
            row_lens,
            residuals:
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions,
                    payload,
                },
            ..
        } if !matches!(prefix, Some(PrefixLayout::PrefixDictionary { .. })) => filter_eq_radix(
            page,
            header.num_rows,
            prefix,
            row_lens,
            mode,
            meta,
            exceptions,
            payload,
            needle,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed { .. } => filter_framed_rows(
            page,
            selection_mask,
            out,
            Some(needle.len()..needle.len() + 1),
            |row| row == needle,
        ),
    }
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
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_by_anchor_pred(
            page,
            header.anchor_encoding(),
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |entry| entry.len() == needle.len() && entry.eq_ignore_ascii_case(needle),
        ),
        ValidatedLayout::Framed {
            header, row_lens, ..
        } if needle.is_empty() => {
            filter_framed_eq_empty(page, header.num_rows, row_lens, selection_mask, out)
        }
        ValidatedLayout::Framed {
            prefix: None,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } => {
            let Ok(target_len) = u32::try_from(needle.len()) else {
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
                    let _ = t.build_eq_ignore_ascii_case_verdicts(needle, v);
                },
                |rlen| (rlen != target_len).then_some(false),
                |t, s, _, toks| symbol_early_exit_eq_ignore_ascii_case(t, s, toks, needle),
            )
        }
        ValidatedLayout::Framed { .. } => filter_framed_rows(
            page,
            selection_mask,
            out,
            Some(needle.len()..needle.len() + 1),
            |row| row.eq_ignore_ascii_case(needle),
        ),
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
    header: BlockHeader,
    symbol_table: Option<SectionSpan>,
    anchors: SectionSpan,
    ids: SectionSpan,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let anchor_view = AnchorView::open_trusted(
        header.anchor_encoding(),
        anchors.slice(page.bytes),
        symbol_table.map(|s| s.slice(page.bytes)),
    )?;
    let start = match lower {
        Bound::Unbounded => 0,
        Bound::Included(lo) => anchor_view.partition_point(|e| e < lo),
        Bound::Excluded(lo) => anchor_view.partition_point(|e| e <= lo),
    };
    let end = match upper {
        Bound::Unbounded => anchor_view.len(),
        Bound::Included(hi) => anchor_view.partition_point(|e| e <= hi),
        Bound::Excluded(hi) => anchor_view.partition_point(|e| e < hi),
    };
    if start >= end {
        return Ok(());
    }
    let ids_view =
        MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, anchor_view.len())?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), header.num_rows)?;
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
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_between(
            page,
            header,
            symbol_table,
            anchors,
            ids,
            lower,
            upper,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed {
            prefix: None,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } => {
            let empty_matches = matches_bounds(b"", lower, upper);
            scan_direct_symbol_verdicts(
                page,
                row_lens,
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
            )
        }
        ValidatedLayout::Framed { .. } => {
            filter_framed_rows(page, selection_mask, out, None, |row| {
                matches_bounds(row, lower, upper)
            })
        }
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
    header: BlockHeader,
    symbol_table: Option<SectionSpan>,
    anchors: SectionSpan,
    ids: SectionSpan,
    needles: &[&[u8]],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let anchor_view = page.open_anchors(header.anchor_encoding(), symbol_table, anchors)?;
    let mut hit_bits = vec![0u64; bitmap_words(anchor_view.len() as usize)];
    let mut any = false;
    for &needle in needles {
        if let Ok(id) = anchor_view.binary_search(needle) {
            set_bit(&mut hit_bits, id as usize);
            any = true;
        }
    }
    if !any {
        return Ok(());
    }
    let ids_view =
        MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, anchor_view.len())?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), header.num_rows)?;
    ids_view.filter_hit_set(&hit_bits, active, out);
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "layout dispatcher across WholeDictionary and Framed residual paths"
)]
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
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } if !ignore_ascii_case => filter_whole_dict_in_exact(
            page,
            header,
            symbol_table,
            anchors,
            ids,
            needles,
            selection_mask,
            out,
        ),
        ValidatedLayout::WholeDictionary {
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_by_anchor_pred(
            page,
            header.anchor_encoding(),
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |entry| {
                needles
                    .iter()
                    .any(|&n| entry.len() == n.len() && entry.eq_ignore_ascii_case(n))
            },
        ),
        ValidatedLayout::Framed {
            prefix: None,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } if !ignore_ascii_case => filter_in_direct_symbol(
            page,
            row_lens,
            symbol_table,
            payload,
            needles,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed { .. } => {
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
    }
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
    header: BlockHeader,
    symbol_table: Option<SectionSpan>,
    anchors: SectionSpan,
    ids: SectionSpan,
    prefix: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let anchor_view = page.open_anchors(header.anchor_encoding(), symbol_table, anchors)?;
    let mut upper_buf = Vec::new();
    let start = anchor_view.partition_point(|e| e < prefix);
    let end = match next_prefix_upper_bound(prefix, &mut upper_buf) {
        Some(hi) => anchor_view.partition_point(|e| e < hi),
        None => anchor_view.len(),
    };
    if start >= end {
        return Ok(());
    }
    let ids_view =
        MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, anchor_view.len())?;
    let active = ActiveRows::new(selection_mask, page.validity_bitmap(), header.num_rows)?;
    ids_view.filter_id_range(start..end, active, out);
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "layout dispatcher across WholeDictionary and Framed residual paths"
)]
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
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } if !ignore_ascii_case => filter_whole_dict_starts_with_exact(
            page,
            header,
            symbol_table,
            anchors,
            ids,
            prefix,
            selection_mask,
            out,
        ),
        ValidatedLayout::WholeDictionary {
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_by_anchor_pred(
            page,
            header.anchor_encoding(),
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |entry| {
                entry.len() >= prefix.len() && entry[..prefix.len()].eq_ignore_ascii_case(prefix)
            },
        ),
        ValidatedLayout::Framed {
            prefix: None,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } => filter_starts_with_direct_symbol(
            page,
            row_lens,
            symbol_table,
            payload,
            prefix,
            ignore_ascii_case,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed { .. } => filter_framed_rows(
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
        ),
    }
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
    prefix: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Ok(min_len) = u32::try_from(prefix.len()) else {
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
                let _ = t.build_prefix_ignore_ascii_case_verdicts(prefix, v);
            } else {
                let _ = t.build_prefix_verdicts(prefix, v);
            }
        },
        |rlen| (rlen < min_len).then_some(false),
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_starts_with_ignore_ascii_case(t, s, toks, prefix)
            } else {
                symbol_early_exit_starts_with(t, s, toks, prefix)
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
    scan_direct_symbol_verdicts(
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
    match page.layout {
        ValidatedLayout::WholeDictionary {
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_by_anchor_pred(
            page,
            header.anchor_encoding(),
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |entry| {
                entry.len() >= suffix.len()
                    && if ignore_ascii_case {
                        entry[entry.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
                    } else {
                        entry.ends_with(suffix)
                    }
            },
        ),
        ValidatedLayout::Framed {
            prefix: None,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } => filter_ends_with_direct_symbol(
            page,
            row_lens,
            symbol_table,
            payload,
            suffix,
            ignore_ascii_case,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed { .. } => filter_framed_rows(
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
// Substring `contains` (with unified > 16B `NfaFilter` 16-byte prefilter!)
// ================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "internal whole-dictionary substring filter"
)]
fn filter_whole_dict_contains(
    page: FrsePage<'_>,
    encoding: AnchorEncoding,
    symbol_table: Option<SectionSpan>,
    anchors: SectionSpan,
    ids: SectionSpan,
    needle: &[u8],
    ignore_ascii_case: bool,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if ignore_ascii_case {
        let finder = PreparedSubstring::<true>::new(needle);
        filter_whole_dict_by_anchor_pred(
            page,
            encoding,
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |e| finder.contains(e),
        )
    } else {
        let finder = PreparedSubstring::<false>::new(needle);
        filter_whole_dict_by_anchor_pred(
            page,
            encoding,
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |e| finder.contains(e),
        )
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "layout dispatcher across WholeDictionary and Framed residual paths"
)]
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
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => filter_whole_dict_contains(
            page,
            header.anchor_encoding(),
            symbol_table,
            anchors,
            ids,
            needle,
            ignore_ascii_case,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed {
            header,
            prefix,
            row_lens,
            residuals:
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                },
            ..
        } => filter_contains_symbol_nfa(
            page,
            header.num_rows,
            prefix,
            row_lens,
            symbol_table,
            payload,
            needle,
            ignore_ascii_case,
            selection_mask,
            out,
        ),
        ValidatedLayout::Framed {
            header,
            prefix,
            row_lens,
            residuals:
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions,
                    payload,
                },
            ..
        } if !ignore_ascii_case
            && !matches!(prefix, Some(PrefixLayout::PrefixDictionary { .. })) =>
        {
            filter_contains_radix(
                page,
                header.num_rows,
                prefix,
                row_lens,
                mode,
                meta,
                exceptions,
                payload,
                needle,
                selection_mask,
                out,
            )
        }
        ValidatedLayout::Framed { .. } if ignore_ascii_case => {
            let finder = PreparedSubstring::<true>::new(needle);
            filter_framed_rows(
                page,
                selection_mask,
                out,
                Some(needle.len()..usize::MAX),
                |row| finder.contains(row),
            )
        }
        ValidatedLayout::Framed { .. } => {
            let finder = PreparedSubstring::<false>::new(needle);
            filter_framed_rows(
                page,
                selection_mask,
                out,
                Some(needle.len()..usize::MAX),
                |row| finder.contains(row),
            )
        }
    }
}

struct NfaVerifyCtx<'a> {
    prefix_view: FramedPrefixView<'a>,
    is_direct: bool,
    is_exact: bool,
    ignore_ascii_case: bool,
    exact_full: Option<PreparedSubstring<'a, false>>,
    ci_full: Option<PreparedSubstring<'a, true>>,
    exact_win: Option<PreparedSubstring<'a, false>>,
    ci_win: Option<PreparedSubstring<'a, true>>,
}

impl<'a> NfaVerifyCtx<'a> {
    fn new(prefix_view: FramedPrefixView<'a>, needle: &'a [u8], ignore_ascii_case: bool) -> Self {
        let is_direct = matches!(prefix_view, FramedPrefixView::Direct);
        let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
        let nfa_window = &needle[..needle.len().min(NFA_PATTERN_LEN_MAX)];
        Self {
            prefix_view,
            is_direct,
            is_exact,
            ignore_ascii_case,
            exact_full: (!is_exact && !ignore_ascii_case)
                .then(|| PreparedSubstring::<false>::new(needle)),
            ci_full: (!is_exact && ignore_ascii_case)
                .then(|| PreparedSubstring::<true>::new(needle)),
            exact_win: (!is_direct && !ignore_ascii_case)
                .then(|| PreparedSubstring::<false>::new(nfa_window)),
            ci_win: (!is_direct && ignore_ascii_case)
                .then(|| PreparedSubstring::<true>::new(nfa_window)),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal NFA row verification helper"
    )]
    #[inline]
    fn check_row(
        &self,
        table: &SymbolTable,
        nfa: &NfaFilter<'_>,
        stream: &[u8],
        row_id: usize,
        rlen: usize,
        plen: usize,
        toks: Range<usize>,
        first_hit_token: usize,
        pfx_cursor: &mut PrefixCursor,
        row_buf: &mut Vec<u8>,
    ) -> bool {
        let candidate = if self.is_direct {
            toks.end > first_hit_token && nfa.scan_tokens(table, stream, toks.clone(), 0)
        } else {
            let pfx = pfx_cursor.row_prefix(self.prefix_view, row_id, plen, Some(table));
            let pfx_hit = if self.ignore_ascii_case {
                self.ci_win.as_ref().is_some_and(|w| w.contains(pfx))
            } else {
                self.exact_win.as_ref().is_some_and(|w| w.contains(pfx))
            };
            pfx_hit || nfa.scan_tokens(table, stream, toks.clone(), nfa.eval_tail_state(pfx))
        };
        if !candidate {
            return false;
        }
        self.verify_candidate(table, stream, row_id, rlen, plen, toks, pfx_cursor, row_buf)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal NFA full-row verification helper"
    )]
    #[inline]
    fn verify_candidate(
        &self,
        table: &SymbolTable,
        stream: &[u8],
        row_id: usize,
        rlen: usize,
        plen: usize,
        toks: Range<usize>,
        pfx_cursor: &mut PrefixCursor,
        row_buf: &mut Vec<u8>,
    ) -> bool {
        if self.is_exact {
            return true;
        }
        row_buf.clear();
        row_buf.resize(rlen, 0);
        if !self.is_direct && plen > 0 {
            let pfx = pfx_cursor.row_prefix(self.prefix_view, row_id, plen, Some(table));
            row_buf[..plen].copy_from_slice(pfx);
        }
        if rlen > plen {
            let _ =
                table.decode_random_access_tokens::<true>(stream, toks, &mut row_buf[plen..rlen]);
        }
        if self.ignore_ascii_case {
            self.ci_full.as_ref().is_some_and(|f| f.contains(row_buf))
        } else {
            self.exact_full
                .as_ref()
                .is_some_and(|f| f.contains(row_buf))
        }
    }
}

/// Precomputed per-entry NFA prefix summary for `PrefixDictionary` (at most 256 entries).
///
/// In `PrefixDictionary`, every row uses the full dictionary entry `anchors.entry(row_anchors[r])`
/// without truncation (`plen == entry.len()`), so each entry's `pfx_hit` and `pfx_tail_state` are
/// exact for every row referencing that entry.
struct PrefixDictNfaCache<'a> {
    anchors: FlatAnchorView<'a>,
    row_anchors: &'a [u8],
    pfx_hit: [bool; 256],
    pfx_tail_state: [u32; 256],
    dirty_mask: [u64; 4],
    any_pfx_hit: bool,
    any_pfx_tail_nonzero: bool,
}

impl<'a> PrefixDictNfaCache<'a> {
    fn new(
        anchors: FlatAnchorView<'a>,
        row_anchors: &'a [u8],
        ctx: &NfaVerifyCtx<'_>,
        nfa: &NfaFilter<'_>,
    ) -> Self {
        let mut pfx_hit = [false; 256];
        let mut pfx_tail_state = [0u32; 256];
        let mut dirty_mask = [0u64; 4];
        let mut any_pfx_hit = false;
        let mut any_pfx_tail_nonzero = false;
        let dict_len = (anchors.len() as usize).min(256);
        for id in 0..dict_len {
            let pfx = anchors.entry(narrow(id));
            let hit = if ctx.ignore_ascii_case {
                ctx.ci_win.as_ref().is_some_and(|w| w.contains(pfx))
            } else {
                ctx.exact_win.as_ref().is_some_and(|w| w.contains(pfx))
            };
            pfx_hit[id] = hit;
            if hit {
                any_pfx_hit = true;
                dirty_mask[id >> 6] |= 1u64 << (id & 63);
            } else {
                let tail = nfa.eval_tail_state(pfx);
                pfx_tail_state[id] = tail;
                if tail != 0 {
                    any_pfx_tail_nonzero = true;
                    dirty_mask[id >> 6] |= 1u64 << (id & 63);
                }
            }
        }
        Self {
            anchors,
            row_anchors,
            pfx_hit,
            pfx_tail_state,
            dirty_mask,
            any_pfx_hit,
            any_pfx_tail_nonzero,
        }
    }

    #[inline(always)]
    const fn can_prescan_group(&self) -> bool {
        !self.any_pfx_hit && !self.any_pfx_tail_nonzero
    }

    #[inline(always)]
    const fn is_dirty(&self, id: usize) -> bool {
        (self.dirty_mask[id >> 6] >> (id & 63)) & 1 != 0
    }

    #[inline]
    fn dirty_rows_mask(&self, group_start: usize, mut active: u64) -> u64 {
        let mut dirty = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let id = usize::from(self.row_anchors[group_start + lane]);
            if self.is_dirty(id) {
                dirty |= 1u64 << lane;
            }
        }
        dirty
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal PrefixDict NFA row check helper"
    )]
    #[inline]
    fn check_row(
        &self,
        ctx: &NfaVerifyCtx<'_>,
        table: &SymbolTable,
        nfa: &NfaFilter<'_>,
        stream: &[u8],
        row_id: usize,
        rlen: usize,
        toks: Range<usize>,
        first_hit_token: usize,
        is_dirty_row: bool,
        pfx_cursor: &mut PrefixCursor,
        row_buf: &mut Vec<u8>,
    ) -> bool {
        let candidate = if !is_dirty_row {
            toks.end > first_hit_token && nfa.scan_tokens(table, stream, toks.clone(), 0)
        } else {
            let id = usize::from(self.row_anchors[row_id]);
            self.pfx_hit[id]
                || nfa.scan_tokens(table, stream, toks.clone(), self.pfx_tail_state[id])
        };
        if !candidate {
            return false;
        }
        if ctx.is_exact {
            return true;
        }
        let plen = self.anchors.entry_len(u32::from(self.row_anchors[row_id])) as usize;
        ctx.verify_candidate(table, stream, row_id, rlen, plen, toks, pfx_cursor, row_buf)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Symbol NFA contains kernel"
)]
fn filter_contains_symbol_nfa(
    page: FrsePage<'_>,
    num_rows: u32,
    prefix_layout: Option<PrefixLayout>,
    row_lens_span: SectionSpan,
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
    let prefix_view = FramedPrefixView::open_trusted(prefix_layout, page.bytes, num_rows);
    let ctx = NfaVerifyCtx::new(prefix_view, needle, ignore_ascii_case);
    let nfa_window = &needle[..needle.len().min(NFA_PATTERN_LEN_MAX)];

    with_page_symbol_table(symbol_table_span.slice(page.bytes), |table| {
        if ctx.is_direct {
            let bytes_ok = if ignore_ascii_case {
                table.might_contain_bytes_ignore_ascii_case(needle)
            } else {
                table.might_contain_bytes(needle)
            };
            if !bytes_ok {
                return;
            }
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
                        let prefix_dict = match prefix_view {
                            FramedPrefixView::PrefixDict {
                                anchors,
                                row_anchors,
                            } => {
                                let cache =
                                    PrefixDictNfaCache::new(anchors, row_anchors, &ctx, &nfa);
                                if cache.can_prescan_group() {
                                    let bytes_ok = if ignore_ascii_case {
                                        table.might_contain_bytes_ignore_ascii_case(needle)
                                    } else {
                                        table.might_contain_bytes(needle)
                                    };
                                    if !bytes_ok {
                                        return;
                                    }
                                }
                                Some(cache)
                            }
                            _ => None,
                        };
                        run_nfa_group_loop(
                            page,
                            table,
                            &nfa,
                            lens,
                            sym_view,
                            &ctx,
                            prefix_dict.as_ref(),
                            min_row_len,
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

/// Prescan a 64-row NFA group, returning `Some((remaining_active, dirty_rows, first_hit_token))`
/// or `None` if the entire group is eliminated.
#[expect(
    clippy::too_many_arguments,
    reason = "internal NFA group prescan helper"
)]
#[inline]
fn prescan_nfa_group(
    can_prescan: bool,
    prefix_dict: Option<&PrefixDictNfaCache<'_>>,
    table: &SymbolTable,
    nfa: &NfaFilter<'_>,
    stream: &[u8],
    group_start: usize,
    active: u64,
    group_tokens: Range<usize>,
) -> Option<(u64, u64, usize)> {
    if can_prescan {
        if active.count_ones() <= 4 {
            return Some((active, 0, 0));
        }
        if group_tokens.is_empty() {
            return None;
        }
        let hit_tok = nfa.scan_tokens_find(table, stream, group_tokens, 0)?;
        return Some((active, 0, hit_tok));
    }
    let Some(cache) = prefix_dict else {
        return Some((active, 0, 0));
    };
    let dirty_rows = cache.dirty_rows_mask(group_start, active);
    let clean_rows = active & !dirty_rows;
    if clean_rows.count_ones() <= 4 {
        return Some((active, dirty_rows, 0));
    }
    if !group_tokens.is_empty()
        && let Some(hit_tok) = nfa.scan_tokens_find(table, stream, group_tokens, 0)
    {
        return Some((active, dirty_rows, hit_tok));
    }
    (dirty_rows != 0).then_some((dirty_rows, dirty_rows, 0))
}

#[expect(clippy::too_many_arguments, reason = "internal NFA lane verifier")]
#[inline(always)]
fn check_nfa_lane(
    ctx: &NfaVerifyCtx<'_>,
    prefix_dict: Option<&PrefixDictNfaCache<'_>>,
    table: &SymbolTable,
    nfa: &NfaFilter<'_>,
    stream: &[u8],
    row_id: usize,
    rlen: usize,
    plen: usize,
    toks: Range<usize>,
    first_hit_token: usize,
    is_dirty: bool,
    pfx_cursor: &mut PrefixCursor,
    row_buf: &mut Vec<u8>,
) -> bool {
    if let Some(cache) = prefix_dict {
        cache.check_row(
            ctx,
            table,
            nfa,
            stream,
            row_id,
            rlen,
            toks,
            first_hit_token,
            is_dirty,
            pfx_cursor,
            row_buf,
        )
    } else {
        ctx.check_row(
            table,
            nfa,
            stream,
            row_id,
            rlen,
            plen,
            toks,
            first_hit_token,
            pfx_cursor,
            row_buf,
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "internal 64-row NFA group loop")]
fn run_nfa_group_loop(
    page: FrsePage<'_>,
    table: &SymbolTable,
    nfa: &NfaFilter<'_>,
    lens: IndexedPackedU32<'_>,
    sym_view: SymbolPayloadView<'_>,
    ctx: &NfaVerifyCtx<'_>,
    prefix_dict: Option<&PrefixDictNfaCache<'_>>,
    min_row_len: u32,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let can_prescan =
        ctx.is_direct || prefix_dict.is_some_and(PrefixDictNfaCache::can_prescan_group);
    let need_plen_buf = !ctx.is_direct && prefix_dict.is_none();
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let mut pfx_cursor = PrefixCursor::new();
    let mut row_buf = Vec::new();
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let group_start = g * PACKED_GROUP_SIZE;
        let glen = lens.unpack_group(g, &mut rlen_buf);
        if need_plen_buf {
            ctx.prefix_view
                .unpack_group_prefix_lens(g, glen, &mut plen_buf);
        }
        let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
        let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
        tok_offsets[0] = sym_view.tok_counts.group_cum(g) as usize;
        for i in 0..glen {
            tok_offsets[i + 1] = tok_offsets[i] + tcnt_buf[i] as usize;
        }
        let Some((mut active, dirty_rows, first_hit_token)) = prescan_nfa_group(
            can_prescan,
            prefix_dict,
            table,
            nfa,
            sym_view.stream,
            group_start,
            active,
            tok_offsets[0]..tok_offsets[glen],
        ) else {
            continue;
        };
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if rlen_buf[lane] < min_row_len {
                continue;
            }
            let plen = if ctx.is_direct {
                0
            } else {
                plen_buf[lane] as usize
            };
            if check_nfa_lane(
                ctx,
                prefix_dict,
                table,
                nfa,
                sym_view.stream,
                group_start + lane,
                rlen_buf[lane] as usize,
                plen,
                tok_offsets[lane]..tok_offsets[lane + 1],
                first_hit_token,
                ((dirty_rows >> lane) & 1) != 0,
                &mut pfx_cursor,
                &mut row_buf,
            ) {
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
    let matcher = CompiledLikeMatcher::<IGNORE_ASCII_CASE>::compile(pattern);
    if let ValidatedLayout::WholeDictionary {
        header,
        symbol_table,
        anchors,
        ids,
        ..
    } = page.layout
    {
        return filter_whole_dict_by_anchor_pred(
            page,
            header.anchor_encoding(),
            symbol_table,
            anchors,
            ids,
            selection_mask,
            out,
            |e| matcher.matches(e),
        );
    }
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
// General Framed row scanner split by residual kind
// ================================================================================================

#[expect(clippy::too_many_lines, reason = "4-arm residual kind dispatcher")]
fn filter_framed_rows(
    page: FrsePage<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let ValidatedLayout::Framed {
        header,
        prefix,
        row_lens,
        residuals,
        ..
    } = page.layout
    else {
        unreachable!("filter_framed_rows called on WholeDictionary")
    };
    let lens = IndexedPackedU32::open_trusted(row_lens.slice(page.bytes), header.num_rows)?;
    let prefix_view = FramedPrefixView::open_trusted(prefix, page.bytes, header.num_rows);
    match residuals {
        ResidualLayout::Empty => {
            filter_framed_empty(
                page,
                lens,
                prefix_view,
                selection_mask,
                out,
                len_filter,
                pred,
            );
            Ok(())
        }
        ResidualLayout::Raw { payload } => {
            let raw_view = RawPayloadView::open_trusted(
                prefix_view,
                payload.slice(page.bytes),
                header.num_rows,
            )?;
            filter_framed_raw(
                page,
                lens,
                prefix_view,
                raw_view,
                selection_mask,
                out,
                len_filter,
                pred,
            );
            Ok(())
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => filter_framed_symbol(
            page,
            lens,
            prefix_view,
            symbol_table.slice(page.bytes),
            payload.slice(page.bytes),
            selection_mask,
            out,
            len_filter,
            pred,
        ),
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => filter_framed_radix(
            page,
            lens,
            prefix_view,
            mode,
            meta,
            exceptions,
            payload,
            selection_mask,
            out,
            len_filter,
            pred,
        ),
    }
}

#[inline(always)]
fn len_matches(len_filter: &Option<Range<usize>>, rlen: usize) -> bool {
    match len_filter {
        None => true,
        Some(r) => rlen >= r.start && rlen < r.end,
    }
}

#[expect(clippy::too_many_arguments, reason = "internal framed empty scanner")]
fn filter_framed_empty(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut pfx_cursor = PrefixCursor::new();
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let _ = lens.unpack_group(g, &mut rlen_buf);
        let base = g * PACKED_GROUP_SIZE;
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let rlen = rlen_buf[lane] as usize;
            if len_matches(&len_filter, rlen)
                && pred(pfx_cursor.row_prefix(prefix_view, base + lane, rlen, None))
            {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

#[expect(clippy::too_many_arguments, reason = "internal framed raw scanner")]
fn filter_framed_raw(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    raw_view: RawPayloadView<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let raw = raw_view.payload;
    let is_direct = matches!(prefix_view, FramedPrefixView::Direct);
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut pfx_cursor = PrefixCursor::new();
    let mut row_buf = Vec::new();

    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let base = g * PACKED_GROUP_SIZE;
        let mut bits = 0u64;
        if is_direct {
            let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
            offs[0] = lens.group_cum(g) as usize;
            for i in 0..glen {
                offs[i + 1] = offs[i] + rlen_buf[i] as usize;
            }
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if len_matches(&len_filter, rlen_buf[lane] as usize)
                    && pred(&raw[offs[lane]..offs[lane + 1]])
                {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            let mut res_pos = match prefix_view {
                FramedPrefixView::Direct => unreachable!(),
                FramedPrefixView::Stride8 { prefix_lens, .. } => {
                    (lens.group_cum(g) - prefix_lens.group_cum(g)) as usize
                }
                FramedPrefixView::PrefixDict { .. } => raw_view.group_raw_offset(g),
            };
            for lane in 0..glen {
                let rlen = rlen_buf[lane] as usize;
                let plen = plen_buf[lane] as usize;
                let res_len = rlen - plen;
                if ((active >> lane) & 1) != 0 && len_matches(&len_filter, rlen) {
                    let pfx = pfx_cursor.row_prefix(prefix_view, base + lane, plen, None);
                    let res = &raw[res_pos..res_pos + res_len];
                    let hit = if plen == 0 {
                        pred(res)
                    } else if res_len == 0 {
                        pred(pfx)
                    } else {
                        row_buf.clear();
                        row_buf.extend_from_slice(pfx);
                        row_buf.extend_from_slice(res);
                        pred(&row_buf)
                    };
                    if hit {
                        bits |= 1u64 << lane;
                    }
                }
                res_pos += res_len;
            }
        }
        *out_word = bits;
    }
}

#[expect(clippy::too_many_arguments, reason = "internal framed symbol scanner")]
fn filter_framed_symbol(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    symbol_table_section: &[u8],
    payload_section: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let sym_view = SymbolPayloadView::open_trusted(payload_section, page.row_count())?;
    let is_direct = matches!(prefix_view, FramedPrefixView::Direct);
    with_page_symbol_table(symbol_table_section, |table| {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        let mut row_buf = Vec::new();
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            if !is_direct {
                prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            }
            let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
            let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
            tok_offsets[0] = sym_view.tok_counts.group_cum(g) as usize;
            for i in 0..glen {
                tok_offsets[i + 1] = tok_offsets[i] + tcnt_buf[i] as usize;
            }
            let base = g * PACKED_GROUP_SIZE;
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let rlen = rlen_buf[lane] as usize;
                if !len_matches(&len_filter, rlen) {
                    continue;
                }
                row_buf.clear();
                row_buf.resize(rlen, 0);
                let plen = if is_direct {
                    0
                } else {
                    let plen = plen_buf[lane] as usize;
                    if plen > 0 {
                        let pfx =
                            pfx_cursor.row_prefix(prefix_view, base + lane, plen, Some(table));
                        row_buf[..plen].copy_from_slice(pfx);
                    }
                    plen
                };
                if rlen > plen {
                    let _ = table.decode_random_access_tokens::<true>(
                        sym_view.stream,
                        tok_offsets[lane]..tok_offsets[lane + 1],
                        &mut row_buf[plen..rlen],
                    );
                }
                if pred(&row_buf) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    });
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "internal framed radix scanner")]
fn filter_framed_radix(
    page: FrsePage<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
    len_filter: Option<Range<usize>>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> Result<(), FrseError> {
    let num_rows = page.row_count();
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
        let is_direct = matches!(prefix_view, FramedPrefixView::Direct);
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        let mut row_buf = Vec::new();

        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            for i in 0..glen {
                res_lens[i] = rlen_buf[i] - plen_buf[i];
            }
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            let base = g * PACKED_GROUP_SIZE;
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let rlen = rlen_buf[lane] as usize;
                if !len_matches(&len_filter, rlen) {
                    continue;
                }
                let plen = if is_direct {
                    0
                } else {
                    plen_buf[lane] as usize
                };
                decode_radix_row_into_buf(
                    ctx,
                    prefix_view,
                    &mut pfx_cursor,
                    is_direct,
                    base + lane,
                    rlen,
                    plen,
                    spans[lane],
                    &mut row_buf,
                );
                if pred(&row_buf) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal radix row scratch decoder"
)]
fn decode_radix_row_into_buf(
    ctx: RadixGroupCtx<'_>,
    prefix_view: FramedPrefixView<'_>,
    pfx_cursor: &mut PrefixCursor,
    is_direct: bool,
    row_id: usize,
    rlen: usize,
    plen: usize,
    (pstart, pend): (usize, usize),
    row_buf: &mut Vec<u8>,
) {
    row_buf.clear();
    row_buf.resize(rlen, 0);
    if !is_direct && plen > 0 {
        let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, None);
        row_buf[..plen].copy_from_slice(pfx);
    }
    let res_len = rlen - plen;
    if res_len == 0 {
        return;
    }
    if pstart == pend {
        if let Some(raw_exc) = ctx.exceptions.and_then(|e| e.get(narrow(row_id))) {
            row_buf[plen..rlen].copy_from_slice(raw_exc);
        }
        return;
    }
    let packed = &ctx.radix_view.payload[pstart..pend];
    match ctx.meta {
        ParsedRadixMeta::Nibble16 { alphabet } => {
            decode_nibble16_scalar(packed, res_len, alphabet, &mut row_buf[plen..rlen]);
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            decode_radix64_scalar(packed, res_len, alphabet, &mut row_buf[plen..rlen]);
        }
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton.decode_row_scalar(packed, alphabet, &mut row_buf[plen..rlen]);
        }
    }
}

// ================================================================================================
// Compressed-domain Radix `eq` and `contains` (`Direct + Radix` & `Stride8Prefix + Radix`)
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal compressed-domain radix equality filter"
)]
fn filter_eq_radix(
    page: FrsePage<'_>,
    num_rows: u32,
    prefix_layout: Option<PrefixLayout>,
    row_lens_span: SectionSpan,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    let prefix_view = FramedPrefixView::open_trusted(prefix_layout, page.bytes, num_rows);

    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        if matches!(prefix_view, FramedPrefixView::Direct) {
            filter_eq_direct_radix(page, ctx, lens, needle, selection_mask, out);
        } else {
            filter_eq_stride8_radix(page, ctx, lens, prefix_view, needle, selection_mask, out);
        }
    })
}

fn filter_eq_direct_radix_empty(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let _ = lens.unpack_group(g, &mut rlen_buf);
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if rlen_buf[lane] == 0 {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
    patch_page_exceptions(page, selection_mask, ctx.exceptions, out, |raw| {
        raw.is_empty()
    });
}

fn filter_eq_direct_radix(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    if needle.is_empty() {
        filter_eq_direct_radix_empty(page, ctx, lens, selection_mask, out);
        return;
    }
    let Ok(tlen) = u32::try_from(needle.len()) else {
        return;
    };
    with_query_scratch(
        |s| &s.packed_needle,
        |packed| {
            packed.clear();
            let can_match_clean = match ctx.meta {
                ParsedRadixMeta::Nibble16 { alphabet } => alphabet.try_pack_needle(needle, packed),
                ParsedRadixMeta::Radix64 { alphabet } => alphabet.try_pack_needle(needle, packed),
                ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                    skeleton.matches_row(needle, alphabet) && {
                        skeleton.encode(needle, alphabet, packed);
                        true
                    }
                }
            };
            if !can_match_clean {
                return;
            }
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
            for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
                let mut cand = active_word(page, selection_mask, g);
                if cand == 0 {
                    continue;
                }
                let _ = lens.unpack_group(g, &mut rlen_buf);
                let mut matching_len = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    if rlen_buf[lane] == tlen {
                        matching_len |= 1u64 << lane;
                    }
                }
                if matching_len == 0 {
                    continue;
                }
                compute_radix_group_spans(ctx, g, &rlen_buf, &mut spans);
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
        raw == needle
    });
}

#[inline]
fn radix_clean_row_eq(
    meta: &ParsedRadixMeta,
    packed: &[u8],
    rem: &[u8],
    skel_packed: &mut Vec<u8>,
) -> bool {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => rem
            .iter()
            .enumerate()
            .all(|(i, &b)| alphabet.byte_at_index(packed, i) == b),
        ParsedRadixMeta::Radix64 { alphabet } => rem
            .iter()
            .enumerate()
            .all(|(i, &b)| alphabet.byte_at_index(packed, i) == b),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            if skeleton.matches_row(rem, alphabet) {
                skel_packed.clear();
                skeleton.encode(rem, alphabet, skel_packed);
                packed == skel_packed.as_slice()
            } else {
                false
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Stride8Prefix+Radix compressed equality filter"
)]
fn filter_eq_stride8_radix(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let Ok(tlen) = u32::try_from(needle.len()) else {
        return;
    };
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        let mut skel_packed = Vec::new();

        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let mut matching_len = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if rlen_buf[lane] == tlen {
                    matching_len |= 1u64 << lane;
                }
            }
            if matching_len == 0 {
                continue;
            }
            prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            for i in 0..glen {
                res_lens[i] = rlen_buf[i] - plen_buf[i];
            }
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            let base = g * PACKED_GROUP_SIZE;
            let mut bits = 0u64;
            while matching_len != 0 {
                let lane = matching_len.trailing_zeros() as usize;
                matching_len &= matching_len - 1;
                let row_id = base + lane;
                let plen = plen_buf[lane] as usize;
                let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, sym_table);
                if !needle.starts_with(pfx) {
                    continue;
                }
                let rem = &needle[plen..];
                let (pstart, pend) = spans[lane];
                let matched = if rem.is_empty() {
                    true
                } else if pstart == pend {
                    ctx.exceptions
                        .and_then(|e| e.get(narrow(row_id)))
                        .is_some_and(|raw| raw == rem)
                } else {
                    radix_clean_row_eq(
                        ctx.meta,
                        &ctx.radix_view.payload[pstart..pend],
                        rem,
                        &mut skel_packed,
                    )
                };
                if matched {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal compressed-domain radix contains filter"
)]
fn filter_contains_radix(
    page: FrsePage<'_>,
    num_rows: u32,
    prefix_layout: Option<PrefixLayout>,
    row_lens_span: SectionSpan,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    let prefix_view = FramedPrefixView::open_trusted(prefix_layout, page.bytes, num_rows);
    let finder = PreparedSubstring::<false>::new(needle);

    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        if matches!(prefix_view, FramedPrefixView::Direct) {
            filter_contains_direct_radix(page, ctx, lens, needle, &finder, selection_mask, out);
        } else {
            filter_contains_stride8_radix(
                page,
                ctx,
                lens,
                prefix_view,
                needle,
                &finder,
                selection_mask,
                out,
            );
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Direct+Radix compressed contains dispatcher"
)]
fn filter_contains_direct_radix(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    needle: &[u8],
    finder: &PreparedSubstring<'_, false>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let Ok(min_len) = u32::try_from(needle.len()) else {
        return;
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
                finder,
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
                    finder,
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal Stride8Prefix+Radix compressed-domain contains filter"
)]
fn filter_contains_stride8_radix(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    needle: &[u8],
    finder: &PreparedSubstring<'_, false>,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let Ok(min_len) = u32::try_from(needle.len()) else {
        return;
    };
    if let ParsedRadixMeta::Nibble16 { alphabet } = ctx.meta
        && alphabet.covers(needle)
    {
        filter_contains_stride8_nibble16(
            page,
            ctx,
            lens,
            prefix_view,
            alphabet,
            needle,
            finder,
            min_len,
            selection_mask,
            out,
        );
        return;
    }
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
    let mut row_buf = Vec::new();
    for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
        let mut active = active_word(page, selection_mask, g);
        if active == 0 {
            continue;
        }
        let glen = lens.unpack_group(g, &mut rlen_buf);
        prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
        for i in 0..glen {
            res_lens[i] = rlen_buf[i] - plen_buf[i];
        }
        compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        let base = g * PACKED_GROUP_SIZE;
        let mut bits = 0u64;
        let mut pfx_cursor = PrefixCursor::new();
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if rlen_buf[lane] < min_len {
                continue;
            }
            decode_radix_row_into_buf(
                ctx,
                prefix_view,
                &mut pfx_cursor,
                false,
                base + lane,
                rlen_buf[lane] as usize,
                plen_buf[lane] as usize,
                spans[lane],
                &mut row_buf,
            );
            if finder.contains(&row_buf) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Stride8Prefix+Nibble16 SIMD contains kernel"
)]
fn filter_contains_stride8_nibble16(
    page: FrsePage<'_>,
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    alphabet: &crate::codecs::radix::Alphabet16,
    needle: &[u8],
    finder: &PreparedSubstring<'_, false>,
    min_len: u32,
    selection_mask: Option<&[u64]>,
    out: &mut [u64],
) {
    let needle_len = needle.len();
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
    let mut row_buf = Vec::new();
    dispatch!(Level::new(), simd => {
        let needle_simd = NibbleNeedleSimd::prepare(simd, needle, alphabet, true);
        for (g, out_word) in out.iter_mut().enumerate().take(lens.group_count()) {
            let mut active = active_word(page, selection_mask, g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            for i in 0..glen {
                res_lens[i] = rlen_buf[i] - plen_buf[i];
            }
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            let base = g * PACKED_GROUP_SIZE;
            let mut bits = 0u64;
            let mut pfx_cursor = PrefixCursor::new();
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if rlen_buf[lane] < min_len {
                    continue;
                }
                let row_id = base + lane;
                let plen = plen_buf[lane] as usize;
                let res_len = res_lens[lane] as usize;
                let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, None);
                let (pstart, pend) = spans[lane];
                let hit = if plen >= needle_len && finder.contains(pfx) {
                    true
                } else if pstart < pend {
                    let packed = &ctx.radix_view.payload[pstart..pend];
                    (res_len >= needle_len
                        && nibble16_compressed_contains_simd(
                            simd, packed, res_len, needle, alphabet, &needle_simd,
                        ))
                        || stride8_nibble16_boundary_contains(
                            pfx, packed, res_len, alphabet, needle_len, finder, &mut row_buf,
                        )
                } else {
                    decode_radix_row_into_buf(
                        ctx,
                        prefix_view,
                        &mut pfx_cursor,
                        false,
                        row_id,
                        rlen_buf[lane] as usize,
                        plen,
                        (pstart, pend),
                        &mut row_buf,
                    );
                    finder.contains(&row_buf)
                };
                if hit {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal prefix-residual boundary straddle check"
)]
#[inline]
fn stride8_nibble16_boundary_contains(
    pfx: &[u8],
    packed: &[u8],
    res_len: usize,
    alphabet: &crate::codecs::radix::Alphabet16,
    needle_len: usize,
    finder: &PreparedSubstring<'_, false>,
    row_buf: &mut Vec<u8>,
) -> bool {
    if pfx.is_empty() || res_len == 0 || needle_len <= 1 {
        return false;
    }
    let tail = needle_len - 1;
    let pfx_start = pfx.len().saturating_sub(tail);
    let res_take = res_len.min(tail);
    row_buf.clear();
    row_buf.extend_from_slice(&pfx[pfx_start..]);
    for i in 0..res_take {
        row_buf.push(alphabet.byte_at_index(packed, i));
    }
    finder.contains(row_buf)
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
