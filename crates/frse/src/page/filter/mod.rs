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

mod contains;
mod delta16;
mod eq_in;
mod fallback;
mod like;
mod needle_set;
mod prefix_suffix;
mod radix;
mod range;
mod scan;

use std::ops::{Bound, Range};

use scan::{FilterScope, PageScan};

use super::repr::FrsePage;
use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_BITS, BITMAP_WORD_MASK, word_tail_mask};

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
        run: impl FnOnce(PageScan<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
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
        let range_words = range_len.div_ceil(BITMAP_WORD_BITS);
        if let Some(mask) = self.selection_mask
            && mask.len() < range_words
        {
            return Err(FrseError::buffer_too_small(range_words as u64));
        }
        if range_len == 0 {
            output_bitmap.clear();
            return Ok(());
        }
        let scan = PageScan {
            page: self.page,
            scope: FilterScope {
                selection_mask: self.selection_mask,
                start,
                end,
            },
            ignore_ascii_case: self.ignore_ascii_case,
        };
        run(scan, output_bitmap)?;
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
        self.run_filter(output_bitmap, |scan, out| scan.eq(needle, out))
    }

    /// Vectorized `!= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| {
            scan.eq(needle, out)?;
            scan.invert_within_active(out);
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
        self.run_filter(output_bitmap, |scan, out| scan.between(lower, upper, out))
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
        self.run_filter(output_bitmap, |scan, out| scan.in_values(needles, out))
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
        self.run_filter(output_bitmap, |scan, out| scan.starts_with(prefix, out))
    }

    /// Vectorized `LIKE '%suffix'` suffix filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.ends_with(suffix, out))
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
        self.run_filter(output_bitmap, |scan, out| scan.contains(needle, out))
    }

    /// Vectorized SQL `LIKE` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn like(&self, pattern: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.like(pattern, out))
    }

    /// Vectorized `IS NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn is_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| {
            let row_count = scan.page.row_count() as usize;
            out.clear();
            out.resize(scan.scope.out_words(), 0);
            let validity = scan.page.page_validity();
            for (word_idx, dst) in scan.scope.group_range().zip(out.iter_mut()) {
                let sel = scan.scope.selected_word(word_idx);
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
        self.run_filter(output_bitmap, |scan, out| scan.all_active_valid(out))
    }
}

fn shift_window_bitmap_in_place(bitmap: &mut Vec<u64>, bit_shift: usize, range_len: usize) {
    let out_words = range_len.div_ceil(BITMAP_WORD_BITS);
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
