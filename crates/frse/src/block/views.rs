//! Focused borrowed views over a [`FrseBlock`]:
//! - [`BlockDecoder`] (`block.decode()`): bulk, range, late-materialization `indices`, and `O(1)`
//!   single-row decoding without caller-managed SIMD padding.
//! - [`BlockFilter`] (`block.filter()`): compressed-domain 64-bit bitmap filters (including ASCII
//!   case-insensitive `ILIKE` / equality) with optional selection-mask pushdown and SQL three-valued
//!   `NULL` semantics.
//! - [`RowQueries`] (`block.rows()`): `O(1)` / early-exit single-row predicates, row comparisons,
//!   and scalar/batch hashing.

use std::cmp::Ordering;
use std::ops::{Bound, Range};

use super::FrseBlock;
use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, word_tail_mask};
use crate::util::scratch::with_query_scratch;

/// Decoding view returned by [`FrseBlock::decode`].
///
/// Supports full-block ([`Self::all`], [`Self::all_into`]), contiguous range ([`Self::range`],
/// [`Self::append_range`]), late-materialization gather ([`Self::indices`], [`Self::mask`]), and
/// strict `O(1)` single-row decoding ([`Self::row`], [`Self::row_into`]) without caller-managed
/// SIMD padding.
#[derive(Debug, Clone, Copy)]
pub struct BlockDecoder<'a> {
    block: &'a FrseBlock,
}

impl<'a> BlockDecoder<'a> {
    #[inline]
    pub(super) const fn new(block: &'a FrseBlock) -> Self {
        Self { block }
    }

    /// Decode the entire block sequentially into reusable `output` and `row_offsets`.
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`FrseBlock::validity_bitmap`] or [`FrseBlock::is_valid`] to distinguish `NULL`
    /// from `""`.
    pub fn all(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        self.block.decode_all_impl(output, row_offsets);
    }

    /// Decode the entire block sequentially into caller-sized slices.
    ///
    /// Requires `output.len() >= block.total_raw_bytes()` and
    /// `row_offsets.len() >= block.row_count() + 1`. Returns `Ok(n)` with the number of bytes
    /// written (`block.total_raw_bytes()`); bytes past `output[..n]` are preserved untouched.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `output` or
    /// `row_offsets` is smaller than required, or [`FrseError::LimitExceeded`] on length
    /// arithmetic overflow.
    pub fn all_into(&self, output: &mut [u8], row_offsets: &mut [u32]) -> Result<u32, FrseError> {
        self.block.decode_all_into_impl(output, row_offsets)
    }

    /// Decode a contiguous slice `range` of rows into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted
    /// or exceeds `block.row_count()`.
    pub fn range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        output.clear();
        self.append_range(range, output, row_offsets)
    }

    /// Decode a contiguous slice `range` of rows, appending the decoded bytes onto `output` while
    /// preserving any existing prefix `output[..base]` (`base = output.len()`).
    ///
    /// Clears `row_offsets` and writes `range.len() + 1` relative offsets (`0..=appended_bytes`),
    /// so row `i` in `range` lies at
    /// `&output[base + row_offsets[i] as usize..base + row_offsets[i + 1] as usize]`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted
    /// or exceeds `block.row_count()`, or [`FrseError::LimitExceeded`] if `output.len()` plus the
    /// decoded byte length overflows `usize`.
    pub fn append_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.block
            .decode_append_range_impl(range, output, row_offsets)
    }

    /// Gather-decode arbitrary `row_ids` (late materialization) into reusable flat `output` and
    /// `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is
    /// `>= block.row_count()`, or [`FrseError::OffsetOverflow`] if the gathered bytes exceed
    /// `u32::MAX`.
    pub fn indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.block.decode_indices_impl(row_ids, output, row_offsets)
    }

    /// Gather-decode all rows selected by a 64-bit LSB-first `selection_mask` (such as one
    /// produced by [`BlockFilter`]) into reusable flat `output` and `row_offsets`.
    ///
    /// Bits past `block.row_count()` and trailing words past `ceil(row_count / 64)` are ignored.
    /// When every row in the block is selected, dispatches directly to full-block SIMD decoding.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `selection_mask` has
    /// fewer than `ceil(row_count / 64)` words.
    pub fn mask(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.mask_range(
            0..self.block.row_count(),
            selection_mask,
            output,
            row_offsets,
        )
    }

    /// Gather-decode all rows within `range` selected by a range-relative 64-bit LSB-first
    /// `selection_mask` into reusable flat `output` and `row_offsets`.
    ///
    /// Bit `i` of `selection_mask` selects row `range.start + i`. Bits past `range.len()` and
    /// trailing words past `ceil(range.len() / 64)` are ignored. When every row in `range` is
    /// selected, dispatches directly to contiguous range / full-block SIMD decoding.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `block.row_count()`, or [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than
    /// `ceil(range.len() / 64)` words.
    pub fn mask_range(
        &self,
        range: Range<u32>,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.block
            .decode_mask_range_impl(range, selection_mask, output, row_offsets)
    }

    /// Copy the LSB-first validity bitmap for contiguous `range` into `output`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted
    /// or exceeds `block.row_count()`.
    pub fn validity_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
        self.block.copy_validity_range_impl(range, output)
    }

    /// Gather the LSB-first validity bitmap for `row_ids` into `output`.
    ///
    /// Returns `Ok(true)` if any gathered row is `NULL`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is
    /// `>= block.row_count()`.
    pub fn validity_indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
        self.block.copy_validity_indices_impl(row_ids, output)
    }

    /// Gather the LSB-first validity bitmap for rows selected by a 64-bit `selection_mask` into
    /// `output`.
    ///
    /// Returns `Ok(true)` if any selected row is `NULL` (writing `ceil(selected_rows / 8)`
    /// canonical bytes to `output`), or `Ok(false)` and clears `output` if all selected rows are
    /// valid.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `selection_mask` has
    /// fewer than `ceil(row_count / 64)` words.
    pub fn validity_mask(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
        self.block.copy_validity_mask_impl(selection_mask, output)
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `Ok(true)` if `row_id` is non-null (writing its bytes into `output`), or
    /// `Ok(false)` if `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn row(&self, row_id: u32, output: &mut Vec<u8>) -> Result<bool, FrseError> {
        self.block.decode_row_impl(row_id, output)
    }

    /// Strict `O(|row_i|)` exact-slice random-access decode directly into `output` without
    /// caller-managed SIMD padding.
    ///
    /// Returns `Ok(None)` if `row_id` is `NULL`, or `Ok(Some(len))` with the exact decoded byte
    /// length; bytes past `output[..len]` are never written.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`, or
    /// [`FrseError::BufferTooSmall`] if `output.len() < block.rows().byte_len(row_id)`.
    #[inline]
    pub fn row_into(&self, row_id: u32, output: &mut [u8]) -> Result<Option<u32>, FrseError> {
        self.block.decode_row_exact_impl(row_id, output)
    }
}

/// Vectorized compressed-domain bitmap filter view returned by [`FrseBlock::filter`] (query API).
///
/// Every filter writes one bit per row into `output_bitmap` (LSB-first `u64` words) and obeys
/// SQL three-valued `NULL` semantics (`NULL` never matches value predicates). Chain
/// [`Self::with_selection_mask`] to push down an upstream filter bitmap, or use the
/// `*_ignore_ascii_case` methods for ASCII case-insensitive (`ILIKE`) predicates.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let block = FrseCodec::default().encode(&[b"alpha".as_slice(), b"BETA", b"gamma"])?;
/// let mut mask = Vec::new();
/// block.filter().ge(b"alpha", &mut mask)?;
///
/// let mut hits = Vec::new();
/// block.filter().eq_ignore_ascii_case(b"beta", &mut hits)?;
/// assert_eq!(hits, [0b010]);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BlockFilter<'a> {
    block: &'a FrseBlock,
    selection_mask: Option<&'a [u64]>,
    row_range: Option<(u32, u32)>,
}

impl<'a> BlockFilter<'a> {
    #[inline]
    pub(super) const fn new(block: &'a FrseBlock) -> Self {
        Self {
            block,
            selection_mask: None,
            row_range: None,
        }
    }

    /// Restrict evaluation to rows whose bit is set in `selection_mask`.
    ///
    /// When combined with [`Self::with_row_range`], `selection_mask` is range-relative (bit `i`
    /// selects row `range.start + i` and must cover at least `ceil(range.len() / 64)` words).
    #[inline]
    #[must_use]
    pub const fn with_selection_mask(mut self, selection_mask: &'a [u64]) -> Self {
        self.selection_mask = Some(selection_mask);
        self
    }

    /// Restrict evaluation to rows in `range`.
    ///
    /// Both `selection_mask` (if provided via [`Self::with_selection_mask`]) and `output_bitmap`
    /// become range-relative (`ceil(range.len() / 64)` words, bit `i` corresponding to row
    /// `range.start + i`, trailing bits past `range.len()` cleared to `0`).
    #[inline]
    #[must_use]
    pub const fn with_row_range(mut self, range: Range<u32>) -> Self {
        self.row_range = Some((range.start, range.end));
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
        let row_count = self.block.row_count();
        FrseError::check_range(&(start..end), row_count)?;
        if start == 0 && end == row_count {
            return run(self.selection_mask, output_bitmap);
        }
        let start_usize = start as usize;
        let range_len = (end - start) as usize;
        let range_words = range_len.div_ceil(BITMAP_WORD_BITS);
        if let Some(mask) = self.selection_mask
            && mask.len() < range_words
        {
            return Err(FrseError::BufferTooSmall {
                required: range_words as u64,
            });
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

    /// Vectorized `= needle` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn eq(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_eq_impl(needle, mask, out)
        })
    }

    /// Vectorized `!= needle` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_ne_impl(needle, mask, out)
        })
    }

    /// Vectorized `IN (needles...)` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn in_values(
        &self,
        needles: &[&[u8]],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_in_impl(needles, mask, out)
        })
    }

    /// Vectorized `< bound` filter (unsigned byte / UTF-8 code-point order).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn lt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_lt_impl(bound, mask, out)
        })
    }

    /// Vectorized `<= bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn le(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_le_impl(bound, mask, out)
        })
    }

    /// Vectorized `> bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn gt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_gt_impl(bound, mask, out)
        })
    }

    /// Vectorized `>= bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn ge(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_ge_impl(bound, mask, out)
        })
    }

    /// Vectorized range filter (`lower..upper` with inclusive, exclusive, or unbounded endpoints).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn between(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_between_impl(lower, upper, mask, out)
        })
    }

    /// Vectorized `LIKE 'prefix%'` prefix filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn starts_with(
        &self,
        prefix: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_starts_with_impl(prefix, mask, out)
        })
    }

    /// Vectorized `LIKE '%suffix'` suffix filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_ends_with_impl(suffix, mask, out)
        })
    }

    /// Vectorized `LIKE '%needle%'` substring filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn contains(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_contains_impl(needle, mask, out)
        })
    }

    /// Vectorized SQL `LIKE` filter (`%` matches 0+ characters/bytes, `_` matches 1 UTF-8
    /// character or 1 invalid byte, `\` escapes the next byte).
    ///
    /// Dispatches simple patterns directly to compressed-domain filters, evaluates
    /// `WholeDictionary` blocks once per unique dictionary entry, and chains compressed-domain
    /// literal pre-filters before in-place candidate verification on framed blocks.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn like(&self, pattern: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_like_impl(pattern, mask, out)
        })
    }

    /// Vectorized ASCII case-insensitive SQL `ILIKE` filter (`%`, `_`, `\` escape).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn like_ignore_ascii_case(
        &self,
        pattern: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block
                .filter_like_ignore_ascii_case_impl(pattern, mask, out)
        })
    }

    /// Vectorized `IS NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn is_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_is_null_impl(mask, out)
        })
    }

    /// Vectorized `IS NOT NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn is_not_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_is_not_null_impl(mask, out)
        })
    }

    /// Vectorized arbitrary byte-slice predicate (`WholeDictionary` evaluates once per unique
    /// anchor and broadcasts hits across mini-blocks).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn predicate<F>(&self, pred: F, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError>
    where
        F: FnMut(&[u8]) -> bool,
    {
        self.run_filter(output_bitmap, |mask, out| {
            self.block.filter_predicate_impl(mask, out, pred)
        })
    }

    /// Vectorized ASCII case-insensitive `= needle` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn eq_ignore_ascii_case(
        &self,
        needle: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block
                .filter_eq_ignore_ascii_case_impl(needle, mask, out)
        })
    }

    /// Vectorized ASCII case-insensitive `ILIKE 'prefix%'` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn starts_with_ignore_ascii_case(
        &self,
        prefix: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block
                .filter_starts_with_ignore_ascii_case_impl(prefix, mask, out)
        })
    }

    /// Vectorized ASCII case-insensitive `ILIKE '%suffix'` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn ends_with_ignore_ascii_case(
        &self,
        suffix: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block
                .filter_ends_with_ignore_ascii_case_impl(suffix, mask, out)
        })
    }

    /// Vectorized ASCII case-insensitive `ILIKE '%needle%'` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if the configured row range is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn contains_ignore_ascii_case(
        &self,
        needle: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |mask, out| {
            self.block
                .filter_contains_ignore_ascii_case_impl(needle, mask, out)
        })
    }
}

/// Build a block-aligned 64-bit selection mask that enables only rows in `start..start + range_len`
/// (intersected with range-relative `selection_mask` when present).
fn build_range_selection_mask(
    block_mask: &mut Vec<u64>,
    row_count: usize,
    start: usize,
    range_len: usize,
    selection_mask: Option<&[u64]>,
) {
    let block_words = row_count.div_ceil(BITMAP_WORD_BITS);
    block_mask.clear();
    block_mask.resize(block_words, 0);
    let range_words = range_len.div_ceil(BITMAP_WORD_BITS);
    let base_word = start >> BITMAP_WORD_SHIFT;
    let bit_shift = start & BITMAP_WORD_MASK;
    for i in 0..range_words {
        let count = (range_len - i * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        let tail = word_tail_mask(count);
        let word = selection_mask.map_or(tail, |mask_words| mask_words[i] & tail);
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

/// Shift a block-aligned filter output `bitmap` in-place down to range-relative coordinates
/// `0..range_len` and clear trailing bits past `range_len`.
fn extract_range_bitmap_in_place(bitmap: &mut Vec<u64>, start: usize, range_len: usize) {
    let out_words = range_len.div_ceil(BITMAP_WORD_BITS);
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

/// Scalar row-predicate and custom batch-hashing view returned by [`FrseBlock::rows`] (query API).
///
/// Uses `O(1)` length/dictionary checks and compressed-domain token early exits where applicable.
/// Every method taking a row id returns [`FrseError::IdOutOfBounds`] if
/// `row_id >= block.row_count()`.
#[derive(Debug, Clone, Copy)]
pub struct RowQueries<'a> {
    block: &'a FrseBlock,
}

impl<'a> RowQueries<'a> {
    #[inline]
    pub(super) const fn new(block: &'a FrseBlock) -> Self {
        Self { block }
    }

    /// Exact uncompressed byte length of `row_id` in `O(1)` (`0` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn byte_len(&self, row_id: u32) -> Result<u32, FrseError> {
        self.block.byte_len_impl(row_id)
    }

    /// Write the uncompressed byte length of every row in the block into `output`
    /// (`0` for `NULL` rows; `output.len() >= block.row_count()`).
    ///
    /// Elements past `output[..block.row_count()]` are preserved untouched.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `output.len() < block.row_count()`.
    #[inline]
    pub fn byte_lengths(&self, output: &mut [u32]) -> Result<(), FrseError> {
        self.block
            .byte_lengths_range_impl(0..self.block.row_count(), output)
    }

    /// Write the uncompressed byte length of each row in `range` into `output`
    /// (`0` for `NULL` rows; `output.len() >= range.len()`).
    ///
    /// Elements past `output[..range.len()]` are preserved untouched.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is reversed or ends past
    /// `block.row_count()`, or [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    #[inline]
    pub fn byte_lengths_range(
        &self,
        range: Range<u32>,
        output: &mut [u32],
    ) -> Result<(), FrseError> {
        self.block.byte_lengths_range_impl(range, output)
    }

    /// SQL equality `row[row_id] = needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn eq(&self, row_id: u32, needle: &[u8]) -> Result<bool, FrseError> {
        self.block.eq_impl(row_id, needle)
    }

    /// SQL inequality `row[row_id] != needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn ne(&self, row_id: u32, needle: &[u8]) -> Result<bool, FrseError> {
        self.block.ne_impl(row_id, needle)
    }

    /// SQL equality between two rows in this block (`false` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if either id is `>= block.row_count()`.
    #[inline]
    pub fn row_eq(&self, left_row_id: u32, right_row_id: u32) -> Result<bool, FrseError> {
        self.block.row_eq_impl(left_row_id, right_row_id)
    }

    /// `row[row_id].starts_with(prefix)` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn starts_with(&self, row_id: u32, prefix: &[u8]) -> Result<bool, FrseError> {
        self.block.starts_with_impl(row_id, prefix)
    }

    /// `row[row_id].ends_with(suffix)` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn ends_with(&self, row_id: u32, suffix: &[u8]) -> Result<bool, FrseError> {
        self.block.ends_with_impl(row_id, suffix)
    }

    /// `row[row_id]` contains `needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn contains(&self, row_id: u32, needle: &[u8]) -> Result<bool, FrseError> {
        self.block.contains_impl(row_id, needle)
    }

    /// Lexicographic comparison against `bound` (`Ok(None)` if `row_id` is `NULL`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn compare_bound(&self, row_id: u32, bound: &[u8]) -> Result<Option<Ordering>, FrseError> {
        self.block.compare_bound_impl(row_id, bound)
    }

    /// SQL `row[row_id] < bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn lt(&self, row_id: u32, bound: &[u8]) -> Result<bool, FrseError> {
        self.block.lt_impl(row_id, bound)
    }

    /// SQL `row[row_id] <= bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn le(&self, row_id: u32, bound: &[u8]) -> Result<bool, FrseError> {
        self.block.le_impl(row_id, bound)
    }

    /// SQL `row[row_id] > bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn gt(&self, row_id: u32, bound: &[u8]) -> Result<bool, FrseError> {
        self.block.gt_impl(row_id, bound)
    }

    /// SQL `row[row_id] >= bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn ge(&self, row_id: u32, bound: &[u8]) -> Result<bool, FrseError> {
        self.block.ge_impl(row_id, bound)
    }

    /// Compare two rows lexicographically (`Ok(None)` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if either id is `>= block.row_count()`.
    #[inline]
    pub fn compare(
        &self,
        left_row_id: u32,
        right_row_id: u32,
    ) -> Result<Option<Ordering>, FrseError> {
        self.block.compare_rows_impl(left_row_id, right_row_id)
    }

    /// Compute 64-bit hashes for every row using a custom `hasher` (`0` for `NULL` rows).
    #[inline]
    pub fn hash_all_with<F>(&self, output: &mut Vec<u64>, hasher: F)
    where
        F: FnMut(&[u8]) -> u64,
    {
        self.block.hash_all_with_impl(output, hasher);
    }
}

#[cfg(test)]
mod tests {
    use std::ops::{Bound, Range};

    use crate::{AnchorMode, DecodeOptions, EncodeInput, FrseBlock, FrseCodec, FrseError};

    fn encode_nullable(rows: &[Option<Vec<u8>>]) -> FrseBlock {
        let mut validity = vec![0u8; rows.len().div_ceil(8)];
        let slices: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| match row {
                Some(bytes) => {
                    validity[i / 8] |= 1u8 << (i % 8);
                    bytes.as_slice()
                }
                None => b"",
            })
            .collect();
        let input = if rows.iter().any(Option::is_none) {
            EncodeInput::slices(&slices).with_validity(&validity)
        } else {
            EncodeInput::slices(&slices)
        };
        FrseCodec::default().encode_with(input).expect("encode")
    }

    fn whole_dict_fixture(n: usize) -> (Vec<Option<Vec<u8>>>, FrseBlock) {
        let dict: Vec<Vec<u8>> = (0..80usize)
            .map(|d| {
                format!(
                    "svc://Realm-{}/node-{d:03}/Token-{:02}-{}",
                    d % 5,
                    d % 11,
                    "x".repeat(d % 4)
                )
                .into_bytes()
            })
            .collect();
        let rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                if i % 17 == 0 {
                    None
                } else if i < 64 {
                    Some(dict[3].clone())
                } else if i < 128 {
                    let idx = match i - 64 {
                        2 => 79,
                        31 => 0,
                        61 => 42,
                        _ => 10,
                    };
                    Some(dict[idx].clone())
                } else {
                    Some(dict[(i * 13 + 7) % dict.len()].clone())
                }
            })
            .collect();
        let block = encode_nullable(&rows);
        assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
        (rows, block)
    }

    fn framed_fixture(n: usize) -> (Vec<Option<Vec<u8>>>, FrseBlock) {
        let rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                if i % 19 == 0 {
                    None
                } else if i % 29 == 0 {
                    Some(Vec::new())
                } else {
                    Some(
                        format!(
                            "https://service-{:02}.Example.Com/v1/Item-{i:04}/Suffix-{:02}",
                            i / 8,
                            i % 13
                        )
                        .into_bytes(),
                    )
                }
            })
            .collect();
        let block = encode_nullable(&rows);
        assert_ne!(block.anchor_mode(), AnchorMode::WholeDictionary);
        (rows, block)
    }

    fn make_range_masks(range_len: usize) -> Vec<Vec<u64>> {
        let words = range_len.div_ceil(64);
        let mut all_ones_dirty = vec![u64::MAX; words];
        if !all_ones_dirty.is_empty() {
            all_ones_dirty.push(u64::MAX);
        }
        let mut sparse = vec![0u64; words];
        for i in (0..range_len).step_by(23) {
            sparse[i / 64] |= 1u64 << (i % 64);
        }
        let mut alternating = vec![0u64; words];
        for i in 0..range_len {
            if i % 3 != 0 {
                alternating[i / 64] |= 1u64 << (i % 64);
            }
        }
        // Dirty trailing bits past `range_len` must be ignored.
        if !range_len.is_multiple_of(64) && !alternating.is_empty() {
            let last = alternating.len() - 1;
            alternating[last] |= !((1u64 << (range_len % 64)) - 1);
        }
        vec![vec![0u64; words], all_ones_dirty, sparse, alternating]
    }

    fn verify_mask_range_block(block: &FrseBlock, rows: &[Option<Vec<u8>>]) {
        let n = u32::try_from(rows.len()).expect("u32");
        let ranges: [Range<u32>; 7] = [0..n, 5..5, 0..0, 17..145, 1..65, 63..130, 17..30];
        let (mut out, mut offsets) = (Vec::new(), Vec::new());
        for range in ranges {
            let len = (range.end - range.start) as usize;
            for mask in make_range_masks(len) {
                block
                    .decode()
                    .mask_range(range.clone(), &mask, &mut out, &mut offsets)
                    .expect("mask_range");
                let mut exp_bytes = Vec::new();
                let mut exp_offsets = vec![0u32];
                for rel in 0..len {
                    if ((mask[rel / 64] >> (rel % 64)) & 1) != 0 {
                        if let Some(bytes) = &rows[range.start as usize + rel] {
                            exp_bytes.extend_from_slice(bytes);
                        }
                        exp_offsets.push(u32::try_from(exp_bytes.len()).expect("u32"));
                    }
                }
                assert_eq!(out, exp_bytes, "bytes mismatch for range {range:?}");
                assert_eq!(offsets, exp_offsets, "offsets mismatch for range {range:?}");
            }
        }

        // Error cases
        assert!(matches!(
            block.decode().mask_range(
                Range { start: 10, end: 5 },
                &[u64::MAX],
                &mut out,
                &mut offsets
            ),
            Err(FrseError::RangeOutOfBounds { start: 10, end: 5 })
        ));
        assert!(matches!(
            block
                .decode()
                .mask_range(0..n + 1, &[u64::MAX; 8], &mut out, &mut offsets),
            Err(FrseError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            block
                .decode()
                .mask_range(17..145, &[u64::MAX], &mut out, &mut offsets),
            Err(FrseError::BufferTooSmall { required: 2 })
        ));
    }

    #[test]
    fn mask_range_whole_dictionary_cold_warm_and_framed() {
        let (wd_rows, wd_warm) = whole_dict_fixture(260);
        let wd_wire = wd_warm.to_bytes();
        let wd_cold =
            FrseBlock::from_bytes_trusted(&wd_wire, &DecodeOptions::default()).expect("cold");
        verify_mask_range_block(&wd_cold, &wd_rows);
        verify_mask_range_block(&wd_warm, &wd_rows);

        let (fr_rows, fr_block) = framed_fixture(260);
        verify_mask_range_block(&fr_block, &fr_rows);

        // Framed all-empty-rows block
        let empty_rows: Vec<Option<Vec<u8>>> =
            (0..150).map(|i| (i % 3 != 0).then(Vec::new)).collect();
        let empty_block = encode_nullable(&empty_rows);
        verify_mask_range_block(&empty_block, &empty_rows);
    }

    fn slice_bitmap(full: &[u64], range: &Range<u32>) -> Vec<u64> {
        let len = (range.end - range.start) as usize;
        let mut out = vec![0u64; len.div_ceil(64)];
        for rel in 0..len {
            let row = range.start as usize + rel;
            if ((full[row / 64] >> (row % 64)) & 1) != 0 {
                out[rel / 64] |= 1u64 << (rel % 64);
            }
        }
        out
    }

    struct FilterTestProbe<'a> {
        needle: &'a [u8],
        lower: &'a [u8],
        upper: &'a [u8],
        prefix: &'a [u8],
        suffix: &'a [u8],
        sub: &'a [u8],
        like_pat: &'a [u8],
    }

    fn run_all_filter_ops(
        f: super::BlockFilter<'_>,
        op: usize,
        p: &FilterTestProbe<'_>,
        out: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        match op {
            0 => f.eq(p.needle, out),
            1 => f.ne(p.needle, out),
            2 => f.in_values(&[p.needle, p.lower, b"missing"], out),
            3 => f.lt(p.upper, out),
            4 => f.le(p.upper, out),
            5 => f.gt(p.lower, out),
            6 => f.ge(p.lower, out),
            7 => f.between(Bound::Included(p.lower), Bound::Excluded(p.upper), out),
            8 => f.starts_with(p.prefix, out),
            9 => f.ends_with(p.suffix, out),
            10 => f.contains(p.sub, out),
            11 => f.like(p.like_pat, out),
            12 => f.like_ignore_ascii_case(p.like_pat, out),
            13 => f.is_null(out),
            14 => f.is_not_null(out),
            15 => f.predicate(|r| r.len() >= p.prefix.len() && r.ends_with(p.suffix), out),
            16 => f.eq_ignore_ascii_case(p.needle, out),
            17 => f.starts_with_ignore_ascii_case(p.prefix, out),
            18 => f.ends_with_ignore_ascii_case(p.suffix, out),
            _ => f.contains_ignore_ascii_case(p.sub, out),
        }
    }

    fn verify_filter_row_range_errors(block: &FrseBlock, needle: &[u8]) {
        let n = block.row_count();
        let sentinel = vec![0xDEAD_BEEFu64];
        let mut range_out = sentinel.clone();
        assert!(matches!(
            block
                .filter()
                .with_row_range(Range { start: 10, end: 5 })
                .eq(needle, &mut range_out),
            Err(FrseError::RangeOutOfBounds { start: 10, end: 5 })
        ));
        assert_eq!(range_out, sentinel);
        assert!(matches!(
            block
                .filter()
                .with_row_range(0..n + 1)
                .eq(needle, &mut range_out),
            Err(FrseError::RangeOutOfBounds { .. })
        ));
        assert_eq!(range_out, sentinel);
        assert!(matches!(
            block
                .filter()
                .with_row_range(17..145)
                .with_selection_mask(&[u64::MAX])
                .eq(needle, &mut range_out),
            Err(FrseError::BufferTooSmall { required: 2 })
        ));
        assert_eq!(range_out, sentinel);
    }

    fn verify_filter_row_range(block: &FrseBlock, probe: &FilterTestProbe<'_>) {
        let n = block.row_count();
        let ranges: [Range<u32>; 7] = [0..n, 5..5, 0..0, 17..145, 64..192, 1..65, 17..30];
        let (mut full_out, mut range_out) = (Vec::new(), Vec::new());

        for op in 0..20 {
            run_all_filter_ops(block.filter(), op, probe, &mut full_out).expect("full filter");

            for range in &ranges {
                let len = (range.end - range.start) as usize;
                let expected_unmasked = slice_bitmap(&full_out, range);

                run_all_filter_ops(
                    block.filter().with_row_range(range.clone()),
                    op,
                    probe,
                    &mut range_out,
                )
                .expect("range filter");
                assert_eq!(range_out, expected_unmasked, "op={op} range={range:?}");

                for mask in make_range_masks(len) {
                    run_all_filter_ops(
                        block
                            .filter()
                            .with_row_range(range.clone())
                            .with_selection_mask(&mask),
                        op,
                        probe,
                        &mut range_out,
                    )
                    .expect("masked range filter");
                    let expected_masked: Vec<u64> = expected_unmasked
                        .iter()
                        .zip(&mask)
                        .map(|(&u, &m)| u & m)
                        .collect();
                    assert_eq!(range_out, expected_masked, "masked op={op} range={range:?}");
                }
            }
        }

        verify_filter_row_range_errors(block, probe.needle);
    }

    #[test]
    fn filter_with_row_range_whole_dictionary_and_framed() {
        let (_wd_rows, wd_block) = whole_dict_fixture(260);
        verify_filter_row_range(
            &wd_block,
            &FilterTestProbe {
                needle: b"svc://Realm-3/node-003/Token-03-xxx",
                lower: b"svc://Realm-1/",
                upper: b"svc://Realm-4/",
                prefix: b"svc://Realm-2/",
                suffix: b"Token-05-",
                sub: b"node-0",
                like_pat: b"svc://realm-%/node-0_%/token-%",
            },
        );

        let (_fr_rows, fr_block) = framed_fixture(260);
        verify_filter_row_range(
            &fr_block,
            &FilterTestProbe {
                needle: b"https://service-02.Example.Com/v1/Item-0016/Suffix-03",
                lower: b"https://service-05.",
                upper: b"https://service-20.",
                prefix: b"https://service-03.",
                suffix: b"Suffix-04",
                sub: b"Example.Com/v1/",
                like_pat: b"https://service-__/example.com/%/suffix-__",
            },
        );
    }
}
