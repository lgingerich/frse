//! Focused borrowed views over a [`FrseBlock`]:
//! - [`BlockDecoder`] (`block.decode()`): bulk, range, late-materialization `indices`, and `O(1)`
//!   single-row decoding without caller-managed SIMD padding.
//! - [`BlockFilter`] (`block.filter()`) and [`AsciiCiBlockFilter`]: compressed-domain 64-bit
//!   bitmap filters with optional selection-mask pushdown and SQL three-valued `NULL` semantics.
//! - [`RowQueries`] (`block.rows()`): `O(1)` / early-exit single-row predicates, row comparisons,
//!   and scalar/batch hashing.
//! - [`BlockPruner`] (`block.prune()`): lazy zone-map bounds and zero-false-negative block pruning.

use std::cmp::Ordering;
use std::ops::{Bound, Range};

use super::{CodecScratch, FrseBlock, InSet};
use crate::errors::{CodecError, RowError};

/// Decoding view returned by [`FrseBlock::decode`] (core & lower-level API).
///
/// Supports full-block ([`Self::all`], [`Self::all_into`]), contiguous range ([`Self::range`]),
/// late-materialization gather ([`Self::indices`], [`Self::mask`]), and strict `O(1)` single-row
/// decoding ([`Self::row`], [`Self::row_into`]) without caller-managed SIMD padding. Attach a
/// caller-owned [`CodecScratch`] with [`Self::with_scratch`] to avoid thread-local scratch.
#[derive(Debug)]
pub struct BlockDecoder<'a> {
    block: &'a FrseBlock,
    scratch: Option<&'a mut CodecScratch>,
}

impl<'a> BlockDecoder<'a> {
    #[inline]
    pub(super) const fn new(block: &'a FrseBlock) -> Self {
        Self {
            block,
            scratch: None,
        }
    }

    /// Reuse caller-owned `scratch` during decoding ([`Self::all`], [`Self::all_into`],
    /// [`Self::range`], [`Self::indices`], and [`Self::mask`]) instead of thread-local storage.
    #[inline]
    #[must_use]
    pub const fn with_scratch(mut self, scratch: &'a mut CodecScratch) -> Self {
        self.scratch = Some(scratch);
        self
    }

    /// Decode the entire block sequentially into reusable `output` and `row_offsets`.
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`FrseBlock::validity_bitmap`] or [`FrseBlock::is_valid`] to distinguish `NULL`
    /// from `""`.
    pub fn all(&mut self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let scratch = self.scratch.as_mut().map(|slot| &mut slot.prefix_decode);
        self.block.decode_all_impl(output, row_offsets, scratch);
    }

    /// Decode the entire block sequentially into caller-sized slices.
    ///
    /// Requires `output.len() >= block.total_raw_bytes()` and
    /// `row_offsets.len() >= block.row_count() + 1`. Returns `Ok(n)` with the number of bytes
    /// written (`block.total_raw_bytes()`); bytes past `output[..n]` are preserved untouched.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `output` or
    /// `row_offsets` is smaller than required, or [`CodecError::LimitExceeded`] on length
    /// arithmetic overflow.
    pub fn all_into(
        &mut self,
        output: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<u32, CodecError> {
        let scratch = self.scratch.as_mut().map(|slot| &mut slot.prefix_decode);
        self.block
            .decode_all_into_impl(output, row_offsets, scratch)
    }

    /// Decode a contiguous slice `range` of rows into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::RangeOutOfBounds`] if `range` is inverted
    /// or exceeds `block.row_count()`.
    pub fn range(
        &mut self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        self.block
            .decode_range_impl(range, output, row_offsets, self.scratch.as_deref_mut())
    }

    /// Gather-decode arbitrary `row_ids` (late materialization) into reusable flat `output` and
    /// `row_offsets`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::IdOutOfBounds`] if any id is
    /// `>= block.row_count()`, or [`CodecError::OffsetOverflow`] if the gathered bytes exceed
    /// `u32::MAX`.
    pub fn indices(
        &mut self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        self.block
            .decode_indices_impl(row_ids, output, row_offsets, self.scratch.as_deref_mut())
    }

    /// Gather-decode all rows selected by a 64-bit LSB-first `selection_mask` (such as one
    /// produced by [`BlockFilter`]) into reusable flat `output` and `row_offsets`.
    ///
    /// Bits past `block.row_count()` and trailing words past `ceil(row_count / 64)` are ignored.
    /// When every row in the block is selected, dispatches directly to full-block SIMD decoding.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `selection_mask` has
    /// fewer than `ceil(row_count / 64)` words.
    pub fn mask(
        &mut self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        self.block.decode_mask_impl(
            selection_mask,
            output,
            row_offsets,
            self.scratch.as_deref_mut(),
        )
    }

    /// Copy the LSB-first validity bitmap for contiguous `range` into `output`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::RangeOutOfBounds`] if `range` is inverted
    /// or exceeds `block.row_count()`.
    pub fn validity_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        self.block.copy_validity_range_impl(range, output)
    }

    /// Gather the LSB-first validity bitmap for `row_ids` into `output`.
    ///
    /// Returns `Ok(true)` if any gathered row is `NULL`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::IdOutOfBounds`] if any id is
    /// `>= block.row_count()`.
    pub fn validity_indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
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
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `selection_mask` has
    /// fewer than `ceil(row_count / 64)` words.
    pub fn validity_mask(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        self.block.copy_validity_mask_impl(selection_mask, output)
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `Ok(true)` if `row_id` is non-null (writing its bytes into `output`), or
    /// `Ok(false)` if `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn row(&self, row_id: u32, output: &mut Vec<u8>) -> Result<bool, RowError> {
        self.block.decode_row_impl(row_id, output)
    }

    /// Strict `O(|row_i|)` exact-slice random-access decode directly into `output` without
    /// caller-managed SIMD padding.
    ///
    /// Returns `Ok(None)` if `row_id` is `NULL`, or `Ok(Some(len))` with the exact decoded byte
    /// length; bytes past `output[..len]` are never written.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`, or
    /// [`RowError::BufferTooSmall`] if `output.len() < block.rows().byte_len(row_id)`.
    #[inline]
    pub fn row_into(&self, row_id: u32, output: &mut [u8]) -> Result<Option<u32>, RowError> {
        self.block.decode_row_exact_impl(row_id, output)
    }
}

/// Vectorized compressed-domain bitmap filter view returned by [`FrseBlock::filter`] (query API).
///
/// Every filter writes one bit per row into `output_bitmap` (LSB-first `u64` words) and obeys
/// SQL three-valued `NULL` semantics (`NULL` never matches value predicates). Chain
/// [`Self::with_selection_mask`] to push down an upstream filter bitmap, or
/// [`Self::ignore_ascii_case`] for ASCII case-insensitive (`ILIKE`) predicates.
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
/// block.filter().ignore_ascii_case().eq(b"beta", &mut hits)?;
/// assert_eq!(hits, [0b010]);
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BlockFilter<'a> {
    block: &'a FrseBlock,
    selection_mask: Option<&'a [u64]>,
}

impl<'a> BlockFilter<'a> {
    #[inline]
    pub(super) const fn new(block: &'a FrseBlock) -> Self {
        Self {
            block,
            selection_mask: None,
        }
    }

    /// Restrict evaluation to rows whose bit is set in `selection_mask`.
    #[inline]
    #[must_use]
    pub const fn with_selection_mask(mut self, selection_mask: &'a [u64]) -> Self {
        self.selection_mask = Some(selection_mask);
        self
    }

    /// Optionally restrict evaluation to rows whose bit is set in `selection_mask`.
    #[inline]
    #[must_use]
    pub const fn with_optional_selection_mask(mut self, selection_mask: Option<&'a [u64]>) -> Self {
        self.selection_mask = selection_mask;
        self
    }

    /// Switch to ASCII case-insensitive matching (`'A'..='Z'` folded to `'a'..='z'`).
    #[inline]
    #[must_use]
    pub const fn ignore_ascii_case(self) -> AsciiCiBlockFilter<'a> {
        AsciiCiBlockFilter {
            block: self.block,
            selection_mask: self.selection_mask,
        }
    }

    /// Vectorized `= needle` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn eq(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_eq_impl(needle, self.selection_mask, output_bitmap)
    }

    /// Vectorized `!= needle` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_ne_impl(needle, self.selection_mask, output_bitmap)
    }

    /// Vectorized `IN (needles...)` filter.
    ///
    /// For repeated evaluation across many blocks with the same needle list, prefer building an
    /// [`InSet`] once and calling [`Self::in_set`].
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn in_values(
        &self,
        needles: &[&[u8]],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.block
            .filter_in_impl(needles, self.selection_mask, output_bitmap)
    }

    /// Vectorized `IN (set)` filter using a pre-prepared [`InSet`].
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn in_set(&self, set: &InSet<'_>, output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_in_set_impl(set, self.selection_mask, output_bitmap)
    }

    /// Vectorized `< bound` filter (unsigned byte / UTF-8 code-point order).
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn lt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_lt_impl(bound, self.selection_mask, output_bitmap)
    }

    /// Vectorized `<= bound` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn le(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_le_impl(bound, self.selection_mask, output_bitmap)
    }

    /// Vectorized `> bound` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn gt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_gt_impl(bound, self.selection_mask, output_bitmap)
    }

    /// Vectorized `>= bound` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn ge(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_ge_impl(bound, self.selection_mask, output_bitmap)
    }

    /// Vectorized range filter (`lower..upper` with inclusive, exclusive, or unbounded endpoints).
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn between(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.block
            .filter_between_impl(lower, upper, self.selection_mask, output_bitmap)
    }

    /// Vectorized `LIKE 'prefix%'` prefix filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn starts_with(&self, prefix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_starts_with_impl(prefix, self.selection_mask, output_bitmap)
    }

    /// Vectorized `LIKE '%suffix'` suffix filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_ends_with_impl(suffix, self.selection_mask, output_bitmap)
    }

    /// Vectorized `LIKE '%needle%'` substring filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn contains(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_contains_impl(needle, self.selection_mask, output_bitmap)
    }

    /// Vectorized `IS NULL` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn is_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_is_null_impl(self.selection_mask, output_bitmap)
    }

    /// Vectorized `IS NOT NULL` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn is_not_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_is_not_null_impl(self.selection_mask, output_bitmap)
    }

    /// Vectorized arbitrary byte-slice predicate (`WholeDictionary` evaluates once per unique
    /// anchor and broadcasts hits across mini-blocks).
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn predicate<F>(&self, pred: F, output_bitmap: &mut Vec<u64>) -> Result<(), RowError>
    where
        F: FnMut(&[u8]) -> bool,
    {
        self.block
            .filter_predicate_impl(self.selection_mask, output_bitmap, pred)
    }
}

/// ASCII case-insensitive filter view returned by [`BlockFilter::ignore_ascii_case`].
#[derive(Debug, Clone, Copy)]
pub struct AsciiCiBlockFilter<'a> {
    block: &'a FrseBlock,
    selection_mask: Option<&'a [u64]>,
}

impl AsciiCiBlockFilter<'_> {
    /// Vectorized ASCII case-insensitive `= needle` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn eq(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block
            .filter_eq_ignore_ascii_case_impl(needle, self.selection_mask, output_bitmap)
    }

    /// Vectorized ASCII case-insensitive `ILIKE 'prefix%'` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn starts_with(&self, prefix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block.filter_starts_with_ignore_ascii_case_impl(
            prefix,
            self.selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized ASCII case-insensitive `ILIKE '%suffix'` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block.filter_ends_with_ignore_ascii_case_impl(
            suffix,
            self.selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized ASCII case-insensitive `ILIKE '%needle%'` filter.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `selection_mask` is shorter than
    /// `ceil(row_count / 64)` words.
    pub fn contains(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), RowError> {
        self.block.filter_contains_ignore_ascii_case_impl(
            needle,
            self.selection_mask,
            output_bitmap,
        )
    }
}

/// Scalar row-predicate and custom batch-hashing view returned by [`FrseBlock::rows`] (query API).
///
/// Uses `O(1)` length/dictionary checks and compressed-domain token early exits where applicable.
/// Every method taking a row id returns [`RowError::IdOutOfBounds`] if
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
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn byte_len(&self, row_id: u32) -> Result<u32, RowError> {
        self.block.byte_len_impl(row_id)
    }

    /// Write the uncompressed byte length of every row in the block into `output`
    /// (`0` for `NULL` rows; `output.len() >= block.row_count()`).
    ///
    /// Elements past `output[..block.row_count()]` are preserved untouched.
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `output.len() < block.row_count()`.
    #[inline]
    pub fn byte_lengths(&self, output: &mut [u32]) -> Result<(), RowError> {
        self.block
            .byte_lengths_range_impl(0..self.block.row_count(), output)
    }

    /// Write the uncompressed byte length of each row in `range` into `output`
    /// (`0` for `NULL` rows; `output.len() >= range.len()`).
    ///
    /// Elements past `output[..range.len()]` are preserved untouched.
    ///
    /// # Errors
    /// Returns [`RowError::RangeOutOfBounds`] if `range` is reversed or ends past
    /// `block.row_count()`, or [`RowError::BufferTooSmall`] if `output.len() < range.len()`.
    #[inline]
    pub fn byte_lengths_range(
        &self,
        range: Range<u32>,
        output: &mut [u32],
    ) -> Result<(), RowError> {
        self.block.byte_lengths_range_impl(range, output)
    }

    /// SQL equality `row[row_id] = needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn eq(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        self.block.eq_impl(row_id, needle)
    }

    /// SQL inequality `row[row_id] != needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn ne(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        self.block.ne_impl(row_id, needle)
    }

    /// SQL equality between two rows in this block (`false` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if either id is `>= block.row_count()`.
    #[inline]
    pub fn row_eq(&self, left_row_id: u32, right_row_id: u32) -> Result<bool, RowError> {
        self.block.row_eq_impl(left_row_id, right_row_id)
    }

    /// `row[row_id].starts_with(prefix)` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn starts_with(&self, row_id: u32, prefix: &[u8]) -> Result<bool, RowError> {
        self.block.starts_with_impl(row_id, prefix)
    }

    /// `row[row_id].ends_with(suffix)` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn ends_with(&self, row_id: u32, suffix: &[u8]) -> Result<bool, RowError> {
        self.block.ends_with_impl(row_id, suffix)
    }

    /// `row[row_id]` contains `needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn contains(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        self.block.contains_impl(row_id, needle)
    }

    /// Lexicographic comparison against `bound` (`Ok(None)` if `row_id` is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn compare_bound(&self, row_id: u32, bound: &[u8]) -> Result<Option<Ordering>, RowError> {
        self.block.compare_bound_impl(row_id, bound)
    }

    /// SQL `row[row_id] < bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn lt(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        self.block.lt_impl(row_id, bound)
    }

    /// SQL `row[row_id] <= bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn le(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        self.block.le_impl(row_id, bound)
    }

    /// SQL `row[row_id] > bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn gt(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        self.block.gt_impl(row_id, bound)
    }

    /// SQL `row[row_id] >= bound` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= block.row_count()`.
    #[inline]
    pub fn ge(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        self.block.ge_impl(row_id, bound)
    }

    /// Compare two rows lexicographically (`Ok(None)` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if either id is `>= block.row_count()`.
    #[inline]
    pub fn compare(
        &self,
        left_row_id: u32,
        right_row_id: u32,
    ) -> Result<Option<Ordering>, RowError> {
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

/// Block-level zone-map and radix-pruning view returned by [`FrseBlock::prune`] (query API).
///
/// Every `might_contain*` method maintains a strict zero-false-negative invariant: returning
/// `false` proves no row in the block can match, while `true` means the block must be scanned.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let block = FrseCodec::default().encode(&[b"2026-01-01".as_slice(), b"2026-01-31"])?;
/// assert_eq!(block.prune().value_min(), Some(b"2026-01-01".as_slice()));
/// assert!(!block.prune().might_contain_prefix(b"2025-"));
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BlockPruner<'a> {
    block: &'a FrseBlock,
}

impl<'a> BlockPruner<'a> {
    #[inline]
    pub(super) const fn new(block: &'a FrseBlock) -> Self {
        Self { block }
    }

    /// Lazily cached lexicographic minimum across all non-null rows (`None` if empty/all-`NULL`).
    #[must_use]
    pub fn value_min(&self) -> Option<&'a [u8]> {
        self.block.value_min_impl()
    }

    /// Lazily cached lexicographic maximum across all non-null rows (`None` if empty/all-`NULL`).
    #[must_use]
    pub fn value_max(&self) -> Option<&'a [u8]> {
        self.block.value_max_impl()
    }

    /// Zero-false-negative point pruning (`= needle`).
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        self.block.might_contain_impl(needle)
    }

    /// Zero-false-negative range pruning (`lower..upper`).
    #[must_use]
    pub fn might_contain_range(&self, lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
        self.block.might_contain_range_impl(lower, upper)
    }

    /// Zero-false-negative prefix pruning (`LIKE 'prefix%'`).
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        self.block.might_contain_prefix_impl(prefix)
    }

    /// Zero-false-negative substring pruning (`LIKE '%needle%'`).
    #[must_use]
    pub fn might_contain_substring(&self, needle: &[u8]) -> bool {
        self.block.might_contain_substring_impl(needle)
    }
}
