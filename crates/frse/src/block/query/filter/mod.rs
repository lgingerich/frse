//! Vectorized compressed-domain bitmap filters with active selection-mask pushdown
//! (`selection_mask`) and SQL three-valued `NULL` semantics across all SQL operators and pluggable
//! collations.
//!
//! Submodules:
//! - [`whole_dictionary`]: Stage 1 `WholeDictionary` bitmap filters (exact ID, ID range, hit
//!   broadcast).
//! - [`eq`]: Equality, inequality, and set membership (`=`, `!=`, `IN`).
//! - [`compare`]: Ordered comparisons and ranges (`<`, `<=`, `>`, `>=`, `BETWEEN`).
//! - [`prefix_suffix`]: Prefix and suffix filters (`starts_with`, `ends_with`).
//! - [`contains`]: Substring search (`contains`).
//! - [`ascii_ci`]: ASCII case-insensitive filters (`ILIKE`-style eq/prefix/suffix/contains).

mod ascii_ci;
mod compare;
mod contains;
mod eq;
mod prefix_suffix;
mod whole_dictionary;

pub use eq::InSet;

use whole_dictionary::broadcast_whole_dictionary_hits;

use crate::block::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::radix::RadixExceptions;
use crate::errors::RowError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, init_bitmap, set_bit, validity_word, word_tail_mask,
};

/// Evaluate `predicate` over active PFOR sparse radix exception rows (`O(|exceptions|)`, zero cost
/// when `None`).
#[inline]
pub(super) fn patch_filter_exceptions(
    exceptions: Option<&RadixExceptions>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    if let Some(exception_store) = exceptions {
        for (row_index, raw) in exception_store.iter() {
            if active_rows.contains(row_index) && predicate(raw) {
                set_bit(output_bitmap, row_index);
            }
        }
    }
}

impl FrseBlock {
    // ============================================================================================
    // NULL PREDICATES (`IS NULL` / `IS NOT NULL`)
    // ============================================================================================

    /// Validate `selection_mask` once at a public filter boundary and pair it with this block's
    /// validity bitmap.
    fn active_rows<'a>(
        &'a self,
        selection_mask: Option<&'a [u64]>,
    ) -> Result<ActiveRows<'a>, RowError> {
        ActiveRows::new(selection_mask, self.validity.as_deref(), self.row_count)
    }

    /// Shared prologue of the bitmap filters: validate `selection_mask` against this block, then
    /// size and zero `output_bitmap`. Returns `None` when no row can match (an empty or all-`NULL`
    /// block), so the zeroed bitmap is already the answer.
    #[inline]
    fn begin_filter<'a>(
        &'a self,
        selection_mask: Option<&'a [u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<Option<ActiveRows<'a>>, RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        init_bitmap(output_bitmap, self.row_count as usize);
        // `valid_count()` is also 0 for an empty block.
        if self.valid_count() == 0 {
            return Ok(None);
        }
        Ok(Some(active_rows))
    }

    /// Vectorized `IS NULL` filter respecting optional selection-mask pushdown `selection_mask`.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a short mask returns an error).
    pub(in crate::block) fn filter_is_null_impl(
        &self,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        // Validates the mask; `IS NULL` selects the rows that `ActiveRows` would exclude.
        self.active_rows(selection_mask)?;
        let row_count = self.row_count as usize;
        init_bitmap(output_bitmap, row_count);
        // `null_count` is also 0 for an empty block.
        if self.null_count == 0 {
            return Ok(());
        }
        let validity = self.validity.as_deref();
        assert!(
            validity.is_some(),
            "a block with NULL rows carries a validity bitmap"
        );
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        assert_eq!(
            output_bitmap.len(),
            word_count,
            "init_bitmap sizes one word per 64 rows"
        );
        for (word_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
            let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mask = selection_mask.map_or(u64::MAX, |mask_words| mask_words[word_index]);
            let valid_word = validity_word(validity, word_index, row_count);
            *out_word = mask & !valid_word & word_tail_mask(count);
        }
        Ok(())
    }

    /// Vectorized `IS NOT NULL` filter respecting optional selection-mask pushdown
    /// `selection_mask`.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_is_not_null_impl(
        &self,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        if let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? {
            active_rows.fill(output_bitmap);
        }
        Ok(())
    }

    // ============================================================================================
    // GENERIC PREDICATE FILTER
    // ============================================================================================

    /// Evaluate an arbitrary predicate `predicate(&[u8]) -> bool` over all active non-null rows
    /// with `WholeDictionary` dictionary-level evaluation and `Direct + Raw` zero-copy slicing.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_predicate_impl<F>(
        &self,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
        predicate: F,
    ) -> Result<(), RowError>
    where
        F: FnMut(&[u8]) -> bool,
    {
        if let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? {
            self.filter_predicate_rows(active_rows, output_bitmap, predicate);
        }
        Ok(())
    }

    /// [`Self::filter_predicate`] after the filter prologue, for filters that ran
    /// [`Self::begin_filter`] themselves before falling back to a generic predicate.
    fn filter_predicate_rows(
        &self,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        mut predicate: impl FnMut(&[u8]) -> bool,
    ) {
        assert_eq!(
            output_bitmap.len(),
            (self.row_count as usize).div_ceil(BITMAP_WORD_BITS),
            "begin_filter sizes one output word per 64 rows"
        );
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    active_rows,
                    output_bitmap,
                    predicate,
                );
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Raw {
                        byte_offsets,
                        payload,
                    },
            } => {
                let offsets_ref = byte_offsets.as_deref();
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_index);
                    if predicate(&payload[payload_start..payload_end]) {
                        set_bit(output_bitmap, row_index);
                    }
                });
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                self.filter_predicate_framed(
                    row_out_offsets,
                    active_rows,
                    output_bitmap,
                    predicate,
                );
            }
        }
    }

    /// Evaluate a generic predicate over a `Framed` block: uses L1-batched SIMD range decoding
    /// when at least 25% of rows are active, and O(1) per-row decoding for sparse selections.
    fn filter_predicate_framed(
        &self,
        row_out_offsets: &[u32],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        mut predicate: impl FnMut(&[u8]) -> bool,
    ) {
        if !active_rows.is_masked() {
            self.for_each_row_batched(row_out_offsets, |row_index, decoded| {
                if predicate(decoded) {
                    set_bit(output_bitmap, row_index);
                }
            });
            return;
        }
        let active_count = active_rows.count_ones();
        if active_count == 0 {
            return;
        }
        if active_count * 4 >= self.row_count as usize {
            self.for_each_row_batched(row_out_offsets, |row_index, decoded| {
                if active_rows.contains(row_index) && predicate(decoded) {
                    set_bit(output_bitmap, row_index);
                }
            });
        } else {
            active_rows.for_each(|row_index| {
                let row_byte_len = row_len(row_out_offsets, row_index);
                if row_byte_len == 0 {
                    if predicate(b"") {
                        set_bit(output_bitmap, row_index);
                    }
                    return;
                }
                if self.with_decoded_valid_row(row_index, |decoded| predicate(decoded)) {
                    set_bit(output_bitmap, row_index);
                }
            });
        }
    }
}
