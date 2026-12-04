//! Vectorized compressed-domain bitmap filters with active selection-mask pushdown
//! (`selection_mask`) and SQL three-valued `NULL` semantics across all SQL operators and pluggable
//! collations.
//!
//! Submodules:
//! - [`whole_dictionary`]: Stage 1 `WholeDictionary` bitmap filters (exact ID, ID range, hit broadcast).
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

use whole_dictionary::broadcast_whole_dictionary_hits;

use crate::block::{
    BlockData, Collation, CompareOp, FrseBlock, ResidualData, raw_row_span, row_len,
};
use crate::codecs::radix::RadixExceptions;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, active_word, fill_active_bits, init_bitmap, is_row_active, set_bit,
    validity_word, word_tail_mask,
};

/// Iterate every active (`selection_mask == 1 && validity == 1`) row index with 64-row word skipping.
#[inline(always)]
pub(super) fn for_each_active_row(
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    num_rows: usize,
    mut callback: impl FnMut(usize),
) {
    if selection_mask.is_none() && validity.is_none() {
        for row_idx in 0..num_rows {
            callback(row_idx);
        }
        return;
    }
    let word_count = num_rows.div_ceil(BITMAP_WORD_BITS);
    for word_idx in 0..word_count {
        let mut active = active_word(selection_mask, validity, word_idx, num_rows);
        let base_row = word_idx * BITMAP_WORD_BITS;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            callback(base_row + bit);
        }
    }
}

/// Evaluate `predicate` over active PFOR sparse radix exception rows (`O(|exceptions|)`, zero cost
/// when `None`).
#[inline]
pub(super) fn patch_filter_exceptions(
    exceptions: Option<&RadixExceptions>,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    if let Some(exc_store) = exceptions {
        for (row_idx, raw) in exc_store.iter() {
            if is_row_active(selection_mask, validity, row_idx) && predicate(raw) {
                set_bit(output_bitmap, row_idx);
            }
        }
    }
}

impl FrseBlock {
    // ============================================================================================
    // NULL PREDICATES (`IS NULL` / `IS NOT NULL`)
    // ============================================================================================

    /// Vectorized `IS NULL` filter respecting optional selection-mask pushdown `selection_mask`.
    pub fn filter_is_null(&self, selection_mask: Option<&[u64]>, output_bitmap: &mut Vec<u64>) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.null_count == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        let word_count = self.num_rows.div_ceil(BITMAP_WORD_BITS);
        for (word_idx, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
            let count = (self.num_rows - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mask = selection_mask.map_or(u64::MAX, |mask_words| {
                mask_words.get(word_idx).copied().unwrap_or(0)
            });
            let valid_word = validity_word(validity, word_idx, self.num_rows);
            *out_word = mask & !valid_word & word_tail_mask(count);
        }
    }

    /// Vectorized `IS NOT NULL` filter respecting optional selection-mask pushdown `selection_mask`.
    pub fn filter_is_not_null(&self, selection_mask: Option<&[u64]>, output_bitmap: &mut Vec<u64>) {
        if !init_bitmap(output_bitmap, self.num_rows) {
            return;
        }
        fill_active_bits(
            output_bitmap,
            selection_mask,
            self.validity.as_deref(),
            self.num_rows,
        );
    }

    // ============================================================================================
    // COLLATION & GENERIC PREDICATE FILTERS
    // ============================================================================================

    /// Vectorized comparison filter evaluated under a caller-supplied [`Collation`] (e.g.
    /// [`BinaryCollation`](crate::BinaryCollation),
    /// [`AsciiCaseInsensitiveCollation`](crate::AsciiCaseInsensitiveCollation), or a
    /// locale-aware ICU/SQL collation).
    ///
    /// On `WholeDictionary`, evaluates the collation **once per distinct dictionary entry** and
    /// broadcasts across all rows. Respects `selection_mask` and SQL three-valued `NULL` semantics.
    pub fn filter_with_collation<C: Collation>(
        &self,
        operator: CompareOp,
        bound: &[u8],
        collation: &C,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_predicate(
            |row| match operator {
                CompareOp::Eq => collation.eq(row, bound),
                CompareOp::Ne => !collation.eq(row, bound),
                _ => operator.matches(collation.compare(row, bound)),
            },
            selection_mask,
            output_bitmap,
        );
    }

    /// Evaluate an arbitrary predicate `predicate(&[u8]) -> bool` over all active non-null rows
    /// with `WholeDictionary` dictionary-level evaluation and `Direct + Raw` zero-copy slicing.
    pub fn filter_predicate<F>(
        &self,
        mut predicate: F,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) where
        F: FnMut(&[u8]) -> bool,
    {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                    predicate,
                );
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offsets_ref = offsets.as_deref();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if predicate(&payload[payload_start..payload_end]) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                let mut row_buf = Vec::new();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let row_byte_len = row_len(row_out_offsets, row_idx);
                    if row_byte_len == 0 {
                        if predicate(b"") {
                            set_bit(output_bitmap, row_idx);
                        }
                        return;
                    }
                    if self.with_decoded_valid_row_buf(row_idx, &mut row_buf, |decoded| {
                        predicate(decoded)
                    }) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
        }
    }
}
