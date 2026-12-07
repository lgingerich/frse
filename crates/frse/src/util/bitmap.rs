//! 64-bit word-packed selection bitmap helpers and Arrow-compatible LSB-first validity bitmaps.

use std::ops::Range;

use crate::errors::{CodecError, RowError};
use crate::util::narrow;

/// Number of row bits packed into each `u64` selection/filter bitmap word.
pub(crate) const BITMAP_WORD_BITS: usize = u64::BITS as usize;
/// Base-2 logarithm of [`BITMAP_WORD_BITS`] (`row_id >> BITMAP_WORD_SHIFT` gives `word_index`).
const BITMAP_WORD_SHIFT: usize = 6;
/// Bitmask for a row's bit position inside its `u64` bitmap word (`BITMAP_WORD_BITS - 1`).
const BITMAP_WORD_MASK: usize = BITMAP_WORD_BITS - 1;

/// Base-2 logarithm of `u8::BITS` (`bit_index >> BYTE_SHIFT` gives the byte holding the bit).
pub(crate) const BYTE_SHIFT: usize = 3;
/// Bitmask for a bit's position inside its byte (`u8::BITS - 1`).
pub(crate) const BYTE_BIT_MASK: usize = 7;

const _: () = assert!(BITMAP_WORD_BITS == (1usize << BITMAP_WORD_SHIFT));
const _: () =
    assert!(u8::BITS as usize == 1 << BYTE_SHIFT && BYTE_BIT_MASK == (1 << BYTE_SHIFT) - 1);
const _: () = assert!(BITMAP_WORD_MASK == BITMAP_WORD_BITS - 1);

/// Clear and zero-initialize `bitmap` to hold `row_count` bits.
#[inline(always)]
pub(crate) fn init_bitmap(bitmap: &mut Vec<u64>, row_count: usize) {
    bitmap.clear();
    bitmap.resize(row_count.div_ceil(BITMAP_WORD_BITS), 0);
}

/// Set the bit corresponding to `row_id`.
#[inline(always)]
pub(crate) fn set_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> BITMAP_WORD_SHIFT] |= 1u64 << (row_id & BITMAP_WORD_MASK);
}

/// Clear the bit corresponding to `row_id`.
#[inline(always)]
pub(crate) fn clear_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> BITMAP_WORD_SHIFT] &= !(1u64 << (row_id & BITMAP_WORD_MASK));
}

/// Bitmask with the low `count` (`0..=64`) bits set to `1`.
#[inline(always)]
pub(crate) const fn word_tail_mask(count: usize) -> u64 {
    assert!(
        count <= BITMAP_WORD_BITS,
        "a word tail covers at most one word"
    );
    if count == BITMAP_WORD_BITS {
        u64::MAX
    } else if count == 0 {
        0
    } else {
        (1u64 << count) - 1
    }
}

/// True iff row `row_id` is valid (non-null) under an optional Arrow LSB-first validity bitmap.
#[inline(always)]
pub(crate) fn is_valid_bit(validity: Option<&[u8]>, row_id: usize) -> bool {
    match validity {
        None => true,
        Some(validity_bytes) => {
            ((validity_bytes[row_id >> BYTE_SHIFT] >> (row_id & BYTE_BIT_MASK)) & 1) != 0
        }
    }
}

/// Return the `word_index`-th 64-bit validity word (`1` = valid, `0` = NULL or past `row_count`).
#[inline(always)]
pub(crate) fn validity_word(validity: Option<&[u8]>, word_index: usize, row_count: usize) -> u64 {
    let base_row = word_index * BITMAP_WORD_BITS;
    if base_row >= row_count {
        return 0;
    }
    let remaining = row_count - base_row;
    let mask = if remaining >= BITMAP_WORD_BITS {
        u64::MAX
    } else {
        word_tail_mask(remaining)
    };
    match validity {
        None => mask,
        Some(validity_bytes) => {
            let byte_offset = word_index * 8;
            let raw = if byte_offset + 8 <= validity_bytes.len() {
                u64::from_le_bytes([
                    validity_bytes[byte_offset],
                    validity_bytes[byte_offset + 1],
                    validity_bytes[byte_offset + 2],
                    validity_bytes[byte_offset + 3],
                    validity_bytes[byte_offset + 4],
                    validity_bytes[byte_offset + 5],
                    validity_bytes[byte_offset + 6],
                    validity_bytes[byte_offset + 7],
                ])
            } else {
                let mut tail_bytes = [0u8; 8];
                // `base < row_count` and every block stores exactly `ceil(row_count / 8)` validity
                // bytes (`normalize_validity`, `FrseBlock::from_bytes`), so
                // `byte_offset < validity_bytes.len()`.
                let available = (validity_bytes.len() - byte_offset).min(8);
                tail_bytes[..available]
                    .copy_from_slice(&validity_bytes[byte_offset..byte_offset + available]);
                u64::from_le_bytes(tail_bytes)
            };
            raw & mask
        }
    }
}

/// Rows a filter may emit: enabled in an optional `selection_mask` and valid (non-null) under an
/// optional Arrow validity bitmap, bounded by `row_count`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ActiveRows<'a> {
    selection_mask: Option<&'a [u64]>,
    validity: Option<&'a [u8]>,
    row_count: u32,
}

impl<'a> ActiveRows<'a> {
    /// Validate a caller-supplied `selection_mask` against `row_count` once, at the public filter
    /// boundary, so [`Self::word`] and [`Self::contains`] can index it directly.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words. Longer masks are accepted; words past `row_count` are ignored.
    #[inline(always)]
    pub(crate) fn new(
        selection_mask: Option<&'a [u64]>,
        validity: Option<&'a [u8]>,
        row_count: u32,
    ) -> Result<Self, RowError> {
        let required_words = (row_count as usize).div_ceil(BITMAP_WORD_BITS);
        if selection_mask.is_some_and(|mask_words| mask_words.len() < required_words) {
            return Err(RowError::BufferTooSmall {
                required: required_words as u64,
            });
        }
        Ok(Self {
            selection_mask,
            validity,
            row_count,
        })
    }

    /// Total row count of the block (active or not).
    #[inline(always)]
    pub(crate) const fn row_count(self) -> usize {
        self.row_count as usize
    }

    /// The `word_index`-th 64-bit active mask word (`selection_mask & validity`, masked to
    /// `row_count`).
    #[inline(always)]
    pub(crate) fn word(self, word_index: usize) -> u64 {
        let valid_word = validity_word(self.validity, word_index, self.row_count());
        match self.selection_mask {
            None => valid_word,
            Some(mask_words) => valid_word & mask_words[word_index],
        }
    }

    /// True iff row `row_id` is both valid (non-null) and enabled in `selection_mask`.
    #[inline(always)]
    pub(crate) fn contains(self, row_id: usize) -> bool {
        // Debug-only: this runs once per row in the filter loops, and always-on it cost ~10%
        // `starts_with` throughput on `2_SortedUrls`. The validity and mask indexing below stays
        // bounds-checked.
        debug_assert!(
            row_id < self.row_count(),
            "filters only visit rows inside the block"
        );
        if !is_valid_bit(self.validity, row_id) {
            return false;
        }
        match self.selection_mask {
            None => true,
            Some(mask_words) => {
                ((mask_words[row_id >> BITMAP_WORD_SHIFT] >> (row_id & BITMAP_WORD_MASK)) & 1) != 0
            }
        }
    }

    /// True iff a selection mask or validity bitmap may exclude rows (otherwise every row is
    /// active).
    #[inline(always)]
    pub(crate) const fn is_masked(self) -> bool {
        self.selection_mask.is_some() || self.validity.is_some()
    }

    /// Count active rows across the block (`O(row_count / 64)`).
    #[inline]
    pub(crate) fn count_ones(self) -> usize {
        if !self.is_masked() {
            return self.row_count();
        }
        let word_count = self.row_count().div_ceil(BITMAP_WORD_BITS);
        let mut total = 0usize;
        for word_index in 0..word_count {
            total += self.word(word_index).count_ones() as usize;
        }
        total
    }

    /// Iterate every active row index with 64-row word skipping.
    #[inline(always)]
    pub(crate) fn for_each(self, mut callback: impl FnMut(usize)) {
        if !self.is_masked() {
            for row_index in 0..self.row_count() {
                callback(row_index);
            }
            return;
        }
        for word_index in 0..self.row_count().div_ceil(BITMAP_WORD_BITS) {
            let mut active = self.word(word_index);
            let base_row = word_index * BITMAP_WORD_BITS;
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                callback(base_row + bit);
            }
        }
    }

    /// Overwrite `bitmap` with the active mask (every active row matches).
    // `inline(always)`: an out-of-line call takes `self` (40 B) by memory and spills the caller's
    // hot-loop registers (`cargo bench --bench frse -- queries`, `7_Utf8Multibyte` `starts_with`:
    // ~2.3x slower).
    #[inline(always)]
    pub(crate) fn fill(self, bitmap: &mut [u64]) {
        for (word_index, slot) in bitmap.iter_mut().enumerate() {
            *slot = self.word(word_index);
        }
    }

    /// Replace `bitmap` with `active & !bitmap` (used for SQL `!=`, `>`, `>=` with exact NULL and
    /// `selection_mask` semantics).
    #[inline]
    pub(crate) fn invert_within(self, bitmap: &mut [u64]) {
        for (word_index, slot) in bitmap.iter_mut().enumerate() {
            *slot = self.word(word_index) & !*slot;
        }
    }
}

/// Validate and canonicalize a caller-supplied Arrow LSB-first validity bitmap for `row_count`.
///
/// Masks off any trailing bits past `row_count` and normalizes all-valid bitmaps
/// (`null_count == 0`) to `(None, 0)` so non-nullable and zero-null blocks pay zero wire or runtime
/// overhead.
pub(crate) fn normalize_validity(
    validity: Option<&[u8]>,
    row_count: u32,
) -> Result<(Option<Vec<u8>>, u32), CodecError> {
    let Some(raw) = validity else {
        return Ok((None, 0));
    };
    if row_count == 0 {
        return Ok((None, 0));
    }
    let required_bytes = (row_count as usize).div_ceil(8);
    if raw.len() < required_bytes {
        return Err(CodecError::InvalidInput {
            detail: "validity bitmap shorter than ceil(num_rows / 8)",
        });
    }
    let mut bytes = raw[..required_bytes].to_vec();
    let tail_bits = (row_count as usize) & BYTE_BIT_MASK;
    if tail_bits != 0 {
        bytes[required_bytes - 1] &= (1u8 << tail_bits) - 1;
    }
    let valid_count: u64 = bytes.iter().map(|&byte| u64::from(byte.count_ones())).sum();
    assert!(
        valid_count <= u64::from(row_count),
        "bits past row_count were masked off above"
    );
    let null_count = row_count - narrow::<u32, _>(valid_count);
    if null_count == 0 {
        Ok((None, 0))
    } else {
        Ok((Some(bytes), null_count))
    }
}

/// Extract an Arrow LSB-first validity bitmap for `range` into `out`.
///
/// Returns `true` iff at least one row in `range` is `NULL` (with `out` holding
/// `ceil(range.len() / 8)` canonical bytes); returns `false` and clears `out` if all rows in
/// `range` are valid.
pub(crate) fn copy_validity_range(
    validity: Option<&[u8]>,
    range: Range<usize>,
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let len = range.len();
    let Some(validity_bytes) = validity else {
        return false;
    };
    if len == 0 {
        return false;
    }
    assert!(
        range.end.div_ceil(8) <= validity_bytes.len(),
        "the validity bitmap covers every row of the range"
    );
    let out_bytes = len.div_ceil(8);
    out.resize(out_bytes, 0);
    let bit_shift = range.start & BYTE_BIT_MASK;
    let byte_start = range.start >> BYTE_SHIFT;
    if bit_shift == 0 {
        out.copy_from_slice(&validity_bytes[byte_start..byte_start + out_bytes]);
    } else {
        let inverse_shift = 8 - bit_shift;
        for (byte_index, target) in out.iter_mut().enumerate() {
            let low_bits = validity_bytes[byte_start + byte_index] >> bit_shift;
            // Past the bitmap's last byte the 0 only fills bit positions `>= len`, which the
            // tail mask below clears.
            let high_bits = validity_bytes
                .get(byte_start + byte_index + 1)
                .copied()
                .unwrap_or(0)
                << inverse_shift;
            *target = low_bits | high_bits;
        }
    }
    let tail_bits = len & BYTE_BIT_MASK;
    if tail_bits != 0 {
        out[out_bytes - 1] &= (1u8 << tail_bits) - 1;
    }
    let valid_count: usize = out.iter().map(|&byte| byte.count_ones() as usize).sum();
    if valid_count == len {
        out.clear();
        false
    } else {
        true
    }
}

/// Extract an Arrow LSB-first validity bitmap for arbitrary row `indices` into `out`.
///
/// Returns `true` iff at least one indexed row is `NULL`; returns `false` and clears `out`
/// otherwise. Caller guarantees every index is `< row_count`.
pub(crate) fn copy_validity_indices(
    validity: Option<&[u8]>,
    row_count: usize,
    indices: &[u32],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let Some(validity_bytes) = validity else {
        return false;
    };
    if indices.is_empty() {
        return false;
    }
    let out_bytes = indices.len().div_ceil(8);
    out.resize(out_bytes, 0);
    let mut any_null = false;
    for (out_offset, &row) in indices.iter().enumerate() {
        let row_index = row as usize;
        assert!(
            row_index < row_count,
            "the caller bounds-checked every index"
        );
        if ((validity_bytes[row_index >> BYTE_SHIFT] >> (row_index & BYTE_BIT_MASK)) & 1) != 0 {
            out[out_offset >> BYTE_SHIFT] |= 1u8 << (out_offset & BYTE_BIT_MASK);
        } else {
            any_null = true;
        }
    }
    if !any_null {
        out.clear();
    }
    any_null
}

/// Extract an Arrow LSB-first validity bitmap for rows selected by a 64-bit `selection_mask` into
/// `out`.
///
/// Returns `true` iff at least one selected row is `NULL`; returns `false` and clears `out`
/// otherwise. Caller guarantees `selection_mask.len() >= ceil(row_count / 64)`.
pub(crate) fn copy_validity_mask(
    validity: Option<&[u8]>,
    row_count: usize,
    selection_mask: &[u64],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let Some(validity_bytes) = validity else {
        return false;
    };
    if row_count == 0 {
        return false;
    }
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    assert!(
        selection_mask.len() >= word_count,
        "the caller validated selection_mask covers row_count"
    );
    let mut selected_rows = 0usize;
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        selected_rows += (raw_word & word_tail_mask(count)).count_ones() as usize;
    }
    if selected_rows == 0 {
        return false;
    }
    let out_bytes = selected_rows.div_ceil(8);
    out.resize(out_bytes, 0);
    let mut out_offset = 0usize;
    let mut any_null = false;
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        let mut active = raw_word & word_tail_mask(count);
        if active == 0 {
            continue;
        }
        let valid_word = validity_word(Some(validity_bytes), word_index, row_count);
        if active == u64::MAX && (out_offset & BYTE_BIT_MASK) == 0 {
            let byte_pos = out_offset >> BYTE_SHIFT;
            out[byte_pos..byte_pos + 8].copy_from_slice(&valid_word.to_le_bytes());
            if valid_word != u64::MAX {
                any_null = true;
            }
            out_offset += BITMAP_WORD_BITS;
            continue;
        }
        while active != 0 {
            let bit = active.trailing_zeros();
            active &= active - 1;
            if ((valid_word >> bit) & 1) != 0 {
                out[out_offset >> BYTE_SHIFT] |= 1u8 << (out_offset & BYTE_BIT_MASK);
            } else {
                any_null = true;
            }
            out_offset += 1;
        }
    }
    assert_eq!(
        out_offset, selected_rows,
        "validity extraction visits each selected bit once"
    );
    if !any_null {
        out.clear();
    }
    any_null
}
