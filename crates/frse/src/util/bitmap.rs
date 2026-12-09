//! 64-bit word-packed selection bitmap helpers and Arrow-compatible LSB-first validity bitmaps.

use std::ops::Range;

use crate::errors::{CodecError, RowError};
use crate::util::narrow;

/// Number of row bits packed into each `u64` selection/filter bitmap word.
pub(crate) const BITMAP_WORD_BITS: usize = u64::BITS as usize;
/// Base-2 logarithm of [`BITMAP_WORD_BITS`] (`row_id >> BITMAP_WORD_SHIFT` gives `word_index`).
pub(crate) const BITMAP_WORD_SHIFT: usize = 6;
/// Bitmask for a row's bit position inside its `u64` bitmap word (`BITMAP_WORD_BITS - 1`).
pub(crate) const BITMAP_WORD_MASK: usize = BITMAP_WORD_BITS - 1;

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

    /// True iff no active rows remain (`O(row_count / 64)` with early exit on the first set word).
    #[inline]
    pub(crate) fn is_empty(self) -> bool {
        if self.row_count == 0 {
            return true;
        }
        if !self.is_masked() {
            return false;
        }
        let word_count = self.row_count().div_ceil(BITMAP_WORD_BITS);
        (0..word_count).all(|word_index| self.word(word_index) == 0)
    }

    /// Count active rows up to `limit`, returning `Some(count)` when `count <= limit` and
    /// short-circuiting with `None` as soon as the running count exceeds `limit`.
    #[inline]
    pub(crate) fn count_ones_up_to(self, limit: usize) -> Option<usize> {
        if !self.is_masked() {
            let count = self.row_count();
            return (count <= limit).then_some(count);
        }
        let word_count = self.row_count().div_ceil(BITMAP_WORD_BITS);
        let mut total = 0usize;
        for word_index in 0..word_count {
            total += self.word(word_index).count_ones() as usize;
            if total > limit {
                return None;
            }
        }
        Some(total)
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

    /// Evaluate `predicate` on every active row, accumulating 64-bit words in a register and
    /// storing once per 64-row word instead of 64× memory read-modify-writes per word.
    #[inline(always)]
    pub(crate) fn filter_into(
        self,
        output_bitmap: &mut [u64],
        mut predicate: impl FnMut(usize) -> bool,
    ) {
        let word_count = self.row_count().div_ceil(BITMAP_WORD_BITS);
        if !self.is_masked() {
            let row_count = self.row_count();
            for (word_index, slot) in output_bitmap.iter_mut().take(word_count).enumerate() {
                let base_row = word_index * BITMAP_WORD_BITS;
                let lanes = (row_count - base_row).min(BITMAP_WORD_BITS);
                let mut bits = 0u64;
                for bit in 0..lanes {
                    bits |= u64::from(predicate(base_row + bit)) << bit;
                }
                *slot = bits;
            }
            return;
        }
        for (word_index, slot) in output_bitmap.iter_mut().take(word_count).enumerate() {
            let mut active = self.word(word_index);
            let base_row = word_index * BITMAP_WORD_BITS;
            let mut bits = 0u64;
            while active != 0 {
                let bit = active.trailing_zeros();
                active &= active - 1;
                bits |= u64::from(predicate(base_row + bit as usize)) << bit;
            }
            *slot = bits;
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

/// Validate and canonicalize a caller-supplied Arrow LSB-first validity bitmap starting at
/// `bit_offset` bits into `validity` for `row_count`.
///
/// Masks off any trailing bits past `row_count` and normalizes all-valid bitmaps
/// (`null_count == 0`) to `(None, 0)` so non-nullable and zero-null blocks pay zero wire or runtime
/// overhead.
pub(crate) fn normalize_validity_at(
    validity: Option<&[u8]>,
    bit_offset: u64,
    row_count: u32,
) -> Result<(Option<Vec<u8>>, u32), CodecError> {
    let Some(raw) = validity else {
        return Ok((None, 0));
    };
    if row_count == 0 {
        return Ok((None, 0));
    }
    let byte_offset: usize = narrow(bit_offset >> BYTE_SHIFT);
    let bit_shift: usize = narrow(bit_offset & BYTE_BIT_MASK as u64);
    if bit_shift == 0 {
        let Some(aligned) = raw.get(byte_offset..) else {
            return Err(CodecError::InvalidInput {
                detail: "validity bitmap shorter than bit_offset + ceil(num_rows / 8)",
            });
        };
        return normalize_validity(Some(aligned), row_count);
    }
    let Some(end_bit) = bit_offset.checked_add(u64::from(row_count)) else {
        return Err(CodecError::InvalidInput {
            detail: "validity bitmap bit_offset overflow",
        });
    };
    let required_raw_bytes: usize = narrow(end_bit.div_ceil(8));
    if raw.len() < required_raw_bytes {
        return Err(CodecError::InvalidInput {
            detail: "validity bitmap shorter than bit_offset + ceil(num_rows / 8)",
        });
    }
    let out_bytes_len = (row_count as usize).div_ceil(8);
    let tail_bits = (row_count as usize) & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    let inv_shift = 8 - bit_shift;
    let mut out = Vec::with_capacity(out_bytes_len);
    let mut valid_count = 0u64;
    for out_idx in 0..out_bytes_len {
        let lo = raw[byte_offset + out_idx] >> bit_shift;
        let hi = raw
            .get(byte_offset + out_idx + 1)
            .map_or(0, |&b| b << inv_shift);
        let mut byte = lo | hi;
        if out_idx + 1 == out_bytes_len {
            byte &= tail_mask;
        }
        valid_count += u64::from(byte.count_ones());
        out.push(byte);
    }
    let null_count = row_count - narrow::<u32, _>(valid_count);
    if null_count == 0 {
        return Ok((None, 0));
    }
    Ok((Some(out), null_count))
}

/// Count `NULL` (`0`) bits in a validity bitmap of at least `ceil(row_count / 8)` bytes,
/// masking off any trailing padding bits past `row_count`, using word-wise `u64` popcount.
#[inline]
pub(crate) fn count_null_bits(validity: &[u8], row_count: u32) -> u32 {
    if row_count == 0 {
        return 0;
    }
    let required_bytes = (row_count as usize).div_ceil(8);
    assert!(
        validity.len() >= required_bytes,
        "count_null_bits requires at least ceil(row_count / 8) bytes"
    );
    let tail_bits = (row_count as usize) & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    let slice = &validity[..required_bytes];
    let (full_bytes, last_byte) = (
        &slice[..required_bytes - 1],
        slice[required_bytes - 1] & tail_mask,
    );
    let (words, remainder) = full_bytes.as_chunks::<8>();
    let mut valid_count = 0u64;
    for &word in words {
        valid_count += u64::from(u64::from_le_bytes(word).count_ones());
    }
    for &byte in remainder {
        valid_count += u64::from(byte.count_ones());
    }
    valid_count += u64::from(last_byte.count_ones());
    assert!(
        valid_count <= u64::from(row_count),
        "bits past row_count were masked off above"
    );
    row_count - narrow::<u32, _>(valid_count)
}

/// Validate and canonicalize a caller-supplied Arrow LSB-first validity bitmap for `row_count`.
///
/// Masks off any trailing bits past `row_count` and normalizes all-valid bitmaps
/// (`null_count == 0`) to `(None, 0)` so non-nullable and zero-null blocks pay zero wire or runtime
/// overhead.
fn normalize_validity(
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
    let tail_bits = (row_count as usize) & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    let slice = &raw[..required_bytes];
    // Popcount word-wise before allocating so all-valid bitmaps return `(None, 0)` with zero heap
    // allocation.
    let null_count = count_null_bits(slice, row_count);
    if null_count == 0 {
        return Ok((None, 0));
    }
    let mut bytes = slice.to_vec();
    bytes[required_bytes - 1] &= tail_mask;
    Ok((Some(bytes), null_count))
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
    let tail_bits = len & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    out.resize(out_bytes, 0);
    let bit_shift = range.start & BYTE_BIT_MASK;
    let byte_start = range.start >> BYTE_SHIFT;
    let mut all_valid = true;

    if bit_shift == 0 {
        let src = &validity_bytes[byte_start..byte_start + out_bytes];
        let (full_src, last_src) = (&src[..out_bytes - 1], src[out_bytes - 1] & tail_mask);
        let (words, remainder) = full_src.as_chunks::<8>();
        let (dst_words, _) = out.as_chunks_mut::<8>();
        for (word, dst) in words.iter().zip(dst_words) {
            all_valid &= u64::from_le_bytes(*word) == u64::MAX;
            *dst = *word;
        }
        let rem_offset = words.len() * 8;
        for (index, &byte) in remainder.iter().enumerate() {
            all_valid &= byte == u8::MAX;
            out[rem_offset + index] = byte;
        }
        out[out_bytes - 1] = last_src;
        all_valid &= last_src == tail_mask;
    } else {
        all_valid =
            copy_validity_range_unaligned(validity_bytes, byte_start, bit_shift, tail_mask, out);
    }

    if all_valid {
        out.clear();
        false
    } else {
        true
    }
}

/// Shift unaligned validity bits (`bit_shift` in `1..=7`) from `validity_bytes[byte_start..]`
/// into `out`, returning `true` iff every copied bit is valid.
fn copy_validity_range_unaligned(
    validity_bytes: &[u8],
    byte_start: usize,
    bit_shift: usize,
    tail_mask: u8,
    out: &mut [u8],
) -> bool {
    let out_bytes = out.len();
    let inverse_shift = 8 - bit_shift;
    let mut all_valid = true;
    let mut byte_index = 0usize;
    while byte_index + 8 < out_bytes && byte_start + byte_index + 9 <= validity_bytes.len() {
        let src_pos = byte_start + byte_index;
        let low_word = u64::from_le_bytes(
            validity_bytes[src_pos..src_pos + 8]
                .try_into()
                .expect("loop bound guarantees 8 source bytes"),
        );
        let next_byte = u64::from(validity_bytes[src_pos + 8]);
        let shifted = (low_word >> bit_shift) | (next_byte << (64 - bit_shift));
        out[byte_index..byte_index + 8].copy_from_slice(&shifted.to_le_bytes());
        all_valid &= shifted == u64::MAX;
        byte_index += 8;
    }
    while byte_index < out_bytes - 1 {
        let src_pos = byte_start + byte_index;
        let byte =
            (validity_bytes[src_pos] >> bit_shift) | (validity_bytes[src_pos + 1] << inverse_shift);
        out[byte_index] = byte;
        all_valid &= byte == u8::MAX;
        byte_index += 1;
    }
    let src_pos = byte_start + out_bytes - 1;
    let low_bits = validity_bytes[src_pos] >> bit_shift;
    // Past the bitmap's last byte the 0 only fills bit positions `>= len`, which `tail_mask`
    // clears.
    let high_bits = validity_bytes.get(src_pos + 1).copied().unwrap_or(0) << inverse_shift;
    let last_byte = (low_bits | high_bits) & tail_mask;
    out[out_bytes - 1] = last_byte;
    all_valid & (last_byte == tail_mask)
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
    out.reserve(out_bytes);
    let mut any_null = false;
    let (chunks, remainder) = indices.as_chunks::<8>();
    for chunk in chunks {
        let mut packed = 0u8;
        for (bit, &row) in chunk.iter().enumerate() {
            let row_index = row as usize;
            assert!(
                row_index < row_count,
                "the caller bounds-checked every index"
            );
            let valid =
                (validity_bytes[row_index >> BYTE_SHIFT] >> (row_index & BYTE_BIT_MASK)) & 1;
            packed |= valid << bit;
        }
        if packed != u8::MAX {
            any_null = true;
        }
        out.push(packed);
    }
    if !remainder.is_empty() {
        let mut packed = 0u8;
        for (bit, &row) in remainder.iter().enumerate() {
            let row_index = row as usize;
            assert!(
                row_index < row_count,
                "the caller bounds-checked every index"
            );
            let valid =
                (validity_bytes[row_index >> BYTE_SHIFT] >> (row_index & BYTE_BIT_MASK)) & 1;
            packed |= valid << bit;
        }
        let expected = (1u8 << remainder.len()) - 1;
        if packed != expected {
            any_null = true;
        }
        out.push(packed);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn build_bitmap(bits: &[bool]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, &v) in bits.iter().enumerate() {
            if v {
                out[i >> 3] |= 1u8 << (i & 7);
            }
        }
        out
    }

    #[test]
    fn validity_bitmap_normalize_range_and_indices_wordwise() {
        // 1. normalize_validity: all-valid with trailing garbage -> None; mixed masks tail bits.
        for n in [0u32, 1, 7, 8, 9, 63, 64, 65, 130, 200] {
            let req = (n as usize).div_ceil(8);
            assert_eq!(
                normalize_validity(Some(&vec![0xFFu8; req + 2]), n).expect("ok"),
                (None, 0)
            );
            if n > 0 {
                let mut mixed = vec![0xFFu8; req];
                mixed[0] &= !1;
                let last = (n - 1) as usize;
                mixed[last >> 3] &= !(1u8 << (last & 7));
                let (norm, nulls) = normalize_validity(Some(&mixed), n).expect("ok");
                assert_eq!(nulls, if n == 1 { 1 } else { 2 });
                let norm = norm.expect("has nulls");
                assert_eq!(norm.len(), req);
                if (n & 7) != 0 {
                    assert_eq!(norm[req - 1] >> (n & 7), 0);
                }
            }
        }

        // 2. copy_validity_range: aligned & unaligned, all-valid & mixed, multi-word.
        let mut bits = vec![true; 200];
        for i in [5, 73, 140, 199] {
            bits[i] = false;
        }
        let raw = build_bitmap(&bits);
        let mut out = Vec::new();
        for r in [
            0..0,
            0..8,
            8..72,
            8..73,
            16..150,
            6..73,
            3..199,
            74..140,
            195..200,
            192..199,
        ] {
            let exp = &bits[r.clone()];
            let exp_null = exp.iter().any(|&b| !b);
            assert_eq!(
                copy_validity_range(Some(&raw), r.clone(), &mut out),
                exp_null
            );
            assert_eq!(
                out,
                if exp_null {
                    build_bitmap(exp)
                } else {
                    Vec::new()
                }
            );
        }
    }

    #[test]
    fn copy_validity_indices_chunked_multiples_and_remainder() {
        let bits80: Vec<bool> = (0..80).map(|i| i % 7 != 0).collect();
        let raw80 = build_bitmap(&bits80);
        let mut out = Vec::new();
        for count in [0usize, 1, 7, 8, 9, 16, 23] {
            let idx: Vec<u32> = (0..count).map(|i| narrow::<u32, _>((i * 5) % 80)).collect();
            let exp: Vec<bool> = idx.iter().map(|&i| bits80[i as usize]).collect();
            let exp_null = exp.iter().any(|&b| !b);
            assert_eq!(
                copy_validity_indices(Some(&raw80), 80, &idx, &mut out),
                exp_null
            );
            assert_eq!(
                out,
                if exp_null {
                    build_bitmap(&exp)
                } else {
                    Vec::new()
                }
            );

            let valid_idx: Vec<u32> = (0..80u32)
                .filter(|&i| i % 7 != 0)
                .cycle()
                .take(count)
                .collect();
            assert!(
                !copy_validity_indices(Some(&raw80), 80, &valid_idx, &mut out) && out.is_empty()
            );
        }
    }

    #[test]
    fn normalize_validity_at_handles_aligned_unaligned_and_short_buffers() {
        let mut bits = vec![true; 96];
        for i in [0, 3, 11, 45, 79, 95] {
            bits[i] = false;
        }
        let raw = build_bitmap(&bits);

        // Unaligned mixed slices match expected shifted bitmaps and null counts.
        for (bit_offset, row_count) in [(0u64, 96u32), (3, 1), (3, 8), (3, 9), (5, 75), (8, 88)] {
            let start = usize::try_from(bit_offset).expect("fits");
            let exp = &bits[start..start + row_count as usize];
            let exp_nulls = u32::try_from(exp.iter().filter(|&&b| !b).count()).expect("fits");
            let (norm, nulls) =
                normalize_validity_at(Some(&raw), bit_offset, row_count).expect("valid slice");
            assert_eq!(nulls, exp_nulls);
            if exp_nulls == 0 {
                assert!(norm.is_none());
            } else {
                assert_eq!(norm.expect("has nulls"), build_bitmap(exp));
            }
        }

        // Unaligned all-valid slice normalizes to `(None, 0)` even with nulls outside the window.
        assert_eq!(
            normalize_validity_at(Some(&raw), 12, 33).expect("all valid"),
            (None, 0)
        );

        // Short buffer and offset overflow return `InvalidInput`.
        assert!(matches!(
            normalize_validity_at(Some(&raw[..2]), 3, 14),
            Err(CodecError::InvalidInput { .. })
        ));
        assert!(matches!(
            normalize_validity_at(Some(&raw), u64::MAX, 1),
            Err(CodecError::InvalidInput { .. })
        ));
    }

    #[test]
    fn active_rows_count_ones_up_to_matches_exact_count_and_short_circuits() {
        for n in [0u32, 1, 7, 63, 64, 65, 130] {
            let unmasked = ActiveRows::new(None, None, n).expect("valid");
            let nu = n as usize;
            assert_eq!(unmasked.count_ones_up_to(nu), Some(nu));
            if nu > 0 {
                assert_eq!(unmasked.count_ones_up_to(nu - 1), None);
            }
            assert_eq!(unmasked.count_ones_up_to(nu + 5), Some(nu));

            let words = nu.div_ceil(BITMAP_WORD_BITS);
            let mut mask = vec![0u64; words];
            let mut val_bits = vec![true; nu];
            let mut expected = 0usize;
            for i in 0..nu {
                if i % 5 == 0 {
                    val_bits[i] = false;
                }
                if i % 3 == 0 {
                    mask[i >> BITMAP_WORD_SHIFT] |= 1u64 << (i & BITMAP_WORD_MASK);
                    if val_bits[i] {
                        expected += 1;
                    }
                }
            }
            // Add trailing garbage bits past `n` in the last mask word to ensure tail masking.
            if let Some(last) = mask.last_mut()
                && (nu & BITMAP_WORD_MASK) != 0
            {
                *last |= !word_tail_mask(nu & BITMAP_WORD_MASK);
            }
            let val = build_bitmap(&val_bits);
            let masked = ActiveRows::new(Some(&mask), Some(&val), n).expect("valid");
            assert_eq!(masked.count_ones_up_to(expected), Some(expected));
            assert_eq!(masked.count_ones_up_to(expected + 1), Some(expected));
            if expected > 0 {
                assert_eq!(masked.count_ones_up_to(expected - 1), None);
                assert_eq!(masked.count_ones_up_to(0), None);
            } else {
                assert_eq!(masked.count_ones_up_to(0), Some(0));
            }
        }
    }
}
