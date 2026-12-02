//! 64-bit word-packed selection bitmap helpers and Arrow-compatible LSB-first validity bitmaps.

use std::ops::Range;

use crate::errors::CodecError;

/// Clear and zero-initialize `bitmap` to hold `num_rows` bits; returns `true` iff `num_rows > 0`.
#[inline(always)]
pub(crate) fn init_bitmap(bitmap: &mut Vec<u64>, num_rows: usize) -> bool {
    bitmap.clear();
    bitmap.resize(num_rows.div_ceil(64), 0);
    num_rows > 0
}

/// Set the bit corresponding to `row_id`.
#[inline(always)]
pub(crate) fn set_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> 6] |= 1u64 << (row_id & 63);
}

/// Clear the bit corresponding to `row_id`.
#[inline(always)]
pub(crate) fn clear_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> 6] &= !(1u64 << (row_id & 63));
}

/// Bitmask with the low `count` (`0..=64`) bits set to `1`.
#[inline(always)]
pub(crate) const fn word_tail_mask(count: usize) -> u64 {
    if count >= 64 {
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
        Some(v) => ((v[row_id >> 3] >> (row_id & 7)) & 1) != 0,
    }
}

/// Return the `word_idx`-th 64-bit validity word (`1` = valid, `0` = NULL or past `num_rows`).
#[inline(always)]
pub(crate) fn validity_word(validity: Option<&[u8]>, word_idx: usize, num_rows: usize) -> u64 {
    let base = word_idx * 64;
    if base >= num_rows {
        return 0;
    }
    let mask = word_tail_mask(num_rows - base);
    match validity {
        None => mask,
        Some(v) => {
            let b0 = word_idx * 8;
            let raw = if b0 + 8 <= v.len() {
                u64::from_le_bytes([
                    v[b0],
                    v[b0 + 1],
                    v[b0 + 2],
                    v[b0 + 3],
                    v[b0 + 4],
                    v[b0 + 5],
                    v[b0 + 6],
                    v[b0 + 7],
                ])
            } else {
                let mut arr = [0u8; 8];
                let avail = v.len().saturating_sub(b0).min(8);
                arr[..avail].copy_from_slice(&v[b0..b0 + avail]);
                u64::from_le_bytes(arr)
            };
            raw & mask
        }
    }
}

/// Return the `word_idx`-th 64-bit active mask word (`in_mask & validity`, masked to `num_rows`).
#[inline(always)]
pub(crate) fn active_word(
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    word_idx: usize,
    num_rows: usize,
) -> u64 {
    let v = validity_word(validity, word_idx, num_rows);
    match in_mask {
        None => v,
        Some(m) => v & m.get(word_idx).copied().unwrap_or(0),
    }
}

/// True iff row `row_id` is both valid (non-null) and enabled in `in_mask`.
#[inline(always)]
pub(crate) fn is_row_active(
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    row_id: usize,
) -> bool {
    if !is_valid_bit(validity, row_id) {
        return false;
    }
    match in_mask {
        None => true,
        Some(m) => {
            let w = m.get(row_id >> 6).copied().unwrap_or(0);
            ((w >> (row_id & 63)) & 1) != 0
        }
    }
}

/// Fill `bitmap` with `active_word(in_mask, validity, w, num_rows)` for every word.
#[inline]
pub(crate) fn fill_active_bits(
    bitmap: &mut [u64],
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    num_rows: usize,
) {
    for (w, slot) in bitmap.iter_mut().enumerate() {
        *slot = active_word(in_mask, validity, w, num_rows);
    }
}

/// Replace `bitmap` with `active_word & !bitmap` (used for SQL `!=`, `>`, `>=` with exact NULL
/// and `in_mask` semantics).
#[inline]
pub(crate) fn invert_within_active(
    bitmap: &mut [u64],
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    num_rows: usize,
) {
    for (w, slot) in bitmap.iter_mut().enumerate() {
        *slot = active_word(in_mask, validity, w, num_rows) & !*slot;
    }
}

/// Validate and canonicalize a caller-supplied Arrow LSB-first validity bitmap for `num_rows`.
///
/// Masks off any trailing bits past `num_rows` and normalizes all-valid bitmaps (`null_count == 0`)
/// to `(None, 0)` so non-nullable and zero-null blocks pay zero wire or runtime overhead.
pub(crate) fn normalize_validity(
    validity: Option<&[u8]>,
    num_rows: usize,
) -> Result<(Option<Vec<u8>>, usize), CodecError> {
    let Some(raw) = validity else {
        return Ok((None, 0));
    };
    if num_rows == 0 {
        return Ok((None, 0));
    }
    let need_bytes = num_rows.div_ceil(8);
    if raw.len() < need_bytes {
        return Err(CodecError::InvalidInput {
            detail: "validity bitmap shorter than ceil(num_rows / 8)",
        });
    }
    let mut bytes = raw[..need_bytes].to_vec();
    let tail_bits = num_rows & 7;
    if tail_bits != 0 {
        bytes[need_bytes - 1] &= (1u8 << tail_bits) - 1;
    }
    let valid_count: usize = bytes.iter().map(|&b| b.count_ones() as usize).sum();
    let null_count = num_rows - valid_count;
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
    let Some(v) = validity else {
        return false;
    };
    if len == 0 {
        return false;
    }
    let out_bytes = len.div_ceil(8);
    out.resize(out_bytes, 0);
    let bit_shift = range.start & 7;
    let byte_start = range.start >> 3;
    if bit_shift == 0 {
        out.copy_from_slice(&v[byte_start..byte_start + out_bytes]);
    } else {
        let inv_shift = 8 - bit_shift;
        for (i, dst) in out.iter_mut().enumerate() {
            let lo = v[byte_start + i] >> bit_shift;
            let hi = v.get(byte_start + i + 1).copied().unwrap_or(0) << inv_shift;
            *dst = lo | hi;
        }
    }
    let tail_bits = len & 7;
    if tail_bits != 0 {
        out[out_bytes - 1] &= (1u8 << tail_bits) - 1;
    }
    let valid_count: usize = out.iter().map(|&b| b.count_ones() as usize).sum();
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
/// otherwise. Caller guarantees every index is `< num_rows`.
pub(crate) fn copy_validity_indices(
    validity: Option<&[u8]>,
    indices: &[u32],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let Some(v) = validity else {
        return false;
    };
    if indices.is_empty() {
        return false;
    }
    let out_bytes = indices.len().div_ceil(8);
    out.resize(out_bytes, 0);
    let mut any_null = false;
    for (pos, &row) in indices.iter().enumerate() {
        let r = row as usize;
        if ((v[r >> 3] >> (r & 7)) & 1) != 0 {
            out[pos >> 3] |= 1u8 << (pos & 7);
        } else {
            any_null = true;
        }
    }
    if !any_null {
        out.clear();
    }
    any_null
}
