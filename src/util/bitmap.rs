//! 64-bit word-packed selection bitmap helpers used by vectorized column filters.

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

/// Set all `0..num_rows` bits to `1` while keeping any trailing bits in the final word `0`.
#[inline(always)]
pub(crate) fn set_all_bits(bitmap: &mut [u64], num_rows: usize) {
    let full_words = num_rows / 64;
    for w in bitmap.iter_mut().take(full_words) {
        *w = u64::MAX;
    }
    let rem = num_rows & 63;
    if rem > 0 {
        bitmap[full_words] = (1u64 << rem) - 1;
    }
}
