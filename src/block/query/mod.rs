//! Compressed-domain query execution directly over [`FrseBlock`] without materializing full
//! columns.
//!
//! Submodules:
//! - [`scalar`]: Single-row predicates (`byte_len`, `eq`, `row_eq`, `hash_row`, `starts_with`,
//!   `cmp_bound`, `lt`, `gt`, `cmp_rows`, `contains`).
//! - [`filter`]: Vectorized 64-bit bitmap filters (`filter_eq`, `filter_starts_with`,
//!   `filter_lt`, `filter_contains`).

mod filter;
mod scalar;

use super::FrseBlock;

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
const STACK_ROW_CAP: usize = 320;
const STACK_ROW_MAX: usize = STACK_ROW_CAP - 64;

impl FrseBlock {
    /// Decode `row_id` into a stack buffer for rows `<= 256B` (zero heap allocation), falling
    /// back to a `Vec` only for long rows.
    #[inline]
    pub(super) fn with_decoded_row<R>(&self, row_id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let rlen = self.byte_len(row_id);
        if rlen <= STACK_ROW_MAX {
            let mut stack = [0u8; STACK_ROW_CAP];
            let len = self.decode_row_into_slice(row_id, &mut stack);
            f(&stack[..len])
        } else {
            let mut heap = Vec::with_capacity(rlen.saturating_add(64));
            self.decode_row(row_id, &mut heap);
            f(&heap)
        }
    }
}
