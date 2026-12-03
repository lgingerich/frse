//! Compressed-domain query execution, block-level pruning, and batch hashing directly over
//! [`FrseBlock`] without materializing full columns.
//!
//! Submodules:
//! - [`scalar`]: Single-row SQL-nullable predicates (`byte_len`, `eq`, `ne`, `row_eq`,
//!   `starts_with`, `ends_with`, `cmp_bound`, `lt`, `le`, `gt`, `ge`, `cmp_rows`, `contains`) and
//!   scalar/batch hashing (`hash_row`, `hash_all`, `hash_all_with`).
//! - [`filter`]: Vectorized 64-bit bitmap filters with selection-mask pushdown (`in_mask`) and
//!   SQL three-valued `NULL` semantics across equality, inequality, range, `BETWEEN`, `IN`,
//!   prefix, suffix, substring, ASCII case-insensitive, `IS NULL` / `IS NOT NULL`, and pluggable
//!   [`Collation`](super::Collation) hooks.
//! - [`prune`]: Block-level zone-map (`min_value`, `max_value`) and radix alphabet/skeleton
//!   pruning (`might_contain`, `might_contain_range`, `might_contain_prefix`,
//!   `might_contain_substring`).

mod filter;
mod prune;
mod scalar;

use super::FrseBlock;
use crate::config::DECODE_BUFFER_PADDING;

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
pub(super) const STACK_ROW_CAP: usize = 256 + DECODE_BUFFER_PADDING;
pub(super) const STACK_ROW_MAX: usize = STACK_ROW_CAP - DECODE_BUFFER_PADDING;

impl FrseBlock {
    /// Decode a known-valid `row_id` into a stack buffer for rows `<= 256B` (zero heap
    /// allocation), falling back to a `Vec` only for long rows.
    ///
    /// Caller must ensure `row_id < self.num_rows()` and `self.is_valid(row_id)`.
    #[inline]
    pub(super) fn with_decoded_valid_row<R>(&self, row_id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let rlen = self.row_byte_len(row_id);
        if rlen <= STACK_ROW_MAX {
            let mut stack = [0u8; STACK_ROW_CAP];
            let len = self.decode_valid_row_into_slice(row_id, &mut stack);
            f(&stack[..len])
        } else {
            let mut heap = Vec::with_capacity(rlen.saturating_add(DECODE_BUFFER_PADDING));
            self.decode_valid_row(row_id, &mut heap);
            f(&heap)
        }
    }

    /// Decode a known-valid `row_id` using a stack buffer for rows `<= 256B` and reusing a
    /// caller-owned scratch `Vec` for longer rows (avoiding per-row heap allocations in loops).
    ///
    /// Caller must ensure `row_id < self.num_rows()` and `self.is_valid(row_id)`.
    #[inline]
    pub(super) fn with_decoded_valid_row_buf<R>(
        &self,
        row_id: usize,
        buf: &mut Vec<u8>,
        f: impl FnOnce(&[u8]) -> R,
    ) -> R {
        let rlen = self.row_byte_len(row_id);
        if rlen <= STACK_ROW_MAX {
            let mut stack = [0u8; STACK_ROW_CAP];
            let len = self.decode_valid_row_into_slice(row_id, &mut stack);
            f(&stack[..len])
        } else {
            let needed = rlen.saturating_add(DECODE_BUFFER_PADDING);
            if buf.len() < needed {
                buf.resize(needed, 0);
            }
            let len = self.decode_valid_row_into_slice(row_id, buf);
            f(&buf[..len])
        }
    }
}
