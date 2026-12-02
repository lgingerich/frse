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

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
const STACK_ROW_CAP: usize = 320;
const STACK_ROW_MAX: usize = STACK_ROW_CAP - 64;

impl FrseBlock {
    /// Decode a known-valid `row_id` into a stack buffer for rows `<= 256B` (zero heap
    /// allocation), falling back to a `Vec` only for long rows.
    ///
    /// Caller must ensure `row_id < self.num_rows()` and `self.is_valid(row_id)`.
    #[inline]
    pub(super) fn with_decoded_valid_row<R>(&self, row_id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let rlen = self.byte_len(row_id);
        if rlen <= STACK_ROW_MAX {
            let mut stack = [0u8; STACK_ROW_CAP];
            let len = self.decode_valid_row_into_slice(row_id, &mut stack);
            f(&stack[..len])
        } else {
            let mut heap = Vec::with_capacity(rlen.saturating_add(64));
            let _ = self.decode_row(row_id, &mut heap);
            f(&heap)
        }
    }
}
