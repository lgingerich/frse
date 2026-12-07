//! Compressed-domain query execution, block-level pruning, and batch hashing directly over
//! [`FrseBlock`] without materializing full columns.
//!
//! Submodules:
//! - [`scalar`]: Single-row SQL-nullable predicates (`byte_len`, `eq`, `ne`, `row_eq`,
//!   `starts_with`, `ends_with`, `compare_bound`, `lt`, `le`, `gt`, `ge`, `compare_rows`, `contains`) and
//!   scalar/batch hashing (`hash_row`, `hash_all`, `hash_all_with`).
//! - [`filter`]: Vectorized 64-bit bitmap filters with selection-mask pushdown (`selection_mask`) and
//!   SQL three-valued `NULL` semantics across equality, inequality, range, `BETWEEN`, `IN`,
//!   prefix, suffix, substring, ASCII case-insensitive, `IS NULL` / `IS NOT NULL`, and pluggable
//!   [`Collation`](super::Collation) hooks.
//! - [`prune`]: Block-level zone-map (`value_min`, `value_max`) and radix alphabet/skeleton
//!   pruning (`might_contain`, `might_contain_range`, `might_contain_prefix`,
//!   `might_contain_substring`).

mod filter;
mod prune;
mod scalar;

use super::FrseBlock;
use crate::config::DECODE_BUFFER_PADDING;

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
pub(super) const STACK_ROW_CAPACITY: usize = 256 + DECODE_BUFFER_PADDING as usize;
pub(super) const STACK_ROW_LEN_MAX: usize = STACK_ROW_CAPACITY - DECODE_BUFFER_PADDING as usize;

const _: () = assert!(STACK_ROW_LEN_MAX > 0);
const _: () = assert!(STACK_ROW_CAPACITY == STACK_ROW_LEN_MAX + DECODE_BUFFER_PADDING as usize);

impl FrseBlock {
    /// Decode a known-valid `row_id` into a stack buffer for rows `<= 256B` (zero heap
    /// allocation), falling back to a `Vec` only for long rows.
    ///
    /// Caller must ensure `row_id < self.row_count()` and `self.is_valid(row_id)`.
    #[inline]
    pub(super) fn with_decoded_valid_row<R>(
        &self,
        row_id: usize,
        callback: impl FnOnce(&[u8]) -> R,
    ) -> R {
        let row_len = self.row_byte_len(row_id);
        if row_len <= STACK_ROW_LEN_MAX {
            let mut stack_buffer = [0u8; STACK_ROW_CAPACITY];
            let decoded_len = self.decode_valid_row_into_slice(row_id, &mut stack_buffer);
            callback(&stack_buffer[..decoded_len])
        } else {
            // Cannot overflow: `row_len` is a `u32` difference (`config.rs` const assert).
            let mut heap_buffer = Vec::with_capacity(row_len + DECODE_BUFFER_PADDING as usize);
            self.decode_valid_row(row_id, &mut heap_buffer);
            callback(&heap_buffer)
        }
    }

    /// Decode a known-valid `row_id` using a stack buffer for rows `<= 256B` and reusing a
    /// caller-owned scratch `Vec` for longer rows (avoiding per-row heap allocations in loops).
    ///
    /// Caller must ensure `row_id < self.row_count()` and `self.is_valid(row_id)`.
    #[inline]
    pub(super) fn with_decoded_valid_row_buffer<R>(
        &self,
        row_id: usize,
        scratch_buffer: &mut Vec<u8>,
        callback: impl FnOnce(&[u8]) -> R,
    ) -> R {
        let row_len = self.row_byte_len(row_id);
        if row_len <= STACK_ROW_LEN_MAX {
            let mut stack_buffer = [0u8; STACK_ROW_CAPACITY];
            let decoded_len = self.decode_valid_row_into_slice(row_id, &mut stack_buffer);
            callback(&stack_buffer[..decoded_len])
        } else {
            // Cannot overflow: `row_len` is a `u32` difference (`config.rs` const assert).
            let needed_capacity = row_len + DECODE_BUFFER_PADDING as usize;
            if scratch_buffer.len() < needed_capacity {
                scratch_buffer.resize(needed_capacity, 0);
            }
            let decoded_len = self.decode_valid_row_into_slice(row_id, scratch_buffer);
            callback(&scratch_buffer[..decoded_len])
        }
    }
}
