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
use crate::config::{DECODE_BUFFER_PADDING, STREAM_BATCH_BYTES, STREAM_BATCH_ROWS};
use crate::util::narrow;

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
pub(super) const STACK_ROW_CAPACITY: usize = 256 + DECODE_BUFFER_PADDING as usize;
pub(super) const STACK_ROW_LEN_MAX: usize = STACK_ROW_CAPACITY - DECODE_BUFFER_PADDING as usize;

const _: () = assert!(STACK_ROW_LEN_MAX > 0);
const _: () = assert!(STACK_ROW_CAPACITY == STACK_ROW_LEN_MAX + DECODE_BUFFER_PADDING as usize);

impl FrseBlock {
    /// Decode every row of this framed block (whose row ends are `row_out_offsets`) in streaming
    /// batches of at most `STREAM_BATCH_ROWS` rows and about `STREAM_BATCH_BYTES` bytes (a batch
    /// always holds at least one row), calling `visit(row_index, row)` for each row in order.
    /// `NULL` rows decode empty; callers check validity.
    pub(super) fn for_each_row_batched(
        &self,
        row_out_offsets: &[u32],
        mut visit: impl FnMut(usize, &[u8]),
    ) {
        let row_count = self.row_count as usize;
        assert_eq!(
            row_out_offsets.len(),
            row_count + 1,
            "row_out_offsets holds the base plus one end per row"
        );
        let mut decoded_buffer = Vec::new();
        let mut batch_offsets = Vec::new();
        let mut batch_start = 0usize;
        while batch_start < row_count {
            let row_limit = (batch_start + STREAM_BATCH_ROWS).min(row_count);
            let base_offset = row_out_offsets[batch_start];
            let mut batch_end = batch_start + 1;
            while batch_end < row_limit
                && (row_out_offsets[batch_end + 1]
                    .checked_sub(base_offset)
                    .expect("row_out_offsets are monotonic by construction and wire validation")
                    as usize)
                    <= STREAM_BATCH_BYTES
            {
                batch_end += 1;
            }
            self.decode_range(
                narrow(batch_start)..narrow(batch_end),
                &mut decoded_buffer,
                &mut batch_offsets,
            )
            .expect(
                "batch_start < batch_end <= row_count, so decode_range cannot reject the range",
            );
            assert_eq!(
                batch_offsets.len(),
                batch_end - batch_start + 1,
                "decode_range writes the base plus one end per decoded row"
            );
            for local_row in 0..(batch_end - batch_start) {
                let row_start = batch_offsets[local_row] as usize;
                let row_end = batch_offsets[local_row + 1] as usize;
                visit(batch_start + local_row, &decoded_buffer[row_start..row_end]);
            }
            batch_start = batch_end;
        }
    }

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
            assert_eq!(
                decoded_len, row_len,
                "a row decodes to exactly its recorded byte length"
            );
            callback(&stack_buffer[..decoded_len])
        } else {
            // Cannot overflow: `row_len` is a `u32` difference (`config.rs` const assert).
            let mut heap_buffer = Vec::with_capacity(row_len + DECODE_BUFFER_PADDING as usize);
            self.decode_valid_row(row_id, &mut heap_buffer);
            assert_eq!(
                heap_buffer.len(),
                row_len,
                "a row decodes to exactly its recorded byte length"
            );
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
