//! Compressed-domain query execution, block-level pruning, and batch hashing directly over
//! [`FrseBlock`] without materializing full columns.
//!
//! Submodules:
//! - [`scalar`]: Single-row SQL-nullable predicates (`byte_len`, `eq`, `ne`, `row_eq`,
//!   `starts_with`, `ends_with`, `compare_bound`, `lt`, `le`, `gt`, `ge`, `compare_rows`,
//!   `contains`) and batch hashing (`hash_all_with`).
//! - [`filter`]: Vectorized 64-bit bitmap filters with selection-mask pushdown (`selection_mask`)
//!   and SQL three-valued `NULL` semantics across equality, inequality, range, `BETWEEN`, `IN`,
//!   prefix, suffix, substring, ASCII case-insensitive, `IS NULL` / `IS NOT NULL`, and generic
//!   predicate pushdown.
//! - [`prune`]: Block-level zone-map (`value_min`, `value_max`) and radix alphabet/skeleton
//!   pruning (`might_contain`, `might_contain_range`, `might_contain_prefix`,
//!   `might_contain_substring`).

mod filter;
pub(in crate::block) mod prune;
mod scalar;

pub use filter::InSet;

use std::cell::Cell;
use std::ops::Range;

use super::{BlockData, FrseBlock, ResidualData, decode::decode_framed};
use crate::config::{DECODE_BUFFER_PADDING, STREAM_BATCH_BYTES, STREAM_BATCH_ROWS};
use crate::util::scratch::{QueryScratch, with_query_scratch};

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
pub(super) const STACK_ROW_CAPACITY: usize = 256 + DECODE_BUFFER_PADDING as usize;
pub(super) const STACK_ROW_LEN_MAX: usize = STACK_ROW_CAPACITY - DECODE_BUFFER_PADDING as usize;

const _: () = assert!(STACK_ROW_LEN_MAX > 0);
const _: () = assert!(STACK_ROW_CAPACITY == STACK_ROW_LEN_MAX + DECODE_BUFFER_PADDING as usize);

impl FrseBlock {
    /// Decode this framed block in streaming batches of at most `STREAM_BATCH_ROWS` rows and about
    /// `STREAM_BATCH_BYTES` bytes (a batch always holds at least one row), invoking
    /// `visit(batch_range, batch_byte_base, batch_bytes)` for each batch. For `Direct + Raw`,
    /// yields the entire block in a single zero-copy call.
    #[inline]
    pub(super) fn for_each_decoded_batch(
        &self,
        row_out_offsets: &[u32],
        mut visit: impl FnMut(Range<usize>, usize, &[u8]),
    ) {
        let row_count = self.row_count as usize;
        assert_eq!(
            row_out_offsets.len(),
            row_count + 1,
            "row_out_offsets holds the base plus one end per row"
        );
        if row_count == 0 {
            return;
        }
        let BlockData::Framed {
            prefix, residuals, ..
        } = &self.data
        else {
            unreachable!("for_each_decoded_batch is only called on BlockData::Framed");
        };
        if prefix.is_none()
            && let ResidualData::Raw {
                byte_offsets,
                payload,
            } = residuals
        {
            assert!(
                byte_offsets.is_none(),
                "Direct Raw rows are stored back to back, so row_out_offsets index the payload"
            );
            visit(0..row_count, 0, payload);
            return;
        }
        with_query_scratch(
            |scratch| &scratch.batch_bytes,
            |decoded_buffer| {
                let mut batch_start = 0usize;
                while batch_start < row_count {
                    let batch_end = stream_batch_end(row_out_offsets, batch_start, row_count);
                    let batch_byte_base = row_out_offsets[batch_start] as usize;
                    let batch_total = row_out_offsets[batch_end] as usize - batch_byte_base;
                    if batch_total > 0 {
                        let needed = batch_total + DECODE_BUFFER_PADDING as usize;
                        if decoded_buffer.len() < needed {
                            decoded_buffer.resize(needed, 0);
                        }
                        decode_framed(
                            prefix.as_ref(),
                            row_out_offsets,
                            residuals,
                            batch_start..batch_end,
                            &mut decoded_buffer[..needed],
                            None,
                        );
                    }
                    visit(
                        batch_start..batch_end,
                        batch_byte_base,
                        &decoded_buffer[..batch_total],
                    );
                    batch_start = batch_end;
                }
            },
        );
    }

    /// Decode every row of this framed block (whose row ends are `row_out_offsets`) in streaming
    /// batches of at most `STREAM_BATCH_ROWS` rows and about `STREAM_BATCH_BYTES` bytes (a batch
    /// always holds at least one row), calling `visit(row_index, row)` for each row in order.
    /// `NULL` rows decode empty; callers check validity.
    #[inline]
    pub(super) fn for_each_row_batched(
        &self,
        row_out_offsets: &[u32],
        mut visit: impl FnMut(usize, &[u8]),
    ) {
        self.for_each_decoded_batch(
            row_out_offsets,
            |batch_range, batch_byte_base, batch_bytes| {
                let starts = &row_out_offsets[batch_range.start..batch_range.end];
                let ends = &row_out_offsets[batch_range.start + 1..=batch_range.end];
                for (offset_in_batch, (&start, &end)) in starts.iter().zip(ends).enumerate() {
                    let row_start = start as usize - batch_byte_base;
                    let row_end = end as usize - batch_byte_base;
                    visit(
                        batch_range.start + offset_in_batch,
                        &batch_bytes[row_start..row_end],
                    );
                }
            },
        );
    }

    /// Decode a known-valid `row_id` into a stack buffer for rows `<= 256B`, or into the reused
    /// thread-local `ROW_SCRATCH` for longer rows (zero heap allocation once it has grown).
    ///
    /// Caller must ensure `row_id < self.row_count()` and `self.is_valid(row_id)`.
    #[inline]
    pub(super) fn with_decoded_valid_row<R>(
        &self,
        row_id: usize,
        callback: impl FnOnce(&[u8]) -> R,
    ) -> R {
        self.with_decoded_valid_row_in(|scratch| &scratch.row, row_id, callback)
    }

    /// [`Self::with_decoded_valid_row`] for two rows at once; the second long row decodes into
    /// its own slot, since the first may hold `QueryScratch::row`.
    ///
    /// Caller must ensure both rows are in bounds and valid.
    #[inline]
    pub(super) fn with_decoded_valid_row_pair<R>(
        &self,
        left_row_id: usize,
        right_row_id: usize,
        callback: impl FnOnce(&[u8], &[u8]) -> R,
    ) -> R {
        self.with_decoded_valid_row(left_row_id, |left_row| {
            self.with_decoded_valid_row_in(
                |scratch| &scratch.pair_row,
                right_row_id,
                |right_row| callback(left_row, right_row),
            )
        })
    }

    #[inline]
    fn with_decoded_valid_row_in<R>(
        &self,
        long_row_slot: fn(&QueryScratch) -> &Cell<Vec<u8>>,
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
            return callback(&stack_buffer[..decoded_len]);
        }
        self.with_decoded_long_row(long_row_slot, row_id, row_len, callback)
    }

    /// The long-row path of [`Self::with_decoded_valid_row_in`], kept out of line: inlining the
    /// thread-local slot access into per-row filter loops cost prefix-frame `eq` and `lt` 4-7%.
    #[cold]
    #[inline(never)]
    fn with_decoded_long_row<R>(
        &self,
        long_row_slot: fn(&QueryScratch) -> &Cell<Vec<u8>>,
        row_id: usize,
        row_len: usize,
        callback: impl FnOnce(&[u8]) -> R,
    ) -> R {
        with_query_scratch(long_row_slot, |heap_buffer| {
            // Cannot overflow: `row_len` is a `u32` difference (`config.rs` const assert).
            let needed_capacity = row_len + DECODE_BUFFER_PADDING as usize;
            if heap_buffer.len() < needed_capacity {
                heap_buffer.resize(needed_capacity, 0);
            }
            let decoded_len = self.decode_valid_row_into_slice(row_id, heap_buffer);
            assert_eq!(
                decoded_len, row_len,
                "a row decodes to exactly its recorded byte length"
            );
            callback(&heap_buffer[..decoded_len])
        })
    }
}

/// End of the streaming batch that starts at `batch_start`: at most `STREAM_BATCH_ROWS` rows and
/// about `STREAM_BATCH_BYTES` bytes, and always at least one row.
#[inline]
fn stream_batch_end(row_out_offsets: &[u32], batch_start: usize, row_count: usize) -> usize {
    let row_limit = (batch_start + STREAM_BATCH_ROWS).min(row_count);
    let base_offset = row_out_offsets[batch_start];
    if (row_out_offsets[row_limit] - base_offset) as usize <= STREAM_BATCH_BYTES {
        return row_limit;
    }
    let candidates = &row_out_offsets[batch_start + 1..=row_limit];
    let fit = candidates.partition_point(|&end| (end - base_offset) as usize <= STREAM_BATCH_BYTES);
    batch_start + fit.max(1)
}
