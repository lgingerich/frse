//! Vectorized batch range decode (`decode_range`) and hoisted-SIMD late materialization
//! (`decode_indices` / `take`) plus range/selection validity-bitmap extraction.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::super::{
    AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData, raw_row_span,
    row_len,
};
use super::copy_padded_slice;
use super::framed::{
    PrefixCursor, PrefixDictionaryCursor32, PrefixDictionaryCursorGeneral, Stride8Cursor32,
    Stride8CursorGeneral, decode_symbol_tokens, dispatch_prefix_cursor,
};
use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS, MiniBlockIds,
};
use crate::codecs::radix::RadixSimdRegisters;
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::{copy_validity_indices, copy_validity_range};
use crate::util::{narrow, u64_to_usize};

/// Decode a `WholeDictionary` row range into `out` and 0-based `row_offsets`.
fn decode_whole_dictionary_range(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    row_count: usize,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) {
    let range_row_count = range.len();
    row_offsets.clear();
    row_offsets.reserve(range_row_count + 1);

    // Pass 1: exact total bytes for `range` (uses O(1) `group_out_offsets` for full groups).
    let mut total = 0usize;
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    let mut row_offset = range.start;
    while row_offset < range.end {
        let group_index = row_offset >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_offset & MINI_BLOCK_ROW_MASK;
        let group_len = (row_count - (group_index << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
        let take = (group_len - lane).min(range.end - row_offset);
        if lane == 0 && take == group_len {
            total += (group_out_offsets[group_index + 1] - group_out_offsets[group_index]) as usize;
        } else {
            match ids.group_kind(group_index) {
                GroupKind::Constant(constant_id) => {
                    total += anchors.len_of(constant_id as usize) * take;
                }
                kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                    ids.unpack_group_ids(group_index, group_len, kind, &mut group_ids);
                    for &anchor_id in &group_ids[lane..lane + take] {
                        total += anchors.len_of(anchor_id as usize);
                    }
                }
            }
        }
        row_offset += take;
    }

    // Cannot overflow: the range total is at most `u32::MAX` bytes (`config.rs`).
    let needed = total + DECODE_BUFFER_PADDING as usize;
    if out.len() < needed {
        out.resize(needed, 0);
    }

    // Pass 2: materialize bytes + 0-based offsets. `write_offset` is `u32` (bounded by `total`)
    // so the per-row offset push needs no conversion; it widens only to slice `out`.
    let mut write_offset = 0u32;
    let mut row_offset = range.start;
    while row_offset < range.end {
        let group_index = row_offset >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_offset & MINI_BLOCK_ROW_MASK;
        let group_len = (row_count - (group_index << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
        let take = (group_len - lane).min(range.end - row_offset);
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                let slice = anchors.slice(constant_id as usize);
                let len: u32 = narrow(slice.len());
                for _ in 0..take {
                    row_offsets.push(write_offset);
                    if len > 0 {
                        let position = write_offset as usize;
                        out[position..position + slice.len()].copy_from_slice(slice);
                        write_offset += len;
                    }
                }
            }
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                ids.unpack_group_ids(group_index, group_len, kind, &mut group_ids);
                for &anchor_id in &group_ids[lane..lane + take] {
                    row_offsets.push(write_offset);
                    let anchor_start = anchors.offsets[anchor_id as usize];
                    let len = anchors.offsets[anchor_id as usize + 1] - anchor_start;
                    if len > 0 {
                        copy_padded_slice(
                            &anchors.data[anchor_start as usize..],
                            len as usize,
                            &mut out[write_offset as usize..],
                        );
                        write_offset += len;
                    }
                }
            }
        }
        row_offset += take;
    }
    assert_eq!(
        write_offset as usize, total,
        "pass 2 writes exactly the bytes pass 1 counted from the same mini-block ids"
    );
    row_offsets.push(write_offset);
    out.truncate(write_offset as usize);
}

/// Decode a single framed residual row using preloaded SIMD registers (no per-row dispatch!).
///
/// Caller guarantees `residual_target.len() >= residual_len + 64`.
#[inline(always)]
fn decode_framed_residual_hoisted<S: Simd>(
    simd: S,
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    radix_registers: Option<RadixSimdRegisters<S>>,
    row_index: usize,
    residual_len: usize,
    residual_target: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw { offsets, payload } => {
            let (packed_start, packed_end) =
                raw_row_span(offsets.as_deref(), row_out_offsets, row_index);
            residual_target[..residual_len].copy_from_slice(&payload[packed_start..packed_end]);
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            let (token_start, token_end) = (
                token_offsets[row_index] as usize,
                token_offsets[row_index + 1] as usize,
            );
            if token_start != token_end {
                decode_symbol_tokens(
                    simd,
                    symbol_table,
                    payload,
                    token_start,
                    token_end,
                    residual_target,
                    residual_len,
                );
            }
        }
        ResidualData::Radix(radix) => {
            let registers = radix_registers
                .expect("preload_residual_registers loads every Radix block's registers");
            radix.decode_row_simd(
                simd,
                registers,
                row_index,
                residual_len,
                residual_target,
                true,
            );
        }
    }
}

/// Preload residual SIMD registers once for a range or index-take pass.
#[inline(always)]
fn preload_residual_registers<S: Simd>(
    simd: S,
    residuals: &ResidualData,
) -> Option<RadixSimdRegisters<S>> {
    match residuals {
        ResidualData::Radix(radix) => Some(radix.load_simd_registers(simd)),
        _ => None,
    }
}

/// Decode a contiguous row range of a `Framed` block into `out` (exact length `total`, pre-padded
/// `+64B`).
fn decode_framed_range_bytes(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    range: Range<usize>,
    out: &mut [u8],
) {
    let base = row_out_offsets[range.start] as usize;
    let total = row_out_offsets[range.end] as usize - base;
    if total == 0 {
        return;
    }

    // Fast contiguous range paths for Direct+Raw and Direct+Symbol.
    if prefix.is_none() {
        match residuals {
            ResidualData::Empty => return,
            ResidualData::Raw { payload, .. } => {
                out[..total].copy_from_slice(&payload[base..base + total]);
                return;
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let token_start = token_offsets[range.start] as usize;
                let token_end = token_offsets[range.end] as usize;
                if token_start != token_end {
                    dispatch!(Level::new(), simd => {
                        decode_symbol_tokens(
                            simd, symbol_table, payload, token_start, token_end, out, total,
                        );
                    });
                }
                return;
            }
            _ => {}
        }
    }

    dispatch!(Level::new(), simd => {
        let radix_registers = preload_residual_registers(simd, residuals);
        if let Some(frame) = prefix {
            dispatch_prefix_cursor!(simd, frame, |cursor| {
                let mut active_cursor = cursor;
                let mut target_offset = 0usize;
                for row_index in range.clone() {
                    let total_row_len = row_len(row_out_offsets, row_index);
                    if total_row_len == 0 {
                        continue;
                    }
                    let prefix_len =
                        active_cursor.write_prefix_fast(simd, row_index, &mut out[target_offset..]);
                    let residual_len = total_row_len - prefix_len;
                    if residual_len > 0 {
                        decode_framed_residual_hoisted(
                            simd,
                            residuals,
                            row_out_offsets,
                            radix_registers,
                            row_index,
                            residual_len,
                            &mut out[target_offset + prefix_len..],
                        );
                    }
                    target_offset += total_row_len;
                }
            });
        } else {
            let mut target_offset = 0usize;
            for row_index in range {
                let total_row_len = row_len(row_out_offsets, row_index);
                if total_row_len == 0 {
                    continue;
                }
                decode_framed_residual_hoisted(
                    simd,
                    residuals,
                    row_out_offsets,
                    radix_registers,
                    row_index,
                    total_row_len,
                    &mut out[target_offset..],
                );
                target_offset += total_row_len;
            }
        }
    });
}

/// Hoisted-SIMD late materialization (`take`) for a `Framed` block into `out` (pre-sized to
/// `total + 64`) using precomputed output byte offsets.
fn decode_framed_indices_bytes<F: Fn(usize) -> usize>(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    indices: &[u32],
    out_offset_at: F,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        let radix_registers = preload_residual_registers(simd, residuals);
        if let Some(frame) = prefix {
            dispatch_prefix_cursor!(simd, frame, |cursor| {
                let mut active_cursor = cursor;
                for (out_index, &row_u32) in indices.iter().enumerate() {
                    let row_index = row_u32 as usize;
                    let total_row_len = row_len(row_out_offsets, row_index);
                    if total_row_len == 0 {
                        continue;
                    }
                    let target_offset = out_offset_at(out_index);
                    let prefix_len =
                        active_cursor.write_prefix_fast(simd, row_index, &mut out[target_offset..]);
                    let residual_len = total_row_len - prefix_len;
                    if residual_len > 0 {
                        decode_framed_residual_hoisted(
                            simd,
                            residuals,
                            row_out_offsets,
                            radix_registers,
                            row_index,
                            residual_len,
                            &mut out[target_offset + prefix_len..],
                        );
                    }
                }
            });
        } else {
            for (out_index, &row_u32) in indices.iter().enumerate() {
                let row_index = row_u32 as usize;
                let total_row_len = row_len(row_out_offsets, row_index);
                if total_row_len == 0 {
                    continue;
                }
                let target_offset = out_offset_at(out_index);
                decode_framed_residual_hoisted(
                    simd,
                    residuals,
                    row_out_offsets,
                    radix_registers,
                    row_index,
                    total_row_len,
                    &mut out[target_offset..],
                );
            }
        }
    });
}

impl FrseBlock {
    // ============================================================================================
    // VECTORIZED RANGE / BATCH DECODE (`decode_range*`)
    // ============================================================================================

    /// Decode a contiguous row slice `range` (e.g. a 1024- or 2048-row engine batch) into `output`
    /// and 0-based `row_offsets` without decompressing the rest of the block.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::RangeOutOfBounds`] if
    /// `range.start > range.end` or `range.end > self.row_count()`.
    pub fn decode_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        if range.start > range.end || range.end > self.row_count {
            return Err(RowError::range_out_of_bounds(&range).into());
        }
        if range.is_empty() {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if range.start == 0 && range.end == self.row_count {
            self.decode_all(output, row_offsets);
            return Ok(());
        }
        let range = range.start as usize..range.end as usize;

        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                decode_whole_dictionary_range(
                    anchors,
                    ids,
                    group_out_offsets,
                    self.row_count as usize,
                    range,
                    output,
                    row_offsets,
                );
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let base = row_out_offsets[range.start];
                let total = (row_out_offsets[range.end] - base) as usize;
                row_offsets.clear();
                row_offsets.reserve(range.len() + 1);
                for &offset in &row_out_offsets[range.start..=range.end] {
                    row_offsets.push(offset - base);
                }
                let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING as usize) else {
                    return Err(CodecError::OffsetOverflow {
                        detail: "decoded byte length exceeds u32::MAX",
                    });
                };
                if output.len() < needed {
                    output.resize(needed, 0);
                }
                decode_framed_range_bytes(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    range,
                    output,
                );
                output.truncate(total);
            }
        }
        Ok(())
    }

    /// Extract the LSB-first validity bitmap for `range` into `output`.
    ///
    /// Returns `Ok(true)` if the slice contains at least one `NULL` (writing `ceil(range.len()/8)`
    /// bytes to `output`), or `Ok(false)` if all rows in `range` are non-null (clearing `output`).
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::RangeOutOfBounds`] if `range` is reversed
    /// or ends past `self.row_count()`.
    pub fn copy_validity_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        if range.start > range.end || range.end > self.row_count {
            return Err(RowError::range_out_of_bounds(&range).into());
        }
        Ok(copy_validity_range(
            self.validity.as_deref(),
            range.start as usize..range.end as usize,
            output,
        ))
    }

    // ============================================================================================
    // VECTORIZED LATE MATERIALIZATION (`decode_indices*` / `take`)
    // ============================================================================================

    /// Vectorized late materialization (`take`): decode an arbitrary selection vector `indices`
    /// (sorted, unsorted, or containing duplicates) into `output` and 0-based `row_offsets`,
    /// hoisting SIMD dispatch, LUT registers, and prefix cursors **once** across the entire batch.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::IdOutOfBounds`] if any index
    /// `>= self.row_count()`, or [`CodecError::OffsetOverflow`] if the materialized output exceeds
    /// `u32::MAX` bytes.
    pub fn decode_indices(
        &self,
        indices: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        // Pass 1 validates every index and the total length without touching the caller's
        // buffers, so an error leaves them unchanged.
        let mut total_u64 = 0u64;
        for &row_u32 in indices {
            if row_u32 >= self.row_count {
                return Err(RowError::id_out_of_bounds(row_u32).into());
            }
            total_u64 += self.row_byte_len(row_u32 as usize) as u64;
            if total_u64 > u64::from(u32::MAX) {
                return Err(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                });
            }
        }

        row_offsets.clear();
        row_offsets.reserve(indices.len() + 1);
        row_offsets.push(0);
        let mut running_offset = 0u32;
        for &row_u32 in indices {
            // Cannot overflow: pass 1 bounded the sum of these lengths by `u32::MAX`.
            running_offset += narrow::<u32, _>(self.row_byte_len(row_u32 as usize));
            row_offsets.push(running_offset);
        }
        if indices.is_empty() {
            output.clear();
            return Ok(());
        }

        let total = u64_to_usize(total_u64);
        if total == 0 {
            output.clear();
            return Ok(());
        }
        let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING as usize) else {
            return Err(CodecError::OffsetOverflow {
                detail: "decoded byte length exceeds u32::MAX",
            });
        };
        if output.len() < needed {
            output.resize(needed, 0);
        }

        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                for (out_index, &row_u32) in indices.iter().enumerate() {
                    let anchor_id = ids.get(row_u32 as usize) as usize;
                    let anchor_start = anchors.offsets[anchor_id] as usize;
                    let len = anchors.offsets[anchor_id + 1] as usize - anchor_start;
                    if len > 0 {
                        let target_offset = row_offsets[out_index] as usize;
                        copy_padded_slice(
                            &anchors.data[anchor_start..],
                            len,
                            &mut output[target_offset..],
                        );
                    }
                }
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                decode_framed_indices_bytes(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    indices,
                    |out_index| row_offsets[out_index] as usize,
                    output,
                );
            }
        }
        output.truncate(total);
        Ok(())
    }

    /// Extract the LSB-first validity bitmap for a selection vector `indices` into `output`.
    ///
    /// Returns `Ok(true)` if any selected row is `NULL`, or `Ok(false)` if all selected rows are
    /// valid (clearing `output`).
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::IdOutOfBounds`] if any index
    /// `>= self.row_count()`.
    pub fn copy_validity_indices(
        &self,
        indices: &[u32],
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        for &row_u32 in indices {
            if row_u32 >= self.row_count {
                return Err(RowError::id_out_of_bounds(row_u32).into());
            }
        }
        Ok(copy_validity_indices(
            self.validity.as_deref(),
            self.row_count as usize,
            indices,
            output,
        ))
    }
}
