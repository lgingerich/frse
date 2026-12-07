//! Vectorized batch range decode (`decode_range`) and hoisted-SIMD late materialization
//! (`decode_indices` / `take`) plus range/selection validity-bitmap extraction.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::super::{BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData, row_len};
use super::framed::{
    PrefixCursor, PrefixDictionaryCursor32, PrefixDictionaryCursorGeneral, Stride8Cursor32,
    Stride8CursorGeneral, decode_symbol_tokens, dispatch_prefix_cursor, dispatch_residual_decoder,
};
use super::{WholeDictionaryRows, copy_padded_slice};
use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::{copy_validity_indices, copy_validity_range};
use crate::util::{narrow, u64_to_usize};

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
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a bad range returns an error).
    pub(in crate::block) fn decode_range_impl(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        RowError::check_range(&range, self.row_count)?;
        if range.is_empty() {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if range.start == 0 && range.end == self.row_count {
            self.decode_all_impl(output, row_offsets, None);
            return Ok(());
        }
        let row_range = range.start as usize..range.end as usize;

        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                let rows = WholeDictionaryRows {
                    anchors,
                    ids,
                    group_out_offsets,
                    row_count: self.row_count,
                };
                decode_whole_dictionary_range(rows, row_range, output, row_offsets);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let base = row_out_offsets[row_range.start];
                assert!(
                    base <= row_out_offsets[row_range.end],
                    "row_out_offsets ascend: encode and parse build them as prefix sums"
                );
                let total = (row_out_offsets[row_range.end] - base) as usize;
                row_offsets.clear();
                row_offsets.reserve(row_range.len() + 1);
                for &offset in &row_out_offsets[row_range.start..=row_range.end] {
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
                    row_range,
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
    pub(in crate::block) fn copy_validity_range_impl(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        RowError::check_range(&range, self.row_count)?;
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
    pub(in crate::block) fn decode_indices_impl(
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
                    let anchor_start = anchors.byte_offsets[anchor_id] as usize;
                    let len = anchors.byte_offsets[anchor_id + 1] as usize - anchor_start;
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
                    row_offsets,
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
    pub(in crate::block) fn copy_validity_indices_impl(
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

/// Decode a `WholeDictionary` row range into `out` and 0-based `row_offsets`.
fn decode_whole_dictionary_range(
    rows: WholeDictionaryRows<'_>,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) {
    let WholeDictionaryRows { anchors, ids, .. } = rows;
    let row_count = rows.row_count as usize;
    assert!(
        range.end <= row_count,
        "decode_range rejects ranges past row_count before decoding"
    );
    let range_row_count = range.len();
    row_offsets.clear();
    row_offsets.reserve(range_row_count + 1);

    // Pass 1: exact total bytes for `range` (uses O(1) `group_out_offsets` for full groups).
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    let total = decode_whole_dictionary_range_total(rows, range.clone(), &mut group_ids);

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
                    let anchor_start = anchors.byte_offsets[anchor_id as usize];
                    let len = anchors.byte_offsets[anchor_id as usize + 1] - anchor_start;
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
    assert_eq!(
        row_offsets.len(),
        range_row_count + 1,
        "one 0-based offset per range row plus the end"
    );
    out.truncate(write_offset as usize);
}

/// Decoded byte length of the `WholeDictionary` rows in `range`: full groups read
/// `group_out_offsets`, partial groups sum their rows' anchor lengths.
fn decode_whole_dictionary_range_total(
    rows: WholeDictionaryRows<'_>,
    range: Range<usize>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> usize {
    let WholeDictionaryRows {
        anchors,
        ids,
        group_out_offsets,
        ..
    } = rows;
    let row_count = rows.row_count as usize;
    let mut total = 0usize;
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
                    ids.unpack_group_ids(group_index, group_len, kind, group_ids);
                    for &anchor_id in &group_ids[lane..lane + take] {
                        total += anchors.len_of(anchor_id as usize);
                    }
                }
            }
        }
        row_offset += take;
    }
    total
}

/// Decode `rows` (`(row_index, output byte offset)` pairs) of a `Framed` block into `out` with one
/// hoisted [`PrefixCursor`] and the per-kind `decode_residual` from
/// [`dispatch_residual_decoder`], so the row loop never dispatches per row.
///
/// Caller guarantees every row's output slice keeps `+64B` of slack in `out`.
#[inline(always)]
fn decode_framed_rows<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    rows: impl Iterator<Item = (usize, usize)>,
    out: &mut [u8],
    mut decode_residual: impl FnMut(usize, usize, &mut [u8]),
) {
    if let Some(frame) = prefix {
        dispatch_prefix_cursor!(simd, frame, |cursor| {
            let mut active_cursor = cursor;
            for (row_index, target_offset) in rows {
                let total_row_len = row_len(row_out_offsets, row_index);
                if total_row_len == 0 {
                    continue;
                }
                let prefix_len =
                    active_cursor.write_prefix_fast(simd, row_index, &mut out[target_offset..]);
                let residual_len = total_row_len - prefix_len;
                if residual_len > 0 {
                    decode_residual(
                        row_index,
                        residual_len,
                        &mut out[target_offset + prefix_len..],
                    );
                }
            }
        });
    } else {
        for (row_index, target_offset) in rows {
            let total_row_len = row_len(row_out_offsets, row_index);
            if total_row_len > 0 {
                decode_residual(row_index, total_row_len, &mut out[target_offset..]);
            }
        }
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
    assert!(
        out.len() >= total + DECODE_BUFFER_PADDING as usize,
        "decode_range sizes out to the range total plus padding for SIMD tail stores"
    );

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
                            simd, symbol_table, payload, token_start..token_end, out, total,
                        );
                    });
                }
                return;
            }
            ResidualData::Radix(_) => {}
        }
    }

    dispatch!(Level::new(), simd => {
        dispatch_residual_decoder!(
            simd,
            residuals,
            row_out_offsets,
            crate::block::radix_residual::ExceptionRows::CopyInline,
            |decode_residual| {
            let rows = range
                .clone()
                .map(|row_index| (row_index, row_out_offsets[row_index] as usize - base));
            decode_framed_rows(simd, prefix, row_out_offsets, rows, out, decode_residual);
        });
    });
}

/// Hoisted-SIMD late materialization (`take`) for a `Framed` block into `out` (pre-sized to
/// `total + 64`): row `indices[i]` lands at output byte offset `out_offsets[i]`.
fn decode_framed_indices_bytes(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    indices: &[u32],
    out_offsets: &[u32],
    out: &mut [u8],
) {
    assert_eq!(
        out_offsets.len(),
        indices.len() + 1,
        "decode_indices writes one output offset per index plus the end"
    );
    assert!(
        out.len() >= out_offsets[indices.len()] as usize + DECODE_BUFFER_PADDING as usize,
        "decode_indices sizes out to the selection total plus padding for SIMD tail stores"
    );
    dispatch!(Level::new(), simd => {
        dispatch_residual_decoder!(
            simd,
            residuals,
            row_out_offsets,
            crate::block::radix_residual::ExceptionRows::CopyInline,
            |decode_residual| {
            let rows = indices
                .iter()
                .zip(out_offsets)
                .map(|(&row_index, &out_offset)| (row_index as usize, out_offset as usize));
            decode_framed_rows(simd, prefix, row_out_offsets, rows, out, decode_residual);
        });
    });
}
