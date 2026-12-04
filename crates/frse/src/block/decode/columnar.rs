//! Vectorized batch range decode (`decode_range`) and hoisted-SIMD late materialization
//! (`decode_indices` / `take`) plus range/selection validity-bitmap extraction.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::super::{
    AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData, raw_row_span,
    row_len, skeleton_row_span,
};
use super::copy_padded_slice;
use super::framed::{
    PrefixCursor, PrefixDictionaryCursor32, PrefixDictionaryCursorGeneral, Stride8Cursor32,
    Stride8CursorGeneral, decode_symbol_tokens, dispatch_prefix_cursor,
};
use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS, MiniBlockIds,
};
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_simd,
    decode_radix64_simd,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::{copy_validity_indices, copy_validity_range};

/// Decode a `WholeDictionary` row range into `out` and 0-based `row_offsets`.
fn decode_whole_dictionary_range(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    num_rows: usize,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> usize {
    let row_count = range.len();
    row_offsets.clear();
    row_offsets.reserve(row_count + 1);

    // Pass 1: exact total bytes for `range` (uses O(1) `group_out_offsets` for full groups).
    let mut total = 0usize;
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    let mut row_pos = range.start;
    while row_pos < range.end {
        let group_idx = row_pos >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_pos & MINI_BLOCK_ROW_MASK;
        let group_len = (num_rows - (group_idx << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
        let take = (group_len - lane).min(range.end - row_pos);
        if lane == 0 && take == group_len {
            total += (group_out_offsets[group_idx + 1] - group_out_offsets[group_idx]) as usize;
        } else {
            match ids.group_kind(group_idx) {
                GroupKind::Constant(const_id) => {
                    total += anchors.len_of(const_id as usize) * take;
                }
                kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                    match kind {
                        GroupKind::Packed => ids.unpack_group(group_idx, group_len, &mut group_ids),
                        GroupKind::Sparse { base_id, exc_mask } => {
                            ids.unpack_sparse_group(
                                group_idx,
                                group_len,
                                base_id,
                                exc_mask,
                                &mut group_ids,
                            );
                        }
                        GroupKind::Constant(_) => unreachable!(),
                    }
                    for &anchor_id in &group_ids[lane..lane + take] {
                        total += anchors.len_of(anchor_id as usize);
                    }
                }
            }
        }
        row_pos += take;
    }

    let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING) else {
        panic!("decoded range buffer length overflow");
    };
    if out.len() < needed {
        out.resize(needed, 0);
    }

    // Pass 2: materialize bytes + 0-based offsets.
    let mut write_pos = 0usize;
    let mut row_pos = range.start;
    while row_pos < range.end {
        let group_idx = row_pos >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_pos & MINI_BLOCK_ROW_MASK;
        let group_len = (num_rows - (group_idx << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
        let take = (group_len - lane).min(range.end - row_pos);
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) => {
                let slice = anchors.slice(const_id as usize);
                let len = slice.len();
                for _ in 0..take {
                    row_offsets.push(write_pos as u32);
                    if len > 0 {
                        out[write_pos..write_pos + len].copy_from_slice(slice);
                        write_pos += len;
                    }
                }
            }
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                match kind {
                    GroupKind::Packed => ids.unpack_group(group_idx, group_len, &mut group_ids),
                    GroupKind::Sparse { base_id, exc_mask } => {
                        ids.unpack_sparse_group(
                            group_idx,
                            group_len,
                            base_id,
                            exc_mask,
                            &mut group_ids,
                        );
                    }
                    GroupKind::Constant(_) => unreachable!(),
                }
                for &anchor_id in &group_ids[lane..lane + take] {
                    row_offsets.push(write_pos as u32);
                    let anchor_start = anchors.offsets[anchor_id as usize] as usize;
                    let len = anchors.offsets[anchor_id as usize + 1] as usize - anchor_start;
                    if len > 0 {
                        copy_padded_slice(
                            &anchors.data[anchor_start..],
                            len,
                            &mut out[write_pos..],
                        );
                        write_pos += len;
                    }
                }
            }
        }
        row_pos += take;
    }
    row_offsets.push(write_pos as u32);
    out.truncate(write_pos);
    write_pos
}

/// Decode a single framed residual row using preloaded SIMD registers (no per-row dispatch!).
///
/// Caller guarantees `residual_dst.len() >= residual_len + 64`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_framed_residual_hoisted<S: Simd>(
    simd: S,
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    nibble_regs: Option<NibbleSimdRegisters<S>>,
    skeleton_regs: Option<SkeletonSimdRegisters<S>>,
    radix64_regs: Option<Radix64SimdRegisters<S>>,
    skeleton_packed_len: usize,
    row_idx: usize,
    residual_len: usize,
    residual_dst: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw { offsets, payload } => {
            let (packed_start, packed_end) =
                raw_row_span(offsets.as_deref(), row_out_offsets, row_idx);
            residual_dst[..residual_len].copy_from_slice(&payload[packed_start..packed_end]);
        }
        ResidualData::Symbol {
            dict,
            offsets,
            payload,
        } => {
            let (token_start, token_end) =
                (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
            if token_start != token_end {
                decode_symbol_tokens(
                    simd,
                    dict,
                    payload,
                    token_start,
                    token_end,
                    residual_dst,
                    residual_len,
                );
            }
        }
        ResidualData::Nibble16 {
            alphabet,
            offsets,
            payload,
            exceptions,
        } => {
            let (packed_start, packed_end) =
                (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
            if packed_start < packed_end {
                let Some(regs) = nibble_regs else {
                    unreachable!()
                };
                decode_nibble16_simd(
                    simd,
                    &payload[packed_start..],
                    residual_len,
                    regs,
                    alphabet,
                    residual_dst,
                );
            } else if let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_idx)) {
                residual_dst[..raw.len()].copy_from_slice(raw);
            }
        }
        ResidualData::SkeletonNibble16 {
            alphabet,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
            let (packed_start, packed_end) =
                skeleton_row_span(offsets.as_deref(), skeleton_packed_len, row_idx);
            if packed_start < packed_end {
                let (Some(nib_regs), Some(skel_regs)) = (nibble_regs, skeleton_regs) else {
                    unreachable!()
                };
                skeleton.decode_row_simd(
                    simd,
                    &payload[packed_start..],
                    nib_regs,
                    skel_regs,
                    alphabet,
                    residual_dst,
                );
            } else if let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_idx)) {
                residual_dst[..raw.len()].copy_from_slice(raw);
            } else if skeleton_packed_len == 0 && residual_len == usize::from(skeleton.total_len) {
                let total_len = usize::from(skeleton.total_len);
                residual_dst[..total_len].copy_from_slice(&skeleton.template_bytes[..total_len]);
            }
        }
        ResidualData::Radix64 {
            alphabet,
            offsets,
            payload,
            exceptions,
        } => {
            let (packed_start, packed_end) =
                (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
            if packed_start < packed_end {
                let Some(regs) = radix64_regs else {
                    unreachable!()
                };
                decode_radix64_simd(
                    simd,
                    &payload[packed_start..],
                    packed_end - packed_start,
                    residual_len,
                    regs,
                    alphabet,
                    residual_dst,
                );
            } else if let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_idx)) {
                residual_dst[..raw.len()].copy_from_slice(raw);
            }
        }
    }
}

type PreloadedResidualRegisters<S> = (
    Option<NibbleSimdRegisters<S>>,
    Option<SkeletonSimdRegisters<S>>,
    Option<Radix64SimdRegisters<S>>,
    usize,
);

/// Preload residual SIMD registers once for a range or index-take pass.
#[inline(always)]
fn preload_residual_registers<S: Simd>(
    simd: S,
    residuals: &ResidualData,
) -> PreloadedResidualRegisters<S> {
    let nibble_regs = match residuals {
        ResidualData::Nibble16 { alphabet, .. }
        | ResidualData::SkeletonNibble16 { alphabet, .. } => {
            Some(NibbleSimdRegisters::load(simd, alphabet))
        }
        _ => None,
    };
    let skeleton_regs = match residuals {
        ResidualData::SkeletonNibble16 { skeleton, .. } => {
            Some(SkeletonSimdRegisters::load(simd, skeleton))
        }
        _ => None,
    };
    let radix64_regs = match residuals {
        ResidualData::Radix64 { alphabet, .. } => Some(Radix64SimdRegisters::load(simd, alphabet)),
        _ => None,
    };
    let skeleton_packed_len = match residuals {
        ResidualData::SkeletonNibble16 { skeleton, .. } => {
            usize::from(skeleton.var_len).div_ceil(2)
        }
        _ => 0,
    };
    (
        nibble_regs,
        skeleton_regs,
        radix64_regs,
        skeleton_packed_len,
    )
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

    // Fast contiguous range paths for Direct+Raw and Direct+Sym.
    if prefix.is_none() {
        match residuals {
            ResidualData::Empty => return,
            ResidualData::Raw { payload, .. } => {
                out[..total].copy_from_slice(&payload[base..base + total]);
                return;
            }
            ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } => {
                let token_start = offsets[range.start] as usize;
                let token_end = offsets[range.end] as usize;
                if token_start != token_end {
                    dispatch!(Level::new(), simd => {
                        decode_symbol_tokens(simd, dict, payload, token_start, token_end, out, total);
                    });
                }
                return;
            }
            _ => {}
        }
    }

    dispatch!(Level::new(), simd => {
        let (nibble_regs, skeleton_regs, radix64_regs, skeleton_packed_len) =
            preload_residual_registers(simd, residuals);
        if let Some(frame) = prefix {
            dispatch_prefix_cursor!(simd, frame, |cursor| {
                let mut active_cursor = cursor;
                let mut dst_pos = 0usize;
                for row_idx in range.clone() {
                    let total_row_len = row_len(row_out_offsets, row_idx);
                    if total_row_len == 0 {
                        continue;
                    }
                    let prefix_len = active_cursor.write_prefix_fast(simd, row_idx, &mut out[dst_pos..]);
                    let residual_len = total_row_len - prefix_len;
                    if residual_len > 0 {
                        decode_framed_residual_hoisted(
                            simd,
                            residuals,
                            row_out_offsets,
                            nibble_regs,
                            skeleton_regs,
                            radix64_regs,
                            skeleton_packed_len,
                            row_idx,
                            residual_len,
                            &mut out[dst_pos + prefix_len..],
                        );
                    }
                    dst_pos += total_row_len;
                }
            });
        } else {
            let mut dst_pos = 0usize;
            for row_idx in range {
                let total_row_len = row_len(row_out_offsets, row_idx);
                if total_row_len == 0 {
                    continue;
                }
                decode_framed_residual_hoisted(
                    simd,
                    residuals,
                    row_out_offsets,
                    nibble_regs,
                    skeleton_regs,
                    radix64_regs,
                    skeleton_packed_len,
                    row_idx,
                    total_row_len,
                    &mut out[dst_pos..],
                );
                dst_pos += total_row_len;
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
    out_pos_at: F,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        let (nibble_regs, skeleton_regs, radix64_regs, skeleton_packed_len) =
            preload_residual_registers(simd, residuals);
        if let Some(frame) = prefix {
            dispatch_prefix_cursor!(simd, frame, |cursor| {
                let mut active_cursor = cursor;
                for (out_idx, &row_u32) in indices.iter().enumerate() {
                    let row_idx = row_u32 as usize;
                    let total_row_len = row_len(row_out_offsets, row_idx);
                    if total_row_len == 0 {
                        continue;
                    }
                    let dst_pos = out_pos_at(out_idx);
                    let prefix_len = active_cursor.write_prefix_fast(simd, row_idx, &mut out[dst_pos..]);
                    let residual_len = total_row_len - prefix_len;
                    if residual_len > 0 {
                        decode_framed_residual_hoisted(
                            simd,
                            residuals,
                            row_out_offsets,
                            nibble_regs,
                            skeleton_regs,
                            radix64_regs,
                            skeleton_packed_len,
                            row_idx,
                            residual_len,
                            &mut out[dst_pos + prefix_len..],
                        );
                    }
                }
            });
        } else {
            for (out_idx, &row_u32) in indices.iter().enumerate() {
                let row_idx = row_u32 as usize;
                let total_row_len = row_len(row_out_offsets, row_idx);
                if total_row_len == 0 {
                    continue;
                }
                let dst_pos = out_pos_at(out_idx);
                decode_framed_residual_hoisted(
                    simd,
                    residuals,
                    row_out_offsets,
                    nibble_regs,
                    skeleton_regs,
                    radix64_regs,
                    skeleton_packed_len,
                    row_idx,
                    total_row_len,
                    &mut out[dst_pos..],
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
    /// Returns [`CodecError::Row`] wrapping [`RowError::OutOfBounds`] if `range.start > range.end` or
    /// `range.end > self.row_count()`.
    pub fn decode_range(
        &self,
        range: Range<usize>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        if range.start > range.end || range.end > self.num_rows {
            return Err(RowError::out_of_bounds(range.end.max(range.start)).into());
        }
        if range.is_empty() {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if range.start == 0 && range.end == self.num_rows {
            self.decode_all(output, row_offsets);
            return Ok(());
        }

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
                    self.num_rows,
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
                let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING) else {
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
    /// Returns [`CodecError::Row`] wrapping [`RowError::OutOfBounds`] if `range` is output of bounds.
    pub fn copy_validity_range(
        &self,
        range: Range<usize>,
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        if range.start > range.end || range.end > self.num_rows {
            return Err(RowError::out_of_bounds(range.end.max(range.start)).into());
        }
        Ok(copy_validity_range(self.validity.as_deref(), range, output))
    }

    // ============================================================================================
    // VECTORIZED LATE MATERIALIZATION (`decode_indices*` / `take`)
    // ============================================================================================

    /// Vectorized late materialization (`take`): decode an arbitrary selection vector `indices`
    /// (sorted, unsorted, or containing duplicates) into `output` and 0-based `row_offsets`,
    /// hoisting SIMD dispatch, LUT registers, and prefix cursors **once** across the entire batch.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::OutOfBounds`] if any index `>= self.row_count()`, or
    /// [`CodecError::OffsetOverflow`] if the materialized output exceeds `u32::MAX` bytes.
    pub fn decode_indices(
        &self,
        indices: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        row_offsets.clear();
        row_offsets.reserve(indices.len() + 1);
        row_offsets.push(0);
        if indices.is_empty() {
            output.clear();
            return Ok(());
        }

        let mut total_u64 = 0u64;
        for &row_u32 in indices {
            let row_idx = row_u32 as usize;
            if row_idx >= self.num_rows {
                return Err(RowError::out_of_bounds(row_idx).into());
            }
            let len = self.row_byte_len(row_idx) as u64;
            total_u64 = total_u64
                .checked_add(len)
                .ok_or(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                })?;
            if total_u64 > u32::MAX as u64 {
                return Err(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                });
            }
            row_offsets.push(total_u64 as u32);
        }

        let total = total_u64 as usize;
        if total == 0 {
            output.clear();
            return Ok(());
        }
        let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING) else {
            return Err(CodecError::OffsetOverflow {
                detail: "decoded byte length exceeds u32::MAX",
            });
        };
        if output.len() < needed {
            output.resize(needed, 0);
        }

        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                for (out_idx, &row_u32) in indices.iter().enumerate() {
                    let anchor_id = ids.get(row_u32 as usize) as usize;
                    let anchor_start = anchors.offsets[anchor_id] as usize;
                    let len = anchors.offsets[anchor_id + 1] as usize - anchor_start;
                    if len > 0 {
                        let dst_pos = row_offsets[out_idx] as usize;
                        copy_padded_slice(
                            &anchors.data[anchor_start..],
                            len,
                            &mut output[dst_pos..],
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
                    |out_idx| row_offsets[out_idx] as usize,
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
    /// Returns [`CodecError::Row`] wrapping [`RowError::OutOfBounds`] if any index `>= self.row_count()`.
    pub fn copy_validity_indices(
        &self,
        indices: &[u32],
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        for &row_u32 in indices {
            let row_idx = row_u32 as usize;
            if row_idx >= self.num_rows {
                return Err(RowError::out_of_bounds(row_idx).into());
            }
        }
        Ok(copy_validity_indices(
            self.validity.as_deref(),
            indices,
            output,
        ))
    }
}
