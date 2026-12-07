//! Vectorized batch range decode (`decode_range`) and hoisted-SIMD late materialization
//! (`decode_indices` / `take`) plus range/selection validity-bitmap extraction.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::super::{BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData, row_len};
use super::framed::{
    PrefixCursor, PrefixDecodeScratchSlot, PrefixDictionaryCursor32, PrefixDictionaryCursorGeneral,
    Stride8Cursor32, Stride8CursorGeneral, decode_symbol_tokens, dispatch_prefix_cursor,
    dispatch_residual_decoder,
};
use super::{WholeDictionaryRows, copy_padded_slice, split_quarters};
use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::{
    BITMAP_WORD_BITS, copy_validity_indices, copy_validity_mask, copy_validity_range,
    word_tail_mask,
};
use crate::util::scratch::with_query_scratch;
use crate::util::{narrow, u64_to_usize};

const _: () = assert!(MINI_BLOCK_ROWS == BITMAP_WORD_BITS);

/// Minimum number of gathered rows before [`decode_framed_indices_bytes`] splits into four
/// interleaved ILP quarters (8 rows per quarter).
const INDICES_QUARTER_ROWS_MIN: usize = 32;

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
        if indices.is_empty() {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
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
                if decode_whole_dictionary_indices(rows, indices, output, row_offsets)? {
                    self.decode_all_impl(output, row_offsets, None);
                }
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let framed = FramedRows {
                    prefix: prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    row_count: self.row_count,
                };
                if decode_framed_indices(framed, indices, output, row_offsets)? {
                    self.decode_all_impl(output, row_offsets, None);
                }
            }
        }
        Ok(())
    }

    /// Bitmap-native late materialization: decode every row whose bit is set in `selection_mask`
    /// into `output` and 0-based `row_offsets`.
    ///
    /// Dispatches straight to full-block 4-quarter SIMD decoding when every row in the block is
    /// selected, bulk-unpacks 64-row mini-blocks for `WholeDictionary`, and uses 4-quarter ILP
    /// for `Framed` blocks.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `selection_mask` has
    /// fewer than `ceil(row_count / 64)` words.
    pub(in crate::block) fn decode_mask_impl(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
    ) -> Result<(), CodecError> {
        let row_count = self.row_count as usize;
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        if selection_mask.len() < word_count {
            return Err(RowError::buffer_too_small(word_count as u64).into());
        }
        let selected_rows = count_selected_rows(selection_mask, row_count);
        if selected_rows == 0 {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if selected_rows == row_count {
            self.decode_all_impl(output, row_offsets, prefix_scratch);
            return Ok(());
        }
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
                decode_whole_dictionary_mask(
                    rows,
                    selection_mask,
                    selected_rows,
                    output,
                    row_offsets,
                );
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let framed = FramedRows {
                    prefix: prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    row_count: self.row_count,
                };
                decode_framed_mask(
                    framed,
                    MaskSelection {
                        selection_mask,
                        selected_rows,
                    },
                    output,
                    row_offsets,
                );
            }
        }
        Ok(())
    }

    /// Extract the LSB-first validity bitmap for rows selected by a 64-bit `selection_mask` into
    /// `output`.
    ///
    /// Returns `Ok(true)` if any selected row is `NULL`, or `Ok(false)` if all selected rows are
    /// valid (clearing `output`).
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `selection_mask` has
    /// fewer than `ceil(row_count / 64)` words.
    pub(in crate::block) fn copy_validity_mask_impl(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        let row_count = self.row_count as usize;
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        if selection_mask.len() < word_count {
            return Err(RowError::buffer_too_small(word_count as u64).into());
        }
        Ok(copy_validity_mask(
            self.validity.as_deref(),
            row_count,
            selection_mask,
            output,
        ))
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

/// Borrowed parts of a `BlockData::Framed` block plus its row count.
#[derive(Clone, Copy)]
struct FramedRows<'a> {
    prefix: Option<&'a PrefixFrame>,
    row_out_offsets: &'a [u32],
    residuals: &'a ResidualData,
    row_count: u32,
}

/// Validated 64-bit selection mask paired with its pre-counted hit total.
#[derive(Clone, Copy)]
struct MaskSelection<'a> {
    selection_mask: &'a [u64],
    selected_rows: usize,
}

/// Count set bits in `selection_mask` across `row_count` rows (masking off tail bits).
fn count_selected_rows(selection_mask: &[u64], row_count: usize) -> usize {
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    let mut selected_rows = 0usize;
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        selected_rows += (raw_word & word_tail_mask(count)).count_ones() as usize;
    }
    selected_rows
}

/// Gather-decode `indices` for a `WholeDictionary` block, resolving `ids.get` once per row.
/// Returns `Ok(true)` if `indices` is the identity `0..row_count` (caller runs `decode_all`).
fn decode_whole_dictionary_indices(
    rows: WholeDictionaryRows<'_>,
    indices: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<bool, CodecError> {
    let WholeDictionaryRows {
        anchors,
        ids,
        row_count,
        ..
    } = rows;
    with_query_scratch(
        |scratch| &scratch.batch_offsets,
        |resolved_ids| {
            resolved_ids.clear();
            resolved_ids.reserve(indices.len());
            let mut total_u64 = 0u64;
            let mut is_identity = indices.len() == row_count as usize;
            for (pos, &row_u32) in indices.iter().enumerate() {
                if row_u32 >= row_count {
                    return Err(RowError::id_out_of_bounds(row_u32).into());
                }
                is_identity &= row_u32 as usize == pos;
                let anchor_id = ids.get(row_u32 as usize);
                resolved_ids.push(anchor_id);
                total_u64 += anchors.len_of(anchor_id as usize) as u64;
                if total_u64 > u64::from(u32::MAX) {
                    return Err(CodecError::OffsetOverflow {
                        detail: "decoded byte length exceeds u32::MAX",
                    });
                }
            }
            if is_identity {
                return Ok(true);
            }
            let total = u64_to_usize(total_u64);
            let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING as usize) else {
                return Err(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                });
            };
            row_offsets.clear();
            row_offsets.reserve(indices.len() + 1);
            row_offsets.push(0);
            let mut running_offset = 0u32;
            for &anchor_id in resolved_ids.iter() {
                running_offset += narrow::<u32, _>(anchors.len_of(anchor_id as usize));
                row_offsets.push(running_offset);
            }
            if total == 0 {
                output.clear();
                return Ok(false);
            }
            if output.len() < needed {
                output.resize(needed, 0);
            }
            for (out_index, &anchor_id) in resolved_ids.iter().enumerate() {
                let anchor_start = anchors.byte_offsets[anchor_id as usize] as usize;
                let len = anchors.byte_offsets[anchor_id as usize + 1] as usize - anchor_start;
                if len > 0 {
                    let target_offset = row_offsets[out_index] as usize;
                    copy_padded_slice(
                        &anchors.data[anchor_start..],
                        len,
                        &mut output[target_offset..],
                    );
                }
            }
            output.truncate(total);
            Ok(false)
        },
    )
}

/// Gather-decode `indices` for a `Framed` block. Returns `Ok(true)` if `indices` is the identity
/// `0..row_count` (caller runs `decode_all`).
fn decode_framed_indices(
    framed: FramedRows<'_>,
    indices: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<bool, CodecError> {
    let mut total_u64 = 0u64;
    let mut is_identity = indices.len() == framed.row_count as usize;
    for (pos, &row_u32) in indices.iter().enumerate() {
        if row_u32 >= framed.row_count {
            return Err(RowError::id_out_of_bounds(row_u32).into());
        }
        is_identity &= row_u32 as usize == pos;
        total_u64 += row_len(framed.row_out_offsets, row_u32 as usize) as u64;
        if total_u64 > u64::from(u32::MAX) {
            return Err(CodecError::OffsetOverflow {
                detail: "decoded byte length exceeds u32::MAX",
            });
        }
    }
    if is_identity {
        return Ok(true);
    }
    let total = u64_to_usize(total_u64);
    let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING as usize) else {
        return Err(CodecError::OffsetOverflow {
            detail: "decoded byte length exceeds u32::MAX",
        });
    };
    row_offsets.clear();
    row_offsets.reserve(indices.len() + 1);
    row_offsets.push(0);
    let mut running_offset = 0u32;
    for &row_u32 in indices {
        running_offset += narrow::<u32, _>(row_len(framed.row_out_offsets, row_u32 as usize));
        row_offsets.push(running_offset);
    }
    if total == 0 {
        output.clear();
        return Ok(false);
    }
    if output.len() < needed {
        output.resize(needed, 0);
    }
    decode_framed_indices_bytes(
        framed.prefix,
        framed.row_out_offsets,
        framed.residuals,
        indices,
        row_offsets,
        output,
    );
    output.truncate(total);
    Ok(false)
}

/// Bitmap-native gather for a `Framed` block: builds `row_offsets` and a scratch index list in
/// one pass, then dispatches to the 4-quarter ILP gather decoder.
fn decode_framed_mask(
    framed: FramedRows<'_>,
    selection: MaskSelection<'_>,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) {
    let row_count = framed.row_count as usize;
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    with_query_scratch(
        |scratch| &scratch.batch_offsets,
        |selected_ids| {
            selected_ids.clear();
            selected_ids.reserve(selection.selected_rows);
            row_offsets.clear();
            row_offsets.reserve(selection.selected_rows + 1);
            row_offsets.push(0);
            let mut running_offset = 0u32;
            for (word_index, &raw_word) in
                selection.selection_mask.iter().take(word_count).enumerate()
            {
                let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
                let mut active = raw_word & word_tail_mask(count);
                let base_row = word_index * BITMAP_WORD_BITS;
                while active != 0 {
                    let bit = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let row_index = base_row + bit;
                    selected_ids.push(narrow(row_index));
                    running_offset += narrow::<u32, _>(row_len(framed.row_out_offsets, row_index));
                    row_offsets.push(running_offset);
                }
            }
            assert_eq!(
                selected_ids.len(),
                selection.selected_rows,
                "mask scan collects exactly the counted selected bits"
            );
            let total = running_offset as usize;
            if total == 0 {
                output.clear();
                return;
            }
            let needed = total + DECODE_BUFFER_PADDING as usize;
            if output.len() < needed {
                output.resize(needed, 0);
            }
            decode_framed_indices_bytes(
                framed.prefix,
                framed.row_out_offsets,
                framed.residuals,
                selected_ids,
                row_offsets,
                output,
            );
            output.truncate(total);
        },
    );
}

/// Partitioning of a gather selection into four disjoint output quarters for ILP decoding.
struct IndicesQuarterPlan<'a> {
    indices: &'a [u32],
    out_offsets: &'a [u32],
    row_out_offsets: &'a [u32],
    r: [usize; 5],
    b: [usize; 5],
    safe_end: [usize; 4],
}

impl<'a> IndicesQuarterPlan<'a> {
    fn new(indices: &'a [u32], out_offsets: &'a [u32], row_out_offsets: &'a [u32]) -> Self {
        let count = indices.len();
        let q_len = count / 4;
        let r = [0, q_len, q_len * 2, q_len * 3, count];
        let b = [
            0usize,
            out_offsets[r[1]] as usize,
            out_offsets[r[2]] as usize,
            out_offsets[r[3]] as usize,
            out_offsets[r[4]] as usize,
        ];
        let safe_end = [
            quarter_safe_end(out_offsets, r[0], r[1], b[1]),
            quarter_safe_end(out_offsets, r[1], r[2], b[2]),
            quarter_safe_end(out_offsets, r[2], r[3], b[3]),
            // Quarter 3 ends at `total` and `out` has `DECODE_BUFFER_PADDING` slack past `total`.
            r[4],
        ];
        Self {
            indices,
            out_offsets,
            row_out_offsets,
            r,
            b,
            safe_end,
        }
    }

    #[inline(always)]
    fn common_safe_steps(&self) -> usize {
        (self.safe_end[0] - self.r[0])
            .min(self.safe_end[1] - self.r[1])
            .min(self.safe_end[2] - self.r[2])
            .min(self.safe_end[3] - self.r[3])
    }
}

/// Hoisted-SIMD late materialization (`take`) for a `Framed` block into `out` (pre-sized to
/// `total + 64`): row `indices[i]` lands at output byte offset `out_offsets[i]`.
///
/// Splits into four interleaved ILP quarters when `indices.len() >= INDICES_QUARTER_ROWS_MIN`.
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
    let total = out_offsets[indices.len()] as usize;
    assert!(
        out.len() >= total + DECODE_BUFFER_PADDING as usize,
        "decode_indices sizes out to the selection total plus padding for SIMD tail stores"
    );
    dispatch!(Level::new(), simd => {
        dispatch_residual_decoder!(
            simd,
            residuals,
            row_out_offsets,
            crate::block::radix_residual::ExceptionRows::CopyInline,
            |decode_residual| {
                if indices.len() < INDICES_QUARTER_ROWS_MIN {
                    let rows = indices
                        .iter()
                        .zip(out_offsets)
                        .map(|(&row_index, &out_offset)| (row_index as usize, out_offset as usize));
                    decode_framed_rows(simd, prefix, row_out_offsets, rows, out, decode_residual);
                } else {
                    let plan = IndicesQuarterPlan::new(indices, out_offsets, row_out_offsets);
                    decode_framed_indices_four_quarters(simd, prefix, &plan, out, decode_residual);
                }
            }
        );
    });
}

/// Largest end index in `q_start..=q_end` whose final row leaves at least
/// `DECODE_BUFFER_PADDING` bytes before `q_byte_end`, so SIMD tail stores stay inside the
/// quarter's disjoint output slice.
#[inline(always)]
fn quarter_safe_end(out_offsets: &[u32], q_start: usize, q_end: usize, q_byte_end: usize) -> usize {
    let mut safe = q_end;
    while safe > q_start && out_offsets[safe] as usize + DECODE_BUFFER_PADDING as usize > q_byte_end
    {
        safe -= 1;
    }
    safe
}

/// Decode one gathered row of a prefixed `Framed` block into `target` (`+64B` slack).
#[inline(always)]
fn decode_one_framed_prefix_row<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    cursor: &mut C,
    row_out_offsets: &[u32],
    row_index: usize,
    target: &mut [u8],
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    let total_row_len = row_len(row_out_offsets, row_index);
    if total_row_len == 0 {
        return;
    }
    let prefix_len = cursor.write_prefix_fast(simd, row_index, target);
    let residual_len = total_row_len - prefix_len;
    if residual_len > 0 {
        decode_residual(row_index, residual_len, &mut target[prefix_len..]);
    }
}

/// Decode one gathered row of a `Direct` (`prefix: None`) `Framed` block into `target`.
#[inline(always)]
fn decode_one_framed_direct_row(
    row_out_offsets: &[u32],
    row_index: usize,
    target: &mut [u8],
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    let total_row_len = row_len(row_out_offsets, row_index);
    if total_row_len > 0 {
        decode_residual(row_index, total_row_len, target);
    }
}

/// 4-quarter interleaved ILP gather decode for a `Framed` block, followed by boundary-tail
/// stitching for quarters 0..3.
#[inline(always)]
fn decode_framed_indices_four_quarters<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    plan: &IndicesQuarterPlan<'_>,
    out: &mut [u8],
    mut decode_residual: impl FnMut(usize, usize, &mut [u8]),
) {
    let quarters = split_quarters(
        &mut out[..plan.b[4] + DECODE_BUFFER_PADDING as usize],
        [plan.b[1], plan.b[2], plan.b[3]],
    );
    if let Some(frame) = prefix {
        dispatch_prefix_cursor!(simd, frame, |cursor| {
            decode_four_quarters_prefix(simd, cursor, plan, quarters, &mut decode_residual);
        });
    } else {
        decode_four_quarters_direct(plan, quarters, &mut decode_residual);
    }
    finish_quarter_tails(simd, prefix, plan, out, &mut decode_residual);
}

#[inline(always)]
fn decode_four_quarters_prefix<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    cursor: C,
    plan: &IndicesQuarterPlan<'_>,
    (q0, q1, q2, q3): (&mut [u8], &mut [u8], &mut [u8], &mut [u8]),
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    let mut cursors = [cursor.clone(), cursor.clone(), cursor.clone(), cursor];
    let bufs = [q0, q1, q2, q3];
    let common = plan.common_safe_steps();
    for step in 0..common {
        for q in 0..4 {
            let idx = plan.r[q] + step;
            let local = plan.out_offsets[idx] as usize - plan.b[q];
            decode_one_framed_prefix_row(
                simd,
                &mut cursors[q],
                plan.row_out_offsets,
                plan.indices[idx] as usize,
                &mut bufs[q][local..],
                decode_residual,
            );
        }
    }
    for q in 0..4 {
        for idx in plan.r[q] + common..plan.safe_end[q] {
            let local = plan.out_offsets[idx] as usize - plan.b[q];
            decode_one_framed_prefix_row(
                simd,
                &mut cursors[q],
                plan.row_out_offsets,
                plan.indices[idx] as usize,
                &mut bufs[q][local..],
                decode_residual,
            );
        }
    }
}

#[inline(always)]
fn decode_four_quarters_direct(
    plan: &IndicesQuarterPlan<'_>,
    (q0, q1, q2, q3): (&mut [u8], &mut [u8], &mut [u8], &mut [u8]),
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    let bufs = [q0, q1, q2, q3];
    let common = plan.common_safe_steps();
    for step in 0..common {
        for q in 0..4 {
            let idx = plan.r[q] + step;
            let local = plan.out_offsets[idx] as usize - plan.b[q];
            decode_one_framed_direct_row(
                plan.row_out_offsets,
                plan.indices[idx] as usize,
                &mut bufs[q][local..],
                decode_residual,
            );
        }
    }
    for q in 0..4 {
        for idx in plan.r[q] + common..plan.safe_end[q] {
            let local = plan.out_offsets[idx] as usize - plan.b[q];
            decode_one_framed_direct_row(
                plan.row_out_offsets,
                plan.indices[idx] as usize,
                &mut bufs[q][local..],
                decode_residual,
            );
        }
    }
}

/// Finish the tiny (`<= 64B`) boundary tails of quarters 0..3 while preserving the already-decoded
/// bytes in the following quarter.
#[inline(always)]
fn finish_quarter_tails<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    plan: &IndicesQuarterPlan<'_>,
    out: &mut [u8],
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    let pad = DECODE_BUFFER_PADDING as usize;
    for q in 0..3 {
        if plan.safe_end[q] < plan.r[q + 1] {
            let boundary = plan.b[q + 1];
            let mut saved = [0u8; DECODE_BUFFER_PADDING as usize];
            saved.copy_from_slice(&out[boundary..boundary + pad]);
            let tail_rows = plan.indices[plan.safe_end[q]..plan.r[q + 1]]
                .iter()
                .zip(&plan.out_offsets[plan.safe_end[q]..plan.r[q + 1]])
                .map(|(&row_index, &out_offset)| (row_index as usize, out_offset as usize));
            decode_framed_rows(
                simd,
                prefix,
                plan.row_out_offsets,
                tail_rows,
                out,
                &mut *decode_residual,
            );
            out[boundary..boundary + pad].copy_from_slice(&saved);
        }
    }
}

/// Bitmap-native `WholeDictionary` gather: unpacks each non-empty 64-row mini-block in bulk
/// (skipping all-zero words and handling constant groups without per-row `ids.get`).
fn decode_whole_dictionary_mask(
    rows: WholeDictionaryRows<'_>,
    selection_mask: &[u64],
    selected_rows: usize,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) {
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    let total = whole_dictionary_mask_offsets(
        rows,
        selection_mask,
        selected_rows,
        row_offsets,
        &mut group_ids,
    );
    if total == 0 {
        out.clear();
        return;
    }
    let needed = total + DECODE_BUFFER_PADDING as usize;
    if out.len() < needed {
        out.resize(needed, 0);
    }
    let written = whole_dictionary_mask_copy(rows, selection_mask, out, &mut group_ids);
    assert_eq!(
        written, total,
        "mask pass 2 writes exactly the bytes pass 1 counted"
    );
    out.truncate(total);
}

fn whole_dictionary_mask_offsets(
    rows: WholeDictionaryRows<'_>,
    selection_mask: &[u64],
    selected_rows: usize,
    row_offsets: &mut Vec<u32>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> usize {
    let WholeDictionaryRows { anchors, ids, .. } = rows;
    let row_count = rows.row_count as usize;
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    row_offsets.clear();
    row_offsets.reserve(selected_rows + 1);
    row_offsets.push(0);

    let mut running_offset = 0u32;
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let group_len = (row_count - word_index * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let mut active = raw_word & word_tail_mask(group_len);
        if active == 0 {
            continue;
        }
        match ids.group_kind(word_index) {
            GroupKind::Constant(constant_id) => {
                let len: u32 = narrow(anchors.len_of(constant_id as usize));
                for _ in 0..active.count_ones() {
                    running_offset += len;
                    row_offsets.push(running_offset);
                }
            }
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                ids.unpack_group_ids(word_index, group_len, kind, group_ids);
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let anchor_id = group_ids[lane] as usize;
                    running_offset += narrow::<u32, _>(anchors.len_of(anchor_id));
                    row_offsets.push(running_offset);
                }
            }
        }
    }
    assert_eq!(
        row_offsets.len(),
        selected_rows + 1,
        "mask pass 1 writes one offset per selected row plus the end"
    );
    running_offset as usize
}

fn whole_dictionary_mask_copy(
    rows: WholeDictionaryRows<'_>,
    selection_mask: &[u64],
    out: &mut [u8],
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> usize {
    let WholeDictionaryRows { anchors, ids, .. } = rows;
    let row_count = rows.row_count as usize;
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    let mut write_offset = 0usize;
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let group_len = (row_count - word_index * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let mut active = raw_word & word_tail_mask(group_len);
        if active == 0 {
            continue;
        }
        match ids.group_kind(word_index) {
            GroupKind::Constant(constant_id) => {
                let slice = anchors.slice(constant_id as usize);
                if !slice.is_empty() {
                    for _ in 0..active.count_ones() {
                        out[write_offset..write_offset + slice.len()].copy_from_slice(slice);
                        write_offset += slice.len();
                    }
                }
            }
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                ids.unpack_group_ids(word_index, group_len, kind, group_ids);
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let anchor_id = group_ids[lane] as usize;
                    let anchor_start = anchors.byte_offsets[anchor_id] as usize;
                    let len = anchors.byte_offsets[anchor_id + 1] as usize - anchor_start;
                    if len > 0 {
                        copy_padded_slice(
                            &anchors.data[anchor_start..],
                            len,
                            &mut out[write_offset..],
                        );
                        write_offset += len;
                    }
                }
            }
        }
    }
    write_offset
}
