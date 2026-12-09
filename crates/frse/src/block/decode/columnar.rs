//! Vectorized batch range decode (`decode_range`) and hoisted-SIMD late materialization
//! (`decode_indices` / `take`) plus range/selection validity-bitmap extraction.

use std::cell::Cell;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::super::{
    AnchorTable, BlockData, CodecScratch, FrseBlock, LazyAnchorTable, PrefixFrame, PrefixIndex,
    ResidualData, Sorted, row_len, wire,
};
use super::framed::{
    PrefixCursor, PrefixDictionaryCursor32, PrefixDictionaryCursorGeneral, Stride8Cursor32,
    Stride8CursorGeneral, decode_framed, dispatch_prefix_cursor, dispatch_residual_decoder,
};
use super::whole_dictionary::{WHOLE_DICT_QUARTER_GROUPS_MIN, decode_whole_dictionary_simd};
use super::{
    WholeDictionaryRows, copy_padded_slice, copy_repeated_slice, ensure_decode_buf,
    fill_zero_offsets, split_quarters,
};
use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS, MiniBlockIds,
    group_row_count,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::{
    BITMAP_WORD_BITS, copy_validity_indices, copy_validity_mask, copy_validity_range,
    word_tail_mask,
};
use crate::util::narrow;
use crate::util::scratch::{QueryScratch, with_query_scratch};

const _: () = assert!(MINI_BLOCK_ROWS == BITMAP_WORD_BITS);

/// Minimum number of gathered rows before [`decode_framed_indices_bytes`] splits into four
/// interleaved ILP quarters (8 rows per quarter).
const INDICES_QUARTER_ROWS_MIN: usize = 32;

/// Minimum dictionary size before sparse decode on an unmaterialized `WholeDictionary` block
/// beats full [`LazyAnchorTable`] materialization.
const WHOLE_DICT_SPARSE_ANCHORS_MIN: usize = 64;

/// Maximum selected row count for sparse `WholeDictionary` decode before falling back to full
/// [`LazyAnchorTable`] materialization.
const WHOLE_DICT_SPARSE_ROWS_MAX: usize = 512;

#[inline(always)]
const fn should_use_sparse_whole_dict(anchors: &LazyAnchorTable, selected_rows: usize) -> bool {
    let anchor_count = anchors.count();
    anchor_count >= WHOLE_DICT_SPARSE_ANCHORS_MIN
        && selected_rows <= WHOLE_DICT_SPARSE_ROWS_MAX
        && selected_rows.saturating_mul(4) < anchor_count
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
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a bad range returns an error).
    pub(in crate::block) fn decode_range_impl(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        scratch: Option<&mut CodecScratch>,
    ) -> Result<(), CodecError> {
        RowError::check_range(&range, self.row_count)?;
        if range.is_empty() {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if range.start == 0 && range.end == self.row_count {
            self.decode_all_impl(
                output,
                row_offsets,
                scratch.map(|slot| &mut slot.prefix_decode),
            );
            return Ok(());
        }
        let row_range = range.start as usize..range.end as usize;

        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                self.decode_whole_dictionary_range_dispatch(
                    anchors.get(),
                    ids,
                    group_out_offsets,
                    row_range,
                    output,
                    row_offsets,
                );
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
                if total == 0 {
                    output.clear();
                    fill_zero_offsets(row_offsets, row_range.len() + 1);
                    return Ok(());
                }
                row_offsets.clear();
                row_offsets.reserve(row_range.len() + 1);
                for &offset in &row_out_offsets[row_range.start..=row_range.end] {
                    row_offsets.push(offset - base);
                }
                self.decode_framed_range_bytes(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    row_range,
                    base as usize,
                    total,
                    output,
                    scratch.map(|slot| &mut slot.prefix_decode),
                )?;
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal helper dispatching warm vs lazy cold WholeDictionary range decode"
    )]
    fn decode_whole_dictionary_range_dispatch(
        &self,
        anchors: &AnchorTable<Sorted>,
        ids: &MiniBlockIds,
        group_out_offsets: &std::sync::OnceLock<Vec<u32>>,
        row_range: Range<usize>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) {
        let first_full_group = row_range.start.div_ceil(MINI_BLOCK_ROWS);
        let last_full_group = row_range.end >> MINI_BLOCK_ROW_SHIFT;
        let interior_full_groups = last_full_group.saturating_sub(first_full_group);
        let cached_offsets = if let Some(cached) = group_out_offsets.get() {
            Some(cached.as_slice())
        } else if interior_full_groups >= WHOLE_DICT_QUARTER_GROUPS_MIN
            && row_range.len() >= (self.row_count as usize) / 4
        {
            Some(Self::whole_dict_group_out_offsets(
                anchors,
                ids,
                group_out_offsets,
                self.row_count as usize,
            ))
        } else {
            None
        };
        if let Some(offsets) = cached_offsets {
            let rows = WholeDictionaryRows {
                anchors,
                ids,
                group_out_offsets: offsets,
                row_count: self.row_count,
            };
            decode_whole_dictionary_range(rows, row_range, output, row_offsets);
        } else {
            decode_whole_dictionary_range_cold(
                anchors,
                ids,
                self.row_count,
                row_range,
                output,
                row_offsets,
            );
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal helper splitting framed range decode out of decode_range_impl"
    )]
    fn decode_framed_range_bytes(
        &self,
        prefix: Option<&PrefixFrame>,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        row_range: Range<usize>,
        base: usize,
        total: usize,
        output: &mut Vec<u8>,
        prefix_scratch: Option<&mut super::framed::PrefixDecodeScratchSlot>,
    ) -> Result<(), CodecError> {
        if total == 0 {
            output.clear();
        } else if let Some((_, payload)) = self.direct_raw_parts() {
            output.clear();
            output.extend_from_slice(&payload[base..base + total]);
        } else {
            let Some(needed) = total.checked_add(DECODE_BUFFER_PADDING as usize) else {
                return Err(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                });
            };
            ensure_decode_buf(output, needed);
            decode_framed(
                prefix,
                row_out_offsets,
                residuals,
                row_range,
                &mut output[..needed],
                prefix_scratch,
            );
            output.truncate(total);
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
        mut scratch: Option<&mut CodecScratch>,
    ) -> Result<(), CodecError> {
        if indices.is_empty() {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if indices.len() == self.row_count as usize
            && indices
                .iter()
                .enumerate()
                .all(|(pos, &row_id)| row_id as usize == pos)
        {
            self.decode_all_impl(
                output,
                row_offsets,
                scratch.map(|slot| &mut slot.prefix_decode),
            );
            return Ok(());
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                decode_whole_dictionary_indices_auto(
                    anchors,
                    ids,
                    self.row_count,
                    indices,
                    output,
                    row_offsets,
                    scratch.as_deref_mut(),
                )?;
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if row_out_offsets[self.row_count as usize] == 0 {
                    for &row_u32 in indices {
                        if row_u32 >= self.row_count {
                            return Err(RowError::id_out_of_bounds(row_u32).into());
                        }
                    }
                    output.clear();
                    fill_zero_offsets(row_offsets, indices.len() + 1);
                    return Ok(());
                }
                let framed = FramedRows {
                    prefix: prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    row_count: self.row_count,
                };
                let staged = scratch.map(|slot| &mut slot.staged_offsets);
                decode_framed_indices(framed, indices, output, row_offsets, staged)?;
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
        scratch: Option<&mut CodecScratch>,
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
            self.decode_all_impl(
                output,
                row_offsets,
                scratch.map(|slot| &mut slot.prefix_decode),
            );
            return Ok(());
        }
        let batch_scratch = scratch.map(|slot| &mut slot.batch_offsets);
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                decode_whole_dictionary_mask_auto(
                    DeferredWholeDict {
                        anchors,
                        ids,
                        row_count: self.row_count,
                    },
                    MaskSelection {
                        selection_mask,
                        selected_rows,
                    },
                    output,
                    row_offsets,
                    batch_scratch,
                );
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if row_out_offsets[row_count] == 0 {
                    output.clear();
                    fill_zero_offsets(row_offsets, selected_rows + 1);
                    return Ok(());
                }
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
                    batch_scratch,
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
///
/// When `range` covers at least [`WHOLE_DICT_QUARTER_GROUPS_MIN`] interior full 64-row mini-block
/// groups, delegates the interior groups to 4-quarter SIMD [`decode_whole_dictionary_simd`] and
/// handles only the optional leading/trailing partial groups via
/// [`decode_whole_dictionary_group_slice`].
fn decode_whole_dictionary_range(
    rows: WholeDictionaryRows<'_>,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) {
    let row_count = rows.row_count as usize;
    assert!(
        range.end <= row_count,
        "decode_range rejects ranges past row_count before decoding"
    );
    let range_row_count = range.len();

    // Pass 1: exact total bytes for `range` (uses O(1) `group_out_offsets` for full groups).
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    let total = decode_whole_dictionary_range_total(rows, range.clone(), &mut group_ids);

    if total == 0 {
        row_offsets.clear();
        row_offsets.resize(range_row_count + 1, 0);
        out.clear();
        return;
    }

    // Cannot overflow: the range total is at most `u32::MAX` bytes (`config.rs`).
    let needed = total + DECODE_BUFFER_PADDING as usize;
    ensure_decode_buf(out, needed);
    ensure_decode_buf(row_offsets, range_row_count + 1);
    row_offsets.truncate(range_row_count + 1);
    let first_full_group = range.start.div_ceil(MINI_BLOCK_ROWS);
    let last_full_group = range.end >> MINI_BLOCK_ROW_SHIFT;
    let write_offset = if first_full_group < last_full_group {
        decode_whole_dictionary_range_simd(
            rows,
            range,
            first_full_group..last_full_group,
            &mut out[..needed],
            &mut row_offsets[..range_row_count],
            &mut group_ids,
        )
    } else {
        decode_whole_dictionary_range_linear(
            rows,
            range,
            out,
            &mut row_offsets[..range_row_count],
            &mut group_ids,
        )
    };

    assert_eq!(
        write_offset as usize, total,
        "pass 2 writes exactly the bytes pass 1 counted from the same mini-block ids"
    );
    row_offsets[range_row_count] = write_offset;
    out.truncate(write_offset as usize);
}

/// Decode a `WholeDictionary` range spanning at least [`WHOLE_DICT_QUARTER_GROUPS_MIN`] interior
/// full 64-row groups: leading partial group, 4-quarter SIMD interior groups, and trailing partial
/// group.
fn decode_whole_dictionary_range_simd(
    rows: WholeDictionaryRows<'_>,
    range: Range<usize>,
    full_groups: Range<usize>,
    out: &mut [u8],
    row_offsets: &mut [u32],
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u32 {
    let mut write_offset = 0u32;
    let lead_end = full_groups.start * MINI_BLOCK_ROWS;
    let lead_rows = lead_end - range.start;
    if lead_rows > 0 {
        write_offset = decode_whole_dictionary_group_slice(
            rows,
            range.start..lead_end,
            write_offset,
            out,
            &mut row_offsets[..lead_rows],
            group_ids,
        );
    }
    let mid_rows = full_groups.len() * MINI_BLOCK_ROWS;
    let mid_written = dispatch!(Level::new(), simd => {
        decode_whole_dictionary_simd(
            simd,
            rows,
            full_groups.clone(),
            write_offset,
            &mut out[write_offset as usize..],
            &mut row_offsets[lead_rows..lead_rows + mid_rows],
        )
    });
    write_offset += narrow::<u32, _>(mid_written);
    let tail_start = full_groups.end * MINI_BLOCK_ROWS;
    if tail_start < range.end {
        write_offset = decode_whole_dictionary_group_slice(
            rows,
            tail_start..range.end,
            write_offset,
            out,
            &mut row_offsets[lead_rows + mid_rows..],
            group_ids,
        );
    }
    write_offset
}

/// Lean single-stream range decode for `WholeDictionary` ranges with no interior full groups.
fn decode_whole_dictionary_range_linear(
    rows: WholeDictionaryRows<'_>,
    range: Range<usize>,
    out: &mut [u8],
    row_offsets: &mut [u32],
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u32 {
    let row_count = rows.row_count as usize;
    let mut write_offset = 0u32;
    let mut row_offset = range.start;
    while row_offset < range.end {
        let group_index = row_offset >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_offset & MINI_BLOCK_ROW_MASK;
        let group_len = group_row_count(row_count, group_index);
        let take = (group_len - lane).min(range.end - row_offset);
        let out_row = row_offset - range.start;
        write_offset = decode_whole_dictionary_group_slice(
            rows,
            row_offset..row_offset + take,
            write_offset,
            out,
            &mut row_offsets[out_row..out_row + take],
            group_ids,
        );
        row_offset += take;
    }
    write_offset
}

/// Decode a `WholeDictionary` row range directly in `O(range.len())` without initializing the
/// block-wide `group_out_offsets` table.
fn decode_whole_dictionary_range_cold(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: u32,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) {
    let row_count_usize = row_count as usize;
    assert!(
        range.end <= row_count_usize,
        "decode_range rejects ranges past row_count before decoding"
    );
    let range_row_count = range.len();
    let first_group = range.start >> MINI_BLOCK_ROW_SHIFT;
    let last_group = (range.end - 1) >> MINI_BLOCK_ROW_SHIFT;
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];

    if first_group == last_group {
        decode_whole_dictionary_single_group_cold(
            anchors,
            ids,
            row_count_usize,
            range,
            out,
            row_offsets,
            &mut group_ids,
        );
        return;
    }

    // Multi-group cold path: Pass 1 sums bytes over the requested groups only; Pass 2 decodes
    // linearly without touching the rest of the block.
    let total = sum_whole_dictionary_range_cold(
        anchors,
        ids,
        row_count_usize,
        range.clone(),
        &mut group_ids,
    );
    if total == 0 {
        row_offsets.clear();
        row_offsets.resize(range_row_count + 1, 0);
        out.clear();
        return;
    }

    let needed = total + DECODE_BUFFER_PADDING as usize;
    ensure_decode_buf(out, needed);
    ensure_decode_buf(row_offsets, range_row_count + 1);
    row_offsets.truncate(range_row_count + 1);
    let mut write_offset = 0u32;
    let mut decode_cursor = range.start;
    while decode_cursor < range.end {
        let group_index = decode_cursor >> MINI_BLOCK_ROW_SHIFT;
        let lane = decode_cursor & MINI_BLOCK_ROW_MASK;
        let take =
            (group_row_count(row_count_usize, group_index) - lane).min(range.end - decode_cursor);
        let out_row = decode_cursor - range.start;
        write_offset = decode_whole_dictionary_group_slice_raw(
            anchors,
            ids,
            row_count,
            decode_cursor..decode_cursor + take,
            write_offset,
            &mut out[..needed],
            &mut row_offsets[out_row..out_row + take],
            &mut group_ids,
        );
        decode_cursor += take;
    }
    assert_eq!(
        write_offset as usize, total,
        "pass 2 writes exactly the bytes pass 1 counted from the same mini-block ids"
    );
    row_offsets[range_row_count] = write_offset;
    out.truncate(write_offset as usize);
}

fn sum_whole_dictionary_range_cold(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: usize,
    range: Range<usize>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> usize {
    let mut total = 0usize;
    let mut cursor = range.start;
    while cursor < range.end {
        let group_index = cursor >> MINI_BLOCK_ROW_SHIFT;
        let lane = cursor & MINI_BLOCK_ROW_MASK;
        let take = (group_row_count(row_count, group_index) - lane).min(range.end - cursor);
        total += sum_whole_dictionary_group_slice(
            anchors,
            ids,
            row_count,
            cursor..cursor + take,
            group_ids,
        );
        cursor += take;
    }
    total
}

/// Single-group fast path for [`decode_whole_dictionary_range_cold`]: unpacks the group at most
/// once (or reads individual packed lanes for `take <= 4`), then sizes and copies in one pass.
#[allow(
    clippy::too_many_arguments,
    reason = "internal single-group fast path split out of decode_whole_dictionary_range_cold"
)]
fn decode_whole_dictionary_single_group_cold(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: usize,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) {
    let group_index = range.start >> MINI_BLOCK_ROW_SHIFT;
    let lane = range.start & MINI_BLOCK_ROW_MASK;
    let range_row_count = range.len();
    let group_len = group_row_count(row_count, group_index);

    if let GroupKind::Constant(constant_id) = ids.group_kind(group_index) {
        let slice = anchors.slice(constant_id as usize);
        let total = slice.len() * range_row_count;
        if total == 0 {
            row_offsets.clear();
            row_offsets.resize(range_row_count + 1, 0);
            out.clear();
            return;
        }
        let needed = total + DECODE_BUFFER_PADDING as usize;
        ensure_decode_buf(out, needed);
        ensure_decode_buf(row_offsets, range_row_count + 1);
        row_offsets.truncate(range_row_count + 1);
        let len: u32 = narrow(slice.len());
        let mut offset = 0u32;
        for slot in &mut row_offsets[..range_row_count] {
            *slot = offset;
            offset += len;
        }
        let written = copy_repeated_slice(slice, range_row_count, &mut out[..needed]);
        let write_offset: u32 = narrow(written);
        assert_eq!(write_offset as usize, total);
        row_offsets[range_row_count] = write_offset;
        out.truncate(write_offset as usize);
        return;
    }

    let slice_ids: &[u32] = match ids.group_kind(group_index) {
        GroupKind::Packed if range_row_count <= 4 => {
            for (i, slot) in group_ids.iter_mut().enumerate().take(range_row_count) {
                *slot = ids.read_packed_lane(group_index, lane + i);
            }
            &group_ids[..range_row_count]
        }
        kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
            ids.unpack_group_ids(group_index, group_len, kind, group_ids);
            &group_ids[lane..lane + range_row_count]
        }
        GroupKind::Constant(_) => unreachable!("Constant handled above"),
    };

    let total: usize = slice_ids
        .iter()
        .map(|&anchor_id| anchors.len_of(anchor_id as usize))
        .sum();
    if total == 0 {
        row_offsets.clear();
        row_offsets.resize(range_row_count + 1, 0);
        out.clear();
        return;
    }
    let needed = total + DECODE_BUFFER_PADDING as usize;
    ensure_decode_buf(out, needed);
    ensure_decode_buf(row_offsets, range_row_count + 1);
    row_offsets.truncate(range_row_count + 1);
    let write_offset = copy_anchor_ids_to_out(
        anchors,
        slice_ids,
        0,
        &mut out[..needed],
        &mut row_offsets[..range_row_count],
    );
    assert_eq!(write_offset as usize, total);
    row_offsets[range_row_count] = write_offset;
    out.truncate(write_offset as usize);
}

#[inline]
fn sum_whole_dictionary_group_slice(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: usize,
    group_rows: Range<usize>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> usize {
    let group_index = group_rows.start >> MINI_BLOCK_ROW_SHIFT;
    let lane = group_rows.start & MINI_BLOCK_ROW_MASK;
    let take = group_rows.len();
    let group_len = group_row_count(row_count, group_index);
    match ids.group_kind(group_index) {
        GroupKind::Constant(constant_id) => anchors.len_of(constant_id as usize) * take,
        GroupKind::Packed if take <= 4 => (0..take)
            .map(|i| anchors.len_of(ids.read_packed_lane(group_index, lane + i) as usize))
            .sum(),
        kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
            ids.unpack_group_ids(group_index, group_len, kind, group_ids);
            group_ids[lane..lane + take]
                .iter()
                .map(|&anchor_id| anchors.len_of(anchor_id as usize))
                .sum()
        }
    }
}

#[inline]
fn copy_anchor_ids_to_out(
    anchors: &AnchorTable<Sorted>,
    anchor_ids: &[u32],
    mut write_offset: u32,
    out: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    for (slot, &anchor_id) in row_offsets.iter_mut().zip(anchor_ids) {
        *slot = write_offset;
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
    write_offset
}

/// Decode `group_rows` (a non-empty slice contained within a single `WholeDictionary` mini-block),
/// writing `write_offset`-based row offsets into `row_offsets` and bytes into `out[write_offset..]`,
/// returning the updated `write_offset`.
fn decode_whole_dictionary_group_slice(
    rows: WholeDictionaryRows<'_>,
    group_rows: Range<usize>,
    write_offset: u32,
    out: &mut [u8],
    row_offsets: &mut [u32],
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u32 {
    decode_whole_dictionary_group_slice_raw(
        rows.anchors,
        rows.ids,
        rows.row_count,
        group_rows,
        write_offset,
        out,
        row_offsets,
        group_ids,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper shared by warm and cold WholeDictionary range decoders"
)]
fn decode_whole_dictionary_group_slice_raw(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: u32,
    group_rows: Range<usize>,
    mut write_offset: u32,
    out: &mut [u8],
    row_offsets: &mut [u32],
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u32 {
    let group_index = group_rows.start >> MINI_BLOCK_ROW_SHIFT;
    let lane = group_rows.start & MINI_BLOCK_ROW_MASK;
    let take = group_rows.len();
    let group_len = group_row_count(row_count as usize, group_index);
    assert_eq!(
        row_offsets.len(),
        take,
        "row_offsets slice matches the number of rows decoded from the group"
    );
    match ids.group_kind(group_index) {
        GroupKind::Constant(constant_id) => {
            let slice = anchors.slice(constant_id as usize);
            let len: u32 = narrow(slice.len());
            let mut offset = write_offset;
            for slot in row_offsets {
                *slot = offset;
                offset += len;
            }
            let written = copy_repeated_slice(slice, take, &mut out[write_offset as usize..]);
            write_offset += narrow::<u32, _>(written);
        }
        GroupKind::Packed if take <= 4 => {
            for (i, slot) in group_ids.iter_mut().enumerate().take(take) {
                *slot = ids.read_packed_lane(group_index, lane + i);
            }
            write_offset =
                copy_anchor_ids_to_out(anchors, &group_ids[..take], write_offset, out, row_offsets);
        }
        kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
            ids.unpack_group_ids(group_index, group_len, kind, group_ids);
            write_offset = copy_anchor_ids_to_out(
                anchors,
                &group_ids[lane..lane + take],
                write_offset,
                out,
                row_offsets,
            );
        }
    }
    write_offset
}

/// Decoded byte length of the `WholeDictionary` rows in `range`: interior full groups read
/// `group_out_offsets` in `O(1)`, and at most two partial edge groups sum their rows' anchor
/// lengths.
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
    let mut sum_partial = |group_index: usize, lane: usize, take: usize| -> usize {
        let group_len = (row_count - (group_index << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => anchors.len_of(constant_id as usize) * take,
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                ids.unpack_group_ids(group_index, group_len, kind, group_ids);
                group_ids[lane..lane + take]
                    .iter()
                    .map(|&anchor_id| anchors.len_of(anchor_id as usize))
                    .sum()
            }
        }
    };
    let first_group = range.start >> MINI_BLOCK_ROW_SHIFT;
    let first_lane = range.start & MINI_BLOCK_ROW_MASK;
    let first_group_len = (row_count - (first_group << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
    // Single-group range (partial or full).
    if range.end <= (first_group << MINI_BLOCK_ROW_SHIFT) + first_group_len {
        let take = range.len();
        return if first_lane == 0 && take == first_group_len {
            (group_out_offsets[first_group + 1] - group_out_offsets[first_group]) as usize
        } else {
            sum_partial(first_group, first_lane, take)
        };
    }
    let mut total = 0usize;
    let first_full_group = if first_lane == 0 {
        first_group
    } else {
        total += sum_partial(first_group, first_lane, first_group_len - first_lane);
        first_group + 1
    };
    let last_group = (range.end - 1) >> MINI_BLOCK_ROW_SHIFT;
    let last_group_len = (row_count - (last_group << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
    let last_take = range.end - (last_group << MINI_BLOCK_ROW_SHIFT);
    let last_full_group = if last_take == last_group_len {
        last_group + 1
    } else {
        total += sum_partial(last_group, 0, last_take);
        last_group
    };
    if first_full_group < last_full_group {
        total +=
            (group_out_offsets[last_full_group] - group_out_offsets[first_full_group]) as usize;
    }
    total
}

/// Decode `rows` (`(row_index, output byte offset, total row length)` triples) of a `Framed` block
/// into `out` with one hoisted [`PrefixCursor`] and the per-kind `decode_residual` from
/// [`dispatch_residual_decoder`], so the row loop never dispatches per row.
///
/// Caller guarantees every row's output slice keeps `+64B` of slack in `out`.
#[inline(always)]
fn run_framed_rows<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    mut cursor: C,
    rows: impl Iterator<Item = (usize, usize, usize)>,
    out: &mut [u8],
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    for (row_index, target_offset, total_row_len) in rows {
        decode_one_framed_row(
            simd,
            &mut cursor,
            row_index,
            total_row_len,
            &mut out[target_offset..],
            decode_residual,
        );
    }
}

#[inline(always)]
fn decode_framed_rows<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    rows: impl Iterator<Item = (usize, usize, usize)>,
    out: &mut [u8],
    mut decode_residual: impl FnMut(usize, usize, &mut [u8]),
) {
    if let Some(frame) = prefix {
        dispatch_prefix_cursor!(simd, frame, |cursor| {
            run_framed_rows(simd, cursor, rows, out, &mut decode_residual);
        });
    } else {
        run_framed_rows(simd, NoPrefixCursor, rows, out, &mut decode_residual);
    }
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

/// Run `body` with caller-supplied `explicit` scratch when present, falling back to `tls_slot`
/// in thread-local [`QueryScratch`] otherwise.
#[inline]
fn with_u32_scratch<R>(
    explicit: Option<&mut Vec<u32>>,
    tls_slot: impl FnOnce(&QueryScratch) -> &Cell<Vec<u32>>,
    body: impl FnOnce(&mut Vec<u32>) -> R,
) -> R {
    if let Some(buffer) = explicit {
        body(buffer)
    } else {
        with_query_scratch(tls_slot, body)
    }
}

/// Run `build` against `row_offsets` directly when empty (clearing on error so it stays
/// untouched), or against a reusable scratch buffer when `row_offsets` already holds caller data
/// (copying into `row_offsets` only after validation succeeds).
fn with_transactional_offsets(
    row_offsets: &mut Vec<u32>,
    explicit: Option<&mut Vec<u32>>,
    scratch_slot: impl FnOnce(&QueryScratch) -> &Cell<Vec<u32>>,
    build: impl FnOnce(&mut Vec<u32>) -> Result<(), CodecError>,
) -> Result<(), CodecError> {
    if row_offsets.is_empty() {
        let result = build(row_offsets);
        if result.is_err() {
            row_offsets.clear();
        }
        return result;
    }
    with_u32_scratch(explicit, scratch_slot, |staged| {
        build(staged)?;
        row_offsets.clear();
        row_offsets.extend_from_slice(staged);
        Ok(())
    })
}

#[derive(Clone, Copy)]
struct DeferredWholeDict<'a> {
    anchors: &'a LazyAnchorTable,
    ids: &'a MiniBlockIds,
    row_count: u32,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal dispatch helper bridging BlockData::WholeDictionary to sparse or warm gather"
)]
fn decode_whole_dictionary_indices_auto(
    anchors: &LazyAnchorTable,
    ids: &MiniBlockIds,
    row_count: u32,
    indices: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    scratch: Option<&mut CodecScratch>,
) -> Result<(), CodecError> {
    if let Some(table) = anchors.get_if_materialized() {
        let rows = WholeDictionaryRows {
            anchors: table,
            ids,
            group_out_offsets: &[],
            row_count,
        };
        decode_whole_dictionary_indices(rows, indices, output, row_offsets, scratch)
    } else if should_use_sparse_whole_dict(anchors, indices.len()) {
        decode_whole_dictionary_indices_sparse(
            DeferredWholeDict {
                anchors,
                ids,
                row_count,
            },
            indices,
            output,
            row_offsets,
            scratch,
        )
    } else {
        let rows = WholeDictionaryRows {
            anchors: anchors.get(),
            ids,
            group_out_offsets: &[],
            row_count,
        };
        decode_whole_dictionary_indices(rows, indices, output, row_offsets, scratch)
    }
}

fn decode_whole_dictionary_mask_auto(
    dict: DeferredWholeDict<'_>,
    selection: MaskSelection<'_>,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    batch_scratch: Option<&mut Vec<u32>>,
) {
    if let Some(table) = dict.anchors.get_if_materialized() {
        let rows = WholeDictionaryRows {
            anchors: table,
            ids: dict.ids,
            group_out_offsets: &[],
            row_count: dict.row_count,
        };
        decode_whole_dictionary_mask(
            rows,
            selection.selection_mask,
            selection.selected_rows,
            output,
            row_offsets,
            batch_scratch,
        );
    } else if should_use_sparse_whole_dict(dict.anchors, selection.selected_rows) {
        decode_whole_dictionary_mask_sparse(dict, selection, output, row_offsets, batch_scratch);
    } else {
        let rows = WholeDictionaryRows {
            anchors: dict.anchors.get(),
            ids: dict.ids,
            group_out_offsets: &[],
            row_count: dict.row_count,
        };
        decode_whole_dictionary_mask(
            rows,
            selection.selection_mask,
            selection.selected_rows,
            output,
            row_offsets,
            batch_scratch,
        );
    }
}

/// Sparse gather-decode `indices` on an unmaterialized `WholeDictionary` block without
/// materializing [`LazyAnchorTable`].
fn decode_whole_dictionary_indices_sparse(
    dict: DeferredWholeDict<'_>,
    indices: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    scratch: Option<&mut CodecScratch>,
) -> Result<(), CodecError> {
    let (resolved_scratch, staged_scratch) = match scratch {
        Some(slot) => (
            Some(&mut slot.batch_offsets),
            Some(&mut slot.staged_offsets),
        ),
        None => (None, None),
    };
    with_u32_scratch(
        resolved_scratch,
        |tls| &tls.batch_offsets,
        |resolved_ids| {
            resolved_ids.clear();
            resolved_ids.reserve(indices.len());
            for &row_u32 in indices {
                if row_u32 >= dict.row_count {
                    return Err(RowError::id_out_of_bounds(row_u32).into());
                }
                resolved_ids.push(dict.ids.get(row_u32 as usize));
            }
            emit_sparse_whole_dictionary_rows(
                dict.anchors,
                resolved_ids,
                output,
                row_offsets,
                staged_scratch,
            )
        },
    )
}

/// Sparse bitmap-native gather on an unmaterialized `WholeDictionary` block without materializing
/// [`LazyAnchorTable`].
fn decode_whole_dictionary_mask_sparse(
    dict: DeferredWholeDict<'_>,
    selection: MaskSelection<'_>,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    batch_scratch: Option<&mut Vec<u32>>,
) {
    with_u32_scratch(
        batch_scratch,
        |tls| &tls.batch_offsets,
        |resolved_ids| {
            let mut group_ids = [0u32; MINI_BLOCK_ROWS];
            collect_whole_dictionary_mask_ids(
                dict.ids,
                dict.row_count as usize,
                selection.selection_mask,
                selection.selected_rows,
                resolved_ids,
                &mut group_ids,
            );
            emit_sparse_whole_dictionary_rows(
                dict.anchors,
                resolved_ids,
                output,
                row_offsets,
                None,
            )
            .expect("mask selection is bounded by block decoded size <= u32::MAX");
        },
    );
}

/// Collect the anchor IDs selected by `selection_mask` into `resolved_ids` without touching the
/// anchor table.
fn collect_whole_dictionary_mask_ids(
    ids: &MiniBlockIds,
    row_count: usize,
    selection_mask: &[u64],
    selected_rows: usize,
    resolved_ids: &mut Vec<u32>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) {
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    resolved_ids.clear();
    resolved_ids.reserve(selected_rows);
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let group_len = (row_count - word_index * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let active = raw_word & word_tail_mask(group_len);
        if active == 0 {
            continue;
        }
        let kind = ids.group_kind(word_index);
        let repeated_id = match kind {
            GroupKind::Constant(id) => Some(id),
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } if (active & exception_mask) == 0 => Some(base_id),
            GroupKind::Packed | GroupKind::Sparse { .. } => None,
        };
        if let Some(anchor_id) = repeated_id {
            resolved_ids.extend(std::iter::repeat_n(anchor_id, active.count_ones() as usize));
        } else if matches!(kind, GroupKind::Packed) && active.count_ones() <= 4 {
            let group_base = word_index * MINI_BLOCK_ROWS;
            let mut bits = active;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                resolved_ids.push(ids.get(group_base + lane));
            }
        } else {
            ids.unpack_group_ids(word_index, group_len, kind, group_ids);
            let mut bits = active;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                resolved_ids.push(group_ids[lane]);
            }
        }
    }
    assert_eq!(
        resolved_ids.len(),
        selected_rows,
        "sparse mask pass collects one anchor id per selected row"
    );
}

fn emit_single_sparse_whole_dictionary_value(
    value: &[u8],
    count: usize,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), CodecError> {
    let total_u64 = (value.len() as u64) * (count as u64);
    let Ok(total_u32) = u32::try_from(total_u64) else {
        return Err(CodecError::OffsetOverflow {
            detail: "decoded byte length exceeds u32::MAX",
        });
    };
    let len_u32: u32 = narrow(value.len());
    row_offsets.clear();
    row_offsets.reserve(count + 1);
    let mut running = 0u32;
    row_offsets.push(0);
    for _ in 0..count {
        running += len_u32;
        row_offsets.push(running);
    }
    if value.is_empty() {
        output.clear();
        return Ok(());
    }
    let total = total_u32 as usize;
    let needed = total + DECODE_BUFFER_PADDING as usize;
    ensure_decode_buf(output, needed);
    let written = copy_repeated_slice(value, count, out_slice_padded(output, needed));
    assert_eq!(written, total);
    output.truncate(total);
    Ok(())
}

fn gather_sparse_whole_dictionary_bytes(
    resolved_positions: &[u32],
    sparse_data: &[u8],
    sparse_offsets: &[u32],
    total: usize,
    output: &mut Vec<u8>,
) {
    if total == 0 {
        output.clear();
        return;
    }
    let needed = total + DECODE_BUFFER_PADDING as usize;
    ensure_decode_buf(output, needed);
    let mut write_offset = 0usize;
    for &pos_u32 in resolved_positions {
        let pos = pos_u32 as usize;
        let start = sparse_offsets[pos] as usize;
        let len = sparse_offsets[pos + 1] as usize - start;
        if len > 0 {
            copy_padded_slice(&sparse_data[start..], len, &mut output[write_offset..]);
            write_offset += len;
        }
    }
    assert_eq!(
        write_offset, total,
        "sparse whole-dictionary copy writes exactly the bytes counted in pass 1"
    );
    output.truncate(total);
}

/// Decode only the unique anchor IDs referenced by `resolved_ids` from `anchors`'s deferred wire
/// payload and write the gathered rows into `output` and `row_offsets`.
fn emit_sparse_whole_dictionary_rows(
    anchors: &LazyAnchorTable,
    resolved_ids: &mut [u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    staged_scratch: Option<&mut Vec<u32>>,
) -> Result<(), CodecError> {
    let mut unique_ids = resolved_ids.to_vec();
    unique_ids.sort_unstable();
    unique_ids.dedup();
    if unique_ids.len() == 1 && unique_ids[0] == 0 && anchors.first_anchor_is_empty() {
        output.clear();
        fill_zero_offsets(row_offsets, resolved_ids.len() + 1);
        return Ok(());
    }
    let deferred = anchors
        .deferred_wire()
        .expect("unmaterialized LazyAnchorTable always carries deferred wire bytes");
    with_query_scratch(
        |tls| &tls.batch_bytes,
        |sparse_data| {
            let mut sparse_offsets = Vec::with_capacity(unique_ids.len() + 1);
            wire::decode_deferred_sorted_anchors_sparse(
                deferred,
                &unique_ids,
                sparse_data,
                &mut sparse_offsets,
            )
            .expect("trusted WholeDictionary anchor wire bytes must decode cleanly");

            if unique_ids.len() == 1 {
                return emit_single_sparse_whole_dictionary_value(
                    &sparse_data[..sparse_offsets[1] as usize],
                    resolved_ids.len(),
                    output,
                    row_offsets,
                );
            }

            with_transactional_offsets(
                row_offsets,
                staged_scratch,
                |tls| &tls.anchor_state,
                |offsets| {
                    offsets.clear();
                    offsets.reserve(resolved_ids.len() + 1);
                    offsets.push(0);
                    let mut total_u64 = 0u64;
                    for slot in resolved_ids.iter_mut() {
                        let pos = unique_ids
                            .binary_search(slot)
                            .expect("every resolved id is present in unique_ids");
                        *slot = narrow(pos);
                        let len = sparse_offsets[pos + 1] - sparse_offsets[pos];
                        total_u64 += u64::from(len);
                        let Ok(running_offset) = u32::try_from(total_u64) else {
                            return Err(CodecError::OffsetOverflow {
                                detail: "decoded byte length exceeds u32::MAX",
                            });
                        };
                        offsets.push(running_offset);
                    }
                    Ok(())
                },
            )?;
            let total = *row_offsets
                .last()
                .expect("emit_sparse_whole_dictionary_rows pushes leading 0")
                as usize;
            gather_sparse_whole_dictionary_bytes(
                resolved_ids,
                sparse_data,
                &sparse_offsets,
                total,
                output,
            );
            Ok(())
        },
    )
}

#[inline(always)]
fn out_slice_padded(output: &mut [u8], needed: usize) -> &mut [u8] {
    &mut output[..needed]
}

/// Gather-decode `indices` for a `WholeDictionary` block, resolving `ids.get` once per row and
/// building `row_offsets` during the single validation/length pass.
fn decode_whole_dictionary_indices(
    rows: WholeDictionaryRows<'_>,
    indices: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    scratch: Option<&mut CodecScratch>,
) -> Result<(), CodecError> {
    let WholeDictionaryRows {
        anchors,
        ids,
        row_count,
        ..
    } = rows;
    let (resolved_scratch, staged_scratch) = match scratch {
        Some(slot) => (
            Some(&mut slot.batch_offsets),
            Some(&mut slot.staged_offsets),
        ),
        None => (None, None),
    };
    with_u32_scratch(
        resolved_scratch,
        |tls| &tls.batch_offsets,
        |resolved_ids| {
            resolved_ids.clear();
            resolved_ids.reserve(indices.len());
            with_transactional_offsets(
                row_offsets,
                staged_scratch,
                |tls| &tls.anchor_state,
                |offsets| {
                    offsets.clear();
                    offsets.reserve(indices.len() + 1);
                    offsets.push(0);
                    let mut total_u64 = 0u64;
                    for &row_u32 in indices {
                        if row_u32 >= row_count {
                            return Err(RowError::id_out_of_bounds(row_u32).into());
                        }
                        let anchor_id = ids.get(row_u32 as usize);
                        resolved_ids.push(anchor_id);
                        total_u64 += anchors.len_of(anchor_id as usize) as u64;
                        let Ok(running_offset) = u32::try_from(total_u64) else {
                            return Err(CodecError::OffsetOverflow {
                                detail: "decoded byte length exceeds u32::MAX",
                            });
                        };
                        offsets.push(running_offset);
                    }
                    Ok(())
                },
            )?;
            let total = *row_offsets
                .last()
                .expect("decode_whole_dictionary_indices pushes leading 0")
                as usize;
            if total == 0 {
                output.clear();
                return Ok(());
            }
            let needed = total + DECODE_BUFFER_PADDING as usize;
            ensure_decode_buf(output, needed);
            let written =
                copy_whole_dictionary_resolved_ids::<false, _>(anchors, resolved_ids, output);
            assert_eq!(
                written, total,
                "whole-dictionary indices copy writes exactly the bytes counted in pass 1"
            );
            output.truncate(total);
            Ok(())
        },
    )
}

/// Copy `resolved_ids` from `anchors` into `out`.
///
/// When `COALESCE_RUNS` is `true` (used by `decode_mask`, where filter masks often select runs of
/// identical IDs), coalesces consecutive identical anchor IDs with doubling-memcpy
/// [`copy_repeated_slice`]. When `false` (used by `decode_indices`, where gathered rows rarely
/// repeat consecutively), avoids the extra per-row run-detection branch.
fn copy_whole_dictionary_resolved_ids<const COALESCE_RUNS: bool, O>(
    anchors: &crate::block::AnchorTable<O>,
    resolved_ids: &[u32],
    out: &mut [u8],
) -> usize {
    let mut write_offset = 0usize;
    if !COALESCE_RUNS {
        for &anchor_id in resolved_ids {
            let anchor_start = anchors.byte_offsets[anchor_id as usize] as usize;
            let len = anchors.byte_offsets[anchor_id as usize + 1] as usize - anchor_start;
            if len > 0 {
                copy_padded_slice(&anchors.data[anchor_start..], len, &mut out[write_offset..]);
                write_offset += len;
            }
        }
        return write_offset;
    }
    let mut index = 0usize;
    while index < resolved_ids.len() {
        let anchor_id = resolved_ids[index];
        let mut run_end = index + 1;
        while run_end < resolved_ids.len() && resolved_ids[run_end] == anchor_id {
            run_end += 1;
        }
        let run_len = run_end - index;
        let anchor_start = anchors.byte_offsets[anchor_id as usize] as usize;
        let len = anchors.byte_offsets[anchor_id as usize + 1] as usize - anchor_start;
        if len > 0 {
            if run_len == 1 {
                copy_padded_slice(&anchors.data[anchor_start..], len, &mut out[write_offset..]);
                write_offset += len;
            } else {
                write_offset += copy_repeated_slice(
                    &anchors.data[anchor_start..anchor_start + len],
                    run_len,
                    &mut out[write_offset..],
                );
            }
        }
        index = run_end;
    }
    write_offset
}

/// Gather-decode `indices` for a `Framed` block, building `row_offsets` during the single
/// validation/length pass.
fn decode_framed_indices(
    framed: FramedRows<'_>,
    indices: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    staged_scratch: Option<&mut Vec<u32>>,
) -> Result<(), CodecError> {
    with_transactional_offsets(
        row_offsets,
        staged_scratch,
        |scratch| &scratch.batch_offsets,
        |offsets| {
            offsets.clear();
            offsets.reserve(indices.len() + 1);
            offsets.push(0);
            let mut total_u64 = 0u64;
            for &row_u32 in indices {
                if row_u32 >= framed.row_count {
                    return Err(RowError::id_out_of_bounds(row_u32).into());
                }
                total_u64 += row_len(framed.row_out_offsets, row_u32 as usize) as u64;
                let Ok(running_offset) = u32::try_from(total_u64) else {
                    return Err(CodecError::OffsetOverflow {
                        detail: "decoded byte length exceeds u32::MAX",
                    });
                };
                offsets.push(running_offset);
            }
            Ok(())
        },
    )?;
    let total = *row_offsets
        .last()
        .expect("decode_framed_indices pushes leading 0") as usize;
    if total == 0 {
        output.clear();
        return Ok(());
    }
    let needed = total + DECODE_BUFFER_PADDING as usize;
    ensure_decode_buf(output, needed);
    decode_framed_indices_bytes(
        framed.prefix,
        framed.row_out_offsets,
        framed.residuals,
        indices,
        row_offsets,
        output,
    );
    output.truncate(total);
    Ok(())
}

/// Bitmap-native gather for a `Framed` block: builds `row_offsets` and a scratch index list in
/// one pass, then dispatches to the 4-quarter ILP gather decoder.
fn decode_framed_mask(
    framed: FramedRows<'_>,
    selection: MaskSelection<'_>,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    batch_scratch: Option<&mut Vec<u32>>,
) {
    let row_count = framed.row_count as usize;
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    with_u32_scratch(
        batch_scratch,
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
            ensure_decode_buf(output, needed);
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
    r: [usize; 5],
    b: [usize; 5],
    safe_end: [usize; 4],
}

impl<'a> IndicesQuarterPlan<'a> {
    fn new(indices: &'a [u32], out_offsets: &'a [u32]) -> Self {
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
                        .zip(out_offsets.windows(2))
                        .map(|(&row_index, pair)| {
                            (
                                row_index as usize,
                                pair[0] as usize,
                                (pair[1] - pair[0]) as usize,
                            )
                        });
                    decode_framed_rows(simd, prefix, rows, out, decode_residual);
                } else {
                    let plan = IndicesQuarterPlan::new(indices, out_offsets);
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

/// Zero-sized [`PrefixCursor`] for `Direct` (`prefix: None`) blocks so 4-quarter gather loops
/// share one implementation with prefixed blocks at zero runtime cost.
#[derive(Clone, Copy)]
struct NoPrefixCursor;

impl<S: Simd> PrefixCursor<S> for NoPrefixCursor {
    #[inline(always)]
    fn write_prefix_fast(&mut self, _simd: S, _row: usize, _target: &mut [u8]) -> usize {
        0
    }
}

/// Decode one gathered row of a `Framed` block into `target` (`+64B` slack).
#[inline(always)]
fn decode_one_framed_row<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    cursor: &mut C,
    row_index: usize,
    total_row_len: usize,
    target: &mut [u8],
    decode_residual: &mut impl FnMut(usize, usize, &mut [u8]),
) {
    if total_row_len == 0 {
        return;
    }
    let prefix_len = cursor.write_prefix_fast(simd, row_index, target);
    let residual_len = total_row_len - prefix_len;
    if residual_len > 0 {
        decode_residual(row_index, residual_len, &mut target[prefix_len..]);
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
            decode_four_quarters(simd, cursor, plan, quarters, &mut decode_residual);
        });
    } else {
        decode_four_quarters(simd, NoPrefixCursor, plan, quarters, &mut decode_residual);
    }
    finish_quarter_tails(simd, prefix, plan, out, &mut decode_residual);
}

#[inline(always)]
fn decode_four_quarters<S: Simd, C: PrefixCursor<S>>(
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
            let start = plan.out_offsets[idx] as usize;
            let total_row_len = plan.out_offsets[idx + 1] as usize - start;
            let local = start - plan.b[q];
            decode_one_framed_row(
                simd,
                &mut cursors[q],
                plan.indices[idx] as usize,
                total_row_len,
                &mut bufs[q][local..],
                decode_residual,
            );
        }
    }
    for q in 0..4 {
        for idx in plan.r[q] + common..plan.safe_end[q] {
            let start = plan.out_offsets[idx] as usize;
            let total_row_len = plan.out_offsets[idx + 1] as usize - start;
            let local = start - plan.b[q];
            decode_one_framed_row(
                simd,
                &mut cursors[q],
                plan.indices[idx] as usize,
                total_row_len,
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
                .zip(plan.out_offsets[plan.safe_end[q]..=plan.r[q + 1]].windows(2))
                .map(|(&row_index, pair)| {
                    (
                        row_index as usize,
                        pair[0] as usize,
                        (pair[1] - pair[0]) as usize,
                    )
                });
            decode_framed_rows(simd, prefix, tail_rows, out, &mut *decode_residual);
            out[boundary..boundary + pad].copy_from_slice(&saved);
        }
    }
}

/// Bitmap-native `WholeDictionary` gather: resolves selected anchor IDs once in pass 1 (caching
/// them in thread-local `batch_offsets` scratch) so pass 2 copies directly without unpacking any
/// mini-block a second time.
fn decode_whole_dictionary_mask(
    rows: WholeDictionaryRows<'_>,
    selection_mask: &[u64],
    selected_rows: usize,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    batch_scratch: Option<&mut Vec<u32>>,
) {
    with_u32_scratch(
        batch_scratch,
        |scratch| &scratch.batch_offsets,
        |resolved_ids| {
            let mut group_ids = [0u32; MINI_BLOCK_ROWS];
            let total = whole_dictionary_mask_offsets(
                rows,
                selection_mask,
                selected_rows,
                row_offsets,
                resolved_ids,
                &mut group_ids,
            );
            if total == 0 {
                out.clear();
                return;
            }
            let needed = total + DECODE_BUFFER_PADDING as usize;
            ensure_decode_buf(out, needed);
            let written =
                copy_whole_dictionary_resolved_ids::<true, _>(rows.anchors, resolved_ids, out);
            assert_eq!(
                written, total,
                "mask pass 2 writes exactly the bytes pass 1 counted"
            );
            out.truncate(total);
        },
    );
}

fn whole_dictionary_mask_offsets(
    rows: WholeDictionaryRows<'_>,
    selection_mask: &[u64],
    selected_rows: usize,
    row_offsets: &mut Vec<u32>,
    resolved_ids: &mut Vec<u32>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> usize {
    let WholeDictionaryRows { anchors, ids, .. } = rows;
    let row_count = rows.row_count as usize;
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    row_offsets.clear();
    row_offsets.reserve(selected_rows + 1);
    row_offsets.push(0);
    resolved_ids.clear();
    resolved_ids.reserve(selected_rows);

    let mut running_offset = 0u32;
    for (word_index, &raw_word) in selection_mask.iter().take(word_count).enumerate() {
        let group_len = (row_count - word_index * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let active = raw_word & word_tail_mask(group_len);
        if active == 0 {
            continue;
        }
        let kind = ids.group_kind(word_index);
        let repeated_id = match kind {
            GroupKind::Constant(id) => Some(id),
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } if (active & exception_mask) == 0 => Some(base_id),
            GroupKind::Packed | GroupKind::Sparse { .. } => None,
        };
        if let Some(anchor_id) = repeated_id {
            running_offset = push_repeated_mask_id(
                anchors,
                anchor_id,
                active.count_ones() as usize,
                running_offset,
                row_offsets,
                resolved_ids,
            );
        } else if matches!(kind, GroupKind::Packed) && active.count_ones() <= 4 {
            let group_base = word_index * MINI_BLOCK_ROWS;
            running_offset = push_active_mask_ids(
                anchors,
                active,
                running_offset,
                row_offsets,
                resolved_ids,
                |lane| ids.get(group_base + lane),
            );
        } else {
            ids.unpack_group_ids(word_index, group_len, kind, group_ids);
            running_offset = push_active_mask_ids(
                anchors,
                active,
                running_offset,
                row_offsets,
                resolved_ids,
                |lane| group_ids[lane],
            );
        }
    }
    assert_eq!(
        row_offsets.len(),
        selected_rows + 1,
        "mask pass 1 writes one offset per selected row plus the end"
    );
    assert_eq!(
        resolved_ids.len(),
        selected_rows,
        "mask pass 1 caches one anchor id per selected row"
    );
    running_offset as usize
}

#[inline(always)]
fn push_active_mask_ids(
    anchors: &AnchorTable<Sorted>,
    mut active: u64,
    mut running_offset: u32,
    row_offsets: &mut Vec<u32>,
    resolved_ids: &mut Vec<u32>,
    mut id_at_lane: impl FnMut(usize) -> u32,
) -> u32 {
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let anchor_id = id_at_lane(lane);
        resolved_ids.push(anchor_id);
        running_offset += narrow::<u32, _>(anchors.len_of(anchor_id as usize));
        row_offsets.push(running_offset);
    }
    running_offset
}

#[inline(always)]
fn push_repeated_mask_id(
    anchors: &AnchorTable<Sorted>,
    anchor_id: u32,
    count: usize,
    mut running_offset: u32,
    row_offsets: &mut Vec<u32>,
    resolved_ids: &mut Vec<u32>,
) -> u32 {
    let len: u32 = narrow(anchors.len_of(anchor_id as usize));
    resolved_ids.extend(std::iter::repeat_n(anchor_id, count));
    for _ in 0..count {
        running_offset += len;
        row_offsets.push(running_offset);
    }
    running_offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::AnchorWireState;
    use crate::codecs::mini_block::MiniBlockIds;

    #[test]
    fn decode_whole_dictionary_mask_covers_constant_sparse_and_packed_paths() {
        let (mut data, mut off) = (Vec::new(), vec![0u32, 0]);
        for i in 1..300usize {
            data.extend_from_slice(format!("anchor-{i:04}-payload").as_bytes());
            off.push(narrow(data.len()));
        }
        data.resize(data.len() + DECODE_BUFFER_PADDING as usize, 0);
        let anchors = AnchorTable::new_sorted(data, off, AnchorWireState::Raw, 19);

        let mut row_ids = vec![5u32; 64];
        row_ids.extend((0..64).map(|l| match l {
            3 => 299,
            19 => 150,
            62 => 0,
            _ => 12,
        }));
        row_ids.extend((0..64).map(|l| match l {
            5 => 42,
            40 => 200,
            _ => 0,
        }));
        row_ids.extend((0..101usize).map(|o| narrow::<u32, _>((o * 13 + 1) % 300)));
        let ids = MiniBlockIds::encode(&row_ids, 300).expect("encode");
        assert!(matches!(ids.group_kind(0), GroupKind::Constant(5)));
        assert!(matches!(
            ids.group_kind(1),
            GroupKind::Sparse { base_id: 12, .. }
        ));
        assert!(matches!(
            ids.group_kind(2),
            GroupKind::Sparse { base_id: 0, .. }
        ));
        assert!(matches!(ids.group_kind(3), GroupKind::Packed));
        assert!(matches!(ids.group_kind(4), GroupKind::Packed));

        let rows = WholeDictionaryRows {
            anchors: &anchors,
            ids: &ids,
            group_out_offsets: &[],
            row_count: narrow(row_ids.len()),
        };
        let masks: [&[u64]; 3] = [
            &[
                0xFF_0000_000F,
                1 | (1 << 10) | (1 << 50),
                1 | (1 << 5) | (1 << 40),
                (1 << 2) | (1 << 31) | (1 << 63),
                1 | (1 << 36),
            ],
            &[
                u64::MAX,
                (1 << 3) | (1 << 19) | (1 << 20) | (1 << 62),
                (1 << 1) | (1 << 2) | (1 << 60),
                0xAAAA_5555_0F0F_F0F0,
                u64::MAX,
            ],
            &[0, 0, 0, 1 | (1 << 15) | (1 << 32) | (1 << 63), 0],
        ];
        let (mut out, mut row_offsets) = (Vec::new(), Vec::new());
        for mask in masks {
            let sel = count_selected_rows(mask, row_ids.len());
            decode_whole_dictionary_mask(rows, mask, sel, &mut out, &mut row_offsets, None);
            let (mut exp_b, mut exp_o) = (Vec::new(), vec![0u32]);
            for (i, &id) in row_ids.iter().enumerate() {
                if ((mask[i / 64] >> (i % 64)) & 1) != 0 {
                    exp_b.extend_from_slice(anchors.slice(id as usize));
                    exp_o.push(narrow(exp_b.len()));
                }
            }
            assert_eq!((&out, &row_offsets), (&exp_b, &exp_o));
        }
    }

    fn build_mixed_whole_dictionary_wire() -> Vec<u8> {
        let dict: Vec<String> = (0..200)
            .map(|i| format!("tenant-{i:03}/endpoint/{}", "x".repeat(i % 17)))
            .collect();
        let mut rows: Vec<&[u8]> = Vec::with_capacity(4096);
        rows.extend(std::iter::repeat_n(dict[5].as_bytes(), 64));
        for lane in 0..64 {
            let idx = match lane {
                2 => 199,
                31 => 0,
                63 => 77,
                _ => 12,
            };
            rows.push(dict[idx].as_bytes());
        }
        for i in 128..4096 {
            rows.push(dict[(i * 37 + 11) % dict.len()].as_bytes());
        }
        let block = crate::FrseCodec::default()
            .encode(&rows)
            .expect("encode WholeDictionary");
        assert_eq!(block.anchor_mode(), crate::AnchorMode::WholeDictionary);
        block.to_bytes()
    }

    #[test]
    fn cold_whole_dictionary_range_stays_lazy_and_matches_warm_and_all() {
        let wire = build_mixed_whole_dictionary_wire();
        let cold = FrseBlock::from_bytes_trusted(&wire, &crate::ReadOptions::default())
            .expect("from_bytes_trusted");
        let warm =
            FrseBlock::from_bytes(&wire, &crate::ReadOptions::default()).expect("from_bytes");
        let is_offsets_init = |b: &FrseBlock| match &b.data {
            BlockData::WholeDictionary {
                group_out_offsets, ..
            } => group_out_offsets.get().is_some(),
            BlockData::Framed { .. } => unreachable!(),
        };
        assert!(!is_offsets_init(&cold));
        assert!(is_offsets_init(&warm));

        let (mut all_bytes, mut all_offsets) = (Vec::new(), Vec::new());
        warm.decode().all(&mut all_bytes, &mut all_offsets);
        let mut all_lens = vec![0u32; warm.row_count() as usize];
        warm.rows()
            .byte_lengths(&mut all_lens)
            .expect("byte_lengths");

        let small_ranges: [Range<u32>; 9] = [
            0..1,
            64..67,
            128..129,
            129..133,
            130..140,
            0..64,
            64..128,
            128..192,
            60..580,
        ];
        let (mut out_c, mut off_c, mut out_w, mut off_w) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for range in small_ranges {
            cold.decode()
                .range(range.clone(), &mut out_c, &mut off_c)
                .expect("cold range");
            assert!(!is_offsets_init(&cold), "range {range:?} stayed lazy");
            warm.decode()
                .range(range.clone(), &mut out_w, &mut off_w)
                .expect("warm range");
            assert_eq!((&out_c, &off_c), (&out_w, &off_w), "range {range:?}");
            let base = all_offsets[range.start as usize] as usize;
            let end = all_offsets[range.end as usize] as usize;
            assert_eq!(out_c.as_slice(), &all_bytes[base..end]);

            let mut range_lens = vec![0u32; (range.end - range.start) as usize];
            cold.rows()
                .byte_lengths_range(range.clone(), &mut range_lens)
                .expect("byte_lengths_range");
            assert_eq!(
                range_lens.as_slice(),
                &all_lens[range.start as usize..range.end as usize]
            );
        }

        cold.decode()
            .range(0..2048, &mut out_c, &mut off_c)
            .expect("large range");
        assert!(is_offsets_init(&cold));
        warm.decode()
            .range(0..2048, &mut out_w, &mut off_w)
            .expect("warm large range");
        assert_eq!((&out_c, &off_c), (&out_w, &off_w));
    }

    fn build_sparse_whole_dict_variants() -> Vec<(&'static str, Vec<u8>)> {
        use std::sync::OnceLock;

        let dict: Vec<String> = (0..256usize)
            .map(|i| {
                format!(
                    "https://logs.example.org/tenant-{:02}/svc-{:02}/item_{:04}?ok=1",
                    i / 32,
                    (i / 4) % 8,
                    i
                )
            })
            .collect();
        let row_count = 4096usize;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        let rows: Vec<&[u8]> = (0..row_count)
            .map(|i| {
                let is_null = i % 19 == 0;
                if !is_null {
                    validity[i / 8] |= 1u8 << (i % 8);
                }
                if is_null || i % 23 == 0 {
                    b"".as_slice()
                } else {
                    dict[(i * 13 + 7) % dict.len()].as_bytes()
                }
            })
            .collect();
        let input = crate::EncodeInput::slices(&rows).with_validity(&validity);
        let mut base = crate::FrseCodec::default()
            .encode_with(input, crate::EncodeOptions::default())
            .expect("encode WholeDictionary");
        assert_eq!(base.anchor_mode(), crate::AnchorMode::WholeDictionary);
        assert!(base.symbol_table.is_some());

        let mut variants = Vec::new();
        // 1. Symbol + FrontCoded
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::FrontCoded {
                wire_compressed: true,
                cached_lcp: None,
                cached_compressed: None,
            };
        }
        base.wire_len = OnceLock::new();
        variants.push(("sym+front_coded", base.to_bytes()));

        // 2. Symbol + Raw
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::Compressed(None);
        }
        base.wire_len = OnceLock::new();
        variants.push(("sym+raw", base.to_bytes()));

        // 3. FrontCoded
        base.symbol_table = None;
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::FrontCoded {
                wire_compressed: false,
                cached_lcp: None,
                cached_compressed: None,
            };
        }
        base.wire_len = OnceLock::new();
        variants.push(("front_coded", base.to_bytes()));

        // 4. Raw
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::Raw;
        }
        base.wire_len = OnceLock::new();
        variants.push(("raw", base.to_bytes()));

        variants
    }

    fn is_anchors_materialized(block: &FrseBlock) -> bool {
        match &block.data {
            BlockData::WholeDictionary { anchors, .. } => anchors.is_materialized(),
            BlockData::Framed { .. } => panic!("expected WholeDictionary"),
        }
    }

    fn expected_from_all(
        all_bytes: &[u8],
        all_offsets: &[u32],
        indices: &[u32],
    ) -> (Vec<u8>, Vec<u32>) {
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(indices.len() + 1);
        offsets.push(0);
        for &row in indices {
            let start = all_offsets[row as usize] as usize;
            let end = all_offsets[row as usize + 1] as usize;
            bytes.extend_from_slice(&all_bytes[start..end]);
            offsets.push(narrow(bytes.len()));
        }
        (bytes, offsets)
    }

    fn build_mask(row_count: usize, selected: &[u32]) -> Vec<u64> {
        let mut mask = vec![0u64; row_count.div_ceil(64)];
        for &row in selected {
            mask[(row / 64) as usize] |= 1u64 << (row % 64);
        }
        mask
    }

    fn assert_matches_rows(
        all_bytes: &[u8],
        all_offsets: &[u32],
        rows: &[u32],
        actual_bytes: &[u8],
        actual_offsets: &[u32],
        context: &str,
    ) {
        let (exp_b, exp_o) = expected_from_all(all_bytes, all_offsets, rows);
        assert_eq!(
            (actual_bytes, actual_offsets),
            (&exp_b[..], &exp_o[..]),
            "{context}"
        );
    }

    fn verify_sparse_whole_dict_variant(label: &str, wire: &[u8]) {
        let warm = FrseBlock::from_bytes(wire, &crate::ReadOptions::default()).expect("from_bytes");
        let row_count_u32 = warm.row_count();
        let row_count = row_count_u32 as usize;
        let (mut all_bytes, mut all_offsets) = (Vec::new(), Vec::new());
        warm.decode().all(&mut all_bytes, &mut all_offsets);

        let cold = FrseBlock::from_bytes_trusted(wire, &crate::ReadOptions::default())
            .expect("from_bytes_trusted");
        assert!(!is_anchors_materialized(&cold), "{label}: starts lazy");
        let (mut out, mut off) = (Vec::new(), Vec::new());

        // Empty, single-row, null, unsorted-duplicate, and sparse mask selections
        cold.decode()
            .indices(&[], &mut out, &mut off)
            .expect("empty indices");
        assert_eq!((&out[..], &off[..]), (&[][..], &[0u32][..]));
        cold.decode()
            .mask(&vec![0u64; row_count.div_ceil(64)], &mut out, &mut off)
            .expect("empty mask");
        assert_eq!((&out[..], &off[..]), (&[][..], &[0u32][..]));

        for single in [0u32, 1, 255, row_count_u32 - 1] {
            cold.decode()
                .indices(&[single], &mut out, &mut off)
                .expect("single index");
            assert_matches_rows(&all_bytes, &all_offsets, &[single], &out, &off, label);
            cold.decode()
                .mask(&build_mask(row_count, &[single]), &mut out, &mut off)
                .expect("single mask");
            assert_matches_rows(&all_bytes, &all_offsets, &[single], &out, &off, label);
        }

        let null_rows: Vec<u32> = (0..10u32).map(|k| k * 19).collect();
        cold.decode()
            .indices(&null_rows, &mut out, &mut off)
            .expect("null indices");
        assert_matches_rows(&all_bytes, &all_offsets, &null_rows, &out, &off, label);
        cold.decode()
            .mask(&build_mask(row_count, &null_rows), &mut out, &mut off)
            .expect("null mask");
        assert_matches_rows(&all_bytes, &all_offsets, &null_rows, &out, &off, label);

        let unsorted_dups = [
            4000, 19, 1, 4000, 777, 0, 23, 1, 1024, 2048, 3072, 19, 512, 512, 99, 15,
        ];
        cold.decode()
            .indices(&unsorted_dups, &mut out, &mut off)
            .expect("unsorted dup indices");
        assert_matches_rows(&all_bytes, &all_offsets, &unsorted_dups, &out, &off, label);

        let mask_rows: Vec<u32> = (0..24u32).map(|k| k * 167 + 3).collect();
        cold.decode()
            .mask(&build_mask(row_count, &mask_rows), &mut out, &mut off)
            .expect("sparse mask");
        assert_matches_rows(&all_bytes, &all_offsets, &mask_rows, &out, &off, label);
        assert!(
            !is_anchors_materialized(&cold),
            "{label}: sparse calls stay lazy"
        );

        // Out-of-bounds index leaves buffers untouched and stays lazy
        let (saved_out, saved_off) = (out.clone(), off.clone());
        assert!(
            cold.decode()
                .indices(&[1, row_count_u32], &mut out, &mut off)
                .is_err()
        );
        assert_eq!((&out, &off), (&saved_out, &saved_off));
        assert!(!is_anchors_materialized(&cold), "{label}: oob stays lazy");

        // Large selection falls back to materialized AnchorTable and matches full decode
        let large_rows: Vec<u32> = (0..1024u32).map(|k| k * 3 + 1).collect();
        let large_mask = build_mask(row_count, &large_rows);
        cold.decode()
            .mask(&large_mask, &mut out, &mut off)
            .expect("large mask");
        assert!(
            is_anchors_materialized(&cold),
            "{label}: large selection materializes"
        );
        assert_matches_rows(&all_bytes, &all_offsets, &large_rows, &out, &off, label);
    }

    #[test]
    fn sparse_whole_dictionary_mask_and_indices_stay_unmaterialized_across_encodings() {
        for (label, wire) in build_sparse_whole_dict_variants() {
            verify_sparse_whole_dict_variant(label, &wire);
        }
    }
}
