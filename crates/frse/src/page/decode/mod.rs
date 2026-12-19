//! Zero-copy [`PageDecoder`] over [`FrsePage`]: full-block (`all`, `all_into`, `all_views`),
//! contiguous range (`range`, `append_range`, `range_views`), gather (`indices`, `indices_views`,
//! `mask`, `mask_range`), and `O(|row_i|)` single-row (`row`, `row_into`) decoding.
//!
//! Submodules:
//! - [`single_row`]: Single-row (`O(|row_i|)`) and gather row-from-group reconstruction.
//! - [`whole_dict`]: `WholeDictionary` range decoders (small-table, flat gather, constant doubling).
//! - [`framed`]: `Direct` and `Delta16` range decoders (`Raw`, `RowLz`, `Symbol`, `Radix`) plus
//!   shared tiled 2-half `Symbol` and `RadixRegs` helpers reused by `page::filter`.
//! - [`gather`]: Hoisted `indices` and `mask_range` gather decoders.
//! - [`views`]: Single-pass / L1-tiled German-string view decoding (`all_views`, `range_views`,
//!   `indices_views`).

mod framed;
mod gather;
mod single_row;
#[cfg(test)]
mod tests;
mod views;
mod whole_dict;

use std::ops::Range;

use framed::decode_framed_range;
pub(in crate::page) use framed::{
    RadixRegs, RadixRow, SYMBOL_2H_MIN_BYTES, SYMBOL_SCRATCH_TILE_BYTES_MAX,
    decode_delta16_symbol_tile, decode_symbol_2h_or_span, delta16_slice_suffix_bytes,
    unpack_delta16_tile_meta,
};
use gather::{
    checked_next_offset, collect_tile_ids, compact_masked_tile, count_tile_mask_bits,
    decode_indices_framed, decode_indices_whole_dict,
};
use single_row::decode_framed_valid_row;
use views::{
    IndicesViewsOut, ViewsOut, compact_masked_tile_views, decode_indices_views_framed,
    decode_indices_views_framed_append, decode_indices_views_whole_dict,
    decode_range_views_inline_scratch, decode_range_views_into, is_inline_only_o1,
    push_views_from_tile,
};
use whole_dict::{FlatDictSlice, decode_from_flat_dict_slice, decode_whole_dictionary_range};

use super::layout::ResidualLayout;
use super::repr::{
    FramedPage, FrsePage, PageKind, PageValidity, WholeDictView, for_each_packed_range_chunk,
};
use super::rows::PageRows;
use crate::codecs::mini_block::IdRangeRun;
use crate::errors::FrseError;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, BITMAP_WORD_SHIFT, BYTE_BIT_MASK, BYTE_SHIFT, is_valid_bit, word_tail_mask,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{SIMD_SLOP, with_slop_vec};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

/// Zero-copy decoding view returned by [`FrsePage::decode`].
#[derive(Debug, Clone, Copy)]
pub struct PageDecoder<'a> {
    page: FrsePage<'a>,
}

impl<'a> PageDecoder<'a> {
    #[inline(always)]
    pub(super) const fn new(page: FrsePage<'a>) -> Self {
        Self { page }
    }

    /// Decode the entire page sequentially into reusable `output` and `row_offsets`.
    ///
    /// For nullable pages, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    ///
    /// **Reuse tip:** Pass a previously decoded `output` buffer directly without calling
    /// `output.clear()` first; reusing the populated length avoids zero-filling the buffer before
    /// overwriting it.
    ///
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let row_count = self.page.row_count() as usize;
        let total_raw = self.page.total_raw_bytes() as usize;
        if row_count == 0 || total_raw == 0 {
            output.clear();
            resize_zeroed_u32(row_offsets, row_count + 1);
            return;
        }
        resize_for_overwrite_u32(row_offsets, row_count + 1);
        let written = with_slop_vec(output, 0, total_raw, |buf| {
            self.decode_range_into(0..self.page.row_count(), buf, row_offsets, total_raw)
                .expect("total_raw_bytes and row_count + 1 are exact")
        });
        debug_assert_eq!(written as usize, total_raw);
    }

    /// Decode the entire page sequentially into caller-sized slices.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `output.len() < page.total_raw_bytes()` or
    /// `row_offsets.len() < page.row_count() + 1`.
    pub fn all_into(&self, output: &mut [u8], row_offsets: &mut [u32]) -> Result<u32, FrseError> {
        let row_count = self.page.row_count() as usize;
        let total_raw = self.page.total_raw_bytes() as usize;
        if output.len() < total_raw {
            return Err(FrseError::buffer_too_small(total_raw as u64));
        }
        if row_offsets.len() < row_count + 1 {
            return Err(FrseError::buffer_too_small((row_count + 1) as u64));
        }
        if row_count == 0 || total_raw == 0 {
            row_offsets[..row_count + 1].fill(0);
            return Ok(0);
        }
        self.decode_range_into(
            0..self.page.row_count(),
            &mut output[..total_raw],
            &mut row_offsets[..row_count + 1],
            total_raw,
        )
    }

    /// Decode a contiguous slice `range` of rows into reusable flat `output` and `row_offsets`.
    ///
    /// **Reuse tip:** Pass a previously decoded `output` buffer directly without calling
    /// `output.clear()` first; reusing the populated length avoids zero-filling the buffer before
    /// overwriting it.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `page.row_count()`.
    pub fn range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let count = (range.end - range.start) as usize;
        if count == 0 || self.page.total_raw_bytes() == 0 {
            output.clear();
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            output.clear();
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        range_bytes
            .checked_add(SIMD_SLOP)
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        resize_for_overwrite_u32(row_offsets, count + 1);
        let result = with_slop_vec(output, 0, range_bytes, |buf| {
            self.decode_range_into(range, buf, row_offsets, range_bytes)
        });
        match result {
            Ok(written) => {
                debug_assert_eq!(written as usize, range_bytes);
                Ok(())
            }
            Err(err) => {
                output.clear();
                Err(err)
            }
        }
    }

    /// Decode a contiguous slice `range` of rows, appending decoded bytes onto `output` while
    /// preserving any existing prefix `output[..base]`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is invalid, or
    /// [`FrseError::LimitExceeded`] if `output.len()` plus decoded bytes overflows `usize`.
    pub fn append_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let count = (range.end - range.start) as usize;
        if count == 0 || self.page.total_raw_bytes() == 0 {
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        let base = output.len();
        base.checked_add(range_bytes)
            .and_then(|n| n.checked_add(SIMD_SLOP))
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        resize_for_overwrite_u32(row_offsets, count + 1);
        let written = with_slop_vec(output, base, range_bytes, |buf| {
            self.decode_range_into(range, buf, row_offsets, range_bytes)
        })?;
        debug_assert_eq!(written as usize, range_bytes);
        Ok(())
    }

    /// Decode the entire page directly into a flat data buffer `output` and 16-byte little-endian
    /// German-string views (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// Each view follows the standard 16-byte German-string / Arrow `BinaryView` layout:
    /// - `len <= 12`: `[len: u32][bytes padded with 0 to 12 bytes]`
    /// - `len > 12`: `[len: u32][prefix: 4B][buffer_id: u32][offset: u32]`
    ///
    /// Returns `true` iff at least one row had `len > 12` and references `output`. When `false`,
    /// `output` is cleared so callers need not retain a backing data buffer.
    ///
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all_views(
        &self,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> bool {
        self.range_views(0..self.page.row_count(), buffer_id, output, out_views)
            .expect("0..row_count is always in bounds")
    }

    /// Decode a contiguous slice `range` of rows directly into a flat data buffer `output` and
    /// 16-byte little-endian German-string views (`out_views`), using `buffer_id` for out-of-line
    /// (`len > 12`) entries.
    ///
    /// Decodes in L1/L2-hot tiles (or directly per row for `Raw`/`RowLz`) so view prefixes and
    /// inline bytes are populated while decoded bytes are cache-hot, avoiding an intermediate
    /// `offsets: Vec<u32>` allocation and cold-cache second pass.
    ///
    /// Returns `Ok(true)` iff at least one row had `len > 12` and references `output`. When
    /// `Ok(false)`, `output` is cleared so callers need not retain a backing data buffer.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `page.row_count()`.
    pub fn range_views(
        &self,
        range: Range<u32>,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        out_views.clear();
        let count = (range.end - range.start) as usize;
        if count == 0 {
            output.clear();
            return Ok(false);
        }
        if self.page.total_raw_bytes() == 0 {
            output.clear();
            out_views.resize(count, 0u128);
            return Ok(false);
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            output.clear();
            out_views.resize(count, 0u128);
            return Ok(false);
        }
        out_views.reserve(count);
        if is_inline_only_o1(self.page, range_bytes)? {
            output.clear();
            decode_range_views_inline_scratch(self.page, range, buffer_id, range_bytes, out_views)?;
            debug_assert_eq!(out_views.len(), count);
            return Ok(false);
        }
        let result = with_slop_vec(output, 0, range_bytes, |buf| {
            decode_range_views_into(
                self.page,
                range,
                ViewsOut {
                    buffer_id,
                    exact_len: narrow(range_bytes),
                    inline_scratch: false,
                    output: buf,
                    views: out_views,
                },
            )
        });
        let has_outlined = match result {
            Ok(outlined) => outlined,
            Err(err) => {
                output.clear();
                return Err(err);
            }
        };
        debug_assert_eq!(out_views.len(), count);
        if !has_outlined {
            output.clear();
        }
        Ok(has_outlined)
    }

    /// Gather-decode arbitrary `row_ids` directly into a flat data buffer `output` and 16-byte
    /// little-endian German-string views (`out_views`), using `buffer_id` for out-of-line
    /// (`len > 12`) entries.
    ///
    /// Each view follows the standard 16-byte German-string / Arrow `BinaryView` layout:
    /// - `len <= 12`: `[len: u32][bytes padded with 0 to 12 bytes]`
    /// - `len > 12`: `[len: u32][prefix: 4B][buffer_id: u32][offset: u32]`
    ///
    /// Returns `Ok(true)` iff at least one selected row had `len > 12` and references `output`
    /// (in which case `output` holds the exact concatenation of all selected rows). When
    /// `Ok(false)`, `output` is cleared without allocating a backing buffer so callers need not
    /// retain one.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    pub fn indices_views(
        &self,
        row_ids: &[u32],
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        let row_count = self.page.row_count();
        for &id in row_ids {
            if id >= row_count {
                return Err(FrseError::id_out_of_bounds(id));
            }
        }
        out_views.clear();
        if row_ids.is_empty() {
            output.clear();
            return Ok(false);
        }
        if self.page.total_raw_bytes() == 0 {
            output.clear();
            out_views.resize(row_ids.len(), 0u128);
            return Ok(false);
        }
        out_views.reserve(row_ids.len());
        let out = IndicesViewsOut {
            row_ids,
            buffer_id,
            output,
            views: out_views,
        };
        let result = match self.page.kind() {
            PageKind::WholeDict(wd) => decode_indices_views_whole_dict(wd, out),
            PageKind::Framed(fp) => decode_indices_views_framed(fp, out),
        };
        let has_outlined = match result {
            Ok(outlined) => outlined,
            Err(err) => {
                output.clear();
                return Err(err);
            }
        };
        debug_assert_eq!(out_views.len(), row_ids.len());
        if !has_outlined {
            output.clear();
        }
        Ok(has_outlined)
    }

    /// Gather-decode arbitrary `row_ids` into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    pub fn indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        let row_count = self.page.row_count();
        for &id in row_ids {
            if id >= row_count {
                return Err(FrseError::id_out_of_bounds(id));
            }
        }
        row_offsets.clear();
        row_offsets.reserve(row_ids.len() + 1);
        row_offsets.push(0);
        if row_ids.is_empty() || self.page.total_raw_bytes() == 0 {
            output.clear();
            row_offsets.resize(row_ids.len() + 1, 0);
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => decode_indices_whole_dict(wd, row_ids, output, row_offsets),
            PageKind::Framed(fp) => decode_indices_framed(fp, row_ids, 0, output, row_offsets),
        }
    }

    /// Gather-decode all rows selected by a 64-bit LSB-first `selection_mask` into reusable flat
    /// `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than
    /// `ceil(row_count / 64)` words.
    pub fn mask(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.mask_range(
            0..self.page.row_count(),
            selection_mask,
            output,
            row_offsets,
        )
    }

    /// Gather-decode all rows within `range` selected by a range-relative 64-bit LSB-first
    /// `selection_mask` into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than `ceil(range.len() / 64)`.
    pub fn mask_range(
        &self,
        range: Range<u32>,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let range_len = (range.end - range.start) as usize;
        let (selected_count, all_selected) = count_mask_bits(selection_mask, range_len)?;
        if all_selected {
            return self.range(range, output, row_offsets);
        }
        if selected_count == 0 || self.page.total_raw_bytes() == 0 {
            output.clear();
            row_offsets.clear();
            row_offsets.resize(selected_count + 1, 0);
            return Ok(());
        }
        // On compressed `Framed` pages (`Symbol`, `Radix`, `RowLz`), bulk SIMD tile decode runs
        // ~3-4x faster per row than scalar `indices` gather, while L1 compaction is ~30 GB/s.
        // Switch to adaptive 256-row tiled bulk-decode + compact once selectivity >= 25%.
        if selected_count.saturating_mul(4) >= range_len
            && let PageKind::Framed(fp) = self.page.kind()
            && !matches!(
                fp.layout.residuals,
                ResidualLayout::Raw { .. } | ResidualLayout::Empty
            )
        {
            return self.mask_range_tiled(
                fp,
                range,
                (selection_mask, selected_count),
                output,
                row_offsets,
            );
        }
        let mut selected_ids = Vec::with_capacity(selected_count);
        for bit_idx in MaskBitIter::new(selection_mask, range_len) {
            selected_ids.push(range.start + narrow::<u32, _>(bit_idx));
        }
        self.indices(&selected_ids, output, row_offsets)
    }

    fn mask_range_tiled(
        &self,
        fp: FramedPage<'_>,
        range: Range<u32>,
        (selection_mask, selected_count): (&[u64], usize),
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        const TILE_WORDS: usize = 4;
        const TILE_ROWS: usize = TILE_WORDS * BITMAP_WORD_BITS;
        const TILE_MAX_BYTES: usize = 256 * 1024;

        let lens = fp.row_lens()?;
        let range_len = (range.end - range.start) as usize;
        let est_bytes = (u64::from(self.page.total_raw_bytes()) * selected_count as u64)
            / u64::from(self.page.row_count().max(1));
        output.clear();
        output.reserve(u64_to_usize(est_bytes));
        row_offsets.clear();
        row_offsets.reserve(selected_count + 1);
        row_offsets.push(0);

        let mut tile_data = Vec::new();
        let mut tile_offs = Vec::new();
        let mut sparse_ids = Vec::with_capacity(TILE_ROWS);
        let mut tile_rel = 0usize;
        while tile_rel < range_len {
            let tile_len = (range_len - tile_rel).min(TILE_ROWS);
            let tile_word_start = tile_rel >> BITMAP_WORD_SHIFT;
            let tile_words = tile_len.div_ceil(BITMAP_WORD_BITS);
            let tile_mask = &selection_mask[tile_word_start..tile_word_start + tile_words];
            let tile_sel = count_tile_mask_bits(tile_mask, tile_len);
            if tile_sel == 0 {
                tile_rel += tile_len;
                continue;
            }
            let tile_start = range.start + narrow::<u32, _>(tile_rel);
            let tile_end = tile_start + narrow::<u32, _>(tile_len);
            if tile_sel == tile_len {
                let base = output.len();
                self.append_range(tile_start..tile_end, output, &mut tile_offs)?;
                for &off in &tile_offs[1..] {
                    row_offsets.push(checked_next_offset(base, off as usize)?);
                }
            } else {
                let tile_bytes = (lens.offset_at(tile_end as usize)
                    - lens.offset_at(tile_start as usize))
                    as usize;
                if tile_sel.saturating_mul(4) >= tile_len && tile_bytes <= TILE_MAX_BYTES {
                    let tile_slice = self.decode_tile_into_scratch(
                        tile_start..tile_end,
                        tile_bytes,
                        &mut tile_data,
                        &mut tile_offs,
                    )?;
                    compact_masked_tile(
                        (&tile_slice[..tile_bytes], &tile_offs),
                        tile_mask,
                        tile_len,
                        output,
                        row_offsets,
                    )?;
                } else {
                    collect_tile_ids(tile_start, tile_mask, tile_len, &mut sparse_ids);
                    let base = output.len();
                    decode_indices_framed(fp, &sparse_ids, base, output, row_offsets)?;
                }
            }
            tile_rel += tile_len;
        }
        Ok(())
    }

    /// Gather-decode all rows selected by a 64-bit LSB-first `selection_mask` directly into a flat
    /// data buffer `output` and 16-byte little-endian German-string views (`out_views`), using
    /// `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// Returns `Ok(true)` iff at least one selected row had `len > 12` and references `output`
    /// (in which case `output` holds the exact concatenation of all selected rows). When
    /// `Ok(false)`, `output` is cleared so callers need not retain a backing buffer.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than
    /// `ceil(row_count / 64)` words.
    pub fn mask_views(
        &self,
        selection_mask: &[u64],
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        self.mask_range_views(
            0..self.page.row_count(),
            selection_mask,
            buffer_id,
            output,
            out_views,
        )
    }

    /// Gather-decode all rows within `range` selected by a range-relative 64-bit LSB-first
    /// `selection_mask` directly into a flat data buffer `output` and 16-byte little-endian
    /// German-string views (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// On compressed `Framed` pages at selectivity `>= 25%`, decodes 256-row L1d-hot tiles and
    /// compacts selected rows directly into `(output, out_views)` in a single pass, avoiding an
    /// intermediate `byte_offsets` allocation and cold-cache second pass.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is invalid, or
    /// [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than `ceil(range.len() / 64)`.
    pub fn mask_range_views(
        &self,
        range: Range<u32>,
        selection_mask: &[u64],
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let range_len = (range.end - range.start) as usize;
        let (selected_count, all_selected) = count_mask_bits(selection_mask, range_len)?;
        if all_selected {
            return self.range_views(range, buffer_id, output, out_views);
        }
        if selected_count == 0 || self.page.total_raw_bytes() == 0 {
            output.clear();
            out_views.clear();
            out_views.resize(selected_count, 0u128);
            return Ok(false);
        }
        if selected_count.saturating_mul(4) >= range_len
            && let PageKind::Framed(fp) = self.page.kind()
            && !matches!(
                fp.layout.residuals,
                ResidualLayout::Raw { .. } | ResidualLayout::Empty
            )
        {
            return self.mask_range_views_tiled(
                fp,
                range,
                (selection_mask, selected_count),
                (buffer_id, output, out_views),
            );
        }
        let mut selected_ids = Vec::with_capacity(selected_count);
        for bit_idx in MaskBitIter::new(selection_mask, range_len) {
            selected_ids.push(range.start + narrow::<u32, _>(bit_idx));
        }
        self.indices_views(&selected_ids, buffer_id, output, out_views)
    }

    fn mask_range_views_tiled(
        &self,
        fp: FramedPage<'_>,
        range: Range<u32>,
        (selection_mask, selected_count): (&[u64], usize),
        (buffer_id, output, out_views): (u32, &mut Vec<u8>, &mut Vec<u128>),
    ) -> Result<bool, FrseError> {
        const TILE_WORDS: usize = 4;
        const TILE_ROWS: usize = TILE_WORDS * BITMAP_WORD_BITS;
        const TILE_MAX_BYTES: usize = 256 * 1024;

        let lens = fp.row_lens()?;
        let inline_only = is_inline_only_o1(self.page, self.page.total_raw_bytes() as usize)?;
        let range_len = (range.end - range.start) as usize;
        output.clear();
        if !inline_only {
            let est_bytes = (u64::from(self.page.total_raw_bytes()) * selected_count as u64)
                / u64::from(self.page.row_count().max(1));
            output.reserve(u64_to_usize(est_bytes));
        }
        out_views.clear();
        out_views.reserve(selected_count);

        let mut scratch = MaskViewsTileScratch {
            tile_data: Vec::new(),
            tile_offs: Vec::new(),
            sparse_ids: Vec::with_capacity(TILE_ROWS),
        };
        let mut has_outlined = false;
        let mut tile_rel = 0usize;
        while tile_rel < range_len {
            let tile_len = (range_len - tile_rel).min(TILE_ROWS);
            let tile_word_start = tile_rel >> BITMAP_WORD_SHIFT;
            let tile_words = tile_len.div_ceil(BITMAP_WORD_BITS);
            let tile_mask = &selection_mask[tile_word_start..tile_word_start + tile_words];
            let tile_sel = count_tile_mask_bits(tile_mask, tile_len);
            if tile_sel > 0 {
                let tile_start = range.start + narrow::<u32, _>(tile_rel);
                let tile_end = tile_start + narrow::<u32, _>(tile_len);
                has_outlined |= self.mask_views_tile_step(
                    (fp, lens),
                    (tile_start..tile_end, tile_mask, tile_sel, TILE_MAX_BYTES),
                    (buffer_id, inline_only),
                    &mut scratch,
                    (output, out_views),
                )?;
            }
            tile_rel += tile_len;
        }
        debug_assert_eq!(out_views.len(), selected_count);
        if !has_outlined {
            output.clear();
        }
        Ok(has_outlined)
    }

    fn mask_views_tile_step(
        &self,
        (fp, lens): (FramedPage<'_>, IndexedPackedU32<'_>),
        (tile_range, tile_mask, tile_sel, tile_max_bytes): (Range<u32>, &[u64], usize, usize),
        (buffer_id, inline_only): (u32, bool),
        scratch: &mut MaskViewsTileScratch,
        (output, out_views): (&mut Vec<u8>, &mut Vec<u128>),
    ) -> Result<bool, FrseError> {
        let tile_len = (tile_range.end - tile_range.start) as usize;
        let tile_bytes = (lens.offset_at(tile_range.end as usize)
            - lens.offset_at(tile_range.start as usize)) as usize;
        if tile_sel == tile_len {
            let cp = fp.const_prefix();
            if inline_only {
                let tile_slice = self.decode_tile_into_scratch(
                    tile_range,
                    tile_bytes,
                    &mut scratch.tile_data,
                    &mut scratch.tile_offs,
                )?;
                let _ = push_views_from_tile(
                    tile_slice,
                    &scratch.tile_offs,
                    cp,
                    (0, buffer_id),
                    false,
                    out_views,
                );
                return Ok(false);
            }
            let base = output.len();
            self.append_range(tile_range, output, &mut scratch.tile_offs)?;
            return Ok(push_views_from_tile(
                &output[base..],
                &scratch.tile_offs,
                cp,
                (narrow(base), buffer_id),
                false,
                out_views,
            ));
        }
        if tile_sel.saturating_mul(4) >= tile_len && tile_bytes <= tile_max_bytes {
            let tile_slice = self.decode_tile_into_scratch(
                tile_range,
                tile_bytes,
                &mut scratch.tile_data,
                &mut scratch.tile_offs,
            )?;
            return compact_masked_tile_views(
                (tile_slice, &scratch.tile_offs),
                (tile_mask, tile_len),
                (buffer_id, inline_only),
                output,
                out_views,
            );
        }
        collect_tile_ids(
            tile_range.start,
            tile_mask,
            tile_len,
            &mut scratch.sparse_ids,
        );
        decode_indices_views_framed_append(
            fp,
            &scratch.sparse_ids,
            buffer_id,
            inline_only,
            output,
            out_views,
        )
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `Ok(true)` if `row_id` is non-null (writing its bytes into `output`), or
    /// `Ok(false)` if `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn row(&self, row_id: u32, output: &mut Vec<u8>) -> Result<bool, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        output.clear();
        if !self.page.is_row_valid(row_id as usize) {
            return Ok(false);
        }
        let len = PageRows::new(self.page).byte_len(row_id)? as usize;
        if len == 0 {
            return Ok(true);
        }
        output.resize(len, 0);
        self.decode_valid_row_into(row_id as usize, output);
        Ok(true)
    }

    /// Strict `O(|row_i|)` exact-slice random-access decode directly into `output`.
    ///
    /// Returns `Ok(None)` if `row_id` is `NULL`, or `Ok(Some(len))` with the exact decoded byte
    /// length; bytes past `output[..len]` are never written.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`, or
    /// [`FrseError::BufferTooSmall`] if `output.len() < page.rows().byte_len(row_id)`.
    #[inline]
    pub fn row_into(&self, row_id: u32, output: &mut [u8]) -> Result<Option<u32>, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        if !self.page.is_row_valid(row_id as usize) {
            return Ok(None);
        }
        let len = PageRows::new(self.page).byte_len(row_id)?;
        if output.len() < len as usize {
            return Err(FrseError::buffer_too_small(u64::from(len)));
        }
        if len > 0 {
            self.decode_valid_row_into(row_id as usize, &mut output[..len as usize]);
        }
        Ok(Some(len))
    }

    /// Copy the LSB-first validity bitmap for contiguous `range` into `output`.
    ///
    /// Returns `Ok(true)` if any row in `range` is `NULL` (writing `ceil(range.len() / 8)` bytes
    /// into `output`), or `Ok(false)` and clears `output` if all rows in `range` are valid.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is invalid.
    pub fn validity_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        Ok(pack_validity_range(
            self.page.page_validity(),
            range.start as usize..range.end as usize,
            output,
        ))
    }

    /// Gather the LSB-first validity bitmap for `row_ids` into `output`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`.
    pub fn validity_indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
        let row_count = self.page.row_count();
        for &id in row_ids {
            if id >= row_count {
                return Err(FrseError::id_out_of_bounds(id));
            }
        }
        Ok(pack_validity_bits(
            self.page.page_validity(),
            row_ids.len(),
            output,
            row_ids.iter().map(|&id| id as usize),
        ))
    }

    /// Gather the LSB-first validity bitmap for rows selected by `selection_mask` into `output`.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `selection_mask` is shorter than required.
    pub fn validity_mask(
        &self,
        selection_mask: &[u64],
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
        let row_count = self.page.row_count() as usize;
        let (selected_count, _) = count_mask_bits(selection_mask, row_count)?;
        Ok(pack_validity_bits(
            self.page.page_validity(),
            selected_count,
            output,
            MaskBitIter::new(selection_mask, row_count),
        ))
    }

    // ============================================================================================
    // Internal decode dispatch
    // ============================================================================================

    fn range_byte_len(&self, range: Range<u32>) -> Result<usize, FrseError> {
        if range.start == 0 && range.end == self.page.row_count() {
            return Ok(self.page.total_raw_bytes() as usize);
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let dict_count = wd.dict_count() as usize;
                let ids_view = wd.ids_view()?;
                let dict_lens_view = wd.dict_row_lens()?;
                let range_len = (range.end - range.start) as usize;
                let mut dict_lens = Vec::new();
                let use_table = range_len >= (dict_count / 2).max(16);
                if use_table {
                    dict_lens.reserve(dict_count);
                    for_each_packed_range_chunk(dict_lens_view, 0..dict_count, |chunk| {
                        dict_lens.extend_from_slice(chunk);
                    });
                }
                let mut total = 0usize;
                ids_view.for_each_range_chunk(range.start as usize..range.end as usize, |chunk| {
                    for &id in chunk {
                        let entry_len = if use_table {
                            dict_lens[id as usize]
                        } else {
                            dict_lens_view.value_at(id as usize)
                        };
                        total += entry_len as usize;
                    }
                });
                Ok(total)
            }
            PageKind::Framed(fp) => {
                let row_lens = fp.row_lens()?;
                let start_off = row_lens.offset_at(range.start as usize);
                let end_off = row_lens.offset_at(range.end as usize);
                end_off
                    .checked_sub(start_off)
                    .map(|len| len as usize)
                    .ok_or(FrseError::CorruptBlock {
                        detail: "row_lens range offsets are non-monotonic",
                    })
            }
        }
    }

    /// Decode a tile into a reusable high-water scratch buffer (`scratch_data`) whose length never
    /// shrinks between tiles, avoiding per-tile `memset(0)` while returning the decoded slice with
    /// `SIMD_SLOP` trailing headroom (empty when `tile_bytes == 0`).
    fn decode_tile_into_scratch<'s>(
        &self,
        range: Range<u32>,
        tile_bytes: usize,
        scratch_data: &'s mut Vec<u8>,
        scratch_offs: &mut Vec<u32>,
    ) -> Result<&'s [u8], FrseError> {
        let count = (range.end - range.start) as usize;
        if count == 0 || tile_bytes == 0 {
            resize_zeroed_u32(scratch_offs, count + 1);
            return Ok(&[]);
        }
        let need = tile_bytes
            .checked_add(SIMD_SLOP)
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        if scratch_data.len() < need {
            scratch_data.resize(need, 0);
        }
        resize_for_overwrite_u32(scratch_offs, count + 1);
        let written =
            self.decode_range_into(range, &mut scratch_data[..need], scratch_offs, tile_bytes)?;
        debug_assert_eq!(written as usize, tile_bytes);
        Ok(&scratch_data[..need])
    }

    fn decode_range_into(
        &self,
        range: Range<u32>,
        output: &mut [u8],
        row_offsets: &mut [u32],
        exact_bytes: usize,
    ) -> Result<u32, FrseError> {
        row_offsets[0] = 0;
        let out = RangeOut {
            output,
            row_offsets,
        };
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                Ok(decode_whole_dictionary_range(wd, range, out, exact_bytes))
            }
            PageKind::Framed(fp) => decode_framed_range(fp, range, out),
        }
    }

    fn decode_valid_row_into(&self, row_id: usize, target: &mut [u8]) {
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let dict_id = wd.ids_view().expect("trusted ids").id_at(row_id);
                let _ = PageDecoder::new(wd.dict_page())
                    .row_into(dict_id, target)
                    .expect("validated dict_page row");
            }
            PageKind::Framed(fp) => decode_framed_valid_row(fp, row_id, target),
        }
    }
}

impl WholeDictView<'_> {
    /// Materialize all `dictionary_count()` dictionary entries in a single pass into `data` and
    /// `offsets` (`dictionary_count() + 1` cumulative `u32` byte offsets starting at `0`),
    /// clearing both buffers first. Works for both flat and compressed dictionary encodings.
    #[inline]
    pub fn materialize_dict(&self, data: &mut Vec<u8>, offsets: &mut Vec<u32>) {
        PageDecoder::new(self.dict_page).all(data, offsets);
    }

    /// Expand all rows of this `WholeDictionary` page directly from a caller-materialized
    /// `(dict_data, dict_offsets)` table (such as from [`Self::materialize_dict`]) into `output`
    /// and `row_offsets`, reusing the fast small-table and repeat-doubling gather kernels without
    /// re-decompressing the embedded dictionary page.
    ///
    /// # Errors
    /// Returns [`FrseError::CorruptBlock`] if `dict_offsets` does not hold
    /// `self.dictionary_count() + 1` monotonic offsets starting at `0` within `dict_data.len()`
    /// or if an unvalidated page contains an out-of-bounds dictionary ID,
    /// [`FrseError::OffsetOverflow`] if the expanded byte length exceeds `u32::MAX`, or
    /// [`FrseError::LimitExceeded`] if adding SIMD padding overflows `usize`.
    pub fn decode_all_from_dict(
        &self,
        dict_data: &[u8],
        dict_offsets: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        let dict_count = self.dictionary_count() as usize;
        if dict_offsets.len() != dict_count + 1
            || dict_offsets[0] != 0
            || dict_offsets[dict_count] as usize > dict_data.len()
            || !dict_offsets.is_sorted()
        {
            return Err(FrseError::CorruptBlock {
                detail: "dict_offsets must be monotonic, start at 0, and stay within dict_data",
            });
        }
        let row_count = self.row_count as usize;
        if row_count == 0 {
            output.clear();
            resize_zeroed_u32(row_offsets, 1);
            return Ok(());
        }
        let exact_u32 = self.checked_decoded_bytes(dict_offsets, dict_count)?;
        if exact_u32 == 0 {
            output.clear();
            resize_zeroed_u32(row_offsets, row_count + 1);
            return Ok(());
        }
        let exact = exact_u32 as usize;
        exact
            .checked_add(SIMD_SLOP)
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        resize_for_overwrite_u32(row_offsets, row_count + 1);
        let written = with_slop_vec(output, 0, exact, |buf| {
            decode_from_flat_dict_slice(
                FlatDictSlice {
                    data: dict_data,
                    offsets: dict_offsets,
                },
                self.ids,
                0..self.row_count,
                RangeOut {
                    output: buf,
                    row_offsets,
                },
                exact,
            )
        });
        debug_assert_eq!(written, exact_u32);
        Ok(())
    }

    fn checked_decoded_bytes(
        &self,
        dict_offsets: &[u32],
        dict_count: usize,
    ) -> Result<u32, FrseError> {
        let mut total_bytes = 0u64;
        let mut id_oob = false;
        self.ids
            .for_each_range_runs(0..self.row_count as usize, |run| match run {
                IdRangeRun::Repeat { id, count } => {
                    let i = id as usize;
                    if i >= dict_count {
                        id_oob = true;
                        return;
                    }
                    let entry_len = u64::from(dict_offsets[i + 1] - dict_offsets[i]);
                    total_bytes =
                        total_bytes.saturating_add(entry_len.saturating_mul(count as u64));
                }
                IdRangeRun::Slice(chunk) => {
                    for &id in chunk {
                        let i = id as usize;
                        if i >= dict_count {
                            id_oob = true;
                            return;
                        }
                        total_bytes = total_bytes
                            .saturating_add(u64::from(dict_offsets[i + 1] - dict_offsets[i]));
                    }
                }
            });
        if id_oob {
            return Err(FrseError::CorruptBlock {
                detail: "WholeDictionary ID out of bounds",
            });
        }
        u32::try_from(total_bytes).map_err(|_| FrseError::OffsetOverflow {
            detail: "decoded WholeDictionary output exceeds u32::MAX",
        })
    }

    /// Decode a single 16-entry dictionary group `group_index` into `out_data` and `out_offsets`
    /// (clearing both buffers first, with `out_offsets[0] == 0`).
    ///
    /// Enables lazy per-group dictionary caching in Arrow/Vortex across any embedded dictionary
    /// encoding (`Direct + Raw`, `Delta16`, `Symbol`, or `Radix`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `group_index >= ceil(dictionary_count / 16)`.
    #[inline]
    pub fn decode_group(
        &self,
        group_index: u32,
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        let dict_count = self.dictionary_count();
        let group_size = self.group_size();
        let num_groups = dict_count.div_ceil(group_size);
        if group_index >= num_groups {
            return Err(FrseError::id_out_of_bounds(group_index));
        }
        let start = group_index * group_size;
        let end = start
            .checked_add(group_size)
            .map_or(dict_count, |e| e.min(dict_count));
        PageDecoder::new(self.dict_page).range(start..end, out_data, out_offsets)
    }

    /// Decode dictionary entry `dictionary_id` into `buf` (clearing `buf` first).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `dictionary_id >= self.dictionary_count()`.
    #[inline]
    pub fn dictionary_entry_into(
        &self,
        dictionary_id: u32,
        buf: &mut Vec<u8>,
    ) -> Result<(), FrseError> {
        let _ = PageDecoder::new(self.dict_page).row(dictionary_id, buf)?;
        Ok(())
    }

    /// Gather-decode arbitrary `dictionary_ids` from the embedded dictionary page into flat
    /// `output` and cumulative `offsets` (`dictionary_ids.len() + 1` entries starting at `0`),
    /// hoisting dictionary section/table setup once across the batch.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= self.dictionary_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    #[inline]
    pub fn gather_dictionary_entries(
        &self,
        dictionary_ids: &[u32],
        output: &mut Vec<u8>,
        offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        PageDecoder::new(self.dict_page).indices(dictionary_ids, output, offsets)
    }

    /// Visit every `(id, entry)` in ascending ID order.
    ///
    /// # Panics
    /// Panics only if this page was opened via [`FrsePage::open_trusted`] on corrupt bytes.
    pub fn for_each_entry(&self, mut visit: impl FnMut(u32, &[u8])) {
        let count = self.dictionary_count();
        if count == 0 {
            return;
        }
        if let Some(flat) = self.flat_data {
            let lens = IndexedPackedU32::open_trusted(
                self.dict_layout.row_lens.slice(self.dict_page.bytes),
                count,
            )
            .expect("trusted or validated dict_page row_lens");
            let mut len_buf = [0u32; PACKED_GROUP_SIZE];
            let mut byte_pos = 0usize;
            for g in 0..lens.group_count() {
                let base = narrow::<u32, _>(g * PACKED_GROUP_SIZE);
                let glen = lens.unpack_group(g, &mut len_buf);
                for (lane, &len) in len_buf[..glen].iter().enumerate() {
                    let end = byte_pos + len as usize;
                    visit(base + narrow::<u32, _>(lane), &flat[byte_pos..end]);
                    byte_pos = end;
                }
            }
            return;
        }
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        let mut start = 0u32;
        while start < count {
            let end = start.checked_add(64).map_or(count, |e| e.min(count));
            PageDecoder::new(self.dict_page)
                .range(start..end, &mut data, &mut offsets)
                .expect("validated dict_page chunk range");
            for (i, w) in offsets.windows(2).enumerate() {
                visit(
                    start + narrow::<u32, _>(i),
                    &data[w[0] as usize..w[1] as usize],
                );
            }
            start = end;
        }
    }
}

struct RangeOut<'a> {
    output: &'a mut [u8],
    row_offsets: &'a mut [u32],
}

struct MaskViewsTileScratch {
    tile_data: Vec<u8>,
    tile_offs: Vec<u32>,
    sparse_ids: Vec<u32>,
}

/// Resize `vec` to `len` zeroed `u32`s using `alloc_zeroed` (`vec![0u32; len]`) when `vec` has no
/// capacity yet, avoiding an explicit `memset(0)` on fresh buffers while preserving caller buffer
/// reuse when `vec.capacity() > 0`.
#[inline(always)]
fn resize_zeroed_u32(vec: &mut Vec<u32>, len: usize) {
    vec.clear();
    if vec.capacity() == 0 {
        *vec = vec![0u32; len];
    } else {
        vec.resize(len, 0);
    }
}

/// Resize `vec` to `len` without clearing already-initialized elements so reused offset buffers
/// skip a full-buffer `memset(0)` when the decoder overwrites `vec[1..len]`. Always resets
/// `vec[0] = 0` when `len > 0`.
#[inline]
fn resize_for_overwrite_u32(vec: &mut Vec<u32>, len: usize) {
    if vec.capacity() == 0 {
        *vec = vec![0u32; len];
    } else {
        vec.resize(len, 0);
        if let Some(first) = vec.first_mut() {
            *first = 0;
        }
    }
}

fn count_mask_bits(selection_mask: &[u64], row_count: usize) -> Result<(usize, bool), FrseError> {
    let required_words = row_count.div_ceil(BITMAP_WORD_BITS);
    if selection_mask.len() < required_words {
        return Err(FrseError::buffer_too_small(required_words as u64));
    }
    let mut all_selected = true;
    let mut selected_count = 0usize;
    for (word_idx, &word) in selection_mask.iter().take(required_words).enumerate() {
        let count = (row_count - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        let tail = word_tail_mask(count);
        let masked = word & tail;
        if masked != tail {
            all_selected = false;
        }
        selected_count += masked.count_ones() as usize;
    }
    Ok((selected_count, all_selected))
}

struct MaskBitIter<'a> {
    mask: &'a [u64],
    word_idx: u32,
    required_words: u32,
    row_count: u32,
    bits: u64,
}

impl<'a> MaskBitIter<'a> {
    #[inline]
    fn new(mask: &'a [u64], row_count: usize) -> Self {
        Self {
            mask,
            word_idx: 0,
            required_words: narrow(row_count.div_ceil(BITMAP_WORD_BITS)),
            row_count: narrow(row_count),
            bits: 0,
        }
    }
}

impl Iterator for MaskBitIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.bits == 0 {
            if self.word_idx >= self.required_words {
                return None;
            }
            let w = self.word_idx as usize;
            let count = (self.row_count as usize - w * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            self.bits = self.mask[w] & word_tail_mask(count);
            self.word_idx += 1;
        }
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some((self.word_idx as usize - 1) * BITMAP_WORD_BITS + bit)
    }
}

/// Fast byte-aligned / `u64`-shifted contiguous validity slice copy (avoids 1-bit-at-a-time
/// extraction for `validity_range`).
#[inline]
fn pack_validity_range(
    validity: PageValidity<'_>,
    range: Range<usize>,
    output: &mut Vec<u8>,
) -> bool {
    output.clear();
    let count = range.end - range.start;
    if count == 0 {
        return false;
    }
    let out_bytes = count.div_ceil(8);
    match validity {
        PageValidity::AllValid => false,
        PageValidity::AllNull => {
            output.resize(out_bytes, 0);
            true
        }
        PageValidity::Bitmap(src) => {
            output.resize(out_bytes, 0);
            let start_byte = range.start >> BYTE_SHIFT;
            let bit_shift = range.start & BYTE_BIT_MASK;
            if bit_shift == 0 {
                output.copy_from_slice(&src[start_byte..start_byte + out_bytes]);
            } else {
                let rshift = 64 - bit_shift;
                let mut dst_off = 0usize;
                while dst_off + 8 <= out_bytes && start_byte + dst_off + 9 <= src.len() {
                    let sb = start_byte + dst_off;
                    let lo = u64::from_le_bytes([
                        src[sb],
                        src[sb + 1],
                        src[sb + 2],
                        src[sb + 3],
                        src[sb + 4],
                        src[sb + 5],
                        src[sb + 6],
                        src[sb + 7],
                    ]);
                    let hi = u64::from(src[sb + 8]);
                    let word = (lo >> bit_shift) | (hi << rshift);
                    output[dst_off..dst_off + 8].copy_from_slice(&word.to_le_bytes());
                    dst_off += 8;
                }
                while dst_off < out_bytes {
                    let sb = start_byte + dst_off;
                    let lo = src[sb] >> bit_shift;
                    let hi = src.get(sb + 1).copied().unwrap_or(0) << (8 - bit_shift);
                    output[dst_off] = lo | hi;
                    dst_off += 1;
                }
            }
            let full_bytes = count >> BYTE_SHIFT;
            let rem_bits = count & BYTE_BIT_MASK;
            if rem_bits != 0 {
                output[out_bytes - 1] &= (1u8 << rem_bits) - 1;
            }
            let (words, tail_full) = output[..full_bytes].as_chunks::<8>();
            let any_null = words.iter().any(|&w| u64::from_le_bytes(w) != u64::MAX)
                || tail_full.iter().any(|&b| b != u8::MAX)
                || (rem_bits != 0 && output[out_bytes - 1] != ((1u8 << rem_bits) - 1));
            if !any_null {
                output.clear();
            }
            any_null
        }
    }
}

#[inline]
fn pack_validity_bits(
    validity: PageValidity<'_>,
    count: usize,
    output: &mut Vec<u8>,
    row_ids: impl Iterator<Item = usize>,
) -> bool {
    output.clear();
    if count == 0 {
        return false;
    }
    match validity {
        PageValidity::AllValid => false,
        PageValidity::AllNull => {
            output.resize(count.div_ceil(8), 0);
            true
        }
        PageValidity::Bitmap(src) => {
            output.resize(count.div_ceil(8), 0);
            let mut any_null = false;
            for (out_idx, row_idx) in row_ids.enumerate() {
                if is_valid_bit(Some(src), row_idx) {
                    output[out_idx >> BYTE_SHIFT] |= 1u8 << (out_idx & BYTE_BIT_MASK);
                } else {
                    any_null = true;
                }
            }
            if !any_null {
                output.clear();
            }
            any_null
        }
    }
}

fn unpack_all_offsets(view: &IndexedPackedU32<'_>, count: usize, offsets: &mut Vec<u32>) -> u32 {
    offsets.clear();
    offsets.reserve(count + 1);
    offsets.push(0);
    let mut cum = 0u32;
    let mut max_len = 0u32;
    for_each_packed_range_chunk(*view, 0..count, |chunk| {
        for &len in chunk {
            max_len = max_len.max(len);
            cum += len;
            offsets.push(cum);
        }
    });
    max_len
}
