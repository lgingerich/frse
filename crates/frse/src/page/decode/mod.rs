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

/// Reusable decoder handle over a borrowed [`FrsePage`].
///
/// Created via [`FrsePage::into_pinned`]. Alias for [`PageDecoder`], which caches unpacked
/// `SymbolTable` and `RadixExceptions` metadata in a per-thread LRU cache.
pub type FrsePinnedPage<'a> = PageDecoder<'a>;

use std::ops::Range;

use framed::decode_framed_range;
pub(in crate::page) use framed::{
    FramedTileScratch, decode_framed_range_with_scratch, scan_clean_direct_radix_const_len,
};
pub(in crate::page) use gather::decode_indices_framed;
use gather::{
    checked_next_offset, collect_tile_ids, compact_masked_tile, decode_indices_whole_dict,
};
pub(in crate::page) use single_row::decode_framed_row_from_group;
use single_row::decode_framed_valid_row;
use views::{
    IndicesViewsOut, ViewsOut, compact_masked_tile_views, decode_constant_indices_views,
    decode_constant_range_views, decode_indices_views_framed, decode_indices_views_framed_append,
    decode_indices_views_whole_dict, decode_range_views_inline_scratch, decode_range_views_into,
    is_inline_only_o1, push_views_from_tile, try_decode_range_views_whole_dict_zero_exp,
};
use whole_dict::{
    FlatDictSlice, decode_from_flat_dict_slice, decode_whole_dictionary_range, fill_repeated_bytes,
};

use super::layout::ResidualLayout;
use super::repr::{
    ConstantPage, FramedPage, FrsePage, PageKind, PageValidity, WholeDictView,
    for_each_packed_range_chunk,
};
use crate::codecs::mini_block::IdRangeRun;
use crate::errors::FrseError;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, BITMAP_WORD_SHIFT, BYTE_BIT_MASK, BYTE_SHIFT, extract_validity_range,
    word_tail_mask,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{SIMD_SLOP, with_slop_vec};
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

    /// Borrow the underlying [`FrsePage`].
    #[inline(always)]
    #[must_use]
    pub const fn page(&self) -> FrsePage<'a> {
        self.page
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
            self.decode_range_into(0..self.page.row_count(), buf, row_offsets)
                .expect("total_raw_bytes and row_count + 1 are exact")
        });
        assert_eq!(
            written as usize, total_raw,
            "decoded byte count must match page total_raw_bytes"
        );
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
    ///
    /// # Panics
    /// Panics only if an internal decode invariant is violated on a trusted wire buffer.
    pub fn range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.range_impl::<false>(range, output, row_offsets)
    }

    /// Decode a contiguous slice `range` of rows, appending decoded bytes onto `output` while
    /// preserving any existing prefix `output[..base]`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is invalid, or
    /// [`FrseError::LimitExceeded`] if `output.len()` plus decoded bytes overflows `usize`.
    ///
    /// # Panics
    /// Panics only if an internal decode invariant is violated on a trusted wire buffer.
    pub fn append_range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.range_impl::<true>(range, output, row_offsets)
    }

    #[inline(always)]
    fn range_impl<const APPEND: bool>(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let count = (range.end - range.start) as usize;
        if count == 0 || self.page.total_raw_bytes() == 0 {
            if !APPEND {
                output.clear();
            }
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            if !APPEND {
                output.clear();
            }
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        let base = if APPEND { output.len() } else { 0 };
        base.checked_add(range_bytes)
            .and_then(|n| n.checked_add(SIMD_SLOP))
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        resize_for_overwrite_u32(row_offsets, count + 1);
        let result = with_slop_vec(output, base, range_bytes, |buf| {
            self.decode_range_into(range, buf, row_offsets)
        });
        match result {
            Ok(written) => {
                assert_eq!(
                    written as usize, range_bytes,
                    "decoded byte count must match range_bytes"
                );
                Ok(())
            }
            Err(err) => {
                if !APPEND {
                    output.clear();
                }
                Err(err)
            }
        }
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
    ///
    /// # Panics
    /// Panics only if an internal decode invariant is violated on a trusted wire buffer.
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
        if let Some(has_outlined) =
            self.try_range_views_fast(range.clone(), count, buffer_id, output, out_views)?
        {
            return Ok(has_outlined);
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
            assert_eq!(out_views.len(), count, "inline-scratch view count mismatch");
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
        assert_eq!(out_views.len(), count, "range_views output count mismatch");
        if !has_outlined {
            output.clear();
        }
        Ok(has_outlined)
    }

    fn try_range_views_fast(
        &self,
        range: Range<u32>,
        count: usize,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<Option<bool>, FrseError> {
        if let PageKind::Constant(c) = self.page.kind() {
            let has_outlined = decode_constant_range_views(c, range, buffer_id, output, out_views);
            assert_eq!(out_views.len(), count, "constant view count mismatch");
            return Ok(Some(has_outlined));
        }
        if let PageKind::WholeDict(wd) = self.page.kind()
            && let Some(has_outlined) =
                try_decode_range_views_whole_dict_zero_exp(wd, range, buffer_id, output, out_views)?
        {
            assert_eq!(out_views.len(), count, "zero-exp dict view count mismatch");
            return Ok(Some(has_outlined));
        }
        Ok(None)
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
    /// (for `WholeDictionary` pages, `output` holds the deduplicated dictionary buffer rather than
    /// expanded row copies). When `Ok(false)`, `output` is cleared without allocating a backing
    /// buffer so callers need not retain one.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    ///
    /// # Panics
    /// Panics only if an internal decode invariant is violated on a trusted wire buffer.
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
            PageKind::Constant(c) => Ok(decode_constant_indices_views(
                c,
                out.row_ids,
                out.buffer_id,
                out.output,
                out.views,
            )),
            PageKind::Framed(fp) => decode_indices_views_framed(fp, out),
        };
        let has_outlined = match result {
            Ok(outlined) => outlined,
            Err(err) => {
                output.clear();
                return Err(err);
            }
        };
        assert_eq!(
            out_views.len(),
            row_ids.len(),
            "indices_views output count must match row_ids"
        );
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
            PageKind::Constant(c) => decode_constant_indices(c, row_ids, output, row_offsets),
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
        match self.plan_mask_range(range.clone(), selection_mask)? {
            MaskRangePlan::All => self.range(range, output, row_offsets),
            MaskRangePlan::Empty(selected_count) => {
                output.clear();
                row_offsets.clear();
                row_offsets.resize(selected_count + 1, 0);
                Ok(())
            }
            MaskRangePlan::Tiled(fp, selected_count) => self.mask_range_tiled(
                fp,
                range,
                (selection_mask, selected_count),
                output,
                row_offsets,
            ),
            MaskRangePlan::Sparse(selected_ids) => self.indices(&selected_ids, output, row_offsets),
        }
    }

    fn plan_mask_range(
        &self,
        range: Range<u32>,
        selection_mask: &[u64],
    ) -> Result<MaskRangePlan<'a>, FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let range_len = (range.end - range.start) as usize;
        let (selected_count, all_selected) = count_mask_bits(selection_mask, range_len)?;
        if all_selected {
            return Ok(MaskRangePlan::All);
        }
        if selected_count == 0 || self.page.total_raw_bytes() == 0 {
            return Ok(MaskRangePlan::Empty(selected_count));
        }
        // On compressed `Framed` pages (`Symbol`, `Radix`, `RowLz`), bulk SIMD tile decode runs
        // ~3-4x faster per row than scalar `indices` gather, while L1 compaction is ~30 GB/s.
        // Switch to adaptive 256-row tiled bulk-decode + compact once selectivity >= 25%.
        if let Some(fp) = self.tiled_mask_framed_page(selected_count, range_len) {
            return Ok(MaskRangePlan::Tiled(fp, selected_count));
        }
        let mut selected_ids = Vec::with_capacity(selected_count);
        let _ = for_each_mask_bit(selection_mask, range_len, |bit_idx| {
            selected_ids.push(range.start + narrow::<u32, _>(bit_idx));
            Ok(())
        });
        Ok(MaskRangePlan::Sparse(selected_ids))
    }

    fn mask_range_tiled(
        &self,
        fp: FramedPage<'_>,
        range: Range<u32>,
        (selection_mask, selected_count): (&[u64], usize),
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        let lens = fp.row_lens()?;
        output.clear();
        output.reserve(self.estimate_selected_bytes(selected_count));
        row_offsets.clear();
        row_offsets.reserve(selected_count + 1);
        row_offsets.push(0);

        for_each_mask_tile(lens, range, selection_mask, |tile, scratch| {
            if tile.is_full() {
                let base = output.len();
                self.append_range(tile.range, output, &mut scratch.tile_offs)?;
                for &off in &scratch.tile_offs[1..] {
                    row_offsets.push(checked_next_offset(base, off as usize)?);
                }
            } else if tile.use_bulk_compact() {
                let tile_bytes = tile.bytes as usize;
                let tile_slice = self.decode_tile_into_scratch(
                    tile.range,
                    tile_bytes,
                    &mut scratch.tile_data,
                    &mut scratch.tile_offs,
                )?;
                compact_masked_tile(
                    (&tile_slice[..tile_bytes], &scratch.tile_offs),
                    tile.mask,
                    tile.row_count as usize,
                    output,
                    row_offsets,
                )?;
            } else {
                collect_tile_ids(
                    tile.range.start,
                    tile.mask,
                    tile.row_count as usize,
                    &mut scratch.sparse_ids,
                );
                let base = output.len();
                decode_indices_framed(fp, &scratch.sparse_ids, base, output, row_offsets)?;
            }
            Ok(())
        })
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
        match self.plan_mask_range(range.clone(), selection_mask)? {
            MaskRangePlan::All => self.range_views(range, buffer_id, output, out_views),
            MaskRangePlan::Empty(selected_count) => {
                output.clear();
                out_views.clear();
                out_views.resize(selected_count, 0u128);
                Ok(false)
            }
            MaskRangePlan::Tiled(fp, selected_count) => self.mask_range_views_tiled(
                fp,
                range,
                (selection_mask, selected_count),
                (buffer_id, output, out_views),
            ),
            MaskRangePlan::Sparse(selected_ids) => {
                self.indices_views(&selected_ids, buffer_id, output, out_views)
            }
        }
    }

    fn mask_range_views_tiled(
        &self,
        fp: FramedPage<'_>,
        range: Range<u32>,
        (selection_mask, selected_count): (&[u64], usize),
        (buffer_id, output, out_views): (u32, &mut Vec<u8>, &mut Vec<u128>),
    ) -> Result<bool, FrseError> {
        let lens = fp.row_lens()?;
        // Never trust an unvalidated `total_raw_bytes <= 12` header field on `open_trusted` pages;
        // derive `inline_only` only from validated totals or an exact `Constant` `row_lens`.
        let inline_only = (self.page.validated && self.page.total_raw_bytes() <= 12)
            || lens.constant_value().is_some_and(|v| v <= 12);
        output.clear();
        if !inline_only {
            output.reserve(self.estimate_selected_bytes(selected_count));
        }
        out_views.clear();
        out_views.reserve(selected_count);

        let mut has_outlined = false;
        let result = for_each_mask_tile(lens, range, selection_mask, |tile, scratch| {
            has_outlined |= self.mask_views_tile_step(
                fp,
                tile,
                (buffer_id, inline_only),
                scratch,
                (output, out_views),
            )?;
            Ok(())
        });
        if let Err(err) = result {
            output.clear();
            return Err(err);
        }
        assert_eq!(
            out_views.len(),
            selected_count,
            "mask_range_views output count must match selected_count"
        );
        if !has_outlined {
            output.clear();
        }
        Ok(has_outlined)
    }

    fn mask_views_tile_step(
        &self,
        fp: FramedPage<'_>,
        tile: MaskTile<'_>,
        (buffer_id, inline_only): (u32, bool),
        scratch: &mut MaskTileScratch,
        (output, out_views): (&mut Vec<u8>, &mut Vec<u128>),
    ) -> Result<bool, FrseError> {
        let tile_row_count = tile.row_count as usize;
        let tile_bytes = tile.bytes as usize;
        if tile.is_full() {
            let cp = fp.const_prefix();
            if inline_only {
                let tile_slice = self.decode_tile_into_scratch(
                    tile.range,
                    tile_bytes,
                    &mut scratch.tile_data,
                    &mut scratch.tile_offs,
                )?;
                if push_views_from_tile(
                    tile_slice,
                    &scratch.tile_offs,
                    cp,
                    (0, buffer_id),
                    false,
                    out_views,
                ) {
                    return Err(FrseError::CorruptBlock {
                        detail: "inline-only masked view tile contained out-of-line row",
                    });
                }
                return Ok(false);
            }
            let base = output.len();
            self.append_range(tile.range, output, &mut scratch.tile_offs)?;
            return Ok(push_views_from_tile(
                &output[base..],
                &scratch.tile_offs,
                cp,
                (narrow(base), buffer_id),
                false,
                out_views,
            ));
        }
        if tile.use_bulk_compact() {
            let tile_slice = self.decode_tile_into_scratch(
                tile.range,
                tile_bytes,
                &mut scratch.tile_data,
                &mut scratch.tile_offs,
            )?;
            return compact_masked_tile_views(
                (tile_slice, &scratch.tile_offs),
                (tile.mask, tile_row_count),
                (buffer_id, inline_only),
                output,
                out_views,
            );
        }
        collect_tile_ids(
            tile.range.start,
            tile.mask,
            tile_row_count,
            &mut scratch.sparse_ids,
        );
        decode_indices_views_framed_append(
            fp,
            IndicesViewsOut {
                row_ids: &scratch.sparse_ids,
                buffer_id,
                output,
                views: out_views,
            },
            inline_only,
        )
    }

    #[inline]
    fn tiled_mask_framed_page(
        &self,
        selected_count: usize,
        range_len: usize,
    ) -> Option<FramedPage<'a>> {
        if selected_count.saturating_mul(4) < range_len {
            return None;
        }
        match self.page.kind() {
            PageKind::Framed(fp)
                if !matches!(
                    fp.layout.residuals,
                    ResidualLayout::Raw { .. } | ResidualLayout::Empty
                ) =>
            {
                Some(fp)
            }
            _ => None,
        }
    }

    #[inline]
    fn estimate_selected_bytes(&self, selected_count: usize) -> usize {
        let est = (u64::from(self.page.total_raw_bytes()) * selected_count as u64)
            / u64::from(self.page.row_count().max(1));
        u64_to_usize(est)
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
        let len = self.page.byte_len(row_id)? as usize;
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
        let len = self.page.byte_len(row_id)?;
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
        let mut it = row_ids.iter();
        Ok(pack_validity_bits(
            self.page.page_validity(),
            row_ids.len(),
            output,
            || it.next().map(|&id| id as usize),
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
        let required_words = row_count.div_ceil(BITMAP_WORD_BITS);
        let (mut wi, mut cur_word) = (0usize, 0u64);
        Ok(pack_validity_bits(
            self.page.page_validity(),
            selected_count,
            output,
            || loop {
                if cur_word != 0 {
                    let lane = cur_word.trailing_zeros() as usize;
                    cur_word &= cur_word - 1;
                    return Some((wi - 1) * BITMAP_WORD_BITS + lane);
                }
                if wi >= required_words {
                    return None;
                }
                let bits = (row_count - wi * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
                cur_word = selection_mask[wi] & word_tail_mask(bits);
                wi += 1;
            },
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
            PageKind::Constant(c) => constant_range_byte_len(c, range),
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
        let written = self.decode_range_into(range, &mut scratch_data[..need], scratch_offs)?;
        assert_eq!(
            written as usize, tile_bytes,
            "decoded tile byte count must match tile_bytes"
        );
        Ok(&scratch_data[..need])
    }

    fn decode_range_into(
        &self,
        range: Range<u32>,
        output: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<u32, FrseError> {
        row_offsets[0] = 0;
        let out = RangeOut {
            output,
            row_offsets,
        };
        match self.page.kind() {
            PageKind::WholeDict(wd) => Ok(decode_whole_dictionary_range(wd, range, out)),
            PageKind::Constant(c) => decode_constant_range(c, range, out),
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
            PageKind::Constant(c) => target.copy_from_slice(c.value()),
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
    ///
    /// # Panics
    /// Panics only if an internal decode invariant is violated on a trusted wire buffer.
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
            )
        });
        assert_eq!(
            written, exact_u32,
            "decoded dict byte count must match exact_u32"
        );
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
        if let Some(flat) = self.flat {
            let mut byte_pos = 0usize;
            let mut id = 0u32;
            for_each_packed_range_chunk(flat.lens, 0..count as usize, |chunk| {
                for &len in chunk {
                    let end = byte_pos + len as usize;
                    visit(id, &flat.data[byte_pos..end]);
                    byte_pos = end;
                    id += 1;
                }
            });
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

pub(in crate::page) struct RangeOut<'a> {
    pub(in crate::page) output: &'a mut [u8],
    pub(in crate::page) row_offsets: &'a mut [u32],
}

pub(in crate::page) enum RadixRegs<S: fearless_simd::Simd> {
    Nibble16(crate::codecs::radix::NibbleSimdRegisters<S>),
    SkeletonNibble16Fast {
        nibble: crate::codecs::radix::NibbleSimdRegisters<S>,
        skel: crate::codecs::radix::SkeletonSimdRegisters<S>,
    },
    SkeletonNibble16General(crate::codecs::radix::NibbleSimdRegisters<S>),
    Radix64(crate::codecs::radix::Radix64SimdRegisters<S>),
}

impl<S: fearless_simd::Simd> RadixRegs<S> {
    #[inline(always)]
    pub(in crate::page) fn load(simd: S, meta: &super::repr::ParsedRadixMeta) -> Self {
        use crate::codecs::radix::{
            NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters,
        };
        match meta {
            super::repr::ParsedRadixMeta::Nibble16 { alphabet } => {
                Self::Nibble16(NibbleSimdRegisters::load(simd, alphabet))
            }
            super::repr::ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                let nibble = NibbleSimdRegisters::load(simd, alphabet);
                let skel = SkeletonSimdRegisters::load(simd, skeleton);
                if skel.uses_fast_path() {
                    Self::SkeletonNibble16Fast { nibble, skel }
                } else {
                    Self::SkeletonNibble16General(nibble)
                }
            }
            super::repr::ParsedRadixMeta::Radix64 { alphabet } => {
                Self::Radix64(Radix64SimdRegisters::load(simd, alphabet))
            }
        }
    }
}

/// Dispatch a monomorphized SIMD row-decode closure for `(regs, meta)` without trait/visitor
/// boilerplate.
macro_rules! dispatch_radix_kernel {
    ($simd:expr, $regs:expr, $meta:expr, |$decode:ident| $body:expr) => {
        match ($regs, $meta) {
            (&$crate::page::decode::RadixRegs::Nibble16(nibble), _) => {
                let $decode = move |packed: &[u8], _plen: usize, res_len: usize, dst: &mut [u8]| {
                    $crate::codecs::radix::decode_nibble16_simd(
                        $simd, packed, res_len, nibble, dst,
                    );
                };
                $body
            }
            (
                &$crate::page::decode::RadixRegs::Radix64(r64),
                $crate::page::repr::ParsedRadixMeta::Radix64 { alphabet },
            ) => {
                let $decode = move |packed: &[u8], plen: usize, res_len: usize, dst: &mut [u8]| {
                    $crate::codecs::radix::decode_radix64_simd(
                        packed,
                        0..plen,
                        res_len,
                        r64,
                        alphabet,
                        dst,
                    );
                };
                $body
            }
            (
                &$crate::page::decode::RadixRegs::SkeletonNibble16Fast { nibble, skel },
                $crate::page::repr::ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
            ) => {
                let $decode =
                    move |packed: &[u8], _plen: usize, _res_len: usize, dst: &mut [u8]| {
                        skeleton.decode_fast_simd($simd, packed, nibble, skel, dst);
                    };
                $body
            }
            (
                &$crate::page::decode::RadixRegs::SkeletonNibble16General(nibble),
                $crate::page::repr::ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
            ) => {
                let $decode =
                    move |packed: &[u8], _plen: usize, _res_len: usize, dst: &mut [u8]| {
                        skeleton.decode_simd($simd, packed, nibble, dst);
                    };
                $body
            }
            _ => unreachable!("RadixRegs::load always matches ctx.meta"),
        }
    };
}
pub(super) use dispatch_radix_kernel;

const MASK_TILE_WORDS: usize = 4;
const MASK_TILE_ROWS: usize = MASK_TILE_WORDS * BITMAP_WORD_BITS;
const MASK_TILE_MAX_BYTES: usize = 256 * 1024;

struct MaskTile<'a> {
    range: Range<u32>,
    mask: &'a [u64],
    row_count: u32,
    selected: u32,
    bytes: u32,
}

impl MaskTile<'_> {
    #[inline(always)]
    const fn is_full(&self) -> bool {
        self.selected == self.row_count
    }

    #[inline(always)]
    const fn use_bulk_compact(&self) -> bool {
        (self.selected as usize).saturating_mul(4) >= self.row_count as usize
            && (self.bytes as usize) <= MASK_TILE_MAX_BYTES
    }
}

struct MaskTileScratch {
    tile_data: Vec<u8>,
    tile_offs: Vec<u32>,
    sparse_ids: Vec<u32>,
}

fn for_each_mask_tile(
    lens: IndexedPackedU32<'_>,
    range: Range<u32>,
    selection_mask: &[u64],
    mut visit: impl FnMut(MaskTile<'_>, &mut MaskTileScratch) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let range_len = (range.end - range.start) as usize;
    let mut scratch = MaskTileScratch {
        tile_data: Vec::new(),
        tile_offs: Vec::new(),
        sparse_ids: Vec::with_capacity(MASK_TILE_ROWS),
    };
    let mut tile_rel = 0usize;
    while tile_rel < range_len {
        let tile_row_count = (range_len - tile_rel).min(MASK_TILE_ROWS);
        let tile_word_start = tile_rel >> BITMAP_WORD_SHIFT;
        let tile_words = tile_row_count.div_ceil(BITMAP_WORD_BITS);
        let tile_mask = &selection_mask[tile_word_start..tile_word_start + tile_words];
        let (tile_sel, _) = count_mask_bits(tile_mask, tile_row_count)?;
        if tile_sel > 0 {
            let tile_start = range.start + narrow::<u32, _>(tile_rel);
            let tile_end = tile_start + narrow::<u32, _>(tile_row_count);
            let tile_bytes = lens
                .offset_at(tile_end as usize)
                .checked_sub(lens.offset_at(tile_start as usize))
                .ok_or(FrseError::CorruptBlock {
                    detail: "row_lens tile offsets are non-monotonic",
                })?;
            visit(
                MaskTile {
                    range: tile_start..tile_end,
                    mask: tile_mask,
                    row_count: narrow(tile_row_count),
                    selected: narrow(tile_sel),
                    bytes: tile_bytes,
                },
                &mut scratch,
            )?;
        }
        tile_rel += tile_row_count;
    }
    Ok(())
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
    for (word_idx, &word) in selection_mask[..required_words].iter().enumerate() {
        let count = (row_count - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        let tail = word_tail_mask(count);
        let masked = word & tail;
        all_selected &= masked == tail;
        selected_count += masked.count_ones() as usize;
    }
    Ok((selected_count, all_selected))
}

#[inline(always)]
pub(super) fn for_each_mask_bit(
    mask: &[u64],
    row_count: usize,
    mut visit: impl FnMut(usize) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let required_words = row_count.div_ceil(BITMAP_WORD_BITS);
    assert!(
        mask.len() >= required_words,
        "selection_mask shorter than required_words"
    );
    for (w, &word) in mask[..required_words].iter().enumerate() {
        let word_base = w * BITMAP_WORD_BITS;
        let bits = (row_count - word_base).min(BITMAP_WORD_BITS);
        let mut m = word & word_tail_mask(bits);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            visit(word_base + lane)?;
        }
    }
    Ok(())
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
    let valid_count = match validity {
        PageValidity::AllValid => return false,
        PageValidity::AllNull => {
            output.resize(count.div_ceil(8), 0);
            return true;
        }
        PageValidity::Bitmap(src) => extract_validity_range(src, range.start, count, output),
        PageValidity::Folded(fv) => fv.extract_range(range.start, count, output),
    };
    let any_null = valid_count < count as u64;
    if !any_null {
        output.clear();
    }
    any_null
}

enum MaskRangePlan<'a> {
    All,
    Empty(usize),
    Tiled(FramedPage<'a>, usize),
    Sparse(Vec<u32>),
}

#[inline]
fn pack_validity_bits(
    validity: PageValidity<'_>,
    count: usize,
    output: &mut Vec<u8>,
    mut next_row: impl FnMut() -> Option<usize>,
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
        PageValidity::Bitmap(_) | PageValidity::Folded(_) => {
            output.resize(count.div_ceil(8), 0);
            let mut out_idx = 0usize;
            let mut any_null = false;
            while let Some(row_idx) = next_row() {
                if validity.is_valid(row_idx) {
                    output[out_idx >> BYTE_SHIFT] |= 1u8 << (out_idx & BYTE_BIT_MASK);
                } else {
                    any_null = true;
                }
                out_idx += 1;
            }
            if !any_null {
                output.clear();
            }
            any_null
        }
    }
}

/// Visit each 64-row validity word slice covering `range`, yielding `(word, full_mask, take)`.
#[inline(always)]
pub(super) fn for_each_validity_word(
    validity: PageValidity<'_>,
    range: Range<u32>,
    num_rows: usize,
    mut on_word: impl FnMut(u64, u64, usize) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let mut pos = range.start as usize;
    let end = range.end as usize;
    while pos < end {
        let g = pos >> BITMAP_WORD_SHIFT;
        let lane = pos & (BITMAP_WORD_BITS - 1);
        let take = (BITMAP_WORD_BITS - lane).min(end - pos);
        let mask = word_tail_mask(take);
        let w = (validity.word(g, num_rows) >> lane) & mask;
        on_word(w, mask, take)?;
        pos += take;
    }
    Ok(())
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

fn constant_range_byte_len(c: ConstantPage<'_>, range: Range<u32>) -> Result<usize, FrseError> {
    let val_len = c.value().len() as u64;
    let count = (range.end - range.start) as usize;
    let validity = c.validity();
    let valid_count: u64 = if matches!(validity, PageValidity::AllValid) {
        count as u64
    } else {
        let mut valid = 0u64;
        for_each_validity_word(validity, range, c.page.row_count() as usize, |w, _, _| {
            valid += u64::from(w.count_ones());
            Ok(())
        })?;
        valid
    };
    let bytes = valid_count
        .checked_mul(val_len)
        .filter(|&b| b <= u64::from(c.page.total_raw_bytes()))
        .ok_or(FrseError::CorruptBlock {
            detail: "Constant page range byte length exceeds total_raw_bytes",
        })?;
    Ok(u64_to_usize(bytes))
}

fn fill_constant_copies(val: &[u8], dst: &mut [u8], count: usize) -> Result<(), FrseError> {
    if dst.len() < count * val.len() {
        return Err(FrseError::CorruptBlock {
            detail: "Constant page decoded bytes exceed output buffer",
        });
    }
    fill_repeated_bytes(val, dst, count);
    Ok(())
}

fn decode_constant_range(
    c: ConstantPage<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> Result<u32, FrseError> {
    let val = c.value();
    let vlen = val.len();
    let count = (range.end - range.start) as usize;
    if count == 0 {
        return Ok(0);
    }
    let step_u32: u32 = narrow(vlen);
    let validity = c.validity();
    if matches!(validity, PageValidity::AllValid) {
        fill_constant_copies(val, out.output, count)?;
        let mut off = 0u32;
        for dst in &mut out.row_offsets[1..=count] {
            off += step_u32;
            *dst = off;
        }
        return Ok(off);
    }
    let mut off = 0u32;
    let mut out_idx = 0usize;
    for_each_validity_word(
        validity,
        range,
        c.page.row_count() as usize,
        |w, mask, take| {
            if w == 0 {
                out.row_offsets[out_idx + 1..=out_idx + take].fill(off);
            } else if w == mask {
                fill_constant_copies(val, &mut out.output[off as usize..], take)?;
                for dst in &mut out.row_offsets[out_idx + 1..=out_idx + take] {
                    off += step_u32;
                    *dst = off;
                }
            } else {
                let mut bits = w;
                for i in 0..take {
                    if (bits & 1) != 0 {
                        fill_constant_copies(val, &mut out.output[off as usize..], 1)?;
                        off += step_u32;
                    }
                    bits >>= 1;
                    out.row_offsets[out_idx + i + 1] = off;
                }
            }
            out_idx += take;
            Ok(())
        },
    )?;
    Ok(off)
}

fn decode_constant_indices(
    c: ConstantPage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let val = c.value();
    let vlen = val.len();
    let validity = c.validity();
    let valid_count = if matches!(validity, PageValidity::AllValid) {
        row_ids.len()
    } else {
        row_ids
            .iter()
            .filter(|&&id| validity.is_valid(id as usize))
            .count()
    };
    let total_u64 =
        (valid_count as u64)
            .checked_mul(vlen as u64)
            .ok_or(FrseError::OffsetOverflow {
                detail: "gathered output length exceeds u32::MAX",
            })?;
    let total = u32::try_from(total_u64).map_err(|_| FrseError::OffsetOverflow {
        detail: "gathered output length exceeds u32::MAX",
    })? as usize;
    output.clear();
    if total == 0 {
        row_offsets.resize(row_ids.len() + 1, 0);
        return Ok(());
    }
    output.reserve(total);
    let step_u32: u32 = narrow(vlen);
    let mut off = 0u32;
    if matches!(validity, PageValidity::AllValid) {
        output.resize(total, 0);
        fill_constant_copies(val, output, row_ids.len())?;
        for _ in 0..row_ids.len() {
            off += step_u32;
            row_offsets.push(off);
        }
    } else {
        for &id in row_ids {
            if validity.is_valid(id as usize) {
                output.extend_from_slice(val);
                off += step_u32;
            }
            row_offsets.push(off);
        }
    }
    Ok(())
}
