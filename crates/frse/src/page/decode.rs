//! Zero-copy [`PageDecoder`] over [`FrsePage`]: full-block (`all`, `all_into`), contiguous range
//! (`range`, `append_range`), gather (`indices`, `mask`, `mask_range`), and `O(|row_i|)` single-row
//! (`row`, `row_into`) decoding using 64-row stack-unpacked `IndexedPackedU32` offsets, 4-quarter
//! SIMD `Symbol` decoding, and in-stream `Delta16` backward-skip random access.

use std::ops::{ControlFlow, Range};

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use super::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use super::repr::{
    FramedPage, FrsePage, GroupLens, PageKind, PageValidity, ParsedRadixMeta, RadixGroupBuf,
    RadixGroupCtx, RawPayloadView, SymbolPayloadView, WholeDictPage, WholeDictView,
    delta16_backward_walk, for_each_packed_range_chunk,
};
use super::rows::PageRows;
use crate::codecs::mini_block::{IdRangeRun, MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, BITMAP_WORD_SHIFT, BYTE_BIT_MASK, BYTE_SHIFT, is_valid_bit, word_tail_mask,
};
use crate::util::indexed_packed::IndexedPackedU32;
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
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        output.clear();
        row_offsets.clear();
        let row_count = self.page.row_count() as usize;
        let total_raw = self.page.total_raw_bytes() as usize;
        row_offsets.resize(row_count + 1, 0);
        if row_count == 0 || total_raw == 0 {
            return;
        }
        output.resize(total_raw, 0);
        let written = self
            .decode_range_into(0..self.page.row_count(), output, row_offsets)
            .expect("total_raw_bytes and row_count + 1 are exact");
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
        )
    }

    /// Decode a contiguous slice `range` of rows into reusable flat `output` and `row_offsets`.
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
        output.clear();
        self.append_range(range, output, row_offsets)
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
        row_offsets.clear();
        row_offsets.resize(count + 1, 0);
        if count == 0 || self.page.total_raw_bytes() == 0 {
            return Ok(());
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        let base = output.len();
        let new_len = base
            .checked_add(range_bytes)
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        output.resize(new_len, 0);
        let written = self.decode_range_into(range, &mut output[base..new_len], row_offsets)?;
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
        output.clear();
        out_views.clear();
        let count = (range.end - range.start) as usize;
        if count == 0 {
            return Ok(false);
        }
        if self.page.total_raw_bytes() == 0 {
            out_views.resize(count, 0u128);
            return Ok(false);
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            out_views.resize(count, 0u128);
            return Ok(false);
        }
        out_views.reserve(count);
        output.resize(range_bytes, 0);
        let has_outlined = decode_range_views_into(self.page, range, buffer_id, output, out_views)?;
        debug_assert_eq!(out_views.len(), count);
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
        output.clear();
        row_offsets.clear();
        row_offsets.reserve(row_ids.len() + 1);
        row_offsets.push(0);
        if row_ids.is_empty() || self.page.total_raw_bytes() == 0 {
            row_offsets.resize(row_ids.len() + 1, 0);
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => decode_indices_whole_dict(wd, row_ids, output, row_offsets),
            PageKind::Framed(fp) => decode_indices_framed(fp, row_ids, output, row_offsets),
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
                    self.range(tile_start..tile_end, &mut tile_data, &mut tile_offs)?;
                    compact_masked_tile(
                        (&tile_data, &tile_offs),
                        tile_mask,
                        tile_len,
                        output,
                        row_offsets,
                    )?;
                } else {
                    collect_tile_ids(tile_start, tile_mask, tile_len, &mut sparse_ids);
                    decode_indices_framed(fp, &sparse_ids, output, row_offsets)?;
                }
            }
            tile_rel += tile_len;
        }
        Ok(())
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
        let count = (range.end - range.start) as usize;
        Ok(pack_validity_bits(
            self.page.page_validity(),
            count,
            output,
            range.start as usize..range.end as usize,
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

// ================================================================================================
// Shared single-row (`O(|row_i|)`) & gather row-from-group reconstruction
// ================================================================================================

/// Reconstruct one non-empty framed row into `target` from an already-unpacked 64-row group,
/// handling constant prefixes and `O(|row_i|)` `Delta16` backward-skip prefix chaining.
#[inline]
fn decode_framed_row_from_group(
    pref: &[u8],
    gbuf: &GroupLens,
    lane: usize,
    target: &mut [u8],
    mut fill_prefix: impl FnMut(usize, &mut [u8]),
    fill_suffix: impl FnOnce(&mut [u8]),
) {
    if !pref.is_empty() {
        target[..pref.len()].copy_from_slice(pref);
    }
    let body = &mut target[pref.len()..];
    if body.is_empty() {
        return;
    }
    let plen = gbuf.plens[lane] as usize;
    if plen > 0 {
        let _ = delta16_backward_walk(
            &gbuf.rlens,
            &gbuf.plens,
            narrow(pref.len()),
            lane,
            plen,
            |k, pk, needed| {
                fill_prefix(k, &mut body[pk..needed]);
                ControlFlow::Continue(())
            },
        );
    }
    if body.len() > plen {
        fill_suffix(&mut body[plen..]);
    }
}

/// Target rows for the shared group-cached framed row decoder (single-row RA or `indices` gather).
enum RowTargets<'a> {
    Single {
        row_id: u32,
        target: &'a mut [u8],
    },
    Gather {
        row_ids: &'a [u32],
        offsets: &'a [u32],
        output: &'a mut [u8],
    },
}

impl RowTargets<'_> {
    #[inline(always)]
    fn for_each(self, mut f: impl FnMut(usize, &mut [u8])) {
        match self {
            Self::Single { row_id, target } => f(row_id as usize, target),
            Self::Gather {
                row_ids,
                offsets,
                output,
            } => {
                for (idx, &id) in row_ids.iter().enumerate() {
                    let start = offsets[idx] as usize;
                    let end = offsets[idx + 1] as usize;
                    if start < end {
                        f(id as usize, &mut output[start..end]);
                    }
                }
            }
        }
    }
}

/// Shared 64-row group-cached decoder for both non-fast-path single-row RA and `indices` gather.
fn decode_framed_targets(
    fp: FramedPage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    targets: RowTargets<'_>,
) -> Result<(), FrseError> {
    let cp = fp.const_prefix();
    match fp.layout.residuals {
        ResidualLayout::Empty => Ok(()),
        ResidualLayout::Raw { payload } => {
            let raw_view = fp.raw_view(payload)?;
            let mut cached_g = usize::MAX;
            let mut gbuf = GroupLens::new();
            let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
            targets.for_each(|row_idx, dst| {
                let g = row_idx >> 6;
                if g != cached_g {
                    let _ = raw_view.unpack_group_offsets(g, lens, plens, &mut gbuf, &mut raw_offs);
                    cached_g = g;
                }
                let lane = row_idx & 63;
                decode_framed_row_from_group(
                    cp,
                    &gbuf,
                    lane,
                    dst,
                    |k, d| d.copy_from_slice(&raw_view.data[raw_offs[k]..raw_offs[k] + d.len()]),
                    |d| d.copy_from_slice(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]]),
                );
            });
            Ok(())
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => decode_framed_targets_symbol(fp, lens, plens, (symbol_table, payload), targets),
        ResidualLayout::Radix { .. } => fp.with_radix_ctx(|ctx| {
            let mut cached_g = usize::MAX;
            let mut rbuf = RadixGroupBuf::new();
            targets.for_each(|row_idx, dst| {
                let g = row_idx >> 6;
                if g != cached_g {
                    let _ = rbuf.unpack(ctx, g, lens, plens);
                    cached_g = g;
                }
                let lane = row_idx & 63;
                let base = g * PACKED_GROUP_SIZE;
                let pref = ctx.cp;
                decode_framed_row_from_group(
                    pref,
                    &rbuf.lens,
                    lane,
                    dst,
                    |k, d| ctx.decode_row_prefix(base + k, rbuf.spans[k], d),
                    |d| ctx.decode_row_prefix(row_idx, rbuf.spans[lane], d),
                );
            });
        }),
        ResidualLayout::RowLz { payload } => {
            decode_framed_targets_row_lz(fp, lens, plens, payload, targets)
        }
    }
}

fn decode_framed_targets_row_lz(
    fp: FramedPage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    payload: SectionSpan,
    targets: RowTargets<'_>,
) -> Result<(), FrseError> {
    let cp = fp.const_prefix();
    let lz_view = fp.row_lz_view(payload)?;
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            if let Some(p) = plens {
                let _ = gbuf.unpack(g, lens, Some(p));
            }
            cached_g = g;
        }
        let lane = row_idx & 63;
        let base = g * PACKED_GROUP_SIZE;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| {
                let _ = lz_view.decode_row_prefix(base + k, d);
            },
            |d| lz_view.decode_row(row_idx, d),
        );
    });
    Ok(())
}

fn decode_framed_targets_symbol(
    fp: FramedPage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    (symbol_table, payload): (SectionSpan, SectionSpan),
    targets: RowTargets<'_>,
) -> Result<(), FrseError> {
    let cp = fp.const_prefix();
    let sym_view = fp.symbol_view(payload)?;
    fp.with_symbol_table(symbol_table, |table| {
        let mut cached_g = usize::MAX;
        let mut gbuf = GroupLens::new();
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        targets.for_each(|row_idx, dst| {
            let g = row_idx >> 6;
            if g != cached_g {
                if let Some(p) = plens {
                    let _ = gbuf.unpack(g, lens, Some(p));
                }
                let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                cached_g = g;
            }
            let lane = row_idx & 63;
            decode_framed_row_from_group(
                cp,
                &gbuf,
                lane,
                dst,
                |k, d| {
                    let _ =
                        table.decode_prefix_exact(sym_view.stream, tok_offs[k]..tok_offs[k + 1], d);
                },
                |d| {
                    let _ = table.decode_random_access_tokens::<true>(
                        sym_view.stream,
                        tok_offs[lane]..tok_offs[lane + 1],
                        d,
                    );
                },
            );
        });
    });
    Ok(())
}

fn decode_framed_valid_row(fp: FramedPage<'_>, row_id: usize, target: &mut [u8]) {
    let row_lens = fp.row_lens().expect("trusted row_lens");
    let plens = fp.delta16_prefix_lens().expect("trusted prefix_lens");
    let cp = fp.const_prefix();
    match fp.layout.residuals {
        ResidualLayout::Empty => {}
        ResidualLayout::Raw { payload } if plens.is_none() && cp.is_empty() => {
            // Strict O(1) fast path for plain `Direct + Raw`.
            let off = row_lens.offset_at(row_id) as usize;
            let raw = fp.slice(payload);
            target.copy_from_slice(&raw[off..off + target.len()]);
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } if plens.is_none() => {
            // Strict O(1) fast path for `Direct + Symbol`.
            if !cp.is_empty() {
                target[..cp.len()].copy_from_slice(cp);
                if target.len() == cp.len() {
                    return;
                }
            }
            let sym_view = fp.symbol_view(payload).expect("trusted symbol payload");
            let (tok_start, tok_len) = sym_view.tok_counts.offset_and_len_at(row_id);
            fp.with_symbol_table(symbol_table, |table| {
                let _ = table.decode_random_access_tokens::<true>(
                    sym_view.stream,
                    tok_start as usize..(tok_start + tok_len) as usize,
                    &mut target[cp.len()..],
                );
            });
        }
        ResidualLayout::RowLz { payload } if plens.is_none() => {
            // Strict O(1) fast path for `Direct + RowLz`.
            if !cp.is_empty() {
                target[..cp.len()].copy_from_slice(cp);
                if target.len() == cp.len() {
                    return;
                }
            }
            let lz_view = fp.row_lz_view(payload).expect("trusted row_lz payload");
            lz_view.decode_row(row_id, &mut target[cp.len()..]);
        }
        _ => decode_framed_targets(
            fp,
            row_lens,
            plens,
            RowTargets::Single {
                row_id: narrow(row_id),
                target,
            },
        )
        .expect("trusted framed single-row decode"),
    }
}

// ================================================================================================
// WholeDictionary range & gather decoders
// ================================================================================================

#[inline(always)]
fn copy_flat_entry_simd<S: Simd>(
    simd: S,
    flat: &[u8],
    start: usize,
    len: usize,
    output: &mut [u8],
    write_off: u32,
) -> u32 {
    let dst = write_off as usize;
    if len <= 16 && start + 16 <= flat.len() && dst + 16 <= output.len() {
        u8x16::from_slice(simd, &flat[start..start + 16]).store_slice(&mut output[dst..dst + 16]);
        return write_off + narrow::<u32, _>(len);
    }
    if len <= 32 && start + 32 <= flat.len() && dst + 32 <= output.len() {
        u8x16::from_slice(simd, &flat[start..start + 16]).store_slice(&mut output[dst..dst + 16]);
        u8x16::from_slice(simd, &flat[start + 16..start + 32])
            .store_slice(&mut output[dst + 16..dst + 32]);
        return write_off + narrow::<u32, _>(len);
    }
    if len <= 64 && start + 64 <= flat.len() && dst + 64 <= output.len() {
        u8x16::from_slice(simd, &flat[start..start + 16]).store_slice(&mut output[dst..dst + 16]);
        u8x16::from_slice(simd, &flat[start + 16..start + 32])
            .store_slice(&mut output[dst + 16..dst + 32]);
        u8x16::from_slice(simd, &flat[start + 32..start + 48])
            .store_slice(&mut output[dst + 32..dst + 48]);
        u8x16::from_slice(simd, &flat[start + 48..start + 64])
            .store_slice(&mut output[dst + 48..dst + 64]);
        return write_off + narrow::<u32, _>(len);
    }
    output[dst..dst + len].copy_from_slice(&flat[start..start + len]);
    write_off + narrow::<u32, _>(len)
}

#[derive(Clone, Copy)]
struct FlatDictSlice<'a> {
    data: &'a [u8],
    offsets: &'a [u32],
}

#[inline(always)]
fn fill_repeated_entry<S: Simd>(
    simd: S,
    entry: &[u8],
    count: usize,
    out: &mut RangeOut<'_>,
    write_off: &mut u32,
    out_row: &mut usize,
) {
    let len = entry.len();
    let start_row = *out_row;
    let mut off = *write_off;
    if len == 0 {
        out.row_offsets[start_row + 1..start_row + 1 + count].fill(off);
        *out_row = start_row + count;
        return;
    }
    let dst_start = off as usize;
    let total_bytes = len * count;
    let end = dst_start + total_bytes;
    let out_len = out.output.len();
    if len == 1 {
        out.output[dst_start..end].fill(entry[0]);
    } else if len <= 16 {
        let copies = 16 / len;
        let stride = copies * len;
        let mut buf = [0u8; 16];
        for c in 0..copies {
            buf[c * len..(c + 1) * len].copy_from_slice(entry);
        }
        let v = u8x16::from_slice(simd, &buf);
        let mut pos = dst_start;
        while pos < end && pos + 16 <= out_len {
            v.store_slice(&mut out.output[pos..pos + 16]);
            pos += stride;
        }
        while pos < end {
            out.output[pos..pos + len].copy_from_slice(entry);
            pos += len;
        }
    } else if len <= 32 {
        let mut buf = [0u8; 32];
        buf[..len].copy_from_slice(entry);
        let v0 = u8x16::from_slice(simd, &buf[0..16]);
        let v1 = u8x16::from_slice(simd, &buf[16..32]);
        let mut pos = dst_start;
        while pos < end && pos + 32 <= out_len {
            v0.store_slice(&mut out.output[pos..pos + 16]);
            v1.store_slice(&mut out.output[pos + 16..pos + 32]);
            pos += len;
        }
        while pos < end {
            out.output[pos..pos + len].copy_from_slice(entry);
            pos += len;
        }
    } else {
        // Seed the first copy, then double via `copy_within` (O(log count) memcpys at memory BW).
        out.output[dst_start..dst_start + len].copy_from_slice(entry);
        let mut filled = len;
        while filled < total_bytes {
            let step = filled.min(total_bytes - filled);
            out.output
                .copy_within(dst_start..dst_start + step, dst_start + filled);
            filled += step;
        }
    }
    let len_u32 = narrow::<u32, _>(len);
    for slot in &mut out.row_offsets[start_row + 1..start_row + 1 + count] {
        off += len_u32;
        *slot = off;
    }
    *write_off = off;
    *out_row = start_row + count;
}

fn build_small_table<const CAP: usize, const STRIDE: usize>(
    dict: FlatDictSlice<'_>,
) -> ([[u8; STRIDE]; CAP], [u8; CAP]) {
    let dict_count = dict.offsets.len() - 1;
    let mut table = [[0u8; STRIDE]; CAP];
    let mut lens = [0u8; CAP];
    for i in 0..dict_count {
        let s = dict.offsets[i] as usize;
        let e = dict.offsets[i + 1] as usize;
        let l = e - s;
        if l <= STRIDE {
            table[i][..l].copy_from_slice(&dict.data[s..e]);
            lens[i] = narrow(l);
        } else {
            lens[i] = u8::MAX;
        }
    }
    (table, lens)
}

fn gather_from_small_table_range<const CAP: usize, const STRIDE: usize>(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    mut out: RangeOut<'_>,
) -> u32 {
    let (table, lens) = build_small_table::<CAP, STRIDE>(dict);
    let mask = CAP - 1;
    dispatch!(Level::new(), simd => {
        let mut write_off = 0u32;
        let mut out_row = 0usize;
        let out_len = out.output.len();
        ids.for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
            IdRangeRun::Repeat { id, count } => {
                let idx = (id as usize) & mask;
                let tag = lens[idx];
                let entry: &[u8] = if tag != u8::MAX {
                    &table[idx][..usize::from(tag)]
                } else {
                    let s = dict.offsets[idx] as usize;
                    let e = dict.offsets[idx + 1] as usize;
                    &dict.data[s..e]
                };
                fill_repeated_entry(simd, entry, count, &mut out, &mut write_off, &mut out_row);
            }
            IdRangeRun::Slice(chunk) => {
                let row_offs = &mut out.row_offsets[out_row + 1..out_row + 1 + chunk.len()];
                for (&id, dst_off) in chunk.iter().zip(row_offs.iter_mut()) {
                    let idx = (id as usize) & mask;
                    let tag = lens[idx];
                    if tag != u8::MAX {
                        let l = usize::from(tag);
                        if l > 0 {
                            let dst = write_off as usize;
                            if dst + STRIDE <= out_len {
                                u8x16::from_slice(simd, &table[idx][0..16])
                                    .store_slice(&mut out.output[dst..dst + 16]);
                                if STRIDE >= 32 {
                                    u8x16::from_slice(simd, &table[idx][16..32])
                                        .store_slice(&mut out.output[dst + 16..dst + 32]);
                                }
                            } else {
                                out.output[dst..dst + l].copy_from_slice(&table[idx][..l]);
                            }
                            write_off += u32::from(tag);
                        }
                    } else {
                        let s = dict.offsets[idx] as usize;
                        let e = dict.offsets[idx + 1] as usize;
                        write_off = copy_flat_entry_simd(
                            simd,
                            dict.data,
                            s,
                            e - s,
                            out.output,
                            write_off,
                        );
                    }
                    *dst_off = write_off;
                }
                out_row += chunk.len();
            }
        });
        write_off
    })
}

fn gather_from_flat_dict_range(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> u32 {
    let dict_count = dict.offsets.len().saturating_sub(1);
    if dict_count <= 256 && dict.data.len() <= dict_count.saturating_mul(20) {
        return gather_from_small_table_range::<256, 16>(dict, ids, range, out);
    }
    if dict_count <= 128 && dict.data.len() <= dict_count.saturating_mul(40) {
        return gather_from_small_table_range::<128, 32>(dict, ids, range, out);
    }
    gather_from_flat_dict_general(dict, ids, range, out)
}

fn gather_from_flat_dict_general(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    mut out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let mut write_off = 0u32;
        let mut out_row = 0usize;
        ids.for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
            IdRangeRun::Repeat { id, count } => {
                let s = dict.offsets[id as usize] as usize;
                let e = dict.offsets[id as usize + 1] as usize;
                fill_repeated_entry(
                    simd,
                    &dict.data[s..e],
                    count,
                    &mut out,
                    &mut write_off,
                    &mut out_row,
                );
            }
            IdRangeRun::Slice(chunk) => {
                let row_offs = &mut out.row_offsets[out_row + 1..out_row + 1 + chunk.len()];
                for (&id, dst_off) in chunk.iter().zip(row_offs.iter_mut()) {
                    let s = dict.offsets[id as usize] as usize;
                    let e = dict.offsets[id as usize + 1] as usize;
                    let len = e - s;
                    if len > 0 {
                        write_off = copy_flat_entry_simd(
                            simd,
                            dict.data,
                            s,
                            len,
                            out.output,
                            write_off,
                        );
                    }
                    *dst_off = write_off;
                }
                out_row += chunk.len();
            }
        });
        write_off
    })
}

fn decode_whole_dict_sparse_range(
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
    mut write_entry: impl FnMut(u32, &mut [u8]) -> usize,
) -> u32 {
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    ids.for_each_range_chunk(range.start as usize..range.end as usize, |chunk| {
        for &id in chunk {
            write_off += write_entry(id, &mut out.output[write_off..]);
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
    });
    narrow(write_off)
}

fn decode_whole_dictionary_range(
    wd: WholeDictPage<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> u32 {
    let dict_count = wd.dict_count() as usize;
    let ids = wd.ids_view().expect("trusted ids");
    let range_len = (range.end - range.start) as usize;

    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens().expect("trusted dict row_lens");
        if range_len >= (dict_count / 4).max(16) {
            let mut offsets = Vec::new();
            let _ = unpack_all_offsets(&dict_row_lens, dict_count, &mut offsets);
            return gather_from_flat_dict_range(
                FlatDictSlice {
                    data: flat_bytes,
                    offsets: &offsets,
                },
                ids,
                range,
                out,
            );
        }
        return decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
            let (off, len) = dict_row_lens.offset_and_len_at(id as usize);
            let l = len as usize;
            dst[..l].copy_from_slice(&flat_bytes[off as usize..off as usize + l]);
            l
        });
    }

    let dict_page = wd.dict_page();
    if range_len >= (dict_count / 2).max(16) {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        PageDecoder::new(dict_page).all(&mut dict_data, &mut dict_offsets);
        return gather_from_flat_dict_range(
            FlatDictSlice {
                data: &dict_data,
                offsets: &dict_offsets,
            },
            ids,
            range,
            out,
        );
    }

    decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
        PageDecoder::new(dict_page)
            .row_into(id, dst)
            .expect("validated dict_page row")
            .expect("dict_page has no NULL rows") as usize
    })
}

// ================================================================================================
// Framed range decoders (`Direct` and `Delta16`)
// ================================================================================================

fn decode_framed_range(
    fp: FramedPage<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> Result<u32, FrseError> {
    let row_lens = fp.row_lens()?;
    let cp = fp.const_prefix();
    let r = (range.start as usize)..(range.end as usize);
    let plens = fp.delta16_prefix_lens()?;

    match fp.layout.residuals {
        ResidualLayout::Empty => Ok(0),
        ResidualLayout::Raw { payload } => {
            let raw_view = fp.raw_view(payload)?;
            Ok(match plens {
                Some(plens) => decode_delta16_raw_range(raw_view, row_lens, plens, cp, r, out),
                None => decode_direct_raw_range(raw_view, row_lens, cp, r, out),
            })
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = fp.symbol_view(payload)?;
            Ok(fp.with_symbol_table(symbol_table, |table| match plens {
                Some(plens) => decode_delta16_symbol_range(
                    Delta16SymSrc {
                        table,
                        sym_view,
                        row_lens,
                        plens,
                    },
                    cp,
                    r,
                    out,
                ),
                None => decode_direct_symbol_range(table, sym_view, row_lens, cp, r, out),
            }))
        }
        ResidualLayout::Radix { .. } => fp.with_radix_ctx(|ctx| match plens {
            None => decode_direct_radix_range(ctx, row_lens, r, out),
            Some(plens) => decode_delta16_radix_range(ctx, row_lens, plens, r, out),
        }),
        ResidualLayout::RowLz { payload } => {
            let lz_view = fp.row_lz_view(payload)?;
            Ok(match plens {
                None => decode_direct_row_lz_range(lz_view, row_lens, cp, r, out),
                Some(plens) => decode_delta16_row_lz_range(lz_view, row_lens, plens, cp, r, out),
            })
        }
    }
}

fn decode_direct_row_lz_range(
    lz_view: RowLzPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let cp_len = cp.len();
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut cur = range.start;
    while cur < range.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
        let take = (glen - lane).min(range.end - cur);
        for idx in lane..lane + take {
            let rlen = rlen_buf[idx] as usize;
            if rlen > 0 {
                if cp_len > 0 {
                    out.output[write_off..write_off + cp_len].copy_from_slice(cp);
                }
                let res_len = rlen - cp_len;
                if res_len > 0 {
                    lz_view.decode_span(
                        comp_offs[idx]..comp_offs[idx + 1],
                        &mut out.output[write_off + cp_len..write_off + rlen],
                    );
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        cur += take;
    }
    narrow(write_off)
}

fn decode_delta16_row_lz_range(
    lz_view: RowLzPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let mut chain = Delta16Chain::new(cp, out);
    let mut gbuf = GroupLens::new();
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut cur = range.start;
    while cur < range.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = gbuf.unpack(g, row_lens, Some(plens));
        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
        let take = (glen - lane).min(range.end - cur);
        for idx in lane..lane + take {
            chain.push_lane(
                &gbuf,
                idx,
                |k, d| {
                    let _ = lz_view.decode_span_prefix(comp_offs[k]..comp_offs[k + 1], d);
                },
                |res_len, dst| {
                    lz_view.decode_span(comp_offs[idx]..comp_offs[idx + 1], &mut dst[..res_len]);
                },
            );
        }
        cur += take;
    }
    chain.written_u32()
}

/// Shared output state for in-place `Delta16` forward lane chaining and tile assembly.
struct Delta16Chain<'a> {
    cp: &'a [u8],
    output: &'a mut [u8],
    row_offsets: &'a mut [u32],
    write_off: u64,
    out_row: u64,
    prev_body_start: Option<u64>,
}

impl<'a> Delta16Chain<'a> {
    #[inline(always)]
    fn new(cp: &'a [u8], out: RangeOut<'a>) -> Self {
        Self {
            cp,
            output: out.output,
            row_offsets: out.row_offsets,
            write_off: 0,
            out_row: 0,
            prev_body_start: None,
        }
    }

    #[inline(always)]
    fn written_u32(&self) -> u32 {
        narrow(u64_to_usize(self.write_off))
    }

    /// Decode one `Delta16` lane into `self.output`, chaining from `prev_body_start` when
    /// available or falling back to `O(|row|)` backward-skip for unaligned group starts.
    /// Passes `(res_len, &mut output[body_start + plen..])` (with full trailing slack) to
    /// `fill_suffix` so SIMD radix decoders can take their wide-store fast path.
    #[inline(always)]
    fn push_lane(
        &mut self,
        gbuf: &GroupLens,
        idx: usize,
        mut fill_prefix: impl FnMut(usize, &mut [u8]),
        fill_suffix: impl FnOnce(usize, &mut [u8]),
    ) {
        if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
            self.prev_body_start = None;
        }
        let rlen = gbuf.rlens[idx] as usize;
        let mut write_off = u64_to_usize(self.write_off);
        if rlen > 0 {
            let row_start = write_off;
            let cp_len = self.cp.len();
            if cp_len > 0 {
                self.output[row_start..row_start + cp_len].copy_from_slice(self.cp);
            }
            let body_start = row_start + cp_len;
            let body_len = rlen - cp_len;
            if body_len > 0 {
                let plen = gbuf.plens[idx] as usize;
                let res_len = body_len - plen;
                if plen > 0 {
                    if let Some(pstart) = self.prev_body_start.map(u64_to_usize) {
                        self.output.copy_within(pstart..pstart + plen, body_start);
                    } else {
                        let _ = delta16_backward_walk(
                            &gbuf.rlens,
                            &gbuf.plens,
                            narrow(cp_len),
                            idx,
                            plen,
                            |k, pk, needed| {
                                fill_prefix(
                                    k,
                                    &mut self.output[body_start + pk..body_start + needed],
                                );
                                ControlFlow::Continue(())
                            },
                        );
                    }
                }
                if res_len > 0 {
                    fill_suffix(res_len, &mut self.output[body_start + plen..]);
                }
                self.prev_body_start = Some(body_start as u64);
            }
            write_off = row_start + rlen;
            self.write_off = write_off as u64;
        }
        self.out_row += 1;
        self.row_offsets[u64_to_usize(self.out_row)] = narrow(write_off);
    }

    /// Tight L1d-streaming assembly of an aligned `Delta16 + Symbol` 4-quarter tile.
    fn assemble_tile(
        &mut self,
        tile_start: usize,
        tile_rlens: &[u32],
        tile_plens: &[u32],
        suf_bytes: &[u8],
    ) {
        assert!(
            tile_start.is_multiple_of(DELTA16_GROUP_SIZE),
            "Delta16 bulk tile must begin on a DELTA16_GROUP_SIZE leader boundary"
        );
        let cp_len = self.cp.len();
        let mut suf_pos = 0usize;
        let mut write_off = u64_to_usize(self.write_off);
        let mut out_row = u64_to_usize(self.out_row);
        let mut prev_body_start = self.prev_body_start.map(u64_to_usize);
        for (idx, (&rlen_u32, &plen_u32)) in tile_rlens.iter().zip(tile_plens).enumerate() {
            if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
                prev_body_start = None;
            }
            let rlen = rlen_u32 as usize;
            if rlen > 0 {
                let row_start = write_off;
                if cp_len > 0 {
                    self.output[row_start..row_start + cp_len].copy_from_slice(self.cp);
                }
                let body_start = row_start + cp_len;
                let body_len = rlen - cp_len;
                if body_len > 0 {
                    let plen = plen_u32 as usize;
                    let res_len = body_len - plen;
                    if plen > 0 {
                        let pstart =
                            prev_body_start.expect("aligned Delta16 group chains off previous row");
                        self.output.copy_within(pstart..pstart + plen, body_start);
                    }
                    if res_len > 0 {
                        self.output[body_start + plen..row_start + rlen]
                            .copy_from_slice(&suf_bytes[suf_pos..suf_pos + res_len]);
                        suf_pos += res_len;
                    }
                    prev_body_start = Some(body_start);
                }
                write_off = row_start + rlen;
            }
            out_row += 1;
            self.row_offsets[out_row] = narrow(write_off);
        }
        assert_eq!(
            suf_pos,
            suf_bytes.len(),
            "Delta16 tile assembly must consume every decoded suffix byte"
        );
        self.write_off = write_off as u64;
        self.out_row = out_row as u64;
        self.prev_body_start = prev_body_start.map(|v| v as u64);
    }
}

fn decode_direct_raw_range(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    if cp.is_empty() {
        let raw_start = row_lens.offset_at(range.start) as usize;
        let raw_end = row_lens.offset_at(range.end) as usize;
        out.output[..raw_end - raw_start].copy_from_slice(&raw_view.data[raw_start..raw_end]);
        let mut write_off = 0u32;
        let mut out_row = 0usize;
        for_each_packed_range_chunk(row_lens, range, |chunk| {
            for &rlen in chunk {
                write_off += rlen;
                out_row += 1;
                out.row_offsets[out_row] = write_off;
            }
        });
        return write_off;
    }
    let cp_len: u32 = narrow(cp.len());
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut len_buf);
        let mut raw_pos = raw_view.group_offset(g, row_lens, None);
        for &rl in &len_buf[..lane] {
            raw_pos += RawPayloadView::row_res_len(rl, cp_len, 0);
        }
        let take = (glen - lane).min(range.end - row);
        for &rlen_u32 in &len_buf[lane..lane + take] {
            let rlen = rlen_u32 as usize;
            if rlen > 0 {
                out.output[write_off..write_off + cp.len()].copy_from_slice(cp);
                let body_len = rlen - cp.len();
                if body_len > 0 {
                    out.output[write_off + cp.len()..write_off + rlen]
                        .copy_from_slice(&raw_view.data[raw_pos..raw_pos + body_len]);
                    raw_pos += body_len;
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

fn decode_delta16_raw_range(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let mut chain = Delta16Chain::new(cp, out);
    let mut row = range.start;
    let mut gbuf = GroupLens::new();
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen =
            raw_view.unpack_group_offsets(g, row_lens, Some(plens), &mut gbuf, &mut raw_offs);
        let take = (glen - lane).min(range.end - row);
        for idx in lane..lane + take {
            chain.push_lane(
                &gbuf,
                idx,
                |k, dst| dst.copy_from_slice(&raw_view.data[raw_offs[k]..raw_offs[k] + dst.len()]),
                |res_len, dst| {
                    dst[..res_len]
                        .copy_from_slice(&raw_view.data[raw_offs[idx]..raw_offs[idx + 1]]);
                },
            );
        }
        row += take;
    }
    chain.written_u32()
}

// ================================================================================================
// Symbol SIMD decoders (`Direct` 4-quarter plain, direct-to-output `const_prefix`, tiled `Delta16`)
// ================================================================================================

fn decode_direct_symbol_range(
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    for_each_packed_range_chunk(row_lens, range.clone(), |chunk| {
        for &rlen in chunk {
            write_off += rlen;
            out_row += 1;
            out.row_offsets[out_row] = write_off;
        }
    });
    let total_out = write_off as usize;
    if total_out == 0 {
        return 0;
    }
    dispatch!(Level::new(), simd => {
        if cp.is_empty() {
            decode_direct_symbol_plain(
                simd,
                table,
                sym_view,
                range,
                &mut out.output[..total_out],
                out.row_offsets,
            );
        } else {
            decode_direct_symbol_prefixed(
                simd,
                table,
                sym_view,
                cp,
                range,
                RangeOut {
                    output: &mut out.output[..total_out],
                    row_offsets: out.row_offsets,
                },
            );
        }
    });
    write_off
}

#[inline]
fn decode_direct_symbol_plain<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &[u32],
) {
    decode_symbol_4q_or_span(simd, table, sym_view, range, output, |n| {
        (n >= 16).then(|| {
            let (q1, q2, q3) = (n / 4, n / 2, (n * 3) / 4);
            let (o1, o2, o3) = (
                row_offsets[q1] as usize,
                row_offsets[q2] as usize,
                row_offsets[q3] as usize,
            );
            ([q1, q2, q3], [o1, o2 - o1, o3 - o2])
        })
    });
}

#[inline]
fn decode_direct_symbol_prefixed<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) {
    let mut cur_row = range.start;
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    table.decode_prefixed_rows_simd(
        simd,
        (sym_view.stream, cp),
        (out.output, out.row_offsets),
        |tok_offs| {
            if cur_row >= range.end {
                return 0;
            }
            let g = cur_row >> 6;
            let lane = cur_row & 63;
            let glen = sym_view.unpack_group_tok_offsets(g, &mut raw_offs);
            let take = (glen - lane).min(range.end - cur_row);
            tok_offs[..=take].copy_from_slice(&raw_offs[lane..=lane + take]);
            cur_row += take;
            take
        },
    );
}

#[derive(Clone, Copy)]
struct Delta16SymSrc<'a> {
    table: &'a SymbolTable,
    sym_view: SymbolPayloadView<'a>,
    row_lens: IndexedPackedU32<'a>,
    plens: IndexedPackedU32<'a>,
}

fn decode_delta16_symbol_range(
    src: Delta16SymSrc<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let mut chain = Delta16Chain::new(cp, out);
        if range.end - range.start < PACKED_GROUP_SIZE {
            decode_delta16_symbol_lanes(simd, src, range, &mut chain);
            return chain.written_u32();
        }
        // Peel any unaligned leading partial 16-row group (<= 15 rows) via the backward-skip
        // lane path so every subsequent tile begins on a `DELTA16_GROUP_SIZE` leader boundary.
        let aligned_start = range.start.next_multiple_of(DELTA16_GROUP_SIZE).min(range.end);
        if aligned_start > range.start {
            decode_delta16_symbol_lanes(simd, src, range.start..aligned_start, &mut chain);
        }
        decode_delta16_symbol_tiles(simd, src, aligned_start..range.end, &mut chain);
        chain.written_u32()
    })
}

#[inline]
fn decode_delta16_symbol_tiles<S: Simd>(
    simd: S,
    src: Delta16SymSrc<'_>,
    range: Range<usize>,
    chain: &mut Delta16Chain<'_>,
) {
    let cp_len: u32 = narrow(chain.cp.len());
    let mut tile_rlens = Vec::new();
    let mut tile_plens = Vec::new();
    let mut suf_scratch = Vec::new();
    let mut row = range.start;
    while row < range.end {
        if range.end - row < PACKED_GROUP_SIZE {
            decode_delta16_symbol_lanes(simd, src, row..range.end, chain);
            break;
        }
        let (next_row, tile_suf) = unpack_delta16_tile_meta(
            src.row_lens,
            src.plens,
            cp_len,
            row..range.end,
            &mut tile_rlens,
            &mut tile_plens,
        );
        suf_scratch.resize(tile_suf, 0);
        decode_delta16_symbol_tile(
            simd,
            src.table,
            src.sym_view,
            row..next_row,
            (&tile_rlens, &tile_plens, cp_len),
            &mut suf_scratch[..tile_suf],
        );
        chain.assemble_tile(row, &tile_rlens, &tile_plens, &suf_scratch[..tile_suf]);
        row = next_row;
    }
}

fn decode_delta16_symbol_lanes<S: Simd>(
    simd: S,
    src: Delta16SymSrc<'_>,
    range: Range<usize>,
    chain: &mut Delta16Chain<'_>,
) {
    let mut row = range.start;
    let mut gbuf = GroupLens::new();
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = gbuf.unpack(g, src.row_lens, Some(src.plens));
        let _ = src.sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
        let take = (glen - lane).min(range.end - row);
        for idx in lane..lane + take {
            chain.push_lane(
                &gbuf,
                idx,
                |k, dst| {
                    let _ = src.table.decode_prefix_exact(
                        src.sym_view.stream,
                        tok_offs[k]..tok_offs[k + 1],
                        dst,
                    );
                },
                |res_len, dst| {
                    src.table.decode_row_tokens_simd(
                        simd,
                        src.sym_view.stream,
                        tok_offs[idx]..tok_offs[idx + 1],
                        &mut dst[..res_len],
                    );
                },
            );
        }
        row += take;
    }
}

// ================================================================================================
// Radix range SIMD decoders (`Direct` and `Delta16`)
// ================================================================================================

fn decode_direct_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        if ctx.exceptions.is_none()
            && matches!(ctx.validity, PageValidity::AllValid)
            && let Some(const_len) = row_lens.constant_value()
        {
            return decode_direct_radix_const_len(simd, &regs, ctx, const_len, range, out);
        }
        let mut rbuf = RadixGroupBuf::new();
        decode_direct_radix_general_tile(simd, &regs, ctx, (row_lens, &mut rbuf, range), out)
    })
}

#[inline(always)]
fn decode_direct_radix_const_len<S: Simd>(
    simd: S,
    regs: &RadixRegs<S>,
    ctx: RadixGroupCtx<'_>,
    const_len: u32,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    match (regs, ctx.meta) {
        (&RadixRegs::Nibble16(nibble), _) => {
            decode_direct_radix_const_len_with(ctx, const_len, range, out, |row, target| {
                decode_radix_row_with(ctx, row, target, |pstart, _pend, res_len, dst| {
                    decode_nibble16_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        res_len,
                        nibble,
                        dst,
                    );
                });
            })
        }
        (&RadixRegs::Radix64(r64), ParsedRadixMeta::Radix64 { alphabet }) => {
            decode_direct_radix_const_len_with(ctx, const_len, range, out, |row, target| {
                decode_radix_row_with(ctx, row, target, |pstart, pend, res_len, dst| {
                    decode_radix64_simd(
                        ctx.radix_view.payload,
                        pstart..pend,
                        res_len,
                        r64,
                        alphabet,
                        dst,
                    );
                });
            })
        }
        (
            &RadixRegs::SkeletonNibble16 { nibble, skel },
            ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
        ) => decode_direct_radix_const_len_with(ctx, const_len, range, out, |row, target| {
            decode_radix_row_with(ctx, row, target, |pstart, _pend, _res_len, dst| {
                skeleton.decode_row_simd(
                    simd,
                    &ctx.radix_view.payload[pstart..],
                    nibble,
                    skel,
                    dst,
                );
            });
        }),
        _ => unreachable!("RadixRegs::load always matches ctx.meta"),
    }
}

#[inline(always)]
fn decode_direct_radix_const_len_with(
    ctx: RadixGroupCtx<'_>,
    const_len: u32,
    range: Range<usize>,
    out: RangeOut<'_>,
    mut decode_row: impl FnMut(RadixRow, &mut [u8]),
) -> u32 {
    let rlen = const_len as usize;
    let pref = ctx.cp;
    let res_len = const_len.saturating_sub(ctx.cp_len());
    let step = if res_len > 0 {
        ctx.meta.packed_len_for_clean_row(res_len as usize)
    } else {
        0
    };
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let take = (PACKED_GROUP_SIZE - lane).min(range.end - row);
        let mut pstart = ctx.radix_view.group_packed_offset(g) + lane * step;
        for offset in 0..take {
            if rlen > 0 {
                if !pref.is_empty() {
                    out.output[write_off..write_off + pref.len()].copy_from_slice(pref);
                }
                if res_len > 0 {
                    let pend = pstart + step;
                    decode_row(
                        RadixRow {
                            id: narrow(row + offset),
                            span: (narrow(pstart), narrow(pend)),
                            res_len,
                        },
                        &mut out.output[write_off + pref.len()..],
                    );
                    pstart = pend;
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

fn decode_delta16_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut chain = Delta16Chain::new(ctx.cp, out);
        let mut row = range.start;
        let mut rbuf = RadixGroupBuf::new();
        while row < range.end {
            let g = row >> 6;
            let lane = row & 63;
            let glen = rbuf.unpack(ctx, g, row_lens, Some(plens));
            let base = g * PACKED_GROUP_SIZE;
            let take = (glen - lane).min(range.end - row);
            for idx in lane..lane + take {
                chain.push_lane(
                    &rbuf.lens,
                    idx,
                    |k, dst| ctx.decode_row_prefix(base + k, rbuf.spans[k], dst),
                    |res_len, dst| {
                        regs.decode_row(
                            simd,
                            ctx,
                            RadixRow {
                                id: narrow(base + idx),
                                span: rbuf.spans[idx],
                                res_len: narrow(res_len),
                            },
                            dst,
                        );
                    },
                );
            }
            row += take;
        }
        chain.written_u32()
    })
}

// ================================================================================================
// Hoisted gather decoders (`indices` / `mask_range`)
// ================================================================================================

#[inline(always)]
fn checked_next_offset(current: usize, add: usize) -> Result<u32, FrseError> {
    current
        .checked_add(add)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(FrseError::OffsetOverflow {
            detail: "gathered output length exceeds u32::MAX",
        })
}

fn gather_whole_dict_ids(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    mut emit_dict_id: impl FnMut(u32, &mut Vec<u8>) -> Result<u32, FrseError>,
) -> Result<(), FrseError> {
    let mut cached_group = usize::MAX;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            row_offsets.push(narrow(output.len()));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_group {
            let _ = ids_view.unpack_group(g, &mut id_buf);
            cached_group = g;
        }
        let next = emit_dict_id(id_buf[row_idx & 63], output)?;
        row_offsets.push(next);
    }
    Ok(())
}

fn decode_indices_whole_dict(
    wd: WholeDictPage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let validity = wd.page.page_validity();
    let ids_view = wd.ids_view()?;
    let dict_count = wd.dict_count() as usize;

    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens()?;
        return gather_whole_dict_ids(
            validity,
            ids_view,
            row_ids,
            output,
            row_offsets,
            |did, out| {
                let (off, len) = dict_row_lens.offset_and_len_at(did as usize);
                let next = checked_next_offset(out.len(), len as usize)?;
                out.extend_from_slice(&flat_bytes[off as usize..(off + len) as usize]);
                Ok(next)
            },
        );
    }

    let dict_page = wd.dict_page();
    if row_ids.len() >= (dict_count / 2).max(32) {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        PageDecoder::new(dict_page).all(&mut dict_data, &mut dict_offsets);
        return gather_whole_dict_ids(
            validity,
            ids_view,
            row_ids,
            output,
            row_offsets,
            |did, out| {
                let i = did as usize;
                let entry = &dict_data[dict_offsets[i] as usize..dict_offsets[i + 1] as usize];
                let next = checked_next_offset(out.len(), entry.len())?;
                out.extend_from_slice(entry);
                Ok(next)
            },
        );
    }

    let dict_row_lens = wd.dict_row_lens()?;
    gather_whole_dict_ids(
        validity,
        ids_view,
        row_ids,
        output,
        row_offsets,
        |did, out| {
            let entry_len = dict_row_lens.value_at(did as usize) as usize;
            let next = checked_next_offset(out.len(), entry_len)?;
            if entry_len > 0 {
                let base = out.len();
                out.resize(base + entry_len, 0);
                let _ =
                    PageDecoder::new(dict_page).row_into(did, &mut out[base..base + entry_len])?;
            }
            Ok(next)
        },
    )
}

fn precompute_gather_offsets(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    row_ids: &[u32],
    base_len: usize,
    row_offsets: &mut Vec<u32>,
) -> Result<usize, FrseError> {
    let mut pos = base_len;
    let mut cached_len_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            row_offsets.push(narrow(pos));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_len_group {
            let _ = lens.unpack_group(g, &mut rlen_buf);
            cached_len_group = g;
        }
        let next = checked_next_offset(pos, rlen_buf[row_idx & 63] as usize)?;
        pos = next as usize;
        row_offsets.push(next);
    }
    Ok(pos - base_len)
}

#[inline]
fn count_tile_mask_bits(tile_mask: &[u64], tile_len: usize) -> usize {
    let mut total = 0usize;
    for (w, &word) in tile_mask.iter().enumerate() {
        let bits = (tile_len - w * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        total += (word & word_tail_mask(bits)).count_ones() as usize;
    }
    total
}

#[inline]
fn collect_tile_ids(tile_start: u32, tile_mask: &[u64], tile_len: usize, out: &mut Vec<u32>) {
    out.clear();
    for (w, &word) in tile_mask.iter().enumerate() {
        let word_base = w * BITMAP_WORD_BITS;
        let bits = (tile_len - word_base).min(BITMAP_WORD_BITS);
        let mut m = word & word_tail_mask(bits);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            out.push(tile_start + narrow::<u32, _>(word_base + lane));
        }
    }
}

#[inline]
fn compact_masked_tile(
    (tile_data, tile_offs): (&[u8], &[u32]),
    tile_mask: &[u64],
    tile_len: usize,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    for (w, &word) in tile_mask.iter().enumerate() {
        let word_base = w * BITMAP_WORD_BITS;
        let bits = (tile_len - word_base).min(BITMAP_WORD_BITS);
        let mut m = word & word_tail_mask(bits);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let local = word_base + lane;
            let s = tile_offs[local] as usize;
            let e = tile_offs[local + 1] as usize;
            output.extend_from_slice(&tile_data[s..e]);
            row_offsets.push(checked_next_offset(output.len(), 0)?);
        }
    }
    Ok(())
}

fn decode_indices_framed(
    fp: FramedPage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    if matches!(fp.layout.residuals, ResidualLayout::Empty) {
        row_offsets.resize(row_ids.len() + 1, 0);
        return Ok(());
    }
    let lens = fp.row_lens()?;
    let base_len = output.len();
    let offsets_start = row_offsets.len() - 1;
    let total_bytes =
        precompute_gather_offsets(fp.validity(), lens, row_ids, base_len, row_offsets)?;
    if total_bytes == 0 {
        return Ok(());
    }
    output.resize(base_len + total_bytes, 0);
    let plens = fp.delta16_prefix_lens()?;
    decode_framed_targets(
        fp,
        lens,
        plens,
        RowTargets::Gather {
            row_ids,
            offsets: &row_offsets[offsets_start..],
            output,
        },
    )
}

// ================================================================================================
// Single-pass / L1-tiled German-string view decoding (`all_views` / `range_views`)
// ================================================================================================

/// Tile size for `range_views`: multiple of both `PACKED_GROUP_SIZE` (64) and `DELTA16_GROUP_SIZE`
/// (16) so every tile aligns cleanly with packed groups and `Delta16` reset boundaries while
/// keeping decoded bytes L1/L2-hot (~32–64 KiB on typical string pages) and stack offsets tiny
/// (`1025 * 4 B = 4 KiB`).
const VIEW_TILE_ROWS: usize = 1024;

#[inline(always)]
fn make_german_view(bytes: &[u8], buffer_id: u32, offset: u32) -> (u128, bool) {
    let len = bytes.len();
    if len <= 12 {
        let mut raw = [0u8; 16];
        raw[..4].copy_from_slice(&narrow::<u32, _>(len).to_le_bytes());
        raw[4..4 + len].copy_from_slice(bytes);
        (u128::from_le_bytes(raw), false)
    } else {
        let len_u32: u32 = narrow(len);
        let prefix = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let view = u128::from(len_u32)
            | (u128::from(prefix) << 32)
            | (u128::from(buffer_id) << 64)
            | (u128::from(offset) << 96);
        (view, true)
    }
}

#[inline]
fn push_views_from_tile(
    tile_bytes: &[u8],
    tile_offsets: &[u32],
    cp: &[u8],
    (base_offset, buffer_id): (u32, u32),
    out_views: &mut Vec<u128>,
) -> bool {
    let mut has_outlined = false;
    if cp.len() >= 4 {
        // Every outlined row (`len > 12`) shares the exact same loop-invariant 4-byte German
        // string prefix from `const_prefix`, eliminating per-row loads from `tile_bytes`.
        let cp_prefix = u32::from_le_bytes([cp[0], cp[1], cp[2], cp[3]]);
        let buf_shifted = (u128::from(cp_prefix) << 32) | (u128::from(buffer_id) << 64);
        let mut start = tile_offsets[0] as usize;
        out_views.extend(tile_offsets[1..].iter().map(|&end_u32| {
            let end = end_u32 as usize;
            let len = end - start;
            let row_start = start;
            start = end;
            if len <= 12 {
                make_german_view(&tile_bytes[row_start..end], buffer_id, 0).0
            } else {
                has_outlined = true;
                u128::from(narrow::<u32, _>(len))
                    | buf_shifted
                    | (u128::from(base_offset + narrow::<u32, _>(row_start)) << 96)
            }
        }));
    } else {
        let mut start = tile_offsets[0] as usize;
        out_views.extend(tile_offsets[1..].iter().map(|&end_u32| {
            let end = end_u32 as usize;
            let (view, outlined) = make_german_view(
                &tile_bytes[start..end],
                buffer_id,
                base_offset + narrow::<u32, _>(start),
            );
            has_outlined |= outlined;
            start = end;
            view
        }));
    }
    has_outlined
}

struct ViewsOut<'a> {
    buffer_id: u32,
    output: &'a mut [u8],
    views: &'a mut Vec<u128>,
}

fn decode_direct_raw_views(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let raw_start = row_lens.offset_at(range.start) as usize;
    let raw_end = row_lens.offset_at(range.end) as usize;
    let total = raw_end
        .checked_sub(raw_start)
        .ok_or(FrseError::CorruptBlock {
            detail: "raw view row_lens range offsets are non-monotonic",
        })?;
    if total != out.output.len() || raw_end > raw_view.data.len() {
        return Err(FrseError::CorruptBlock {
            detail: "raw view payload length mismatch",
        });
    }
    out.output[..total].copy_from_slice(&raw_view.data[raw_start..raw_end]);
    let mut has_outlined = false;
    let mut off = 0u32;
    let mut corrupt = false;
    for_each_packed_range_chunk(row_lens, range, |chunk| {
        if corrupt {
            return;
        }
        for &rlen in chunk {
            let start = off as usize;
            let Some(end) = start.checked_add(rlen as usize).filter(|&e| e <= total) else {
                corrupt = true;
                return;
            };
            let (view, outlined) = make_german_view(&out.output[start..end], out.buffer_id, off);
            has_outlined |= outlined;
            out.views.push(view);
            off += rlen;
        }
    });
    if corrupt || off as usize != total {
        return Err(FrseError::CorruptBlock {
            detail: "raw view row lengths do not match range byte length",
        });
    }
    Ok(has_outlined)
}

fn decode_direct_row_lz_views(
    lz_view: RowLzPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let cp_len = cp.len();
    let mut write_off = 0usize;
    let mut has_outlined = false;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut cur = range.start;
    while cur < range.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
        let take = (glen - lane).min(range.end - cur);
        for idx in lane..lane + take {
            let rlen = rlen_buf[idx] as usize;
            let span = comp_offs[idx]..comp_offs[idx + 1];
            if rlen > 0 {
                if rlen < cp_len
                    || write_off
                        .checked_add(rlen)
                        .is_none_or(|end| end > out.output.len())
                    || span.end > lz_view.stream_len()
                {
                    return Err(FrseError::CorruptBlock {
                        detail: "row_lz view row lengths exceed output or stream bounds",
                    });
                }
                if cp_len > 0 {
                    out.output[write_off..write_off + cp_len].copy_from_slice(cp);
                }
                let res_len = rlen - cp_len;
                if res_len > 0 {
                    lz_view
                        .decode_span(span, &mut out.output[write_off + cp_len..write_off + rlen]);
                }
                let (view, outlined) = make_german_view(
                    &out.output[write_off..write_off + rlen],
                    out.buffer_id,
                    narrow(write_off),
                );
                has_outlined |= outlined;
                out.views.push(view);
                write_off += rlen;
            } else {
                out.views.push(0u128);
            }
        }
        cur += take;
    }
    if write_off != out.output.len() {
        return Err(FrseError::CorruptBlock {
            detail: "row_lz view decoded byte length does not match range byte length",
        });
    }
    Ok(has_outlined)
}

/// Target L1d working-set ceiling for `Direct + Symbol` view tiles (`48 KiB` fits in both 64 KiB
/// Graviton4/x86 and 128 KiB Apple Silicon L1d caches so wide rows stay hot for view construction).
const VIEW_TILE_MAX_BYTES: usize = 48 * 1024;

#[inline(always)]
fn fill_symbol_view_tile_offsets(
    row_lens: IndexedPackedU32<'_>,
    cur: &mut usize,
    range_end: usize,
    tile_offsets: &mut [u32; VIEW_TILE_ROWS + 1],
) -> Result<(usize, u32), FrseError> {
    let mut tile_rows = 0usize;
    let mut tile_bytes = 0u32;
    tile_offsets[0] = 0;
    while *cur < range_end && tile_rows < VIEW_TILE_ROWS {
        let g = *cur >> 6;
        let lane = *cur & 63;
        let max_take = (VIEW_TILE_ROWS - tile_rows).min(range_end - *cur);
        let mut gbuf = [0u32; PACKED_GROUP_SIZE];
        let glen = row_lens.unpack_group(g, &mut gbuf);
        let take = (glen - lane).min(max_take);
        for &rlen in &gbuf[lane..lane + take] {
            tile_bytes = tile_bytes
                .checked_add(rlen)
                .ok_or(FrseError::CorruptBlock {
                    detail: "decoded view tile length overflows u32",
                })?;
            tile_rows += 1;
            tile_offsets[tile_rows] = tile_bytes;
        }
        *cur += take;
        if tile_bytes as usize >= VIEW_TILE_MAX_BYTES {
            break;
        }
    }
    Ok((tile_rows, tile_bytes))
}

fn decode_direct_symbol_views(
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    dispatch!(Level::new(), simd => {
        while cur < range.end {
            let tile_start = cur;
            let (tile_rows, tile_bytes) =
                fill_symbol_view_tile_offsets(row_lens, &mut cur, range.end, &mut tile_offsets)?;
            let written = tile_bytes as usize;
            if written > views_out.output.len() - write_off {
                return Err(FrseError::CorruptBlock {
                    detail: "decoded view tile length exceeds output buffer",
                });
            }
            if written > 0 {
                let tile_out = &mut views_out.output[write_off..write_off + written];
                let offs = &tile_offsets[..=tile_rows];
                if cp.is_empty() {
                    decode_direct_symbol_plain(simd, table, sym_view, tile_start..cur, tile_out, offs);
                } else {
                    decode_direct_symbol_prefixed(
                        simd,
                        table,
                        sym_view,
                        cp,
                        tile_start..cur,
                        RangeOut {
                            output: tile_out,
                            row_offsets: &mut tile_offsets[..=tile_rows],
                        },
                    );
                }
            }
            has_outlined |= push_views_from_tile(
                &views_out.output[write_off..write_off + written],
                &tile_offsets[..=tile_rows],
                cp,
                (narrow(write_off), views_out.buffer_id),
                views_out.views,
            );
            write_off += written;
        }
        Ok::<(), FrseError>(())
    })?;
    if write_off != views_out.output.len() {
        return Err(FrseError::CorruptBlock {
            detail: "decoded view byte length does not match range byte length",
        });
    }
    Ok(has_outlined)
}

fn decode_direct_radix_views(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    let const_clean = (ctx.exceptions.is_none() && matches!(ctx.validity, PageValidity::AllValid))
        .then(|| row_lens.constant_value())
        .flatten();
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut rbuf = RadixGroupBuf::new();
        while cur < range.end {
            let tile_end = (cur + VIEW_TILE_ROWS).min(range.end);
            let tile_rows = tile_end - cur;
            tile_offsets[0] = 0;
            let written = if let Some(const_len) = const_clean {
                decode_direct_radix_const_len(
                    simd,
                    &regs,
                    ctx,
                    const_len,
                    cur..tile_end,
                    RangeOut {
                        output: &mut views_out.output[write_off..],
                        row_offsets: &mut tile_offsets[..=tile_rows],
                    },
                ) as usize
            } else {
                decode_direct_radix_general_tile(
                    simd,
                    &regs,
                    ctx,
                    (row_lens, &mut rbuf, cur..tile_end),
                    RangeOut {
                        output: &mut views_out.output[write_off..],
                        row_offsets: &mut tile_offsets[..=tile_rows],
                    },
                ) as usize
            };
            if written > views_out.output.len() - write_off {
                return Err(FrseError::CorruptBlock {
                    detail: "decoded view tile length exceeds output buffer",
                });
            }
            has_outlined |= push_views_from_tile(
                &views_out.output[write_off..write_off + written],
                &tile_offsets[..=tile_rows],
                ctx.cp,
                (narrow(write_off), views_out.buffer_id),
                views_out.views,
            );
            write_off += written;
            cur = tile_end;
        }
        Ok::<(), FrseError>(())
    })?;
    if write_off != views_out.output.len() {
        return Err(FrseError::CorruptBlock {
            detail: "decoded view byte length does not match range byte length",
        });
    }
    Ok(has_outlined)
}

#[inline(always)]
fn decode_direct_radix_general_tile<S: Simd>(
    simd: S,
    regs: &RadixRegs<S>,
    ctx: RadixGroupCtx<'_>,
    (row_lens, rbuf, range): (IndexedPackedU32<'_>, &mut RadixGroupBuf, Range<usize>),
    out: RangeOut<'_>,
) -> u32 {
    match (regs, ctx.meta) {
        (&RadixRegs::Nibble16(nibble), _) => decode_direct_radix_general_tile_with(
            ctx,
            (row_lens, rbuf, range),
            out,
            |row, target| {
                decode_radix_row_with(ctx, row, target, |pstart, _pend, res_len, dst| {
                    decode_nibble16_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        res_len,
                        nibble,
                        dst,
                    );
                });
            },
        ),
        (&RadixRegs::Radix64(r64), ParsedRadixMeta::Radix64 { alphabet }) => {
            decode_direct_radix_general_tile_with(
                ctx,
                (row_lens, rbuf, range),
                out,
                |row, target| {
                    decode_radix_row_with(ctx, row, target, |pstart, pend, res_len, dst| {
                        decode_radix64_simd(
                            ctx.radix_view.payload,
                            pstart..pend,
                            res_len,
                            r64,
                            alphabet,
                            dst,
                        );
                    });
                },
            )
        }
        (
            &RadixRegs::SkeletonNibble16 { nibble, skel },
            ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
        ) => decode_direct_radix_general_tile_with(
            ctx,
            (row_lens, rbuf, range),
            out,
            |row, target| {
                decode_radix_row_with(ctx, row, target, |pstart, _pend, _res_len, dst| {
                    skeleton.decode_row_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        nibble,
                        skel,
                        dst,
                    );
                });
            },
        ),
        _ => unreachable!("RadixRegs::load always matches ctx.meta"),
    }
}

#[inline(always)]
fn decode_direct_radix_general_tile_with(
    ctx: RadixGroupCtx<'_>,
    (row_lens, rbuf, range): (IndexedPackedU32<'_>, &mut RadixGroupBuf, Range<usize>),
    out: RangeOut<'_>,
    mut decode_row: impl FnMut(RadixRow, &mut [u8]),
) -> u32 {
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = rbuf.unpack(ctx, g, row_lens, None);
        let take = (glen - lane).min(range.end - row);
        for offset in 0..take {
            let idx = lane + offset;
            let rlen = rbuf.lens.rlens[idx] as usize;
            if rlen > 0 {
                let pref = ctx.cp;
                if !pref.is_empty() {
                    out.output[write_off..write_off + pref.len()].copy_from_slice(pref);
                }
                let res_len = rbuf.res_lens[idx];
                if res_len > 0 {
                    decode_row(
                        RadixRow {
                            id: narrow(row + offset),
                            span: rbuf.spans[idx],
                            res_len,
                        },
                        &mut out.output[write_off + pref.len()..],
                    );
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

fn decode_range_views_into(
    page: FrsePage<'_>,
    range: Range<u32>,
    buffer_id: u32,
    output: &mut [u8],
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    if let PageKind::Framed(fp) = page.kind() {
        let plens = fp.delta16_prefix_lens()?;
        if plens.is_none() {
            let row_lens = fp.row_lens()?;
            let cp = fp.const_prefix();
            let r = (range.start as usize)..(range.end as usize);
            let views_out = ViewsOut {
                buffer_id,
                output,
                views: out_views,
            };
            match fp.layout.residuals {
                ResidualLayout::Raw { payload } if cp.is_empty() => {
                    let raw_view = fp.raw_view(payload)?;
                    return decode_direct_raw_views(raw_view, row_lens, r, views_out);
                }
                ResidualLayout::RowLz { payload } => {
                    let lz_view = fp.row_lz_view(payload)?;
                    return decode_direct_row_lz_views(lz_view, row_lens, cp, r, views_out);
                }
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                } => {
                    let sym_view = fp.symbol_view(payload)?;
                    return fp.with_symbol_table(symbol_table, |table| {
                        decode_direct_symbol_views(table, sym_view, row_lens, cp, r, views_out)
                    });
                }
                ResidualLayout::Radix { .. } => {
                    return fp.with_radix_ctx(|ctx| {
                        decode_direct_radix_views(ctx, row_lens, r, views_out)
                    })?;
                }
                _ => {}
            }
        }
    }

    decode_range_views_tiled(page, range, buffer_id, output, out_views)
}

fn decode_range_views_tiled(
    page: FrsePage<'_>,
    range: Range<u32>,
    buffer_id: u32,
    output: &mut [u8],
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    let decoder = PageDecoder::new(page);
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    while cur < range.end {
        let tile_end = cur
            .saturating_add(narrow::<u32, _>(VIEW_TILE_ROWS))
            .min(range.end);
        let tile_len = (tile_end - cur) as usize;
        let written = decoder.decode_range_into(
            cur..tile_end,
            &mut output[write_off..],
            &mut tile_offsets[..=tile_len],
        )? as usize;
        if written > output.len() - write_off {
            return Err(FrseError::CorruptBlock {
                detail: "decoded view tile length exceeds output buffer",
            });
        }
        has_outlined |= push_views_from_tile(
            &output[write_off..write_off + written],
            &tile_offsets[..=tile_len],
            &[],
            (narrow(write_off), buffer_id),
            out_views,
        );
        write_off += written;
        cur = tile_end;
    }
    if write_off != output.len() {
        return Err(FrseError::CorruptBlock {
            detail: "decoded view byte length does not match range byte length",
        });
    }
    Ok(has_outlined)
}

// ================================================================================================
// Shared tiled 4-quarter `Symbol` and SIMD `Radix` decode helpers (shared with `page::filter`)
// ================================================================================================

/// Minimum decoded suffix bytes to amortize 4-quarter SIMD dispatch (`decode_four_quarter`).
const SYMBOL_4Q_MIN_BYTES: usize = 512;
/// Target per-tile scratch byte cap for tiled 4-quarter symbol suffix decoding (`Delta16 +
/// Symbol`): keeps `<= 1 MiB` pages in a single 4-quarter pass while bounding peak scratch memory
/// and keeping `suf_scratch` L2/L3-hot on multi-hundred-MiB pages.
const SYMBOL_SCRATCH_TILE_BYTES_MAX: usize = 1024 * 1024;
/// Maximum rows unpacked into a single `Delta16 + Symbol` tile (`16K * 8 B = 128 KiB` for
/// `tile_rlens` + `tile_plens`, keeping metadata L2-hot on 122K-row+ groups while decoding all
/// `<= 16K`-row pages in one pass).
const DELTA16_TILE_ROWS_MAX: usize = 16_384;

#[inline(always)]
pub(super) fn decode_symbol_4q_or_span<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    rows: Range<usize>,
    dst: &mut [u8],
    split_quarters: impl FnOnce(usize) -> Option<([usize; 3], [usize; 3])>,
) {
    if dst.is_empty() {
        return;
    }
    let row_count = rows.end - rows.start;
    let tok_start = sym_view.tok_counts.offset_at(rows.start) as usize;
    let tok_end = sym_view.tok_counts.offset_at(rows.end) as usize;
    if dst.len() >= SYMBOL_4Q_MIN_BYTES
        && let Some(([q1, q2, q3], [s0_len, s1_len, s2_len])) = split_quarters(row_count)
    {
        let t1 = sym_view.tok_counts.offset_at(rows.start + q1) as usize;
        let t2 = sym_view.tok_counts.offset_at(rows.start + q2) as usize;
        let t3 = sym_view.tok_counts.offset_at(rows.start + q3) as usize;
        let (first_half, second_half) = dst.split_at_mut(s0_len + s1_len);
        let (s0, s1) = first_half.split_at_mut(s0_len);
        let (s2, s3) = second_half.split_at_mut(s2_len);
        let quarters = [
            (tok_start..t1, s0),
            (t1..t2, s1),
            (t2..t3, s2),
            (t3..tok_end, s3),
        ];
        if table.has_long_prefixes() {
            table.decode_four_quarter_long_prefix(simd, sym_view.stream, quarters);
        } else {
            table.decode_four_quarter(simd, sym_view.stream, quarters);
        }
    } else if table.has_long_prefixes() {
        table.decode_tokens_long_prefix_simd(simd, sym_view.stream, tok_start..tok_end, dst);
    } else {
        table.decode_tokens_simd(simd, sym_view.stream, tok_start..tok_end, dst);
    }
}

/// Decode one `Delta16 + Symbol` tile's suffixes (`rows`) into `dst` using 4-quarter SIMD when
/// the tile spans at least one full 64-row group.
#[inline(always)]
pub(super) fn decode_delta16_symbol_tile<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    rows: Range<usize>,
    (tile_rlens, tile_plens, cp_len): (&[u32], &[u32], u32),
    dst: &mut [u8],
) {
    decode_symbol_4q_or_span(simd, table, sym_view, rows, dst, |n| {
        (n >= PACKED_GROUP_SIZE).then(|| {
            let q1 = (n / 4) & !(DELTA16_GROUP_SIZE - 1);
            let q2 = (n / 2) & !(DELTA16_GROUP_SIZE - 1);
            let q3 = ((n * 3) / 4) & !(DELTA16_GROUP_SIZE - 1);
            let s0 = delta16_slice_suffix_bytes(&tile_rlens[..q1], &tile_plens[..q1], cp_len);
            let s1 = delta16_slice_suffix_bytes(&tile_rlens[q1..q2], &tile_plens[q1..q2], cp_len);
            let s2 = delta16_slice_suffix_bytes(&tile_rlens[q2..q3], &tile_plens[q2..q3], cp_len);
            ([q1, q2, q3], [s0, s1, s2])
        })
    });
}

/// Unpack `row_lens` and `plens` for one L2-bounded tile starting at `rows.start` (aligned to
/// `DELTA16_GROUP_SIZE`), returning `(next_row, total_suffix_bytes)`.
pub(super) fn unpack_delta16_tile_meta(
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp_len: u32,
    rows: Range<usize>,
    tile_rlens: &mut Vec<u32>,
    tile_plens: &mut Vec<u32>,
) -> (usize, usize) {
    tile_rlens.clear();
    tile_plens.clear();
    let mut gbuf = GroupLens::new();
    let mut cur = rows.start;
    let mut tile_suf = 0usize;
    while cur < rows.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = gbuf.unpack(g, row_lens, Some(plens));
        let take = (glen - lane).min(rows.end - cur);
        let rslice = &gbuf.rlens[lane..lane + take];
        let pslice = &gbuf.plens[lane..lane + take];
        tile_rlens.extend_from_slice(rslice);
        tile_plens.extend_from_slice(pslice);
        tile_suf += delta16_slice_suffix_bytes(rslice, pslice, cp_len);
        cur += take;
        let at_cap = tile_rlens.len() >= DELTA16_TILE_ROWS_MAX
            || (tile_rlens.len() >= PACKED_GROUP_SIZE && tile_suf >= SYMBOL_SCRATCH_TILE_BYTES_MAX);
        if at_cap && rows.end - cur >= PACKED_GROUP_SIZE {
            break;
        }
    }
    (cur, tile_suf)
}

#[inline]
pub(super) fn delta16_slice_suffix_bytes(rlens: &[u32], plens: &[u32], cp_len: u32) -> usize {
    rlens
        .iter()
        .zip(plens)
        .map(|(&rl, &pl)| RawPayloadView::row_res_len(rl, cp_len, pl))
        .sum()
}

#[derive(Clone, Copy)]
pub(super) struct RadixRow {
    pub(super) id: u32,
    pub(super) span: (u32, u32),
    pub(super) res_len: u32,
}

pub(super) enum RadixRegs<S: Simd> {
    Nibble16(NibbleSimdRegisters<S>),
    SkeletonNibble16 {
        nibble: NibbleSimdRegisters<S>,
        skel: SkeletonSimdRegisters<S>,
    },
    Radix64(Radix64SimdRegisters<S>),
}

impl<S: Simd> RadixRegs<S> {
    pub(super) fn load(simd: S, meta: &ParsedRadixMeta) -> Self {
        match meta {
            ParsedRadixMeta::Nibble16 { alphabet } => {
                Self::Nibble16(NibbleSimdRegisters::load(simd, alphabet))
            }
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => Self::SkeletonNibble16 {
                nibble: NibbleSimdRegisters::load(simd, alphabet),
                skel: SkeletonSimdRegisters::load(simd, skeleton),
            },
            ParsedRadixMeta::Radix64 { alphabet } => {
                Self::Radix64(Radix64SimdRegisters::load(simd, alphabet))
            }
        }
    }

    #[inline(always)]
    pub(super) fn decode_row(
        &self,
        simd: S,
        ctx: RadixGroupCtx<'_>,
        row: RadixRow,
        target: &mut [u8],
    ) {
        decode_radix_row_with(ctx, row, target, |pstart, pend, res_len, dst| {
            match (self, ctx.meta) {
                (&Self::Nibble16(nibble), _) => {
                    decode_nibble16_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        res_len,
                        nibble,
                        dst,
                    );
                }
                (&Self::Radix64(r64), ParsedRadixMeta::Radix64 { alphabet }) => {
                    decode_radix64_simd(
                        ctx.radix_view.payload,
                        pstart..pend,
                        res_len,
                        r64,
                        alphabet,
                        dst,
                    );
                }
                (
                    &Self::SkeletonNibble16 { nibble, skel },
                    ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
                ) => {
                    skeleton.decode_row_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        nibble,
                        skel,
                        dst,
                    );
                }
                _ => unreachable!("RadixRegs::load always matches ctx.meta"),
            }
        });
    }
}

#[inline(always)]
fn decode_radix_row_with(
    ctx: RadixGroupCtx<'_>,
    row: RadixRow,
    target: &mut [u8],
    simd_decode: impl FnOnce(usize, usize, usize, &mut [u8]),
) {
    let (pstart, pend) = (row.span.0 as usize, row.span.1 as usize);
    let res_len = row.res_len as usize;
    if pstart == pend {
        if let Some(raw_exc) = ctx.exceptions.and_then(|e| e.get(row.id)) {
            target[..raw_exc.len()].copy_from_slice(raw_exc);
        }
        return;
    }
    if pstart + 64 <= ctx.radix_view.payload.len() && res_len + 64 <= target.len() {
        simd_decode(pstart, pend, res_len, target);
    } else {
        decode_radix_row_scalar(
            ctx.meta,
            &ctx.radix_view.payload[pstart..pend],
            &mut target[..res_len],
        );
    }
}

#[inline]
fn decode_radix_row_scalar(meta: &ParsedRadixMeta, packed: &[u8], target: &mut [u8]) {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => {
            decode_nibble16_scalar(packed, target.len(), alphabet, target);
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            decode_radix64_scalar(packed, target.len(), alphabet, target);
        }
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton.decode_row_scalar(packed, alphabet, target);
        }
    }
}
